import math
import os
import struct
import time
import traceback
import multiprocessing as mp
from multiprocessing import shared_memory
import cv2
import numpy as np

from event_pose_engine import (
    DEFAULT_E2VID_CKPT,
    DEFAULT_FIRENET_CKPT,
    DEFAULT_POSE_MODEL,
    EventPosePipeline,
    OneEuro2D,
    SKELETON_BONES,
    resolve_asset_path,
)

# Backwards-compatible default checkpoint constant
DEFAULT_CKPT_PATH = DEFAULT_POSE_MODEL

# Double-buffered SharedMemory layout for zero-copy, zero-GIL worker -> main handoff:
# Header (32 bytes): <8i = (active_slot, generation, n_skeletons, seq, worker_state, ack_seq, prev_w, prev_h)
# worker_state: 0 = starting, 1 = ready, -1 = failed/crashed
_SHM_HEADER_FMT = "<8i"
_SHM_HEADER_BYTES = 64
_MAX_SHM_SKELS = 8
# Per skeleton: pid (1) + torso_h (1) + bbox(x1,y1,x2,y2,score) (5) + ref(13*3=39) + raw(13*3=39) = 85 floats
_FLOATS_PER_SKEL = 2 + 5 + 13 * 3 + 13 * 3  # 85 floats = 340 bytes
_SKEL_BYTES_PER_SLOT = _MAX_SHM_SKELS * _FLOATS_PER_SKEL * 4  # 2720 bytes
_PREVIEW_MAX_W = 320
_PREVIEW_MAX_H = 240
_PREVIEW_MAX_BYTES = _PREVIEW_MAX_W * _PREVIEW_MAX_H  # 76800 bytes
_SLOT_STRIDE = 81920  # 2720 + padding + 76800 <= 81920
_SHM_SLOT_OFFSET = (_SHM_HEADER_BYTES, _SHM_HEADER_BYTES + _SLOT_STRIDE)
_SHM_PREVIEW_REL_OFF = 4096
_SHM_TOTAL_BYTES = _SHM_HEADER_BYTES + 2 * _SLOT_STRIDE

# Lock-free 16-slot SharedMemory ring buffer for main -> worker denoised event handoff
# Header (64 bytes): <2i = (write_seq, generation)
# Each slot: <4i4f (32 B: seq_start, gen, n_ev, reserved, dt, p1_raw_x, p2_raw_x, min_conf)
#            + xs(uint16 * 40000) + ys(uint16 * 40000) + pb(uint8 * 40000) + <i seq_commit
_EV_RING_SLOTS = 16
_EV_MAX_EVENTS = 40000
_EV_HDR_FMT = "<2i"
_EV_HEADER_BYTES = 64
_EV_SLOT_HDR_FMT = "<4i4f"
_EV_SLOT_XS_OFF = 32
_EV_SLOT_YS_OFF = _EV_SLOT_XS_OFF + _EV_MAX_EVENTS * 2      # 80032
_EV_SLOT_PB_OFF = _EV_SLOT_YS_OFF + _EV_MAX_EVENTS * 2      # 160032
_EV_SLOT_COMMIT_OFF = _EV_SLOT_PB_OFF + _EV_MAX_EVENTS      # 200032
_EV_SLOT_STRIDE = 200064
_EV_SHM_TOTAL_BYTES = _EV_HEADER_BYTES + _EV_RING_SLOTS * _EV_SLOT_STRIDE

# High-contrast RGB palettes (rendered onto RGB mirrored_frame for Unity; BGR equivalents in debug_tracking.py)
_SOLO_PALETTE_RGB = (
    (0, 232, 255),    # Person 0: Cyan
    (60, 245, 160),   # Person 1: Emerald/Mint
    (255, 215, 60),   # Person 2: Gold
    (255, 105, 220),  # Person 3: Magenta
    (120, 175, 255),  # Person 4: Sky Blue
    (255, 145, 75),   # Person 5: Coral
    (185, 255, 90),   # Person 6: Lime
    (195, 145, 255),  # Person 7: Lavender
)


def resolve_checkpoint_path(ckpt_path):
    """Resolve pose model path; gracefully map legacy MoveEnet .pth paths to YOLO26l-pose."""
    if not ckpt_path or str(ckpt_path).lower().endswith(".pth"):
        return resolve_asset_path(DEFAULT_POSE_MODEL, fallbacks=("yolo26l-pose.pt", "yolo26m-pose.pt"))
    return resolve_asset_path(ckpt_path, fallbacks=(DEFAULT_POSE_MODEL, "yolo26l-pose.pt", "yolo26m-pose.pt"))


def _write_ev_ring_slot(ev_buf, gen, msg_seq, dt, p1_raw, p2_raw, min_conf, xs_u16, ys_u16, pb_u8):
    slot = int(msg_seq) % _EV_RING_SLOTS
    base = _EV_HEADER_BYTES + slot * _EV_SLOT_STRIDE
    n_ev = min(int(xs_u16.size), _EV_MAX_EVENTS)

    struct.pack_into("<i", ev_buf, base, -1)
    struct.pack_into(
        "<3i4f",
        ev_buf,
        base + 4,
        int(gen),
        int(n_ev),
        0,
        float(dt),
        float(p1_raw),
        float(p2_raw),
        float(min_conf),
    )

    if n_ev > 0:
        n2 = n_ev * 2
        ev_buf[base + _EV_SLOT_XS_OFF : base + _EV_SLOT_XS_OFF + n2] = memoryview(xs_u16[:n_ev]).cast("B")
        ev_buf[base + _EV_SLOT_YS_OFF : base + _EV_SLOT_YS_OFF + n2] = memoryview(ys_u16[:n_ev]).cast("B")
        ev_buf[base + _EV_SLOT_PB_OFF : base + _EV_SLOT_PB_OFF + n_ev] = memoryview(pb_u8[:n_ev]).cast("B")

    struct.pack_into("<i", ev_buf, base, int(msg_seq))
    struct.pack_into("<i", ev_buf, base + _EV_SLOT_COMMIT_OFF, int(msg_seq))
    struct.pack_into(_EV_HDR_FMT, ev_buf, 0, int(msg_seq), int(gen))


def _read_ev_ring_slot(ev_buf, expected_seq):
    slot = int(expected_seq) % _EV_RING_SLOTS
    base = _EV_HEADER_BYTES + slot * _EV_SLOT_STRIDE
    seq_start, gen, n_ev, _, dt, p1_raw, p2_raw, min_conf = struct.unpack_from(_EV_SLOT_HDR_FMT, ev_buf, base)
    if seq_start != expected_seq or n_ev < 0 or n_ev > _EV_MAX_EVENTS:
        return None

    if n_ev > 0:
        xs = np.frombuffer(ev_buf, dtype=np.uint16, count=n_ev, offset=base + _EV_SLOT_XS_OFF).copy()
        ys = np.frombuffer(ev_buf, dtype=np.uint16, count=n_ev, offset=base + _EV_SLOT_YS_OFF).copy()
        pb = np.frombuffer(ev_buf, dtype=np.uint8, count=n_ev, offset=base + _EV_SLOT_PB_OFF).copy()
    else:
        xs = np.empty(0, dtype=np.uint16)
        ys = np.empty(0, dtype=np.uint16)
        pb = np.empty(0, dtype=np.uint8)

    seq_commit = struct.unpack_from("<i", ev_buf, base + _EV_SLOT_COMMIT_OFF)[0]
    seq_after = struct.unpack_from("<i", ev_buf, base)[0]
    if seq_commit != expected_seq or seq_after != expected_seq:
        return None
    return gen, expected_seq, dt, p1_raw, p2_raw, min_conf, xs, ys, pb


def _parent_pipe_alive(recv_conn, timeout=0.0):
    try:
        if recv_conn.poll(timeout):
            try:
                data = recv_conn.recv_bytes()
                if not data:
                    return False
            except (EOFError, BrokenPipeError, OSError):
                return False
        return True
    except (EOFError, BrokenPipeError, OSError):
        return False


def _write_shm_outputs(
    shm_buf,
    slot_state,
    generation,
    raw_skeletons,
    refined_skeletons,
    bboxes,
    preview_u8=None,
    worker_ready=1,
    ack_seq=0,
):
    next_slot = 1 - slot_state[0]
    offset = _SHM_SLOT_OFFSET[next_slot]
    count = min(len(refined_skeletons), _MAX_SHM_SKELS)
    arr = np.frombuffer(shm_buf, dtype=np.float32, count=_MAX_SHM_SKELS * _FLOATS_PER_SKEL, offset=offset)
    arr.fill(0.0)

    raw_by_pid = {int(s[0]): s for s in raw_skeletons}
    bbox_by_pid = {int(b[0]): b for b in bboxes}

    for i in range(count):
        pid, ref_j, ref_c, torso_h = refined_skeletons[i]
        pid_i = int(pid)
        raw_entry = raw_by_pid.get(pid_i)
        raw_j = raw_entry[1] if raw_entry is not None else ref_j
        raw_c = raw_entry[2] if raw_entry is not None else ref_c
        bb = bbox_by_pid.get(pid_i)

        base = i * _FLOATS_PER_SKEL
        arr[base] = float(pid_i)
        arr[base + 1] = float(torso_h)
        if bb is not None:
            arr[base + 2] = float(bb[1])
            arr[base + 3] = float(bb[2])
            arr[base + 4] = float(bb[3])
            arr[base + 5] = float(bb[4])
            arr[base + 6] = float(bb[5])
        ref_off = base + 7
        raw_off = ref_off + 39
        for j in range(13):
            arr[ref_off + j * 3] = float(ref_j[j, 0])
            arr[ref_off + j * 3 + 1] = float(ref_j[j, 1])
            arr[ref_off + j * 3 + 2] = float(ref_c[j])
            arr[raw_off + j * 3] = float(raw_j[j, 0])
            arr[raw_off + j * 3 + 1] = float(raw_j[j, 1])
            arr[raw_off + j * 3 + 2] = float(raw_c[j])

    pw, ph = 0, 0
    if preview_u8 is not None and preview_u8.size > 0:
        ph, pw = int(preview_u8.shape[0]), int(preview_u8.shape[1])
        if pw > _PREVIEW_MAX_W or ph > _PREVIEW_MAX_H:
            preview_u8 = cv2.resize(preview_u8, (_PREVIEW_MAX_W, _PREVIEW_MAX_H), interpolation=cv2.INTER_AREA)
            ph, pw = int(preview_u8.shape[0]), int(preview_u8.shape[1])
        p_bytes = ph * pw
        p_off = offset + _SHM_PREVIEW_REL_OFF
        shm_buf[p_off : p_off + p_bytes] = memoryview(np.ascontiguousarray(preview_u8, dtype=np.uint8)).cast("B")

    slot_state[0] = next_slot
    slot_state[1] += 1
    struct.pack_into(
        _SHM_HEADER_FMT,
        shm_buf,
        0,
        next_slot,
        int(generation),
        int(count),
        slot_state[1],
        int(worker_ready),
        int(ack_seq),
        int(pw),
        int(ph),
    )


def _pose_worker_main(
    shm_name,
    ev_shm_name,
    recv_conn,
    width,
    height,
    ckpt_path,
    min_conf,
    duel_mode,
    device_pref,
):
    """Dedicated OS process for E2VID+ + YOLO26l-pose + MultiPersonPoseTracker."""
    shm = None
    ev_shm = None
    try:
        shm = shared_memory.SharedMemory(name=shm_name)
        ev_shm = shared_memory.SharedMemory(name=ev_shm_name)
        cpu_cnt = os.cpu_count() or 4
        worker_threads = max(2, min(4, cpu_cnt // 2))
        pipeline = EventPosePipeline(
            width=width,
            height=height,
            pose_model_path=ckpt_path,
            e2vid_ckpt=DEFAULT_E2VID_CKPT,
            firenet_ckpt=DEFAULT_FIRENET_CKPT,
            min_conf=min_conf,
            duel_mode=duel_mode,
            device_pref=device_pref,
            cpu_threads=worker_threads,
        )

        slot_state = [0, 0]
        local_gen = -1
        last_ack = 0
        struct.pack_into("<2i", shm.buf, 16, 1, 0)

        while True:
            write_seq, _ = struct.unpack_from(_EV_HDR_FMT, ev_shm.buf, 0)
            if write_seq <= last_ack:
                if not _parent_pipe_alive(recv_conn, timeout=0.002):
                    break
                continue

            if not _parent_pipe_alive(recv_conn, timeout=0.0):
                break

            start_seq = max(last_ack + 1, write_seq - (_EV_RING_SLOTS - 3))
            items = []
            for seq_i in range(start_seq, write_seq + 1):
                item = _read_ev_ring_slot(ev_shm.buf, seq_i)
                if item is not None:
                    items.append(item)
                    last_ack = max(last_ack, item[1])

            if write_seq > last_ack:
                last_ack = write_seq
            struct.pack_into("<2i", shm.buf, 16, 1, last_ack)

            if not items:
                continue

            latest_gen = local_gen
            dt_accum = 0.0
            last_duel_hint = None
            ran_pose = False

            for idx_it, (gen, msg_seq, dt_s, p1_raw, p2_raw, mc, xs, ys, pb) in enumerate(items):
                if gen != local_gen:
                    pipeline.reset()
                    local_gen = gen
                    dt_accum = 0.0
                    _write_shm_outputs(shm.buf, slot_state, local_gen, [], [], [], None, worker_ready=1, ack_seq=last_ack)

                pipeline.set_min_conf(mc)
                latest_gen = gen
                dt_accum += float(np.clip(dt_s, 0.004, 0.080))
                if p1_raw >= 0.0 or p2_raw >= 0.0:
                    last_duel_hint = (p1_raw, p2_raw)

                is_last = (idx_it == len(items) - 1)
                if not is_last:
                    # Update E2VID+ on every intermediate slice so zero motion is ever lost!
                    pipeline.step_packed(xs, ys, pb, dt=dt_s, duel_anchors_raw=last_duel_hint, run_pose=False)
                else:
                    try:
                        # Update E2VID+ for final slice and run pose+tracking once with accumulated dt
                        pipeline.recon.update_packed(xs, ys, pb, dt=dt_s)
                        dets = pipeline.detector.detect_from_reconstructor(pipeline.recon, conf_low=0.26)
                        raw_s, ref_s, bboxes = pipeline.tracker.update(
                            dets, pipeline.recon, dt=dt_accum, duel_anchors_raw=last_duel_hint
                        )
                        pipeline.last_raw = raw_s
                        pipeline.last_refined = ref_s
                        pipeline.last_bboxes = bboxes
                        ran_pose = True
                    except Exception as exc:
                        print(f"[EventPoseWorker] Inference error: {exc}", flush=True)
                        traceback.print_exc()

            if ran_pose:
                prev_u8 = pipeline.recon.get_preview_u8() if pipeline.recon.has_valid_frame else None
                _write_shm_outputs(
                    shm.buf,
                    slot_state,
                    latest_gen,
                    pipeline.last_raw,
                    pipeline.last_refined,
                    pipeline.last_bboxes,
                    preview_u8=prev_u8,
                    worker_ready=1,
                    ack_seq=last_ack,
                )
    except Exception as exc:
        print(f"[EventPoseWorker] Worker crashed: {exc}", flush=True)
        traceback.print_exc()
        if shm is not None:
            try:
                struct.pack_into("<i", shm.buf, 16, -1)
            except Exception:
                pass
    finally:
        try:
            recv_conn.close()
        except Exception:
            pass
        if ev_shm is not None:
            try:
                ev_shm.close()
            except Exception:
                pass
        if shm is not None:
            try:
                shm.close()
            except Exception:
                pass


class MoveEnetAdapter:
    """Drop-in multi-person event-camera skeleton tracker powered by E2VID+ & YOLO26l-pose.

    Preserves the full MoveEnetAdapter interface used by event_stream_server.py and debug_tracking.py
    while replacing single-person MoveEnet with true multi-person neural pose detection, Hungarian
    OKS+IoU identity tracking, foreground event-activity gating (zero false positives on empty scenes),
    and per-keypoint One-Euro smoothing.
    """

    def __init__(
        self,
        width,
        height,
        ckpt_path=DEFAULT_CKPT_PATH,
        min_speed=155.0,
        min_conf=0.30,
        duel_mode=False,
        wrist_indices=(7, 8),
        eros_kernel=7,
        gauss_kernel=5,
        async_mode=False,
    ):
        self.width = int(width)
        self.height = int(height)
        self.min_speed = float(min_speed)
        self.min_conf = float(min_conf)
        self.duel_mode = bool(duel_mode)
        self.wrist_indices = tuple(wrist_indices)
        self.async_mode = bool(async_mode)
        self.ckpt_path = resolve_checkpoint_path(ckpt_path)
        self.device_pref = os.environ.get("EVENTSLASH_MOVENET_DEVICE", "auto").strip().lower() or "auto"

        self.prev_wrists = {}
        self.frame_idx = 0
        self.last_skeletons = []      # Raw per-frame neural skeletons: [(pid, joints[13,2], confs[13], torso_h), ...]
        self.refined_skeletons = []   # Smooth temporally tracked skeletons: same tuple layout
        self.last_bboxes = []         # Detected person boxes in RAW coords: [(pid, x1, y1, x2, y2, score), ...]
        self.last_e2vid_preview = None
        self._generation = 0

        # Multiprocessing worker state (async_mode=True)
        self._shm = None
        self._ev_shm = None
        self._send_conn = None
        self._proc = None
        self._last_shm_seq = -1
        self._sent_seq = 0
        self._worker_failed_logged = False
        self._duel_hint_raw = (-1.0, -1.0)

        # In-process pipeline (sync --tracker movenet mode)
        self._pipeline = None

        if self.async_mode:
            self.start_async()
        else:
            self._pipeline = EventPosePipeline(
                width=self.width,
                height=self.height,
                pose_model_path=self.ckpt_path,
                e2vid_ckpt=DEFAULT_E2VID_CKPT,
                firenet_ckpt=DEFAULT_FIRENET_CKPT,
                min_conf=self.min_conf,
                duel_mode=self.duel_mode,
                device_pref=self.device_pref,
                cpu_threads=max(2, min(6, (os.cpu_count() or 4) // 2)),
            )

    @property
    def draw_conf_off(self):
        return float(max(0.16, min(0.32, self.min_conf * 0.72)))

    def start_async(self):
        if self._proc is not None and self._proc.is_alive():
            return
        ctx = mp.get_context("spawn")
        self._shm = shared_memory.SharedMemory(create=True, size=_SHM_TOTAL_BYTES)
        struct.pack_into(_SHM_HEADER_FMT, self._shm.buf, 0, 0, self._generation, 0, 0, 0, 0, 0, 0)
        self._ev_shm = shared_memory.SharedMemory(create=True, size=_EV_SHM_TOTAL_BYTES)
        struct.pack_into(_EV_HDR_FMT, self._ev_shm.buf, 0, 0, self._generation)
        recv_conn, send_conn = ctx.Pipe(duplex=False)
        self._send_conn = send_conn
        self._sent_seq = 0
        self._worker_failed_logged = False
        self._proc = ctx.Process(
            target=_pose_worker_main,
            args=(
                self._shm.name,
                self._ev_shm.name,
                recv_conn,
                self.width,
                self.height,
                self.ckpt_path,
                self.min_conf,
                self.duel_mode,
                self.device_pref,
            ),
            name="EventPoseProcess",
            daemon=True,
        )
        self._proc.start()
        recv_conn.close()

    def stop(self):
        if self._send_conn is not None:
            try:
                self._send_conn.close()
            except Exception:
                pass
            self._send_conn = None

        if self._proc is not None:
            try:
                self._proc.join(timeout=2.0)
                if self._proc.is_alive():
                    self._proc.terminate()
                    self._proc.join(timeout=0.5)
            except Exception:
                pass
            self._proc = None

        if self._ev_shm is not None:
            try:
                self._ev_shm.close()
            except Exception:
                pass
            try:
                self._ev_shm.unlink()
            except Exception:
                pass
            self._ev_shm = None

        if self._shm is not None:
            try:
                self._shm.close()
            except Exception:
                pass
            try:
                self._shm.unlink()
            except Exception:
                pass
            self._shm = None

    def reset(self):
        self._generation += 1
        self._last_shm_seq = -1
        self.last_skeletons = []
        self.refined_skeletons = []
        self.last_bboxes = []
        self.last_e2vid_preview = None
        self.prev_wrists.clear()
        self.frame_idx = 0
        self._duel_hint_raw = (-1.0, -1.0)
        if self._pipeline is not None:
            self._pipeline.reset()
        if self._shm is not None:
            _, _, _, _, ready, ack, _, _ = struct.unpack_from(_SHM_HEADER_FMT, self._shm.buf, 0)
            struct.pack_into(_SHM_HEADER_FMT, self._shm.buf, 0, 0, self._generation, 0, 0, ready, ack, 0, 0)

    def _poll_shm(self):
        if self._shm is None:
            return
        active_slot, gen, count, seq, _, _, pw, ph = struct.unpack_from(_SHM_HEADER_FMT, self._shm.buf, 0)
        if gen != self._generation:
            self.last_skeletons = []
            self.refined_skeletons = []
            self.last_bboxes = []
            self.last_e2vid_preview = None
            return
        if seq == self._last_shm_seq:
            return

        self._last_shm_seq = seq
        count = max(0, min(count, _MAX_SHM_SKELS))
        slot_idx = 1 if active_slot == 1 else 0
        offset = _SHM_SLOT_OFFSET[slot_idx]

        if pw > 0 and ph > 0 and pw <= _PREVIEW_MAX_W and ph <= _PREVIEW_MAX_H:
            p_off = offset + _SHM_PREVIEW_REL_OFF
            self.last_e2vid_preview = np.frombuffer(
                self._shm.buf, dtype=np.uint8, count=pw * ph, offset=p_off
            ).reshape(ph, pw).copy()
        else:
            self.last_e2vid_preview = None

        if count == 0:
            self.last_skeletons = []
            self.refined_skeletons = []
            self.last_bboxes = []
            return

        arr = np.frombuffer(self._shm.buf, dtype=np.float32, count=count * _FLOATS_PER_SKEL, offset=offset)
        raw_skels = []
        ref_skels = []
        bboxes = []
        for i in range(count):
            base = i * _FLOATS_PER_SKEL
            pid = int(round(float(arr[base])))
            torso_h = float(arr[base + 1])
            if torso_h < 20.0:
                torso_h = float(self.height) * 0.28
            bx1, by1, bx2, by2, bscore = (
                float(arr[base + 2]),
                float(arr[base + 3]),
                float(arr[base + 4]),
                float(arr[base + 5]),
                float(arr[base + 6]),
            )
            ref_data = arr[base + 7 : base + 46].reshape(13, 3)
            raw_data = arr[base + 46 : base + 85].reshape(13, 3)
            ref_skels.append((pid, ref_data[:, :2].copy(), ref_data[:, 2].copy(), torso_h))
            raw_skels.append((pid, raw_data[:, :2].copy(), raw_data[:, 2].copy(), torso_h))
            bboxes.append((pid, bx1, by1, bx2, by2, bscore))

        self.last_skeletons = raw_skels
        self.refined_skeletons = ref_skels
        self.last_bboxes = bboxes

    def compute_rois(
        self,
        torso_x_raw=None,
        p1_x_mir=None,
        p2_x_mir=None,
        p1_has_body=True,
        p2_has_body=True,
        body_anchors_raw=None,
    ):
        """Record optional 1v1 Duel anchor hints and return currently detected person ROIs for debug overlay.

        Unlike legacy MoveEnet, pose detection runs full-frame natively (0..N people) and never forces
        a fake ROI on an empty frame!
        """
        w = float(self.width)
        if self.duel_mode and p1_x_mir is not None and p2_x_mir is not None:
            self._duel_hint_raw = (
                float(np.clip(w - float(p1_x_mir), 0.0, w)),
                float(np.clip(w - float(p2_x_mir), 0.0, w)),
            )
        else:
            self._duel_hint_raw = (-1.0, -1.0)

        # Return real detected person boxes in legacy tuple layout (pid, x0, x1, anchor_raw_x, opp_raw_x)
        if self.async_mode:
            self._poll_shm()
        rois_out = []
        for pid, x1, _, x2, _, _ in self.last_bboxes:
            cx = 0.5 * (x1 + x2)
            rois_out.append((int(pid), int(round(x1)), int(round(x2)), float(cx), -1.0))
        return rois_out

    def get_worker_state(self):
        if not self.async_mode:
            return 1 if self._pipeline is not None else -1
        if self._shm is None or self._proc is None:
            return -1
        state = struct.unpack_from("<i", self._shm.buf, 16)[0]
        if state < 0 or not self._proc.is_alive():
            return -1
        return int(state)

    def wait_until_ready(self, timeout=20.0):
        """Block briefly until the background GPU/CPU pose worker finishes warming up."""
        if not self.async_mode:
            return self._pipeline is not None
        t0 = time.perf_counter()
        while True:
            st = self.get_worker_state()
            if st == 1:
                return True
            if st < 0:
                return False
            if (time.perf_counter() - t0) >= float(timeout):
                return False
            time.sleep(0.05)

    def submit_async(self, events, rois=None, dt=0.016666):
        """Non-blocking lock-free SharedMemory ring handoff of denoised events."""
        if not self.async_mode or self._ev_shm is None or self._shm is None:
            return
        w_state = self.get_worker_state()
        if w_state < 0:
            if not self._worker_failed_logged:
                self._worker_failed_logged = True
                ec = self._proc.exitcode if self._proc is not None else None
                print(
                    f"[EventPoseAdapter] WARNING: Pose worker stopped unexpectedly (exitcode={ec}). "
                    f"Continuing hand tracking without skeleton overlay.",
                    flush=True,
                )
            return

        if events is not None and int(events.size) > 0:
            n_ev = int(events.size)
            if n_ev > _EV_MAX_EVENTS:
                step = (n_ev + _EV_MAX_EVENTS - 1) // _EV_MAX_EVENTS
                sub = events[::step]
                xs, ys, pb = EventPosePipeline.pack_events(sub)
            else:
                xs, ys, pb = EventPosePipeline.pack_events(events)
        else:
            xs = np.empty(0, dtype=np.uint16)
            ys = np.empty(0, dtype=np.uint16)
            pb = np.empty(0, dtype=np.uint8)

        self._sent_seq += 1
        _write_ev_ring_slot(
            self._ev_shm.buf,
            self._generation,
            self._sent_seq,
            dt,
            self._duel_hint_raw[0],
            self._duel_hint_raw[1],
            self.min_conf,
            xs,
            ys,
            pb,
        )

    def detect(self, events, dt, rois=None):
        """Synchronous pose detection (used when --tracker movenet is selected)."""
        if self._pipeline is None:
            return []
        self.frame_idx += 1
        self._pipeline.set_min_conf(self.min_conf)
        duel_hint = self._duel_hint_raw if self.duel_mode else None
        raw_s, ref_s, bboxes = self._pipeline.step_events(events, dt=dt, duel_anchors_raw=duel_hint)
        self.last_skeletons = raw_s
        self.refined_skeletons = ref_s
        self.last_bboxes = bboxes
        self.last_e2vid_preview = (
            self._pipeline.recon.get_preview_u8() if self._pipeline.recon.has_valid_frame else None
        )

        clusters = []
        w_f = float(self.width)
        h_f = float(self.height)
        w_conf = max(0.22, self.min_conf * 0.85)

        for player_id, joints, confs, _ in ref_s:
            for joint_idx in self.wrist_indices:
                if joint_idx >= joints.shape[0]:
                    continue
                conf = float(confs[joint_idx])
                key = (player_id, joint_idx)
                if conf < w_conf:
                    self.prev_wrists.pop(key, None)
                    continue

                px = float(joints[joint_idx, 0])
                py = float(joints[joint_idx, 1])

                prev = self.prev_wrists.get(key)
                if prev is not None and (self.frame_idx - prev[4]) <= 3:
                    eff_dt = max(dt * (self.frame_idx - prev[4]), 1e-4)
                    raw_vx = (px - prev[0]) / eff_dt
                    raw_vy = (py - prev[1]) / eff_dt
                    vx = 0.35 * prev[2] + 0.65 * raw_vx
                    vy = 0.35 * prev[3] + 0.65 * raw_vy
                else:
                    vx = 0.0
                    vy = 0.0

                self.prev_wrists[key] = (px, py, vx, vy, self.frame_idx)
                speed = float(np.hypot(vx, vy))
                if speed < self.min_speed:
                    continue

                u = float(np.clip(1.0 - (px / w_f), 0.0, 1.0))
                v = float(np.clip(1.0 - (py / h_f), 0.0, 1.0))
                vu = float(-vx / w_f)
                vv = float(-vy / h_f)
                intensity = float(np.clip(conf * (speed / 260.0), 0.25, 1.0))
                clusters.append((u, v, vu, vv, intensity, int(player_id)))

        clusters.sort(key=lambda item: (item[5], item[0]))
        return clusters

    def get_raw_skeletons(self):
        """Return latest raw unsmoothed neural poses [(pid, joints_raw, confs, torso_h), ...]."""
        if self.async_mode:
            self._poll_shm()
        return self.last_skeletons

    def update_and_draw(
        self,
        mirrored_frame,
        clusters=(),
        cell_fill_raw=None,
        occupied_raw_xs=(),
        dt=0.016666,
    ):
        """Poll latest tracked skeletons and render cleanly onto mirrored RGB frame."""
        if self.async_mode:
            self._poll_shm()
        if self.refined_skeletons:
            self._render_skeletons(mirrored_frame, self.refined_skeletons)

    def draw_debug(self, mirrored_frame):
        if self.async_mode:
            self._poll_shm()
        if self.refined_skeletons:
            self._render_skeletons(mirrored_frame, self.refined_skeletons)

    def _render_skeletons(self, mirrored_frame, skeletons):
        """Render clean, crisp multi-person skeletons onto the mirrored RGB frame."""
        w, h = self.width, self.height
        scale = max(1.0, float(w) / 640.0)
        line_thick = max(2, int(round(2.6 * scale)))
        outline_thick = line_thick + 2
        joint_rad = max(3, int(round(3.4 * scale)))
        th = self.draw_conf_off

        for item in skeletons:
            player_id, joints, confs = int(item[0]), item[1], item[2]
            torso_h = float(item[3]) if len(item) >= 4 else float(h) * 0.28

            if self.duel_mode:
                bone_col = (255, 138, 36) if player_id == 2 else (0, 232, 255)
            else:
                bone_col = _SOLO_PALETTE_RGB[player_id % len(_SOLO_PALETTE_RGB)]

            pts = []
            valid = []
            for j in range(joints.shape[0]):
                mx = int(np.clip(round((w - 1) - float(joints[j, 0])), 0, w - 1))
                py = int(np.clip(round(float(joints[j, 1])), 0, h - 1))
                pts.append((mx, py))
                valid.append(float(confs[j]) >= th)

            bones_to_draw = []
            active_joints = set()
            for a, b in SKELETON_BONES:
                if a < len(pts) and b < len(pts) and valid[a] and valid[b]:
                    max_l = torso_h * 1.48
                    if math.hypot(pts[a][0] - pts[b][0], pts[a][1] - pts[b][1]) <= max_l:
                        bones_to_draw.append((pts[a], pts[b]))
                        active_joints.add(a)
                        active_joints.add(b)

            # Neck connector from shoulder midpoint (1, 2) to head (0)
            if len(pts) > 2 and valid[0] and valid[1] and valid[2]:
                nx = (pts[1][0] + pts[2][0]) // 2
                ny = (pts[1][1] + pts[2][1]) // 2
                if math.hypot(pts[0][0] - nx, pts[0][1] - ny) <= torso_h * 1.05:
                    bones_to_draw.append(((nx, ny), pts[0]))
                    active_joints.add(0)
            elif len(pts) > 2 and valid[0] and (valid[1] or valid[2]):
                sh_i = 1 if valid[1] else 2
                if math.hypot(pts[0][0] - pts[sh_i][0], pts[0][1] - pts[sh_i][1]) <= torso_h * 1.15:
                    bones_to_draw.append((pts[sh_i], pts[0]))
                    active_joints.add(0)
                    active_joints.add(sh_i)

            if len(bones_to_draw) < 2:
                continue

            # Subtle dark halo makes skeletons razor-sharp against bright wood & white events
            for p0, p1 in bones_to_draw:
                cv2.line(mirrored_frame, p0, p1, (20, 18, 16), outline_thick, cv2.LINE_AA)
            for p0, p1 in bones_to_draw:
                cv2.line(mirrored_frame, p0, p1, bone_col, line_thick, cv2.LINE_AA)
            for j in active_joints:
                r = joint_rad + (1 if j == 0 else 0)
                cv2.circle(mirrored_frame, pts[j], r + 1, (20, 18, 16), -1, cv2.LINE_AA)
                cv2.circle(mirrored_frame, pts[j], r, (255, 255, 255) if j in (7, 8) else bone_col, -1, cv2.LINE_AA)
