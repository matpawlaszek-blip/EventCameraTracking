import math
import os
import struct
import time
import traceback
import multiprocessing as mp
from multiprocessing import shared_memory
import cv2
import numpy as np


DEFAULT_CKPT_PATH = "example/movenet/models/dhp19_frontcams_e88_valacc0.97142.pth"
FALLBACK_CKPT_PATHS = (
    "example/movenet/models/dhp19_frontcams_e88_valacc0.97142.pth",
    "example/movenet/models/e97_valacc0.81209.pth",
    "models/e97_valacc0.81209.pth",
)

# hpe-core keypoint order:
# 0: head, 1: shoulderR, 2: shoulderL, 3: elbowR, 4: elbowL,
# 5: hipL, 6: hipR, 7: handR, 8: handL, 9: kneeR, 10: kneeL, 11: footR, 12: footL
SKELETON_BONES = (
    (1, 2),   # shoulderR - shoulderL
    (1, 3),   # shoulderR - elbowR
    (3, 7),   # elbowR - handR
    (2, 4),   # shoulderL - elbowL
    (4, 8),   # elbowL - handL
    (1, 6),   # shoulderR - hipR
    (2, 5),   # shoulderL - hipL
    (5, 6),   # hipL - hipR
    (6, 9),   # hipR - kneeR
    (9, 11),  # kneeR - footR
    (5, 10),  # hipL - kneeL
    (10, 12), # kneeL - footL
)

# Double-buffered SharedMemory layout for zero-copy, zero-GIL worker -> main handoff:
# Header (24 bytes): <6i = (active_slot, generation, n_skeletons, seq, worker_state, ack_seq)
# worker_state: 0 = starting, 1 = ready, -1 = failed/crashed
# Each slot (960 bytes, fits up to 4 skeletons * (player_id + torso_h + 13*3 floats = 41 floats = 164 bytes) = 656 bytes)
_SHM_HEADER_FMT = "<6i"
_SHM_SLOT_OFFSET = (64, 1024)
_SHM_TOTAL_BYTES = 2048
_MAX_SHM_SKELS = 4
_FLOATS_PER_SKEL = 2 + 13 * 3  # player_id, torso_h, + 13 * (x, y, conf)

# Lock-free SharedMemory ring buffer for main -> worker event handoff (100% non-blocking on Windows!
# Avoids Windows multiprocessing.Pipe 8 KB kernel buffer deadlocks on live event-camera bursts.)
# Header (64 bytes): <2i = (write_seq, generation)
# Each slot (98304 bytes): <4i (seq_start, gen, n_rois, n_ev) + 4*<3i2f (80 B) + xs/ys uint16 + <i seq_commit
_EV_RING_SLOTS = 8
_EV_MAX_EVENTS = 24000
_EV_MAX_ROIS = 4
_EV_HDR_FMT = "<2i"
_EV_HEADER_BYTES = 64
_EV_SLOT_HDR_FMT = "<4i"
_EV_ROI_FMT = "<3i2f"
_EV_ROI_BYTES = 20
_EV_SLOT_DATA_OFF = 16 + _EV_MAX_ROIS * _EV_ROI_BYTES  # 96
_EV_SLOT_YS_OFF = _EV_SLOT_DATA_OFF + _EV_MAX_EVENTS * 2  # 48096
_EV_SLOT_COMMIT_OFF = 98300
_EV_SLOT_STRIDE = 98304
_EV_SHM_TOTAL_BYTES = _EV_HEADER_BYTES + _EV_RING_SLOTS * _EV_SLOT_STRIDE

# Direct MoveNet -> hpe-core keypoint permutation (removes heavy training-stack imports)
_MOVENET_TO_HPE_PERM = np.array([0, 2, 1, 4, 3, 7, 8, 6, 5, 10, 9, 12, 11], dtype=np.int32)

# Precomputed 48x48 grids for vectorized sub-pixel MoveNet decoding
_GRID_X = np.arange(48, dtype=np.float32)[None, None, None, :]
_GRID_Y = np.arange(48, dtype=np.float32)[None, None, :, None]
_GRID_X2 = np.arange(48, dtype=np.float32)[None, :]
_GRID_Y2 = np.arange(48, dtype=np.float32)[:, None]
_CENTER_WEIGHT_CACHE = None

# Precomputed vectorized sampling arrays for 2-bone analytical Arm IK
_IK_FRACS = np.array([-1.0, -0.74, -0.46, -0.16, 0.16, 0.46, 0.74, 1.0], dtype=np.float32)
_T6 = np.array([0.18, 0.34, 0.50, 0.66, 0.82, 0.96], dtype=np.float32)[None, :]


def _get_center_weight():
    global _CENTER_WEIGHT_CACHE
    if _CENTER_WEIGHT_CACHE is None:
        base_dir = os.path.dirname(os.path.abspath(__file__))
        cw_path = os.path.join(base_dir, "pycore", "moveenet", "data", "center_weight_origin.npy")
        if os.path.exists(cw_path):
            _CENTER_WEIGHT_CACHE = np.load(cw_path).astype(np.float32).reshape(48, 48)
        else:
            _CENTER_WEIGHT_CACHE = np.ones((48, 48), dtype=np.float32)
    return _CENTER_WEIGHT_CACHE


class OneEuro2D:
    """True One-Euro Filter (Casiez et al., CHI 2012) with dead-zone and step clamp.

    Low-pass filters velocity first so high-frequency heatmap jitter is rejected at rest
    while sustained arm swings and walking smoothly ramp cutoff for minimal lag.
    """

    def __init__(self, min_cutoff=0.72, beta=0.020, d_cutoff=1.1, max_step=20.0, deadzone=2.0):
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self.max_step = float(max_step)
        self.deadzone = float(deadzone)
        self.x = None
        self.y = None
        self.dx = 0.0
        self.dy = 0.0

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2.0 * math.pi * max(cutoff, 1e-4))
        return 1.0 / (1.0 + tau / max(dt, 1e-4))

    def reset(self, x, y):
        self.x = float(x)
        self.y = float(y)
        self.dx = 0.0
        self.dy = 0.0

    def filter(self, nx, ny, dt):
        if self.x is None:
            self.reset(nx, ny)
            return self.x, self.y
        dt = max(float(dt), 1e-3)
        ex = float(nx) - self.x
        ey = float(ny) - self.y
        dist = math.hypot(ex, ey)

        # Dead-zone kills tiny 1-2px shimmer when standing still
        cur_speed = math.hypot(self.dx, self.dy)
        if dist < self.deadzone and cur_speed < 38.0:
            self.dx *= 0.65
            self.dy *= 0.65
            return self.x, self.y

        # Per-frame step clamp prevents any residual CNN glitch from teleporting limbs
        if dist > self.max_step:
            sc = self.max_step / dist
            tx = self.x + ex * sc
            ty = self.y + ey * sc
        else:
            tx = float(nx)
            ty = float(ny)

        raw_dx = (tx - self.x) / dt
        raw_dy = (ty - self.y) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        self.dx = a_d * raw_dx + (1.0 - a_d) * self.dx
        self.dy = a_d * raw_dy + (1.0 - a_d) * self.dy
        speed = math.hypot(self.dx, self.dy)
        cutoff = self.min_cutoff + self.beta * speed
        a = self._alpha(cutoff, dt)
        self.x = a * tx + (1.0 - a) * self.x
        self.y = a * ty + (1.0 - a) * self.y
        return self.x, self.y


class ErosSurface:
    """Pure NumPy/OpenCV sub-sliced EROS operating at DHP19-matched resolution (~320x240)."""

    def __init__(self, width, height, kernel_size=7, decay_base=0.30, n_sub=6):
        self.orig_width = int(width)
        self.orig_height = int(height)
        self.scale_div = max(1, int(round(self.orig_height / 240.0)))
        self.width = max(64, self.orig_width // self.scale_div)
        self.height = max(64, self.orig_height // self.scale_div)
        self.kernel_size = int(kernel_size) | 1
        self.n_sub = max(1, int(n_sub))
        odecay = float(decay_base) ** (1.0 / float(self.kernel_size))
        max_cnt = self.kernel_size * self.kernel_size
        self._decay_lut = (np.float32(odecay) ** np.arange(max_cnt + 1, dtype=np.float32))
        self.surface = np.zeros((self.height, self.width), dtype=np.float32)
        self._hit_buf = np.zeros((self.height, self.width), dtype=np.uint8)
        self._decay_buf = np.empty((self.height, self.width), dtype=np.float32)

    def reset(self):
        self.surface.fill(0.0)

    def update_xy(self, xs, ys, persistence_decay=0.995, occ_boxes_cam=None):
        if occ_boxes_cam is not None:
            # 2D Torso-Box persistence: keeps stationary bodies crisp for 90s+ while clearing
            # vacated arm wakes & background dust in ~0.2s.
            self._decay_buf.fill(0.945)
            ew, eh = self.width, self.height
            sx = float(ew) / float(self.orig_width)
            sy = float(eh) / float(self.orig_height)
            for cx_cam, top_y_cam, hw_cam in occ_boxes_cam:
                x0 = max(0, int((cx_cam - hw_cam) * sx))
                x1 = min(ew, int((cx_cam + hw_cam) * sx) + 1)
                y0 = max(0, int(top_y_cam * sy))
                self._decay_buf[y0:eh, x0:x1] = 0.99975
            self.surface *= self._decay_buf
        elif persistence_decay < 1.0:
            self.surface *= np.float32(persistence_decay)

        n = int(xs.size)
        if n > 0:
            w, h = self.width, self.height
            div = self.scale_div
            if div == 2:
                sxs = xs >> 1
                sys_ = ys >> 1
            elif div == 1:
                sxs = xs
                sys_ = ys
            else:
                sxs = xs // div
                sys_ = ys // div

            k = self.kernel_size
            lut = self._decay_lut
            max_idx = lut.shape[0] - 1
            n_sub = self.n_sub if n >= 600 else (3 if n >= 150 else 1)
            step = (n + n_sub - 1) // n_sub

            for start in range(0, n, step):
                cx = sxs[start : start + step]
                cy = sys_[start : start + step]
                valid = (cx >= 0) & (cx < w) & (cy >= 0) & (cy < h)
                if not np.all(valid):
                    cx = cx[valid]
                    cy = cy[valid]
                    if cx.size == 0:
                        continue

                self._hit_buf.fill(0)
                self._hit_buf[cy, cx] = 1
                cnt = cv2.boxFilter(self._hit_buf, ddepth=cv2.CV_16U, ksize=(k, k), normalize=False)
                if cnt.max() > max_idx:
                    np.minimum(cnt, max_idx, out=cnt)
                self.surface *= lut[cnt]
                self.surface[cy, cx] = 255.0

        return np.clip(self.surface, 0.0, 255.0).astype(np.uint8)

    def update(self, events, persistence_decay=0.995, occ_boxes_cam=None):
        if events.size == 0:
            return self.update_xy(
                np.empty(0, dtype=np.uint16),
                np.empty(0, dtype=np.uint16),
                persistence_decay=persistence_decay,
                occ_boxes_cam=occ_boxes_cam,
            )
        return self.update_xy(
            events["x"], events["y"], persistence_decay=persistence_decay, occ_boxes_cam=occ_boxes_cam
        )


def resolve_checkpoint_path(ckpt_path):
    base_dir = os.path.dirname(os.path.abspath(__file__))
    candidates = []
    if ckpt_path:
        candidates.append(ckpt_path)
    for fb in FALLBACK_CKPT_PATHS:
        if fb not in candidates:
            candidates.append(fb)

    for cand in candidates:
        if os.path.isabs(cand) and os.path.exists(cand):
            return cand
        if os.path.exists(cand):
            return os.path.abspath(cand)
        rel_to_pkg = os.path.join(base_dir, cand)
        if os.path.exists(rel_to_pkg):
            return os.path.abspath(rel_to_pkg)

    raise FileNotFoundError(
        f"MoveEnet checkpoint not found (tried: {', '.join(candidates)})"
    )


class _MoveEnetCore:
    """TorchScript-optimized MoveEnet inference + 5-pillar kinematic stabilizer.

    Stabilization pillars:
    1. Prior-guided torso-center decoding + temporal 48x48 heatmap EMA + sub-pixel 3x3 refinement
    2. Smooth gain control + vertical silhouette body-presence gate (no lone-hand fake bodies)
    3. EROS spatial support gate + 1v1 opponent-territory core guard (no empty-space limbs)
    4. Anatomical kinematics (torso scale, L/R shoulder swap guard, downward leg bounds, arm chain limits)
    5. 1-frame teleport rejection + clamped One-Euro Filter + anti-blink presence hysteresis
    """

    def __init__(
        self,
        width,
        height,
        ckpt_path,
        min_conf=0.22,
        duel_mode=False,
        wrist_indices=(7, 8),
        eros_kernel=7,
        gauss_kernel=5,
        bottom_pad_frac=0.40,
        target_aspect=1.333,
        cpu_threads=2,
    ):
        self.width = int(width)
        self.height = int(height)
        self.cam_scale = max(1.0, min(float(self.width) / 640.0, float(self.height) / 480.0))
        self.min_conf = float(min_conf)
        self.draw_conf_on = float(min(0.26, max(0.20, min_conf * 1.08)))
        self.draw_conf_off = float(min(0.16, max(0.12, min_conf * 0.64)))
        self.duel_mode = bool(duel_mode)
        self.wrist_indices = tuple(wrist_indices)
        self.gauss_kernel = int(gauss_kernel) | 1
        self.bottom_pad_frac = float(bottom_pad_frac)
        self.target_aspect = float(target_aspect)

        import importlib.util
        import torch

        def _import_movenet_cls():
            mod_path = os.path.join(
                os.path.dirname(os.path.abspath(__file__)),
                "pycore", "moveenet", "models", "movenet_mobilenetv2.py",
            )
            spec = importlib.util.spec_from_file_location("_movenet_mobilenetv2_direct", mod_path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod.MoveNet

        MoveNet = _import_movenet_cls()

        self.ckpt_path = resolve_checkpoint_path(ckpt_path)
        self.img_size = 192
        self.num_classes = 13
        self._torch = torch
        self._movenet_to_hpecore = lambda pose: pose[_MOVENET_TO_HPE_PERM, :]

        # Default to deterministic CPU + TorchScript (~9ms 1P / ~12ms 2P) so cross-PC NVIDIA
        # drivers, CUDA JIT stalls, or Unity URP VRAM contention can never hang or crash tracking.
        # Opt-in GPU via EVENTSLASH_MOVENET_DEVICE=cuda (with automatic CPU fallback on error).
        req_dev = os.environ.get("EVENTSLASH_MOVENET_DEVICE", "cpu").strip().lower()
        use_cuda = (req_dev in ("cuda", "gpu", "auto")) and torch.cuda.is_available()

        def _load_raw_model(device):
            m = MoveNet(num_classes=self.num_classes, width_mult=1.0, mode="train")
            try:
                state_dict = torch.load(self.ckpt_path, map_location=device, weights_only=False)
            except TypeError:
                state_dict = torch.load(self.ckpt_path, map_location=device)
            m.load_state_dict(state_dict)
            m.to(device)
            m.eval()
            return m

        class _TupleWrap(torch.nn.Module):
            def __init__(self, m):
                super().__init__()
                self.m = m

            def forward(self, x):
                h1, h2, h3, h4 = self.m(x)
                return h1, h2, h3, h4

        engine_lbl = "PyTorch-eager"
        raw_model = None
        if use_cuda:
            try:
                self.device = torch.device("cuda")
                raw_model = _load_raw_model(self.device)
                # Warm up with the actual max batch size (1 or 2) in eager mode; skip
                # optimize_for_inference on CUDA to avoid cuDNN/NNC stalls or batch-size locks.
                with torch.no_grad():
                    wb = 2 if self.duel_mode else 1
                    _ = raw_model(torch.zeros(wb, 3, self.img_size, self.img_size, device=self.device))
                    torch.cuda.synchronize()
                self.model = raw_model
                engine_lbl = "CUDA-eager"
            except Exception as cuda_exc:
                print(
                    f"[MoveEnetCore] CUDA init/warmup failed ({cuda_exc}); falling back to CPU.",
                    flush=True,
                )
                use_cuda = False
                raw_model = None

        if not use_cuda:
            torch.set_num_threads(max(1, int(cpu_threads)))
            try:
                torch.set_num_interop_threads(1)
            except RuntimeError:
                pass
            self.device = torch.device("cpu")
            raw_model = _load_raw_model(self.device)
            try:
                wrap = _TupleWrap(raw_model).eval()
                with torch.no_grad():
                    dummy = torch.zeros(1, 3, self.img_size, self.img_size, device=self.device)
                    traced = torch.jit.trace(wrap, dummy)
                    self.model = torch.jit.optimize_for_inference(traced)
                engine_lbl = "TorchScript-opt"
            except Exception as exc:
                print(f"[MoveEnetCore] TorchScript opt skipped ({exc}); using eager PyTorch.", flush=True)
                self.model = raw_model
                engine_lbl = "PyTorch-eager"

        self.eros = ErosSurface(self.width, self.height, kernel_size=eros_kernel, decay_base=0.30, n_sub=6)
        self.cw_origin = _get_center_weight()
        # MoveNet raw joint order: 0:head, 1:lsh, 2:rsh, 3:lelb, 4:relb, 5:lwri, 6:rwri, 7:lhip, 8:rhip, 9:lknee, 10:rknee, 11:lank, 12:rank
        self._hm_betas = np.array(
            [0.44, 0.44, 0.44, 0.62, 0.62, 0.78, 0.78, 0.44, 0.44, 0.45, 0.45, 0.45, 0.45],
            dtype=np.float32,
        )[:, None, None]
        self._player_state = {}
        self._eros_hold = {}

        print(
            f"[MoveEnetAdapter] Loaded '{os.path.basename(self.ckpt_path)}' ({engine_lbl}, {self.device}) "
            f"eros={self.eros.width}x{self.eros.height} -> cam={self.width}x{self.height}, duel={self.duel_mode}",
            flush=True,
        )

    def reset(self):
        self.eros.reset()
        self._player_state.clear()
        self._eros_hold.clear()

    def get_eros_persistence_boxes(self, rois_with_anchor, xs_ev=None):
        """Compute active 2D Head+Torso+Legs persistence boxes [(cx, top_y, hw), ...] for EROS."""
        boxes = []
        is_multi = self.duel_mode or (len(rois_with_anchor) >= 2)
        arm_hw = float(self.width) * (0.20 if is_multi else 0.28)
        fb_hw = float(self.width) * (0.095 if is_multi else 0.115)
        has_ev = xs_ev is not None and int(xs_ev.size) > 0

        for pid, _, _, anc, opp_x in rois_with_anchor:
            pid_i = int(pid)
            anc_f = float(anc)
            opp_f = float(opp_x)
            st = self._player_state.get(pid_i)
            if st is not None and st["visible"] and st["confs"][1] >= 0.16 and st["confs"][2] >= 0.16:
                cx = 0.5 * (float(st["joints"][1, 0]) + float(st["joints"][2, 0]))
                ny = 0.5 * (float(st["joints"][1, 1]) + float(st["joints"][2, 1]))
                th = float(st["torso_h"])
                sh_w = float(np.hypot(st["joints"][1, 0] - st["joints"][2, 0], st["joints"][1, 1] - st["joints"][2, 1]))
                top_y = max(0.0, ny - th * 0.78)
                hw = float(np.clip(sh_w * 0.62, 48.0 * self.cam_scale, fb_hw * 1.35))
            else:
                cx = anc_f
                top_y = float(self.height) * 0.10
                hw = fb_hw

            active_now = False
            if has_ev:
                eff_hw = arm_hw
                lo_x = cx - eff_hw
                hi_x = cx + eff_hw
                if is_multi and opp_f >= 0.0:
                    sep = abs(opp_f - cx)
                    eff_hw = min(arm_hw, max(54.0 * self.cam_scale, 0.44 * sep))
                    mid_x = 0.5 * (cx + opp_f)
                    if cx <= opp_f:
                        lo_x = cx - eff_hw
                        hi_x = min(cx + eff_hw, mid_x - 6.0)
                    else:
                        lo_x = max(cx - eff_hw, mid_x + 6.0)
                        hi_x = cx + eff_hw
                in_band = int(((xs_ev >= lo_x) & (xs_ev <= hi_x)).sum())
                active_now = in_band >= (18 if is_multi else 12)
            if active_now:
                self._eros_hold[pid_i] = 150
            else:
                self._eros_hold[pid_i] = max(0, self._eros_hold.get(pid_i, 0) - 1)

            if self._eros_hold[pid_i] > 0:
                boxes.append((cx, top_y, hw))
        return boxes

    def _get_or_init_player(self, pid):
        st = self._player_state.get(pid)
        if st is None:
            cs = self.cam_scale
            filters = []
            for j in range(13):
                if j in self.wrist_indices:
                    filters.append(OneEuro2D(min_cutoff=1.45, beta=0.048, d_cutoff=1.6, max_step=52.0 * cs, deadzone=1.4 * cs))
                elif j in (3, 4):
                    filters.append(OneEuro2D(min_cutoff=1.18, beta=0.032, d_cutoff=1.3, max_step=38.0 * cs, deadzone=1.6 * cs))
                elif j in (9, 10, 11, 12):
                    filters.append(OneEuro2D(min_cutoff=0.72, beta=0.020, d_cutoff=1.0, max_step=24.0 * cs, deadzone=2.0 * cs))
                else:
                    filters.append(OneEuro2D(min_cutoff=0.82, beta=0.045, d_cutoff=1.2, max_step=34.0 * cs, deadzone=1.8 * cs))
            st = {
                "filters": filters,
                "joints": np.zeros((13, 2), dtype=np.float32),
                "confs": np.zeros(13, dtype=np.float32),
                "j_stale": np.full(13, 30, dtype=np.int32),
                "pending": [None] * 13,
                "hm_ema": None,
                "ct_ema": None,
                "last_roi_sig": None,
                "gain_ema": 1.20,
                "torso_h": float(self.height) * 0.28,
                "visible": False,
                "good_streak": 0,
                "bad_streak": 0,
                "last_cx_48": None,
                "last_cy_48": None,
                "has_ever_locked": np.zeros(13, dtype=bool),
            }
            self._player_state[pid] = st
        return st

    def _decode_single_anchored(self, hm_48, ct_48, rg_48, of_48, anchor_x_48, st, is_multi=False):
        if st["hm_ema"] is None:
            st["hm_ema"] = hm_48.copy()
            st["ct_ema"] = ct_48.copy()
        else:
            st["hm_ema"] = (1.0 - self._hm_betas) * st["hm_ema"] + self._hm_betas * hm_48
            st["ct_ema"] = 0.58 * st["ct_ema"] + 0.42 * ct_48

        hm = st["hm_ema"]
        ct = st["ct_ema"]

        prior = self.cw_origin.copy()
        if anchor_x_48 is not None and (self.duel_mode or is_multi):
            gx = np.exp(-0.5 * ((_GRID_X2 - anchor_x_48) / 8.0) ** 2)
            prior = prior * gx
        if st["last_cx_48"] is not None and st["visible"]:
            sig_t = 11.0 if (self.duel_mode or is_multi) else 14.0
            gt = 0.35 + 0.65 * np.exp(
                -0.5 * (((_GRID_X2 - st["last_cx_48"]) / sig_t) ** 2 + ((_GRID_Y2 - st["last_cy_48"]) / 11.0) ** 2)
            )
            prior = prior * gt

        ct_w = ct * prior
        c_flat = int(np.argmax(ct_w))
        cy = c_flat // 48
        cx = c_flat % 48
        center_conf = float(ct[cy, cx])

        if center_conf >= 0.14:
            if st["last_cx_48"] is None:
                st["last_cx_48"], st["last_cy_48"] = float(cx), float(cy)
            else:
                dcx = float(np.clip(float(cx) - st["last_cx_48"], -8.0, 8.0))
                dcy = float(np.clip(float(cy) - st["last_cy_48"], -5.0, 5.0))
                st["last_cx_48"] += 0.68 * dcx
                st["last_cy_48"] += 0.60 * dcy

        j_idx = np.arange(self.num_classes, dtype=np.int32)
        reg_x = (rg_48[2 * j_idx, cy, cx] + 0.5).astype(np.int32) + cx
        reg_y = (rg_48[2 * j_idx + 1, cy, cx] + 0.5).astype(np.int32) + cy

        dist = np.sqrt((_GRID_X[0] - reg_x[:, None, None]) ** 2 + (_GRID_Y[0] - reg_y[:, None, None]) ** 2) + 1.8
        hm_clean = np.where(hm < 0.08, 0.0, hm)
        weighted = hm_clean / dist
        p_flat = weighted.reshape(self.num_classes, -1).argmax(axis=1)
        py = np.clip((p_flat // 48).astype(np.int32), 0, 47)
        px = np.clip((p_flat % 48).astype(np.int32), 0, 47)

        scores = hm_clean[j_idx, py, px]
        ox = np.clip(of_48[2 * j_idx, py, px], -0.55, 0.55)
        oy = np.clip(of_48[2 * j_idx + 1, py, px], -0.55, 0.55)

        rx = np.empty(self.num_classes, dtype=np.float32)
        ry = np.empty(self.num_classes, dtype=np.float32)
        for j in range(self.num_classes):
            if scores[j] < 0.08:
                rx[j] = -1.0
                ry[j] = -1.0
                continue
            x0, x1 = max(0, int(px[j]) - 1), min(48, int(px[j]) + 2)
            y0, y1 = max(0, int(py[j]) - 1), min(48, int(py[j]) + 2)
            patch = hm[j, y0:y1, x0:x1]
            s_p = float(patch.sum())
            if s_p > 1e-4:
                xs_p = np.arange(x0, x1, dtype=np.float32)[None, :]
                ys_p = np.arange(y0, y1, dtype=np.float32)[:, None]
                cm_x = float((patch * xs_p).sum() / s_p)
                cm_y = float((patch * ys_p).sum() / s_p)
                off_x = float(px[j] + ox[j])
                off_y = float(py[j] + oy[j])
                rx[j] = (0.45 * off_x + 0.55 * cm_x) / 48.0
                ry[j] = (0.45 * off_y + 0.55 * cm_y) / 48.0
            else:
                rx[j] = float(px[j] + ox[j]) / 48.0
                ry[j] = float(py[j] + oy[j]) / 48.0

        row = np.stack([rx, ry, scores], axis=1)
        return self._movenet_to_hpecore(row), center_conf

    def infer_and_smooth(self, eros_u8, rois_with_anchor, dt=0.016666):
        """Run batched aspect+bottom-padded inference and full kinematic stabilization."""
        blurred = cv2.GaussianBlur(eros_u8, (self.gauss_kernel, self.gauss_kernel), 0)
        ew, eh = self.eros.width, self.eros.height
        sx_to_eros = float(ew) / float(self.width)
        sy_to_eros = float(eh) / float(self.height)
        sx_to_cam = float(self.width) / float(ew)
        sy_to_cam = float(self.height) / float(eh)
        size = self.img_size

        eros_active = (eros_u8 > 22).astype(np.uint8)
        eros_dil = cv2.dilate(eros_active, np.ones((15, 15), dtype=np.uint8))

        valid_meta = []
        resized_crops = []
        active_pids = set()

        for pid, cam_x0, cam_x1, anchor_cam_x, opp_cam_x in rois_with_anchor:
            pid_i = int(pid)
            active_pids.add(pid_i)
            st = self._get_or_init_player(pid_i)

            ex0 = max(0, min(ew - 1, int(round(cam_x0 * sx_to_eros))))
            ex1 = max(ex0 + 1, min(ew, int(round(cam_x1 * sx_to_eros))))
            if ex1 - ex0 < 24:
                continue

            crop_u8 = blurred[:, ex0:ex1]
            act_crop = eros_active[:, ex0:ex1]
            if int(act_crop.sum()) < 90:
                continue

            row_counts = act_crop.sum(axis=1)
            active_rows = np.where(row_counts >= 3)[0]
            if active_rows.size < 18:
                continue
            v_span = float(active_rows[-1] - active_rows[0]) / float(eh)
            if (not st["visible"]) and (v_span < 0.34 or active_rows.size < 34):
                continue

            nz_vals = crop_u8[crop_u8 > 14]
            if nz_vals.size < 50:
                continue
            p99 = float(np.percentile(nz_vals, 99.0))
            if p99 < 24.0:
                continue
            target_gain = min(1.9, 225.0 / p99) if p99 < 215.0 else 1.0
            st["gain_ema"] = 0.88 * st["gain_ema"] + 0.12 * target_gain
            crop_enh = np.clip(crop_u8.astype(np.float32) * st["gain_ema"], 0.0, 255.0)

            ch, cw = crop_enh.shape[:2]
            pad_b = int(round(ch * self.bottom_pad_frac))
            new_h = ch + pad_b
            target_w = int(round(new_h * self.target_aspect))
            pad_l = 0
            pad_r = 0
            if cw < target_w:
                tot = target_w - cw
                pad_l = tot // 2
                pad_r = tot - pad_l

            padded = (
                cv2.copyMakeBorder(crop_enh, 0, pad_b, pad_l, pad_r, cv2.BORDER_CONSTANT, value=0.0)
                if (pad_l or pad_r or pad_b)
                else crop_enh
            )
            ph, pw = padded.shape[:2]
            res = cv2.resize(padded, (size, size), interpolation=cv2.INTER_LINEAR)

            roi_sig = (ex0, ex1, pad_l, pw, ph)
            if st["last_roi_sig"] != roi_sig:
                st["hm_ema"] = None
                st["ct_ema"] = None
                st["last_cx_48"] = None
                st["last_cy_48"] = None
                st["last_roi_sig"] = roi_sig

            anchor_e = float(anchor_cam_x) * sx_to_eros
            anchor_x_48 = float(np.clip(((anchor_e - ex0 + pad_l) / float(pw)) * 48.0, 2.0, 45.0))
            valid_meta.append((pid_i, ex0, pad_l, pw, ph, anchor_x_48, float(anchor_cam_x), float(opp_cam_x)))
            resized_crops.append(res)

        inferred_pids = set()
        if valid_meta:
            n = len(valid_meta)
            batch_np = np.empty((n, 3, size, size), dtype=np.float32)
            for i, res in enumerate(resized_crops):
                batch_np[i, 0, :, :] = res
                batch_np[i, 1, :, :] = res
                batch_np[i, 2, :, :] = res

            img_tensor = self._torch.from_numpy(batch_np).to(self.device)
            with self._torch.no_grad():
                outputs = self.model(img_tensor)

            hm_all = outputs[0].detach().cpu().numpy()
            ct_all = outputs[1].detach().cpu().numpy()
            rg_all = outputs[2].detach().cpu().numpy()
            of_all = outputs[3].detach().cpu().numpy()

            is_multi_batch = self.duel_mode or (len(rois_with_anchor) >= 2)
            for i, (pid, ex0, pad_l, pw, ph, anchor_x_48, anchor_cam_x, opp_cam_x) in enumerate(valid_meta):
                inferred_pids.add(pid)
                st = self._player_state[pid]
                kps_hpe, _ = self._decode_single_anchored(
                    hm_all[i], ct_all[i, 0], rg_all[i], of_all[i], anchor_x_48, st, is_multi=is_multi_batch
                )

                joints = np.empty((13, 2), dtype=np.float32)
                confs = np.asarray(kps_hpe[:, 2], dtype=np.float32).copy()
                ex = kps_hpe[:, 0] * float(pw) - float(pad_l) + float(ex0)
                ey = kps_hpe[:, 1] * float(ph)
                cam_x = ex * sx_to_cam
                cam_y = ey * sy_to_cam

                invalid = (
                    (kps_hpe[:, 0] < 0.0)
                    | (kps_hpe[:, 1] < 0.0)
                    | (confs < 0.12)
                    | (cam_y > float(self.height) + 8.0)
                    | (cam_y < -8.0)
                    | (cam_x < -14.0)
                    | (cam_x > float(self.width) + 14.0)
                )
                joints[:, 0] = np.clip(cam_x, 0.0, float(self.width - 1))
                joints[:, 1] = np.clip(cam_y, 0.0, float(self.height - 1))
                confs[invalid] = 0.0

                # 1. EROS spatial support gate: suppress joints predicted in blank background
                for j in range(13):
                    if confs[j] < 0.12:
                        continue
                    jx_e = int(np.clip(round(joints[j, 0] * sx_to_eros), 0, ew - 1))
                    jy_e = int(np.clip(round(joints[j, 1] * sy_to_eros), 0, eh - 1))
                    if eros_dil[jy_e, jx_e] == 0:
                        confs[j] *= 0.15

                # 2. Multi-person neighbor-territory guard for core/legs (only arms may reach across midline)
                if opp_cam_x >= 0.0:
                    sep = abs(anchor_cam_x - opp_cam_x)
                    if sep >= 120.0:
                        for j in (0, 1, 2, 5, 6, 9, 10, 11, 12):
                            if confs[j] >= 0.12:
                                d_own = abs(joints[j, 0] - anchor_cam_x)
                                d_opp = abs(joints[j, 0] - opp_cam_x)
                                if d_opp < d_own * 0.90:
                                    confs[j] = 0.0

                # 3. Robust torso-height estimation
                if confs[1] >= 0.22 and confs[2] >= 0.22 and confs[5] >= 0.22 and confs[6] >= 0.22:
                    sh_mid = 0.5 * (joints[1] + joints[2])
                    hp_mid = 0.5 * (joints[5] + joints[6])
                    if hp_mid[1] > sh_mid[1] + self.height * 0.12:
                        th_obs = float(np.hypot(sh_mid[0] - hp_mid[0], sh_mid[1] - hp_mid[1]))
                        if self.height * 0.17 <= th_obs <= self.height * 0.42:
                            st["torso_h"] = 0.90 * st["torso_h"] + 0.10 * th_obs

                th_ref = st["torso_h"]

                # 4. Left/right mirror-swap recovery
                if (
                    st["visible"]
                    and st["confs"][1] >= 0.18
                    and st["confs"][2] >= 0.18
                    and confs[1] >= 0.18
                    and confs[2] >= 0.18
                ):
                    prev_sign = st["joints"][1, 0] - st["joints"][2, 0]
                    cur_sign = joints[1, 0] - joints[2, 0]
                    if abs(prev_sign) > 16.0 and (prev_sign * cur_sign) < 0:
                        d_same = np.hypot(joints[1, 0] - st["joints"][1, 0], joints[1, 1] - st["joints"][1, 1]) + np.hypot(
                            joints[2, 0] - st["joints"][2, 0], joints[2, 1] - st["joints"][2, 1]
                        )
                        d_swap = np.hypot(joints[2, 0] - st["joints"][1, 0], joints[2, 1] - st["joints"][1, 1]) + np.hypot(
                            joints[1, 0] - st["joints"][2, 0], joints[1, 1] - st["joints"][2, 1]
                        )
                        if d_swap < d_same * 0.78:
                            for a, b in ((1, 2), (3, 4), (7, 8), (6, 5), (9, 10), (11, 12)):
                                joints[[a, b]] = joints[[b, a]]
                                confs[[a, b]] = confs[[b, a]]

                # 5. Anatomical width & upright vertical ordering checks
                if confs[1] >= 0.14 and confs[2] >= 0.14:
                    if np.hypot(joints[1, 0] - joints[2, 0], joints[1, 1] - joints[2, 1]) > th_ref * 1.05:
                        confs[1 if confs[1] < confs[2] else 2] = 0.0
                if confs[5] >= 0.14 and confs[6] >= 0.14:
                    if np.hypot(joints[5, 0] - joints[6, 0], joints[5, 1] - joints[6, 1]) > th_ref * 0.90:
                        confs[5 if confs[5] < confs[6] else 6] = 0.0

                if confs[1] >= 0.14 and confs[2] >= 0.14:
                    sh_y = 0.5 * (joints[1, 1] + joints[2, 1])
                    sh_x = 0.5 * (joints[1, 0] + joints[2, 0])
                    if confs[0] >= 0.14:
                        if joints[0, 1] > sh_y - 2.0 or np.hypot(joints[0, 0] - sh_x, joints[0, 1] - sh_y) > th_ref * 0.72:
                            confs[0] = 0.0
                    for hp in (5, 6):
                        if confs[hp] >= 0.14 and joints[hp, 1] < sh_y + th_ref * 0.35:
                            confs[hp] = 0.0

                # Legs must go downward from hips within plausible stance width
                for hp, kn, ft in ((6, 9, 11), (5, 10, 12)):
                    if confs[hp] >= 0.14 and confs[kn] >= 0.14:
                        dx_k = abs(joints[kn, 0] - joints[hp, 0])
                        dy_k = joints[kn, 1] - joints[hp, 1]
                        if dy_k < th_ref * 0.20 or dx_k > th_ref * 0.75 or math.hypot(dx_k, dy_k) > th_ref * 1.15:
                            confs[kn] = 0.0
                    if confs[kn] >= 0.14 and confs[ft] >= 0.14:
                        dx_f = abs(joints[ft, 0] - joints[kn, 0])
                        dy_f = joints[ft, 1] - joints[kn, 1]
                        if dy_f < th_ref * 0.15 or dx_f > th_ref * 0.75 or math.hypot(dx_f, dy_f) > th_ref * 1.15:
                            confs[ft] = 0.0
                    elif confs[kn] < 0.14:
                        confs[ft] = 0.0

                # Arm segment bounds (blocks impossible cross-screen limb stretches while keeping
                # valid outstretched wrists even if the elbow heatmap temporarily dips!)
                for sh, el, wr in ((1, 3, 7), (2, 4, 8)):
                    if confs[sh] >= 0.14 and confs[el] >= 0.14:
                        if np.hypot(joints[el, 0] - joints[sh, 0], joints[el, 1] - joints[sh, 1]) > th_ref * 1.12:
                            confs[el] = 0.0
                    if confs[el] >= 0.14 and confs[wr] >= 0.14:
                        if np.hypot(joints[wr, 0] - joints[el, 0], joints[wr, 1] - joints[el, 1]) > th_ref * 1.12:
                            confs[wr] = 0.0
                    elif confs[el] < 0.14 and confs[wr] >= 0.14:
                        if confs[sh] < 0.14 or np.hypot(joints[wr, 0] - joints[sh, 0], joints[wr, 1] - joints[sh, 1]) > th_ref * 1.88:
                            confs[wr] = 0.0

                # 6. 1-frame teleport rejection + clamped One-Euro Filter
                prev_j = st["joints"]
                prev_c = st["confs"]
                j_stale = st["j_stale"]

                for j in range(13):
                    c_new = float(confs[j])
                    if c_new >= self.draw_conf_off:
                        nx, ny = float(joints[j, 0]), float(joints[j, 1])
                        if st["has_ever_locked"][j] and j_stale[j] <= 24:
                            dist = math.hypot(nx - prev_j[j, 0], ny - prev_j[j, 1])
                            cs = self.cam_scale
                            jump_gate = (62.0 if j in self.wrist_indices else (46.0 if j in (3, 4) else 40.0)) * cs
                            if dist > jump_gate:
                                pend = st["pending"][j]
                                if pend is not None and math.hypot(nx - pend[0], ny - pend[1]) <= 36.0 * cs:
                                    st["pending"][j] = None
                                    fx, fy = st["filters"][j].filter(nx, ny, dt)
                                    prev_j[j, 0], prev_j[j, 1] = fx, fy
                                    prev_c[j] = 0.50 * prev_c[j] + 0.50 * c_new
                                    j_stale[j] = 0
                                else:
                                    st["pending"][j] = (nx, ny, 1)
                                    j_stale[j] += 1
                                continue
                            else:
                                st["pending"][j] = None
                                fx, fy = st["filters"][j].filter(nx, ny, dt)
                                prev_j[j, 0], prev_j[j, 1] = fx, fy
                                prev_c[j] = 0.45 * prev_c[j] + 0.55 * c_new
                                j_stale[j] = 0
                        else:
                            st["pending"][j] = None
                            st["filters"][j].reset(nx, ny)
                            prev_j[j, 0], prev_j[j, 1] = nx, ny
                            prev_c[j] = c_new
                            j_stale[j] = 0
                            st["has_ever_locked"][j] = True
                    else:
                        st["pending"][j] = None
                        j_stale[j] += 1
                        prev_c[j] *= 0.90
                        if j_stale[j] > 12:
                            prev_c[j] = 0.0

                # 7. Anti-blink presence hysteresis
                n_good = int((prev_c >= self.draw_conf_on).sum())
                torso_ok = (
                    int(prev_c[1] >= self.draw_conf_off)
                    + int(prev_c[2] >= self.draw_conf_off)
                    + int(prev_c[5] >= self.draw_conf_off)
                    + int(prev_c[6] >= self.draw_conf_off)
                ) >= 3
                if n_good >= 4 and torso_ok:
                    st["good_streak"] += 1
                    st["bad_streak"] = 0
                    if st["good_streak"] >= 3:
                        st["visible"] = True
                else:
                    st["good_streak"] = 0
                    st["bad_streak"] += 1
                    if st["bad_streak"] > 18:
                        st["visible"] = False

        # Prune inactive players
        single_active = len(active_pids) == 1
        stale_pids = []
        for pid, st in self._player_state.items():
            if pid not in inferred_pids:
                if single_active and pid not in active_pids:
                    stale_pids.append(pid)
                    continue
                st["bad_streak"] += 1
                st["confs"] *= 0.88
                st["j_stale"] += 1
                if st["bad_streak"] > (3 if pid not in active_pids else 18):
                    st["visible"] = False
                    if pid not in active_pids:
                        stale_pids.append(pid)
        for pid in stale_pids:
            self._player_state.pop(pid, None)

        snapshot = []
        for pid in sorted(self._player_state.keys()):
            st = self._player_state[pid]
            if st["visible"]:
                snapshot.append((pid, st["joints"].copy(), st["confs"].copy(), float(st["torso_h"])))
        return snapshot


def _write_ev_ring_slot(ev_buf, gen, msg_seq, rois_with_anchor, xs_u16, ys_u16):
    """Lock-free, strictly non-blocking write into the SharedMemory event ring."""
    slot = int(msg_seq) % _EV_RING_SLOTS
    base = _EV_HEADER_BYTES + slot * _EV_SLOT_STRIDE
    n_rois = min(len(rois_with_anchor), _EV_MAX_ROIS)
    n_ev = min(int(xs_u16.size), _EV_MAX_EVENTS)

    # Mark slot write-in-progress so worker detects any concurrent overwrite
    struct.pack_into("<i", ev_buf, base, -1)
    struct.pack_into("<3i", ev_buf, base + 4, int(gen), int(n_rois), int(n_ev))

    off = base + 16
    for i in range(n_rois):
        p, x0, x1, anc, opp = rois_with_anchor[i]
        struct.pack_into(_EV_ROI_FMT, ev_buf, off, int(p), int(x0), int(x1), float(anc), float(opp))
        off += _EV_ROI_BYTES

    if n_ev > 0:
        n_bytes = n_ev * 2
        ev_buf[base + _EV_SLOT_DATA_OFF : base + _EV_SLOT_DATA_OFF + n_bytes] = memoryview(xs_u16[:n_ev]).cast("B")
        ev_buf[base + _EV_SLOT_YS_OFF : base + _EV_SLOT_YS_OFF + n_bytes] = memoryview(ys_u16[:n_ev]).cast("B")

    # Commit seqlock tags and publish latest write_seq
    struct.pack_into("<i", ev_buf, base, int(msg_seq))
    struct.pack_into("<i", ev_buf, base + _EV_SLOT_COMMIT_OFF, int(msg_seq))
    struct.pack_into(_EV_HDR_FMT, ev_buf, 0, int(msg_seq), int(gen))


def _read_ev_ring_slot(ev_buf, expected_seq):
    """Seqlock-verified read from the SharedMemory event ring; returns None if overwritten mid-read."""
    slot = int(expected_seq) % _EV_RING_SLOTS
    base = _EV_HEADER_BYTES + slot * _EV_SLOT_STRIDE
    seq_start, gen, n_rois, n_ev = struct.unpack_from(_EV_SLOT_HDR_FMT, ev_buf, base)
    if seq_start != expected_seq or n_rois < 0 or n_rois > _EV_MAX_ROIS or n_ev < 0 or n_ev > _EV_MAX_EVENTS:
        return None

    rois = []
    off = base + 16
    for _ in range(n_rois):
        rois.append(struct.unpack_from(_EV_ROI_FMT, ev_buf, off))
        off += _EV_ROI_BYTES

    if n_ev > 0:
        xs = np.frombuffer(ev_buf, dtype=np.uint16, count=n_ev, offset=base + _EV_SLOT_DATA_OFF).copy()
        ys = np.frombuffer(ev_buf, dtype=np.uint16, count=n_ev, offset=base + _EV_SLOT_YS_OFF).copy()
    else:
        xs = np.empty(0, dtype=np.uint16)
        ys = np.empty(0, dtype=np.uint16)

    seq_commit = struct.unpack_from("<i", ev_buf, base + _EV_SLOT_COMMIT_OFF)[0]
    seq_after = struct.unpack_from("<i", ev_buf, base)[0]
    if seq_commit != expected_seq or seq_after != expected_seq:
        return None
    return gen, expected_seq, rois, xs, ys


def _parent_pipe_alive(recv_conn, timeout=0.0):
    """Check zero-traffic shutdown/parent-death pipe sentinel (EOF immediately exits worker)."""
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


def _write_shm_skeletons(shm_buf, slot_state, generation, skeletons, worker_ready=1, ack_seq=0):
    next_slot = 1 - slot_state[0]
    offset = _SHM_SLOT_OFFSET[next_slot]
    count = min(len(skeletons), _MAX_SHM_SKELS)
    arr = np.frombuffer(shm_buf, dtype=np.float32, count=_MAX_SHM_SKELS * _FLOATS_PER_SKEL, offset=offset)
    arr.fill(0.0)
    for i in range(count):
        pid, joints, confs, torso_h = skeletons[i]
        base = i * _FLOATS_PER_SKEL
        arr[base] = float(pid)
        arr[base + 1] = float(torso_h)
        n_j = min(13, joints.shape[0])
        for j in range(n_j):
            arr[base + 2 + j * 3] = float(joints[j, 0])
            arr[base + 2 + j * 3 + 1] = float(joints[j, 1])
            arr[base + 2 + j * 3 + 2] = float(confs[j])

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
    )


def _skeleton_worker_main(
    shm_name,
    ev_shm_name,
    recv_conn,
    width,
    height,
    ckpt_path,
    min_conf,
    duel_mode,
    wrist_indices,
    eros_kernel,
    gauss_kernel,
):
    """Dedicated OS process for MoveEnet inference (zero Python GIL & zero Pipe blocking)."""
    shm = None
    ev_shm = None
    try:
        shm = shared_memory.SharedMemory(name=shm_name)
        ev_shm = shared_memory.SharedMemory(name=ev_shm_name)
        cpu_cnt = os.cpu_count() or 4
        worker_threads = max(2, min(4, cpu_cnt // 3))
        core = _MoveEnetCore(
            width=width,
            height=height,
            ckpt_path=ckpt_path,
            min_conf=min_conf,
            duel_mode=duel_mode,
            wrist_indices=wrist_indices,
            eros_kernel=eros_kernel,
            gauss_kernel=gauss_kernel,
            cpu_threads=worker_threads,
        )

        slot_state = [0, 0]
        local_gen = -1
        last_ack = 0
        last_infer_t = time.perf_counter()
        struct.pack_into("<2i", shm.buf, 16, 1, 0)

        while True:
            write_seq, _ = struct.unpack_from(_EV_HDR_FMT, ev_shm.buf, 0)
            if write_seq <= last_ack:
                if not _parent_pipe_alive(recv_conn, timeout=0.004):
                    break
                continue

            if not _parent_pipe_alive(recv_conn, timeout=0.0):
                break

            # Drain up to (_EV_RING_SLOTS - 2) newest slices while leaving 2-slot safety margin
            start_seq = max(last_ack + 1, write_seq - (_EV_RING_SLOTS - 3))
            latest_rois = None
            latest_gen = local_gen
            eros_u8 = None

            for seq_i in range(start_seq, write_seq + 1):
                item = _read_ev_ring_slot(ev_shm.buf, seq_i)
                if item is None:
                    continue
                gen, msg_seq, rois, xs, ys = item
                last_ack = max(last_ack, msg_seq)
                if gen != local_gen:
                    core.reset()
                    local_gen = gen
                    _write_shm_skeletons(shm.buf, slot_state, local_gen, [], worker_ready=1, ack_seq=last_ack)
                occ_boxes = core.get_eros_persistence_boxes(rois, xs) if rois else []
                eros_u8 = core.eros.update_xy(xs, ys, occ_boxes_cam=occ_boxes)
                latest_rois = rois
                latest_gen = gen

            if write_seq > last_ack:
                last_ack = write_seq
            struct.pack_into("<2i", shm.buf, 16, 1, last_ack)

            if eros_u8 is None or not latest_rois:
                continue

            now_t = time.perf_counter()
            step_dt = float(np.clip(now_t - last_infer_t, 0.010, 0.080))
            last_infer_t = now_t

            try:
                skeletons = core.infer_and_smooth(eros_u8, latest_rois, dt=step_dt)
            except Exception as exc:
                print(f"[MoveEnetWorker] Inference error: {exc}", flush=True)
                continue

            _write_shm_skeletons(shm.buf, slot_state, latest_gen, skeletons, worker_ready=1, ack_seq=last_ack)
    except Exception as exc:
        print(f"[MoveEnetWorker] Worker crashed: {exc}", flush=True)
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


class KinematicLimbRefiner:
    """60 FPS main-thread kinematic & event-silhouette limb refiner.

    Fuses ~45-55 Hz MoveEnet semantic pose priors with 60 FPS live event silhouettes
    and optical-flow hand clusters:
      1. Sensor-noise floor (cell_fill >= 5.0/64 px) + strictly-2D Torso-Box posture memory
         (zero hot-pixel bridges, fast arm-wake clearing, 90s+ stationary body stability).
      2. 60 FPS vertical-column torso silhouette snap (zero sideways walking lag, 0.0px rest shimmer,
         rigid calibrated proportions & silhouette-centered head).
      3. Clean 3-Tier Wrist Fusion:
           - Tier 1: Bipartite-matched 60 FPS optical-flow slash hand + leading-edge live snap
           - Tier 2: MoveEnet semantic wrist + local dense arm-ridge distal palm glide
           - Tier 3: Interior-verified silhouette support gate (blocks cross-arena/empty-air bones)
      4. Vectorized 2-bone analytical Arm IK with outward-elbow anatomical prior & dynamic reach extension.
      5. Non-crossing parallel leg bounds + silhouette verification.
    """

    def __init__(self, width, height, duel_mode=False):
        self.w = int(width)
        self.h = int(height)
        self.cam_scale = max(1.0, min(float(self.w) / 640.0, float(self.h) / 480.0))
        self.gw = max(1, self.w // 8)
        self.gh = max(1, self.h // 8)
        self.duel_mode = bool(duel_mode)

        self.live_sil = np.zeros((self.gh, self.gw), dtype=np.float32)
        self.posture_sil = np.zeros((self.gh, self.gw), dtype=np.float32)
        self._decay_buf = np.empty((self.gh, self.gw), dtype=np.float32)
        self._player_hold = {}
        self._col_x = (np.arange(self.gw, dtype=np.float32) + 0.5) * 8.0
        self._row_y = (np.arange(self.gh, dtype=np.float32) + 0.5) * 8.0
        self._k3 = np.ones((3, 3), dtype=np.uint8)
        self.players = {}

    def reset(self):
        self.live_sil.fill(0.0)
        self.posture_sil.fill(0.0)
        self._player_hold.clear()
        self.players.clear()

    def _get_player(self, pid):
        p = self.players.get(pid)
        if p is None:
            th0 = float(self.h) * 0.28
            cs = self.cam_scale
            p = {
                "init": False,
                "torso_h": th0,
                "sh_w": th0 * 0.68,
                "hip_w": th0 * 0.48,
                "upper_arm": th0 * 0.70,
                "forearm": th0 * 0.72,
                "thigh": th0 * 0.80,
                "shin": th0 * 0.76,
                "neck_f": OneEuro2D(min_cutoff=0.80, beta=0.072, d_cutoff=1.3, max_step=42.0 * cs, deadzone=2.4 * cs),
                "pelvis_f": OneEuro2D(min_cutoff=0.76, beta=0.068, d_cutoff=1.3, max_step=42.0 * cs, deadzone=2.5 * cs),
                "head_f": OneEuro2D(min_cutoff=0.84, beta=0.064, d_cutoff=1.2, max_step=38.0 * cs, deadzone=2.0 * cs),
                "wristR_f": OneEuro2D(min_cutoff=1.55, beta=0.060, d_cutoff=1.8, max_step=58.0 * cs, deadzone=1.9 * cs),
                "wristL_f": OneEuro2D(min_cutoff=1.55, beta=0.060, d_cutoff=1.8, max_step=58.0 * cs, deadzone=1.9 * cs),
                "elbowR_f": OneEuro2D(min_cutoff=1.25, beta=0.044, d_cutoff=1.5, max_step=40.0 * cs, deadzone=2.1 * cs),
                "elbowL_f": OneEuro2D(min_cutoff=1.25, beta=0.044, d_cutoff=1.5, max_step=40.0 * cs, deadzone=2.1 * cs),
                "kneeR_f": OneEuro2D(min_cutoff=0.55, beta=0.016, d_cutoff=1.0, max_step=20.0 * cs, deadzone=2.7 * cs),
                "kneeL_f": OneEuro2D(min_cutoff=0.55, beta=0.016, d_cutoff=1.0, max_step=20.0 * cs, deadzone=2.7 * cs),
                "footR_f": OneEuro2D(min_cutoff=0.55, beta=0.016, d_cutoff=1.0, max_step=20.0 * cs, deadzone=2.7 * cs),
                "footL_f": OneEuro2D(min_cutoff=0.55, beta=0.016, d_cutoff=1.0, max_step=20.0 * cs, deadzone=2.7 * cs),
                "sh_angle": 0.0,
                "elbow_sign_R": 1.0,
                "elbow_sign_L": -1.0,
                "joints": np.zeros((13, 2), dtype=np.float32),
                "confs": np.zeros(13, dtype=np.float32),
                "stale": 0,
            }
            self.players[pid] = p
        return p

    def get_active_2d_boxes(self, fallback_raw_xs):
        boxes = []
        if self.players:
            for pid, p in self.players.items():
                if p["init"] and p["stale"] <= 6:
                    nx = 0.5 * (float(p["joints"][1, 0]) + float(p["joints"][2, 0]))
                    ny = 0.5 * (float(p["joints"][1, 1]) + float(p["joints"][2, 1]))
                    th = p["torso_h"]
                    top_y = max(0.0, ny - th * 0.76)
                    hw = max(46.0 * self.cam_scale, p["sh_w"] * 0.58)
                    boxes.append((int(pid), nx, top_y, hw))
        if not boxes:
            hw_fb = float(self.w) * (0.095 if self.duel_mode else 0.115)
            for idx, ox in enumerate(fallback_raw_xs):
                boxes.append((-(idx + 1), float(ox), float(self.h) * 0.12, hw_fb))
        return boxes

    def update_grids(self, cell_fill_raw, occupied_raw_xs):
        clean_fill = np.where(cell_fill_raw >= 5.0, cell_fill_raw, 0.0)
        self.live_sil = np.maximum(clean_fill, self.live_sil * np.float32(0.80))

        self._decay_buf.fill(0.86)
        col_ev_sum = clean_fill.sum(axis=0)
        boxes = self.get_active_2d_boxes(occupied_raw_xs)

        for key, cx, top_y, hw in boxes:
            in_arm = np.abs(self._col_x - cx) <= (hw * 2.2)
            if float(col_ev_sum[in_arm].sum()) >= 10.0:
                self._player_hold[key] = 150
            else:
                self._player_hold[key] = max(0, self._player_hold.get(key, 0) - 1)

            if self._player_hold[key] > 0:
                gx0 = max(0, int((cx - hw) * 0.125))
                gx1 = min(self.gw, int((cx + hw) * 0.125) + 1)
                gy0 = max(0, int(top_y * 0.125))
                self._decay_buf[gy0 : self.gh, gx0:gx1] = 0.99975

        self.posture_sil = np.maximum(clean_fill, self.posture_sil * self._decay_buf)

    def _line_support(self, grid, x0, y0, x1, y1, thresh=2.8, req_mid=2):
        gw_m1 = self.gw - 1
        gh_m1 = self.gh - 1
        dx = x1 - x0
        dy = y1 - y0
        hits = 0
        mid_hits = 0
        for idx_t, t in enumerate((0.20, 0.40, 0.60, 0.80, 1.00)):
            gx = int((x0 + t * dx) * 0.125)
            gy = int((y0 + t * dy) * 0.125)
            if gx < 0:
                gx = 0
            elif gx > gw_m1:
                gx = gw_m1
            if gy < 0:
                gy = 0
            elif gy > gh_m1:
                gy = gh_m1
            if grid[gy, gx] >= thresh:
                hits += 1
                if idx_t in (1, 2, 3):
                    mid_hits += 1
        if mid_hits < req_mid:
            return 0.0
        return hits * 0.2

    def _snap_torso_x_to_silhouette(
        self, raw_nx, raw_ny, th, sh_w, hint_x=None, x_min_bound=0.0, x_max_bound=None
    ):
        if x_max_bound is None:
            x_max_bound = float(self.w)
        # Keep search strictly inside this player's side of the arena so a quiet/off-screen
        # player can never snap across empty space onto the opponent's moving silhouette!
        use_hint = (
            hint_x is not None
            and x_min_bound <= float(hint_x) <= x_max_bound
            and abs(float(hint_x) - raw_nx) < sh_w * 1.15
        )
        center_ref = (0.65 * raw_nx + 0.35 * float(hint_x)) if use_hint else raw_nx
        win_hw = sh_w * 1.25
        gx0 = max(0, int(max(x_min_bound, center_ref - win_hw) * 0.125))
        gx1 = min(self.gw, int(min(x_max_bound, center_ref + win_hw) * 0.125) + 1)
        gy_c0 = max(0, int((raw_ny - th * 0.08) * 0.125))
        gy_c1 = min(self.gh, int((raw_ny + th * 0.72) * 0.125) + 1)
        gy_l0 = max(0, int((raw_ny + th * 0.45) * 0.125))
        gy_l1 = min(self.gh, int((raw_ny + th * 1.18) * 0.125) + 1)
        if gx1 - gx0 < 3 or gy_c1 <= gy_c0:
            return raw_nx

        xs = self._col_x[gx0:gx1]
        live_chest = (self.live_sil[gy_c0:gy_c1, gx0:gx1] >= 4.0).sum(axis=0).astype(np.float32)
        live_lower = (
            (self.live_sil[gy_l0:gy_l1, gx0:gx1] >= 4.0).sum(axis=0).astype(np.float32)
            if gy_l1 > gy_l0
            else np.zeros_like(live_chest)
        )
        # Require BOTH chest & lower-torso/hip motion in the same columns so waving arms
        # on a stationary torso never tug the spine sideways, while sideways walking snaps instantly!
        live_col_w = live_chest * live_lower
        if float(live_chest.sum()) >= 16.0 and float(live_lower.sum()) >= 12.0 and float(live_col_w.sum()) >= 28.0:
            sil_cx = float((live_col_w * xs).sum() / live_col_w.sum())
            if x_min_bound <= sil_cx <= x_max_bound and abs(sil_cx - raw_nx) <= sh_w * 1.05:
                return 0.80 * sil_cx + 0.20 * raw_nx

        post_chest = (self.posture_sil[gy_c0:gy_c1, gx0:gx1] >= 4.0).sum(axis=0).astype(np.float32)
        post_lower = (
            (self.posture_sil[gy_l0:gy_l1, gx0:gx1] >= 4.0).sum(axis=0).astype(np.float32)
            if gy_l1 > gy_l0
            else np.zeros_like(post_chest)
        )
        post_w = post_chest * post_lower
        if float(post_chest.sum()) >= 20.0 and float(post_lower.sum()) >= 12.0 and float(post_w.sum()) >= 28.0:
            sil_cx = float((post_w * xs).sum() / post_w.sum())
            if x_min_bound <= sil_cx <= x_max_bound and abs(sil_cx - raw_nx) <= sh_w * 0.78:
                return 0.45 * sil_cx + 0.55 * raw_nx

        return raw_nx

    def _refine_head_x(self, neck_x, neck_y, torso_h, sh_w, cnn_hx, cnn_hy, cnn_hc):
        target_y = neck_y - torso_h * 0.48
        if cnn_hc >= 0.25 and (neck_y - torso_h * 0.72) <= cnn_hy <= (neck_y - torso_h * 0.22):
            target_y = 0.55 * target_y + 0.45 * cnn_hy

        gx0 = max(0, int((neck_x - sh_w * 0.68) * 0.125))
        gx1 = min(self.gw, int((neck_x + sh_w * 0.68) * 0.125) + 1)
        gy0 = max(0, int((neck_y - torso_h * 0.80) * 0.125))
        gy1 = max(gy0 + 1, min(self.gh, int((neck_y - torso_h * 0.16) * 0.125) + 1))

        live_p = self.live_sil[gy0:gy1, gx0:gx1]
        if float((live_p >= 4.0).sum()) >= 5.0:
            patch = live_p
            thr = 4.0
        else:
            patch = self.posture_sil[gy0:gy1, gx0:gx1]
            thr = 3.5

        w_mask = np.where(patch >= thr, patch, 0.0)
        w_sum = float(w_mask.sum())
        if w_sum >= 16.0:
            xs = self._col_x[gx0:gx1]
            ys = self._row_y[gy0:gy1]
            cx_sil = float((w_mask.sum(axis=0) * xs).sum() / w_sum)
            cy_sil = float((w_mask.sum(axis=1) * ys).sum() / w_sum)
            hx = 0.80 * cx_sil + 0.20 * (cnn_hx if cnn_hc >= 0.25 else neck_x)
            hy = 0.50 * cy_sil + 0.50 * target_y
        else:
            hx = (0.55 * neck_x + 0.45 * cnn_hx) if cnn_hc >= 0.28 else neck_x
            hy = target_y

        hx = float(np.clip(hx, neck_x - sh_w * 0.26, neck_x + sh_w * 0.26))
        hy = float(np.clip(hy, neck_y - torso_h * 0.74, neck_y - torso_h * 0.26))
        return hx, hy

    def _assign_flows_to_arms(self, sh_r, sh_l, spine_x, sh_w, max_ext_reach, p_flows, sil_dil):
        assigned = {1: None, 2: None}
        if not p_flows:
            return assigned

        pairs = []
        for fi, (fx, fy, _) in enumerate(p_flows):
            for arm_id, (sx, sy), (osx, osy) in ((1, sh_r, sh_l), (2, sh_l, sh_r)):
                out_sign = 1.0 if sx >= spine_x else -1.0
                d_sh = math.hypot(fx - sx, fy - sy)
                if d_sh > max_ext_reach * 1.06 or d_sh < sh_w * 0.16:
                    continue
                if self._line_support(sil_dil, sx, sy, fx, fy, thresh=2.5, req_mid=2) < 0.60:
                    continue
                d_oth = math.hypot(fx - osx, fy - osy)
                cross_pen = 48.0 if ((fx - spine_x) * out_sign) < (-0.20 * sh_w) else 0.0
                cost = d_sh + cross_pen - (20.0 if d_sh < d_oth else -20.0)
                if cost < max_ext_reach * 0.94:
                    pairs.append((cost, arm_id, fi, fx, fy))

        pairs.sort(key=lambda x: x[0])
        used_f = set()
        for _, arm_id, fi, fx, fy in pairs:
            if assigned[arm_id] is None and fi not in used_f:
                assigned[arm_id] = (fx, fy)
                used_f.add(fi)
        return assigned

    def _local_distal_arm_glide(
        self,
        sh_x,
        sh_y,
        base_x,
        base_y,
        spine_x,
        ny,
        sh_w,
        max_ext_reach,
        comb_sil,
        opp_spine_x,
        opp_sh_w,
        radius_cells=12,
    ):
        gx_c = int(np.clip(base_x * 0.125, 0, self.gw - 1))
        gy_c = int(np.clip(base_y * 0.125, 0, self.gh - 1))
        x0 = max(0, gx_c - radius_cells)
        x1 = min(self.gw, gx_c + radius_cells + 1)
        y0 = max(0, gy_c - radius_cells)
        y1 = min(self.gh, gy_c + radius_cells + 1)

        sub_live = self.live_sil[y0:y1, x0:x1]
        sub_comb = comb_sil[y0:y1, x0:x1]
        use_live = int((sub_live >= 7.0).sum()) >= 5
        patch = sub_live if use_live else sub_comb
        thr = 7.0 if use_live else 6.5

        mask = (patch >= thr).astype(np.uint8)
        if int(mask.sum()) < 4:
            return base_x, base_y, False

        xs = self._col_x[x0:x1]
        ys = self._row_y[y0:y1]
        mask[:, np.abs(xs - spine_x) <= (sh_w * 0.64)] = 0
        if opp_spine_x is not None:
            mask[:, np.abs(xs - opp_spine_x) <= (opp_sh_w * 0.56)] = 0

        n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        if n_cc <= 1:
            return base_x, base_y, False

        lcx = gx_c - x0
        lcy = gy_c - y0
        seed = labels[max(0, lcy - 4) : min(mask.shape[0], lcy + 5), max(0, lcx - 4) : min(mask.shape[1], lcx + 5)]
        cids = np.unique(seed[seed > 0])
        if cids.size == 0:
            return base_x, base_y, False

        best_cid = max(cids, key=lambda c: int(stats[c, cv2.CC_STAT_AREA]))
        if int(stats[best_cid, cv2.CC_STAT_AREA]) < 4:
            return base_x, base_y, False

        yc, xc = np.where(labels == best_cid)
        pxs = xs[xc]
        pys = ys[yc]
        d_sh = np.hypot(pxs - sh_x, pys - sh_y)
        d_base = np.hypot(pxs - base_x, pys - base_y)
        keep = (d_sh <= max_ext_reach * 1.04) & (d_base <= radius_cells * 8.0)
        if int(keep.sum()) < 3:
            return base_x, base_y, False

        pxs, pys, d_sh = pxs[keep], pys[keep], d_sh[keep]
        vals = patch[yc[keep], xc[keep]]

        up_bonus = -0.55 * (pys - ny) if base_y < ny + 90.0 else 0.0
        ext_score = d_sh + 0.25 * np.abs(pxs - spine_x) + up_bonus
        max_sc = float(ext_score.max())
        top = ext_score >= (max_sc - 18.0)
        w_top = vals[top]
        w_sum = float(w_top.sum())
        if w_sum <= 1e-3:
            return base_x, base_y, False

        tx = float((pxs[top] * w_top).sum() / w_sum)
        ty = float((pys[top] * w_top).sum() / w_sum)
        if math.hypot(tx - sh_x, ty - sh_y) >= math.hypot(base_x - sh_x, base_y - sh_y) - 18.0:
            return tx, ty, True
        return base_x, base_y, False

    def _find_live_wrist_target(
        self,
        sh_x,
        sh_y,
        spine_x,
        ny,
        out_sign,
        sh_w,
        cnn_wx,
        cnn_wy,
        cnn_wc,
        prev_wx,
        prev_wy,
        prev_wc,
        max_ext_reach,
        matched_flow,
        comb_sil,
        sil_dil,
        opp_spine_x=None,
        opp_sh_w=0.0,
        opp_sh_pts=(),
        opp_flows=(),
    ):
        if matched_flow is not None:
            tx, ty = matched_flow
            gx, gy, glided = self._local_distal_arm_glide(
                sh_x, sh_y, tx, ty, spine_x, ny, sh_w, max_ext_reach,
                comb_sil, opp_spine_x, opp_sh_w, radius_cells=6,
            )
            if glided and math.hypot(gx - tx, gy - ty) <= 44.0:
                tx = 0.65 * tx + 0.35 * gx
                ty = 0.65 * ty + 0.35 * gy
            return tx, ty, 0.92, True

        def _is_phantom_opp_arm(wx, wy):
            if opp_spine_x is None:
                return False
            cs = self.cam_scale
            # Never snap a non-flow skeleton arm onto an active hand or forearm owned by the opponent
            for ofx, ofy, _ in opp_flows:
                if math.hypot(wx - ofx, wy - ofy) < 58.0 * cs:
                    return True
                for osx, osy in opp_sh_pts:
                    vx_o = ofx - osx
                    vy_o = ofy - osy
                    len_o = math.hypot(vx_o, vy_o)
                    if len_o >= 75.0 * cs:
                        t_o = ((wx - osx) * vx_o + (wy - osy) * vy_o) / (len_o * len_o)
                        if 0.18 <= t_o <= 1.05:
                            dp_o = abs((wx - osx) * vy_o - (wy - osy) * vx_o) / len_o
                            if dp_o < 44.0 * cs:
                                return True
            if abs(wx - opp_spine_x) <= opp_sh_w * 0.85:
                if self._line_support(sil_dil, sh_x, sh_y, wx, wy, thresh=4.5, req_mid=3) < 0.80:
                    return True
            sep_o = abs(opp_spine_x - spine_x)
            if sep_o > 80.0 * cs:
                toward_opp = 1.0 if opp_spine_x > spine_x else -1.0
                if (wx - spine_x) * toward_opp > 0.50 * sep_o:
                    if self._line_support(sil_dil, sh_x, sh_y, wx, wy, thresh=4.5, req_mid=3) < 0.80:
                        return True
            for osx, osy in opp_sh_pts:
                if math.hypot(wx - osx, wy - osy) < 42.0 * cs:
                    return True
            return False

        use_cnn = cnn_wc >= 0.16
        if use_cnn and ((cnn_wx - spine_x) * out_sign) < (-0.36 * sh_w):
            if self._line_support(sil_dil, sh_x, sh_y, cnn_wx, cnn_wy, thresh=3.5, req_mid=2) < 0.80:
                use_cnn = False
        if use_cnn and _is_phantom_opp_arm(cnn_wx, cnn_wy):
            use_cnn = False

        if use_cnn:
            base_x, base_y, base_c = cnn_wx, cnn_wy, cnn_wc
        elif prev_wc >= 0.16:
            if _is_phantom_opp_arm(prev_wx, prev_wy):
                return sh_x, sh_y, 0.0, False
            base_x, base_y, base_c = prev_wx, prev_wy, prev_wc * 0.84
        else:
            return sh_x, sh_y, 0.0, False

        dx = base_x - sh_x
        dy = base_y - sh_y
        d_sh = math.hypot(dx, dy)
        if d_sh > max_ext_reach * 1.02:
            sc = (max_ext_reach * 1.02) / d_sh
            base_x = sh_x + dx * sc
            base_y = sh_y + dy * sc

        is_outward_arm = (((base_x - spine_x) * out_sign) >= sh_w * 0.68) or (base_y < ny - 10.0)
        if is_outward_arm:
            gx, gy, glided = self._local_distal_arm_glide(
                sh_x, sh_y, base_x, base_y, spine_x, ny, sh_w, max_ext_reach,
                comb_sil, opp_spine_x, opp_sh_w, radius_cells=12,
            )
            if glided:
                cand_x = 0.82 * gx + 0.18 * base_x
                cand_y = 0.82 * gy + 0.18 * base_y
                if not _is_phantom_opp_arm(cand_x, cand_y):
                    return cand_x, cand_y, max(base_c, 0.82), False

        gx_c = int(np.clip(base_x * 0.125, 0, self.gw - 1))
        gy_c = int(np.clip(base_y * 0.125, 0, self.gh - 1))
        x0 = max(0, gx_c - 4)
        x1 = min(self.gw, gx_c + 5)
        y0 = max(0, gy_c - 4)
        y1 = min(self.gh, gy_c + 5)

        live_patch = self.live_sil[y0:y1, x0:x1]
        if float((live_patch >= 4.0).sum()) >= 3.0:
            patch = live_patch
            thr = 4.0
            is_moving = True
        else:
            patch = self.posture_sil[y0:y1, x0:x1]
            thr = 3.5
            is_moving = False

        if float((patch >= thr).sum()) >= 2.0:
            xs = self._col_x[x0:x1]
            ys = self._row_y[y0:y1]
            xx, yy = np.meshgrid(xs, ys)
            prox_to_base = np.exp(-0.5 * (((xx - base_x) / 24.0) ** 2 + ((yy - base_y) / 24.0) ** 2))
            w_map = np.where(patch >= thr, patch * prox_to_base, 0.0)
            w_tot = float(w_map.sum())
            if w_tot > 1e-3:
                snap_x = float((w_map * xx).sum() / w_tot)
                snap_y = float((w_map * yy).sum() / w_tot)
                blend = 0.62 if is_moving else 0.38
                base_x = (1.0 - blend) * base_x + blend * snap_x
                base_y = (1.0 - blend) * base_y + blend * snap_y
                return base_x, base_y, max(base_c, 0.32 if is_moving else base_c), False

        return base_x, base_y, 0.0, False

    def _solve_2bone_arm_ik(
        self,
        sh_x,
        sh_y,
        wr_x,
        wr_y,
        base_l1,
        base_l2,
        spine_x,
        out_sign,
        sh_w,
        cnn_ex,
        cnn_ey,
        cnn_ec,
        prev_ex,
        prev_ey,
        prev_ec,
        default_sign,
        arm_sil_grid,
    ):
        dx = wr_x - sh_x
        dy = wr_y - sh_y
        d = math.hypot(dx, dy)
        if d < 8.0:
            ex = sh_x + out_sign * base_l1 * 0.30
            ey = sh_y + base_l1 * 0.55
            return ex, ey, wr_x, wr_y, default_sign

        base_max = base_l1 + base_l2
        if d > base_max * 0.98:
            ext_max = base_max * 1.28
            if d > ext_max:
                sc = ext_max / d
                wr_x = sh_x + dx * sc
                wr_y = sh_y + dy * sc
                dx = wr_x - sh_x
                dy = wr_y - sh_y
                d = ext_max
            grow = d / (base_max * 0.98)
            l1 = base_l1 * grow
            l2 = base_l2 * grow
        else:
            l1 = base_l1
            l2 = base_l2

        ux = dx / d
        uy = dy / d
        px_v = -uy
        py_v = ux

        cos_a = (l1 * l1 + d * d - l2 * l2) / max(2.0 * l1 * d, 1e-4)
        cos_a = min(0.985, max(-0.985, cos_a))
        proj_along = l1 * cos_a
        h_full = l1 * math.sqrt(max(0.0, 1.0 - cos_a * cos_a))

        mx = sh_x + ux * proj_along
        my = sh_y + uy * proj_along

        offs = h_full * _IK_FRACS
        cand_x = mx + px_v * offs
        cand_y = my + py_v * offs

        ux_pts = sh_x + (cand_x[:, None] - sh_x) * _T6
        uy_pts = sh_y + (cand_y[:, None] - sh_y) * _T6
        fx_pts = cand_x[:, None] + (wr_x - cand_x[:, None]) * _T6
        fy_pts = cand_y[:, None] + (wr_y - cand_y[:, None]) * _T6

        gw_m1 = self.gw - 1
        gh_m1 = self.gh - 1
        ugx = np.clip((ux_pts * 0.125).astype(np.int32), 0, gw_m1)
        ugy = np.clip((uy_pts * 0.125).astype(np.int32), 0, gh_m1)
        fgx = np.clip((fx_pts * 0.125).astype(np.int32), 0, gw_m1)
        fgy = np.clip((fy_pts * 0.125).astype(np.int32), 0, gh_m1)

        e_sil = (
            np.minimum(16.0, arm_sil_grid[ugy, ugx]).mean(axis=1)
            + np.minimum(16.0, arm_sil_grid[fgy, fgx]).mean(axis=1)
        )

        chord_mid_x = 0.5 * (sh_x + wr_x)
        chord_mid_y = 0.5 * (sh_y + wr_y)
        scores = 1.45 * e_sil + np.where(cand_y >= chord_mid_y - 4.0, 3.0, -3.2)

        if ((wr_x - spine_x) * out_sign) >= (-0.22 * sh_w):
            scores += np.where(((cand_x - chord_mid_x) * out_sign) >= -4.0, 2.6, -2.0)
            scores += np.where(((cand_x - spine_x) * out_sign) < (0.30 * sh_w), -3.5, 0.0)

        if cnn_ec >= 0.20:
            scores -= 0.042 * np.hypot(cand_x - cnn_ex, cand_y - cnn_ey)
        if prev_ec >= 0.18:
            scores -= 0.055 * np.hypot(cand_x - prev_ex, cand_y - prev_ey)

        best_i = int(np.argmax(scores))
        best_sign = 1.0 if _IK_FRACS[best_i] >= 0 else -1.0
        return float(cand_x[best_i]), float(cand_y[best_i]), wr_x, wr_y, best_sign

    def refine(self, raw_skeletons, clusters, cell_fill_raw, occupied_raw_xs, dt=0.016666):
        self.update_grids(cell_fill_raw, occupied_raw_xs)
        comb_sil = np.maximum(self.live_sil, self.posture_sil * np.float32(0.85))
        sil_dil = cv2.dilate(comb_sil, self._k3)

        flow_by_pid = {0: [], 1: [], 2: []}
        for u, v, _, _, intensity, pid in clusters:
            raw_x = (1.0 - float(u)) * float(self.w)
            raw_y = (1.0 - float(v)) * float(self.h)
            flow_by_pid.setdefault(int(pid), []).append((raw_x, raw_y, float(intensity)))

        seen_pids = set()
        torso_stage = []

        # Precompute raw neck positions & opponent boundaries so neither player's torso snap
        # can ever cross the midline onto the other player's moving silhouette.
        raw_neck_by_pid = {}
        for item in raw_skeletons:
            rpid = int(item[0])
            rj, rc = item[1], item[2]
            if rc[1] >= 0.16 and rc[2] >= 0.16:
                raw_neck_by_pid[rpid] = 0.5 * (float(rj[1, 0]) + float(rj[2, 0]))
            elif rpid in self.players and self.players[rpid]["init"]:
                pj = self.players[rpid]["joints"]
                raw_neck_by_pid[rpid] = 0.5 * (float(pj[1, 0]) + float(pj[2, 0]))

        for idx_s, item in enumerate(raw_skeletons):
            pid = int(item[0])
            cnn_j = item[1].copy()
            cnn_c = item[2].copy()
            cnn_th = float(item[3]) if len(item) >= 4 else float(self.h) * 0.28
            seen_pids.add(pid)
            p = self._get_player(pid)
            p["stale"] = 0

            if self.h * 0.17 <= cnn_th <= self.h * 0.43:
                p["torso_h"] = (0.94 * p["torso_h"] + 0.06 * cnn_th) if p["init"] else cnn_th
            th = p["torso_h"]

            if cnn_c[1] >= 0.32 and cnn_c[2] >= 0.32:
                obs_sh = float(np.hypot(cnn_j[1, 0] - cnn_j[2, 0], cnn_j[1, 1] - cnn_j[2, 1]))
                if th * 0.44 <= obs_sh <= th * 0.92:
                    p["sh_w"] = 0.95 * p["sh_w"] + 0.05 * obs_sh
            else:
                p["sh_w"] = 0.98 * p["sh_w"] + 0.02 * (th * 0.68)

            if cnn_c[5] >= 0.32 and cnn_c[6] >= 0.32:
                obs_hp = float(np.hypot(cnn_j[5, 0] - cnn_j[6, 0], cnn_j[5, 1] - cnn_j[6, 1]))
                if th * 0.34 <= obs_hp <= th * 0.70:
                    p["hip_w"] = 0.95 * p["hip_w"] + 0.05 * obs_hp
            else:
                p["hip_w"] = 0.98 * p["hip_w"] + 0.02 * (th * 0.48)

            p["upper_arm"] = th * 0.70
            p["forearm"] = th * 0.72
            p["thigh"] = th * 0.80
            p["shin"] = th * 0.76

            has_sh = cnn_c[1] >= 0.16 and cnn_c[2] >= 0.16
            has_hp = cnn_c[5] >= 0.16 and cnn_c[6] >= 0.16

            if has_sh:
                raw_nx = 0.5 * (cnn_j[1, 0] + cnn_j[2, 0])
                raw_ny = 0.5 * (cnn_j[1, 1] + cnn_j[2, 1])
                if cnn_j[2, 0] >= cnn_j[1, 0]:
                    obs_ang = float(np.clip(math.atan2(cnn_j[2, 1] - cnn_j[1, 1], cnn_j[2, 0] - cnn_j[1, 0]), -0.26, 0.26))
                    sh_dir = 1.0
                else:
                    obs_ang = float(np.clip(math.atan2(cnn_j[1, 1] - cnn_j[2, 1], cnn_j[1, 0] - cnn_j[2, 0]), -0.26, 0.26))
                    sh_dir = -1.0
                p["sh_angle"] = 0.84 * p["sh_angle"] + 0.16 * obs_ang
            elif p["init"]:
                raw_nx = 0.5 * (p["joints"][1, 0] + p["joints"][2, 0])
                raw_ny = 0.5 * (p["joints"][1, 1] + p["joints"][2, 1])
                sh_dir = 1.0 if p["joints"][2, 0] >= p["joints"][1, 0] else -1.0
            else:
                continue

            # Match hint_x to nearest occupied anchor (prevents idx mismatch when only 1 of 2 skels is raw)
            hint_x = None
            if occupied_raw_xs:
                hint_x = min(occupied_raw_xs, key=lambda ox: abs(float(ox) - raw_nx))

            x_min_b, x_max_b = 0.0, float(self.w)
            if len(raw_neck_by_pid) >= 2:
                left_n = [ox for op, ox in raw_neck_by_pid.items() if op != pid and ox < raw_nx - 35.0]
                right_n = [ox for op, ox in raw_neck_by_pid.items() if op != pid and ox > raw_nx + 35.0]
                if left_n:
                    x_min_b = max(0.0, 0.5 * (raw_nx + max(left_n)) - p["sh_w"] * 0.12)
                if right_n:
                    x_max_b = min(float(self.w), 0.5 * (raw_nx + min(right_n)) + p["sh_w"] * 0.12)

            snapped_nx = self._snap_torso_x_to_silhouette(
                raw_nx, raw_ny, th, p["sh_w"], hint_x=hint_x, x_min_bound=x_min_b, x_max_bound=x_max_b
            )
            nx, ny = p["neck_f"].filter(snapped_nx, raw_ny, dt)
            nx_c = float(np.clip(nx, x_min_b, x_max_b))
            if nx_c != nx:
                nx = nx_c
                p["neck_f"].x = nx

            if has_hp:
                cnn_px = 0.5 * (cnn_j[5, 0] + cnn_j[6, 0])
                raw_px = 0.65 * nx + 0.35 * cnn_px
                dx_t = float(np.clip(raw_px - nx, -th * 0.40, th * 0.40))
                dy_t = math.sqrt(max(th * th - dx_t * dx_t, (th * 0.80) ** 2))
                raw_px = nx + dx_t
                raw_py = ny + dy_t
            else:
                raw_px = nx
                raw_py = ny + th

            px, py = p["pelvis_f"].filter(raw_px, raw_py, dt)
            sp_dx = float(np.clip(px - nx, -th * 0.40, th * 0.40))
            sp_dy = math.sqrt(max(th * th - sp_dx * sp_dx, (th * 0.82) ** 2))
            px = nx + sp_dx
            py = ny + sp_dy

            ca = math.cos(p["sh_angle"])
            sa = math.sin(p["sh_angle"])
            half_sh = 0.5 * p["sh_w"]
            half_hp = 0.5 * p["hip_w"]

            j_out = p["joints"]
            c_out = p["confs"]
            j_out[1] = (nx - sh_dir * half_sh * ca, ny - sh_dir * half_sh * sa)
            j_out[2] = (nx + sh_dir * half_sh * ca, ny + sh_dir * half_sh * sa)
            j_out[6] = (px - sh_dir * half_hp * ca * 0.92, py - sh_dir * half_hp * sa * 0.5)
            j_out[5] = (px + sh_dir * half_hp * ca * 0.92, py + sh_dir * half_hp * sa * 0.5)
            c_out[1] = c_out[2] = 0.85
            c_out[5] = c_out[6] = 0.80 if (py < self.h - 4.0) else 0.0

            hx_raw, hy_raw = self._refine_head_x(nx, ny, th, p["sh_w"], cnn_j[0, 0], cnn_j[0, 1], cnn_c[0])
            hx, hy = p["head_f"].filter(hx_raw, hy_raw, dt)
            j_out[0] = (hx, hy)
            c_out[0] = 0.85 if hy >= 2.0 else 0.0

            out_r = 1.0 if j_out[1, 0] >= nx else -1.0
            out_l = 1.0 if j_out[2, 0] >= nx else -1.0
            if cnn_c[8] >= 0.18 and cnn_c[7] < 0.14 and ((cnn_j[8, 0] - nx) * out_l) < (-0.35 * p["sh_w"]):
                cnn_j[7], cnn_c[7] = cnn_j[8].copy(), cnn_c[8]
                cnn_c[8] = 0.0
                if cnn_c[4] >= 0.18 and cnn_c[3] < 0.14 and ((cnn_j[4, 0] - nx) * out_l) < (-0.25 * p["sh_w"]):
                    cnn_j[3], cnn_c[3] = cnn_j[4].copy(), cnn_c[4]
                    cnn_c[4] = 0.0
            elif cnn_c[7] >= 0.18 and cnn_c[8] < 0.14 and ((cnn_j[7, 0] - nx) * out_r) < (-0.35 * p["sh_w"]):
                cnn_j[8], cnn_c[8] = cnn_j[7].copy(), cnn_c[7]
                cnn_c[7] = 0.0
                if cnn_c[3] >= 0.18 and cnn_c[4] < 0.14 and ((cnn_j[3, 0] - nx) * out_r) < (-0.25 * p["sh_w"]):
                    cnn_j[4], cnn_c[4] = cnn_j[3].copy(), cnn_c[3]
                    cnn_c[3] = 0.0

            torso_stage.append((pid, p, cnn_j, cnn_c, nx, ny, px, py))

        # Multi-person mutual-exclusion guard: if two skeletons collapsed onto the exact same body
        # (e.g. a person walked off-screen or hadn't entered yet), drop the duplicate ghost!
        if len(torso_stage) >= 2:
            def _skel_priority(t_item):
                t_pid, _, _, tc, t_nx, _, _, _ = t_item
                conf_s = float(tc[1] + tc[2] + tc[5] + tc[6])
                if self.duel_mode:
                    side_bonus = 0.8 if ((t_pid == 1 and t_nx >= self.w * 0.5) or (t_pid == 2 and t_nx <= self.w * 0.5)) else 0.0
                    return conf_s + side_bonus
                return conf_s - 0.02 * float(t_pid)

            kept_stage = []
            for cand_t in sorted(torso_stage, key=_skel_priority, reverse=True):
                too_close = False
                for kt in kept_stage:
                    min_sep = max(84.0 * self.cam_scale, 0.85 * max(cand_t[1]["sh_w"], kt[1]["sh_w"]))
                    if abs(cand_t[4] - kt[4]) < min_sep:
                        too_close = True
                        break
                if not too_close:
                    kept_stage.append(cand_t)
            kept_stage.sort(key=lambda item: item[0])
            torso_stage = kept_stage

        torso_lookup = {
            pid: (
                nx, ny, px, py, p["sh_w"],
                (float(p["joints"][1, 0]), float(p["joints"][1, 1])),
                (float(p["joints"][2, 0]), float(p["joints"][2, 1])),
            )
            for pid, p, _, _, nx, ny, px, py in torso_stage
        }

        # In Solo multi-person mode (clusters carry pid=0), route each active hand cluster to
        # the person whose shoulder is nearest so every person gets 60 FPS optical-flow Arm IK!
        solo_routed_flows = None
        if (not self.duel_mode) and len(torso_stage) >= 2:
            solo_routed_flows = {pid: [] for pid, *_ in torso_stage}
            for fx, fy, fint in flow_by_pid.get(0, ()):
                best_pid = None
                best_d = 1e9
                for spid, sp, _, _, snx, sny, spx, _ in torso_stage:
                    max_r = sp["torso_h"] * 1.98
                    d_sh = min(
                        math.hypot(fx - float(sp["joints"][1, 0]), fy - float(sp["joints"][1, 1])),
                        math.hypot(fx - float(sp["joints"][2, 0]), fy - float(sp["joints"][2, 1])),
                    )
                    if d_sh <= max_r and d_sh < best_d:
                        best_d = d_sh
                        best_pid = spid
                if best_pid is not None:
                    solo_routed_flows[best_pid].append((fx, fy, fint))

        out = []
        for pid, p, cnn_j, cnn_c, nx, ny, px, py in torso_stage:
            th = p["torso_h"]
            j_out = p["joints"]
            c_out = p["confs"]
            spine_x = 0.5 * (nx + px)

            # Pick nearest neighbor in torso_lookup (works for 2, 3, or 4 people in both Duel & Solo)
            opp_pid = -1
            opp_info = None
            best_opp_d = 1e9
            for opid, oinfo in torso_lookup.items():
                if opid == pid:
                    continue
                od = abs(0.5 * (oinfo[0] + oinfo[2]) - spine_x)
                if od < best_opp_d:
                    best_opp_d = od
                    opp_pid = opid
                    opp_info = oinfo
            opp_spine_x = 0.5 * (opp_info[0] + opp_info[2]) if opp_info is not None else None
            opp_sh_w = opp_info[4] if opp_info is not None else 0.0
            opp_sh_pts = (opp_info[5], opp_info[6]) if opp_info is not None else ()

            sh_r_pt = (float(j_out[1, 0]), float(j_out[1, 1]))
            sh_l_pt = (float(j_out[2, 0]), float(j_out[2, 1]))

            arm_sil_grid = sil_dil.copy()
            tc_x0 = max(0, int((spine_x - p["sh_w"] * 0.38) * 0.125))
            tc_x1 = min(self.gw, int((spine_x + p["sh_w"] * 0.38) * 0.125) + 1)
            tc_y0 = max(0, int((ny + th * 0.08) * 0.125))
            tc_y1 = min(self.gh, int((py + th * 0.15) * 0.125) + 1)
            arm_sil_grid[tc_y0:tc_y1, tc_x0:tc_x1] *= np.float32(0.20)

            if solo_routed_flows is not None:
                p_flows = solo_routed_flows.get(pid, [])
                opp_flows = [fl_it for opid, fls in solo_routed_flows.items() if opid != pid for fl_it in fls]
            else:
                p_flows = flow_by_pid.get(pid, []) if self.duel_mode else flow_by_pid.get(0, [])
                opp_flows = flow_by_pid.get(opp_pid, ()) if (self.duel_mode and opp_pid in (1, 2)) else ()
            max_ext_reach = th * 1.84
            flow_assign = self._assign_flows_to_arms(sh_r_pt, sh_l_pt, spine_x, p["sh_w"], max_ext_reach, p_flows, sil_dil)

            for arm_id, sh_i, el_i, wr_i, wr_f, el_f, sgn_key in (
                (1, 1, 3, 7, p["wristR_f"], p["elbowR_f"], "elbow_sign_R"),
                (2, 2, 4, 8, p["wristL_f"], p["elbowL_f"], "elbow_sign_L"),
            ):
                out_sign = 1.0 if j_out[sh_i, 0] >= nx else -1.0
                wr_x, wr_y, wr_c, is_flow = self._find_live_wrist_target(
                    j_out[sh_i, 0], j_out[sh_i, 1], spine_x, ny, out_sign, p["sh_w"],
                    cnn_j[wr_i, 0], cnn_j[wr_i, 1], cnn_c[wr_i],
                    j_out[wr_i, 0], j_out[wr_i, 1], c_out[wr_i],
                    max_ext_reach, flow_assign[arm_id], comb_sil, sil_dil,
                    opp_spine_x=opp_spine_x, opp_sh_w=opp_sh_w, opp_sh_pts=opp_sh_pts,
                    opp_flows=opp_flows,
                )
                if wr_c >= 0.16:
                    fw_x, fw_y = wr_f.filter(wr_x, wr_y, dt)
                    e_x, e_y, fw_x, fw_y, sgn = self._solve_2bone_arm_ik(
                        j_out[sh_i, 0], j_out[sh_i, 1], fw_x, fw_y,
                        p["upper_arm"], p["forearm"], spine_x, out_sign, p["sh_w"],
                        cnn_j[el_i, 0], cnn_j[el_i, 1], cnn_c[el_i],
                        j_out[el_i, 0], j_out[el_i, 1], c_out[el_i],
                        p[sgn_key], arm_sil_grid,
                    )
                    p[sgn_key] = sgn
                    fe_x, fe_y = el_f.filter(e_x, e_y, dt)
                    if is_flow:
                        ok_u = True
                        ok_f = True
                    else:
                        wgx = min(self.gw - 1, max(0, int(fw_x * 0.125)))
                        wgy = min(self.gh - 1, max(0, int(fw_y * 0.125)))
                        high_conf_visible = (cnn_c[wr_i] >= 0.30) and (float(sil_dil[wgy, wgx]) >= 4.0)
                        rm = 1 if (fw_y < ny + 24.0 or high_conf_visible) else 2
                        min_u = 0.40 if high_conf_visible else 0.60
                        ok_u = self._line_support(sil_dil, j_out[sh_i, 0], j_out[sh_i, 1], fe_x, fe_y, thresh=2.4, req_mid=rm) >= min_u
                        ok_f = self._line_support(sil_dil, fe_x, fe_y, fw_x, fw_y, thresh=2.4, req_mid=rm) >= 0.60
                    j_out[el_i] = (fe_x, fe_y)
                    j_out[wr_i] = (fw_x, fw_y)
                    c_out[el_i] = 0.84 if ok_u else 0.0
                    c_out[wr_i] = 0.88 if (ok_u and ok_f) else 0.0
                elif cnn_c[el_i] >= 0.24:
                    fe_x, fe_y = el_f.filter(cnn_j[el_i, 0], cnn_j[el_i, 1], dt)
                    ok_u = self._line_support(sil_dil, j_out[sh_i, 0], j_out[sh_i, 1], fe_x, fe_y, thresh=2.8, req_mid=2) >= 0.60
                    j_out[el_i] = (fe_x, fe_y)
                    c_out[el_i] = 0.72 if ok_u else 0.0
                    c_out[wr_i] = 0.0
                else:
                    c_out[el_i] = 0.0
                    c_out[wr_i] = 0.0

            sep_min = p["hip_w"] * 0.16
            for hp_i, kn_i, ft_i, kn_f, ft_f in (
                (6, 9, 11, p["kneeR_f"], p["footR_f"]),
                (5, 10, 12, p["kneeL_f"], p["footL_f"]),
            ):
                if c_out[hp_i] < 0.2 or j_out[hp_i, 1] > self.h - 28.0:
                    c_out[kn_i] = 0.0
                    c_out[ft_i] = 0.0
                    continue

                hx_l, hy_l = float(j_out[hp_i, 0]), float(j_out[hp_i, 1])
                leg_right_of_pelvis = hx_l >= px
                if leg_right_of_pelvis:
                    kx_min, kx_max = px + sep_min, hx_l + th * 0.34
                else:
                    kx_min, kx_max = hx_l - th * 0.34, px - sep_min

                if cnn_c[kn_i] >= 0.18:
                    kx_t = float(np.clip(cnn_j[kn_i, 0], kx_min, kx_max))
                    ky_t = float(np.clip(cnn_j[kn_i, 1], hy_l + th * 0.44, min(float(self.h - 2), hy_l + p["thigh"] * 1.10)))
                    kx, ky = kn_f.filter(kx_t, ky_t, dt)
                    kx = float(np.clip(kx, kx_min, kx_max))
                    if self._line_support(sil_dil, hx_l, hy_l, kx, ky, thresh=3.0, req_mid=2) >= 0.60:
                        j_out[kn_i] = (kx, ky)
                        c_out[kn_i] = 0.78
                    else:
                        c_out[kn_i] = 0.0
                else:
                    c_out[kn_i] *= 0.85
                    if c_out[kn_i] < 0.20:
                        c_out[kn_i] = 0.0

                if c_out[kn_i] >= 0.20 and j_out[kn_i, 1] < self.h - 24.0 and cnn_c[ft_i] >= 0.18:
                    kx, ky = float(j_out[kn_i, 0]), float(j_out[kn_i, 1])
                    if leg_right_of_pelvis:
                        fx_min, fx_max = px + sep_min * 0.85, kx + th * 0.30
                    else:
                        fx_min, fx_max = kx - th * 0.30, px - sep_min * 0.85
                    fx_t = float(np.clip(cnn_j[ft_i, 0], fx_min, fx_max))
                    fy_t = float(np.clip(cnn_j[ft_i, 1], ky + th * 0.38, min(float(self.h - 2), ky + p["shin"] * 1.10)))
                    fx, fy = ft_f.filter(fx_t, fy_t, dt)
                    fx = float(np.clip(fx, fx_min, fx_max))
                    if self._line_support(sil_dil, kx, ky, fx, fy, thresh=3.0, req_mid=2) >= 0.60:
                        j_out[ft_i] = (fx, fy)
                        c_out[ft_i] = 0.75
                    else:
                        c_out[ft_i] = 0.0
                else:
                    c_out[ft_i] = 0.0

            p["init"] = True
            out.append((pid, j_out.copy(), c_out.copy(), th))

        rem = []
        for pid, p in self.players.items():
            if pid not in seen_pids:
                p["stale"] += 1
                if p["stale"] > 10:
                    rem.append(pid)
                elif p["init"]:
                    p["confs"] *= 0.85
                    out.append((pid, p["joints"].copy(), p["confs"].copy(), p["torso_h"]))
        for pid in rem:
            self.players.pop(pid, None)

        out.sort(key=lambda x: x[0])
        return out


class MoveEnetAdapter:
    def __init__(
        self,
        width,
        height,
        ckpt_path=DEFAULT_CKPT_PATH,
        min_speed=155.0,
        min_conf=0.22,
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
        self.draw_conf_off = float(min(0.16, max(0.12, min_conf * 0.64)))
        self.duel_mode = bool(duel_mode)
        self.wrist_indices = tuple(wrist_indices)
        self.eros_kernel = int(eros_kernel) | 1
        self.gauss_kernel = int(gauss_kernel) | 1
        self.async_mode = bool(async_mode)
        self.ckpt_path = resolve_checkpoint_path(ckpt_path)

        self.prev_wrists = {}
        self.frame_idx = 0
        self.last_skeletons = []     # Raw worker/CNN skeletons: [(pid, joints, confs, torso_h), ...]
        self.refined_skeletons = []  # 60 FPS IK + silhouette refined skeletons
        self.refiner = KinematicLimbRefiner(self.width, self.height, duel_mode=self.duel_mode)
        self._generation = 0

        # Hysteresis-locked ROI state (eliminates 60%+ frame-to-frame CNN grid wobble)
        self._locked_anchor = {}
        self._locked_roi = {}

        # Multiprocessing worker state (async_mode=True)
        self._shm = None
        self._ev_shm = None
        self._send_conn = None
        self._proc = None
        self._last_shm_seq = -1
        self._sent_seq = 0
        self._worker_failed_logged = False

        # In-process core (sync --tracker movenet mode)
        self._core = None

        if self.async_mode:
            self.start_async()
        else:
            self._core = _MoveEnetCore(
                width=self.width,
                height=self.height,
                ckpt_path=self.ckpt_path,
                min_conf=self.min_conf,
                duel_mode=self.duel_mode,
                wrist_indices=self.wrist_indices,
                eros_kernel=self.eros_kernel,
                gauss_kernel=self.gauss_kernel,
                cpu_threads=max(2, min(4, (os.cpu_count() or 4) // 2)),
            )

    def start_async(self):
        if self._proc is not None and self._proc.is_alive():
            return
        ctx = mp.get_context("spawn")
        self._shm = shared_memory.SharedMemory(create=True, size=_SHM_TOTAL_BYTES)
        struct.pack_into(_SHM_HEADER_FMT, self._shm.buf, 0, 0, self._generation, 0, 0, 0, 0)
        self._ev_shm = shared_memory.SharedMemory(create=True, size=_EV_SHM_TOTAL_BYTES)
        struct.pack_into(_EV_HDR_FMT, self._ev_shm.buf, 0, 0, self._generation)
        recv_conn, send_conn = ctx.Pipe(duplex=False)
        self._send_conn = send_conn
        self._sent_seq = 0
        self._worker_failed_logged = False
        self._proc = ctx.Process(
            target=_skeleton_worker_main,
            args=(
                self._shm.name,
                self._ev_shm.name,
                recv_conn,
                self.width,
                self.height,
                self.ckpt_path,
                self.min_conf,
                self.duel_mode,
                self.wrist_indices,
                self.eros_kernel,
                self.gauss_kernel,
            ),
            name="MoveEnetProcess",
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
                self._proc.join(timeout=1.5)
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
        self._locked_anchor.clear()
        self._locked_roi.clear()
        self.last_skeletons = []
        self.refined_skeletons = []
        self.refiner.reset()
        self.prev_wrists.clear()
        self.frame_idx = 0
        if self._core is not None:
            self._core.reset()
        if self._shm is not None:
            _, _, _, _, ready, ack = struct.unpack_from(_SHM_HEADER_FMT, self._shm.buf, 0)
            struct.pack_into(_SHM_HEADER_FMT, self._shm.buf, 0, 0, self._generation, 0, 0, ready, ack)

    def _poll_shm_skeletons(self):
        if self._shm is None:
            return self.last_skeletons
        active_slot, gen, count, seq, _, _ = struct.unpack_from(_SHM_HEADER_FMT, self._shm.buf, 0)
        if gen != self._generation:
            self.last_skeletons = []
            return self.last_skeletons
        if seq == self._last_shm_seq:
            return self.last_skeletons

        self._last_shm_seq = seq
        count = max(0, min(count, _MAX_SHM_SKELS))
        if count == 0:
            self.last_skeletons = []
            return self.last_skeletons

        slot_idx = 1 if active_slot == 1 else 0
        offset = _SHM_SLOT_OFFSET[slot_idx]
        arr = np.frombuffer(self._shm.buf, dtype=np.float32, count=count * _FLOATS_PER_SKEL, offset=offset)
        skeletons = []
        for i in range(count):
            base = i * _FLOATS_PER_SKEL
            pid = int(round(float(arr[base])))
            torso_h = float(arr[base + 1])
            if torso_h < 20.0:
                torso_h = float(self.height) * 0.28
            jdata = arr[base + 2 : base + _FLOATS_PER_SKEL].reshape(13, 3)
            skeletons.append((pid, jdata[:, :2].copy(), jdata[:, 2].copy(), torso_h))
        self.last_skeletons = skeletons
        return skeletons

    @staticmethod
    def _quant(val, step=16):
        return int(round(val / float(step))) * step

    def compute_rois(
        self,
        torso_x_raw=None,
        p1_x_mir=None,
        p2_x_mir=None,
        p1_has_body=True,
        p2_has_body=True,
        body_anchors_raw=None,
    ):
        """Compute dead-banded 16px-quantized ROIs [(pid, x0, x1, anchor_raw_x, opp_raw_x), ...]."""
        w, h = self.width, self.height
        hyst = 36.0 * max(1.0, min(float(w) / 640.0, float(h) / 480.0))

        if not self.duel_mode:
            if body_anchors_raw and len(body_anchors_raw) >= 2:
                sorted_b = sorted(body_anchors_raw[:_EV_MAX_ROIS], key=lambda item: float(item[1]))
                n_b = len(sorted_b)
                mids = []
                ovs = []
                for i in range(n_b - 1):
                    id_a, xa = int(sorted_b[i][0]), float(np.clip(sorted_b[i][1], 0.0, float(w)))
                    id_b, xb = int(sorted_b[i + 1][0]), float(np.clip(sorted_b[i + 1][1], 0.0, float(w)))
                    raw_mid = 0.5 * (xa + xb)
                    mkey = ("solo_mid", id_a, id_b)
                    prev_m = self._locked_anchor.get(mkey)
                    if prev_m is None or abs(raw_mid - prev_m) > hyst:
                        self._locked_anchor[mkey] = self._quant(raw_mid, 16)
                    mids.append(self._locked_anchor[mkey])
                    sep = abs(xb - xa)
                    ovs.append(int(np.clip(min(w * 0.08, sep * 0.22), 20, w * 0.09)))

                min_w = int(round(w * (0.44 if n_b == 2 else 0.30)))
                rois_out = []
                for i in range(n_b):
                    pid_i = int(sorted_b[i][0])
                    anc_i = float(np.clip(sorted_b[i][1], 0.0, float(w)))
                    x0 = 0 if i == 0 else max(0, int(mids[i - 1] - ovs[i - 1]))
                    x1 = w if i == n_b - 1 else min(w, int(mids[i] + ovs[i]))
                    if (x1 - x0) < min_w:
                        cx = int(round(anc_i))
                        x0 = max(0, min(w - min_w, cx - min_w // 2))
                        x1 = min(w, x0 + min_w)
                    # Nearest neighbor raw X for core/leg opponent-territory guard
                    opp_x = min(
                        (float(sorted_b[j][1]) for j in range(n_b) if j != i),
                        key=lambda ox: abs(ox - anc_i),
                    )
                    rois_out.append((pid_i, int(x0), int(x1), anc_i, float(opp_x)))
                return rois_out

            if body_anchors_raw and len(body_anchors_raw) == 1:
                pid0 = int(body_anchors_raw[0][0])
                anc = float(np.clip(body_anchors_raw[0][1], 0.0, float(w)))
            else:
                pid0 = 0
                anc = float(w) * 0.5 if torso_x_raw is None else float(np.clip(torso_x_raw, 0.0, float(w)))

            target_w = min(w, int(round(h * 1.36)))
            if target_w >= w - 16 or (torso_x_raw is None and not body_anchors_raw):
                return [(pid0, 0, w, anc, -1.0)]
            prev = self._locked_anchor.get(pid0)
            if prev is None or abs(anc - prev) > hyst:
                self._locked_anchor[pid0] = anc
                x0 = max(0, min(w - target_w, self._quant(anc - 0.5 * target_w, 16)))
                self._locked_roi[pid0] = (x0, x0 + target_w)
            x0, x1 = self._locked_roi[pid0]
            return [(pid0, x0, x1, anc, -1.0)]

        if p1_x_mir is None or p2_x_mir is None:
            half = w // 2
            ov = int(round(w * 0.08))
            return [
                (1, max(0, half - ov), w, w * 0.75, w * 0.25),
                (2, 0, min(w, half + ov), w * 0.25, w * 0.75),
            ]

        p1_raw = float(np.clip(w - p1_x_mir, 0.0, float(w)))
        p2_raw = float(np.clip(w - p2_x_mir, 0.0, float(w)))

        if p1_has_body and not p2_has_body:
            target_w = min(w, int(round(h * 1.36)))
            x0 = max(0, min(w - target_w, self._quant(p1_raw - 0.5 * target_w, 16)))
            return [(1, x0, x0 + target_w, p1_raw, -1.0)]

        if p2_has_body and not p1_has_body:
            target_w = min(w, int(round(h * 1.36)))
            x0 = max(0, min(w - target_w, self._quant(p2_raw - 0.5 * target_w, 16)))
            return [(2, x0, x0 + target_w, p2_raw, -1.0)]

        # Both players present: dead-banded midpoint (moves only when players drift > 36px!)
        mid_raw = 0.5 * (p1_raw + p2_raw)
        prev_mid = self._locked_anchor.get("mid")
        if prev_mid is None or abs(mid_raw - prev_mid) > hyst:
            self._locked_anchor["mid"] = self._quant(mid_raw, 16)
        lmid = self._locked_anchor["mid"]

        # Spacing-adaptive overlap: slightly wider reach visibility at normal spacing,
        # tighter crop when standing close side-by-side so opponent torso stays out of ROI.
        sep_raw = abs(p1_raw - p2_raw)
        ov = int(np.clip(min(w * 0.09, sep_raw * 0.24), 24, w * 0.10))
        min_w = int(round(w * 0.44))

        def _left_box():
            x1 = int(np.clip(lmid + ov, min_w, int(round(w * 0.74))))
            return 0, x1

        def _right_box():
            x0 = int(np.clip(lmid - ov, int(round(w * 0.26)), w - min_w))
            return x0, w

        if p2_raw <= p1_raw:
            p2_x0, p2_x1 = _left_box()
            p1_x0, p1_x1 = _right_box()
        else:
            p1_x0, p1_x1 = _left_box()
            p2_x0, p2_x1 = _right_box()

        return [(1, p1_x0, p1_x1, p1_raw, p2_raw), (2, p2_x0, p2_x1, p2_raw, p1_raw)]

    def get_worker_state(self):
        """Return worker health: 0=starting, 1=ready, -1=failed/exited."""
        if not self.async_mode:
            return 1 if self._core is not None else -1
        if self._shm is None or self._proc is None:
            return -1
        state = struct.unpack_from("<i", self._shm.buf, 16)[0]
        if state < 0 or not self._proc.is_alive():
            return -1
        return int(state)

    def submit_async(self, events, rois=None):
        """100% non-blocking lock-free SharedMemory ring handoff (~0.04 ms, zero Pipe blocking)."""
        if not self.async_mode or self._ev_shm is None or self._shm is None:
            return
        w_state = self.get_worker_state()
        if w_state < 0:
            if not self._worker_failed_logged:
                self._worker_failed_logged = True
                ec = self._proc.exitcode if self._proc is not None else None
                print(
                    f"[MoveEnetAdapter] WARNING: MoveEnet skeleton worker stopped unexpectedly "
                    f"(exitcode={ec}). Check that PyTorch ('torch') is installed in this Python environment. "
                    f"Continuing hand tracking without skeleton overlay.",
                    flush=True,
                )
            return

        active_rois = rois if rois is not None else self.compute_rois()
        if events is not None and events.size > 0:
            n_ev = int(events.size)
            if n_ev > _EV_MAX_EVENTS:
                step = (n_ev + _EV_MAX_EVENTS - 1) // _EV_MAX_EVENTS
                xs = np.ascontiguousarray(events["x"][::step], dtype=np.uint16)
                ys = np.ascontiguousarray(events["y"][::step], dtype=np.uint16)
            else:
                xs = np.ascontiguousarray(events["x"], dtype=np.uint16)
                ys = np.ascontiguousarray(events["y"], dtype=np.uint16)
        else:
            xs = np.empty(0, dtype=np.uint16)
            ys = np.empty(0, dtype=np.uint16)

        self._sent_seq += 1
        _write_ev_ring_slot(self._ev_shm.buf, self._generation, self._sent_seq, active_rois, xs, ys)

    def detect(self, events, dt, rois=None):
        """Synchronous MoveEnet detection (used when --tracker movenet is selected)."""
        if self._core is None:
            return []
        self.frame_idx += 1
        active_rois = rois if rois is not None else self.compute_rois()
        xs_ev = events["x"] if (events is not None and events.size > 0) else None
        occ_boxes = self._core.get_eros_persistence_boxes(active_rois, xs_ev) if active_rois else []
        eros_u8 = self._core.eros.update(events, occ_boxes_cam=occ_boxes)
        smoothed = self._core.infer_and_smooth(eros_u8, active_rois, dt=dt)
        self.last_skeletons = smoothed
        self.refined_skeletons = smoothed

        clusters = []
        w_f = float(self.width)
        h_f = float(self.height)

        for player_id, joints, confs, _ in smoothed:
            for joint_idx in self.wrist_indices:
                if joint_idx >= joints.shape[0]:
                    continue
                conf = float(confs[joint_idx])
                key = (player_id, joint_idx)
                if conf < self.min_conf:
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
        """Return latest raw worker MoveEnet pose priors [(pid, joints_raw, confs, torso_h), ...].

        Always returns worker-side CNN skeletons (never KinematicLimbRefiner outputs)
        so upstream 1v1 hand-ownership scoring remains strictly acyclic.
        """
        if self.async_mode:
            return self._poll_shm_skeletons()
        return self.last_skeletons

    def update_and_draw(
        self,
        mirrored_frame,
        clusters=(),
        cell_fill_raw=None,
        occupied_raw_xs=(),
        dt=0.016666,
    ):
        """Fuse latest MoveEnet priors with live 60 FPS clusters & event silhouette, then render."""
        raw_skeletons = self._poll_shm_skeletons() if self.async_mode else self.last_skeletons
        if cell_fill_raw is not None:
            skeletons = self.refiner.refine(
                raw_skeletons,
                clusters,
                cell_fill_raw,
                occupied_raw_xs,
                dt=dt,
            )
            self.refined_skeletons = skeletons
        else:
            skeletons = raw_skeletons
            self.refined_skeletons = skeletons

        if skeletons:
            self._render_skeletons(mirrored_frame, skeletons)

    def draw_debug(self, mirrored_frame):
        """Backwards-compatible debug draw (renders latest refined or raw skeletons)."""
        skeletons = self.refined_skeletons if self.refined_skeletons else (
            self._poll_shm_skeletons() if self.async_mode else self.last_skeletons
        )
        if skeletons:
            self._render_skeletons(mirrored_frame, skeletons)

    def _render_skeletons(self, mirrored_frame, skeletons):
        """Render clean, simple connected colored lines for player skeletons onto the mirrored frame."""
        w, h = self.width, self.height
        scale = max(1.0, float(w) / 640.0)
        line_thick = max(2, int(round(3.0 * scale)))
        th = self.draw_conf_off

        # Distinct co-op colors when multiple people appear in Solo mode (first person stays Cyan);
        # in 1v1 Duel mode keep P1=Cyan and P2=Orange-Gold.
        solo_palette = (
            (0, 232, 255),    # Person 0: Cyan
            (60, 245, 160),   # Person 1: Emerald/Mint
            (255, 215, 60),   # Person 2: Gold
            (255, 105, 220),  # Person 3: Magenta
        )

        for item in skeletons:
            player_id, joints, confs = item[0], item[1], item[2]
            torso_h = float(item[3]) if len(item) >= 4 else float(h) * 0.28

            if self.duel_mode:
                bone_col = (255, 138, 36) if player_id == 2 else (0, 232, 255)
            else:
                bone_col = solo_palette[int(player_id) % len(solo_palette)]

            pts = []
            valid = []
            for j in range(joints.shape[0]):
                mx = int(np.clip(round((w - 1) - float(joints[j, 0])), 0, w - 1))
                py = int(np.clip(round(float(joints[j, 1])), 0, h - 1))
                pts.append((mx, py))
                valid.append(float(confs[j]) >= th)

            bones_to_draw = []
            for a, b in SKELETON_BONES:
                if a < len(pts) and b < len(pts) and valid[a] and valid[b]:
                    if (a, b) in ((1, 6), (2, 5)):
                        max_l = torso_h * 1.38
                    else:
                        max_l = torso_h * 1.18
                    if np.hypot(pts[a][0] - pts[b][0], pts[a][1] - pts[b][1]) <= max_l:
                        bones_to_draw.append((pts[a], pts[b]))

            # Neck connector from shoulder midpoint (1, 2) to head (0)
            if len(pts) > 2 and valid[0] and valid[1] and valid[2]:
                nx = (pts[1][0] + pts[2][0]) // 2
                ny = (pts[1][1] + pts[2][1]) // 2
                if pts[0][1] < ny + 2 and np.hypot(pts[0][0] - nx, pts[0][1] - ny) <= torso_h * 0.78:
                    bones_to_draw.append(((nx, ny), pts[0]))

            if len(bones_to_draw) < 3:
                continue

            for p0, p1 in bones_to_draw:
                cv2.line(mirrored_frame, p0, p1, bone_col, line_thick, cv2.LINE_AA)
