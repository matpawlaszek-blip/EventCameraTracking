import argparse
import collections
import copy
import datetime
import glob
import json
import math
import os
import socket
import struct
import sys
import time
import traceback

import cv2
import numpy as np

from event_stream_server import (
    GRID_H,
    GRID_W,
    MAGIC,
    MetavisionHandTracker,
    get_light_wood_bg,
    open_events_iterator_with_fallback,
)
from movenet_adapter import SKELETON_BONES


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CONFIG_PATH = os.path.join(SCRIPT_DIR, "debug_config.json")

DEFAULT_CONFIG = {
    "mode": "raw",
    "raw_file": "auto",
    "duel_mode": False,
    "tracker": "flow",
    "ckpt": "models/yolo26l-pose.pt",
    "movenet_device": "auto",
    "delta_t": 16666,
    "denoise": True,
    "min_speed": 155.0,
    "min_thickness": 260.0,
    "max_hands": 2,
    "sway_filter": True,
    "draw_skeleton": True,
    "skeleton_assist": True,
    "movenet_conf": 0.30,
    "background": "wood",
    "window_scale": 1.5,
    "playback_speed": 1.0,
    "loop_raw": True,
    "output_dir": "debug_output",
    "auto_log_jsonl": False,
    "serve_unity": False,
    "unity_port": 5055,
    "overlays": {
        "hands": True,
        "trails": True,
        "velocity": True,
        "skeleton_refined": True,
        "skeleton_raw": False,
        "anchors_rois": True,
        "torso_sway": False,
        "optical_flow": False,
        "activity_heatmap": False,
        "geodesics": False,
        "motion_grid": False,
        "candidates": False,
        "hud": True,
        "sidebar": True,
    },
}

PLAYBACK_SPEEDS = (0.1, 0.25, 0.5, 1.0, 2.0, 0.0)  # 0.0 = uncapped MAX
BACKGROUNDS = ("wood", "dark", "gray", "e2vid")
JOINT_NAMES = (
    "head", "shR", "shL", "elR", "elL", "hipL", "hipR",
    "wrR", "wrL", "knR", "knL", "ftR", "ftL",
)

# BGR palette matching Unity / PoseEngine colors
COL_CYAN = (255, 232, 0)
COL_ORANGE = (36, 138, 255)
COL_SOLO_BGR = (
    (255, 232, 0),    # Person 0: Cyan
    (160, 245, 60),   # Person 1: Emerald
    (60, 215, 255),   # Person 2: Gold
    (220, 105, 255),  # Person 3: Magenta
    (255, 175, 120),  # Person 4: Sky Blue
    (75, 145, 255),   # Person 5: Coral
    (90, 255, 185),   # Person 6: Lime
    (255, 145, 195),  # Person 7: Lavender
)


def _deep_merge(base, override):
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def discover_raw_files():
    raw_dir = os.path.join(SCRIPT_DIR, "raw_recordings")
    if not os.path.isdir(raw_dir):
        return []
    files = sorted(glob.glob(os.path.join(raw_dir, "*.raw")))
    return [os.path.relpath(f, SCRIPT_DIR).replace("\\", "/") for f in files]


def read_parent_config_raw_file():
    """Read RAW_FILE from ../config.txt if accessible (mirrors Unity EventCameraManager)."""
    cfg_path = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "config.txt"))
    try:
        if not os.path.isfile(cfg_path):
            return None
        with open(cfg_path, "r", encoding="utf-8", errors="ignore") as f:
            for raw_line in f:
                line = raw_line.strip()
                if not line or line.startswith(("#", ";", "//")) or "=" not in line:
                    continue
                key, val = line.split("=", 1)
                key = key.strip().upper()
                val = val.strip().strip('"').strip("'").strip()
                if key in ("RAW_FILE", "RAW_PATH") and val:
                    return val
    except OSError:
        return None
    return None


def resolve_raw_file(requested, available_raws):
    if requested and requested.lower() != "auto":
        cand_paths = [
            requested,
            os.path.join(SCRIPT_DIR, requested),
            os.path.join(SCRIPT_DIR, "raw_recordings", requested),
        ]
        for c in cand_paths:
            if os.path.isfile(c):
                try:
                    rel = os.path.relpath(c, SCRIPT_DIR).replace("\\", "/")
                    if not rel.startswith(".."):
                        return rel
                except ValueError:
                    pass
                return os.path.abspath(c)

    parent_raw = read_parent_config_raw_file()
    if parent_raw:
        for c in (
            os.path.join(SCRIPT_DIR, "raw_recordings", parent_raw),
            os.path.join(SCRIPT_DIR, parent_raw),
            parent_raw,
        ):
            if os.path.isfile(c):
                try:
                    rel = os.path.relpath(c, SCRIPT_DIR).replace("\\", "/")
                    if not rel.startswith(".."):
                        return rel
                except ValueError:
                    pass
                return os.path.abspath(c)

    if available_raws:
        return available_raws[-1]
    return requested or ""


def load_debug_config(config_path):
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    if config_path and os.path.isfile(config_path):
        try:
            with open(config_path, "r", encoding="utf-8") as f:
                user_cfg = json.load(f)
            cfg = _deep_merge(cfg, user_cfg)
        except Exception as exc:
            print(f"[DebugTracker] Warning: failed to load '{config_path}': {exc}", flush=True)
    return cfg


def save_debug_config(config_path, cfg):
    try:
        with open(config_path, "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2)
            f.write("\n")
        return True
    except Exception as exc:
        print(f"[DebugTracker] Warning: failed to save '{config_path}': {exc}", flush=True)
        return False


class OptionalUnityMirror:
    """Optional non-blocking EVS2 TCP streamer so Unity can connect while debugging live."""

    def __init__(self, port=5055):
        self.port = int(port)
        self.server = None
        self.conn = None
        self.client_addr = None

    def start(self):
        if self.server is not None:
            return
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("127.0.0.1", self.port))
        srv.listen(1)
        srv.setblocking(False)
        self.server = srv
        print(f"[DebugTracker] Unity EVS2 TCP mirror listening on 127.0.0.1:{self.port}", flush=True)

    def _poll_accept(self):
        if self.server is None or self.conn is not None:
            return
        try:
            conn, addr = self.server.accept()
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            conn.settimeout(0.05)
            self.conn = conn
            self.client_addr = addr
            print(f"[DebugTracker] Unity mirror client connected from {addr}", flush=True)
        except BlockingIOError:
            pass
        except OSError:
            pass

    def send_frame(self, width, height, frame_bottom_up, motion_grid, clusters):
        self._poll_accept()
        if self.conn is None:
            return False
        try:
            frame_view = memoryview(frame_bottom_up).cast("B")
            grid_bytes = motion_grid.tobytes()
            header = struct.pack(
                "<4sHHHHHi",
                MAGIC,
                int(width),
                int(height),
                GRID_W,
                GRID_H,
                len(clusters),
                len(frame_view),
            )
            cbuf = bytearray()
            for u, v, vu, vv, intensity, pid in clusters:
                cbuf += struct.pack("<5fi", u, v, vu, vv, intensity, int(pid))
            self.conn.sendall(header + bytes(cbuf) + grid_bytes)
            self.conn.sendall(frame_view)
            return True
        except Exception:
            self._drop_client()
            return False

    def _drop_client(self):
        if self.conn is not None:
            try:
                self.conn.close()
            except Exception:
                pass
            self.conn = None
            self.client_addr = None
            print("[DebugTracker] Unity mirror client disconnected.", flush=True)

    def close(self):
        self._drop_client()
        if self.server is not None:
            try:
                self.server.close()
            except Exception:
                pass
            self.server = None


class DebugOutputManager:
    """Manages screenshots, JSON frame dumps, JSONL telemetry logs, and MP4 debug video recording."""

    def __init__(self, output_dir):
        self.output_dir = output_dir if os.path.isabs(output_dir) else os.path.join(SCRIPT_DIR, output_dir)
        os.makedirs(self.output_dir, exist_ok=True)
        self._jsonl_file = None
        self.jsonl_path = None
        self._video_writer = None
        self.video_path = None
        self._video_size = None

    @property
    def logging_active(self):
        return self._jsonl_file is not None

    @property
    def recording_active(self):
        return self._video_writer is not None

    @staticmethod
    def _stamp():
        return datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]

    def toggle_jsonl(self):
        if self._jsonl_file is not None:
            path = self.jsonl_path
            self.stop_jsonl()
            return False, path
        path = os.path.join(self.output_dir, f"trace_{self._stamp()}.jsonl")
        self._jsonl_file = open(path, "w", encoding="utf-8")
        self.jsonl_path = path
        return True, path

    def stop_jsonl(self):
        if self._jsonl_file is not None:
            try:
                self._jsonl_file.flush()
                self._jsonl_file.close()
            except Exception:
                pass
            self._jsonl_file = None
            self.jsonl_path = None

    def write_jsonl_record(self, record):
        if self._jsonl_file is not None:
            self._jsonl_file.write(json.dumps(record, separators=(",", ":")) + "\n")

    def toggle_video(self, frame_shape, fps=60.0):
        if self._video_writer is not None:
            path = self.video_path
            self.stop_video()
            return False, path
        h, w = int(frame_shape[0]), int(frame_shape[1])
        path = os.path.join(self.output_dir, f"debug_{self._stamp()}.mp4")
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(path, fourcc, max(10.0, float(fps)), (w, h))
        if not writer.isOpened():
            path = os.path.join(self.output_dir, f"debug_{self._stamp()}.avi")
            fourcc = cv2.VideoWriter_fourcc(*"MJPG")
            writer = cv2.VideoWriter(path, fourcc, max(10.0, float(fps)), (w, h))
        if not writer.isOpened():
            return False, None
        self._video_writer = writer
        self.video_path = path
        self._video_size = (w, h)
        return True, path

    def write_video_frame(self, bgr_frame):
        if self._video_writer is None:
            return
        h, w = bgr_frame.shape[:2]
        if (w, h) != self._video_size:
            bgr_frame = cv2.resize(bgr_frame, self._video_size, interpolation=cv2.INTER_LINEAR)
        self._video_writer.write(bgr_frame)

    def stop_video(self):
        if self._video_writer is not None:
            try:
                self._video_writer.release()
            except Exception:
                pass
            self._video_writer = None
            self.video_path = None
            self._video_size = None

    def save_snapshot(self, bgr_frame, record):
        stamp = self._stamp()
        png_path = os.path.join(self.output_dir, f"snap_{stamp}.png")
        json_path = os.path.join(self.output_dir, f"snap_{stamp}.json")
        cv2.imwrite(png_path, bgr_frame)
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(record, f, indent=2)
            f.write("\n")
        return png_path, json_path

    def close(self):
        self.stop_jsonl()
        self.stop_video()


def build_frame_record(frame_idx, sim_time_s, source_label, tracker, clusters, fps_ema):
    dbg = tracker.last_debug or {}
    rec = {
        "frame": int(frame_idx),
        "sim_time_s": round(float(sim_time_s), 4),
        "source": source_label,
        "duel_mode": bool(tracker.duel_mode),
        "tracker_type": tracker.tracker_type,
        "fps": round(float(fps_ema), 2),
        "raw_events": int(dbg.get("raw_events_count", 0)),
        "clean_events": int(dbg.get("clean_events_count", 0)),
        "flow_vectors": int(dbg.get("flow_count", 0)),
        "timings_ms": {
            k: round(float(v), 3) for k, v in (dbg.get("stage_timings_ms") or {}).items()
        },
        "params": {
            "denoise": bool(tracker.denoise),
            "sway_filter": bool(tracker.sway_filter),
            "min_speed": round(float(tracker.min_speed), 1),
            "min_thickness": round(float(tracker.min_thickness), 1),
            "max_hands": int(tracker.max_hands),
            "skeleton_assist": bool(tracker.skeleton_assist),
        },
        "clusters": [
            {
                "u": round(float(u), 4),
                "v": round(float(v), 4),
                "vu": round(float(vu), 4),
                "vv": round(float(vv), 4),
                "intensity": round(float(inten), 3),
                "player_id": int(pid),
            }
            for (u, v, vu, vv, inten, pid) in clusters
        ],
    }

    if tracker.duel_mode and tracker.duel_tracker is not None:
        dt_obj = tracker.duel_tracker
        rec["duel"] = {
            "p1_x": round(float(dt_obj.p1_x), 1),
            "p2_x": round(float(dt_obj.p2_x), 1),
            "p1_has_body": bool(dt_obj.p1_has_body),
            "p2_has_body": bool(dt_obj.p2_has_body),
            "two_players_timer": int(dt_obj.two_players_timer),
            "skel_both_timer": int(dt_obj.skel_both_timer),
            "fill_gain": round(float(dt_obj.fill_gain), 3),
            "fast_gain": round(float(dt_obj.fast_gain), 3),
            "tracks": [
                {
                    "id": int(t.track_id),
                    "pid": int(t.player_id),
                    "mx": round(float(t.mx), 1),
                    "py": round(float(t.py), 1),
                    "vx": round(float(t.vx), 1),
                    "vy": round(float(t.vy), 1),
                    "llr": round(float(t.llr), 2),
                    "age": int(t.age),
                    "missed": int(t.missed),
                    "crossed": bool(t.crossed_cleanly),
                    "home": int(t.home_frames),
                }
                for t in dt_obj.tracks
            ],
            "candidates": dbg.get("duel_candidates") or [],
        }
    elif tracker.solo_body_tracker is not None:
        rec["solo"] = {
            "torso_x_raw": round(float(tracker.torso_x_center), 1),
            "coop_people": int(tracker.solo_coop_people),
            "bodies": [
                {
                    "id": int(b["id"]),
                    "x_raw": round(float(b["x"]), 1),
                    "ttl": int(b["ttl"]),
                    "age": int(b["age"]),
                    "silent": int(b["silent"]),
                }
                for b in tracker.solo_body_tracker.bodies
            ],
        }

    if tracker.movenet_adapter is not None:
        mn = tracker.movenet_adapter
        rec["movenet"] = {
            "worker_state": int(mn.get_worker_state()),
            "raw_skeleton_count": len(mn.last_skeletons),
            "refined_skeleton_count": len(mn.refined_skeletons),
            "rois": [
                {"pid": int(r[0]), "x0": int(r[1]), "x1": int(r[2]), "anchor_raw": round(float(r[3]), 1)}
                for r in (dbg.get("rois") or [])
            ],
        }

    return rec


def _draw_dashed_line(img, pt1, pt2, color, thickness=1, dash_len=6):
    x1, y1 = float(pt1[0]), float(pt1[1])
    x2, y2 = float(pt2[0]), float(pt2[1])
    dist = math.hypot(x2 - x1, y2 - y1)
    if dist < 1.0:
        return
    steps = max(1, int(dist // dash_len))
    for i in range(0, steps, 2):
        t0 = i / float(steps)
        t1 = min(1.0, (i + 1) / float(steps))
        p0 = (int(round(x1 + (x2 - x1) * t0)), int(round(y1 + (y2 - y1) * t0)))
        p1 = (int(round(x1 + (x2 - x1) * t1)), int(round(y1 + (y2 - y1) * t1)))
        cv2.line(img, p0, p1, color, thickness, cv2.LINE_AA)


class DebugRenderer:
    """Renders mirrored event frames, diagnostic overlays, cursor inspector, and telemetry sidebar."""

    SIDEBAR_W = 350
    STATUS_BAR_H = 30

    def __init__(self, width, height, window_scale=1.5):
        self.w = int(width)
        self.h = int(height)
        self.scale = self._compute_display_scale(self.w, self.h, window_scale)
        self.disp_w = int(round(self.w * self.scale))
        self.disp_h = int(round(self.h * self.scale))
        self.trails = collections.defaultdict(lambda: collections.deque(maxlen=18))
        self.timing_hist = collections.deque(maxlen=90)
        self.mouse_pos = None  # (disp_x, disp_y)
        self._wood_bgr_cache = None

    @staticmethod
    def _compute_display_scale(w, h, requested_scale):
        scale = max(0.5, float(requested_scale))
        # Clamp oversized HD streams so window + sidebar fits nicely on standard 1080p monitors
        if w * scale > 1200:
            scale = 1200.0 / float(w)
        if h * scale > 820:
            scale = min(scale, 820.0 / float(h))
        return scale

    def reset_trails(self):
        self.trails.clear()
        self.timing_hist.clear()

    def record_frame_time(self, total_ms):
        self.timing_hist.append(float(total_ms))

    @staticmethod
    def _put_pill_text(img, text, org, color, font_scale=0.42, bg_color=(16, 18, 22)):
        (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
        x, y = int(org[0]), int(org[1])
        x0 = max(0, x - 3)
        y0 = max(0, y - th - 2)
        x1 = min(img.shape[1] - 1, x + tw + 4)
        y1 = min(img.shape[0] - 1, y + base + 2)
        if x1 > x0 and y1 > y0:
            sub = img[y0:y1, x0:x1]
            bg = np.full_like(sub, bg_color)
            img[y0:y1, x0:x1] = (0.28 * sub + 0.72 * bg).astype(np.uint8)
        cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, 1, cv2.LINE_AA)

    def _get_wood_bgr(self):
        if self._wood_bgr_cache is None or self._wood_bgr_cache.shape[:2] != (self.h, self.w):
            wood_rgb = get_light_wood_bg(self.h, self.w)
            self._wood_bgr_cache = cv2.cvtColor(wood_rgb, cv2.COLOR_RGB2BGR)
        return self._wood_bgr_cache

    def _build_base_canvas_bgr(self, frame_bottom_up, dbg, background, draw_refined_skel, tracker=None):
        if background == "wood" and draw_refined_skel:
            # Exact pixel-for-pixel Unity camera frame (converted from bottom-up RGB -> top-down BGR)
            return cv2.cvtColor(frame_bottom_up[::-1], cv2.COLOR_RGB2BGR)

        if background == "e2vid":
            prev = getattr(getattr(tracker, "movenet_adapter", None), "last_e2vid_preview", None)
            if prev is not None and prev.size > 0:
                mir = np.fliplr(prev)
                gray = cv2.resize(mir, (self.w, self.h), interpolation=cv2.INTER_LINEAR)
                return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            return np.full((self.h, self.w, 3), 127, dtype=np.uint8)

        if background == "wood":
            base = self._get_wood_bgr().copy()
            on_col = (240, 252, 255)   # warm white (BGR)
            off_col = (5, 14, 26)      # dark ink (BGR)
        elif background == "dark":
            base = np.full((self.h, self.w, 3), (22, 19, 16), dtype=np.uint8)
            on_col = (255, 245, 220)   # crisp ice-white (BGR)
            off_col = (95, 145, 235)   # warm amber-orange (BGR)
        else:  # gray
            base = np.full((self.h, self.w, 3), 127, dtype=np.uint8)
            on_col = (255, 255, 255)
            off_col = (0, 0, 0)

        ev_tuple = dbg.get("render_events_xy_p") if dbg else None
        if ev_tuple is not None:
            xk, yk, pk = ev_tuple
            if xk.size > 0:
                base[yk[~pk], xk[~pk]] = off_col
                base[yk[pk], xk[pk]] = on_col
        return base

    def _overlay_pixel_layers(self, base_bgr, tracker, dbg, motion_grid, overlays):
        h, w = self.h, self.w

        # 7. Activity heatmap (fast5 / thick5)
        if overlays.get("activity_heatmap") and dbg and dbg.get("fast5") is not None:
            fast5_m = np.fliplr(dbg["fast5"])
            thick5_m = np.fliplr(dbg["thick5"])
            req_f = max(1.0, float(dbg.get("req_fast", 65.0)))
            req_t = max(1.0, float(dbg.get("req_thick", 260.0)))
            norm = np.clip(0.5 * (fast5_m / (req_f * 2.2)) + 0.5 * (thick5_m / (req_t * 2.2)), 0.0, 1.0)
            u8 = (norm * 255.0).astype(np.uint8)
            hm_small = cv2.applyColorMap(u8, cv2.COLORMAP_INFERNO)
            hm_full = cv2.resize(hm_small, (w, h), interpolation=cv2.INTER_NEAREST)
            active = cv2.resize((norm >= 0.14).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
            if active.any():
                base_bgr[active] = (0.50 * base_bgr[active] + 0.50 * hm_full[active]).astype(np.uint8)

        # 8. 1v1 Duel shoulder-geodesic ownership map
        if overlays.get("geodesics") and tracker.duel_mode and tracker.duel_tracker is not None:
            dt_obj = tracker.duel_tracker
            dt_obj._ensure_geodesics_computed()
            d1 = dt_obj.dist_p1
            d2 = dt_obj.dist_p2
            geo_vis = np.zeros((d1.shape[0], d1.shape[1], 3), dtype=np.uint8)
            valid_1 = d1 < 36.0
            valid_2 = d2 < 36.0
            p1_wins = valid_1 & ((~valid_2) | (d1 < d2 - 0.5))
            p2_wins = valid_2 & ((~valid_1) | (d2 < d1 - 0.5))
            tie = valid_1 & valid_2 & (~p1_wins) & (~p2_wins)

            s1 = np.clip(1.0 - d1 / 36.0, 0.2, 1.0)
            s2 = np.clip(1.0 - d2 / 36.0, 0.2, 1.0)
            geo_vis[p1_wins, 0] = (255.0 * s1[p1_wins]).astype(np.uint8)
            geo_vis[p1_wins, 1] = (210.0 * s1[p1_wins]).astype(np.uint8)
            geo_vis[p2_wins, 1] = (140.0 * s2[p2_wins]).astype(np.uint8)
            geo_vis[p2_wins, 2] = (255.0 * s2[p2_wins]).astype(np.uint8)
            geo_vis[tie] = (220, 80, 220)

            geo_full = cv2.resize(geo_vis, (w, h), interpolation=cv2.INTER_NEAREST)
            mask = cv2.resize((valid_1 | valid_2).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
            if mask.any():
                base_bgr[mask] = (0.58 * base_bgr[mask] + 0.42 * geo_full[mask]).astype(np.uint8)

        # 5. Torso & Sway Filter masks (RAW coords -> fliplr!)
        if overlays.get("torso_sway") and dbg:
            t_mask = dbg.get("torso_mask")
            if t_mask is not None and t_mask.any():
                tm_full = cv2.resize(np.fliplr(t_mask).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
                tint = np.array([30, 30, 220], dtype=np.float32)  # red
                base_bgr[tm_full] = (0.68 * base_bgr[tm_full] + 0.32 * tint).astype(np.uint8)

            sw_cols = dbg.get("sway_cooldown_cols")
            if sw_cols is not None and (sw_cols > 0).any():
                sw_mir = (sw_cols[::-1] > 0).astype(np.uint8)[None, :]
                sw_full = cv2.resize(sw_mir, (w, h), interpolation=cv2.INTER_NEAREST) > 0
                tint_sw = np.array([220, 40, 220], dtype=np.float32)  # magenta
                base_bgr[sw_full] = (0.72 * base_bgr[sw_full] + 0.28 * tint_sw).astype(np.uint8)

            halo = dbg.get("protected_halo")
            if halo is not None and halo.any():
                h_full = cv2.resize(np.fliplr(halo).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
                tint_h = np.array([60, 235, 80], dtype=np.float32)  # green
                base_bgr[h_full] = (0.72 * base_bgr[h_full] + 0.28 * tint_h).astype(np.uint8)

        # 9. Unity 32x24 Motion Grid overlay (flipud because v=0 is bottom)
        if overlays.get("motion_grid") and motion_grid is not None:
            mg_topdown = motion_grid[::-1, :]
            mg_full = cv2.resize(mg_topdown, (w, h), interpolation=cv2.INTER_NEAREST)
            nz = mg_full > 0
            if nz.any():
                col_mg = cv2.applyColorMap(mg_full, cv2.COLORMAP_JET)
                base_bgr[nz] = (0.55 * base_bgr[nz] + 0.45 * col_mg[nz]).astype(np.uint8)

    def _draw_skeleton_list(self, canvas, skeletons, duel_mode, raw_style=False, conf_thresh=0.20):
        s = self.scale
        w, h = self.w, self.h
        thick = max(1, int(round((1.5 if raw_style else 2.6) * s)))
        j_rad = max(3, int(round(3.4 * s)))

        for item in skeletons:
            pid, joints, confs = int(item[0]), item[1], item[2]
            torso_h = float(item[3]) if len(item) >= 4 else float(h) * 0.28
            if raw_style:
                col = (180, 255, 180) if not duel_mode else ((255, 255, 140) if pid != 2 else (140, 210, 255))
            else:
                col = (COL_ORANGE if pid == 2 else COL_CYAN) if duel_mode else COL_SOLO_BGR[pid % len(COL_SOLO_BGR)]

            pts = []
            valid = []
            th_conf = float(conf_thresh)
            for j in range(joints.shape[0]):
                mx = ((w - 1.0) - float(joints[j, 0])) * s
                py = float(joints[j, 1]) * s
                pts.append((int(round(mx)), int(round(py))))
                valid.append(float(confs[j]) >= th_conf)

            active_j = set()
            bones = []
            for a, b in SKELETON_BONES:
                if a < len(pts) and b < len(pts) and valid[a] and valid[b]:
                    max_l = torso_h * 1.48 * s
                    if math.hypot(pts[a][0] - pts[b][0], pts[a][1] - pts[b][1]) <= max_l * (1.20 if raw_style else 1.0):
                        bones.append((pts[a], pts[b]))
                        active_j.add(a)
                        active_j.add(b)

            # Neck -> Head
            if len(pts) > 2 and valid[0] and valid[1] and valid[2]:
                nx = (pts[1][0] + pts[2][0]) // 2
                ny = (pts[1][1] + pts[2][1]) // 2
                if math.hypot(pts[0][0] - nx, pts[0][1] - ny) <= torso_h * 1.05 * s:
                    bones.append(((nx, ny), pts[0]))
                    active_j.add(0)
            elif len(pts) > 2 and valid[0] and (valid[1] or valid[2]):
                sh_i = 1 if valid[1] else 2
                if math.hypot(pts[0][0] - pts[sh_i][0], pts[0][1] - pts[sh_i][1]) <= torso_h * 1.15 * s:
                    bones.append((pts[sh_i], pts[0]))
                    active_j.add(0)
                    active_j.add(sh_i)

            if raw_style:
                for p0, p1 in bones:
                    _draw_dashed_line(canvas, p0, p1, col, thick, dash_len=7)
            else:
                for p0, p1 in bones:
                    cv2.line(canvas, p0, p1, (18, 18, 22), thick + 2, cv2.LINE_AA)
                for p0, p1 in bones:
                    cv2.line(canvas, p0, p1, col, thick, cv2.LINE_AA)
                for j in active_j:
                    r = j_rad + (1 if j == 0 else 0)
                    cv2.circle(canvas, pts[j], r + 1, (18, 18, 22), -1, cv2.LINE_AA)
                    cv2.circle(canvas, pts[j], r, (255, 255, 255) if j in (7, 8) else col, -1, cv2.LINE_AA)

            if raw_style:
                for j in range(min(13, len(pts))):
                    c = float(confs[j])
                    if c < th_conf:
                        continue
                    r = 4 if j in (7, 8) else 3
                    jcol = (80, 255, 120) if c >= 0.45 else ((60, 220, 255) if c >= 0.28 else (90, 120, 255))
                    cv2.circle(canvas, pts[j], r, jcol, -1, cv2.LINE_AA)
                    if j in (0, 1, 2, 3, 4, 7, 8):
                        lbl = f"{JOINT_NAMES[j]}:{c:.2f}"
                        cv2.putText(
                            canvas, lbl, (pts[j][0] + 5, pts[j][1] - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.35, (15, 15, 15), 2, cv2.LINE_AA,
                        )
                        cv2.putText(
                            canvas, lbl, (pts[j][0] + 5, pts[j][1] - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.35, jcol, 1, cv2.LINE_AA,
                        )

    def _draw_vector_overlays(self, canvas, tracker, dbg, clusters, overlays, background):
        s = self.scale
        w, h = self.w, self.h
        sk_th = tracker.movenet_adapter.draw_conf_off if tracker.movenet_adapter is not None else 0.20

        # 2. Refined skeleton when background != wood (wood already had it rendered by tracker)
        if (
            overlays.get("skeleton_refined")
            and background != "wood"
            and tracker.movenet_adapter is not None
            and tracker.movenet_adapter.refined_skeletons
        ):
            self._draw_skeleton_list(
                canvas, tracker.movenet_adapter.refined_skeletons, tracker.duel_mode, raw_style=False, conf_thresh=sk_th
            )

        # 3. Raw neural CNN skeleton + confidences
        if overlays.get("skeleton_raw") and tracker.movenet_adapter is not None:
            raw_skels = tracker.movenet_adapter.last_skeletons
            if raw_skels:
                self._draw_skeleton_list(canvas, raw_skels, tracker.duel_mode, raw_style=True, conf_thresh=sk_th)

        # 6. Sparse optical flow vectors (RAW -> mirrored)
        if overlays.get("optical_flow") and dbg and dbg.get("flow") is not None:
            fl = dbg["flow"]
            n_fl = int(fl.size)
            if n_fl > 0:
                step = max(1, n_fl // 450)
                sub = fl[::step]
                min_spd = float(tracker.min_speed)
                for ev in sub:
                    vx_m = -float(ev["vx"])
                    vy_m = float(ev["vy"])
                    spd = math.hypot(vx_m, vy_m)
                    if spd < 35.0:
                        continue
                    mx = ((w - 1.0) - float(ev["x"])) * s
                    py = float(ev["y"]) * s
                    vec_scale = min(32.0 * s, (spd * 0.045) * s) / max(spd, 1e-3)
                    ex = int(round(mx + vx_m * vec_scale))
                    ey = int(round(py + vy_m * vec_scale))
                    col = (80, 255, 120) if spd >= min_spd else (220, 140, 70)
                    cv2.arrowedLine(
                        canvas, (int(round(mx)), int(round(py))), (ex, ey),
                        col, 1, cv2.LINE_AA, tipLength=0.30,
                    )

        # 9. Motion grid cell lines
        if overlays.get("motion_grid"):
            cw = self.disp_w / float(GRID_W)
            ch = self.disp_h / float(GRID_H)
            for gx in range(1, GRID_W):
                x = int(round(gx * cw))
                cv2.line(canvas, (x, 0), (x, self.disp_h), (70, 70, 70), 1)
            for gy in range(1, GRID_H):
                y = int(round(gy * ch))
                cv2.line(canvas, (0, y), (self.disp_w, y), (70, 70, 70), 1)

        # 4. Tracked Person Bounding Boxes & Duel Anchors
        if overlays.get("anchors_rois"):
            hud_top = 30 if overlays.get("hud", True) else 4
            bboxes = getattr(tracker.movenet_adapter, "last_bboxes", None) if tracker.movenet_adapter is not None else None
            if bboxes:
                for bpid, bx1, by1, bx2, by2, bscore in bboxes:
                    mx0 = max(0, min(self.disp_w - 1, int(round(((w - 1.0) - bx2) * s))))
                    mx1 = max(0, min(self.disp_w - 1, int(round(((w - 1.0) - bx1) * s))))
                    my0 = max(hud_top, min(self.disp_h - 1, int(round(by1 * s))))
                    my1 = max(hud_top, min(self.disp_h - 1, int(round(by2 * s))))
                    col = (COL_ORANGE if bpid == 2 else COL_CYAN) if tracker.duel_mode else COL_SOLO_BGR[bpid % len(COL_SOLO_BGR)]
                    cv2.rectangle(canvas, (mx0, my0), (mx1, my1), col, 1, cv2.LINE_AA)
                    lbl = f"P{bpid} {bscore:.2f}" if tracker.duel_mode else f"ID#{bpid} {bscore:.2f}"
                    self._put_pill_text(canvas, lbl, (mx0 + 4, max(hud_top + 14, my0 + 14)), col, font_scale=0.40)

            if tracker.duel_mode and tracker.duel_tracker is not None:
                dt_obj = tracker.duel_tracker
                p1x = int(round(dt_obj.p1_x * s))
                p2x = int(round(dt_obj.p2_x * s))
                midx = int(round(0.5 * (dt_obj.p1_x + dt_obj.p2_x) * s))
                _draw_dashed_line(canvas, (midx, hud_top), (midx, self.disp_h), (190, 190, 190), 1, dash_len=8)
                cv2.line(canvas, (p1x, hud_top), (p1x, self.disp_h), COL_CYAN if dt_obj.p1_has_body else (110, 110, 110), 2)
                cv2.line(canvas, (p2x, hud_top), (p2x, self.disp_h), COL_ORANGE if dt_obj.p2_has_body else (110, 110, 110), 2)
                self._put_pill_text(
                    canvas, f"P1 {'BODY' if dt_obj.p1_has_body else 'off'}",
                    (max(6, min(self.disp_w - 78, p1x - 28)), hud_top + 34), COL_CYAN, font_scale=0.43,
                )
                self._put_pill_text(
                    canvas, f"P2 {'BODY' if dt_obj.p2_has_body else 'off'}",
                    (max(6, min(self.disp_w - 78, p2x - 28)), hud_top + 34), COL_ORANGE, font_scale=0.43,
                )

        # 0. Detailed Duel Candidates & Tracks (including missed/dormant tracks)
        if overlays.get("candidates"):
            if tracker.duel_mode and tracker.duel_tracker is not None:
                for c in (dbg.get("duel_candidates") or []) if dbg else []:
                    cx = int(round(c["mx"] * s))
                    cy = int(round(c["py"] * s))
                    ccol = (100, 255, 100) if c["matched"] else (180, 180, 180)
                    cv2.drawMarker(canvas, (cx, cy), ccol, cv2.MARKER_DIAMOND, 10, 1, cv2.LINE_AA)
                    flags = []
                    if c.get("iso_p1"):
                        flags.append("ISO1")
                    if c.get("iso_p2"):
                        flags.append("ISO2")
                    if c.get("cross_bridge_to_1"):
                        flags.append("BR1")
                    if c.get("cross_bridge_to_2"):
                        flags.append("BR2")
                    fl_txt = (" " + ",".join(flags)) if flags else ""
                    txt = f"c1:{c['cost1']:.0f} c2:{c['cost2']:.0f} g:{c['g1']:.1f}/{c['g2']:.1f}{fl_txt}"
                    cv2.putText(canvas, txt, (cx + 8, cy + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (10, 10, 10), 2, cv2.LINE_AA)
                    cv2.putText(canvas, txt, (cx + 8, cy + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.36, ccol, 1, cv2.LINE_AA)

                for trk in tracker.duel_tracker.tracks:
                    tx = int(round(trk.mx * s))
                    ty = int(round(trk.py * s))
                    tcol = COL_ORANGE if trk.player_id == 2 else COL_CYAN
                    if trk.missed > 0:
                        cv2.circle(canvas, (tx, ty), int(round(12 * s)), (160, 160, 160), 1, cv2.LINE_AA)
                    tag = f"T{trk.track_id} P{trk.player_id} LLR:{trk.llr:+.1f} a:{trk.age} m:{trk.missed}"
                    if trk.crossed_cleanly:
                        tag += " [X]"
                    cv2.putText(canvas, tag, (tx + 10, ty - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (10, 10, 10), 3, cv2.LINE_AA)
                    cv2.putText(canvas, tag, (tx + 10, ty - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.40, tcol, 1, cv2.LINE_AA)
            elif dbg:
                for sc in dbg.get("solo_candidates") or []:
                    cx = int(round(sc["mx"] * s))
                    cy = int(round(sc["py"] * s))
                    cv2.drawMarker(canvas, (cx, cy), (200, 255, 160), cv2.MARKER_CROSS, 10, 1, cv2.LINE_AA)

        # 1. Hand Clusters, Trails & Velocity Arrows
        if overlays.get("trails"):
            # Update persistent trail queues matched by nearest previous tip per player_id
            active_keys = set()
            for idx_c, (u, v, vu, vv, inten, pid) in enumerate(clusters):
                mx = u * w * s
                py = (1.0 - v) * h * s
                # Pick closest existing trail of same player_id
                best_k = None
                best_d = 95.0 * s
                for k, dq in self.trails.items():
                    if k[0] == int(pid) and k not in active_keys and dq:
                        d = math.hypot(mx - dq[-1][0], py - dq[-1][1])
                        if d < best_d:
                            best_d = d
                            best_k = k
                if best_k is None:
                    slot = 0
                    while (int(pid), slot) in active_keys:
                        slot += 1
                    best_k = (int(pid), slot)
                active_keys.add(best_k)
                self.trails[best_k].append((mx, py))

            # Decay inactive trails
            stale_keys = []
            for k, dq in self.trails.items():
                if k not in active_keys:
                    if dq:
                        dq.popleft()
                    if not dq:
                        stale_keys.append(k)
            for k in stale_keys:
                self.trails.pop(k, None)

            for (pid, _), dq in self.trails.items():
                if len(dq) < 2:
                    continue
                col = (COL_ORANGE if pid == 2 else COL_CYAN) if tracker.duel_mode else COL_SOLO_BGR[int(pid) % len(COL_SOLO_BGR)]
                pts = list(dq)
                n_pts = len(pts)
                for i in range(1, n_pts):
                    frac = i / float(n_pts)
                    thk = max(1, int(round((1.5 + 4.5 * frac) * s)))
                    c_seg = tuple(int(c * (0.35 + 0.65 * frac)) for c in col)
                    p0 = (int(round(pts[i - 1][0])), int(round(pts[i - 1][1])))
                    p1 = (int(round(pts[i][0])), int(round(pts[i][1])))
                    cv2.line(canvas, p0, p1, c_seg, thk, cv2.LINE_AA)

        if overlays.get("hands"):
            for u, v, vu, vv, inten, pid in clusters:
                mx = int(round(u * w * s))
                py = int(round((1.0 - v) * h * s))
                vx_m = vu * w
                vy_m = -vv * h
                spd = math.hypot(vx_m, vy_m)
                col = (COL_ORANGE if pid == 2 else COL_CYAN) if tracker.duel_mode else COL_SOLO_BGR[int(pid) % len(COL_SOLO_BGR)]
                rad = int(round((11.0 + 7.0 * inten) * s))
                cv2.circle(canvas, (mx, py), rad, (15, 15, 15), 4, cv2.LINE_AA)
                cv2.circle(canvas, (mx, py), rad, col, 2, cv2.LINE_AA)
                cv2.circle(canvas, (mx, py), 3, (255, 255, 255), -1, cv2.LINE_AA)

                if overlays.get("velocity") and spd >= 10.0:
                    arrow_len = min(85.0 * s, spd * 0.08 * s)
                    ux_v = vx_m / spd
                    uy_v = vy_m / spd
                    ex = int(round(mx + ux_v * arrow_len))
                    ey = int(round(py + uy_v * arrow_len))
                    cv2.arrowedLine(canvas, (mx, py), (ex, ey), (255, 255, 255), 3, cv2.LINE_AA, tipLength=0.25)
                    cv2.arrowedLine(canvas, (mx, py), (ex, ey), col, 2, cv2.LINE_AA, tipLength=0.25)

                if tracker.duel_mode:
                    tag = f"P{pid}"
                else:
                    tag = f"H#{pid}" if pid > 0 else "H"
                lbl = f"{tag} {spd:.0f}px/s ({inten:.2f})"
                self._put_pill_text(canvas, lbl, (mx + rad + 6, py + 4), col, font_scale=0.42)

    def _draw_top_hud(self, canvas, frame_idx, sim_time_s, fps_ema, total_ms, paused, playback_speed, is_live, source_label, logging_on, rec_on, toast_msg):
        h_bar = 28
        overlay = canvas[:h_bar, :].copy()
        cv2.rectangle(overlay, (0, 0), (self.disp_w, h_bar), (18, 18, 22), -1)
        canvas[:h_bar, :] = (0.28 * canvas[:h_bar, :] + 0.72 * overlay).astype(np.uint8)

        spd_lbl = "LIVE" if is_live else ("MAX" if playback_speed <= 0 else f"{playback_speed:g}x")
        state_lbl = "PAUSED" if paused else spd_lbl
        txt = f"F:{frame_idx:05d} | {sim_time_s:6.2f}s | {fps_ema:4.1f} FPS ({total_ms:4.1f}ms) | {state_lbl} | {source_label}"
        cv2.putText(canvas, txt, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (235, 240, 245), 1, cv2.LINE_AA)

        badge_x = self.disp_w - 8
        if rec_on:
            cv2.putText(canvas, "REC", (badge_x - 36, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (70, 70, 255), 2, cv2.LINE_AA)
            badge_x -= 44
        if logging_on:
            cv2.putText(canvas, "LOG", (badge_x - 36, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (80, 245, 130), 2, cv2.LINE_AA)

        if toast_msg:
            (tw, th), _ = cv2.getTextSize(toast_msg, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
            x0 = max(10, (self.disp_w - tw) // 2 - 12)
            y0 = self.disp_h - 42
            cv2.rectangle(canvas, (x0, y0), (x0 + tw + 24, y0 + th + 16), (25, 25, 32), -1)
            cv2.rectangle(canvas, (x0, y0), (x0 + tw + 24, y0 + th + 16), (90, 220, 255), 1)
            cv2.putText(canvas, toast_msg, (x0 + 12, y0 + th + 7), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (245, 250, 255), 1, cv2.LINE_AA)

    def _draw_help_overlay(self, canvas):
        lines = [
            "EVENTSLASH DEBUG TRACKING - SHORTCUTS",
            "---------------------------------------------",
            "Space       : Pause / Resume",
            ". or N      : Step +1 frame (while paused)",
            "R           : Restart RAW / Reset tracker",
            "[ / ]       : Previous / Next .raw recording",
            "C           : Toggle Live Camera <-> RAW",
            "M           : Toggle Solo <-> 1v1 Duel mode",
            "T           : Toggle Tracker (flow <-> movenet)",
            "B           : Cycle Background (wood/dark/gray/e2vid)",
            "D / W / K   : Toggle Denoise / Sway / SkelAssist",
            "+ / -       : Playback speed (0.1x..MAX)",
            "1..9, 0     : Toggle Overlays (see sidebar)",
            "I / P       : Toggle Sidebar / Trackbar Tuning",
            "S / L / V   : Snapshot / JSONL Log / MP4 Video",
            "X           : Save current config to JSON",
            "H / Q / ESC : Toggle Help / Quit",
        ]
        bw = 430
        bh = 24 + len(lines) * 20
        x0 = max(10, (self.disp_w - bw) // 2)
        y0 = max(36, (self.disp_h - bh) // 2)
        sub = canvas[y0 : y0 + bh, x0 : x0 + bw]
        bg = np.full_like(sub, (20, 22, 28))
        canvas[y0 : y0 + bh, x0 : x0 + bw] = (0.16 * sub + 0.84 * bg).astype(np.uint8)
        cv2.rectangle(canvas, (x0, y0), (x0 + bw, y0 + bh), (255, 220, 70), 1)
        for i, ln in enumerate(lines):
            col = (90, 235, 255) if i == 0 else (230, 235, 240)
            cv2.putText(canvas, ln, (x0 + 14, y0 + 22 + i * 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)

    def _draw_sidebar(self, tracker, dbg, clusters, fps_ema, total_ms, overlays, mirror_connected, cfg):
        sw = self.SIDEBAR_W
        sh = self.disp_h
        panel = np.full((sh, sw, 3), (22, 24, 29), dtype=np.uint8)
        cv2.line(panel, (0, 0), (0, sh), (60, 66, 78), 1)

        y = 22
        def put(text, col=(225, 230, 238), scale=0.44, dy=18, bold=False):
            nonlocal y
            if y < sh - 8:
                cv2.putText(panel, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, scale, col, 2 if bold else 1, cv2.LINE_AA)
            y += dy

        def sep():
            nonlocal y
            if y < sh - 8:
                cv2.line(panel, (10, y - 6), (sw - 10, y - 6), (52, 58, 70), 1)
            y += 6

        mode_name = "1v1 DUEL" if tracker.duel_mode else "SOLO / CO-OP"
        put(f"EVENTSLASH DEBUGGER | {mode_name}", (90, 230, 255), scale=0.48, dy=22, bold=True)
        put(f"Tracker: {tracker.tracker_type.upper()}  Res: {self.w}x{self.h}  Bg: {cfg['background']}", (190, 200, 215))
        put(
            f"Denoise:{'ON' if tracker.denoise else 'OFF'}  Sway:{'ON' if tracker.sway_filter else 'OFF'}  "
            f"Assist:{'ON' if tracker.skeleton_assist else 'OFF'}",
            (190, 200, 215),
        )
        if cfg.get("serve_unity"):
            put(
                f"Unity TCP:{cfg['unity_port']} ({'CONNECTED' if mirror_connected else 'waiting'})",
                (90, 245, 130) if mirror_connected else (160, 175, 195),
            )
        sep()

        # Performance & Timings
        st = (dbg.get("stage_timings_ms") or {}) if dbg else {}
        budget_col = (90, 245, 130) if total_ms <= 16.6 else ((60, 210, 255) if total_ms <= 24.0 else (75, 85, 255))
        put(f"FPS: {fps_ema:5.1f}   Frame: {total_ms:5.2f} ms / 16.7 ms", budget_col, bold=True)
        put(
            f"flt:{st.get('filter', 0.0):.1f}  flw:{st.get('flow', 0.0):.1f}  "
            f"trk:{st.get('track', 0.0):.1f}  skl:{st.get('skeleton', 0.0):.1f} ms",
            (180, 190, 205), scale=0.40, dy=16,
        )

        # Mini timing sparkline
        if self.timing_hist and y + 38 < sh:
            gx0, gy0, gw_p, gh_p = 12, y, sw - 24, 32
            cv2.rectangle(panel, (gx0, gy0), (gx0 + gw_p, gy0 + gh_p), (34, 38, 46), -1)
            # 16.6ms budget line
            y_16 = gy0 + gh_p - int(min(1.0, 16.66 / 33.33) * gh_p)
            cv2.line(panel, (gx0, y_16), (gx0 + gw_p, y_16), (70, 145, 85), 1)
            cv2.putText(panel, "16.7ms", (gx0 + gw_p - 44, y_16 - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (95, 175, 110), 1, cv2.LINE_AA)
            vals = list(self.timing_hist)
            n_v = len(vals)
            for i in range(1, n_v):
                x0_l = gx0 + int((i - 1) / max(1, n_v - 1) * gw_p)
                x1_l = gx0 + int(i / max(1, n_v - 1) * gw_p)
                y0_l = gy0 + gh_p - int(min(1.0, vals[i - 1] / 33.33) * gh_p)
                y1_l = gy0 + gh_p - int(min(1.0, vals[i] / 33.33) * gh_p)
                c_l = (90, 240, 130) if vals[i] <= 16.66 else (75, 120, 255)
                cv2.line(panel, (x0_l, y0_l), (x1_l, y1_l), c_l, 2, cv2.LINE_AA)
            y += gh_p + 10
        sep()

        # Events & Thresholds
        raw_c = int(dbg.get("raw_events_count", 0)) if dbg else 0
        cln_c = int(dbg.get("clean_events_count", 0)) if dbg else 0
        flw_c = int(dbg.get("flow_count", 0)) if dbg else 0
        put(f"Events: {raw_c:,} raw -> {cln_c:,} clean | Flow: {flw_c:,}", (215, 222, 232), scale=0.41)
        put(
            f"Thr: spd>={tracker.min_speed:.0f} thk>={tracker.min_thickness:.0f} "
            f"fst>={dbg.get('req_fast', 0.0) if dbg else 0.0:.0f} dns>={dbg.get('req_dense', 0.0) if dbg else 0.0:.0f}",
            (175, 185, 200), scale=0.40,
        )

        # Pose Engine Worker
        if tracker.movenet_adapter is not None:
            ws = tracker.movenet_adapter.get_worker_state()
            ws_lbl = {1: "READY", 0: "STARTING", -1: "FAILED"}.get(ws, str(ws))
            ws_col = (90, 245, 130) if ws == 1 else ((60, 215, 255) if ws == 0 else (75, 85, 255))
            n_raw = len(tracker.movenet_adapter.last_skeletons)
            n_ref = len(tracker.movenet_adapter.refined_skeletons)
            put(f"PoseEngine: {ws_lbl}  people:{n_ref}  conf:{tracker.movenet_adapter.min_conf:.2f}", ws_col, scale=0.41)
        else:
            put("PoseEngine: DISABLED", (140, 145, 155), scale=0.41)
        sep()

        # Mode-specific state
        if tracker.duel_mode and tracker.duel_tracker is not None:
            dt_obj = tracker.duel_tracker
            sep_px = abs(dt_obj.p2_x - dt_obj.p1_x)
            put("1v1 DUEL STATE", (90, 230, 255), scale=0.43, dy=17, bold=True)
            put(
                f"P1 x:{dt_obj.p1_x:5.1f} ({'BODY' if dt_obj.p1_has_body else 'no'}) | "
                f"P2 x:{dt_obj.p2_x:5.1f} ({'BODY' if dt_obj.p2_has_body else 'no'})",
                (220, 225, 235), scale=0.40,
            )
            put(
                f"Sep:{sep_px:5.1f}px  2P:{dt_obj.two_players_timer}  Sk2P:{dt_obj.skel_both_timer}  "
                f"Gain:{dt_obj.fill_gain:.2f}/{dt_obj.fast_gain:.2f}",
                (175, 185, 200), scale=0.39,
            )
            put(f"Tracks ({len(dt_obj.tracks)}):", (200, 210, 220), scale=0.40, dy=16)
            for t in dt_obj.tracks[:5]:
                tc = COL_ORANGE if t.player_id == 2 else COL_CYAN
                put(
                    f"  T{t.track_id} P{t.player_id} ({t.mx:4.0f},{t.py:3.0f}) LLR:{t.llr:+5.1f} a:{t.age:2d} m:{t.missed}{' X' if t.crossed_cleanly else ''}",
                    tc, scale=0.38, dy=15,
                )
        elif tracker.solo_body_tracker is not None:
            put(f"SOLO STATE (coop:{tracker.solo_coop_people}, max_h:{tracker.max_hands})", (90, 230, 255), scale=0.43, dy=17, bold=True)
            for b in tracker.solo_body_tracker.bodies[:4]:
                bc = COL_SOLO_BGR[int(b["id"]) % len(COL_SOLO_BGR)]
                mx_b = (self.w - 1.0) - float(b["x"])
                put(f"  Body #{b['id']}: mx={mx_b:5.1f}  ttl={b['ttl']:3d}  sil={b['silent']:2d}", bc, scale=0.39, dy=15)
        sep()

        # Emitted Hand Clusters
        put(f"EMITTED CLUSTERS ({len(clusters)}):", (90, 230, 255), scale=0.43, dy=17, bold=True)
        if not clusters:
            put("  (none)", (125, 130, 140), scale=0.40, dy=15)
        for u, v, vu, vv, inten, pid in clusters[:4]:
            cc = COL_ORANGE if pid == 2 else COL_CYAN
            spd = math.hypot(vu * self.w, -vv * self.h)
            put(f"  P{pid} uv=({u:.2f},{v:.2f}) spd={spd:5.0f} int={inten:.2f}", cc, scale=0.39, dy=15)
        sep()

        # Overlay Toggle Legend
        put("OVERLAYS (keys 1-9, 0):", (90, 230, 255), scale=0.42, dy=17, bold=True)
        ov_items = [
            ("1", "Hands/Trail", overlays.get("hands")),
            ("2", "Refined Skel", overlays.get("skeleton_refined")),
            ("3", "Raw CNN Skel", overlays.get("skeleton_raw")),
            ("4", "Anchors/ROIs", overlays.get("anchors_rois")),
            ("5", "Torso/Sway", overlays.get("torso_sway")),
            ("6", "Optical Flow", overlays.get("optical_flow")),
            ("7", "Heatmap", overlays.get("activity_heatmap")),
            ("8", "Duel Geodesic", overlays.get("geodesics")),
            ("9", "Motion Grid", overlays.get("motion_grid")),
            ("0", "Candidates", overlays.get("candidates")),
        ]
        for row_i in range(0, len(ov_items), 2):
            if y >= sh - 22:
                break
            for col_i in range(2):
                if row_i + col_i >= len(ov_items):
                    continue
                k_lbl, name, is_on = ov_items[row_i + col_i]
                ox = 12 + col_i * 168
                col_t = (90, 245, 130) if is_on else (115, 120, 132)
                cv2.putText(
                    panel, f"[{k_lbl}] {name}", (ox, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.39, col_t, 1, cv2.LINE_AA,
                )
            y += 16

        cv2.putText(
            panel, "[H] Help  [P] Tune  [S] Snap  [X] Save", (12, sh - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.39, (150, 165, 185), 1, cv2.LINE_AA,
        )
        return panel

    def _draw_status_bar(self, total_w, tracker, dbg):
        bar = np.full((self.STATUS_BAR_H, total_w, 3), (16, 18, 22), dtype=np.uint8)
        cv2.line(bar, (0, 0), (total_w, 0), (55, 60, 72), 1)
        if self.mouse_pos is not None:
            dx, dy = self.mouse_pos
            if 0 <= dx < self.disp_w and 0 <= dy < self.disp_h:
                mx = dx / self.scale
                py = dy / self.scale
                raw_x = (self.w - 1.0) - mx
                u = mx / max(1.0, float(self.w))
                v = 1.0 - (py / max(1.0, float(self.h)))
                cx_raw = int(np.clip(raw_x // 8, 0, tracker.gw - 1))
                cy_raw = int(np.clip(py // 8, 0, tracker.gh - 1))
                info = f"Cursor: mx={mx:5.1f} py={py:5.1f} | uv=({u:.3f},{v:.3f}) | cell=({cx_raw},{cy_raw})"
                if dbg and dbg.get("cell_fill") is not None:
                    cf = float(dbg["cell_fill"][cy_raw, cx_raw])
                    info += f" fill={cf:.1f}"
                    if dbg.get("thick5") is not None:
                        info += (
                            f" thk5={float(dbg['thick5'][cy_raw, cx_raw]):.0f}"
                            f" fst5={float(dbg['fast5'][cy_raw, cx_raw]):.0f}"
                            f" dns5={float(dbg['dense5'][cy_raw, cx_raw]):.0f}"
                        )
                if tracker.duel_mode and tracker.duel_tracker is not None:
                    dt_obj = tracker.duel_tracker
                    dt_obj._ensure_geodesics_computed()
                    gx2 = int(np.clip(mx // 16, 0, dt_obj.gw2 - 1))
                    gy2 = int(np.clip(py // 16, 0, dt_obj.gh2 - 1))
                    g1 = float(dt_obj.dist_p1[gy2, gx2])
                    g2 = float(dt_obj.dist_p2[gy2, gx2])
                    cc = dt_obj._lookup_cc_id(mx, py)
                    info += f" | geo: g1={g1:.1f} g2={g2:.1f} cc={cc}"
                cv2.putText(bar, info, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (165, 225, 255), 1, cv2.LINE_AA)
                return bar

        cv2.putText(
            bar,
            "Hover over camera view to inspect pixel/cell flow, thickness & geodesic values  |  Press [H] for shortcuts",
            (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (135, 145, 160), 1, cv2.LINE_AA,
        )
        return bar

    def render(
        self,
        frame_bottom_up,
        motion_grid,
        clusters,
        tracker,
        frame_idx,
        sim_time_s,
        fps_ema,
        paused,
        is_live,
        source_label,
        cfg,
        output_mgr,
        mirror_connected=False,
        show_help=False,
        toast_msg="",
    ):
        dbg = tracker.last_debug or {}
        overlays = cfg["overlays"]
        total_ms = float((dbg.get("stage_timings_ms") or {}).get("total", 0.0))

        base_bgr = self._build_base_canvas_bgr(
            frame_bottom_up, dbg, cfg["background"], overlays.get("skeleton_refined", True), tracker=tracker
        )
        self._overlay_pixel_layers(base_bgr, tracker, dbg, motion_grid, overlays)

        interp = cv2.INTER_LINEAR if self.scale != 1.0 else cv2.INTER_NEAREST
        canvas = cv2.resize(base_bgr, (self.disp_w, self.disp_h), interpolation=interp)

        self._draw_vector_overlays(canvas, tracker, dbg, clusters, overlays, cfg["background"])

        if overlays.get("hud", True):
            self._draw_top_hud(
                canvas,
                frame_idx,
                sim_time_s,
                fps_ema,
                total_ms,
                paused,
                cfg["playback_speed"],
                is_live,
                source_label,
                output_mgr.logging_active,
                output_mgr.recording_active,
                toast_msg,
            )

        if show_help:
            self._draw_help_overlay(canvas)

        if overlays.get("sidebar", True):
            sidebar = self._draw_sidebar(tracker, dbg, clusters, fps_ema, total_ms, overlays, mirror_connected, cfg)
            top = np.hstack([canvas, sidebar])
        else:
            top = canvas

        status_bar = self._draw_status_bar(top.shape[1], tracker, dbg)
        return np.vstack([top, status_bar])


class TuningPanel:
    """Optional OpenCV trackbar window for real-time tracking threshold tuning."""

    WIN_NAME = "EventSlash Tuning"

    def __init__(self):
        self.is_open = False
        self._syncing = False

    def open(self, cfg, tracker):
        if self.is_open:
            return
        cv2.namedWindow(self.WIN_NAME, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.WIN_NAME, 420, 200)
        self._syncing = True
        cv2.createTrackbar("Min Speed (px/s)", self.WIN_NAME, int(round(cfg["min_speed"])), 800, lambda _: None)
        cv2.setTrackbarMin("Min Speed (px/s)", self.WIN_NAME, 50)
        cv2.createTrackbar("Min Thickness", self.WIN_NAME, int(round(cfg["min_thickness"])), 600, lambda _: None)
        cv2.setTrackbarMin("Min Thickness", self.WIN_NAME, 100)
        cv2.createTrackbar("Max Hands (0=Unl)", self.WIN_NAME, int(cfg["max_hands"]), 4, lambda _: None)
        cv2.createTrackbar("MoveNet Conf x100", self.WIN_NAME, int(round(cfg["movenet_conf"] * 100)), 80, lambda _: None)
        cv2.setTrackbarMin("MoveNet Conf x100", self.WIN_NAME, 5)
        self._syncing = False
        self.is_open = True

    def poll(self, cfg, tracker):
        if not self.is_open or self._syncing:
            return
        try:
            if cv2.getWindowProperty(self.WIN_NAME, cv2.WND_PROP_VISIBLE) < 1:
                self.is_open = False
                return
            spd = float(max(50, cv2.getTrackbarPos("Min Speed (px/s)", self.WIN_NAME)))
            thk = float(max(100, cv2.getTrackbarPos("Min Thickness", self.WIN_NAME)))
            mh = int(cv2.getTrackbarPos("Max Hands (0=Unl)", self.WIN_NAME))
            mc = max(0.05, cv2.getTrackbarPos("MoveNet Conf x100", self.WIN_NAME) / 100.0)

            cfg["min_speed"] = spd
            cfg["min_thickness"] = thk
            cfg["max_hands"] = mh
            cfg["movenet_conf"] = mc

            tracker.min_speed = float(np.clip(spd, 50.0, 800.0))
            tracker.min_thickness = float(np.clip(thk, 100.0, 600.0))
            if not tracker.duel_mode:
                tracker.max_hands = 0 if mh <= 0 else mh
            if tracker.movenet_adapter is not None:
                tracker.movenet_adapter.min_conf = mc
                tracker.movenet_adapter.min_speed = tracker.min_speed
        except cv2.error:
            self.is_open = False

    def close(self):
        if self.is_open:
            try:
                cv2.destroyWindow(self.WIN_NAME)
            except cv2.error:
                pass
            self.is_open = False


def run_interactive_menu(cfg, config_path, available_raws):
    """Console quick-launch menu shown when double-clicking start_debug_tracking.bat."""
    while True:
        raw_resolved = resolve_raw_file(cfg.get("raw_file"), available_raws)
        raw_disp = os.path.basename(raw_resolved) if raw_resolved else "(none found)"
        mode_desc = f"{cfg['mode'].upper()} / {'1v1 Duel' if (cfg['duel_mode'] or cfg['mode'] == 'duel') else 'Solo'}"
        print()
        print("==============================================================================")
        print("  EventSlash - Debug Tracking Environment")
        print("==============================================================================")
        print(f"  Python  : {sys.executable} ({sys.version.split()[0]})")
        print(f"  Config  : {os.path.basename(config_path)}")
        print(f"  Current : {mode_desc} | tracker={cfg['tracker']} | device={cfg['movenet_device']}")
        print(f"  RAW file: {raw_disp} ({len(available_raws)} file(s) in raw_recordings/)")
        print(f"  UnityTCP: {'ON (port ' + str(cfg['unity_port']) + ')' if cfg['serve_unity'] else 'OFF (standalone)'}")
        print("------------------------------------------------------------------------------")
        print(f"  [Enter] Start with current config ({mode_desc})")
        print("  [1]     Offline RAW  - Solo / Co-op Mode (1-4 people)")
        print("  [2]     Offline RAW  - 1v1 Duel Mode (2 players / 4 hands)")
        print("  [3]     Live Camera  - Solo / Co-op Mode")
        print("  [4]     Live Camera  - 1v1 Duel Mode (with RAW fallback)")
        print("  [5]     Choose .raw recording file")
        print(f"  [6]     Toggle Tracker (currently: {cfg['tracker']})")
        print(f"  [7]     Toggle MoveEnet Device (currently: {cfg['movenet_device']})")
        print(f"  [8]     Toggle Unity TCP Mirror (currently: {'ON' if cfg['serve_unity'] else 'OFF'})")
        print("  [Q]     Quit")
        print("==============================================================================")
        try:
            choice = input("  Select option [Enter]: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            return False

        if choice == "":
            return True
        if choice == "q":
            return False
        if choice == "1":
            cfg["mode"] = "raw"
            cfg["duel_mode"] = False
            return True
        if choice == "2":
            cfg["mode"] = "raw"
            cfg["duel_mode"] = True
            return True
        if choice == "3":
            cfg["mode"] = "live"
            cfg["duel_mode"] = False
            return True
        if choice == "4":
            cfg["mode"] = "duel"
            cfg["duel_mode"] = True
            return True
        if choice == "5":
            if not available_raws:
                print("\n  [!] No .raw files found in PythonBackend/raw_recordings/\n")
                continue
            print("\n  Available .raw recordings:")
            for i, rf in enumerate(available_raws, start=1):
                sz_mb = os.path.getsize(os.path.join(SCRIPT_DIR, rf)) / (1024.0 * 1024.0)
                mark = " *" if rf == raw_resolved else ""
                print(f"    [{i}] {os.path.basename(rf)}  ({sz_mb:.1f} MB){mark}")
            sel = input("  Pick recording number (or Enter to cancel): ").strip()
            if sel.isdigit():
                idx = int(sel) - 1
                if 0 <= idx < len(available_raws):
                    cfg["raw_file"] = available_raws[idx]
                    save_debug_config(config_path, cfg)
            continue
        if choice == "6":
            cfg["tracker"] = "movenet" if cfg["tracker"] == "flow" else "flow"
            continue
        if choice == "7":
            devs = ("auto", "cuda", "cpu")
            cur_d = cfg.get("movenet_device", "auto")
            cfg["movenet_device"] = devs[(devs.index(cur_d) + 1) % len(devs)] if cur_d in devs else "auto"
            continue
        if choice == "8":
            cfg["serve_unity"] = not cfg["serve_unity"]
            continue
        print("  Unknown choice. Enter 1-8, Enter, or Q.")


def build_tracker(width, height, cfg):
    os.environ["EVENTSLASH_MOVENET_DEVICE"] = str(cfg.get("movenet_device", "auto"))
    is_duel = bool(cfg["duel_mode"]) or (cfg["mode"] == "duel")
    trk = MetavisionHandTracker(
        width,
        height,
        denoise=bool(cfg["denoise"]),
        min_speed=float(cfg["min_speed"]),
        min_thickness=float(cfg["min_thickness"]),
        max_hands=4 if is_duel else int(cfg["max_hands"]),
        sway_filter=bool(cfg["sway_filter"]),
        duel_mode=is_duel,
        tracker_type=str(cfg["tracker"]),
        ckpt_path=str(cfg["ckpt"]),
        movenet_conf=float(cfg["movenet_conf"]),
        draw_skeleton=bool(cfg["draw_skeleton"]),
        skeleton_assist=bool(cfg["skeleton_assist"]),
        collect_debug=True,
    )
    if trk.movenet_adapter is not None and trk.movenet_adapter.async_mode:
        print("[DebugTracker] Waiting for PoseEngine GPU/CPU worker warmup...", flush=True)
        trk.movenet_adapter.wait_until_ready(timeout=20.0)
    return trk


def parse_args():
    parser = argparse.ArgumentParser(description="EventSlash Interactive Debug Tracking Environment")
    parser.add_argument("--config", default=DEFAULT_CONFIG_PATH, help="Path to debug_config.json")
    parser.add_argument("--menu", action="store_true", help="Show interactive console launcher menu")
    parser.add_argument("--no-menu", action="store_true", help="Skip interactive console menu")
    parser.add_argument("--mode", choices=["live", "raw", "duel"], default=None)
    parser.add_argument("--file", default=None, help="Path or filename of .raw recording")
    parser.add_argument("--duel-mode", type=int, choices=[0, 1], default=None)
    parser.add_argument("--tracker", choices=["flow", "movenet"], default=None)
    parser.add_argument("--ckpt", default=None)
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default=None)
    parser.add_argument("--delta-t", type=int, default=None)
    parser.add_argument("--denoise", type=int, choices=[0, 1], default=None)
    parser.add_argument("--min-speed", type=float, default=None)
    parser.add_argument("--min-thickness", type=float, default=None)
    parser.add_argument("--max-hands", type=int, default=None)
    parser.add_argument("--sway-filter", type=int, choices=[0, 1], default=None)
    parser.add_argument("--draw-skeleton", type=int, choices=[0, 1], default=None)
    parser.add_argument("--skeleton-assist", type=int, choices=[0, 1], default=None)
    parser.add_argument("--movenet-conf", type=float, default=None)
    parser.add_argument("--bg", choices=list(BACKGROUNDS), default=None)
    parser.add_argument("--scale", type=float, default=None)
    parser.add_argument("--speed", type=float, default=None, help="RAW playback speed (0=MAX)")
    parser.add_argument("--serve-unity", action="store_true", help="Also serve EVS2 stream over TCP for Unity")
    parser.add_argument("--port", type=int, default=None, help="Unity TCP mirror port (default 5055)")
    parser.add_argument("--log", action="store_true", help="Start JSONL telemetry logging immediately")
    parser.add_argument("--headless", action="store_true", help="Run without OpenCV GUI window (for batch profiling/testing)")
    parser.add_argument("--max-frames", type=int, default=0, help="Stop automatically after N frames (0=unlimited)")
    parser.add_argument("--snapshot-at", type=int, default=0, help="Save a debug PNG+JSON snapshot at frame N")
    return parser.parse_args()


def apply_cli_overrides(cfg, args):
    if args.mode is not None:
        cfg["mode"] = args.mode
        if args.mode == "duel" and args.duel_mode is None:
            cfg["duel_mode"] = True
    if args.file is not None:
        cfg["raw_file"] = args.file
    if args.duel_mode is not None:
        cfg["duel_mode"] = bool(args.duel_mode)
    if args.tracker is not None:
        cfg["tracker"] = args.tracker
    if args.ckpt is not None:
        cfg["ckpt"] = args.ckpt
    if args.device is not None:
        cfg["movenet_device"] = args.device
    if args.delta_t is not None:
        cfg["delta_t"] = int(args.delta_t)
    if args.denoise is not None:
        cfg["denoise"] = bool(args.denoise)
    if args.min_speed is not None:
        cfg["min_speed"] = float(args.min_speed)
    if args.min_thickness is not None:
        cfg["min_thickness"] = float(args.min_thickness)
    if args.max_hands is not None:
        cfg["max_hands"] = int(args.max_hands)
    if args.sway_filter is not None:
        cfg["sway_filter"] = bool(args.sway_filter)
    if args.draw_skeleton is not None:
        cfg["draw_skeleton"] = bool(args.draw_skeleton)
    if args.skeleton_assist is not None:
        cfg["skeleton_assist"] = bool(args.skeleton_assist)
    if args.movenet_conf is not None:
        cfg["movenet_conf"] = float(args.movenet_conf)
    if args.bg is not None:
        cfg["background"] = args.bg
    if args.scale is not None:
        cfg["window_scale"] = float(args.scale)
    if args.speed is not None:
        cfg["playback_speed"] = float(args.speed)
    if args.serve_unity:
        cfg["serve_unity"] = True
    if args.port is not None:
        cfg["unity_port"] = int(args.port)
    if args.log:
        cfg["auto_log_jsonl"] = True


def main():
    os.chdir(SCRIPT_DIR)
    args = parse_args()
    cfg = load_debug_config(args.config)
    apply_cli_overrides(cfg, args)

    available_raws = discover_raw_files()
    if args.menu and not args.no_menu and not args.headless:
        if not run_interactive_menu(cfg, args.config, available_raws):
            print("[DebugTracker] Cancelled.")
            return 0

    raw_file = resolve_raw_file(cfg.get("raw_file"), available_raws)
    if cfg["mode"] in ("raw", "duel") and not raw_file:
        print(
            "[DebugTracker] ERROR: No .raw file found in 'raw_recordings/' and none specified via --file.",
            flush=True,
        )
        return 1

    dt_us = int(cfg["delta_t"])
    dt_sec = dt_us / 1_000_000.0
    output_mgr = DebugOutputManager(cfg["output_dir"])
    if cfg.get("auto_log_jsonl"):
        _, lpath = output_mgr.toggle_jsonl()
        print(f"[DebugTracker] JSONL telemetry logging -> {lpath}", flush=True)

    unity_mirror = OptionalUnityMirror(cfg["unity_port"]) if cfg.get("serve_unity") else None
    if unity_mirror is not None:
        unity_mirror.start()

    win_name = "EventSlash - Debug Tracking Environment"
    tuning_panel = TuningPanel()
    tracker = None
    renderer = None
    iterator = None
    iter_obj = None
    is_live = False
    width = 640
    height = 480

    toast_msg = ""
    toast_until = 0.0

    def set_toast(msg, dur=2.6):
        nonlocal toast_msg, toast_until
        toast_msg = msg
        toast_until = time.perf_counter() + dur
        print(f"[DebugTracker] {msg}", flush=True)

    def open_source(mode_req, raw_req):
        it, w_s, h_s, live_flag = open_events_iterator_with_fallback(mode_req, raw_req, dt_us)
        return it, iter(it), w_s, h_s, live_flag

    try:
        iterator, iter_obj, width, height, is_live = open_source(cfg["mode"], raw_file)
        tracker = build_tracker(width, height, cfg)
        renderer = DebugRenderer(width, height, window_scale=cfg["window_scale"])

        if not args.headless:
            cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
            def _on_mouse(event, x, y, flags, param):
                if event == cv2.EVENT_MOUSEMOVE:
                    renderer.mouse_pos = (x, y)
            cv2.setMouseCallback(win_name, _on_mouse)

        paused = False
        step_once = False
        show_help = False
        frame_idx = 0
        sim_time_s = 0.0
        fps_ema = 60.0
        last_loop_t = time.perf_counter()
        next_frame_t = last_loop_t
        last_frame_bu = None
        last_motion_grid = None
        last_clusters = []
        last_record = None
        last_composed = None
        total_clusters_seen = 0

        source_label = "LIVE CAMERA" if is_live else os.path.basename(raw_file)
        print(
            f"[DebugTracker] Started | source={source_label} ({width}x{height}) | "
            f"duel={tracker.duel_mode} | tracker={tracker.tracker_type} | headless={args.headless}",
            flush=True,
        )

        while True:
            now = time.perf_counter()
            active_toast = toast_msg if now < toast_until else ""

            if not args.headless:
                tuning_panel.poll(cfg, tracker)

            need_process = (not paused) or step_once or (last_frame_bu is None)
            if need_process:
                step_once = False
                try:
                    events = next(iter_obj)
                except StopIteration:
                    if not is_live and cfg.get("loop_raw", True):
                        iterator, iter_obj, width, height, is_live = open_source("raw", raw_file)
                        tracker.reset()
                        renderer.reset_trails()
                        sim_time_s = 0.0
                        next_frame_t = time.perf_counter()
                        set_toast(f"Looping RAW: {os.path.basename(raw_file)}", dur=1.8)
                        continue
                    else:
                        print("[DebugTracker] Stream finished.", flush=True)
                        break
                except Exception as stream_exc:
                    print(f"[DebugTracker] Stream error: {stream_exc}", flush=True)
                    if is_live and raw_file:
                        cfg["mode"] = "raw"
                        iterator, iter_obj, width, height, is_live = open_source("raw", raw_file)
                        source_label = os.path.basename(raw_file)
                        tracker.reset()
                        renderer.reset_trails()
                        set_toast(f"Live stream lost -> fallback to {source_label}", dur=3.0)
                        continue
                    raise

                frame_idx += 1
                sim_time_s += dt_sec
                last_frame_bu, last_motion_grid, last_clusters = tracker.process_slice(events, dt=dt_sec)
                total_clusters_seen += len(last_clusters)
                renderer.record_frame_time(
                    float(((tracker.last_debug or {}).get("stage_timings_ms") or {}).get("total", 0.0))
                )

                t_now = time.perf_counter()
                loop_dt = max(1e-4, t_now - last_loop_t)
                last_loop_t = t_now
                fps_ema = 0.88 * fps_ema + 0.12 * min(240.0, 1.0 / loop_dt)

                mirror_conn = False
                if unity_mirror is not None:
                    mirror_conn = unity_mirror.send_frame(width, height, last_frame_bu, last_motion_grid, last_clusters)

                last_record = build_frame_record(frame_idx, sim_time_s, source_label, tracker, last_clusters, fps_ema)
                output_mgr.write_jsonl_record(last_record)

                if not args.headless or (args.snapshot_at > 0 and frame_idx == args.snapshot_at) or output_mgr.recording_active:
                    last_composed = renderer.render(
                        last_frame_bu,
                        last_motion_grid,
                        last_clusters,
                        tracker,
                        frame_idx,
                        sim_time_s,
                        fps_ema,
                        paused,
                        is_live,
                        source_label,
                        cfg,
                        output_mgr,
                        mirror_connected=mirror_conn,
                        show_help=show_help,
                        toast_msg=active_toast,
                    )
                    output_mgr.write_video_frame(last_composed)

                if args.snapshot_at > 0 and frame_idx == args.snapshot_at and last_composed is not None:
                    spng, sjson = output_mgr.save_snapshot(last_composed, last_record)
                    print(f"[DebugTracker] Saved snapshot at frame {frame_idx}: {spng} & {sjson}", flush=True)

                if args.max_frames > 0 and frame_idx >= args.max_frames:
                    print(
                        f"[DebugTracker] Reached --max-frames={args.max_frames} | "
                        f"avg_fps={fps_ema:.1f} | total_clusters={total_clusters_seen}",
                        flush=True,
                    )
                    break

                # Playback pacing for offline RAW files
                spd_mult = float(cfg["playback_speed"])
                if (not is_live) and (not args.headless) and (not paused) and spd_mult > 0.0:
                    target_interval = dt_sec / spd_mult
                    next_frame_t += target_interval
                    sleep_s = next_frame_t - time.perf_counter()
                    if sleep_s > 0.002:
                        time.sleep(min(sleep_s, 0.25))
                    elif sleep_s < -0.25:
                        next_frame_t = time.perf_counter()
            else:
                # Re-render while paused so overlay toggles, mouse hover, and help overlay stay live!
                if not args.headless and last_frame_bu is not None:
                    last_composed = renderer.render(
                        last_frame_bu,
                        last_motion_grid,
                        last_clusters,
                        tracker,
                        frame_idx,
                        sim_time_s,
                        fps_ema,
                        paused,
                        is_live,
                        source_label,
                        cfg,
                        output_mgr,
                        mirror_connected=(unity_mirror is not None and unity_mirror.conn is not None),
                        show_help=show_help,
                        toast_msg=active_toast,
                    )

            if args.headless:
                continue

            if last_composed is not None:
                cv2.imshow(win_name, last_composed)

            key = cv2.waitKey(15 if paused else 1) & 0xFF
            if cv2.getWindowProperty(win_name, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == 255:
                continue

            if key in (27, ord("q"), ord("Q")):
                break
            elif key == ord(" "):
                paused = not paused
                next_frame_t = time.perf_counter()
                set_toast("PAUSED (press . or N to step)" if paused else "RESUMED", dur=1.6)
            elif key in (ord("."), ord("n"), ord("N")):
                paused = True
                step_once = True
            elif key in (ord("h"), ord("H")):
                show_help = not show_help
            elif key in (ord("r"), ord("R")):
                if not is_live:
                    iterator, iter_obj, width, height, is_live = open_source("raw", raw_file)
                tracker.reset()
                renderer.reset_trails()
                frame_idx = 0
                sim_time_s = 0.0
                next_frame_t = time.perf_counter()
                set_toast("Tracker & stream reset")
            elif key in (ord("["), ord("]")):
                available_raws = discover_raw_files()
                if available_raws:
                    cur_i = available_raws.index(raw_file) if raw_file in available_raws else 0
                    nxt_i = (cur_i + (1 if key == ord("]") else -1)) % len(available_raws)
                    raw_file = available_raws[nxt_i]
                    cfg["raw_file"] = raw_file
                    cfg["mode"] = "duel" if cfg["duel_mode"] else "raw"
                    iterator, iter_obj, new_w, new_h, is_live = open_source("raw", raw_file)
                    source_label = os.path.basename(raw_file)
                    if new_w != width or new_h != height:
                        width, height = new_w, new_h
                        tracker.close()
                        tracker = build_tracker(width, height, cfg)
                        renderer = DebugRenderer(width, height, window_scale=cfg["window_scale"])
                    else:
                        tracker.reset()
                        renderer.reset_trails()
                    frame_idx = 0
                    sim_time_s = 0.0
                    next_frame_t = time.perf_counter()
                    set_toast(f"Loaded RAW: {source_label}")
                else:
                    set_toast("No .raw files in raw_recordings/")
            elif key in (ord("c"), ord("C")):
                if is_live:
                    if raw_file:
                        cfg["mode"] = "raw"
                        iterator, iter_obj, new_w, new_h, is_live = open_source("raw", raw_file)
                        source_label = os.path.basename(raw_file)
                        if new_w != width or new_h != height:
                            width, height = new_w, new_h
                            tracker.close()
                            tracker = build_tracker(width, height, cfg)
                            renderer = DebugRenderer(width, height, window_scale=cfg["window_scale"])
                        else:
                            tracker.reset()
                            renderer.reset_trails()
                        frame_idx = 0
                        sim_time_s = 0.0
                        set_toast(f"Switched to RAW: {source_label}")
                    else:
                        set_toast("No .raw file available")
                else:
                    try:
                        new_it, new_iter, new_w, new_h, new_live = open_source("live", raw_file)
                        iterator, iter_obj, is_live = new_it, new_iter, new_live
                        cfg["mode"] = "live"
                        source_label = "LIVE CAMERA"
                        if new_w != width or new_h != height:
                            width, height = new_w, new_h
                            tracker.close()
                            tracker = build_tracker(width, height, cfg)
                            renderer = DebugRenderer(width, height, window_scale=cfg["window_scale"])
                        else:
                            tracker.reset()
                            renderer.reset_trails()
                        frame_idx = 0
                        sim_time_s = 0.0
                        set_toast("Switched to LIVE CAMERA")
                    except Exception as exc:
                        set_toast(f"Live camera unavailable ({exc})", dur=3.2)
            elif key in (ord("m"), ord("M")):
                cfg["duel_mode"] = not bool(tracker.duel_mode)
                if cfg["mode"] == "duel" and not cfg["duel_mode"]:
                    cfg["mode"] = "live" if is_live else "raw"
                tracker.close()
                tracker = build_tracker(width, height, cfg)
                renderer.reset_trails()
                set_toast(f"Mode -> {'1v1 DUEL' if tracker.duel_mode else 'SOLO / CO-OP'}")
            elif key in (ord("t"), ord("T")):
                cfg["tracker"] = "movenet" if cfg["tracker"] == "flow" else "flow"
                tracker.close()
                tracker = build_tracker(width, height, cfg)
                renderer.reset_trails()
                set_toast(f"Tracker -> {cfg['tracker'].upper()}")
            elif key in (ord("b"), ord("B")):
                bi = (BACKGROUNDS.index(cfg["background"]) + 1) % len(BACKGROUNDS)
                cfg["background"] = BACKGROUNDS[bi]
                set_toast(f"Background -> {cfg['background'].upper()}")
            elif key in (ord("d"), ord("D")):
                cfg["denoise"] = not bool(tracker.denoise)
                tracker.denoise = cfg["denoise"]
                set_toast(f"Denoise -> {'ON' if tracker.denoise else 'OFF'}")
            elif key in (ord("w"), ord("W")):
                cfg["sway_filter"] = not bool(tracker.sway_filter)
                tracker.sway_filter = cfg["sway_filter"]
                set_toast(f"Sway Filter -> {'ON' if tracker.sway_filter else 'OFF'}")
            elif key in (ord("k"), ord("K")):
                cfg["skeleton_assist"] = not bool(cfg["skeleton_assist"])
                tracker.skeleton_assist = bool(cfg["skeleton_assist"]) and tracker.duel_mode
                set_toast(f"Skeleton Assist -> {'ON' if tracker.skeleton_assist else 'OFF'}")
            elif key in (ord("+"), ord("=")):
                cur = float(cfg["playback_speed"])
                idx_s = PLAYBACK_SPEEDS.index(cur) if cur in PLAYBACK_SPEEDS else 3
                cfg["playback_speed"] = PLAYBACK_SPEEDS[min(len(PLAYBACK_SPEEDS) - 1, idx_s + 1)]
                next_frame_t = time.perf_counter()
                sp_t = "MAX" if cfg["playback_speed"] <= 0 else f"{cfg['playback_speed']:g}x"
                set_toast(f"Playback speed -> {sp_t}")
            elif key in (ord("-"), ord("_")):
                cur = float(cfg["playback_speed"])
                idx_s = PLAYBACK_SPEEDS.index(cur) if cur in PLAYBACK_SPEEDS else 3
                cfg["playback_speed"] = PLAYBACK_SPEEDS[max(0, idx_s - 1)]
                next_frame_t = time.perf_counter()
                sp_t = "MAX" if cfg["playback_speed"] <= 0 else f"{cfg['playback_speed']:g}x"
                set_toast(f"Playback speed -> {sp_t}")
            elif key in (ord("i"), ord("I")):
                cfg["overlays"]["sidebar"] = not cfg["overlays"].get("sidebar", True)
            elif key in (ord("p"), ord("P")):
                if tuning_panel.is_open:
                    tuning_panel.close()
                else:
                    tuning_panel.open(cfg, tracker)
            elif key in (ord("s"), ord("S")):
                if last_composed is not None and last_record is not None:
                    spng, _ = output_mgr.save_snapshot(last_composed, last_record)
                    set_toast(f"Saved snapshot: {os.path.basename(spng)}")
            elif key in (ord("l"), ord("L")):
                on, lpath = output_mgr.toggle_jsonl()
                set_toast(f"JSONL log {'STARTED' if on else 'SAVED'}: {os.path.basename(lpath)}")
            elif key in (ord("v"), ord("V")):
                if last_composed is not None:
                    on, vpath = output_mgr.toggle_video(last_composed.shape, fps=min(60.0, max(15.0, fps_ema)))
                    if vpath:
                        set_toast(f"Video {'RECORDING' if on else 'SAVED'}: {os.path.basename(vpath)}")
                    else:
                        set_toast("Failed to open VideoWriter")
            elif key in (ord("x"), ord("X")):
                if save_debug_config(args.config, cfg):
                    set_toast(f"Saved config -> {os.path.basename(args.config)}")
            else:
                ov_map = {
                    ord("1"): ("hands", "Hands & Trails"),
                    ord("2"): ("skeleton_refined", "Refined Skeleton"),
                    ord("3"): ("skeleton_raw", "Raw CNN Skeleton"),
                    ord("4"): ("anchors_rois", "Anchors & ROIs"),
                    ord("5"): ("torso_sway", "Torso & Sway Masks"),
                    ord("6"): ("optical_flow", "Optical Flow Vectors"),
                    ord("7"): ("activity_heatmap", "Activity Heatmap"),
                    ord("8"): ("geodesics", "Duel Geodesic Map"),
                    ord("9"): ("motion_grid", "32x24 Motion Grid"),
                    ord("0"): ("candidates", "Candidates & Tracks"),
                }
                if key in ov_map:
                    ov_key, ov_label = ov_map[key]
                    cfg["overlays"][ov_key] = not cfg["overlays"].get(ov_key, False)
                    if ov_key == "hands":
                        cfg["overlays"]["trails"] = cfg["overlays"]["hands"]
                    set_toast(f"{ov_label}: {'ON' if cfg['overlays'][ov_key] else 'OFF'}", dur=1.6)

        return 0
    except KeyboardInterrupt:
        print("\n[DebugTracker] Interrupted by user.", flush=True)
        return 0
    except Exception:
        traceback.print_exc()
        return 1
    finally:
        tuning_panel.close()
        if not args.headless:
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass
        if tracker is not None:
            tracker.close()
        if unity_mirror is not None:
            unity_mirror.close()
        output_mgr.close()


if __name__ == "__main__":
    import multiprocessing as mp

    mp.freeze_support()
    sys.exit(main())
