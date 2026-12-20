import argparse
import math
import os
import socket
import struct
import sys
import time
import traceback
import cv2
import numpy as np
from metavision_core.event_io import EventsIterator
import metavision_sdk_cv as mv_cv

MAGIC = b"EVS2"
GRID_W = 32
GRID_H = 24

_WOOD_BG_CACHE = {}


def get_light_wood_bg(height, width):
    key = (height, width)
    if key in _WOOD_BG_CACHE:
        return _WOOD_BG_CACHE[key]

    y = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    x = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :]

    plank_pos = x * 8.0
    plank_idx = np.floor(plank_pos)
    plank_frac = plank_pos - plank_idx

    grain1 = np.sin(y * 38.0 + plank_idx * 1.9 + np.sin(x * 45.0 + plank_idx * 3.1) * 1.6) * 0.5 + 0.5
    grain2 = np.cos(y * 110.0 + x * 24.0 + plank_idx * 2.7) * 0.5 + 0.5
    knot_wave = np.sin(y * 14.0 + plank_idx * 4.2) * 0.5 + 0.5

    plank_tone = 0.94 + 0.10 * np.sin(plank_idx * 2.3 + 0.5)
    tone = (0.86 + 0.10 * grain1 + 0.05 * grain2 + 0.04 * knot_wave) * plank_tone

    seam_dist = np.minimum(plank_frac, 1.0 - plank_frac)
    seam_factor = np.clip(seam_dist / 0.022, 0.68, 1.0)
    tone = tone * seam_factor

    r = np.clip(218.0 * tone, 0, 255).astype(np.uint8)
    g = np.clip(178.0 * tone, 0, 255).astype(np.uint8)
    b = np.clip(124.0 * tone, 0, 255).astype(np.uint8)

    wood_bg = np.stack([r, g, b], axis=-1)
    _WOOD_BG_CACHE[key] = wood_bg
    return wood_bg


class DuelHandTrack:
    def __init__(
        self,
        track_id,
        player_id,
        mx,
        py,
        vx,
        vy,
        intensity,
        score,
        lock_strength=1.0,
        outside_torso=True,
        cc_id=0,
        crossed_cleanly=False,
    ):
        self.track_id = track_id
        self.player_id = player_id
        self.mx = float(mx)
        self.py = float(py)
        self.vx = float(vx)
        self.vy = float(vy)
        self.intensity = float(intensity)
        self.score = float(score)
        self.lock_strength = float(lock_strength)
        self.llr = (-1.0 if player_id == 1 else 1.0) * float(np.clip(lock_strength, 1.0, 8.0))
        self.age = 1
        self.missed = 0
        self.outside_frames = 1 if outside_torso else 0
        self.cc_id = int(cc_id)
        self.crossed_cleanly = bool(crossed_cleanly)
        self.home_frames = 0

    def predict(self, dt):
        if self.missed >= 4:
            return self.mx, self.py
        damp = 0.85 ** self.missed
        eff_dt = dt * (1 + self.missed)
        return self.mx + self.vx * damp * eff_dt, self.py + self.vy * damp * eff_dt


class DuelArenaTracker:
    def __init__(self, width, height, collect_debug=False):
        self.width = float(width)
        self.height = float(height)
        self.collect_debug = bool(collect_debug)
        self.last_debug_candidates = []
        self.scale = max(0.75, float(width) / 640.0)
        self.gw = int(width) // 8
        self.gh = int(height) // 8
        self.gw2 = max(1, self.gw // 2)
        self.gh2 = max(1, self.gh // 2)

        self.p1_x = self.width * 0.26
        self.p2_x = self.width * 0.76
        self.p1_vx = 0.0
        self.p2_vx = 0.0
        self.shoulder_y = self.height * 0.34

        self.torso_ema = np.zeros((self.gh, self.gw), dtype=np.float32)
        self.body_presence_ema = np.zeros((self.gh, self.gw), dtype=np.float32)
        self.sleeve_fill_ema = np.zeros((self.gh, self.gw), dtype=np.float32)
        self.crisp_fill = np.zeros((self.gh, self.gw), dtype=np.float32)
        self.crisp_fast = np.zeros((self.gh, self.gw), dtype=np.float32)
        self.p1_has_body = False
        self.p2_has_body = False
        self.two_players_timer = 0
        self.dist_p1 = np.full((self.gh2, self.gw2), 200.0, dtype=np.float32)
        self.dist_p2 = np.full((self.gh2, self.gw2), 200.0, dtype=np.float32)
        self.cc_labels = np.zeros((self.gh, self.gw), dtype=np.int32)
        self.cc_touch_p1 = {}
        self.cc_touch_p2 = {}
        self.total_crisp_p1_body = 0
        self.total_crisp_p2_body = 0
        self._geodesics_dirty = True

        self.tracks = []
        self._next_track_id = 1
        self.skel_priors = {}
        self._raw_skels_cache = []
        self.fill_p90_ema = 35.0
        self.fast_p90_ema = 20.0
        self._contrast_samples = 0
        self.fill_gain = 1.0
        self.fast_gain = 1.0
        self.skel_both_timer = 0

        row_idx = np.arange(self.gh, dtype=np.float32)
        norm_y = row_idx / max(1.0, float(self.gh - 1))
        self.body_row_weights = np.clip((norm_y - 0.34) / 0.55, 0.0, 1.0) ** 1.35

    def _run_shoulder_geodesic_fast(
        self, step_cost, blk_torso, blk_fill, blk_fast, anchor_mx, is_left_player, owner_pid=0
    ):
        s = self.scale
        gh2, gw2 = self.gh2, self.gw2
        padded = np.full((gh2 + 2, gw2 + 2), 1e5, dtype=np.float32)
        dist = padded[1:-1, 1:-1]

        if is_left_player:
            sx0 = max(0, int((anchor_mx - 42.0 * s) // 16))
            sx1 = min(gw2, int((anchor_mx + 84.0 * s) // 16) + 1)
        else:
            sx0 = max(0, int((anchor_mx - 84.0 * s) // 16))
            sx1 = min(gw2, int((anchor_mx + 42.0 * s) // 16) + 1)

        sy0 = max(0, int((self.height * 0.16) // 16))
        sy1 = min(gh2, int((self.height * 0.64) // 16) + 1)

        sub_t = blk_torso[sy0:sy1, sx0:sx1]
        sub_f = blk_fill[sy0:sy1, sx0:sx1]
        sub_fa = blk_fast[sy0:sy1, sx0:sx1]

        seed_mask = sub_t >= 1.2
        if seed_mask.any():
            seed_vals = np.where(
                (sub_t >= 2.8) & ((sub_fa >= 1.5) | (sub_f >= 8.0)),
                0.0,
                np.where(sub_t >= 2.0, 4.0, 9.0),
            ).astype(np.float32)
            dist[sy0:sy1, sx0:sx1] = np.where(seed_mask, seed_vals, 1e5)
        else:
            cy = min(gh2 - 1, max(0, int((self.height * 0.42) // 16)))
            cx = min(gw2 - 1, max(0, int(anchor_mx // 16)))
            dist[cy, cx] = 52.0

        # Anchor shoulder geodesic to raw MoveEnet neck & inner shoulder when a player's torso
        # stands still while flicking only a hand (prevents outer-arm anchor drift -> huge g1/g2).
        sp = self.skel_priors.get(owner_pid)
        if sp is not None:
            for pt_x, pt_y in ((sp["neck_mx"], sp["neck_y"]), sp["inner_sh"]):
                sk_cx = min(gw2 - 1, max(0, int(pt_x // 16)))
                sk_cy = min(gh2 - 1, max(0, int(pt_y // 16)))
                for dy_s in (-1, 0, 1):
                    ry_s = min(gh2 - 1, max(0, sk_cy + dy_s))
                    dist[ry_s, sk_cx] = min(float(dist[ry_s, sk_cx]), 6.0)

        c_orth = step_cost
        c_diag = step_cost * np.float32(1.4142)
        n_iters = max(28, int(gw2 * 0.78))
        for _ in range(n_iters):
            best_orth = np.minimum(
                np.minimum(padded[:-2, 1:-1], padded[2:, 1:-1]),
                np.minimum(padded[1:-1, :-2], padded[1:-1, 2:]),
            ) + c_orth
            best_diag = np.minimum(
                np.minimum(padded[:-2, :-2], padded[:-2, 2:]),
                np.minimum(padded[2:, :-2], padded[2:, 2:]),
            ) + c_diag
            np.minimum(dist, np.minimum(best_orth, best_diag), out=dist)

        return dist.copy()

    def _get_adaptive_sep_params(self):
        s = self.scale
        sep = abs(self.p2_x - self.p1_x)
        if sep >= 250.0 * s:
            return sep, 1.0, 64.0 * s, 48.0 * s, 52.0 * s, 34.0 * s
        sep_ratio = float(np.clip(sep / max(250.0 * s, 1.0), 0.62, 1.0))
        return (
            sep,
            sep_ratio,
            max(38.0 * s, 64.0 * s * sep_ratio),
            max(30.0 * s, 48.0 * s * sep_ratio),
            max(34.0 * s, 52.0 * s * sep_ratio),
            max(22.0 * s, 34.0 * s * sep_ratio),
        )

    def _ensure_geodesics_computed(self):
        if not self._geodesics_dirty:
            return
        fg = self.fill_gain
        fag = self.fast_gain
        h_even, w_even = self.gh2 * 2, self.gw2 * 2
        blk_torso = self.torso_ema[:h_even, :w_even].reshape(self.gh2, 2, self.gw2, 2).max(axis=(1, 3))
        blk_fill = self.crisp_fill[:h_even, :w_even].reshape(self.gh2, 2, self.gw2, 2).max(axis=(1, 3))
        blk_fast = self.crisp_fast[:h_even, :w_even].reshape(self.gh2, 2, self.gw2, 2).sum(axis=(1, 3))
        blk_fill_dil = cv2.dilate(blk_fill, np.ones((3, 3), dtype=np.uint8))

        c_fill_lo = max(3.0, 6.0 * fg)
        c_fill_hi = max(5.0, 10.0 * fg)
        c_fast_hi = max(0.85, 2.2 * fag)
        c_fast_lo = max(0.32, 0.8 * fag)

        step_cost = np.where(
            (blk_fast >= c_fast_hi) | ((blk_fill >= c_fill_hi) & (blk_fast >= c_fast_lo)),
            1.0,
            np.where(
                blk_fill >= c_fill_lo,
                2.5,
                np.where(blk_fill_dil >= c_fill_lo, 5.5, 22.0),
            ),
        ).astype(np.float32)

        p1_left = self.p1_x <= self.p2_x
        self.dist_p1 = self._run_shoulder_geodesic_fast(
            step_cost, blk_torso, blk_fill, blk_fast, self.p1_x, p1_left, owner_pid=1
        )
        self.dist_p2 = self._run_shoulder_geodesic_fast(
            step_cost, blk_torso, blk_fill, blk_fast, self.p2_x, not p1_left, owner_pid=2
        )

        cc_k = np.ones((3, 5), dtype=np.uint8) if fg < 0.85 else np.ones((3, 3), dtype=np.uint8)
        cc_bin = cv2.morphologyEx((self.crisp_fill >= c_fill_lo).astype(np.uint8), cv2.MORPH_CLOSE, cc_k)
        n_cc, cc_labels = cv2.connectedComponents(cc_bin, connectivity=8)
        self.cc_labels = cc_labels

        _, _, band_hw_px, _, _, _ = self._get_adaptive_sep_params()
        r0, r1 = int(self.gh * 0.16), int(self.gh * 0.85)
        hw = max(5, int(round(band_hw_px / 8.0)))
        p1_c = int(np.clip(self.p1_x // 8, 0, self.gw - 1))
        p2_c = int(np.clip(self.p2_x // 8, 0, self.gw - 1))
        band_p1 = cc_labels[r0:r1, max(0, p1_c - hw) : min(self.gw, p1_c + hw + 1)]
        band_p2 = cc_labels[r0:r1, max(0, p2_c - hw) : min(self.gw, p2_c + hw + 1)]
        cnt_p1 = np.bincount(band_p1.ravel(), minlength=n_cc)
        cnt_p2 = np.bincount(band_p2.ravel(), minlength=n_cc)

        self.cc_touch_p1 = {cid: int(cnt_p1[cid]) for cid in range(1, n_cc)}
        self.cc_touch_p2 = {cid: int(cnt_p2[cid]) for cid in range(1, n_cc)}
        self.total_crisp_p1_body = int((band_p1 > 0).sum())
        self.total_crisp_p2_body = int((band_p2 > 0).sum())
        self._geodesics_dirty = False

    def _lookup_cc_id(self, mx, py):
        hx = int(np.clip(mx // 8, 0, self.gw - 1))
        hy = int(np.clip(py // 8, 0, self.gh - 1))
        cid = int(self.cc_labels[hy, hx])
        if cid > 0:
            return cid
        sub = self.cc_labels[max(0, hy - 1) : min(self.gh, hy + 2), max(0, hx - 1) : min(self.gw, hx + 2)]
        nz = sub[sub > 0]
        if nz.size > 0:
            return int(np.bincount(nz).argmax())
        return 0

    def update_players(
        self,
        cell_fill_mirrored,
        cell_thick_mirrored,
        cell_fast_mirrored,
        fast5_mirrored,
        req_fast,
        dt,
        body_centers_mirrored=None,
        raw_skeletons=None,
    ):
        s = self.scale
        body_obs = np.where(fast5_mirrored >= req_fast * 1.35, 0.0, np.minimum(cell_fill_mirrored, 24.0))
        self.torso_ema = 0.91 * self.torso_ema + 0.09 * body_obs
        self.body_presence_ema = 0.94 * self.body_presence_ema + 0.06 * (body_obs >= 2.5).astype(np.float32)

        self.sleeve_fill_ema = np.maximum(cell_fill_mirrored, 0.72 * self.sleeve_fill_ema)
        self.crisp_fill = np.maximum(cell_fill_mirrored, 0.42 * self.crisp_fill)
        self.crisp_fast = np.maximum(cell_fast_mirrored, 0.42 * self.crisp_fast)

        # Warmed-up p90 live contrast normalization (1.00 on clean high-contrast feeds,
        # scales smoothly on dimmer live lighting / plain clothing / farther distance).
        act_fast = self.crisp_fast[self.crisp_fast >= 1.0]
        act_fill = self.crisp_fill[self.crisp_fill >= 2.0]
        if act_fast.size >= 40 and act_fill.size >= 80:
            self._contrast_samples += 1
            p90_fa = float(np.percentile(act_fast, 90.0))
            p90_f = float(np.percentile(act_fill, 90.0))
            self.fast_p90_ema = 0.93 * self.fast_p90_ema + 0.07 * p90_fa
            self.fill_p90_ema = 0.93 * self.fill_p90_ema + 0.07 * p90_f
            if self._contrast_samples >= 20:
                self.fast_gain = float(np.clip((self.fast_p90_ema - 5.0) / 14.0, 0.36, 1.0))
                raw_fg = (self.fill_p90_ema - 12.0) / 21.0
                self.fill_gain = float(np.clip(min(raw_fg, self.fast_gain + 0.08), 0.48, 1.0))

        sk_src = raw_skeletons if raw_skeletons is not None else self._raw_skels_cache
        if raw_skeletons is not None:
            self._raw_skels_cache = raw_skeletons
        skel_necks = {}
        skel_conf = {}
        for item in sk_src:
            pid = int(item[0])
            if pid not in (1, 2):
                continue
            joints, confs = item[1], item[2]
            if joints.shape[0] < 9 or confs[1] < 0.22 or confs[2] < 0.22:
                continue
            mx1 = (self.width - 1.0) - float(joints[1, 0])
            mx2 = (self.width - 1.0) - float(joints[2, 0])
            skel_necks[pid] = 0.5 * (mx1 + mx2)
            skel_conf[pid] = min(float(confs[1]), float(confs[2]))

        skel_both_valid = (
            1 in skel_necks
            and 2 in skel_necks
            and abs(skel_necks[2] - skel_necks[1]) >= 125.0 * s
            and ((skel_necks[1] <= skel_necks[2]) == (self.p1_x <= self.p2_x))
        )

        col_mass = (self.torso_ema * self.body_row_weights[:, None]).sum(axis=0)
        col_coords = (np.arange(self.gw, dtype=np.float32) + 0.5) * 8.0
        if body_centers_mirrored:
            for bc_mx in body_centers_mirrored:
                col_mass = col_mass + 5.0 * np.exp(-0.5 * ((col_coords - bc_mx) / (26.0 * s)) ** 2)

        k_smooth = max(9, int(round(13.0 * s)) | 1)
        col_mass_raw = cv2.boxFilter(col_mass[None, :], ddepth=-1, ksize=(1, k_smooth), normalize=True)[0]

        # Quiet-only & close-only skeleton torso anchoring: preserves normal active optical-flow
        # torso tracking untouched, while locking stationary players and resolving close pairs.
        p1_quiet = False
        p2_quiet = False
        if skel_both_valid:
            skel_sep = abs(skel_necks[2] - skel_necks[1])
            is_close_pair = skel_sep < 210.0 * s
            for pid in (1, 2):
                nmx = skel_necks[pid]
                c_n = int(np.clip(nmx // 8, 0, self.gw - 1))
                local_m = float(col_mass_raw[max(0, c_n - 7) : min(self.gw, c_n + 8)].max(initial=0.0))
                if local_m < 2.2:
                    if pid == 1:
                        p1_quiet = True
                    else:
                        p2_quiet = True
                if local_m < 2.2 or is_close_pair:
                    col_mass = col_mass + 8.0 * np.exp(-0.5 * ((col_coords - nmx) / (22.0 * s)) ** 2)
            col_mass = cv2.boxFilter(col_mass[None, :], ddepth=-1, ksize=(1, k_smooth), normalize=True)[0]
            min_body_sep = float(np.clip(skel_sep * 0.74, 138.0 * s, 215.0 * s))
        else:
            col_mass = col_mass_raw
            min_body_sep = 215.0 * s

        col_x = col_coords
        min_sep_cols = max(15, int(round(min_body_sep / 8.0)))

        p1_pred = float(np.clip(self.p1_x + self.p1_vx * dt * 0.5, self.width * 0.16, self.width * 0.81))
        p2_pred = float(np.clip(self.p2_x + self.p2_vx * dt * 0.5, self.width * 0.19, self.width * 0.82))

        idx_a = int(np.argmax(col_mass))
        val_a = float(col_mass[idx_a])

        def local_centroid(pk_idx):
            r_cols = max(6, int(round(9.0 * s)))
            i0 = max(0, pk_idx - r_cols)
            i1 = min(self.gw, pk_idx + r_cols + 1)
            w_slice = np.maximum(0.0, col_mass[i0:i1] - 0.6)
            w_tot = float(w_slice.sum())
            if w_tot > 1e-3:
                return float((col_x[i0:i1] * w_slice).sum() / w_tot), w_tot
            return float(col_x[pk_idx]), 0.0

        def guard_skel_torso_peak(pid, cur_c, cur_w):
            if (not skel_both_valid) or skel_conf.get(pid, 0.0) < 0.34:
                return cur_c, cur_w
            nmx = skel_necks[pid]
            if abs(cur_c - nmx) <= 58.0 * s:
                return cur_c, cur_w
            # Flow peak jumped >58px from high-confidence MoveEnet neck (outstretched outer arm or
            # frame-edge ghost); re-center onto real torso mass around the MoveEnet neck.
            r_srch = max(5, int(round(48.0 * s / 8.0)))
            c_n = int(np.clip(nmx // 8, 0, self.gw - 1))
            j0 = max(0, c_n - r_srch)
            j1 = min(self.gw, c_n + r_srch + 1)
            loc_slice = col_mass[j0:j1]
            loc_rel = int(np.argmax(loc_slice))
            if float(loc_slice[loc_rel]) >= 2.2:
                lcx, lw = local_centroid(j0 + loc_rel)
                if abs(lcx - nmx) <= 56.0 * s:
                    return lcx, max(lw, 10.0)
            return float(nmx), 10.0

        if val_a >= 2.0:
            cx_a, wa = local_centroid(idx_a)
            suppressed = col_mass.copy()
            suppressed[max(0, idx_a - min_sep_cols) : min(self.gw, idx_a + min_sep_cols + 1)] = 0.0
            idx_b = int(np.argmax(suppressed))
            val_b = float(suppressed[idx_b])

            if val_b >= 2.2 and val_b >= 0.18 * val_a:
                cx_b, wb = local_centroid(idx_b)
                cost_dir = abs(cx_a - p1_pred) + abs(cx_b - p2_pred)
                cost_swp = abs(cx_b - p1_pred) + abs(cx_a - p2_pred)
                order_pen_dir = 0.0 if cx_a <= cx_b else 32.0 * s
                order_pen_swp = 0.0 if cx_b <= cx_a else 32.0 * s
                if (cost_swp + order_pen_swp) < (cost_dir + order_pen_dir):
                    c1, w1_s, c2, w2_s = cx_b, wb, cx_a, wa
                else:
                    c1, w1_s, c2, w2_s = cx_a, wa, cx_b, wb

                c1, w1_s = guard_skel_torso_peak(1, c1, w1_s)
                c2, w2_s = guard_skel_torso_peak(2, c2, w2_s)

                a1 = 0.22 if w1_s >= 10.0 else 0.08
                a2 = 0.22 if w2_s >= 10.0 else 0.08
                new_p1 = float(np.clip((1.0 - a1) * self.p1_x + a1 * c1, self.width * 0.16, self.width * 0.81))
                new_p2 = float(np.clip((1.0 - a2) * self.p2_x + a2 * c2, self.width * 0.19, self.width * 0.82))
                self.p1_vx = 0.75 * self.p1_vx + 0.25 * ((new_p1 - self.p1_x) / max(dt, 1e-3))
                self.p2_vx = 0.75 * self.p2_vx + 0.25 * ((new_p2 - self.p2_x) / max(dt, 1e-3))
                self.p1_x = new_p1
                self.p2_x = new_p2
            else:
                if abs(cx_a - p1_pred) <= abs(cx_a - p2_pred):
                    c1, _ = guard_skel_torso_peak(1, cx_a, wa)
                    new_p1 = float(np.clip(0.80 * self.p1_x + 0.20 * c1, self.width * 0.16, self.width * 0.81))
                    self.p1_vx = 0.75 * self.p1_vx + 0.25 * ((new_p1 - self.p1_x) / max(dt, 1e-3))
                    self.p1_x = new_p1
                    self.p2_vx *= 0.80
                    if skel_both_valid and skel_conf.get(2, 0.0) >= 0.34 and abs(self.p2_x - skel_necks[2]) > 42.0 * s:
                        c2_fb, _ = guard_skel_torso_peak(2, self.p2_x, 0.0)
                        self.p2_x = float(np.clip(0.86 * self.p2_x + 0.14 * c2_fb, self.width * 0.19, self.width * 0.82))
                    if abs(self.p2_x - self.p1_x) < min_body_sep:
                        self.p2_x = float(np.clip(self.p1_x + min_body_sep, self.width * 0.56, self.width * 0.82))
                else:
                    c2, _ = guard_skel_torso_peak(2, cx_a, wa)
                    new_p2 = float(np.clip(0.80 * self.p2_x + 0.20 * c2, self.width * 0.19, self.width * 0.82))
                    self.p2_vx = 0.75 * self.p2_vx + 0.25 * ((new_p2 - self.p2_x) / max(dt, 1e-3))
                    self.p2_x = new_p2
                    self.p1_vx *= 0.80
                    if skel_both_valid and skel_conf.get(1, 0.0) >= 0.34 and abs(self.p1_x - skel_necks[1]) > 42.0 * s:
                        c1_fb, _ = guard_skel_torso_peak(1, self.p1_x, 0.0)
                        self.p1_x = float(np.clip(0.86 * self.p1_x + 0.14 * c1_fb, self.width * 0.16, self.width * 0.81))
                    if abs(self.p2_x - self.p1_x) < min_body_sep:
                        self.p1_x = float(np.clip(self.p2_x - min_body_sep, self.width * 0.16, self.width * 0.44))
        else:
            self.p1_vx *= 0.85
            self.p2_vx *= 0.85

        if skel_both_valid:
            if p1_quiet and abs(skel_necks[1] - self.p1_x) <= 130.0 * s:
                self.p1_x = 0.86 * self.p1_x + 0.14 * skel_necks[1]
            if p2_quiet and abs(skel_necks[2] - self.p2_x) <= 130.0 * s:
                self.p2_x = 0.86 * self.p2_x + 0.14 * skel_necks[2]

        p1_c = int(self.p1_x // 8)
        p2_c = int(self.p2_x // 8)
        _, _, band_hw_px, _, _, _ = self._get_adaptive_sep_params()
        pres_hw = max(6, int(round(band_hw_px / 8.0)))
        c1_0, c1_1 = max(0, p1_c - pres_hw), min(self.gw, p1_c + pres_hw + 1)
        c2_0, c2_1 = max(0, p2_c - pres_hw), min(self.gw, p2_c + pres_hw + 1)

        upper_r1 = int(self.gh * 0.38)
        torso_r0 = int(self.gh * 0.36)
        hip_r0 = int(self.gh * 0.54)
        live_u1 = int((self.sleeve_fill_ema[0:upper_r1, c1_0:c1_1] >= 3.0).sum())
        live_u2 = int((self.sleeve_fill_ema[0:upper_r1, c2_0:c2_1] >= 3.0).sum())
        live_t1 = int((self.sleeve_fill_ema[torso_r0 : self.gh, c1_0:c1_1] >= 3.0).sum())
        live_t2 = int((self.sleeve_fill_ema[torso_r0 : self.gh, c2_0:c2_1] >= 3.0).sum())
        live_h1 = int((self.sleeve_fill_ema[hip_r0 : self.gh, c1_0:c1_1] >= 3.0).sum())
        live_h2 = int((self.sleeve_fill_ema[hip_r0 : self.gh, c2_0:c2_1] >= 3.0).sum())

        flow_both_present = (
            abs(self.p2_x - self.p1_x) >= min(205.0 * s, min_body_sep * 0.95)
            and live_u1 >= 14
            and live_u2 >= 14
            and live_t1 >= 34
            and live_t2 >= 34
            and live_h1 >= 12
            and live_h2 >= 12
        )

        if skel_both_valid or flow_both_present:
            self.two_players_timer = 540
        elif self.two_players_timer > 0:
            self.two_players_timer -= 1

        if self.two_players_timer > 0 or self.skel_both_timer > 0:
            self.p1_has_body = True
            self.p2_has_body = True
        else:
            pres1 = float(self.body_presence_ema[hip_r0 : self.gh, c1_0:c1_1].sum()) + 0.1 * live_t1
            pres2 = float(self.body_presence_ema[hip_r0 : self.gh, c2_0:c2_1].sum()) + 0.1 * live_t2
            if pres1 >= pres2:
                self.p1_has_body = True
                self.p2_has_body = False
            else:
                self.p1_has_body = False
                self.p2_has_body = True

        self._geodesics_dirty = True

    def set_skeleton_priors(self, raw_skeletons):
        """Ingest raw unmirrored worker MoveEnet poses as optional soft anatomical priors."""
        self._raw_skels_cache = raw_skeletons if raw_skeletons else []
        if not raw_skeletons:
            self.skel_priors = {}
            if self.skel_both_timer > 0:
                self.skel_both_timer -= 1
            return

        priors = {}
        w = self.width
        h = self.height
        s = self.scale
        p1_left = self.p1_x <= self.p2_x

        for item in raw_skeletons:
            pid = int(item[0])
            if pid not in (1, 2):
                continue
            joints, confs = item[1], item[2]
            if joints.shape[0] < 9 or confs[1] < 0.18 or confs[2] < 0.18:
                continue
            th = float(item[3]) if len(item) >= 4 else (h * 0.28)

            j_mir = joints.copy()
            j_mir[:, 0] = (w - 1.0) - j_mir[:, 0]

            neck_mx = 0.5 * (float(j_mir[1, 0]) + float(j_mir[2, 0]))
            neck_y = 0.5 * (float(j_mir[1, 1]) + float(j_mir[2, 1]))
            body_x = self.p1_x if pid == 1 else self.p2_x
            max_body_d = (100.0 if (confs[1] < 0.26 or confs[2] < 0.26) else 140.0) * s
            if abs(neck_mx - body_x) > max_body_d:
                continue

            sh_w = max(48.0 * s, abs(float(j_mir[1, 0]) - float(j_mir[2, 0])))
            opp_x = self.p2_x if pid == 1 else self.p1_x
            if abs(float(j_mir[1, 0]) - opp_x) <= abs(float(j_mir[2, 0]) - opp_x):
                inner_sh = (float(j_mir[1, 0]), float(j_mir[1, 1]))
            else:
                inner_sh = (float(j_mir[2, 0]), float(j_mir[2, 1]))

            arms = []
            for sh_i, el_i, wr_i in ((1, 3, 7), (2, 4, 8)):
                arms.append(
                    (
                        float(j_mir[sh_i, 0]), float(j_mir[sh_i, 1]), float(confs[sh_i]),
                        float(j_mir[el_i, 0]), float(j_mir[el_i, 1]), float(confs[el_i]),
                        float(j_mir[wr_i, 0]), float(j_mir[wr_i, 1]), float(confs[wr_i]),
                    )
                )

            toward_opp = 1.0 if ((pid == 1 and p1_left) or (pid == 2 and not p1_left)) else -1.0
            both_tucked = False
            if confs[7] >= 0.22 and confs[8] >= 0.22:
                lim_x = max(sh_w * 1.15, 92.0 * s)
                min_y = neck_y + th * 0.22
                w7_near = abs(float(j_mir[7, 0]) - neck_mx) <= lim_x and float(j_mir[7, 1]) >= min_y
                w8_near = abs(float(j_mir[8, 0]) - neck_mx) <= lim_x and float(j_mir[8, 1]) >= min_y
                e3_reaches = confs[3] >= 0.22 and ((float(j_mir[3, 0]) - neck_mx) * toward_opp > sh_w * 0.85)
                e4_reaches = confs[4] >= 0.22 and ((float(j_mir[4, 0]) - neck_mx) * toward_opp > sh_w * 0.85)
                both_tucked = w7_near and w8_near and (not e3_reaches) and (not e4_reaches)

            priors[pid] = {
                "neck_mx": neck_mx,
                "neck_y": neck_y,
                "torso_h": th,
                "sh_w": sh_w,
                "inner_sh": inner_sh,
                "arms": arms,
                "both_tucked": both_tucked,
            }
        self.skel_priors = priors
        if 1 in priors and 2 in priors and abs(priors[2]["neck_mx"] - priors[1]["neck_mx"]) >= 120.0 * s:
            self.skel_both_timer = 540
        elif self.skel_both_timer > 0:
            self.skel_both_timer -= 1

    def _eval_player_skel_align(self, pid, mx, py):
        sp = self.skel_priors.get(pid)
        if sp is None:
            return 0.0
        s = self.scale
        th = sp["torso_h"]
        best_a = 0.0
        for sh_x, sh_y, sh_c, el_x, el_y, el_c, wr_x, wr_y, wr_c in sp["arms"]:
            dw = math.hypot(mx - wr_x, py - wr_y) if wr_c >= 0.24 else 1e9
            if wr_c >= 0.24 and dw < 82.0 * s:
                w_sc = (1.0 - dw / (82.0 * s)) * min(1.0, wr_c / 0.35)
                if w_sc > best_a:
                    best_a = w_sc
            if sh_c >= 0.18 and el_c >= 0.22:
                ux, uy = el_x - sh_x, el_y - sh_y
                seg_l = math.hypot(ux, uy)
                d_sh = math.hypot(mx - sh_x, py - sh_y)
                # Do not shoot a straight shoulder->elbow ray past a clearly bent elbow whose
                # detected wrist points elsewhere (e.g., arms raised overhead pointing up).
                elbow_bent_away = False
                if wr_c >= 0.18 and dw >= 75.0 * s and seg_l >= 18.0 * s:
                    fx, fy = wr_x - el_x, wr_y - el_y
                    fl = math.hypot(fx, fy)
                    if fl >= 24.0 * s and ((fx * ux + fy * uy) / (fl * seg_l)) < 0.35:
                        elbow_bent_away = True
                if (not elbow_bent_away) and seg_l >= 18.0 * s and (seg_l * 0.75) <= d_sh <= max(th * 2.05, 250.0 * s):
                    vx_c, vy_c = mx - sh_x, py - sh_y
                    cos_a = (ux * vx_c + uy * vy_c) / max(seg_l * d_sh, 1e-4)
                    perp_d = abs(ux * vy_c - uy * vx_c) / max(seg_l, 1e-4)
                    if cos_a >= 0.90 and perp_d <= 44.0 * s:
                        d_el = math.hypot(mx - el_x, py - el_y)
                        fwd = (mx - el_x) * ux + (py - el_y) * uy
                        if d_el <= max(th * 1.35, 165.0 * s) and fwd >= -16.0 * s * seg_l:
                            ray_sc = (
                                ((cos_a - 0.90) / 0.10)
                                * max(0.20, 1.0 - perp_d / (48.0 * s))
                                * min(1.0, el_c / 0.35)
                                * 0.92
                            )
                            if ray_sc > best_a:
                                best_a = ray_sc
        return best_a

    def _eval_skeleton_evidence(self, mx, py):
        s = self.scale
        align = {
            1: self._eval_player_skel_align(1, mx, py),
            2: self._eval_player_skel_align(2, mx, py),
        }
        opp_tucked = {1: 0.0, 2: 0.0}
        for pid in (1, 2):
            opp = 2 if pid == 1 else 1
            sp_opp = self.skel_priors.get(opp)
            if sp_opp is not None and sp_opp["both_tucked"] and align[opp] < 0.15:
                min_dw = min(
                    math.hypot(mx - sp_opp["arms"][0][6], py - sp_opp["arms"][0][7]),
                    math.hypot(mx - sp_opp["arms"][1][6], py - sp_opp["arms"][1][7]),
                )
                if min_dw >= 105.0 * s:
                    opp_tucked[pid] = float(np.clip((min_dw - 105.0 * s) / (75.0 * s), 0.25, 1.0))
        return align, opp_tucked

    def _get_skel_shoulder_y_for_hand(self, owner_pid, mx_hand, py_hand, shoulder_mx):
        sp = self.skel_priors.get(owner_pid)
        if sp is None:
            return None
        sy = float(np.clip(sp["inner_sh"][1], self.height * 0.04, self.height * 0.52))
        if sy >= self.height * 0.24 or py_hand > self.height * 0.52:
            return None
        if math.hypot(mx_hand - shoulder_mx, py_hand - sy) > 305.0 * self.scale:
            return None
        opp_pid = 2 if owner_pid == 1 else 1
        a_own = self._eval_player_skel_align(owner_pid, mx_hand, py_hand)
        a_opp = self._eval_player_skel_align(opp_pid, mx_hand, py_hand)
        if a_opp >= 0.45 and a_own < 0.15:
            return None
        return sy

    def _crisp_arm_probe(self, mx_hand, py_hand, shoulder_mx, skel_sh_y=None):
        s = self.scale
        fill_thr = max(3.0, 6.0 * self.fill_gain)
        c_hand = int(np.clip(mx_hand // 8, 0, self.gw - 1))
        c_sh = int(np.clip(shoulder_mx // 8, 0, self.gw - 1))
        span = abs(c_sh - c_hand)
        if span <= 3:
            return 1.0, 0.0, 20.0, 5.0, float(span * 8)

        r_hand = float(py_hand) / 8.0
        tube_r = max(2, int(round((18.0 * s) / 8.0)))
        step = 1 if c_sh > c_hand else -1
        cols = list(range(c_hand, c_sh + step, step))
        denom = float(c_sh - c_hand)
        n_cols = float(len(cols))

        cand_sh_ys = [
            min(self.height * 0.42, max(self.height * 0.18, py_hand * 0.25 + self.height * 0.24 * 0.75)),
            min(self.height * 0.46, max(self.height * 0.22, py_hand * 0.55 + self.height * 0.36 * 0.45)),
        ]
        if skel_sh_y is not None:
            cand_sh_ys.append(skel_sh_y)

        best_tuple = None
        best_rank = -1e9
        for sh_y in cand_sh_ys:
            r_sh = float(sh_y) / 8.0
            hits = 0
            cur_gap = 0
            max_gap = 0
            pf_sum = 0.0
            pfa_sum = 0.0
            p_cnt = 0
            for idx, cx in enumerate(cols):
                t = (cx - c_hand) / denom
                ry = int(round(r_hand + t * (r_sh - r_hand)))
                y0 = max(0, ry - tube_r)
                y1 = min(self.gh, ry + tube_r + 1)
                fmax = float(self.crisp_fill[y0:y1, cx].max(initial=0.0))
                if fmax >= fill_thr:
                    hits += 1
                    cur_gap = 0
                else:
                    cur_gap += 1
                    if cur_gap > max_gap:
                        max_gap = cur_gap
                if 3 <= idx <= 13:
                    pf_sum += fmax
                    pfa_sum += float(self.crisp_fast[y0:y1, cx].max(initial=0.0))
                    p_cnt += 1

            cov = hits / n_cols
            gap_px = float(max_gap * 8)
            pf = (pf_sum / p_cnt) if p_cnt > 0 else 0.0
            pfa = (pfa_sum / p_cnt) if p_cnt > 0 else 0.0
            rank = cov * 100.0 - gap_px * 0.55 + min(pfa, 45.0) * 0.8 + min(pf, 50.0) * 0.3
            if rank > best_rank:
                best_rank = rank
                best_tuple = (cov, gap_px, pf, pfa, float(span * 8))

        return best_tuple

    def _inter_player_corridor(self, mx_hand, py_hand, owner_pid):
        s = self.scale
        fill_thr = max(3.0, 6.0 * self.fill_gain)
        p1_left = self.p1_x <= self.p2_x
        _, _, _, opp_edge_px, _, sh_off_px = self._get_adaptive_sep_params()
        if owner_pid == 1:
            sh_x = self.p1_x + (sh_off_px if p1_left else -sh_off_px)
            opp_edge_x = self.p2_x - (opp_edge_px if p1_left else -opp_edge_px)
        else:
            sh_x = self.p2_x + (-sh_off_px if p1_left else sh_off_px)
            opp_edge_x = self.p1_x + (opp_edge_px if p1_left else -opp_edge_px)

        c_sh = int(np.clip(sh_x // 8, 0, self.gw - 1))
        c_hand = int(np.clip(mx_hand // 8, 0, self.gw - 1))
        c_edge = int(np.clip(opp_edge_x // 8, 0, self.gw - 1))

        step_dir = 1 if c_hand > c_sh else -1
        c_hand_inner = c_hand - 3 * step_dir
        if (step_dir > 0 and c_hand_inner < c_sh) or (step_dir < 0 and c_hand_inner > c_sh):
            return 1.0, 0.0, 20.0, 10.0, 1.0, 20.0

        if (step_dir > 0 and c_edge < c_hand_inner) or (step_dir < 0 and c_edge > c_hand_inner):
            c_end = c_edge
        else:
            c_end = c_hand_inner

        if (step_dir > 0 and c_end - c_sh < 3) or (step_dir < 0 and c_sh - c_end < 3):
            return 1.0, 0.0, 20.0, 10.0, 1.0, 20.0

        step = step_dir
        cols = list(range(c_sh, c_end + step, step))
        denom = float(c_hand - c_sh) if abs(c_hand - c_sh) > 0 else 1.0
        n_cols = len(cols)
        n_half = max(2, n_cols // 2)
        r_hand = float(py_hand) / 8.0
        tube_r = max(2, int(round((18.0 * s) / 8.0)))

        cand_sh_ys = [
            min(self.height * 0.42, max(self.height * 0.18, py_hand * 0.25 + self.height * 0.24 * 0.75)),
            min(self.height * 0.46, max(self.height * 0.22, py_hand * 0.55 + self.height * 0.36 * 0.45)),
        ]
        skel_sh_y = self._get_skel_shoulder_y_for_hand(owner_pid, mx_hand, py_hand, sh_x)
        if skel_sh_y is not None:
            cand_sh_ys.append(skel_sh_y)

        best_tuple = None
        best_rank = -1e9
        for sh_y in cand_sh_ys:
            r_sh = float(sh_y) / 8.0
            hits = 0
            sh_hits = 0
            cur_gap = 0
            max_gap = 0
            f_sum = 0.0
            fa_sum = 0.0
            sh_f_sum = 0.0
            for idx, cx in enumerate(cols):
                t = (cx - c_sh) / denom
                ry = int(round(r_sh + t * (r_hand - r_sh)))
                y0 = max(0, ry - tube_r)
                y1 = min(self.gh, ry + tube_r + 1)
                fm = float(self.crisp_fill[y0:y1, cx].max(initial=0.0))
                fam = float(self.crisp_fast[y0:y1, cx].max(initial=0.0))
                if fm >= fill_thr:
                    hits += 1
                    if idx < n_half:
                        sh_hits += 1
                    cur_gap = 0
                else:
                    cur_gap += 1
                    if cur_gap > max_gap:
                        max_gap = cur_gap
                f_sum += fm
                fa_sum += fam
                if idx < n_half:
                    sh_f_sum += fm

            cov = hits / float(n_cols)
            gap_px = float(max_gap * 8)
            mf = f_sum / float(n_cols)
            mfa = fa_sum / float(n_cols)
            sh_cov = sh_hits / float(n_half)
            sh_f = sh_f_sum / float(n_half)
            rank = cov * 100.0 - gap_px * 0.50 + mfa * 1.5
            if rank > best_rank:
                best_rank = rank
                best_tuple = (cov, gap_px, mf, mfa, sh_cov, sh_f)

        return best_tuple

    def get_candidate_arm_features(self, mx_hand, py_hand):
        self._ensure_geodesics_computed()
        gx2 = int(np.clip(mx_hand // 16, 0, self.gw2 - 1))
        gy2 = int(np.clip(py_hand // 16, 0, self.gh2 - 1))
        g1 = float(self.dist_p1[gy2, gx2])
        g2 = float(self.dist_p2[gy2, gx2])

        cc_id = self._lookup_cc_id(mx_hand, py_hand)
        t1_cnt = self.cc_touch_p1.get(cc_id, 0) if cc_id > 0 else 0
        t2_cnt = self.cc_touch_p2.get(cc_id, 0) if cc_id > 0 else 0

        p1_left = self.p1_x <= self.p2_x
        _, _, _, _, _, sh_off_px = self._get_adaptive_sep_params()
        sh1_x = self.p1_x + (sh_off_px if p1_left else -sh_off_px)
        sh2_x = self.p2_x + (-sh_off_px if p1_left else sh_off_px)

        probe1 = self._crisp_arm_probe(
            mx_hand, py_hand, sh1_x, skel_sh_y=self._get_skel_shoulder_y_for_hand(1, mx_hand, py_hand, sh1_x)
        )
        probe2 = self._crisp_arm_probe(
            mx_hand, py_hand, sh2_x, skel_sh_y=self._get_skel_shoulder_y_for_hand(2, mx_hand, py_hand, sh2_x)
        )
        return g1, g2, cc_id, t1_cnt, t2_cnt, probe1, probe2

    def _compute_owner_scores(self, cand):
        s = self.scale
        fg = self.fill_gain
        fag = self.fast_gain
        mx = cand["mx"]
        py = cand["py"]
        vx = cand["vx"]
        g1 = cand["g1"]
        g2 = cand["g2"]
        t1_cnt = cand["t1_cnt"]
        t2_cnt = cand["t2_cnt"]
        cov1, gap1, pf1, pfa1, span1 = cand["probe1"]
        cov2, gap2, pf2, pfa2, span2 = cand["probe2"]

        touch_min = max(3, int(round(4.0 * fg)))
        touch1 = t1_cnt >= touch_min
        touch2 = t2_cnt >= touch_min

        p1_left = self.p1_x <= self.p2_x
        mid_x = 0.5 * (self.p1_x + self.p2_x)
        _, sep_ratio, _, _, near_spine_px, sh_off_px = self._get_adaptive_sep_params()
        sh1_x = self.p1_x + (sh_off_px if p1_left else -sh_off_px)
        sh2_x = self.p2_x + (-sh_off_px if p1_left else sh_off_px)

        sl_blk_1 = max(0.0, float(np.hypot(mx - sh1_x, py - self.shoulder_y)) / 16.0 - 2.0)
        sl_blk_2 = max(0.0, float(np.hypot(mx - sh2_x, py - self.shoulder_y)) / 16.0 - 2.0)
        excess_g1 = max(0.0, g1 - 1.08 * sl_blk_1)
        excess_g2 = max(0.0, g2 - 1.08 * sl_blk_2)

        cand["cov1"] = cov1
        cand["cov2"] = cov2
        cand["gap1"] = gap1
        cand["gap2"] = gap2
        cand["pf1"] = pf1
        cand["pf2"] = pf2
        cand["pfa1"] = pfa1
        cand["pfa2"] = pfa2
        cand["touch1"] = touch1
        cand["touch2"] = touch2
        cand["excess_g1"] = excess_g1
        cand["excess_g2"] = excess_g2

        ic_cov1, ic_gap1, ic_f1, ic_fa1, sh_cov1, sh_f1 = self._inter_player_corridor(mx, py, 1)
        ic_cov2, ic_gap2, ic_f2, ic_fa2, sh_cov2, sh_f2 = self._inter_player_corridor(mx, py, 2)
        cand["ic_cov1"] = ic_cov1
        cand["ic_gap1"] = ic_gap1
        cand["ic_f1"] = ic_f1
        cand["ic_fa1"] = ic_fa1
        cand["ic_cov2"] = ic_cov2
        cand["ic_gap2"] = ic_gap2
        cand["ic_f2"] = ic_f2
        cand["ic_fa2"] = ic_fa2

        gap_c1 = excess_g1 * 18.0 * s + (1.0 - cov1) * 140.0 * s + gap1 * 1.15 + g1 * 1.8 * s
        gap_c2 = excess_g2 * 18.0 * s + (1.0 - cov2) * 140.0 * s + gap2 * 1.15 + g2 * 1.8 * s

        no_sleeve_both = (
            (not touch1)
            and (not touch2)
            and cov1 < 0.55
            and cov2 < 0.55
            and pfa1 < 5.0 * fag
            and pfa2 < 5.0 * fag
        )
        origin_dt = 0.14 if no_sleeve_both else 0.10
        origin_mx = float(np.clip(mx - vx * origin_dt, 0.0, self.width))
        d1_orig = abs(origin_mx - self.p1_x)
        d2_orig = abs(origin_mx - self.p2_x)
        if 1 in self.skel_priors:
            sp1_o = self.skel_priors[1]
            d1_orig = min(
                0.45 * d1_orig + 0.55 * abs(origin_mx - sp1_o["neck_mx"]),
                abs(origin_mx - sp1_o["inner_sh"][0]) + 18.0 * s,
            )
        if 2 in self.skel_priors:
            sp2_o = self.skel_priors[2]
            d2_orig = min(
                0.45 * d2_orig + 0.55 * abs(origin_mx - sp2_o["neck_mx"]),
                abs(origin_mx - sp2_o["inner_sh"][0]) + 18.0 * s,
            )

        if no_sleeve_both:
            cost1 = 0.08 * gap_c1 + 1.35 * d1_orig
            cost2 = 0.08 * gap_c2 + 1.35 * d2_orig
        else:
            cost1 = 0.62 * gap_c1 + 0.38 * d1_orig
            cost2 = 0.62 * gap_c2 + 0.38 * d2_orig

        on_p1_side = (mx <= mid_x + 16.0 * s) if p1_left else (mx >= mid_x - 16.0 * s)
        on_p2_side = (mx >= mid_x - 16.0 * s) if p1_left else (mx <= mid_x + 16.0 * s)
        ext_p1_side = (mx <= self.p2_x - 105.0 * s) if p1_left else (mx >= self.p2_x + 105.0 * s)
        ext_p2_side = (mx >= self.p1_x + 105.0 * s) if p1_left else (mx <= self.p1_x - 105.0 * s)

        iso_p1 = touch1 and (not touch2) and (
            on_p1_side
            or (ext_p1_side and t1_cnt >= 25 and gap2 >= 56.0 * s and cov2 < 0.48 and pfa2 < 12.0 * fag)
        )
        iso_p2 = touch2 and (not touch1) and (
            on_p2_side
            or (ext_p2_side and t2_cnt >= 25 and gap1 >= 56.0 * s and cov1 < 0.48 and pfa1 < 12.0 * fag)
        )
        cand["iso_p1"] = iso_p1
        cand["iso_p2"] = iso_p2

        if iso_p1:
            cost1 -= 220.0 * s
            cost2 += 260.0 * s
        elif iso_p2:
            cost2 -= 220.0 * s
            cost1 += 260.0 * s

        cand["cross_bridge_to_2"] = False
        cand["cross_bridge_to_1"] = False
        cand["strong_iso_override_2"] = False
        cand["strong_iso_override_1"] = False
        cand["iso_rescue_2"] = False
        cand["iso_rescue_1"] = False

        if self.p1_has_body and self.p2_has_body:
            align, opp_tucked = (
                self._eval_skeleton_evidence(mx, py)
                if self.skel_priors
                else ({1: 0.0, 2: 0.0}, {1: 0.0, 2: 0.0})
            )
            out_vx_1 = vx if p1_left else -vx
            out_vx_2 = -vx if p1_left else vx

            sh2_ref_x, sh2_ref_y = self.skel_priors[2]["inner_sh"] if (2 in self.skel_priors) else (sh2_x, self.shoulder_y)
            max_reach_2 = (
                max(232.0 * s, min(305.0 * s, self.skel_priors[2]["torso_h"] * 1.95))
                if (2 in self.skel_priors)
                else (310.0 * s)
            )
            d_sh2_euclid = math.hypot(mx - sh2_ref_x, py - sh2_ref_y)

            in_p2_reach_zone = (
                (
                    (self.p1_x - 32.0 * s <= mx <= mid_x + 4.0 * s)
                    if p1_left
                    else (mid_x - 4.0 * s <= mx <= self.p1_x + 32.0 * s)
                )
                and (d_sh2_euclid <= max_reach_2)
            )
            near_p1_spine = abs(mx - self.p1_x) <= near_spine_px
            on_or_outer_p1 = (mx <= self.p1_x + 16.0 * s) if p1_left else (mx >= self.p1_x - 16.0 * s)
            p1_belly_or_hip_hand = (
                on_or_outer_p1
                and py >= self.height * 0.60
                and g1 <= 3.0
                and g2 >= g1 + 8.0
                and t1_cnt >= 60
                and not (pfa2 >= 36.0 * fag and ic_fa2 >= 18.0 * fag)
            )
            is_p1_own_elbow = (
                cand.get("has_distal_p1", False)
                and g1 <= 4.0
                and g2 >= g1 + 4.0
                and align[2] < 0.35
            )
            is_p1_own_sh_outgoing = (
                (1 in self.skel_priors)
                and (((mx - self.skel_priors[1]["inner_sh"][0]) if p1_left else (self.skel_priors[1]["inner_sh"][0] - mx)) <= 20.0 * s)
                and g1 <= 2.5
                and g2 >= g1 + 4.5
                and align[2] < 0.55
                and out_vx_1 >= 100.0
            )
            past_sh1_toward_p2 = (mx > sh1_x + 48.0 * s * sep_ratio) if p1_left else (mx < sh1_x - 48.0 * s * sep_ratio)
            solid_home_arm_1 = past_sh1_toward_p2 and cov1 >= 0.85 and gap1 <= 16.0 * s and pf1 >= 20.0 * fg
            if p1_belly_or_hip_hand or is_p1_own_elbow or is_p1_own_sh_outgoing:
                not_p1_home_arm = False
            elif solid_home_arm_1:
                not_p1_home_arm = (
                    (ic_fa2 >= 10.0 * fag)
                    and (
                        ((pf2 >= 1.25 * pf1) and (pfa2 >= max(26.0 * fag, 2.6 * pfa1)))
                        or (pfa2 >= max(55.0 * fag, 3.5 * pfa1))
                    )
                )
            elif past_sh1_toward_p2:
                not_p1_home_arm = (pfa2 >= 1.25 * pfa1) or (cov1 < 0.72) or (gap1 >= 32.0 * s)
            else:
                # Guard P1's own outgoing shoulder/upper-arm (span1 <= 24 returns dummy pfa1=5)
                # and skeleton-confirmed P1 outer-spine hands from being stolen via P1's own cross-arm.
                is_p1_out_shoulder = (span1 <= 24.0 * s) and (out_vx_1 >= 220.0)
                is_p1_outer_skel = (
                    align[1] >= 0.42
                    and align[2] < 0.15
                    and ((mx <= self.p1_x + 12.0 * s) if p1_left else (mx >= self.p1_x - 12.0 * s))
                )
                not_p1_home_arm = not (is_p1_out_shoulder or is_p1_outer_skel)

            req_pfa2 = (16.0 if near_p1_spine else 12.0) * fag
            ic_ok_2 = (
                (not near_p1_spine)
                or (ic_fa2 >= 9.0 * fag)
                or (ic_cov2 >= 0.90 and ic_gap2 <= 8.0 * s and ic_fa2 >= 5.0 * fag)
                or (fag < 0.88 and ic_cov2 >= 0.74 and ic_gap2 <= 24.0 * s and sh_cov2 >= 0.65 and ic_fa2 >= 2.0 * fag)
            )
            bridge_geo_2 = (
                (cov2 >= 0.72 and gap2 <= 48.0 * s)
                or (cov2 >= 0.52 and excess_g2 <= 4.0 and touch2)
                or (cov2 >= 0.52 and gap2 <= 56.0 * s and pf2 >= 36.0 * fg and pfa2 >= 24.0 * fag and touch2)
            )
            corridor_arm_override_2 = (
                cov2 >= 0.66
                and gap2 <= 48.0 * s
                and ic_cov2 >= 0.62
                and ic_gap2 <= 40.0 * s
                and pf2 >= 36.0 * fg
                and pfa2 >= 22.0 * fag
                and ic_fa2 >= 10.0 * fag
                and align[1] < 0.35
                and (
                    (span1 > 24.0 and pfa2 >= 2.2 * pfa1 and (pf2 >= 1.80 * pf1 or (opp_tucked[2] >= 0.55 and pfa2 >= 3.0 * pfa1)))
                    or (cov2 >= 0.80 and gap2 <= 32.0 * s and pf2 >= 48.0 * fg and pfa2 >= 42.0 * fag and ic_fa2 >= 18.0 * fag and out_vx_2 >= 160.0)
                    or (fag < 0.88 and near_p1_spine and sh_cov2 >= 0.68 and sh_f2 >= 14.0 * fg and pfa2 >= 22.0 * fag)
                )
            )
            skel_corridor_rescue_2 = (
                (opp_tucked[2] >= 0.60 or align[2] >= 0.45)
                and align[1] < 0.15
                and span1 > 24.0
                and cov2 >= 0.54
                and gap2 <= 56.0 * s
                and ic_cov2 >= 0.50
                and pf2 >= 18.0 * fg
                and pfa2 >= max(12.0 * fag, 2.0 * pfa1)
                and ic_fa2 >= 6.0 * fag
            )
            body_missing_override_2 = (
                self.total_crisp_p2_body < 25
                and cov2 >= 0.74
                and gap2 <= 40.0 * s
                and pf2 >= 34.0 * fg
                and pfa2 >= 22.0 * fag
                and ic_fa2 >= 8.0 * fag
                and ((mx >= self.p1_x - 16.0 * s) if p1_left else (mx <= self.p1_x + 16.0 * s))
            )
            chasm_block_2 = iso_p1 and (g1 <= 2.5) and (g2 >= g1 + 10.0) and (out_vx_2 < 120.0)
            iso_rescue_2 = (
                (not chasm_block_2)
                and (corridor_arm_override_2 or skel_corridor_rescue_2)
                and ((mx >= self.p1_x - 16.0 * s) if p1_left else (mx <= self.p1_x + 16.0 * s))
            )
            any_iso_override_2 = body_missing_override_2 or iso_rescue_2
            cand["strong_iso_override_2"] = body_missing_override_2
            cand["iso_rescue_2"] = iso_rescue_2
            if (
                ((not iso_p1) or any_iso_override_2)
                and in_p2_reach_zone
                and (touch2 or any_iso_override_2 or (not touch1 and pfa2 >= 12.0 * fag))
                and pf2 >= (18.0 if skel_corridor_rescue_2 else 22.0) * fg
                and pfa2 >= (min(req_pfa2, 12.0 * fag) if skel_corridor_rescue_2 else req_pfa2)
                and (ic_ok_2 or skel_corridor_rescue_2)
                and (bridge_geo_2 or corridor_arm_override_2 or skel_corridor_rescue_2)
                and not_p1_home_arm
            ):
                if iso_p1 and iso_rescue_2:
                    cost1 += 220.0 * s
                    cost2 -= 260.0 * s
                    cand["iso_p1"] = False
                    iso_p1 = False
                cost2 -= 280.0 * s
                cand["cross_bridge_to_2"] = True

            sh1_ref_x, sh1_ref_y = self.skel_priors[1]["inner_sh"] if (1 in self.skel_priors) else (sh1_x, self.shoulder_y)
            max_reach_1 = (
                max(232.0 * s, min(305.0 * s, self.skel_priors[1]["torso_h"] * 1.95))
                if (1 in self.skel_priors)
                else (310.0 * s)
            )
            d_sh1_euclid = math.hypot(mx - sh1_ref_x, py - sh1_ref_y)

            in_p1_reach_zone = (
                (
                    (mid_x - 4.0 * s <= mx <= self.p2_x + 32.0 * s)
                    if p1_left
                    else (self.p2_x - 32.0 * s <= mx <= mid_x + 4.0 * s)
                )
                and (d_sh1_euclid <= max_reach_1)
            )
            near_p2_spine = abs(mx - self.p2_x) <= near_spine_px
            on_or_outer_p2 = (mx >= self.p2_x - 16.0 * s) if p1_left else (mx <= self.p2_x + 16.0 * s)
            p2_belly_or_hip_hand = (
                on_or_outer_p2
                and py >= self.height * 0.60
                and g2 <= 3.0
                and g1 >= g2 + 8.0
                and t2_cnt >= 60
                and not (pfa1 >= 36.0 * fag and ic_fa1 >= 18.0 * fag)
            )
            is_p2_own_elbow = (
                cand.get("has_distal_p2", False)
                and g2 <= 4.0
                and g1 >= g2 + 4.0
                and align[1] < 0.35
            )
            is_p2_own_sh_outgoing = (
                (2 in self.skel_priors)
                and (((self.skel_priors[2]["inner_sh"][0] - mx) if p1_left else (mx - self.skel_priors[2]["inner_sh"][0])) <= 20.0 * s)
                and g2 <= 2.5
                and g1 >= g2 + 4.5
                and align[1] < 0.55
                and out_vx_2 >= 100.0
            )
            past_sh2_toward_p1 = (mx < sh2_x - 48.0 * s * sep_ratio) if p1_left else (mx > sh2_x + 48.0 * s * sep_ratio)
            solid_home_arm_2 = past_sh2_toward_p1 and cov2 >= 0.85 and gap2 <= 16.0 * s and pf2 >= 20.0 * fg
            if p2_belly_or_hip_hand or is_p2_own_elbow or is_p2_own_sh_outgoing:
                not_p2_home_arm = False
            elif solid_home_arm_2:
                not_p2_home_arm = (
                    (ic_fa1 >= 10.0 * fag)
                    and (
                        ((pf1 >= 1.25 * pf2) and (pfa1 >= max(28.0 * fag, 2.8 * pfa2)))
                        or (pfa1 >= max(55.0 * fag, 3.5 * pfa2))
                    )
                )
            elif past_sh2_toward_p1:
                not_p2_home_arm = (pfa1 >= 1.35 * pfa2) or (cov2 < 0.72) or (gap2 >= 32.0 * s)
            else:
                is_p2_out_shoulder = (span2 <= 24.0 * s) and (out_vx_2 >= 220.0)
                is_p2_outer_skel = (
                    align[2] >= 0.42
                    and align[1] < 0.15
                    and ((mx >= self.p2_x - 12.0 * s) if p1_left else (mx <= self.p2_x + 12.0 * s))
                )
                not_p2_home_arm = not (is_p2_out_shoulder or is_p2_outer_skel)

            req_pfa1 = (18.0 if near_p2_spine else 12.0) * fag
            ic_ok_1 = (
                (not near_p2_spine)
                or (ic_fa1 >= 9.0 * fag)
                or (ic_cov1 >= 0.90 and ic_gap1 <= 8.0 * s and ic_fa1 >= 5.0 * fag)
                or (fag < 0.88 and ic_cov1 >= 0.74 and ic_gap1 <= 24.0 * s and sh_cov1 >= 0.65 and ic_fa1 >= 2.0 * fag)
            )
            bridge_geo_1 = (
                (cov1 >= 0.72 and gap1 <= 48.0 * s)
                or (cov1 >= 0.55 and excess_g1 <= 4.0 and touch1)
                or (cov1 >= 0.52 and gap1 <= 56.0 * s and pf1 >= 36.0 * fg and pfa1 >= 24.0 * fag and touch1)
            )
            corridor_arm_override_1 = (
                cov1 >= 0.66
                and gap1 <= 48.0 * s
                and ic_cov1 >= 0.62
                and ic_gap1 <= 40.0 * s
                and pf1 >= 36.0 * fg
                and pfa1 >= 22.0 * fag
                and ic_fa1 >= 10.0 * fag
                and align[2] < 0.35
                and (
                    (span2 > 24.0 and pfa1 >= 2.2 * pfa2 and (pf1 >= 1.80 * pf2 or (opp_tucked[1] >= 0.55 and pfa1 >= 3.0 * pfa2)))
                    or (cov1 >= 0.80 and gap1 <= 32.0 * s and pf1 >= 48.0 * fg and pfa1 >= 42.0 * fag and ic_fa1 >= 18.0 * fag and out_vx_1 >= 160.0)
                    or (fag < 0.88 and near_p2_spine and sh_cov1 >= 0.68 and sh_f1 >= 14.0 * fg and pfa1 >= 22.0 * fag)
                )
            )
            skel_corridor_rescue_1 = (
                (opp_tucked[1] >= 0.60 or align[1] >= 0.45)
                and align[2] < 0.15
                and span2 > 24.0
                and cov1 >= 0.54
                and gap1 <= 56.0 * s
                and ic_cov1 >= 0.50
                and pf1 >= 18.0 * fg
                and pfa1 >= max(12.0 * fag, 2.0 * pfa2)
                and ic_fa1 >= 6.0 * fag
            )
            body_missing_override_1 = (
                self.total_crisp_p1_body < 25
                and cov1 >= 0.74
                and gap1 <= 40.0 * s
                and pf1 >= 34.0 * fg
                and pfa1 >= 22.0 * fag
                and ic_fa1 >= 8.0 * fag
                and ((mx <= self.p2_x + 16.0 * s) if p1_left else (mx >= self.p2_x - 16.0 * s))
            )
            chasm_block_1 = iso_p2 and (g2 <= 2.5) and (g1 >= g2 + 10.0) and (out_vx_1 < 120.0)
            iso_rescue_1 = (
                (not chasm_block_1)
                and (corridor_arm_override_1 or skel_corridor_rescue_1)
                and ((mx <= self.p2_x + 16.0 * s) if p1_left else (mx >= self.p2_x - 16.0 * s))
            )
            any_iso_override_1 = body_missing_override_1 or iso_rescue_1
            cand["strong_iso_override_1"] = body_missing_override_1
            cand["iso_rescue_1"] = iso_rescue_1
            if (
                ((not iso_p2) or any_iso_override_1)
                and (not cand["cross_bridge_to_2"])
                and in_p1_reach_zone
                and (touch1 or any_iso_override_1 or (not touch2 and pfa1 >= 12.0 * fag))
                and pf1 >= (18.0 if skel_corridor_rescue_1 else 22.0) * fg
                and pfa1 >= (min(req_pfa1, 12.0 * fag) if skel_corridor_rescue_1 else req_pfa1)
                and (ic_ok_1 or skel_corridor_rescue_1)
                and (bridge_geo_1 or corridor_arm_override_1 or skel_corridor_rescue_1)
                and not_p2_home_arm
            ):
                if iso_p2 and iso_rescue_1:
                    cost2 += 220.0 * s
                    cost1 -= 260.0 * s
                    cand["iso_p2"] = False
                    iso_p2 = False
                cost1 -= 280.0 * s
                cand["cross_bridge_to_1"] = True

            if self.skel_priors:
                in_p1_box = abs(mx - self.p1_x) <= max(58.0 * s * sep_ratio, 40.0 * s)
                in_p2_box = abs(mx - self.p2_x) <= max(58.0 * s * sep_ratio, 40.0 * s)
                if not (
                    cand["cross_bridge_to_1"]
                    or cand["cross_bridge_to_2"]
                    or iso_p1
                    or iso_p2
                    or (in_p1_box and not no_sleeve_both)
                    or (in_p2_box and not no_sleeve_both)
                ):
                    a1_eff = align[1]
                    a2_eff = align[2]
                    if (2 in self.skel_priors) and self.skel_priors[2]["both_tucked"] and g1 <= 2.5 and align[1] >= 0.20:
                        a2_eff *= 0.35
                    if (1 in self.skel_priors) and self.skel_priors[1]["both_tucked"] and g2 <= 2.5 and align[2] >= 0.20:
                        a1_eff *= 0.35
                    ev1 = a1_eff + 0.85 * opp_tucked[1]
                    ev2 = a2_eff + 0.85 * opp_tucked[2]
                    diff = float(np.clip(ev1 - ev2, -1.2, 1.2))
                    sk_w = (95.0 if no_sleeve_both else 46.0) * s
                    cost1 -= diff * sk_w
                    cost2 += diff * sk_w

        if self.p2_has_body and not self.p1_has_body:
            cost1 += 950.0 * s
        elif self.p1_has_body and not self.p2_has_body:
            cost2 += 950.0 * s

        return cost1, cost2

    @staticmethod
    def _are_opposing_slashes(vx1, vy1, vx2, vy2):
        spd1 = float(np.hypot(vx1, vy1))
        spd2 = float(np.hypot(vx2, vy2))
        if spd1 < 180.0 or spd2 < 180.0:
            return False
        return (vx1 * vx2 + vy1 * vy2) < (-0.25 * spd1 * spd2)

    @staticmethod
    def _are_parallel_rigid_arm(vx1, vy1, vx2, vy2):
        spd1 = float(np.hypot(vx1, vy1))
        spd2 = float(np.hypot(vx2, vy2))
        if spd1 < 160.0 or spd2 < 160.0:
            return False
        return (vx1 * vx2 + vy1 * vy2) > (0.80 * spd1 * spd2)

    def _solve_bipartite(self, sub_tracks, filtered, used_cnd_mask, s, dt):
        n_sub = len(sub_tracks)
        n_cnd = len(filtered)
        if n_sub == 0 or n_cnd == 0:
            return []

        INF = 1e6
        cost_mat = np.full((n_sub, n_cnd), INF, dtype=np.float32)
        mid_x = 0.5 * (self.p1_x + self.p2_x)
        p1_left = self.p1_x <= self.p2_x
        both_present = self.p1_has_body and self.p2_has_body

        for si, (ti, trk) in enumerate(sub_tracks):
            pred_x, pred_y = trk.predict(dt)
            if trk.missed == 0:
                gate = 74.0 * s
            elif trk.missed == 1:
                gate = 90.0 * s
            elif trk.missed == 2:
                gate = 98.0 * s
            else:
                gate = 88.0 * s

            trk_cur_cc = self._lookup_cc_id(trk.mx, trk.py)
            if trk.player_id == 1:
                trk_on_opp_half = (trk.mx >= mid_x) if p1_left else (trk.mx <= mid_x)
            else:
                trk_on_opp_half = (trk.mx <= mid_x) if p1_left else (trk.mx >= mid_x)

            for ci, c in enumerate(filtered):
                if used_cnd_mask & (1 << ci):
                    continue
                pos_d = float(np.hypot(c["mx"] - pred_x, c["py"] - pred_y))
                if pos_d > gate:
                    continue

                raw_d = float(np.hypot(c["mx"] - trk.mx, c["py"] - trk.py))
                c_cc = c["cc_id"]
                iso_opp = c["iso_p2"] if trk.player_id == 1 else c["iso_p1"]

                if iso_opp and (trk.missed >= 2 or (trk_cur_cc > 0 and c_cc > 0 and trk_cur_cc != c_cc and raw_d > 46.0 * s)):
                    continue

                if trk_cur_cc > 0 and c_cc > 0 and trk_cur_cc != c_cc and raw_d > 58.0 * s and trk.missed == 0:
                    continue

                if both_present:
                    if trk.player_id == 1:
                        past_opp = (c["mx"] - self.p2_x) if p1_left else (self.p2_x - c["mx"])
                        ic_cov_own, ic_gap_own, ic_fa_own = c["ic_cov1"], c["ic_gap1"], c["ic_fa1"]
                        pfa_own = c["pfa1"]
                        cov_opp, gap_opp, t_opp = c["cov2"], c["gap2"], c["t2_cnt"]
                        opp_cb = c["cross_bridge_to_2"]
                    else:
                        past_opp = (self.p1_x - c["mx"]) if p1_left else (c["mx"] - self.p1_x)
                        ic_cov_own, ic_gap_own, ic_fa_own = c["ic_cov2"], c["ic_gap2"], c["ic_fa2"]
                        pfa_own = c["pfa2"]
                        cov_opp, gap_opp, t_opp = c["cov1"], c["gap1"], c["t1_cnt"]
                        opp_cb = c["cross_bridge_to_1"]

                    fag = self.fast_gain
                    if (
                        trk.crossed_cleanly
                        and trk_on_opp_half
                        and raw_d >= 34.0 * s
                        and ic_cov_own < 0.65
                        and ic_fa_own < 5.0 * fag
                        and pfa_own < 10.0 * fag
                        and cov_opp >= 0.90
                        and gap_opp <= 8.0 * s
                        and t_opp >= 40
                    ):
                        continue

                    if iso_opp and past_opp >= 30.0 * s and (ic_fa_own < 6.0 * fag or ic_gap_own >= 48.0 * s):
                        continue

                    opp_sio = (
                        c.get("strong_iso_override_2", False)
                        if trk.player_id == 1
                        else c.get("strong_iso_override_1", False)
                    )
                    own_x = self.p1_x if trk.player_id == 1 else self.p2_x
                    if (
                        (not trk.crossed_cleanly)
                        and opp_cb
                        and raw_d >= 40.0 * s
                        and (opp_sio or abs(c["mx"] - own_x) > 52.0 * s)
                    ):
                        continue

                vel_d = (
                    float(np.hypot(c["vx"] - trk.vx, c["vy"] - trk.vy)) * 0.045 * s
                    if trk.missed <= 2
                    else 18.0 * s
                )
                own_cost = c["cost1"] if trk.player_id == 1 else c["cost2"]
                opp_cost = c["cost2"] if trk.player_id == 1 else c["cost1"]

                if trk.missed >= 2 and (opp_cost + 60.0 * s < own_cost):
                    keep_own_arm = False
                    if both_present and trk.missed == 2 and raw_d <= 45.0 * s and (not iso_opp) and (not opp_cb):
                        if trk.player_id == 1:
                            keep_own_arm = c["g1"] <= 2.5 and c["cov1"] >= 0.85 and c["gap1"] <= 8.0 * s and c["touch1"]
                        else:
                            keep_own_arm = c["g2"] <= 2.5 and c["cov2"] >= 0.85 and c["gap2"] <= 8.0 * s and c["touch2"]
                    if not keep_own_arm:
                        continue
                if both_present and trk.missed >= 3 and (not trk.crossed_cleanly):
                    c_on_opp_half = (
                        (c["mx"] >= mid_x) if (trk.player_id == 1 and p1_left) else
                        (c["mx"] <= mid_x) if (trk.player_id == 2 and p1_left) else
                        (c["mx"] <= mid_x) if (trk.player_id == 1 and not p1_left) else
                        (c["mx"] >= mid_x)
                    )
                    if c_on_opp_half and opp_cost < own_cost:
                        continue

                arm_pen = 0.0
                if opp_cost + 70.0 * s < own_cost:
                    arm_pen = (16.0 if trk.crossed_cleanly else 46.0) * s
                elif own_cost + 40.0 * s < opp_cost:
                    arm_pen = -14.0 * s

                age_bonus = -min(12.0, trk.age * 1.6) * s
                cost_mat[si, ci] = pos_d + vel_d + arm_pen + age_bonus

        best_pairs = []
        best_score = [0.0]
        match_reward = 190.0 * s

        def solve(si, used_m, cur_pairs, cur_val):
            if si == n_sub:
                if cur_val < best_score[0]:
                    best_score[0] = cur_val
                    best_pairs[:] = cur_pairs[:]
                return
            solve(si + 1, used_m, cur_pairs, cur_val)
            for ci in range(n_cnd):
                if not (used_m & (1 << ci)):
                    c_val = float(cost_mat[si, ci])
                    if c_val < INF * 0.5:
                        cur_pairs.append((sub_tracks[si][0], ci))
                        solve(si + 1, used_m | (1 << ci), cur_pairs, cur_val + (c_val - match_reward))
                        cur_pairs.pop()

        solve(0, used_cnd_mask, [], 0.0)
        return best_pairs

    def match_and_update(self, duel_candidates, dt):
        s = self.scale
        elbow_sep = 130.0 * s
        rigid_arm_sep = 175.0 * s
        clash_sep = 20.0 * s

        duel_candidates.sort(key=lambda c: c["score"], reverse=True)
        p1_left_nms = self.p1_x <= self.p2_x
        _, _, _, _, _, sh_off_nms = self._get_adaptive_sep_params()
        sh_anchors = (
            self.skel_priors[1]["inner_sh"] if (1 in self.skel_priors) else (self.p1_x + (sh_off_nms if p1_left_nms else -sh_off_nms), self.shoulder_y),
            self.skel_priors[2]["inner_sh"] if (2 in self.skel_priors) else (self.p2_x + (-sh_off_nms if p1_left_nms else sh_off_nms), self.shoulder_y),
        )
        filtered = []
        for c in duel_candidates:
            too_close = False
            for f in filtered:
                spatial_d = float(np.hypot(c["mx"] - f["mx"], c["py"] - f["py"]))
                opposing = self._are_opposing_slashes(c["vx"], c["vy"], f["vx"], f["vy"])
                if opposing:
                    min_sep = clash_sep
                elif (
                    c["cc_id"] > 0
                    and c["cc_id"] == f["cc_id"]
                    and self._are_parallel_rigid_arm(c["vx"], c["vy"], f["vx"], f["vy"])
                ):
                    min_sep = rigid_arm_sep
                else:
                    min_sep = elbow_sep
                if spatial_d < min_sep:
                    too_close = True
                    break

                # Suppress an interior elbow/upper-arm peak sitting collinearly along the same
                # extended arm segment between a player's shoulder and an already-kept distal hand f.
                if (not opposing) and c["cc_id"] > 0 and c["cc_id"] == f["cc_id"] and spatial_d < 252.0 * s:
                    spd_c = float(np.hypot(c["vx"], c["vy"]))
                    spd_f = float(np.hypot(f["vx"], f["vy"]))
                    if (c["vx"] * f["vx"] + c["vy"] * f["vy"]) >= (-0.15 * spd_c * spd_f):
                        for sh_kx, sh_ky_raw in sh_anchors:
                            for sh_ky in (sh_ky_raw, min(f["py"], sh_ky_raw + 56.0 * s)):
                                vx_sf = f["mx"] - sh_kx
                                vy_sf = f["py"] - sh_ky
                                len_sf = math.hypot(vx_sf, vy_sf)
                                if len_sf >= 145.0 * s:
                                    dx_sc = c["mx"] - sh_kx
                                    dy_sc = c["py"] - sh_ky
                                    t_proj = (dx_sc * vx_sf + dy_sc * vy_sf) / (len_sf * len_sf)
                                    d_perp = abs(dx_sc * vy_sf - dy_sc * vx_sf) / len_sf
                                    if 0.05 <= t_proj <= 0.82 and d_perp <= 48.0 * s:
                                        too_close = True
                                        break
                            if too_close:
                                break
                        if too_close:
                            break
            if too_close:
                continue
            c["has_distal_p1"] = any(
                ((f["mx"] - c["mx"]) > 85.0 * s if p1_left_nms else (c["mx"] - f["mx"]) > 85.0 * s)
                for f in filtered
                if f["cc_id"] > 0 and f["cc_id"] == c["cc_id"]
            )
            c["has_distal_p2"] = any(
                ((c["mx"] - f["mx"]) > 85.0 * s if p1_left_nms else (f["mx"] - c["mx"]) > 85.0 * s)
                for f in filtered
                if f["cc_id"] > 0 and f["cc_id"] == c["cc_id"]
            )
            c1_own, c2_own = self._compute_owner_scores(c)
            c["cost1"] = c1_own
            c["cost2"] = c2_own
            filtered.append(c)
            if len(filtered) >= 6:
                break

        active_sub = [(ti, t) for ti, t in enumerate(self.tracks) if t.missed <= 2]
        dormant_sub = [(ti, t) for ti, t in enumerate(self.tracks) if t.missed >= 3]

        pairs_stage1 = self._solve_bipartite(active_sub, filtered, 0, s, dt)
        used_mask = 0
        for _, ci in pairs_stage1:
            used_mask |= 1 << ci

        pairs_stage2 = self._solve_bipartite(dormant_sub, filtered, used_mask, s, dt)
        best_pairs = pairs_stage1 + pairs_stage2

        matched_trk = set()
        matched_cnd = set()
        mid_x = 0.5 * (self.p1_x + self.p2_x)
        p1_left = self.p1_x <= self.p2_x

        for ti, ci in best_pairs:
            matched_trk.add(ti)
            matched_cnd.add(ci)
            trk = self.tracks[ti]
            c = filtered[ci]

            was_dormant = trk.missed >= 3
            trk.mx = float(c["mx"])
            trk.py = float(c["py"])
            trk.vx = float(c["vx"]) if was_dormant else (0.30 * trk.vx + 0.70 * c["vx"])
            trk.vy = float(c["vy"]) if was_dormant else (0.30 * trk.vy + 0.70 * c["vy"])
            trk.intensity = c["intensity"]
            trk.score = c["score"]
            trk.age += 1
            trk.missed = 0
            trk.cc_id = c["cc_id"]
            if c.get("outside_torso", True):
                trk.outside_frames = min(30, trk.outside_frames + 1)

            on_p1_home = (trk.mx < mid_x - 10.0 * s) if p1_left else (trk.mx > mid_x + 10.0 * s)
            on_p2_home = (trk.mx > mid_x + 10.0 * s) if p1_left else (trk.mx < mid_x - 10.0 * s)
            out_vx_1 = trk.vx if p1_left else -trk.vx
            out_vx_2 = -trk.vx if p1_left else trk.vx
            fag = self.fast_gain
            _, _, _, _, near_spine_px, _ = self._get_adaptive_sep_params()

            if (trk.player_id == 1 and on_p1_home and c["touch1"]) or (
                trk.player_id == 2 and on_p2_home and c["touch2"]
            ):
                trk.home_frames = min(30, trk.home_frames + 1)
                if trk.home_frames >= 2:
                    trk.crossed_cleanly = False
            elif (
                trk.home_frames >= 2
                or (
                    trk.home_frames >= 1
                    and ((trk.player_id == 1 and out_vx_1 >= 200.0) or (trk.player_id == 2 and out_vx_2 >= 200.0))
                )
            ):
                if trk.player_id == 1 and not on_p1_home:
                    if (c["cov1"] >= 0.58 and (c["pfa1"] >= 8.0 * fag or c["ic_fa1"] >= 6.0 * fag)) or out_vx_1 >= 180.0:
                        trk.crossed_cleanly = True
                elif trk.player_id == 2 and not on_p2_home:
                    if (c["cov2"] >= 0.58 and (c["pfa2"] >= 8.0 * fag or c["ic_fa2"] >= 6.0 * fag)) or out_vx_2 >= 180.0:
                        trk.crossed_cleanly = True

            if self.p2_has_body and not self.p1_has_body:
                trk.llr = 10.0
            elif self.p1_has_body and not self.p2_has_body:
                trk.llr = -10.0
            else:
                past_p2 = (trk.mx - self.p2_x) if p1_left else (self.p2_x - trk.mx)
                past_p1 = (self.p1_x - trk.mx) if p1_left else (trk.mx - self.p1_x)

                if c["cross_bridge_to_2"]:
                    is_retracting_p1 = trk.player_id == 1 and trk.crossed_cleanly and trk.llr <= -8.0 and out_vx_1 <= -150.0
                    d_p1_spine = abs(trk.mx - self.p1_x)
                    if 1 in self.skel_priors:
                        d_p1_spine = min(d_p1_spine, abs(trk.mx - self.skel_priors[1]["neck_mx"]))
                    is_established_p1 = (
                        trk.player_id == 1
                        and (
                            (trk.home_frames >= 4 and d_p1_spine <= near_spine_px)
                            or (
                                (trk.home_frames >= 6 or trk.age >= 6)
                                and trk.llr <= -9.0
                                and (d_p1_spine <= 82.0 * s or (c["cov1"] >= 0.90 and c["gap1"] <= 8.0 * s))
                            )
                        )
                        and not c.get("strong_iso_override_2", False)
                    )
                    if is_retracting_p1:
                        pass
                    elif is_established_p1:
                        if (
                            c["pfa2"] >= 42.0 * fag
                            and c["ic_fa2"] >= 16.0 * fag
                            and c["cov2"] >= 0.85
                            and c["gap2"] <= 16.0 * s
                            and (not c["iso_p1"])
                        ):
                            trk.llr = float(np.clip(max(trk.llr + 6.5, 2.5), -10.0, 10.0))
                            trk.crossed_cleanly = True
                    else:
                        trk.llr = float(np.clip(max(trk.llr + 6.5, 2.5), -10.0, 10.0))
                        if trk.player_id == 2 or c["ic_fa2"] >= 10.0 * fag or (
                            c["ic_cov2"] >= 0.65 and (c.get("strong_iso_override_2", False) or c.get("iso_rescue_2", False))
                        ):
                            trk.crossed_cleanly = True
                elif c["cross_bridge_to_1"]:
                    is_retracting_p2 = trk.player_id == 2 and trk.crossed_cleanly and trk.llr >= 8.0 and out_vx_2 <= -150.0
                    d_p2_spine = abs(trk.mx - self.p2_x)
                    if 2 in self.skel_priors:
                        d_p2_spine = min(d_p2_spine, abs(trk.mx - self.skel_priors[2]["neck_mx"]))
                    is_established_p2 = (
                        trk.player_id == 2
                        and (
                            (trk.home_frames >= 4 and d_p2_spine <= near_spine_px)
                            or (
                                (trk.home_frames >= 6 or trk.age >= 6)
                                and trk.llr >= 9.0
                                and (d_p2_spine <= 82.0 * s or (c["cov2"] >= 0.90 and c["gap2"] <= 8.0 * s))
                            )
                        )
                        and not c.get("strong_iso_override_1", False)
                    )
                    if is_retracting_p2:
                        pass
                    elif is_established_p2:
                        if (
                            c["pfa1"] >= 42.0 * fag
                            and c["ic_fa1"] >= 16.0 * fag
                            and c["cov1"] >= 0.85
                            and c["gap1"] <= 16.0 * s
                            and (not c["iso_p2"])
                        ):
                            trk.llr = float(np.clip(min(trk.llr - 6.5, -2.5), -10.0, 10.0))
                            trk.crossed_cleanly = True
                    else:
                        trk.llr = float(np.clip(min(trk.llr - 6.5, -2.5), -10.0, 10.0))
                        if trk.player_id == 1 or c["ic_fa1"] >= 10.0 * fag or (
                            c["ic_cov1"] >= 0.65 and (c.get("strong_iso_override_1", False) or c.get("iso_rescue_1", False))
                        ):
                            trk.crossed_cleanly = True
                elif c["iso_p1"]:
                    if trk.player_id == 1:
                        trk.llr = float(np.clip(trk.llr - 2.5, -10.0, 10.0))
                    else:
                        if (not trk.crossed_cleanly) or (
                            trk.age <= 4
                            and c["ic_fa2"] < 10.0 * fag
                            and not (out_vx_2 >= 200.0 and c["ic_fa2"] >= 7.0 * fag)
                        ):
                            trk.llr = -3.5
                        elif past_p1 >= 28.0 * s and (
                            c["ic_fa2"] < 6.0 * fag or c["ic_gap2"] >= 48.0 * s or (c["g1"] <= 12.0 and c["cost1"] + 120.0 * s < c["cost2"])
                        ):
                            trk.llr = -4.5
                            trk.crossed_cleanly = False
                        elif c["pfa2"] < 4.5 * fag and c["ic_fa2"] < 4.5 * fag and (c["gap2"] >= 32.0 * s or c["cov2"] < 0.65):
                            trk.llr = float(np.clip(trk.llr - 4.0, -10.0, 10.0))
                            if trk.llr <= 0.0:
                                trk.crossed_cleanly = False
                        elif (
                            (c["gap2"] >= 88.0 * s or c["ic_gap2"] >= 80.0 * s)
                            and c["ic_fa2"] < 5.0 * fag
                            and out_vx_2 >= -20.0
                        ):
                            step_erode = 4.5 if out_vx_2 >= 80.0 else 2.0
                            trk.llr = float(np.clip(trk.llr - step_erode, -10.0, 10.0))
                        elif past_p1 >= 0.0 and out_vx_2 >= 150.0 and c["ic_fa2"] < 3.5 * fag and c["ic_f2"] < 14.0 * self.fill_gain:
                            trk.llr = float(np.clip(trk.llr - 4.5, -10.0, 10.0))
                elif c["iso_p2"]:
                    if trk.player_id == 2:
                        trk.llr = float(np.clip(trk.llr + 2.5, -10.0, 10.0))
                    else:
                        if (not trk.crossed_cleanly) or (
                            trk.age <= 4
                            and c["ic_fa1"] < 10.0 * fag
                            and not (out_vx_1 >= 200.0 and c["ic_fa1"] >= 7.0 * fag)
                        ):
                            trk.llr = 3.5
                        elif past_p2 >= 28.0 * s and (
                            c["ic_fa1"] < 6.0 * fag or c["ic_gap1"] >= 48.0 * s or (c["g2"] <= 12.0 and c["cost2"] + 120.0 * s < c["cost1"])
                        ):
                            trk.llr = 4.5
                            trk.crossed_cleanly = False
                        elif c["pfa1"] < 4.5 * fag and c["ic_fa1"] < 4.5 * fag and (c["gap1"] >= 32.0 * s or c["cov1"] < 0.65):
                            trk.llr = float(np.clip(trk.llr + 4.0, -10.0, 10.0))
                            if trk.llr > 0.0:
                                trk.crossed_cleanly = False
                        elif (
                            (c["gap1"] >= 88.0 * s or c["ic_gap1"] >= 80.0 * s)
                            and c["ic_fa1"] < 5.0 * fag
                            and out_vx_1 >= -20.0
                        ):
                            step_erode = 4.5 if out_vx_1 >= 80.0 else 2.0
                            trk.llr = float(np.clip(trk.llr + step_erode, -10.0, 10.0))
                        elif past_p2 >= 0.0 and out_vx_1 >= 150.0 and c["ic_fa1"] < 3.5 * fag and c["ic_f1"] < 14.0 * self.fill_gain:
                            trk.llr = float(np.clip(trk.llr + 4.5, -10.0, 10.0))
                else:
                    if trk.player_id == 2 and past_p1 >= 28.0 * s and c["g1"] <= 10.0 and c["cost1"] + 90.0 * s < c["cost2"]:
                        trk.llr = float(np.clip(min(trk.llr - 5.5, -2.5), -10.0, 10.0))
                        trk.crossed_cleanly = False
                    elif trk.player_id == 1 and past_p2 >= 28.0 * s and c["g2"] <= 10.0 and c["cost2"] + 90.0 * s < c["cost1"]:
                        trk.llr = float(np.clip(max(trk.llr + 5.5, 2.5), -10.0, 10.0))
                        trk.crossed_cleanly = False
                    elif trk.player_id == 1 and (on_p1_home or c["cost1"] + 75.0 * s < c["cost2"]) and c["pfa2"] < 8.0 * fag and c["cost1"] <= c["cost2"]:
                        trk.llr = float(np.clip(trk.llr - 1.5, -10.0, 10.0))
                    elif trk.player_id == 2 and (on_p2_home or c["cost2"] + 75.0 * s < c["cost1"]) and c["pfa1"] < 8.0 * fag and c["cost2"] <= c["cost1"]:
                        trk.llr = float(np.clip(trk.llr + 1.5, -10.0, 10.0))
                    elif trk.player_id == 2 and c["cost1"] + 75.0 * s < c["cost2"] and c["pfa2"] < 4.5 * fag and c["ic_fa2"] < 4.5 * fag and (not trk.crossed_cleanly):
                        trk.llr = float(np.clip(trk.llr - 4.0, -10.0, 10.0))
                    elif trk.player_id == 1 and c["cost2"] + 75.0 * s < c["cost1"] and c["pfa1"] < 4.5 * fag and c["ic_fa1"] < 4.5 * fag and (not trk.crossed_cleanly):
                        trk.llr = float(np.clip(trk.llr + 4.0, -10.0, 10.0))
                    elif trk.player_id == 2 and on_p1_home and c["cost1"] < c["cost2"] and c["gap2"] >= 64.0 * s and c["ic_fa2"] < 5.0 * fag and (not trk.crossed_cleanly):
                        trk.llr = float(np.clip(trk.llr - 4.5, -10.0, 10.0))
                    elif trk.player_id == 1 and on_p2_home and c["cost2"] < c["cost1"] and c["gap1"] >= 64.0 * s and c["ic_fa1"] < 5.0 * fag and (not trk.crossed_cleanly):
                        trk.llr = float(np.clip(trk.llr + 4.5, -10.0, 10.0))

            old_pid = trk.player_id
            trk.player_id = 1 if trk.llr <= 0.0 else 2
            if trk.player_id != old_pid:
                trk.home_frames = 1 if ((trk.player_id == 1 and on_p1_home) or (trk.player_id == 2 and on_p2_home)) else 0
            trk.lock_strength = max(1.2, abs(trk.llr))

        live_counts = {1: 0, 2: 0}
        for ti in matched_trk:
            live_counts[self.tracks[ti].player_id] += 1

        surviving_tracks = []
        for ti, trk in enumerate(self.tracks):
            if ti in matched_trk:
                surviving_tracks.append(trk)
            else:
                trk.missed += 1
                is_extended_on_opp_side = (
                    (trk.mx >= mid_x - 15.0 * s) if (trk.player_id == 1 and p1_left) else
                    (trk.mx <= mid_x + 15.0 * s) if (trk.player_id == 2 and p1_left) else
                    (trk.mx <= mid_x + 15.0 * s) if (trk.player_id == 1 and not p1_left) else
                    (trk.mx >= mid_x - 15.0 * s)
                )
                max_keep = 8 if (is_extended_on_opp_side and trk.crossed_cleanly and trk.age >= 3) else 4
                if live_counts[trk.player_id] >= 2 and trk.missed >= 2:
                    continue
                if trk.missed <= max_keep:
                    if trk.missed <= 3:
                        trk.mx = float(np.clip(trk.mx + trk.vx * dt * 0.70, 0.0, self.width))
                        trk.py = float(np.clip(trk.py + trk.vy * dt * 0.70, 0.0, self.height))
                        trk.vx *= 0.72
                        trk.vy *= 0.72
                    else:
                        trk.vx = 0.0
                        trk.vy = 0.0
                    surviving_tracks.append(trk)

        self.tracks = surviving_tracks

        for ci, c in enumerate(filtered):
            if ci in matched_cnd:
                continue
            if len(self.tracks) >= 8:
                break

            cost1, cost2 = c["cost1"], c["cost2"]
            pid = 1 if cost1 <= cost2 else 2

            if self.p2_has_body and not self.p1_has_body:
                pid = 2
            elif self.p1_has_body and not self.p2_has_body:
                pid = 1
            else:
                if c["cross_bridge_to_1"]:
                    pid = 1
                elif c["cross_bridge_to_2"]:
                    pid = 2
                elif c["iso_p1"]:
                    pid = 1
                elif c["iso_p2"]:
                    pid = 2

            if live_counts[pid] >= 2:
                other_pid = 2 if pid == 1 else 1
                other_cost = cost2 if other_pid == 2 else cost1
                own_cost = cost1 if pid == 1 else cost2
                blocked_by_iso = (other_pid == 2 and c["iso_p1"]) or (other_pid == 1 and c["iso_p2"])
                both_present = self.p1_has_body and self.p2_has_body
                if (
                    both_present
                    and (not blocked_by_iso)
                    and live_counts[other_pid] < 2
                    and (other_cost < own_cost + 70.0 * s)
                ):
                    pid = other_pid
                else:
                    continue

            margin = abs(cost2 - cost1)
            conf = float(np.clip(1.4 + margin / (55.0 * s), 1.4, 4.5))
            spawned_via_bridge = (pid == 2 and c["cross_bridge_to_2"]) or (pid == 1 and c["cross_bridge_to_1"])
            new_trk = DuelHandTrack(
                self._next_track_id,
                pid,
                c["mx"],
                c["py"],
                c["vx"],
                c["vy"],
                c["intensity"],
                c["score"],
                lock_strength=conf,
                outside_torso=c.get("outside_torso", True),
                cc_id=c["cc_id"],
                crossed_cleanly=spawned_via_bridge,
            )
            on_own_home = (
                (pid == 1 and ((c["mx"] < mid_x - 10.0 * s) if p1_left else (c["mx"] > mid_x + 10.0 * s)))
                or (pid == 2 and ((c["mx"] > mid_x + 10.0 * s) if p1_left else (c["mx"] < mid_x - 10.0 * s)))
            )
            if on_own_home:
                new_trk.home_frames = 1
            self._next_track_id += 1
            self.tracks.append(new_trk)
            live_counts[pid] += 1

        live_tracks = [t for t in self.tracks if t.missed == 0]
        active_now = list(live_tracks)
        for t in self.tracks:
            if 1 <= t.missed <= 2 and t.age >= 3 and np.hypot(t.vx, t.vy) >= 220.0:
                is_crossing_live_hand = any(
                    np.hypot(t.mx - lt.mx, t.py - lt.py) <= 55.0 * s
                    and self._are_opposing_slashes(t.vx, t.vy, lt.vx, lt.vy)
                    for lt in live_tracks
                )
                if is_crossing_live_hand:
                    active_now.append(t)

        active_now.sort(key=lambda t: (t.missed == 0, t.age >= 2, t.score), reverse=True)

        per_player_emitted = {1: 0, 2: 0}
        emitted = []
        for trk in active_now:
            if per_player_emitted[trk.player_id] >= 2:
                continue

            per_player_emitted[trk.player_id] += 1
            u = float(np.clip(trk.mx / self.width, 0.0, 1.0))
            v = float(np.clip(1.0 - (trk.py / self.height), 0.0, 1.0))
            vu = float(trk.vx / self.width)
            vv = float(-trk.vy / self.height)
            eff_int = float(trk.intensity * (0.85 ** trk.missed))
            emitted.append((u, v, vu, vv, eff_int, int(trk.player_id)))
            if len(emitted) >= 4:
                break

        if self.collect_debug:
            self.last_debug_candidates = [
                {
                    "mx": float(c["mx"]),
                    "py": float(c["py"]),
                    "vx": float(c["vx"]),
                    "vy": float(c["vy"]),
                    "score": float(c["score"]),
                    "intensity": float(c["intensity"]),
                    "cost1": float(c["cost1"]),
                    "cost2": float(c["cost2"]),
                    "g1": float(c["g1"]),
                    "g2": float(c["g2"]),
                    "cov1": float(c.get("cov1", 0.0)),
                    "cov2": float(c.get("cov2", 0.0)),
                    "gap1": float(c.get("gap1", 0.0)),
                    "gap2": float(c.get("gap2", 0.0)),
                    "iso_p1": bool(c.get("iso_p1", False)),
                    "iso_p2": bool(c.get("iso_p2", False)),
                    "cross_bridge_to_1": bool(c.get("cross_bridge_to_1", False)),
                    "cross_bridge_to_2": bool(c.get("cross_bridge_to_2", False)),
                    "cc_id": int(c.get("cc_id", 0)),
                    "matched": (ci in matched_cnd),
                }
                for ci, c in enumerate(filtered)
            ]

        emitted.sort(key=lambda item: (item[5], item[0]))
        return emitted


class SoloMultiBodyTracker:
    """Dynamic multi-person body anchor tracker for Solo / Live Camera / Offline modes.

    Detects and tracks 1 to 4 simultaneous people in RAW (unmirrored) camera coordinates
    so MoveEnet runs independent per-person ROIs instead of a fixed single skeleton that
    jumps between people when 2+ players cooperate in Solo mode.
    """

    def __init__(self, width, height, max_people=4):
        self.width = int(width)
        self.height = int(height)
        self.gh = max(1, self.height // 8)
        self.gw = max(1, self.width // 8)
        self.scale = float(self.width) / 640.0
        self.max_people = int(max_people)

        self.torso_ema = np.zeros((self.gh, self.gw), dtype=np.float32)
        self.sleeve_ema = np.zeros((self.gh, self.gw), dtype=np.float32)

        row_idx = np.arange(self.gh, dtype=np.float32)
        norm_y = row_idx / max(1.0, float(self.gh - 1))
        self.body_row_weights = np.clip((norm_y - 0.34) / 0.55, 0.0, 1.0) ** 1.35

        self.bodies = []     # [{"id": int, "x": float, "ttl": int, "age": int, "live_age": int, "silent": int}]
        self._pending = []   # [{"x": float, "streak": int, "miss": int}]

    def update(self, cell_fill_raw, fast5_raw, req_fast, dt, raw_skeletons=None):
        s = self.scale
        w = float(self.width)
        gh, gw = self.gh, self.gw

        # Suppress fast arm swings in upper rows while keeping briskly walking hips/lower torsos
        # visible in torso_ema so walking people smoothly pull their existing body ID along.
        clipped_fill = np.minimum(cell_fill_raw, 24.0)
        hip_r0 = int(gh * 0.55)
        body_obs = np.where(fast5_raw >= req_fast * 1.35, 0.0, clipped_fill).astype(np.float32)
        lower_obs = np.where(
            fast5_raw[hip_r0:gh, :] >= req_fast * 2.20,
            0.35 * clipped_fill[hip_r0:gh, :],
            clipped_fill[hip_r0:gh, :],
        )
        body_obs[hip_r0:gh, :] = lower_obs
        self.torso_ema = 0.90 * self.torso_ema + 0.10 * body_obs
        self.sleeve_ema = np.maximum(cell_fill_raw, 0.72 * self.sleeve_ema)

        # Extract raw MoveEnet skeleton neck centers in RAW X coordinates
        skel_necks = {}
        if raw_skeletons:
            for item in raw_skeletons:
                pid = int(item[0])
                joints, confs = item[1], item[2]
                if joints.shape[0] >= 3 and float(confs[1]) >= 0.22 and float(confs[2]) >= 0.22:
                    skel_necks[pid] = 0.5 * (float(joints[1, 0]) + float(joints[2, 0]))

        col_mass = (self.torso_ema * self.body_row_weights[:, None]).sum(axis=0)
        k_smooth = max(9, int(round(13.0 * s)) | 1)
        col_mass = cv2.boxFilter(col_mass[None, :], ddepth=-1, ksize=(1, k_smooth), normalize=True)[0]
        col_x = (np.arange(gw, dtype=np.float32) + 0.5) * 8.0

        min_sep_px = 190.0 * s
        min_sep_cols = max(18, int(round(min_sep_px / 8.0)))
        # Narrow core band (±30*s px) prevents outstretched arms from borrowing a nearby torso's hips
        core_hw_cols = max(3, int(round(30.0 * s / 8.0)))
        wide_hw_cols = max(5, int(round(44.0 * s / 8.0)))
        upper_r1 = int(gh * 0.44)
        torso_r0 = int(gh * 0.32)

        def _local_centroid(pk_idx):
            r_cols = max(5, int(round(8.0 * s)))
            i0 = max(0, pk_idx - r_cols)
            i1 = min(gw, pk_idx + r_cols + 1)
            w_slice = np.maximum(0.0, col_mass[i0:i1] - 0.5)
            w_tot = float(w_slice.sum())
            if w_tot > 1e-3:
                return float((col_x[i0:i1] * w_slice).sum() / w_tot), w_tot
            return float(col_x[pk_idx]), 0.0

        def _upright_support(cx_px):
            c_idx = int(np.clip(cx_px // 8, 0, gw - 1))
            c0 = max(0, c_idx - core_hw_cols)
            c1 = min(gw, c_idx + core_hw_cols + 1)
            w0 = max(0, c_idx - wide_hw_cols)
            w1 = min(gw, c_idx + wide_hw_cols + 1)
            live_u = int((self.sleeve_ema[0:upper_r1, w0:w1] >= 3.0).sum())
            live_t = int((self.sleeve_ema[torso_r0:gh, c0:c1] >= 3.0).sum())
            live_h = int((self.sleeve_ema[hip_r0:gh, c0:c1] >= 3.0).sum())
            # Raw live event count in this body's core column (detects true emptiness vs stillness)
            raw_core = int((cell_fill_raw[int(gh * 0.14) : int(gh * 0.96), c0:c1] >= 4.0).sum())
            return live_u, live_t, live_h, raw_core

        # Extract up to max_people distinct upright body peaks from col_mass
        peaks = []
        suppressed = col_mass.copy()
        first_val = 0.0
        for _ in range(self.max_people):
            pk_idx = int(np.argmax(suppressed))
            pk_val = float(suppressed[pk_idx])
            if pk_val < 2.0:
                break
            if peaks and pk_val < max(2.6, 0.16 * first_val):
                break
            cx_pk, w_tot = _local_centroid(pk_idx)
            suppressed[max(0, pk_idx - min_sep_cols) : min(gw, pk_idx + min_sep_cols + 1)] = 0.0

            live_u, live_t, live_h, raw_core = _upright_support(cx_pk)
            # Require solid narrow-band torso + hip support so outstretched arms or behind-desk
            # head motion never forge a second standing body.
            is_upright = (live_u >= 10) and (live_t >= 20) and (live_h >= 11)
            if (not peaks and live_t >= 14 and live_h >= 6) or is_upright:
                if not peaks:
                    first_val = pk_val
                peaks.append((cx_pk, pk_val, w_tot, is_upright))

        # Greedy nearest-neighbor matching between existing bodies and detected peaks
        matched_body = set()
        matched_peak = set()
        pairs = []
        for bi, b in enumerate(self.bodies):
            for pi, (px_c, _, _, _) in enumerate(peaks):
                d = abs(px_c - b["x"])
                if d <= 152.0 * s:
                    pairs.append((d, bi, pi))
        pairs.sort(key=lambda t: t[0])

        for _, bi, pi in pairs:
            if bi in matched_body or pi in matched_peak:
                continue
            matched_body.add(bi)
            matched_peak.add(pi)
            b = self.bodies[bi]
            px_c, _, w_tot, is_upright = peaks[pi]
            alpha = 0.28 if w_tot >= 10.0 else 0.14
            b["x"] = float(np.clip((1.0 - alpha) * b["x"] + alpha * px_c, w * 0.04, w * 0.96))
            b["age"] += 1
            _, _, _, raw_core = _upright_support(b["x"])
            if raw_core >= 5:
                b["silent"] = 0
            else:
                b["silent"] += 1
            if is_upright:
                b["ttl"] = 160
                b["live_age"] += 1
            else:
                b["ttl"] = max(b["ttl"] - 1, 75)

        # Hold unmatched stationary bodies with a strict zero-event silence cap so vacated spots
        # can never enter an infinite MoveEnet/EROS feedback loop.
        kept_bodies = []
        for bi, b in enumerate(self.bodies):
            if bi in matched_body:
                kept_bodies.append(b)
                continue

            b["age"] += 1
            live_u, live_t, live_h, raw_core = _upright_support(b["x"])
            if raw_core >= 5:
                b["silent"] = 0
            else:
                b["silent"] += 1

            near_edge = (b["x"] < w * 0.10) or (b["x"] > w * 0.90)
            if live_u >= 10 and live_t >= 20 and live_h >= 11:
                b["ttl"] = 140
                b["live_age"] += 1
            else:
                bid = b["id"]
                sk_x = skel_necks.get(bid)
                sk_distinct = (
                    sk_x is not None
                    and abs(sk_x - b["x"]) <= 125.0 * s
                    and all(
                        abs(sk_x - ob["x"]) >= 115.0 * s
                        for oi, ob in enumerate(self.bodies)
                        if oi != bi
                    )
                )
                # Newly spawned bodies that immediately go silent are transient walking wakes
                if b["live_age"] < 45 and b["silent"] >= 24:
                    b["ttl"] = 0
                elif near_edge and b["silent"] >= 14:
                    b["ttl"] = min(b["ttl"] - 1, 14)
                elif len(self.bodies) >= 2 and sk_x is None and b["silent"] >= 30:
                    b["ttl"] = min(b["ttl"] - 1, 10)
                elif sk_distinct and (not near_edge) and b["silent"] <= 145:
                    b["x"] = float(np.clip(0.90 * b["x"] + 0.10 * sk_x, w * 0.04, w * 0.96))
                    b["ttl"] = max(b["ttl"] - 1, 24)
                else:
                    b["ttl"] -= 2 if b["silent"] > 60 else 1

            if b["ttl"] > 0:
                kept_bodies.append(b)
        self.bodies = kept_bodies

        # Confirm unmatched upright peaks into new persistent body slots (up to max_people)
        unmatched_peaks = [
            peaks[pi]
            for pi in range(len(peaks))
            if pi not in matched_peak and (peaks[pi][3] or len(self.bodies) == 0)
        ]

        new_pending = []
        used_unmatched = set()
        for cand in self._pending:
            best_ui = None
            best_d = 95.0 * s
            for ui, (px_c, _, _, _) in enumerate(unmatched_peaks):
                if ui in used_unmatched:
                    continue
                d = abs(px_c - cand["x"])
                if d < best_d:
                    best_d = d
                    best_ui = ui
            if best_ui is not None:
                used_unmatched.add(best_ui)
                px_c = unmatched_peaks[best_ui][0]
                cand["x"] = 0.72 * cand["x"] + 0.28 * px_c
                cand["streak"] += 1
                cand["miss"] = 0
                new_pending.append(cand)
            else:
                cand["miss"] += 1
                if cand["miss"] <= 3:
                    new_pending.append(cand)

        for ui, (px_c, _, _, _) in enumerate(unmatched_peaks):
            if ui not in used_unmatched:
                new_pending.append({"x": px_c, "streak": 1, "miss": 0})

        hip_col_sum = (self.sleeve_ema[hip_r0:gh, :] >= 3.0).sum(axis=0).astype(np.float32)

        still_pending = []
        for cand in new_pending:
            cx_c = float(cand["x"])
            # Reject extreme frame-border flashes when spawning an additional body
            if self.bodies and (cx_c < 64.0 * s or cx_c > w - 64.0 * s):
                continue

            # Verify clear horizontal separation from all tracked bodies AND active skeletons
            too_close = any(abs(cx_c - b["x"]) < 196.0 * s for b in self.bodies)
            if (not too_close) and self.bodies:
                too_close = any(abs(cx_c - sx) < 176.0 * s for sx in skel_necks.values())
            if too_close:
                continue

            # Valley & hip-gap check for close pairs so a single wide close-up torso or T-pose
            # (solid middle or two jacket edges) never splits into two skeletons.
            if self.bodies:
                c_new = int(np.clip(cx_c // 8, 0, gw - 1))
                pk_new = float(col_mass[max(0, c_new - 3) : min(gw, c_new + 4)].max(initial=0.0))
                hip_new = float(hip_col_sum[max(0, c_new - 3) : min(gw, c_new + 4)].mean())
                has_gap_all = True
                for b in self.bodies:
                    if abs(cx_c - b["x"]) >= 290.0 * s:
                        continue
                    c_old = int(np.clip(b["x"] // 8, 0, gw - 1))
                    lo, hi = min(c_new, c_old), max(c_new, c_old)
                    if hi - lo >= 8:
                        mid_lo = lo + (hi - lo) // 4
                        mid_hi = hi - (hi - lo) // 4
                        valley_cm = float(col_mass[mid_lo : mid_hi + 1].min(initial=0.0))
                        pk_old = float(col_mass[max(0, c_old - 3) : min(gw, c_old + 4)].max(initial=0.0))
                        if valley_cm > 0.42 * min(pk_new, pk_old):
                            has_gap_all = False
                            break
                        hip_old = float(hip_col_sum[max(0, c_old - 3) : min(gw, c_old + 4)].mean())
                        mid_hip = float(hip_col_sum[mid_lo : mid_hi + 1].min(initial=0.0))
                        if min(hip_new, hip_old) >= 3.0 and mid_hip > 0.45 * min(hip_new, hip_old):
                            has_gap_all = False
                            break
                if not has_gap_all:
                    continue

            req_streak = 4 if len(self.bodies) == 0 else 12
            if cand["streak"] >= req_streak and len(self.bodies) < self.max_people:
                used_ids = {b["id"] for b in self.bodies}
                next_id = next((i for i in range(self.max_people) if i not in used_ids), None)
                if next_id is not None:
                    self.bodies.append(
                        {
                            "id": next_id,
                            "x": float(np.clip(cx_c, w * 0.04, w * 0.96)),
                            "ttl": 160,
                            "age": 1,
                            "live_age": 1,
                            "silent": 0,
                        }
                    )
                    continue
            still_pending.append(cand)
        self._pending = still_pending

        # Merge guard: if two tracked bodies drift closer than 148*s px, keep the more established one
        if len(self.bodies) >= 2:
            self.bodies.sort(key=lambda b: (-b["live_age"], b["id"]))
            merged = []
            for b in self.bodies:
                if all(abs(b["x"] - mb["x"]) >= 148.0 * s for mb in merged):
                    merged.append(b)
            self.bodies = merged
            self.bodies.sort(key=lambda b: b["id"])

    def get_anchors(self, fallback_raw_x):
        if self.bodies:
            return [(int(b["id"]), float(b["x"])) for b in self.bodies]
        return [(0, float(fallback_raw_x))]


class MetavisionHandTracker:
    def __init__(
        self,
        width,
        height,
        denoise=True,
        min_speed=155.0,
        min_thickness=260.0,
        max_hands=2,
        sway_filter=True,
        duel_mode=False,
        tracker_type="flow",
        ckpt_path="models/yolo26l-pose.pt",
        movenet_conf=0.30,
        draw_skeleton=True,
        skeleton_assist=True,
        collect_debug=False,
    ):
        self.width = width
        self.height = height
        self.denoise = bool(denoise)
        self.min_speed = float(np.clip(min_speed, 50.0, 800.0))
        self.min_thickness = float(np.clip(min_thickness, 100.0, 600.0))
        self.duel_mode = bool(duel_mode)
        if self.duel_mode:
            self.max_hands = 4
        else:
            self.max_hands = 0 if int(max_hands) <= 0 else int(max_hands)
        self.sway_filter = bool(sway_filter)
        self.tracker_type = tracker_type
        self.draw_skeleton = bool(draw_skeleton)
        self.skeleton_assist = bool(skeleton_assist) and self.duel_mode
        self.collect_debug = bool(collect_debug)
        self.last_debug = None

        self.gh = height // 8
        self.gw = width // 8

        self.movenet_adapter = None
        if self.tracker_type == "movenet" or self.draw_skeleton or self.skeleton_assist:
            try:
                from movenet_adapter import MoveEnetAdapter
                self.movenet_adapter = MoveEnetAdapter(
                    width=width,
                    height=height,
                    ckpt_path=ckpt_path,
                    min_speed=self.min_speed,
                    min_conf=movenet_conf,
                    duel_mode=self.duel_mode,
                    async_mode=(self.tracker_type != "movenet"),
                )
            except Exception as exc:
                print(
                    f"[EventSlash Server] WARNING: MoveEnet skeleton tracker failed to initialize ({exc}). "
                    f"Falling back to optical-flow streaming without skeleton overlay.",
                    flush=True,
                )
                traceback.print_exc()
                self.movenet_adapter = None
                if self.tracker_type == "movenet":
                    self.tracker_type = "flow"

        self.reset()

    def close(self):
        if self.movenet_adapter is not None:
            try:
                self.movenet_adapter.stop()
            except Exception:
                pass

    def reset(self):
        self.activity_filter = mv_cv.ActivityNoiseFilterAlgorithm(self.width, self.height, 8000)
        self.filtered_buf = self.activity_filter.get_empty_output_buffer()

        self.flow_algo = mv_cv.SparseOpticalFlowAlgorithm(
            self.width, self.height, mv_cv.SparseOpticalFlowConfigPreset.FastObjects
        )
        self.flow_buf = self.flow_algo.get_empty_output_buffer()

        self.body_sway_cooldown = 0
        self.solo_sway_cooldown_cols = np.zeros(self.gw, dtype=np.int32)
        self.solo_body_centers_ema = []
        self.solo_coop_hold = 0
        self.solo_coop_people = 1
        self.torso_x_center = self.width * 0.5
        self.torso_half_w = 130.0
        self.cell_ema = np.zeros((self.gh, self.gw), dtype=np.float32)

        self.duel_tracker = (
            DuelArenaTracker(self.width, self.height, collect_debug=self.collect_debug) if self.duel_mode else None
        )
        self.solo_body_tracker = SoloMultiBodyTracker(self.width, self.height) if not self.duel_mode else None
        self.duel_sway_cooldown_cols = np.zeros(self.gw, dtype=np.int32)
        self.duel_body_centers_ema = []
        self.last_debug = None

        if self.movenet_adapter is not None:
            self.movenet_adapter.reset()

    @staticmethod
    def _fill_motion_grid(motion_grid, clusters):
        for u, v, _, _, intensity, _ in clusters:
            gx = int(np.clip(u * GRID_W, 0, GRID_W - 1))
            gy = int(np.clip(v * GRID_H, 0, GRID_H - 1))
            val = int(np.clip(intensity * 255.0, 110.0, 255.0))
            y0 = max(0, gy - 1)
            y1 = min(GRID_H, gy + 2)
            x0 = max(0, gx - 1)
            x1 = min(GRID_W, gx + 2)
            motion_grid[y0:y1, x0:x1] = np.maximum(motion_grid[y0:y1, x0:x1], val)

    def process_slice(self, events, dt=0.016666):
        t_start = time.perf_counter() if self.collect_debug else 0.0
        frame = get_light_wood_bg(self.height, self.width).copy()
        motion_grid = np.zeros((GRID_H, GRID_W), dtype=np.uint8)

        if events.size == 0:
            zeros = np.zeros((self.gh, self.gw), dtype=np.float32)
            rois_e = None
            if self.tracker_type == "movenet" and self.movenet_adapter is not None:
                self.movenet_adapter.detect(events, dt)
                if self.draw_skeleton:
                    self.movenet_adapter.update_and_draw(
                        frame, clusters=[], cell_fill_raw=zeros, occupied_raw_xs=[self.width * 0.5], dt=dt
                    )
                if self.collect_debug:
                    tot_ms = (time.perf_counter() - t_start) * 1000.0
                    self.last_debug = {
                        "raw_events_count": 0,
                        "clean_events_count": 0,
                        "flow_count": 0,
                        "render_events_xy_p": None,
                        "flow": None,
                        "cell_fill": zeros,
                        "cell_thick": zeros,
                        "cell_fast": zeros,
                        "dense5": zeros,
                        "thick5": zeros,
                        "fast5": zeros,
                        "req_dense": 0.0,
                        "req_thick": self.min_thickness,
                        "req_fast": 0.0,
                        "torso_mask": None,
                        "sway_cooldown_cols": None,
                        "protected_halo": None,
                        "rois": None,
                        "duel_candidates": [],
                        "solo_candidates": [],
                        "stage_timings_ms": {"filter": 0.0, "flow": 0.0, "track": 0.0, "skeleton": tot_ms, "total": tot_ms},
                    }
                frame_BottomUp = np.ascontiguousarray(np.flipud(frame))
                return frame_BottomUp, motion_grid, []

            self.cell_ema *= 0.88
            if self.body_sway_cooldown > 0:
                self.body_sway_cooldown -= 1
            self.solo_sway_cooldown_cols = np.maximum(0, self.solo_sway_cooldown_cols - 1)
            if self.solo_coop_hold > 0:
                self.solo_coop_hold -= 1
                if self.solo_coop_hold == 0:
                    self.solo_coop_people = 1
            if self.duel_mode and self.duel_tracker is not None:
                self.duel_sway_cooldown_cols = np.maximum(0, self.duel_sway_cooldown_cols - 1)
                self.duel_tracker.update_players(zeros, zeros, zeros, zeros, 65.0, dt)
                self.duel_tracker.match_and_update([], dt)
            if self.movenet_adapter is not None and (self.draw_skeleton or self.skeleton_assist):
                if self.duel_mode and self.duel_tracker is not None:
                    rois_e = self.movenet_adapter.compute_rois(
                        p1_x_mir=self.duel_tracker.p1_x,
                        p2_x_mir=self.duel_tracker.p2_x,
                        p1_has_body=self.duel_tracker.p1_has_body,
                        p2_has_body=self.duel_tracker.p2_has_body,
                    )
                    occ_e = [r[3] for r in rois_e]
                else:
                    if self.solo_body_tracker is not None and self.draw_skeleton:
                        raw_sk_e = self.movenet_adapter.get_raw_skeletons()
                        self.solo_body_tracker.update(zeros, zeros, 65.0, dt, raw_skeletons=raw_sk_e)
                        solo_ancs_e = self.solo_body_tracker.get_anchors(self.torso_x_center)
                        rois_e = self.movenet_adapter.compute_rois(
                            torso_x_raw=self.torso_x_center,
                            body_anchors_raw=solo_ancs_e,
                        )
                        occ_e = [ax for _, ax in solo_ancs_e]
                    else:
                        rois_e = self.movenet_adapter.compute_rois(torso_x_raw=self.torso_x_center)
                        occ_e = [self.torso_x_center]
                self.movenet_adapter.submit_async(events, rois=rois_e, dt=dt)
                if self.draw_skeleton:
                    self.movenet_adapter.update_and_draw(
                        frame, clusters=[], cell_fill_raw=zeros, occupied_raw_xs=occ_e, dt=dt
                    )
            if self.collect_debug:
                tot_ms = (time.perf_counter() - t_start) * 1000.0
                self.last_debug = {
                    "raw_events_count": 0,
                    "clean_events_count": 0,
                    "flow_count": 0,
                    "render_events_xy_p": None,
                    "flow": None,
                    "cell_fill": zeros,
                    "cell_thick": zeros,
                    "cell_fast": zeros,
                    "dense5": zeros,
                    "thick5": zeros,
                    "fast5": zeros,
                    "req_dense": 0.0,
                    "req_thick": self.min_thickness,
                    "req_fast": 0.0,
                    "torso_mask": None,
                    "sway_cooldown_cols": (
                        self.duel_sway_cooldown_cols.copy() if self.duel_mode else self.solo_sway_cooldown_cols.copy()
                    ),
                    "protected_halo": None,
                    "rois": rois_e,
                    "duel_candidates": [],
                    "solo_candidates": [],
                    "stage_timings_ms": {"filter": 0.0, "flow": 0.0, "track": 0.0, "skeleton": 0.0, "total": tot_ms},
                }
            frame_BottomUp = np.ascontiguousarray(np.flipud(frame))
            return frame_BottomUp, motion_grid, []

        raw_ev_count = int(events.size)
        # Cap extreme live-camera event storms (e.g. ceiling LED flicker / sudden bump > 140k ev/slice)
        # so ActivityNoiseFilter + SparseOpticalFlow stay < 16.6 ms and never back up USB HAL buffers.
        if events.size > 140000:
            step = (int(events.size) + 139999) // 140000
            events = np.ascontiguousarray(events[::step])

        self.activity_filter.process_events(events, self.filtered_buf)
        clean_evs = self.filtered_buf.numpy()
        render_evs = clean_evs if self.denoise else events

        h, w, gh, gw = self.height, self.width, self.gh, self.gw
        act = np.zeros((h, w), dtype=np.uint8)
        if clean_evs.size > 0:
            act[clean_evs["y"], clean_evs["x"]] = 1

        n3 = cv2.boxFilter(act, ddepth=cv2.CV_8U, ksize=(3, 3), normalize=False)

        pose_evs = clean_evs
        render_xy_p = None
        if clean_evs.size > 0 and (self.denoise or self.movenet_adapter is not None):
            cx_f = clean_evs["x"]
            cy_f = clean_evs["y"]
            n5 = cv2.boxFilter(act, ddepth=cv2.CV_8U, ksize=(5, 5), normalize=False)
            keep_spatial = (n3[cy_f, cx_f] >= 2) & (n5[cy_f, cx_f] >= 5)
            pose_evs = clean_evs[keep_spatial]
        else:
            keep_spatial = None

        if render_evs.size > 0:
            if self.denoise and keep_spatial is not None:
                xk = (w - 1) - clean_evs["x"][keep_spatial]
                yk = clean_evs["y"][keep_spatial]
                pk = clean_evs["p"][keep_spatial].astype(bool)
                neg = ~pk
                frame[yk[neg], xk[neg]] = (26, 14, 5)
                frame[yk[pk], xk[pk]] = (255, 252, 240)
                if self.collect_debug:
                    render_xy_p = (xk, yk, pk)
            else:
                rx = (w - 1) - render_evs["x"]
                ry = render_evs["y"]
                rp = render_evs["p"].astype(bool)
                frame[ry[rp], rx[rp]] = (255, 252, 240)
                frame[ry[~rp], rx[~rp]] = (26, 14, 5)
                if self.collect_debug:
                    render_xy_p = (rx, ry, rp)

        t_after_filter = time.perf_counter() if self.collect_debug else 0.0

        if self.tracker_type == "movenet" and self.movenet_adapter is not None:
            cell_fill_mn = act[: gh * 8, : gw * 8].reshape(gh, 8, gw, 8).sum(axis=(1, 3)).astype(np.float32)
            rois_mn = self.movenet_adapter.compute_rois(torso_x_raw=self.width * 0.5)
            occ_mn = [r[3] for r in rois_mn] if rois_mn else []
            clusters = self.movenet_adapter.detect(pose_evs, dt, rois=rois_mn)
            t_after_mn = time.perf_counter() if self.collect_debug else 0.0
            if self.draw_skeleton:
                self.movenet_adapter.update_and_draw(
                    frame,
                    clusters=clusters,
                    cell_fill_raw=cell_fill_mn,
                    occupied_raw_xs=occ_mn,
                    dt=dt,
                )
            if self.collect_debug:
                t_end = time.perf_counter()
                self.last_debug = {
                    "raw_events_count": raw_ev_count,
                    "clean_events_count": int(clean_evs.size),
                    "flow_count": 0,
                    "render_events_xy_p": render_xy_p,
                    "flow": None,
                    "cell_fill": cell_fill_mn,
                    "cell_thick": None,
                    "cell_fast": None,
                    "dense5": None,
                    "thick5": None,
                    "fast5": None,
                    "req_dense": 0.0,
                    "req_thick": self.min_thickness,
                    "req_fast": 0.0,
                    "torso_mask": None,
                    "sway_cooldown_cols": None,
                    "protected_halo": None,
                    "rois": rois_mn,
                    "duel_candidates": [],
                    "solo_candidates": [],
                    "stage_timings_ms": {
                        "filter": (t_after_filter - t_start) * 1000.0,
                        "flow": 0.0,
                        "track": (t_after_mn - t_after_filter) * 1000.0,
                        "skeleton": (t_end - t_after_mn) * 1000.0,
                        "total": (t_end - t_start) * 1000.0,
                    },
                }
            frame_BottomUp = np.ascontiguousarray(np.flipud(frame))
            self._fill_motion_grid(motion_grid, clusters)
            return frame_BottomUp, motion_grid, clusters

        self.flow_algo.process_events(self.filtered_buf, self.flow_buf)
        fl = self.flow_buf.numpy()
        t_after_flow = time.perf_counter() if self.collect_debug else 0.0

        thick_px = act & (n3 >= 5)
        cell_fill = act[: gh * 8, : gw * 8].reshape(gh, 8, gw, 8).sum(axis=(1, 3)).astype(np.float32)
        cell_thick = thick_px[: gh * 8, : gw * 8].reshape(gh, 8, gw, 8).sum(axis=(1, 3)).astype(np.float32)

        sil_mask = cell_fill >= 4.0
        dense_mask = cell_fill >= 15.0
        tot_sil = int(sil_mask.sum())
        tot_dense = int(dense_mask.sum())

        thick_ratio = self.min_thickness / 260.0
        speed_ratio = self.min_speed / 155.0
        req_dense = float(np.clip(12.0 * thick_ratio, 6.0, 22.0))
        req_thick = self.min_thickness
        req_fast = float(np.clip(65.0 * (0.65 * thick_ratio + 0.35 * speed_ratio), 25.0, 140.0))

        event_speed_cutoff = max(55.0, self.min_speed * (135.0 / 155.0))
        cell_fast = np.zeros((gh, gw), dtype=np.float32)
        cell_vx = np.zeros((gh, gw), dtype=np.float32)
        cell_vy = np.zeros((gh, gw), dtype=np.float32)
        if fl.size > 0:
            sp = np.hypot(fl["vx"], fl["vy"])
            ok = (
                (sp >= event_speed_cutoff)
                & (fl["x"] >= 0)
                & (fl["x"] < gw * 8)
                & (fl["y"] >= 0)
                & (fl["y"] < gh * 8)
            )
            fx = fl["x"][ok] // 8
            fy = fl["y"][ok] // 8
            np.add.at(cell_fast, (fy, fx), 1.0)
            np.add.at(cell_vx, (fy, fx), fl["vx"][ok])
            np.add.at(cell_vy, (fy, fx), fl["vy"][ok])

        dense5 = cv2.boxFilter(dense_mask.astype(np.float32), ddepth=-1, ksize=(5, 5), normalize=False)
        thick5 = cv2.boxFilter(cell_thick, ddepth=-1, ksize=(5, 5), normalize=False)
        fast5 = cv2.boxFilter(cell_fast, ddepth=-1, ksize=(5, 5), normalize=False)
        vx5 = cv2.boxFilter(cell_vx, ddepth=-1, ksize=(5, 5), normalize=False)
        vy5 = cv2.boxFilter(cell_vy, ddepth=-1, ksize=(5, 5), normalize=False)

        self.cell_ema = 0.85 * self.cell_ema + 0.15 * cell_fill

        if self.duel_mode and self.duel_tracker is not None:
            s_px = max(0.75, float(w) / 640.0)
            s_area = max(0.75, (float(w) * float(h)) / (640.0 * 480.0))
            duel_torso_mask = np.zeros((gh, gw), dtype=bool)
            body_centers_raw = []
            body_centers_mir = []

            if self.sway_filter:
                self.duel_sway_cooldown_cols = np.maximum(0, self.duel_sway_cooldown_cols - 1)

                r_hip0, r_hip1 = int(gh * 0.76), gh
                r_chst0, r_chst1 = int(gh * 0.33), int(gh * 0.76)
                r_up0, r_up1 = 0, int(gh * 0.50)

                col_hip = sil_mask[r_hip0:r_hip1, :].sum(axis=0) >= 4
                col_chest = sil_mask[r_chst0:r_chst1, :].sum(axis=0) >= 6
                col_upper = sil_mask[r_up0:r_up1, :].sum(axis=0) >= 4

                k5 = np.ones((1, 5), dtype=np.uint8)
                hip_d = cv2.dilate(col_hip.astype(np.uint8)[None, :], k5)[0] > 0
                chest_d = cv2.dilate(col_chest.astype(np.uint8)[None, :], k5)[0] > 0
                upper_d = cv2.dilate(col_upper.astype(np.uint8)[None, :], np.ones((1, 9), dtype=np.uint8))[0] > 0

                k_bridge = np.ones((1, max(7, int(round(9.0 * s_px)))), dtype=np.uint8)
                both_hc = cv2.morphologyEx((hip_d & chest_d).astype(np.uint8)[None, :], cv2.MORPH_CLOSE, k_bridge)[0] > 0
                runs = []
                in_run = False
                r_start = 0
                for col_i in range(gw):
                    if both_hc[col_i] and not in_run:
                        in_run = True
                        r_start = col_i
                    elif not both_hc[col_i] and in_run:
                        in_run = False
                        runs.append((r_start, col_i - 1))
                if in_run:
                    runs.append((r_start, gw - 1))

                split_runs = []
                max_single_cols = max(34, int(round(40.0 * s_px)))
                for c0, c1 in runs:
                    if (c1 - c0 + 1) >= max_single_cols and (c1 - c0) >= 18:
                        col_load = sil_mask[r_chst0:gh, c0 + 7 : c1 - 6].sum(axis=0)
                        if col_load.size > 0:
                            valley = c0 + 7 + int(np.argmin(col_load))
                            split_runs.append((c0, valley - 1))
                            split_runs.append((valley + 1, c1))
                        else:
                            split_runs.append((c0, c1))
                    else:
                        split_runs.append((c0, c1))

                for tx0, tx1 in split_runs:
                    tw_cols = tx1 - tx0 + 1
                    z0 = max(0, tx0 - int(round(10.0 * s_px)))
                    z1 = min(gw, tx1 + int(round(10.0 * s_px)) + 1)
                    up_cols_cnt = int((both_hc[tx0 : tx1 + 1] & upper_d[tx0 : tx1 + 1]).sum())
                    up_sil_b = int(sil_mask[r_up0:r_up1, z0:z1].sum())
                    bot_sil_b = int(sil_mask[r_hip0:r_hip1, z0:z1].sum())
                    tot_sil_b = int(sil_mask[:, z0:z1].sum())
                    tot_dense_b = int(dense_mask[:, z0:z1].sum())

                    if (
                        tw_cols >= max(12, int(round(15.0 * s_px)))
                        and up_cols_cnt >= max(6, int(round(8.0 * s_px)))
                        and up_sil_b >= int(round(75.0 * s_area))
                        and bot_sil_b >= int(round(85.0 * s_area))
                    ):
                        cx_px = 0.5 * (tx0 + tx1 + 1) * 8.0
                        body_centers_raw.append(cx_px)
                        body_centers_mir.append(w - cx_px)

                        pad_c = max(3, int(round(3.0 * s_px)))
                        b_mask = np.zeros((gh, gw), dtype=bool)
                        b_mask[int(gh * 0.26) : gh, max(0, tx0 - pad_c) : min(gw, tx1 + pad_c + 1)] = True
                        head_hw = 90.0 * s_px
                        hx0 = max(0, int((cx_px - head_hw) // 8))
                        hx1 = min(gw, int((cx_px + head_hw) // 8) + 1)
                        b_mask[0 : int(gh * 0.37), hx0:hx1] = True
                        duel_torso_mask |= b_mask

                        torso_sil_b = int(sil_mask[b_mask].sum())
                        outside_sil_b = tot_sil_b - torso_sil_b
                        is_heavy_sway_b = (
                            bot_sil_b >= int(round(105.0 * s_area))
                            and (
                                (tot_sil_b >= int(round(650.0 * s_area)))
                                or (tot_dense_b >= int(round(335.0 * s_area)))
                            )
                            and outside_sil_b < max(145.0 * s_area, torso_sil_b * 0.55)
                        )
                        sw_c0 = max(0, tx0 - pad_c)
                        sw_c1 = min(gw, tx1 + pad_c + 1)
                        if is_heavy_sway_b:
                            self.duel_sway_cooldown_cols[sw_c0:sw_c1] = 16
                        elif int(self.duel_sway_cooldown_cols[sw_c0:sw_c1].max(initial=0)) > 0:
                            if (
                                tw_cols >= max(9, int(round(11.0 * s_px)))
                                and tot_sil_b >= int(round(220.0 * s_area))
                                and bot_sil_b >= int(round(60.0 * s_area))
                                and outside_sil_b < max(120.0 * s_area, torso_sil_b * 0.45)
                            ):
                                self.duel_sway_cooldown_cols[sw_c0:sw_c1] = np.maximum(
                                    self.duel_sway_cooldown_cols[sw_c0:sw_c1], 9
                                )
                            elif (
                                tot_sil_b >= int(round(350.0 * s_area))
                                and bot_sil_b >= int(round(85.0 * s_area))
                                and outside_sil_b < max(130.0 * s_area, torso_sil_b * 0.45)
                            ):
                                self.duel_sway_cooldown_cols[sw_c0:sw_c1] = np.maximum(
                                    self.duel_sway_cooldown_cols[sw_c0:sw_c1], 7
                                )
                    elif int(self.duel_sway_cooldown_cols[z0:z1].max(initial=0)) > 0 and tw_cols >= max(
                        9, int(round(11.0 * s_px))
                    ):
                        if tot_sil_b >= int(round(220.0 * s_area)) and bot_sil_b >= int(round(60.0 * s_area)):
                            self.duel_sway_cooldown_cols[tx0 : tx1 + 1] = np.maximum(
                                self.duel_sway_cooldown_cols[tx0 : tx1 + 1], 7
                            )

                if body_centers_raw:
                    updated_ema = []
                    used_prev = set()
                    for bc in body_centers_raw:
                        best_pi = -1
                        best_d = 110.0 * s_px
                        for pi, prev_bc in enumerate(self.duel_body_centers_ema):
                            if pi not in used_prev and abs(bc - prev_bc) < best_d:
                                best_d = abs(bc - prev_bc)
                                best_pi = pi
                        if best_pi >= 0:
                            used_prev.add(best_pi)
                            updated_ema.append(0.6 * self.duel_body_centers_ema[best_pi] + 0.4 * bc)
                        else:
                            updated_ema.append(bc)
                    for pi, prev_bc in enumerate(self.duel_body_centers_ema):
                        if pi not in used_prev and len(updated_ema) < 2:
                            if all(abs(prev_bc - u_bc) >= 135.0 * s_px for u_bc in updated_ema):
                                updated_ema.append(prev_bc)
                    self.duel_body_centers_ema = updated_ema[:2]
                elif not self.duel_body_centers_ema:
                    self.duel_body_centers_ema = [w * 0.5]
            else:
                self.duel_sway_cooldown_cols.fill(0)

            cell_fill_mir = np.fliplr(cell_fill)
            cell_thick_mir = np.fliplr(cell_thick)
            cell_fast_mir = np.fliplr(cell_fast)
            fast5_mir = np.fliplr(fast5)
            raw_duel_skels = (
                self.movenet_adapter.get_raw_skeletons()
                if (self.movenet_adapter is not None and self.skeleton_assist)
                else None
            )
            self.duel_tracker.update_players(
                cell_fill_mir,
                cell_thick_mir,
                cell_fast_mir,
                fast5_mir,
                req_fast,
                dt,
                body_centers_mir,
                raw_skeletons=raw_duel_skels,
            )

            duel_rois = None
            if self.movenet_adapter is not None and (self.draw_skeleton or self.skeleton_assist):
                duel_rois = self.movenet_adapter.compute_rois(
                    p1_x_mir=self.duel_tracker.p1_x,
                    p2_x_mir=self.duel_tracker.p2_x,
                    p1_has_body=self.duel_tracker.p1_has_body,
                    p2_has_body=self.duel_tracker.p2_has_body,
                )
                self.movenet_adapter.submit_async(pose_evs, rois=duel_rois, dt=dt)
                if self.skeleton_assist:
                    self.duel_tracker.set_skeleton_priors(raw_duel_skels)
                else:
                    self.duel_tracker.set_skeleton_priors(())
            else:
                self.duel_tracker.set_skeleton_priors(())

            yy_grid, xx_grid = np.ogrid[:gh, :gw]
            protected_halo = np.zeros((gh, gw), dtype=bool)
            head_halo = np.zeros((gh, gw), dtype=bool)
            halo_r = max(5, int(round((46.0 * s_px) / 8.0)))
            head_halo_r = max(4, int(round((32.0 * s_px) / 8.0)))
            for trk in self.duel_tracker.tracks:
                if trk.missed <= 2 and trk.age >= 2 and trk.lock_strength >= 1.6 and (trk.outside_frames >= 1 or trk.age >= 3):
                    pred_mx, pred_py = trk.predict(dt)
                    pred_raw_x = w - pred_mx
                    hx_c = int(pred_raw_x // 8)
                    hy_c = int(pred_py // 8)
                    d2_halo = (yy_grid - hy_c) ** 2 + (xx_grid - hx_c) ** 2
                    protected_halo |= d2_halo <= halo_r ** 2
                    if trk.missed <= 1 and trk.age >= 3 and trk.outside_frames >= 3:
                        head_halo |= d2_halo <= head_halo_r ** 2

            valid_cell = cell_fill >= 6.0
            if self.sway_filter:
                if duel_torso_mask.any():
                    weak_torso = duel_torso_mask & (~protected_halo) & ((thick5 < 560.0) | (fast5 < 190.0) | (dense5 < 17.0))
                    valid_cell[weak_torso] = False

                sway_cols = self.duel_sway_cooldown_cols > 0
                if sway_cols.any():
                    sway_suppress = duel_torso_mask & sway_cols[None, :] & (~protected_halo)
                    valid_cell[sway_suppress] = False

            limb_mask = cv2.morphologyEx(valid_cell.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
            n_comp, labels, stats, _ = cv2.connectedComponentsWithStats(limb_mask, connectivity=8)

            duel_candidates = []
            split_w_px = int(round(300.0 * s_px))
            elbow_cells = max(15, int(round((128.0 * s_px) / 8.0)))

            for c in range(1, n_comp):
                area = int(stats[c, cv2.CC_STAT_AREA])
                if area < 10:
                    continue
                x0, _, cw, _, _ = stats[c]
                cmask = labels == c

                sub_masks = []
                if cw * 8 >= split_w_px:
                    mid_x = x0 + cw // 2
                    left_m = cmask.copy()
                    left_m[:, max(x0, mid_x - 4) :] = False
                    right_m = cmask.copy()
                    right_m[:, : min(x0 + cw, mid_x + 4)] = False
                    sub_masks.extend([left_m, right_m])
                else:
                    sub_masks.append(cmask)

                for sm in sub_masks:
                    if int(sm.sum()) < 8:
                        continue

                    score_map = np.where(sm, thick5 * np.sqrt(fast5 + 1.0), 0.0)
                    max_peaks = 2 if (cw * 8 >= int(round(180.0 * s_px))) else 1
                    first_peak_flow = None

                    for pk_idx in range(max_peaks):
                        if pk_idx > 0 and first_peak_flow is None:
                            break

                        by, bx = np.unravel_index(np.argmax(score_map), score_map.shape)
                        if score_map[by, bx] <= 0.0:
                            break

                        sup_r = max(8, int(round(8.0 * s_px))) if pk_idx == 0 else elbow_cells
                        score_map[(yy_grid - by) ** 2 + (xx_grid - bx) ** 2 <= sup_r ** 2] = 0.0

                        d_val = float(dense5[by, bx])
                        th_val = float(thick5[by, bx])
                        f_val = float(fast5[by, bx])

                        if d_val < req_dense or th_val < req_thick or f_val < req_fast:
                            continue

                        mvx = float(vx5[by, bx]) / max(f_val, 1.0)
                        mvy = float(vy5[by, bx]) / max(f_val, 1.0)
                        mspd = float(np.hypot(mvx, mvy))
                        if mspd < self.min_speed:
                            continue

                        px = (bx + 0.5) * 8.0
                        py = (by + 0.5) * 8.0

                        if first_peak_flow is not None:
                            px0, py0, mvx0, mvy0 = first_peak_flow
                            if np.hypot(px - px0, py - py0) < 130.0 * s_px:
                                if not DuelArenaTracker._are_opposing_slashes(-mvx, mvy, -mvx0, mvy0):
                                    continue

                        in_torso_zone = bool(duel_torso_mask[by, bx])
                        in_halo = bool(protected_halo[by, bx])
                        if self.sway_filter:
                            if in_torso_zone:
                                if in_halo:
                                    if th_val < max(req_thick, 310.0) or f_val < max(req_fast, 90.0):
                                        continue
                                else:
                                    if th_val < 650.0 or f_val < 240.0 or d_val < 19.0:
                                        continue

                            if py >= h * 0.885 and (th_val < 600.0 or f_val < 220.0):
                                continue

                            if py <= h * 0.36 and not bool(head_halo[by, bx]):
                                by0, by1 = min(gh - 1, by + 4), min(gh, by + 22)
                                bx0, bx1 = max(0, bx - 6), min(gw, bx + 7)
                                below_sil = int(sil_mask[by0:by1, bx0:bx1].sum())
                                below_ema = float((self.cell_ema[by0:by1, bx0:bx1] >= 2.8).sum())
                                near_head = any(abs(px - bc) <= 100.0 * s_px for bc in self.duel_body_centers_ema)
                                if (below_sil >= 18 or (near_head and (below_sil >= 14 or below_ema >= 15.0))) and (
                                    th_val < 900.0 or f_val < 500.0
                                ):
                                    continue

                        if first_peak_flow is None:
                            first_peak_flow = (px, py, mvx, mvy)

                        mx_hand = w - px
                        g1, g2, cc_id, t1_cnt, t2_cnt, probe1, probe2 = self.duel_tracker.get_candidate_arm_features(
                            mx_hand, py
                        )

                        intensity = float(min(1.0, (th_val / 600.0) * (mspd / 200.0)))
                        score = th_val * np.sqrt(f_val) * (mspd / 200.0)
                        duel_candidates.append(
                            {
                                "score": score,
                                "mx": mx_hand,
                                "py": py,
                                "vx": -mvx,
                                "vy": mvy,
                                "g1": g1,
                                "g2": g2,
                                "cc_id": cc_id,
                                "t1_cnt": t1_cnt,
                                "t2_cnt": t2_cnt,
                                "probe1": probe1,
                                "probe2": probe2,
                                "intensity": intensity,
                                "outside_torso": (not in_torso_zone),
                            }
                        )

            clusters = self.duel_tracker.match_and_update(duel_candidates, dt)
            t_after_track = time.perf_counter() if self.collect_debug else 0.0
            if self.movenet_adapter is not None and self.draw_skeleton:
                occ_xs = [r[3] for r in duel_rois] if duel_rois else []
                self.movenet_adapter.update_and_draw(
                    frame,
                    clusters=clusters,
                    cell_fill_raw=cell_fill,
                    occupied_raw_xs=occ_xs,
                    dt=dt,
                )
            if self.collect_debug:
                t_end = time.perf_counter()
                self.last_debug = {
                    "raw_events_count": raw_ev_count,
                    "clean_events_count": int(clean_evs.size),
                    "flow_count": int(fl.size),
                    "render_events_xy_p": render_xy_p,
                    "flow": fl.copy() if fl.size > 0 else None,
                    "cell_fill": cell_fill,
                    "cell_thick": cell_thick,
                    "cell_fast": cell_fast,
                    "dense5": dense5,
                    "thick5": thick5,
                    "fast5": fast5,
                    "req_dense": req_dense,
                    "req_thick": req_thick,
                    "req_fast": req_fast,
                    "torso_mask": duel_torso_mask,
                    "sway_cooldown_cols": self.duel_sway_cooldown_cols.copy(),
                    "protected_halo": protected_halo,
                    "rois": duel_rois,
                    "duel_candidates": self.duel_tracker.last_debug_candidates,
                    "solo_candidates": [],
                    "stage_timings_ms": {
                        "filter": (t_after_filter - t_start) * 1000.0,
                        "flow": (t_after_flow - t_after_filter) * 1000.0,
                        "track": (t_after_track - t_after_flow) * 1000.0,
                        "skeleton": (t_end - t_after_track) * 1000.0,
                        "total": (t_end - t_start) * 1000.0,
                    },
                }
            frame_BottomUp = np.ascontiguousarray(np.flipud(frame))
            self._fill_motion_grid(motion_grid, clusters)
            return frame_BottomUp, motion_grid, clusters

        s_px = max(0.75, float(w) / 640.0)
        s_area = max(0.75, (float(w) * float(h)) / (640.0 * 480.0))
        torso_col_mask = np.zeros((gh, gw), dtype=bool)
        has_upright_torso = False
        solo_centers_now = []

        if self.sway_filter:
            self.solo_sway_cooldown_cols = np.maximum(0, self.solo_sway_cooldown_cols - 1)
            if self.solo_coop_hold > 0:
                self.solo_coop_hold -= 1
                if self.solo_coop_hold == 0:
                    self.solo_coop_people = 1

            r_hip0, r_hip1 = int(gh * 0.76), gh
            r_chst0, r_chst1 = int(gh * 0.33), int(gh * 0.76)
            r_up0, r_up1 = 0, int(gh * 0.50)

            col_hip = sil_mask[r_hip0:r_hip1, :].sum(axis=0) >= 4
            col_chest = sil_mask[r_chst0:r_chst1, :].sum(axis=0) >= 6
            col_upper = sil_mask[r_up0:r_up1, :].sum(axis=0) >= 4

            k5 = np.ones((1, 5), dtype=np.uint8)
            hip_d = cv2.dilate(col_hip.astype(np.uint8)[None, :], k5)[0] > 0
            chest_d = cv2.dilate(col_chest.astype(np.uint8)[None, :], k5)[0] > 0
            upper_d = cv2.dilate(col_upper.astype(np.uint8)[None, :], np.ones((1, 9), dtype=np.uint8))[0] > 0

            # Segment individual contiguous torso runs so 2-4 co-op players in Solo mode
            # never bridge across the empty arena or combine to trigger a false full-screen sway freeze!
            k_bridge = np.ones((1, max(7, int(round(9.0 * s_px)))), dtype=np.uint8)
            both_hc = cv2.morphologyEx((hip_d & chest_d).astype(np.uint8)[None, :], cv2.MORPH_CLOSE, k_bridge)[0] > 0
            runs = []
            in_run = False
            r_start = 0
            for col_i in range(gw):
                if both_hc[col_i] and not in_run:
                    in_run = True
                    r_start = col_i
                elif not both_hc[col_i] and in_run:
                    in_run = False
                    runs.append((r_start, col_i - 1))
            if in_run:
                runs.append((r_start, gw - 1))

            split_runs = []
            max_single_cols = max(34, int(round(40.0 * s_px)))
            for c0, c1 in runs:
                if (c1 - c0 + 1) >= max_single_cols and (c1 - c0) >= 18:
                    col_load = sil_mask[r_chst0:gh, c0 + 7 : c1 - 6].sum(axis=0)
                    if col_load.size > 0:
                        valley = c0 + 7 + int(np.argmin(col_load))
                        split_runs.append((c0, valley - 1))
                        split_runs.append((valley + 1, c1))
                    else:
                        split_runs.append((c0, c1))
                else:
                    split_runs.append((c0, c1))

            min_tw_cols = max(12, int(round(15.0 * s_px)))
            min_up_cols = max(6, int(round(8.0 * s_px)))
            pad_c = max(3, int(round(3.0 * s_px)))
            sway_margin_c = max(8, int(round(10.0 * s_px)))

            for tx0, tx1 in split_runs:
                tw_cols = tx1 - tx0 + 1
                z0 = max(0, tx0 - sway_margin_c)
                z1 = min(gw, tx1 + sway_margin_c + 1)
                up_cols_cnt = int((both_hc[tx0 : tx1 + 1] & upper_d[tx0 : tx1 + 1]).sum())
                up_sil_b = int(sil_mask[r_up0:r_up1, z0:z1].sum())
                bot_sil_b = int(sil_mask[r_hip0:r_hip1, z0:z1].sum())
                tot_sil_b = int(sil_mask[:, z0:z1].sum())
                tot_dense_b = int(dense_mask[:, z0:z1].sum())

                if (
                    tw_cols >= min_tw_cols
                    and up_cols_cnt >= min_up_cols
                    and up_sil_b >= int(round(75.0 * s_area))
                    and bot_sil_b >= int(round(85.0 * s_area))
                ):
                    has_upright_torso = True
                    cx_px = 0.5 * (tx0 + tx1 + 1) * 8.0
                    solo_centers_now.append(cx_px)

                    b_mask = np.zeros((gh, gw), dtype=bool)
                    b_mask[int(gh * 0.26) : gh, max(0, tx0 - pad_c) : min(gw, tx1 + pad_c + 1)] = True
                    head_hw = 90.0 * s_px
                    hx0 = max(0, int((cx_px - head_hw) // 8))
                    hx1 = min(gw, int((cx_px + head_hw) // 8) + 1)
                    b_mask[0 : int(gh * 0.37), hx0:hx1] = True
                    torso_col_mask |= b_mask

                    torso_sil_b = int(sil_mask[b_mask].sum())
                    outside_sil_b = tot_sil_b - torso_sil_b
                    is_heavy_sway_b = (
                        bot_sil_b >= int(round(105.0 * s_area))
                        and (
                            (tot_sil_b >= int(round(650.0 * s_area)))
                            or (tot_dense_b >= int(round(335.0 * s_area)))
                        )
                        and outside_sil_b < max(145.0 * s_area, torso_sil_b * 0.55)
                    )
                    if is_heavy_sway_b:
                        self.solo_sway_cooldown_cols[z0:z1] = 18
                    elif int(self.solo_sway_cooldown_cols[z0:z1].max(initial=0)) > 0:
                        if (
                            tw_cols >= max(9, int(round(11.0 * s_px)))
                            and tot_sil_b >= int(round(240.0 * s_area))
                            and bot_sil_b >= int(round(65.0 * s_area))
                            and outside_sil_b < max(130.0 * s_area, torso_sil_b * 0.45)
                        ):
                            self.solo_sway_cooldown_cols[z0:z1] = np.maximum(
                                self.solo_sway_cooldown_cols[z0:z1], 10
                            )
                        elif (
                            tot_sil_b >= int(round(380.0 * s_area))
                            and bot_sil_b >= int(round(95.0 * s_area))
                            and outside_sil_b < max(140.0 * s_area, torso_sil_b * 0.45)
                        ):
                            self.solo_sway_cooldown_cols[z0:z1] = np.maximum(
                                self.solo_sway_cooldown_cols[z0:z1], 8
                            )
                elif int(self.solo_sway_cooldown_cols[z0:z1].max(initial=0)) > 0 and tw_cols >= max(
                    9, int(round(11.0 * s_px))
                ):
                    if tot_sil_b >= int(round(240.0 * s_area)) and bot_sil_b >= int(round(65.0 * s_area)):
                        self.solo_sway_cooldown_cols[z0:z1] = np.maximum(
                            self.solo_sway_cooldown_cols[z0:z1], 8
                        )

            if solo_centers_now:
                # Update primary torso_x_center from nearest/strongest upright body
                nearest_cx = min(solo_centers_now, key=lambda c: abs(c - self.torso_x_center))
                self.torso_x_center = 0.6 * self.torso_x_center + 0.4 * nearest_cx

                updated_ema = []
                used_prev = set()
                for bc in solo_centers_now:
                    best_pi = -1
                    best_d = 125.0 * s_px
                    for pi, prev_bc in enumerate(self.solo_body_centers_ema):
                        if pi not in used_prev and abs(bc - prev_bc) < best_d:
                            best_d = abs(bc - prev_bc)
                            best_pi = pi
                    if best_pi >= 0:
                        used_prev.add(best_pi)
                        updated_ema.append(0.6 * self.solo_body_centers_ema[best_pi] + 0.4 * bc)
                    else:
                        updated_ema.append(bc)
                for pi, prev_bc in enumerate(self.solo_body_centers_ema):
                    if pi not in used_prev and len(updated_ema) < 4:
                        if all(abs(prev_bc - u_bc) >= 165.0 * s_px for u_bc in updated_ema):
                            updated_ema.append(prev_bc)
                self.solo_body_centers_ema = updated_ema[:4]

                if len(solo_centers_now) >= 2:
                    self.solo_coop_people = max(self.solo_coop_people, min(4, len(solo_centers_now)))
                    self.solo_coop_hold = 240
            elif not self.solo_body_centers_ema:
                self.solo_body_centers_ema = [self.torso_x_center]
        else:
            self.body_sway_cooldown = 0
            self.solo_sway_cooldown_cols.fill(0)

        solo_occ_xs = [self.torso_x_center]
        rois = None
        if self.movenet_adapter is not None and self.draw_skeleton:
            solo_ancs = None
            if self.solo_body_tracker is not None:
                raw_sk_solo = self.movenet_adapter.get_raw_skeletons()
                self.solo_body_tracker.update(cell_fill, fast5, req_fast, dt, raw_skeletons=raw_sk_solo)
                solo_ancs = self.solo_body_tracker.get_anchors(self.torso_x_center)
                solo_occ_xs = [ax for _, ax in solo_ancs]
            rois = self.movenet_adapter.compute_rois(
                torso_x_raw=self.torso_x_center,
                body_anchors_raw=solo_ancs,
            )
            self.movenet_adapter.submit_async(pose_evs, rois=rois, dt=dt)
            n_det_skels = len(self.movenet_adapter.refined_skeletons)
            if n_det_skels >= 2:
                self.solo_coop_people = max(self.solo_coop_people, min(8, n_det_skels))
                self.solo_coop_hold = max(self.solo_coop_hold, 90)

        valid_cell = cell_fill >= 6.0
        if has_upright_torso:
            weak_torso = torso_col_mask & ((thick5 < 560.0) | (fast5 < 190.0) | (dense5 < 17.0))
            valid_cell[weak_torso] = False
        if self.sway_filter:
            sway_cols_solo = self.solo_sway_cooldown_cols > 0
            if sway_cols_solo.any():
                valid_cell[:, sway_cols_solo] = False

        limb_mask = valid_cell.astype(np.uint8)
        limb_mask = cv2.morphologyEx(limb_mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))

        n_comp, labels, stats, _ = cv2.connectedComponentsWithStats(limb_mask, connectivity=8)

        n_coop = self.solo_coop_people if self.solo_coop_hold > 0 else 1
        eff_max_hands = 0 if self.max_hands <= 0 else (self.max_hands * n_coop)
        split_w_solo = int(round(300.0 * s_px))
        peak_step_solo = max(64, int(round(130.0 * s_px)))
        sup_r_solo = max(12, int(round(16.0 * s_px)))
        min_hand_sep_solo = 130.0 * s_px
        head_guard_centers = self.solo_body_centers_ema if self.solo_body_centers_ema else [self.torso_x_center]
        yy_s, xx_s = np.ogrid[:gh, :gw]

        candidates = []
        for c in range(1, n_comp):
            area = int(stats[c, cv2.CC_STAT_AREA])
            if area < 10:
                continue
            x0, y0, cw, ch, _ = stats[c]
            cmask = labels == c

            sub_masks = []
            if cw * 8 >= split_w_solo:
                mid_x = x0 + cw // 2
                left_m = cmask.copy()
                left_m[:, max(x0, mid_x - 4) :] = False
                right_m = cmask.copy()
                right_m[:, : min(x0 + cw, mid_x + 4)] = False
                sub_masks.extend([left_m, right_m])
            else:
                sub_masks.append(cmask)

            for sm in sub_masks:
                if int(sm.sum()) < 8:
                    continue

                score_map = np.where(sm, thick5 * np.sqrt(fast5 + 1.0), 0.0)
                if eff_max_hands == 1:
                    max_peaks = 1
                elif eff_max_hands == 2 and cw * 8 < int(round(185.0 * s_px)):
                    max_peaks = 1
                else:
                    max_peaks = max(1, (cw * 8) // peak_step_solo)

                for _ in range(max_peaks):
                    by, bx = np.unravel_index(np.argmax(score_map), score_map.shape)
                    if score_map[by, bx] <= 0.0:
                        break

                    if max_peaks > 1:
                        score_map[(yy_s - by) ** 2 + (xx_s - bx) ** 2 <= sup_r_solo ** 2] = 0.0

                    d_val = float(dense5[by, bx])
                    th_val = float(thick5[by, bx])
                    f_val = float(fast5[by, bx])

                    if d_val < req_dense or th_val < req_thick or f_val < req_fast:
                        continue

                    mvx = float(vx5[by, bx]) / max(f_val, 1.0)
                    mvy = float(vy5[by, bx]) / max(f_val, 1.0)
                    mspd = float(np.hypot(mvx, mvy))
                    if mspd < self.min_speed:
                        continue

                    px = (bx + 0.5) * 8.0
                    py = (by + 0.5) * 8.0

                    if self.sway_filter:
                        if has_upright_torso and torso_col_mask[by, bx]:
                            if th_val < 650.0 or f_val < 240.0 or d_val < 19.0:
                                continue

                        if py >= h * 0.885 and (th_val < 600.0 or f_val < 220.0):
                            continue

                        if py <= h * 0.325 and any(abs(px - bc) <= 95.0 * s_px for bc in head_guard_centers):
                            below_sil = int(
                                sil_mask[
                                    min(gh - 1, by + 4) : min(gh, by + 22),
                                    max(0, bx - 6) : min(gw, bx + 7),
                                ].sum()
                            )
                            if below_sil >= int(round(18.0 * s_area)) and (th_val < 900.0 or f_val < 500.0):
                                continue

                    u = float(np.clip(1.0 - (px / w), 0.0, 1.0))
                    v = float(np.clip(1.0 - (py / h), 0.0, 1.0))
                    vu = float(-mvx / w)
                    vv = float(-mvy / h)
                    intensity = float(min(1.0, (th_val / 600.0) * (mspd / 200.0)))
                    score = th_val * np.sqrt(f_val) * (mspd / 200.0)
                    candidates.append((score, px, py, u, v, vu, vv, intensity))

        candidates.sort(key=lambda item: item[0], reverse=True)
        selected = []
        for cand in candidates:
            _, px, py, u, v, vu, vv, intensity = cand
            if any(np.hypot(px - sx, py - sy) < min_hand_sep_solo for sx, sy, *_ in selected):
                continue
            selected.append((px, py, u, v, vu, vv, intensity))
            if eff_max_hands > 0 and len(selected) >= eff_max_hands:
                break

        selected.sort(key=lambda item: item[2])
        clusters = [(u, v, vu, vv, intensity, 0) for _, _, u, v, vu, vv, intensity in selected]
        t_after_track = time.perf_counter() if self.collect_debug else 0.0
        if self.movenet_adapter is not None and self.draw_skeleton:
            self.movenet_adapter.update_and_draw(
                frame,
                clusters=clusters,
                cell_fill_raw=cell_fill,
                occupied_raw_xs=solo_occ_xs,
                dt=dt,
            )
        if self.collect_debug:
            t_end = time.perf_counter()
            self.last_debug = {
                "raw_events_count": raw_ev_count,
                "clean_events_count": int(clean_evs.size),
                "flow_count": int(fl.size),
                "render_events_xy_p": render_xy_p,
                "flow": fl.copy() if fl.size > 0 else None,
                "cell_fill": cell_fill,
                "cell_thick": cell_thick,
                "cell_fast": cell_fast,
                "dense5": dense5,
                "thick5": thick5,
                "fast5": fast5,
                "req_dense": req_dense,
                "req_thick": req_thick,
                "req_fast": req_fast,
                "torso_mask": torso_col_mask,
                "sway_cooldown_cols": self.solo_sway_cooldown_cols.copy(),
                "protected_halo": None,
                "rois": rois,
                "duel_candidates": [],
                "solo_candidates": [
                    {
                        "mx": float(w - px_c),
                        "py": float(py_c),
                        "score": float(sc_c),
                        "intensity": float(int_c),
                    }
                    for sc_c, px_c, py_c, _, _, _, _, int_c in candidates
                ],
                "stage_timings_ms": {
                    "filter": (t_after_filter - t_start) * 1000.0,
                    "flow": (t_after_flow - t_after_filter) * 1000.0,
                    "track": (t_after_track - t_after_flow) * 1000.0,
                    "skeleton": (t_end - t_after_track) * 1000.0,
                    "total": (t_end - t_start) * 1000.0,
                },
            }
        frame_BottomUp = np.ascontiguousarray(np.flipud(frame))
        self._fill_motion_grid(motion_grid, clusters)
        return frame_BottomUp, motion_grid, clusters


def send_all(sock, data):
    view = memoryview(data)
    total = 0
    while total < len(data):
        sent = sock.send(view[total:])
        if sent == 0:
            raise ConnectionError("Socket connection broken")
        total += sent


def open_events_iterator_with_fallback(mode, raw_file, delta_t):
    if mode in ("live", "duel"):
        try:
            it = EventsIterator(input_path="", delta_t=delta_t)
            h, w = it.get_size()
            return it, w, h, True
        except Exception as live_exc:
            if mode == "live":
                raise
            print(
                f"[EventSlash Server] No live camera detected for 1v1 duel ({live_exc}); "
                f"falling back to RAW file '{raw_file}'.",
                flush=True,
            )

    it = EventsIterator(input_path=raw_file, delta_t=delta_t)
    h, w = it.get_size()
    return it, w, h, False


def stream_to_client(
    conn,
    mode,
    raw_file,
    delta_t,
    denoise,
    min_speed,
    min_thickness,
    max_hands,
    sway_filter,
    duel_mode,
    tracker_type,
    ckpt_path,
    movenet_conf,
    draw_skeleton,
    skeleton_assist=True,
):
    dt_sec = delta_t / 1_000_000.0
    tracker = None
    live_reopen_streak = 0
    conn.settimeout(5.0)

    try:
        while True:
            try:
                iterator, width, height, is_live_source = open_events_iterator_with_fallback(mode, raw_file, delta_t)
            except Exception as exc:
                print(f"[EventSlash Server] Error opening EventsIterator (mode={mode}, file='{raw_file}'): {exc}", flush=True)
                time.sleep(0.5)
                break

            if tracker is None or tracker.width != width or tracker.height != height:
                if tracker is not None:
                    tracker.close()
                tracker = MetavisionHandTracker(
                    width,
                    height,
                    denoise=denoise,
                    min_speed=min_speed,
                    min_thickness=min_thickness,
                    max_hands=4 if duel_mode else max_hands,
                    sway_filter=sway_filter,
                    duel_mode=duel_mode,
                    tracker_type=tracker_type,
                    ckpt_path=ckpt_path,
                    movenet_conf=movenet_conf,
                    draw_skeleton=draw_skeleton,
                    skeleton_assist=skeleton_assist,
                )
                if tracker.movenet_adapter is not None and tracker.movenet_adapter.async_mode:
                    tracker.movenet_adapter.wait_until_ready(timeout=20.0)
            else:
                tracker.reset()

            print(
                f"[EventSlash Server] Streaming mode={mode} (live_hw={is_live_source}, {width}x{height}) | "
                f"tracker={tracker.tracker_type}, skeleton={tracker.draw_skeleton and tracker.movenet_adapter is not None}, "
                f"skel_assist={tracker.skeleton_assist and tracker.movenet_adapter is not None}, "
                f"duel_1v1={duel_mode}, max_hands={tracker.max_hands}, "
                f"min_speed={min_speed:.0f}px/s, min_thickness={min_thickness:.0f}",
                flush=True,
            )

            frame_interval = dt_sec
            next_frame_time = time.perf_counter()
            frames_this_iter = 0
            live_stream_err = None

            try:
                for events in iterator:
                    frames_this_iter += 1
                    if frames_this_iter >= 60:
                        live_reopen_streak = 0
                    frame_rgb, motion_grid, clusters = tracker.process_slice(events, dt=dt_sec)

                    frame_view = memoryview(frame_rgb).cast("B")
                    grid_bytes = motion_grid.tobytes()

                    cluster_count = len(clusters)
                    header = struct.pack(
                        "<4sHHHHHi",
                        MAGIC,
                        width,
                        height,
                        GRID_W,
                        GRID_H,
                        cluster_count,
                        len(frame_view),
                    )

                    cluster_buf = bytearray()
                    for u, v, vu, vv, intensity, player_id in clusters:
                        cluster_buf += struct.pack("<5fi", u, v, vu, vv, intensity, int(player_id))

                    send_all(conn, header + bytes(cluster_buf) + grid_bytes)
                    send_all(conn, frame_view)

                    if not is_live_source:
                        next_frame_time += frame_interval
                        sleep_dur = next_frame_time - time.perf_counter()
                        if sleep_dur > 0:
                            time.sleep(sleep_dur)
                        else:
                            next_frame_time = time.perf_counter()
            except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError, ConnectionError, socket.timeout):
                raise
            except Exception as stream_exc:
                if not is_live_source:
                    raise
                live_stream_err = stream_exc

            if is_live_source:
                live_reopen_streak += 1
                print(
                    f"[EventSlash Server] Live camera stream ended unexpectedly "
                    f"(frames={frames_this_iter}, err={live_stream_err}); "
                    f"reopening attempt {live_reopen_streak}/5...",
                    flush=True,
                )
                if live_reopen_streak > 5:
                    break
                time.sleep(0.4)
                continue
            print("[EventSlash Server] RAW file finished, looping from start...", flush=True)
    finally:
        if tracker is not None:
            tracker.close()


def main():
    parser = argparse.ArgumentParser(description="EventSlash Metavision TCP Stream Server")
    parser.add_argument("--mode", choices=["live", "raw", "duel"], default="raw")
    parser.add_argument("--file", default="raw_recordings/recording_2026-10-14_11-42-46.raw")
    parser.add_argument("--port", type=int, default=5055)
    parser.add_argument("--delta-t", type=int, default=16666)
    parser.add_argument("--denoise", type=int, default=1)
    parser.add_argument("--min-speed", type=float, default=155.0)
    parser.add_argument("--min-thickness", type=float, default=260.0)
    parser.add_argument("--max-hands", type=int, default=2)
    parser.add_argument("--sway-filter", type=int, default=1)
    parser.add_argument("--duel-mode", type=int, default=0)
    parser.add_argument("--tracker", choices=["flow", "movenet"], default="flow")
    parser.add_argument("--ckpt", default="models/yolo26l-pose.pt")
    parser.add_argument("--movenet-conf", type=float, default=0.30)
    parser.add_argument("--draw-skeleton", type=int, default=1)
    parser.add_argument("--skeleton-assist", type=int, default=1)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(script_dir)

    is_duel = bool(args.duel_mode) or (args.mode == "duel")

    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind(("127.0.0.1", args.port))
    server.listen(2)
    print(
        f"[EventSlash Server] Listening on 127.0.0.1:{args.port} "
        f"(mode={args.mode}, tracker={args.tracker}, skeleton={bool(args.draw_skeleton)}, "
        f"skel_assist={bool(args.skeleton_assist) and is_duel}, "
        f"duel_1v1={is_duel}, denoise={bool(args.denoise)})",
        flush=True,
    )

    try:
        while True:
            conn, addr = server.accept()
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            print(f"[EventSlash Server] Client connected from {addr}", flush=True)
            try:
                stream_to_client(
                    conn,
                    args.mode,
                    args.file,
                    args.delta_t,
                    bool(args.denoise),
                    args.min_speed,
                    args.min_thickness,
                    args.max_hands,
                    bool(args.sway_filter),
                    is_duel,
                    args.tracker,
                    args.ckpt,
                    args.movenet_conf,
                    bool(args.draw_skeleton),
                    bool(args.skeleton_assist),
                )
            except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError, ConnectionError, socket.timeout):
                print("[EventSlash Server] Client disconnected.", flush=True)
            except Exception:
                traceback.print_exc()
            finally:
                try:
                    conn.close()
                except Exception:
                    pass
            if args.once:
                break
    finally:
        server.close()


if __name__ == "__main__":
    main()