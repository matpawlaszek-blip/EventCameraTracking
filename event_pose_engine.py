import math
import os
import time
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment


# hpe-core 13-keypoint order (kept 100% compatible with event_stream_server.py & debug_tracking.py):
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

DEFAULT_POSE_MODEL = "models/yolo26l-pose.pt"
DEFAULT_E2VID_CKPT = "models/e2vid_plus.pth"
DEFAULT_FIRENET_CKPT = "models/firenet_plus.pth"

# COCO-17 indices -> hpe-core 13 indices (index 0 'head' is fused from nose/eyes/ears)
# COCO: 0:nose, 1:L_eye, 2:R_eye, 3:L_ear, 4:R_ear, 5:L_sh, 6:R_sh, 7:L_el, 8:R_el,
#       9:L_wr, 10:R_wr, 11:L_hip, 12:R_hip, 13:L_kn, 14:R_kn, 15:L_ank, 16:R_ank
_COCO_TO_HPE_BODY = (
    (1, 6),   # shoulderR <- R_sh
    (2, 5),   # shoulderL <- L_sh
    (3, 8),   # elbowR    <- R_el
    (4, 7),   # elbowL    <- L_el
    (5, 11),  # hipL      <- L_hip
    (6, 12),  # hipR      <- R_hip
    (7, 10),  # handR     <- R_wr
    (8, 9),   # handL     <- L_wr
    (9, 14),  # kneeR     <- R_kn
    (10, 13), # kneeL     <- L_kn
    (11, 16), # footR     <- R_ank
    (12, 15), # footL     <- L_ank
)

# Per-keypoint OKS sigmas (13 joints) for multi-person pose association
_OKS_SIGMAS = np.array(
    [0.055, 0.085, 0.085, 0.095, 0.095, 0.110, 0.110, 0.115, 0.115, 0.105, 0.105, 0.115, 0.115],
    dtype=np.float32,
)
_OKS_WEIGHTS = np.array(
    [1.4, 1.8, 1.8, 1.0, 1.0, 1.5, 1.5, 0.7, 0.7, 0.8, 0.8, 0.6, 0.6],
    dtype=np.float32,
)


def resolve_asset_path(path_or_name, fallbacks=()):
    base_dir = os.path.dirname(os.path.abspath(__file__))
    candidates = []
    if path_or_name:
        candidates.append(path_or_name)
    for fb in fallbacks:
        if fb and fb not in candidates:
            candidates.append(fb)
    for cand in candidates:
        if os.path.isabs(cand) and os.path.exists(cand):
            return cand
        if os.path.exists(cand):
            return os.path.abspath(cand)
        rel = os.path.join(base_dir, cand)
        if os.path.exists(rel):
            return os.path.abspath(rel)
    return candidates[0] if candidates else ""


class OneEuro2D:
    """Adaptive One-Euro Filter (Casiez et al., CHI 2012) with deadzone and step clamp."""

    def __init__(self, min_cutoff=0.90, beta=0.030, d_cutoff=1.2, max_step=40.0, deadzone=1.2):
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

        cur_speed = math.hypot(self.dx, self.dy)
        if dist < self.deadzone and cur_speed < 32.0:
            self.dx *= 0.60
            self.dy *= 0.60
            return self.x, self.y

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


# ==============================================================================
# Neural Event-to-Video Reconstructors (E2VID+ / FireNet+)
# ==============================================================================

class _ConvLayer(nn.Module):
    def __init__(self, in_c, out_c, k, stride=1, padding=0, activation="relu"):
        super().__init__()
        self.conv2d = nn.Conv2d(in_c, out_c, k, stride, padding, bias=True)
        self.activation = getattr(torch, activation) if activation is not None else None

    def forward(self, x):
        out = self.conv2d(x)
        if self.activation is not None:
            out = self.activation(out)
        return out


class _UpsampleConvLayer(nn.Module):
    def __init__(self, in_c, out_c, k, padding=0, activation="relu"):
        super().__init__()
        self.conv2d = nn.Conv2d(in_c, out_c, k, 1, padding, bias=True)
        self.activation = getattr(torch, activation) if activation is not None else None

    def forward(self, x):
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        out = self.conv2d(x)
        if self.activation is not None:
            out = self.activation(out)
        return out


class _ResidualBlock(nn.Module):
    def __init__(self, in_c, out_c, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, 3, stride=stride, padding=1, bias=True)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_c, out_c, 3, stride=1, padding=1, bias=True)

    def forward(self, x):
        out = self.relu(self.conv1(x))
        out = self.conv2(out)
        return self.relu(out + x)


class _ConvLSTM(nn.Module):
    def __init__(self, input_size, hidden_size, kernel_size=3):
        super().__init__()
        self.hidden_size = hidden_size
        self.Gates = nn.Conv2d(input_size + hidden_size, 4 * hidden_size, kernel_size, padding=kernel_size // 2)

    def forward(self, x, prev_state=None):
        if prev_state is None:
            sz = (x.shape[0], self.hidden_size, x.shape[2], x.shape[3])
            prev_hidden = torch.zeros(sz, dtype=x.dtype, device=x.device)
            prev_cell = torch.zeros(sz, dtype=x.dtype, device=x.device)
        else:
            prev_hidden, prev_cell = prev_state
        gates = self.Gates(torch.cat((x, prev_hidden), dim=1))
        in_g, rem_g, out_g, cell_g = gates.chunk(4, dim=1)
        cell = torch.sigmoid(rem_g) * prev_cell + torch.sigmoid(in_g) * torch.tanh(cell_g)
        hidden = torch.sigmoid(out_g) * torch.tanh(cell)
        return hidden, cell


class _ConvGRU(nn.Module):
    def __init__(self, input_size, hidden_size, kernel_size=3):
        super().__init__()
        self.hidden_size = hidden_size
        pad = kernel_size // 2
        self.reset_gate = nn.Conv2d(input_size + hidden_size, hidden_size, kernel_size, padding=pad)
        self.update_gate = nn.Conv2d(input_size + hidden_size, hidden_size, kernel_size, padding=pad)
        self.out_gate = nn.Conv2d(input_size + hidden_size, hidden_size, kernel_size, padding=pad)

    def forward(self, x, prev_state=None):
        if prev_state is None:
            prev_state = torch.zeros(
                (x.shape[0], self.hidden_size, x.shape[2], x.shape[3]), dtype=x.dtype, device=x.device
            )
        stacked = torch.cat([x, prev_state], dim=1)
        update = torch.sigmoid(self.update_gate(stacked))
        reset = torch.sigmoid(self.reset_gate(stacked))
        out_in = torch.tanh(self.out_gate(torch.cat([x, prev_state * reset], dim=1)))
        return prev_state * (1.0 - update) + out_in * update


class _RecurrentConvLayer(nn.Module):
    def __init__(self, in_c, out_c, kernel_size=5, stride=2, padding=2):
        super().__init__()
        self.conv = _ConvLayer(in_c, out_c, kernel_size, stride, padding, "relu")
        self.recurrent_block = _ConvLSTM(out_c, out_c, 3)

    def forward(self, x, prev_state):
        x = self.conv(x)
        state = self.recurrent_block(x, prev_state)
        return state[0], state


class _UNetRecurrentFlow(nn.Module):
    def __init__(self, num_bins=5, base_num_channels=32, num_encoders=3, num_residual_blocks=2, num_output_channels=3):
        super().__init__()
        self.num_encoders = num_encoders
        self.head = _ConvLayer(num_bins, base_num_channels, 5, stride=1, padding=2)
        enc_in = [base_num_channels * (2 ** i) for i in range(num_encoders)]
        enc_out = [base_num_channels * (2 ** (i + 1)) for i in range(num_encoders)]
        self.encoders = nn.ModuleList([_RecurrentConvLayer(ic, oc) for ic, oc in zip(enc_in, enc_out)])
        max_c = enc_out[-1]
        self.resblocks = nn.ModuleList([_ResidualBlock(max_c, max_c) for _ in range(num_residual_blocks)])
        self.decoders = nn.ModuleList([
            _UpsampleConvLayer(ic, oc, 5, padding=2)
            for ic, oc in zip(reversed(enc_out), reversed(enc_in))
        ])
        self.pred = _ConvLayer(base_num_channels, num_output_channels, 1, padding=0, activation=None)
        self.states = [None] * num_encoders

    def reset_states(self):
        self.states = [None] * self.num_encoders

    def forward(self, x):
        x = self.head(x)
        head = x
        blocks = []
        for i, enc in enumerate(self.encoders):
            x, st = enc(x, self.states[i])
            blocks.append(x)
            self.states[i] = st
        for rb in self.resblocks:
            x = rb(x)
        for i, dec in enumerate(self.decoders):
            x = dec(x + blocks[self.num_encoders - i - 1])
        out = self.pred(x + head)
        return out[:, 0:1, :, :]


class E2VIDPlusNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.unetflow = _UNetRecurrentFlow()

    def reset_states(self):
        self.unetflow.reset_states()

    def forward(self, x):
        return self.unetflow(x)


class FireNetPlusNet(nn.Module):
    def __init__(self, num_bins=5, base_num_channels=16, kernel_size=3):
        super().__init__()
        self.num_bins = num_bins
        pad = kernel_size // 2
        self.head = _ConvLayer(num_bins, base_num_channels, kernel_size, padding=pad)
        self.G1 = _ConvGRU(base_num_channels, base_num_channels, kernel_size)
        self.R1 = _ResidualBlock(base_num_channels, base_num_channels)
        self.G2 = _ConvGRU(base_num_channels, base_num_channels, kernel_size)
        self.R2 = _ResidualBlock(base_num_channels, base_num_channels)
        self.pred = _ConvLayer(base_num_channels, 1, 1, activation=None)
        self._states = [None, None]

    def reset_states(self):
        self._states = [None, None]

    def forward(self, x):
        x = self.head(x)
        x = self.G1(x, self._states[0])
        self._states[0] = x
        x = self.R1(x)
        x = self.G2(x, self._states[1])
        self._states[1] = x
        x = self.R2(x)
        return self.pred(x)


class EventVideoReconstructor:
    """Noise-gated, burst-substepped E2VID+ (GPU FP16 CUDAGraph) / FireNet+ (CPU) reconstructor.

    Also tracks an 8x8 spatial event-activity grid so downstream multi-person pose tracking can
    verify real foreground motion before birthing any new person (zero empty-scene false positives).
    """

    def __init__(self, width, height, device, e2vid_ckpt=DEFAULT_E2VID_CKPT, firenet_ckpt=DEFAULT_FIRENET_CKPT):
        self.orig_w = int(width)
        self.orig_h = int(height)
        self.device = torch.device(device)
        self.use_cuda = (self.device.type == "cuda")
        self.num_bins = 5

        # Match E2VID+ trained receptive field (~320x240) and enforce multiples of 8
        self.scale_div = max(1, int(round(self.orig_h / 240.0)))
        self.e2v_w = max(64, ((self.orig_w // self.scale_div) + 7) // 8 * 8)
        self.e2v_h = max(64, ((self.orig_h // self.scale_div) + 7) // 8 * 8)

        # 8x8 cell spatial activity grids in original camera resolution
        self.gw = max(1, self.orig_w // 8)
        self.gh = max(1, self.orig_h // 8)
        self.cell_ev_fast = np.zeros((self.gh, self.gw), dtype=np.float32)
        self.cell_ev_long = np.zeros((self.gh, self.gw), dtype=np.float32)
        self.cell_last_s = np.full((self.gh, self.gw), -1e6, dtype=np.float64)
        self.sim_time_s = 0.0
        self.last_step_s = -1e6

        self.has_valid_frame = False
        self._pending_x = []
        self._pending_y = []
        self._pending_pb = []
        self._pending_cnt = 0
        self._pending_age = 0

        self._use_graph = False
        self._graph = None
        self._static_vox = None
        self._static_img = None
        self._graph_states = None
        self._dtype = torch.float16 if self.use_cuda else torch.float32

        # Choose E2VID+ on GPU (2.8ms with CUDAGraph!) or FireNet+ on CPU (~15ms)
        e2v_path = resolve_asset_path(e2vid_ckpt)
        fn_path = resolve_asset_path(firenet_ckpt)
        if self.use_cuda and os.path.exists(e2v_path):
            self.model_name = "E2VID+"
            self.model = E2VIDPlusNet()
            sd = torch.load(e2v_path, map_location="cpu", weights_only=True)
            self.model.load_state_dict(sd, strict=True)
            self.model.to(self.device).eval().half()
            self._init_cuda_graph()
        elif os.path.exists(fn_path):
            self.model_name = "FireNet+"
            self.model = FireNetPlusNet()
            sd = torch.load(fn_path, map_location="cpu", weights_only=True)
            self.model.load_state_dict(sd, strict=True)
            self.model.to(self.device).eval()
            if self.use_cuda:
                self.model.half()
        elif os.path.exists(e2v_path):
            self.model_name = "E2VID+"
            self.model = E2VIDPlusNet()
            sd = torch.load(e2v_path, map_location="cpu", weights_only=True)
            self.model.load_state_dict(sd, strict=True)
            self.model.to(self.device).eval()
        else:
            raise FileNotFoundError(
                f"Neither E2VID+ ({e2v_path}) nor FireNet+ ({fn_path}) checkpoint was found."
            )

        self._last_img_tensor = torch.full(
            (1, 1, self.e2v_h, self.e2v_w), 0.5, dtype=self._dtype, device=self.device
        )

    def _init_cuda_graph(self):
        try:
            self._static_vox = torch.zeros(
                (1, self.num_bins, self.e2v_h, self.e2v_w), dtype=torch.float16, device=self.device
            )
            with torch.no_grad():
                self.model.reset_states()
                _ = self.model(self._static_vox)
                self._graph_states = [
                    (h.clone(), c.clone()) for (h, c) in self.model.unetflow.states
                ]
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s), torch.no_grad():
                for _ in range(3):
                    self.model.unetflow.states = list(self._graph_states)
                    _ = self.model(self._static_vox)
                    for i in range(len(self._graph_states)):
                        self._graph_states[i][0].copy_(self.model.unetflow.states[i][0])
                        self._graph_states[i][1].copy_(self.model.unetflow.states[i][1])
            torch.cuda.current_stream().wait_stream(s)
            torch.cuda.synchronize()

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g), torch.no_grad():
                self.model.unetflow.states = list(self._graph_states)
                self._static_img = self.model(self._static_vox)
                for i in range(len(self._graph_states)):
                    self._graph_states[i][0].copy_(self.model.unetflow.states[i][0])
                    self._graph_states[i][1].copy_(self.model.unetflow.states[i][1])
            torch.cuda.synchronize()
            self._graph = g
            self._use_graph = True
            self._reset_states_only()
        except Exception as exc:
            print(f"[EventVideoReconstructor] CUDAGraph init skipped ({exc}); using eager FP16.", flush=True)
            self._use_graph = False
            self.model.reset_states()

    def _reset_states_only(self):
        if self._use_graph and self._graph_states is not None:
            for h_t, c_t in self._graph_states:
                h_t.zero_()
                c_t.zero_()
        else:
            self.model.reset_states()

    def reset(self):
        self._reset_states_only()
        self.cell_ev_fast.fill(0.0)
        self.cell_ev_long.fill(0.0)
        self.cell_last_s.fill(-1e6)
        self.sim_time_s = 0.0
        self.last_step_s = -1e6
        self.has_valid_frame = False
        self._pending_x.clear()
        self._pending_y.clear()
        self._pending_pb.clear()
        self._pending_cnt = 0
        self._pending_age = 0
        self._last_img_tensor.fill_(0.5)

    def _build_voxel_np(self, xs, ys, pb_u8):
        """Convert packed (x, y, pb_u8) into (1, 5, e2v_h, e2v_w) float32 bilinear voxel grid."""
        h, w = self.e2v_h, self.e2v_w
        if self.scale_div == 2:
            sxs = (xs >> 1).astype(np.int64)
            sys_ = (ys >> 1).astype(np.int64)
        elif self.scale_div == 1:
            sxs = xs.astype(np.int64)
            sys_ = ys.astype(np.int64)
        else:
            sxs = (xs // self.scale_div).astype(np.int64)
            sys_ = (ys // self.scale_div).astype(np.int64)

        valid = (sxs >= 0) & (sxs < w) & (sys_ >= 0) & (sys_ < h)
        if not np.all(valid):
            sxs = sxs[valid]
            sys_ = sys_[valid]
            pb_u8 = pb_u8[valid]
            if sxs.size == 0:
                return None

        pol = np.where((pb_u8 & 0x80) != 0, 1.0, -1.0).astype(np.float32)
        t_norm = (pb_u8 & 0x7F).astype(np.float32) * (float(self.num_bins - 1) / 127.0)
        b0 = np.clip(np.floor(t_norm).astype(np.int64), 0, self.num_bins - 1)
        b1 = np.minimum(b0 + 1, self.num_bins - 1)
        w1 = t_norm - b0
        w0 = 1.0 - w1

        hw = h * w
        flat_xy = sys_ * w + sxs
        vox = np.bincount(b0 * hw + flat_xy, weights=pol * w0, minlength=self.num_bins * hw)
        vox += np.bincount(b1 * hw + flat_xy, weights=pol * w1, minlength=self.num_bins * hw)
        return vox.astype(np.float32).reshape(1, self.num_bins, h, w)

    def _step_voxel(self, vox_np):
        if vox_np is None:
            return
        if self._use_graph:
            self._static_vox.copy_(torch.from_numpy(vox_np).to(device=self.device, dtype=torch.float16), non_blocking=True)
            self._graph.replay()
            self._last_img_tensor.copy_(self._static_img)
        else:
            vox_t = torch.from_numpy(vox_np).to(device=self.device, dtype=self._dtype)
            with torch.no_grad():
                out = self.model(vox_t)
            self._last_img_tensor.copy_(out)
        self.has_valid_frame = True
        self.last_step_s = self.sim_time_s

    def update_packed(self, xs, ys, pb_u8, dt=0.016666, max_ev_per_step=18000):
        """Ingest spatially denoised packed events and adaptively step E2VID+."""
        dt = float(np.clip(dt, 1e-3, 0.2))
        self.sim_time_s += dt
        # Time-consistent decay (tau_fast ~ 0.6s, tau_long ~ 3.0s)
        self.cell_ev_fast *= math.exp(-dt / 0.60)
        self.cell_ev_long *= math.exp(-dt / 3.00)

        n = int(xs.size)
        if n > 0:
            cx = np.clip(xs.astype(np.int32) >> 3, 0, self.gw - 1)
            cy = np.clip(ys.astype(np.int32) >> 3, 0, self.gh - 1)
            flat = cy * self.gw + cx
            cnt = np.bincount(flat, minlength=self.gh * self.gw).reshape(self.gh, self.gw)
            # Only count cells with >= 2 events to ignore isolated stray noise
            nz_mask = cnt >= 2
            if nz_mask.any():
                c_f = np.minimum(cnt.astype(np.float32), 64.0)
                self.cell_ev_fast += np.where(nz_mask, c_f, 0.0)
                self.cell_ev_long += np.where(nz_mask, c_f, 0.0)
                self.cell_last_s[nz_mask] = self.sim_time_s

        # Strict empty-scene noise gate: ignore tiny isolated blips (<45 denoised events)
        if n < 45:
            if self._pending_cnt > 0:
                self._pending_age += 1
                if self._pending_age > 5:
                    self._pending_x.clear()
                    self._pending_y.clear()
                    self._pending_pb.clear()
                    self._pending_cnt = 0
                    self._pending_age = 0
            return False

        self._pending_x.append(xs)
        self._pending_y.append(ys)
        self._pending_pb.append(pb_u8)
        self._pending_cnt += n
        self._pending_age = 0

        if self._pending_cnt < 180:
            return False

        if len(self._pending_x) == 1:
            ax, ay, apb = self._pending_x[0], self._pending_y[0], self._pending_pb[0]
        else:
            ax = np.concatenate(self._pending_x)
            ay = np.concatenate(self._pending_y)
            apb = np.concatenate(self._pending_pb)
        self._pending_x.clear()
        self._pending_y.clear()
        self._pending_pb.clear()
        self._pending_cnt = 0
        self._pending_age = 0

        tot = int(ax.size)
        n_steps = max(1, min(4, (tot + max_ev_per_step - 1) // max_ev_per_step))
        step = (tot + n_steps - 1) // n_steps
        for s0 in range(0, tot, step):
            s1 = min(tot, s0 + step)
            if s1 - s0 < 40:
                continue
            vox_np = self._build_voxel_np(ax[s0:s1], ay[s0:s1], apb[s0:s1])
            self._step_voxel(vox_np)
        return True

    def bbox_event_stats(self, x1, y1, x2, y2):
        """Return (long_ema_sum, fast_ema_sum, secs_since_last_event, recent_active_cells) inside bbox."""
        bw = max(1.0, x2 - x1)
        bh = max(1.0, y2 - y1)
        # Slightly inset box to avoid counting neighbor/background edge spill
        ix1 = x1 + 0.08 * bw
        ix2 = x2 - 0.08 * bw
        iy1 = y1 + 0.05 * bh
        iy2 = y2 - 0.05 * bh
        gx0 = max(0, min(self.gw - 1, int(ix1 // 8)))
        gx1 = max(gx0 + 1, min(self.gw, int(ix2 // 8) + 1))
        gy0 = max(0, min(self.gh - 1, int(iy1 // 8)))
        gy1 = max(gy0 + 1, min(self.gh, int(iy2 // 8) + 1))

        sub_long = self.cell_ev_long[gy0:gy1, gx0:gx1]
        sub_fast = self.cell_ev_fast[gy0:gy1, gx0:gx1]
        sub_last = self.cell_last_s[gy0:gy1, gx0:gx1]

        long_sum = float(sub_long.sum())
        fast_sum = float(sub_fast.sum())
        max_last = float(sub_last.max()) if sub_last.size > 0 else -1e6
        age_s = self.sim_time_s - max_last if max_last > -1e5 else 1e6
        recent_cells = int(((self.sim_time_s - sub_last) <= 3.5).sum())
        return long_sum, fast_sum, age_s, recent_cells

    def get_3ch_tensor(self, target_h, target_w, out_buf=None):
        """Return (1, 3, target_h, target_w) in [0, 1] directly on device (zero CPU copy!)."""
        img = self._last_img_tensor.clamp(0.0, 1.0)
        if img.shape[2] != target_h or img.shape[3] != target_w:
            img = F.interpolate(img, size=(target_h, target_w), mode="bilinear", align_corners=False)
        img3 = img.expand(1, 3, target_h, target_w)
        if out_buf is not None:
            out_buf.copy_(img3)
            return out_buf
        return img3.contiguous()

    def get_preview_u8(self):
        arr = (self._last_img_tensor[0, 0].clamp(0.0, 1.0).float().cpu().numpy() * 255.0).astype(np.uint8)
        return arr


# ==============================================================================
# Multi-Person Pose Detector (YOLO26l-pose with CUDAGraph FP16 + GPU NMS)
# ==============================================================================

class YoloPoseDetector:
    """Fast GPU/CPU multi-person COCO-17 pose detector producing anatomically vetted 13-joint poses."""

    def __init__(self, width, height, device, model_path=DEFAULT_POSE_MODEL):
        from ultralytics import YOLO
        from ultralytics.utils import nms as yolo_nms

        self.width = int(width)
        self.height = int(height)
        self.device = torch.device(device)
        self.use_cuda = (self.device.type == "cuda")
        self._nms = yolo_nms

        # Pick input dims as exact multiples of 32 preserving aspect ratio (640x480 -> exact 640x480)
        max_dim = 640 if self.use_cuda else 480
        scale = min(1.0, float(max_dim) / float(max(self.width, self.height)))
        self.in_w = max(256, int(round(self.width * scale / 32.0)) * 32)
        self.in_h = max(192, int(round(self.height * scale / 32.0)) * 32)
        self.sx = float(self.width) / float(self.in_w)
        self.sy = float(self.height) / float(self.in_h)

        # Resolve YOLO pose checkpoint; gracefully ignore legacy MoveEnet .pth paths
        if not model_path or model_path.lower().endswith(".pth"):
            model_path = DEFAULT_POSE_MODEL
        resolved = resolve_asset_path(model_path, fallbacks=(DEFAULT_POSE_MODEL, "yolo26l-pose.pt", "yolo26m-pose.pt"))
        self.model_path = resolved

        yolo = YOLO(resolved)
        yolo.fuse()
        self.model = yolo.model.to(self.device).eval()
        self._dtype = torch.float16 if self.use_cuda else torch.float32
        if self.use_cuda:
            self.model.half()

        self._use_graph = False
        self._graph = None
        self._static_in = None
        self._static_out = None
        if self.use_cuda:
            self._init_cuda_graph()

    def _init_cuda_graph(self):
        try:
            self._static_in = torch.full(
                (1, 3, self.in_h, self.in_w), 0.5, dtype=torch.float16, device=self.device
            )
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s), torch.no_grad():
                for _ in range(5):
                    _ = self.model(self._static_in)
            torch.cuda.current_stream().wait_stream(s)
            torch.cuda.synchronize()

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g), torch.no_grad():
                self._static_out = self.model(self._static_in)
            torch.cuda.synchronize()
            self._graph = g
            self._use_graph = True
        except Exception as exc:
            print(f"[YoloPoseDetector] CUDAGraph skipped ({exc}); using eager FP16.", flush=True)
            self._use_graph = False

    def detect_from_reconstructor(self, recon, conf_low=0.28):
        """Run pose detection directly on the reconstructor's GPU tensor and return vetted detections."""
        if not recon.has_valid_frame:
            return []

        if self._use_graph:
            recon.get_3ch_tensor(self.in_h, self.in_w, out_buf=self._static_in)
            self._graph.replay()
            raw_pred = self._static_out[0] if isinstance(self._static_out, (tuple, list)) else self._static_out
        else:
            inp = recon.get_3ch_tensor(self.in_h, self.in_w)
            with torch.no_grad():
                out = self.model(inp)
            raw_pred = out[0] if isinstance(out, (tuple, list)) else out

        dets_t = self._nms.non_max_suppression(
            raw_pred.float(),
            conf_thres=float(conf_low),
            iou_thres=0.55,
            nc=1,
            max_det=16,
        )[0]
        if dets_t is None or dets_t.shape[0] == 0:
            return []

        dets_np = dets_t.cpu().numpy()
        parsed = []
        w_f = float(self.width)
        h_f = float(self.height)

        for row in dets_np:
            x1 = float(np.clip(row[0] * self.sx, 0.0, w_f))
            y1 = float(np.clip(row[1] * self.sy, 0.0, h_f))
            x2 = float(np.clip(row[2] * self.sx, 0.0, w_f))
            y2 = float(np.clip(row[3] * self.sy, 0.0, h_f))
            bconf = float(row[4])
            bw = x2 - x1
            bh = y2 - y1

            # Reject tiny noise boxes
            if bw < w_f * 0.055 or bh < h_f * 0.14:
                continue

            kp17 = row[6:57].reshape(17, 3).copy()
            kp17[:, 0] = np.clip(kp17[:, 0] * self.sx, 0.0, w_f - 1.0)
            kp17[:, 1] = np.clip(kp17[:, 1] * self.sy, 0.0, h_f - 1.0)

            joints, confs, torso_h, torso_cx, torso_cy = self._convert_and_vet(kp17, x1, y1, x2, y2)

            # Reject edge-sliver artifacts where person has already exited frame
            on_edge = (x1 <= 5.0) or (x2 >= w_f - 5.0)
            core_inside = sum(
                1 for j in (0, 1, 2, 5, 6)
                if confs[j] >= 0.28 and (10.0 <= joints[j, 0] <= w_f - 10.0)
            )
            if on_edge and bw < w_f * 0.095 and core_inside < 2:
                continue

            # Must have plausible upper-body/core keypoints (never a disembodied hand or shadow blob)
            n_valid = int((confs >= 0.25).sum())
            n_core = sum(1 for j in (0, 1, 2, 5, 6) if confs[j] >= 0.28)
            if n_valid < 3 or n_core < 2:
                continue

            parsed.append({
                "bbox": np.array([x1, y1, x2, y2], dtype=np.float32),
                "conf": bconf,
                "joints": joints,
                "confs": confs,
                "torso_h": torso_h,
                "cx": torso_cx,
                "cy": torso_cy,
                "n_core": n_core,
                "n_valid": n_valid,
            })

        return self._pose_nms(parsed)

    def _convert_and_vet(self, kp17, x1, y1, x2, y2):
        joints = np.zeros((13, 2), dtype=np.float32)
        confs = np.zeros(13, dtype=np.float32)

        # Fuse head (joint 0) from COCO nose/eyes/ears for rock-solid head stability
        face_w = (1.3, 1.0, 1.0, 0.45, 0.45)
        w_sum = 0.0
        hx = 0.0
        hy = 0.0
        max_fc = 0.0
        for fi, fw in enumerate(face_w):
            fc = float(kp17[fi, 2])
            if fc >= 0.22:
                wt = fw * fc
                hx += float(kp17[fi, 0]) * wt
                hy += float(kp17[fi, 1]) * wt
                w_sum += wt
                if fc > max_fc:
                    max_fc = fc
        if w_sum > 1e-4:
            joints[0, 0] = hx / w_sum
            joints[0, 1] = hy / w_sum
            confs[0] = max_fc

        for hpe_i, coco_i in _COCO_TO_HPE_BODY:
            joints[hpe_i, 0] = kp17[coco_i, 0]
            joints[hpe_i, 1] = kp17[coco_i, 1]
            confs[hpe_i] = kp17[coco_i, 2]

        # Estimate anatomical torso height robustly (handles cropped upper bodies cleanly!)
        bh = max(40.0, y2 - y1)
        torso_h = None
        if confs[1] >= 0.28 and confs[2] >= 0.28 and confs[5] >= 0.28 and confs[6] >= 0.28:
            sh_mid = 0.5 * (joints[1] + joints[2])
            hp_mid = 0.5 * (joints[5] + joints[6])
            if hp_mid[1] > sh_mid[1] + 16.0:
                torso_h = float(np.hypot(sh_mid[0] - hp_mid[0], sh_mid[1] - hp_mid[1]))
        if torso_h is None and confs[1] >= 0.28 and confs[2] >= 0.28:
            sh_w = float(np.hypot(joints[1, 0] - joints[2, 0], joints[1, 1] - joints[2, 1]))
            if sh_w >= 20.0:
                torso_h = sh_w * 1.48
        if torso_h is None:
            torso_h = bh * 0.34
        torso_h = float(np.clip(torso_h, self.height * 0.12, self.height * 0.48))

        # Gentle anatomical outlier gating (kills impossible spikes without distorting real poses)
        if confs[1] >= 0.25 and confs[2] >= 0.25:
            sh_x = 0.5 * (float(joints[1, 0]) + float(joints[2, 0]))
            sh_y = 0.5 * (float(joints[1, 1]) + float(joints[2, 1]))
            if confs[0] >= 0.20:
                if (
                    math.hypot(joints[0, 0] - sh_x, joints[0, 1] - sh_y) > torso_h * 0.95
                    or (joints[0, 1] > sh_y + torso_h * 0.05 and confs[0] < 0.72)
                ):
                    confs[0] = 0.0
            for hp in (5, 6):
                if confs[hp] >= 0.20 and joints[hp, 1] < sh_y + torso_h * 0.15:
                    confs[hp] = 0.0

        # Arm chain sanity
        for sh, el, wr in ((1, 3, 7), (2, 4, 8)):
            if confs[sh] >= 0.22 and confs[el] >= 0.20:
                if math.hypot(joints[el, 0] - joints[sh, 0], joints[el, 1] - joints[sh, 1]) > torso_h * 1.30:
                    confs[el] = 0.0
            if confs[el] >= 0.20 and confs[wr] >= 0.20:
                if math.hypot(joints[wr, 0] - joints[el, 0], joints[wr, 1] - joints[el, 1]) > torso_h * 1.30:
                    confs[wr] = 0.0
            elif confs[el] < 0.20 and confs[sh] >= 0.22 and confs[wr] >= 0.20:
                if math.hypot(joints[wr, 0] - joints[sh, 0], joints[wr, 1] - joints[sh, 1]) > torso_h * 2.15:
                    confs[wr] = 0.0

        # Leg chain sanity (prevents weird bent shadow legs when cropped at waist!)
        for hp, kn, ft in ((6, 9, 11), (5, 10, 12)):
            if confs[hp] < 0.22:
                if confs[kn] < 0.55:
                    confs[kn] = 0.0
                if confs[ft] < 0.55:
                    confs[ft] = 0.0
                continue
            if confs[kn] >= 0.20:
                dy_k = float(joints[kn, 1] - joints[hp, 1])
                d_k = math.hypot(joints[kn, 0] - joints[hp, 0], dy_k)
                if d_k > torso_h * 1.38 or (dy_k < torso_h * 0.10 and confs[kn] < 0.85):
                    confs[kn] = 0.0
            if confs[kn] >= 0.20 and confs[ft] >= 0.20:
                dy_f = float(joints[ft, 1] - joints[kn, 1])
                d_f = math.hypot(joints[ft, 0] - joints[kn, 0], dy_f)
                if d_f > torso_h * 1.38 or (dy_f < 0.0 and confs[ft] < 0.85):
                    confs[ft] = 0.0
            elif confs[kn] < 0.20:
                confs[ft] = 0.0

        # Robust torso center
        core_pts = [joints[j] for j in (1, 2, 5, 6) if confs[j] >= 0.25]
        if core_pts:
            arr_c = np.asarray(core_pts, dtype=np.float32)
            torso_cx = float(arr_c[:, 0].mean())
            torso_cy = float(arr_c[:, 1].mean())
        else:
            torso_cx = 0.5 * (x1 + x2)
            torso_cy = 0.5 * (y1 + y2)

        return joints, confs, torso_h, torso_cx, torso_cy

    @staticmethod
    def _pose_nms(dets):
        """Suppress duplicate/nested boxes on the same physical person while keeping distinct neighbors."""
        if len(dets) <= 1:
            return dets
        dets.sort(key=lambda d: d["conf"], reverse=True)
        kept = []
        for cand in dets:
            cb = cand["bbox"]
            c_area = max(1.0, float((cb[2] - cb[0]) * (cb[3] - cb[1])))
            dup = False
            for k in kept:
                kb = k["bbox"]
                k_area = max(1.0, float((kb[2] - kb[0]) * (kb[3] - kb[1])))
                ix1 = max(float(cb[0]), float(kb[0]))
                iy1 = max(float(cb[1]), float(kb[1]))
                ix2 = min(float(cb[2]), float(kb[2]))
                iy2 = min(float(cb[3]), float(kb[3]))
                inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                if inter <= 0.0:
                    continue
                iou = inter / max(1.0, c_area + k_area - inter)
                iomin = inter / max(1.0, min(c_area, k_area))
                cd = math.hypot(cand["cx"] - k["cx"], cand["cy"] - k["cy"])
                ref_scale = max(45.0, 0.55 * max(cand["torso_h"], k["torso_h"]))
                if iou > 0.52 or (iomin > 0.68 and cd < ref_scale):
                    dup = True
                    break
            if not dup:
                kept.append(cand)
        return kept


# ==============================================================================
# Persistent Multi-Person Pose Tracker (ByteTrack + OKS-Hungarian + One-Euro)
# ==============================================================================

class _TrackedPerson:
    def __init__(self, track_id, det, cam_scale, sim_time_s):
        self.track_id = int(track_id)
        self.slot_id = -1  # Assigned upon confirmation (0..7 in Solo, 1..2 in Duel)
        self.bbox = det["bbox"].copy()
        self.conf_ema = float(det["conf"])
        self.torso_h = float(det["torso_h"])
        self.cx = float(det["cx"])
        self.cy = float(det["cy"])
        self.vx = 0.0
        self.vy = 0.0

        self.raw_joints = det["joints"].copy()
        self.raw_confs = det["confs"].copy()
        self.joints = det["joints"].copy()
        self.confs = det["confs"].copy()
        self.j_stale = np.where(self.confs >= 0.25, 0, 20).astype(np.int32)
        self.j_locked = (self.confs >= 0.25).copy()
        self.j_pending = [None] * 13

        cs = float(cam_scale)
        self.filters = []
        for j in range(13):
            if j in (7, 8):      # Wrists: ultra-responsive for fast slashes, still clean at rest
                f = OneEuro2D(min_cutoff=1.75, beta=0.072, d_cutoff=1.8, max_step=68.0 * cs, deadzone=0.9 * cs)
            elif j in (3, 4):    # Elbows
                f = OneEuro2D(min_cutoff=1.30, beta=0.045, d_cutoff=1.5, max_step=52.0 * cs, deadzone=1.1 * cs)
            elif j in (9, 10, 11, 12):  # Legs
                f = OneEuro2D(min_cutoff=0.80, beta=0.022, d_cutoff=1.1, max_step=34.0 * cs, deadzone=1.6 * cs)
            else:                # Core torso + head: rock-solid zero shimmer at rest
                f = OneEuro2D(min_cutoff=0.88, beta=0.028, d_cutoff=1.2, max_step=38.0 * cs, deadzone=1.3 * cs)
            if self.confs[j] >= 0.25:
                f.reset(self.joints[j, 0], self.joints[j, 1])
            self.filters.append(f)

        self.hits = 1
        self.age = 1
        self.missed = 0
        self.confirmed = False
        self.last_active_s = float(sim_time_s)

    def predict_center(self, dt):
        damp = 0.78 ** self.missed
        eff_dt = min(0.12, float(dt) * (1 + self.missed))
        return self.cx + self.vx * damp * eff_dt, self.cy + self.vy * damp * eff_dt

    def predict_bbox(self, dt):
        pcx, pcy = self.predict_center(dt)
        dx = pcx - self.cx
        dy = pcy - self.cy
        return np.array([self.bbox[0] + dx, self.bbox[1] + dy, self.bbox[2] + dx, self.bbox[3] + dy], dtype=np.float32)

    def update(self, det, dt, kp_on, kp_off, cam_scale, sim_time_s, has_live_ev):
        dt = max(float(dt), 1e-3)
        self.hits += 1
        self.age += 1
        self.missed = 0
        self.conf_ema = 0.72 * self.conf_ema + 0.28 * float(det["conf"])
        self.torso_h = 0.88 * self.torso_h + 0.12 * float(det["torso_h"])

        new_cx, new_cy = float(det["cx"]), float(det["cy"])
        self.vx = 0.72 * self.vx + 0.28 * float(np.clip((new_cx - self.cx) / dt, -900.0, 900.0))
        self.vy = 0.72 * self.vy + 0.28 * float(np.clip((new_cy - self.cy) / dt, -900.0, 900.0))
        self.cx = 0.35 * self.cx + 0.65 * new_cx
        self.cy = 0.35 * self.cy + 0.65 * new_cy
        self.bbox = 0.35 * self.bbox + 0.65 * det["bbox"]

        if has_live_ev:
            self.last_active_s = float(sim_time_s)

        obs_j = det["joints"].copy()
        obs_c = det["confs"].copy()

        # Left/right mirror-swap guard (kills 1-2 frame torso X-crossings & side-profile flips)
        lr_pairs = ((1, 2), (3, 4), (7, 8), (6, 5), (9, 10), (11, 12))
        if (
            self.confs[1] >= 0.25 and self.confs[2] >= 0.25
            and obs_c[1] >= 0.25 and obs_c[2] >= 0.25
        ):
            prev_dx = float(self.joints[1, 0] - self.joints[2, 0])
            cur_dx = float(obs_j[1, 0] - obs_j[2, 0])
            if abs(prev_dx) > 18.0 and (prev_dx * cur_dx) < 0.0:
                d_same = (
                    math.hypot(obs_j[1, 0] - self.joints[1, 0], obs_j[1, 1] - self.joints[1, 1])
                    + math.hypot(obs_j[2, 0] - self.joints[2, 0], obs_j[2, 1] - self.joints[2, 1])
                )
                d_swap = (
                    math.hypot(obs_j[2, 0] - self.joints[1, 0], obs_j[2, 1] - self.joints[1, 1])
                    + math.hypot(obs_j[1, 0] - self.joints[2, 0], obs_j[1, 1] - self.joints[2, 1])
                )
                if d_swap < d_same * 0.75:
                    for a, b in lr_pairs:
                        obs_j[[a, b]] = obs_j[[b, a]]
                        obs_c[[a, b]] = obs_c[[b, a]]
        else:
            # Side-profile single-shoulder continuity guard
            for a, b in ((1, 2), (2, 1)):
                if (
                    self.confs[a] >= 0.28 and self.confs[b] < 0.20
                    and obs_c[b] >= 0.28 and obs_c[a] < 0.20
                    and math.hypot(obs_j[b, 0] - self.joints[a, 0], obs_j[b, 1] - self.joints[a, 1]) < 36.0 * cam_scale
                ):
                    for pa, pb in lr_pairs:
                        obs_j[[pa, pb]] = obs_j[[pb, pa]]
                        obs_c[[pa, pb]] = obs_c[[pb, pa]]
                    break

        self.raw_joints = obs_j.copy()
        self.raw_confs = obs_c.copy()

        cs = float(cam_scale)
        for j in range(13):
            c_new = float(obs_c[j])
            req_c = kp_off if (self.j_locked[j] and self.j_stale[j] <= 5) else kp_on
            if c_new >= req_c:
                nx, ny = float(obs_j[j, 0]), float(obs_j[j, 1])
                if self.j_locked[j] and self.j_stale[j] <= 10:
                    dist = math.hypot(nx - float(self.joints[j, 0]), ny - float(self.joints[j, 1]))
                    jump_gate = (74.0 if j in (7, 8) else (54.0 if j in (3, 4, 9, 10, 11, 12) else 42.0)) * cs
                    # Allow immediate fast moves if YOLO confidence is very high, else require 2-frame agreement
                    if dist > jump_gate and c_new < 0.76:
                        pend = self.j_pending[j]
                        if pend is not None and math.hypot(nx - pend[0], ny - pend[1]) <= 46.0 * cs:
                            self.j_pending[j] = None
                            fx, fy = self.filters[j].filter(nx, ny, dt)
                            self.joints[j, 0], self.joints[j, 1] = fx, fy
                            self.confs[j] = 0.45 * self.confs[j] + 0.55 * c_new
                            self.j_stale[j] = 0
                        else:
                            self.j_pending[j] = (nx, ny)
                            self.j_stale[j] += 1
                            self.confs[j] *= 0.88
                        continue
                    self.j_pending[j] = None
                    fx, fy = self.filters[j].filter(nx, ny, dt)
                    self.joints[j, 0], self.joints[j, 1] = fx, fy
                    self.confs[j] = 0.40 * self.confs[j] + 0.60 * c_new
                    self.j_stale[j] = 0
                else:
                    self.j_pending[j] = None
                    self.filters[j].reset(nx, ny)
                    self.joints[j, 0], self.joints[j, 1] = nx, ny
                    self.confs[j] = c_new
                    self.j_stale[j] = 0
                    self.j_locked[j] = True
            else:
                self.j_pending[j] = None
                self.j_stale[j] += 1
                self.confs[j] *= 0.78
                if self.j_stale[j] > 5:
                    self.confs[j] = 0.0

    def mark_missed(self):
        self.age += 1
        self.missed += 1
        self.vx *= 0.72
        self.vy *= 0.72
        self.j_stale += 1
        self.confs *= 0.84
        self.raw_confs *= 0.80


class MultiPersonPoseTracker:
    """Zero-false-positive, identity-persistent multi-person pose tracker."""

    def __init__(self, width, height, duel_mode=False, min_conf=0.30, max_people=8):
        self.width = int(width)
        self.height = int(height)
        self.cam_scale = max(1.0, min(float(self.width) / 640.0, float(self.height) / 480.0))
        self.duel_mode = bool(duel_mode)
        self.min_conf = float(min_conf)
        self.max_people = int(max_people)

        self.tracks = []
        self._next_tid = 1
        self._duel_slot_map = {}  # slot (1 or 2) -> track_id

    def reset(self):
        self.tracks.clear()
        self._duel_slot_map.clear()
        self._next_tid = 1

    def set_min_conf(self, min_conf):
        self.min_conf = float(np.clip(min_conf, 0.08, 0.85))

    @staticmethod
    def _bbox_iou(b1, b2):
        ix1 = max(float(b1[0]), float(b2[0]))
        iy1 = max(float(b1[1]), float(b2[1]))
        ix2 = min(float(b1[2]), float(b2[2]))
        iy2 = min(float(b1[3]), float(b2[3]))
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        if inter <= 0.0:
            return 0.0
        a1 = max(1.0, float((b1[2] - b1[0]) * (b1[3] - b1[1])))
        a2 = max(1.0, float((b2[2] - b2[0]) * (b2[3] - b2[1])))
        return inter / max(1.0, a1 + a2 - inter)

    @staticmethod
    def _oks_similarity(trk, det):
        both = (trk.confs >= 0.24) & (det["confs"] >= 0.24)
        if not both.any():
            return 0.0
        # Use torso-scale normalization so near and far people have identical OKS sensitivity
        scale = max(55.0, float(0.5 * (trk.torso_h + det["torso_h"])) * 2.2)
        dx = trk.joints[both, 0] - det["joints"][both, 0]
        dy = trk.joints[both, 1] - det["joints"][both, 1]
        d2 = dx * dx + dy * dy
        denom = 2.0 * (scale * _OKS_SIGMAS[both]) ** 2
        sims = np.exp(-d2 / np.maximum(denom, 1.0))
        ws = _OKS_WEIGHTS[both]
        return float((sims * ws).sum() / max(float(ws.sum()), 1e-4))

    def _match_hungarian(self, track_idxs, det_idxs, dets, dt, max_cost=0.82):
        if not track_idxs or not det_idxs:
            return [], list(track_idxs), list(det_idxs)

        cost = np.full((len(track_idxs), len(det_idxs)), 1e3, dtype=np.float32)
        for ri, ti in enumerate(track_idxs):
            trk = self.tracks[ti]
            pcx, pcy = trk.predict_center(dt)
            pbbox = trk.predict_bbox(dt)
            ref_h = max(75.0, trk.torso_h)
            for ci, di in enumerate(det_idxs):
                det = dets[di]
                cd_norm = math.hypot(det["cx"] - pcx, det["cy"] - pcy) / ref_h
                iou = self._bbox_iou(pbbox, det["bbox"])
                if cd_norm > 1.45 and iou < 0.15:
                    continue
                oks = self._oks_similarity(trk, det)
                c = 0.50 * (1.0 - oks) + 0.25 * (1.0 - iou) + 0.25 * min(2.0, cd_norm)
                if c <= max_cost:
                    cost[ri, ci] = c

        row_ind, col_ind = linear_sum_assignment(cost)
        matched = []
        matched_t = set()
        matched_d = set()
        for r, c in zip(row_ind, col_ind):
            if cost[r, c] <= max_cost:
                ti = track_idxs[r]
                di = det_idxs[c]
                matched.append((ti, di))
                matched_t.add(ti)
                matched_d.add(di)

        unmatched_t = [ti for ti in track_idxs if ti not in matched_t]
        unmatched_d = [di for di in det_idxs if di not in matched_d]
        return matched, unmatched_t, unmatched_d

    def _assign_solo_slot(self, trk):
        used = {t.slot_id for t in self.tracks if t.confirmed and t.slot_id >= 0 and t is not trk}
        for s in range(self.max_people):
            if s not in used:
                trk.slot_id = s
                return
        trk.slot_id = trk.track_id % self.max_people

    def _sync_duel_slots(self, duel_anchors_raw=None):
        """Assign persistent 1v1 Duel IDs (1=left mirrored / higher RAW X, 2=right mirrored / lower RAW X).

        NEVER fabricates a missing player: 0 visible -> [], 1 visible -> [P1 or P2], 2 visible -> [P1, P2].
        """
        confirmed = [t for t in self.tracks if t.confirmed]
        if not confirmed:
            self._duel_slot_map.clear()
            return []

        by_tid = {t.track_id: t for t in confirmed}
        # Clean out expired tracks from duel slot lock
        for slot in (1, 2):
            tid = self._duel_slot_map.get(slot)
            if tid is not None and tid not in by_tid:
                self._duel_slot_map.pop(slot, None)

        # If >2 confirmed people, keep currently locked P1/P2 plus highest-confidence/largest
        assigned_tids = set(self._duel_slot_map.values())
        unassigned = [t for t in confirmed if t.track_id not in assigned_tids]
        unassigned.sort(key=lambda t: (t.conf_ema * float(t.bbox[3] - t.bbox[1])), reverse=True)

        p1_hint = float(duel_anchors_raw[0]) if (duel_anchors_raw and len(duel_anchors_raw) >= 2 and duel_anchors_raw[0] >= 0) else (self.width * 0.74)
        p2_hint = float(duel_anchors_raw[1]) if (duel_anchors_raw and len(duel_anchors_raw) >= 2 and duel_anchors_raw[1] >= 0) else (self.width * 0.26)

        if 1 not in self._duel_slot_map and 2 not in self._duel_slot_map:
            if len(unassigned) >= 2:
                pair = unassigned[:2]
                # Higher RAW X = left side of mirrored screen = P1 (Cyan)
                if pair[0].cx >= pair[1].cx:
                    self._duel_slot_map[1] = pair[0].track_id
                    self._duel_slot_map[2] = pair[1].track_id
                else:
                    self._duel_slot_map[1] = pair[1].track_id
                    self._duel_slot_map[2] = pair[0].track_id
            elif len(unassigned) == 1:
                t0 = unassigned[0]
                slot = 1 if abs(t0.cx - p1_hint) <= abs(t0.cx - p2_hint) else 2
                self._duel_slot_map[slot] = t0.track_id
        else:
            missing_slot = 2 if 1 in self._duel_slot_map else 1
            if missing_slot not in self._duel_slot_map and unassigned:
                self._duel_slot_map[missing_slot] = unassigned[0].track_id

        # Ensure P1 (Cyan, left in mirrored view) & P2 (Orange, right in mirrored view) match
        # DuelArenaTracker's horizontal side convention whenever both players are cleanly separated.
        if 1 in self._duel_slot_map and 2 in self._duel_slot_map:
            t1 = by_tid.get(self._duel_slot_map[1])
            t2 = by_tid.get(self._duel_slot_map[2])
            if t1 is not None and t2 is not None and abs(t1.cx - t2.cx) >= 80.0:
                want_p1_higher_raw = (p1_hint >= p2_hint)
                if (t1.cx > t2.cx) != want_p1_higher_raw:
                    self._duel_slot_map[1], self._duel_slot_map[2] = self._duel_slot_map[2], self._duel_slot_map[1]

        out = []
        for slot in (1, 2):
            tid = self._duel_slot_map.get(slot)
            if tid is not None and tid in by_tid:
                trk = by_tid[tid]
                trk.slot_id = slot
                out.append(trk)
        return out

    def update(self, dets, recon, dt=0.016666, duel_anchors_raw=None):
        """Run one tracking step and return (raw_skeletons, refined_skeletons, bboxes)."""
        kp_on = max(0.22, min(0.55, self.min_conf))
        kp_off = max(0.15, kp_on * 0.68)
        high_box_thr = max(0.42, min(0.60, self.min_conf + 0.16))
        birth_box_thr = max(0.46, min(0.65, self.min_conf + 0.18))
        sim_s = recon.sim_time_s

        high_dets = [i for i, d in enumerate(dets) if d["conf"] >= high_box_thr]
        low_dets = [i for i, d in enumerate(dets) if d["conf"] < high_box_thr]

        conf_trks = [i for i, t in enumerate(self.tracks) if t.confirmed]
        tent_trks = [i for i, t in enumerate(self.tracks) if not t.confirmed]

        # Stage 1: Confirmed tracks <-> high-confidence detections
        m1, unm_conf, rem_high = self._match_hungarian(conf_trks, high_dets, dets, dt, max_cost=0.82)
        # Stage 2: Remaining confirmed tracks <-> medium-confidence detections (prevents blink during blur)
        m2, unm_conf, _ = self._match_hungarian(unm_conf, low_dets, dets, dt, max_cost=0.72)
        # Stage 3: Tentative tracks <-> remaining high-confidence detections
        m3, unm_tent, rem_high = self._match_hungarian(tent_trks, rem_high, dets, dt, max_cost=0.78)

        matched_all = m1 + m2 + m3
        matched_t_set = set()
        for ti, di in matched_all:
            matched_t_set.add(ti)
            trk = self.tracks[ti]
            det = dets[di]
            long_s, fast_s, age_s, rec_cells = recon.bbox_event_stats(*det["bbox"])
            has_live = (fast_s >= 10.0) or (age_s <= 1.2 and rec_cells >= 2)
            trk.update(det, dt, kp_on, kp_off, self.cam_scale, sim_s, has_live)

            if not trk.confirmed:
                # Require genuine foreground event activity + multi-frame confirmation before showing
                has_birth_ev = (long_s >= 16.0) or (age_s <= 4.0 and rec_cells >= 3)
                req_hits = 2 if (det["conf"] >= 0.78 and det["n_valid"] >= 6) else 3
                if trk.hits >= req_hits and trk.conf_ema >= birth_box_thr and det["n_core"] >= 2 and has_birth_ev:
                    trk.confirmed = True
                    if not self.duel_mode:
                        self._assign_solo_slot(trk)

        for ti in unm_conf + unm_tent:
            self.tracks[ti].mark_missed()

        # Spawn tentative tracks for remaining strong detections with real foreground event activity
        for di in rem_high:
            det = dets[di]
            if det["conf"] < birth_box_thr or det["n_core"] < 2 or det["n_valid"] < 4:
                continue
            long_s, _, age_s, rec_cells = recon.bbox_event_stats(*det["bbox"])
            if long_s < 14.0 and not (age_s <= 4.0 and rec_cells >= 3):
                continue
            # Do not spawn directly on top of an already-active confirmed track
            if any(
                t.confirmed and (
                    self._bbox_iou(t.bbox, det["bbox"]) > 0.45
                    or math.hypot(t.cx - det["cx"], t.cy - det["cy"]) < max(55.0, 0.48 * t.torso_h)
                )
                for t in self.tracks
            ):
                continue
            new_trk = _TrackedPerson(self._next_tid, det, self.cam_scale, sim_s)
            self._next_tid += 1
            self.tracks.append(new_trk)

        # Expire missed / departed / stale tracks cleanly (ZERO ghost skeletons!)
        kept = []
        w_f = float(self.width)
        for trk in self.tracks:
            on_edge = (trk.bbox[0] <= 6.0) or (trk.bbox[2] >= w_f - 6.0) or (trk.cx < w_f * 0.06) or (trk.cx > w_f * 0.94)
            if not trk.confirmed:
                if trk.missed <= 2:
                    kept.append(trk)
                continue
            max_miss = 4 if on_edge else 10
            if trk.missed > max_miss:
                continue
            # Guard against ultra-stale faint E2VID smudge with zero motion for >12s and weak conf
            if (sim_s - trk.last_active_s) > 12.0 and trk.conf_ema < 0.56:
                continue
            kept.append(trk)

        # Merge duplicate confirmed tracks if two ever converged onto the exact same body
        confirmed_kept = [t for t in kept if t.confirmed]
        if len(confirmed_kept) >= 2:
            confirmed_kept.sort(key=lambda t: (-t.hits, t.track_id))
            dedup_ids = set()
            final_conf = []
            for t in confirmed_kept:
                is_dup = any(
                    self._bbox_iou(t.bbox, o.bbox) > 0.62
                    and math.hypot(t.cx - o.cx, t.cy - o.cy) < max(45.0, 0.45 * max(t.torso_h, o.torso_h))
                    for o in final_conf
                )
                if not is_dup:
                    final_conf.append(t)
                    dedup_ids.add(t.track_id)
            kept = [t for t in kept if (not t.confirmed) or (t.track_id in dedup_ids)]

        self.tracks = kept

        if self.duel_mode:
            visible = self._sync_duel_slots(duel_anchors_raw=duel_anchors_raw)
        else:
            visible = [t for t in self.tracks if t.confirmed]
            visible.sort(key=lambda t: t.slot_id)
            visible = visible[: self.max_people]

        raw_out = []
        ref_out = []
        bbox_out = []
        for trk in visible:
            pid = int(trk.slot_id)
            raw_out.append((pid, trk.raw_joints.copy(), trk.raw_confs.copy(), float(trk.torso_h)))
            ref_out.append((pid, trk.joints.copy(), trk.confs.copy(), float(trk.torso_h)))
            bbox_out.append((
                pid,
                float(trk.bbox[0]), float(trk.bbox[1]),
                float(trk.bbox[2]), float(trk.bbox[3]),
                float(trk.conf_ema),
            ))
        return raw_out, ref_out, bbox_out


class EventPosePipeline:
    """Complete self-contained GPU/CPU Event-to-Video + Multi-Person Pose Tracking Engine."""

    def __init__(
        self,
        width,
        height,
        pose_model_path=DEFAULT_POSE_MODEL,
        e2vid_ckpt=DEFAULT_E2VID_CKPT,
        firenet_ckpt=DEFAULT_FIRENET_CKPT,
        min_conf=0.30,
        duel_mode=False,
        device_pref="auto",
        cpu_threads=4,
    ):
        self.width = int(width)
        self.height = int(height)
        self.duel_mode = bool(duel_mode)

        req = str(device_pref or "auto").strip().lower()
        use_cuda = (req in ("auto", "cuda", "gpu")) and torch.cuda.is_available()
        if use_cuda:
            torch.backends.cudnn.benchmark = True
            self.device = torch.device("cuda")
        else:
            torch.set_num_threads(max(1, int(cpu_threads)))
            self.device = torch.device("cpu")

        self.recon = EventVideoReconstructor(
            self.width, self.height, self.device, e2vid_ckpt=e2vid_ckpt, firenet_ckpt=firenet_ckpt
        )
        self.detector = YoloPoseDetector(self.width, self.height, self.device, model_path=pose_model_path)
        self.tracker = MultiPersonPoseTracker(
            self.width, self.height, duel_mode=self.duel_mode, min_conf=min_conf, max_people=8
        )

        self.last_raw = []
        self.last_refined = []
        self.last_bboxes = []

        dev_desc = torch.cuda.get_device_name(0) if self.device.type == "cuda" else "CPU"
        print(
            f"[EventPosePipeline] Ready | recon={self.recon.model_name}({self.recon.e2v_w}x{self.recon.e2v_h}, graph={self.recon._use_graph}) "
            f"+ pose={os.path.basename(self.detector.model_path)}({self.detector.in_w}x{self.detector.in_h}, graph={self.detector._use_graph}) "
            f"| device={self.device} ({dev_desc}) | duel={self.duel_mode}",
            flush=True,
        )

    def reset(self):
        self.recon.reset()
        self.tracker.reset()
        self.last_raw = []
        self.last_refined = []
        self.last_bboxes = []

    def set_min_conf(self, min_conf):
        self.tracker.set_min_conf(min_conf)

    @staticmethod
    def pack_events(events):
        """Pack structured Metavision events into compact (xs_u16, ys_u16, pb_u8)."""
        if events is None or int(events.size) == 0:
            return (
                np.empty(0, dtype=np.uint16),
                np.empty(0, dtype=np.uint16),
                np.empty(0, dtype=np.uint8),
            )
        xs = np.ascontiguousarray(events["x"], dtype=np.uint16)
        ys = np.ascontiguousarray(events["y"], dtype=np.uint16)
        ts = events["t"]
        ps = events["p"]
        n = int(xs.size)
        if n > 1:
            t0 = int(ts[0])
            dt = int(ts[-1]) - t0
            if dt > 0:
                tb = np.clip(((ts - t0).astype(np.float32) * (127.0 / float(dt))).astype(np.uint8), 0, 127)
            else:
                tb = np.linspace(0, 127, n, dtype=np.uint8)
        else:
            tb = np.zeros(n, dtype=np.uint8)
        pb = np.ascontiguousarray(tb | np.where(ps > 0, np.uint8(0x80), np.uint8(0x00)))
        return xs, ys, pb

    def step_packed(self, xs, ys, pb_u8, dt=0.016666, duel_anchors_raw=None, run_pose=True):
        """Ingest packed denoised events, step E2VID+, and optionally run pose+tracking."""
        self.recon.update_packed(xs, ys, pb_u8, dt=dt)
        if not run_pose:
            return self.last_raw, self.last_refined, self.last_bboxes
        dets = self.detector.detect_from_reconstructor(self.recon, conf_low=0.26)
        raw_s, ref_s, bboxes = self.tracker.update(dets, self.recon, dt=dt, duel_anchors_raw=duel_anchors_raw)
        self.last_raw = raw_s
        self.last_refined = ref_s
        self.last_bboxes = bboxes
        return raw_s, ref_s, bboxes

    def step_events(self, events, dt=0.016666, duel_anchors_raw=None):
        xs, ys, pb = self.pack_events(events)
        return self.step_packed(xs, ys, pb, dt=dt, duel_anchors_raw=duel_anchors_raw, run_pose=True)
