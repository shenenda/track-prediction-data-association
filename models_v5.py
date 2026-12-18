"""v5.1 正式对比与协方差结构对照模型库 + 场景生成器：
1) 基线与外部对比：
   - LSTMNet           : 普通 2 层 LSTM 基线（MSE + 常值经验协方差）
   - InforMTP2DOrigNet : Zhao et al. 2026 忠实二维无多普勒版（Pd=1.0 满检训练，纯 2 维增量，无漏检建模）
   - GRUDNet           : Che et al. 2018 漏检感知网络（输入/隐状态指数衰减门，无 P_(k|k) 物理底座）
2) 三种协方差结构严格同预算对照（共享 23 维体坐标系特征 + 快慢双路径 + 等效加速度均值头）：
   - DirectFullNet     : M5 直接全秩 Cholesky 协方差（无物理递推底座）
   - PhysAddNet        : M6 经典物理底座加性增量 F P_(k|k) F^T + Q_net（单调非减 >= F P F^T）
   - PhysCalibNet      : 本文-GRU-Calib 物理底座 + 自适应协方差重校准 F (D_θ P_(k|k) D_θ) F^T + Q_net（打破单向扩门死锁）
3) 骨干对照（与 PhysCalibNet 完全同预算、同参数量级）：
   - PhysMambaCalibNet : 本文-Mamba-Calib（物理新息/漏检调制选择性状态空间 S6 + 自适应校准物理底座）
4) 场景生成器：
   - S1_compact : 紧凑局部 15×15 km 双目标强机动（平滑滚转过渡 + 2 帧块状漏检，直观可视化展示）
   - S1_stress  : 沿用 v4 的 100×100 km 六目标强机动压力测试（保证与 v4 严格同口径衔接）
   - S2 / S3    : 沿用前期实验的 160 m 三机编队与 ±20° 交叉后机动
"""
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from common import *
from methods import (
    DEVICE, D_IN, D_FAST, D_SCALE, W_H, A_MAX_NET,
    step_feat_torch, _corr_cholesky_4, pda_update, finalize, sym,
    KFMethod, IMMMethod, kf_Q, init_from_meas, save_pt, load_pt,
)


def _init_cwna_cov_head(head_linear, diag_bias=-1.6):
    """按 CWNA 物理流形初始化满秩 Cholesky 协方差头，初始位置-速度相关系数约 +0.86。"""
    nn.init.normal_(head_linear.weight, 0.0, 0.02)
    nn.init.zeros_(head_linear.bias)
    with torch.no_grad():
        b = head_linear.bias.view(H, 10)
        b[:, :4] = diag_bias
        b[:, 4 + 1] = 0.45  # (p_par, v_par)
        b[:, 4 + 4] = 0.45  # (p_perp, v_perp)


def _init_calib_scale_head(head_linear, smin=0.60, smax=1.00):
    """初始化收缩型自适应后验协方差校准对角门控 D_θ ∈ [0.60, 1.00]^4，
    初始输出约 0.96（接近 I_4），严格满足 D_θ ⪯ I_4 以杜绝乘性扩门正反馈发散，
    同时保留对过膨 JPDA 展布后验协方差的自适应衰减能力。"""
    nn.init.zeros_(head_linear.weight)
    s0 = min(smax - 0.04, 0.96)
    b0 = math.log((s0 - smin) / (smax - s0))
    nn.init.constant_(head_linear.bias, b0)


class _PhysHeadMixin:
    """共享的 CV 基准推演、等效加速度积分均值解码与三类协方差解码（直接全秩 / 加性物理底座 / 自适应校准物理底座）。"""

    CALIB_SMIN = 0.60
    CALIB_SMAX = 1.00

    def _init_phys_buffers(self):
        self.register_buffer("FT", torch.tensor(F1, dtype=torch.float32))
        self.register_buffer("GT", torch.tensor(G1, dtype=torch.float32))
        self.register_buffer("Q_mse", torch.tensor(kf_Q(8.0), dtype=torch.float32))
        self.register_buffer("smin_full", torch.tensor([0.3, 0.3, 0.2, 0.2], dtype=torch.float32))
        self.register_buffer("smax_full", torch.tensor([25.0, 25.0, 24.0, 24.0], dtype=torch.float32))
        self.register_buffer("smin_nb", torch.tensor([3.0, 3.0, 1.5, 1.5], dtype=torch.float32))
        smax_nb = np.array([
            [180.0 * (1.0 + 0.55 * h), 180.0 * (1.0 + 0.55 * h),
             32.0 * (1.0 + 0.40 * h), 32.0 * (1.0 + 0.40 * h)]
            for h in range(1, H + 1)
        ], dtype=np.float32)
        self.register_buffer("smax_nb", torch.tensor(smax_nb, dtype=torch.float32))

    def _cv_base(self, xk):
        x_cur = xk
        xbs = []
        for _ in range(H):
            x_cur = x_cur @ self.FT.T
            xbs.append(x_cur)
        return torch.stack(xbs, 1)

    def _decode_accel_mean(self, z_m, xk, T4):
        N = xk.shape[0]
        xb = self._cv_base(xk)
        a = A_MAX_NET * torch.tanh(self.mean_head(z_m).view(N, H, 2))
        d_cur = torch.zeros(N, 4, device=xk.device, dtype=xk.dtype)
        devs = []
        for h in range(H):
            d_cur = d_cur @ self.FT.T + a[:, h] @ self.GT.T
            devs.append(d_cur)
        dev_all = torch.stack(devs, 1)
        return xb + (T4[:, None] @ dev_all.unsqueeze(-1)).squeeze(-1)

    def _decode_direct_full_cov(self, z_c, T4):
        N = T4.shape[0]
        T4T = T4.transpose(-1, -2)
        v = self.cov_head(z_c).view(N, H, 10)
        sd = self.smin_nb[None, None] + (self.smax_nb[None] - self.smin_nb[None, None]) * torch.sigmoid(v[..., :4])
        Lt = _corr_cholesky_4(v[..., 4:])
        Lq = sd.unsqueeze(-1) * Lt
        P_loc = Lq @ Lq.transpose(-1, -2)
        P_loc = 0.5 * (P_loc + P_loc.transpose(-1, -2))
        Ps = T4[:, None] @ P_loc @ T4T[:, None]
        return 0.5 * (Ps + Ps.transpose(-1, -2))

    def _decode_phys_add_cov(self, z_c, Pk, T4):
        """经典加性物理底座：P_h = F P_(h-1) F^T + Q_net（单调非减 >= F P_(k|k) F^T）。"""
        N = Pk.shape[0]
        T4T = T4.transpose(-1, -2)
        Pk_loc = T4T @ Pk @ T4
        v = self.cov_head(z_c).view(N, H, 10)
        sd = self.smin_full[None, None] + (self.smax_full[None, None] - self.smin_full[None, None]) * torch.sigmoid(v[..., :4])
        Lt = _corr_cholesky_4(v[..., 4:])
        Lq = sd.unsqueeze(-1) * Lt
        Qn = Lq @ Lq.transpose(-1, -2)
        P_cur = Pk_loc
        Ps_l = []
        for h in range(H):
            P_cur = self.FT @ P_cur @ self.FT.T + Qn[:, h]
            Ps_l.append(0.5 * (P_cur + P_cur.transpose(-1, -2)))
        P_loc = torch.stack(Ps_l, 1)
        Ps = T4[:, None] @ P_loc @ T4T[:, None]
        return 0.5 * (Ps + Ps.transpose(-1, -2))

    def _decode_phys_calib_cov(self, z_c, Pk, T4):
        """自适应重校准物理底座：
        先在体坐标系对上一帧后验协方差施加有界保正定合同变换 P_tilde = D_θ P_(k|k)^loc D_θ
        （其中 D_θ = diag(s) ∈ [0.55, 1.35]^4，初始为 I_4），再按 F P F^T + Q_net 递推。
        既完整继承物理不确定度传播结构，又打破“只能单向放大、无法衰减过膨展布项”的结构约束。"""
        N = Pk.shape[0]
        T4T = T4.transpose(-1, -2)
        Pk_loc = T4T @ Pk @ T4
        s = self.CALIB_SMIN + (self.CALIB_SMAX - self.CALIB_SMIN) * torch.sigmoid(self.scale_head(z_c))  # [N, 4]
        P_cal = (s.unsqueeze(-1) * Pk_loc) * s.unsqueeze(-2)
        P_cal = 0.5 * (P_cal + P_cal.transpose(-1, -2))

        v = self.cov_head(z_c).view(N, H, 10)
        sd = self.smin_full[None, None] + (self.smax_full[None, None] - self.smin_full[None, None]) * torch.sigmoid(v[..., :4])
        Lt = _corr_cholesky_4(v[..., 4:])
        Lq = sd.unsqueeze(-1) * Lt
        Qn = Lq @ Lq.transpose(-1, -2)
        P_cur = P_cal
        Ps_l = []
        for h in range(H):
            P_cur = self.FT @ P_cur @ self.FT.T + Qn[:, h]
            Ps_l.append(0.5 * (P_cur + P_cur.transpose(-1, -2)))
        P_loc = torch.stack(Ps_l, 1)
        Ps = T4[:, None] @ P_loc @ T4T[:, None]
        return 0.5 * (Ps + Ps.transpose(-1, -2))


# ---------------- 1. LSTM 基础预测网络（MSE + 常值经验协方差） ----------------
class LSTMNet(nn.Module, _PhysHeadMixin):
    def __init__(self, d=128, nlayers=2):
        super().__init__()
        self.kind = "lstm"
        self.d = d
        self.nlayers = nlayers
        self.use_nll = False
        self.in_proj = nn.Sequential(nn.Linear(10, d), nn.LayerNorm(d), nn.SiLU())
        self.lstm = nn.LSTM(d, d, num_layers=nlayers, batch_first=True)
        self.mean_head = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, H * 4))
        nn.init.zeros_(self.mean_head[-1].weight)
        nn.init.zeros_(self.mean_head[-1].bias)
        self._init_phys_buffers()
        self.register_buffer("dscale_t", torch.tensor(D_SCALE, dtype=torch.float32))

    def init_hidden(self, N, device):
        return (
            torch.zeros(self.nlayers, N, self.d, device=device),
            torch.zeros(self.nlayers, N, self.d, device=device),
        )

    def detach_hidden(self, st):
        return (st[0].detach(), st[1].detach())

    def warmup_step(self, f, u_fast, st):
        _, st_new = self.lstm(self.in_proj(f[:, :10]).unsqueeze(1), st)
        return st_new

    def step(self, f, u_fast, st, xk, Pk, T4, const_cov_loc=None):
        N = xk.shape[0]
        out, st_new = self.lstm(self.in_proj(f[:, :10]).unsqueeze(1), st)
        h = out[:, 0]
        xb = self._cv_base(xk)
        dev_all = self.mean_head(h).view(N, H, 4) * self.dscale_t[None]
        xs = xb + (T4[:, None] @ dev_all.unsqueeze(-1)).squeeze(-1)

        T4T = T4.transpose(-1, -2)
        if const_cov_loc is not None:
            P_loc = const_cov_loc.unsqueeze(0).expand(N, -1, -1, -1)
        else:
            P_cur = T4T @ Pk @ T4
            Ps_l = []
            for _ in range(H):
                P_cur = self.FT @ P_cur @ self.FT.T + self.Q_mse[None]
                Ps_l.append(0.5 * (P_cur + P_cur.transpose(-1, -2)))
            P_loc = torch.stack(Ps_l, 1)
        Ps = T4[:, None] @ P_loc @ T4T[:, None]
        Ps = 0.5 * (Ps + Ps.transpose(-1, -2))
        return xs, Ps, st_new


# ---------------- 2. GRU-D 漏检感知预测网络（Che et al., Scientific Reports 2018） ----------------
class _GRUDCell(nn.Module):
    def __init__(self, in_dim, hid_dim):
        super().__init__()
        self.decay_h = nn.Linear(1, hid_dim)
        nn.init.uniform_(self.decay_h.weight, 0.05, 0.35)
        nn.init.zeros_(self.decay_h.bias)
        self.cell = nn.GRUCell(in_dim, hid_dim)

    def forward(self, x, h_prev, dtau):
        gamma_h = torch.exp(-F.relu(self.decay_h(dtau)))
        return self.cell(x, gamma_h * h_prev)


class GRUDNet(nn.Module, _PhysHeadMixin):
    """经典时间衰减门漏检感知网络：输入 13 维体坐标系特征（不含 P_(k|k)），输出 1~5 步均值与直接全秩协方差。"""

    def __init__(self, d=128, nlayers=2):
        super().__init__()
        self.kind = "grud"
        self.d = d
        self.nlayers = nlayers
        self.use_nll = True
        self.d_in_grud = 13
        self.decay_x = nn.Linear(1, self.d_in_grud)
        nn.init.uniform_(self.decay_x.weight, 0.05, 0.35)
        nn.init.zeros_(self.decay_x.bias)
        self.x_mean = nn.Parameter(torch.zeros(1, self.d_in_grud))
        self.in_proj = nn.Sequential(nn.Linear(self.d_in_grud + 2, d), nn.LayerNorm(d), nn.SiLU())
        self.cells = nn.ModuleList([_GRUDCell(d, d) for _ in range(nlayers)])
        self.mean_head = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, H * 2))
        nn.init.zeros_(self.mean_head[-1].weight)
        nn.init.zeros_(self.mean_head[-1].bias)
        self.cov_head = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, H * 10))
        _init_cwna_cov_head(self.cov_head[-1], diag_bias=-0.7)
        self._init_phys_buffers()

    def init_hidden(self, N, device):
        return ([torch.zeros(N, self.d, device=device) for _ in range(self.nlayers)],
                torch.zeros(N, self.d_in_grud, device=device))

    def detach_hidden(self, st):
        return ([h.detach() for h in st[0]], st[1].detach())

    def _recur(self, f, st):
        hs, x_last = st
        x_raw = f[:, :self.d_in_grud]
        m_obs = (f[:, 8:9] > 0.5).float()
        dtau = f[:, 9:10] * TAU_MAX
        gamma_x = torch.exp(-F.relu(self.decay_x(dtau)))
        x_tilde = m_obs * x_raw + (1.0 - m_obs) * (gamma_x * x_last + (1.0 - gamma_x) * self.x_mean)
        x_last_new = m_obs * x_raw + (1.0 - m_obs) * x_last
        inp = self.in_proj(torch.cat([x_tilde, m_obs, f[:, 9:10]], dim=-1))
        hs_new = []
        cur = inp
        for cell, h_prev in zip(self.cells, hs):
            cur = cell(cur, h_prev, dtau)
            hs_new.append(cur)
        return cur, (hs_new, x_last_new)

    def warmup_step(self, f, u_fast, st):
        _, st_new = self._recur(f, st)
        return st_new

    def step(self, f, u_fast, st, xk, Pk, T4, const_cov_loc=None):
        h, st_new = self._recur(f, st)
        xs = self._decode_accel_mean(h, xk, T4)
        Ps = self._decode_direct_full_cov(h, T4)
        return xs, Ps, st_new


# ---------------- 3. 双路径 GRU 家族：严格对照 Direct-Full (M5) / Phys-Add (M6) / Phys-Calib ----------------
class DualPathGRUNet(nn.Module, _PhysHeadMixin):
    """共享完全一致的 23 维体坐标系输入、快慢双路径 GRU 骨干与等效加速度均值头，仅切换协方差解码模式：
    - cov_mode='direct_full' : 直接全秩 Cholesky 协方差（M5）
    - cov_mode='phys_add'    : 经典加性物理底座 F P F^T + Q_net（M6）
    - cov_mode='phys_calib'  : 自适应重校准物理底座 F (D_θ P D_θ) F^T + Q_net（本文新方案）
    """

    def __init__(self, cov_mode="phys_calib", d=128, nlayers=2,
                 use_p_input=True, use_fast_path=True, kind_name=None):
        super().__init__()
        assert cov_mode in ("direct_full", "phys_add", "phys_calib")
        self.kind = kind_name or cov_mode
        self.cov_mode = cov_mode
        self.d = d
        self.nlayers = nlayers
        self.use_nll = True
        self.use_p_input = bool(use_p_input)
        self.use_fast_path = bool(use_fast_path)
        self.in_dim = D_IN if self.use_p_input else 13
        self.in_proj = nn.Sequential(nn.Linear(self.in_dim, d), nn.LayerNorm(d), nn.SiLU())
        self.gru = nn.GRU(d, d, num_layers=nlayers, batch_first=True)
        if self.use_fast_path:
            self.fast_mean = nn.Sequential(nn.Linear(D_FAST, 48), nn.SiLU(), nn.Linear(48, 32), nn.SiLU())
            self.fast_cov = nn.Sequential(nn.Linear(D_FAST, 48), nn.SiLU(), nn.Linear(48, 32), nn.SiLU())
            head_in = d + 32
        else:
            self.fast_mean = None
            self.fast_cov = None
            head_in = d
        self.mean_head = nn.Sequential(nn.Linear(head_in, d), nn.SiLU(), nn.Linear(d, H * 2))
        nn.init.zeros_(self.mean_head[-1].weight)
        nn.init.zeros_(self.mean_head[-1].bias)
        self.cov_head = nn.Sequential(nn.Linear(head_in, d), nn.SiLU(), nn.Linear(d, H * 10))
        _init_cwna_cov_head(self.cov_head[-1], diag_bias=-0.7 if cov_mode == "direct_full" else -1.6)
        if cov_mode == "phys_calib":
            self.scale_head = nn.Sequential(nn.Linear(head_in, 64), nn.SiLU(), nn.Linear(64, 4))
            _init_calib_scale_head(self.scale_head[-1], self.CALIB_SMIN, self.CALIB_SMAX)
        self._init_phys_buffers()

    def init_hidden(self, N, device):
        return torch.zeros(self.nlayers, N, self.d, device=device)

    def detach_hidden(self, st):
        return st.detach()

    def _sel_in(self, f):
        return f if self.use_p_input else f[:, :13]

    def warmup_step(self, f, u_fast, st):
        _, st_new = self.gru(self.in_proj(self._sel_in(f)).unsqueeze(1), st)
        return st_new

    def step(self, f, u_fast, st, xk, Pk, T4, const_cov_loc=None):
        out, st_new = self.gru(self.in_proj(self._sel_in(f)).unsqueeze(1), st)
        h = out[:, 0]
        if self.use_fast_path:
            z_m = torch.cat([h, self.fast_mean(u_fast)], dim=-1)
            z_c = torch.cat([h, self.fast_cov(u_fast)], dim=-1)
        else:
            z_m, z_c = h, h
        xs = self._decode_accel_mean(z_m, xk, T4)
        if self.cov_mode == "direct_full":
            Ps = self._decode_direct_full_cov(z_c, T4)
        elif self.cov_mode == "phys_add":
            Ps = self._decode_phys_add_cov(z_c, Pk, T4)
        else:
            Ps = self._decode_phys_calib_cov(z_c, Pk, T4)
        return xs, Ps, st_new


# ---------------- 4. 本文-Mamba-Calib 骨干（物理新息/漏检调制选择性状态空间 S6 + 自适应校准物理底座） ----------------
class CausalMambaBlock(nn.Module):
    def __init__(self, d_model=128, d_inner=192, d_state=16, d_conv=4, dt_rank=16, d_mod=D_FAST):
        super().__init__()
        self.d_model = d_model
        self.d_inner = d_inner
        self.d_state = d_state
        self.d_conv = d_conv

        self.norm = nn.LayerNorm(d_model)
        self.in_proj = nn.Linear(d_model, 2 * d_inner)
        self.conv_weight = nn.Parameter(torch.randn(d_inner, d_conv) * (1.0 / math.sqrt(d_conv)))
        self.conv_bias = nn.Parameter(torch.zeros(d_inner))

        self.dt_in = nn.Linear(d_inner + d_mod, dt_rank)
        self.dt_proj = nn.Linear(dt_rank, d_inner)
        with torch.no_grad():
            dt_init = torch.exp(torch.linspace(math.log(0.02), math.log(0.35), d_inner))
            inv_sp = dt_init + torch.log(-torch.expm1(-dt_init))
            self.dt_proj.bias.copy_(inv_sp)
            nn.init.normal_(self.dt_proj.weight, 0.0, 0.02)

        self.B_proj = nn.Linear(d_inner, d_state, bias=False)
        self.C_proj = nn.Linear(d_inner, d_state, bias=False)
        A = torch.arange(1, d_state + 1, dtype=torch.float32).unsqueeze(0).expand(d_inner, -1).contiguous()
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(d_inner))
        self.out_proj = nn.Linear(d_inner, d_model)

    def init_state(self, N, device):
        return (torch.zeros(N, self.d_inner, self.d_conv - 1, device=device),
                torch.zeros(N, self.d_inner, self.d_state, device=device))

    def detach_state(self, st):
        return (st[0].detach(), st[1].detach())

    def forward_step(self, h_in, u_fast, st):
        conv_st, ssm_st = st
        x_b, z_g = self.in_proj(self.norm(h_in)).chunk(2, dim=-1)
        x_win = torch.cat([conv_st, x_b.unsqueeze(-1)], dim=-1)
        x_c = F.silu((x_win * self.conv_weight.unsqueeze(0)).sum(dim=-1) + self.conv_bias.unsqueeze(0))
        conv_st_new = x_win[:, :, 1:]

        dt_feat = F.silu(self.dt_in(torch.cat([x_c, u_fast], dim=-1)))
        delta = torch.clamp(F.softplus(self.dt_proj(dt_feat)), min=1e-4, max=4.0)
        B_k = self.B_proj(x_c)
        C_k = self.C_proj(x_c)

        A = -torch.exp(self.A_log.clamp(min=-4.0, max=4.0))
        dA = torch.exp(delta.unsqueeze(-1) * A.unsqueeze(0))
        dB_x = (delta * x_c).unsqueeze(-1) * B_k.unsqueeze(1)
        ssm_st_new = dA * ssm_st + dB_x
        y = (ssm_st_new * C_k.unsqueeze(1)).sum(dim=-1) + self.D.unsqueeze(0) * x_c
        h_out = h_in + self.out_proj(y * F.silu(z_g))
        return h_out, (conv_st_new, ssm_st_new)


class PhysMambaCalibNet(nn.Module, _PhysHeadMixin):
    """物理引导选择性状态空间 Mamba 骨干 + 自适应重校准物理底座（与 Phys-GRU-Calib 参数量级严格对齐）。"""

    def __init__(self, d=128, nlayers=2, d_inner=192, d_state=16):
        super().__init__()
        self.kind = "mamba_calib"
        self.d = d
        self.nlayers = nlayers
        self.use_nll = True
        self.in_proj = nn.Sequential(nn.Linear(D_IN, d), nn.LayerNorm(d), nn.SiLU())
        self.blocks = nn.ModuleList([
            CausalMambaBlock(d_model=d, d_inner=d_inner, d_state=d_state, d_conv=4, dt_rank=16, d_mod=D_FAST)
            for _ in range(nlayers)
        ])
        self.out_norm = nn.LayerNorm(d)
        self.fast_mean = nn.Sequential(nn.Linear(D_FAST, 48), nn.SiLU(), nn.Linear(48, 32), nn.SiLU())
        self.fast_cov = nn.Sequential(nn.Linear(D_FAST, 48), nn.SiLU(), nn.Linear(48, 32), nn.SiLU())
        self.mean_head = nn.Sequential(nn.Linear(d + 32, d), nn.SiLU(), nn.Linear(d, H * 2))
        nn.init.zeros_(self.mean_head[-1].weight)
        nn.init.zeros_(self.mean_head[-1].bias)
        self.cov_head = nn.Sequential(nn.Linear(d + 32, d), nn.SiLU(), nn.Linear(d, H * 10))
        _init_cwna_cov_head(self.cov_head[-1], diag_bias=-1.6)
        self.scale_head = nn.Sequential(nn.Linear(d + 32, 64), nn.SiLU(), nn.Linear(64, 4))
        _init_calib_scale_head(self.scale_head[-1], self.CALIB_SMIN, self.CALIB_SMAX)
        self._init_phys_buffers()

    def init_hidden(self, N, device):
        return [blk.init_state(N, device) for blk in self.blocks]

    def detach_hidden(self, st):
        return [blk.detach_state(s) for blk, s in zip(self.blocks, st)]

    def _recur(self, f, u_fast, st):
        h = self.in_proj(f)
        st_new = []
        for blk, s in zip(self.blocks, st):
            h, s_n = blk.forward_step(h, u_fast, s)
            st_new.append(s_n)
        return self.out_norm(h), st_new

    def warmup_step(self, f, u_fast, st):
        _, st_new = self._recur(f, u_fast, st)
        return st_new

    def step(self, f, u_fast, st, xk, Pk, T4, const_cov_loc=None):
        h, st_new = self._recur(f, u_fast, st)
        z_m = torch.cat([h, self.fast_mean(u_fast)], dim=-1)
        z_c = torch.cat([h, self.fast_cov(u_fast)], dim=-1)
        xs = self._decode_accel_mean(z_m, xk, T4)
        Ps = self._decode_phys_calib_cov(z_c, Pk, T4)
        return xs, Ps, st_new


def build_recurrent_model(kind, d=128, nlayers=2):
    if kind == "lstm":
        return LSTMNet(d=d, nlayers=nlayers)
    if kind == "grud":
        return GRUDNet(d=d, nlayers=nlayers)
    if kind in ("direct_full", "phys_add", "phys_calib"):
        return DualPathGRUNet(cov_mode=kind, d=d, nlayers=nlayers)
    if kind in ("direct_full_nop", "phys_add_nop"):
        return DualPathGRUNet(cov_mode=kind[:-4], d=d, nlayers=nlayers,
                              use_p_input=False, use_fast_path=True, kind_name=kind)
    if kind in ("direct_full_nofast", "phys_add_nofast"):
        return DualPathGRUNet(cov_mode=kind[:-7], d=d, nlayers=nlayers,
                              use_p_input=True, use_fast_path=False, kind_name=kind)
    if kind == "mamba_calib":
        return PhysMambaCalibNet(d=d, nlayers=nlayers, d_inner=192, d_state=16)
    raise ValueError(f"Unknown model kind: {kind}")


# ---------------- 统一递归封装接口 ----------------
class UnifiedNNMethod:
    def __init__(self, kind, model, const_cov=None, name=None, device=None):
        self.kind = kind
        self.device = device or DEVICE
        self.model = model.to(self.device).eval()
        self.const_cov_t = torch.tensor(const_cov, device=self.device, dtype=torch.float32) if const_cov is not None else None
        self.name = name or kind

    @torch.no_grad()
    def init_state(self, st):
        N = st["x"].shape[0]
        dev = self.device
        hid = self.model.init_hidden(N, dev)
        b0 = LMAX - LMIN
        x_prev = torch.from_numpy(np.concatenate([st["bpos"][:, b0], st["bvel"][:, b0]], 1)).float().to(dev)
        psi_prev = torch.atan2(x_prev[:, 3], x_prev[:, 2])
        ones = torch.ones(N, device=dev)
        zeros = torch.zeros(N, device=dev)
        for j in range(1, LMIN):
            b = b0 + j
            x_cur = torch.from_numpy(np.concatenate([st["bpos"][:, b], st["bvel"][:, b]], 1)).float().to(dev)
            P_cur = torch.from_numpy(st["bP"][:, b]).float().to(dev)
            nu_cur = torch.from_numpy(st["binn"][:, b]).float().to(dev)
            R_cur = torch.from_numpy(st["bR"][:, b]).float().to(dev)
            S_cur = P_cur[:, :2, :2] + R_cur
            f, u_fast, T4, psi_cur = step_feat_torch(
                x_cur, x_prev, psi_prev, nu_cur, S_cur, ones, zeros, R_cur, P_cur)
            if j < LMIN - 1:
                hid = self.model.warmup_step(f, u_fast, hid)
            x_prev, psi_prev = x_cur, psi_cur
        st["hid"] = hid
        st["last_f"] = f
        st["last_u"] = u_fast
        st["last_T4"] = T4
        st["last_psi"] = psi_cur
        st["prev_x"] = x_cur

    @torch.no_grad()
    def predict(self, st, Hs=H):
        dev = self.device
        x_t = torch.from_numpy(st["x"]).float().to(dev)
        P_t = torch.from_numpy(st["P"]).float().to(dev)
        xs, Ps, hid_new = self.model.step(st["last_f"], st["last_u"], st["hid"], x_t, P_t, st["last_T4"], self.const_cov_t)
        st["_hid_next"] = hid_new
        xs_np = xs[:, :Hs].cpu().double().numpy()
        Ps_np = Ps[:, :Hs].cpu().double().numpy()
        eps = np.diag([0.25, 0.25, 0.01, 0.01])
        return xs_np, sym(Ps_np) + eps

    @torch.no_grad()
    def update(self, st, xh, Ph, Z, B, B0, valid, lam, pd):
        R = meas_cov(xh[:, :2])
        x, P, nu, S = pda_update(xh, Ph, R, Z, B, B0)
        finalize(st, x, P, nu, S, B0, R)
        dev = self.device
        x_t = torch.from_numpy(x).float().to(dev)
        P_t = torch.from_numpy(P).float().to(dev)
        nu_t = torch.from_numpy(nu).float().to(dev)
        S_t = torch.from_numpy(S).float().to(dev)
        R_t = torch.from_numpy(R).float().to(dev)
        c_t = torch.from_numpy(1.0 - B0).float().to(dev)
        dt_t = torch.from_numpy(st["dtau"]).float().to(dev)
        f, u_fast, T4, psi = step_feat_torch(x_t, st["prev_x"], st["last_psi"], nu_t, S_t, c_t, dt_t, R_t, P_t)
        st["hid"] = st["_hid_next"]
        st["last_f"] = f
        st["last_u"] = u_fast
        st["last_T4"] = T4
        st["last_psi"] = psi
        st["prev_x"] = x_t


# ---------------- 5. InforMTP-2D（忠实复现 Zhao et al. 2026 Ablation 2：纯 2 维增量，Pd=1.0） ----------------
class InforMTP2DOrigNet(nn.Module):
    def __init__(self, seq_len=LMAX - 1, pred_len=H, d_model=128, nhead=4, d_ff=256, dropout=0.05):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.inp = nn.Linear(2, d_model)
        self.pos_enc = nn.Parameter(torch.randn(1, seq_len, d_model) * 0.02)
        self.enc1 = nn.TransformerEncoderLayer(d_model, nhead, d_ff, dropout, activation="gelu", batch_first=True)
        self.distill = nn.Sequential(
            nn.Conv1d(d_model, d_model, kernel_size=3, padding=1),
            nn.BatchNorm1d(d_model),
            nn.ELU(),
            nn.MaxPool1d(kernel_size=2, stride=2, ceil_mode=True),
        )
        self.enc2 = nn.TransformerEncoderLayer(d_model, nhead, d_ff, dropout, activation="gelu", batch_first=True)
        self.dec_q = nn.Parameter(torch.randn(1, pred_len, d_model) * 0.02)
        self.dec = nn.TransformerDecoderLayer(d_model, nhead, d_ff, dropout, activation="gelu", batch_first=True)
        self.out = nn.Linear(d_model, 2)

    def forward(self, x_seq):
        h = self.inp(x_seq) + self.pos_enc
        h = self.enc1(h)
        hd = self.distill(h.transpose(1, 2)).transpose(1, 2)
        mem = self.enc2(hd)
        q = self.dec_q.expand(x_seq.size(0), -1, -1) + mem[:, -1:, :]
        return self.out(self.dec(q, mem))


class InforMTP2DOrigMethod:
    def __init__(self, model, const_cov=None, name="InforMTP-2D", device=None):
        self.device = device or DEVICE
        self.model = model.to(self.device).eval()
        self.const_cov = const_cov
        self.name = name

    def init_state(self, st):
        pass

    @torch.no_grad()
    def predict(self, st, Hs=H):
        N = st["x"].shape[0]
        bpos, bval = st["bpos"], st["bval"]
        dp = (bpos[:, 1:] - bpos[:, :-1]) / (VMAX * T)
        msk = (bval[:, 1:] & bval[:, :-1]).astype(np.float32)
        seq = (dp * msk[..., None]).astype(np.float32)
        out_inc = self.model(torch.from_numpy(seq).to(self.device)).cpu().double().numpy() * (VMAX * T)

        p_cur = st["x"][:, :2]
        xs = np.zeros((N, Hs, 4))
        for h in range(Hs):
            p_next = p_cur + out_inc[:, h]
            xs[:, h, :2] = p_next
            xs[:, h, 2:] = out_inc[:, h] / T
            p_cur = p_next

        if self.const_cov is not None:
            v = st["x"][:, 2:]
            psi = np.arctan2(v[:, 1], v[:, 0])
            c, s = np.cos(psi), np.sin(psi)
            T4 = np.zeros((N, 4, 4))
            T4[:, 0, 0] = T4[:, 1, 1] = T4[:, 2, 2] = T4[:, 3, 3] = c
            T4[:, 0, 1] = T4[:, 2, 3] = -s
            T4[:, 1, 0] = T4[:, 3, 2] = s
            Ps = T4[:, None] @ self.const_cov[None, :Hs] @ np.swapaxes(T4, 1, 2)[:, None]
        else:
            P = st["P"]
            Q = kf_Q(8.0)
            Ps = np.zeros((N, Hs, 4, 4))
            for h in range(Hs):
                P = sym(F1 @ P @ F1.T + Q)
                Ps[:, h] = P
        eps = np.diag([0.25, 0.25, 0.01, 0.01])
        return xs, sym(Ps) + eps

    def update(self, st, xh, Ph, Z, B, B0, valid, lam, pd):
        x_kf = st["x"] @ F1.T
        P_kf = sym(F1 @ st["P"] @ F1.T + kf_Q(12.0))
        R = meas_cov(x_kf[:, :2])
        x, P, nu, S = pda_update(x_kf, P_kf, R, Z, B, B0)
        finalize(st, x, P, nu, S, B0, R)


# ---------------- 6. 场景生成器（紧凑 S1 展示 + 原 v4 S1 压力测试 + S2 编队 + S3 交叉） ----------------
def scenario_targets_v5(kind, rng, pd=0.9, d_par=160.0, nform=3, v_form=280.0, angle=20.0, ncross=3):
    if kind == "S1_stress":
        return scenario_targets("S1", rng, pd=pd)
    if kind in ("S2", "S3"):
        return scenario_targets(kind, rng, pd=pd, d_par=d_par, nform=nform, v_form=v_form, angle=angle, ncross=ncross)
    if kind != "S1_compact":
        raise ValueError(kind)

    n = 75
    while True:
        R0 = float(rng.uniform(44e3, 58e3))
        th0 = float(np.deg2rad(rng.uniform(32.0, 58.0)))
        xc, yc = R0 * np.cos(th0), R0 * np.sin(th0)
        psi0 = float(rng.uniform(-np.pi, np.pi))
        sgn1 = float(rng.choice([-1.0, 1.0]))
        sgn2 = -sgn1

        sp1 = float(rng.uniform(260.0, 315.0))
        sp2 = float(rng.uniform(240.0, 295.0))
        p0_loc = np.array([[-6500.0, -2400.0], [-6200.0, +2400.0]], dtype=float)
        v0_loc = np.array([[sp1, 0.0], [sp2, 0.0]], dtype=float)

        at = np.zeros((2, n))
        an = np.zeros((2, n))
        a1_l = sgn1 * float(rng.uniform(14.0, 17.5))
        a1_r = -sgn1 * float(rng.uniform(15.0, 18.5))
        an[0, 14:27] = a1_l
        an[0, 27:30] = np.linspace(a1_l, a1_r, 5)[1:-1]
        an[0, 30:46] = a1_r
        at[0, 48:61] = float(rng.uniform(3.5, 5.5))
        an[0, 48:61] = sgn1 * float(rng.uniform(10.0, 13.5))

        an[1, 15:31] = sgn2 * float(rng.uniform(14.5, 18.0))
        at[1, 15:31] = -float(rng.uniform(2.0, 3.5))
        tt = np.arange(26) * T
        an[1, 34:60] = sgn2 * float(rng.uniform(13.5, 17.0)) * np.sin(2.0 * np.pi * tt / 22.0)

        X_loc, amag = integrate(p0_loc, v0_loc, at, an, rng, sig_w=0.15)
        min_sep = float(np.linalg.norm(X_loc[0, :, :2] - X_loc[1, :, :2], axis=-1).min())
        if min_sep < 1200.0:
            continue
        cp, sp = np.cos(psi0), np.sin(psi0)
        R2 = np.array([[cp, -sp], [sp, cp]])
        X = np.zeros_like(X_loc)
        X[..., :2] = X_loc[..., :2] @ R2.T + np.array([xc, yc])
        X[..., 2:] = X_loc[..., 2:] @ R2.T
        pts = X[..., :2].reshape(-1, 2)
        r = np.hypot(pts[:, 0], pts[:, 1])
        span = pts.max(0) - pts.min(0)
        if pts.min() < 5e3 or pts.max() > REGION - 5e3 or r.min() < 25e3 or r.max() > 75e3 or span.max() > 24e3:
            continue

        det = rng.random((2, n)) < pd
        det[:, :LMIN] = True
        m1 = int(rng.integers(35, 42))
        m2 = int(rng.integers(44, 52))
        det[0, m1:m1 + 2] = False
        det[1, m2:m2 + 2] = False
        Z = measure(X[..., :2], rng)
        return dict(X=X, Z=Z, det=det, amag=amag, miss_wins=[(m1, m1 + 1), (m2, m2 + 1)])
