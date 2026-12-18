"""航迹状态缓冲、PDA 更新、CV-KF/IMM/InforMTP-2D 基线与双通路物理引导递推概率预测网络（v4）。"""
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from common import *

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if DEVICE.type == "cpu":
    torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "8")))

BUF_KEYS = ["bpos", "bvel", "binn", "btrs", "bc", "bdt", "bR", "bP", "bval"]
D_IN = 23       # 4 组体坐标系无损物理特征：运动学增量(6) + 白化新息与观测(4) + R_k(3) + P_(k|k)(10)
D_FAST = 8      # 瞬时新息直连支路特征：nu_w(2) + log(1+||nu_w||^2)/3(1) + dv_l(2) + dpsi(1) + c(1) + dtau(1)
P_REF = np.array([SIG_P_REF, SIG_P_REF, SIG_V_REF, SIG_V_REF], dtype=np.float64)
D_SCALE = np.array([
    [np.hypot(SIG_P_REF, 0.5 * A_REF * (h * T) ** 2)] * 2
    + [np.hypot(SIG_V_REF, A_REF * h * T)] * 2
    for h in range(1, H + 1)
], float)
W_H = np.array([2.0] + [1.0] * (H - 1), float)
W_H = W_H / W_H.sum()
_TRIL_T = torch.tril_indices(4, 4, -1)
A_MAX_NET = 28.0
_DEV_CACHE = {}


def _get_consts(dev, dt):
    key = (dev, dt)
    c = _DEV_CACHE.get(key)
    if c is None:
        c = dict(
            I2=torch.eye(2, device=dev, dtype=dt),
            I4=torch.eye(4, device=dev, dtype=dt),
            p_ref=torch.tensor(P_REF, device=dev, dtype=dt)[None],
            tril0=_TRIL_T[0].to(dev),
            tril1=_TRIL_T[1].to(dev),
        )
        _DEV_CACHE[key] = c
    return c


def save_pt(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as fh:
        torch.save(obj, fh)


def load_pt(path, map_location=None):
    with open(path, "rb") as fh:
        return torch.load(fh, map_location=map_location)


# ---------------- 航迹状态缓冲与 PDA 更新 ----------------
def new_state(N):
    return dict(
        x=np.zeros((N, 4)), P=np.zeros((N, 4, 4)),
        bpos=np.zeros((N, LMAX, 2)), bvel=np.zeros((N, LMAX, 2)), binn=np.zeros((N, LMAX, 2)),
        btrs=np.ones((N, LMAX)), bc=np.zeros((N, LMAX)), bdt=np.zeros((N, LMAX)),
        bR=np.zeros((N, LMAX, 2, 2)), bP=np.zeros((N, LMAX, 4, 4)),
        bval=np.zeros((N, LMAX), bool), dtau=np.zeros(N))


def push(st, innov, trS, c, R):
    for k in BUF_KEYS:
        st[k][:, :-1] = st[k][:, 1:].copy()
    st["bpos"][:, -1] = st["x"][:, :2]
    st["bvel"][:, -1] = st["x"][:, 2:]
    st["binn"][:, -1] = innov
    st["btrs"][:, -1] = trS
    st["bc"][:, -1] = c
    st["bdt"][:, -1] = st["dtau"]
    st["bR"][:, -1] = R
    st["bP"][:, -1] = st["P"]
    st["bval"][:, -1] = True


def sym(P):
    return 0.5 * (P + np.swapaxes(P, -1, -2))


def kf_Q(sig_a):
    return sig_a ** 2 * (G1 @ G1.T)


def init_from_meas(Z6, sig_a=10.0):
    """两点差分 + 4 步标准 CV-KF，由前 6 帧起批点迹解析生成初始状态与 P_(1|1)...P_(6|6)。"""
    N = Z6.shape[0]
    st = new_state(N)
    R0 = meas_cov(Z6[:, 0])
    R1 = meas_cov(Z6[:, 1])
    v = (Z6[:, 1] - Z6[:, 0]) / T
    P0 = np.zeros((N, 4, 4))
    P0[:, :2, :2] = R0
    P0[:, 2:, 2:] = (R0 + R1) / (T * T)
    st["x"] = np.concatenate([Z6[:, 0], v], 1)
    st["P"] = sym(P0)
    push(st, np.zeros((N, 2)), np.trace(R0, axis1=1, axis2=2), np.ones(N), R0)

    P1 = np.zeros((N, 4, 4))
    P1[:, :2, :2] = R1
    P1[:, 2:, 2:] = (R0 + R1) / (T * T)
    P1[:, :2, 2:] = R1 / T
    P1[:, 2:, :2] = R1 / T
    st["x"] = np.concatenate([Z6[:, 1], v], 1)
    st["P"] = sym(P1)
    push(st, np.zeros((N, 2)), np.trace(R1, axis1=1, axis2=2), np.ones(N), R1)

    Q = kf_Q(sig_a)
    for k in range(2, Z6.shape[1]):
        xh = st["x"] @ F1.T
        Ph = F1 @ st["P"] @ F1.T + Q
        R = meas_cov(xh[:, :2])
        x, P, nu, S = pda_update(xh, Ph, R, Z6[:, k:k + 1], np.ones((N, 1)), np.zeros(N))
        st["x"], st["P"] = x, P
        push(st, nu, np.trace(S, axis1=1, axis2=2), np.ones(N), R)
    return st


def pda_update(xh, Ph, R, Z, B, B0):
    """Joseph 稳定形式 PDA 均值与后验协方差更新（含新息展布项）。"""
    S = sym(Ph[:, :2, :2] + R)
    Si = np.linalg.inv(S)
    K = Ph[:, :, :2] @ Si
    nu_j = Z - xh[:, None, :2]
    nu = (B[..., None] * nu_j).sum(1)
    x = xh + (K @ nu[..., None])[..., 0]
    Hmat = np.array([[1., 0., 0., 0.], [0., 1., 0., 0.]])
    IKH = np.eye(4)[None] - K @ Hmat[None]
    P_det = IKH @ Ph @ np.swapaxes(IKH, 1, 2) + K @ R @ np.swapaxes(K, 1, 2)
    spread = np.einsum("nm,nmi,nmj->nij", B, nu_j, nu_j) - nu[:, :, None] * nu[:, None, :]
    P = B0[:, None, None] * Ph + (1.0 - B0)[:, None, None] * P_det + K @ spread @ np.swapaxes(K, 1, 2)
    P = sym(P)
    eig_min = np.linalg.eigvalsh(P)[:, 0]
    bad = eig_min < 1e-4
    if np.any(bad):
        P[bad] += (1e-4 - eig_min[bad])[:, None, None] * np.eye(4)
    return x, P, nu, S


def finalize(st, x, P, nu, S, B0, R):
    st["x"], st["P"] = x, P
    st["dtau"] = np.where(B0 > 0.5, st["dtau"] + 1.0, 0.0)
    push(st, nu, np.trace(S, axis1=1, axis2=2), 1.0 - B0, R)


def gauss_logpdf(nu, S):
    Si = np.linalg.inv(S)
    d2 = np.einsum("...i,...ij,...j->...", nu, Si, nu)
    detS = np.maximum(np.linalg.det(S), 1e-12)
    return -0.5 * d2 - np.log(2.0 * np.pi) - 0.5 * np.log(detS)


# ---------------- 模型驱动基线：CV-KF & IMM ----------------
class KFMethod:
    def __init__(self, sig_a=10.0, name="M1 CV-KF"):
        self.name = name
        self.Q = kf_Q(sig_a)

    def init_state(self, st):
        pass

    def predict(self, st, Hs=1):
        x, P = st["x"], st["P"]
        xs, Ps = [], []
        for _ in range(Hs):
            x = x @ F1.T
            P = sym(F1 @ P @ F1.T + self.Q)
            xs.append(x)
            Ps.append(P)
        return np.stack(xs, 1), np.stack(Ps, 1)

    def update(self, st, xh, Ph, Z, B, B0, valid, lam, pd):
        R = meas_cov(xh[:, :2])
        x, P, nu, S = pda_update(xh, Ph, R, Z, B, B0)
        finalize(st, x, P, nu, S, B0, R)


def ct_F(omega):
    N = omega.shape[0]
    w = np.where(np.abs(omega) < 1e-6, 1e-6, omega)
    s, c = np.sin(w * T), np.cos(w * T)
    F = np.zeros((N, 4, 4))
    F[:, 0, 0] = F[:, 1, 1] = 1.0
    F[:, 0, 2] = s / w
    F[:, 0, 3] = -(1.0 - c) / w
    F[:, 1, 2] = (1.0 - c) / w
    F[:, 1, 3] = s / w
    F[:, 2, 2] = c
    F[:, 2, 3] = -s
    F[:, 3, 2] = s
    F[:, 3, 3] = c
    return F


class IMMMethod:
    """四模型 IMM：CV 低噪声 / CV 高噪声 / 左转 CT / 右转 CT。"""

    def __init__(self, sig_lo=1.5, sig_hi=18.0, sig_ct=3.0, a_ct=18.0, p_stay=0.92, name="M2 IMM"):
        self.name = name
        self.Qs = np.stack([kf_Q(sig_lo), kf_Q(sig_hi), kf_Q(sig_ct), kf_Q(sig_ct)])
        self.a_ct = a_ct
        M = 4
        self.Pi = np.full((M, M), (1.0 - p_stay) / (M - 1))
        np.fill_diagonal(self.Pi, p_stay)
        self.M = M

    def init_state(self, st):
        N = st["x"].shape[0]
        st["xm"] = np.repeat(st["x"][:, None], self.M, 1)
        st["Pm"] = np.repeat(st["P"][:, None], self.M, 1)
        st["mu"] = np.tile(np.array([0.7, 0.1, 0.1, 0.1]), (N, 1))

    def _Fs(self, x):
        N = x.shape[0]
        sp = np.maximum(np.linalg.norm(x[:, 2:], axis=1), 1.0)
        om = np.minimum(self.a_ct / sp, OMAX)
        Fs = np.zeros((N, 4, 4, 4))
        Fs[:, 0] = F1
        Fs[:, 1] = F1
        Fs[:, 2] = ct_F(om)
        Fs[:, 3] = ct_F(-om)
        return Fs

    def predict(self, st, Hs=1):
        mu, xm, Pm = st["mu"], st["xm"], st["Pm"]
        cbar = mu @ self.Pi
        w = mu[:, :, None] * self.Pi[None] / np.maximum(cbar[:, None, :], 1e-300)
        x0 = np.einsum("nij,nid->njd", w, xm)
        dx = xm[:, :, None, :] - x0[:, None, :, :]
        P0 = np.einsum("nij,nide->njde", w, Pm) + np.einsum("nij,nijd,nije->njde", w, dx, dx)
        xc = np.einsum("nj,njd->nd", cbar, x0)
        Fs = self._Fs(xc)
        xp = np.einsum("nmij,nmj->nmi", Fs, x0)
        Pp = sym(Fs @ P0 @ np.swapaxes(Fs, -1, -2) + self.Qs[None])
        st["_xp"], st["_Pp"], st["_cbar"] = xp, Pp, cbar
        xs, Ps = [], []
        x_, P_, c_ = xp, Pp, cbar
        for h in range(Hs):
            if h > 0:
                x_ = np.einsum("nmij,nmj->nmi", Fs, x_)
                P_ = sym(Fs @ P_ @ np.swapaxes(Fs, -1, -2) + self.Qs[None])
                c_ = c_ @ self.Pi
            xcm = np.einsum("nm,nmd->nd", c_, x_)
            d = x_ - xcm[:, None]
            Pcm = np.einsum("nm,nmde->nde", c_, P_) + np.einsum("nm,nmd,nme->nde", c_, d, d)
            xs.append(xcm)
            Ps.append(sym(Pcm))
        return np.stack(xs, 1), np.stack(Ps, 1)

    def update(self, st, xh, Ph, Z, B, B0, valid, lam, pd):
        R = meas_cov(xh[:, :2])
        xp, Pp, cbar = st["_xp"], st["_Pp"], st["_cbar"]
        N, M = cbar.shape
        logL = np.zeros((N, M))
        xm = np.zeros_like(xp)
        Pm = np.zeros_like(Pp)
        lam = max(lam, 1e-12)
        for m in range(M):
            xm[:, m], Pm[:, m], _, Sm = pda_update(xp[:, m], Pp[:, m], R, Z, B, B0)
            nu = Z - xp[:, m, None, :2]
            lp = gauss_logpdf(nu, Sm[:, None])
            terms = np.where(valid, np.log(pd) + lp, -np.inf)
            terms = np.concatenate([np.full((N, 1), np.log((1.0 - pd * PG) * lam)), terms], 1)
            mx = terms.max(1, keepdims=True)
            logL[:, m] = (mx + np.log(np.exp(terms - mx).sum(1, keepdims=True)))[:, 0]
        lw = logL + np.log(np.maximum(cbar, 1e-300))
        lw -= lw.max(1, keepdims=True)
        mu = np.exp(lw)
        mu /= mu.sum(1, keepdims=True)
        mu = np.maximum(mu, 1e-6)
        mu /= mu.sum(1, keepdims=True)
        st["xm"], st["Pm"], st["mu"] = xm, Pm, mu
        x = np.einsum("nm,nmd->nd", mu, xm)
        d = xm - x[:, None]
        P = np.einsum("nm,nmde->nde", mu, Pm) + np.einsum("nm,nmd,nme->nde", mu, d, d)
        S = Ph[:, :2, :2] + R
        nu = (B[..., None] * (Z - xh[:, None, :2])).sum(1)
        finalize(st, x, sym(P), nu, S, B0, R)


# ---------------- PyTorch 可微物理辅助函数 ----------------
def ucm_cov_torch(p):
    r = torch.clamp(torch.hypot(p[..., 0], p[..., 1]), min=1.0)
    th = torch.atan2(p[..., 1], p[..., 0])
    s2 = SIG_TH * SIG_TH
    sr2 = SIG_R * SIG_R
    epm1 = float(np.expm1(s2))
    enm1 = float(np.expm1(-s2))
    ep = float(np.exp(s2))
    en = float(np.exp(-s2))
    c2, s2t = torch.cos(2.0 * th), torch.sin(2.0 * th)
    r2 = r * r
    rxx = 0.5 * r2 * (epm1 + enm1 * c2) + 0.5 * sr2 * (ep + en * c2)
    ryy = 0.5 * r2 * (epm1 - enm1 * c2) + 0.5 * sr2 * (ep - en * c2)
    rxy = 0.5 * (r2 * enm1 + sr2 * en) * s2t
    return torch.stack([torch.stack([rxx, rxy], -1), torch.stack([rxy, ryy], -1)], -2)


def rot_mats_torch(v):
    psi = torch.atan2(v[:, 1], v[:, 0])
    c, s = torch.cos(psi), torch.sin(psi)
    Rm = torch.stack([torch.stack([c, -s], -1), torch.stack([s, c], -1)], -2)
    z = torch.zeros_like(Rm)
    T4 = torch.cat([torch.cat([Rm, z], -1), torch.cat([z, Rm], -1)], -2)
    return Rm, T4, psi


def step_feat_torch(x, x_prev, psi_prev, nu, S, c, dtau, R, P):
    """23 维航向体坐标系单步特征（4 组无损物理统计量）+ 8 维瞬时新息直连特征。"""
    dev, dt = x.device, x.dtype
    cs = _get_consts(dev, dt)
    v = x[:, 2:]
    sp = torch.clamp(torch.linalg.norm(v, dim=-1), min=1.0)
    Rm, T4, psi = rot_mats_torch(v)
    RmT = Rm.transpose(-1, -2)
    T4T = T4.transpose(-1, -2)

    dp_l = ((x[:, :2] - x_prev[:, :2]).unsqueeze(1) @ Rm).squeeze(1) / (sp * T).unsqueeze(-1)
    dv_l = ((x[:, 2:] - x_prev[:, 2:]).unsqueeze(1) @ Rm).squeeze(1) / 15.0
    dpsi = torch.atan2(torch.sin(psi - psi_prev), torch.cos(psi - psi_prev)) / float(OMAX)
    sp_n = sp / VMAX

    nu_l = (nu.unsqueeze(1) @ Rm).squeeze(1)
    S_l = RmT @ S @ Rm
    S_l = 0.5 * (S_l + S_l.transpose(-1, -2)) + 1e-3 * cs["I2"]
    LS = torch.linalg.cholesky(S_l)
    nu_w = torch.clamp(torch.linalg.solve_triangular(LS, nu_l.unsqueeze(-1), upper=False).squeeze(-1), -6.0, 6.0)
    nu_mag = torch.log1p((nu_w ** 2).sum(-1, keepdim=True)) / 3.0
    dtau_n = torch.clamp(dtau, max=TAU_MAX).unsqueeze(-1) / TAU_MAX

    R_l = RmT @ R @ Rm
    sRx = torch.sqrt(torch.clamp(R_l[:, 0, 0], min=1e-4))
    sRy = torch.sqrt(torch.clamp(R_l[:, 1, 1], min=1e-4))
    r_f = torch.stack([
        torch.clamp(torch.log(sRx / SIG_P_REF), -3.0, 3.0),
        torch.clamp(torch.log(sRy / SIG_P_REF), -3.0, 3.0),
        torch.clamp(R_l[:, 0, 1] / (sRx * sRy), -0.999, 0.999),
    ], -1)

    P_l = T4T @ P @ T4
    sdP = torch.sqrt(torch.clamp(torch.diagonal(P_l, dim1=-2, dim2=-1), min=1e-6))
    log_sd = torch.clamp(torch.log(sdP / cs["p_ref"]), -2.5, 3.5)
    t0, t1 = cs["tril0"], cs["tril1"]
    corrP = torch.clamp(P_l[:, t0, t1] / (sdP[:, t0] * sdP[:, t1]), -0.999, 0.999)

    f = torch.cat([
        dp_l, dv_l, sp_n.unsqueeze(-1), dpsi.unsqueeze(-1),
        nu_w, c.unsqueeze(-1), dtau_n,
        r_f, log_sd, corrP,
    ], -1)
    u_fast = torch.cat([
        nu_w, nu_mag, dv_l, dpsi.unsqueeze(-1), c.unsqueeze(-1), dtau_n,
    ], -1)
    return f, u_fast, T4, psi


def _corr_cholesky_4(raw_off):
    B = raw_off.shape[:-1]
    dev, dt = raw_off.device, raw_off.dtype
    cs = _get_consts(dev, dt)
    L = torch.zeros(B + (4, 4), device=dev, dtype=dt)
    L[..., 0, 0] = 1.0
    L[..., 1, 1] = 1.0
    L[..., 2, 2] = 1.0
    L[..., 3, 3] = 1.0
    L[..., cs["tril0"], cs["tril1"]] = 4.0 * torch.tanh(raw_off)
    return L / torch.linalg.norm(L, dim=-1, keepdim=True)


# ---------------- 双通路物理引导递推概率预测网络（五种对比/消融变体） ----------------
class RecPredNet(nn.Module):
    """
    kind:
      - 'mse'   : M3 网络+常值协方差（等效加速度均值，MSE 训练）
      - 'phys'  : M4 网络+纯物理低秩（F P F^T + G Sigma_a G^T，15 维）
      - 'nobase': M5 网络+无底座全秩（直出 L L^T，50 维）
      - 'delta' : M6-Delta 无约束四维增量均值 + CWNA 初始化物理底座全秩协方差（50 维）
      - 'full'  : M6 本文完整模型（等效加速度均值 + F P F^T + CWNA 初始化有界全秩 Q_net，50 维）
    """
    OUT_MEAN = {"mse": H * 2, "phys": H * 2, "nobase": H * 2, "full": H * 2, "delta": H * 4}
    OUT_COV = {"mse": 0, "phys": H * 3, "nobase": H * 10, "full": H * 10, "delta": H * 10}

    def __init__(self, kind, d=128, nlayers=2):
        super().__init__()
        self.kind = kind
        self.d = d
        self.nlayers = nlayers
        # 慢通路：2 层 GRU 时序记忆
        self.inp = nn.Sequential(nn.Linear(D_IN, d), nn.LayerNorm(d), nn.GELU())
        self.gru = nn.GRU(d, d, num_layers=nlayers, batch_first=True)
        self.norm_slow = nn.LayerNorm(d)
        # 快通路：瞬时白化新息与速度跳变直连支路（克服稳态惯性与机动拖尾）
        self.fast_mean = nn.Sequential(nn.Linear(D_FAST, 64), nn.LayerNorm(64), nn.GELU(), nn.Linear(64, d))
        self.fast_cov = nn.Sequential(nn.Linear(D_FAST, 64), nn.LayerNorm(64), nn.GELU(), nn.Linear(64, d))
        self.norm_m = nn.LayerNorm(d)
        self.norm_c = nn.LayerNorm(d)

        nm = self.OUT_MEAN[kind]
        nc = self.OUT_COV[kind]
        self.mean_head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, nm))
        self.cov_head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, nc)) if nc else None

        nn.init.zeros_(self.mean_head[-1].weight)
        nn.init.zeros_(self.mean_head[-1].bias)
        if self.cov_head is not None:
            nn.init.zeros_(self.cov_head[-1].weight)
            nn.init.zeros_(self.cov_head[-1].bias)
            with torch.no_grad():
                b = self.cov_head[-1].bias.view(H, -1)
                if kind in ("full", "delta"):
                    b[:, :2] = -2.4      # s_p 初始约 2.2 m
                    b[:, 2:4] = -2.0     # s_v 初始约 2.9 m/s
                    # 按 CWNA 正向位速相关性初始化下三角：行归一化后 rho(p_x,v_x)=rho(p_y,v_y) 约 +0.86（对齐 sqrt(3)/2=0.866）
                    b[:, 4:] = 0.0
                    b[:, 4 + 1] = 0.45   # (2, 0)
                    b[:, 4 + 4] = 0.45   # (3, 1)
                elif kind == "phys":
                    b[:, :2] = -2.2
                elif kind == "nobase":
                    b[:, :4] = -2.0

        self.register_buffer("FT", torch.tensor(F1, dtype=torch.float32))
        self.register_buffer("GT", torch.tensor(G1, dtype=torch.float32))
        self.register_buffer("Q_mse", torch.tensor(kf_Q(8.0), dtype=torch.float32))
        self.register_buffer("hs_vec", torch.arange(1, H + 1, dtype=torch.float32) * T)
        self.register_buffer("smin_nb", torch.tensor([1.0, 1.0, 0.2, 0.2], dtype=torch.float32))
        hs_sq = torch.sqrt(torch.arange(1, H + 1, dtype=torch.float32))[:, None]
        self.register_buffer("smax_nb", torch.tensor([350.0, 350.0, 120.0, 120.0], dtype=torch.float32)[None] * hs_sq)
        self.register_buffer("smin_full", torch.tensor([0.2, 0.2, 0.05, 0.05], dtype=torch.float32))
        self.register_buffer("smax_full", torch.tensor([25.0, 25.0, 24.0, 24.0], dtype=torch.float32))

    def warmup_step(self, f, h_gru):
        _, h_new = self.gru(self.inp(f).unsqueeze(1), h_gru)
        return h_new

    def step(self, f, u_fast, h_gru, x, P, T4, const_cov_loc=None):
        """执行 1 帧双通路递推并解码未来 H 步全局均值 xs[N,H,4] 与协方差 Ps[N,H,4,4]。"""
        N = f.shape[0]
        dev_t, dt = f.device, f.dtype
        out, h_new = self.gru(self.inp(f).unsqueeze(1), h_gru)
        h_slow = self.norm_slow(out[:, 0])
        z_m = self.norm_m(h_slow + self.fast_mean(u_fast))
        z_c = self.norm_c(h_slow + self.fast_cov(u_fast))

        T4T = T4.transpose(-1, -2)
        Pk_loc = T4T @ P @ T4

        # 均值解码：等效加速度运动学递推 vs 无约束四维增量消融（delta）
        xb = x.unsqueeze(1).repeat(1, H, 1)
        xb[:, :, :2] = x[:, None, :2] + self.hs_vec[None, :, None] * x[:, None, 2:]
        if self.kind == "delta":
            raw = self.mean_head(z_m).view(N, H, 4)
            dp_res = 45.0 * torch.tanh(raw[..., :2])
            dv_res = 30.0 * torch.tanh(raw[..., 2:])
            d_p = torch.zeros(N, 2, device=dev_t, dtype=dt)
            d_v = torch.zeros(N, 2, device=dev_t, dtype=dt)
            devs = []
            for h in range(H):
                d_p = d_p + d_v * T + dp_res[:, h]
                d_v = d_v + dv_res[:, h]
                devs.append(torch.cat([d_p, d_v], -1))
            dev_all = torch.stack(devs, 1)
        else:
            a = A_MAX_NET * torch.tanh(self.mean_head(z_m).view(N, H, 2))
            d_cur = torch.zeros(N, 4, device=dev_t, dtype=dt)
            devs = []
            for h in range(H):
                d_cur = d_cur @ self.FT.T + a[:, h] @ self.GT.T
                devs.append(d_cur)
            dev_all = torch.stack(devs, 1)
        xs = xb + (T4[:, None] @ dev_all.unsqueeze(-1)).squeeze(-1)

        # 协方差解码
        if self.kind == "mse":
            if const_cov_loc is not None:
                P_loc = const_cov_loc.unsqueeze(0).expand(N, -1, -1, -1)
            else:
                P_cur = Pk_loc
                Ps_l = []
                for h in range(H):
                    P_cur = self.FT @ P_cur @ self.FT.T + self.Q_mse[None]
                    Ps_l.append(0.5 * (P_cur + P_cur.transpose(-1, -2)))
                P_loc = torch.stack(Ps_l, 1)
        elif self.kind == "phys":
            v = self.cov_head(z_c).view(N, H, 3)
            sa = 0.2 + 25.8 * torch.sigmoid(v[..., :2])
            rho = 0.95 * torch.tanh(v[..., 2])
            Sa = torch.zeros(N, H, 2, 2, device=dev_t, dtype=dt)
            Sa[..., 0, 0] = sa[..., 0] ** 2
            Sa[..., 1, 1] = sa[..., 1] ** 2
            c01 = rho * sa[..., 0] * sa[..., 1]
            Sa[..., 0, 1] = c01
            Sa[..., 1, 0] = c01
            P_cur = Pk_loc
            Ps_l = []
            for h in range(H):
                P_cur = self.FT @ P_cur @ self.FT.T + self.GT @ Sa[:, h] @ self.GT.T
                Ps_l.append(0.5 * (P_cur + P_cur.transpose(-1, -2)))
            P_loc = torch.stack(Ps_l, 1)
        elif self.kind == "nobase":
            v = self.cov_head(z_c).view(N, H, 10)
            smin = self.smin_nb[None, None]
            smax = self.smax_nb[None]
            sd = smin + (smax - smin) * torch.sigmoid(v[..., :4])
            Lt = _corr_cholesky_4(v[..., 4:])
            Lq = sd.unsqueeze(-1) * Lt
            P_loc = Lq @ Lq.transpose(-1, -2)
            P_loc = 0.5 * (P_loc + P_loc.transpose(-1, -2))
        else:  # 'full' (本文) 与 'delta'：物理底座 F P F^T + CWNA 初始化有界全秩过程不确定度 Q_net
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
        Ps = 0.5 * (Ps + Ps.transpose(-1, -2))
        return xs, Ps, h_new


class NNMethod:
    """将 RecPredNet 封装为统一的 init_state / predict / update 接口，可直接接入单目标或 JPDA 闭环。"""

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
        h_gru = torch.zeros(self.model.nlayers, N, self.model.d, device=dev)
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
                h_gru = self.model.warmup_step(f, h_gru)
            x_prev, psi_prev = x_cur, psi_cur
        st["h_gru"] = h_gru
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
        xs, Ps, h_new = self.model.step(st["last_f"], st["last_u"], st["h_gru"], x_t, P_t, st["last_T4"], self.const_cov_t)
        st["_h_next"] = h_new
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
        st["h_gru"] = st["_h_next"]
        st["last_f"] = f
        st["last_u"] = u_fast
        st["last_T4"] = T4
        st["last_psi"] = psi
        st["prev_x"] = x_t


# ---------------- 深度学习基线：InforMTP-2D（Zhao et al. 2026 适配二维无多普勒增量输入） ----------------
class InforMTP2DNet(nn.Module):
    """Informer 风格两层蒸馏编码器 + 生成式解码器，输入归一化二维位置增量与有效掩码，输出未来 H 步归一化位置增量。"""

    def __init__(self, seq_len=LMAX - 1, pred_len=H, d_model=128, nhead=4, d_ff=256, dropout=0.05):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.inp = nn.Linear(3, d_model)
        self.pos_enc = nn.Parameter(torch.randn(1, seq_len, d_model) * 0.02)
        self.enc1 = nn.TransformerEncoderLayer(d_model, nhead, d_ff, dropout, activation="gelu", batch_first=True)
        # Informer 特征蒸馏层（1D 卷积 + ELU + 最大池化减半序列长度）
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
        # x_seq: [B, seq_len, 3] -> (dx/(VMAX*T), dy/(VMAX*T), valid_obs_mask)
        h = self.inp(x_seq) + self.pos_enc
        h = self.enc1(h)
        hd = self.distill(h.transpose(1, 2)).transpose(1, 2)
        mem = self.enc2(hd)
        q = self.dec_q.expand(x_seq.size(0), -1, -1) + mem[:, -1:, :]
        dec_out = self.dec(q, mem)
        return self.out(dec_out)  # [B, H, 2] 归一化未来位置增量


class InforMTPMethod:
    """InforMTP-2D 开环/常值协方差封装接口。"""

    def __init__(self, model, const_cov=None, name="InforMTP-2D", device=None):
        self.device = device or DEVICE
        self.model = model.to(self.device).eval()
        self.const_cov = const_cov  # [H, 4, 4] 体坐标系常值经验协方差
        self.name = name

    def init_state(self, st):
        pass

    @torch.no_grad()
    def predict(self, st, Hs=H):
        N = st["x"].shape[0]
        bpos = st["bpos"]          # [N, LMAX, 2]
        bval = st["bval"]          # [N, LMAX]
        bc = st["bc"]              # [N, LMAX]
        dp = (bpos[:, 1:] - bpos[:, :-1]) / (VMAX * T)  # [N, LMAX-1, 2]
        msk = (bval[:, 1:] & bval[:, :-1]).astype(np.float32)
        obs = (bc[:, 1:] > 0.5).astype(np.float32) * msk
        dp = dp * msk[..., None]
        seq = np.concatenate([dp.astype(np.float32), obs[..., None]], axis=-1)
        x_t = torch.from_numpy(seq).to(self.device)
        out_inc = self.model(x_t).cpu().double().numpy() * (VMAX * T)  # [N, H, 2]

        # 从当前滤波位置累计重构未来位置，并差分还原速度（对齐 InforMTP 式 26-27）
        p_cur = st["x"][:, :2]
        xs = np.zeros((N, Hs, 4))
        for h in range(Hs):
            p_next = p_cur + out_inc[:, h]
            v_next = out_inc[:, h] / T
            xs[:, h, :2] = p_next
            xs[:, h, 2:] = v_next
            p_cur = p_next

        # 协方差：采用验证集统计的体坐标系常值经验协方差旋回全局坐标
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
        # 维持与离线训练同源的平稳 CV-KF 滤波状态，避免常值大协方差反馈污染增量滑窗
        x_kf = st["x"] @ F1.T
        P_kf = sym(F1 @ st["P"] @ F1.T + kf_Q(12.0))
        R = meas_cov(x_kf[:, :2])
        x, P, nu, S = pda_update(x_kf, P_kf, R, Z, B, B0)
        finalize(st, x, P, nu, S, B0, R)
