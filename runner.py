"""单目标真值关联递推：自举生成含 P_(t|t) 的训练历史与开环多步评估（v3）。"""
import numpy as np
from common import *
from methods import init_from_meas


def run_single(method, data, rng, contaminate=False, collect=False, Hs=H):
    """返回逐帧令牌原始量（含 P_(t|t)），以及（collect=True 时）逐帧多步预测。"""
    X, Z, det = data["X"], data["Z"], data["det"]
    N, n = det.shape
    st = init_from_meas(Z[:, :LMIN])
    method.init_state(st)
    rec = dict(
        pos=np.zeros((N, n, 2)), vel=np.zeros((N, n, 2)), inn=np.zeros((N, n, 2)),
        trs=np.ones((N, n)), c=np.zeros((N, n)), dt=np.zeros((N, n)),
        R=np.zeros((N, n, 2, 2)), P=np.zeros((N, n, 4, 4)))
    PAIRS = [("pos", "bpos"), ("vel", "bvel"), ("inn", "binn"), ("trs", "btrs"),
             ("c", "bc"), ("dt", "bdt"), ("R", "bR"), ("P", "bP")]
    for j in range(LMIN):
        b = LMAX - LMIN + j
        for key, bk in PAIRS:
            rec[key][:, j] = st[bk][:, b]
    if contaminate:
        # 12% 轨迹注入持续 10~25 帧的伴飞邻机干扰（间距 80~240 m），使 P_(t|t) 含真实展布项
        has_g = rng.random(N) < 0.12
        g_s = rng.integers(10, n - 14, N)
        g_L = rng.integers(10, 26, N)
        g_o = rng.uniform(80.0, 240.0, N) * rng.choice([-1, 1], N)
    if collect:
        px = np.full((N, n, Hs, 4), np.nan)
        pP = np.full((N, n, Hs, 4, 4), np.nan)
    for k in range(LMIN, n):
        xs, Ps = method.predict(st, Hs if collect else 1)
        if collect:
            px[:, k - 1] = xs
            pP[:, k - 1] = Ps
        xh, Ph = xs[:, 0], Ps[:, 0]
        R = meas_cov(xh[:, :2])
        S = 0.5 * (Ph[:, :2, :2] + R + np.swapaxes(Ph[:, :2, :2] + R, -1, -2))
        d = det[:, k]
        Zk = np.zeros((N, 2, 2))
        Zk[:, 0] = Z[:, k]
        B = np.zeros((N, 2))
        c_true = rng.beta(20, 1, N) if contaminate else np.ones(N)
        B[:, 0] = np.where(d, c_true, 0.0)
        if contaminate:
            u = rng.random(N)
            amb = u < 0.08
            wrong = (u >= 0.08) & (u < 0.10)
            L = np.linalg.cholesky(S)
            g = rng.normal(size=(N, 2))
            nr = np.linalg.norm(g, axis=1)
            over = nr ** 2 > GAMMA
            g[over] = g[over] / nr[over, None] * np.sqrt(GAMMA) * np.sqrt(rng.random(over.sum()))[:, None]
            Zk[:, 1] = xh[:, :2] + (L @ g[..., None])[..., 0]
            bt = rng.uniform(0.35, 0.9, N)
            bf_amb = rng.uniform(0, 1, N) * (1.0 - bt)
            bf_wr = rng.uniform(0.55, 0.85, N)
            bt_wr = rng.uniform(0, 1, N) * (1.0 - bf_wr)
            sel = d & amb
            B[sel, 0], B[sel, 1] = bt[sel], bf_amb[sel]
            sel = d & wrong
            B[sel, 0], B[sel, 1] = bt_wr[sel], bf_wr[sel]
            sel = (~d) & amb
            B[sel, 1] = rng.uniform(0.3, 0.85, sel.sum())
            sel = (~d) & wrong
            B[sel, 1] = bf_wr[sel]
            # 伴飞邻机干扰帧
            ga = has_g & (k >= g_s) & (k < g_s + g_L) & (rng.random(N) < 0.9)
            if ga.any():
                v = X[:, k, 2:]
                vn = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1.0)
                nr_v = np.stack([-vn[:, 1], vn[:, 0]], 1)
                zg = measure(X[:, k, :2] + g_o[:, None] * nr_v, rng)
                Si = np.linalg.inv(S)
                dg = zg - xh[:, :2]
                dtv = Z[:, k] - xh[:, :2]
                d2g = np.einsum("ni,nij,nj->n", dg, Si, dg)
                d2t = np.einsum("ni,nij,nj->n", dtv, Si, dtv)
                nrm = 1.0 / (2.0 * np.pi * np.sqrt(np.maximum(np.linalg.det(S), 1e-12)))
                gin = ga & (d2g <= GAMMA)
                tin = d & (d2t <= GAMMA)
                lt = np.where(tin, 0.9 * nrm * np.exp(-0.5 * d2t), 0.0)
                lg = np.where(gin, 0.9 * nrm * np.exp(-0.5 * d2g), 0.0)
                l0 = (1.0 - 0.9 * PG) * 2e-6
                den = np.maximum(l0 + lt + lg, 1e-30)
                sel = gin
                B[sel, 0] = (lt / den)[sel]
                B[sel, 1] = (lg / den)[sel]
                Zk[sel, 1] = zg[sel]
        B0 = np.clip(1.0 - B.sum(1), 0.0, 1.0)
        valid = B > 0
        method.update(st, xh, Ph, Zk, B, B0, valid, 1e-9, 0.9)
        for key, bk in PAIRS:
            rec[key][:, k] = st[bk][:, -1]
    if collect:
        rec["px"] = px
        rec["pP"] = pP
    rec["X"] = X
    return rec


def gather_windows(rec, idx_i, idx_k):
    """按 (轨迹, 当前帧) 提取右对齐 LMAX 窗口原始量与未来 H 步真值。"""
    offs = np.arange(-LMAX + 1, 1)
    t = idx_k[:, None] + offs[None]
    val = t >= 0
    tc = np.clip(t, 0, None)
    ii = idx_i[:, None]
    out = dict(
        bpos=rec["pos"][ii, tc], bvel=rec["vel"][ii, tc], binn=rec["inn"][ii, tc],
        btrs=rec["trs"][ii, tc], bc=rec["c"][ii, tc], bdt=rec["dt"][ii, tc],
        bR=rec["R"][ii, tc], bP=rec["P"][ii, tc], bval=val)
    xk = np.concatenate([rec["pos"][idx_i, idx_k], rec["vel"][idx_i, idx_k]], 1)
    Pk = rec["P"][idx_i, idx_k]
    hs = idx_k[:, None] + np.arange(1, H + 1)[None]
    xgt = rec["X"][idx_i[:, None], hs]
    return out, xk, Pk, xgt
