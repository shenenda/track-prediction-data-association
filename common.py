"""公共参数、UCM 极坐标量测模型、常规机动+时变机动+边界切换轨迹与多目标场景生成（v4：20 m / 0.1°）。"""
import numpy as np

# ---------------- 雷达与物理参数（严格对齐第四章前期 JPDA 机理实验） ----------------
T = 1.0
H = 5
LMAX = 15
LMIN = 6
SIG_R = 20.0
SIG_TH_DEG = 0.1
SIG_TH = np.deg2rad(SIG_TH_DEG)

VMIN, VMAX = 150.0, 450.0
AT_MAX = 8.0
AN_MAX = 25.0
OMAX = np.deg2rad(6.0)

A_REF = 15.0
SIG_P_REF = 50.0
SIG_V_REF = 15.0
TAU_MAX = 8.0
GAMMA = 9.21034
PG = 0.99

REGION = 100e3
RMIN = 15e3
RMAX = 110e3
SPEED_BINS = [(150.0, 250.0), (250.0, 350.0), (350.0, 450.0)]

F1 = np.array([[1, 0, T, 0], [0, 1, 0, T], [0, 0, 1, 0], [0, 0, 0, 1]], float)
G1 = np.array([[T * T / 2, 0], [0, T * T / 2], [T, 0], [0, T]], float)


# ---------------- Mo Longbin (1998) 无偏转换量测 (UCM) ----------------
def ucm_cov_from_polar(r, th):
    """极坐标 (r, th) 处的精确无偏转换协方差 R[..., 2, 2]。"""
    s2 = SIG_TH * SIG_TH
    sr2 = SIG_R * SIG_R
    epm1 = np.expm1(s2)
    enm1 = np.expm1(-s2)
    ep = np.exp(s2)
    en = np.exp(-s2)
    c2 = np.cos(2.0 * th)
    s2t = np.sin(2.0 * th)
    r2 = r * r
    rxx = 0.5 * r2 * (epm1 + enm1 * c2) + 0.5 * sr2 * (ep + en * c2)
    ryy = 0.5 * r2 * (epm1 - enm1 * c2) + 0.5 * sr2 * (ep - en * c2)
    rxy = 0.5 * (r2 * enm1 + sr2 * en) * s2t
    return np.stack([np.stack([rxx, rxy], -1), np.stack([rxy, ryy], -1)], -2)


def meas_cov(p):
    """直角坐标位置 p[..., 2] 处的 UCM 量测协方差 R[..., 2, 2]。"""
    r = np.maximum(np.hypot(p[..., 0], p[..., 1]), 1.0)
    th = np.arctan2(p[..., 1], p[..., 0])
    return ucm_cov_from_polar(r, th)


def measure(p, rng):
    """极坐标叠加独立高斯噪声并做 UCM 无偏转换至直角坐标。"""
    r = np.hypot(p[..., 0], p[..., 1]) + rng.normal(0.0, SIG_R, size=p.shape[:-1])
    th = np.arctan2(p[..., 1], p[..., 0]) + rng.normal(0.0, SIG_TH, size=p.shape[:-1])
    inv_lam = np.exp(0.5 * SIG_TH * SIG_TH)
    return np.stack([inv_lam * r * np.cos(th), inv_lam * r * np.sin(th)], -1)


# ---------------- 运动学积分 ----------------
def integrate(p0, v0, at, an, rng, sig_w=0.2, sub=10):
    """按逐帧切向/法向加速度积分，返回 X[N,n,4] 与实际机动加速度幅值 amag[N,n]。"""
    N, n = at.shape
    X = np.zeros((N, n, 4))
    amag = np.zeros((N, n))
    p = p0.astype(float).copy()
    v = v0.astype(float).copy()
    dt = T / sub
    for k in range(n):
        X[:, k, :2] = p
        X[:, k, 2:] = v
        w = rng.normal(0.0, sig_w, (N, 2)) if sig_w > 0 else np.zeros((N, 2))
        a_t = at[:, k]
        a_n = an[:, k]
        acc_rec = None
        for _ in range(sub):
            sp = np.maximum(np.linalg.norm(v, axis=1), 1.0)
            u = v / sp[:, None]
            nr = np.stack([-u[:, 1], u[:, 0]], 1)
            # 软边界减速限幅，避免在 150 / 450 m/s 端点堆积
            hi_fac = np.clip((VMAX - sp) / 15.0, 0.0, 1.0)
            lo_fac = np.clip((sp - VMIN) / 15.0, 0.0, 1.0)
            att = np.where(a_t > 0, a_t * hi_fac, a_t * lo_fac)
            ann = np.clip(a_n, -OMAX * sp, OMAX * sp)
            a = att[:, None] * u + ann[:, None] * nr + w
            if acc_rec is None:
                acc_rec = np.hypot(att, ann)
            p = p + v * dt + 0.5 * a * dt * dt
            v = v + a * dt
        amag[:, k] = acc_rec
    return X, amag


def random_accel_profile(N, n, rng, sp0=None, trans_frac=0.20):
    """生成混合运动模式加速度曲线：80% 随机多模式(CV/CA/CT/蛇形/Singer) + 20% 长稳态匀速→突发机动→骤停边界切换。"""
    at = np.zeros((N, n))
    an = np.zeros((N, n))
    mcode = np.zeros((N, n), np.int8)  # 0=CV, 1=CA, 2=CT, 3=WEAVE, 4=SINGER
    modes = np.array(["CV", "CA", "CT", "WEAVE", "SINGER"])
    m2id = {"CV": 0, "CA": 1, "CT": 2, "WEAVE": 3, "SINGER": 4}
    probs = np.array([0.28, 0.22, 0.28, 0.11, 0.11])
    for i in range(N):
        sp_est = float(sp0[i]) if sp0 is not None else 300.0
        # 20% 显式构造“长段平稳 CV → 突发 CA 或 CT 机动 → 骤停回 CV”边界切换样本
        if n >= 60 and rng.random() < trans_frac:
            t_on = int(rng.integers(22, min(45, n - 22)))
            dur_m = int(rng.integers(12, min(26, n - t_on - 6)))
            t_off = min(n, t_on + dur_m)
            if rng.random() < 0.50:
                # 突发切向加速/减速 CA
                mcode[i, t_on:t_off] = 1
                if sp_est > VMAX - 65:
                    val = rng.uniform(-AT_MAX, -3.0)
                elif sp_est < VMIN + 65:
                    val = rng.uniform(3.0, AT_MAX)
                else:
                    val = rng.uniform(3.0, AT_MAX) * rng.choice([-1, 1])
                at[i, t_on:t_off] = val
            else:
                # 突发恒转弯 CT（35% 伴随轻微加减速）
                mcode[i, t_on:t_off] = 2
                an[i, t_on:t_off] = rng.uniform(10.0, AN_MAX) * rng.choice([-1, 1])
                if rng.random() < 0.35:
                    at[i, t_on:t_off] = rng.uniform(-4.0, 4.0)
            continue

        t = 0
        while t < n:
            m = rng.choice(modes, p=probs)
            dur = int(max(6, round(rng.exponential(18.0))))
            e = min(n, t + dur)
            L = e - t
            mcode[i, t:e] = m2id[m]
            if m == "CA":
                # 靠近速度边界时优先朝内侧加减速
                if sp_est > VMAX - 60:
                    val = rng.uniform(-AT_MAX, -2.0)
                elif sp_est < VMIN + 60:
                    val = rng.uniform(2.0, AT_MAX)
                else:
                    val = rng.uniform(2.0, AT_MAX) * rng.choice([-1, 1])
                at[i, t:e] = val
                sp_est = np.clip(sp_est + val * L * T, VMIN, VMAX)
            elif m == "CT":
                an[i, t:e] = rng.uniform(6.0, AN_MAX) * rng.choice([-1, 1])
                if rng.random() < 0.4:
                    val = rng.uniform(-4.0, 4.0)
                    at[i, t:e] = val
                    sp_est = np.clip(sp_est + val * L * T, VMIN, VMAX)
            elif m == "WEAVE":
                amp = rng.uniform(10.0, AN_MAX)
                per = rng.uniform(16.0, 36.0)
                phi = rng.uniform(0.0, 2.0 * np.pi)
                tt = np.arange(L) * T
                an[i, t:e] = amp * np.sin(2.0 * np.pi * tt / per + phi)
            elif m == "SINGER":
                tau = rng.uniform(6.0, 15.0)
                alpha = np.exp(-T / tau)
                sig_n = rng.uniform(8.0, 18.0)
                sig_t = rng.uniform(2.0, 5.0)
                an_cur = rng.normal(0.0, sig_n)
                at_cur = rng.normal(0.0, sig_t)
                for j in range(L):
                    an_cur = alpha * an_cur + np.sqrt(1 - alpha ** 2) * rng.normal(0.0, sig_n)
                    at_cur = alpha * at_cur + np.sqrt(1 - alpha ** 2) * rng.normal(0.0, sig_t)
                    an[i, t + j] = np.clip(an_cur, -AN_MAX, AN_MAX)
                    at[i, t + j] = np.clip(at_cur, -AT_MAX, AT_MAX)
            t = e
    return at, an, mcode


def _place(shape, rng, tries=40):
    lo = shape[:, :2].min(0)
    hi = shape[:, :2].max(0)
    if np.any(hi - lo > REGION - 10e3):
        return None
    for _ in range(tries):
        off = rng.uniform(5e3 - lo, REGION - 5e3 - hi)
        pts = shape[:, :2] + off
        r = np.hypot(pts[:, 0], pts[:, 1])
        if r.min() >= RMIN and r.max() <= RMAX:
            return off
    return None


def gen_single_trajectories(N, rng, n=80, pd_range=(0.85, 0.98), block_frac=0.20, sig_w=0.2, trans_frac=0.20):
    """单目标轨迹库：X[N,n,4]、Z[N,n,2]、det[N,n]、amag[N,n]、mode[N,n]、Pd[N]。"""
    X = np.zeros((N, n, 4))
    amag = np.zeros((N, n))
    mode = np.zeros((N, n), np.int8)
    todo = np.arange(N)
    while len(todo):
        m = len(todo)
        b = rng.integers(0, len(SPEED_BINS), m)
        lo = np.array([SPEED_BINS[j][0] for j in b])
        hi = np.array([SPEED_BINS[j][1] for j in b])
        sp = rng.uniform(lo, hi)
        hd = rng.uniform(0, 2 * np.pi, m)
        v0 = np.stack([sp * np.cos(hd), sp * np.sin(hd)], 1)
        at, an, mc = random_accel_profile(m, n, rng, sp0=sp, trans_frac=trans_frac)
        Xs, am = integrate(np.zeros((m, 2)), v0, at, an, rng, sig_w=sig_w)
        fail = []
        for j, i in enumerate(todo):
            off = _place(Xs[j], rng)
            if off is None:
                fail.append(i)
                continue
            Xs[j, :, :2] += off
            X[i] = Xs[j]
            amag[i] = am[j]
            mode[i] = mc[j]
        todo = np.array(fail, int)
    Pd = rng.uniform(*pd_range, N)
    det = rng.random((N, n)) < Pd[:, None]
    det[:, :LMIN] = True
    for i in range(N):
        if rng.random() < block_frac:
            L = int(rng.integers(2, 4))  # 2~3 帧块状漏检
            s = int(rng.integers(10, n - H - L))
            det[i, s:s + L] = False
    Z = measure(X[..., :2], rng)
    return dict(X=X, Z=Z, det=det, amag=amag, mode=mode, Pd=Pd)


# ---------------- 多目标场景（对齐第四章前期 JPDA 机理实验） ----------------
def _sample_pose(rng, r_range=(58e3, 76e3), th_deg=(28.0, 62.0), asp_deg=(-25.0, 25.0)):
    R0 = float(rng.uniform(*r_range))
    th0 = float(np.deg2rad(rng.uniform(*th_deg)))
    xc, yc = R0 * np.cos(th0), R0 * np.sin(th0)
    dpsi = float(np.deg2rad(rng.uniform(*asp_deg)))
    psi0 = th0 + (np.pi if rng.random() < 0.5 else 0.0) + dpsi
    return xc, yc, psi0


def _formation_local(v=280.0, d_par=160.0, nform=3, phi_deg=6.0,
                     n_app=20, n_ti=24, n_par=60, n_to=24, n_div=20):
    """复制前期 radar_env.py 的五阶段平行伴飞编队（渐近→平滑并入→60s平行→平滑分离→巡航）。"""
    n_steps = n_app + n_ti + n_par + n_to + n_div
    n = n_steps + 1
    phi0 = np.deg2rad(phi_deg)
    om = phi0 / (n_ti * T)
    u_ref = np.arange(n, dtype=float) * v * T
    # 航段起止索引：平行段 [n_app+n_ti, n_app+n_ti+n_par]
    sides = np.linspace(-1.0, 1.0, nform) if nform > 1 else np.array([0.0])
    # 使相邻目标间距均为 d_par
    w_offs = (np.arange(nform) - 0.5 * (nform - 1)) * d_par
    loc = np.zeros((nform, n, 4))
    amag = np.zeros((nform, n))
    for idx, (s, w0) in enumerate(zip(sides, w_offs)):
        if abs(s) < 1e-9:
            loc[idx, :, 0] = u_ref
            loc[idx, :, 1] = v
            continue
        sgn = np.sign(s)
        scale = abs(w0) / d_par
        # 构造一条标准外侧支线并按 scale 缩放
        u = np.zeros(n)
        w = np.zeros(n)
        vu = np.zeros(n)
        vw = np.zeros(n)
        # 从平行段起点向后和向前积分，确保平行段严格处于 w = w0
        k_ps = n_app + n_ti
        k_pe = k_ps + n_par
        # 平行段
        for k in range(k_ps, k_pe + 1):
            u[k] = (k - k_ps) * v * T
            w[k] = w0
            vu[k] = v
            vw[k] = 0.0
        # 向前倒推：turn_in（phi 从 -sgn*phi0 转到 0）与 approach
        u_c, w_c, phi_c = 0.0, w0, 0.0
        for step in range(n_ti):
            k = k_ps - 1 - step
            # 反向一步：t_next -> t_curr，前进时 phi_dot = +sgn*om，所以反向 dphi = -sgn*om*dt
            sub = 10
            dt = T / sub
            for _ in range(sub):
                phi_mid = phi_c - 0.5 * sgn * om * dt
                u_c -= v * np.cos(phi_mid) * dt
                w_c -= v * np.sin(phi_mid) * dt
                phi_c -= sgn * om * dt
            u[k], w[k] = u_c, w_c
            vu[k], vw[k] = v * np.cos(phi_c), v * np.sin(phi_c)
            amag[idx, k] = v * om
        for step in range(n_app):
            k = n_app - 1 - step
            u_c -= v * np.cos(phi_c) * T
            w_c -= v * np.sin(phi_c) * T
            u[k], w[k] = u_c, w_c
            vu[k], vw[k] = v * np.cos(phi_c), v * np.sin(phi_c)
        # 向后正推：turn_out（phi 从 0 转到 +sgn*phi0）与 diverge
        u_c, w_c, phi_c = u[k_pe], w0, 0.0
        for step in range(n_to):
            k = k_pe + 1 + step
            sub = 10
            dt = T / sub
            for _ in range(sub):
                phi_mid = phi_c + 0.5 * sgn * om * dt
                u_c += v * np.cos(phi_mid) * dt
                w_c += v * np.sin(phi_mid) * dt
                phi_c += sgn * om * dt
            u[k], w[k] = u_c, w_c
            vu[k], vw[k] = v * np.cos(phi_c), v * np.sin(phi_c)
            amag[idx, k] = v * om
        for step in range(n_div):
            k = k_pe + n_to + 1 + step
            u_c += v * np.cos(phi_c) * T
            w_c += v * np.sin(phi_c) * T
            u[k], w[k] = u_c, w_c
            vu[k], vw[k] = v * np.cos(phi_c), v * np.sin(phi_c)
        # 居中对齐 u
        u -= 0.5 * (u[0] + u[-1])
        loc[idx, :, 0], loc[idx, :, 1] = u, vu
        loc[idx, :, 2], loc[idx, :, 3] = w, vw
    # 中间目标 u 也居中
    u_mid = (np.arange(n) - 0.5 * (n - 1)) * v * T
    for idx, s in enumerate(sides):
        if abs(s) < 1e-9:
            loc[idx, :, 0] = u_mid
    return loc, amag, (n_app + n_ti, n_app + n_ti + n_par)


def _local_to_global(loc, xc, yc, psi0):
    """loc[nt, n, 4] (u, vu, w, vw) -> X[nt, n, 4] (x, y, vx, vy)。"""
    cp, sp = np.cos(psi0), np.sin(psi0)
    u, vu, w, vw = loc[..., 0], loc[..., 1], loc[..., 2], loc[..., 3]
    x = xc + u * cp - w * sp
    y = yc + u * sp + w * cp
    vx = vu * cp - vw * sp
    vy = vu * sp + vw * cp
    return np.stack([x, y, vx, vy], -1)


def scenario_targets(kind, rng, pd=0.9, d_par=160.0, nform=3, v_form=280.0, angle=20.0, ncross=3):
    """生成三类多目标测试/微调场景：S1(强机动6目标70帧)、S2(160m三机编队149帧)、S3(交叉机动3目标81帧)。"""
    while True:
        if kind == "S1":
            d = gen_single_trajectories(6, rng, n=70, pd_range=(pd, pd), block_frac=0.25, sig_w=0.2, trans_frac=0.0)
            return dict(X=d["X"], Z=d["Z"], det=d["det"], amag=d["amag"])
        if kind == "S2":
            loc, amag, par_win = _formation_local(v=v_form, d_par=d_par, nform=nform)
            xc, yc, psi0 = _sample_pose(rng, r_range=(60e3, 76e3))
            X = _local_to_global(loc, xc, yc, psi0)
            pts = X[..., :2].reshape(-1, 2)
            r = np.hypot(pts[:, 0], pts[:, 1])
            if pts.min() < 3e3 or pts.max() > REGION - 3e3 or r.min() < RMIN or r.max() > RMAX:
                continue
            det = rng.random(X.shape[:2]) < pd
            det[:, :LMIN] = True
            Z = measure(X[..., :2], rng)
            return dict(X=X, Z=Z, det=det, amag=amag, par_win=par_win, d_par=d_par)
        if kind == "S3":
            n = 81
            xc, yc, psi0 = _sample_pose(rng, r_range=(52e3, 74e3))
            angs = (np.arange(ncross) - 0.5 * (ncross - 1)) * angle
            hds = psi0 + np.deg2rad(angs)
            sps = rng.uniform(230.0, 340.0, ncross)
            v0 = np.stack([sps * np.cos(hds), sps * np.sin(hds)], 1)
            p0 = np.array([xc, yc])[None] - v0 * 40 * T
            sgn = rng.choice([-1, 1])
            at = np.zeros((ncross, n))
            an = np.zeros((ncross, n))
            # 交汇后（帧 44~62）一机平滑转弯，一机加速
            an[1, 44:62] = 18.0 * sgn
            if ncross > 2:
                at[2, 44:62] = 6.0
            X, amag = integrate(p0, v0, at, an, rng, sig_w=0.1)
            pts = X[..., :2].reshape(-1, 2)
            r = np.hypot(pts[:, 0], pts[:, 1])
            if pts.min() < 3e3 or pts.max() > REGION - 3e3 or r.min() < RMIN or r.max() > RMAX:
                continue
            det = rng.random(X.shape[:2]) < pd
            det[:, :LMIN] = True
            Z = measure(X[..., :2], rng)
            return dict(X=X, Z=Z, det=det, amag=amag)
        raise ValueError(kind)


def gen_clutter(centers, half_w, rho_km2, rng):
    """在以 centers 为中心、半宽 half_w 的正方形窗口并集内生成均匀泊松杂波。"""
    if rho_km2 <= 0:
        return np.zeros((0, 2))
    rho = rho_km2 * 1e-6
    out = []
    for w, c in enumerate(centers):
        area = (2 * half_w) ** 2
        m = rng.poisson(rho * area)
        pts = c + rng.uniform(-half_w, half_w, (m, 2))
        if w > 0 and m > 0:
            prev = np.asarray(centers[:w])
            inside = np.any((np.abs(pts[:, None, :] - prev[None]) <= half_w).all(-1), axis=1)
            pts = pts[~inside]
        out.append(pts)
    return np.concatenate(out, 0) if out else np.zeros((0, 2))
