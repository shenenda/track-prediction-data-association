"""多目标 JPDA 闭环跟踪与综合评价（含 OSPA 与编队航迹合并统计，v3）。"""
import itertools
import numpy as np
from scipy.spatial import cKDTree
from scipy.optimize import linear_sum_assignment
from common import *
from methods import init_from_meas

CHI2_2_95 = 5.991
LOST_DIST = 300.0
LOST_RUN = 10
OSPA_C = 600.0
OSPA_P = 2


def make_measurements(scen, rho_km2, rng, half_w=2500.0, off=500.0):
    """逐帧量测：目标点迹（按检测）+ 局部窗口泊松杂波。各对比方法共享同一序列。"""
    X, Z, det = scen["X"], scen["Z"], scen["det"]
    nt, n = det.shape
    frames = []
    for k in range(n):
        zt = Z[det[:, k], k]
        ot = np.where(det[:, k])[0]
        centers = X[:, k, :2] + rng.uniform(-off, off, (nt, 2))
        cl = gen_clutter(list(centers), half_w, rho_km2, rng)
        frames.append((np.concatenate([zt, cl], 0), np.concatenate([ot, -np.ones(len(cl), int)])))
    return frames


def _clusters(valid):
    nt = valid.shape[0]
    parent = list(range(nt))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for m in range(valid.shape[1]):
        ts = np.where(valid[:, m])[0]
        for t in ts[1:]:
            ra, rb = find(ts[0]), find(t)
            if ra != rb:
                parent[ra] = rb
    groups = {}
    for t in range(nt):
        groups.setdefault(find(t), []).append(t)
    return list(groups.values())


def jpda_betas(valid, logN, d2, lam, pd, max_meas=6):
    nt, M = valid.shape
    B = np.zeros((nt, M))
    B0 = np.ones(nt)
    lmiss = np.log(1.0 - pd * PG)
    llr = np.log(pd) + logN - np.log(lam)
    for grp in _clusters(valid):
        opts = []
        for t in grp:
            ms = np.where(valid[t])[0]
            if len(ms) > max_meas:
                ms = ms[np.argsort(d2[t, ms])[:max_meas]]
            opts.append([-1] + list(ms))
        if len(grp) == 1:
            t = grp[0]
            ms = np.array(opts[0][1:], int)
            lw = np.concatenate([[lmiss], llr[t, ms]])
            w = np.exp(lw - lw.max())
            w /= w.sum()
            B0[t] = w[0]
            B[t, ms] = w[1:]
            continue
        events, lws = [], []
        for combo in itertools.product(*opts):
            used = [m for m in combo if m >= 0]
            if len(used) != len(set(used)):
                continue
            lw = sum(lmiss if m < 0 else llr[t, m] for t, m in zip(grp, combo))
            events.append(combo)
            lws.append(lw)
        lws = np.array(lws)
        w = np.exp(lws - lws.max())
        w /= w.sum()
        for combo, wi in zip(events, w):
            for t, m in zip(grp, combo):
                if m < 0:
                    continue
                B[t, m] += wi
        for t in grp:
            B0[t] = max(0.0, 1.0 - B[t].sum())
    return B, B0


def frame_ospa(X_pos, E_pos, c=OSPA_C, p=OSPA_P):
    """等势 OSPA（nt 个目标对 nt 条航迹），单位 m。"""
    D = np.linalg.norm(X_pos[:, None, :] - E_pos[None, :, :], axis=-1)
    Dc = np.minimum(D, c)
    ri, ci = linear_sum_assignment(Dc ** p)
    return float((np.mean(Dc[ri, ci] ** p)) ** (1.0 / p))


def run_scenario(method, scen, frames, rho_km2, pd=0.9, record=False):
    X, Z = scen["X"], scen["Z"]
    nt, n = X.shape[:2]
    st = init_from_meas(Z[:, :LMIN])
    method.init_state(st)
    PAIRS = [("pos", "bpos"), ("vel", "bvel"), ("inn", "binn"), ("trs", "btrs"),
             ("c", "bc"), ("dt", "bdt"), ("R", "bR"), ("P", "bP")]
    if record:
        rec = dict(
            pos=np.zeros((nt, n, 2)), vel=np.zeros((nt, n, 2)), inn=np.zeros((nt, n, 2)),
            trs=np.ones((nt, n)), c=np.zeros((nt, n)), dt=np.zeros((nt, n)),
            R=np.zeros((nt, n, 2, 2)), P=np.zeros((nt, n, 4, 4)))
        for j in range(LMIN):
            b = LMAX - LMIN + j
            for key, bk in PAIRS:
                rec[key][:, j] = st[bk][:, b]
    lam = max(rho_km2 * 1e-6, 1e-9)
    est = np.full((nt, n, 4), np.nan)
    est[:, LMIN - 1] = st["x"]
    pred = np.full((nt, n, 4), np.nan)
    predP = np.full((nt, n, 4, 4), np.nan)
    garea = np.full((nt, n), np.nan)
    capt = np.full((nt, n), np.nan)
    for k in range(LMIN, n):
        xs, Ps = method.predict(st, 1)
        xh, Ph = xs[:, 0], Ps[:, 0]
        R = meas_cov(xh[:, :2])
        S = 0.5 * (Ph[:, :2, :2] + R + np.swapaxes(Ph[:, :2, :2] + R, -1, -2))
        Si = np.linalg.inv(S)
        detS = np.maximum(np.linalg.det(S), 1e-12)
        Zall, orig = frames[k]
        rad = np.sqrt(GAMMA * np.maximum(np.linalg.eigvalsh(S)[:, -1], 1e-6))
        if len(Zall):
            tree = cKDTree(Zall)
            cand = tree.query_ball_point(xh[:, :2], rad)
            cidx = np.unique(np.concatenate([np.asarray(c, int) for c in cand])) if any(len(c) for c in cand) \
                else np.zeros(0, int)
        else:
            cidx = np.zeros(0, int)
        Zc = Zall[cidx] if len(cidx) else np.zeros((0, 2))
        nu = Zc[None] - xh[:, None, :2]
        d2 = np.einsum("tmi,tij,tmj->tm", nu, Si, nu)
        valid = d2 <= GAMMA
        logN = -0.5 * d2 - np.log(2.0 * np.pi) - 0.5 * np.log(detS)[:, None]
        if Zc.shape[0]:
            B, B0 = jpda_betas(valid, logN, d2, lam, pd)
        else:
            B, B0 = np.zeros((nt, 0)), np.ones(nt)
        mmax = max(1, int(valid.sum(1).max()) if valid.size else 1)
        Zt = np.zeros((nt, mmax, 2))
        Bt = np.zeros((nt, mmax))
        Vt = np.zeros((nt, mmax), bool)
        for t in range(nt):
            ms = np.where(valid[t])[0]
            Zt[t, :len(ms)] = Zc[ms]
            Bt[t, :len(ms)] = B[t, ms]
            Vt[t, :len(ms)] = True
        method.update(st, xh, Ph, Zt, Bt, B0, Vt, lam, pd)
        if record:
            for key, bk in PAIRS:
                rec[key][:, k] = st[bk][:, -1]
        est[:, k] = st["x"]
        pred[:, k] = xh
        predP[:, k] = Ph
        garea[:, k] = np.pi * GAMMA * np.sqrt(detS)
        for t in range(nt):
            j = np.where(orig[cidx] == t)[0] if len(cidx) else []
            if scen["det"][t, k]:
                capt[t, k] = float(len(j) > 0 and valid[t, j[0]])
    out = dict(est=est, pred=pred, predP=predP, garea=garea, capt=capt)
    out["metrics"] = scenario_metrics(scen, out)
    if record:
        rec["X"] = X
        out["rec"] = rec
    return out


def scenario_metrics(scen, out):
    X = scen["X"]
    est, pred, predP = out["est"], out["pred"], out["predP"]
    nt, n = X.shape[:2]
    ks = np.arange(LMIN, n)
    # 每帧计算所有 (航迹, 真值) 距离矩阵 [nt, nt, len(ks)] 与最优匹配
    D_all = np.linalg.norm(est[:, None, ks, :2] - X[None, :, ks, :2], axis=-1)
    ospas = []
    match_id = np.zeros((nt, len(ks)), int)
    matched_err = np.zeros((nt, len(ks)))
    matched_verr = np.zeros((nt, len(ks)))
    for i, k in enumerate(ks):
        Dc = np.minimum(D_all[:, :, i], OSPA_C)
        ri, ci = linear_sum_assignment(Dc ** OSPA_P)
        ospas.append(float((np.mean(Dc[ri, ci] ** OSPA_P)) ** (1.0 / OSPA_P)))
        for r_idx, c_idx in zip(ri, ci):
            match_id[r_idx, i] = c_idx
            matched_err[r_idx, i] = D_all[r_idx, c_idx, i]
            matched_verr[r_idx, i] = np.linalg.norm(est[r_idx, k, 2:] - X[c_idx, k, 2:])

    # 1) 航迹视角失跟：某估计航迹连续 LOST_RUN 帧与“所有”真实目标最近距离 > LOST_DIST
    min_any = D_all.min(axis=1)  # [nt, len(ks)]
    lost = np.zeros(nt, bool)
    onset = np.full(nt, len(ks))
    for t in range(nt):
        bad = min_any[t] > LOST_DIST
        run = 0
        for i, b in enumerate(bad):
            run = run + 1 if b else 0
            if run >= LOST_RUN:
                lost[t] = True
                onset[t] = i - LOST_RUN + 1
                break

    # 2) 目标视角持续漏跟：某真实目标连续 LOST_RUN 帧没有任何估计航迹在 LOST_DIST 内（修补两航迹同贴目标 A 的盲区）
    min_tgt = D_all.min(axis=0)  # [nt_true, len(ks)]
    tgt_missed = np.zeros(nt, bool)
    for g in range(nt):
        bad = min_tgt[g] > LOST_DIST
        run = 0
        for b in bad:
            run = run + 1 if b else 0
            if run >= LOST_RUN:
                tgt_missed[g] = True
                break

    # 3) 重复跟踪帧率：同一帧中存在 >=2 条估计航迹同时吸附到同一真实目标（最近目标相同且均在 300 m 内）
    nearest_tgt = D_all.argmin(axis=1)  # [nt, len(ks)]
    dup_frames = 0
    for i in range(len(ks)):
        near_ok = nearest_tgt[min_any[:, i] <= LOST_DIST, i]
        if len(near_ok) > len(set(near_ok.tolist())):
            dup_frames += 1

    # 4) 全过程身份切换次数（仅计入未失跟航迹上的连续帧匹配 ID 跳变）与末段身份保持率
    ok = ~lost
    id_switches = 0
    for t in range(nt):
        if not ok[t]:
            continue
        id_switches += int(np.sum(match_id[t, 1:] != match_id[t, :-1]))
    # 末段身份保持：未失跟、对应目标未被漏跟、且末 5 帧稳定匹配初始 ID
    tail = min(5, len(ks))
    id_kept = 0
    for t in range(nt):
        if ok[t] and (not tgt_missed[t]) and np.all(match_id[t, -tail:] == t) and np.all(matched_err[t, -tail:] <= LOST_DIST):
            id_kept += 1
    swap = ok & (match_id[:, -1] != np.arange(nt))

    # 未失跟位置/速度 RMSE：仅统计未发散且有效匹配帧（matched_err < OSPA_C），避免单条重复跟踪 12 km 异常污染整体统计
    valid_rmse = ok[:, None] & (matched_err < OSPA_C)
    m = dict(
        n_tracks=nt, n_lost=int(lost.sum()), n_tgt_missed=int(tgt_missed.sum()),
        n_swap=int(swap.sum()), id_switches=int(id_switches), n_id_kept=int(id_kept),
        dup_frames=int(dup_frames), total_frames=int(len(ks)),
        ospa_sum=float(np.sum(ospas)), ospa_n=len(ospas),
        se_pos=float((matched_err[valid_rmse] ** 2).sum()), se_vel=float((matched_verr[valid_rmse] ** 2).sum()),
        n_pts=int(valid_rmse.sum()))
    ga = out["garea"][:, ks]
    cp = out["capt"][:, ks]
    pre = np.zeros_like(min_any, bool)
    for t in range(nt):
        pre[t, :onset[t]] = True
    m["garea_sum"] = float(np.nansum(ga[pre]))
    m["garea_n"] = int(np.isfinite(ga[pre]).sum())
    m["capt_sum"] = float(np.nansum(cp[pre]))
    m["capt_n"] = int(np.isfinite(cp[pre]).sum())
    # 预测 NEES（针对每帧有效匹配真值，排除严重发散帧）
    e_pred = np.zeros((nt, len(ks), 2))
    for t in range(nt):
        for i, k in enumerate(ks):
            e_pred[t, i] = X[match_id[t, i], k, :2] - pred[t, k, :2]
    Pp = predP[:, ks, :2, :2]
    nees = np.einsum("tki,tkij,tkj->tk", e_pred, np.linalg.inv(Pp), e_pred)
    m["nees_sum"] = float(nees[valid_rmse].sum())
    m["cov_sum"] = float((nees[valid_rmse] <= CHI2_2_95).sum())
    m["nees_n"] = int(valid_rmse.sum())

    # 编队平行段航迹合并统计（含平均间距、显著合并帧率与最长连续合并帧数）
    if "par_win" in scen and nt >= 2:
        k0, k1 = scen["par_win"]
        d_par = scen["d_par"]
        u = X[nt // 2, k0:k1 + 1, 2:] / np.maximum(np.linalg.norm(X[nt // 2, k0:k1 + 1, 2:], axis=1, keepdims=True), 1.0)
        nr = np.stack([-u[:, 1], u[:, 0]], 1)
        rel = est[:, k0:k1 + 1, :2] - X[nt // 2, None, k0:k1 + 1, :2]
        lat = np.einsum("tki,ki->tk", rel, nr)  # [nt, K_par]
        lat_s = np.sort(lat, axis=0)
        ds = np.diff(lat_s, axis=0)  # [nt-1, K_par]
        valid_f = np.all(np.abs(lat_s) < 600.0, axis=0)
        if np.any(valid_f):
            d_use = ds[:, valid_f].ravel()
            m["par_spacing_sum"] = float(d_use.sum())
            m["par_coal_sum"] = float((d_use < 0.5 * d_par).sum())
            m["par_n"] = int(d_use.size)
            # 最长连续合并时长（任意相邻间距 < 0.5*d_par 视为合并帧）
            coal_f = np.any(ds < 0.5 * d_par, axis=0) & valid_f
            max_run, cur_run = 0, 0
            for cf in coal_f:
                cur_run = cur_run + 1 if cf else 0
                if cur_run > max_run:
                    max_run = cur_run
            m["par_coal_dur_sum"] = float(max_run)
            m["par_mc_n"] = 1
        else:
            m["par_spacing_sum"] = 0.0
            m["par_coal_sum"] = 0.0
            m["par_n"] = 0
            m["par_coal_dur_sum"] = 0.0
            m["par_mc_n"] = 1
        m["par_ospa_sum"] = float(sum(frame_ospa(X[:, k, :2], est[:, k, :2]) for k in range(k0, k1 + 1)))
        m["par_ospa_n"] = int(k1 - k0 + 1)
    return m


def aggregate(ms):
    tot = {k: sum(m[k] for m in ms) for k in ms[0]}
    n_mc = max(len(ms), 1)
    out = dict(
        ospa=tot["ospa_sum"] / max(tot["ospa_n"], 1),
        pos_rmse=float(np.sqrt(tot["se_pos"] / max(tot["n_pts"], 1))),
        vel_rmse=float(np.sqrt(tot["se_vel"] / max(tot["n_pts"], 1))),
        lost_rate=tot["n_lost"] / tot["n_tracks"],
        tgt_miss_rate=tot["n_tgt_missed"] / tot["n_tracks"],
        dup_track_rate=tot["dup_frames"] / max(tot["total_frames"], 1),
        swap_rate=tot["n_swap"] / tot["n_tracks"],
        id_switches=tot["id_switches"] / n_mc,
        id_keep_rate=tot["n_id_kept"] / tot["n_tracks"],
        gate_area=tot["garea_sum"] / max(tot["garea_n"], 1),
        capture=tot["capt_sum"] / max(tot["capt_n"], 1),
        nees_pos=tot["nees_sum"] / max(tot["nees_n"], 1),
        coverage95=tot["cov_sum"] / max(tot["nees_n"], 1),
    )
    if "par_n" in tot:
        out["par_spacing"] = tot["par_spacing_sum"] / max(tot["par_n"], 1)
        out["par_coal_rate"] = tot["par_coal_sum"] / max(tot["par_n"], 1)
        out["par_coal_dur"] = tot["par_coal_dur_sum"] / max(tot["par_mc_n"], 1)
        out["par_ospa"] = tot["par_ospa_sum"] / max(tot["par_ospa_n"], 1)
    return out
