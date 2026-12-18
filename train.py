"""v4 门控感知端到端可微递推 GPU 训练：五种双通路 GRU 变体 + InforMTP-2D 基线。"""
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import argparse, time, json
import numpy as np
import torch
import torch.nn.functional as F
from common import *
from methods import *
from runner import run_single

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs_v4")
os.makedirs(OUT, exist_ok=True)


def get_data(split, N, seed, n=80):
    path = os.path.join(OUT, f"data_{split}.npz")
    if os.path.exists(path):
        d = dict(np.load(path))
        if d["X"].shape[0] == N and d["X"].shape[1] == n and "mode" in d:
            return d
    rng = np.random.default_rng(seed)
    d = gen_single_trajectories(N, rng, n=n, trans_frac=0.20)
    np.savez_compressed(path, **d)
    return d


def precompute_init(Z):
    """一次性为全部轨迹预计算前 6 帧 CV-KF 起批初始化。"""
    st0 = init_from_meas(Z[:, :LMIN])
    b0 = LMAX - LMIN
    return dict(
        pos=st0["bpos"][:, b0:].astype(np.float32),
        vel=st0["bvel"][:, b0:].astype(np.float32),
        inn=st0["binn"][:, b0:].astype(np.float32),
        R=st0["bR"][:, b0:].astype(np.float32),
        P=st0["bP"][:, b0:].astype(np.float32),
    )


def rollout_batch(model, X_np, Z_np, det_np, init_d, idx, train_mode=True,
                  bptt=16, use_nll=True, pda_noise=True, gate_alpha=1.0, gate_w=0.025):
    """整条轨迹门控感知端到端可微递推滤波 + 一次性批处理多步 NLL / 越门惩罚 / MSE 损失。"""
    dev = DEVICE
    Xt = torch.from_numpy(X_np[idx]).float().to(dev)
    Zt = torch.from_numpy(Z_np[idx]).float().to(dev)
    dt_t = torch.from_numpy(det_np[idx]).to(dev)
    N, n, _ = Xt.shape

    HT = torch.tensor([[1., 0., 0., 0.], [0., 1., 0., 0.]], device=dev)
    I4 = torch.eye(4, device=dev)
    I2 = torch.eye(2, device=dev)
    D_T = torch.tensor(D_SCALE, device=dev, dtype=torch.float32)
    W_T = torch.tensor(W_H, device=dev, dtype=torch.float32)

    h_gru = torch.zeros(model.nlayers, N, model.d, device=dev)
    ip = torch.from_numpy(init_d["pos"][idx]).to(dev)
    iv = torch.from_numpy(init_d["vel"][idx]).to(dev)
    ii = torch.from_numpy(init_d["inn"][idx]).to(dev)
    iR = torch.from_numpy(init_d["R"][idx]).to(dev)
    iP = torch.from_numpy(init_d["P"][idx]).to(dev)

    x_prev = torch.cat([ip[:, 0], iv[:, 0]], 1)
    psi_prev = torch.atan2(x_prev[:, 3], x_prev[:, 2])
    ones = torch.ones(N, device=dev)
    zeros = torch.zeros(N, device=dev)
    for j in range(1, LMIN):
        x_cur = torch.cat([ip[:, j], iv[:, j]], 1)
        P_cur = iP[:, j]
        nu_cur = ii[:, j]
        R_cur = iR[:, j]
        S_cur = P_cur[:, :2, :2] + R_cur
        f, u_fast, T4, psi_cur = step_feat_torch(x_cur, x_prev, psi_prev, nu_cur, S_cur, ones, zeros, R_cur, P_cur)
        if j < LMIN - 1:
            h_gru = model.warmup_step(f, h_gru)
        x_prev, psi_prev = x_cur, psi_cur
    x, P = x_cur, P_cur
    dtau = torch.zeros(N, device=dev)

    if train_mode and pda_noise:
        has_nb = torch.rand(N, device=dev) < 0.12
        nb_s = torch.randint(10, n - 18, (N,), device=dev)
        nb_e = nb_s + torch.randint(10, 24, (N,), device=dev)
        nb_off = (80.0 + 160.0 * torch.rand(N, device=dev)) * (2.0 * (torch.rand(N, device=dev) > 0.5).float() - 1.0)

    xs_list, Ps_list, gt_list = [], [], []
    d2_list, dm_list, cm_list = [], [], []
    if not train_mode:
        res_loc_list = []

    sqrt_gamma = float(np.sqrt(GAMMA))
    for k in range(LMIN, n):
        xs, Ps, h_gru = model.step(f, u_fast, h_gru, x, P, T4)
        if k + H - 1 < n:
            xs_list.append(xs)
            Ps_list.append(Ps)
            gt_list.append(Xt[:, k:k + H])
            if not train_mode:
                err_loc = (T4.transpose(-1, -2)[:, None] @ (Xt[:, k:k + H] - xs).unsqueeze(-1)).squeeze(-1)
                res_loc_list.append(err_loc.detach())

        xh, Ph = xs[:, 0], Ps[:, 0]
        Rk = ucm_cov_torch(xh[:, :2])
        Sk = 0.5 * (Ph[:, :2, :2] + Rk + (Ph[:, :2, :2] + Rk).transpose(-1, -2)) + 1e-2 * I2
        LS = torch.linalg.cholesky(Sk)
        Si = torch.cholesky_inverse(LS)
        K = Ph[:, :, :2] @ Si
        d_mask = dt_t[:, k].float()
        nu_t = Zt[:, k] - xh[:, :2]
        d2_t = torch.einsum("ni,nij,nj->n", nu_t, Si, nu_t)
        d2_list.append(d2_t)
        dm_list.append(d_mask)

        if train_mode and pda_noise:
            c_clean = d_mask * (0.90 + 0.10 * torch.rand(N, device=dev))
            amb = (torch.rand(N, device=dev) < 0.10)
            g = torch.randn(N, 2, device=dev)
            gn = torch.clamp(torch.linalg.norm(g, dim=-1, keepdim=True), min=1e-6)
            g = torch.where(gn ** 2 > GAMMA, g / gn * (sqrt_gamma * torch.sqrt(torch.rand(N, 1, device=dev))), g)
            nu_f = (LS.detach() @ g.unsqueeze(-1)).squeeze(-1)

            bt = torch.where(d_mask > 0.5, 0.35 + 0.55 * torch.rand(N, device=dev), zeros)
            bf = (0.15 + 0.70 * torch.rand(N, device=dev)) * (1.0 - bt)
            b_true = torch.where(amb, bt, c_clean)
            b_false = torch.where(amb, bf, zeros)

            nb_on = has_nb & (k >= nb_s) & (k < nb_e) & (torch.rand(N, device=dev) < 0.9)
            # 仅在非杂波、非邻机伴飞干扰的干净真点迹帧启用软波门衰减与越门惩罚，防止编队展布项触发过激扩门
            clean_m = d_mask * (~amb).float() * (~nb_on).float()
            cm_list.append(clean_m)
            if use_nll and gate_alpha > 0.0:
                g_soft = 0.15 + 0.85 * torch.sigmoid(0.75 * (GAMMA - torch.clamp(d2_t, max=40.0)))
                g_eff = (1.0 - gate_alpha) + gate_alpha * g_soft
                b_true = torch.where(clean_m > 0.5, b_true * g_eff, b_true)

            if nb_on.any():
                vt = Xt[:, k, 2:]
                vn = vt / torch.clamp(torch.linalg.norm(vt, dim=-1, keepdim=True), min=1.0)
                nr_v = torch.stack([-vn[:, 1], vn[:, 0]], -1)
                z_nb = Xt[:, k, :2] + nb_off.unsqueeze(-1) * nr_v + (torch.linalg.cholesky(Rk.detach()) @ torch.randn(N, 2, 1, device=dev)).squeeze(-1)
                nu_nb = z_nb - xh[:, :2]
                d2_nb = torch.einsum("ni,nij,nj->n", nu_nb, Si.detach(), nu_nb)
                d2_td = d2_t.detach()
                in_nb = nb_on & (d2_nb <= GAMMA)
                if in_nb.any():
                    nrm = 1.0 / (2.0 * np.pi * torch.sqrt(torch.clamp(torch.linalg.det(Sk.detach()), min=1e-6)))
                    lt = torch.where((d_mask > 0.5) & (d2_td <= GAMMA), 0.9 * nrm * torch.exp(-0.5 * d2_td), zeros)
                    lnb = 0.9 * nrm * torch.exp(-0.5 * d2_nb)
                    l0 = (1.0 - 0.9 * PG) * 2e-6
                    den = torch.clamp(l0 + lt + lnb, min=1e-20)
                    b_true = torch.where(in_nb, lt / den, b_true)
                    b_false = torch.where(in_nb, lnb / den, b_false)
                    nu_f = torch.where(in_nb.unsqueeze(-1), nu_nb, nu_f)

            c_k = torch.clamp(b_true + b_false, 0.0, 1.0)
            nu_k = b_true.unsqueeze(-1) * nu_t + b_false.unsqueeze(-1) * nu_f
            spread = (
                b_true[:, None, None] * (nu_t[:, :, None] * nu_t[:, None, :])
                + b_false[:, None, None] * (nu_f[:, :, None] * nu_f[:, None, :])
                - nu_k[:, :, None] * nu_k[:, None, :]
            )
            IKH = I4[None] - K @ HT[None]
            P_det = IKH @ Ph @ IKH.transpose(-1, -2) + K @ Rk @ K.transpose(-1, -2)
            P_new = (1.0 - c_k)[:, None, None] * Ph + c_k[:, None, None] * P_det + K @ spread @ K.transpose(-1, -2)
        else:
            cm_list.append(d_mask)
            c_k = d_mask
            nu_k = c_k.unsqueeze(-1) * nu_t
            IKH = I4[None] - K @ HT[None]
            P_det = IKH @ Ph @ IKH.transpose(-1, -2) + K @ Rk @ K.transpose(-1, -2)
            P_new = (1.0 - c_k)[:, None, None] * Ph + c_k[:, None, None] * P_det

        x_new = xh + (K @ nu_k.unsqueeze(-1)).squeeze(-1)
        P_new = 0.5 * (P_new + P_new.transpose(-1, -2)) + 1e-3 * I4
        dtau_new = torch.where(c_k < 0.5, dtau + 1.0, zeros)

        if train_mode and ((k - LMIN + 1) % bptt == 0):
            x_prev, psi_prev = x.detach(), psi_cur.detach()
            x, P, h_gru, dtau = x_new.detach(), P_new.detach(), h_gru.detach(), dtau_new.detach()
        else:
            x_prev, psi_prev = x, psi_cur
            x, P, dtau = x_new, P_new, dtau_new
        f, u_fast, T4, psi_cur = step_feat_torch(x, x_prev, psi_prev, nu_k.detach(), Sk.detach(), c_k, dtau, Rk.detach(), P)

    XS = torch.stack(xs_list, 1)  # [N, T_v, H, 4]
    PS = torch.stack(Ps_list, 1)  # [N, T_v, H, 4, 4]
    GT = torch.stack(gt_list, 1)  # [N, T_v, H, 4]
    D2 = torch.stack(d2_list, 1)  # [N, n-LMIN]
    DM = torch.stack(dm_list, 1)  # [N, n-LMIN]
    CM = torch.stack(cm_list, 1)  # [N, n-LMIN]
    err = (GT - XS) / D_T[None, None, :, :]

    if not use_nll:
        loss = ((err ** 2).sum(-1) * W_T[None, None, :]).sum(-1).mean()
        gate_over = ((D2 > GAMMA).float() * DM).sum() / DM.sum().clamp(min=1.0)
        if train_mode:
            return loss
        return loss.item(), gate_over.item(), torch.cat(res_loc_list, 0)

    Sig = PS / (D_T[None, None, :, :, None] * D_T[None, None, :, None, :])
    Sig = 0.5 * (Sig + Sig.transpose(-1, -2)) + 1e-3 * I4
    Lc = torch.linalg.cholesky(Sig)
    y = torch.linalg.solve_triangular(Lc, err.unsqueeze(-1), upper=False)
    maha = (y ** 2).sum((-1, -2))
    logdet = 2.0 * torch.log(torch.diagonal(Lc, dim1=-2, dim2=-1)).sum(-1)
    nll = 0.5 * (logdet + maha)
    nll_loss = (nll * W_T[None, None, :]).sum(-1).mean()

    # 单边越门保护惩罚（仅作用于无邻机/杂波拉偏的干净检测帧，d^2 超过 8.5 时施加温和扩门保护）
    gate_loss = (F.softplus(torch.clamp(D2, max=50.0) - 8.5) * CM).sum() / CM.sum().clamp(min=1.0)
    gate_over = ((D2 > GAMMA).float() * DM).sum() / DM.sum().clamp(min=1.0)
    loss = nll_loss + gate_w * gate_loss

    if train_mode:
        return loss
    return loss.item(), nll_loss.item(), gate_over.item(), torch.cat(res_loc_list, 0)


def train_kind(kind, tr, va, init_tr, init_va, epochs, bs, lr, gate_w, sub_dir, seed=0):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = RecPredNet(kind, d=128, nlayers=2).to(DEVICE)
    N = tr["X"].shape[0]
    Nv = va["X"].shape[0]
    nb = N // bs
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=max(1, epochs * nb), pct_start=0.08)
    use_nll = (kind != "mse")
    best, best_state = np.inf, None
    log = []

    for ep in range(epochs):
        model.train()
        perm = rng.permutation(N)
        t0 = time.time()
        tl = 0.0
        gate_alpha = min(1.0, max(0.0, (ep - 2) / 5.0)) if epochs >= 10 else 0.5
        for b in range(nb):
            idx = perm[b * bs:(b + 1) * bs]
            loss = rollout_batch(
                model, tr["X"], tr["Z"], tr["det"], init_tr, idx,
                train_mode=True, bptt=16, use_nll=use_nll, pda_noise=True,
                gate_alpha=gate_alpha, gate_w=gate_w)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            tl += loss.item()

        model.eval()
        vtot, vnll, vgov, vcnt = 0.0, 0.0, 0.0, 0
        vbs = max(bs, 1000)
        with torch.no_grad():
            for s in range(0, Nv, vbs):
                vidx = np.arange(s, min(Nv, s + vbs))
                out = rollout_batch(
                    model, va["X"], va["Z"], va["det"], init_va, vidx,
                    train_mode=False, use_nll=use_nll, pda_noise=False,
                    gate_alpha=1.0, gate_w=gate_w)
                if use_nll:
                    vl, vn, vg, _ = out
                else:
                    vl, vg, _ = out
                    vn = vl
                vtot += vl * len(vidx)
                vnll += vn * len(vidx)
                vgov += vg * len(vidx)
                vcnt += len(vidx)
        vl, vn, vg = vtot / vcnt, vnll / vcnt, vgov / vcnt
        msg = f"[{kind:7s}] ep{ep:02d} train={tl / nb:.4f} val={vl:.4f} nll={vn:.4f} over9={vg:.4f} ({time.time() - t0:.1f}s)"
        print(msg, flush=True)
        log.append(msg)
        if vl < best:
            best = vl
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    save_pt(model.state_dict(), os.path.join(sub_dir, f"model_{kind}.pt"))
    if kind == "mse":
        model.eval()
        rs = []
        with torch.no_grad():
            for s in range(0, Nv, bs):
                vidx = np.arange(s, min(Nv, s + bs))
                _, _, rloc = rollout_batch(model, va["X"], va["Z"], va["det"], init_va, vidx,
                                           train_mode=False, use_nll=False, pda_noise=False)
                rs.append(rloc.cpu().numpy())
        r = np.concatenate(rs, 0).astype(np.float64)
        C = np.einsum("nhi,nhj->hij", r, r) / len(r)
        C = 0.5 * (C + np.swapaxes(C, -1, -2))
        np.save(os.path.join(sub_dir, "const_cov_mse.npy"), C)
        print(f"[mse    ] saved const_cov_mse h1 diag std = {np.round(np.sqrt(np.diag(C[0])), 1)}", flush=True)
    return best, log


def train_informtp(tr, va, epochs, sub_dir, seed=0):
    """训练 InforMTP-2D（Zhao et al. 2026 适配二维无多普勒增量输入 + 漏检掩码，MSE 监督）。"""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    t0 = time.time()
    rec_tr = run_single(KFMethod(12.0), tr, np.random.default_rng(11), contaminate=False, collect=False)
    rec_va = run_single(KFMethod(12.0), va, np.random.default_rng(12), contaminate=False, collect=False)
    print(f"[informtp] prepared causal CV-KF sequences in {time.time() - t0:.1f}s", flush=True)

    seq_len = LMAX - 1
    scale = VMAX * T
    tr_pos = torch.from_numpy(rec_tr["pos"].astype(np.float32)).to(DEVICE)  # [N, n, 2]
    tr_c = torch.from_numpy((rec_tr["c"] > 0.5).astype(np.float32)).to(DEVICE)
    tr_X = torch.from_numpy(tr["X"][..., :2].astype(np.float32)).to(DEVICE)
    va_pos = torch.from_numpy(rec_va["pos"].astype(np.float32)).to(DEVICE)
    va_c = torch.from_numpy((rec_va["c"] > 0.5).astype(np.float32)).to(DEVICE)
    va_X = torch.from_numpy(va["X"][..., :2].astype(np.float32)).to(DEVICE)

    def make_batch(pos_t, c_t, X_t, ii, kk):
        # 构造右对齐 [B, seq_len, 3] 输入与 [B, H, 2] 归一化位置增量标签
        offs = torch.arange(-seq_len, 1, device=DEVICE)[None]  # [1, LMAX]
        ts = kk[:, None] + offs                                # [B, LMAX]
        val = ts >= 0
        tc = torch.clamp(ts, min=0)
        p_win = pos_t[ii[:, None], tc]                         # [B, LMAX, 2]
        c_win = c_t[ii[:, None], tc]                           # [B, LMAX]
        msk = (val[:, 1:] & val[:, :-1]).float()
        dp = (p_win[:, 1:] - p_win[:, :-1]) / scale * msk[..., None]
        obs = c_win[:, 1:] * msk
        seq = torch.cat([dp, obs[..., None]], -1)              # [B, seq_len, 3]
        # 未来 H 步真实增量（第 1 步以当前滤波位置为锚点，其余步为相邻真值增量）
        hs = kk[:, None] + torch.arange(1, H + 1, device=DEVICE)[None]
        gt_p = X_t[ii[:, None], hs]                            # [B, H, 2]
        prev_p = torch.cat([pos_t[ii, kk].unsqueeze(1), gt_p[:, :-1]], 1)
        tgt = (gt_p - prev_p) / scale
        return seq, tgt

    N, n = tr["X"].shape[:2]
    Nv = va["X"].shape[0]
    k_lo, k_hi = LMIN - 1, n - H
    model = InforMTP2DNet(seq_len=seq_len, pred_len=H, d_model=128, nhead=4, d_ff=256, dropout=0.05).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    steps_per_ep = max(80, min(350, (N * (k_hi - k_lo)) // 512 // 8))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs * steps_per_ep))
    bs = 512
    best, best_state = np.inf, None
    log = []

    # 固定验证采样索引（20,000 个窗口）
    vi = torch.from_numpy(rng.integers(0, Nv, 20000)).long().to(DEVICE)
    vk = torch.from_numpy(rng.integers(k_lo, k_hi, 20000)).long().to(DEVICE)

    for ep in range(epochs):
        model.train()
        t_ep = time.time()
        tl = 0.0
        for _ in range(steps_per_ep):
            ii = torch.randint(0, N, (bs,), device=DEVICE)
            kk = torch.randint(k_lo, k_hi, (bs,), device=DEVICE)
            seq, tgt = make_batch(tr_pos, tr_c, tr_X, ii, kk)
            pred = model(seq)
            loss = ((pred - tgt) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            tl += loss.item()
        model.eval()
        vl, vc = 0.0, 0
        with torch.no_grad():
            for s in range(0, len(vi), 1024):
                seq, tgt = make_batch(va_pos, va_c, va_X, vi[s:s + 1024], vk[s:s + 1024])
                pred = model(seq)
                vl += ((pred - tgt) ** 2).mean().item() * len(seq)
                vc += len(seq)
        vl /= vc
        msg = f"[informtp] ep{ep:02d} train={tl / steps_per_ep:.6f} val={vl:.6f} ({time.time() - t_ep:.1f}s)"
        if ep % 5 == 0 or ep == epochs - 1:
            print(msg, flush=True)
        log.append(msg)
        if vl < best:
            best = vl
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    save_pt(model.state_dict(), os.path.join(sub_dir, "model_informtp.pt"))

    # 统计验证集体坐标系经验常值协方差（用于公平评估 NLL / cov95）
    meth = InforMTPMethod(model, const_cov=None, device=DEVICE)
    rec = run_single(meth, va, np.random.default_rng(13), collect=True)
    ks = np.arange(LMIN - 1, n - H)
    v = rec["vel"][:, ks]
    psi = np.arctan2(v[..., 1], v[..., 0])
    c, s = np.cos(psi), np.sin(psi)
    T4T = np.zeros((Nv, len(ks), 4, 4))
    T4T[..., 0, 0] = T4T[..., 1, 1] = T4T[..., 2, 2] = T4T[..., 3, 3] = c
    T4T[..., 0, 1] = T4T[..., 2, 3] = s
    T4T[..., 1, 0] = T4T[..., 3, 2] = -s
    errs = np.zeros((Nv, len(ks), H, 4))
    for h in range(H):
        e = va["X"][:, ks + h + 1] - rec["px"][:, ks, h]
        errs[:, :, h] = np.einsum("nkij,nkj->nki", T4T, e)
    r = errs.reshape(-1, H, 4)
    C = np.einsum("nhi,nhj->hij", r, r) / len(r)
    C = 0.5 * (C + np.swapaxes(C, -1, -2))
    np.save(os.path.join(sub_dir, "const_cov_informtp.npy"), C)
    print(f"[informtp] saved const_cov_informtp h1 diag std = {np.round(np.sqrt(np.diag(C[0])), 1)}", flush=True)
    return best, log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ntr", type=int, default=20000)
    ap.add_argument("--nva", type=int, default=2000)
    ap.add_argument("--nte", type=int, default=2000)
    ap.add_argument("--len", type=int, default=80)
    ap.add_argument("--epochs", type=int, default=45)
    ap.add_argument("--bs", type=int, default=640)
    ap.add_argument("--lr", type=float, default=2.0e-3)
    ap.add_argument("--gate_w", type=float, default=0.025)
    ap.add_argument("--kinds", default="full,phys,nobase,delta,mse,informtp")
    ap.add_argument("--tag", default="v4_main")
    ap.add_argument("--skip_existing", action="store_true")
    args = ap.parse_args()

    print(f"DEVICE={DEVICE} | N={args.ntr}/{args.nva}/{args.nte} (len={args.len}) | ep={args.epochs} bs={args.bs} lr={args.lr} gate_w={args.gate_w}", flush=True)
    t0 = time.time()
    tr = get_data("train", args.ntr, 1001, n=args.len)
    va = get_data("val", args.nva, 1002, n=args.len)
    _ = get_data("test", args.nte, 1003, n=args.len)
    print(f"data ready in {time.time() - t0:.1f}s", flush=True)

    init_tr = precompute_init(tr["Z"])
    init_va = precompute_init(va["Z"])
    sub_dir = os.path.join(OUT, args.tag)
    os.makedirs(sub_dir, exist_ok=True)

    log_path = os.path.join(sub_dir, "train_log.txt")
    summary = {}
    all_logs = []
    for k_i, kind in enumerate(args.kinds.split(",")):
        kind = kind.strip()
        if not kind:
            continue
        ckpt = os.path.join(sub_dir, f"model_{kind}.pt")
        if args.skip_existing and os.path.exists(ckpt):
            print(f"[{kind:8s}] skipped (exists: {ckpt})", flush=True)
            continue
        if kind == "informtp":
            best, lg = train_informtp(tr, va, epochs=min(args.epochs, 40), sub_dir=sub_dir, seed=42)
        else:
            best, lg = train_kind(kind, tr, va, init_tr, init_va, args.epochs, args.bs, args.lr, args.gate_w, sub_dir, seed=42 + k_i)
        summary[kind] = best
        all_logs.extend(lg)
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write("\n".join(lg) + "\n")
    with open(os.path.join(sub_dir, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print("DONE:", summary, flush=True)


if __name__ == "__main__":
    main()
