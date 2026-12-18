"""v5.3 严格控制变量与数值可观测 GPU 训练脚本：
1. 隔离背景杂波与近距邻机增强的独立随机数流（gen_bg / gen_nb），确保开关 --use_nb 时背景杂波样本完全一致；
2. 显式支持 --loss_type {std_nll, robust_nll} 与 --use_nb {0, 1}，并逐轮记录原始标准 NLL 均值、训练损失、
   maha>36 占比、归一化协方差最小特征值分位数、裁剪前梯度范数、非有限跳过批次数与实际更新步数；
3. 支持 --seed 与 --out_name 覆盖保存名，兼容 M5/M6 单因素消融变体（direct_full_nop / direct_full_nofast 等）。
"""
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import argparse, time, json
import numpy as np
import torch
import torch.nn.functional as F
from common import *
from methods import *
from runner import run_single
from models_v5 import (
    build_recurrent_model, InforMTP2DOrigNet, InforMTP2DOrigMethod,
)

BASE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE, "outputs_v4")
OUT = os.path.join(BASE, "outputs_v5")
os.makedirs(OUT, exist_ok=True)


def load_v4_data(split, N, seed, n=80):
    path = os.path.join(DATA_DIR, f"data_{split}.npz")
    if os.path.exists(path):
        d = dict(np.load(path))
        if d["X"].shape[0] >= N and d["X"].shape[1] == n and "mode" in d:
            if d["X"].shape[0] > N:
                return {k: v[:N] for k, v in d.items()}
            return d
    rng = np.random.default_rng(seed)
    d = gen_single_trajectories(N, rng, n=n, trans_frac=0.20)
    os.makedirs(DATA_DIR, exist_ok=True)
    np.savez_compressed(path, **d)
    return d


def precompute_init(Z):
    st0 = init_from_meas(Z[:, :LMIN])
    b0 = LMAX - LMIN
    return dict(
        pos=st0["bpos"][:, b0:].astype(np.float32),
        vel=st0["bvel"][:, b0:].astype(np.float32),
        inn=st0["binn"][:, b0:].astype(np.float32),
        R=st0["bR"][:, b0:].astype(np.float32),
        P=st0["bP"][:, b0:].astype(np.float32),
    )


def rollout_batch_v5(model, X_np, Z_np, det_np, init_d, idx, train_mode=True,
                     bptt=16, pda_noise=True, st_alpha=1.0,
                     use_nb=False, loss_type="std_nll", gen_bg=None, gen_nb=None):
    """近似 PDA 增强端到端可微递推训练（严格隔离背景杂波/邻机随机流 + 完整数值监控）。"""
    dev = DEVICE
    use_nll = model.use_nll
    Xt = torch.from_numpy(X_np[idx]).float().to(dev)
    Zt = torch.from_numpy(Z_np[idx]).float().to(dev)
    dt_t = torch.from_numpy(det_np[idx]).to(dev)
    N, n, _ = Xt.shape

    HT = torch.tensor([[1., 0., 0., 0.], [0., 1., 0., 0.]], device=dev)
    I4 = torch.eye(4, device=dev)
    I2 = torch.eye(2, device=dev)
    D_T = torch.tensor(D_SCALE, device=dev, dtype=torch.float32)
    W_T = torch.tensor(W_H, device=dev, dtype=torch.float32)

    hid = model.init_hidden(N, dev)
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
            hid = model.warmup_step(f, u_fast, hid)
        x_prev, psi_prev = x_cur, psi_cur
    x, P = x_cur, P_cur
    dtau = torch.zeros(N, device=dev)

    if train_mode and pda_noise:
        # 严格隔离两个随机数流：gen_bg 专管真实泊松门内杂波，gen_nb 专管邻机增强
        # 杂波密度 λ_c ∈ [0.5, 4.2]×10^-6 m^-2（覆盖 ρ=0.5~4.2 个/km²，均值 ~2.35 个/km²）
        lam_c = (0.5 + 3.7 * torch.rand(N, device=dev, generator=gen_bg)) * 1e-6
        if use_nb:
            has_nb = torch.rand(N, device=dev, generator=gen_nb) < 0.18
            nb_s = torch.randint(10, n - 20, (N,), device=dev, generator=gen_nb)
            nb_e = nb_s + torch.randint(10, 29, (N,), device=dev, generator=gen_nb)
            nb_off = (
                (80.0 + 160.0 * torch.rand(N, device=dev, generator=gen_nb))
                * (2.0 * (torch.rand(N, device=dev, generator=gen_nb) > 0.5).float() - 1.0)
            )
        else:
            has_nb = None

    xs_list, Ps_list, gt_list = [], [], []
    d2_list, dm_list = [], []
    if not train_mode:
        res_loc_list = []

    sqrt_gamma = float(np.sqrt(GAMMA))
    pd_nom = 0.90
    for k in range(LMIN, n):
        xs, Ps, hid = model.step(f, u_fast, hid, x, P, T4)
        if not (torch.isfinite(xs).all() and torch.isfinite(Ps).all()):
            if train_mode:
                return None, dict(stage_fail=f"step_nonfinite_k{k}")
            raise RuntimeError(f"Non-finite prediction in eval at k={k}")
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
        try:
            LS = torch.linalg.cholesky(Sk)
        except RuntimeError:
            if train_mode:
                return None, dict(stage_fail=f"S_chol_fail_k{k}")
            raise
        Si = torch.cholesky_inverse(LS)
        K = Ph[:, :, :2] @ Si
        d_mask = dt_t[:, k].float()
        nu_t = Zt[:, k] - xh[:, :2]
        d2_t = torch.einsum("ni,nij,nj->n", nu_t, Si, nu_t)
        d2_list.append(d2_t)
        dm_list.append(d_mask)

        if train_mode and pda_noise:
            # 1) 真实门内泊松杂波 + 对齐 Bar-Shalom PDA 似然（真点与假点统一含 P_d 因子）
            d2_cl = torch.clamp(d2_t, max=40.0)
            sqrt_detS = torch.clamp(torch.diagonal(LS, dim1=-2, dim2=-1).prod(-1), min=1e-3)
            nrm = 1.0 / (2.0 * np.pi * sqrt_detS)
            l0 = (1.0 - pd_nom * PG) * lam_c
            lt_pda = d_mask * pd_nom * nrm * torch.exp(-0.5 * d2_cl)
            b_clean_pda = lt_pda / torch.clamp(l0 + lt_pda, min=1e-20)
            b_clean_warm = d_mask * (0.15 + 0.85 * torch.sigmoid(0.75 * (GAMMA - d2_cl)))
            b_clean = (1.0 - st_alpha) * b_clean_warm + st_alpha * b_clean_pda if use_nll else d_mask

            # 2) 按实时波门面积 V_k = π·γ·sqrt(|S_k|) 与杂波密度 λ_c 精确采样泊松假点数 m_cl ∈ {0,1,2,3}
            V_k = float(np.pi * GAMMA) * sqrt_detS.detach()
            mu_c = torch.clamp(lam_c * V_k, max=4.0)
            e_m = torch.exp(-mu_c)
            c0 = e_m
            c1 = c0 + e_m * mu_c
            c2 = c1 + e_m * (0.5 * mu_c * mu_c)
            u_cnt = torch.rand(N, device=dev, generator=gen_bg)
            m_cl = (u_cnt > c0).long() + (u_cnt > c1).long() + (u_cnt > c2).long()  # [N] in {0,1,2,3}

            # 固定形状采样 3 个门内均匀假点槽位（专用 gen_bg 随机流，不随 use_nb 变化）
            M_CL = 3
            ang = 2.0 * np.pi * torch.rand(N, M_CL, device=dev, generator=gen_bg)
            rad = sqrt_gamma * torch.sqrt(torch.rand(N, M_CL, device=dev, generator=gen_bg))
            g_dir = torch.stack([rad * torch.cos(ang), rad * torch.sin(ang)], dim=-1)  # [N, 3, 2]
            nu_f_cl = torch.einsum("nij,nmj->nmi", LS.detach(), g_dir)                 # [N, 3, 2]
            act_cl = (torch.arange(M_CL, device=dev)[None, :] < m_cl[:, None]).float() # [N, 3]
            lf_cl = act_cl * pd_nom * nrm.detach()[:, None] * torch.exp(-0.5 * (rad ** 2))

            # 3) 可选 18% 近距邻机干扰增强（专用 gen_nb 随机流，作为第 4 假点槽位）
            if use_nb:
                nb_on = has_nb & (k >= nb_s) & (k < nb_e) & (torch.rand(N, device=dev, generator=gen_nb) < pd_nom)
                nu_nb = torch.zeros(N, 2, device=dev)
                lnb = torch.zeros(N, device=dev)
                if nb_on.any():
                    vt = Xt[:, k, 2:]
                    vn = vt / torch.clamp(torch.linalg.norm(vt, dim=-1, keepdim=True), min=1.0)
                    nr_v = torch.stack([-vn[:, 1], vn[:, 0]], -1)
                    eps_nb = torch.randn(N, 2, 1, device=dev, generator=gen_nb)
                    z_nb = Xt[:, k, :2] + nb_off.unsqueeze(-1) * nr_v + (
                        torch.linalg.cholesky(Rk.detach()) @ eps_nb
                    ).squeeze(-1)
                    nu_nb_all = z_nb - xh[:, :2]
                    d2_nb = torch.einsum("ni,nij,nj->n", nu_nb_all, Si.detach(), nu_nb_all)
                    in_nb = nb_on & (d2_nb <= GAMMA)
                    if in_nb.any():
                        nu_nb = torch.where(in_nb.unsqueeze(-1), nu_nb_all, nu_nb)
                        lnb = torch.where(in_nb, pd_nom * nrm.detach() * torch.exp(-0.5 * torch.clamp(d2_nb, max=40.0)), lnb)
                lf_all = torch.cat([lf_cl, lnb.unsqueeze(-1)], dim=-1)           # [N, 4]
                nu_all = torch.cat([nu_f_cl, nu_nb.unsqueeze(1)], dim=1)         # [N, 4, 2]
                has_false = (m_cl > 0) | (lnb > 0)
            else:
                lf_all = lf_cl                                                   # [N, 3]
                nu_all = nu_f_cl                                                 # [N, 3, 2]
                has_false = (m_cl > 0)

            den_all = torch.clamp(l0 + lt_pda + lf_all.sum(dim=-1), min=1e-20)
            b_true = torch.where(has_false, lt_pda / den_all, b_clean)
            b_false_all = torch.where(has_false.unsqueeze(-1), lf_all / den_all.unsqueeze(-1), torch.zeros_like(lf_all))

            c_k = torch.clamp(b_true + b_false_all.sum(dim=-1), 0.0, 1.0)
            nu_k = b_true.unsqueeze(-1) * nu_t + (b_false_all.unsqueeze(-1) * nu_all).sum(dim=1)
            bt_s = b_true.detach()
            bf_s = b_false_all.detach()
            nut_s = torch.clamp(nu_t.detach(), -600.0, 600.0)
            nuf_s = torch.clamp(nu_all.detach(), -600.0, 600.0)
            nuk_s = bt_s.unsqueeze(-1) * nut_s + (bf_s.unsqueeze(-1) * nuf_s).sum(dim=1)
            spread = (
                bt_s[:, None, None] * (nut_s[:, :, None] * nut_s[:, None, :])
                + torch.einsum("nm,nmi,nmj->nij", bf_s, nuf_s, nuf_s)
                - nuk_s[:, :, None] * nuk_s[:, None, :]
            )
            IKH = I4[None] - K @ HT[None]
            P_det = IKH @ Ph @ IKH.transpose(-1, -2) + K @ Rk @ K.transpose(-1, -2)
            P_new = (1.0 - c_k.detach())[:, None, None] * Ph + c_k.detach()[:, None, None] * P_det + K @ spread @ K.transpose(-1, -2)
        else:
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
            x, P, dtau = x_new.detach(), P_new.detach(), dtau_new.detach()
            hid = model.detach_hidden(hid)
        else:
            x_prev, psi_prev = x, psi_cur
            x, P, dtau = x_new, P_new, dtau_new
        f, u_fast, T4, psi_cur = step_feat_torch(x, x_prev, psi_prev, nu_k.detach(), Sk.detach(), c_k, dtau, Rk.detach(), P)

    XS = torch.stack(xs_list, 1)
    PS = torch.stack(Ps_list, 1)
    GT = torch.stack(gt_list, 1)
    D2 = torch.stack(d2_list, 1)
    DM = torch.stack(dm_list, 1)
    err = (GT - XS) / D_T[None, None, :, :]
    gate_over = ((D2 > GAMMA).float() * DM).sum() / DM.sum().clamp(min=1.0)

    if not use_nll:
        loss = ((err ** 2).sum(-1) * W_T[None, None, :]).sum(-1).mean()
        if train_mode:
            return loss, dict(stage_fail=None, raw_nll=float(loss.item()), train_loss=float(loss.item()),
                              frac_maha36=0.0, maha_p99=0.0, maha_max=0.0, min_eig_min=1.0, min_eig_p01=1.0)
        h1_se = ((GT[:, :, 0, :2] - XS[:, :, 0, :2]) ** 2).sum(-1).mean().item()
        h5_se = ((GT[:, :, 4, :2] - XS[:, :, 4, :2]) ** 2).sum(-1).mean().item()
        return loss.item(), gate_over.item(), h1_se, h5_se, torch.cat(res_loc_list, 0)

    Sig = PS / (D_T[None, None, :, :, None] * D_T[None, None, :, None, :])
    Sig = 0.5 * (Sig + Sig.transpose(-1, -2)) + 1e-3 * I4
    try:
        Lc = torch.linalg.cholesky(Sig)
        y = torch.linalg.solve_triangular(Lc, err.unsqueeze(-1), upper=False)
    except RuntimeError:
        if train_mode:
            return None, dict(stage_fail="Sig_chol_fail")
        raise
    maha = (y ** 2).sum((-1, -2))
    logdet = 2.0 * torch.log(torch.diagonal(Lc, dim1=-2, dim2=-1)).sum(-1)
    raw_nll_t = 0.5 * (logdet + maha)
    raw_nll_mean = (raw_nll_t * W_T[None, None, :]).sum(-1).mean()

    if train_mode and loss_type == "robust_nll":
        maha_eff = torch.where(maha <= 36.0, maha, 36.0 + 12.0 * torch.log1p((maha - 36.0) / 12.0))
        nll = 0.5 * (logdet + maha_eff)
        loss = (nll * W_T[None, None, :]).sum(-1).mean()
    else:
        loss = raw_nll_mean

    with torch.no_grad():
        maha_flat = maha.detach().reshape(-1)
        eigs_sub = torch.linalg.eigvalsh(Sig[:, ::4].detach())[..., 0].reshape(-1)
        bstats = dict(
            stage_fail=None,
            raw_nll=float(raw_nll_mean.detach().item()),
            train_loss=float(loss.detach().item()),
            frac_maha36=float((maha_flat > 36.0).float().mean().item()),
            maha_p99=float(torch.quantile(maha_flat, 0.99).item()) if torch.isfinite(maha_flat).all() else float("nan"),
            maha_max=float(maha_flat.max().item()) if torch.isfinite(maha_flat).all() else float("nan"),
            min_eig_min=float(eigs_sub.min().item()) if torch.isfinite(eigs_sub).all() else float("nan"),
            min_eig_p01=float(torch.quantile(eigs_sub, 0.01).item()) if torch.isfinite(eigs_sub).all() else float("nan"),
        )

    if train_mode:
        return loss, bstats
    h1_se = ((GT[:, :, 0, :2] - XS[:, :, 0, :2]) ** 2).sum(-1).mean().item()
    h5_se = ((GT[:, :, 4, :2] - XS[:, :, 4, :2]) ** 2).sum(-1).mean().item()
    return loss.item(), raw_nll_mean.item(), gate_over.item(), h1_se, h5_se, bstats, torch.cat(res_loc_list, 0)


def train_recurrent(kind, tr, va, init_tr, init_va, epochs, bs, lr, sub_dir,
                    seed=42, use_nb=False, loss_type="std_nll", out_name=None, max_batches=0, stop_ep=0):
    save_name = out_name or kind
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    model = build_recurrent_model(kind, d=128, nlayers=2).to(DEVICE)
    n_par = sum(p.numel() for p in model.parameters())
    print(f"[{save_name:16s}] kind={kind} params={n_par:,} | ep={epochs} (stop={stop_ep or epochs}) bs={bs} lr={lr} "
          f"seed={seed} nb={int(use_nb)} loss={loss_type}", flush=True)

    N = tr["X"].shape[0]
    Nv = va["X"].shape[0]
    nb = max(1, N // bs)
    if max_batches > 0:
        nb = min(nb, max_batches)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=max(1, epochs * nb), pct_start=0.08)
    best, best_ep, best_state = np.inf, -1, None
    log = []
    ep_records = []
    first_anomaly = None
    run_eps = min(epochs, stop_ep) if stop_ep > 0 else epochs

    for ep in range(run_eps):
        model.train()
        perm = rng.permutation(N)
        t0 = time.time()
        tl_sum, rnll_sum, m36_sum = 0.0, 0.0, 0.0
        maha_p99s, maha_maxs, eig_mins, eig_p01s, gnorms = [], [], [], [], []
        skip_chol, skip_loss, skip_grad, n_ok = 0, 0, 0, 0
        # 课程过渡：前 4 轮温和软门起飞，第 4~10 轮平滑过渡到 100% 近似贝叶斯 PDA 权重
        if epochs >= 12:
            st_alpha = min(1.0, max(0.0, (ep - 4) / 6.0))
        else:
            st_alpha = 0.0 if ep == 0 else min(1.0, ep / max(1, epochs - 1))

        for b in range(nb):
            idx = perm[b * bs:(b + 1) * bs]
            gen_bg = torch.Generator(device=DEVICE)
            gen_bg.manual_seed(int(seed) * 1000003 + ep * 1009 + b * 17 + 1)
            gen_nb = torch.Generator(device=DEVICE)
            gen_nb.manual_seed(int(seed) * 1000003 + ep * 1009 + b * 17 + 2)

            loss, bstats = rollout_batch_v5(
                model, tr["X"], tr["Z"], tr["det"], init_tr, idx,
                train_mode=True, bptt=16, pda_noise=True, st_alpha=st_alpha,
                use_nb=use_nb, loss_type=loss_type, gen_bg=gen_bg, gen_nb=gen_nb)
            if loss is None:
                skip_chol += 1
                if first_anomaly is None:
                    first_anomaly = dict(ep=ep, batch=b, stage=bstats.get("stage_fail"))
                opt.zero_grad(set_to_none=True)
                continue
            if not torch.isfinite(loss):
                skip_loss += 1
                if first_anomaly is None:
                    first_anomaly = dict(ep=ep, batch=b, stage="nonfinite_loss",
                                         maha_max=bstats.get("maha_max"), min_eig_min=bstats.get("min_eig_min"))
                opt.zero_grad(set_to_none=True)
                continue
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            gn_val = float(gn.item()) if torch.is_tensor(gn) else float(gn)
            if not np.isfinite(gn_val):
                skip_grad += 1
                if first_anomaly is None:
                    first_anomaly = dict(ep=ep, batch=b, stage="nonfinite_grad",
                                         raw_nll=bstats.get("raw_nll"), maha_max=bstats.get("maha_max"),
                                         min_eig_min=bstats.get("min_eig_min"))
                opt.zero_grad(set_to_none=True)
                continue
            opt.step()
            sched.step()
            tl_sum += bstats["train_loss"]
            rnll_sum += bstats["raw_nll"]
            m36_sum += bstats["frac_maha36"]
            maha_p99s.append(bstats["maha_p99"])
            maha_maxs.append(bstats["maha_max"])
            eig_mins.append(bstats["min_eig_min"])
            eig_p01s.append(bstats["min_eig_p01"])
            gnorms.append(gn_val)
            n_ok += 1

        tl = tl_sum / max(n_ok, 1)
        rnll = rnll_sum / max(n_ok, 1)
        m36 = m36_sum / max(n_ok, 1)
        gmax = float(max(gnorms)) if gnorms else float("nan")
        gp95 = float(np.percentile(gnorms, 95)) if gnorms else float("nan")
        mp99 = float(np.nanmean(maha_p99s)) if maha_p99s else float("nan")
        mmax = float(np.nanmax(maha_maxs)) if maha_maxs else float("nan")
        emin = float(np.nanmin(eig_mins)) if eig_mins else float("nan")
        ep01 = float(np.nanmean(eig_p01s)) if eig_p01s else float("nan")

        model.eval()
        vtot, vnll, vgov, vh1, vh5, vcnt = 0.0, 0.0, 0.0, 0.0, 0.0, 0
        vbs = max(bs, 500)
        with torch.no_grad():
            for s in range(0, Nv, vbs):
                vidx = np.arange(s, min(Nv, s + vbs))
                out = rollout_batch_v5(
                    model, va["X"], va["Z"], va["det"], init_va, vidx,
                    train_mode=False, pda_noise=False, st_alpha=1.0,
                    use_nb=False, loss_type="std_nll")
                if model.use_nll:
                    vl, vn, vg, h1_se, h5_se, _, _ = out
                else:
                    vl, vg, h1_se, h5_se, _ = out
                    vn = vl
                w = len(vidx)
                vtot += vl * w
                vnll += vn * w
                vgov += vg * w
                vh1 += h1_se * w
                vh5 += h5_se * w
                vcnt += w
        vl, vn, vg = vtot / vcnt, vnll / vcnt, vgov / vcnt
        val_h1, val_h5 = float(np.sqrt(vh1 / vcnt)), float(np.sqrt(vh5 / vcnt))
        dt_ep = time.time() - t0
        msg = (f"[{save_name:16s}] ep{ep:02d} (st={st_alpha:.2f}) "
               f"loss={tl:.4f} rawNLL={rnll:.4f} val={vl:.4f} h1={val_h1:.1f} h5={val_h5:.1f} "
               f"m36={m36:.4f} mp99={mp99:.1f} emin={emin:.4f} gmax={gmax:.2f} "
               f"ok={n_ok}/{nb} skip(c/l/g)={skip_chol}/{skip_loss}/{skip_grad} ({dt_ep:.1f}s)")
        print(msg, flush=True)
        log.append(msg)
        ep_records.append(dict(
            ep=ep, st_alpha=st_alpha, train_loss=tl, raw_nll=rnll, val_nll=vl,
            val_h1_rmse=val_h1, val_h5_rmse=val_h5, gate_over=vg,
            frac_maha36=m36, maha_p99=mp99, maha_max=mmax,
            min_eig_min=emin, min_eig_p01=ep01, grad_preclip_max=gmax, grad_preclip_p95=gp95,
            n_ok=n_ok, n_total=nb, skip_chol=skip_chol, skip_loss=skip_loss, skip_grad=skip_grad,
            sec=dt_ep,
        ))
        if np.isfinite(vl) and vl < best:
            best = vl
            best_ep = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is None:
        raise RuntimeError(f"[{save_name}] No finite validation epoch achieved!")
    model.load_state_dict(best_state)
    save_pt(model.state_dict(), os.path.join(sub_dir, f"model_{save_name}.pt"))
    diag_out = dict(
        save_name=save_name, kind=kind, params=n_par, epochs=epochs, bs=bs, lr=lr,
        seed=seed, use_nb=bool(use_nb), loss_type=loss_type,
        best_val_nll=float(best), best_ep=int(best_ep),
        total_ok_steps=int(sum(r["n_ok"] for r in ep_records)),
        total_skip_chol=int(sum(r["skip_chol"] for r in ep_records)),
        total_skip_loss=int(sum(r["skip_loss"] for r in ep_records)),
        total_skip_grad=int(sum(r["skip_grad"] for r in ep_records)),
        total_sec=float(sum(r["sec"] for r in ep_records)),
        first_anomaly=first_anomaly,
        epochs_log=ep_records,
    )
    with open(os.path.join(sub_dir, f"diag_{save_name}.json"), "w", encoding="utf-8") as fh:
        json.dump(diag_out, fh, indent=2, ensure_ascii=False)

    if not model.use_nll:
        model.eval()
        rs = []
        with torch.no_grad():
            for s in range(0, Nv, bs):
                vidx = np.arange(s, min(Nv, s + bs))
                _, _, _, _, rloc = rollout_batch_v5(model, va["X"], va["Z"], va["det"], init_va, vidx,
                                                    train_mode=False, pda_noise=False, st_alpha=1.0)
                rs.append(rloc.cpu().numpy())
        r = np.concatenate(rs, 0).astype(np.float64)
        C = np.einsum("nhi,nhj->hij", r, r) / len(r)
        C = 0.5 * (C + np.swapaxes(C, -1, -2))
        np.save(os.path.join(sub_dir, f"const_cov_{save_name}.npy"), C)
        print(f"[{save_name:16s}] saved const_cov_{save_name} h1 diag std = {np.round(np.sqrt(np.diag(C[0])), 1)}", flush=True)
    return best, log


def train_informtp_orig(tr, va, epochs, sub_dir, seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    t0 = time.time()
    tr_full = {**tr, "det": np.ones_like(tr["det"], dtype=bool)}
    va_full = {**va, "det": np.ones_like(va["det"], dtype=bool)}
    rec_tr = run_single(KFMethod(12.0), tr_full, np.random.default_rng(11), contaminate=False, collect=False)
    rec_va = run_single(KFMethod(12.0), va_full, np.random.default_rng(12), contaminate=False, collect=False)
    print(f"[informtp   ] prepared Pd=1.0 causal CV-KF sequences in {time.time() - t0:.1f}s", flush=True)

    seq_len = LMAX - 1
    scale = VMAX * T
    tr_pos = torch.from_numpy(rec_tr["pos"].astype(np.float32)).to(DEVICE)
    tr_X = torch.from_numpy(tr["X"][..., :2].astype(np.float32)).to(DEVICE)
    va_pos = torch.from_numpy(rec_va["pos"].astype(np.float32)).to(DEVICE)
    va_X = torch.from_numpy(va["X"][..., :2].astype(np.float32)).to(DEVICE)

    def make_batch(pos_t, X_t, ii, kk):
        offs = torch.arange(-seq_len, 1, device=DEVICE)[None]
        ts = kk[:, None] + offs
        val = ts >= 0
        tc = torch.clamp(ts, min=0)
        p_win = pos_t[ii[:, None], tc]
        msk = (val[:, 1:] & val[:, :-1]).float()
        dp = (p_win[:, 1:] - p_win[:, :-1]) / scale * msk[..., None]
        hs = kk[:, None] + torch.arange(1, H + 1, device=DEVICE)[None]
        gt_p = X_t[ii[:, None], hs]
        prev_p = torch.cat([pos_t[ii, kk].unsqueeze(1), gt_p[:, :-1]], 1)
        tgt = (gt_p - prev_p) / scale
        return dp, tgt

    N, n = tr["X"].shape[:2]
    Nv = va["X"].shape[0]
    k_lo, k_hi = LMIN - 1, n - H
    model = InforMTP2DOrigNet(seq_len=seq_len, pred_len=H, d_model=128, nhead=4, d_ff=256, dropout=0.05).to(DEVICE)
    n_par = sum(p.numel() for p in model.parameters())
    print(f"[informtp   ] params={n_par:,} | Pd=1.0 faithful Ablation-2 training", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    steps_per_ep = max(80, min(350, (N * (k_hi - k_lo)) // 512 // 8))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs * steps_per_ep))
    bs = 512
    best, best_state = np.inf, None
    log = []

    vi = torch.from_numpy(rng.integers(0, Nv, 20000)).long().to(DEVICE)
    vk = torch.from_numpy(rng.integers(k_lo, k_hi, 20000)).long().to(DEVICE)

    for ep in range(epochs):
        model.train()
        t_ep = time.time()
        tl = 0.0
        for _ in range(steps_per_ep):
            ii = torch.randint(0, N, (bs,), device=DEVICE)
            kk = torch.randint(k_lo, k_hi, (bs,), device=DEVICE)
            seq, tgt = make_batch(tr_pos, tr_X, ii, kk)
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
                seq, tgt = make_batch(va_pos, va_X, vi[s:s + 1024], vk[s:s + 1024])
                pred = model(seq)
                vl += ((pred - tgt) ** 2).mean().item() * len(seq)
                vc += len(seq)
        vl /= vc
        msg = f"[informtp   ] ep{ep:02d} train={tl / steps_per_ep:.6f} val={vl:.6f} ({time.time() - t_ep:.1f}s)"
        if ep % 5 == 0 or ep == epochs - 1:
            print(msg, flush=True)
        log.append(msg)
        if vl < best:
            best = vl
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    save_pt(model.state_dict(), os.path.join(sub_dir, "model_informtp.pt"))

    meth = InforMTP2DOrigMethod(model, const_cov=None, device=DEVICE)
    rec = run_single(meth, va_full, np.random.default_rng(13), collect=True)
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
        e = va_full["X"][:, ks + h + 1] - rec["px"][:, ks, h]
        errs[:, :, h] = np.einsum("nkij,nkj->nki", T4T, e)
    r = errs.reshape(-1, H, 4)
    C = np.einsum("nhi,nhj->hij", r, r) / len(r)
    C = 0.5 * (C + np.swapaxes(C, -1, -2))
    np.save(os.path.join(sub_dir, "const_cov_informtp.npy"), C)
    print(f"[informtp   ] saved const_cov_informtp (Pd=1.0) h1 diag std = {np.round(np.sqrt(np.diag(C[0])), 1)}", flush=True)
    return best, log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ntr", type=int, default=20000)
    ap.add_argument("--nva", type=int, default=2000)
    ap.add_argument("--nte", type=int, default=2000)
    ap.add_argument("--len", type=int, default=80)
    ap.add_argument("--epochs", type=int, default=36)
    ap.add_argument("--bs", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--use_nb", type=int, default=0, choices=[0, 1])
    ap.add_argument("--loss_type", default="std_nll", choices=["std_nll", "robust_nll"])
    ap.add_argument("--kinds", default="direct_full,phys_add,grud")
    ap.add_argument("--out_name", default="", help="单模型训练时自定义权重保存后缀（例如 phys_add_nb）")
    ap.add_argument("--tag", default="v5_3_formal")
    ap.add_argument("--max_batches", type=int, default=0)
    ap.add_argument("--stop_ep", type=int, default=0, help="按 epochs 设定学习率曲线，但提前在 stop_ep 轮结束（用于高 lr 探路测试）")
    ap.add_argument("--skip_existing", action="store_true")
    args = ap.parse_args()

    print(f"v5.3 TRAIN | DEVICE={DEVICE} | N={args.ntr}/{args.nva}/{args.nte} (len={args.len}) | "
          f"ep={args.epochs} bs={args.bs} lr={args.lr} seed={args.seed} nb={args.use_nb} loss={args.loss_type}", flush=True)
    t0 = time.time()
    tr = load_v4_data("train", args.ntr, 1001, n=args.len)
    va = load_v4_data("val", args.nva, 1002, n=args.len)
    _ = load_v4_data("test", args.nte, 1003, n=args.len)
    print(f"data loaded in {time.time() - t0:.1f}s", flush=True)

    init_tr = precompute_init(tr["Z"])
    init_va = precompute_init(va["Z"])
    sub_dir = os.path.join(OUT, args.tag)
    os.makedirs(sub_dir, exist_ok=True)
    log_path = os.path.join(sub_dir, "train_log.txt")
    summary_path = os.path.join(sub_dir, "summary.json")
    summary = json.load(open(summary_path, encoding="utf-8")) if os.path.exists(summary_path) else {}

    kind_list = [k.strip() for k in args.kinds.split(",") if k.strip()]
    if args.out_name and len(kind_list) != 1:
        raise ValueError("--out_name 仅支持配合单个 --kinds 使用")

    for kind in kind_list:
        save_name = args.out_name or kind
        ckpt = os.path.join(sub_dir, f"model_{save_name}.pt")
        if args.skip_existing and os.path.exists(ckpt):
            print(f"[{save_name:16s}] skipped (exists: {ckpt})", flush=True)
            continue
        if kind == "informtp":
            best, lg = train_informtp_orig(tr, va, epochs=min(max(args.epochs, 3), 40), sub_dir=sub_dir, seed=args.seed)
        else:
            ep_use = min(args.epochs, 32) if kind == "lstm" else args.epochs
            best, lg = train_recurrent(
                kind, tr, va, init_tr, init_va, ep_use, args.bs, args.lr, sub_dir,
                seed=args.seed, use_nb=bool(args.use_nb), loss_type=args.loss_type,
                out_name=save_name, max_batches=args.max_batches, stop_ep=args.stop_ep)
        summary[save_name] = dict(
            kind=kind, best_val_nll=float(best), seed=args.seed,
            use_nb=bool(args.use_nb), loss_type=args.loss_type, epochs=args.epochs,
        )
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write("\n".join(lg) + "\n")
        with open(summary_path, "w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2, ensure_ascii=False)
    print("v5.3 TRAIN DONE:", summary, flush=True)


if __name__ == "__main__":
    main()
