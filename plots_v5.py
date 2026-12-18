"""v5.1 正式对比与协方差结构对照高质量可视化脚本：
- 主对比图仅展示 7 组正式对比方法（CV-KF / IMM / LSTM / InforMTP-2D / GRU-D / Phys-GRU-Calib / Phys-Mamba-Calib）
- 新增专门的图 9（协方差结构三向对照：Direct-Full M5 vs Phys-Add M6 vs Phys-Calib）
- 统一实线 + 差异化标记点型；轨迹图全部采用“宏观同图叠加 + 局部放大双视图”
"""
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import json, pickle, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from common import *

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 120

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "outputs_v5")
FIG = os.path.join(BASE, "figures", "v5_1_formal")

MAIN_ORDER = ["kf", "imm", "lstm", "informtp", "grud", "phys_calib", "mamba_calib"]
COV_ORDER = ["imm", "direct_full", "phys_add", "phys_calib", "mamba_calib"]
NAMES = {
    "kf": "CV-KF",
    "imm": "IMM",
    "lstm": "LSTM",
    "informtp": "InforMTP-2D",
    "grud": "GRU-D",
    "direct_full": "M5 直接全秩",
    "phys_add": "M6 物理加性",
    "phys_calib": "Phys-GRU-Calib（本文）",
    "mamba_calib": "Phys-Mamba-Calib（本文）",
}
COL = {
    "kf": "#7f7f7f",
    "imm": "#8c564b",
    "lstm": "#1f77b4",
    "informtp": "#17becf",
    "grud": "#ff7f0e",
    "direct_full": "#9467bd",
    "phys_add": "#e377c2",
    "phys_calib": "#2ca02c",
    "mamba_calib": "#d62728",
}
MRK = {
    "kf": "v",
    "imm": "s",
    "lstm": "^",
    "informtp": "D",
    "grud": "P",
    "direct_full": "X",
    "phys_add": "h",
    "phys_calib": "o",
    "mamba_calib": "*",
}


def _best_ours(keys, res=None):
    if "mamba_calib" in keys and "phys_calib" in keys and res is not None and "open" in res:
        return "mamba_calib" if res["open"]["mamba_calib"]["per_h"]["nll4"][0] <= res["open"]["phys_calib"]["per_h"]["nll4"][0] else "phys_calib"
    return "mamba_calib" if "mamba_calib" in keys else ("phys_calib" if "phys_calib" in keys else keys[-1])


def _draw_box(ax, x0, x1, y0, y1, color="#333333", label=None):
    rect = Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=color, lw=1.3, ls="--", zorder=9)
    ax.add_patch(rect)
    if label:
        ax.text(x0 + 0.04 * (x1 - x0), y1 - 0.05 * (y1 - y0), label,
                va="top", ha="left", fontsize=8.5, fontweight="bold", color=color,
                bbox=dict(boxstyle="round,pad=0.16", fc="white", ec=color, alpha=0.88), zorder=10)


def pick_single_example(ex):
    det, amag, mode = ex["det"], ex["amag"], ex["mode"]
    best, bi, best_miss = -1.0, 0, (40, 42)
    for i in range(det.shape[0]):
        miss = ~det[i, 14:66]
        if not miss.any():
            continue
        runs = np.diff(np.concatenate([[0], miss.astype(int), [0]]))
        ss, ee = np.where(runs == 1)[0] + 14, np.where(runs == -1)[0] + 14
        lens = ee - ss
        jmax = int(np.argmax(lens))
        L = int(lens[jmax])
        if L < 2:
            continue
        ms, me = int(ss[jmax]), int(ee[jmax] - 1)
        local_a = float(amag[i, max(0, ms - 6):min(len(amag[i]), me + 8)].max())
        peak_a = float(amag[i, 16:62].max())
        score = L * 18.0 + min(local_a, 25.0) * 1.6 + min(peak_a, 25.0) + (8.0 if (mode[i] == 2).sum() >= 10 else 0.0)
        if score > best:
            best, bi, best_miss = score, i, (ms, me)
    return bi, best_miss


def fig1_single_prediction(ex, res):
    i, (ms, me) = pick_single_example(ex)
    X, Z, det, amag = ex["X"][i], ex["Z"][i], ex["det"][i], ex["amag"][i]
    k0, k1 = 10, min(68, X.shape[0] - 6)
    org = X[k0, :2]
    show = [k for k in ["imm", "lstm", "informtp", "grud", "phys_calib", "mamba_calib"] if k in ex["example"]]
    ours_k = _best_ours(show, res)

    am_cand = amag.copy()
    am_cand[:max(k0 + 8, 18)] = 0
    am_cand[min(k1 - 6, 58):] = 0
    am_cand[max(0, ms - 7):min(len(am_cand), me + 8)] = 0
    k_turn = int(np.argmax(am_cand))
    if am_cand[k_turn] < 5.0:
        k_turn = int(np.argmax(amag[k0 + 6:k1 - 6])) + k0 + 6

    fig = plt.figure(figsize=(16.5, 9.5))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.25, 1.0])

    ax_m = fig.add_subplot(gs[0, 0])
    kk = np.arange(k0, k1 + 1)
    d = det[kk]
    ax_m.plot((X[kk, 0] - org[0]) / 1e3, (X[kk, 1] - org[1]) / 1e3, "k-", lw=2.0, label="真实航迹", zorder=6)
    ax_m.plot((Z[kk[d], 0] - org[0]) / 1e3, (Z[kk[d], 1] - org[1]) / 1e3, ".", color="0.65", ms=3.8, label="雷达 UCM 点迹", zorder=2)
    ax_m.plot((X[kk[~d], 0] - org[0]) / 1e3, (X[kk[~d], 1] - org[1]) / 1e3, "x", color="#e67e22", ms=6.0, mew=1.6, label="漏检真值位置", zorder=8)
    for k in show:
        px1 = ex["example"][k]["px"][i, kk - 1, 0, :2]
        lw = 1.9 if k in ("phys_calib", "mamba_calib") else 1.25
        ax_m.plot((px1[:, 0] - org[0]) / 1e3, (px1[:, 1] - org[1]) / 1e3, "-", color=COL[k], lw=lw, alpha=0.92,
                  label=NAMES[k], zorder=5 if k in ("phys_calib", "mamba_calib") else 4)
    ax_m.set_aspect("equal", adjustable="datalim")
    ax_m.set_xlabel("相对 x (km)")
    ax_m.set_ylabel("相对 y (km)")
    ax_m.set_title("单目标 1 步预测宏观全貌（同图叠加）", fontsize=10.5)
    ax_m.legend(fontsize=7.2, ncol=2, loc="best")
    ax_m.grid(alpha=0.28)

    zoom_specs = [
        (gs[0, 1], max(k0 + 1, k_turn - 4), min(k1, k_turn + 5), f"局部放大 A：强机动转弯段（帧 {k_turn-4}–{k_turn+5}）", "A", "#2980b9"),
        (gs[0, 2], max(k0 + 1, ms - 2), min(k1, me + 4), f"局部放大 B：连续漏检及恢复段（漏检帧 {ms}–{me}）", "B", "#c0392b"),
    ]
    for gpos, zs, ze, ztitle, tag_lbl, bcol in zoom_specs:
        ax_z = fig.add_subplot(gpos)
        kz = np.arange(zs, ze + 1)
        dz = det[kz]
        pts_gt = (X[kz, :2] - org) / 1e3
        ax_z.plot(pts_gt[:, 0], pts_gt[:, 1], "k-o", lw=2.0, ms=3.5, label="真实航迹", zorder=7)
        ax_z.plot((Z[kz[dz], 0] - org[0]) / 1e3, (Z[kz[dz], 1] - org[1]) / 1e3, ".", color="0.55", ms=5.5, label="雷达点迹", zorder=2)
        if (~dz).any():
            ax_z.plot((X[kz[~dz], 0] - org[0]) / 1e3, (X[kz[~dz], 1] - org[1]) / 1e3, "x", color="#e67e22", ms=8.0, mew=2.0, label="漏检真值", zorder=9)
        all_p = [pts_gt]
        for k in show:
            px1 = (ex["example"][k]["px"][i, kz - 1, 0, :2] - org) / 1e3
            lw = 2.0 if k in ("phys_calib", "mamba_calib") else 1.35
            ax_z.plot(px1[:, 0], px1[:, 1], "-", marker=MRK[k], color=COL[k], lw=lw, ms=4.2, alpha=0.92,
                      label=NAMES[k], zorder=6 if k in ("phys_calib", "mamba_calib") else 4)
            all_p.append(px1)
        all_p = np.concatenate(all_p, axis=0)
        lo, hi = all_p.min(0), all_p.max(0)
        pad = max(0.22, 0.14 * float((hi - lo).max()))
        cx, cy = 0.5 * (lo + hi)
        half = 0.5 * float((hi - lo).max()) + pad
        ax_z.set_xlim(cx - half, cx + half)
        ax_z.set_ylim(cy - half, cy + half)
        ax_z.set_aspect("equal")
        ax_z.set_xlabel("相对 x (km)")
        ax_z.set_ylabel("相对 y (km)")
        ax_z.set_title(ztitle, fontsize=10.0)
        ax_z.grid(alpha=0.3)
        _draw_box(ax_m, cx - half, cx + half, cy - half, cy + half, color=bcol, label=tag_lbl)

    for col_idx, (h_idx, h_title) in enumerate([
        (0, "1 步预测位置误差随时间演化（含本文 95% 置信包络阴影）"),
        (4, "5 步外推位置误差随时间演化"),
    ]):
        ax_e = fig.add_subplot(gs[1, 0:2] if col_idx == 0 else gs[1, 2])
        ks_e = np.arange(LMIN, X.shape[0] - h_idx - 1)
        for k in show:
            err = np.linalg.norm(X[ks_e + h_idx + 1, :2] - ex["example"][k]["px"][i, ks_e, h_idx, :2], axis=1)
            lw = 2.0 if k in ("phys_calib", "mamba_calib") else 1.3
            ax_e.plot(ks_e + h_idx + 1, err, "-", color=COL[k], lw=lw, label=NAMES[k], zorder=5 if k in ("phys_calib", "mamba_calib") else 3)
            if col_idx == 0 and k == ours_k:
                lam = np.linalg.eigvalsh(ex["example"][k]["pP"][i, ks_e, 0, :2, :2])[:, -1]
                r95 = np.sqrt(5.991 * lam)
                ax_e.fill_between(ks_e + 1, 0.0, r95, color=COL[k], alpha=0.11, label=f"{NAMES[k]} 95%置信包络")
        for km in np.where(~det)[0]:
            ax_e.axvspan(km - 0.45, km + 0.45, color="#f39c12", alpha=0.22, lw=0)
        for ka in np.where(amag > 12.0)[0]:
            ax_e.axvspan(ka - 0.5, ka + 0.5, color="#27ae60", alpha=0.07, lw=0)
        ax_e.set_xlabel("帧号（橙带：漏检帧；浅绿：强机动 |a|>12 m/s²）")
        ax_e.set_ylabel("预测位置误差 (m)")
        ax_e.set_title(h_title, fontsize=10.0)
        ax_e.legend(fontsize=7.2, ncol=2 if col_idx == 0 else 1, loc="upper right", framealpha=0.88)
        ax_e.grid(alpha=0.3)

    fig.suptitle(f"纯单目标预测对比（测试轨迹 #{i}，无杂波/无多目标关联，仅比较预测器本体精度与漏检恢复）", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig1_单目标强机动漏检预测对比.png"), dpi=210)
    plt.close(fig)


def fig2_openloop_summary(res):
    ol = res["open"]
    keys = [k for k in MAIN_ORDER if k in ol]
    hs = np.arange(1, H + 1)

    fig, axs = plt.subplots(2, 2, figsize=(12.2, 8.0))
    items = [
        ("pos_rmse", "位置 RMSE (m)"),
        ("vel_rmse", "速度 RMSE (m/s)"),
        ("nll4", "4 维预测 NLL 中位数（越小越好）"),
        ("cov95", "95% 置信覆盖率（理想值 0.95）"),
    ]
    for ax, (m, lab) in zip(axs.ravel(), items):
        for k in keys:
            lw = 2.2 if k in ("phys_calib", "mamba_calib") else 1.5
            ms = 6.5 if k == "mamba_calib" else 4.8
            ax.plot(hs, ol[k]["per_h"][m], "-", marker=MRK[k], color=COL[k], label=NAMES[k], lw=lw, ms=ms)
        if m == "cov95":
            ax.axhline(0.95, color="k", ls="--", lw=1.1, label="理论 95% 参考线")
        ax.set_xticks(hs)
        ax.set_xlabel("预测步数 h（T = 1 s）")
        ax.set_ylabel(lab)
        ax.grid(alpha=0.3)
    axs[0, 0].legend(fontsize=7.8, ncol=2)
    fig.suptitle("主对比：开环多步预测精度与协方差一致性（测试集 2,000 条 × 80 帧）", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig2a_开环多步预测与校准.png"), dpi=210)
    plt.close(fig)

    subs = [s for s in ["平稳CV", "匀加速CA", "恒转弯CT", "时变机动", "漏检期间"] if s in ol[keys[0]]["h1_subsets"]]
    fig, axs = plt.subplots(1, 3, figsize=(15.6, 4.7))
    x = np.arange(len(subs))
    wdt = 0.82 / len(keys)
    for j, (m, lab) in enumerate([
        ("pos_rmse", "1 步位置 RMSE (m)"),
        ("nll4", "1 步 4 维 NLL 中位数"),
        ("cov95", "1 步 95% 置信覆盖率"),
    ]):
        ax = axs[j]
        for i, k in enumerate(keys):
            v = [ol[k]["h1_subsets"][s][m] for s in subs]
            ax.bar(x + (i - len(keys) / 2 + 0.5) * wdt, v, wdt, color=COL[k], label=NAMES[k], alpha=0.92)
        if m == "cov95":
            ax.axhline(0.95, color="k", ls="--", lw=1.1)
            ax.set_ylim(0.55, 1.03)
        ax.set_xticks(x)
        ax.set_xticklabels(subs, fontsize=8.8)
        ax.set_ylabel(lab)
        ax.grid(axis="y", alpha=0.3)
    axs[0].legend(fontsize=7.2, ncol=2)
    fig.suptitle("不同运动模式与漏检阶段的一步预测性能对比（已修正 mode[k] 索引对齐）", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig2b_分模式一步预测对比.png"), dpi=210)
    plt.close(fig)


def fig3_pd_robustness(res):
    if not res.get("pd_sweep"):
        return
    pds = sorted([float(k) for k in res["pd_sweep"].keys()])
    pkeys = [f"{p:.2f}" for p in pds]
    show = [k for k in ["imm", "lstm", "informtp", "grud", "phys_calib", "mamba_calib"] if k in res["pd_sweep"][pkeys[0]]]
    fig, axs = plt.subplots(1, 3, figsize=(15.0, 4.6))
    specs = [("h1_pos", "1 步位置 RMSE (m)"), ("h5_pos", "5 步位置 RMSE (m)"), ("h1_cov95", "1 步 95% 置信覆盖率")]
    for ax, (m, lab) in zip(axs, specs):
        for k in show:
            vals = [res["pd_sweep"][pk][k][m] for pk in pkeys]
            lw = 2.2 if k in ("phys_calib", "mamba_calib") else 1.5
            ms = 6.5 if k == "mamba_calib" else 4.8
            ax.plot(pds, vals, "-", marker=MRK[k], color=COL[k], lw=lw, ms=ms, label=NAMES[k])
        ax.axvspan(0.85, 0.98, color="#2ecc71", alpha=0.08, label="训练 P_d 区间" if m == "h1_pos" else None)
        if m == "h1_cov95":
            ax.axhline(0.95, color="k", ls="--", lw=1.1, label="理论 95% 参考线")
        ax.set_xlabel("测试检测概率 P_d")
        ax.set_ylabel(lab)
        ax.grid(alpha=0.3)
    axs[0].legend(fontsize=7.4, ncol=2)
    fig.suptitle("跨检测概率 P_d 泛化鲁棒性对比（0.60–0.80 为训练分布外低检测场景）", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig3_跨检测概率Pd鲁棒性对比.png"), dpi=210)
    plt.close(fig)


def _plot_macro_and_zooms(d, show_keys, kwin, zoom_specs, title, fname, show_clutter=True):
    scen, frames = d["scen"], d["frames"]
    X = scen["X"]
    nt = X.shape[0]
    pts = X[:, kwin[0]:kwin[1] + 1, :2].reshape(-1, 2)
    lo, hi = pts.min(0) - 1000.0, pts.max(0) + 1000.0
    org = lo

    n_z = len(zoom_specs)
    fig = plt.figure(figsize=(5.8 + 5.2 * n_z, 5.6))
    gs = fig.add_gridspec(1, 1 + n_z, width_ratios=[1.15] + [1.0] * n_z)
    ax_m = fig.add_subplot(gs[0, 0])

    if show_clutter:
        cl_x, cl_y = [], []
        for k in range(kwin[0], kwin[1] + 1):
            Zall, orig = frames[k]
            m = (Zall[:, 0] > lo[0]) & (Zall[:, 0] < hi[0]) & (Zall[:, 1] > lo[1]) & (Zall[:, 1] < hi[1]) & (orig < 0)
            if m.any():
                cl_x.append((Zall[m, 0] - org[0]) / 1e3)
                cl_y.append((Zall[m, 1] - org[1]) / 1e3)
        if cl_x:
            ax_m.plot(np.concatenate(cl_x), np.concatenate(cl_y), ".", color="0.82", ms=1.4, label="杂波点迹", zorder=1)

    for t in range(nt):
        ax_m.plot((X[t, kwin[0]:kwin[1] + 1, 0] - org[0]) / 1e3,
                  (X[t, kwin[0]:kwin[1] + 1, 1] - org[1]) / 1e3,
                  "k-", lw=2.0, label="真实航迹" if t == 0 else None, zorder=6)
        ax_m.plot((X[t, kwin[0], 0] - org[0]) / 1e3, (X[t, kwin[0], 1] - org[1]) / 1e3, "ko", ms=4.5, zorder=7)

    for key in show_keys:
        est = d["runs"][key]["est"]
        lw = 1.85 if key in ("phys_calib", "mamba_calib") else 1.25
        for t in range(nt):
            ax_m.plot((est[t, kwin[0]:kwin[1] + 1, 0] - org[0]) / 1e3,
                      (est[t, kwin[0]:kwin[1] + 1, 1] - org[1]) / 1e3,
                      "-", color=COL[key], lw=lw, alpha=0.92,
                      label=f"{NAMES[key]}+JPDA" if t == 0 else None,
                      zorder=5 if key in ("phys_calib", "mamba_calib") else 4)

    ax_m.set_xlim(0, (hi[0] - lo[0]) / 1e3)
    ax_m.set_ylim(0, (hi[1] - lo[1]) / 1e3)
    ax_m.set_aspect("equal")
    ax_m.set_xlabel("相对 x (km)")
    ax_m.set_ylabel("相对 y (km)")
    ax_m.set_title("宏观全景（各方法同图叠加）", fontsize=10.5)
    ax_m.legend(fontsize=7.2, loc="best")
    ax_m.grid(alpha=0.25)

    for zi, (z_targets, ks_z, ke_z, ztitle, tag_lbl, bcol) in enumerate(zoom_specs):
        ax_z = fig.add_subplot(gs[0, 1 + zi])
        kz = np.arange(ks_z, ke_z + 1)
        pts_ref = np.concatenate([(X[t, kz, :2] - org) / 1e3 for t in z_targets], axis=0)
        lo_z, hi_z = pts_ref.min(0), pts_ref.max(0)
        cx, cy = 0.5 * (lo_z + hi_z)
        half = max(0.75, 0.5 * float((hi_z - lo_z).max()) + 0.45)

        if show_clutter:
            for k in kz:
                Zall, orig = frames[k]
                zx = (Zall[:, 0] - org[0]) / 1e3
                zy = (Zall[:, 1] - org[1]) / 1e3
                m = (zx > cx - half) & (zx < cx + half) & (zy > cy - half) & (zy < cy + half)
                cl = m & (orig < 0)
                tg = m & (orig >= 0)
                if cl.any():
                    ax_z.plot(zx[cl], zy[cl], ".", color="0.78", ms=3.0, zorder=1)
                if tg.any():
                    ax_z.plot(zx[tg], zy[tg], "k.", ms=4.5, zorder=2)

        for t in z_targets:
            ax_z.plot((X[t, kz, 0] - org[0]) / 1e3, (X[t, kz, 1] - org[1]) / 1e3,
                      "k-", lw=2.2, label="真实航迹" if t == z_targets[0] else None, zorder=7)
            dm = ~scen["det"][t, kz]
            if dm.any():
                ax_z.plot((X[t, kz[dm], 0] - org[0]) / 1e3, (X[t, kz[dm], 1] - org[1]) / 1e3,
                          "x", color="#e67e22", ms=8.0, mew=2.0, label="漏检真值" if t == z_targets[0] else None, zorder=9)

        for key in show_keys:
            est = d["runs"][key]["est"]
            lw = 2.0 if key in ("phys_calib", "mamba_calib") else 1.35
            for t in z_targets:
                ax_z.plot((est[t, kz, 0] - org[0]) / 1e3, (est[t, kz, 1] - org[1]) / 1e3,
                          "-", marker=MRK[key], markevery=2, color=COL[key], lw=lw, ms=4.5, alpha=0.92,
                          label=NAMES[key] if t == z_targets[0] else None,
                          zorder=6 if key in ("phys_calib", "mamba_calib") else 4)

        ax_z.set_xlim(cx - half, cx + half)
        ax_z.set_ylim(cy - half, cy + half)
        ax_z.set_aspect("equal")
        ax_z.set_xlabel("相对 x (km)")
        ax_z.set_ylabel("相对 y (km)")
        ax_z.set_title(ztitle, fontsize=10.0)
        ax_z.legend(fontsize=7.2, loc="best")
        ax_z.grid(alpha=0.3)
        _draw_box(ax_m, cx - half, cx + half, cy - half, cy + half, color=bcol, label=tag_lbl)

    fig.suptitle(title + f"（杂波密度 ρ={d['rho']:.2f} 个/km²，P_d=0.90）", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, fname), dpi=210)
    plt.close(fig)


def fig4_s1_compact(keep):
    if "S1_compact" not in keep:
        return
    d = keep["S1_compact"]
    show = [k for k in ["imm", "informtp", "grud", "phys_calib", "mamba_calib"] if k in d["runs"]]
    mw = d["scen"].get("miss_wins", [(36, 37), (46, 47)])
    m1s, m1e = mw[0]
    m2s, m2e = mw[1]
    zooms = [
        ([0], max(12, m1s - 5), min(73, m1e + 9), f"局部放大 A：目标 1 平滑 S 弯+漏检（帧 {m1s}–{m1e}）", "A", "#2980b9"),
        ([1], max(14, m2s - 6), min(73, m2e + 9), f"局部放大 B：目标 2 蛇形机动+漏检（帧 {m2s}–{m2e}）", "B", "#c0392b"),
    ]
    _plot_macro_and_zooms(
        d, show, (6, 74), zooms,
        "场景 S1（紧凑展示）：局部双目标强机动 JPDA 闭环跟踪对比",
        "fig4_紧凑强机动S1_JPDA闭环宏观与放大.png",
    )


def fig5_s3_crossing(keep):
    if "S3" not in keep:
        return
    d = keep["S3"]
    show = [k for k in ["imm", "informtp", "grud", "phys_calib", "mamba_calib"] if k in d["runs"]]
    zooms = [
        ([0, 1, 2], 32, 48, "局部放大 A：三目标 ±20° 交汇区（帧 32–48）", "A", "#2980b9"),
        ([1, 2], 46, 65, "局部放大 B：交汇后 18 m/s² 转弯/加速段（帧 46–65）", "B", "#c0392b"),
    ]
    _plot_macro_and_zooms(
        d, show, (22, 74), zooms,
        "场景 S3：三目标交叉后机动 JPDA 闭环跟踪对比",
        "fig5_交叉机动S3_JPDA闭环宏观与放大.png",
    )


def fig6_s2_formation(keep, res):
    if "S2" not in keep:
        return
    d = keep["S2"]
    X = d["scen"]["X"]
    k0, k1 = d["scen"]["par_win"]
    ks = np.arange(LMIN, X.shape[1])
    u = X[1, ks, 2:] / np.linalg.norm(X[1, ks, 2:], axis=1, keepdims=True)
    nr = np.stack([-u[:, 1], u[:, 0]], 1)
    show = [k for k in ["imm", "informtp", "grud", "phys_calib", "mamba_calib"] if k in d["runs"]]
    ours_k = _best_ours(show, res)

    fig, axs = plt.subplots(1, 3, figsize=(16.5, 5.0))
    for ax, key in zip(axs[:2], ["imm", ours_k]):
        est = d["runs"][key]["est"]
        for t, lab, c in [(0, "目标 1 (-160 m)", "#1f77b4"), (1, "目标 2 (0 m)", "#2ca02c"), (2, "目标 3 (+160 m)", "#d62728")]:
            lat_gt = np.einsum("ki,ki->k", X[t, ks, :2] - X[1, ks, :2], nr)
            lat_e = np.einsum("ki,ki->k", est[t, ks, :2] - X[1, ks, :2], nr)
            ax.plot(ks, lat_gt, "--", color=c, lw=1.1, alpha=0.65)
            ax.plot(ks, lat_e, "-", color=c, lw=1.7, label=lab)
        ax.axvspan(k0, k1, color="#f39c12", alpha=0.12, label="60 s 平行伴飞段")
        ax.set_ylim(-550, 550)
        ax.set_xlabel("帧号")
        ax.set_ylabel("相对中间目标真值的横向偏移 (m)")
        ax.set_title(f"{NAMES[key]} + JPDA（横向局部放大）", fontsize=10.2)
        ax.legend(fontsize=7.5, loc="upper right")
        ax.grid(alpha=0.3)

    ax = axs[2]
    for key in show:
        est = d["runs"][key]["est"]
        rel = est[:, ks, :2] - X[1:2, ks, :2]
        lat = np.sort(np.einsum("tki,ki->tk", rel, nr), axis=0)
        ds = np.diff(lat, axis=0).mean(0)
        lw = 2.1 if key in ("phys_calib", "mamba_calib") else 1.4
        ax.plot(ks, ds, "-", color=COL[key], lw=lw, label=NAMES[key])
    ax.axhline(160.0, color="k", ls="--", lw=1.2, label="真实编队间距 160 m")
    ax.axhline(80.0, color="#c0392b", ls=":", lw=1.2, label="显著合并阈值 80 m")
    ax.axvspan(k0, k1, color="#f39c12", alpha=0.12)
    ax.set_ylim(0, 320)
    ax.set_xlabel("帧号")
    ax.set_ylabel("相邻航迹平均估计间距 (m)")
    ax.set_title("接 JPDA 时的编队航迹合并现象（引出 4.3 节神经关联）", fontsize=10.0)
    ax.legend(fontsize=7.2, loc="upper right")
    ax.grid(alpha=0.3)

    fig.suptitle(f"场景 S2（160 m 三机平行编队，ρ={d['rho']:.2f} 个/km²）：预测精度与协方差校准提升后，JPDA 软关联航迹合并依然存在", fontsize=11.6)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig6_编队伴飞S2_JPDA闭环与航迹合并放大.png"), dpi=210)
    plt.close(fig)


def fig7_ospa_curves(res):
    oc = res.get("ospa_curves", {})
    if not oc:
        return
    conds = [
        ("S1_compact_rho1.04", "S1 紧凑强机动（ρ=1.04）", [(14, 60, "强机动区间")]),
        ("S2_rho2.08", "S2 160 m 编队（ρ=2.08）", [(44, 104, "60 s 平行伴飞段")]),
        ("S3_rho2.08", "S3 ±20° 交叉后机动（ρ=2.08）", [(38, 42, "交汇点"), (44, 62, "交汇后机动")]),
    ]
    fig, axs = plt.subplots(1, 3, figsize=(16.0, 4.6))
    for ax, (cname, ctitle, spans) in zip(axs, conds):
        if cname not in oc:
            continue
        keys = [k for k in MAIN_ORDER if k in oc[cname]]
        for k in keys:
            y = np.asarray(oc[cname][k])
            xs = np.arange(LMIN, LMIN + len(y))
            lw = 2.1 if k in ("phys_calib", "mamba_calib") else 1.35
            me = max(4, len(y) // 10)
            ax.plot(xs, y, "-", marker=MRK[k], markevery=me, color=COL[k], lw=lw, ms=4.5, label=NAMES[k])
        for s0, s1, slab in spans:
            ax.axvspan(s0, s1, color="#f39c12" if "交汇点" in slab or "平行" in slab else "#27ae60", alpha=0.10, label=slab)
        ax.set_xlabel("帧号")
        ax.set_ylabel("平均 OSPA 误差 (m)")
        ax.set_title(ctitle, fontsize=10.5)
        ax.grid(alpha=0.3)
    axs[0].legend(fontsize=7.2, ncol=2, loc="upper left", framealpha=0.88)
    fig.suptitle("主对比：多目标 JPDA 闭环逐帧平均 OSPA 演化曲线（50 次蒙特卡洛平均）", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig7_JPDA闭环逐帧OSPA演化曲线.png"), dpi=210)
    plt.close(fig)


def fig8_closed_metrics(res):
    cl = res["closed"]
    show_conds = [c for c in [
        "S1_compact_rho0", "S1_compact_rho1.04", "S1_compact_rho2.08",
        "S1_stress_rho2.08", "S1_stress_rho4.17",
        "S2_rho0", "S2_rho2.08", "S2_rho4.17",
        "S3_rho0", "S3_rho2.08", "S3_rho4.17",
    ] if c in cl]
    keys = [k for k in MAIN_ORDER if k in cl[show_conds[0]]]
    def _lbl(c):
        p, r = c.split("_rho")
        mp = {"S1_compact": "S1紧凑", "S1_stress": "S1压力", "S2": "S2编队", "S3": "S3交叉"}
        return f"{mp.get(p, p)}\nρ={r}"
    cname = [_lbl(c) for c in show_conds]
    items = [
        ("ospa", "全程 OSPA (m，p=2, c=600 m)"),
        ("tgt_miss_rate", "目标视角持续漏跟率"),
        ("id_keep_rate", "全程身份保持率（越高越好）"),
        ("nees_pos", "闭环一步预测位置 NEES（理想值 2）"),
    ]
    fig, axs = plt.subplots(2, 2, figsize=(16.5, 9.4))
    x = np.arange(len(show_conds))
    w = 0.84 / len(keys)
    for ax, (m, l) in zip(axs.ravel(), items):
        for i, k in enumerate(keys):
            ax.bar(x + (i - len(keys) / 2 + 0.5) * w, [cl[c][k][m] for c in show_conds], w, color=COL[k], label=NAMES[k], alpha=0.92)
        if m == "nees_pos":
            ax.set_yscale("log")
            ax.axhline(2.0, color="k", ls="--", lw=1.1, label="理想值 2.0")
        ax.set_xticks(x)
        ax.set_xticklabels(cname, fontsize=8.0)
        ax.set_ylabel(l)
        ax.grid(axis="y", alpha=0.3)
    axs[0, 0].legend(fontsize=7.6, ncol=2)
    fig.suptitle("主对比：多目标 JPDA 闭环综合指标汇总（含紧凑 S1、压力 S1、S2 编队与 S3 交叉，50 次蒙特卡洛）", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig8_JPDA闭环多工况综合指标对比.png"), dpi=210)
    plt.close(fig)


def fig9_cov_structure_ablation(res):
    """图 9：专门对照三种协方差结构（M5 直接全秩 vs M6 加性物理底座 vs Phys-Calib 自适应校准物理底座）。"""
    cl = res["closed"]
    keys = [k for k in COV_ORDER if k in cl[next(iter(cl))]]
    if len(keys) < 3:
        return
    conds = [c for c in ["S1_stress_rho2.08", "S1_stress_rho4.17", "S2_rho0", "S2_rho2.08", "S2_rho4.17", "S3_rho2.08", "S3_rho4.17"] if c in cl]
    def _lbl(c):
        p, r = c.split("_rho")
        mp = {"S1_stress": "S1压力", "S2": "S2编队", "S3": "S3交叉"}
        return f"{mp.get(p, p)}\nρ={r}"
    cname = [_lbl(c) for c in conds]
    fig, axs = plt.subplots(1, 3, figsize=(16.5, 4.9))
    x = np.arange(len(conds))
    w = 0.82 / len(keys)
    for ax, (m, l) in zip(axs, [
        ("ospa", "全程 OSPA (m)"),
        ("tgt_miss_rate", "目标持续漏跟率"),
        ("gate_area", "平均波门面积 (m²)"),
    ]):
        for i, k in enumerate(keys):
            ax.bar(x + (i - len(keys) / 2 + 0.5) * w, [cl[c][k][m] for c in conds], w, color=COL[k], label=NAMES[k], alpha=0.92)
        if m == "gate_area":
            ax.set_yscale("log")
        ax.set_xticks(x)
        ax.set_xticklabels(cname, fontsize=8.3)
        ax.set_ylabel(l)
        ax.grid(axis="y", alpha=0.3)
    axs[0].legend(fontsize=7.6, loc="upper right", framealpha=0.90)
    fig.suptitle("协方差结构三向消融对照：直接全秩 (M5) vs 加性物理底座 (M6) vs 自适应校准物理底座 (Phys-Calib)", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig9_协方差结构三向对照.png"), dpi=210)
    plt.close(fig)


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "v5_1_formal"
    global FIG
    FIG = os.path.join(BASE, "figures", tag)
    os.makedirs(FIG, exist_ok=True)
    res = json.load(open(os.path.join(OUT, f"results_{tag}.json"), encoding="utf-8"))
    ex = pickle.load(open(os.path.join(OUT, f"open_examples_{tag}.pkl"), "rb"))
    keep = pickle.load(open(os.path.join(OUT, f"closed_examples_{tag}.pkl"), "rb"))

    fig1_single_prediction(ex, res)
    fig2_openloop_summary(res)
    fig3_pd_robustness(res)
    fig4_s1_compact(keep)
    fig5_s3_crossing(keep)
    fig6_s2_formation(keep, res)
    fig7_ospa_curves(res)
    fig8_closed_metrics(res)
    fig9_cov_structure_ablation(res)
    print("v5.1 figures saved to", FIG, flush=True)


if __name__ == "__main__":
    main()
