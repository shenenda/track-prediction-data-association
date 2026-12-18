"""v4 结果可视化：数据集概览、开环精度/校准（含 InforMTP-2D 与 M6-Delta）、跨 Pd 鲁棒性、单目标效果、JPDA 闭环与编队合并。"""
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import json, pickle, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from common import *

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 110

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "outputs_v4")
FIG = os.path.join(BASE, "figures", "v4")
os.makedirs(FIG, exist_ok=True)

KEYS_OPEN = ["kf", "imm", "informtp", "mse", "phys", "nobase", "delta", "full"]
KEYS_CLOSED6 = ["kf", "imm", "mse", "phys", "nobase", "full"]
KEYS_CLOSED_ALL = ["kf", "imm", "mse", "phys", "nobase", "delta", "full"]
NAMES = {
    "kf": "M1 CV-KF",
    "imm": "M2 IMM",
    "informtp": "InforMTP-2D",
    "mse": "M3 网络+常值协方差",
    "phys": "M4 网络+纯物理低秩",
    "nobase": "M5 网络+无底座全秩",
    "delta": "M6-Delta 无约束增量",
    "full": "M6 本文物理底座全秩",
}
COL = {
    "kf": "#7f7f7f",
    "imm": "#8c564b",
    "informtp": "#17becf",
    "mse": "#1f77b4",
    "phys": "#ff7f0e",
    "nobase": "#9467bd",
    "delta": "#2ca02c",
    "full": "#d62728",
}


def ellipse(ax, mu, P, color, lw=1.0, ls="-", alpha=0.9, k=5.991):
    w, V = np.linalg.eigh(P)
    w = np.maximum(w, 1e-9)
    ang = np.degrees(np.arctan2(V[1, 1], V[0, 1]))
    e = Ellipse(mu, 2 * np.sqrt(k * w[1]), 2 * np.sqrt(k * w[0]), angle=ang,
                fill=False, ec=color, lw=lw, ls=ls, alpha=alpha)
    ax.add_patch(e)


def fig_dataset():
    data = dict(np.load(os.path.join(OUT, "data_train.npz")))
    X, det, amag, mode = data["X"], data["det"], data["amag"], data["mode"]
    fig = plt.figure(figsize=(15.5, 6.2))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.35, 1, 1])
    ax0 = fig.add_subplot(gs[:, 0])
    rng = np.random.default_rng(42)
    idx = rng.choice(len(X), 50, replace=False)
    cmap = plt.cm.viridis
    for i in idx:
        sp0 = np.linalg.norm(X[i, 0, 2:])
        col = cmap((sp0 - VMIN) / (VMAX - VMIN))
        ax0.plot(X[i, :, 0] / 1e3, X[i, :, 1] / 1e3, "-", color=col, lw=1.1, alpha=0.85)
        ax0.plot(X[i, 0, 0] / 1e3, X[i, 0, 1] / 1e3, "o", color=col, ms=3)
    th = np.linspace(0, np.pi / 2, 100)
    ax0.plot(15 * np.cos(th), 15 * np.sin(th), "r--", lw=1.2, label="最小斜距 15 km")
    ax0.plot(0, 0, "r^", ms=9, label="雷达原点 (0,0)")
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(VMIN, VMAX))
    cb = plt.colorbar(sm, ax=ax0, fraction=0.042, pad=0.03)
    cb.set_label("初始速率 (m/s)")
    ax0.set_xlim(0, 100)
    ax0.set_ylim(0, 100)
    ax0.set_aspect("equal")
    ax0.set_xlabel("x (km)")
    ax0.set_ylabel("y (km)")
    ax0.set_title(f"100×100 km 随机 50 条训练轨迹（共 {len(X)} 条，{X.shape[1]} 帧）")
    ax0.legend(loc="upper right", fontsize=8)
    ax0.grid(alpha=0.3)

    ax1 = fig.add_subplot(gs[0, 1])
    sp_all = np.linalg.norm(X[..., 2:], axis=-1).ravel()
    ax1.hist(sp_all, bins=35, color="#1f77b4", alpha=0.85, edgecolor="white", lw=0.4)
    ax1.set_xlabel("瞬时速率 (m/s)")
    ax1.set_ylabel("帧数")
    ax1.set_title("速度分布（150–450 m/s）")
    ax1.grid(alpha=0.3)

    ax2 = fig.add_subplot(gs[0, 2])
    am_all = amag.ravel()
    ax2.hist(am_all[am_all >= 0.8], bins=28, color="#ff7f0e", alpha=0.85, edgecolor="white", lw=0.4)
    ax2.set_xlabel("机动加速度幅值 |a| (m/s²)")
    ax2.set_ylabel("帧数")
    ax2.set_title(f"机动加速度分布（CV 占 {np.mean(mode == 0):.1%}，上限 25 m/s²）")
    ax2.grid(alpha=0.3)

    ax3 = fig.add_subplot(gs[1, 1])
    mnames = ["CV", "CA", "CT", "蛇形时变", "Singer"]
    mfrac = [np.mean(mode == i) * 100 for i in range(5)]
    ax3.bar(mnames, mfrac, color=["#7f7f7f", "#1f77b4", "#2ca02c", "#d62728", "#9467bd"], alpha=0.85)
    ax3.set_ylabel("帧占比 (%)")
    ax3.set_title("运动模式占比（含 20% 长稳态突发切换样本）")
    ax3.grid(axis="y", alpha=0.3)

    ax4 = fig.add_subplot(gs[1, 2])
    max_runs = []
    for i in range(len(det)):
        miss = ~det[i]
        if not miss.any():
            max_runs.append(0)
            continue
        df = np.diff(np.concatenate([[0], miss.astype(int), [0]]))
        max_runs.append(int((np.where(df == -1)[0] - np.where(df == 1)[0]).max()))
    vals, cnts = np.unique(max_runs, return_counts=True)
    ax4.bar(vals, cnts / len(det) * 100, color="#17becf", alpha=0.85)
    ax4.set_xlabel("单条轨迹最长连续漏检帧数")
    ax4.set_ylabel("轨迹占比 (%)")
    ax4.set_title(f"漏检统计（平均每条漏检 {(~det).sum(1).mean():.1f} 帧）")
    ax4.grid(axis="y", alpha=0.3)

    fig.suptitle("v4 单目标训练数据集概览（20,000 条 × 80 帧，σ_r = 20 m，σ_θ = 0.1° UCM）", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig0_v4训练集概览.png"), dpi=200)
    plt.close(fig)


def fig_openloop(res):
    ol = res["open"]
    keys = [k for k in KEYS_OPEN if k in ol]
    hs = np.arange(1, H + 1)
    fig, axs = plt.subplots(2, 2, figsize=(12.0, 7.8))
    items = [("pos_rmse", "位置 RMSE (m)"), ("vel_rmse", "速度 RMSE (m/s)"),
             ("nll4", "4 维预测 NLL 中位数（越小越好）"), ("cov95", "95% 置信椭圆实际覆盖率")]
    for ax, (m, lab) in zip(axs.ravel(), items):
        for k in keys:
            ls = "--" if k in ("informtp", "delta") else "-"
            lw = 2.1 if k == "full" else 1.5
            ax.plot(hs, ol[k]["per_h"][m], "o", ls=ls, color=COL[k], label=NAMES[k], lw=lw, ms=4.2)
        if m == "cov95":
            ax.axhline(0.95, color="k", ls="--", lw=1)
        ax.set_xlabel("预测步数 h（T = 1 s）")
        ax.set_ylabel(lab)
        ax.grid(alpha=0.3)
    axs[0, 0].legend(fontsize=7.6, ncol=2)
    fig.suptitle("开环多步预测：精度、综合概率似然与协方差覆盖率（测试集 2000 条 × 80 帧）")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig1_开环多步预测精度与校准.png"), dpi=200)
    plt.close(fig)

    subs = [s for s in ["平稳CV", "匀加速CA", "恒转弯CT", "时变机动", "漏检期间"] if s in ol[keys[0]]["h1_subsets"]]
    fig, axs = plt.subplots(1, 3, figsize=(15.5, 4.6))
    x = np.arange(len(subs))
    wdt = 0.84 / len(keys)
    for j, (m, lab) in enumerate([("pos_rmse", "1 步位置 RMSE (m)"),
                                  ("nll4", "1 步 4 维 NLL 中位数"),
                                  ("cov95", "1 步 95% 覆盖率")]):
        ax = axs[j]
        for i, k in enumerate(keys):
            v = [ol[k]["h1_subsets"][s][m] for s in subs]
            ax.bar(x + (i - len(keys) / 2 + 0.5) * wdt, v, wdt, color=COL[k], label=NAMES[k])
        if m == "cov95":
            ax.axhline(0.95, color="k", ls="--", lw=1)
            ax.set_ylim(0.5, 1.03)
        ax.set_xticks(x)
        ax.set_xticklabels(subs, fontsize=8.5)
        ax.set_ylabel(lab)
        ax.grid(axis="y", alpha=0.3)
    axs[0].legend(fontsize=6.8, ncol=2)
    fig.suptitle("不同运动模式与漏检阶段的一步预测对比")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig2_分模式一步预测对比.png"), dpi=200)
    plt.close(fig)


def fig_pd_sweep(res):
    if "pd_sweep" not in res:
        return
    pds = sorted([float(k) for k in res["pd_sweep"].keys()])
    pkeys = [f"{p:.2f}" for p in pds]
    show = [k for k in ["kf", "imm", "phys", "nobase", "delta", "full"] if k in res["pd_sweep"][pkeys[0]]]
    fig, axs = plt.subplots(1, 3, figsize=(14.5, 4.3))
    specs = [("h1_pos", "1 步位置 RMSE (m)"), ("h5_pos", "5 步位置 RMSE (m)"), ("h1_cov95", "1 步 95% 覆盖率")]
    for ax, (m, lab) in zip(axs, specs):
        for k in show:
            vals = [res["pd_sweep"][pk][k][m] for pk in pkeys]
            lw = 2.1 if k == "full" else 1.5
            ls = "--" if k == "delta" else "-"
            ax.plot(pds, vals, "o", ls=ls, color=COL[k], lw=lw, ms=4.5, label=NAMES[k])
        ax.axvspan(0.85, 0.98, color="green", alpha=0.07, label="训练 P_d 区间" if m == "h1_pos" else None)
        if m == "h1_cov95":
            ax.axhline(0.95, color="k", ls="--", lw=1)
        ax.set_xlabel("测试检测概率 P_d")
        ax.set_ylabel(lab)
        ax.grid(alpha=0.3)
    axs[0].legend(fontsize=7.4)
    fig.suptitle("跨检测概率 P_d 泛化鲁棒性测试（0.60–0.80 为训练分布外低检测场景）")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig3b_跨检测概率Pd鲁棒性对比.png"), dpi=200)
    plt.close(fig)


def pick_example(ex):
    det, amag, mode = ex["det"], ex["amag"], ex["mode"]
    best, bi = -1, 0
    for i in range(det.shape[0]):
        miss = ~det[i, 12:66]
        if miss.sum() == 0:
            continue
        runs = np.diff(np.concatenate([[0], miss.astype(int), [0]]))
        s, e = np.where(runs == 1)[0], np.where(runs == -1)[0]
        L = (e - s).max()
        has_tv = (mode[i] >= 3).sum() >= 10
        score = L * 10 + (15 if has_tv else 0) + min(amag[i].max(), 25)
        if L >= 2 and score > best:
            best, bi = score, i
    return bi


def fig_single(ex):
    i = pick_example(ex)
    X, Z, det, amag = ex["X"][i], ex["Z"][i], ex["det"][i], ex["amag"][i]
    k0, k1 = 10, min(68, X.shape[0] - 6)
    show = [k for k in ["kf", "imm", "mse", "phys", "full"] if k in ex["example"]]
    org = X[k0, :2]
    fig = plt.figure(figsize=(16.5, 9.2))
    gs = fig.add_gridspec(2, len(show), height_ratios=[1.25, 1])
    for c, key in enumerate(show):
        ax = fig.add_subplot(gs[0, c])
        e = ex["example"][key]
        ax.plot((X[k0:k1 + 1, 0] - org[0]) / 1e3, (X[k0:k1 + 1, 1] - org[1]) / 1e3, "k-", lw=1.4, label="真实航迹")
        kk = np.arange(k0, k1 + 1)
        d = det[kk]
        ax.plot((Z[kk[d], 0] - org[0]) / 1e3, (Z[kk[d], 1] - org[1]) / 1e3, "b.", ms=4, alpha=0.7, label="UCM 点迹")
        ax.plot((X[kk[~d], 0] - org[0]) / 1e3, (X[kk[~d], 1] - org[1]) / 1e3, "x", color="orange", ms=6.5, mew=1.5, label="漏检真值")
        for k in range(k0, k1, 2):
            mu = (e["px"][i, k, 0, :2] - org) / 1e3
            P = e["pP"][i, k, 0, :2, :2] / 1e6
            ax.plot(*mu, ".", color=COL[key], ms=3)
            ellipse(ax, mu, P, COL[key], lw=0.85)
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_title(NAMES[key], fontsize=9.5)
        ax.set_xlabel("x (km)")
        if c == 0:
            ax.set_ylabel("y (km)")
            ax.legend(fontsize=7, loc="best")
        ax.grid(alpha=0.3)

    ax = fig.add_subplot(gs[1, :])
    ks = np.arange(LMIN, X.shape[0] - 1)
    for key in show:
        e = ex["example"][key]
        err = np.linalg.norm(X[ks + 1, :2] - e["px"][i, ks, 0, :2], axis=1)
        lam = np.linalg.eigvalsh(e["pP"][i, ks, 0, :2, :2])[:, -1]
        ax.plot(ks + 1, err, "-", color=COL[key], lw=1.5, label=f"{NAMES[key]} 实际误差")
        ax.plot(ks + 1, np.sqrt(5.991 * lam), "--", color=COL[key], lw=1.0, alpha=0.75)
    for k in np.where(~det)[0]:
        ax.axvspan(k - 0.5, k + 0.5, color="orange", alpha=0.25, lw=0)
    for k in np.where(amag > 10)[0]:
        ax.axvspan(k - 0.5, k + 0.5, color="green", alpha=0.08, lw=0)
    ax.set_xlabel("帧号（橙色：漏检；浅绿：机动 |a| > 10 m/s²）")
    ax.set_ylabel("一步预测位置误差 (m)\n实线：实际误差；虚线：95% 椭圆长半轴")
    ax.legend(fontsize=7.5, ncol=3, loc="upper right")
    ax.grid(alpha=0.3)
    fig.suptitle(f"单目标一步预测与自适应协方差可视化（测试轨迹 #{i}，椭圆为每 2 帧的 95% 预测置信椭圆）")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig3_单目标预测与协方差可视化.png"), dpi=200)
    plt.close(fig)


def fig_closed_example(keep, sc, title, fname, kwin, pad=1.2e3, step=4):
    d = keep[sc]
    scen, frames = d["scen"], d["frames"]
    X = scen["X"]
    nt = X.shape[0]
    keys = [k for k in KEYS_CLOSED6 if k in d["runs"]]
    pts = X[:, kwin[0]:kwin[1] + 1, :2].reshape(-1, 2)
    lo, hi = pts.min(0) - pad, pts.max(0) + pad
    ratio = (hi[1] - lo[1]) / (hi[0] - lo[0])
    if ratio < 0.45:
        c = 0.5 * (hi[1] + lo[1])
        half = 0.225 * (hi[0] - lo[0])
        lo, hi = np.array([lo[0], c - half]), np.array([hi[0], c + half])
        ratio = 0.45
    elif ratio > 1.35:
        c = 0.5 * (hi[0] + lo[0])
        half = 0.5 * (hi[1] - lo[1]) / 1.35
        lo, hi = np.array([c - half, lo[1]]), np.array([c + half, hi[1]])
        ratio = 1.35
    org = lo
    ph = 5.0 * ratio
    tcol = ["#1f77b4", "#2ca02c", "#d62728", "#9467bd", "#ff7f0e", "#17becf"]
    fig, axs = plt.subplots(2, 3, figsize=(16, 2 * ph + 1.5))
    for ax, key in zip(axs.ravel(), keys):
        r = d["runs"][key]
        for k in range(kwin[0], kwin[1] + 1):
            Zall, orig = frames[k]
            m = (Zall[:, 0] > lo[0]) & (Zall[:, 0] < hi[0]) & (Zall[:, 1] > lo[1]) & (Zall[:, 1] < hi[1])
            cl = m & (orig < 0)
            ax.plot((Zall[cl, 0] - org[0]) / 1e3, (Zall[cl, 1] - org[1]) / 1e3, ".", color="0.78", ms=1.2, zorder=1)
            tg = m & (orig >= 0)
            ax.plot((Zall[tg, 0] - org[0]) / 1e3, (Zall[tg, 1] - org[1]) / 1e3, "k.", ms=2.2, zorder=2)
        for t in range(nt):
            ax.plot((X[t, kwin[0]:kwin[1] + 1, 0] - org[0]) / 1e3, (X[t, kwin[0]:kwin[1] + 1, 1] - org[1]) / 1e3,
                    "k-", lw=0.9, alpha=0.65, zorder=3)
            est = r["est"][t, kwin[0]:kwin[1] + 1]
            ax.plot((est[:, 0] - org[0]) / 1e3, (est[:, 1] - org[1]) / 1e3, "-", color=tcol[t % 6], lw=1.6, zorder=4)
            for k in range(kwin[0], kwin[1] + 1, step):
                ellipse(ax, (r["pred"][t, k, :2] - org) / 1e3, r["predP"][t, k, :2, :2] / 1e6,
                        tcol[t % 6], lw=0.75, alpha=0.75)
        ax.set_xlim(0, (hi[0] - lo[0]) / 1e3)
        ax.set_ylim(0, (hi[1] - lo[1]) / 1e3)
        ax.set_aspect("equal")
        ax.set_title(NAMES[key], fontsize=10)
        ax.set_xlabel("x (km，相对)")
        ax.set_ylabel("y (km，相对)")
        ax.grid(alpha=0.25)
    fig.suptitle(title + f"（ρ={d['rho']:.2f} 个/km²；灰点：杂波，黑线：真值，彩线：JPDA 航迹，椭圆：每 {step} 帧 95% 预测波门）",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, fname), dpi=200)
    plt.close(fig)


def fig_formation_coalescence(keep):
    d = keep["S2"]
    X = d["scen"]["X"]
    k0, k1 = d["scen"]["par_win"]
    ks = np.arange(LMIN, X.shape[1])
    u = X[1, ks, 2:] / np.linalg.norm(X[1, ks, 2:], axis=1, keepdims=True)
    nr = np.stack([-u[:, 1], u[:, 0]], 1)
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.6))
    for ax, key in zip(axs[:2], ["imm", "full"]):
        est = d["runs"][key]["est"]
        for t, lab, c in [(0, "目标1 (-160m)", "#1f77b4"), (1, "目标2 (0m)", "#2ca02c"), (2, "目标3 (+160m)", "#d62728")]:
            lat_gt = np.einsum("ki,ki->k", X[t, ks, :2] - X[1, ks, :2], nr)
            lat_e = np.einsum("ki,ki->k", est[t, ks, :2] - X[1, ks, :2], nr)
            ax.plot(ks, lat_gt, "--", color=c, lw=1.1, alpha=0.6)
            ax.plot(ks, lat_e, "-", color=c, lw=1.6, label=lab)
        ax.axvspan(k0, k1, color="orange", alpha=0.12, label="60s 平行伴飞段")
        ax.set_xlabel("帧号")
        ax.set_ylabel("相对中间目标真值的横向偏移 (m)")
        ax.set_title(f"{NAMES[key]} + JPDA（横向局部放大）")
        ax.legend(fontsize=7.5, loc="upper right")
        ax.grid(alpha=0.3)

    ax = axs[2]
    for key in ["imm", "phys", "full"]:
        if key not in d["runs"]:
            continue
        est = d["runs"][key]["est"]
        rel = est[:, ks, :2] - X[1:2, ks, :2]
        lat = np.sort(np.einsum("tki,ki->tk", rel, nr), axis=0)
        ds = np.diff(lat, axis=0).mean(0)
        ax.plot(ks, ds, "-", color=COL[key], lw=1.6, label=NAMES[key])
    ax.axhline(160.0, color="k", ls="--", lw=1.2, label="真实间距 160 m")
    ax.axhline(80.0, color="r", ls=":", lw=1.1, label="显著合并阈值 80 m")
    ax.axvspan(k0, k1, color="orange", alpha=0.12)
    ax.set_xlabel("帧号")
    ax.set_ylabel("相邻航迹平均估计间距 (m)")
    ax.set_title("接 JPDA 时的编队航迹合并现象（引出神经数据关联）")
    ax.legend(fontsize=7.5, loc="upper right")
    ax.grid(alpha=0.3)
    fig.suptitle(f"160 m 三机伴飞场景（ρ={d['rho']:.2f} 个/km²）：预测精度提升后，JPDA 固有的航迹合并问题依然存在", fontsize=11.5)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig5b_编队JPDA航迹合并局部放大.png"), dpi=200)
    plt.close(fig)


def fig_closed_metrics(res):
    cl = res["closed"]
    keys = [k for k in KEYS_CLOSED_ALL if k in next(iter(cl.values()))]
    conds = list(cl.keys())
    lab = {"S1": "强机动", "S2": "编队", "S3": "交叉"}
    cname = [f"{lab[c.split('_')[0]]}\nρ={c.split('rho')[1]}" for c in conds]
    items = [("ospa", "全程 OSPA (m，p=2, c=600 m)"), ("lost_rate", "失跟率"),
             ("gate_area", "平均波门面积 (m²)"), ("capture", "真实点迹入门率"),
             ("nees_pos", "闭环一步预测位置 NEES（理想 2）"), ("pos_rmse", "未失跟位置 RMSE (m)")]
    fig, axs = plt.subplots(3, 2, figsize=(16.0, 12.2))
    x = np.arange(len(conds))
    w = 0.84 / len(keys)
    for ax, (m, l) in zip(axs.ravel(), items):
        for i, k in enumerate(keys):
            ax.bar(x + (i - len(keys) / 2 + 0.5) * w, [cl[c][k][m] for c in conds], w, color=COL[k], label=NAMES[k])
        if m in ("gate_area", "nees_pos"):
            ax.set_yscale("log")
        if m == "nees_pos":
            ax.axhline(2.0, color="k", ls="--", lw=1)
        ax.set_xticks(x)
        ax.set_xticklabels(cname, fontsize=8.5)
        ax.set_ylabel(l)
        ax.grid(axis="y", alpha=0.3)
    axs[0, 0].legend(fontsize=7.6, ncol=2)
    fig.suptitle("v4 多目标 JPDA 闭环跟踪指标对比（50 次蒙特卡洛，σ_r=20 m，σ_θ=0.1°，P_d=0.9）")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig7_JPDA闭环指标对比.png"), dpi=200)
    plt.close(fig)


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "v4_main"
    global FIG
    FIG = os.path.join(BASE, "figures", tag)
    os.makedirs(FIG, exist_ok=True)
    fig_dataset()
    res = json.load(open(os.path.join(OUT, f"results_{tag}.json"), encoding="utf-8"))
    if "open" in res:
        fig_openloop(res)
        ex = pickle.load(open(os.path.join(OUT, f"open_examples_{tag}.pkl"), "rb"))
        fig_single(ex)
    fig_pd_sweep(res)
    keep = pickle.load(open(os.path.join(OUT, f"closed_examples_{tag}.pkl"), "rb"))
    fig_closed_example(keep, "S1", "强机动多目标场景 JPDA 闭环跟踪效果", "fig4_强机动场景JPDA闭环跟踪.png", (6, 69), pad=2000, step=5)
    fig_closed_example(keep, "S2", "160 m 编队伴飞场景 JPDA 闭环跟踪效果", "fig5a_编队场景JPDA闭环跟踪.png", (20, 130), pad=1500, step=10)
    fig_formation_coalescence(keep)
    fig_closed_example(keep, "S3", "多目标交叉机动场景 JPDA 闭环跟踪效果", "fig6_交叉场景JPDA闭环跟踪.png", (25, 70), pad=1500, step=5)
    fig_closed_metrics(res)
    print("v4 figures saved to", FIG)


if __name__ == "__main__":
    main()
