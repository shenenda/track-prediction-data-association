"""v5.3 严谨评估脚本：
1. 严格区分验证选型集（--split val）、历史对照集（--split legacy_test）与未参与选型的独立终测集（--split final_test）；
2. 同时报告 4 维高斯 NLL 均值（主）与中位数（附）、二维位置 NEES2（参考值 2）与四维状态 NEES4（参考值 4）、
   95% 位置覆盖率与 99% 量测波门覆盖率；
3. 支持加载 v5.3 单因素对照与消融变体（phys_add_nb / direct_full_nop / direct_full_nofast 等），
   支持 --baseline_dir 复用冻结的 lstm/informtp 基线；
4. 保存逐航迹误差平方和与逐场 OSPA，自动输出相对 IMM 及相对 M5 的配对 Bootstrap 95% 置信区间，
   并将全部参评方法（含 M5/M6）补齐至跨 Pd 表与全工况 CI 表。
"""
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import argparse, json, time, pickle
import numpy as np
import torch
from common import *
from methods import *
from runner import run_single
from jpda import make_measurements, run_scenario, aggregate, frame_ospa
from models_v5 import (
    build_recurrent_model, UnifiedNNMethod,
    InforMTP2DOrigNet, InforMTP2DOrigMethod, scenario_targets_v5,
)

BASE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE, "outputs_v4")
OUT = os.path.join(BASE, "outputs_v5")
os.makedirs(OUT, exist_ok=True)
CHI2_2_95 = 5.991

ORDER = [
    "kf", "imm", "lstm", "informtp", "grud",
    "direct_full", "direct_full_nb", "direct_full_nop", "direct_full_nofast",
    "phys_add", "phys_add_nb", "phys_add_robust", "phys_add_nop", "phys_add_nofast",
    "phys_calib", "mamba_calib",
]
MAIN_KEYS = ["kf", "imm", "lstm", "informtp", "grud", "direct_full", "phys_add", "phys_calib", "mamba_calib"]
COV_ABL_KEYS = [
    "imm", "grud",
    "direct_full", "direct_full_nb", "direct_full_nop", "direct_full_nofast",
    "phys_add", "phys_add_nb", "phys_add_robust", "phys_add_nop", "phys_add_nofast",
    "phys_calib", "mamba_calib",
]
NAMES = {
    "kf": "CV-KF",
    "imm": "IMM",
    "lstm": "LSTM",
    "informtp": "InforMTP-2D",
    "grud": "GRU-D",
    "direct_full": "M5 直接全秩",
    "direct_full_nb": "M5 直接全秩(+nb)",
    "direct_full_nop": "M5 去P输入",
    "direct_full_nofast": "M5 去快路径",
    "phys_add": "M6 物理加性",
    "phys_add_nb": "M6 物理加性(+nb)",
    "phys_add_robust": "M6 物理加性(robust)",
    "phys_add_nop": "M6 去P输入",
    "phys_add_nofast": "M6 去快路径",
    "phys_calib": "Phys-GRU-Calib",
    "mamba_calib": "Phys-Mamba-Calib",
}
ARCH_MAP = {
    "lstm": "lstm",
    "grud": "grud",
    "direct_full": "direct_full",
    "direct_full_nb": "direct_full",
    "direct_full_nop": "direct_full_nop",
    "direct_full_nofast": "direct_full_nofast",
    "phys_add": "phys_add",
    "phys_add_nb": "phys_add",
    "phys_add_robust": "phys_add",
    "phys_add_nop": "phys_add_nop",
    "phys_add_nofast": "phys_add_nofast",
    "phys_calib": "phys_calib",
    "mamba_calib": "mamba_calib",
}


def _find_file(fname, model_dir, baseline_dir=None):
    p = os.path.join(model_dir, fname)
    if os.path.exists(p):
        return p
    if baseline_dir:
        pb = os.path.join(baseline_dir, fname)
        if os.path.exists(pb):
            return pb
    return None


def load_methods_v5(kf_sig, imm_cfg, model_dir, dev_nn, baseline_dir=None):
    ms = {
        "kf": KFMethod(kf_sig, NAMES["kf"]),
        "imm": IMMMethod(sig_lo=1.5, sig_hi=imm_cfg[0], sig_ct=3.0, a_ct=imm_cfg[1], p_stay=0.92, name=NAMES["imm"]),
    }
    p_inf = _find_file("model_informtp.pt", model_dir, baseline_dir)
    if p_inf is not None:
        mdl = InforMTP2DOrigNet(seq_len=LMAX - 1, pred_len=H, d_model=128, nhead=4, d_ff=256, dropout=0.05)
        mdl.load_state_dict(load_pt(p_inf, map_location=dev_nn))
        cpath = _find_file("const_cov_informtp.npy", model_dir, baseline_dir)
        C = np.load(cpath) if cpath is not None else None
        ms["informtp"] = InforMTP2DOrigMethod(mdl, C, NAMES["informtp"], device=dev_nn)

    for save_name, arch_kind in ARCH_MAP.items():
        # 非本轮重训的旧基线仅允许从 baseline_dir 借用 lstm（避免误混入旧版 v5.2 概率权重）
        bdir = baseline_dir if save_name == "lstm" else None
        p = _find_file(f"model_{save_name}.pt", model_dir, bdir)
        if p is None:
            continue
        mdl = build_recurrent_model(arch_kind, d=128, nlayers=2)
        mdl.load_state_dict(load_pt(p, map_location=dev_nn))
        cpath = _find_file(f"const_cov_{save_name}.npy", model_dir, bdir)
        C = np.load(cpath) if (arch_kind == "lstm" and cpath is not None) else None
        ms[save_name] = UnifiedNNMethod(arch_kind, mdl, C, NAMES[save_name], device=dev_nn)
    return ms


def paired_boot_rmse_diff(se_m, se_ref, n_boot=4000, seed=2026):
    """按整条测试航迹配对 Bootstrap 计算 RMSE(m) - RMSE(ref) 的 95% 置信区间。"""
    rng = np.random.default_rng(seed)
    N = len(se_m)
    idx = rng.integers(0, N, size=(n_boot, N))
    rm = np.sqrt(se_m[idx].mean(axis=1))
    rr = np.sqrt(se_ref[idx].mean(axis=1))
    diff = rm - rr
    return [float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))]


def paired_boot_mean_diff(vals_m, vals_ref, n_boot=8000, seed=2026):
    """按蒙特卡洛场次配对 Bootstrap 计算 mean(m) - mean(ref) 的 95% 置信区间。"""
    rng = np.random.default_rng(seed)
    vm = np.asarray(vals_m, dtype=float)
    vr = np.asarray(vals_ref, dtype=float)
    diff_raw = vm - vr
    idx = rng.integers(0, len(diff_raw), size=(n_boot, len(diff_raw)))
    means = diff_raw[idx].mean(axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def openloop_metrics(rec, data):
    X, det = data["X"], data["det"]
    mode = data.get("mode", np.zeros_like(det, dtype=np.int8))
    px, pP = rec["px"], rec["pP"]
    N, n = det.shape
    ks = np.arange(LMIN - 1, n - H)
    dt = rec["dt"]
    # 修复模式索引对齐：common.py 中 mode[:, k] 驱动 k -> k+1 的状态演化！
    tags = {
        "全部": np.ones((N, len(ks)), bool),
        "平稳CV": (mode[:, ks] == 0) & (dt[:, ks] == 0),
        "匀加速CA": (mode[:, ks] == 1) & (dt[:, ks] == 0),
        "恒转弯CT": (mode[:, ks] == 2) & (dt[:, ks] == 0),
        "时变机动": (mode[:, ks] >= 3) & (dt[:, ks] == 0),
        "漏检期间": dt[:, ks] > 0,
    }
    miss_tags = {
        "miss0": dt[:, ks] == 0,
        "miss1": dt[:, ks] == 1,
        "miss2": dt[:, ks] == 2,
        "miss3p": dt[:, ks] >= 3,
    }
    res = {}
    per_h = {k: [] for k in ["pos_rmse", "vel_rmse", "nees4", "nees2", "cov95", "nll4", "nll4_mean"]}
    track_se = {}
    # 99% 量测波门覆盖率（仅对一步预测且当帧检测到的真实量测统计，S = H P H^T + R）
    Z = data["Z"]
    xh1 = px[:, ks, 0, :2]
    Ph1 = pP[:, ks, 0, :2, :2]
    R1 = meas_cov(xh1.reshape(-1, 2)).reshape(N, len(ks), 2, 2)
    S1 = 0.5 * (Ph1 + R1 + np.swapaxes(Ph1 + R1, -1, -2))
    nu1 = Z[:, ks + 1] - xh1
    d2_g = np.einsum("nki,nkij,nkj->nk", nu1, np.linalg.inv(S1), nu1)
    det_next = det[:, ks + 1]
    res["h1_gate99"] = float((d2_g[det_next] <= GAMMA).mean()) if np.any(det_next) else float("nan")

    for h in range(H):
        e = X[:, ks + h + 1] - px[:, ks, h]
        P = pP[:, ks, h]
        Pi = np.linalg.inv(P)
        nees4 = np.einsum("nki,nkij,nkj->nk", e, Pi, e)
        e2 = e[..., :2]
        se2 = (e2 ** 2).sum(-1)  # [N, len(ks)]
        if h in (0, 4):
            track_se[h] = se2.mean(axis=1)  # 每条航迹的平均平方误差，用于配对 Bootstrap
        nees2 = np.einsum("nki,nkij,nkj->nk", e2, np.linalg.inv(P[..., :2, :2]), e2)
        detP = np.maximum(np.linalg.det(P), 1e-18)
        nll4 = 0.5 * (nees4 + np.log(detP) + 4.0 * np.log(2.0 * np.pi))
        per_h["pos_rmse"].append(float(np.sqrt(se2.mean())))
        per_h["vel_rmse"].append(float(np.sqrt((e[..., 2:] ** 2).sum(-1).mean())))
        per_h["nees4"].append(float(nees4.mean()))
        per_h["nees2"].append(float(nees2.mean()))
        per_h["cov95"].append(float((nees2 <= CHI2_2_95).mean()))
        per_h["nll4"].append(float(np.median(nll4)))
        per_h["nll4_mean"].append(float(np.mean(nll4)))
        if h == 0:
            sub = {}
            for name, m in tags.items():
                if not np.any(m):
                    continue
                sub[name] = dict(
                    pos_rmse=float(np.sqrt(se2[m].mean())),
                    vel_rmse=float(np.sqrt((e[..., 2:][m] ** 2).sum(-1).mean())),
                    nees2=float(nees2[m].mean()),
                    nees4=float(nees4[m].mean()),
                    cov95=float((nees2[m] <= CHI2_2_95).mean()),
                    nll4=float(np.median(nll4[m])),
                    nll4_mean=float(np.mean(nll4[m])),
                    n=int(m.sum()),
                )
            res["h1_subsets"] = sub
            msub = {}
            for mname, m in miss_tags.items():
                if not np.any(m):
                    continue
                msub[mname] = dict(
                    pos_rmse=float(np.sqrt(se2[m].mean())),
                    cov95=float((nees2[m] <= CHI2_2_95).mean()),
                    nll4=float(np.median(nll4[m])),
                    nll4_mean=float(np.mean(nll4[m])),
                    n=int(m.sum()),
                )
            res["h1_miss_streaks"] = msub
    res["per_h"] = per_h
    ef = np.linalg.norm(rec["pos"] - X[..., :2], axis=-1)
    res["filt_pos_rmse"] = float(np.sqrt((ef[:, LMIN:] ** 2).mean()))
    res["diverged_frac"] = float(np.mean(ef.max(1) > 300.0))
    return res, track_se


def benchmark_latency_cpu(kf_sig, imm_cfg, model_dir, sample_data, baseline_dir=None):
    ms_cpu = load_methods_v5(kf_sig, imm_cfg, model_dir, torch.device("cpu"), baseline_dir=baseline_dir)
    sub = {k: v[:1] for k, v in sample_data.items()}
    n_steps = sub["X"].shape[1] - LMIN
    lat = {}
    for k in ORDER:
        if k not in ms_cpu:
            continue
        m = ms_cpu[k]
        run_single(m, sub, np.random.default_rng(1), collect=True)
        t0 = time.perf_counter()
        reps = 8
        for r in range(reps):
            run_single(m, sub, np.random.default_rng(10 + r), collect=True)
        lat[k] = round(float((time.perf_counter() - t0) * 1000.0 / (reps * n_steps)), 3)
    return lat


def tune_baselines(va, rng):
    best_kf = None
    for s in [3.0, 5.0, 8.0, 12.0, 16.0]:
        rec = run_single(KFMethod(s), va, rng, collect=True)
        r, _ = openloop_metrics(rec, va)
        sc = r["per_h"]["nll4"][0]
        print(f"  [Tune CV-KF] sigma_a={s:4.1f} -> h1_pos={r['per_h']['pos_rmse'][0]:.1f} h1_nll={sc:.3f} cov95={r['per_h']['cov95'][0]:.3f}", flush=True)
        if best_kf is None or sc < best_kf[1]:
            best_kf = (s, sc)
    best_imm = None
    for sh, act in [(12.0, 14.0), (16.0, 16.0), (18.0, 18.0)]:
        rec = run_single(IMMMethod(sig_lo=1.5, sig_hi=sh, sig_ct=3.0, a_ct=act, p_stay=0.92), va, rng, collect=True)
        r, _ = openloop_metrics(rec, va)
        sc = r["per_h"]["nll4"][0]
        print(f"  [Tune IMM  ] hi={sh:4.1f}, a_ct={act:4.1f} -> h1_pos={r['per_h']['pos_rmse'][0]:.1f} h1_nll={sc:.3f} cov95={r['per_h']['cov95'][0]:.3f}", flush=True)
        if best_imm is None or sc < best_imm[1]:
            best_imm = ((sh, act), sc)
    print(f"Selected baselines: CV-KF sigma_a={best_kf[0]} | IMM hi={best_imm[0][0]}, a_ct={best_imm[0][1]}", flush=True)
    return best_kf[0], best_imm[0]


def make_markdown_tables(res, out_path):
    lines = []
    ol = res["open"]
    lat = res.get("latency_ms", {})
    boot_ol = res.get("open_boot_vs_imm", {})
    boot_ol_m5 = res.get("open_boot_vs_m5", {})
    boot_cl = res.get("closed_boot_vs_imm", {})
    split_tag = res.get("split", "legacy_test")

    def _ol_table(title, keys):
        lines.append(title)
        lines.append("| 方法 | 1步RMSE | 3步RMSE | 5步RMSE | 1步速度RMSE | 1步NLL均值(中位) | 5步NLL均值(中位) | NEES2 / NEES4 | 1/5步95%覆盖率 | 99%波门 | 1步较IMM 95%CI | 1步较M5 95%CI | 单帧(ms) |")
        lines.append("| :--- | ---: | ---: | ---: | ---: | :---: | :---: | :---: | :---: | ---: | :---: | :---: | ---: |")
        for k in keys:
            if k not in ol:
                continue
            p = ol[k]["per_h"]
            ms_t = f"{lat[k]:.3f}" if k in lat else "-"
            ci = f"[{boot_ol[k]['h1'][0]:+.2f}, {boot_ol[k]['h1'][1]:+.2f}]" if k in boot_ol else "-"
            ci_m5 = f"[{boot_ol_m5[k]['h1'][0]:+.2f}, {boot_ol_m5[k]['h1'][1]:+.2f}]" if k in boot_ol_m5 else "-"
            n1m = p.get("nll4_mean", p["nll4"])[0]
            n5m = p.get("nll4_mean", p["nll4"])[4]
            g99 = ol[k].get("h1_gate99", float("nan"))
            g99_s = f"{g99:.3f}" if np.isfinite(g99) else "-"
            lines.append(
                f"| {NAMES[k]} | {p['pos_rmse'][0]:.2f} | {p['pos_rmse'][2]:.2f} | {p['pos_rmse'][4]:.2f} "
                f"| {p['vel_rmse'][0]:.2f} | {n1m:.2f} ({p['nll4'][0]:.2f}) | {n5m:.2f} ({p['nll4'][4]:.2f}) "
                f"| {p['nees2'][0]:.2f} / {p['nees4'][0]:.2f} | {p['cov95'][0]:.3f} / {p['cov95'][4]:.3f} "
                f"| {g99_s} | {ci} | {ci_m5} | {ms_t} |"
            )
        lines.append("")

    _ol_table(f"### 表 1：主对比实验——开环多步预测与协方差校准（split={split_tag}）", MAIN_KEYS)
    _ol_table(f"### 表 1b：协方差解码与单因素消融对照（split={split_tag}）", COV_ABL_KEYS)

    # 连续漏检长度分组表
    lines.append("### 表 2：按连续漏检长度分组的一步位置预测 RMSE (m) / 95%覆盖率")
    lines.append("| 方法 | 正常检测 (0帧) | 连续漏检 1 帧 | 连续漏检 2 帧 | 连续漏检 ≥3 帧 |")
    lines.append("| :--- | :---: | :---: | :---: | :---: |")
    for k in ORDER:
        if k not in ol:
            continue
        ms = ol[k].get("h1_miss_streaks", {})
        row = [f"{ms[t]['pos_rmse']:.1f} / {ms[t]['cov95']:.3f}" if t in ms else "-" for t in ["miss0", "miss1", "miss2", "miss3p"]]
        lines.append(f"| {NAMES[k]} | " + " | ".join(row) + " |")
    lines.append("")

    # 分模式（修正后 mode[:, ks]）
    subs = ["平稳CV", "匀加速CA", "恒转弯CT", "时变机动", "漏检期间"]
    lines.append("### 表 3：分运动模式一步预测对比（修正 mode[k] 对齐；RMSE m / 4维NLL均值 / 95%覆盖率）")
    lines.append("| 方法 | " + " | ".join(subs) + " |")
    lines.append("| :--- | " + " | ".join([":---:"] * len(subs)) + " |")
    for k in ORDER:
        if k not in ol:
            continue
        s = ol[k]["h1_subsets"]
        row = [f"{s[sn]['pos_rmse']:.1f} / {s[sn].get('nll4_mean', s[sn]['nll4']):.2f} / {s[sn]['cov95']:.3f}" if sn in s else "-" for sn in subs]
        lines.append(f"| {NAMES[k]} | " + " | ".join(row) + " |")
    lines.append("")

    if res.get("pd_sweep"):
        pds = sorted([float(k) for k in res["pd_sweep"].keys()])
        pkeys = [f"{p:.2f}" for p in pds]
        lines.append("### 表 4：跨检测概率 Pd 泛化鲁棒性（1步RMSE / 5步RMSE / 1步95%覆盖率；全模型含 M5/M6）")
        lines.append("| 方法 | " + " | ".join([f"Pd={p:.2f}" for p in pds]) + " |")
        lines.append("| :--- | " + " | ".join([":---:"] * len(pds)) + " |")
        for k in ORDER:
            if k not in res["pd_sweep"][pkeys[0]]:
                continue
            row = [f"{res['pd_sweep'][pk][k]['h1_pos']:.1f} / {res['pd_sweep'][pk][k]['h5_pos']:.1f} / {res['pd_sweep'][pk][k]['h1_cov95']:.3f}" for pk in pkeys]
            lines.append(f"| {NAMES[k]} | " + " | ".join(row) + " |")
        lines.append("")

    cl = res["closed"]
    conds = list(cl.keys())
    if conds:
        for title, m, fmt in [
            ("### 表 5：多目标 JPDA 闭环全程 OSPA (m, p=2, c=600 m)", "ospa", "{:.1f}"),
            ("### 表 6：目标视角持续漏跟率（弥补航迹合并/重复跟踪盲区）", "tgt_miss_rate", "{:.3f}"),
            ("### 表 7：重复跟踪帧率（≥2 航迹吸附同一真目标）", "dup_track_rate", "{:.3f}"),
            ("### 表 8：全程身份保持率（未漏跟且末段保持初始 ID）", "id_keep_rate", "{:.3f}"),
            ("### 表 9：有效未失跟位置 RMSE (m)", "pos_rmse", "{:.1f}"),
            ("### 表 10：平均波门面积 (m²，失跟前)", "gate_area", "{:.0f}"),
            ("### 表 11：闭环一步预测位置 NEES（理想值 2.0）", "nees_pos", "{:.2f}"),
        ]:
            lines.append(title)
            lines.append("| 方法 | " + " | ".join(conds) + " |")
            lines.append("| :--- | " + " | ".join(["---:"] * len(conds)) + " |")
            for k in ORDER:
                if k not in cl[conds[0]]:
                    continue
                row = [fmt.format(cl[c][k][m]) for c in conds]
                lines.append(f"| {NAMES[k]} | " + " | ".join(row) + " |")
            lines.append("")

        # 全工况 OSPA 较 IMM 配对 Bootstrap 95% 置信区间（统一列全，不漏标）
        if boot_cl:
            lines.append("### 表 12：全工况 OSPA 相对 IMM 差值的配对 Bootstrap 95% 置信区间（负值优于 IMM，* 显著优于，! 显著劣于）")
            lines.append("| 方法 | " + " | ".join(conds) + " |")
            lines.append("| :--- | " + " | ".join([":---:"] * len(conds)) + " |")
            for k in ORDER:
                if k == "imm" or k not in boot_cl[conds[0]]:
                    continue
                row = []
                for c in conds:
                    lo, hi = boot_cl[c][k]
                    sig = " *" if hi < 0 else (" !" if lo > 0 else "")
                    row.append(f"[{lo:+.1f}, {hi:+.1f}]{sig}")
                lines.append(f"| {NAMES[k]} | " + " | ".join(row) + " |")
            lines.append("")

        s2c = [c for c in conds if c.startswith("S2_")]
        if s2c:
            lines.append("### 表 13：S2 编队平行段 JPDA 航迹合并统计（平均间距 m / 有效间距<80m占比 / 最长连续合并帧数）")
            lines.append("| 方法 | " + " | ".join(s2c) + " |")
            lines.append("| :--- | " + " | ".join([":---:"] * len(s2c)) + " |")
            for k in ORDER:
                if k not in cl[s2c[0]]:
                    continue
                row = [f"{cl[c][k]['par_spacing']:.1f} m / {cl[c][k]['par_coal_rate']:.1%} / {cl[c][k]['par_coal_dur']:.1f}帧" for c in s2c]
                lines.append(f"| {NAMES[k]} | " + " | ".join(row) + " |")
            lines.append("")

    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    print("Saved markdown tables to", out_path, flush=True)


def _load_or_gen_final_test(N=2000, n=80, seed=2003):
    path = os.path.join(OUT, "data_test_final.npz")
    if os.path.exists(path):
        d = dict(np.load(path))
        if d["X"].shape[0] >= N and d["X"].shape[1] == n and "mode" in d:
            return {k: v[:N] for k, v in d.items()} if d["X"].shape[0] > N else d
    rng = np.random.default_rng(seed)
    d = gen_single_trajectories(N, rng, n=n, trans_frac=0.20)
    np.savez_compressed(path, **d)
    print(f"Generated independent final test set ({N}x{n}, seed={seed}) -> {path}", flush=True)
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="v5_3_formal")
    ap.add_argument("--split", default="val", choices=["val", "legacy_test", "final_test"])
    ap.add_argument("--baseline_dir", default="", help="可选复用冻结基线目录（如 outputs_v5/v5_2_formal）以加载 lstm/informtp")
    ap.add_argument("--mc", type=int, default=0, help="0 表示按 split 自动选择（val=20, test=50）")
    ap.add_argument("--pd_n", type=int, default=1000)
    ap.add_argument("--open_n", type=int, default=2000)
    ap.add_argument("--skip_pd", action="store_true")
    ap.add_argument("--skip_closed", action="store_true")
    args = ap.parse_args()

    model_dir = os.path.join(OUT, args.tag)
    bdir = args.baseline_dir.strip() or None
    if bdir and not os.path.isabs(bdir):
        bdir = os.path.join(BASE, bdir)

    va = dict(np.load(os.path.join(DATA_DIR, "data_val.npz")))
    if args.split == "val":
        te = va
        mc_use = args.mc if args.mc > 0 else 20
        seed_base = 5200
        suite = [
            ("S1_compact", [1.04], 1.04),
            ("S1_stress", [2.08], None),
            ("S3", [2.08], 2.08),
            ("S2", [2.08], 2.08),
        ]
    elif args.split == "legacy_test":
        te = dict(np.load(os.path.join(DATA_DIR, "data_test.npz")))
        mc_use = args.mc if args.mc > 0 else 50
        seed_base = 1200
        suite = [
            ("S1_compact", [0.0, 1.04, 2.08], 1.04),
            ("S1_stress", [0.0, 2.08, 4.17], None),
            ("S2", [0.0, 2.08, 4.17], 2.08),
            ("S3", [0.0, 2.08, 4.17], 2.08),
        ]
    else:
        te = _load_or_gen_final_test(N=max(args.open_n, 2000), n=80, seed=2003)
        mc_use = args.mc if args.mc > 0 else 50
        seed_base = 6200
        suite = [
            ("S1_compact", [0.0, 1.04, 2.08], 1.04),
            ("S1_stress", [0.0, 2.08, 4.17], None),
            ("S2", [0.0, 2.08, 4.17], 2.08),
            ("S3", [0.0, 2.08, 4.17], 2.08),
        ]

    te_eval = {k: v[:args.open_n] for k, v in te.items()} if args.open_n < te["X"].shape[0] else te
    out_suffix = f"{args.tag}_{args.split}"

    t0 = time.time()
    kf_sig, imm_cfg = tune_baselines(va, np.random.default_rng(700))
    ms_open = load_methods_v5(kf_sig, imm_cfg, model_dir, DEVICE, baseline_dir=bdir)
    ms_jpda = load_methods_v5(kf_sig, imm_cfg, model_dir, torch.device("cpu"), baseline_dir=bdir)

    print(f"=== 1. 单目标开环多步预测评估（split={args.split}, N={te_eval['X'].shape[0]}） ===", flush=True)
    open_res = {}
    track_ses = {}
    ex_keep = {}
    for k in ORDER:
        if k not in ms_open:
            continue
        t1 = time.time()
        rec = run_single(ms_open[k], te_eval, np.random.default_rng(701), collect=True)
        open_res[k], track_ses[k] = openloop_metrics(rec, te_eval)
        p = open_res[k]["per_h"]
        m3 = open_res[k]["h1_miss_streaks"].get("miss3p", {}).get("pos_rmse", np.nan)
        print(f"  {NAMES[k]:24s} | h1={p['pos_rmse'][0]:5.2f} h3={p['pos_rmse'][2]:5.2f} h5={p['pos_rmse'][4]:5.2f} "
              f"vel={p['vel_rmse'][0]:4.2f} m3+={m3:5.1f} nll_m={p['nll4_mean'][0]:5.2f}/{p['nll4_mean'][4]:5.2f} "
              f"nees2/4={p['nees2'][0]:.2f}/{p['nees4'][0]:.2f} cov95={p['cov95'][0]:.3f}/{p['cov95'][4]:.3f} ({time.time() - t1:.1f}s)", flush=True)
        ex_keep[k] = dict(px=rec["px"][:60], pP=rec["pP"][:60], pos=rec["pos"][:60], dt=rec["dt"][:60])

    open_boot = {}
    open_boot_m5 = {}
    for k in open_res:
        if k != "imm" and "imm" in track_ses:
            open_boot[k] = dict(
                h1=paired_boot_rmse_diff(track_ses[k][0], track_ses["imm"][0]),
                h5=paired_boot_rmse_diff(track_ses[k][4], track_ses["imm"][4]),
            )
        if k != "direct_full" and "direct_full" in track_ses:
            open_boot_m5[k] = dict(
                h1=paired_boot_rmse_diff(track_ses[k][0], track_ses["direct_full"][0]),
                h5=paired_boot_rmse_diff(track_ses[k][4], track_ses["direct_full"][4]),
            )

    lat_ms = benchmark_latency_cpu(kf_sig, imm_cfg, model_dir, te_eval, baseline_dir=bdir)
    print("  CPU 单帧耗时 (ms/frame):", lat_ms, flush=True)

    with open(os.path.join(OUT, f"open_examples_{out_suffix}.pkl"), "wb") as f:
        pickle.dump(dict(
            X=te_eval["X"][:60], Z=te_eval["Z"][:60], det=te_eval["det"][:60],
            amag=te_eval["amag"][:60], mode=te_eval["mode"][:60], example=ex_keep,
        ), f)

    pd_sweep = {}
    if not args.skip_pd:
        print("=== 2. 跨检测概率 Pd ∈ [0.60, 1.00] 泛化鲁棒性评估 ===", flush=True)
        pd_grid = [0.60, 0.70, 0.80, 0.85, 0.90, 0.95, 1.00]
        base_te = {k: v[:args.pd_n] for k, v in te.items()}
        for pi, pd_val in enumerate(pd_grid):
            rng_p = np.random.default_rng(900 + pi)
            det_p = rng_p.random(base_te["det"].shape) < pd_val
            det_p[:, :LMIN] = True
            d_pd = {**base_te, "det": det_p}
            pd_sweep[f"{pd_val:.2f}"] = {}
            for k in ORDER:
                if k not in ms_open:
                    continue
                rec = run_single(ms_open[k], d_pd, np.random.default_rng(950 + pi), collect=True)
                r, _ = openloop_metrics(rec, d_pd)
                pd_sweep[f"{pd_val:.2f}"][k] = dict(
                    h1_pos=r["per_h"]["pos_rmse"][0],
                    h5_pos=r["per_h"]["pos_rmse"][4],
                    h1_vel=r["per_h"]["vel_rmse"][0],
                    h1_nll=r["per_h"]["nll4"][0],
                    h1_nll_mean=r["per_h"]["nll4_mean"][0],
                    h1_cov95=r["per_h"]["cov95"][0],
                    h5_cov95=r["per_h"]["cov95"][4],
                )
            row = " ".join(f"{k}={pd_sweep[f'{pd_val:.2f}'][k]['h1_pos']:5.1f}" for k in ["imm", "grud", "direct_full", "phys_add", "phys_add_nb"] if k in pd_sweep[f"{pd_val:.2f}"])
            print(f"  Pd={pd_val:.2f} | {row}", flush=True)

    closed = {}
    closed_boot = {}
    closed_boot_m5 = {}
    per_mc_all = {}
    ospa_curves = {}
    keep_closed = {}
    if not args.skip_closed:
        print(f"=== 3. 多目标 JPDA 闭环跟踪评估（split={args.split}, {mc_use} 次蒙特卡洛, seed_base={seed_base}） ===", flush=True)
        for sc_i, (sc, rhos, vis_r) in enumerate(suite):
            for r_i, rho in enumerate(rhos):
                cname = f"{sc}_rho{rho:g}"
                t1 = time.time()
                rng_s = np.random.default_rng(seed_base + sc_i * 100 + r_i)
                bag = {k: [] for k in ORDER if k in ms_jpda}
                per_mc_ospa = {k: [] for k in bag}
                curve_bag = {k: [] for k in bag}
                for mc in range(mc_use):
                    scen = scenario_targets_v5(sc, rng_s, pd=0.9)
                    frames = make_measurements(scen, rho, rng_s)
                    X_gt = scen["X"]
                    ks = np.arange(LMIN, X_gt.shape[1])
                    runs = {}
                    for k in bag:
                        out = run_scenario(ms_jpda[k], scen, frames, rho, pd=0.9)
                        bag[k].append(out["metrics"])
                        c_ospa = [frame_ospa(X_gt[:, kf, :2], out["est"][:, kf, :2]) for kf in ks]
                        per_mc_ospa[k].append(float(np.mean(c_ospa)))
                        curve_bag[k].append(c_ospa)
                        if mc == 0 and vis_r is not None and abs(rho - vis_r) < 1e-6:
                            runs[k] = out
                    if mc == 0 and vis_r is not None and abs(rho - vis_r) < 1e-6:
                        keep_closed[sc] = dict(scen=scen, frames=frames, rho=rho, runs=runs)
                closed[cname] = {k: aggregate(bag[k]) for k in bag}
                per_mc_all[cname] = per_mc_ospa
                ospa_curves[cname] = {k: np.mean(curve_bag[k], axis=0).tolist() for k in curve_bag}
                closed_boot[cname] = {
                    k: paired_boot_mean_diff(per_mc_ospa[k], per_mc_ospa["imm"])
                    for k in bag if k != "imm"
                }
                if "direct_full" in per_mc_ospa:
                    closed_boot_m5[cname] = {
                        k: paired_boot_mean_diff(per_mc_ospa[k], per_mc_ospa["direct_full"])
                        for k in bag if k != "direct_full"
                    }
                row_s = " | ".join(
                    f"{k}:{closed[cname][k]['ospa']:.1f}/m={closed[cname][k]['tgt_miss_rate']:.2f}/g={closed[cname][k]['gate_area']/1e3:.0f}k"
                    for k in ["imm", "grud", "direct_full", "phys_add", "phys_add_nb"] if k in bag
                )
                print(f"  {cname:18s} ({time.time() - t1:5.1f}s) | {row_s}", flush=True)

    track_se_json = {k: {str(h): v.tolist() for h, v in d.items()} for k, d in track_ses.items()}
    res = dict(
        split=args.split, seed_base=seed_base, mc=mc_use,
        kf_sigma=kf_sig, imm_cfg=list(imm_cfg), latency_ms=lat_ms,
        open=open_res, open_boot_vs_imm=open_boot, open_boot_vs_m5=open_boot_m5,
        pd_sweep=pd_sweep, closed=closed, closed_boot_vs_imm=closed_boot,
        closed_boot_vs_m5=closed_boot_m5, ospa_curves=ospa_curves,
    )
    jpath = os.path.join(OUT, f"results_{out_suffix}.json")
    with open(jpath, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    # 单独保存逐航迹 SE 与逐场 OSPA，支持无重跑即时任意配对 Bootstrap
    np.savez_compressed(
        os.path.join(OUT, f"raw_arrays_{out_suffix}.npz"),
        track_se_json=json.dumps(track_se_json),
        per_mc_ospa_json=json.dumps(per_mc_all),
    )
    if keep_closed:
        with open(os.path.join(OUT, f"closed_examples_{out_suffix}.pkl"), "wb") as f:
            pickle.dump(keep_closed, f)
    make_markdown_tables(res, os.path.join(OUT, f"tables_{out_suffix}.md"))
    print(f"v5.3 EVAL DONE in {time.time() - t0:.1f}s -> {jpath}", flush=True)


if __name__ == "__main__":
    main()
