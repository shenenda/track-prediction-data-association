"""整理 v4 评估结果为 Markdown 表格（开环、分模式、跨 Pd、JPDA 闭环及编队合并）。"""
import json, os, sys

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs_v4")
KEYS_OPEN = ["kf", "imm", "informtp", "mse", "phys", "nobase", "delta", "full"]
KEYS_CL = ["kf", "imm", "mse", "phys", "nobase", "delta", "full"]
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


def main(tag):
    r = json.load(open(os.path.join(OUT, f"results_{tag}.json"), encoding="utf-8"))
    L = []
    ol = r["open"]
    keys_o = [k for k in KEYS_OPEN if k in ol]
    L.append("### 开环多步预测汇总（测试集 2000 条 × 80 帧）")
    L.append("| 方法 | 1步位置RMSE | 5步位置RMSE | 1步速度RMSE | 1步4维NLL | 5步4维NLL | 1步位置NEES | 1步95%覆盖率 | 5步95%覆盖率 |")
    L.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for k in keys_o:
        p = ol[k]["per_h"]
        L.append(f"| {NAMES[k]} | {p['pos_rmse'][0]:.1f} | {p['pos_rmse'][4]:.1f} | {p['vel_rmse'][0]:.1f} | "
                 f"{p['nll4'][0]:.2f} | {p['nll4'][4]:.2f} | {p['nees2'][0]:.2f} | {p['cov95'][0]:.3f} | {p['cov95'][4]:.3f} |")
    L.append("")

    L.append("### 开环分运动模式一步预测（位置RMSE / 4维NLL / 95%覆盖率）")
    subs = [s for s in ["平稳CV", "匀加速CA", "恒转弯CT", "时变机动", "漏检期间"] if s in ol[keys_o[0]]["h1_subsets"]]
    L.append("| 方法 | " + " | ".join(subs) + " |")
    L.append("| :--- | " + " | ".join([":---:"] * len(subs)) + " |")
    for k in keys_o:
        s = ol[k]["h1_subsets"]
        cells = [f"{s[n]['pos_rmse']:.1f} / {s[n]['nll4']:.2f} / {s[n]['cov95']:.3f}" for n in subs]
        L.append(f"| {NAMES[k]} | " + " | ".join(cells) + " |")
    L.append("")

    if "pd_sweep" in r:
        L.append("### 跨检测概率 P_d 泛化鲁棒性（1步RMSE / 5步RMSE / 1步95%覆盖率）")
        pkeys = sorted(r["pd_sweep"].keys(), key=float)
        L.append("| 方法 | " + " | ".join([f"Pd={p}" for p in pkeys]) + " |")
        L.append("| :--- | " + " | ".join([":---:"] * len(pkeys)) + " |")
        for k in ["kf", "imm", "phys", "nobase", "delta", "full"]:
            if k not in r["pd_sweep"][pkeys[0]]:
                continue
            cells = [f"{r['pd_sweep'][p][k]['h1_pos']:.1f} / {r['pd_sweep'][p][k]['h5_pos']:.1f} / {r['pd_sweep'][p][k]['h1_cov95']:.3f}" for p in pkeys]
            L.append(f"| {NAMES[k]} | " + " | ".join(cells) + " |")
        L.append("")

    cl = r["closed"]
    keys_c = [k for k in KEYS_CL if k in next(iter(cl.values()))]
    for m, lab, fmt in [("ospa", "全程 OSPA (m)", "{:.1f}"),
                        ("lost_rate", "失跟率", "{:.3f}"),
                        ("gate_area", "平均波门面积 (m²)", "{:.0f}"),
                        ("capture", "真实点迹入门率", "{:.3f}"),
                        ("nees_pos", "闭环一步预测位置NEES", "{:.2f}"),
                        ("pos_rmse", "未失跟位置RMSE (m)", "{:.1f}")]:
        L.append(f"**{lab}**")
        L.append("")
        L.append("| 方法 | " + " | ".join(cl.keys()) + " |")
        L.append("| :--- | " + " | ".join(["---:"] * len(cl)) + " |")
        for k in keys_c:
            L.append(f"| {NAMES[k]} | " + " | ".join(fmt.format(cl[c][k][m]) for c in cl) + " |")
        L.append("")

    s2_keys = [c for c in cl if c.startswith("S2_")]
    if s2_keys:
        L.append("**S2 编队平行段航迹合并统计（平均间距 m / 显著合并帧率）**")
        L.append("")
        L.append("| 方法 | " + " | ".join(s2_keys) + " |")
        L.append("| :--- | " + " | ".join([":---:"] * len(s2_keys)) + " |")
        for k in keys_c:
            cells = [f"{cl[c][k]['par_spacing']:.1f} m / {cl[c][k]['par_coal_rate']:.1%}" for c in s2_keys]
            L.append(f"| {NAMES[k]} | " + " | ".join(cells) + " |")
        L.append("")

    txt = "\n".join(L)
    open(os.path.join(OUT, f"tables_{tag}.md"), "w", encoding="utf-8").write(txt)
    print(txt)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "v4_main")
