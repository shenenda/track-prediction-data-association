"""v4 全套评估：开环多步预测（含 CA 细分与 InforMTP-2D / M6-Delta 消融）+ 跨 Pd 鲁棒性 + 多目标 JPDA 闭环评估。"""
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import argparse, json, time, pickle
import numpy as np
import torch
from common import *
from methods import *
from runner import run_single
from jpda import make_measurements, run_scenario, aggregate

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs_v4")
CHI2_2_95 = 5.991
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


def load_methods(kf_sig, imm_cfg, model_dir, dev_nn, include_informtp=True):
    ms = {
        "kf": KFMethod(kf_sig, NAMES["kf"]),
        "imm": IMMMethod(sig_lo=1.5, sig_hi=imm_cfg[0], sig_ct=3.0, a_ct=imm_cfg[1], p_stay=0.92, name=NAMES["imm"]),
    }
    if include_informtp:
        pinf = os.path.join(model_dir, "model_informtp.pt")
        if os.path.exists(pinf):
            mdl = InforMTP2DNet(seq_len=LMAX - 1, pred_len=H, d_model=128, nhead=4, d_ff=256, dropout=0.05)
            mdl.load_state_dict(load_pt(pinf, map_location=dev_nn))
            cpath = os.path.join(model_dir, "const_cov_informtp.npy")
            C = np.load(cpath) if os.path.exists(cpath) else None
            ms["informtp"] = InforMTPMethod(mdl, C, NAMES["informtp"], device=dev_nn)
    for kind in ["mse", "phys", "nobase", "delta", "full"]:
        p = os.path.join(model_dir, f"model_{kind}.pt")
        if not os.path.exists(p):
            continue
        mdl = RecPredNet(kind)
        mdl.load_state_dict(load_pt(p, map_location=dev_nn))
        C = np.load(os.path.join(model_dir, "const_cov_mse.npy")) if kind == "mse" else None
        ms[kind] = NNMethod(kind, mdl, C, NAMES[kind], device=dev_nn)
    return ms


def openloop_metrics(rec, data):
    X, det = data["X"], data["det"]
    mode = data.get("mode", np.zeros_like(det, dtype=np.int8))
    px, pP = rec["px"], rec["pP"]
    N, n = det.shape
    ks = np.arange(LMIN - 1, n - H)
    dt = rec["dt"]
    tags = {
        "全部": np.ones((N, len(ks)), bool),
        "平稳CV": (mode[:, ks] == 0) & (dt[:, ks] == 0),
        "匀加速CA": (mode[:, ks] == 1) & (dt[:, ks] == 0),
        "恒转弯CT": (mode[:, ks] == 2) & (dt[:, ks] == 0),
        "时变机动": (mode[:, ks] >= 3) & (dt[:, ks] == 0),
        "漏检期间": dt[:, ks] > 0,
    }
    res = {}
    per_h = {k: [] for k in ["pos_rmse", "vel_rmse", "nees4", "nees2", "cov95", "nll4"]}
    for h in range(H):
        e = X[:, ks + h + 1] - px[:, ks, h]
        P = pP[:, ks, h]
        Pi = np.linalg.inv(P)
        nees4 = np.einsum("nki,nkij,nkj->nk", e, Pi, e)
        e2 = e[..., :2]
        nees2 = np.einsum("nki,nkij,nkj->nk", e2, np.linalg.inv(P[..., :2, :2]), e2)
        detP = np.maximum(np.linalg.det(P), 1e-18)
        nll4 = 0.5 * (nees4 + np.log(detP) + 4.0 * np.log(2.0 * np.pi))
        per_h["pos_rmse"].append(float(np.sqrt((e2 ** 2).sum(-1).mean())))
        per_h["vel_rmse"].append(float(np.sqrt((e[..., 2:] ** 2).sum(-1).mean())))
        per_h["nees4"].append(float(nees4.mean()))
        per_h["nees2"].append(float(nees2.mean()))
        per_h["cov95"].append(float((nees2 <= CHI2_2_95).mean()))
        per_h["nll4"].append(float(np.median(nll4)))
        if h == 0:
            sub = {}
            for name, m in tags.items():
                if not np.any(m):
                    continue
                sub[name] = dict(
                    pos_rmse=float(np.sqrt((e2[m] ** 2).sum(-1).mean())),
                    vel_rmse=float(np.sqrt((e[..., 2:][m] ** 2).sum(-1).mean())),
                    nees2=float(nees2[m].mean()),
                    cov95=float((nees2[m] <= CHI2_2_95).mean()),
                    nll4=float(np.median(nll4[m])),
                    pos_std=float(np.sqrt(np.trace(P[..., :2, :2], axis1=-2, axis2=-1)[m]).mean()),
                    n=int(m.sum()),
                )
            res["h1_subsets"] = sub
    res["per_h"] = per_h
    ef = np.linalg.norm(rec["pos"] - X[..., :2], axis=-1)
    res["filt_pos_rmse"] = float(np.sqrt((ef[:, LMIN:] ** 2).mean()))
    res["diverged_frac"] = float(np.mean(ef.max(1) > 300.0))
    return res


def tune_baselines(va, rng):
    best_kf = None
    for s in [3.0, 5.0, 8.0, 12.0, 18.0]:
        rec = run_single(KFMethod(s), va, rng, collect=True)
        r = openloop_metrics(rec, va)
        sc = r["per_h"]["nll4"][0]
        print(f"KF sigma_a={s:4.1f}: h1 NLL={sc:.3f} pos_rmse={r['per_h']['pos_rmse'][0]:.2f} cov95={r['per_h']['cov95'][0]:.3f}", flush=True)
        if best_kf is None or sc < best_kf[1]:
            best_kf = (s, sc)
    best_imm = None
    for sh, act in [(12.0, 14.0), (16.0, 16.0), (18.0, 18.0), (22.0, 20.0)]:
        rec = run_single(IMMMethod(sig_lo=1.5, sig_hi=sh, sig_ct=3.0, a_ct=act, p_stay=0.92), va, rng, collect=True)
        r = openloop_metrics(rec, va)
        sc = r["per_h"]["nll4"][0]
        print(f"IMM (hi={sh},a={act}): h1 NLL={sc:.3f} pos_rmse={r['per_h']['pos_rmse'][0]:.2f} cov95={r['per_h']['cov95'][0]:.3f}", flush=True)
        if best_imm is None or sc < best_imm[1]:
            best_imm = ((sh, act), sc)
    return best_kf[0], best_imm[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mc", type=int, default=50)
    ap.add_argument("--rhos", default="0,2.08,4.17")
    ap.add_argument("--keep_rho", type=float, default=2.08)
    ap.add_argument("--model_dir", default="v4_main")
    ap.add_argument("--tag", default="v4_main")
    ap.add_argument("--skip_open", action="store_true")
    ap.add_argument("--skip_pd", action="store_true")
    args = ap.parse_args()

    va = dict(np.load(os.path.join(OUT, "data_val.npz")))
    te = dict(np.load(os.path.join(OUT, "data_test.npz")))
    kf_sig, imm_cfg = tune_baselines(va, np.random.default_rng(100))
    mdir = os.path.join(OUT, args.model_dir)
    results = dict(kf_sigma=kf_sig, imm_cfg=list(imm_cfg))

    # ---------- 第一层：开环单目标多步预测评估（含 InforMTP-2D 与 M6-Delta） ----------
    if not args.skip_open:
        methods_open = load_methods(kf_sig, imm_cfg, mdir, DEVICE, include_informtp=True)
        ol = {}
        example = {}
        for key, m in methods_open.items():
            t0 = time.time()
            rec = run_single(m, te, np.random.default_rng(7), collect=True)
            ol[key] = openloop_metrics(rec, te)
            example[key] = dict(px=rec["px"][:60], pP=rec["pP"][:60], pos=rec["pos"][:60], vel=rec["vel"][:60])
            p = ol[key]["per_h"]
            print(f"[open] {key:8s}: h1 pos={p['pos_rmse'][0]:5.1f} h5 pos={p['pos_rmse'][4]:5.1f} "
                  f"nll={p['nll4'][0]:.2f} nees2={p['nees2'][0]:.2f} cov95={p['cov95'][0]:.3f}/{p['cov95'][4]:.3f} ({time.time() - t0:.1f}s)",
                  flush=True)
        results["open"] = ol
        with open(os.path.join(OUT, f"open_examples_{args.tag}.pkl"), "wb") as fh:
            pickle.dump(dict(example=example, X=te["X"][:60], Z=te["Z"][:60], det=te["det"][:60],
                             amag=te["amag"][:60], mode=te["mode"][:60]), fh)

    # ---------- 跨 Pd 检测概率泛化扫描（1000 条测试轨迹） ----------
    if not args.skip_pd:
        methods_pd = load_methods(kf_sig, imm_cfg, mdir, DEVICE, include_informtp=False)
        Nsub = min(1000, te["X"].shape[0])
        base = {k: te[k][:Nsub].copy() for k in te}
        pd_grid = [0.60, 0.70, 0.80, 0.85, 0.90, 0.95, 1.00]
        pd_res = {}
        for pd_val in pd_grid:
            rng_p = np.random.default_rng(2026)
            d = {k: v.copy() for k, v in base.items()}
            det = rng_p.random(d["det"].shape) < pd_val
            det[:, :LMIN] = True
            d["det"] = det
            row = {}
            for key in ["kf", "imm", "phys", "nobase", "delta", "full"]:
                if key not in methods_pd:
                    continue
                r = openloop_metrics(run_single(methods_pd[key], d, np.random.default_rng(1), collect=True), d)
                row[key] = dict(
                    h1_pos=r["per_h"]["pos_rmse"][0],
                    h5_pos=r["per_h"]["pos_rmse"][4],
                    h1_nll=r["per_h"]["nll4"][0],
                    h1_cov95=r["per_h"]["cov95"][0],
                    h5_cov95=r["per_h"]["cov95"][4],
                    div=r["diverged_frac"],
                )
            pd_res[f"{pd_val:.2f}"] = row
            print(f"[Pd={pd_val:.2f}] IMM h1={row['imm']['h1_pos']:.1f} h5={row['imm']['h5_pos']:.1f} cov={row['imm']['h1_cov95']:.3f} "
                  f"| M6 h1={row['full']['h1_pos']:.1f} h5={row['full']['h5_pos']:.1f} cov={row['full']['h1_cov95']:.3f}", flush=True)
        results["pd_sweep"] = pd_res

    # ---------- 第二层：多目标 JPDA 闭环跟踪评估（小 batch 走 CPU 更低延迟） ----------
    methods_cl = load_methods(kf_sig, imm_cfg, mdir, torch.device("cpu"), include_informtp=False)
    rhos = [float(r) for r in args.rhos.split(",")]
    cl = {}
    keep = {}
    for sc in ["S1", "S2", "S3"]:
        for rho in rhos:
            per = {k: [] for k in methods_cl}
            t0 = time.time()
            for r in range(args.mc):
                srng = np.random.default_rng(10000 * (["S1", "S2", "S3"].index(sc) + 1) + r)
                scen = scenario_targets(sc, srng, pd=0.9)
                frames = make_measurements(scen, rho, srng)
                for key, m in methods_cl.items():
                    out = run_scenario(m, scen, frames, rho, pd=0.9)
                    per[key].append(out["metrics"])
                    if r == 0 and abs(rho - args.keep_rho) < 1e-6:
                        keep.setdefault(sc, dict(scen=scen, frames=frames, rho=rho, runs={}))
                        keep[sc]["runs"][key] = {k: out[k] for k in ["est", "pred", "predP", "garea"]}
            rk = f"{sc}_rho{rho:.2f}".replace(".00", "")
            cl[rk] = {k: aggregate(v) for k, v in per.items()}
            print(f"[closed] {rk} done {time.time() - t0:.1f}s", flush=True)
            for k, v in cl[rk].items():
                extra = f" par_d={v['par_spacing']:.1f}m coal={v['par_coal_rate']:.2%}" if "par_spacing" in v else ""
                print(f"   {k:7s}: ospa={v['ospa']:5.1f} pos={v['pos_rmse']:5.1f} lost={v['lost_rate']:.3f} "
                      f"gate={v['gate_area']:7.0f} capt={v['capture']:.3f} nees={v['nees_pos']:.2f}{extra}",
                      flush=True)
    results["closed"] = cl
    with open(os.path.join(OUT, f"results_{args.tag}.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=1)
    with open(os.path.join(OUT, f"closed_examples_{args.tag}.pkl"), "wb") as fh:
        pickle.dump(keep, fh)


if __name__ == "__main__":
    main()
