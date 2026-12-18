"""多目标 JPDA 闭环微调（on-policy 收集闭环含 P_(t|t) 历史 + 单目标自举混合，v3）。"""
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import argparse, time
import numpy as np
import torch
from common import *
from methods import *
from runner import run_single
from jpda import make_measurements, run_scenario
from train import OUT, get_data, train, const_cov


def random_scene(rng):
    typ = rng.choice(["S1", "S2", "S3"], p=[0.4, 0.3, 0.3])
    rho = float(rng.choice([0.0, 2.08, 4.17]))
    if typ == "S1":
        scen = scenario_targets("S1", rng, pd=rng.uniform(0.85, 0.95))
    elif typ == "S2":
        # 截短为 75 帧以加快收集并覆盖并入+平行+分离
        scen = scenario_targets(
            "S2", rng, pd=rng.uniform(0.85, 0.95),
            d_par=rng.uniform(120.0, 240.0), nform=int(rng.integers(2, 4)),
            v_form=rng.uniform(220.0, 360.0))
    else:
        scen = scenario_targets(
            "S3", rng, pd=rng.uniform(0.85, 0.95),
            angle=rng.uniform(12.0, 40.0), ncross=int(rng.integers(2, 4)))
    return scen, rho


def collect(meth, n_scenes, seed):
    rng = np.random.default_rng(seed)
    # 按统一轨迹长度（截取前 70 帧）拼接，方便批处理滑窗
    L = 70
    recs = []
    for _ in range(n_scenes):
        scen, rho = random_scene(rng)
        frames = make_measurements(scen, rho, rng)
        out = run_scenario(meth, scen, frames, rho, pd=0.9, record=True)
        r = out["rec"]
        n_cur = r["c"].shape[1]
        if n_cur > L:
            s = rng.integers(0, n_cur - L + 1)
            if s > 0:
                # 保留从 s 开始的连续片段（长度 L）
                r = {k: v[:, s:s + L] for k, v in r.items()}
            else:
                r = {k: v[:, :L] for k, v in r.items()}
        recs.append(r)
    return {k: np.concatenate([r[k] for r in recs], 0) for k in recs[0]}


def concat(a, b):
    keys = ["pos", "vel", "inn", "trs", "c", "dt", "R", "P", "X"]
    return {k: np.concatenate([a[k], b[k]], 0) for k in keys}


def track_mask(rec, thr=450.0):
    e = np.linalg.norm(rec["pos"] - rec["X"][..., :2], axis=-1)
    return e <= thr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kinds", default="mse,phys,nobase,full")
    ap.add_argument("--src", default="offline")
    ap.add_argument("--dst", default="closedloop")
    ap.add_argument("--scenes", type=int, default=400)
    ap.add_argument("--val_scenes", type=int, default=80)
    ap.add_argument("--nsingle", type=int, default=5000)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--per_epoch", type=int, default=153600)
    args = ap.parse_args()

    SRC = os.path.join(OUT, args.src)
    DST = os.path.join(OUT, args.dst)
    os.makedirs(DST, exist_ok=True)
    tr = get_data("train", 20000, 101)
    va = get_data("val", 2000, 102)
    sub_tr = {k: v[:args.nsingle] for k, v in tr.items()}
    sub_va = {k: v[:600] for k, v in va.items()}

    for kind in args.kinds.split(","):
        model = PredNet(kind)
        model.load_state_dict(load_pt(os.path.join(SRC, f"model_{kind}.pt"), map_location=DEVICE))
        C = np.load(os.path.join(SRC, "const_cov_mse.npy")) if kind == "mse" else None
        # 多目标小 batch 逐帧推理放 CPU 省去内核切换，或 GPU 也可；单目标大 batch 走 GPU
        meth_cl = NNMethod(kind, model, C, device=torch.device("cpu"))
        t0 = time.time()
        cl_tr = collect(meth_cl, args.scenes, 700000)
        cl_va = collect(meth_cl, args.val_scenes, 800000)
        meth_gpu = NNMethod(kind, model, C, device=DEVICE)
        rng = np.random.default_rng(11)
        st_tr = run_single(meth_gpu, sub_tr, rng, contaminate=True)
        st_va = run_single(meth_gpu, sub_va, rng, contaminate=True)
        rec_tr = concat(cl_tr, st_tr)
        rec_va = concat(cl_va, st_va)
        m_tr, m_va = track_mask(rec_tr), track_mask(rec_va)
        e = np.linalg.norm(cl_tr["pos"] - cl_tr["X"][..., :2], axis=-1)
        msg = (f"[{kind}] closed-loop tracks={cl_tr['c'].shape[0]} err_med={np.median(e):.1f}m "
               f"frac(>350m)={np.mean(e > 350):.4f} data {time.time() - t0:.1f}s")
        print(msg, flush=True)
        log = [msg]
        model.to(DEVICE).train()
        model, best, (Iv, Kv) = train(
            kind, rec_tr, rec_va, args.epochs, args.per_epoch, 0, 2e-4, model=model, log=log,
            seed=3, mask_tr=m_tr, mask_va=m_va)
        if kind == "mse":
            C = const_cov(model, rec_va, Iv, Kv)
            np.save(os.path.join(DST, "const_cov_mse.npy"), C)
        save_pt(model.state_dict(), os.path.join(DST, f"model_{kind}.pt"))
        with open(os.path.join(DST, f"finetune_log_{kind}.txt"), "w", encoding="utf-8") as fh:
            fh.write("\n".join(log) + f"\nbest_val={best}\n")


if __name__ == "__main__":
    main()
