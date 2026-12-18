"""回放 v5.2 的五组概率网络和 IMM。只向本脚本所在目录写入统计结果。"""
import os, sys
from pathlib import Path
base = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(base))
os.environ.setdefault("KMP_DUPLICATE_LIB_OK","TRUE")
os.environ.setdefault("TORCH_FORCE_WEIGHTS_ONLY_LOAD","1")
import numpy as np
import json, torch
from eval_v5 import load_methods_v5, run_single, LMIN, H, paired_boot_rmse_diff, DEVICE
torch.set_num_threads(3)
tag = "v5_2_formal"
root = base / "outputs_v5"
s = json.loads((root/f"results_{tag}.json").read_text(encoding="utf8"))
te = dict(np.load(base/"outputs_v4/data_test.npz"))
keys = ["direct_full","phys_add","grud","phys_calib","mamba_calib","imm"]
ms = load_methods_v5(s["kf_sigma"],s["imm_cfg"],str(root/tag),DEVICE)
dates = np.arange(LMIN-1,te["X"].shape[1]-H)
out = dict(n_tracks=len(te["X"]), n_origins_per_track=len(dates), n_boot=4000, seed=2026,
           tag=tag, device=str(DEVICE), metrics={}, rmse_delta_m5_minus_other={})
se = {}
for key in keys:
    rec = run_single(ms[key],te,np.random.default_rng(701),collect=True)
    se[key] = {}
    miss = rec["dt"][:,dates]>=3
    stats = out["metrics"][key] = {}
    for h in (0,2,4):
        e = te["X"][:,dates+h+1]-rec["px"][:,dates,h]
        P = rec["pP"][:,dates,h]
        se[key][h] = (e[:,:,:2]**2).sum(axis=2).mean(axis=1)
        sign,ld = np.linalg.slogdet(P)
        assert (sign>0).all()
        nees = np.einsum('nti,ntij,ntj->nt',e,np.linalg.inv(P),e)
        ll = (nees+ld+4*np.log(2*np.pi))*.5
        rmse = np.sqrt(se[key][h].mean())
        stats[h+1] = dict(pos_rmse=rmse, nll4_mean=ll.mean(), nll4_median=np.median(ll),
                          nees4=nees.mean(), delta_to_archive=rmse-s["open"][key]["per_h"]["pos_rmse"][h])
        if h==0:
            stats[h+1]["miss3plus"] = dict(tracks=int(np.count_nonzero(miss.sum(axis=1))),origins=int(miss.sum()),
                                           pos_rmse=np.sqrt((e[miss,:2]**2).sum(axis=1).mean()))
    print(key, [stats[h]["pos_rmse"] for h in (1,3,5)], flush=True)
    del rec
for key in keys[1:]:
    rows = out["rmse_delta_m5_minus_other"][key] = {}
    for h in (0,2,4):
        a,b = se["direct_full"][h], se[key][h]
        rows[h+1] = dict(delta_m=np.sqrt(a.mean())-np.sqrt(b.mean()), ci95=paired_boot_rmse_diff(a,b))
Path(__file__).with_suffix(".json").write_text(json.dumps(out,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf8")

