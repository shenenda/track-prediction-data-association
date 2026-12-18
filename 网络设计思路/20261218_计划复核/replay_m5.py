"""仅回放固定 M5，用原始随机序列、JPDA 和评价函数。
每种关联策略都用自己的历史更新，候选产生规则相同，后续候选集合可以不同。
"""
import os, sys, json, time
from pathlib import Path
base = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(base))
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("TORCH_FORCE_WEIGHTS_ONLY_LOAD", "1")
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
import jpda
from eval_v5 import scenario_targets_v5, paired_boot_mean_diff
from methods import init_from_meas, meas_cov, sym
from models_v5 import build_recurrent_model, UnifiedNNMethod
from common import LMIN, GAMMA, PG

torch.set_num_threads(1)
root = base / "outputs_v5"
report = json.loads((root/"results_v5_2_formal.json").read_text(encoding="utf8"))
net = build_recurrent_model("direct_full", d=128, nlayers=2)
with (root/"v5_2_formal/model_direct_full.pt").open("rb") as stream:
    net.load_state_dict(torch.load(stream, map_location="cpu", weights_only=True))
model = UnifiedNNMethod("direct_full", net, device=torch.device("cpu"))
N = 50
PD = 0.90

def filtered(family, cases, rho):
    # CPU 批量推理，场次间无共享目标或量测，每个场次独立关联
    nt, n = cases[0][0]["det"].shape
    m = nt*N
    est = np.full((m,n,4), np.nan)
    pred = np.full_like(est,np.nan)
    predP = np.full((m,n,4,4), np.nan)
    area = np.full((m,n),np.nan)
    cap = np.full_like(area,np.nan)
    top = np.full_like(area,np.nan)
    truth_z = np.concatenate([scen["Z"] for scen,frames in cases])
    det = np.concatenate([scen["det"] for scen,frames in cases])
    state = init_from_meas(truth_z[:,:LMIN])
    model.init_state(state)
    lam = max(rho*1e-6,1e-9)
    for k in range(LMIN,n):
        xs, Ps = model.predict(state,1)
        x, P = xs[:,0], Ps[:,0]
        S = sym(P[:,:2,:2]+meas_cov(x[:,:2]))
        inv = np.linalg.inv(S)
        detS = np.maximum(np.linalg.det(S),1e-12)
        area[:,k] = np.pi*GAMMA*np.sqrt(detS)
        zz = np.zeros((m,6,2))
        b = np.zeros((m,6))
        for t,(scen,frames) in enumerate(cases):
            ix = slice(t*nt,(t+1)*nt)
            zs,ids = frames[k]
            nu = zs[None,:,:]-x[ix,None,:2]
            d2 = np.einsum("tmi,tij,tmj->tm",nu,inv[ix],nu)
            good = d2<=GAMMA
            logN = -.5*d2 - np.log(2*np.pi) - .5*np.log(detS[ix,None])
            kept = np.zeros_like(good)
            for i in range(nt):
                ir = t*nt+i
                cand = np.flatnonzero(good[i])
                if len(cand)>6:
                    cand = cand[np.argsort(d2[i,cand])[:6]]
                kept[i,cand] = True
                if det[ir,k]:
                    cap[ir,k] = float(np.any(good[i] & (ids==i)))
                    top[ir,k] = float(np.any(kept[i] & (ids==i)))
            if family == "JPDA":
                prob,_ = jpda.jpda_betas(good,logN,d2,lam,PD)
            elif family == "MAP":
                # 对应 JPDA 相同的单个联合事件权重，每条航迹可选择漏检
                ll = np.where(kept,logN+np.log(PD)-np.log(lam),-np.inf)
                cost = -np.column_stack([ll,np.full((nt,nt),np.log(1-PD*PG))])
                rows,cols = linear_sum_assignment(cost)
                hit = cols<len(zs)
                prob = np.zeros_like(d2)
                prob[rows[hit],cols[hit]] = 1.
            elif family in ("known_gate","known_free"):
                prob = (ids[None,:]==np.arange(nt)[:,None]).astype(float)
                if family == "known_gate":
                    prob *= kept
            else:
                raise ValueError(family)
            for i in range(nt):
                ir = t*nt+i
                hit = np.flatnonzero(prob[i])
                zz[ir,:len(hit)] = zs[hit]
                b[ir,:len(hit)] = prob[i,hit]
        model.update(state,x,P,zz,b,np.clip(1.-b.sum(axis=1),0.,1.),b>0,lam,PD)
        est[:,k],pred[:,k],predP[:,k] = state["x"],x,P
    metrics = []
    for t,(scen,_) in enumerate(cases):
        ix = slice(t*nt,(t+1)*nt)
        out = dict(est=est[ix],pred=pred[ix],predP=predP[ix],garea=area[ix],capt=cap[ix])
        metric = jpda.scenario_metrics(scen,out)
        metric["gate_n_all"] = int(np.nansum(cap[ix]))
        metric["top_n"] = int(np.nansum(top[ix]))
        metric["det_n"] = np.isfinite(top[ix]).sum()
        metrics.append(metric)
    summary = jpda.aggregate(metrics)
    summary["gate_all_detected"] = sum(x["gate_n_all"] for x in metrics)/sum(x["det_n"] for x in metrics)
    summary["top6_all_detected"] = sum(x["top_n"] for x in metrics)/sum(x["det_n"] for x in metrics)
    per_mc = [float(x['ospa_sum']/x['ospa_n']) for x in metrics]
    return dict(summary=summary,ospa_per_mc=per_mc,counts=metrics)

def convert(x):
    if isinstance(x,np.generic): return x.item()
    raise TypeError

start=time.time()
out={}
for scene,rho,seed in [("S2",2.08,1401),("S1_compact",1.04,1201),("S1_stress",4.17,1302),("S3",2.08,1501)]:
    name=f"{scene}_rho{rho:g}"
    rng = np.random.default_rng(seed)
    cases=[]
    for _ in range(N):
        sc = scenario_targets_v5(scene,rng,pd=PD)
        cases.append((sc,jpda.make_measurements(sc,rho,rng)))
    results=out[name]={}
    ref=report["closed"][name]["direct_full"]
    print(name,"formal",ref["ospa"],ref["tgt_miss_rate"],flush=True)
    for family in ("JPDA","known_free","known_gate","MAP"):
        r = results[family] = filtered(family,cases,rho)
        stats = r["summary"]
        r["delta_ci_vs_jpda"] = paired_boot_mean_diff(r["ospa_per_mc"],results["JPDA"]["ospa_per_mc"])
        print(family, *(f"{k}={stats[k]:.5f}" for k in ("ospa","tgt_miss_rate","id_keep_rate","top6_all_detected","dup_track_rate","par_spacing","par_coal_rate") if k in stats),np.round(r["delta_ci_vs_jpda"],3),round(time.time()-start,1),flush=True)
    results["formal_jpda_observed_minus_saved"]={k:results["JPDA"]["summary"][k]-ref[k] for k in ref}
    Path(__file__).with_suffix(".json").write_text(json.dumps(out,ensure_ascii=False,indent=2,default=convert,allow_nan=False),encoding="utf8")

