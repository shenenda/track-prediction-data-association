"""复核会话诊断 A 的 M6 统计，仅读取 v5.2 已训练权重。
原统计按一步预测速度定横轴。并列报告同时间窗、同样本条件下的 Q、P 和实际误差。
"""
import sys, os, json
from pathlib import Path
base = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(base))
os.environ.setdefault("KMP_DUPLICATE_LIB_OK","TRUE")
import numpy as np
import torch
from jpda import make_measurements, run_scenario
from models_v5 import build_recurrent_model, UnifiedNNMethod, scenario_targets_v5
from common import LMIN

torch.set_num_threads(1)
mdl = build_recurrent_model("phys_add",d=128,nlayers=2)
with (base/"outputs_v5/v5_2_formal/model_phys_add.pt").open("rb") as f:
    mdl.load_state_dict(torch.load(f,map_location="cpu",weights_only=True))
method = UnifiedNNMethod("phys_add",mdl,device=torch.device("cpu"))
output={}
for name in ("S2","S1_stress"):
    rng=np.random.default_rng(1200)
    data=[]
    for mc in range(15):
        sc=scenario_targets_v5(name,rng,pd=.90)
        frames=make_measurements(sc,2.08,rng)
        X=sc["X"]
        nt,n=X.shape[:2]
        out=run_scenario(method,sc,frames,2.08,pd=.90,record=True)
        pr=out["pred"][:,LMIN:]
        P=out["predP"][:,LMIN:]
        # UnifiedNNMethod 返回时额外加的正对角数值保护
        post=out["rec"]["P"][:,LMIN-1:-1]
        Qvv=P[...,2:,2:]-post[...,2:,2:]-.01*np.eye(2)
        err=X[:,LMIN:]-pr
        def normal(v):
            u=v/np.linalg.norm(v,axis=-1,keepdims=True)
            return np.stack([-u[...,1],u[...,0]],axis=-1)
        a=normal(pr[...,2:])
        b=normal(out["rec"]["vel"][:,LMIN-1:-1])
        def vvar(v,m):
            return np.einsum("nti,ntij,ntj->nt",v,m,v)
        pvar=vvar(a,P[...,2:,2:])
        e2=(a*err[...,2:]).sum(-1)**2
        qvar=vvar(a,Qvv)
        qorig=vvar(b,Qvv)
        dist=np.linalg.norm(err[...,:2],axis=-1)
        lo,hi=sc.get("par_win",(LMIN,n-1))
        k=np.broadcast_to(np.arange(LMIN,n)[None,:],pvar.shape)
        data.append(np.stack((k,pvar,e2,qvar,qorig,dist),axis=-1).reshape(-1,6))
    k,pvar,e2,qvar,qorig,dist=np.concatenate(data,axis=0).T
    window=(k>=lo)&(k<=hi)
    output[name]={"seed":1200,"mc":15,"rho":2.08,"window":[lo,hi]}
    for label,mask in [("full",np.ones_like(window)),("window_all",window),
                       ("window_error_le400",window&(dist<=400.))]:
        val=dict(n=int(mask.sum()),p_mean=pvar[mask].mean(),e2_mean=e2[mask].mean(),
                 p_over_e2=pvar[mask].mean()/e2[mask].mean(),
                 sqrt_mean_q_vprev=np.sqrt(qorig[mask].mean()),
                 sqrt_mean_q_vpred=np.sqrt(qvar[mask].mean()))
        output[name][label]=val
        print(name,label,val,flush=True)
Path(__file__).with_suffix(".json").write_text(json.dumps(output,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')

