"""Numerical screening only. No optimizer, dataset exposure or checkpoint writes."""
import hashlib
import math
import os
from pathlib import Path
import subprocess
import sys
import fcntl
import json
import torch

LAB=Path(__file__).resolve().parents[1]
REPO=Path(os.environ.get("REPO",str(Path.home()/"Projects/miniple-track-a"))).resolve()
sys.path[:0]=[str(LAB/"phase3"),str(REPO)]
from model import MiniPLEConfig
from model_a6_island import HardIslandMiniPLE, SoftIslandMiniPLE
from model_tf32_diagnostic import HardIslandMiniPLE as HardTF, SoftIslandMiniPLE as SoftTF
from test_island import reference

def precision(tf):
    torch.set_float32_matmul_precision("high" if tf else "highest")
    torch.backends.cuda.matmul.allow_tf32=tf
    torch.backends.cudnn.allow_tf32=False

def gradients(model,x,y,c,lam,tf,explicit=False):
    precision(tf)
    kw={} if c is None else dict(sampled_candidates=c,sampled_targets=torch.searchsorted(c,y.contiguous()))
    with torch.autocast("cuda",dtype=torch.bfloat16):
        if explicit:
            h=model._decoder(x)
            with torch.autocast("cuda",enabled=False):
                h=h.float()
                a=model.mtp_proj(h[:,:-1])
                w=model.token_embedding.weight.float()
                loss=reference(h,a,w,y,c,lam,model.soft)
            values=None
        else:
            loss,n,m=model(x,y,return_loss_components=True,mtp_weight_override=lam,**kw)
            values=[v.item() for v in (loss,n,m)]
    named=list(model.named_parameters())
    grads=torch.autograd.grad(loss,[v for _,v in named],allow_unused=True)
    return dict((n,None if g is None else g.detach()) for (n,_),g in zip(named,grads)),values

def error(actual,ref):
    assert actual.keys()==ref.keys()
    e=b=0.;focus=None;worst=[]
    for n,r in ref.items():
        g=actual[n]
        if r is None or g is None:
            assert r is None and g is None,n
            continue
        assert torch.isfinite(r).all().item() and torch.isfinite(g).all().item(),n
        ee=(g.float()-r.float()).square().sum().item()
        bb=r.float().square().sum().item()
        e+=ee;b+=bb
        rr=math.sqrt(ee/max(bb,1e-30))
        worst.append((n,rr,math.sqrt(bb)))
        if n=="mtp_proj.weight":
            assert bb>0
            focus=rr
    assert b>0 and focus is not None
    return math.sqrt(e/b),focus,sorted(worst,key=lambda x:x[1],reverse=True)[:3]

def run():
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    print("torch",torch.__version__,"GPU",torch.cuda.get_device_name(0),flush=True)
    print("TF32 permitted for candidate matmuls only (global matmul flag); cuDNN TF32 OFF in both. Actual kernel choice not measured.")
    print("Screening gates: strict vs explicit and candidate vs explicit aggregate/projection relative L2 <= 0.05; candidate vs strict forward abs/relative 1e-3; Hard/Soft forward equality 1e-6. No optimizer.")
    configs=[
        ("tiny",dict(vocab_size=128,max_seq_len=8,n_layers=2,d_model=64,d_ff=128,n_heads=4,n_kv_heads=2,head_dim=16,local_window=4,attention_pattern="GL",ple_dim=8),2,6,[80]),
        ("wide_head",dict(vocab_size=32768,max_seq_len=32,n_layers=2,attention_pattern="GL",local_window=16),1,32,[10240,14336]),
    ]
    records=[]
    for tag,overrides,B,T,supports in configs:
        for seed in (1337,1338):
            precision(False);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
            cfg=MiniPLEConfig(**overrides,attn_backend="flash",loss_backend="liger",gradient_checkpointing=True,mtp_weight=.4)
            h=HardIslandMiniPLE(cfg).cuda().train()
            s=SoftIslandMiniPLE(cfg).cuda().train();s.load_state_dict(h.state_dict())
            ht=HardTF(cfg).cuda().train();ht.load_state_dict(h.state_dict())
            st=SoftTF(cfg).cuda().train();st.load_state_dict(h.state_dict())
            x=torch.randint(0,cfg.vocab_size,(B,T),device="cuda")
            y=torch.randint(0,cfg.vocab_size,(B,T),device="cuda")
            candidates=[None]
            for k in supports:
                mandatory=y.flatten().unique()
                pool=torch.arange(cfg.vocab_size,device="cuda")
                pool=pool[~torch.isin(pool,mandatory)]
                c=torch.cat((mandatory,pool[:k-len(mandatory)])).sort().values
                assert len(c)==k
                candidates.append(c)
            for c in candidates:
                for lam in (.4,.1):
                    forward=[]
                    for strict,trial in ((h,ht),(s,st)):
                        # Evaluate exact FP32 island, explicit mathematical reference and TF32 trial independently.
                        ref,_=gradients(strict,x,y,c,lam,False,True)
                        base,v0=gradients(strict,x,y,c,lam,False)
                        cand,v1=gradients(trial,x,y,c,lam,True)
                        b_rel,b_focus,_=error(base,ref)
                        rel,focus,worst=error(cand,ref)
                        drel,dfocus,_=error(cand,base)
                        ok=(max(b_rel,b_focus,rel,focus,drel,dfocus)<=.05 and
                            all(math.isclose(a,b,abs_tol=1e-3,rel_tol=1e-3) for a,b in zip(v0,v1)))
                        rec=dict(shape=tag,seed=seed,candidates=cfg.vocab_size if c is None else len(c),weight=lam,soft=strict.soft,
                                 strict_rel=b_rel,strict_proj=b_focus,tf32_rel=rel,tf32_proj=focus,tf32_vs_strict_rel=drel,tf32_vs_strict_proj=dfocus,
                                 max_forward_delta=max(abs(a-b) for a,b in zip(v0,v1)),worst=worst,pass_gate=ok)
                        print("SCREEN_JSON",json.dumps(rec),flush=True);records.append(rec);forward.append(v1)
                        del ref,base,cand
                    forward_ok=all(math.isclose(a,b,abs_tol=1e-6,rel_tol=1e-6) for a,b in zip(*forward))
                    print("TF32 hard/soft forward:",forward_ok,flush=True)
                    if not forward_ok:records[-1]["pass_gate"]=False
            del h,s,ht,st,strict,trial,x,y,candidates
            torch.cuda.empty_cache()
    precision(False)
    failed=sum(not r["pass_gate"] for r in records)
    print(f"TF32 SCREENING: {'PASS' if not failed else 'FAIL'} ({len(records)-failed}/{len(records)} configurations)",flush=True)
    print("Diagnostic only. Original FP32 policy unchanged. No training authorization.",flush=True)
    return int(bool(failed))

def main():
    (LAB/"runs").mkdir(exist_ok=True)
    with (LAB/"runs/.a6_gpu.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for cwd,manifest in ((REPO,LAB/"phase3/source_expected.sha256"),(LAB/"phase3",LAB/"phase3/payload.sha256")):
            subprocess.run(["sha256sum","-c",str(manifest)],cwd=cwd,check=True)
        sys.exit(run())
if __name__=="__main__":
    main()
