"""Compare local trusted A6 Phase 3 checkpoints; no training or modifications."""
import argparse
import math
from pathlib import Path
import numpy as np
import torch

def compare(a,b,path,report):
    if type(a) is not type(b):
        report['structural'].append(path+': type mismatch');return
    if isinstance(a,torch.Tensor):
        if a.shape!=b.shape or a.dtype!=b.dtype or a.layout!=b.layout:
            report['structural'].append(path+': tensor metadata mismatch');return
        report['tensors']+=1
        if a.is_floating_point() or a.is_complex():
            if not (torch.isfinite(a).all() and torch.isfinite(b).all()):
                report['nonfinite'].append(path)
        # Compare actual representation, including signed zeros.
        same=torch.equal(a.contiguous().reshape(-1).view(torch.uint8),
                         b.contiguous().reshape(-1).view(torch.uint8))
        if not same:
            report['unequal']+=1
            if a.is_floating_point():
                aa=a.double();bb=b.double();d=(aa-bb)
                e=d.square().sum().item();v=aa.square().sum().item()
                report['error_sq']+=e;report['reference_sq']+=v
                report['max_abs']=max(report['max_abs'],d.abs().max().item() if d.numel() else 0.)
                report['examples'].append((path,math.sqrt(e/max(v,1e-300))))
            else:
                report['examples'].append((path,None))
        elif a.is_floating_point():
            report['reference_sq']+=a.double().square().sum().item()
    elif isinstance(a,np.ndarray):
        if a.dtype!=b.dtype or a.shape!=b.shape or a.tobytes()!=b.tobytes():
            report['structural'].append(path+': array mismatch')
    elif isinstance(a,dict):
        if a.keys()!=b.keys():
            report['structural'].append(path+': key mismatch')
        for k in a.keys() & b.keys():compare(a[k],b[k],f'{path}.{k}',report)
    elif isinstance(a,(list,tuple)):
        if len(a)!=len(b):report['structural'].append(path+': length mismatch')
        for i,(x,y) in enumerate(zip(a,b)):compare(x,y,f'{path}[{i}]',report)
    elif a!=b:report['structural'].append(path+': value mismatch')

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=Path('runs/diagnostic_a6_island_v1'))
    args=parser.parse_args()
    # Only load locally generated trusted checkpoints (pickle).
    paths=[args.run/n/'final_l3_mix.pt' for n in ('soft_mixed_fp32_island_v1','soft_resumed')]
    for p in paths:
        if not p.is_file():raise SystemExit(f'Missing {p}')
        print(p,flush=True)
    a,b=[torch.load(p,map_location='cpu',weights_only=False) for p in paths]
    required={'model','optimizer','step','loader_states','args','schedule','model_config','scaler','torch_rng','numpy_rng','python_rng','cuda_rng'}
    if not required<=a.keys() or not required<=b.keys():raise SystemExit('Missing required checkpoint fields')
    if a.keys()!=b.keys():raise SystemExit('Top-level checkpoint keys differ')
    for c in (a,b):
        print(f"saved zero-based step={c['step']}; completed updates={int(c['step'])+1}; scheduled={c['schedule'].get('total_steps')}",flush=True)
        if c['schedule'].get('total_steps')!=6 or c['step']!=5:
            raise SystemExit('Expected final zero-based step 5 and total_steps=6')

    if a['args']['resume'] is not None or not str(b['args']['resume']).endswith('soft_mixed_fp32_island_v1/mix_start.pt'):
        raise SystemExit('Unexpected resume provenance')
    if any(c['schedule']['mtp_objective']!='soft_mixed_fp32_island_v1' or c['schedule']['head_precision_policy']!='fp32_head_ce_no_tf32_v1' for c in (a,b)):
        raise SystemExit('Unexpected objective/precision')
    fail=False
    for k in sorted(a):
        aa,bb=a[k],b[k]
        if k=='args':
            aa={i:j for i,j in aa.items() if i not in ('out_dir','resume')}
            bb={i:j for i,j in bb.items() if i not in ('out_dir','resume')}
        report=dict(tensors=0,unequal=0,error_sq=0.,reference_sq=0.,max_abs=0.,structural=[],nonfinite=[],examples=[])
        compare(aa,bb,k,report)
        ok=not (report['unequal'] or report['structural'] or report['nonfinite'])
        fail|=not ok
        print(f'{k}: {"EXACT" if ok else "DIFFERENT"} tensors={report["tensors"]} unequal={report["unequal"]} relative_L2={math.sqrt(report["error_sq"]/max(report["reference_sq"],1e-300)):.9g} max_abs={report["max_abs"]:.9g}',flush=True)
        for group in ('structural','nonfinite','examples'):
            if report[group]:print(group,report[group][:12],flush=True)
    print('A6 CHECKPOINT BITWISE AUDIT: '+('FAIL (review differences)' if fail else 'PASS'),flush=True)
    raise SystemExit(int(fail))

if __name__=='__main__':main()
