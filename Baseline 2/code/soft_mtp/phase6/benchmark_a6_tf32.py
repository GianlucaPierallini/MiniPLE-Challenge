"""Matched local benchmark: strict FP32 vs TF32-permitted islands. No checkpoint writes."""
import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys
import time
from types import SimpleNamespace
import numpy as np
import torch

LAB=Path(__file__).resolve().parents[1]
REPO=Path(os.environ.get('REPO',str(Path.home()/'Projects/miniple-track-a'))).resolve()
sys.path[:0]=[str(LAB/'phase5'),str(LAB/'phase3'),str(REPO)]
from model import MiniPLE,MiniPLEConfig
from model_a6_island import HardIslandMiniPLE,SoftIslandMiniPLE
from model_tf32_diagnostic import HardIslandMiniPLE as HardTF, SoftIslandMiniPLE as SoftTF
from train import make_optimizer,MemmapTokenLoader,DecayMixtureLoader
from sampled_softmax import CandidateBuilder
from mtp_schedule import build_weights

ARMS={'a5':MiniPLE,'hard':HardIslandMiniPLE,'soft':SoftIslandMiniPLE,'hard_tf32':HardTF,'soft_tf32':SoftTF}
WEIGHTS={'sampled_10240':.57,'sampled_14336':.13,'full':.30}

def worker(arm,batch):
    assert torch.cuda.device_count()==1 and torch.cuda.is_bf16_supported()
    dev=torch.device('cuda')
    props=torch.cuda.get_device_properties(0)
    print('GPU:',props.name,'total GiB:',props.total_memory/2**30,'free GiB:',torch.cuda.mem_get_info()[0]/2**30)
    print('PyTorch:',torch.__version__,'CUDA:',torch.version.cuda,'arm:',arm)
    random.seed(1337);np.random.seed(1337);torch.manual_seed(1337);torch.cuda.manual_seed_all(1337)
    tf32=arm in ('a5','hard_tf32','soft_tf32')
    torch.set_float32_matmul_precision('high' if tf32 else 'highest')
    torch.backends.cuda.matmul.allow_tf32=tf32
    torch.backends.cudnn.allow_tf32=(arm=='a5')
    print("Precision flags: matmul_tf32=",torch.backends.cuda.matmul.allow_tf32,"cudnn_tf32=",torch.backends.cudnn.allow_tf32,"matmul_precision=",torch.get_float32_matmul_precision(),flush=True)
    seq,accum=2048,4
    cfg=MiniPLEConfig(max_seq_len=seq,local_window=256,mtp_weight=.4,attn_backend='flash',loss_backend='liger',gradient_checkpointing=True)
    model=ARMS[arm](cfg).to(dev).train()
    assert model.num_parameters()==146905616
    args=SimpleNamespace(lr=6e-4,muon_lr=8e-4,weight_decay=.1,beta1=.9,beta2=.95,muon_momentum=.95,muon_ns_steps=5,compile=False)
    optim=make_optimizer(model,args,dev);optim.record_diagnostics=True
    builder=CandidateBuilder(cfg.vocab_size)
    data=REPO/'data/track_a_50m'
    def loader(name,offset):return MemmapTokenLoader(data/name,batch,seq,dev,1337+offset)
    pure=loader('stage1_l2.bin',10)
    mix=DecayMixtureLoader(loader('decay_l2.bin',20),loader('decay_l3_qa.bin',30),loader('decay_l3_style.bin',40))
    weights,_=build_weights(.4,.1,.3,.7,18310)
    modes=[('sampled_10240',0,10240,pure),('sampled_14336',math.ceil(.57*18310),14336,mix),('full',12817,0,mix)]
    counts=dict(ordinary=0,auxiliary=0,extra_teacher_ce=0,updates=0)
    results={}
    try:
        for mode,step,requested,source in modes:
            if mode=='full':mix.set_pattern(mix.cooldown_pattern)
            times=[];alloc=reserved=0.;actuals=[];weight=weights[step]
            for rep in range(3):
                optim.zero_grad(set_to_none=True);torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
                start=time.perf_counter();losses=[]
                for _ in range(accum):
                    x,y,cpu_y=source.next_batch(return_cpu_targets=True)
                    kwargs={};actual=cfg.vocab_size
                    if requested:
                        candidates,positions,actual=builder.build(requested,cpu_y)
                        if candidates is not None:
                            kwargs=dict(sampled_candidates=torch.from_numpy(candidates).pin_memory().to(dev,non_blocking=True),
                                        sampled_targets=torch.from_numpy(positions).pin_memory().to(dev,non_blocking=True))
                    with torch.autocast('cuda',dtype=torch.bfloat16):
                        loss,ntp,mtp=model(x,y,return_loss_components=True,mtp_weight_override=weight,**kwargs)
                    assert mtp is not None and all(torch.isfinite(q).item() for q in (loss,ntp,mtp))
                    (loss/accum).backward()
                    counts['ordinary']+=batch*seq;counts['auxiliary']+=batch*(seq-1)
                    if arm in ('soft','soft_tf32') and kwargs:counts['extra_teacher_ce']+=batch*(seq-1)
                    actuals.append(actual);losses.append(loss.item())
                    del x,y,cpu_y,kwargs,loss,ntp,mtp
                norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,foreach=True,error_if_nonfinite=True)
                optim.step();optim.zero_grad(set_to_none=True);torch.cuda.synchronize()
                elapsed=time.perf_counter()-start;counts['updates']+=1
                ap=torch.cuda.max_memory_allocated()/2**30;rp=torch.cuda.max_memory_reserved()/2**30
                alloc=max(alloc,ap);reserved=max(reserved,rp)
                if rep:times.append(elapsed)
                print(f'{mode} rep={rep+1} warmup={rep==0} sec={elapsed:.4f} tok/s={batch*seq*accum/elapsed:.1f} alloc={ap:.3f} reserved={rp:.3f} loss={statistics.mean(losses):.7f} grad={norm.item():.7f}',flush=True)
            results[mode]=dict(seconds=times,tokens_per_second=batch*seq*accum/statistics.mean(times),peak_allocated_GiB=alloc,peak_reserved_GiB=reserved,actual_candidates=sorted(set(actuals)))
        print('RESULT_JSON',json.dumps(dict(status='PASS',arm=arm,batch=batch,modes=results,**counts)),flush=True)
    except torch.cuda.OutOfMemoryError as e:
        print('OOM:',e,flush=True)
        print('RESULT_JSON',json.dumps(dict(status='OOM',arm=arm,batch=batch,modes=results,**counts,note='Failed microbatch may add uncounted partial compute')),flush=True)
        raise SystemExit(42)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--batch',type=int,choices=(1,2),default=2)
    p.add_argument('--worker',choices=ARMS)
    p.add_argument('--rounds',type=int,choices=(1,2),default=2)
    a=p.parse_args()
    if a.worker:worker(a.worker,a.batch);return
    (LAB/'runs').mkdir(exist_ok=True)
    with (LAB/'runs/.a6_gpu.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise SystemExit('Another A6 local experiment is active')
        for cwd,manifest in ((REPO,LAB/'phase3/source_expected.sha256'),(LAB/'phase3',LAB/'phase3/payload.sha256'),(LAB/'phase5',LAB/'phase5/payload.sha256'),(LAB/'phase6',LAB/'phase6/payload.sha256'),(REPO/'data/track_a_50m',Path('data.sha256'))):
            subprocess.run(['sha256sum','-c',str(manifest)],cwd=cwd,check=True)
        subprocess.run(['nvidia-smi'],check=True)
        records=[]
        for rnd in range(a.rounds):
            order=list(ARMS)
            if rnd%2:order.reverse()
            for arm in order:
                print(f'\\n=== Round {rnd+1}/{a.rounds}, independent configuration: {arm} ===',flush=True)
                cmd=[sys.executable,'-u',str(Path(__file__).resolve()),'--worker',arm,'--batch',str(a.batch)]
                child=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,env=dict(os.environ,OMP_NUM_THREADS='2',MKL_NUM_THREADS='2'))
                result=None
                for line in child.stdout:
                    print(line,end='',flush=True)
                    if line.startswith('RESULT_JSON '):result=json.loads(line.split(' ',1)[1])
                status=child.wait()
                if status not in (0,42) or result is None:raise SystemExit(f'Unexpected failure: {arm} exit={status}; prior RESULT_JSON records remain in log')
                if (status==0)!=(result['status']=='PASS'):raise SystemExit('Worker status mismatch')
                result['round']=rnd+1
                records.append(result)
        print('\\n=== SUMMARY ===',flush=True)
        for r in records:print(json.dumps(r),flush=True)
        for k in ('ordinary','auxiliary','extra_teacher_ce','updates'):
            print('Diagnostic completed',k,sum(r[k] for r in records),flush=True)
        if any(r['status']!='PASS' for r in records):
            raise SystemExit('BENCHMARK INCOMPLETE (OOM): no matched decision; repeat all arms with --batch 1')
        expected=a.batch*2048*4
        stats={}
        for arm in ARMS:
            rr=[r for r in records if r['arm']==arm]
            assert len(rr)==a.rounds
            for r in rr:
                assert r['updates']==9 and r['ordinary']==9*expected
                assert r['auxiliary']==9*a.batch*2047*4
                assert r['extra_teacher_ce']==(6*a.batch*2047*4 if arm in ('soft','soft_tf32') else 0)
                for mode,k in [('sampled_10240',10240),('sampled_14336',14336),('full',32768)]:
                    assert r['modes'][mode]['actual_candidates']==[k],(arm,mode)
            modes={}
            for mode in WEIGHTS:
                times=[t for r in rr for t in r['modes'][mode]['seconds']]
                assert len(times)==2*a.rounds and all(math.isfinite(t) and t>0 for t in times)
                modes[mode]=dict(seconds=times,mean_seconds=statistics.mean(times),tokens_per_second=expected/statistics.mean(times),
                    peak_allocated_GiB=max(r['modes'][mode]['peak_allocated_GiB'] for r in rr),
                    peak_reserved_GiB=max(r['modes'][mode]['peak_reserved_GiB'] for r in rr))
            weighted=sum(WEIGHTS[m]*modes[m]['mean_seconds'] for m in WEIGHTS)
            stats[arm]=dict(modes=modes,weighted_seconds=weighted,weighted_tokens_per_second=expected/weighted)
            print('AGGREGATE_JSON',json.dumps(dict(arm=arm,**stats[arm])),flush=True)
        def reduction(base,trial):
            return 100*(1-stats[trial]['weighted_seconds']/stats[base]['weighted_seconds'])
        print('COMPARISON_JSON',json.dumps(dict(hard_tf32_time_reduction_pct=reduction('hard','hard_tf32'),
            soft_tf32_time_reduction_pct=reduction('soft','soft_tf32'),
            strict_soft_overhead_vs_a5_pct=100*(stats['soft']['weighted_seconds']/stats['a5']['weighted_seconds']-1),
            tf32_soft_overhead_vs_a5_pct=100*(stats['soft_tf32']['weighted_seconds']/stats['a5']['weighted_seconds']-1),
            schedule_weights=WEIGHTS)),flush=True)
        print('TF32 PERFORMANCE BENCHMARK COMPLETE — diagnostic only; actual kernels not profiled; no training authorization.',flush=True)

if __name__=='__main__':main()
