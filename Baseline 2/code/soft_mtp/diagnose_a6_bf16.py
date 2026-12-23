"""A6 Phase 2 precision diagnostic, no production source changes or training.
Tiny models only: dense logits are intentionally allowed here, not in 3B training.
Compare same-support CE routing vs explicit KL in several precision/backend paths.
"""
import argparse
import importlib.metadata
import math
import torch
import torch.nn.functional as F
from model import MiniPLE, MiniPLEConfig
from model_soft_mixed import MixedSoftMiniPLE
from soft_mtp import route_full
from test_mixed_model import explicit

LIMIT = .05


def dense(h,w,y):
    return F.cross_entropy(F.linear(h,w).float().reshape(-1,w.shape[0]),y.reshape(-1))


def routed(ce,h,a,w,y,c,lam):
    if c is None:
        ntp = ce(route_full(h,a,lam),w,y)
        aux = ce(a,w,y[:,1:])
        return ntp + lam*aux
    sw = w.index_select(0,c)
    if h.dtype in (torch.float16,torch.bfloat16):
        sw = sw.to(h.dtype)
    ntp = ce(h,sw,torch.searchsorted(c,y.contiguous()))
    aux = ce(a,w,y[:,1:])
    t = h[:,1:].detach() + (a.detach()-a).to(h.dtype)
    correction = ce(t,w.detach(),y[:,1:])
    return ntp + lam*(aux+(correction-correction.detach()))


def rel(g,r):
    if g is None or r is None:
        if g is r: return 0.
        return math.inf
    return ((g.float()-r.float()).norm()/r.float().norm().clamp_min(1e-30)).item()


def report(label, actual, ref, names, focus):
    loss,g = actual; target,r = ref
    ds,base=0.,0.
    errs=[]
    for name,x,z in zip(names,g,r):
        if x is None or z is None:
            if x is not z: raise RuntimeError(f'Gradient presence differs: {name}')
            continue
        if not (torch.isfinite(x).all() and torch.isfinite(z).all()):
            raise RuntimeError(f'Nonfinite gradient: {name}')
        ds += (x.float()-z.float()).square().sum().item()
        base += z.float().square().sum().item()
        errs.append((rel(x,z),name,z.float().norm().item()))
    glob=math.sqrt(ds/max(base,1e-30))
    foc=rel(g[focus],r[focus])
    status='PASS' if glob<LIMIT and foc<LIMIT else 'FAIL'
    print(f'{label}: global_rel={glob:.8g} focus_rel={foc:.8g} loss_value_delta={abs(loss-target):.8g} {status}',flush=True)
    if len(names)==3:
        print('  per-leaf relative errors:', {n:rel(x,z) for n,x,z in zip(names,g,r)},flush=True)
    # The explicit KL and routed hard CE differ in forward by design.
    if glob>=LIMIT or foc>=LIMIT:
        print('  worst relative errors (name, relative error, ref norm):',[(n,round(e,7),round(b,9)) for e,n,b in sorted(errs,reverse=True)[:4]],flush=True)
    return status=='PASS'


def run(device,attn,gc):
    torch.manual_seed(1337)
    cfg=MiniPLEConfig(vocab_size=128,max_seq_len=8,n_layers=2,d_model=64,d_ff=128,n_heads=4,n_kv_heads=2,head_dim=16,local_window=4,attention_pattern='GL',ple_dim=8,attn_backend=attn,loss_backend='liger' if device=='cuda' else 'chunked',ce_chunk_size=8,mtp_weight=.4,gradient_checkpointing=gc)
    hard=MiniPLE(cfg).to(device).train()
    model=MixedSoftMiniPLE(cfg).to(device).train()
    model.load_state_dict(hard.state_dict())
    x=torch.randint(0,64,(2,6),device=device);y=torch.randint(0,64,(2,6),device=device)
    c=torch.cat((torch.arange(64,device=device),torch.arange(96,112,device=device)))
    names,params=zip(*model.named_parameters())
    focus=names.index('mtp_proj.weight')
    def fused(h,w,y):
        return model._linear_ce(h.reshape(-1,h.shape[-1]),y.reshape(-1),weight=w)
    with torch.no_grad(),torch.autocast(device,dtype=torch.bfloat16):
        h0=model._decoder(x);a0=model.mtp_proj(h0[:,:-1])
    w0=model.token_embedding.weight.detach()
    print(f'\n=== {device} {attn} gc={gc} hidden={h0.dtype} student={a0.dtype} W={w0.dtype} ===',flush=True)
    all_island=True
    backend_name='Liger' if device=='cuda' else 'chunked'
    for cand in (None,c):
        for lam in (.4,.1):
            print(f'--- candidates={128 if cand is None else cand.numel()} lambda={lam} ---',flush=True)
            # Fixed leaf activations isolate output/routing math from the decoder.
            def head(kind,fp32):
                h=h0.detach().to(torch.float32 if fp32 else h0.dtype).clone().requires_grad_()
                a=a0.detach().to(torch.float32 if fp32 else a0.dtype).clone().requires_grad_()
                w=w0.clone().requires_grad_()
                with torch.autocast(device,dtype=torch.bfloat16,enabled=not fp32):
                    if kind=='explicit': loss=explicit(h,a,w,y,cand,lam)
                    else: loss=routed(fused if kind=='fused' else dense,h,a,w,y,cand,lam)
                gs=torch.autograd.grad(loss,(h,a,w))
                return loss.item(),gs
            ref_bf=head('explicit',False)
            dense_bf=head('dense',False)
            fused_bf=head('fused',False)
            ref_fp=head('explicit',True)
            report('HEAD dense BF16 routing vs dense BF16 KL',dense_bf,ref_bf,('teacher_h','student_a','output_w'),1)
            report(f'HEAD {backend_name} BF16 routing vs dense BF16 routing',fused_bf,dense_bf,('teacher_h','student_a','output_w'),1)
            report(f'HEAD {backend_name} BF16 routing vs dense BF16 KL',fused_bf,ref_bf,('teacher_h','student_a','output_w'),1)
            report('HEAD dense BF16 KL vs FP32 KL on same rounded activations',ref_bf,ref_fp,('teacher_h','student_a','output_w'),1)
            ok=report(f'HEAD FP32 {backend_name} routing vs FP32 KL',head('fused',True),ref_fp,('teacher_h','student_a','output_w'),1)
            all_island &= ok
            kw={} if cand is None else {'sampled_candidates':cand,'sampled_targets':torch.searchsorted(cand,y.contiguous())}
            # Independent forward per path; don't reuse Liger saved gradients.
            def whole(kind):
                with torch.autocast(device,dtype=torch.bfloat16):
                    if kind=='original':
                        loss=model(x,y,mtp_weight_override=lam,**kw)
                    else:
                        h=model._decoder(x)
                        if kind=='bf_reference':
                            a=model.mtp_proj(h[:,:-1]);loss=explicit(h,a,model.token_embedding.weight,y,cand,lam)
                        else:
                            # Candidate precision island: decoder stays BF16;
                            # projection, CE, routing and W use FP32.
                            with torch.autocast(device,enabled=False):
                                h=h.float();a=model.mtp_proj(h[:,:-1]);w=model.token_embedding.weight.float()
                                if kind=='fp_reference':loss=explicit(h,a,w,y,cand,lam)
                                elif kind=='fp_dense':loss=routed(dense,h,a,w,y,cand,lam)
                                elif kind=='fp_hard':
                                    sw=w if cand is None else w.index_select(0,cand)
                                    sy=y if cand is None else torch.searchsorted(cand,y.contiguous())
                                    loss=fused(h,sw,sy)+lam*fused(a,w,y[:,1:])
                                else:loss=routed(fused,h,a,w,y,cand,lam)
                gs=torch.autograd.grad(loss,params,allow_unused=True)
                return loss.item(),gs
            report('MODEL original BF16 vs BF16 KL',whole('original'),whole('bf_reference'),names,focus)
            ref=whole('fp_reference')
            ok1=report('MODEL FP32 island dense routing vs matched KL',whole('fp_dense'),ref,names,focus)
            fp_fused=whole('fp_fused')
            ok2=report(f'MODEL FP32 island {backend_name} routing vs matched KL',fp_fused,ref,names,focus)
            hard_loss,_=whole('fp_hard')
            same=math.isclose(fp_fused[0],hard_loss,rel_tol=1e-6,abs_tol=1e-6)
            print('FP32 island hard/soft forward delta:',abs(fp_fused[0]-hard_loss),'PASS' if same else 'FAIL')
            all_island &= ok1 and ok2 and same
    return all_island


def main():
    p=argparse.ArgumentParser();p.add_argument('--device',choices=['cpu','cuda'],default='cuda');args=p.parse_args()
    if args.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA required')
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    print('PyTorch:',torch.__version__,'device:',args.device)
    if args.device=='cuda':
        print('GPU:',torch.cuda.get_device_name(0),'Liger:',importlib.metadata.version('liger-kernel'),'Flash:',importlib.metadata.version('flash-attn'))
    results=[]
    for attn,gc in [('sdpa',False),('sdpa',True)]+([('flash',True)] if args.device=='cuda' else []):
        try: results.append(run(args.device,attn,gc))
        except Exception as exc:
            import traceback
            traceback.print_exc();print('CONFIG ERROR:',attn,gc,repr(exc),flush=True);results.append(False)
    print('FP32 ISLAND SCREENING:', 'PASS' if all(results) else 'FAIL')
    print('DIAGNOSTIC COMPLETE — original BF16 audit remains failed; no training authorization')
    return 0 if all(results) else 1

if __name__=='__main__':raise SystemExit(main())
