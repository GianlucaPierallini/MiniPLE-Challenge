import os
import unittest
import torch
import torch.nn.functional as F
from model import MiniPLE, MiniPLEConfig
from model_soft_mixed import MixedSoftMiniPLE

CUDA = os.environ.get('A6_CUDA_TEST') == '1'

def dense_ce(h, w, y):
    return F.cross_entropy(F.linear(h, w).float().reshape(-1,w.shape[0]), y.reshape(-1))

def explicit(h,a,w,y,c,lam):
    sw = w if c is None else w.index_select(0,c)
    if c is not None and h.dtype in {torch.float16,torch.bfloat16}:
        sw = sw.to(h.dtype)
    sy = y if c is None else torch.searchsorted(c,y.contiguous())
    ntp = dense_ce(h,sw,sy)
    hard_out = dense_ce(a.detach(),w,y[:,1:])
    q = F.linear(h[:,1:].detach(),w.detach()).float().softmax(-1)
    logp = F.linear(a,w.detach()).float().log_softmax(-1)
    kl = (q * (q.clamp_min(1e-30).log()-logp)).sum(-1).mean()
    return ntp + lam*(hard_out + kl)

class MixedModelTests(unittest.TestCase):
    def check_model(self, device, backend, dtype, gc, attn='sdpa'):
        torch.manual_seed(1337)
        cfg=MiniPLEConfig(vocab_size=128,max_seq_len=8,n_layers=2,d_model=64,d_ff=128,n_heads=4,n_kv_heads=2,head_dim=16,local_window=4,attention_pattern='GL',ple_dim=8,attn_backend=attn,loss_backend=backend,ce_chunk_size=8,mtp_weight=.4,gradient_checkpointing=gc)
        hard=MiniPLE(cfg).to(device); soft=MixedSoftMiniPLE(cfg).to(device)
        soft.load_state_dict(hard.state_dict())
        self.assertEqual(hard.num_parameters(),soft.num_parameters())
        x=torch.randint(0,64,(2,6),device=device);y=torch.randint(0,64,(2,6),device=device)
        c=torch.cat((torch.arange(64,device=device),torch.arange(96,112,device=device)))
        for candidates in (None,c):
            for lam in (.4,.1):
                kw={} if candidates is None else {'sampled_candidates':candidates,'sampled_targets':torch.searchsorted(candidates,y.contiguous())}
                with torch.autocast(device,dtype=dtype,enabled=dtype!=torch.float32):
                    hf=hard(x,y,return_loss_components=True,mtp_weight_override=lam,**kw)
                    sf=soft(x,y,return_loss_components=True,mtp_weight_override=lam,**kw)
                    h=soft._decoder(x);a=soft.mtp_proj(h[:,:-1]);w=soft.token_embedding.weight
                    ref=explicit(h,a,w,y,candidates,lam)
                tol=2e-3 if dtype==torch.bfloat16 else 1e-6
                for v,r in zip(sf,hf):torch.testing.assert_close(v,r,rtol=tol,atol=tol)
                params=tuple(soft.parameters())
                gs=torch.autograd.grad(sf[0],params,allow_unused=True)
                rs=torch.autograd.grad(ref,params,allow_unused=True)
                ds=0.; base=0.
                for g,r in zip(gs,rs):
                    if r is None:self.assertIsNone(g);continue
                    self.assertIsNotNone(g);self.assertTrue(torch.isfinite(g).all().item())
                    ds+=(g.float()-r.float()).square().sum().item();base+=r.float().square().sum().item()
                rel=(ds/max(base,1e-30))**.5
                proj_idx=next(i for i,p in enumerate(params) if p is soft.mtp_proj.weight)
                p,r=gs[proj_idx],rs[proj_idx]
                self.assertGreater(r.norm().item(),0.)
                proj_rel=((p.float()-r.float()).norm()/r.float().norm()).item()
                print(f'{device}/{backend}/{dtype}/{attn} gc={gc} candidates={128 if candidates is None else len(candidates)} lambda={lam} relative_L2={rel:.7g} projection_relative_L2={proj_rel:.7g}',flush=True)
                limit=.05 if dtype==torch.bfloat16 else .001 if device=='cuda' else 3e-5
                self.assertLess(rel,limit);self.assertLess(proj_rel,limit)
        soft.eval();hard.eval()
        with torch.no_grad():torch.testing.assert_close(soft(x,y),hard(x,y),rtol=0,atol=0)
        soft.train();soft.zero_grad(set_to_none=True)
        soft(x,y,mtp_weight_override=0).backward();self.assertIsNone(soft.mtp_proj.weight.grad)
        with self.assertRaises(ValueError):soft(x,y,sampled_candidates=c)
        bad=y.clone();bad[0,0]=-100
        with self.assertRaises(ValueError):soft(x,bad)
    def test_cpu_chunked(self):
        for gc in (False,True):self.check_model('cpu','chunked',torch.float32,gc)
    @unittest.skipUnless(CUDA,'Run with A6_CUDA_TEST=1 for GPU tests')
    def test_cuda_liger(self):
        self.assertTrue(torch.cuda.is_available())
        torch.backends.cuda.matmul.allow_tf32=False
        for dtype in (torch.float32,torch.bfloat16):
            self.check_model('cuda','liger',dtype,True)
        self.check_model('cuda','liger',torch.bfloat16,True,'flash')

if __name__=='__main__':unittest.main(verbosity=2)
