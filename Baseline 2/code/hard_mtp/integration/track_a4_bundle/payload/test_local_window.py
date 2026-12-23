"""CPU tests of the existing local-window implementation, including Flash dispatch."""
from dataclasses import asdict
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from model import MiniPLE, MiniPLEConfig, GQAAttention


def cfg(window, mtp=0.):
    return MiniPLEConfig(vocab_size=32,max_seq_len=544,n_layers=2,d_model=16,d_ff=32,
        n_heads=2,n_kv_heads=1,head_dim=8,local_window=window,attention_pattern='GL',
        ple_dim=4,attn_backend='sdpa',loss_backend='chunked',ce_chunk_size=64,mtp_weight=mtp)


class LocalWindowTests(unittest.TestCase):
    def test_mask_exact_boundaries(self):
        i=torch.arange(544)[:,None];j=torch.arange(544)[None,:]
        for w in (256,384,512):
            m=MiniPLE(cfg(w))
            torch.testing.assert_close(m.local_mask,(j<=i)&(i-j<w))
            self.assertEqual(m.local_mask[520].sum().item(),w)
            self.assertTrue(m.local_mask[520,520-w+1])
            self.assertFalse(m.local_mask[520,520-w])
            self.assertFalse(m.local_mask[520,521])

    def test_initial_parameters_and_checkpoint_config(self):
        for mtp in (0.,.4):
            torch.manual_seed(1337);base=MiniPLE(cfg(256,mtp));rng=torch.get_rng_state()
            for w in (384,512):
                torch.manual_seed(1337);m=MiniPLE(cfg(w,mtp))
                self.assertTrue(torch.equal(rng,torch.get_rng_state()))
                self.assertEqual(m.num_parameters(),base.num_parameters())
                self.assertEqual(list(m.state_dict()),list(base.state_dict()))
                for name,p in base.state_dict().items():
                    torch.testing.assert_close(m.state_dict()[name],p,rtol=0,atol=0)
                self.assertEqual(MiniPLEConfig.from_checkpoint(asdict(m.cfg)).local_window,w)

    def test_local_attention_outside_inside_and_future(self):
        torch.manual_seed(7);x=torch.randn(1,544,16);q=520
        for w in (256,384,512):
            m=MiniPLE(cfg(w));a=GQAAttention(m.cfg,is_local=True).eval()
            y=a(x,m.local_mask)[0,q]
            for k,allowed in ((q-w,False),(q-w+1,True),(q+1,False)):
                z=x.clone();z[0,k]=torch.randn(16)*3
                new=a(z,m.local_mask)[0,q]
                if allowed:self.assertGreater((new-y).abs().max().item(),1e-6)
                else:torch.testing.assert_close(new,y,atol=1e-7,rtol=1e-6)

    def test_global_attention_unchanged(self):
        torch.manual_seed(9);x=torch.randn(1,544,16)
        a=GQAAttention(cfg(256),False).eval();ref=a(x,None)
        for w in (384,512):
            b=GQAAttention(cfg(w),False).eval();b.load_state_dict(a.state_dict())
            torch.testing.assert_close(b(x,None),ref,atol=0,rtol=0)

    def test_flash_and_cache_window_dispatch(self):
        # Mock only the GPU kernels: verify the actual forward supplies the correct argument.
        x=torch.randn(1,8,16)
        for w in (256,384,512):
            for local in (True,False):
                a=GQAAttention(cfg(w),local)
                expected=w-1 if local else -1
                with patch.object(a,'_use_flash',return_value=True), patch('model.flash_attention_with_sink',side_effect=lambda q,*args:q) as f:
                    a(x,None);self.assertEqual(f.call_args.args[-1],expected)
                with patch('model.cached_attention_with_sink',side_effect=lambda q,*args,**kw:q) as f:
                    a(x,None,kv_cache=(None,None),cache_lengths=None)
                    self.assertEqual(f.call_args.kwargs['window_left'],expected)

    def test_combined_mtp_backward_finite(self):
        torch.manual_seed(17)
        x=torch.randint(0,32,(1,544));y=torch.randint(0,32,(1,544))
        for w in (384,512):
            m=MiniPLE(cfg(w,.4))
            for weight in (.4,.1):
                m.zero_grad(set_to_none=True)
                loss,ntp,aux=m(x,y,return_loss_components=True,mtp_weight_override=weight)
                torch.testing.assert_close(loss,ntp+weight*aux,rtol=1e-6,atol=1e-6)
                loss.backward()
                self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters()))
                self.assertIsNotNone(m.mtp_proj.weight.grad)

if __name__=='__main__':unittest.main()
