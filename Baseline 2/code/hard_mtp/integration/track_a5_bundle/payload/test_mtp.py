"""A5 regression tests. CPU-only; CUDA validation is performed by run_a5.sh."""
from dataclasses import asdict
import importlib.util
import math
from pathlib import Path
import sys
import unittest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from model import MiniPLE, MiniPLEConfig
from muon import MuonAdamW


def config(weight=0.0):
    return MiniPLEConfig(vocab_size=32, max_seq_len=8, n_layers=2,
        d_model=16, d_ff=32, n_heads=2, n_kv_heads=1, head_dim=8,
        local_window=4, attention_pattern='GL', ple_dim=4,
        attn_backend='sdpa', loss_backend='chunked', ce_chunk_size=3,
        mtp_weight=weight)


def model(weight):
    torch.manual_seed(1337)
    return MiniPLE(config(weight))


def batch():
    tokens = (torch.arange(18).reshape(2, 9) * 7 + 3) % 32
    return tokens[:, :-1], tokens[:, 1:]


def original_model():
    path = ROOT / 'track_a_tools/a5_backup/model.py'
    spec = importlib.util.spec_from_file_location('a5_original_model', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    values = asdict(config())
    values.pop('mtp_weight')
    torch.manual_seed(1337)
    return module.MiniPLE(module.MiniPLEConfig(**values))


class MTPTests(unittest.TestCase):
    def test_baseline_exact(self):
        old = original_model()
        rng = torch.get_rng_state().clone()
        new = model(0)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertIsNone(new.mtp_proj)
        self.assertEqual(list(old.state_dict()), list(new.state_dict()))
        for key, value in old.state_dict().items():
            torch.testing.assert_close(value, new.state_dict()[key], rtol=0, atol=0)
        x,y = batch()
        for candidates in (None, torch.unique(torch.cat((y.flatten(),torch.tensor([0,31]))))):
            old.zero_grad(); new.zero_grad()
            kwargs = {} if candidates is None else dict(sampled_candidates=candidates,sampled_targets=torch.searchsorted(candidates,y.contiguous()))
            a = old(x,y,**kwargs); b = new(x,y,**kwargs)
            torch.testing.assert_close(a,b,rtol=0,atol=0)
            a.backward(); b.backward()
            for (name,p),(name2,q) in zip(old.named_parameters(),new.named_parameters()):
                self.assertEqual(name,name2)
                if p.grad is None:
                    self.assertIsNone(q.grad)
                else:
                    torch.testing.assert_close(p.grad,q.grad,rtol=0,atol=0)
        old_cfg = asdict(old.cfg)
        restored = MiniPLE(MiniPLEConfig.from_checkpoint(old_cfg))
        restored.load_state_dict(old.state_dict(), strict=True)
        self.assertEqual(restored.cfg.mtp_weight,0)

    def test_parameter_count_and_rng(self):
        a = model(0); rng = torch.get_rng_state().clone(); b = model(.1)
        self.assertTrue(torch.equal(rng,torch.get_rng_state()))
        self.assertEqual(b.num_parameters()-a.num_parameters(),config().d_model**2)
        for key, value in a.state_dict().items():
            torch.testing.assert_close(value,b.state_dict()[key],rtol=0,atol=0)
        self.assertEqual(set(b.state_dict())-set(a.state_dict()),{'mtp_proj.weight'})

    def test_dense_and_sampled_objective_and_gradients(self):
        x,y = batch()
        for sampled in (False,True):
            m = model(.1)
            h = m._decoder(x)
            w = m.token_embedding.weight
            candidates = torch.unique(torch.cat((y.flatten(),torch.tensor([0,31]))))
            remapped = torch.searchsorted(candidates,y.contiguous())
            self.assertFalse(torch.equal(remapped,y))
            ntp = F.cross_entropy(F.linear(h, w[candidates] if sampled else w).flatten(0,1),(remapped if sampled else y).flatten())
            aux = F.cross_entropy(F.linear(m.mtp_proj(h[:,:-1]),w).flatten(0,1),y[:,1:].reshape(-1))
            reference = ntp+.1*aux
            kwargs = dict(sampled_candidates=candidates,sampled_targets=torch.searchsorted(candidates,y.contiguous())) if sampled else {}
            total,logged_ntp,logged_aux = m(x,y,return_loss_components=True,**kwargs)
            torch.testing.assert_close(total,reference,rtol=1e-6,atol=1e-6)
            torch.testing.assert_close(logged_ntp,ntp.detach(),rtol=1e-6,atol=1e-6)
            torch.testing.assert_close(logged_aux,aux.detach(),rtol=1e-6,atol=1e-6)
            self.assertFalse(logged_ntp.requires_grad); self.assertFalse(logged_aux.requires_grad)
            params=tuple(m.parameters())
            actual=torch.autograd.grad(total,params,allow_unused=True)
            expected=torch.autograd.grad(reference,params,allow_unused=True)
            for a,b in zip(actual,expected):
                if b is None: self.assertIsNone(a)
                else: torch.testing.assert_close(a,b,rtol=2e-5,atol=2e-6)
            self.assertGreater(actual[-1].abs().sum().item(),0)

    def test_eval_is_pure_next_token(self):
        a,b = model(0).eval(),model(.1).eval()
        x,y=batch()
        with torch.no_grad():
            torch.testing.assert_close(a(x,y),b(x,y),rtol=0,atol=0)
            total,ntp,aux=b(x,y,return_loss_components=True)
            self.assertIsNone(aux)
            torch.testing.assert_close(total,ntp,rtol=0,atol=0)
            torch.testing.assert_close(a(x,return_logits=True)['logits'],b(x,return_logits=True)['logits'],rtol=0,atol=0)

    def test_causality(self):
        m=model(.1).eval()
        # Nonzero attention output projections: do not rely on residual-zero initialization.
        with torch.no_grad():
            for name,p in m.named_parameters():
                if name.endswith('attn.out_proj.weight'): p.normal_(std=.02)
            x,_=batch(); changed=x.clone(); changed[:,4:]=(changed[:,4:]+1)%32
            h1,h2=m._decoder(x),m._decoder(changed)
            torch.testing.assert_close(h1[:,:4],h2[:,:4],rtol=0,atol=1e-6)
            torch.testing.assert_close(m.mtp_proj(h1[:,:4]),m.mtp_proj(h2[:,:4]),rtol=0,atol=1e-6)

    def test_optimizer_and_checkpoint_roundtrip(self):
        m=model(.1); x,y=batch()
        def optimizer(m):
            return MuonAdamW(m,lr=6e-4,muon_lr=8e-4,weight_decay=.1,betas=(.9,.95),compile_ns=False)
        opt=optimizer(m)
        self.assertIn('mtp_proj.weight',opt.param_groups[0]['param_names'])
        before=m.mtp_proj.weight.detach().clone()
        m(x,y).backward(); self.assertTrue(torch.isfinite(m.mtp_proj.weight.grad).all())
        opt.step(); self.assertFalse(torch.equal(before,m.mtp_proj.weight))
        r=MiniPLE(MiniPLEConfig.from_checkpoint(asdict(m.cfg)))
        r.load_state_dict(m.state_dict()); optimizer(r).load_state_dict(opt.state_dict())
        torch.testing.assert_close(m(x,y),r(x,y),rtol=0,atol=0)

    def test_invalid_config(self):
        for weight in (-.1,float('inf'),float('nan')):
            with self.assertRaises(ValueError): config(weight).validate()
        c=config(.1); c.max_seq_len=1
        with self.assertRaises(ValueError): c.validate()
        x,y=batch()
        with self.assertRaises(ValueError): model(.1)(x[:,:1],y[:,:1])

if __name__ == '__main__': unittest.main()
