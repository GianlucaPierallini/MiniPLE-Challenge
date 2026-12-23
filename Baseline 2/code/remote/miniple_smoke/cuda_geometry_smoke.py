"""A5-D3 GPU diagnostics, not a scored experiment. No checkpoint writes."""
import math
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path('/workspace/miniple-track-a')
if Path.cwd() != ROOT:
    raise SystemExit(f'Run from {ROOT}')
sys.path.insert(0, str(ROOT))
from model import MiniPLE, MiniPLEConfig
from train import make_optimizer, MemmapTokenLoader, DecayMixtureLoader, evaluate
from sampled_softmax import CandidateBuilder, pr360_candidate_count
from mtp_schedule import build_weights


def main():
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    p = torch.cuda.get_device_properties(0)
    assert p.name.endswith('RTX 3090') and p.total_memory >= 22 * 2**30, p
    assert torch.cuda.is_bf16_supported()
    random.seed(1337)
    np.random.seed(1337)
    torch.manual_seed(1337)
    torch.cuda.manual_seed_all(1337)
    torch.set_float32_matmul_precision('high')
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device('cuda')
    batch, seq, accum = 20, 2048, 4
    dtype = torch.bfloat16
    print('GPU:', p.name, 'VRAM GiB:', p.total_memory / 2**30)
    print('CUDA:', torch.version.cuda, 'PyTorch:', torch.__version__)
    print('Free VRAM GiB at start:', torch.cuda.mem_get_info()[0] / 2**30)
    cfg = MiniPLEConfig(max_seq_len=seq, local_window=256, mtp_weight=0.4,
                        attn_backend='flash', loss_backend='liger',
                        gradient_checkpointing=False)
    model = MiniPLE(cfg).to(device).train()
    print('Parameters:', model.num_parameters())
    assert model.num_parameters() == 146905616
    args = SimpleNamespace(lr=6e-4, muon_lr=8e-4, weight_decay=.1,
                           beta1=.9, beta2=.95, muon_momentum=.95,
                           muon_ns_steps=5, compile=False)
    optimizer = make_optimizer(model, args, device)
    optimizer.record_diagnostics = True
    builder = CandidateBuilder(cfg.vocab_size)
    data = ROOT / 'data/track_a_50m'
    def loader(name, offset):
        return MemmapTokenLoader(data / name, batch, seq, device, 1337 + offset)
    pure = loader('stage1_l2.bin', 10)
    mixture = DecayMixtureLoader(loader('decay_l2.bin', 20),
                                 loader('decay_l3_qa.bin', 30),
                                 loader('decay_l3_style.bin', 40))
    val = loader('val_l2.bin', 50)
    weights, _ = build_weights(.4, .1, .3, .7, 18310)
    # Diagnostic points representative of official schedule, not consecutive official updates.
    points = [('sampled_10240', 0, pure), ('sampled_14336', math.ceil(.57*18310), mixture),
              ('full', 12817, mixture)]
    ordinary = auxiliary = 0
    for mode, step, source in points:
        if mode == 'full':
            mixture.set_pattern(mixture.cooldown_pattern)
        requested = pr360_candidate_count(step, 18310, cfg.vocab_size, full_start_step=12817)
        assert requested == {'sampled_10240':10240,'sampled_14336':14336,'full':0}[mode]
        weight = weights[step]
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        before = model.mtp_proj.weight.detach().clone()
        start = time.perf_counter()
        print(f'\n=== {mode} | requested={requested} | lambda={weight:.8f} ===')
        for i in range(accum):
            x, y, cpu_y = source.next_batch(return_cpu_targets=True)
            kwargs = {}
            actual = cfg.vocab_size
            if requested:
                ids, positions, actual = builder.build(requested, cpu_y)
                if ids is not None:
                    kwargs = {'sampled_candidates':torch.from_numpy(ids).pin_memory().to(device, non_blocking=True),
                              'sampled_targets':torch.from_numpy(positions).pin_memory().to(device, non_blocking=True)}
            with torch.autocast('cuda', dtype=dtype):
                loss, ntp, mtp = model(x, y, return_loss_components=True,
                                       mtp_weight_override=weight, **kwargs)
            assert mtp is not None
            assert all(torch.isfinite(z).item() for z in (loss, ntp, mtp))
            (loss / accum).backward()
            torch.cuda.synchronize()
            ordinary += batch * seq
            auxiliary += batch * (seq-1)
            print(f'Microbatch {i+1}/{accum} | candidates={actual} | loss={loss.item():.6f} | '
                  f'NTP={ntp.item():.6f} | MTP={mtp.item():.6f} | '
                  f'peak allocated={torch.cuda.max_memory_allocated()/2**30:.3f} GiB')
            del loss, ntp, mtp, x, y, cpu_y, kwargs
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, foreach=True, error_if_nonfinite=True)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        changed = not torch.equal(before, model.mtp_proj.weight.detach())
        assert changed and torch.isfinite(model.mtp_proj.weight).all().item()
        del before
        print('Gradient norm:', norm.item())
        print('MTP projection changed:', changed)
        print('Peak allocated GiB:', torch.cuda.max_memory_allocated()/2**30)
        print('Peak reserved GiB:', torch.cuda.max_memory_reserved()/2**30)
        print('Seconds:', elapsed, 'Tokens/s:', batch*seq*accum/elapsed)
        print('PASS:', mode)
    torch.cuda.reset_peak_memory_stats()
    print('\n=== FROZEN VALIDATION (128 sequences, full vocabulary) ===')
    ce = evaluate(model, val, 128, device, dtype)
    torch.cuda.synchronize()
    assert math.isfinite(ce)
    print('Validation CE:', ce, 'PPL:', math.exp(ce))
    print('Validation peak allocated GiB:', torch.cuda.max_memory_allocated()/2**30)
    print('Validation peak reserved GiB:', torch.cuda.max_memory_reserved()/2**30)
    assert ordinary == 491520 and auxiliary == 491280
    print('Diagnostic ordinary exposures:', ordinary, 'auxiliary targets:', auxiliary)
    print('Validation positions:', 128*seq)
    print('=== CUDA GEOMETRY SMOKE PASSED ===')

if __name__ == '__main__':
    main()
