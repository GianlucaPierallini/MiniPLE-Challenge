#!/usr/bin/env python3
"""GC-12 execution policy for the frozen MiniPLE trainer; no model source edits."""
from pathlib import Path
import sys
import hashlib
ROOT = Path(__file__).resolve().parents[1]
if Path.cwd().resolve() != ROOT:
    raise SystemExit(f'Run from {ROOT}')
sys.path.insert(0, str(ROOT))
for name, expected in {
    'model.py': '0b3798553dde69f4c01d96ce711e3bb6908445eeddde6c2ef0e3998d01f7771b',
    'train.py': 'd001e83a32feccacb410cdfde8641a770931b4f374345ab5bb86d80dc91bb5c3',
}.items():
    if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != expected:
        raise SystemExit(f'Unexpected source: {name}')
import torch
import model as model_module
import train
from weakref import WeakSet
BYPASS = (0, 3, 6, 9, 12, 15)
POLICY = 'gc12_bypass_0_3_6_9_12_15_v1'
bypass_blocks = WeakSet()
original_checkpoint = model_module.checkpoint
original_parse_args = train.parse_args
class SelectiveMiniPLE(model_module.MiniPLE):
    def __init__(self, cfg):
        super().__init__(cfg)
        assert cfg.gradient_checkpointing and len(self.blocks) == 18
        for i in BYPASS:
            bypass_blocks.add(self.blocks[i])
        assert len(bypass_blocks) == 6
        print('GC POLICY:', POLICY, 'bypass indices:', list(BYPASS), flush=True)
def selective_checkpoint(function, *args, **kwargs):
    if isinstance(function, torch.nn.Module) and function in bypass_blocks:
        assert kwargs == {'use_reentrant': False}, kwargs
        return function(*args)
    return original_checkpoint(function, *args, **kwargs)
def parse_args():
    args = original_parse_args()
    if not args.grad_checkpointing or args.compile:
        raise ValueError('GC-12 requires --grad-checkpointing and eager execution')
    args.gc_policy = POLICY
    args.gc_bypass_indices = list(BYPASS)
    if args.resume is not None:
        ckpt = torch.load(args.resume, map_location='cpu', weights_only=False)
        if ckpt.get('args', {}).get('gc_policy') != POLICY or ckpt['args'].get('gc_bypass_indices') != list(BYPASS):
            raise ValueError('Resume requires checkpoint created with the same GC-12 policy')
        del ckpt
    return args
if __name__ == '__main__':
    train.MiniPLE = SelectiveMiniPLE
    train.parse_args = parse_args
    model_module.checkpoint = selective_checkpoint
    train.main()
