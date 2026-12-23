"""Add configurable WSD cooldown and provenance to the v1.0.2 trainer."""
import ast
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
path = ROOT / 'train.py'
s = path.read_text()
original = s

def replace(old, new):
    global s
    if s.count(old) != 1:
        raise SystemExit(f'Expected exactly one occurrence of: {old!r}; no changes written.')
    s = s.replace(old, new, 1)

if '--cooldown-shape' in s:
    raise SystemExit('Trainer already has --cooldown-shape. Do not patch twice.')
# Accept the original file and the earlier hard-coded A1 edit.
old_sqrt = '    frac = math.sqrt(min(1.0, decay_index / (decay_steps - 1)))\n'
if old_sqrt in s:
    replace(old_sqrt, '    frac = min(1.0, decay_index / (decay_steps - 1))\n')
replace('    p.add_argument("--weight-decay", type=float, default=0.1)\n',
        '    p.add_argument("--cooldown-shape", choices=["linear", "sqrt"], default="linear",\n'
        '                   help="WSD cooldown: linear (control) or 1-sqrt(progress) (A1)")\n'
        '    p.add_argument("--weight-decay", type=float, default=0.1)\n')
replace('    warmup_steps: int,\n) -> float:\n    """Warmup -> Stable -> linear Decay to zero."""',
        '    warmup_steps: int,\n    cooldown_shape: str = "linear",\n) -> float:\n'
        '    """Warmup -> Stable -> configurable decay to zero."""\n'
        '    if cooldown_shape not in {"linear", "sqrt"}:\n'
        '        raise ValueError(f"Unknown cooldown shape: {cooldown_shape}")')
replace('    frac = min(1.0, decay_index / (decay_steps - 1))\n    return base_lr * (1.0 - frac)',
        '    frac = min(1.0, decay_index / (decay_steps - 1))\n'
        '    if cooldown_shape == "sqrt":\n        frac = math.sqrt(frac)\n'
        '    return base_lr * (1.0 - frac)')
replace('        "lr": args.lr,\n        "sampled_softmax": args.sampled_softmax,',
        '        "lr": args.lr,\n        "muon_lr": args.muon_lr,\n'
        '        "cooldown_shape": args.cooldown_shape,\n        "sampled_softmax": args.sampled_softmax,')
replace('    if ckpt is not None:\n        raw_model.load_state_dict(ckpt["model"])',
        '    if ckpt is not None:\n'
        '        # Old checkpoints lack explicit cooldown provenance; never silently\n'
        '        # resume one into a new experimental treatment.\n'
        '        previous_schedule = ckpt.get("schedule") or {}\n'
        '        for key in ("cooldown_shape", "muon_lr"):\n'
        '            if previous_schedule.get(key) != schedule[key]:\n'
        '                raise ValueError(f"Resume missing or mismatched {key}; use a fresh run "\n'
        '                                 "or a matching checkpoint from this trainer")\n'
        '        raw_model.load_state_dict(ckpt["model"])')
replace('            warmup_steps,\n        )\n        lr = args.lr * lr_factor',
        '            warmup_steps,\n            args.cooldown_shape,\n        )\n        lr = args.lr * lr_factor')
# Preserve default behavior; record allocator statistics before the existing reset.
replace('            mem = ""\n            if device.type == "cuda":\n                mem = f" | peak {torch.cuda.max_memory_allocated()/2**30:.2f} GiB"',
        '            mem = ""\n            memory_metrics = {}\n            if device.type == "cuda":\n'
        '                memory_metrics = {"peak_allocated_bytes": torch.cuda.max_memory_allocated(),\n'
        '                                  "peak_reserved_bytes": torch.cuda.max_memory_reserved()}\n'
        '                mem = f" | peak {memory_metrics[\'peak_allocated_bytes\']/2**30:.2f} GiB"')
replace('                        candidate_min=p_min, candidate_max=p_max,\n',
        '                        candidate_min=p_min, candidate_max=p_max,\n                        **memory_metrics,\n')
# Test the actual patched function without importing CUDA dependencies.
tree = ast.parse(s)
node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'wsd_lr')
ns = {'math': math}
exec(compile(ast.Module(body=[node], type_ignores=[]), '<scheduler>', 'exec'), ns)
f = ns['wsd_lr']
for base in (1.0, 0.0006, 0.0008):
    for shape in ('linear', 'sqrt'):
        assert math.isclose(f(0, 10, 5, base, 2, shape), base / 2)
        assert f(1, 10, 5, base, 2, shape) == base
        assert f(4, 10, 5, base, 2, shape) == base
        assert f(5, 10, 5, base, 2, shape) == base
        assert f(9, 10, 5, base, 2, shape) == 0
        vals = [f(k, 10, 5, base, 2, shape) for k in range(5, 10)]
        assert all(a >= b >= 0 for a,b in zip(vals, vals[1:]))
    assert math.isclose(f(6, 10, 5, base, 2, 'sqrt'), base * 0.5)
    assert math.isclose(f(6, 10, 5, base, 2, 'linear'), base * 0.75)
    assert f(6, 10, 5, base, 2) == f(6, 10, 5, base, 2, 'linear')
assert f(5, 6, 5, 1.0, 2, 'sqrt') == 0
compile(s, str(path), 'exec')
backup = Path(__file__).resolve().parent / 'train.py.before_patch'
with backup.open('x') as out:
    out.write(original)
path.write_text(s)
print('PASS: scheduler checks; patched train.py; original saved in', backup)
