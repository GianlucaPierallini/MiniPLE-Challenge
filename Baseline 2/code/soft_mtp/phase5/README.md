# A6 Phase 5 — checkpoint audit correction and optional TF32 screening

This diagnostic package does not modify Phase 3 or Phase 4, does not train a model,
and does not write or change checkpoints.

- `audit_resume_island_v2.py`: Phase 4 audit with corrected zero-based final
  step (5) and required schedule total_steps (6). Compare only locally generated
  trusted checkpoints. Test on synthetic matching and nonmatching files passed.
- `model_tf32_diagnostic.py`: a separate diagnostic copy of Phase 3 island
  classes with matmul TF32 guard inverted and diagnostic policy identifier.
  Never import this copy in a production trainer.
- `screen_a6_tf32.py`: verifies Phase 3 and frozen sources, then compares
  TF32-permitted FP32 island to strict FP32 island and explicit mathematical
  gradient reference, using BF16 decoder, FlashAttention, Liger and GC.
  40 cases: 2 seeds, 2 model sizes (one with real vocabulary/head dimensions
  but reduced decoder depth), full/sampled supports, two lambda values and both
  Hard/Soft. Synthetic inputs only, no optimizer updates. Actual TF32 kernel
  choice is not profiled. CUDA screening not executed by package author.
  A pass is numerical screening only, not permission to train; benchmark next.

Run from lab directory with original venv active:
```
(cd phase5 && sha256sum -c payload.sha256)
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python phase5/audit_resume_island_v2.py
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python phase5/screen_a6_tf32.py
```
Keep original Phase 4 log intact.
