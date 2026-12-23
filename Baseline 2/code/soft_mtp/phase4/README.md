# A6 Phase 4: checkpoint audit and performance baseline

Run locally from ~/Projects/miniple-softmtp-lab using the existing miniple-challenge .venv.
No changes to Phase 3 or A5-D3; no checkpoint writes or scored experiments.

1. `(cd phase4 && sha256sum -c payload.sha256)`
2. `OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python phase4/audit_resume_island.py`
   Loads only the two trusted locally generated final checkpoints from Phase 3.
   Compares tensors byte-for-byte, as well as model/optimizer structure, loaders,
   schedule, scaler and RNG. Excludes only args.out_dir and args.resume (provenance
   checked separately). FAIL means inspect report, not rerun training.
3. With the local GPU idle, `OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python phase4/benchmark_a6_island.py --batch 2`.
   Same model size, seed, data loader and candidate requests, full decoder GC,
   BF16 decoder, FlashAttention and Liger. Three independent arms: A5-D3 with
   original precision/TF32 on, Hard-Island and Soft-Island (TF32 off).
   Each runs 3 modes (10240, 14336, full), 3 optimizer steps each (first
   excluded from timing). Diagnostic schedule, not an official training schedule.
   2 x 2048 x 4 = 16384 ordinary tokens/update. If any arm OOMs, retain the log,
   use --batch 1 for all three arms in a separate log; don't compare mixed geometries.
   The benchmark checks the Phase 3 and original source manifests and pilot data.
   It takes the local A6 launcher lock. Do not run alongside other GPU jobs.
   OOM workers report completed backward positions; partial failed compute may be
   uncounted. No quality, official geometry, or RTX 3090 speed claims.
4. Send both logs. Only consider TF32 or other optimization if performance warrants it.
   A5 vs Hard-Island changes the global TF32 policy too, not only the head precision.
   Hard-Island vs Soft-Island controls both precision and model geometry.

Validation here: Python syntax compiled; checkpoint auditor tested with equal and
intentionally unequal small synthetic checkpoints. CUDA benchmark not executed here.
