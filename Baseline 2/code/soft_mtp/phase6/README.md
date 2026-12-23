# A6 Phase 6 — matched TF32 performance benchmark

Local diagnostic only. Requires the installed Phase 3 and Phase 5 packages and the
original A5-D3 worktree/data. Does not edit any trainer, checkpoint or dataset.

Run from ~/Projects/miniple-softmtp-lab with the existing miniple-challenge venv:
    export REPO="$HOME/Projects/miniple-track-a"
    export PYTHONPATH="$PWD/phase3:$PWD:$REPO"
    set -o pipefail
    (cd phase6 && sha256sum -c payload.sha256)
    OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python phase6/benchmark_a6_tf32.py --batch 2 --rounds 2 2>&1 | tee phase6_tf32_benchmark.log

Five arms: A5 original, Hard-Island strict, Soft-Island strict, Hard-Island
TF32-permitted and Soft-Island TF32-permitted. Phase 5 diagnostic classes are reused
without modifications. In both island comparisons cuDNN TF32 remains disabled;
the matmul TF32 permission is global, including the optimizer. A5 retains its
original benchmark flags. No profiling of actual kernel selection.

Each independent worker starts from the same seed, data loader and optimizer
configuration as Phase 4. B=2, T=2048, accumulation=4, GC-18. Each of three modes
(10240,14336,full) gets one warmup and two measured updates. Two rounds with
reversed arm order reduce order bias. Default total 90 updates, 1,474,560 ordinary
positions, 1,473,840 auxiliary targets, 393,024 extra teacher CE positions.
The weighted estimate uses .57/.13/.30, not the exact training schedule or wall time.
Actual candidate counts must match. No checkpoint writing or scored training.
If OOM, preserve this log and rerun all arms with --batch 1 and a new log filename.
If unexpected failure, preserve log including partial exposures; do not silently
reuse a failed result. Benchmark results are not permission to change the trainer.
