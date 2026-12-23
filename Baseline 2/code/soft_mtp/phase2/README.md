# A6 phase 2 — Mixed Soft-MTP v1 (experimental)

Extract into the existing `~/Projects/miniple-softmtp-lab`. All new files are in `phase2/`; no original repo files are replaced. Use the existing WSL venv in `~/Projects/miniple-challenge/.venv` and `PYTHONPATH` pointing to both lab and original frozen `miniple-track-a`. `soft_mtp.py` from Phase 1 must remain in the lab.

## Method
For sampled NTP, keep original hard NTP and auxiliary CE. Add a zero-valued full-teacher CE correction with teacher hidden and output matrix detached. Student hidden receives the difference between full student and full teacher CE gradients; direct tied output matrix gradients remain hard CE. For full NTP use two-CE routing from Phase 1 with T/(T-1) scaling. This is our mixed-support adaptation, not claimed as an original paper implementation. Targets must be unmasked packed IDs. No new input positions, no new parameters; extra CE positions are logged separately. FP32 equality is approximate in finite arithmetic; BF16 cancellation can amplify error and must be measured, especially on the projection gradient. No claims of CUDA validation until tests run on user hardware.

## Tests
```
cd ~/Projects/miniple-softmtp-lab
source ~/Projects/miniple-challenge/.venv/bin/activate
export REPO="$HOME/Projects/miniple-track-a"
export PYTHONPATH="$PWD/phase2:$PWD:$REPO"
set -o pipefail
(cd phase2 && sha256sum -c payload.sha256)
(cd "$REPO" && sha256sum -c "$HOME/Projects/miniple-softmtp-lab/phase2/source_expected.sha256")
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python phase2/test_mixed_model.py 2>&1 | tee phase2_cpu.log
A6_CUDA_TEST=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python phase2/test_mixed_model.py 2>&1 | tee phase2_cuda.log
```
The CPU check exercises eight combinations of full/sample, GC off/on, lambda=.4/.1. CUDA adds Liger FP32/BF16 and FlashAttention BF16; limits set before seeing GPU results: 0.1% relative L2 in FP32, 5% in BF16, both whole model and auxiliary projection. These are screening thresholds, not a proof of numerical equivalence. If a check fails, preserve the log and stop; do not loosen thresholds blindly.

`train_a6.py` is a separate copy of the exact frozen A4/A5-D3 trainer, with objective option, fresh-directory guard, provenance in args/schedule and per-step extra CE counts. It refuses incompatible or unmarked resume checkpoints. The original model config remains evaluator-compatible. `trainer_changes.diff` documents changes. It requires `--log-interval 1` and eager mode. Real trainer CLI/smoke/resume still require local verification; only syntax and tiny CPU model tests have run in sandbox.

After CUDA checks, optional next step `bash phase2/run_a6_smoke.sh` (only when local GPU free). It verifies sources/data, repeats CUDA checks, creates separate diagnostic metadata pointing to unchanged 50M token files, then runs both arms for six updates with B1/T128/accum4 and 8 short validation sequences. 3,072 ordinary positions and 3,048 auxiliary targets each, plus 2,032 extra teacher CE positions for soft. The result is a smoke, not a scored pilot. Full-size model checkpoint files occupy several GB; check disk space first. All writes are under lab/runs. This script has not run on actual local CUDA. Preserve failures, don't overwrite.
