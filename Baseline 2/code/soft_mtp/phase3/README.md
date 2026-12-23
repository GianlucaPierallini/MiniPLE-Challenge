# A6 Phase 3 — FP32 head/CE precision island

This standalone experimental pair replaces Phase 2's failed BF16 gradient-routing
path; it does not overwrite Phase 1, Phase 2, the A5-D3 worktree or Vast.ai runs.

- Hard control: `hard_fp32_island_v1`; Soft: `soft_mixed_fp32_island_v1`.
- Both retain the BF16 decoder with FP32 hidden-to-head cast, MTP projection,
  output weights and CE; no new model parameters. TF32 disabled globally to match
  the precision diagnostic. Evaluation delegates to the original pure NTP path.
- Full softmax: two CE calls with aligned zero-valued correction and T/(T-1).
  Sampled NTP + full MTP: third full teacher CE, detached teacher/output W;
  its scalar contribution is zero but its gradient subtracts the residual.
- Both objective and precision policy recorded in schedule/checkpoints; reject
  incompatible resumes. Original BF16 audit remains failed.
- CPU reduced-model checks executed with torch 2.10.0+cpu, FP32 and BF16 decoder,
  both objectives, sampled/full, two weights, GC on/off. CUDA not run here.
- `test_island.py` uses independent explicit dense reference gradients and
  precision-matched forward checks, plus eval, zero weight, and input guards.
- The diagnostic trainer smoke uses 6 updates per objective, microbatch=1,
  accum=4, context=128, seed=1337, sampled/full, GC on, Liger, FlashAttention.
  3072 ordinary / 3048 auxiliary positions per arm; Soft 2032 extra teacher CE
  positions. Requires 12 GiB free for checkpoint files. It runs gradient tests
  first and stops on failure. No scored quality result or resume validation.

Unzip into the existing local WSL lab. From the lab directory:

```bash
source ~/Projects/miniple-challenge/.venv/bin/activate
export REPO="$HOME/Projects/miniple-track-a"
export PYTHONPATH="$PWD/phase3:$PWD:$REPO"
set -o pipefail
(cd phase3 && sha256sum -c payload.sha256)
(cd "$REPO" && sha256sum -c "$HOME/Projects/miniple-softmtp-lab/phase3/source_expected.sha256")
A6_CUDA_TEST=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python phase3/test_island.py 2>&1 | tee phase3_gradients.log
# Only after inspecting PASS and with local GPU free:
CONFIRM_A6_SMOKE=1 bash phase3/run_a6_island_smoke.sh 2>&1 | tee phase3_smoke.log
```

Keep all diagnostics separate from scored token budgets. FP32 cost and peak
memory at official geometry are unknown. Do not start pilots or 3B A6 runs yet.
