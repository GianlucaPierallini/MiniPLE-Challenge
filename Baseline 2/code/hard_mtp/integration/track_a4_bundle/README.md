# A4 / A4A5-D3 integration

Install only after all previous training processes have exited. Expected inputs are the exact A5-D sources recorded by the three 50M runs with seed 1337. The installer refuses mismatched files and existing A4 installations; no commit/push is performed. Only `train.py` is replaced (backed up in `track_a_tools/a4_backup/train.py`); model, kernels, optimizer, MTP schedule, existing launchers and datasets are unchanged.

```bash
cd ~/Projects/miniple-track-a
source ~/Projects/miniple-challenge/.venv/bin/activate
python track_a4_bundle/apply_a4.py --root "$PWD" --check
python track_a4_bundle/apply_a4.py --root "$PWD"
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -m unittest discover -s tests -v
```

Run sequentially on the same GPU. No resume, compilation or gradient checkpointing for screening. The new launcher shares the A5-D lock. Use a fresh output label for any retry; retain failed logs. Example smoke test (both widths with MTP):

```bash
(
 unset RESUME
 for arm in A4A5D3W384 A4A5D3W512; do
   SEED=1337 GRAD_CHECKPOINTING=0 bash track_a_tools/run_a4.sh smoke "$arm" || exit 1
   python track_a_tools/check_a4_run.py "runs/track_a/smoke_${arm}_a4_s1337" --mode smoke --arm "$arm" --seed 1337 || exit 1
 done
)
```

Screening (six arms, 610 updates each):

```bash
(
 unset RESUME
 for arm in A0 A5D3 A4W384 A4W512 A4A5D3W384 A4A5D3W512; do
   SEED=1337 GRAD_CHECKPOINTING=0 bash track_a_tools/run_a4.sh pilot "$arm" || exit 1
   python track_a_tools/check_a4_run.py "runs/track_a/pilot_${arm}_a4_s1337" --mode pilot --arm "$arm" --seed 1337 || exit 1
 done
)
```

The launcher also supports `pilot50` using the existing 50M dataset, but use it only after selection. Seed overrides are accepted; pass the matching seed to the checker. A4 windows include the current token. The training-only MTP head and dynamic weight schedule are unchanged. `model_config.local_window` is stored in checkpoints and start logs; the new trainer rejects resume with a different window. The old launcher defaults to 256, as before.

Tests performed on a reconstructed source tree with matching SHA-256: installer preflight/install; six new CPU tests, thirteen previous MTP tests (PyTorch 2.10.0+cpu); parser isolation test; eighteen launcher configurations with mocked executables; verifier accept/reject on copied historical log fixtures with the new CLI field inserted. No GPU execution or end-to-end training performed here. The Flash/cache unit test verifies argument dispatch with mocked kernels, not real GPU numerical equivalence. The full original suite and CUDA smoke tests must be run in the target environment. Expected full suite: 48 if the previous 42 tests are unchanged.

All experiments are exploratory development-set comparisons. Do not equate window pair counts to total FLOPs or assume the 10M results transfer to 3B.
