# MiniPLE Track A — A5-D pilot integration

The expected pre-install hashes for model.py, train.py, muon.py, sampled_softmax.py, attention_sinks.py and tests/test_mtp.py match the source.sha256 manifests in both 50M seed-1337 A5 archives. The installer refuses mismatches, existing output files and existing backups; it preserves the previous sources under track_a_tools/a5d_backup/. No git commit, push or dataset modification is performed. Existing run_a5.sh and prepare_pilot.py are not modified; use run_a5d.sh for new experiments so all new sources are recorded.

## Schedule and experiment names

All pilots are 610 updates, 16,384 ordinary tokens/update, same 10M dataset, PR360, FlashAttention/Liger/BF16, linear WSD, Muon 8e-4/AdamW 6e-4, no compile. W2=32,768 warmup tokens, W4=65,536. MTP full-vocabulary CE, identical two-ahead targets. Dynamic weights are held through update ceil(.3*N), linearly interpolated to the exact final value at update ceil(.7*N), then held. At weight zero the auxiliary forward/backward is skipped, parameters and optimizer state remain allocated but the auxiliary projection gets no gradient or Muon update. The fixed config weight is retained as the initial weight; schedule/actual current weight are separate metadata. Resume checks the dynamic specification and the existing checkpoint schedule guards. Dynamic mode rejects torch.compile and requires per-update logging.

| Arm | Weight | Warmup |
|---|---|---|
| A0 | 0 | W2 |
| A3 | 0 | W4 |
| A5L010 | .1 | W2 |
| A5L020 | .2 | W2 |
| A5D1 | .2 -> .1 | W2 |
| A5D2 | .2 -> 0 | W2 |
| A5D3 | .4 -> .1 | W2 |
| A35L020 | .2 | W4 |
| A35D1 | .2 -> .1 | W4 |
| A35D2 | .2 -> 0 | W4 |
| A35D3 | .4 -> .1 | W4 |

A5D2 has 426 positive-weight updates (6,976,176 auxiliary targets), 184 zero-weight updates. The other dynamic arms have 9,989,360 auxiliary targets. Smoke uses five updates, start=2, end=4, D2 weights .2,.2,.1,0,0 and 49,128 auxiliary targets. W4 variants are pilot-only. All new runs have unique default names such as pilot_A5D2_dyn_s1337.

## Install and test

Extract the track_a5d_bundle directory into the existing worktree. Run:

```bash
python track_a5d_bundle/apply_a5d.py --root "$PWD" --check
python track_a5d_bundle/apply_a5d.py --root "$PWD"
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -m unittest discover -s tests -p 'test_mtp*.py' -v
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -m unittest discover -s tests -v
```

Stop if any precheck/test fails. Expected 13 MTP tests (7 old + 6 new), 42 total if original 29 are unchanged. Tested locally in CPU PyTorch 2.10.0: all 13 pass. Also tested actual trainer with a small synthetic dataset and smaller model, bypassing canonical validation solely in the disposable harness; sampled/full switch, exact zero-weight accounting and exact CPU resume from mix_start, mismatch rejection, audit script all pass. Installer and launcher configuration branches tested in disposable tree. CUDA/real data/full original suite/compiled training not verified here.

```bash
unset RESUME
SEED=1337 GRAD_CHECKPOINTING=0 bash track_a_tools/run_a5d.sh smoke A5D2
python track_a_tools/check_a5d_run.py runs/track_a/smoke_A5D2_dyn_s1337
SEED=1337 GRAD_CHECKPOINTING=0 RESUME=runs/track_a/smoke_A5D2_dyn_s1337/mix_start.pt bash track_a_tools/run_a5d.sh smoke A5D2 smoke_A5D2_resume_dyn_s1337
python track_a_tools/check_a5d_run.py runs/track_a/smoke_A5D2_resume_dyn_s1337 --reference runs/track_a/smoke_A5D2_dyn_s1337
```

Review numerical resume deltas (audit reports them, not an automatic pass for numerical equivalence). If smoke and resume are satisfactory, run A0, A5L020, A5D1, A5D2, A5D3 sequentially; compare new same-source controls. Then run A3 and winning A35D* with same seed. A35L020 is an optional constant-weight combination. Only confirm best selected candidate with more seeds. Check free disk before runs (three checkpoints per fresh pilot, around 1.4 GB each); do not run other GPU jobs concurrently.

```bash
(
 unset RESUME
 for arm in A0 A5L020 A5D1 A5D2 A5D3; do
   SEED=1337 GRAD_CHECKPOINTING=0 bash track_a_tools/run_a5d.sh pilot "$arm" || exit 1
   python track_a_tools/check_a5d_run.py "runs/track_a/pilot_${arm}_dyn_s1337" || exit 1
 done
)
```

Use validation full-vocabulary NTP CE as primary quality metric, not total composite training loss. Compare NTP CE within same candidate schedule; separate auxiliary compute and counts. MTP loss at zero is logged as 0 to indicate it was not computed, not a measured perfect prediction. Dynamic weights change both temporal distribution and cumulative weight; comparisons to matched-average constant MTP (e.g. .1 for D2) are optional follow-ups if required. New code remains unverified on target CUDA environment until smoke runs.
