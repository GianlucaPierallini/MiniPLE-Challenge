# MiniPLE Track A — A5 (two-ahead MTP)

Source provenance: team's base `ab78ea34b49edc000e8dc05128857ce6b036c721`; colleague reference `b65bb17fad3418aad3d76d0d69759d76a4f7ae9f`. The supplied local train.py was the unpatched baseline; this bundle reconstructs the already-used Track A trainer via the earlier patch_train.py and requires its exact SHA-256, matching the pilot manifests. The model.py and untouched optimizer/softmax/attention files are checked against the uploaded sources. Do not force installation if preflight fails.

## Install in the existing repository (with no training running)

Extract the bundle. From the repository root, using the existing Python environment:

```bash
python track_a5_bundle/apply_a5.py --root "$PWD" --check
python track_a5_bundle/apply_a5.py --root "$PWD"
python -m unittest discover -s tests -p test_mtp.py -v
```

The installer backs up the five checked source files to `track_a_tools/a5_backup/`, replaces only `model.py` and `train.py`, and creates `track_a_tools/run_a5.sh` and `tests/test_mtp.py`. The earlier launcher is unchanged. No git operation is performed. The tests require the backup to remain present.

## Smoke tests — sequential

```bash
unset RESUME
SEED=1337 GRAD_CHECKPOINTING=0 bash track_a_tools/run_a5.sh smoke A0
SEED=1337 GRAD_CHECKPOINTING=0 bash track_a_tools/run_a5.sh smoke A5
```

Requires the existing `data/track_a_smoke`, interpreter and CUDA setup. If that dataset is missing, use the existing `prepare_pilot.py --kind smoke` (check `--help` for source options); never overwrite a dataset. Output directories default to `runs/track_a/smoke_A0_mtp_s1337` and `runs/track_a/smoke_A5_mtp_s1337`; give an explicit unique third argument if retrying. Each smoke run saves three checkpoints. Check disk space first.

Expected: five updates, 81,920 ordinary predicted tokens, auxiliary targets 0 / 81,880, final full-vocabulary validation CE. Same initial NTP loss for the matched arms within numerical precision. MTP loss >0 only with A5, and composite loss = NTP + 0.1*MTP (floating-point rounding applies). Check finite losses/gradient norms and VRAM. A0 and A5 have 146,496,016 and 146,905,616 trainable parameters respectively.

Optional explicit recovery smoke (same settings):

```bash
SEED=1337 GRAD_CHECKPOINTING=0 RESUME=runs/track_a/smoke_A5_mtp_s1337/mix_start.pt bash track_a_tools/run_a5.sh smoke A5 smoke_A5_resume_s1337
```

Use a new label; resume only from a trusted local checkpoint. Compare matching steps 3–5 and final validation to the uninterrupted smoke. Numerical differences on CUDA need investigation, rather than a blanket bitwise-equality assumption.

## Pilot (only after smoke verification)

```bash
SEED=1337 GRAD_CHECKPOINTING=0 bash track_a_tools/run_a5.sh pilot A0
SEED=1337 GRAD_CHECKPOINTING=0 bash track_a_tools/run_a5.sh pilot A5
```

The new A0 is a regression control. Both runs use 610 updates, 9,994,240 ordinary predicted tokens, 2048 context, microbatch 1, accumulation 8, BF16, FlashAttention, Liger, PR360, full softmax during decay, linear WSD, 2-step warmup, Muon 8e-4 and AdamW 6e-4. A5 adds 9,989,360 auxiliary targets. Compare full-vocabulary validation loss, not the composite training loss. New log keys: `ntp_loss`, `mtp_loss`, `weighted_mtp_loss`, `loss_kind`, `auxiliary_targets` (cumulative). The control has `mtp_weight=0`; A5 has `mtp_weight=0.1`. No additional data reads.

## Scope of verification

CPU tests run in PyTorch 2.10.0+cpu: 7/7 passed, including exact old-vs-new A0 weights/loss/gradients, RNG, noncontiguous sampled-target mapping, dense-reference composite gradient, causality, pure NTP evaluation, optimizer/checkpoint and invalid configs. Full-size parameter counts checked on the meta device. A separate miniature synthetic CPU trainer harness passed sampled-to-full transition, logging, target counts, resume equivalence and mismatched MTP-weight rejection. That harness mocked missing course validation helpers and did not verify real data. Installer tested on reconstructed source fixture; no full existing repository, CUDA GPU, official holdout or Liger/FlashAttention runtime available in the execution environment. Run the actual smoke tests locally before pilot. No claim is made about improvement or competition eligibility.
