# Baseline 2 — MiniPLE Track A follow-up

This directory contains the second experimental stage, including Hard-MTP, Soft-MTP, attention-window pilots, matched remote controls and the selected A5-D3 training run at 3B tokens with selective gradient checkpointing (GC12).

The initial screening experiments are documented in [Baseline 1](../Baseline%201/).

## Layout

- `code/hard_mtp/modified_source/`: modified model, trainer, schedules, tests and launch scripts.
- `code/hard_mtp/integration/`: original A5, A5D and A4 integration bundles.
- `code/soft_mtp/`: local Soft-MTP experiments (phases 1–8).
- `code/soft_mtp_remote/`: remote Soft-MTP experiments (phase 9), including the frozen phase 3 dependency.
- `code/remote/`: remote training preparation, CUDA smoke tests and gradient checkpointing tools.
- `results/pilots/`: 56 completed local pilots.
- `results/remote/`: two matched 50M-token remote controls.
- `results/soft_mtp/`: Soft-MTP pilots and diagnostic runs.
- `results/final_3b/`: final training and evaluation results, metrics, audits, source patch and provenance.
- `results/index.csv`: experimental results index.
- `docs/`: project report and presentation materials.

## Reproducibility

The experiments build on the original MiniPLE-Challenge Track A repository at commit `ab78ea34b49edc000e8dc05128857ce6b036c721`.

The source overlays are not standalone implementations. Prepare the datasets and dependencies according to the original course instructions, apply the relevant modifications to a separate checkout and configure the launchers for the execution environment.

The recorded training command, source patch and hashes for the final 3B run are provided in `results/final_3b/`, together with the strict resume and final exposure audits.

The results index can be regenerated without training:

`python3 rebuild_results_index.py`

The index covers 65 completed quality pilots, totalling 1,208,483,840 ordinary tokens, excluding diagnostic runs and the final 3B training run.

Datasets, checkpoints and training environments are not included. The final checkpoint is retained separately through the course-approved delivery mechanism.

Final checkpoint SHA-256:

`54e8ef3699c3a3584b27f072824b69e76c22307ad68e0b4d1746cb22b8665b3f`

Source code and experimental logs are preserved as executed.
