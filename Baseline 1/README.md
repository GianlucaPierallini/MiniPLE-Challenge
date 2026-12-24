# Baseline 1 — MiniPLE Track A screening

This directory contains the initial analysis of the MiniPLE baseline and the isolated experiments A1–A5. The objective was to investigate individual architectural and training modifications before proceeding to the follow-up experiments documented in Baseline 2.

## Layout

- `notebooks/`: analysis, experimental methodology, implementation and results.
- `experimental_artifacts/modified_source/`: modified model, training code and launch script.
- `experimental_artifacts/results/`: experimental metrics, configurations, performance comparisons and provenance for A1–A5 and the control.
- `experimental_artifacts/source_diffs/`: source code patches documenting the modifications to the original implementation.

## Notebooks

| Notebook | Contents |
| --- | --- |
| 01 | Historical baseline analysis |
| 02 | Local baseline verification |
| 03 | Assignment baseline analysis |
| 04 | Training data analysis |
| 05 | MiniPLE architecture |
| 06 | Training and optimisation |
| 07 | A1 — Square-root cooldown |
| 07a | A1 — Local screening |
| 07b | A1 — Extended screening |
| 08 | A2 — Muon learning rate |
| 09 | A3 — Warmup duration |
| 10 | A4 — Attention window size |
| 11 | A5 — Multi-token prediction |

## Reproducibility

The notebooks and experimental artifacts preserve the initial screening methodology, configurations and recorded results.

The modified source files and patches are provided as a reference to the original MiniPLE-Challenge implementation. They do not constitute a standalone training environment.

The notebooks retain their historical execution paths. Reproducing the experiments may require adjusting these paths, preparing the original datasets and dependencies, and applying the relevant source code modifications.

The subsequent experiments and final 3B training run are documented in the sibling Baseline 2 directory.
