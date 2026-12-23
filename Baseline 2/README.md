# Baseline 2 — MiniPLE Track A follow-up

This directory contains the second experimental stage, including Hard-MTP
(dynamic loss-weight schedules and attention-window pilots), the Soft-MTP
exploration, matched remote controls and the selected A5-D3 3B run with
selective gradient checkpointing (GC12). The previous screening phase is in
the sibling `Baseline 1` directory and is not copied here.

## Layout

- `code/hard_mtp/modified_source/`: exact modified overlay (model, trainer,
  schedule, new tests and local launchers).
- `code/hard_mtp/integration/`: original A5, A5D and A4 integration bundles,
  kept intact because their patch applicators use their original payloads
  and expected-before checks.
- `code/soft_mtp/`: the local lab, phases 1–8.
- `code/soft_mtp_remote/`: the original phase 9 package including its frozen
  phase 3 dependency.
- `code/remote/`: original remote preparation, CUDA smoke, GC and GC12 tools.
- `results/pilots/`: 56 completed local pilots, including their provenance.
- `results/remote/`: two matched 50M remote controls.
- `results/soft_mtp/`: exploratory pilot results and separate diagnostic runs.
- `results/final_3b/`: complete final evaluation, historical audit evidence,
  training log, metrics, command, source patch and source/checkpoint hashes.
- `results/index.csv`: index generated from the saved JSONL metrics.
- `docs/`: final report and (if supplied) final presentation.

## Reproducibility

Use the professor's original MiniPLE-Challenge Track A repository at commit
`ab78ea34b49edc000e8dc05128857ce6b036c721`, not a duplicate of the
unchanged upstream baseline. Prepare the prescribed datasets/dependencies
using the original course instructions. The overlay contains the changed
files and the tests, not a standalone copy of the upstream repository.
Copy overlay files to the corresponding paths in a separate checkout.
The original launchers retain their historical paths and safety guards;
review their README files and configure the appropriate environment before
running any command. The source patch, source hashes and recorded command
for the exact 3B training are under its results directory. The remote
preparation and GC12 installers document the additional files required
for the final run. See the report for the experimental conclusions.

Run `python3 rebuild_results_index.py` from this directory to rebuild the
results index without training. Expected: 65 completed quality pilots
(56 local, 2 matched remote controls, 4 local Soft-MTP pilots, 3 remote
Soft-MTP pilots), 1,208,483,840 ordinary tokens across these runs.
Diagnostic smoke and resume checks are not quality pilots. The 3B run is
listed separately. Preserve the original strict resume audit and final
exposure audit as separate pieces of evidence.

Datasets, weights and environments are not part of this Git directory.
Final checkpoint SHA-256:
`54e8ef3699c3a3584b27f072824b69e76c22307ad68e0b4d1746cb22b8665b3f`.
The checkpoint binary must be retained separately and supplied via the
course-approved storage/delivery mechanism. The stored training and
evaluation metadata give its provenance; this repository does not provide
a checkpoint download URL.

Historical code and logs are preserved as executed; grouping them into
this directory does not constitute a new training or evaluation.
