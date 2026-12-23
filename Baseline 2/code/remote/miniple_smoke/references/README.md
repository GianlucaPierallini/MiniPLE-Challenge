# Historical smoke-test model references

The baseline model is intentionally not duplicated. Before re-running the
historical smoke test (not required for submission), restore the two
references into this directory:

- `a5_backup_model.py`: obtain `model.py` from the upstream Git commit
  `ab78ea34b49edc000e8dc05128857ce6b036c721` using
  `git show ab78ea34b49edc000e8dc05128857ce6b036c721:model.py`.
  Expected SHA-256:
  `e2218ba9eabc72a205e007814bde4f3d638874196e9d171b8078e87755e5f75c`.
- `a5d_backup_model.py`: copy
  `../../../hard_mtp/integration/track_a5_bundle/payload/model.py`
  from this directory. Expected SHA-256:
  `bd625bda514a8f092c1b0a7cb494b0809fc89a1e4ab9b9b355000cb2034f46ab`.

The preserved launcher verifies both hashes. These are historical test
fixtures, not models needed to read the results.
