MiniPLE Track A — A5-D3 remote preparation (no training on local PC)

1. Extract this ZIP outside the experimental worktree, e.g. ~/Projects.
2. With the existing Python 3.12 environment active, run:
   python ~/Projects/miniple_remote_tools/prepare_remote.py \
     --root ~/Projects/miniple-track-a \
     --canonical ~/Projects/miniple-challenge/data/ultrafineweb_3b \
     --out ~/Projects/miniple_remote_transfer.tar.gz
   Refuses a wrong revision, changed tracked files, hashes, or existing archive.
   Archive contains a Git bundle of the fixed public base and explicitly selected overlay files only.
   Training data, historical runs, checkpoints, .venv, SSH keys and Git configuration are not copied.
3. When a compatible RTX 3090 is rented, transfer the archive and separately the canonical and pilot50 datasets.
   Extract archive, then run bash miniple_remote_transfer/restore_remote.sh /workspace/miniple-track-a
   from the extraction parent. Place datasets under data/ultrafineweb_3b and data/track_a_50m in the restored repo.
4. Install the original project environment (scripts/install.sh, Python 3.12, pinned dependencies).
   Verify source manifest, canonical transfer manifest and pilot data.sha256.
   Run tests and evaluate on the GPU before any production run.
5. run_geometry50.sh: DRY_RUN=1 for command inspection; A0 and A5D3 pilots in eager mode.
6. run_final_3b.sh: DRY_RUN=1 prints the fresh-only command. Actual training is guarded by CONFIRM_3B=1
   and completed default geometry pilot logs. Do NOT activate until GPU memory, resume behavior and evaluator
   have been tested and results reviewed. Save latest.pt every 250 steps. Keep external backups.
7. A crash may require replay: course protocol counts actual repeated exposures, so a resumed run is not
   automatically an exact-budget experiment. Preserve logs, checkpoints and report replay; assess before resuming.
   The final launcher does not accept RESUME. No automatic spend or cloud action is included.
