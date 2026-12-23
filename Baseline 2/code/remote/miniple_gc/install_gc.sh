#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd /workspace/miniple-track-a
[[ "$(git rev-parse HEAD)" == ab78ea34b49edc000e8dc05128857ce6b036c721 ]]
sha256sum -c track_a_tools/remote_source.sha256
(cd "$here" && sha256sum -c payload.sha256)
for f in run_geometry50_gc.sh run_final_3b_gc.sh run_resume_gc.sh; do
  bash -n "$here/$f"
  if [[ -e track_a_tools/$f ]]; then cmp "$here/$f" "track_a_tools/$f"; fi
done
if [[ -e track_a_tools/gc_launchers.sha256 ]]; then cmp "$here/gc_launchers.sha256" track_a_tools/gc_launchers.sha256; fi
for f in run_geometry50_gc.sh run_final_3b_gc.sh run_resume_gc.sh; do
  install -m 755 "$here/$f" "track_a_tools/$f"
done
install -m 644 "$here/gc_launchers.sha256" track_a_tools/gc_launchers.sha256
sha256sum -c track_a_tools/gc_launchers.sha256
for arm in A0 A5D3; do DRY_RUN=1 PYTHON="$PWD/.venv/bin/python" bash track_a_tools/run_geometry50_gc.sh "$arm"; done
DRY_RUN=1 PYTHON="$PWD/.venv/bin/python" bash track_a_tools/run_final_3b_gc.sh
printf 'GC LAUNCHERS READY (no training started)\n'
