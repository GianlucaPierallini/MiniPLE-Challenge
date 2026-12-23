#!/usr/bin/env bash
set -euo pipefail
src=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd /workspace/miniple-track-a
sha256sum -c track_a_tools/remote_source.sha256
sha256sum -c track_a_tools/gc_launchers.sha256
(cd "$src" && sha256sum -c payload.sha256)
mkdir -p track_a_tools/gc12_evidence
files=(train_gc12.py audit_gc12.py run_diagnostic_gc12.sh run_final_3b_gc12.sh gc12_evidence/benchmark_selective_gc.txt gc12_evidence/resume_gc_replay.txt gc12_evidence/resume_gc_details.txt gc12.sha256)
for f in "${files[@]}"; do
  if [[ -e "track_a_tools/$f" ]]; then cmp "$src/$f" "track_a_tools/$f" || { echo "Refusing overwrite: $f" >&2; exit 2; }; fi
done
for f in "${files[@]}"; do cp "$src/$f" "track_a_tools/$f"; done
sha256sum -c track_a_tools/gc12.sha256
DRY_RUN=1 PYTHON="$PWD/.venv/bin/python" bash track_a_tools/run_final_3b_gc12.sh
printf '%s\n' 'GC12 READY (no training started)'
