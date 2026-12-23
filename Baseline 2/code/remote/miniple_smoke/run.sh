#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd /workspace/miniple-track-a
py="$PWD/.venv/bin/python"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 TORCHINDUCTOR_COMPILE_THREADS=4
preflight() {
    set -euo pipefail
    echo '=== ENVIRONMENT ==='
    "$py" -c 'import sys, importlib.metadata as m; assert sys.version_info[:2]==(3,12),sys.version; print(sys.version); expected={"torch":"2.8.0+cu128","flash-attn":"2.8.3.post1","liger-kernel":"0.8.4","datasets":"5.0.1"}; print({k:m.version(k) for k in expected}); assert all(m.version(k)==v for k,v in expected.items())'
    [[ $(git rev-parse HEAD) == ab78ea34b49edc000e8dc05128857ce6b036c721 ]]
    sha256sum -c track_a_tools/remote_source.sha256
    echo '=== TEST REFERENCES ==='
    local name hash src dst
    for name in a5_backup a5d_backup; do
        case "$name" in
            a5_backup) hash=e2218ba9eabc72a205e007814bde4f3d638874196e9d171b8078e87755e5f75c;;
            a5d_backup) hash=bd625bda514a8f092c1b0a7cb494b0809fc89a1e4ab9b9b355000cb2034f46ab;;
        esac
        src="$here/references/${name}_model.py"
        dst="track_a_tools/$name/model.py"
        printf '%s  %s\n' "$hash" "$src" | sha256sum -c -
        if [[ ! -e "$dst" && ! -L "$dst" ]]; then
            mkdir -p "$(dirname "$dst")"
            cp --no-clobber "$src" "$dst"
            echo "Restored missing test reference: $dst"
        fi
        [[ -f "$dst" && ! -L "$dst" ]]
        printf '%s  %s\n' "$hash" "$dst" | sha256sum -c -
    done
    echo '=== CANONICAL DATA ==='
    (cd data/ultrafineweb_3b && sha256sum -c ../../track_a_tools/canonical_transfer.sha256)
    echo '=== PILOT DATA ==='
    printf '%s\n' \
        '2b74a189132f1f31a10f83172aa942db70b605edc4506c3b1a3bcc881d88ab72  data/track_a_50m/data.sha256' \
        'd19146a62946e51e08253d4beebf54535a2808b8e56521908c5b9040b50d71b5  data/track_a_50m/metadata.json' \
        'c974c81dd43844e7692ace8b1874e5553e23d9bc32e6be3eba9d613ffa897378  data/track_a_50m/canonical_data.sha256' | sha256sum -c -
    (cd data/track_a_50m && sha256sum -c data.sha256)
    "$py" train.py --data-dir data/ultrafineweb_3b --validate-data-only
    "$py" train.py --data-dir data/track_a_50m --validate-data-only
    OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 "$py" -m unittest discover -s tests -v
    echo '=== DRY RUNS (NO TRAINING) ==='
    DRY_RUN=1 PYTHON="$py" bash track_a_tools/run_geometry50.sh A0
    DRY_RUN=1 PYTHON="$py" bash track_a_tools/run_geometry50.sh A5D3
    DRY_RUN=1 PYTHON="$py" bash track_a_tools/run_final_3b.sh
    echo '=== ALL PREFLIGHT CHECKS PASSED ==='
}
# Run in a subshell with errexit, and propagate failures through tee.
(preflight) 2>&1 | tee /workspace/remote_preflight_smoke.txt
mkdir -p runs/track_a
exec 8>runs/track_a/.a5_gpu.lock
flock -n 8 || { echo 'STOP: another launcher is active'; exit 1; }
nvidia-smi
"$py" -u "$here/cuda_geometry_smoke.py" 2>&1 | tee /workspace/cuda_geometry_smoke_v2.txt
