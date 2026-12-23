#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$here"
sha256sum -c transfer.sha256
dest=${1:?Usage: bash restore_remote.sh /workspace/miniple-track-a}
[[ ! -e "$dest" ]] || { echo 'Destination already exists' >&2; exit 1; }
git clone --no-checkout "$here/base.bundle" "$dest"
git -C "$dest" checkout --detach ab78ea34b49edc000e8dc05128857ce6b036c721
cp -a "$here/overlay/." "$dest/"
cd "$dest"
sha256sum -c track_a_tools/remote_source.sha256
git status --short
printf 'RESTORE OK. Data directories still need transfer.\n'
