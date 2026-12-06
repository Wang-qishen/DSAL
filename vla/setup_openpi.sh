#!/usr/bin/env bash
# Prepare an isolated openpi checkout for DSAL.
set -euo pipefail
dest=${1:?Pass the path for a new openpi checkout}
patchfile="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/openpi.patch"
pin=215abfb217dbac7d5f1273282331b9b1866c0479
if [[ ! -e "$dest" ]]; then
    GIT_LFS_SKIP_SMUDGE=1 git clone --no-checkout https://github.com/Physical-Intelligence/openpi.git "$dest"
    GIT_LFS_SKIP_SMUDGE=1 git -C "$dest" checkout --detach "$pin"
fi
if [[ "$(git -C "$dest" rev-parse HEAD)" != "$pin" ]]; then
    printf 'Expected an isolated openpi checkout at %s\n' "$pin" >&2
    exit 1
fi
if git -C "$dest" apply --reverse --check "$patchfile" 2>/dev/null; then
    printf 'DSAL integration already applied.\n'
else
    git -C "$dest" apply --check "$patchfile"
    git -C "$dest" apply "$patchfile"
fi
