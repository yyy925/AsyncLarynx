#!/usr/bin/env bash
set -euo pipefail

repository="https://github.com/yyy925/PADSNet.git"
commit="37d55d17cdc66577d7a5112d0d64a95da5f7ef29"
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
target="$root/third_party/PADSNet"

if [[ ! -d "$target/.git" ]]; then
  mkdir -p "$(dirname "$target")"
  git clone "$repository" "$target"
fi

git -C "$target" fetch origin "$commit"
git -C "$target" checkout --detach "$commit"
printf 'PADSNet ready at %s\n' "$target"

