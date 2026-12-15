#!/usr/bin/env bash
# Restore the four Qwen4 RL source trees, or audit an existing restoration.
set -euo pipefail

url=https://github.com/wcj99/verl-ascend-recipe.git
here=$(cd -- "$(dirname -- "$0")" && pwd -P)
lock="$here/versions.lock"
usage() { echo "Usage: bash restore.sh [--verify] [new-directory]"; }
fail() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }

verify=0
case ${1:-} in
    --verify) verify=1; shift ;;
    --help|-h) usage; exit 0 ;;
esac
if (( $# > 1 )) || [[ ${1:-} == -* ]]; then usage >&2; exit 2; fi
dest=${1:-qwen4-rl-20261215}
[[ -f "$lock" ]] || fail "Missing $lock"

check_checkout() {
    local path=$1 expected=$2 actual
    [[ -e "$path/.git" ]] || fail "Missing checkout: $path"
    actual=$(git -C "$path" rev-parse --verify HEAD)
    [[ "$actual" == "$expected" ]] || fail "$path expected $expected, found $actual"
    git -C "$path" diff --exit-code --quiet --ignore-submodules=untracked HEAD -- ||
        fail "Tracked files differ from HEAD in $path"
    printf 'OK  %s  %s\n' "$actual" "$path"
}

if (( verify )); then
    [[ -d "$dest" ]] || fail "Directory does not exist: $dest"
else
    [[ ! -e "$dest" && ! -L "$dest" ]] || fail "Refusing to overwrite $dest. Use --verify or a new directory."
    mkdir -- "$dest"
fi
dest=$(cd -- "$dest" && pwd -P)
declare -A seen=() dirs=()
count=0
while read -r branch folder sha extra; do
    [[ -z "$branch" || "$branch" == "#"* ]] && continue
    [[ "$folder" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ && "$branch" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ &&
       "$sha" =~ ^[0-9a-f]{40}$ && -z "$extra" ]] || fail "Invalid entry in $lock"
    case "$branch" in verl|vllm|vllm-ascend|FSDPTurbo) ;; *) fail "Unexpected branch $branch" ;; esac
    [[ ! ${seen[$branch]+yes} && ! ${dirs[$folder]+yes} ]] || fail "Duplicate lock entry"
    seen[$branch]=1
    dirs[$folder]=1
    repo="$dest/$folder"
    if (( ! verify )); then
        printf 'Fetching %s at %s\n' "$branch" "$sha"
        git init -q "$repo"
        git -C "$repo" remote add -t "$branch" origin "$url"
        git -C "$repo" fetch --no-tags --depth=1 --no-recurse-submodules origin "$sha" </dev/null
        git -C "$repo" checkout -q --detach "$sha"
        if [[ "$branch" == vllm-ascend ]]; then
            git -C "$repo" submodule update --init --recursive --checkout -- csrc/third_party/catlass </dev/null
        fi
    fi
    check_checkout "$repo" "$sha"
    case "$branch" in
        vllm-ascend)
            catlass="$repo/csrc/third_party/catlass"
            check_checkout "$catlass" 41bf90da655bba3c66d0acd7e00abe33960ecfd6
            check_checkout "$catlass/3rdparty/googletest" f8d7d77c06936315286eb55f8de22cd23c188571
            ;;
        verl)
            [[ ! -e "$repo/recipe/.git" ]] || fail "The original checkout left verl/recipe uninitialized"
            ;;
    esac
    count=$((count+1))
done < "$lock"
[[ "$count" == 4 ]] || fail "Expected four source repositories"
printf 'Verified four repositories and two initialized submodules in %s\n' "$dest"
