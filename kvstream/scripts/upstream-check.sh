#!/bin/bash
# Do our patches still apply on the newest upstream? For each of our branches: replays its commits, one by one, on the
# upstream's current tip with git merge-tree. Touches no checkout, no branch and no remote; only fetches.
#
# Usage: upstream-check.sh [repository]      (default: the current folder)
# The clone needs four remotes: github-amd and github-nvidia (our two forks), stew675 (stew675/llama.cpp, branch
# rdna-boosts) and rhup (RaymondHuang210129/llama.cpp-adaptive-kv-streaming, default branch). A clean result means the
# text applies, not that it builds or runs. Exit code: 0 all apply, 1 a conflict, 2 a fetch or lookup failed.
set -u
cd "${1:-.}" || exit 2
export GIT_AUTHOR_NAME=check GIT_AUTHOR_EMAIL=check@invalid GIT_COMMITTER_NAME=check GIT_COMMITTER_EMAIL=check@invalid
for r in github-amd github-nvidia stew675 rhup; do git fetch -q "$r" || { echo "fetch of $r failed"; exit 2; }; done
git remote set-head rhup -a >/dev/null 2>&1
rc=0

# $1 our branch, $2 the last upstream commit under it, $3 the upstream's tip
replay() {
    local ours=$1 base=$2 tip=$3 head=$3 c out n=0
    for c in $(git rev-list --reverse --no-merges "$base..$ours"); do
        n=$((n + 1))
        if ! out=$(git merge-tree --write-tree --name-only --no-messages --merge-base="$c^" "$head" "$c"); then
            echo "  ${ours#github-*/}: CONFLICT in patch $n, $(git log -1 --format='%h %s' "$c" | cut -c1-90)"
            echo "$out" | tail -n +2 | sort -u | sed '/^$/d; s/^/      /'
            rc=1; return
        fi
        head=$(git commit-tree "${out%%$'\n'*}" -p "$head" -m x)
    done
    echo "  ${ours#github-*/}: all $n patches apply"
}

# $1 our remote, $2 the upstream's branch, $3 text that marks the last upstream commit under our work (empty: merge base)
check() {
    local remote=$1 up=$2 mark=$3 tip b base
    tip=$(git rev-parse -q --verify "$up^{commit}") || { echo "$up not found"; rc=2; return; }
    echo "$remote against $up: $(git log -1 --format='%h, %cs' "$tip")"
    for b in main $BRANCHES; do
        git rev-parse -q --verify "$remote/$b" >/dev/null || continue
        if [ -n "$mark" ]; then base=$(git log -1 --format=%H --fixed-strings --grep="$mark" "$remote/$b"); else base=$(git merge-base "$remote/$b" "$up"); fi
        [ -n "$base" ] || { echo "  $b: no upstream commit found under it"; rc=2; continue; }
        if [ "$base" = "$tip" ]; then echo "  $b: already on the newest upstream"; else replay "$remote/$b" "$base" "$tip"; fi
    done
}

BRANCHES="qwen4 quest bonsai-q2" check github-amd stew675/rdna-boosts "rdna-boosts: block 0300"
BRANCHES="qwen35moe" check github-nvidia rhup/HEAD ""
exit $rc
