#!/usr/bin/env bash
# Fetch the upstream tool-schema sources into data/raw/ (gitignored).
# Pinned commits make the catalog reproducible; bump them deliberately.
set -euo pipefail
cd "$(dirname "$0")/../data" && mkdir -p raw && cd raw

BFCL_COMMIT=6ea57973c7a6097fd7c5915698c54c17c5b1b6c8
TAU_COMMIT=59a200c6d575d595120f1cb70fea53cef0632f6b
GHMCP_COMMIT=02c1b651d4bb8f72d94929743d69968ed351700b

fetch() {  # dir url commit sparse-paths...
  local dir=$1 url=$2 commit=$3; shift 3
  if [ ! -d "$dir" ]; then
    git clone -q --filter=blob:none --no-checkout "$url" "$dir"
  fi
  git -C "$dir" sparse-checkout set --no-cone "$@"
  git -C "$dir" fetch -q --depth 1 origin "$commit"
  git -C "$dir" checkout -q "$commit"
}

fetch bfcl_src  https://github.com/ShishirPatil/gorilla.git        $BFCL_COMMIT  '/berkeley-function-call-leaderboard/bfcl_eval/data/' '/LICENSE'
fetch tau_src   https://github.com/sierra-research/tau-bench.git   $TAU_COMMIT   '/tau_bench/envs/' '/LICENSE'
fetch ghmcp_src https://github.com/github/github-mcp-server.git    $GHMCP_COMMIT '/pkg/github/__toolsnaps__/' '/LICENSE' '/README.md'
echo "sources at pinned commits"
