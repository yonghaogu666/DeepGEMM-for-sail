#!/usr/bin/env bash
# Complete target-model comparison. Paths are inside the authorized container.
set -euo pipefail
variant="${1:?choose baseline, small-m, rolling or combined}"
out="${2:?provide a new output directory}"
cd /mimo/sglang-adapt-moe
# The delivered environment setup uses optional, previously unset variables.
set +u
source ./test-env.sh
set -u
unset DG_MIMO_W4A8_TUNING DG_JIT_HGCC_COMPILER
case "$variant" in
  baseline) entry=/mimo/validation-019/bench_fixed.py ;;
  small-m)
    export PYTHONPATH="/mimo/validation-022/package/v2:$PYTHONPATH"
    export DG_MIMO_W4A8_TUNING=warp32-decode2-m16
    entry=/mimo/validation-022/full_candidate.py ;;
  rolling)
    export PYTHONPATH="/mimo/validation-022/package:$PYTHONPATH"
    export DG_MIMO_W4A8_TUNING=rolling
    entry=/mimo/validation-022/full_candidate.py ;;
  combined)
    export PYTHONPATH="/mimo/validation-022/package/v3:$PYTHONPATH"
    export DG_MIMO_W4A8_TUNING=warp32-decode2-m16-rolling-large
    entry=/mimo/validation-022/full_candidate.py ;;
  *) echo 'Unknown variant' >&2; exit 2 ;;
esac
python - <<'PY'
import subprocess
rows=subprocess.check_output(['ppu-smi','--query-ppu=index,utilization.ppu,memory.used','--format=csv,noheader,nounits'],text=True)
assert all(int(r.split(',')[1])==0 and int(r.split(',')[2])<64 for r in rows.strip().splitlines()),rows
PY
export MIMO_V3_PPU_MOE_PRECISION=w4a8
export MIMO_V3_PPU_KV_BACKEND=indexed
export MIMO_V3_PPU_HYSPARSE_RERANK_BACKEND=flashmla
export MIMO_V3_PPU_SHARED_EXPERT_OVERLAP=1
export MIMO_W4A8_REFERENCE=/mimo/validation-019/serial
export MIMO_OVERLAP_PROFILE="${MIMO022_PROFILE:-1}"
python "$entry" bench --config /mimo/validation-022/perf.json --out "$out"
