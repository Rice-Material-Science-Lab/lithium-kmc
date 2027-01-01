#!/usr/bin/env bash
# Re-run every Stage 5 verification harness. Exit code != 0 if anything fails.
# Usage (from repo root): bash verification/stage5/run_all.sh     (BASE defaults to d94be05 = main without these fixes)
set -u
ROOT=$(git rev-parse --show-toplevel); HERE=$ROOT/verification/stage5
WORK=$(mktemp -d); trap 'rm -rf "$WORK"' EXIT
BASE=${BASE:-d94be05}
git -C "$ROOT" show $BASE:HexagonalLKMC_v5_graphite.py > "$WORK/orig_lkmc.py"
git -C "$ROOT" show $BASE:lkmc-wasm.cpp > "$WORK/orig_wasm.cpp"
cp "$HERE"/*.py "$HERE"/*.cpp "$WORK"/
cd "$WORK" && mkdir -p out && export OUTDIR=$WORK/out
fail=0
g++ -O2 -std=c++17 -DSRC='"orig_wasm.cpp"' cpp_harness.cpp -o h_orig || fail=1
g++ -O2 -std=c++17 -DSTAGE5 -DSRC="\"$ROOT/lkmc-wasm.cpp\"" cpp_harness.cpp -o h_new || fail=1
echo "== Python harness"; python3 py_harness.py orig_lkmc.py "$ROOT/HexagonalLKMC_v5_graphite.py" | grep -E "^(PASS|FAIL|FAILURES)" || fail=1
echo "== C++ trajectory identity vs $BASE"
for c in "0 1 6000" "6 1 6000" "6 0 6000" "10 1 20000" "6 1 20000 2" "13 0 40000" "6 1 20000 0" "13 1 40000 -1"; do
  if diff -q <(./h_orig $c 2>/dev/null | grep -E '^(step|lattice)=') <(./h_new $c 2>/dev/null | grep -E '^(step|lattice)=') >/dev/null; then echo "PASS cpp identical [$c]"; else echo "FAIL cpp [$c]"; fail=1; fi
done
echo "== C++ save/load"
for c in "6 1 20000 2" "13 0 40000 -1" "0 1 3000"; do
  out=$(./h_new $c 2>/dev/null | grep -E '^(v1|v2)_restore')
  echo "$out" | grep -q "v2_restore=1 dims=1.*json_match=1 lattice_match=1 step_match=1" && echo "$out" | grep -q "v1_restore=1 dims=1.*lattice_match=1" \
    && echo "PASS cpp v1/v2 restore [$c]" || { echo "FAIL cpp restore [$c]: $out"; fail=1; }
done
echo "== C++ rejects capacity < -1"; if ./h_new 6 1 10 -5 >/dev/null 2>&1; then echo "FAIL accepted -5"; fail=1; else echo "PASS rejected -5"; fi
echo "== Python vs C++ parity"; python3 parity.py orig_lkmc.py "$ROOT/HexagonalLKMC_v5_graphite.py" || fail=1
[ -f extended.py ] && { echo "== Extended matrix"; python3 extended.py orig_lkmc.py "$ROOT/HexagonalLKMC_v5_graphite.py" || fail=1; }
echo; [ $fail = 0 ] && echo "ALL HARNESSES PASS" || echo "SOME HARNESS FAILED"; exit $fail
