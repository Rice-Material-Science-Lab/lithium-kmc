#!/usr/bin/env bash
# Canonical WASM build for lithium-kmc.
#
# This script is the single source of truth for how lkmc-wasm.cpp is compiled.
# CI (.github/workflows/push-to-other-repo.yml) runs it, and the "Build:" line in
# the lkmc-wasm.cpp header comment must match the em++ line below exactly --
# scripts/check_wasm_build_config.py enforces that, and also enforces that
# EXPORTED_FUNCTIONS lists exactly the EMSCRIPTEN_KEEPALIVE functions plus
# _malloc/_free.
#
# Expected toolchain: Emscripten 3.1.74 (pinned in CI). A different version will
# produce different bytes, so hash comparisons are only meaningful at 3.1.74.
#
# Usage: scripts/build-wasm.sh            (from anywhere; builds in the repo root)
# Output: public/lkmc-wasm.js, public/lkmc-wasm.wasm
# (The provenance record public/lkmc-wasm.build.json is written by CI.)
set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p public

em++ lkmc-wasm.cpp -o public/lkmc-wasm.js -O3 -std=c++17 -fexceptions -sINITIAL_MEMORY=268435456 -sALLOW_MEMORY_GROWTH=1 -sEXPORT_ES6=1 -sMODULARIZE=1 -sEXPORTED_FUNCTIONS="['_set_params','_update_simulation_params','_init_simulation','_mark_carbon','_unmark_carbon','_finalize_carbon_placement','_add_graphite_lattice','_run_steps','_get_lattice_data','_get_width','_get_stats_json','_get_stats_json_len','_get_intercalation_json','_get_intercalation_json_len','_get_height','_get_lattice','_get_lattice_size','_get_fill','_get_passivated','_get_step','_get_time','_get_wall_time','_play','_pause','_stop','_step_once','_playback_tick','_set_batch_size','_set_stats_interval','_get_stats_interval','_get_playback_state','_get_terminated','_get_cell_coordination','_get_snapshot_count','_get_snapshot_step','_get_snapshot_lattice','_save_state','_get_save_state_len','_load_state','_peek_state_dimensions','_run_batch_begin','_run_batch_single','_run_batch_end','_run_batch','_get_batch_json','_cleanup_simulation','_force_update_frontend','_malloc','_free']" -sEXPORTED_RUNTIME_METHODS="['ccall','cwrap','HEAP8','HEAPU8','HEAP32','HEAPF64','wasmMemory']" -sALLOW_TABLE_GROWTH=1

echo "Built with $(em++ --version | head -n1)"
sha256sum public/lkmc-wasm.js public/lkmc-wasm.wasm
