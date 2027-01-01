#!/usr/bin/env bash
# Compare freshly built WASM (public/ in this repo) against what a lithium-website
# checkout serves. Fails (exit 1) on any hash difference.
#
# Usage: scripts/check-website-drift.sh <path-to-lithium-website-checkout> [build-dir]
#   build-dir defaults to ./public (output of scripts/build-wasm.sh)
#
# Only meaningful when the build used the pinned Emscripten (3.1.74): builds are
# byte-reproducible at a fixed toolchain, so any difference is real drift.
set -euo pipefail

site="${1:?usage: $0 <lithium-website-checkout> [build-dir]}"
build="${2:-public}"
status=0

for f in lkmc-wasm.js lkmc-wasm.wasm; do
  built="$(sha256sum "$build/$f" | cut -d' ' -f1)"
  if [[ ! -f "$site/public/$f" ]]; then
    echo "::error title=WASM drift::$f is missing from the website's public/"
    status=1
    continue
  fi
  served="$(sha256sum "$site/public/$f" | cut -d' ' -f1)"
  if [[ "$built" == "$served" ]]; then
    echo "match  $f  $built"
  else
    echo "::error title=WASM drift::$f differs: lithium-kmc main builds ${built}, website serves ${served}"
    status=1
  fi
done

if [[ -f "$site/public/lkmc-wasm.build.json" ]]; then
  echo "website provenance: $(tr -d '\n ' < "$site/public/lkmc-wasm.build.json")"
else
  echo "::notice title=WASM provenance::website has no public/lkmc-wasm.build.json yet"
fi

exit "$status"
