#!/usr/bin/env python3
"""Fail if the WASM build configuration has drifted.

Checks, in order:
  1. scripts/build-wasm.sh contains exactly one em++ command.
  2. The "Build:" em++ command in the lkmc-wasm.cpp header comment is
     byte-for-byte the same as the one in scripts/build-wasm.sh.
  3. EXPORTED_FUNCTIONS has no duplicates.
  4. EXPORTED_FUNCTIONS == {"_" + every EMSCRIPTEN_KEEPALIVE function} | {_malloc, _free}.
     (KEEPALIVE alone already exports a symbol, so a missing entry is not a
     runtime break -- but it is exactly the silent drift this check exists to catch.)
  5. The CI workflow builds via scripts/build-wasm.sh and does not carry its
     own inline em++ command (which is how the copies diverged before).

Standard library only. Usage: python3 scripts/check_wasm_build_config.py [repo_root]
Exit status 0 = consistent, 1 = drift found.
"""
from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

ALWAYS_EXPORTED = {"_malloc", "_free"}
WORKFLOW = Path(".github/workflows/push-to-other-repo.yml")


def em_commands(text: str, prefix: str = r"\s*") -> list[str]:
    return [m.group(1).strip() for m in re.finditer(rf"^{prefix}(em\+\+ .+)$", text, re.M)]


def exported_functions(cmd: str) -> list[str]:
    m = re.search(r"-sEXPORTED_FUNCTIONS=\"(\[[^\]]*\])\"", cmd)
    if not m:
        raise ValueError("no -sEXPORTED_FUNCTIONS=\"[...]\" in em++ command")
    return list(ast.literal_eval(m.group(1)))


def keepalive_functions(cpp: str) -> list[str]:
    # EMSCRIPTEN_KEEPALIVE followed (possibly on the next line) by a C declaration;
    # take the identifier immediately before the first "(".
    return [m.group(2) for m in re.finditer(r"EMSCRIPTEN_KEEPALIVE\s+([^;{(]*?)\b([A-Za-z_]\w*)\s*\(", cpp)]


def main(root: Path) -> int:
    errors: list[str] = []
    script = (root / "scripts/build-wasm.sh").read_text()
    cpp = (root / "lkmc-wasm.cpp").read_text()
    workflow = (root / WORKFLOW).read_text()

    script_cmds = em_commands(script)
    if len(script_cmds) != 1:
        errors.append(f"scripts/build-wasm.sh: expected 1 em++ command, found {len(script_cmds)}")
        return report(errors)
    canonical = script_cmds[0]

    header_cmds = em_commands(cpp, prefix=r"\s*\*\s*")
    if len(header_cmds) != 1:
        errors.append(f"lkmc-wasm.cpp header: expected 1 em++ line, found {len(header_cmds)}")
    elif header_cmds[0] != canonical:
        errors.append(
            "lkmc-wasm.cpp header em++ command differs from scripts/build-wasm.sh\n"
            f"    header: {header_cmds[0]}\n    script: {canonical}"
        )

    exports = exported_functions(canonical)
    dupes = sorted({e for e in exports if exports.count(e) > 1})
    if dupes:
        errors.append(f"EXPORTED_FUNCTIONS has duplicates: {dupes}")

    keepalive = keepalive_functions(cpp)
    expected = {"_" + n for n in keepalive} | ALWAYS_EXPORTED
    missing = sorted(expected - set(exports))
    extra = sorted(set(exports) - expected)
    if missing:
        errors.append(f"EMSCRIPTEN_KEEPALIVE functions missing from EXPORTED_FUNCTIONS: {missing}")
    if extra:
        errors.append(f"EXPORTED_FUNCTIONS entries with no EMSCRIPTEN_KEEPALIVE definition: {extra}")

    # Any em++ invocation in the workflow (block scalar or one-line `run: em++ ...`),
    # ignoring YAML comment lines.
    inline = [ln for ln in workflow.splitlines()
              if not ln.lstrip().startswith("#") and re.search(r"(^|[\s:;&|(])em\+\+\s", ln)]
    if inline:
        errors.append(f"{WORKFLOW} has an inline em++ command; it must call scripts/build-wasm.sh")
    if "scripts/build-wasm.sh" not in workflow:
        errors.append(f"{WORKFLOW} does not call scripts/build-wasm.sh")

    if not errors:
        print(f"OK: {len(exports)} exports ({len(keepalive)} KEEPALIVE + malloc/free); "
              "header, build script and workflow agree.")
    return report(errors)


def report(errors: list[str]) -> int:
    for e in errors:
        print(f"DRIFT: {e}", file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")))
