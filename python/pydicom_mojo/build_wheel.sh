#!/usr/bin/env bash
# Build the pydicom-mojo platform wheel (wheel-only; no sdist), then repair it:
# vendor the Mojo runtime shared libraries into the wheel and rewrite the
# kernel library's load paths to be wheel-relative ($ORIGIN / @loader_path).
# Without this step the wheel's librlemojo resolves its runtime dependencies
# through an absolute rpath into the build machine's pixi environment, so it
# only ever loads on the machine that built it — everywhere else the wrapper
# silently falls back. dist/ contains the repaired, self-contained wheel.
#
# Run inside the repo pixi environment (`pixi run bash python/pydicom_mojo/build_wheel.sh`).
#
# Only mojo-compiler's Apache-2.0-with-LLVM-exception runtime is vendored.
# hatch_build.py includes licenses/mojo-1.1; the MAX metapackage and its
# separately licensed AsyncRT bindings are not used.
set -euo pipefail

repo_root="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$repo_root/python/pydicom_mojo"
export MACOSX_DEPLOYMENT_TARGET="${MACOSX_DEPLOYMENT_TARGET:-14.0}"
rm -rf dist dist-repaired
python -m build --wheel --no-isolation --outdir dist .
raw="$(ls dist/*.whl)"

case "$(uname -s)" in
  Darwin) delocate-wheel -v -w dist-repaired "$raw" ;;
  Linux)
    auditwheel repair --plat manylinux_2_35_x86_64 --only-plat "$raw" -w dist-repaired
    repaired="$(ls dist-repaired/*.whl)"
    python - "$repaired" <<'PY'
import json
import subprocess
import sys

wheel = sys.argv[1]
report = json.loads(subprocess.check_output(["auditwheel", "show", "--json", wheel], text=True))
if report["overall_tag"] != "manylinux_2_35_x86_64":
    raise SystemExit(f"unexpected repaired wheel platform: {report['overall_tag']}")
newer = sorted(
    symbol
    for symbols in report["versioned_symbols"].values()
    for symbol in symbols
    if symbol.startswith("GLIBC_") and tuple(map(int, symbol.removeprefix("GLIBC_").split("."))) > (2, 35)
)
if newer:
    raise SystemExit(f"wheel requires glibc symbols newer than 2.35: {newer}")
if report["external_libs"]:
    raise SystemExit(f"wheel has unvendored external libraries: {report['external_libs']}")
print("auditwheel glibc check OK: no GLIBC symbols beyond 2.35 and no external libraries")
PY
    ;;
  *)      echo "no wheel repair tool for $(uname -s); shipping unrepaired wheel" >&2
          mkdir -p dist-repaired && cp "$raw" dist-repaired/ ;;
esac

rm -rf dist
mv dist-repaired dist
python "$repo_root/tests/test_pydicom_rle_packaging.py" dist/*.whl
ls -la dist/
