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
  Linux)  auditwheel repair --plat manylinux_2_35_x86_64 "$raw" -w dist-repaired ;;
  *)      echo "no wheel repair tool for $(uname -s); shipping unrepaired wheel" >&2
          mkdir -p dist-repaired && cp "$raw" dist-repaired/ ;;
esac

rm -rf dist
mv dist-repaired dist
python "$repo_root/tests/test_pydicom_rle_packaging.py" dist/*.whl
ls -la dist/
