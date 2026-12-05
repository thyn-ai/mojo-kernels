#!/usr/bin/env bash
# Compile the pydicom-rle Mojo kernel into a shared library (macOS .dylib / Linux .so).
# Run inside the repo pixi environment (`pixi run bash kernels/pydicom-rle/build.sh`).
set -euo pipefail

cd "$(dirname "$0")"
mkdir -p build

case "$(uname -s)" in
  Darwin)
    lib="librlemojo.dylib"
    # macOS floor for the released wheels (matches the pixi platform pin).
    # If the library ever fails to load on an older system, the wrapper's
    # pure-Python fallback engages, so this only widens compatibility.
    export MACOSX_DEPLOYMENT_TARGET="${MACOSX_DEPLOYMENT_TARGET:-14.0}"
    target_cpu="apple-m1"
    ;;
  Linux)
    lib="librlemojo.so"
    target_cpu="x86-64-v3"
    ;;
  *)
    echo "error: no Mojo toolchain for $(uname -s); the Python wrapper will use its fallback" >&2
    exit 1
    ;;
esac

mojo build \
  --target-cpu "${target_cpu}" \
  --emit shared-lib \
  -o "build/${lib}" \
  src/rlemojo.mojo
if [ "$(uname -s)" = "Linux" ]; then
  bash ../../scripts/check_x86_64_baseline.sh "build/${lib}"
fi
echo "built kernels/pydicom-rle/build/${lib}"
