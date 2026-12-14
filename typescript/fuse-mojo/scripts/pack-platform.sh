#!/usr/bin/env bash
# Populate the platform package (packages/<platform>-<arch>/lib/) with the
# compiled fusemojo kernel, then repair it: vendor the Mojo runtime shared
# libraries into the package and rewrite the kernel library's load paths to
# be package-relative (@loader_path / $ORIGIN). Without this step the kernel
# library resolves its runtime dependencies through an absolute rpath into
# the build machine's pixi environment, so it only ever loads on the machine
# that built it — everywhere else the wrapper silently falls back.
#
# Run inside the repo pixi environment (`pixi run pack-fuse`).
#
# Only mojo-compiler's Apache-2.0-with-LLVM-exception runtime is vendored.
# The package includes the corresponding licenses/mojo-1.1 notices; the MAX
# metapackage and its separately licensed AsyncRT bindings are not used.
set -euo pipefail

cd "$(dirname "$0")/.."
repo_root="$(cd ../.. && pwd)"

case "$(uname -s)-$(uname -m)" in
  Darwin-arm64)  pkg_dir="packages/darwin-arm64"; lib="libfusemojo.dylib"; shim="libfusemojoshim.dylib" ;;
  Linux-x86_64)  pkg_dir="packages/linux-x64";  lib="libfusemojo.so";  shim="libfusemojoshim.so" ;;
  *) echo "error: no platform package for $(uname -s)-$(uname -m)" >&2; exit 1 ;;
esac

src="${FUSE_MOJO_NATIVE_SRC:-$repo_root/kernels/fuse/build/$lib}"
[ -f "$src" ] || { echo "error: kernel not built: $src" >&2; exit 1; }

mkdir -p "$pkg_dir/lib"
cp "$src" "$pkg_dir/lib/$lib"
shim_src="$(dirname "$src")/$shim"
[ -f "$shim_src" ] || { echo "error: shim not built: $shim_src" >&2; exit 1; }
cp "$shim_src" "$pkg_dir/lib/$shim"

case "$(uname -s)" in
  Darwin)
    # delocate-path scans the directory, copies non-system dylib dependencies
    # (the Mojo runtime from the pixi env) into it, and rewrites load paths
    # to @loader_path-relative ones.
    delocate-path -v "$pkg_dir/lib"
    # delocate may rewrite load commands; ensure the shipped IDs are redistributable
    # @rpath names and that any install_name_tool change is followed by a fresh
    # ad-hoc signature so dyld accepts the binaries.
    install_name_tool -id "@rpath/${lib}" "$pkg_dir/lib/${lib}"
    install_name_tool -id "@rpath/${shim}" "$pkg_dir/lib/${shim}"
    codesign -s - -f "$pkg_dir/lib/${lib}"
    codesign -s - -f "$pkg_dir/lib/${shim}"
    ;;
  Linux)
    # Vendor every non-system shared library the kernel needs and point its
    # rpath at $ORIGIN so it resolves them from its own directory.
    pixi_lib="$repo_root/.pixi/envs/default/lib"
    while read -r dep; do
      case "$dep" in
        "$pixi_lib"/*)
          cp "$dep" "$pkg_dir/lib/"
          ;;
      esac
    done < <(ldd "$pkg_dir/lib/$lib" | awk '/=>/ && $3 != "" { print $3 }')
    patchelf --set-rpath '$ORIGIN' "$pkg_dir/lib/$lib"
    for f in "$pkg_dir/lib"/*.so; do
      [ "$f" = "$pkg_dir/lib/$lib" ] || patchelf --set-rpath '$ORIGIN' "$f" || true
    done
    ;;
esac

mkdir -p "$pkg_dir/lib/licenses/mojo-1.1"
cp "$repo_root/licenses/mojo-1.1/LICENSE" \
  "$repo_root/licenses/mojo-1.1/NOTICE" \
  "$repo_root/licenses/mojo-1.1/Third-Party-Notices" \
  "$pkg_dir/lib/licenses/mojo-1.1/"

echo "packed $pkg_dir:"
ls -la "$pkg_dir/lib"
