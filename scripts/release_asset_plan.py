#!/usr/bin/env python3
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

_VALIDATOR_PATH = Path(__file__).with_name("release_packages.py")
_spec = importlib.util.spec_from_file_location("release_packages", _VALIDATOR_PATH)
if _spec is None or _spec.loader is None:
    raise RuntimeError(f"could not load {_VALIDATOR_PATH}")
release_packages = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = release_packages
_spec.loader.exec_module(release_packages)

REPO_ROOT = Path(__file__).resolve().parents[1]
BASE_PROJECTS = (
    "bm25-mojo",
    "cclib-mojo",
    "croniter-mojo",
    "jsonpath-mojo",
    "jsonschema-mojo",
    "sacrebleu-mojo",
    "pydicom-mojo",
)
EXTRA_PROJECTS = ("difflib-mojo", "slugify-mojo")
NPM_ASSET_COUNT = 3


def release_plan(redistribution_approved: bool, root: Path = REPO_ROOT) -> dict[str, object]:
    extra_manifest = Path("release-extra-packages.json") if redistribution_approved else None
    manifest = release_packages.load_release_manifest(root, extra_manifest)
    projects = tuple(package.distribution for package in manifest.python_packages)
    expected = release_packages.expected_assets(manifest, (root / "version.txt").read_text(encoding="utf-8").strip())
    return {
        "extra_kernels": redistribution_approved,
        "projects": projects,
        "wheel_count": len(expected) - len(manifest.npm_asset_stems),
        "asset_count": len(expected),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--approved", required=True)
    args = parser.parse_args()
    if args.approved not in {"true", "false"}:
        parser.error("--approved must be exactly 'true' or 'false'")
    print(json.dumps(release_plan(args.approved == "true"), separators=(",", ":")))  # noqa: T201


if __name__ == "__main__":
    main()
