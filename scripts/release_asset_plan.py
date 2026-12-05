#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json

BASE_PROJECTS = (
    "bm25-mojo",
    "cclib-mojo",
    "croniter-mojo",
    "jsonpath-mojo",
    "jsonschema-mojo",
    "sacrebleu-mojo",
)
EXTRA_PROJECTS = ("difflib-mojo", "slugify-mojo")
NPM_ASSET_COUNT = 3


def release_plan(redistribution_approved: bool) -> dict[str, object]:
    projects = BASE_PROJECTS + (EXTRA_PROJECTS if redistribution_approved else ())
    return {
        "extra_kernels": redistribution_approved,
        "projects": projects,
        "wheel_count": len(projects) * 3,
        "asset_count": len(projects) * 3 + NPM_ASSET_COUNT,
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
