from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT = REPO_ROOT / "scripts" / "release_asset_plan.py"
spec = importlib.util.spec_from_file_location("release_asset_plan", SCRIPT)
if spec is None or spec.loader is None:
    raise RuntimeError(f"could not load {SCRIPT}")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
BASE_PROJECTS = module.BASE_PROJECTS
EXTRA_PROJECTS = module.EXTRA_PROJECTS
release_plan = module.release_plan


class ReleaseAssetPlanTest(unittest.TestCase):
    def test_default_release_is_unchanged(self) -> None:
        plan = release_plan(redistribution_approved=False)
        self.assertFalse(plan["extra_kernels"])
        self.assertEqual(plan["projects"], BASE_PROJECTS)
        self.assertEqual(plan["wheel_count"], 18)
        self.assertEqual(plan["asset_count"], 21)

    def test_approved_release_adds_both_native_kernel_projects(self) -> None:
        plan = release_plan(redistribution_approved=True)
        self.assertTrue(plan["extra_kernels"])
        self.assertEqual(plan["projects"], BASE_PROJECTS + EXTRA_PROJECTS)
        self.assertEqual(plan["projects"][-2:], ("difflib-mojo", "slugify-mojo"))
        self.assertEqual(plan["wheel_count"], 24)
        self.assertEqual(plan["asset_count"], 27)


if __name__ == "__main__":
    unittest.main()
