from __future__ import annotations

import unittest

from scripts.release_asset_plan import BASE_PROJECTS, EXTRA_PROJECTS, release_plan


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
