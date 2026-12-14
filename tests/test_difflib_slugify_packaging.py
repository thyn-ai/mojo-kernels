"""Regression tests for optional release manifests and native attribution hooks."""

from __future__ import annotations

import importlib.util
import os
import sys
import tempfile
import types
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "release_packages.py"
spec = importlib.util.spec_from_file_location("release_packages", SCRIPT)
assert spec is not None and spec.loader is not None
release_packages = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = release_packages
spec.loader.exec_module(release_packages)


def load_hook(directory: str):
    path = REPO_ROOT / "python" / directory / "hatch_build.py"
    hook_spec = importlib.util.spec_from_file_location(f"{directory}_hatch_build", path)
    assert hook_spec is not None and hook_spec.loader is not None
    module = importlib.util.module_from_spec(hook_spec)
    interface = types.ModuleType("hatchling.builders.hooks.plugin.interface")

    class BuildHookInterface:
        def __init__(self, root: str, **kwargs) -> None:
            self.root = root

    interface.BuildHookInterface = BuildHookInterface
    tags = types.ModuleType("packaging.tags")
    tags.sys_tags = lambda: []
    dependencies = {
        name: types.ModuleType(name)
        for name in (
            "hatchling",
            "hatchling.builders",
            "hatchling.builders.hooks",
            "hatchling.builders.hooks.plugin",
            "packaging",
        )
    }
    dependencies.update({"hatchling.builders.hooks.plugin.interface": interface, "packaging.tags": tags})
    with mock.patch.dict(sys.modules, dependencies):
        hook_spec.loader.exec_module(module)
    return module


class OptionalPackagingTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.temp = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_cross_manifest_duplicate_package_fields_are_rejected(self) -> None:
        manifest = release_packages.load_manifest(REPO_ROOT)
        first, second = manifest.python_packages[:2]
        for field in ("distribution", "directory", "wheel_stem", "pure_wheel_env", "native_disabled_env"):
            with self.subTest(field=field):
                duplicate = replace(second, **{field: getattr(first, field)})
                base = release_packages.Manifest(manifest.wheel_platforms, (first,), manifest.npm_asset_stems)
                extra = release_packages.Manifest(manifest.wheel_platforms, (duplicate,), manifest.npm_asset_stems)
                with mock.patch.object(release_packages, "load_manifest", side_effect=[base, extra]):
                    with self.assertRaisesRegex(release_packages.ReleaseError, f"duplicate {field}"):
                        release_packages.load_release_manifest(REPO_ROOT, Path("release-extra-packages.json"))

    def test_native_hooks_check_license_files_before_including_them(self) -> None:
        cases = {
            "difflib_mojo": ("DIFFLIB_MOJO_NATIVE_SRC", "DIFFLIB_MOJO_ALLOW_PURE_WHEEL"),
            "slugify_mojo": ("SLUGIFY_MOJO_NATIVE_SRC", "SLUGIFY_MOJO_ALLOW_PURE_WHEEL"),
        }
        for directory, (native_env, pure_env) in cases.items():
            with self.subTest(directory=directory):
                case_root = self.temp / directory
                native = case_root / "native.so"
                native.parent.mkdir(parents=True)
                native.touch()
                licenses = case_root / "licenses" / "mojo-1.1"
                licenses.mkdir(parents=True)
                for name in release_packages.MOJO_LICENSE_FILES:
                    if name != "NOTICE":
                        (licenses / name).touch()
                hook = load_hook(directory).CustomBuildHook(
                    root=str(case_root / "python" / "package"),
                    config={},
                    build_config={},
                    metadata={},
                    directory=str(case_root),
                    target_name="wheel",
                )
                environment = {native_env: str(native), pure_env: "0"}
                with mock.patch.dict(os.environ, environment):
                    with self.assertRaisesRegex(FileNotFoundError, "Modular redistribution notice missing"):
                        hook.initialize("1.0", {})
                    (licenses / "NOTICE").touch()
                    build_data = {}
                    hook.initialize("1.0", build_data)
                self.assertEqual(len(build_data["force_include"]), 4)


if __name__ == "__main__":
    unittest.main()
