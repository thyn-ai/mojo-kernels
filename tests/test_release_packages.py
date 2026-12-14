"""Tests for the manifest-driven release package and attribution checks."""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import re
import sys
import tarfile
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "release_packages.py"
spec = importlib.util.spec_from_file_location("release_packages", SCRIPT)
assert spec is not None and spec.loader is not None
release_packages = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = release_packages
spec.loader.exec_module(release_packages)


class ReleasePackagesTest(unittest.TestCase):
    def setUp(self) -> None:
        self.manifest = release_packages.load_manifest(REPO_ROOT)
        self.version = "0.2.7"
        self._tmp = tempfile.TemporaryDirectory()
        self.temp = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_manifest_covers_pydicom_and_derives_24_assets(self) -> None:
        packages = {package.distribution: package for package in self.manifest.python_packages}
        self.assertEqual(len(packages), 7)
        self.assertEqual(packages["pydicom-mojo"].directory, "pydicom_mojo")
        self.assertEqual(packages["pydicom-mojo"].pure_wheel_env, "PYDICOM_MOJO_ALLOW_PURE_WHEEL")
        expected = release_packages.expected_assets(self.manifest, self.version)
        self.assertEqual(len(expected), 24)
        self.assertEqual(len([name for name in expected if name.endswith(".whl")]), 21)
        for tag in ("any", "manylinux_2_35_x86_64", "macosx_14_0_arm64"):
            self.assertIn(f"pydicom_mojo-0.2.7-py3-none-{tag}.whl", expected)

    def test_existing_21_asset_names_are_preserved(self) -> None:
        old_manifest = release_packages.Manifest(
            self.manifest.wheel_platforms,
            tuple(package for package in self.manifest.python_packages if package.distribution != "pydicom-mojo"),
            self.manifest.npm_asset_stems,
        )
        old_assets = release_packages.expected_assets(old_manifest, self.version)
        self.assertEqual(len(old_assets), 21)
        self.assertLess(old_assets, release_packages.expected_assets(self.manifest, self.version))

    def test_repository_coverage_is_complete(self) -> None:
        self.assertEqual(release_packages.check_coverage(REPO_ROOT, self.manifest), [])

    def test_optional_manifest_adds_two_projects_and_six_assets(self) -> None:
        approved = release_packages.load_release_manifest(REPO_ROOT, Path("release-extra-packages.json"))
        self.assertEqual(len(approved.python_packages), 9)
        self.assertEqual(len(release_packages.expected_assets(approved, self.version)), 30)
        self.assertEqual(
            tuple(package.distribution for package in approved.python_packages[-2:]),
            ("difflib-mojo", "slugify-mojo"),
        )
        self.assertEqual(release_packages.check_coverage(REPO_ROOT, approved), [])

    def test_coverage_names_an_omitted_pydicom_smoke_step(self) -> None:
        workflow = (REPO_ROOT / ".github/workflows/release.yml").read_text(encoding="utf-8")
        altered = re.sub(
            r"^      - name: Smoke-test the pydicom-mojo wheel in a clean venv\n.*?(?=^      - name:)",
            "",
            workflow,
            flags=re.MULTILINE | re.DOTALL,
        )
        self.assertNotEqual(altered, workflow)
        (self.temp / ".github/workflows").mkdir(parents=True)
        (self.temp / ".github/workflows/release.yml").write_text(altered, encoding="utf-8")
        (self.temp / "RELEASING.md").write_text((REPO_ROOT / "RELEASING.md").read_text(encoding="utf-8"), encoding="utf-8")
        errors = release_packages.check_coverage(self.temp, self.manifest)
        self.assertIn("pydicom-mojo: missing step: Smoke-test the pydicom-mojo wheel in a clean venv", errors)

    def test_asset_names_refuse_missing_and_unexpected_files(self) -> None:
        assets = self.temp / "assets"
        assets.mkdir()
        expected = release_packages.expected_assets(self.manifest, self.version)
        for name in expected:
            (assets / name).touch()
        release_packages.check_asset_names(assets, self.manifest, self.version)
        (assets / "SHA256SUMS").touch()
        (assets / "SHA256SUMS.sigstore.json").touch()
        with self.assertRaisesRegex(release_packages.ReleaseError, "unexpected=.*SHA256SUMS"):
            release_packages.check_asset_names(assets, self.manifest, self.version)
        release_packages.check_asset_names(assets, self.manifest, self.version, distribution_only=True)
        (assets / "pydicom_mojo-0.2.7-py3-none-any.whl").unlink()
        (assets / "unexpected.whl").touch()
        with self.assertRaisesRegex(release_packages.ReleaseError, "missing=.*pydicom_mojo.*unexpected=.*unexpected.whl"):
            release_packages.check_asset_names(assets, self.manifest, self.version)

    def _write_wheel(self, package, tag: str, *, mojo: bool, forbidden: bool = False) -> Path:
        path = self.temp / release_packages.wheel_name(package, self.version, tag)
        metadata = (
            "Metadata-Version: 2.5\n"
            f"Name: {package.distribution}\n"
            f"Version: {self.version}\n"
        )
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr(f"{package.wheel_stem}-0.2.7.dist-info/METADATA", metadata)
            if tag != "any":
                archive.writestr(f"{package.directory}/_native/lib{package.directory}.dylib", b"kernel")
            if mojo:
                for name in release_packages.MOJO_LICENSE_FILES:
                    archive.writestr(
                        f"{package.directory}/_licenses/mojo-1.1/{name}",
                        (REPO_ROOT / release_packages.MOJO_LICENSE_DIR / name).read_bytes(),
                    )
            if forbidden:
                archive.writestr(f"{package.directory}/.dylibs/{release_packages.FORBIDDEN_RUNTIME}.dylib", b"no")
        return path

    def test_native_and_pure_wheel_attribution(self) -> None:
        package = self.manifest.python_packages[0]
        native = self._write_wheel(package, "macosx_14_0_arm64", mojo=True)
        pure = self._write_wheel(package, "any", mojo=False)
        release_packages.check_wheel(REPO_ROOT, package, native, self.version)
        release_packages.check_wheel(REPO_ROOT, package, pure, self.version)
        missing = self._write_wheel(package, "macosx_14_0_arm64", mojo=False)
        with self.assertRaisesRegex(release_packages.ReleaseError, "missing Mojo attribution"):
            release_packages.check_wheel(REPO_ROOT, package, missing, self.version)

    def test_pure_wheel_rejects_native_attribution_and_forbidden_runtime(self) -> None:
        package = self.manifest.python_packages[0]
        pure = self._write_wheel(package, "any", mojo=True)
        with self.assertRaisesRegex(release_packages.ReleaseError, "pure wheel contains native files"):
            release_packages.check_wheel(REPO_ROOT, package, pure, self.version)
        native = self._write_wheel(package, "macosx_14_0_arm64", mojo=True, forbidden=True)
        with self.assertRaisesRegex(release_packages.ReleaseError, "forbidden proprietary runtime"):
            release_packages.check_wheel(REPO_ROOT, package, native, self.version)

    def test_linux_report_accepts_compatible_tags_and_ignores_private_symbols(self) -> None:
        for tag in ("manylinux1_x86_64", "manylinux2010_x86_64", "manylinux2014_x86_64", "manylinux_2_17_x86_64", "manylinux_2_35_x86_64"):
            with self.subTest(tag=tag):
                report = {
                    "overall_tag": tag,
                    "versioned_symbols": {"libc.so.6": ["GLIBC_2.2.5", "GLIBC_2.34", "GLIBC_PRIVATE"]},
                    "external_libs": {},
                }
                release_packages.check_linux_wheel_report(report)

    def test_linux_report_rejects_newer_platforms_symbols_and_external_libraries(self) -> None:
        cases = (
            ({"overall_tag": "manylinux_2_36_x86_64", "versioned_symbols": {}, "external_libs": {}}, "exceeds the glibc"),
            ({"overall_tag": "manylinux_2_35_x86_64", "versioned_symbols": {"libc.so.6": ["GLIBC_2.36"]}, "external_libs": {}}, "symbols newer"),
            ({"overall_tag": "manylinux_2_35_x86_64", "versioned_symbols": {}, "external_libs": {"libbad.so": {}}}, "unvendored external"),
            ({"overall_tag": "not-a-tag", "versioned_symbols": {}, "external_libs": {}}, "unrecognized Linux wheel platform"),
        )
        for report, message in cases:
            with self.subTest(message=message):
                with self.assertRaisesRegex(release_packages.ReleaseError, message):
                    release_packages.check_linux_wheel_report(report)

    def test_linux_wheel_cli_captures_stdout_and_stderr_separately(self) -> None:
        report = {"overall_tag": "manylinux_2_35_x86_64", "versioned_symbols": {}, "external_libs": {}}
        completed = release_packages.subprocess.CompletedProcess(["auditwheel"], 0, stdout=json.dumps(report), stderr="INFO")
        with mock.patch.object(release_packages.subprocess, "run", return_value=completed) as run:
            release_packages.check_linux_wheel(Path("example.whl"))
        self.assertIs(run.call_args.kwargs["capture_output"], True)
        error = release_packages.subprocess.CalledProcessError(1, ["auditwheel"], output="", stderr="invalid wheel")
        with mock.patch.object(release_packages.subprocess, "run", side_effect=error):
            with self.assertRaisesRegex(release_packages.ReleaseError, "invalid wheel"):
                release_packages.check_linux_wheel(Path("broken.whl"))
        with mock.patch.object(release_packages, "check_linux_wheel"):
            self.assertEqual(release_packages.main(["check-linux-wheel", "example.whl"]), 0)

    def test_npm_platform_attribution(self) -> None:
        tarball = self.temp / "thyn-ai-fuse-mojo-darwin-arm64-0.2.7.tgz"
        with tarfile.open(tarball, "w:gz") as archive:
            for name in release_packages.MOJO_LICENSE_FILES:
                data = (REPO_ROOT / release_packages.MOJO_LICENSE_DIR / name).read_bytes()
                info = tarfile.TarInfo(f"package/lib/licenses/mojo-1.1/{name}")
                info.size = len(data)
                archive.addfile(info, io.BytesIO(data))
        release_packages.check_npm_attribution(REPO_ROOT, tarball)
        with tarfile.open(tarball, "w:gz") as archive:
            info = tarfile.TarInfo(f"package/lib/{release_packages.FORBIDDEN_RUNTIME}.dylib")
            info.size = 1
            archive.addfile(info, io.BytesIO(b"x"))
        with self.assertRaisesRegex(release_packages.ReleaseError, "forbidden proprietary runtime"):
            release_packages.check_npm_attribution(REPO_ROOT, tarball)

    def test_upstream_legal_files_are_pinned(self) -> None:
        expected = {
            "LICENSE": "077ecef8fc610215df3319c555c2fa1b4d28df60ee67a72946b9338cbc90a8a0",
            "Third-Party-Notices": "3d178e4fc82279b8f943c2e76500fb494eeaabc1fbe66e7f457ed309b2aeba2c",
        }
        for name, digest in expected.items():
            data = (REPO_ROOT / release_packages.MOJO_LICENSE_DIR / name).read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(), digest)

    def test_every_native_hook_and_fuse_pack_includes_mojo_notices(self) -> None:
        approved = release_packages.load_release_manifest(REPO_ROOT, Path("release-extra-packages.json"))
        for package in approved.python_packages:
            hook = (REPO_ROOT / package.project_dir / "hatch_build.py").read_text(encoding="utf-8")
            self.assertIn(f"{package.directory}/_licenses/mojo-1.1/", hook)
            for name in release_packages.MOJO_LICENSE_FILES:
                self.assertIn(f'"{name}"', hook)
        fuse = (REPO_ROOT / "typescript/fuse-mojo/scripts/pack-platform.sh").read_text(encoding="utf-8")
        for name in release_packages.MOJO_LICENSE_FILES:
            self.assertIn(f"licenses/mojo-1.1/{name}", fuse)


if __name__ == "__main__":
    unittest.main()
