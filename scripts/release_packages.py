#!/usr/bin/env python3
"""Validate and operate the manifest-driven release package set.

Standard library only. The manifest is the release opt-in: adding a package to
it makes the fallback, asset-selection, asset-count and PyPI-staging paths
include that package. check-coverage also requires the package's native build,
differential suite, wheel build, clean smoke test, documentation and publish
step in release.yml / RELEASING.md.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tomllib
import zipfile
from dataclasses import dataclass
from email.parser import Parser
from pathlib import Path, PurePosixPath

MOJO_LICENSE_DIR = Path("licenses/mojo-1.1")
MOJO_LICENSE_FILES = ("LICENSE", "NOTICE", "Third-Party-Notices")
FORBIDDEN_RUNTIME = "libAsyncRTMojoBindings"
PACKAGE_FIELDS = (
    "distribution",
    "directory",
    "wheel_stem",
    "pure_wheel_env",
    "native_disabled_env",
    "build_command",
    "test_command",
)


class ReleaseError(ValueError):
    pass


@dataclass(frozen=True)
class Package:
    distribution: str
    directory: str
    wheel_stem: str
    pure_wheel_env: str
    native_disabled_env: str
    build_command: str
    test_command: str

    @property
    def project_dir(self) -> Path:
        return Path("python") / self.directory


@dataclass(frozen=True)
class Manifest:
    wheel_platforms: dict[str, str]
    python_packages: tuple[Package, ...]
    npm_asset_stems: tuple[str, ...]


def _required_string(data: dict, key: str, context: str) -> str:
    value = data.get(key)
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ReleaseError(f"{context}.{key} must be a non-empty, trimmed string")
    return value


def load_manifest(root: Path, manifest_name: str = "release-packages.json") -> Manifest:
    path = root / manifest_name
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema_version") != 1:
        raise ReleaseError(f"{path}: schema_version must be 1")
    platforms = data.get("wheel_platforms")
    if not isinstance(platforms, dict) or set(platforms) != {"Linux", "macOS"}:
        raise ReleaseError("wheel_platforms must define exactly Linux and macOS")
    for runner_os, tag in platforms.items():
        if not isinstance(tag, str) or not re.fullmatch(r"[a-z0-9_]+", tag):
            raise ReleaseError(f"wheel_platforms.{runner_os} is not a valid wheel platform tag")

    raw_packages = data.get("python_packages")
    if not isinstance(raw_packages, list) or not raw_packages:
        raise ReleaseError("python_packages must be a non-empty list")
    packages = []
    for index, raw in enumerate(raw_packages):
        if not isinstance(raw, dict) or set(raw) != set(PACKAGE_FIELDS):
            raise ReleaseError(f"python_packages[{index}] must define exactly {', '.join(PACKAGE_FIELDS)}")
        values = {key: _required_string(raw, key, f"python_packages[{index}]") for key in PACKAGE_FIELDS}
        if not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", values["distribution"]):
            raise ReleaseError(f"invalid distribution: {values['distribution']}")
        if not re.fullmatch(r"[a-z][a-z0-9_]*", values["directory"]):
            raise ReleaseError(f"invalid package directory: {values['directory']}")
        if not re.fullmatch(r"[a-z][a-z0-9_]*", values["wheel_stem"]):
            raise ReleaseError(f"invalid wheel stem: {values['wheel_stem']}")
        for key in ("pure_wheel_env", "native_disabled_env"):
            if not re.fullmatch(r"[A-Z][A-Z0-9_]*", values[key]):
                raise ReleaseError(f"invalid environment variable: {values[key]}")
        package = Package(**values)
        pyproject_path = root / package.project_dir / "pyproject.toml"
        pyproject = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
        if pyproject["project"]["name"] != package.distribution:
            raise ReleaseError(f"{pyproject_path}: project.name does not match {package.distribution}")
        packages.append(package)

    for field in ("distribution", "directory", "wheel_stem", "pure_wheel_env", "native_disabled_env"):
        values = [getattr(package, field) for package in packages]
        if len(values) != len(set(values)):
            raise ReleaseError(f"python_packages contains a duplicate {field}")
    npm_stems = data.get("npm_asset_stems")
    if not isinstance(npm_stems, list) or not npm_stems:
        raise ReleaseError("npm_asset_stems must be a non-empty list")
    for index, stem in enumerate(npm_stems):
        if not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", stem):
            raise ReleaseError(f"npm_asset_stems[{index}] is invalid: {stem!r}")
    if len(npm_stems) != len(set(npm_stems)):
        raise ReleaseError("npm_asset_stems contains a duplicate")
    return Manifest(platforms, tuple(packages), tuple(npm_stems))


def load_release_manifest(root: Path, extra_manifest: Path | None = None) -> Manifest:
    manifest = load_manifest(root)
    if extra_manifest is None:
        return manifest
    extra = load_manifest(root, str(extra_manifest))
    if manifest.wheel_platforms != extra.wheel_platforms or manifest.npm_asset_stems != extra.npm_asset_stems:
        raise ReleaseError("extra release manifest platforms and npm assets must match the base manifest")
    packages = manifest.python_packages + extra.python_packages
    for field in ("distribution", "directory", "wheel_stem", "pure_wheel_env", "native_disabled_env"):
        values = [getattr(package, field) for package in packages]
        if len(values) != len(set(values)):
            raise ReleaseError(f"base and extra release manifests contain a duplicate {field}")
    return Manifest(manifest.wheel_platforms, packages, manifest.npm_asset_stems)


def wheel_name(package: Package, version: str, platform_tag: str) -> str:
    return f"{package.wheel_stem}-{version}-py3-none-{platform_tag}.whl"


def expected_assets(manifest: Manifest, version: str) -> set[str]:
    if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+[A-Za-z0-9.+-]*", version):
        raise ReleaseError(f"invalid release version: {version!r}")
    wheels = {
        wheel_name(package, version, tag)
        for package in manifest.python_packages
        for tag in (*manifest.wheel_platforms.values(), "any")
    }
    tarballs = {f"{stem}-{version}.tgz" for stem in manifest.npm_asset_stems}
    return wheels | tarballs


def check_asset_names(asset_dir: Path, manifest: Manifest, version: str, *, distribution_only: bool = False) -> None:
    expected = expected_assets(manifest, version)
    actual = {
        path.name
        for path in asset_dir.iterdir()
        if path.is_file() and (not distribution_only or path.suffix in {".whl", ".tgz"})
    }
    missing = sorted(expected - actual)
    unexpected = sorted(actual - expected)
    if missing or unexpected:
        raise ReleaseError(
            f"asset set mismatch for {version}: missing={missing or 'none'}; "
            f"unexpected={unexpected or 'none'}; expected={len(expected)} actual={len(actual)}"
        )


def _declared_license_files(pyproject: dict) -> list[str]:
    wheel = pyproject.get("tool", {}).get("hatch", {}).get("build", {}).get("targets", {}).get("wheel", {})
    configured = wheel.get("license-files", [])
    if isinstance(configured, str):
        configured = [configured]
    if not isinstance(configured, list) or not all(isinstance(item, str) for item in configured):
        raise ReleaseError("tool.hatch.build.targets.wheel.license-files must be a string or string list")
    return configured


def check_wheel(root: Path, package: Package, wheel_path: Path, version: str) -> None:
    pyproject = tomllib.loads((root / package.project_dir / "pyproject.toml").read_text(encoding="utf-8"))
    with zipfile.ZipFile(wheel_path) as archive:
        names = set(archive.namelist())
        if any(FORBIDDEN_RUNTIME in name for name in names):
            raise ReleaseError(f"{wheel_path.name}: contains forbidden proprietary runtime {FORBIDDEN_RUNTIME}")
        metadata_paths = [name for name in names if name.endswith(".dist-info/METADATA")]
        if len(metadata_paths) != 1:
            raise ReleaseError(f"{wheel_path.name}: expected one dist-info/METADATA, found {metadata_paths}")
        metadata_path = metadata_paths[0]
        metadata = Parser().parsestr(archive.read(metadata_path).decode("utf-8"))
        if (metadata["Name"], metadata["Version"]) != (package.distribution, version):
            raise ReleaseError(f"{wheel_path.name}: metadata is {metadata['Name']} {metadata['Version']}")
        dist_info = PurePosixPath(metadata_path).parent
        declared_licenses = metadata.get_all("License-File", failobj=[])
        for license_file in _declared_license_files(pyproject):
            relative = PurePosixPath(license_file)
            if relative.is_absolute() or ".." in relative.parts:
                raise ReleaseError(f"{package.distribution}: unsafe license-files entry {license_file}")
            archive_path = str(dist_info / "licenses" / relative)
            if license_file not in declared_licenses or archive_path not in names:
                raise ReleaseError(f"{wheel_path.name}: missing declared license {license_file}")
            if archive.read(archive_path) != (root / package.project_dir / relative).read_bytes():
                raise ReleaseError(f"{wheel_path.name}: license bytes differ for {license_file}")

        native = not wheel_path.name.endswith("-py3-none-any.whl")
        mojo_paths = [f"{package.directory}/_licenses/mojo-1.1/{name}" for name in MOJO_LICENSE_FILES]
        if native:
            for archive_path, source_name in zip(mojo_paths, MOJO_LICENSE_FILES, strict=True):
                if archive_path not in names:
                    raise ReleaseError(f"{wheel_path.name}: missing Mojo attribution {archive_path}")
                if archive.read(archive_path) != (root / MOJO_LICENSE_DIR / source_name).read_bytes():
                    raise ReleaseError(f"{wheel_path.name}: Mojo attribution differs for {source_name}")
            if not any(name.startswith(f"{package.directory}/_native/") and name.endswith((".so", ".dylib")) for name in names):
                raise ReleaseError(f"{wheel_path.name}: native wheel has no packaged kernel")
        else:
            native_files = [name for name in names if name.endswith((".so", ".dylib", ".dll"))]
            if native_files or any(path in names for path in mojo_paths):
                raise ReleaseError(f"{wheel_path.name}: pure wheel contains native files: {native_files}")


def check_linux_wheel_report(report: dict, maximum_glibc: tuple[int, int] = (2, 35)) -> None:
    overall_tag = report.get("overall_tag")
    legacy_glibc = {
        "manylinux1_x86_64": (2, 5),
        "manylinux2010_x86_64": (2, 12),
        "manylinux2014_x86_64": (2, 17),
    }
    match = re.fullmatch(r"manylinux_(\d+)_(\d+)_x86_64", overall_tag or "")
    if match:
        overall_glibc = (int(match.group(1)), int(match.group(2)))
    elif overall_tag in legacy_glibc:
        overall_glibc = legacy_glibc[overall_tag]
    else:
        raise ReleaseError(f"unrecognized Linux wheel platform tag: {overall_tag!r}")
    if overall_glibc > maximum_glibc:
        raise ReleaseError(f"wheel platform {overall_tag} exceeds the glibc {maximum_glibc[0]}.{maximum_glibc[1]} floor")

    newer = set()
    for symbols in report.get("versioned_symbols", {}).values():
        for symbol in symbols:
            if not symbol.startswith("GLIBC_"):
                continue
            parts = symbol.removeprefix("GLIBC_").split(".")
            if not all(part.isdigit() for part in parts):
                continue
            if tuple(map(int, parts)) > maximum_glibc:
                newer.add(symbol)
    if newer:
        raise ReleaseError(f"wheel requires glibc symbols newer than {maximum_glibc[0]}.{maximum_glibc[1]}: {sorted(newer)}")
    if report.get("external_libs"):
        raise ReleaseError(f"wheel has unvendored external libraries: {report['external_libs']}")


def check_linux_wheel(wheel_path: Path) -> None:
    try:
        completed = subprocess.run(
            ["auditwheel", "show", "--json", str(wheel_path)],
            check=True,
            capture_output=True,
            text=True,
        )
        report = json.loads(completed.stdout)
    except subprocess.CalledProcessError as error:
        details = error.stderr or error.output or "unknown auditwheel error"
        raise ReleaseError(f"auditwheel show failed for {wheel_path}: {details}") from error
    check_linux_wheel_report(report)
    print(f"auditwheel platform check OK: {wheel_path.name} (glibc <= 2.35, no external libraries)")


def check_npm_attribution(root: Path, tarball_path: Path) -> None:
    with tarfile.open(tarball_path, "r:gz") as archive:
        members = {member.name: member for member in archive.getmembers() if member.isfile()}
        if any(FORBIDDEN_RUNTIME in name for name in members):
            raise ReleaseError(f"{tarball_path.name}: contains forbidden proprietary runtime {FORBIDDEN_RUNTIME}")
        if "darwin-arm64" not in tarball_path.name and "linux-x64" not in tarball_path.name:
            return
        for source_name in MOJO_LICENSE_FILES:
            suffix = f"/lib/licenses/mojo-1.1/{source_name}"
            matches = [name for name in members if name.endswith(suffix)]
            if len(matches) != 1:
                raise ReleaseError(f"{tarball_path.name}: expected one Mojo attribution file ending {suffix}")
            extracted = archive.extractfile(members[matches[0]])
            if extracted is None or extracted.read() != (root / MOJO_LICENSE_DIR / source_name).read_bytes():
                raise ReleaseError(f"{tarball_path.name}: Mojo attribution differs for {source_name}")


def check_assets(root: Path, asset_dir: Path, manifest: Manifest, version: str, *, distribution_only: bool = False) -> None:
    check_asset_names(asset_dir, manifest, version, distribution_only=distribution_only)
    for package in manifest.python_packages:
        for tag in (*manifest.wheel_platforms.values(), "any"):
            check_wheel(root, package, asset_dir / wheel_name(package, version, tag), version)
    for stem in manifest.npm_asset_stems:
        check_npm_attribution(root, asset_dir / f"{stem}-{version}.tgz")


def _step_block(workflow: str, name: str) -> str | None:
    blocks = re.split(r"(?=^      - name:)", workflow, flags=re.MULTILINE)
    matches = [block for block in blocks if block.startswith(f"      - name: {name}\n")]
    if len(matches) > 1:
        raise ReleaseError(f"release.yml has duplicate step: {name}")
    return matches[0] if matches else None


def check_coverage(root: Path, manifest: Manifest) -> list[str]:
    workflow = (root / ".github/workflows/release.yml").read_text(encoding="utf-8")
    releasing = (root / "RELEASING.md").read_text(encoding="utf-8")
    workflow_lines = {line.strip() for line in workflow.splitlines()}
    errors = []
    for command in ("fallback", "select-assets", "check-assets", "stage-pypi"):
        if not any(f"scripts/release_packages.py {command}" in line for line in workflow_lines):
            errors.append(f"release.yml does not call release_packages.py {command}")
    for package in manifest.python_packages:
        for kind, command in (("build", package.build_command), ("test", package.test_command)):
            if command not in workflow_lines and f"run: {command}" not in workflow_lines:
                errors.append(f"{package.distribution}: missing exact {kind} command: {command}")
        wheel_command = f"pixi run bash python/{package.directory}/build_wheel.sh"
        if wheel_command not in workflow_lines:
            errors.append(f"{package.distribution}: missing wheel command: {wheel_command}")
        smoke_name = f"Smoke-test the {package.distribution} wheel in a clean venv"
        smoke = _step_block(workflow, smoke_name)
        if smoke is None:
            errors.append(f"{package.distribution}: missing step: {smoke_name}")
        else:
            for needle in (
                f"pip install --quiet python/{package.directory}/dist/*.whl",
                package.native_disabled_env,
                "backend_info()",
                ".pixi-hidden",
            ):
                if needle not in smoke:
                    errors.append(f"{package.distribution}: smoke step lacks {needle}")
        publish = _step_block(workflow, f"Publish {package.distribution}")
        if publish is None or f"packages-dir: pypi/{package.distribution}/" not in publish:
            errors.append(f"{package.distribution}: missing isolated PyPI publish step")
        if f"`{package.wheel_stem}-X.Y.Z-py3-none-any.whl`" not in releasing:
            errors.append(f"RELEASING.md: missing {package.distribution} fallback asset row")
    wheel_count = len(manifest.python_packages) * 3
    total = wheel_count + len(manifest.npm_asset_stems)
    package_count = len(manifest.python_packages)
    for phrase in (
        f"{total} distributables",
        f"{wheel_count} wheels ({package_count} projects x 2 platforms + {package_count} py3-none-any fallbacks)",
    ):
        if phrase not in releasing:
            errors.append(f"RELEASING.md: missing derived count: {phrase}")
    return errors


def build_fallbacks(root: Path, manifest: Manifest, version: str) -> None:
    for package in manifest.python_packages:
        output = root / package.project_dir / "dist-pure"
        if output.exists():
            shutil.rmtree(output)
        output.mkdir(parents=True)
        env = os.environ.copy()
        env[package.pure_wheel_env] = "1"
        subprocess.run(
            [sys.executable, "-m", "build", "--wheel", "--no-isolation", "--outdir", str(output), str(root / package.project_dir)],
            cwd=root,
            env=env,
            check=True,
        )
        expected = output / wheel_name(package, version, "any")
        actual = set(output.glob("*.whl"))
        if actual != {expected}:
            raise ReleaseError(f"{package.distribution}: expected only {expected.name}, found {sorted(path.name for path in actual)}")
        check_wheel(root, package, expected, version)
        print(f"fallback wheel OK: {expected.relative_to(root)}")


def select_assets(root: Path, asset_dir: Path, manifest: Manifest, version: str, runner_os: str) -> None:
    if asset_dir.exists() and any(asset_dir.iterdir()):
        raise ReleaseError(f"refusing non-empty asset output directory: {asset_dir}")
    asset_dir.mkdir(parents=True, exist_ok=True)
    tags = [manifest.wheel_platforms[runner_os]]
    if runner_os == "Linux":
        tags.append("any")
    for package in manifest.python_packages:
        for tag in tags:
            source_dir = root / package.project_dir / ("dist-pure" if tag == "any" else "dist")
            source = source_dir / wheel_name(package, version, tag)
            if not source.is_file():
                raise ReleaseError(f"missing built wheel: {source}")
            shutil.copy2(source, asset_dir / source.name)
            print(f"selected {source.name}")


def stage_pypi(root: Path, asset_dir: Path, output: Path, manifest: Manifest, version: str) -> None:
    check_assets(root, asset_dir, manifest, version, distribution_only=True)
    if output.exists() and any(output.iterdir()):
        raise ReleaseError(f"refusing non-empty PyPI output directory: {output}")
    for package in manifest.python_packages:
        destination = output / package.distribution
        destination.mkdir(parents=True, exist_ok=True)
        for tag in (*manifest.wheel_platforms.values(), "any"):
            name = wheel_name(package, version, tag)
            shutil.copy2(asset_dir / name, destination / name)
        print(f"staged {package.distribution}: 3 wheels")


def _version(root: Path, supplied: str | None) -> str:
    return supplied if supplied is not None else (root / "version.txt").read_text(encoding="utf-8").strip()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name in ("check-coverage", "fallback"):
        sub = subparsers.add_parser(name)
        sub.add_argument("--version")
        sub.add_argument("--extra-manifest", type=Path)
    check = subparsers.add_parser("check-assets")
    check.add_argument("--version")
    check.add_argument("--assets", type=Path, default=Path("release-assets"))
    check.add_argument("--extra-manifest", type=Path)
    select = subparsers.add_parser("select-assets")
    select.add_argument("--version")
    select.add_argument("--assets", type=Path, default=Path("release-assets"))
    select.add_argument("--runner-os", choices=("Linux", "macOS"), required=True)
    select.add_argument("--extra-manifest", type=Path)
    stage = subparsers.add_parser("stage-pypi")
    stage.add_argument("--version")
    stage.add_argument("--assets", type=Path, default=Path("release-assets"))
    stage.add_argument("--output", type=Path, default=Path("pypi"))
    stage.add_argument("--extra-manifest", type=Path)
    linux = subparsers.add_parser("check-linux-wheel")
    linux.add_argument("--version")
    linux.add_argument("--extra-manifest", type=Path)
    linux.add_argument("wheel", type=Path)
    args = parser.parse_args(argv)
    root = args.root.resolve()
    try:
        manifest = load_release_manifest(root, args.extra_manifest)
        version = _version(root, args.version)
        if args.command == "check-coverage":
            errors = check_coverage(root, manifest)
            if errors:
                raise ReleaseError("release coverage check failed:\n  - " + "\n  - ".join(errors))
            print(f"release coverage OK: {len(manifest.python_packages)} Python projects, {len(expected_assets(manifest, version))} assets")
        elif args.command == "check-assets":
            check_assets(root, args.assets, manifest, version)
            print(f"asset set and attribution OK: {len(expected_assets(manifest, version))} files")
        elif args.command == "fallback":
            build_fallbacks(root, manifest, version)
        elif args.command == "select-assets":
            select_assets(root, args.assets, manifest, version, args.runner_os)
        elif args.command == "stage-pypi":
            stage_pypi(root, args.assets, args.output, manifest, version)
        elif args.command == "check-linux-wheel":
            check_linux_wheel(args.wheel)
    except (ReleaseError, FileNotFoundError, KeyError, json.JSONDecodeError, tomllib.TOMLDecodeError, zipfile.BadZipFile, tarfile.TarError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
