from __future__ import annotations

import base64
import importlib.util
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "package_release.py"
REGISTRY_OF_RECORD = Path(__file__).resolve().parents[2] / "cyxwiz-backend" / "include" / "cyxwiz" / "gpu_execution_modes.h"
SPEC = importlib.util.spec_from_file_location("package_release", SCRIPT)
assert SPEC and SPEC.loader
package_release = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = package_release
SPEC.loader.exec_module(package_release)
# setUp stands in a fake for it; the tests of the real one call this.
REAL_INSTALL_PLUGIN_SDK = package_release.install_plugin_sdk
# The built data plugin example the SDK carries (TOFIX181).
EXAMPLE_FILES = [
    f"examples/plugins/{folder}/{file}"
    for folder, source, name in (("data-formats", "data_formats_plugin.cpp", "data_formats"),
                                 ("motor-environment", "motor_environment.cpp", "motor_environment"))
    for file in (source, "built/plugin.json", "built/bin/" + {"win32": f"{name}.dll", "darwin": f"lib{name}.dylib"}.get(
        sys.platform, f"lib{name}.so"))]

# A plugin manifest Python packaged and signed, with a name that is not ASCII:
# the bootstrapper's verifier test accepts it (the cross-language round trip).
PLUGIN_MANIFEST_FIXTURE = Path(__file__).resolve().parent / "fixtures" / "plugin-manifest-non-ascii"
NON_ASCII_PLUGIN_NAME = "Simulaci\u00f3n \u00fc"
NON_ASCII_PLUGIN_DESCRIPTION = "F\u00edsica para rob\u00f3tica: p\u00e9ndulos, \u6d41\u4f53 \U0001F30A."
# The add-ons that plugin needs, as its plugin.json lists them and as signed.
FIXTURE_PLUGIN_DEPENDENCIES = [
    {"id": "org.example.liquidos", "version": ">=1.0.0"},
    {"id": "com.example.robot-worlds", "version": "^2.1.0"},
]
FIXTURE_PLUGIN_REQUIRES = ["com.example.robot-worlds", "org.example.liquidos"]

SIGN_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "sign_pack_manifest.py"
SIGN_SPEC = importlib.util.spec_from_file_location("sign_pack_manifest", SIGN_SCRIPT)
assert SIGN_SPEC and SIGN_SPEC.loader
sign_pack_manifest = importlib.util.module_from_spec(SIGN_SPEC)
sys.modules[SIGN_SPEC.name] = sign_pack_manifest
SIGN_SPEC.loader.exec_module(sign_pack_manifest)

PROMOTION_SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "prepare_pack_support_promotion.py"
)
PROMOTION_SPEC = importlib.util.spec_from_file_location(
    "prepare_pack_support_promotion", PROMOTION_SCRIPT
)
assert PROMOTION_SPEC and PROMOTION_SPEC.loader
prepare_pack_support_promotion = importlib.util.module_from_spec(PROMOTION_SPEC)
sys.modules[PROMOTION_SPEC.name] = prepare_pack_support_promotion
PROMOTION_SPEC.loader.exec_module(prepare_pack_support_promotion)


class PackageReleaseTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(prefix="cyxwiz-package-test-")
        self.root = Path(self.temporary.name)
        self.script = self.root / "redist" / "scripts" / "package_release.py"
        self.script.parent.mkdir(parents=True)
        templates = self.root / "redist" / "templates"
        templates.mkdir()
        template = "version={{VERSION}} platform={{PLATFORM}} backends={{BACKENDS}} af={{ARRAYFIRE_VERSION}}\n"
        (templates / "README_MINIMAL.md").write_text(template, encoding="utf-8")
        (templates / "README_FULL.md").write_text(template, encoding="utf-8")
        (templates / "README_BASE.md").write_text(template, encoding="utf-8")

        build = self.root / "build" / "bin" / "Release"
        build.mkdir(parents=True)
        for name in (
            "cyxwiz-engine.exe",
            "cyxwiz-route-probe.exe",
            "cyxwiz-installer.exe",
            "cyxwiz-runtime-bootstrapper.exe",
            "cyxwiz-cli.exe",
            "cyxwiz-product-removal-finalizer.exe",
            "cyxwiz-backend-pack-installer.exe",
            "cyxwiz-plugin-check.exe",
            "cyxwiz-backend.dll",
            "fmt.dll",
            "python312.dll",
            "pycyxwiz.pyd",
            "_cyxwiz_envs.cp312-win_amd64.pyd",
        ):
            (build / name).write_bytes(name.encode("ascii"))
        tools = build / "python_tools"
        (tools / "jedi" / "__pycache__").mkdir(parents=True)
        (tools / "cyxwiz_intel.py").write_text("# service", encoding="ascii")
        (tools / "jedi" / "__init__.py").write_text("# jedi", encoding="ascii")
        (tools / "jedi" / "__pycache__" / "__init__.cpython-312.pyc").write_bytes(b"cache")
        (tools / ".unpacked").write_text("", encoding="ascii")
        resources = self.root / "cyxwiz-engine" / "resources"
        resources.mkdir(parents=True)
        (resources / "resource.txt").write_text("resource", encoding="ascii")
        (self.root / "LICENSE").write_text("license", encoding="ascii")
        (self.root / "KNOWN_ISSUES.md").write_text("# Known issues", encoding="ascii")
        examples = self.root / "examples"
        (examples / "cyxgraph").mkdir(parents=True)
        (examples / "datasets").mkdir()
        (examples / "cyxgraph" / "mnist_mlp.cyxgraph").write_text("{}", encoding="ascii")
        (examples / "datasets" / "digits_8x8.csv").write_text("a,b\n1,2\n", encoding="ascii")
        (examples / "python" / "__pycache__").mkdir(parents=True)
        (examples / "python" / "__pycache__" / "demo.cpython-312.pyc").write_bytes(b"cache")
        (examples / "python_tests").mkdir()
        (examples / "python_tests" / "test_parity.py").write_text("# a repository check", encoding="ascii")
        (examples / "cyxgraph" / ".gitignore").write_text("generated/\n", encoding="ascii")
        notices = self.root / "build" / "vcpkg_installed" / "x64-windows" / "share" / "fmt"
        notices.mkdir(parents=True)
        (notices / "copyright").write_text("fmt license", encoding="ascii")

        include = self.root / "cyxwiz-backend" / "include" / "cyxwiz"
        include.mkdir(parents=True)
        (include / "version.h").write_text(
            "#define CYXWIZ_VERSION_MAJOR 1\n"
            "#define CYXWIZ_VERSION_MINOR 2\n"
            "#define CYXWIZ_VERSION_PATCH 3\n",
            encoding="ascii",
        )

        # The registry of record: which provider modules a GPU pack carries
        shutil.copy2(REGISTRY_OF_RECORD, include / "gpu_execution_modes.h")

        # The plugin SDK comes from `cmake --install --component plugin_sdk`
        # of a real build; here a minimal SDK stands in for it.
        def fake_sdk(_paths, destination: Path) -> None:
            for relative in ("LICENSE", "NOTICE", "include/plugin/plugin_types.h", "include/plugin/environment_api.h",
                             "lib/cmake/CyxWizSDK/CyxWizSDKConfig.cmake", "template/plugin.json", *EXAMPLE_FILES):
                (destination / relative).parent.mkdir(parents=True, exist_ok=True)
                (destination / relative).write_text(relative, encoding="ascii")
        patcher = mock.patch.object(package_release, "install_plugin_sdk", fake_sdk)
        patcher.start()
        self.addCleanup(patcher.stop)

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def args(self, *values: str):
        return package_release.parse_args([*values, "--stage-only"])

    def test_isolated_vcpkg_notices(self) -> None:
        installed = self.root / "isolated-deps"
        for name in ("openxlsx", "nowide", "pugixml", "libarchive", "zlib"):
            notice = installed / "x64-windows" / "share" / name / "copyright"
            notice.parent.mkdir(parents=True)
            notice.write_text(name + " notice", encoding="utf-8")
        stage = self.root / "notice-stage"
        stage.mkdir()
        (stage / "OpenXLSX.dll").write_bytes(b"fixture")
        args = self.args("minimal", "--vcpkg-installed-dir", str(installed))
        paths = package_release.default_paths(self.script, args)
        package_release.copy_vcpkg_notices(paths, stage, "windows")
        self.assertTrue((stage / "THIRD_PARTY_LICENSES/vcpkg/x64-windows-openxlsx.txt").is_file())
        self.assertFalse((stage / "THIRD_PARTY_LICENSES/vcpkg/x64-windows-fmt.txt").exists())
        (installed / "x64-windows/share/pugixml/copyright").unlink()
        with self.assertRaisesRegex(package_release.PackageError, "pugixml"):
            package_release.copy_vcpkg_notices(paths, stage, "windows")
        (installed / "x64-windows/share/pugixml/copyright").write_bytes(b"")
        with self.assertRaisesRegex(package_release.PackageError, "pugixml"):
            package_release.copy_vcpkg_notices(paths, stage, "windows")

    def test_conflicting_vcpkg_notices_fail_closed(self) -> None:
        roots = (self.root / "deps-a", self.root / "deps-b")
        for index, root in enumerate(roots):
            notice = root / "x64-windows/share/fmt/copyright"
            notice.parent.mkdir(parents=True)
            notice.write_text(str(index), encoding="utf-8")
        args = self.args("minimal", "--vcpkg-installed-dir", str(roots[0]),
                         "--vcpkg-installed-dir", str(roots[1]))
        paths = package_release.default_paths(self.script, args)
        with self.assertRaisesRegex(package_release.PackageError, "Conflicting vcpkg notices"):
            package_release.copy_vcpkg_notices(paths, self.root / "stage", "windows")

    def artifact_args(self, *values: str):
        return package_release.parse_args([*values])

    def create_arrayfire(self, oneapi: bool = False, opencl: bool = False, cuda: bool = False) -> Path:
        root = self.root / "arrayfire"
        library = root / "lib"
        licenses = root / "LICENSES"
        include = root / "include" / "af"
        library.mkdir(parents=True)
        licenses.mkdir()
        include.mkdir(parents=True)
        (licenses / "BSD.txt").write_text("license", encoding="ascii")
        (include / "version.h").write_text('#define AF_VERSION "3.10.0"\n', encoding="ascii")
        for name in ("af.dll", "afcpu.dll", "mkl_rt.2.dll"):
            (library / name).write_bytes(name.encode("ascii"))
        if opencl:
            (library / "afopencl.dll").write_bytes(b"opencl")
        if cuda:
            for name in ("afcuda.dll", "cublas64_12.dll", "cufft64_11.dll", "cusolver64_11.dll", "nvrtc64_120_0.dll"):
                (library / name).write_bytes(name.encode("ascii"))
        if oneapi:
            for name in (
                "afoneapi.dll",
                "sycl8.dll",
                "mkl_sycl_blas.5.dll",
                "mkl_sycl_lapack.5.dll",
                "mkl_sycl_dft.5.dll",
                "mkl_sycl_sparse.5.dll",
                "ur_loader.dll",
                "ur_adapter_opencl.dll",
                "libmmd.dll",
            ):
                (library / name).write_bytes(name.encode("ascii"))
        return root

    def create_python(self) -> Path:
        root = self.root / "python"
        root.mkdir()
        for name in ("python.exe", "python312.dll", "python312.zip", "python312._pth"):
            (root / name).write_bytes(name.encode("ascii"))
        (root / "LICENSE.txt").write_text("python license", encoding="ascii")
        package = root / "Lib" / "site-packages" / "demo"
        package.mkdir(parents=True)
        (package / "runtime.py").write_text("value = 1\n", encoding="ascii")
        tests = package / "tests"
        tests.mkdir()
        (tests / "test_runtime.py").write_text("test", encoding="ascii")
        cache = package / "__pycache__"
        cache.mkdir()
        (cache / "runtime.cpython-312.pyc").write_bytes(b"cache")
        return root

    def create_standalone_python(self) -> Path:
        """Windows python-build-standalone layout (the base's bundled runtime)."""
        root = self.root / "python-standalone"
        for relative in (
            "python.exe",
            "python312.dll",
            "python312.pdb",
            "Lib/threading.py",
            "Lib/venv/__init__.py",
            "Lib/ensurepip/__init__.py",
            "Lib/test/test_os.py",
            "Lib/site-packages/demo/runtime.py",
            "Lib/site-packages/demo/tests/test_runtime.py",
            "Lib/site-packages/demo/__pycache__/runtime.cpython-312.pyc",
        ):
            path = root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(relative.encode("ascii"))
        (root / "LICENSE.txt").write_text("python license", encoding="ascii")
        return root

    def test_macos_arrayfire_staging_preserves_loader_version_aliases(self) -> None:
        root = self.root / "arrayfire-macos"
        library = root / "lib"
        licenses = root / "LICENSES"
        include = root / "include" / "af"
        library.mkdir(parents=True)
        licenses.mkdir()
        include.mkdir(parents=True)
        (licenses / "LICENSE").write_text("license", encoding="ascii")
        (include / "version.h").write_text(
            '#define AF_VERSION "3.10.0"\n', encoding="ascii"
        )
        for component in ("af", "afcpu", "afopencl"):
            for name in (
                f"lib{component}.dylib",
                f"lib{component}.3.dylib",
                f"lib{component}.3.10.0.dylib",
            ):
                (library / name).write_bytes(name.encode("ascii"))

        stage = self.root / "macos-stage"
        package_release.package_arrayfire_base(root, stage, ".dylib")
        package_release.package_arrayfire_backend(
            root, stage, "opencl", ".dylib"
        )

        runtime = stage / "arrayfire" / "lib"
        for name in (
            "libaf.3.dylib",
            "libafcpu.3.dylib",
        ):
            self.assertTrue((runtime / name).is_file(), name)
        self.assertTrue(
            (stage / "runtime" / "libafopencl.3.dylib").is_file()
        )

    def test_linux_arrayfire_staging_preserves_loader_version_aliases(self) -> None:
        root = self.root / "arrayfire-linux"
        library = root / "lib64"
        licenses = root / "LICENSES"
        include = root / "include" / "af"
        library.mkdir(parents=True)
        licenses.mkdir()
        include.mkdir(parents=True)
        (licenses / "LICENSE").write_text("license", encoding="ascii")
        (include / "version.h").write_text(
            '#define AF_VERSION "3.10.0"\n', encoding="ascii"
        )
        for component in ("af", "afcpu"):
            for name in (
                f"lib{component}.so",
                f"lib{component}.so.3",
                f"lib{component}.so.3.10.0",
            ):
                (library / name).write_bytes(name.encode("ascii"))

        stage = self.root / "linux-stage"
        dynamic_libraries = ("libmkl_rt.so.2", "libmkl_core.so.2",
                             "libmkl_avx2.so.2", "libmkl_intel_thread.so.2",
                             "libiomp5.so", "libtbb.so.12")
        for name in dynamic_libraries:
            (library / name).write_bytes(name.encode("ascii"))
        (library / "libafcuda.so.3").write_bytes(b"excluded CUDA backend")
        (library / "libmkl_sycl_blas.so.5").write_bytes(b"excluded SYCL runtime")
        package_release.package_arrayfire_base(root, stage, ".so")

        runtime = stage / "arrayfire" / "lib"
        for name in ("libaf.so.3", "libafcpu.so.3"):
            self.assertTrue((runtime / name).is_file(), name)
        for name in dynamic_libraries:
            self.assertEqual((runtime / name).read_bytes(), name.encode("ascii"))
        self.assertFalse((runtime / "libafcuda.so.3").exists())
        self.assertFalse((runtime / "libmkl_sycl_blas.so.5").exists())

    def create_runtime_licenses(self) -> Path:
        root = self.root / "intel-licenses"
        mkl = root / "onemkl-2025.2" / "licensing"
        mkl.mkdir(parents=True)
        (mkl / "license.txt").write_text("Intel runtime license", encoding="ascii")
        (mkl / "third-party-programs.txt").write_text("MKL notices", encoding="ascii")
        compiler = root / "dpcpp-compiler-runtime-2025.2" / "compiler"
        compiler.mkdir(parents=True)
        (compiler / "LICENSE.rtf").write_text("Intel compiler license", encoding="ascii")
        (compiler / "credist.txt").write_text("Redistributable files", encoding="ascii")
        (compiler / "third-party-programs.txt").write_text("Compiler notices", encoding="ascii")
        return root

    def test_minimal_excludes_python_runtime_and_writes_manifest(self) -> None:
        stage, archive = package_release.build_package(self.args("minimal"), self.script)

        self.assertIsNone(archive)
        self.assertFalse((stage / "python312.dll").exists())
        self.assertTrue((stage / "start_cyxwiz.bat").is_file())
        manifest = json.loads((stage / "PACKAGE_MANIFEST.json").read_text(encoding="utf-8"))
        self.assertEqual("minimal", manifest["package"]["profile"])
        self.assertEqual("1.2.3", manifest["package"]["version"])
        self.assertEqual([], manifest["package"]["arrayfire_backends"])
        self.assertTrue(all(item["sha256"] for item in manifest["components"]))
        # The Script Editor's language tools ship, without caches or build stamps.
        self.assertTrue((stage / "python_tools" / "cyxwiz_intel.py").is_file())
        self.assertTrue((stage / "python_tools" / "jedi" / "__init__.py").is_file())
        self.assertFalse((stage / "python_tools" / "jedi" / "__pycache__").exists())
        self.assertFalse((stage / "python_tools" / ".unpacked").exists())
        self.assertIn("python-tools", {item.get("source") for item in manifest["components"]})
        # The examples ship beside the Engine (the start page's starter
        # graphs and their data), without caches.
        self.assertTrue((stage / "examples" / "cyxgraph" / "mnist_mlp.cyxgraph").is_file())
        self.assertTrue((stage / "examples" / "datasets" / "digits_8x8.csv").is_file())
        self.assertFalse((stage / "examples" / "python" / "__pycache__").exists())
        self.assertFalse((stage / "examples" / "python_tests").exists())
        self.assertFalse((stage / "examples" / "cyxgraph" / ".gitignore").exists())
        self.assertIn("cyxwiz-examples", {item.get("source") for item in manifest["components"]})
        # The known-issues list ships beside the LICENSE.
        self.assertTrue((stage / "KNOWN_ISSUES.md").is_file())
        sources = {item["path"]: item.get("source") for item in manifest["components"]}
        self.assertEqual("cyxwiz-package", sources.get("KNOWN_ISSUES.md"))

    def test_missing_known_issues_fail_closed(self) -> None:
        (self.root / "KNOWN_ISSUES.md").unlink()
        with self.assertRaisesRegex(package_release.PackageError, "KNOWN_ISSUES"):
            package_release.build_package(self.args("minimal"), self.script)

    def test_missing_starter_graphs_fail_closed(self) -> None:
        shutil.rmtree(self.root / "examples" / "cyxgraph")
        with self.assertRaisesRegex(package_release.PackageError, "starter graphs"):
            package_release.build_package(self.args("minimal"), self.script)

    def test_examples_ship_only_tracked_files_of_a_checkout(self) -> None:
        subprocess.run(["git", "init", "-q", str(self.root)], check=True)
        subprocess.run(["git", "-C", str(self.root), "add", "examples/cyxgraph/mnist_mlp.cyxgraph"], check=True)
        (self.root / "examples" / "cyxgraph" / "model.cyxmodel").write_text("saved here", encoding="ascii")
        files = package_release.example_files(self.root)
        self.assertEqual([Path("examples/cyxgraph/mnist_mlp.cyxgraph")], files)

    def test_examples_of_an_unreadable_checkout_fail_closed(self) -> None:
        (self.root / ".git").mkdir()  # not a repository git can read
        with self.assertRaisesRegex(package_release.PackageError, "tracked examples"):
            package_release.example_files(self.root)

    def test_python_modules_ship_and_a_missing_environment_module_fails_closed(self) -> None:
        stage, _ = package_release.build_package(self.args("minimal"), self.script)
        module = "_cyxwiz_envs.cp312-win_amd64.pyd"
        self.assertTrue((stage / module).is_file())
        self.assertTrue((stage / "pycyxwiz.pyd").is_file())
        (self.root / "build" / "bin" / "Release" / module).unlink()
        with self.assertRaisesRegex(package_release.PackageError, "_cyxwiz_envs"):
            package_release.build_package(self.args("minimal"), self.script)

    def test_missing_python_tools_fail_closed(self) -> None:
        shutil.rmtree(self.root / "build" / "bin" / "Release" / "python_tools")
        with self.assertRaises(Exception):
            package_release.build_package(self.args("minimal"), self.script)

    def test_full_oneapi_copies_validated_runtime_closure(self) -> None:
        arrayfire = self.create_arrayfire(oneapi=True)
        python = self.create_python()
        args = self.args(
            "full",
            "--arrayfire-dir",
            str(arrayfire),
            "--python-dir",
            str(python),
            "--python-version",
            "3.12.8",
            "--intel-runtime-license-dir",
            str(self.create_runtime_licenses()),
            "--backends",
            "oneapi",
        )

        stage, _ = package_release.build_package(args, self.script)

        runtime = stage / "arrayfire" / "bin"
        self.assertFalse((stage / "python312.dll").exists())
        self.assertTrue((stage / "python" / "python312.dll").is_file())
        self.assertTrue((runtime / "afcpu.dll").is_file())
        self.assertTrue((runtime / "afoneapi.dll").is_file())
        self.assertTrue((runtime / "ur_loader.dll").is_file())
        manifest = json.loads((stage / "PACKAGE_MANIFEST.json").read_text(encoding="utf-8"))
        self.assertEqual(["cpu", "oneapi"], manifest["package"]["arrayfire_backends"])
        self.assertEqual("3.10.0", manifest["dependency_versions"]["arrayfire"])
        intel_components = [
            item for item in manifest["components"] if item["path"].startswith("THIRD_PARTY_LICENSES/Intel/")
        ]
        self.assertTrue(intel_components)
        self.assertTrue(all(item["source"] == "intel-runtime-license" for item in intel_components))

    def test_full_oneapi_rejects_incomplete_runtime(self) -> None:
        arrayfire = self.create_arrayfire(oneapi=True)
        (arrayfire / "lib" / "ur_loader.dll").unlink()
        args = self.args(
            "full",
            "--arrayfire-dir",
            str(arrayfire),
            "--python-dir",
            str(self.create_python()),
            "--python-version",
            "3.12.8",
            "--intel-runtime-license-dir",
            str(self.create_runtime_licenses()),
            "--backends",
            "oneapi",
        )

        with self.assertRaisesRegex(package_release.PackageError, "Unified Runtime loader"):
            package_release.build_package(args, self.script)

    def test_unknown_backend_is_rejected(self) -> None:
        with self.assertRaisesRegex(package_release.PackageError, "Unsupported backend"):
            package_release.parse_backends("cpu,vulkan")

    def test_full_rejects_wrong_python_abi(self) -> None:
        with self.assertRaisesRegex(package_release.PackageError, "Python 3.12"):
            package_release.validate_python_version("3.14.0")

    def test_full_rejects_missing_runtime_notices(self) -> None:
        args = self.args(
            "full",
            "--arrayfire-dir",
            str(self.create_arrayfire()),
            "--python-dir",
            str(self.create_python()),
            "--python-version",
            "3.12.8",
        )
        with self.assertRaisesRegex(package_release.PackageError, "intel-runtime-license-dir"):
            package_release.build_package(args, self.script)

    def test_full_rejects_incomplete_intel_runtime_notices(self) -> None:
        notices = self.root / "incomplete-intel-notices"
        notices.mkdir()
        (notices / "LICENSE.txt").write_text("generic license", encoding="ascii")
        args = self.args(
            "full",
            "--arrayfire-dir",
            str(self.create_arrayfire()),
            "--python-dir",
            str(self.create_python()),
            "--python-version",
            "3.12.8",
            "--intel-runtime-license-dir",
            str(notices),
            "--backends",
            "cpu",
        )

        with self.assertRaisesRegex(package_release.PackageError, "oneMKL license"):
            package_release.build_package(args, self.script)

    def test_full_rejects_developer_python_tree(self) -> None:
        root = self.root / "developer-python"
        root.mkdir()
        (root / "python.exe").write_bytes(b"python")
        (root / "python312.dll").write_bytes(b"runtime")
        with self.assertRaisesRegex(package_release.PackageError, "standard-library archive"):
            package_release.validate_windows_embedded_python(root)

    def test_base_rejects_embeddable_python(self) -> None:
        # The embeddable distribution has no venv/ensurepip; projects need both.
        with self.assertRaisesRegex(package_release.PackageError, "standard library"):
            package_release.validate_standalone_python(self.create_python(), "windows")

    def test_base_validates_posix_standalone_layout(self) -> None:
        root = self.root / "posix-python"
        for relative in (
            "bin/python3.12",
            "lib/libpython3.12.so.1.0",
            "lib/python3.12/threading.py",
            "lib/python3.12/venv/__init__.py",
            "lib/python3.12/ensurepip/__init__.py",
            "lib/python3.12/LICENSE.txt",
        ):
            path = root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"x")
        self.assertEqual(
            root / "lib/python3.12/LICENSE.txt",
            package_release.validate_standalone_python(root, "linux"),
        )
        with self.assertRaisesRegex(package_release.PackageError, "shared runtime"):
            package_release.validate_standalone_python(root, "darwin")

    def test_unified_loader_system_fallbacks_are_disabled(self) -> None:
        library_dir = self.root / "af-lib"
        library_dir.mkdir()
        body = (
            b"\x00code\x00/opt/arrayfire-3/lib/\x00/opt/arrayfire/lib/\x00"
            b"/usr/local/lib/\x00/usr/local/arrayfire/lib/\x00libafcpu.3.dylib\x00"
        )
        for name in ("libaf.3.10.0.dylib", "libaf.3.dylib"):
            (library_dir / name).write_bytes(body)
        (library_dir / "libafcpu.3.dylib").write_bytes(body)
        # Homebrew bottles are read-only; the staged copy keeps that mode.
        (library_dir / "libaf.3.dylib").chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)

        patched = package_release.isolate_packaged_arrayfire(library_dir)
        self.assertFalse((library_dir / "libaf.3.dylib").stat().st_mode & stat.S_IWUSR)
        (library_dir / "libaf.3.dylib").chmod(stat.S_IRUSR | stat.S_IWUSR)

        self.assertEqual(["libaf.3.10.0.dylib", "libaf.3.dylib"], [p.name for p in patched])
        data = (library_dir / "libaf.3.dylib").read_bytes()
        self.assertEqual(len(body), len(data))
        self.assertNotIn(b"/usr/local/lib/", data)
        self.assertNotIn(b"/opt/arrayfire", data)
        self.assertEqual(4, data.count(b"/dev/null/"))
        self.assertIn(b"libafcpu.3.dylib", data)
        # Backend libraries are not the unified loader and stay untouched.
        self.assertEqual(body, (library_dir / "libafcpu.3.dylib").read_bytes())

    def test_unknown_unified_loader_layout_is_rejected(self) -> None:
        library = self.root / "libaf.so.3"
        library.write_bytes(b"no search paths here")
        with self.assertRaisesRegex(package_release.PackageError, "known system search paths"):
            package_release.isolate_arrayfire_unified_loader(library)

    def test_archive_version_cannot_escape_output_root(self) -> None:
        with self.assertRaisesRegex(package_release.PackageError, "Invalid CyxWiz"):
            package_release.validate_release_version("../release", "CyxWiz")

    def test_deterministic_zip_preserves_extensionless_executable_mode(self) -> None:
        stage = self.root / "executable-stage"
        stage.mkdir()
        executable = stage / "cyxwiz-runtime-bootstrapper"
        executable.write_bytes(b"native")
        executable.chmod(executable.stat().st_mode | stat.S_IXUSR)

        archive = package_release.create_deterministic_zip(
            stage, self.root / "native.zip"
        )

        with package_release.zipfile.ZipFile(archive) as package:
            mode = package.getinfo(executable.name).external_attr >> 16
        self.assertTrue(mode & stat.S_IXUSR)

    def test_base_profile_emits_cpu_only_deterministic_artifact(self) -> None:
        arrayfire = self.create_arrayfire(opencl=True)
        args = self.artifact_args(
            "base",
            "--arrayfire-dir",
            str(arrayfire),
            "--python-dir",
            str(self.create_standalone_python()),
            "--python-version",
            "3.12.8",
            "--intel-runtime-license-dir",
            str(self.create_runtime_licenses()),
            "--generated-utc",
            "2026-08-13T20:00:00Z",
        )

        stage, archive = package_release.build_package(args, self.script)
        first_hash = package_release.sha256_file(archive)
        _, rebuilt = package_release.build_package(args, self.script)

        self.assertEqual(first_hash, package_release.sha256_file(rebuilt))
        self.assertTrue((stage / "arrayfire" / "bin" / "af.dll").is_file())
        self.assertTrue((stage / "arrayfire" / "bin" / "afcpu.dll").is_file())
        self.assertTrue((stage / "cyxwiz-product-removal-finalizer.exe").is_file())
        self.assertTrue(
            (stage / "python" / "Lib" / "site-packages" / "demo" / "runtime.py").is_file()
        )
        self.assertFalse(
            (stage / "python" / "Lib" / "site-packages" / "demo" / "tests").exists()
        )
        self.assertFalse(
            (stage / "python" / "Lib" / "site-packages" / "demo" / "__pycache__").exists()
        )
        self.assertTrue((stage / "python" / "Lib" / "venv" / "__init__.py").is_file())
        self.assertFalse((stage / "python" / "Lib" / "test").exists())
        self.assertFalse((stage / "python" / "python312.pdb").exists())
        self.assertEqual(
            {"arrayfire": "3.10.0", "cyxwiz": "1.2.3", "python": "3.12.8"},
            json.loads((stage / "RUNTIME_VERSIONS.json").read_text(encoding="utf-8")),
        )
        self.assertFalse((stage / "arrayfire" / "bin" / "afopencl.dll").exists())
        self.assertFalse((stage / "start_cyxwiz.bat").exists())
        manifest = json.loads(
            archive.with_suffix(".zip.manifest.json").read_text(encoding="utf-8")
        )
        self.assertEqual("base", manifest["signed"]["pack_kind"])
        self.assertEqual("cpu", manifest["signed"]["backend"])
        self.assertEqual("win64", manifest["signed"]["platform"])
        self.assertEqual("x86_64", manifest["signed"]["architecture"])
        self.assertTrue(
            manifest["signed"]["pack_id"].endswith("-win64-x86_64")
        )
        self.assertEqual([], manifest["signatures"])
        self.assertTrue(archive.with_suffix(".zip.signed.json").is_file())
        # The C++ plugin SDK and its check tool ship in the base (TOFIX125 P5).
        components = {item["path"]: item for item in manifest["signed"]["components"]}
        self.assertIn("cyxwiz-plugin-check.exe", components)
        self.assertTrue(components["cyxwiz-plugin-check.exe"]["executable"])
        self.assertEqual("cyxwiz-plugin-sdk", components["sdk/include/plugin/plugin_types.h"]["source"])
        licence_paths = {item["path"] for item in manifest["signed"]["licenses"]}
        self.assertTrue({"LICENSE", "sdk/LICENSE", "sdk/NOTICE"} <= licence_paths)

    def test_plugin_sdk_installs_from_the_cmake_build_folder(self) -> None:
        build_root = self.root / "build"
        (build_root / "CMakeCache.txt").write_text("", encoding="ascii")
        paths = package_release.default_paths(self.script, self.args("minimal"))
        self.assertEqual(build_root.resolve(), package_release.cmake_build_root(paths.build))
        destination = self.root / "sdk-stage" / "sdk"
        calls = []

        backend_library = {"win32": "cyxwiz-backend.lib", "darwin": "libcyxwiz-backend.dylib"}.get(
            sys.platform, "libcyxwiz-backend.so")

        def fake_install(with_library):
            def fake_run(command, **_kwargs):
                calls.append(command)
                files = ["LICENSE", "NOTICE", "include/plugin/plugin_types.h", "include/plugin/environment_api.h",
                         "lib/cmake/CyxWizSDK/CyxWizSDKConfig.cmake", "template/plugin.json", *EXAMPLE_FILES]
                if with_library:
                    files.append("lib/" + backend_library)
                for relative in files:
                    (destination / relative).parent.mkdir(parents=True, exist_ok=True)
                    (destination / relative).write_text(relative, encoding="ascii")
                return subprocess.CompletedProcess(command, 0, "")
            return fake_run

        # The library plugins link is required (1.0.7's Linux and macOS SDKs
        # lacked it: the install copied a symlink that packaging dropped).
        with mock.patch.object(package_release.subprocess, "run", fake_install(False)):
            with self.assertRaisesRegex(package_release.PackageError, "backend library"):
                REAL_INSTALL_PLUGIN_SDK(paths, destination)
        calls.clear()
        with mock.patch.object(package_release.subprocess, "run", fake_install(True)):
            REAL_INSTALL_PLUGIN_SDK(paths, destination)
        self.assertEqual(
            ["cmake", "--install", str(build_root.resolve()), "--config", "Release",
             "--component", "plugin_sdk", "--prefix", str(destination)],
            calls[0],
        )

        def failing_run(command, **_kwargs):
            return subprocess.CompletedProcess(command, 1, "no plugin_sdk component")

        with mock.patch.object(package_release.subprocess, "run", failing_run):
            with self.assertRaisesRegex(package_release.PackageError, "plugin SDK failed"):
                REAL_INSTALL_PLUGIN_SDK(paths, destination)

    def test_plugin_sdk_needs_a_cmake_build_folder(self) -> None:
        with self.assertRaisesRegex(package_release.PackageError, "CMakeCache.txt"):
            package_release.cmake_build_root(self.root / "nowhere" / "bin" / "Release")

    def test_opencl_pack_excludes_cpu_base_and_validates_signature(self) -> None:
        arrayfire = self.create_arrayfire(opencl=True)
        args = self.artifact_args(
            "pack",
            "--backend",
            "opencl",
            "--arrayfire-dir",
            str(arrayfire),
            "--generated-utc",
            "2026-08-13T20:00:00Z",
            "--signing-key-id",
            "release-2026",
            "--signature",
            "A" * 86,
        )

        stage, archive = package_release.build_package(args, self.script)

        self.assertTrue((stage / "runtime" / "afopencl.dll").is_file())
        self.assertFalse((stage / "runtime" / "af.dll").exists())
        self.assertFalse((stage / "runtime" / "afcpu.dll").exists())
        manifest = json.loads(
            archive.with_suffix(".zip.manifest.json").read_text(encoding="utf-8")
        )
        self.assertEqual("backend_pack", manifest["signed"]["pack_kind"])
        self.assertEqual("opencl", manifest["signed"]["backend"])
        package_release.validate_pack_manifest(manifest)

    def create_plugin(self) -> Path:
        plugin = self.root / "plugins" / "simulation" / "mujoco"
        (plugin / "bin").mkdir(parents=True)
        (plugin / "assets").mkdir()
        (plugin / "plugin.json").write_text(json.dumps({
            "id": "com.cyxwiz.simulation.mujoco",
            "version": "1.0.0",
            "platforms": {"windows": {"library": "bin/mujoco_plugin.dll"}},
        }), encoding="utf-8")
        for name in ("mujoco_plugin.dll", "mujoco.dll", "fmt.dll"):
            (plugin / "bin" / name).write_bytes(name.encode("ascii"))
        (plugin / "bin" / "MUJOCO_LICENSE.txt").write_text("apache", encoding="ascii")
        # The plugin's own licence: not the Engine's (self.root / "LICENSE")
        (plugin / "LICENSE").write_text("the plugin's own licence", encoding="ascii")
        (plugin / "assets" / "cartpole.xml").write_text("<mujoco/>", encoding="ascii")
        # fmt.dll is a vcpkg runtime library the base build output carries
        vcpkg_bin = self.root / "build" / "vcpkg_installed" / "x64-windows" / "bin"
        vcpkg_bin.mkdir(parents=True, exist_ok=True)
        (vcpkg_bin / "fmt.dll").write_bytes(b"fmt.dll")
        return plugin

    @unittest.skipUnless(sys.platform == "win32", "Plugin packs are qualified on Windows first")
    def test_plugin_pack_ships_the_plugin_without_base_libraries(self) -> None:
        plugin = self.create_plugin()
        # The plugin's test targets copy mujoco.dll into the build output too:
        # it is still the plugin's own library, not one the base shares.
        (self.root / "build" / "bin" / "Release" / "mujoco.dll").write_bytes(b"mujoco.dll")
        args = self.artifact_args(
            "plugin", "--plugin-dir", str(plugin),
            "--base-pack-id", "cyxwiz-base-1.2.3-1-windows-x86_64",
            "--third-party-license", "MuJoCo=bin/MUJOCO_LICENSE.txt",
            "--generated-utc", "2026-11-06T12:00:00Z",
            "--signing-key-id", "release-2026", "--signature", "A" * 86,
        )

        stage, archive = package_release.build_package(args, self.script)

        self.assertTrue((stage / "bin" / "mujoco_plugin.dll").is_file())
        self.assertTrue((stage / "bin" / "mujoco.dll").is_file())
        # fmt.dll is a vcpkg library in the base's build output: the plugin uses that copy.
        self.assertFalse((stage / "bin" / "fmt.dll").exists())
        self.assertFalse((stage / "bin" / "MUJOCO_LICENSE.txt").exists())
        self.assertTrue((stage / "THIRD_PARTY_LICENSES" / "MuJoCo" / "MUJOCO_LICENSE.txt").is_file())
        self.assertTrue((stage / "assets" / "cartpole.xml").is_file())
        manifest = json.loads(archive.with_suffix(".zip.manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(2, manifest["schema_version"])
        signed = manifest["signed"]
        self.assertEqual("plugin_pack", signed["pack_kind"])
        self.assertEqual("com.cyxwiz.simulation.mujoco", signed["plugin_id"])
        # This plugin.json has no name or description: the manifest has neither
        self.assertNotIn("plugin_name", signed)
        self.assertNotIn("plugin_description", signed)
        # It lists no dependencies: no plugin_requires either
        self.assertNotIn("plugin_requires", signed)
        self.assertEqual("cyxwiz-base-1.2.3-1-windows-x86_64", signed["companion_base_id"])
        self.assertEqual("diagnostic", signed["support_status"])
        sources = {item["path"]: item["source"] for item in signed["components"]}
        self.assertEqual("plugin-runtime", sources["bin/mujoco.dll"])
        self.assertEqual("cyxwiz-plugin", sources["bin/mujoco_plugin.dll"])
        self.assertIn({"component": "mujoco", "path": "THIRD_PARTY_LICENSES/MuJoCo/MUJOCO_LICENSE.txt"},
                      signed["licenses"])
        # The pack's LICENSE is the plugin's own, signed as such; the Engine's is not shipped
        self.assertEqual("the plugin's own licence", (stage / "LICENSE").read_text(encoding="ascii"))
        self.assertNotEqual((self.root / "LICENSE").read_bytes(), (stage / "LICENSE").read_bytes())
        self.assertEqual("plugin-license", sources["LICENSE"])
        self.assertIn({"component": "plugin-license", "path": "LICENSE"}, signed["licenses"])
        package_release.validate_pack_manifest(manifest)

    @unittest.skipUnless(sys.platform == "win32", "Plugin packs are qualified on Windows first")
    def test_plugin_pack_needs_the_plugins_own_licence(self) -> None:
        plugin = self.create_plugin()
        (plugin / "LICENSE").unlink()
        # The Engine's LICENSE exists (setUp) and is never used in its place
        self.assertTrue((self.root / "LICENSE").is_file())
        with self.assertRaisesRegex(package_release.PackageError, r"has no LICENSE \(or LICENSE\.txt\)"):
            package_release.build_package(self.plugin_pack_args(plugin), self.script)
        (plugin / "LICENSE").write_bytes(b"")
        with self.assertRaisesRegex(package_release.PackageError, "LICENSE is empty"):
            package_release.build_package(self.plugin_pack_args(plugin), self.script)
        (plugin / "LICENSE").unlink()

        # LICENSE.txt is the plugin's licence too; the pack calls it LICENSE
        (plugin / "LICENSE.txt").write_text("the plugin's licence, as a .txt", encoding="ascii")
        stage, archive = package_release.build_package(self.plugin_pack_args(plugin), self.script)
        self.assertEqual("the plugin's licence, as a .txt", (stage / "LICENSE").read_text(encoding="ascii"))
        self.assertFalse((stage / "LICENSE.txt").exists())
        manifest = json.loads(archive.with_suffix(".zip.manifest.json").read_text(encoding="utf-8"))
        self.assertIn({"component": "plugin-license", "path": "LICENSE"}, manifest["signed"]["licenses"])
        package_release.validate_pack_manifest(manifest)

    def test_the_mujoco_plugin_folder_carries_the_licence_its_plugin_json_declares(self) -> None:
        folder = Path(__file__).resolve().parents[2] / "plugins" / "simulation" / "mujoco"
        declared = json.loads((folder / "plugin.json").read_text(encoding="utf-8"))["license"]
        text = package_release.plugin_license_file(folder).read_text(encoding="utf-8")
        self.assertEqual("Apache-2.0", declared)
        self.assertIn("Apache License", text)
        self.assertIn("Version 2.0, January 2004", text)

    def plugin_pack_args(self, plugin: Path) -> argparse.Namespace:
        return self.artifact_args(
            "plugin", "--plugin-dir", str(plugin),
            "--base-pack-id", "cyxwiz-base-1.2.3-1-windows-x86_64",
            "--third-party-license", "MuJoCo=bin/MUJOCO_LICENSE.txt",
            "--generated-utc", "2026-11-06T12:00:00Z",
            "--signing-key-id", "release-2026", "--signature", "A" * 86,
        )

    def set_plugin_json(self, plugin: Path, **fields: object) -> None:
        path = plugin / "plugin.json"
        document = json.loads(path.read_text(encoding="utf-8"))
        document.update(fields)
        path.write_text(json.dumps(document), encoding="utf-8")

    @unittest.skipUnless(sys.platform == "win32", "Plugin packs are qualified on Windows first")
    def test_plugin_pack_manifest_carries_the_plugins_name_and_description(self) -> None:
        plugin = self.create_plugin()
        self.set_plugin_json(
            plugin, id="org.example.fluid-lab", name="Fluid Lab",
            description="Fluid simulation: tanks, pipes and pumps.",
        )

        _, archive = package_release.build_package(self.plugin_pack_args(plugin), self.script)

        manifest = json.loads(archive.with_suffix(".zip.manifest.json").read_text(encoding="utf-8"))
        signed = manifest["signed"]
        self.assertEqual("org.example.fluid-lab", signed["plugin_id"])
        self.assertEqual("Fluid Lab", signed["plugin_name"])
        self.assertEqual("Fluid simulation: tanks, pipes and pumps.", signed["plugin_description"])
        package_release.validate_pack_manifest(manifest)

    @unittest.skipUnless(sys.platform == "win32", "Plugin packs are qualified on Windows first")
    def test_plugin_pack_manifest_carries_the_plugins_dependencies(self) -> None:
        plugin = self.create_plugin()
        self.set_plugin_json(plugin, id="com.example.world-editor")
        for dependencies, expected in (
            # The ids alone, sorted; two version limits on one plugin name it once
            ([{"id": "org.example.fluid-lab", "version": "*"}, {"id": "com.example.robot-worlds"}],
             ["com.example.robot-worlds", "org.example.fluid-lab"]),
            ([{"id": "com.example.robot-worlds", "version": ">=1.0.0"},
              {"id": "com.example.robot-worlds", "version": "<2.0.0"}],
             ["com.example.robot-worlds"]),
            # None: the field is left out
            ([], None),
            (None, None),
        ):
            self.set_plugin_json(plugin, dependencies=dependencies)
            _, archive = package_release.build_package(self.plugin_pack_args(plugin), self.script)
            manifest = json.loads(archive.with_suffix(".zip.manifest.json").read_text(encoding="utf-8"))
            package_release.validate_pack_manifest(manifest)
            self.assertEqual(expected, manifest["signed"].get("plugin_requires"))
            self.assertEqual(expected is not None, "plugin_requires" in manifest["signed"])

    @unittest.skipUnless(sys.platform == "win32", "Plugin packs are qualified on Windows first")
    def test_plugin_pack_refuses_dependencies_it_cannot_sign(self) -> None:
        plugin = self.create_plugin()
        self.set_plugin_json(plugin, id="com.example.world-editor")
        for dependencies, message in (
            ({"id": "com.example.robot-worlds"}, "\"dependencies\" is not a list"),
            (["com.example.robot-worlds"], "has no plugin id"),
            ([{"version": ">=1.0.0"}], "has no plugin id"),
            ([{"id": ""}], "has no plugin id"),
            ([{"id": 7}], "has no plugin id"),
            ([{"id": "com.example.Robot Worlds"}], "is not a canonical identifier"),
            ([{"id": "com.example.world-editor"}], "must not name the pack's own plugin"),
        ):
            self.set_plugin_json(plugin, dependencies=dependencies)
            with self.assertRaisesRegex(package_release.PackageError, message):
                package_release.build_package(self.plugin_pack_args(plugin), self.script)

    @unittest.skipUnless(sys.platform == "win32", "Plugin packs are qualified on Windows first")
    def test_packaging_signs_a_plugin_manifest_with_a_non_ascii_name(self) -> None:
        """Python's half of the cross-language round trip.

        Packaging and the release signing step sign a plugin manifest whose
        name and description are not ASCII; the bytes signed are the canonical
        bytes. The C++ half (test_backend_pack_metadata_verifier.cpp) verifies
        the committed copy of such a manifest,
        fixtures/plugin-manifest-non-ascii, with the bootstrapper's verifier.
        CYXWIZ_WRITE_PLUGIN_MANIFEST_FIXTURE=1 rewrites that copy from this
        run (a key made for the run and thrown away; only its public half is
        kept, in the fixture's trust file).
        """
        openssl = shutil.which("openssl")
        if openssl is None:
            self.skipTest("OpenSSL is not available")
        plugin = self.create_plugin()
        self.set_plugin_json(
            plugin, id="org.example.simulacion", name=NON_ASCII_PLUGIN_NAME,
            description=NON_ASCII_PLUGIN_DESCRIPTION, dependencies=FIXTURE_PLUGIN_DEPENDENCIES,
        )
        args = self.artifact_args(
            "plugin", "--plugin-dir", str(plugin),
            "--base-pack-id", "cyxwiz-base-1.2.3-1-windows-x86_64",
            "--third-party-license", "MuJoCo=bin/MUJOCO_LICENSE.txt",
            "--generated-utc", "2026-11-06T12:00:00Z",
        )
        _, archive = package_release.build_package(args, self.script)
        assert archive is not None
        manifest_path = archive.with_suffix(".zip.manifest.json")
        private_key = self.root / "fixture-ed25519.pem"
        subprocess.run(
            [openssl, "genpkey", "-algorithm", "ED25519", "-out", str(private_key)],
            check=True, capture_output=True,
        )
        self.assertEqual(0, sign_pack_manifest.main([
            str(manifest_path), "--private-key", str(private_key),
            "--key-id", "pack-fixture", "--openssl", openssl,
        ]))

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        package_release.validate_pack_manifest(manifest)
        self.assertEqual(NON_ASCII_PLUGIN_NAME, manifest["signed"]["plugin_name"])
        self.assertEqual(NON_ASCII_PLUGIN_DESCRIPTION, manifest["signed"]["plugin_description"])
        self.assertEqual(FIXTURE_PLUGIN_REQUIRES, manifest["signed"]["plugin_requires"])
        signed_bytes = archive.with_suffix(".zip.signed.json").read_bytes()
        self.assertEqual(package_release.canonical_json_bytes(manifest["signed"]), signed_bytes)
        # The canonical bytes carry the text as UTF-8, not as \u escapes
        self.assertIn(NON_ASCII_PLUGIN_NAME.encode("utf-8"), signed_bytes)

        if os.environ.get("CYXWIZ_WRITE_PLUGIN_MANIFEST_FIXTURE") == "1":
            public_der = subprocess.run(
                [openssl, "pkey", "-in", str(private_key), "-pubout", "-outform", "DER"],
                check=True, capture_output=True,
            ).stdout
            public_key = base64.urlsafe_b64encode(public_der[-32:]).decode("ascii").rstrip("=")
            PLUGIN_MANIFEST_FIXTURE.mkdir(parents=True, exist_ok=True)
            (PLUGIN_MANIFEST_FIXTURE / "manifest.json").write_bytes(manifest_path.read_bytes())
            (PLUGIN_MANIFEST_FIXTURE / "signed.json").write_bytes(signed_bytes)
            (PLUGIN_MANIFEST_FIXTURE / "trusted-keys.json").write_text(json.dumps({
                "schema_version": 1,
                "keys": [{"key_id": "pack-fixture", "algorithm": "ed25519", "public_key": public_key,
                          "roles": ["pack"], "revoked": False}],
            }, indent=2) + "\n", encoding="ascii", newline="\n")

    def test_the_committed_non_ascii_plugin_manifest_is_what_python_signs(self) -> None:
        # The copy the C++ verifier test accepts: its signed bytes are still
        # the canonical bytes of its signed body, as this Python writes them.
        manifest = json.loads((PLUGIN_MANIFEST_FIXTURE / "manifest.json").read_text(encoding="utf-8"))
        package_release.validate_pack_manifest(manifest)
        self.assertEqual(2, manifest["schema_version"])
        self.assertEqual(NON_ASCII_PLUGIN_NAME, manifest["signed"]["plugin_name"])
        self.assertEqual(NON_ASCII_PLUGIN_DESCRIPTION, manifest["signed"]["plugin_description"])
        self.assertEqual(FIXTURE_PLUGIN_REQUIRES, manifest["signed"]["plugin_requires"])
        self.assertEqual(
            (PLUGIN_MANIFEST_FIXTURE / "signed.json").read_bytes(),
            package_release.canonical_json_bytes(manifest["signed"]),
        )
        self.assertEqual("pack-fixture", manifest["signatures"][0]["key_id"])
        trust = json.loads((PLUGIN_MANIFEST_FIXTURE / "trusted-keys.json").read_text(encoding="ascii"))
        self.assertEqual(["pack-fixture"], [key["key_id"] for key in trust["keys"]])

    @unittest.skipUnless(sys.platform == "win32", "Plugin packs are qualified on Windows first")
    def test_plugin_pack_carries_the_programs_plugin_json_lists(self) -> None:
        plugin = self.create_plugin()
        for name, data in (
            ("viewer/viewer.exe", b"program"), ("viewer/fmt.dll", b"its own copy"),
            ("viewer/data/scene.txt", b"scene"), ("tool/tool", b"no suffix"), ("unlisted/x.exe", b"x"),
            ("elsewhere/run", b"another system's"),
        ):
            (plugin / "programs" / name).parent.mkdir(parents=True, exist_ok=True)
            (plugin / "programs" / name).write_bytes(data)
        self.set_plugin_json(plugin, programs=[
            {"id": "viewer", "name": "Viewer", "entry": {"windows": "programs/viewer/viewer.exe"},
             "stays_open": True},
            {"id": "tool", "name": "Tool", "entry": {"windows": "programs/tool/tool"}},
            {"id": "elsewhere", "name": "Elsewhere", "entry": {"linux": "programs/elsewhere/run"}},
        ])

        stage, archive = package_release.build_package(self.plugin_pack_args(plugin), self.script)

        # The program's own copy of a library the base has stays: it runs on its own
        self.assertEqual(b"its own copy", (stage / "programs" / "viewer" / "fmt.dll").read_bytes())
        self.assertFalse((stage / "bin" / "fmt.dll").exists())
        self.assertFalse((stage / "programs" / "unlisted").exists())
        self.assertFalse((stage / "programs" / "elsewhere").exists())
        manifest = json.loads(archive.with_suffix(".zip.manifest.json").read_text(encoding="utf-8"))
        package_release.validate_pack_manifest(manifest)
        components = {item["path"]: item for item in manifest["signed"]["components"]}
        self.assertTrue(components["programs/viewer/viewer.exe"]["executable"])
        self.assertTrue(components["programs/tool/tool"]["executable"])
        self.assertFalse(components["programs/viewer/data/scene.txt"]["executable"])
        self.assertEqual("plugin-program", components["programs/viewer/data/scene.txt"]["source"])

        # Files beside a program need a notice, as libraries beside the plugin do
        (plugin / "bin" / "mujoco.dll").unlink()
        with self.assertRaisesRegex(package_release.PackageError, "programs bring files of their own"):
            package_release.build_package(self.artifact_args(
                "plugin", "--plugin-dir", str(plugin),
                "--base-pack-id", "cyxwiz-base-1.2.3-1-windows-x86_64",
                "--generated-utc", "2026-11-06T12:00:00Z",
                "--signing-key-id", "release-2026", "--signature", "A" * 86,
            ), self.script)

    @unittest.skipUnless(sys.platform == "win32", "Plugin packs are qualified on Windows first")
    def test_plugin_pack_refuses_programs_the_engine_would_refuse(self) -> None:
        plugin = self.create_plugin()
        (plugin / "programs" / "p").mkdir(parents=True)
        (plugin / "programs" / "p" / "p.exe").write_bytes(b"program")
        good = {"id": "p", "name": "P", "entry": {"windows": "programs/p/p.exe"}}
        for programs, message in (
            ({"id": "p"}, "is not a list"),
            ([{**good, "id": "a/b"}], "is not a plain name"),
            ([{**good, "id": ".."}], "is not a plain name"),
            ([{**good, "id": "a."}], "is not a plain name"),
            ([{"name": "P"}], "is not a plain name"),
            ([good, good], "twice"),
            ([{**good, "name": ""}], "has no name"),
            ([{"id": "p", "name": "P"}], "has no entry"),
            ([{**good, "entry": {}}], "has no entry"),
            ([{**good, "entry": {"windows": "programs/p/run.Bat"}}], "is a batch file"),
            ([{**good, "entry": {"windows": "programs/p/p.exe "}}], "is not a file under"),
            ([{**good, "stays_open": "yes"}], "is not true or false"),
            ([{**good, "used_by": "org.other"}], "is not a list of plugin ids"),
            ([{**good, "entry": {"windows": "bin/mujoco_plugin.dll"}}], "is not a file under"),
            ([{**good, "entry": {"windows": "programs/p/../../LICENSE"}}], "is not a file under"),
            ([{**good, "entry": {"linux": "programs/p/..\\x"}}], "is not a file under"),
            ([{**good, "entry": {"windows": "C:/Windows/notepad.exe"}}], "is not a file under"),
            ([{**good, "entry": {"windows": "programs/p/gone.exe"}}], "Missing program p"),
        ):
            self.set_plugin_json(plugin, programs=programs)
            with self.assertRaisesRegex(package_release.PackageError, message):
                package_release.build_package(self.plugin_pack_args(plugin), self.script)

    @unittest.skipUnless(sys.platform == "win32", "Plugin packs are qualified on Windows first")
    def test_plugin_pack_refuses_a_name_it_cannot_sign(self) -> None:
        plugin = self.create_plugin()
        for fields, message in (
            ({"name": "Fluid\nLab"}, "plugin.json name contains a control character"),
            ({"name": "Fluid\u0085Lab"}, "plugin.json name contains a control character"),
            # A lone surrogate ("\ud800" in plugin.json): refused, not a traceback
            ({"name": "Fluid\ud800Lab"}, "plugin.json name is not valid Unicode text"),
            ({"name": "\u00a0  "}, "plugin.json name is blank"),
            ({"description": " "}, "plugin.json description is blank"),
            ({"name": "Fluid\u202eLab"}, "plugin.json name contains an invisible or direction-changing character"),
            ({"description": "Fluids\u200b."}, "plugin.json description contains an invisible"),
            ({"name": ["Fluid Lab"]}, "plugin.json name must be a non-empty string"),
            ({"description": "x" * 600}, "plugin.json description is longer than"),
        ):
            self.set_plugin_json(plugin, **{"name": "Fluid Lab", "description": "Fluids.", **fields})
            with self.assertRaisesRegex(package_release.PackageError, message):
                package_release.build_package(self.plugin_pack_args(plugin), self.script)

    @unittest.skipUnless(sys.platform == "win32", "Plugin packs are qualified on Windows first")
    def test_plugin_pack_needs_the_vcpkg_root_to_leave_libraries_to_the_base(self) -> None:
        plugin = self.create_plugin()
        shutil.rmtree(self.root / "build" / "vcpkg_installed" / "x64-windows" / "bin")
        values = (
            "plugin", "--plugin-dir", str(plugin),
            "--base-pack-id", "cyxwiz-base-1.2.3-1-windows-x86_64",
            "--third-party-license", "MuJoCo=bin/MUJOCO_LICENSE.txt",
        )
        # Without the vcpkg runtime list nothing tells fmt.dll (shared) from a plugin library
        with self.assertRaisesRegex(package_release.PackageError, "--vcpkg-installed-dir"):
            package_release.build_package(self.args(*values), self.script)
        # An explicit root decides it
        vcpkg = self.root / "other-vcpkg"
        (vcpkg / "x64-windows" / "bin").mkdir(parents=True)
        (vcpkg / "x64-windows" / "bin" / "fmt.dll").write_bytes(b"fmt.dll")
        stage, _ = package_release.build_package(
            self.args(*values, "--vcpkg-installed-dir", str(vcpkg)), self.script)
        self.assertFalse((stage / "bin" / "fmt.dll").exists())
        self.assertTrue((stage / "bin" / "mujoco.dll").is_file())

    @unittest.skipUnless(sys.platform == "win32", "Plugin packs are qualified on Windows first")
    def test_plugin_pack_requires_its_plugin_folder_and_notice(self) -> None:
        with self.assertRaisesRegex(package_release.PackageError, "--plugin-dir"):
            package_release.build_package(self.args("plugin"), self.script)
        plugin = self.create_plugin()
        with self.assertRaisesRegex(package_release.PackageError, "NAME=PATH"):
            package_release.build_package(
                self.args("plugin", "--plugin-dir", str(plugin), "--third-party-license", "MuJoCo"),
                self.script)
        with self.assertRaisesRegex(package_release.PackageError, "MuJoCo notice"):
            package_release.build_package(
                self.args("plugin", "--plugin-dir", str(plugin),
                          "--third-party-license", "MuJoCo=bin/missing.txt"),
                self.script)
        # A notice NAME is a pack folder; its PATH stays inside the plugin
        with self.assertRaisesRegex(package_release.PackageError, "NAME must be"):
            package_release.build_package(
                self.args("plugin", "--plugin-dir", str(plugin),
                          "--third-party-license", "../escape=bin/MUJOCO_LICENSE.txt"),
                self.script)
        (self.root / "outside.txt").write_text("x", encoding="ascii")
        with self.assertRaisesRegex(package_release.PackageError, "outside --plugin-dir"):
            package_release.build_package(
                self.args("plugin", "--plugin-dir", str(plugin),
                          "--third-party-license", "Outside=../../../outside.txt"),
                self.script)
        # Third-party runtime libraries (mujoco.dll) need a notice
        with self.assertRaisesRegex(package_release.PackageError, "no notice"):
            package_release.build_package(
                self.artifact_args("plugin", "--plugin-dir", str(plugin),
                                   "--base-pack-id", "cyxwiz-base-1.2.3-1-windows-x86_64",
                                   "--stage-only"),
                self.script)

    @unittest.skipUnless(sys.platform == "win32", "Plugin packs are qualified on Windows first")
    def test_plugin_pack_support_promotion_changes_only_its_status(self) -> None:
        plugin = self.create_plugin()
        args = self.artifact_args(
            "plugin", "--plugin-dir", str(plugin),
            "--base-pack-id", "cyxwiz-base-1.2.3-1-windows-x86_64",
            "--third-party-license", "MuJoCo=bin/MUJOCO_LICENSE.txt",
            "--generated-utc", "2026-11-06T12:00:00Z",
            "--signing-key-id", "diagnostic-2026", "--signature", "A" * 86,
        )
        _, archive = package_release.build_package(args, self.script)
        assert archive is not None
        source = archive.with_suffix(".zip.manifest.json")
        source_document = json.loads(source.read_text(encoding="utf-8"))
        output = self.root / "supported" / source.name

        manifest, signature_input = prepare_pack_support_promotion.prepare(source, output)

        promoted = json.loads(manifest.read_text(encoding="utf-8"))
        # Schema 2 keeps the status at the top level; nothing else changes
        expected = json.loads(json.dumps(source_document["signed"]))
        expected["support_status"] = "supported"
        self.assertEqual(expected, promoted["signed"])
        self.assertEqual(2, promoted["schema_version"])
        self.assertNotIn("compatibility", promoted["signed"])
        self.assertEqual([], promoted["signatures"])
        self.assertEqual(
            package_release.canonical_json_bytes(promoted["signed"]),
            signature_input.read_bytes(),
        )
        self.assertEqual("diagnostic", source_document["signed"]["support_status"])

        # Once signed, a supported plugin manifest is not a promotion candidate
        promoted["signatures"] = [{"key_id": "release-2026", "algorithm": "ed25519", "value": "A" * 86}]
        manifest.write_text(json.dumps(promoted, indent=2) + "\n", encoding="utf-8")
        with self.assertRaisesRegex(prepare_pack_support_promotion.PromotionError, "Only a diagnostic"):
            prepare_pack_support_promotion.prepare_document(manifest)

    def cuda_pack_args(self):
        notices = self.root / "nvidia-notices"
        notices.mkdir()
        (notices / "EULA.txt").write_text("nvidia eula", encoding="ascii")
        return self.args(
            "pack",
            "--backend",
            "cuda",
            "--arrayfire-dir",
            str(self.create_arrayfire(cuda=True)),
            "--nvidia-runtime-license-dir",
            str(notices),
        )

    def test_cuda_pack_carries_the_nvidia_provider_module(self) -> None:
        # The NVIDIA provider is a module of its own (TOFIX178 1.0(c)): it
        # needs the CUDA libraries, so it ships beside afcuda in the CUDA pack.
        module = self.root / "build" / "bin" / "Release" / "cyxwiz-nvidia-provider.dll"
        module.write_bytes(b"provider")

        stage, _archive = package_release.build_package(self.cuda_pack_args(), self.script)

        self.assertTrue((stage / "runtime" / "afcuda.dll").is_file())
        self.assertEqual(b"provider", (stage / "runtime" / "cyxwiz-nvidia-provider.dll").read_bytes())

    def test_cuda_pack_without_the_nvidia_provider_module_fails(self) -> None:
        # The registry of record ships the NVIDIA provider on CUDA
        with self.assertRaisesRegex(package_release.PackageError, "CYXWIZ_ENABLE_NVIDIA_DNN_PROVIDER=ON"):
            package_release.build_package(self.cuda_pack_args(), self.script)

    def opencl_pack_args(self):
        return self.args("pack", "--backend", "opencl", "--arrayfire-dir", str(self.create_arrayfire(opencl=True)))

    def oneapi_pack_args(self):
        return self.args(
            "pack", "--backend", "oneapi", "--arrayfire-dir", str(self.create_arrayfire(oneapi=True)),
            "--intel-runtime-license-dir", str(self.create_runtime_licenses()),
        )

    def test_opencl_pack_carries_the_opencl_provider_module_when_built(self) -> None:
        # A module of its own since the compute path standard's S3
        (self.root / "build" / "bin" / "Release" / "cyxwiz-opencl-provider.dll").write_bytes(b"opencl provider")

        with mock.patch("builtins.print") as printed:
            stage, _archive = package_release.build_package(self.opencl_pack_args(), self.script)

        self.assertEqual(b"opencl provider", (stage / "runtime" / "cyxwiz-opencl-provider.dll").read_bytes())
        self.assertFalse((stage / "runtime" / "cyxwiz-nvidia-provider.dll").exists())
        lines = [call.args[0] for call in printed.call_args_list]
        self.assertIn(
            "[PROVIDER] opencl pack: cyxwiz.opencl-cell (experimental) from cyxwiz-opencl-provider.dll", lines
        )

    def test_opencl_pack_without_its_experimental_provider_says_so(self) -> None:
        # Its registry rows are experimental: the pack goes without it, and says so
        with mock.patch("builtins.print") as printed:
            stage, _archive = package_release.build_package(self.opencl_pack_args(), self.script)

        self.assertTrue((stage / "runtime" / "afopencl.dll").is_file())
        self.assertFalse((stage / "runtime" / "cyxwiz-opencl-provider.dll").exists())
        lines = [call.args[0] for call in printed.call_args_list]
        self.assertTrue(
            any(line.startswith("[PROVIDER] opencl pack: cyxwiz.opencl-cell (experimental) not carried: this build "
                                "did not make cyxwiz-opencl-provider") for line in lines),
            lines,
        )

    def test_oneapi_pack_carries_the_oneapi_kernels_when_built(self) -> None:
        (self.root / "build" / "bin" / "Release" / "cyxwiz-oneapi-kernels.dll").write_bytes(b"kernels")

        stage, _archive = package_release.build_package(self.oneapi_pack_args(), self.script)

        self.assertTrue((stage / "runtime" / "afoneapi.dll").is_file())
        self.assertEqual(b"kernels", (stage / "runtime" / "cyxwiz-oneapi-kernels.dll").read_bytes())

    def test_a_shipped_registry_row_makes_its_module_required(self) -> None:
        # The rule is read from the registry of record, not from a list: make
        # one OpenCL row shipped and the OpenCL pack must carry the module
        header = self.root / "cyxwiz-backend" / "include" / "cyxwiz" / "gpu_execution_modes.h"
        text = header.read_text(encoding="utf-8")
        row = "CYXWIZ_COMPUTE_PATH(Recurrent, OPENCL, NativeProvider, Opencl, Experimental,"
        self.assertIn(row, text)
        header.write_text(text.replace(row, row.replace("Experimental", "Shipped")), encoding="utf-8")

        with self.assertRaisesRegex(
            package_release.PackageError,
            "ships it on OPENCL, so the opencl pack must carry it; configure the build with "
            "-DCYXWIZ_ENABLE_OPENCL_DNN_PROVIDER=ON",
        ):
            package_release.build_package(self.opencl_pack_args(), self.script)

    def test_a_provider_without_a_known_module_fails_packaging(self) -> None:
        header = self.root / "cyxwiz-backend" / "include" / "cyxwiz" / "gpu_execution_modes.h"
        text = header.read_text(encoding="utf-8")
        constant = 'Opencl = "cyxwiz.opencl-cell";'
        self.assertIn(constant, text)
        header.write_text(text.replace(constant, 'Opencl = "cyxwiz.another-cell";'), encoding="utf-8")

        with self.assertRaisesRegex(package_release.PackageError, "cyxwiz.another-cell.*PROVIDER_MODULES"):
            package_release.build_package(self.opencl_pack_args(), self.script)

    def test_pack_providers_follow_the_registry_of_record(self) -> None:
        # The real registry: NVIDIA shipped on CUDA; OpenCL and oneAPI experimental
        providers = {
            backend: [(entry.provider, entry.status) for entry in package_release.pack_providers(self.root, backend)]
            for backend in ("cuda", "opencl", "oneapi", "cpu")
        }
        self.assertEqual([("cyxwiz.nvidia-cublas-cell", "Shipped")], providers["cuda"])
        self.assertEqual([("cyxwiz.opencl-cell", "Experimental")], providers["opencl"])
        self.assertEqual([("cyxwiz.oneapi-sycl-attention", "Experimental")], providers["oneapi"])
        self.assertEqual([], providers["cpu"])

    def test_minimal_leaves_every_provider_module_to_its_pack(self) -> None:
        build = self.root / "build" / "bin" / "Release"
        for name in ("cyxwiz-nvidia-provider.dll", "cyxwiz-opencl-provider.dll", "cyxwiz-oneapi-kernels.dll"):
            (build / name).write_bytes(b"provider")

        stage, _archive = package_release.build_package(self.args("minimal"), self.script)

        self.assertTrue((stage / "cyxwiz-backend.dll").is_file())
        for name in ("cyxwiz-nvidia-provider.dll", "cyxwiz-opencl-provider.dll", "cyxwiz-oneapi-kernels.dll"):
            self.assertFalse((stage / name).exists(), name)

    def test_pack_profile_requires_one_optional_backend(self) -> None:
        args = self.args("pack", "--arrayfire-dir", str(self.create_arrayfire()))
        with self.assertRaisesRegex(package_release.PackageError, "requires exactly one"):
            package_release.build_package(args, self.script)

    def test_pack_stage_only_does_not_emit_archive(self) -> None:
        args = self.args(
            "pack",
            "--backend",
            "opencl",
            "--arrayfire-dir",
            str(self.create_arrayfire(opencl=True)),
        )

        stage, archive = package_release.build_package(args, self.script)

        self.assertTrue((stage / "runtime" / "afopencl.dll").is_file())
        self.assertIsNone(archive)

    def test_signing_rejects_tampered_canonical_input(self) -> None:
        args = self.artifact_args(
            "pack",
            "--backend",
            "opencl",
            "--arrayfire-dir",
            str(self.create_arrayfire(opencl=True)),
            "--generated-utc",
            "2026-08-13T20:00:00Z",
        )
        _, archive = package_release.build_package(args, self.script)
        assert archive is not None
        archive.with_suffix(".zip.signed.json").write_bytes(b"tampered")

        with self.assertRaisesRegex(sign_pack_manifest.SigningError, "does not match"):
            sign_pack_manifest.load_signature_input(
                archive.with_suffix(".zip.manifest.json")
            )

    def test_support_promotion_changes_only_status_and_requires_resigning(self) -> None:
        args = self.artifact_args(
            "pack",
            "--backend",
            "opencl",
            "--arrayfire-dir",
            str(self.create_arrayfire(opencl=True)),
            "--generated-utc",
            "2026-08-13T20:00:00Z",
            "--signing-key-id",
            "diagnostic-2026",
            "--signature",
            "A" * 86,
        )
        _, archive = package_release.build_package(args, self.script)
        assert archive is not None
        source = archive.with_suffix(".zip.manifest.json")
        source_document = json.loads(source.read_text(encoding="utf-8"))
        output = self.root / "supported" / source.name

        manifest, signature_input = prepare_pack_support_promotion.prepare(
            source, output
        )

        promoted = json.loads(manifest.read_text(encoding="utf-8"))
        expected = json.loads(json.dumps(source_document["signed"]))
        expected["compatibility"]["support_status"] = "supported"
        self.assertEqual(expected, promoted["signed"])
        self.assertEqual([], promoted["signatures"])
        self.assertEqual(
            package_release.canonical_json_bytes(promoted["signed"]),
            signature_input.read_bytes(),
        )
        self.assertEqual(
            "diagnostic",
            source_document["signed"]["compatibility"]["support_status"],
        )

    def test_support_promotion_rejects_changed_signature_input(self) -> None:
        args = self.artifact_args(
            "pack",
            "--backend",
            "opencl",
            "--arrayfire-dir",
            str(self.create_arrayfire(opencl=True)),
            "--generated-utc",
            "2026-08-13T20:00:00Z",
            "--signing-key-id",
            "diagnostic-2026",
            "--signature",
            "A" * 86,
        )
        _, archive = package_release.build_package(args, self.script)
        assert archive is not None
        source = archive.with_suffix(".zip.manifest.json")
        archive.with_suffix(".zip.signed.json").write_bytes(b"changed")

        with self.assertRaisesRegex(
            prepare_pack_support_promotion.PromotionError,
            "does not match",
        ):
            prepare_pack_support_promotion.prepare_document(source)

    def test_openssl_release_step_signs_and_self_verifies_manifest(self) -> None:
        openssl = shutil.which("openssl")
        if openssl is None:
            self.skipTest("OpenSSL is not available")
        args = self.artifact_args(
            "pack",
            "--backend",
            "opencl",
            "--arrayfire-dir",
            str(self.create_arrayfire(opencl=True)),
            "--generated-utc",
            "2026-08-13T20:00:00Z",
        )
        _, archive = package_release.build_package(args, self.script)
        assert archive is not None
        manifest_path = archive.with_suffix(".zip.manifest.json")
        private_key = self.root / "release-ed25519.pem"
        subprocess.run(
            [openssl, "genpkey", "-algorithm", "ED25519", "-out", str(private_key)],
            check=True,
            capture_output=True,
        )

        result = sign_pack_manifest.main(
            [
                str(manifest_path),
                "--private-key",
                str(private_key),
                "--key-id",
                "release-2026",
                "--openssl",
                openssl,
            ]
        )

        self.assertEqual(0, result)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        package_release.validate_pack_manifest(manifest)
        self.assertEqual("release-2026", manifest["signatures"][0]["key_id"])


if __name__ == "__main__":
    unittest.main()
