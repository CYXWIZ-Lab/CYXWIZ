from __future__ import annotations

import importlib.util
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
import stat
import zipfile
from unittest import mock


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "verify_cpu_base_package.py"
SPEC = importlib.util.spec_from_file_location("verify_cpu_base_package", SCRIPT)
assert SPEC and SPEC.loader
verify_cpu_base_package = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = verify_cpu_base_package
SPEC.loader.exec_module(verify_cpu_base_package)


class CpuBasePackageVerifierTests(unittest.TestCase):
    @unittest.skipIf(os.name == "nt", "Windows does not expose POSIX execute modes")
    def test_safe_extract_restores_native_executable_mode(self) -> None:
        with tempfile.TemporaryDirectory(prefix="cyxwiz-cpu-base-") as temporary:
            root = Path(temporary)
            archive = root / "native.zip"
            info = zipfile.ZipInfo("cyxwiz-runtime-bootstrapper")
            info.create_system = 3
            info.external_attr = 0o755 << 16
            with zipfile.ZipFile(archive, "w") as package:
                package.writestr(info, b"native")

            destination = root / "extracted"
            verify_cpu_base_package.safe_extract(archive, destination)

            mode = (destination / info.filename).stat().st_mode
            self.assertTrue(mode & stat.S_IXUSR)

    def test_unsigned_ci_manifest_is_structurally_validated(self) -> None:
        with tempfile.TemporaryDirectory(prefix="cyxwiz-cpu-base-") as temporary:
            root = Path(temporary)
            archive = root / "base.zip"
            with zipfile.ZipFile(archive, "w") as package:
                package.writestr("payload.txt", "payload")
            signed = {
                "pack_id": "cyxwiz-base-0.2.0-1-win64-x86_64",
                "pack_kind": "base",
                "backend": "cpu",
                "package_version": "1",
                "platform": "win64",
                "architecture": "x86_64",
                "runtime_set_id": "arrayfire-3.10.0-win64-x86_64-v1",
                "cyxwiz_release": {"minimum": "0.2.0", "maximum": "0.2.0"},
                "arrayfire": {"version": "3.10.0", "abi": "arrayfire-3.10"},
                "companion_base_id": None,
                "conflicts": [],
                "compatibility": {
                    "device_kinds": ["cpu"],
                    "cpu_features": [],
                    "provider_types": ["arrayfire-cpu"],
                    "minimum_driver_versions": {},
                    "tested_driver_ranges": {},
                    "minimum_identity_confidence": "backend_local",
                    "recommendation_targets": [],
                    "operation_matrix_id": "cyxwiz-route-qualification-v1",
                    "training_scope": ["released-operation-matrix"],
                    "support_status": "diagnostic",
                },
                "components": [{
                    "path": "payload.txt",
                    "size": 7,
                    "sha256": verify_cpu_base_package.hashlib.sha256(
                        b"payload"
                    ).hexdigest(),
                    "source": "fixture",
                    "executable": False,
                }],
                "licenses": [{"component": "runtime", "path": "payload.txt"}],
                "archive": {
                    "file_name": archive.name,
                    "size": archive.stat().st_size,
                    "sha256": verify_cpu_base_package.sha256_file(archive),
                },
                "generated_utc": "2026-08-20T00:00:00Z",
            }
            manifest = {
                "schema_version": 1,
                "kind": "cyxwiz-backend-pack-manifest",
                "signed": signed,
                "signatures": [],
            }
            manifest_path = archive.with_suffix(".zip.manifest.json")
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            archive.with_suffix(".zip.signed.json").write_bytes(
                verify_cpu_base_package.canonical_json_bytes(signed)
            )
            fixture_target = mock.Mock(platform="win64", architecture="x86_64")
            with mock.patch.object(
                verify_cpu_base_package,
                "detect_backend_pack_target",
                return_value=fixture_target,
            ):
                loaded = verify_cpu_base_package.load_manifest(
                    manifest_path, archive
                )
            self.assertEqual([], loaded["signatures"])

    def test_engine_smoke_requires_explicit_cpu_and_isolation_evidence(self) -> None:
        verify_cpu_base_package.parse_engine_smoke(
            "package_smoke schema=1 status=pass effective_backend=cpu "
            "effective_device=0 runtime_isolation=pass checksum=70\n"
        )
        with self.assertRaisesRegex(
            verify_cpu_base_package.CpuBaseSmokeError, "did not report"
        ):
            verify_cpu_base_package.parse_engine_smoke(
                "package_smoke schema=1 status=pass effective_backend=cpu\n"
            )

    def test_probe_parser_rejects_cpu_fallback_masquerading_as_route(self) -> None:
        passing = (
            "probe_result schema=1 backend=cpu device_id=0 operation=constant "
            "status=pass effective_backend=1 effective_device=0\n"
        )
        verify_cpu_base_package.parse_probe(passing, "constant")
        with self.assertRaisesRegex(
            verify_cpu_base_package.CpuBaseSmokeError, "did not pass"
        ):
            verify_cpu_base_package.parse_probe(
                passing.replace("backend=cpu", "backend=opencl"), "constant"
            )

    def test_runtime_module_audit_requires_cpu_closure_inside_base(self) -> None:
        with tempfile.TemporaryDirectory(prefix="cyxwiz-cpu-base-") as temporary:
            base = Path(temporary) / "base"
            runtime = base / "arrayfire" / "bin"
            runtime.mkdir(parents=True)
            modules = []
            for name in ("af.dll", "afcpu.dll", "mkl_rt.2.dll"):
                path = runtime / name
                path.write_bytes(b"fixture")
                modules.append(
                    f"runtime_module point=completed name={name} path='{path}'"
                )
            observed = verify_cpu_base_package.audit_runtime_modules(
                "\n".join(modules), base
            )
            self.assertEqual(3, len(observed))

    def test_runtime_module_audit_rejects_external_module(self) -> None:
        with tempfile.TemporaryDirectory(prefix="cyxwiz-cpu-base-") as temporary:
            root = Path(temporary)
            base = root / "base"
            base.mkdir()
            external = root / "af.dll"
            external.write_bytes(b"fixture")
            output = (
                f"runtime_module point=completed name=af.dll path='{external}'"
            )
            with self.assertRaisesRegex(
                verify_cpu_base_package.CpuBaseSmokeError, "outside CPU base"
            ):
                verify_cpu_base_package.audit_runtime_modules(output, base)

    def test_macos_audit_rejects_any_non_system_absolute_dependency(self) -> None:
        with tempfile.TemporaryDirectory(prefix="cyxwiz-cpu-base-") as temporary:
            base = Path(temporary) / "base"
            runtime = base / "arrayfire" / "lib"
            runtime.mkdir(parents=True)
            for name in (
                "libaf.dylib",
                "libaf.3.dylib",
                "libafcpu.dylib",
                "libafcpu.3.dylib",
            ):
                (runtime / name).write_bytes(b"\xcf\xfa\xed\xfe" + b"fixture")
            output = (
                f"{runtime / 'libaf.dylib'}:\n"
                "\t/Applications/vendor/lib/libvendor.dylib "
                "(compatibility version 1.0.0, current version 1.0.0)\n"
            )
            completed = verify_cpu_base_package.subprocess.CompletedProcess(
                args=["otool"], returncode=0, stdout=output
            )

            with mock.patch.object(
                verify_cpu_base_package.subprocess, "run", return_value=completed
            ), self.assertRaisesRegex(
                verify_cpu_base_package.CpuBaseSmokeError,
                "non-system absolute dependency",
            ):
                verify_cpu_base_package.audit_macos_dependencies(base)

    def test_linux_audit_rejects_dependency_outside_package_and_system(self) -> None:
        with tempfile.TemporaryDirectory(prefix="cyxwiz-cpu-base-") as temporary:
            base = Path(temporary) / "base"
            runtime = base / "arrayfire" / "lib"
            runtime.mkdir(parents=True)
            for name in (
                "libaf.so",
                "libaf.so.3",
                "libafcpu.so",
                "libafcpu.so.3",
            ):
                (runtime / name).write_bytes(b"\x7fELF" + b"fixture")
            completed = verify_cpu_base_package.subprocess.CompletedProcess(
                args=["ldd"],
                returncode=0,
                stdout="libvendor.so.1 => /opt/vendor/libvendor.so.1 (0x01)\n",
            )

            with mock.patch.object(
                verify_cpu_base_package.subprocess, "run", return_value=completed
            ), self.assertRaisesRegex(
                verify_cpu_base_package.CpuBaseSmokeError,
                "outside the CPU base",
            ):
                verify_cpu_base_package.audit_linux_dependencies(base, {})

    def test_linux_audit_accepts_package_local_and_system_dependencies(self) -> None:
        with tempfile.TemporaryDirectory(prefix="cyxwiz-cpu-base-") as temporary:
            base = Path(temporary) / "base"
            runtime = base / "arrayfire" / "lib"
            packaged = base / "lib" / "libvendor.so.1"
            runtime.mkdir(parents=True)
            packaged.parent.mkdir()
            packaged.write_bytes(b"\x7fELFfixture")
            for name in (
                "libaf.so",
                "libaf.so.3",
                "libafcpu.so",
                "libafcpu.so.3",
            ):
                (runtime / name).write_bytes(b"\x7fELF" + b"fixture")
            output = (
                f"libvendor.so.1 => {packaged} (0x01)\n"
                "libc.so.6 => /usr/lib/libc.so.6 (0x02)\n"
            )
            completed = verify_cpu_base_package.subprocess.CompletedProcess(
                args=["ldd"], returncode=0, stdout=output
            )

            with mock.patch.object(
                verify_cpu_base_package.subprocess, "run", return_value=completed
            ):
                audited = verify_cpu_base_package.audit_linux_dependencies(base, {})

            self.assertEqual(5, len(audited))


    def test_a_run_that_adds_or_changes_a_base_file_fails(self) -> None:
        with tempfile.TemporaryDirectory(prefix="cyxwiz-cpu-base-") as temporary:
            base = Path(temporary) / "runtime" / "base" / "base-v1"
            base.mkdir(parents=True)
            (base / "cyxwiz-engine.exe").write_bytes(b"engine")
            before = verify_cpu_base_package.base_inventory(base)

            (base / "engine_log.txt").write_text("log", encoding="utf-8")
            with self.assertRaisesRegex(
                verify_cpu_base_package.CpuBaseSmokeError, "added engine_log.txt"
            ):
                verify_cpu_base_package.require_base_unchanged(base, before, [])

            (base / "engine_log.txt").unlink()
            (base / "cyxwiz-engine.exe").write_bytes(b"patched")
            with self.assertRaisesRegex(
                verify_cpu_base_package.CpuBaseSmokeError, "changed cyxwiz-engine.exe"
            ):
                verify_cpu_base_package.require_base_unchanged(base, before, [])

    def test_a_symbol_download_names_the_check_that_made_it(self) -> None:
        with tempfile.TemporaryDirectory(prefix="cyxwiz-cpu-base-") as temporary:
            base = Path(temporary) / "runtime" / "base" / "base-v1"
            base.mkdir(parents=True)
            before = verify_cpu_base_package.base_inventory(base)
            first_step: list[str] = []
            verify_cpu_base_package.note_symbol_store(base, "the Engine package smoke", first_step)
            (base / "sym").mkdir()
            (base / "sym" / "pingme.txt").write_text("", encoding="utf-8")
            verify_cpu_base_package.note_symbol_store(
                base, "the route probe's constant", first_step,
                lambda: [
                    ("output", "probe started\n[error] 0 errors in the plan\nArrayFire Exception (Internal error:998)"),
                    ("log", "stack trace follows\nprobe done"),
                ],
                {"_NT_SYMBOL_PATH": "srv*C:/symbols*https://msdl.microsoft.com/download/symbols"},
            )
            read_again: list[bool] = []
            verify_cpu_base_package.note_symbol_store(
                base, "the route probe's sum", first_step, lambda: read_again.append(True) or [], {}
            )
            self.assertEqual([], read_again, "after the first step nothing is read again")
            # The first step only, with the symbol path it saw, then its ArrayFire
            # and stack-trace lines before a plain error line, each named by its source
            self.assertEqual(
                [
                    "the route probe's constant (_NT_SYMBOL_PATH=srv*C:/symbols*"
                    "https://msdl.microsoft.com/download/symbols, _NT_ALT_SYMBOL_PATH unset; its lines: "
                    "output: ArrayFire Exception (Internal error:998) | log: stack trace follows | "
                    "output: [error] 0 errors in the plan)"
                ],
                first_step,
            )
            with self.assertRaisesRegex(
                verify_cpu_base_package.CpuBaseSmokeError,
                r"added sym/pingme.txt; sym/ first seen after: the route probe's constant \(_NT_SYMBOL_PATH=",
            ):
                verify_cpu_base_package.require_base_unchanged(base, before, first_step)

    def test_symbol_evidence_without_errors_or_a_symbol_path(self) -> None:
        self.assertEqual(
            "_NT_SYMBOL_PATH unset, _NT_ALT_SYMBOL_PATH unset; its lines: none about errors or ArrayFire",
            verify_cpu_base_package.symbol_store_evidence([("output", "all good\nchecksum=70")], {}),
        )

    def test_symbol_evidence_keeps_eight_short_lines_and_arrayfire_first(self) -> None:
        errors = "\n".join(f"[error] step {i}" for i in range(20))
        evidence = verify_cpu_base_package.symbol_store_evidence(
            [("output", errors), ("log", "ArrayFire Exception " + "x" * 1000)], {}
        )
        lines = evidence.split("; its lines: ", 1)[1].split(" | ")
        self.assertEqual(8, len(lines))
        self.assertTrue(lines[0].startswith("log: ArrayFire Exception "), lines[0])
        self.assertEqual(len("log: ") + 300, len(lines[0]), "each line is cut to 300 characters")

    def test_a_check_with_no_sym_reads_nothing(self) -> None:
        with tempfile.TemporaryDirectory(prefix="cyxwiz-cpu-base-") as temporary:
            read: list[bool] = []
            first_step: list[str] = []
            verify_cpu_base_package.note_symbol_store(
                Path(temporary), "the Engine package smoke", first_step, lambda: read.append(True) or [], {}
            )
            self.assertEqual(([], []), (first_step, read))
            self.assertEqual("", verify_cpu_base_package.read_text_if_any(Path(temporary) / "missing.log"))

    def test_a_run_that_writes_only_the_user_folders_passes(self) -> None:
        with tempfile.TemporaryDirectory(prefix="cyxwiz-cpu-base-") as temporary:
            install_root = Path(temporary)
            base = install_root / "runtime" / "base" / "base-v1"
            base.mkdir(parents=True)
            (base / "cyxwiz-engine.exe").write_bytes(b"engine")
            before = verify_cpu_base_package.base_inventory(base)

            profile = verify_cpu_base_package.user_profile(install_root)
            log = verify_cpu_base_package.expected_engine_log(profile)
            log.parent.mkdir(parents=True)
            log.write_text("log", encoding="utf-8")

            verify_cpu_base_package.require_base_unchanged(base, before, [])
            self.assertEqual(log, verify_cpu_base_package.require_engine_log(profile))

    def test_the_base_inventory_comes_from_the_package_inventory(self) -> None:
        with tempfile.TemporaryDirectory(prefix="cyxwiz-cpu-base-") as temporary:
            install_root = Path(temporary)
            base = install_root / "runtime" / "base" / "base-v1"
            (base / "lib").mkdir(parents=True)
            (base / "cyxwiz-engine.exe").write_bytes(b"engine")
            (base / "lib" / "af.dll").write_bytes(b"af")
            (install_root / "cyxwiz-cli.exe").write_bytes(b"cli")
            files, _ = verify_cpu_base_package.package_inventory(install_root)
            self.assertEqual(
                verify_cpu_base_package.base_inventory(base),
                verify_cpu_base_package.base_inventory_from_package(files, install_root, base),
            )

    def test_an_unreadable_base_file_is_a_smoke_failure(self) -> None:
        with tempfile.TemporaryDirectory(prefix="cyxwiz-cpu-base-") as temporary:
            base = Path(temporary) / "base"
            base.mkdir()
            (base / "locked.dll").write_bytes(b"x")
            with mock.patch.object(
                verify_cpu_base_package, "sha256_file", side_effect=PermissionError("denied")
            ), self.assertRaisesRegex(
                verify_cpu_base_package.CpuBaseSmokeError, "Cannot read the installed base file locked.dll"
            ):
                verify_cpu_base_package.base_inventory(base)

    def test_missing_engine_log_in_the_user_folder_fails(self) -> None:
        with tempfile.TemporaryDirectory(prefix="cyxwiz-cpu-base-") as temporary:
            with self.assertRaisesRegex(
                verify_cpu_base_package.CpuBaseSmokeError, "no log in the user's log folder"
            ):
                verify_cpu_base_package.require_engine_log(Path(temporary))

    def test_user_folders_and_log_stay_inside_the_scratch_profile(self) -> None:
        profile = Path(tempfile.gettempdir()) / "cyxwiz-profile"
        environment = verify_cpu_base_package.user_folder_environment(profile)
        for name in ("APPDATA", "LOCALAPPDATA", "USERPROFILE", "HOME", "XDG_STATE_HOME", "XDG_CACHE_HOME"):
            value = Path(environment[name])
            self.assertTrue(value == profile or profile in value.parents, name)
        for system in ("Windows", "Darwin", "Linux"):
            log = verify_cpu_base_package.expected_engine_log(profile, system)
            self.assertIn(profile, log.parents)
            self.assertEqual("engine_log.txt", log.name)


if __name__ == "__main__":
    unittest.main()
