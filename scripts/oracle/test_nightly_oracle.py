"""The nightly's compute path record and its merge, from fixture files.

Run from the repository root: python -m unittest scripts.oracle.test_nightly_oracle
"""

import json
import tempfile
import unittest
from pathlib import Path, PurePosixPath, PureWindowsPath

from scripts.oracle import nightly_oracle as nightly

TESTDATA = Path(__file__).resolve().parent / "testdata"
WITH_PATHS = TESTDATA / "route_evidence_with_paths.json"
OLD = TESTDATA / "route_evidence_old.json"
JUNIT = TESTDATA / "compute_path_junit.xml"


def record(evidence, machine="lab-a", date="2026-12-01T02:00", ctest=None):
    return nightly.build_compute_record(
        machine=machine, date=date, commit="0123456789ab", os_name="FixtureOS-1",
        evidence=evidence,
        ctest=ctest or nightly.compute_path_ctest_outcome(None, None, "skipped by option"))


def write_record(reports: Path, folder: str, content: dict) -> None:
    (reports / folder).mkdir(parents=True)
    (reports / folder / nightly.COMPUTE_RECORD).write_text(json.dumps(content), encoding="utf-8")


class EvidencePathTests(unittest.TestCase):
    def test_windows_uses_local_app_data(self):
        path = nightly.route_evidence_path("Windows", {"LOCALAPPDATA": r"Z:\profile\AppData\Local"})
        self.assertEqual(path, PureWindowsPath(r"Z:\profile\AppData\Local\CyxWiz\compute\route-qualification.json"))

    def test_windows_falls_back_to_the_profile(self):
        path = nightly.route_evidence_path("Windows", {"USERPROFILE": r"Z:\profile"})
        self.assertEqual(path, PureWindowsPath(r"Z:\profile\AppData\Local\CyxWiz\compute\route-qualification.json"))

    def test_macos_uses_application_support(self):
        path = nightly.route_evidence_path("Darwin", {"HOME": "/Users/x"})
        self.assertEqual(path, PurePosixPath("/Users/x/Library/Application Support/CyxWiz/compute/route-qualification.json"))

    def test_linux_uses_xdg_state_home_then_local_state(self):
        self.assertEqual(nightly.route_evidence_path("Linux", {"HOME": "/home/x", "XDG_STATE_HOME": "/state"}),
                         PurePosixPath("/state/cyxwiz/compute/route-qualification.json"))
        # A relative value counts as unset, as the Engine reads it
        self.assertEqual(nightly.route_evidence_path("Linux", {"HOME": "/home/x", "XDG_STATE_HOME": "rel"}),
                         PurePosixPath("/home/x/.local/state/cyxwiz/compute/route-qualification.json"))


class CtestOutcomeTests(unittest.TestCase):
    def test_counts_from_junit(self):
        outcome = nightly.compute_path_ctest_outcome(8, JUNIT)
        self.assertEqual(outcome["outcome"], "failed")
        self.assertEqual((outcome["passed"], outcome["failed"], outcome["not_run"], outcome["total"]), (1, 1, 1, 3))

    def test_not_run_says_why(self):
        outcome = nightly.compute_path_ctest_outcome(None, None, "this build registers no compute_path tests")
        self.assertEqual(outcome["outcome"], "not run")
        self.assertEqual(outcome["reason"], "this build registers no compute_path tests")

    def test_a_pass_with_no_test_is_not_a_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            empty = Path(tmp) / "junit.xml"
            empty.write_text('<testsuite name="x" tests="0" failures="0"></testsuite>', encoding="utf-8")
            outcome = nightly.compute_path_ctest_outcome(0, empty)
        self.assertEqual(outcome["outcome"], "not run")


class ComputeRecordTests(unittest.TestCase):
    def test_entries_with_results_and_module_identity(self):
        rec = record(WITH_PATHS)
        self.assertEqual(rec["schema"], nightly.COMPUTE_RECORD_SCHEMA)
        self.assertEqual((rec["machine"], rec["commit"], rec["os"]), ("lab-a", "0123456789ab", "FixtureOS-1"))
        self.assertEqual(rec["evidence"], "present")
        self.assertEqual(rec["provider_checks"], "recorded")
        cpu, cuda = rec["routes"]
        self.assertEqual(cpu["backend"], "cpu")
        self.assertEqual(cpu["provider_checks"], "none recorded")
        self.assertEqual(cpu["compute_paths"], [])
        self.assertEqual((cuda["backend"], cuda["device_id"], cuda["device_name"], cuda["driver"], cuda["certified"]),
                         ("cuda", 0, "Fixture GPU", "999.01", True))
        results = {entry["family"]: entry for entry in cuda["compute_paths"]}
        self.assertEqual(results["recurrent"]["result"], "verified")
        self.assertEqual(results["recurrent"]["module"],
                         {"file": "cyxwiz_nvidia_provider.dll", "version": "1.2.0", "abi": 3, "sha256": "aa11"})
        failed = results["fused_attention"]
        self.assertEqual((failed["result"], failed["reason"], failed["stage"]),
                         ("failed", "provider_failed_verification", "numerical"))
        self.assertAlmostEqual(failed["largest_difference"], 0.031)
        self.assertAlmostEqual(failed["check_ms"], 12.0)
        # A result this script does not know is never read as a pass
        self.assertEqual(results["convolution_2d"]["result"], "not_checked")

    def test_old_evidence_says_no_provider_checks(self):
        rec = record(OLD)
        self.assertEqual(rec["evidence"], "present")
        self.assertEqual(rec["provider_checks"], "none recorded")
        self.assertEqual(rec["routes"][0]["provider_checks"], "none recorded")

    def test_absent_evidence_is_said(self):
        rec = record(TESTDATA / "no_such_file.json")
        self.assertEqual(rec["evidence"], "absent")
        self.assertEqual(rec["provider_checks"], "none recorded")
        self.assertEqual(rec["routes"], [])
        self.assertEqual(record(None)["evidence"], "absent")

    def test_unreadable_evidence_is_said(self):
        with tempfile.TemporaryDirectory() as tmp:
            broken = Path(tmp) / "route-qualification.json"
            broken.write_text("{ not json", encoding="utf-8")
            rec = record(broken)
        self.assertEqual(rec["evidence"], "unreadable")
        self.assertTrue(rec["evidence_detail"])
        self.assertEqual(rec["provider_checks"], "none recorded")

    def test_ctest_outcome_is_in_the_record(self):
        rec = record(WITH_PATHS, ctest=nightly.compute_path_ctest_outcome(8, JUNIT))
        self.assertEqual(rec["ctest_compute_path"]["outcome"], "failed")
        self.assertEqual(rec["ctest_compute_path"]["total"], 3)


class MergeTests(unittest.TestCase):
    def test_matrix_newest_per_machine(self):
        with tempfile.TemporaryDirectory() as tmp:
            reports = Path(tmp)
            # lab-a: an older all-verified record, then the newer one with a failure
            older = record(WITH_PATHS, date="2026-11-30T02:00")
            for route in older["routes"]:
                for entry in route["compute_paths"]:
                    entry["result"] = "verified"
            write_record(reports, "2026-11-30_0200_lab-a", older)
            write_record(reports, "2026-12-01_0200_lab-a", record(WITH_PATHS, date="2026-12-01T02:00",
                                                                  ctest=nightly.compute_path_ctest_outcome(8, JUNIT)))
            write_record(reports, "2026-12-01_0200_lab-b", record(OLD, machine="lab-b"))
            write_record(reports, "2026-12-01_0300_lab-c", record(None, machine="lab-c"))
            (reports / "2026-12-01_0400_lab-d").mkdir()  # a run with no record (e.g. an old script)
            text = nightly.merge_records(reports)

        lines = text.splitlines()
        header = next(line for line in lines if line.startswith("machine"))
        for column in ("cuda recurrent", "cuda fused_attention", "cuda convolution_2d"):
            self.assertIn(column, header)
        row_a = next(line for line in lines if line.startswith("lab-a"))
        row_b = next(line for line in lines if line.startswith("lab-b"))
        row_c = next(line for line in lines if line.startswith("lab-c"))
        self.assertEqual(sum(line.startswith("lab-a") for line in lines), 1)
        self.assertIn("2026-12-01T02:00", row_a)
        self.assertIn("verified", row_a)
        self.assertIn("failed", row_a)
        self.assertIn("not checked", row_a)
        self.assertIn("failed 1/3", row_a)
        self.assertIn("no record", row_b)
        self.assertIn("none recorded", row_b)
        self.assertIn("absent", row_c)
        self.assertNotIn("verified", row_b + row_c)
        # Cells line up under their column
        cell = header.index("cuda fused_attention")
        self.assertTrue(row_a[cell:].startswith("failed"))
        self.assertTrue(row_b[cell:].startswith("no record"))

    def test_no_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIn("no compute-record.json", nightly.merge_records(Path(tmp)))


if __name__ == "__main__":
    unittest.main()
