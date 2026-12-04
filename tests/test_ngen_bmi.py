"""ngen_bmi end to end: wrappers, parameter catalog, serial and MPI runs.
Runs in the ngen-bmi venv (see test-entrypoint.sh)."""
import importlib
import sys
import tempfile
import unittest
import warnings
from pathlib import Path

from _common import GPKG, NGEN_REPO, PYMT_WRAPPERS, REALIZATION, VENV, run

# A short period keeps the runs quick; the forcing covers all of December 2015
END_TIME = "2015-12-05 23:00:00"


def load_project():
    from ngen_bmi import Project
    p = Project.load(REALIZATION, hydrofabric=GPKG, root=NGEN_REPO)
    p.realization["time"]["end_time"] = END_TIME
    return p


def total_flow(run_result):
    return sum(float(run_result.nexus(n)["flow"].sum()) for n in run_result.nexus_ids())


class TestNgenBmiEnvironment(unittest.TestCase):

    def test_running_in_venv(self):
        self.assertEqual(Path(sys.prefix), VENV, "tests must run with the ngen-bmi venv python")

    def test_imports(self):
        for name in ["ngen_bmi", "bmi_setup"] + PYMT_WRAPPERS:
            with self.subTest(module=name):
                importlib.import_module(name)

    def test_repo_root(self):
        from ngen_bmi.registry import REPO_ROOT
        self.assertEqual(Path(REPO_ROOT), NGEN_REPO)

    def test_wrapper_extensions_linked(self):
        for name in PYMT_WRAPPERS:
            pkg = Path(importlib.import_module(name).__file__).parent
            for so in pkg.rglob("*.so"):
                with self.subTest(extension=str(so)):
                    ldd = run(["ldd", str(so)])
                    self.assertNotIn("not found", ldd.stdout, ldd.stdout)


class TestNgenBmiRuns(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix="ngen-bmi-test-")
        cls.runs = Path(cls.tmp.name)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cls.baseline = load_project().run(cls.runs / "baseline", drop_routing=True)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_modules_and_parameters(self):
        p = load_project()
        keys = set(p.modules())
        self.assertTrue({"cfe", "noah", "pet"} <= keys, keys)
        params = p.module("cfe").parameters()
        self.assertGreater(len(params), 0)
        self.assertTrue({"satdk", "b"} <= set(params.index), params.index.tolist())

    def test_baseline_outputs(self):
        self.assertEqual(len(self.baseline.catchment_ids()), 5)
        self.assertGreater(len(self.baseline.catchment("cat-11223")), 0)
        self.assertGreater(total_flow(self.baseline), 0.0)

    def test_parameter_change_changes_flow(self):
        p = load_project()
        p.module("cfe").set(satdk=2.0e-5, b=8.0)                       # model_params route
        p.module("cfe").set(max_gw_storage=0.02)                       # init_config route
        p.module("noah").set(SMCMAX=0.40)                              # per soil layer
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            changed = p.run(self.runs / "changed", drop_routing=True)
        self.assertNotAlmostEqual(total_flow(changed), total_flow(self.baseline), places=6)
        self.assertTrue((self.runs / "changed" / "changes.json").is_file())

    def test_parallel_run_matches_serial(self):
        # MPICH (unlike Open MPI) oversubscribes by default, so this also works on 1 CPU
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            parallel = load_project().run(self.runs / "parallel", drop_routing=True, nprocs=2)
        self.assertTrue((self.runs / "parallel" / "partitions_2.json").is_file())
        for cat in self.baseline.catchment_ids():
            with self.subTest(catchment=cat):
                a = self.baseline.catchment(cat).drop(columns=["Time"], errors="ignore")
                b = parallel.catchment(cat).drop(columns=["Time"], errors="ignore")
                self.assertTrue(a.equals(b), f"{cat}: serial and MPI outputs differ")


if __name__ == "__main__":
    unittest.main()
