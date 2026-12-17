"""ngen_bmi end to end: wrappers, parameter catalog, serial, MPI and routed runs.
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


# Models whose bmi_setup catalogs arrived after the example realization was
# written (it has none of them): (sample config, working directory), relative to
# the repo; the same configs pkdash/ngen's `make test-ngen-bmi` uses.
CATALOG_SAMPLES = {
    "smp": ("extern/SoilMoistureProfiles/SoilMoistureProfiles/configs/config_conceptual.txt", None),
    "sft": ("extern/SoilFreezeThaw/SoilFreezeThaw/configs/laramie_config.txt",
            "extern/SoilFreezeThaw/SoilFreezeThaw"),
    "lasam": ("extern/lgar-c/LGAR-C/configs/config_lasam_Phillipsburg.txt", "extern/lgar-c/LGAR-C"),
}


class TestNewCatalogModels(unittest.TestCase):
    """SMP, SFT and LASAM through bmi_setup on the real wrappers and libraries.

    ngen_bmi's own pytest suite checks how it writes their configs, with fake
    inputs; this checks the compiled models agree with the catalogs."""

    @staticmethod
    def sample(key):
        config, workdir = CATALOG_SAMPLES[key]
        config = NGEN_REPO / config
        return config, (NGEN_REPO / workdir) if workdir else config.parent

    def test_catalog_matches_library(self):
        import numpy as np
        from bmi_setup import open_model
        for key in CATALOG_SAMPLES:
            with self.subTest(model=key):
                config, workdir = self.sample(key)
                with open_model(key, config, workdir) as m:     # raises CatalogMismatch
                    params = m.catalog.bmi_parameters()
                    self.assertGreater(len(params), 0)
                    for p in params:
                        value = m.get(p.name)
                        m.set(p.name, value)                    # same value: must be accepted
                        np.testing.assert_array_equal(m.get(p.name), value, err_msg=p.name)

    def test_config_edits_reach_the_model(self):
        """ngen_bmi's default route edits the config; the model must read the
        edited value under the catalog's name (as ngen_bmi's validate() checks)."""
        import numpy as np
        from bmi_setup import KeyValueConfig, load_catalog, open_model
        for key in CATALOG_SAMPLES:
            config, workdir = self.sample(key)
            catalog = load_catalog(key)
            original = KeyValueConfig.read(config)
            edits = {}                                          # parameter name -> new value
            for p in catalog:
                if not (p.bmi and p.config_key and p.length == 1 and p.config_key in original):
                    continue
                try:
                    current = float(original.get(p.config_key))
                except ValueError:                              # e.g. "bmi": set at run time
                    continue
                if current:
                    edits[p.name] = current * 1.1
            with self.subTest(model=key):
                self.assertTrue(edits, f"{key}: no scalar catalog parameter in {config.name}")
                edited = KeyValueConfig.read(config)
                for name, value in edits.items():
                    edited.set(catalog[name].config_key, value)
                with tempfile.TemporaryDirectory(prefix=f"ngen-bmi-{key}-") as tmp:
                    path = edited.write(Path(tmp) / config.name)
                    with open_model(key, path, workdir) as m:
                        for name, value in edits.items():
                            np.testing.assert_allclose(
                                m.get(name), [value], rtol=1e-6,
                                err_msg=f"{key}: {name} ({catalog[name].config_key})")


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
        p.module("cfe").set(satdk=2.0e-5, b=8.0, route="model_params")  # model_params route (forced)
        p.module("cfe").set(max_gw_storage=0.02)                       # init_config route (default)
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


# Routed runs: 2 days (48 hourly outputs); most of their time is t-route starting up
ROUTED_END_TIME = "2015-12-02 23:00:00"
SEGMENTS = [11223, 11224, 11371, 11410, 11509]


def root_state():
    """Every file under the repo root's example folder (size, mtime) and the repo
    root's own entries: what a t-route path left relative would change."""
    gauge = REALIZATION.parent
    files = {(str(p.relative_to(gauge)), p.stat().st_size, p.stat().st_mtime_ns)
             for p in gauge.rglob("*") if p.is_file()}
    return files, set(p.name for p in NGEN_REPO.iterdir())


class TestNgenBmiRoutedRuns(unittest.TestCase):
    """Project.run with the example's routing block: ngen runs t-route (built from
    the ngen checkout's extern/t-route) and every routed file lands in run_dir,
    under $HOME, with the repo root left untouched (it is read-only here)."""

    @classmethod
    def setUpClass(cls):
        cls.root_before = root_state()
        cls.tmp = tempfile.TemporaryDirectory(prefix="ngen-bmi-routed-", dir=Path.home())
        cls.runs = Path(cls.tmp.name)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cls.base = cls.load().run(cls.runs / "base")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    @staticmethod
    def load():
        from ngen_bmi import Project
        p = Project.load(REALIZATION, hydrofabric=GPKG, root=NGEN_REPO)
        p.realization["time"]["end_time"] = ROUTED_END_TIME
        return p

    def run_quietly(self, project, name, **kwargs):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return project.run(self.runs / name, **kwargs)

    def test_root_is_read_only(self):
        import os
        self.assertFalse(os.access(NGEN_REPO, os.W_OK), f"{NGEN_REPO} should be read-only for the user")

    def test_routed_output(self):
        df = self.base.routing()
        self.assertEqual(list(df.columns), ["time", "feature_id", "flow", "velocity", "depth"])
        self.assertEqual(sorted(df["feature_id"].unique()), SEGMENTS)
        self.assertEqual(len(df), len(SEGMENTS) * 48)
        self.assertTrue(df["flow"].notna().all() and (df["flow"] >= 0).all() and df["flow"].max() > 0)
        self.assertEqual(len(self.base.segment("wb-11223")), 48)
        self.assertEqual(list(self.base.chanobs().columns), ["time", "feature_id", "streamflow"])

    def test_routed_files_stay_in_run_dir(self):
        run_dir = self.base.run_dir
        self.assertTrue(self.base.routing_config.is_file())
        self.assertEqual(len(list((run_dir / "troute").glob("troute_output_*.nc"))), 1)
        self.assertTrue((run_dir / "Chanobs.nc").is_file())
        self.assertEqual(len(list(run_dir.glob("*NEXOUT.parquet"))), 48)
        self.assertNotIn("Unable to import a supported routing module", self.base.log.read_text())

    def test_parameter_change_reaches_the_routed_flow(self):
        p = self.load()
        p.module("cfe").set(satdk=2.0e-05)
        changed = self.run_quietly(p, "satdk")
        a, b = self.base.routing(), changed.routing()
        self.assertTrue(a[["time", "feature_id"]].equals(b[["time", "feature_id"]]))
        self.assertFalse(a["flow"].equals(b["flow"]), "routed flow did not change with CFE satdk")

    def test_parallel_routed_run_matches_serial(self):
        parallel = self.run_quietly(self.load(), "mpi2", nprocs=2)     # t-route runs on rank 0
        self.assertTrue(parallel.routing().equals(self.base.routing()),
                        "serial and MPI routed outputs differ")

    def test_zz_nothing_written_to_root(self):
        """Named to run last in this class (unittest sorts by name): after every run."""
        self.assertEqual(root_state(), self.root_before)


if __name__ == "__main__":
    unittest.main()
