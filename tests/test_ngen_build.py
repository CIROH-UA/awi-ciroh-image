"""The ngen build: binary and wrapper, build features, model libraries, NGIAB
compatibility paths, t-route, and a routed ngen run started outside the venv."""
import ctypes
import json
import os
import re
import shutil
import tempfile
import unittest
from pathlib import Path

from _common import (CONDA_PYTHON, GAUGE, MODEL_LIBS, NGEN_BUILD_BIN, NGEN_REPO, NGEN_WRAPPER,
                     PARTITION_GENERATOR, REQUIRED_NGEN_FEATURES, VENV, VENV_PYTHON,
                     env_without_venv, ngen_info, run)


class TestNgenBinary(unittest.TestCase):

    def test_binaries_present(self):
        for path in (NGEN_BUILD_BIN, NGEN_WRAPPER, PARTITION_GENERATOR):
            with self.subTest(path=str(path)):
                self.assertTrue(os.access(path, os.X_OK), f"{path} is not executable")
        self.assertEqual(shutil.which("ngen"), str(NGEN_WRAPPER))

    def test_build_features(self):
        flags, text = ngen_info()
        for feature in REQUIRED_NGEN_FEATURES:
            with self.subTest(feature=feature):
                self.assertEqual(flags.get(feature, "OFF").upper(), "ON", text)

    def test_wrapper_uses_venv_python(self):
        """Started without the venv (e.g. from the default conda kernel), the
        wrapper still gives ngen's embedded Python the ngen-bmi venv."""
        _, text = ngen_info(env=env_without_venv())
        self.assertIn(f"Virtual Env: {VENV}", text)
        self.assertRegex(text, r"Site Library: " + re.escape(str(VENV)))

    def test_venv_numpy_matches_build(self):
        # --info prints the build-time NumPy, then the one the embedded Python loads at run time
        _, text = ngen_info()
        versions = re.findall(r"NumPy Version:\s*(\S+)", text)
        self.assertEqual(len(versions), 2, text)
        pinned = Path("/ngen/constraints.txt").read_text().strip()
        for version in versions:
            self.assertEqual(f"numpy=={version}", pinned, text)
        venv_numpy = run([str(VENV_PYTHON), "-c", "import numpy; print(numpy.__version__)"])
        self.assertEqual(f"numpy=={venv_numpy.stdout.strip()}", pinned, venv_numpy.stderr)

    def test_provenance_recorded(self):
        for name in ("ngen_url", "troute_url", "bmi_url"):
            with self.subTest(name=name):
                self.assertIn("github.com", Path("/ngen", name).read_text())


class TestModelLibraries(unittest.TestCase):

    def test_libraries_present_linked_and_loadable(self):
        for model, rel in MODEL_LIBS.items():
            lib = NGEN_REPO / rel
            with self.subTest(model=model):
                self.assertTrue(lib.is_file(), f"{lib} missing")
                ldd = run(["ldd", str(lib)])
                self.assertNotIn("not found", ldd.stdout, ldd.stdout)
                ctypes.CDLL(str(lib))

    def test_ngiab_compatibility_paths(self):
        for rel in MODEL_LIBS.values():
            name = Path(rel).name
            with self.subTest(lib=name):
                self.assertTrue(Path("/dmod/shared_libs", name).resolve().is_file())
        tables = list(Path("/dmod/datasets/static").glob("*.TBL"))
        self.assertTrue(tables, "/dmod/datasets/static has no Noah *.TBL files")
        # LASAM/CASAM soil_params_file in ngiab-data-preprocess realizations
        soil = Path("/dmod/datasets/static/vG_default_params.dat")
        self.assertTrue(soil.resolve().is_file(), f"{soil} does not resolve to a file")


class TestTroute(unittest.TestCase):

    def test_troute_importable_in_venv(self):
        out = run([str(VENV_PYTHON), "-c",
                   "import troute.network, troute.routing, troute.config, nwm_routing; "
                   "import pydantic; assert pydantic.VERSION.startswith('1.'), pydantic.VERSION"])
        self.assertEqual(out.returncode, 0, out.stderr)

    def test_routed_run_from_conda_python(self):
        """Run the example *with* t-route through the `ngen` wrapper, launched by
        the conda interpreter without the venv, as a default kernel would."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            # The example uses repo-relative paths (./extern/..., ./data/...)
            (tmp / "extern").symlink_to(NGEN_REPO / "extern")
            shutil.copytree(GAUGE, tmp / "data" / GAUGE.name)
            gauge = tmp / "data" / GAUGE.name
            realization = json.loads((gauge / "example_bmi_multi_realization_config_w_routing.json").read_text())
            realization["time"]["end_time"] = "2015-12-02 23:00:00"   # 2 days
            (tmp / "realization.json").write_text(json.dumps(realization, indent=2))
            routing = gauge / "routing_config.yaml"
            routing.write_text(re.sub(r"(\bnts\s*:\s*)\d+", r"\g<1>576", routing.read_text()))  # 2 days at dt=300

            gpkg = str(gauge / "gauge_01073000.gpkg")
            script = ("import subprocess, sys; "
                      f"sys.exit(subprocess.run(['ngen', {gpkg!r}, 'all', {gpkg!r}, 'all', 'realization.json']).returncode)")
            out = run([str(CONDA_PYTHON), "-c", script], cwd=tmp, env=env_without_venv())
            log = out.stdout + out.stderr
            self.assertEqual(out.returncode, 0, log[-4000:])
            # Artifacts only t-route writes: nexus inflows converted to parquet
            # (one file per hour of the 2-day run) and the channel output
            self.assertEqual(len(list(tmp.glob("*NEXOUT.parquet"))), 48, sorted(p.name for p in tmp.iterdir()))
            self.assertTrue((tmp / "Chanobs.nc").is_file(), log[-4000:])


if __name__ == "__main__":
    unittest.main()
