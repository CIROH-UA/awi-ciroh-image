"""Model plugins: a user without root builds a BMI model in a folder of their own
and runs it with the installed ngen. Needs no network. Runs in the ngen-bmi venv
(see test-entrypoint.sh)."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import netCDF4
import numpy as np

from _common import GAUGE, GPKG, VENV, run

PLUGINS = Path(__file__).resolve().parent / "plugins"
CATCHMENT = "cat-11223"


class TestModelPlugins(unittest.TestCase):

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        # The environment of a user's terminal or notebook kernel (compilers included)
        out = run(["bash", "-c", ". /opt/ngen-bmi/bin/ngen-bmi-env.sh && env -0"])
        self.assertEqual(out.returncode, 0, out.stderr)
        user_env = dict(item.split("=", 1) for item in out.stdout.split("\0") if item)
        user_env["NGEN_PLUGINS_DIR"] = str(self.tmp / "plugins")
        env = mock.patch.dict(os.environ, user_env, clear=True)
        env.start()
        self.addCleanup(env.stop)

    def test_runs_as_ordinary_user(self):
        self.assertNotEqual(os.getuid(), 0, "the plugin tests must not run as root")

    def test_command_line(self):
        out = run([str(VENV / "bin" / "ngen-bmi"), "plugin", "list"])
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)

    def test_install_and_run(self):
        from ngen_bmi import Project, plugins
        from ngen_bmi.plugins import RunSpec

        prefix = self.tmp / "prefix"
        plugins.install(PLUGINS / "test_bmi_cpp", prefix=prefix)
        self.assertIn("test_bmi_cpp", plugins.installed())
        library = prefix / "lib" / "libtestbmicppmodel.so"
        self.assertTrue(library.is_file(), library)

        folder = self.tmp / "input"
        folder.mkdir()
        (folder / "model.txt").write_text(
            "epoch_start_time=1448928000\nnum_time_steps=720\ntime_step_size=3600\n")
        realization = folder / "realization.json"
        realization.write_text(json.dumps({
            "global": {
                "formulations": [{"name": "bmi_c++", "params": {
                    "name": "bmi_c++",
                    "model_type_name": "test_bmi_cpp",
                    "library_file": str(library),
                    "init_config": str(folder / "model.txt"),
                    "allow_exceed_end_time": True,
                    "main_output_variable": "OUTPUT_VAR_1",
                    "uses_forcing_file": False,
                    "variables_names_map": {"INPUT_VAR_1": "TMP_2maboveground",
                                            "INPUT_VAR_2": "TMP_2maboveground"},
                }}],
                "forcing": {"path": str(GAUGE / "forcing.nc"), "provider": "NetCDF"},
            },
            "time": {"start_time": "2015-12-01 00:00:00", "end_time": "2015-12-02 23:00:00",
                     "output_interval": 3600},
        }))
        spec = RunSpec.from_files(realization=realization, gpkg=GPKG, ids=[CATCHMENT])
        result = Project.from_run(spec).run(self.tmp / "run")
        output = result.catchment(CATCHMENT)
        self.assertEqual(len(output), 48)
        # The model returns its first input unchanged and twice its second one
        with netCDF4.Dataset(GAUGE / "forcing.nc") as forcing:
            row = list(forcing["ids"][:]).index(CATCHMENT)
            temperature = np.asarray(forcing["TMP_2maboveground"][row, :48])
        np.testing.assert_allclose(output["OUTPUT_VAR_1"], temperature, rtol=1e-5)
        np.testing.assert_allclose(output["OUTPUT_VAR_2"], 2 * temperature, rtol=1e-5)

    def test_system_toolchain(self):
        """Terminals and kernels build with the system compilers, not conda's; CMake finds MPI."""
        source = self.tmp / "mpi"
        source.mkdir()
        (source / "CMakeLists.txt").write_text(
            "cmake_minimum_required(VERSION 3.10)\nproject(check C CXX Fortran)\n"
            "find_package(MPI REQUIRED COMPONENTS C CXX)\n")
        (source / "main.c").write_text("int main(void) { return 0; }\n")
        for cmd in (["gcc", str(source / "main.c"), "-o", str(source / "main")],
                    ["cmake", "-S", str(source), "-B", str(source / "build")]):
            out = run(cmd)
            self.assertEqual(out.returncode, 0, f"{cmd}\n{out.stdout}{out.stderr}")

    def test_compiled_boost(self):
        """BOOST_ROOT has the compiled serialization library, usable without LD_LIBRARY_PATH."""
        build = self.tmp / "boost"
        for cmd in (["cmake", "-S", str(PLUGINS / "boost_serialization"), "-B", str(build),
                     "-DCMAKE_SKIP_RPATH=ON"],
                    ["cmake", "--build", str(build)],
                    [str(build / "check")]):
            out = run(cmd)
            self.assertEqual(out.returncode, 0, f"{cmd}\n{out.stdout}{out.stderr}")
        ldd = run(["ldd", str(build / "check")]).stdout
        self.assertIn(os.environ["BOOST_ROOT"], ldd)
