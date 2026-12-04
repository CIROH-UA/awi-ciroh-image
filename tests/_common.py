"""Paths and helpers shared by the image smoke tests."""
import os
import re
import subprocess
from pathlib import Path

NGEN_REPO = Path(os.environ.get("NGEN_REPO_ROOT", "/ngen/ngen"))
NGEN_BUILD_BIN = NGEN_REPO / "cmake_build" / "ngen"
NGEN_WRAPPER = Path("/usr/local/bin/ngen")
PARTITION_GENERATOR = Path("/usr/local/bin/partitionGenerator")
VENV = Path(os.environ.get("NGEN_BMI_VENV", "/opt/ngen-bmi/venv"))
VENV_PYTHON = VENV / "bin" / "python"
CONDA_PYTHON = Path("/srv/conda/envs/notebook/bin/python")
CONDA_JUPYTER = Path("/srv/conda/envs/notebook/bin/jupyter")
KERNEL_DIR = Path("/usr/local/share/jupyter/kernels/ngen-bmi")

# The fork's 5-catchment example (CFE + Noah-OWP-Modular + PET + SLoTH)
GAUGE = NGEN_REPO / "data" / "gauge_01073000"
REALIZATION = GAUGE / "example_bmi_multi_realization_config_w_routing.json"
GPKG = GAUGE / "gauge_01073000.gpkg"

# Native BMI libraries this image builds (all ngen-bmi models except UEB)
MODEL_LIBS = {
    "sloth": "extern/sloth/cmake_build/libslothmodel.so",
    "cfe": "extern/cfe/cmake_build/libcfebmi.so",
    "topmodel": "extern/topmodel/cmake_build/libtopmodelbmi.so",
    "pet": "extern/evapotranspiration/evapotranspiration/cmake_build/libpetbmi.so",
    "lasam": "extern/lgar-c/cmake_build/liblasambmi.so",
    "noah_owp": "extern/noah-owp-modular/cmake_build/libsurfacebmi.so",
    "smp": "extern/SoilMoistureProfiles/cmake_build/libsmpbmi.so",
    "sft": "extern/SoilFreezeThaw/cmake_build/libsftbmi.so",
    "sac_sma": "extern/sac-sma/cmake_build/libsacbmi.so",
    "snow17": "extern/snow17/cmake_build/libsnow17bmi.so",
}

# Python BMI wrappers (pkdash/BMI) installed in the ngen-bmi venv
PYMT_WRAPPERS = ["pymt_cfe", "pymt_noah_owp", "pymt_pet", "pymt_topmodel", "pymt_lasam",
                 "pymt_sac_sma", "pymt_sft", "pymt_smp", "pymt_snow17"]

REQUIRED_NGEN_FEATURES = ["NGEN_WITH_BMI_C", "NGEN_WITH_BMI_FORTRAN", "NGEN_WITH_PYTHON",
                          "NGEN_WITH_ROUTING", "NGEN_WITH_NETCDF", "NGEN_WITH_SQLITE",
                          "NGEN_WITH_UDUNITS", "NGEN_WITH_MPI"]


def run(cmd, **kwargs):
    """subprocess.run with text output captured; never raises on exit status."""
    kwargs.setdefault("capture_output", True)
    kwargs.setdefault("text", True)
    kwargs.setdefault("timeout", 1800)
    return subprocess.run(cmd, **kwargs)


def ngen_info(ngen=NGEN_WRAPPER, env=None):
    """The ``NAME: VALUE`` lines of ``ngen --info`` plus the full text."""
    out = run([str(ngen), "--info"], env=env, timeout=120)
    text = out.stdout + out.stderr
    flags = dict(re.findall(r"^\s*(NGEN_\w+):\s*(\S+)", text, flags=re.MULTILINE))
    return flags, text


def env_without_venv():
    """The environment a default (conda) kernel or a fresh process would have:
    no VIRTUAL_ENV and no ngen-bmi venv on PATH."""
    env = dict(os.environ)
    env.pop("VIRTUAL_ENV", None)
    env.pop("VIRTUAL_ENV_PROMPT", None)
    env["PATH"] = os.pathsep.join(p for p in env.get("PATH", "").split(os.pathsep)
                                  if p and not p.startswith(str(VENV)))
    return env
