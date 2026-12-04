#!/bin/bash
# Build-time only (Dockerfile, `final` stage): install bmi_setup, the pymt_*
# Python BMI wrappers and ngen_bmi into the ngen-bmi venv.
#
# Mirrors `make -C commands install-bmi-wrappers BMI_REF=...` and
# `make -C commands install-ngen-bmi` of pkdash/ngen@ngen-bmi
# (commands/Makefile), with ROOT=/ngen/ngen. Unlike the Makefile, a missing
# library or a failed wrapper build fails the image build.
#
# Required env: BMI_REPO (e.g. pkdash/BMI), BMI_SHA (resolved commit)
set -euo pipefail
: "${BMI_REPO:?}" "${BMI_SHA:?}"

ROOT=/ngen/ngen
VENV=${NGEN_BMI_VENV:-/opt/ngen-bmi/venv}
PY=${VENV}/bin/python
BMI_GIT="git+https://github.com/${BMI_REPO}.git@${BMI_SHA}"
# Keep ngen's NumPy, also inside the isolated builds of the Cython wrappers
export UV_CONSTRAINT=/opt/ngen-bmi/constraints.txt
export UV_BUILD_CONSTRAINT=/opt/ngen-bmi/constraints.txt
UV_PIP=(uv pip install --python "${PY}" --no-cache-dir)

echo ">>> bmi_setup @ ${BMI_SHA}"
"${UV_PIP[@]}" "bmi-setup @ ${BMI_GIT}#subdirectory=bmi_setup"

# install_wrapper <distribution> <native library> [VAR=value ...]
install_wrapper() {
    local distribution=$1 lib_file=$2 requirement
    shift 2
    requirement=$(grep -m1 "^${distribution} " "${ROOT}/tools/bmi-wrappers/requirements.txt") || {
        echo "ERROR: no pin for ${distribution} in tools/bmi-wrappers/requirements.txt" >&2; exit 1; }
    # Same rewrite as the Makefile's BMI_REF, pinned to the resolved commit
    requirement=$(echo "${requirement}" | sed -E "s|git\+https://github.com/[^@]+@[^#]+#|${BMI_GIT}#|")
    [ -r "${lib_file}" ] || { echo "ERROR: ${distribution}: native library ${lib_file} not built" >&2; exit 1; }
    echo ">>> ${requirement}"
    env "$@" "${UV_PIP[@]}" "${requirement}"
}

install_wrapper pymt_cfe "${ROOT}/extern/cfe/cmake_build/libcfebmi.so" \
    CFE_ROOT="${ROOT}/extern/cfe/cfe" \
    CFE_LIB_DIR="${ROOT}/extern/cfe/cmake_build" \
    PKG_CONFIG_PATH="${ROOT}/extern/cfe/cmake_build:${PKG_CONFIG_PATH:-}"
install_wrapper pymt_noah_owp "${ROOT}/extern/noah-owp-modular/cmake_build/libsurfacebmi.so" \
    NOAH_ROOT="${ROOT}/extern/noah-owp-modular/noah-owp-modular" \
    NOAH_LIB_DIR="${ROOT}/extern/noah-owp-modular/cmake_build" \
    NOAH_MOD_DIR="${ROOT}/extern/noah-owp-modular/cmake_build/mod"
install_wrapper pymt_lasam "${ROOT}/extern/lgar-c/cmake_build/liblasambmi.so" \
    LASAM_ROOT="${ROOT}/extern/lgar-c/LGAR-C" \
    LASAM_LIB_DIR="${ROOT}/extern/lgar-c/cmake_build" \
    LASAM_BMI_DIR="${ROOT}/extern/lgar-c/LGAR-C/bmi" \
    LASAM_RPATH="${ROOT}/extern/lgar-c/cmake_build"
install_wrapper pymt_pet "${ROOT}/extern/evapotranspiration/evapotranspiration/cmake_build/libpetbmi.so" \
    PET_ROOT="${ROOT}/extern/evapotranspiration/evapotranspiration" \
    PET_LIB_DIR="${ROOT}/extern/evapotranspiration/evapotranspiration/cmake_build" \
    PKG_CONFIG_PATH="${ROOT}/extern/evapotranspiration/evapotranspiration/cmake_build:${PKG_CONFIG_PATH:-}"
install_wrapper pymt_sac_sma "${ROOT}/extern/sac-sma/cmake_build/libsacbmi.so" \
    SAC_SMA_ROOT="${ROOT}/extern/sac-sma" \
    SAC_SMA_LIB_DIR="${ROOT}/extern/sac-sma/cmake_build" \
    SAC_SMA_BMI_DIR="${ROOT}/extern/sac-sma/src/bmi" \
    ISO_C_FORTRAN_BMI_PATH="${ROOT}/extern/iso_c_fortran_bmi"
install_wrapper pymt_sft "${ROOT}/extern/SoilFreezeThaw/cmake_build/libsftbmi.so" \
    SFT_ROOT="${ROOT}/extern/SoilFreezeThaw/SoilFreezeThaw" \
    SFT_LIB_DIR="${ROOT}/extern/SoilFreezeThaw/cmake_build" \
    SFT_BMI_DIR="${ROOT}/extern/SoilFreezeThaw/SoilFreezeThaw/bmi"
install_wrapper pymt_smp "${ROOT}/extern/SoilMoistureProfiles/cmake_build/libsmpbmi.so" \
    SMP_ROOT="${ROOT}/extern/SoilMoistureProfiles/SoilMoistureProfiles" \
    SMP_LIB_DIR="${ROOT}/extern/SoilMoistureProfiles/cmake_build" \
    SMP_BMI_DIR="${ROOT}/extern/SoilMoistureProfiles/SoilMoistureProfiles/bmi" \
    SMP_RPATH="${ROOT}/extern/SoilMoistureProfiles/cmake_build"
install_wrapper pymt_snow17 "${ROOT}/extern/snow17/cmake_build/libsnow17bmi.so" \
    SNOW17_ROOT="${ROOT}/extern/snow17" \
    SNOW17_LIB_DIR="${ROOT}/extern/snow17/cmake_build" \
    SNOW17_BMI_DIR="${ROOT}/extern/snow17/src/bmi" \
    SNOW17_MOD_DIR="${ROOT}/extern/snow17/cmake_build/iso_c_bmi" \
    ISO_C_FORTRAN_BMI_PATH="${ROOT}/extern/iso_c_fortran_bmi"
install_wrapper pymt_topmodel "${ROOT}/extern/topmodel/cmake_build/libtopmodelbmi.so" \
    TOPMODEL_ROOT="${ROOT}/extern/topmodel/topmodel" \
    TOPMODEL_LIB_DIR="${ROOT}/extern/topmodel/cmake_build"

# bmi-setup is not on PyPI: name its git source in the same resolution as
# ngen_bmi (which requires bmi-setup>=0.4) so uv can't fall back to the index.
echo ">>> ngen_bmi (editable, from ${ROOT}/tools/ngen-bmi)"
"${UV_PIP[@]}" "bmi-setup @ ${BMI_GIT}#subdirectory=bmi_setup" -e "${ROOT}/tools/ngen-bmi[test]"

echo ">>> sanity checks"
"${PY}" -c "import bmi_setup, ngen_bmi; from ngen_bmi.registry import REPO_ROOT; \
assert str(REPO_ROOT) == '${ROOT}', REPO_ROOT; print('ngen_bmi', ngen_bmi.__version__, 'REPO_ROOT', REPO_ROOT)"
"${PY}" "${ROOT}/tools/bmi-wrappers/bmi_introspect.py" list
