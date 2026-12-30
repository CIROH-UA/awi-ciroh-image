#!/bin/bash
# Smoke tests for the ngen-bmi image; CI runs this with `docker run <image> /tests/test-entrypoint.sh`.
set -uo pipefail

VENV_PYTHON=${NGEN_BMI_VENV:-/opt/ngen-bmi/venv}/bin/python
status=0

# 1. Image smoke tests (this repo)
cd /tests && "${VENV_PYTHON}" tests.py -v 2>&1 | tee /tmp/image_tests.log || status=1

# 2. ngen_bmi's own test suite (pkdash/ngen tools/ngen-bmi), all of it: unit
#    tests plus the ngen integration layers (markers `ngen` and `routing`; no -m
#    filter, so the routed runs are included). It only writes to pytest's
#    tmp_path, so it runs in place against the read-only repo.
echo; echo "===== ngen_bmi package tests (pytest) ====="
#    Deselected: six tests that check ngen_bmi *remaps* NGIAB paths
#    (/dmod/shared_libs/..., /dmod/datasets/static/, and LASAM's
#    /dmod/datasets/static/vG_default_params.dat) when they don't exist. This
#    image provides those paths on purpose (NGIAB compatibility), so nothing is
#    remapped there; the remapping itself is irrelevant in this image.
#    Also deselected: test_prep_env_rebuilt_when_python_changes. It requests
#    Python 3.0 and 3.1 as stand-ins, which only works without uv on PATH; uv
#    (installed in this image) refuses versions below 3.6. Drop this once the
#    test in pkdash/ngen uses real versions.
cd /ngen/ngen/tools/ngen-bmi && \
    "${VENV_PYTHON}" -m pytest -p no:cacheprovider -ra \
        --deselect tests/test_project.py::test_missing_library_is_mapped_to_local_build \
        --deselect tests/test_project.py::test_missing_parameter_dir_is_replaced_in_written_configs \
        --deselect tests/test_project.py::test_parameter_dir_edit_combines_with_parameter_changes \
        --deselect tests/test_project.py::test_parameters_opens_a_localized_copy \
        --deselect tests/test_project.py::test_lasam_parameters_edit_ngiab_casam_configs \
        --deselect tests/test_project.py::test_missing_config_file_is_mapped_to_local_file \
        --deselect tests/test_plugin_install.py::test_prep_env_rebuilt_when_python_changes \
        2>&1 | tee /tmp/ngen_bmi_pytest.log || status=1

exit ${status}
