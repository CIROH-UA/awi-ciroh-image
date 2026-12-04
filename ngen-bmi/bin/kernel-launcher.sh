#!/bin/bash
# Jupyter kernel "Python (ngen-bmi)": run ipykernel from the ngen-bmi venv with
# the venv first on PATH, so ngen started from the notebook (by ngen_bmi or
# `!ngen ...`) sees the same Python environment as the notebook itself.
unset NGEN_BMI_NO_ACTIVATE
. /opt/ngen-bmi/bin/ngen-bmi-env.sh
exec "${NGEN_BMI_VENV}/bin/python" -m ipykernel_launcher "$@"
