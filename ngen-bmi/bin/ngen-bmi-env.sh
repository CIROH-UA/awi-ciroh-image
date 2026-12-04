# shellcheck shell=sh
# Activate the ngen-bmi Python environment in the current shell (POSIX sh).
# Sourced by /etc/profile.d/zz-ngen-bmi.sh, /etc/bash.bashrc and the Jupyter
# kernel launcher. Set NGEN_BMI_NO_ACTIVATE=1 to leave the shell untouched.
NGEN_BMI_VENV="${NGEN_BMI_VENV:-/opt/ngen-bmi/venv}"
export NGEN_BMI_VENV
if [ -z "${NGEN_BMI_NO_ACTIVATE:-}" ] && [ -x "$NGEN_BMI_VENV/bin/python" ]; then
    VIRTUAL_ENV="$NGEN_BMI_VENV"
    VIRTUAL_ENV_PROMPT="ngen-bmi"
    # Move the venv to the front of PATH (conda activation may have pushed it back)
    PATH=$(printf '%s' ":$PATH:" | sed -e "s#:$NGEN_BMI_VENV/bin:#:#g" -e 's#^:##' -e 's#:$##')
    PATH="$NGEN_BMI_VENV/bin${PATH:+:$PATH}"
    export VIRTUAL_ENV VIRTUAL_ENV_PROMPT PATH
fi
