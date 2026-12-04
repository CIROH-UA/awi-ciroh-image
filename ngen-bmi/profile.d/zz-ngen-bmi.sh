# shellcheck shell=sh
# ngen-bmi: make `python` in terminals the ngen-bmi environment (the same one as
# the "Python (ngen-bmi)" notebook kernel). Named zz- so it runs after the base
# image's init_conda.sh. Opt out with: export NGEN_BMI_NO_ACTIVATE=1
. /opt/ngen-bmi/bin/ngen-bmi-env.sh
