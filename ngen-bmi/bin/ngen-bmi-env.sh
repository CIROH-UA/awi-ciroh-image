# shellcheck shell=sh
# Activate the ngen-bmi Python environment and the system compilers in the
# current shell (POSIX sh).
# Sourced by /etc/profile.d/zz-ngen-bmi.sh, /etc/bash.bashrc and the Jupyter
# kernel launcher. Set NGEN_BMI_NO_ACTIVATE=1 to leave the shell untouched.
NGEN_BMI_VENV="${NGEN_BMI_VENV:-/opt/ngen-bmi/venv}"
export NGEN_BMI_VENV
if [ -z "${NGEN_BMI_NO_ACTIVATE:-}" ] && [ -x "$NGEN_BMI_VENV/bin/python" ]; then
    VIRTUAL_ENV="$NGEN_BMI_VENV"
    VIRTUAL_ENV_PROMPT="ngen-bmi"
    # Move the venv to the front of PATH (conda activation may have pushed it
    # back), then the links to the system compilers and linker: mpicxx runs the
    # first g++ on PATH, and even /usr/bin/g++ the first ld, which would be conda's
    _toolchain=/opt/ngen-bmi/toolchain/bin
    PATH=$(printf '%s' ":$PATH:" | sed -e "s#:$NGEN_BMI_VENV/bin:#:#g" -e "s#:$_toolchain:#:#g" \
        -e 's#^:##' -e 's#:$##')
    PATH="$NGEN_BMI_VENV/bin:$_toolchain${PATH:+:$PATH}"
    unset _toolchain
    export VIRTUAL_ENV VIRTUAL_ENV_PROMPT PATH
    # Activating the conda env points CC at conda's cross-gcc, which can't link in
    # this image, and sets matching flags. Go back to the system compilers, which
    # ngen and its models are built with, so users' model builds work. A CC the
    # user chose outside conda is left alone.
    case "${CC:-}" in
        /srv/conda/*)
            CC=/usr/bin/gcc CXX=/usr/bin/g++ FC=/usr/bin/gfortran
            export CC CXX FC
            unset CPP LD AR AS NM RANLIB STRIP GCC GXX GCC_AR GCC_NM GCC_RANLIB LD_GOLD \
                CFLAGS CXXFLAGS CPPFLAGS LDFLAGS FFLAGS FORTRANFLAGS \
                DEBUG_CFLAGS DEBUG_CXXFLAGS DEBUG_CPPFLAGS \
                CMAKE_ARGS CMAKE_PREFIX_PATH
            ;;
    esac
fi
