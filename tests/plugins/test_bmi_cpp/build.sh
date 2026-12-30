#!/bin/bash
# Build ngen's C++ BMI test model into $PREFIX. The ngen checkout is read-only
# for users, so the build tree goes under $PREFIX too.
set -euo pipefail
cmake -S "${NGEN_REPO_ROOT:-/ngen/ngen}/extern/test_bmi_cpp" -B "${PREFIX:?}/build" \
    -DCMAKE_INSTALL_PREFIX="${PREFIX}" -DCMAKE_INSTALL_LIBDIR=lib
cmake --build "${PREFIX}/build"
cmake --install "${PREFIX}/build"
