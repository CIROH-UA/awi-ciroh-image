##########
# ngen-bmi JupyterHub (2i2c / CIROH) user image
#
# Builds NextGen (ngen) from pkdash/ngen@ngen-bmi-model-plugins with BMI C, BMI Fortran,
# embedded Python, t-route routing and MPI, together with the hydrological
# models ngen-bmi supports (all except UEB), the pymt_* Python BMI wrappers
# (pkdash/BMI) and the `ngen_bmi` Python API. Users set model parameters and
# run ngen from a notebook (kernel "Python (ngen-bmi)") or from a terminal,
# where `python` resolves to the same environment.
#
# The compile toolchain is kept in the final image so that users can build
# additional BMI models in their own home directory and run them with the
# installed ngen as model plugins (`ngen-bmi plugin install`, see
# /ngen/ngen/doc/ADDING_A_MODEL_TO_AN_INSTALLED_NGEN.md).
#
# Stage graph:
#   toolchain -> base -> ngen_clone -> ngen_build ---\
#                        ngen_clone -> troute_build -- > final (toolchain + build outputs)
#   toolchain -> boost_build -------------------------/
#   toolchain ---------------------------------------/
#
# t-route is built from ngen's own extern/t-route submodule, so the routing
# code always matches the ngen commit it is compiled into.
##########
ARG BASE_IMAGE=pangeo/pangeo-notebook:2024.04.08

FROM ${BASE_IMAGE} AS toolchain
USER root
ENV DEBIAN_FRONTEND=noninteractive

# System packages for both the build stages and the final image: compilers,
# netCDF/HDF5/UDUNITS/SQLite headers and MPI. The final image keeps them on
# purpose, so users can build their own BMI models in their home directory.
# One list, so the build and run environments can't drift apart.
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc g++ gfortran make cmake ninja-build pkg-config git wget curl ca-certificates \
    flex bison bzip2 vim less \
    sqlite3 libsqlite3-dev libexpat1-dev libudunits2-dev zlib1g-dev \
    mpich libmpich-dev \
    libhdf5-dev libnetcdf-dev libnetcdff-dev libnetcdf-c++4-dev \
    && rm -rf /var/lib/apt/lists/*

# Compiler env shared by ngen, t-route, the extern model builds and users'
# own builds. The conda env ships its own gcc; force the system toolchain.
ENV CC=/usr/bin/gcc CXX=/usr/bin/g++ FC=/usr/bin/gfortran
# ngen needs Boost >= 1.79 (Ubuntu 22.04 ships 1.74); the conda "notebook" env
# of the base image already provides newer Boost headers.
ENV BOOST_ROOT=/srv/conda/envs/notebook
RUN boost=$(grep -m1 '#define BOOST_VERSION ' ${BOOST_ROOT}/include/boost/version.hpp | awk '{print $3}') && \
    echo "Boost ${boost}" && test "${boost}" -ge 107900

###################################
# Compiled Boost.Serialization for users' model plugins (e.g. UEB): the conda env
# only has Boost's headers. Built with the system compiler, like the models are.
FROM toolchain AS boost_build
ARG BOOST_VERSION=1.79.0
ARG BOOST_SHA256=475d589d51a7f8b3ba2ba4eda022b170e562ca3b760ee922c146b6c65856ef39
RUN archive=boost_$(echo ${BOOST_VERSION} | tr . _) && cd /tmp && \
    curl -fsSL --retry 3 -o boost.tar.bz2 \
        https://archives.boost.io/release/${BOOST_VERSION}/source/${archive}.tar.bz2 && \
    echo "${BOOST_SHA256}  boost.tar.bz2" | sha256sum -c - && \
    tar -xjf boost.tar.bz2 && cd ${archive} && \
    ./bootstrap.sh --with-toolset=gcc --with-libraries=serialization --prefix=/opt/boost && \
    ./b2 install --prefix=/opt/boost toolset=gcc variant=release link=shared threading=multi && \
    ls /opt/boost/lib/libboost_serialization.so && \
    rm -rf /tmp/boost*

###################################
FROM toolchain AS base

# Which ngen gets compiled in (and, through its extern/t-route submodule, which
# t-route). The default is the branch with ngen_bmi's routing and model plugin
# support (users add BMI models without rebuilding ngen); CI can't
# pass build args, so the default is what CI builds and tests. Override with
# e.g. --build-arg NGEN_BRANCH=ngen-bmi.
ARG NGEN_REPO=pkdash/ngen
ARG NGEN_BRANCH=ngen-bmi-model-plugins
ENV NGEN_REPO=${NGEN_REPO} \
    NGEN_BRANCH=${NGEN_BRANCH}

# Make RUN commands use the conda "notebook" env (the Python ngen embeds)
SHELL ["mamba", "run", "--no-capture-output", "-n", "notebook", "/bin/bash", "-o", "pipefail", "-c"]

###################################
FROM base AS ngen_clone
WORKDIR /ngen
ADD https://api.github.com/repos/${NGEN_REPO}/git/refs/heads/${NGEN_BRANCH} /tmp/ngen_version.json
# Only the submodules this image builds. Left out on purpose: test/googletest
# (tests off), extern/lstm, extern/dhbv2, extern/summa, extern/ueb-bmi and
# extern/ewts (not in this image).
RUN git clone --depth 1 --single-branch --branch $NGEN_BRANCH https://github.com/$NGEN_REPO.git ngen && \
    cd ngen && \
    git submodule update --init --recursive --depth 1 -- \
        extern/pybind11 \
        extern/bmi-cxx \
        extern/netcdf-cxx4/netcdf-cxx4 \
        extern/sloth \
        extern/cfe/cfe \
        extern/topmodel/topmodel \
        extern/evapotranspiration/evapotranspiration \
        extern/lgar-c/LGAR-C \
        extern/noah-owp-modular/noah-owp-modular \
        extern/SoilFreezeThaw/SoilFreezeThaw \
        extern/SoilMoistureProfiles/SoilMoistureProfiles \
        extern/sac-sma \
        extern/snow17 \
        extern/t-route && \
    echo "$(git remote get-url origin | sed 's/\.git$//')/tree/$(git rev-parse HEAD)" > /ngen/ngen_url

###################################
# t-route, built from ngen's extern/t-route submodule (the commit the ngen
# branch pins). Its wheels are installed into the ngen-bmi venv in `final`.
FROM ngen_clone AS troute_build
WORKDIR /ngen/ngen/extern/t-route
ENV NETCDF=/usr/include
RUN pip3 install uv
# Record the exact t-route commit built, for provenance in the final image
RUN test -f compiler.sh || { echo "extern/t-route has no compiler.sh: the ngen branch pins an obsolete t-route"; exit 1; } && \
    echo "$(git remote get-url origin | sed 's/\.git$//')/tree/$(git rev-parse HEAD)" > /tmp/troute_url && \
    cat /tmp/troute_url
RUN uv pip install --system -r requirements.txt && \
    uv pip install --system build wheel
RUN sed -i 's/build_[a-z]*=/#&/' compiler.sh && ./compiler.sh no-e
# `mamba run` activates the env's conda compilers, which override CC/CXX with a
# conda cross-gcc that can't link against the system libgcc; force the system ones.
RUN export CC=/usr/bin/gcc CXX=/usr/bin/g++ && \
    uv pip install --system --config-setting='--build-option=--use-cython' src/troute-network/ && \
    uv build --wheel --config-setting='--build-option=--use-cython' src/troute-network/ && \
    uv pip install --system --no-build-isolation --config-setting='--build-option=--use-cython' src/troute-routing/ && \
    uv build --wheel --no-build-isolation --config-setting='--build-option=--use-cython' src/troute-routing/ && \
    uv build --wheel --no-build-isolation src/troute-config/ && \
    uv build --wheel --no-build-isolation src/troute-nwm/

###################################
FROM ngen_clone AS ngen_build
WORKDIR /ngen/ngen
# Parallel compile jobs; lower it (--build-arg BUILD_JOBS=4) on small machines
# if the compiler gets OOM-killed ("Killed signal terminated program cc1plus").
ARG BUILD_JOBS=""

# One MPI-enabled build: it runs both serially and under mpirun, which is all
# ngen_bmi needs. The `ngen` target also builds every enabled extern model into
# extern/<model>/cmake_build (PET one level deeper). SFT and SMP are left out
# here and built standalone below.
RUN TRIPLET=$(/usr/bin/gcc -dumpmachine) && \
    cmake -G Ninja -B cmake_build -S . \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_C_COMPILER=/usr/bin/gcc \
        -DCMAKE_CXX_COMPILER=/usr/bin/g++ \
        -DCMAKE_Fortran_COMPILER=/usr/bin/gfortran \
        -DNGEN_UPDATE_GIT_SUBMODULES:BOOL=OFF \
        -DNGEN_WITH_TESTS:BOOL=OFF \
        -DNGEN_WITH_MPI:BOOL=ON \
        -DNGEN_WITH_NETCDF:BOOL=ON \
        -DNGEN_WITH_SQLITE:BOOL=ON \
        -DNGEN_WITH_UDUNITS:BOOL=ON \
        -DUDUNITS_QUIET:BOOL=ON \
        -DNGEN_WITH_BMI_C:BOOL=ON \
        -DNGEN_WITH_BMI_FORTRAN:BOOL=ON \
        -DNGEN_WITH_PYTHON:BOOL=ON \
        -DNGEN_WITH_ROUTING:BOOL=ON \
        -DNGEN_WITH_EXTERN_UEB:BOOL=OFF \
        -DBOOST_ROOT=${BOOST_ROOT} \
        -DNetCDF_ROOT=/usr/lib/${TRIPLET} \
        -DCMAKE_PREFIX_PATH=/usr/lib/${TRIPLET} && \
    cmake --build cmake_build --target ngen partitionGenerator -- -j ${BUILD_JOBS:-$(nproc)}
# `ngen --info` exits non-zero even on success; check the flags it prints instead
RUN { ./cmake_build/ngen --info || true; } > /tmp/ngen_info.txt && cat /tmp/ngen_info.txt && \
    for flag in BMI_C BMI_FORTRAN PYTHON ROUTING NETCDF SQLITE UDUNITS MPI; do \
        grep -Eq "NGEN_WITH_${flag}: ON" /tmp/ngen_info.txt || { echo "ngen built without NGEN_WITH_${flag}"; exit 1; }; \
    done

# SAC-SMA and Snow17 are not part of ngen's CMake; build them standalone, the
# same way the fork's `make -C commands build-sac-sma-lib / build-snow17-lib` do.
RUN for model in sac-sma:sacbmi snow17:snow17bmi; do \
        dir=${model%%:*}; target=${model##*:}; \
        cmake -G Ninja -S extern/${dir} -B extern/${dir}/cmake_build \
            -DCMAKE_BUILD_TYPE=Release \
            -DCMAKE_C_COMPILER=/usr/bin/gcc \
            -DCMAKE_CXX_COMPILER=/usr/bin/g++ \
            -DCMAKE_Fortran_COMPILER=/usr/bin/gfortran \
            -DISO_C_FORTRAN_BMI_PATH=/ngen/ngen/extern/iso_c_fortran_bmi && \
        cmake --build extern/${dir}/cmake_build --target ${target} -- -j ${BUILD_JOBS:-$(nproc)} || exit 1; \
    done

# SoilFreezeThaw and SoilMoistureProfiles are built only standalone, with
# -DNGEN=1, as the fork's `make -C commands build-sft-lib / build-smp-lib` do.
# ngen's in-tree build (NGEN_WITH_EXTERN_SFT/SMP) compiles them with hidden C++
# visibility, so the pymt_sft / pymt_smp wrappers couldn't link their BMI
# classes. ngen only dlopen()s these libraries, so it needs no in-tree build.
# (`mamba run` sets CC/CXX to conda's cross-compilers, which these projects read
# from the environment; force the system ones.)
RUN export CC=/usr/bin/gcc CXX=/usr/bin/g++ && \
    for model in SoilFreezeThaw:sftbmi SoilMoistureProfiles:smpbmi; do \
        dir=${model%%:*}; target=${model##*:}; \
        cmake -G Ninja -S extern/${dir}/${dir} -B extern/${dir}/cmake_build -DNGEN=1 \
            -DCMAKE_BUILD_TYPE=Release \
            -DCMAKE_C_COMPILER=/usr/bin/gcc \
            -DCMAKE_CXX_COMPILER=/usr/bin/g++ && \
        cmake --build extern/${dir}/cmake_build --target ${target} -- -j ${BUILD_JOBS:-$(nproc)} && \
        nm -DC extern/${dir}/cmake_build/lib${target}.so | grep ' Bmi' > /dev/null || exit 1; \
    done

# Drop object files and CMake bookkeeping. Keep the libraries, Fortran *.mod
# files (Noah's cmake_build/mod, Snow17's cmake_build/iso_c_bmi), the *.pc
# files and the headers: the pymt_* wrappers compile against them in `final`.
RUN find cmake_build extern -name '*.o' -delete && \
    find cmake_build extern -type d -name CMakeFiles -prune -exec rm -rf {} + && \
    rm -rf .git

# Record the Python and NumPy versions ngen was built against. ngen's embedded
# Python refuses to start if they differ at run time, so the final image pins
# NumPy in the ngen-bmi venv to exactly this version.
RUN python -c "import numpy; print(f'numpy=={numpy.__version__}')" > /ngen/constraints.txt && \
    python -c "import platform; print(platform.python_version())" > /ngen/python_version && \
    cat /ngen/constraints.txt /ngen/python_version

###################################
FROM toolchain AS final
# pkdash/BMI: source of bmi_setup and of the pymt_* wrappers. A branch, tag or
# commit; the resolved commit is what gets installed (see /ngen/bmi_url).
ARG BMI_REPO=pkdash/BMI
ARG BMI_REF=add-bmi-setup

ENV PATH=${NB_PYTHON_PREFIX}/bin:$PATH \
    NETCDF=/usr/include

# ngen checkout with its build tree. It must stay at exactly /ngen/ngen:
# ngen_bmi locates the repo from its own (editable) install location, and the
# realizations in the repo use repo-relative library paths.
COPY --from=ngen_build /ngen /ngen
COPY --from=troute_build /ngen/ngen/extern/t-route/src/troute-*/dist/*.whl /tmp/troute-wheels/
COPY --from=troute_build /tmp/troute_url /ngen/troute_url
# Compiled Boost for users' model builds, in place of the header-only conda one
# that ngen itself was compiled with
COPY --from=boost_build /opt/boost /opt/boost
ENV BOOST_ROOT=/opt/boost

# Make every model library loadable without LD_LIBRARY_PATH
RUN find /ngen/ngen/cmake_build /ngen/ngen/extern -name 'lib*.so*' -printf '%h\n' \
        | sort -u > /etc/ld.so.conf.d/ngen.conf && \
    echo /opt/boost/lib > /etc/ld.so.conf.d/boost.conf && \
    cat /etc/ld.so.conf.d/ngen.conf && \
    ldconfig

# NGIAB-compatible paths, so realizations produced by ngiab-data-preprocess
# (library_file=/dmod/shared_libs/..., Noah parameter_dir=/dmod/datasets/static/,
# LASAM/CASAM soil_params_file=/dmod/datasets/static/vG_default_params.dat)
# also run with plain `ngen`. ngen_bmi remaps these paths on its own when they
# are missing. /dmod/datasets/static is a directory of links (Noah's parameter
# tables plus LASAM's soil parameters), so nothing is added to the ngen tree.
RUN mkdir -p /dmod/shared_libs /dmod/datasets/static && \
    find /ngen/ngen/extern -path '*/cmake_build/*' -name 'lib*.so*' -exec ln -sf {} /dmod/shared_libs/ \; && \
    ln -s /ngen/ngen/extern/noah-owp-modular/noah-owp-modular/parameters/* /dmod/datasets/static/ && \
    vg=/ngen/ngen/extern/lgar-c/LGAR-C/data/vG_default_params.dat && \
    test -f ${vg} && ln -s ${vg} /dmod/datasets/static/

# Support files: ngen wrapper, kernel launcher, shell activation, build script
# (docs and examples are copied at the end, to keep this layer cache stable)
COPY ngen-bmi/bin/ /opt/ngen-bmi/bin/
COPY ngen-bmi/build/ /opt/ngen-bmi/build/
COPY ngen-bmi/jupyter/ /opt/ngen-bmi/jupyter/
COPY ngen-bmi/profile.d/ /opt/ngen-bmi/profile.d/
# toolchain/bin: the system compilers and linker, which ngen-bmi-env.sh puts ahead
# of the conda env's (those can't link in this image) for users' model builds
RUN chmod 0755 /opt/ngen-bmi/bin/* && \
    mkdir -p /opt/ngen-bmi/toolchain/bin && \
    for tool in gcc g++ gfortran cc c++ cpp ld as ar nm ranlib strip; do \
        test -x /usr/bin/${tool} && ln -s /usr/bin/${tool} /opt/ngen-bmi/toolchain/bin/ || exit 1; \
    done && \
    ln -s /opt/ngen-bmi/bin/ngen /usr/local/bin/ngen && \
    ln -s /ngen/ngen/cmake_build/partitionGenerator /usr/local/bin/partitionGenerator

# The `ngen` on PATH is a wrapper that puts the ngen-bmi venv first on PATH, so
# ngen's embedded Python uses the venv (t-route, pydantic<2) no matter where it
# is started from. ngen_bmi picks these up through NGEN_BIN/NGEN_PARTITION_GENERATOR.
ENV NGEN_BMI_VENV=/opt/ngen-bmi/venv \
    NGEN_BIN=/usr/local/bin/ngen \
    NGEN_PARTITION_GENERATOR=/usr/local/bin/partitionGenerator \
    NGEN_MPIRUN=/usr/bin/mpirun.mpich \
    NGEN_REPO_ROOT=/ngen/ngen \
    RDMAV_FORK_SAFE=1 \
    UV_COMPILE_BYTECODE=1

##########
# Jupyter server env (conda "notebook"): uv and the HydroShare integration.
# nbfetch / hsfiles-jupyter need pydantic>1, which is why the ngen Python stack
# lives in a separate venv below.
##########
RUN pip install --no-cache-dir uv && \
    uv pip install --system --no-cache-dir \
        git+https://github.com/hydroshare/nbfetch.git@hspuller-auth \
        hsfiles-jupyter \
    && python -m hsfiles_jupyter \
    && jupyter server extension enable --py nbfetch --sys-prefix

##########
# ngen-bmi venv. ngen's embedded Python requires the exact Python and NumPy
# versions it was built with, so the venv is created on the conda interpreter
# ngen was built against, and every install (including isolated builds of the
# Cython wrappers) is constrained to ngen's NumPy version. pyarrow>=26 needs
# NumPy 2 and t-route needs pydantic<2, so both are constrained as well.
##########
RUN test "$(python -c 'import platform; print(platform.python_version())')" = "$(cat /ngen/python_version)" && \
    { cat /ngen/constraints.txt; \
      echo 'pydantic<2'; \
      echo 'pyarrow<26'; } > /opt/ngen-bmi/constraints.txt && \
    cat /opt/ngen-bmi/constraints.txt && \
    numpy_version=$(sed -n 's/^numpy==//p' /opt/ngen-bmi/constraints.txt) && \
    uv venv --system-site-packages --python /srv/conda/envs/notebook/bin/python ${NGEN_BMI_VENV} && \
    UV_CONSTRAINT=/opt/ngen-bmi/constraints.txt UV_BUILD_CONSTRAINT=/opt/ngen-bmi/constraints.txt \
    uv pip install --python ${NGEN_BMI_VENV}/bin/python --no-cache-dir \
        "numpy==${numpy_version}" \
        /tmp/troute-wheels/*.whl \
        'pydantic<2' \
        'pyarrow<26' \
        'netCDF4>=1.6.5' \
        'pandas>=2.0,<3.0' \
    && rm -rf /tmp/troute-wheels

# bmi_setup, the pymt_* wrappers and ngen_bmi, from the resolved pkdash/BMI commit
ADD https://api.github.com/repos/${BMI_REPO}/commits/${BMI_REF} /tmp/bmi_commit.json
RUN bmi_sha=$(python -c "import json; print(json.load(open('/tmp/bmi_commit.json'))['sha'])") && \
    echo "https://github.com/${BMI_REPO}/tree/${bmi_sha}" > /ngen/bmi_url && \
    BMI_REPO=${BMI_REPO} BMI_SHA=${bmi_sha} bash /opt/ngen-bmi/build/install-ngen-bmi.sh && \
    rm /tmp/bmi_commit.json

# Jupyter kernel "Python (ngen-bmi)", made the default for new notebooks.
# - The kernelspec goes to /usr/local/share/jupyter (a system data path):
#   nb_conda_kernels, active in the base image, re-lists every kernelspec found
#   inside a conda env, which would show this kernel twice.
# - The default is set in the main jupyter_server_config.json (absent in the
#   base image): files in jupyter_server_config.d/ only enable extensions.
RUN kernel_dir=/usr/local/share/jupyter/kernels/ngen-bmi && \
    mkdir -p ${kernel_dir} && \
    cp /opt/ngen-bmi/jupyter/kernel.json ${kernel_dir}/ && \
    { cp /srv/conda/envs/notebook/share/jupyter/kernels/python3/logo-* ${kernel_dir}/ 2>/dev/null || true; } && \
    test ! -e /srv/conda/envs/notebook/etc/jupyter/jupyter_server_config.json && \
    cp /opt/ngen-bmi/jupyter/jupyter_server_config.json /srv/conda/envs/notebook/etc/jupyter/jupyter_server_config.json

# Terminals: activate the ngen-bmi venv for login shells (zz- sorts after the
# base image's init_conda.sh, which would otherwise put conda first again) and
# for interactive non-login shells. Set NGEN_BMI_NO_ACTIVATE=1 to opt out.
RUN cp /opt/ngen-bmi/profile.d/zz-ngen-bmi.sh /etc/profile.d/zz-ngen-bmi.sh && \
    printf '\n# ngen-bmi: use the ngen-bmi Python environment in terminals\n. /etc/profile.d/zz-ngen-bmi.sh\n' >> /etc/bash.bashrc

# User guide and example notebook (outside $HOME, which 2i2c replaces with a
# persistent volume)
COPY ngen-bmi/README.md /opt/ngen-bmi/README.md
COPY ngen-bmi/examples/ /opt/ngen-bmi/examples/

# Make uv/uvx in user sessions prefer the image's Pythons over uv-managed ones
# (e.g. for `uvx --from ngiab-data-preprocess ...`). Otherwise uv may pick a
# uv-managed Python left in the persistent home volume whose SQLite lacks the
# R*Tree module, which ngiab-data-preprocess needs for GeoPackage subsetting
# ("no such module: rtree"). Conda's Python has R*Tree. Unlike pinning UV_PYTHON,
# this still honours .python-version / requires-python (uv falls back to a
# managed Python when no image Python satisfies them) and leaves `uv pip`
# targeting the active venv.
ENV UV_PYTHON_PREFERENCE=system

COPY ./tests /tests
RUN chmod +x /tests/test-entrypoint.sh && \
    chown -R ${NB_USER}:${NB_USER} /home/${NB_USER} /tests

USER ${NB_USER}
WORKDIR /home/${NB_USER}
