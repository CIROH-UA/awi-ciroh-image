# ngen-bmi on JupyterHub

This image runs [NextGen (ngen)](https://github.com/pkdash/ngen/tree/ngen-bmi-model-plugins) with the
**`ngen_bmi`** Python API. With it you set model parameters and run ngen from a notebook or a
terminal.

## What is installed

| What | Where |
|---|---|
| ngen source and build. It is built with BMI C, BMI Fortran, Python, t-route routing, NetCDF, SQLite, UDUNITS and MPI. | `/ngen/ngen` (binary: `/ngen/ngen/cmake_build/ngen`) |
| `ngen` and `partitionGenerator` commands | `/usr/local/bin` |
| Model libraries: CFE, Noah-OWP-Modular, PET, TOPMODEL, SLoTH, LASAM, SAC-SMA, Snow17, SoilMoistureProfiles, SoilFreezeThaw | `/ngen/ngen/extern/**/cmake_build/*.so`, and also linked in `/dmod/shared_libs` |
| Python environment: `ngen_bmi`, `bmi_setup`, the `pymt_*` BMI wrappers and t-route | `/opt/ngen-bmi/venv` |
| Example notebook | `/opt/ngen-bmi/examples/ngen_bmi_quickstart.ipynb` |
| Example data: 5 catchments, CFE + Noah + PET + SLoTH | `/ngen/ngen/data/gauge_01073000` |
| Exact source commits | `/ngen/ngen_url`, `/ngen/bmi_url`, `/ngen/troute_url` |

Parameters can be set through `ngen_bmi` for **CFE, Noah-OWP-Modular, PET, TOPMODEL,
SoilMoistureProfiles, SoilFreezeThaw and LASAM**; only these have a parameter catalog. ngen also runs the other models. Change their parameters in
their config files.

## Notebook

New notebooks use the **Python (ngen-bmi)** kernel. To start, copy the quickstart into your
home directory from a terminal, then open it in the file browser. JupyterLab only shows files
under your home directory.

```bash
cp -n /opt/ngen-bmi/examples/ngen_bmi_quickstart.ipynb ~/
```

```python
from ngen_bmi import Project
from ngen_bmi.registry import REPO_ROOT          # /ngen/ngen
from pathlib import Path

gauge = REPO_ROOT / "data/gauge_01073000"
p = Project.load(gauge / "example_bmi_multi_realization_config_w_routing.json",
                 hydrofabric=gauge / "gauge_01073000.gpkg", root=REPO_ROOT)
p.module("cfe").set(satdk=2.0e-5)                # every catchment
p.module("cfe").set(b=8.0, catchments=["cat-11223"])
run = p.run(Path.home() / "ngen-bmi-runs/exp1")                  # serial, with t-route
run = p.run(Path.home() / "ngen-bmi-runs/exp1-mpi", nprocs=2)    # MPI, with t-route
run.catchment("cat-11223")                       # DataFrame of outputs
run.segment("wb-11224")                          # routed flow at the outlet
```

The full API is documented in `/ngen/ngen/tools/ngen-bmi/README.md`.

## Terminal

In a JupyterLab terminal, `python` is the same environment as the notebook kernel. So the code
above also runs as a script:

```bash
python my_experiment.py
python /ngen/ngen/tools/ngen-bmi/examples/change_parameters.py --out ~/ngen-bmi-runs/example
ngen --info                                      # build flags
```

To use a terminal without this environment, run `export NGEN_BMI_NO_ACTIVATE=1` before
starting a new shell, or call `/srv/conda/envs/notebook/bin/python` directly.

## Why `ngen` is a wrapper

ngen embeds Python, and it must use the Python environment it was built for: the exact same
Python and NumPy versions, plus t-route. `/usr/local/bin/ngen` puts that environment first on
`PATH` and then starts the real binary. This works whether ngen is started from the
notebook, a terminal, the default "Python 3" kernel or `mpirun`. Always call `ngen`, not
`/ngen/ngen/cmake_build/ngen`.

## Your own data

Prepare a hydrofabric subset, forcings and a realization with
[NGIAB data preprocess](https://github.com/CIROH-UA/NGIAB_data_preprocess). Run it with `uvx`,
which keeps it in its own isolated environment; it must not be installed into the ngen-bmi
environment.

```bash
uvx --from ngiab-data-preprocess==4.9.4 cli -i gage-10109001 -sfr \
    --start 2010-10-01 --end 2011-09-30 -o ~/ngen-data/gage-10109001
```

The image sets `UV_PYTHON_PREFERENCE=system`, so `uvx` prefers the image's conda Python,
whose SQLite has the R*Tree module the tool needs, over a Python that uv downloaded. If you
see `no such module: rtree`, pass the conda interpreter explicitly with
`--python /srv/conda/envs/notebook/bin/python`.

The first run downloads the CONUS hydrofabric (several GB) into `~/.ngiab/`. Load the result
with `root=` set to the output folder:

```python
data = Path.home() / "ngen-data/gage-10109001"
p = Project.load(data / "config/realization.json",
                 hydrofabric=data / "config/gage-10109001_subset.gpkg", root=data)
```

The generated files refer to NGIAB paths (`/dmod/shared_libs/...` and
`/dmod/datasets/static`, which holds Noah's parameter tables and LASAM's
`vG_default_params.dat`). These paths exist in this image, so the files work with `ngen_bmi`
and with plain `ngen`.

## Routing

t-route is built from the ngen checkout's own `extern/t-route` submodule, so it always matches
the ngen commit in the image (`/ngen/troute_url` names the exact commit).

A realization with a `routing` block runs t-route after the catchment simulation, serially or
with `nprocs=N` (t-route runs on rank 0 once every rank has finished). `drop_routing=True` skips
t-route, which is much faster, for example in parameter sweeps where only catchment outputs
matter.

```python
run = p.run(Path.home() / "ngen-bmi-runs/exp1")
run.routing()        # time, feature_id, flow (m3/s), velocity (m/s), depth (m): every segment
run.segment(11223)   # one segment; also "wb-11223" or "cat-11223"
run.chanobs()        # time, feature_id, streamflow at gaged segments
run.routing_config   # run_dir/routing_config.yaml, the t-route config this run used
```

Each run gets its own t-route config, `run_dir/routing_config.yaml`. Its input paths point at
`root`, its period (`start_datetime`, `nts`) comes from the realization's `time` block, and every
file t-route writes (nexus parquet files, `Chanobs.nc`, `troute/`, logs) goes into `run_dir`. So
routed runs work against the read-only `/ngen/ngen`. To change a t-route setting for one run,
pass `routing_overrides`, e.g. `p.run(..., routing_overrides={"compute_parameters":
{"cpu_pool": 4}})`; see `/ngen/ngen/tools/ngen-bmi/README.md`.

A 2-day routed run of the example takes noticeably longer than an unrouted one, mostly while
t-route starts up.

## Adding Python packages or models (advanced)

Everything under `/opt` and `/ngen` is read-only and is reset whenever the server restarts.
Put your own work in your home directory.

- **Python packages.** The shared environment is read-only, so `uv pip install` or
  `pip install` into it fails with a permission error. Instead, create a personal environment
  layered on top of the ngen-bmi one, and register it as a kernel:

  ```bash
  uv venv ~/envs/my-ngen --python /srv/conda/envs/notebook/bin/python --system-site-packages
  base=$(/opt/ngen-bmi/venv/bin/python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
  site=$(~/envs/my-ngen/bin/python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
  echo "import site; site.addsitedir('$base')" > "$site/ngen-bmi-base.pth"
  uv pip install --python ~/envs/my-ngen/bin/python -c /opt/ngen-bmi/constraints.txt <packages>
  ~/envs/my-ngen/bin/python -m ipykernel install --user --name my-ngen --display-name "Python (my-ngen)" \
      --env VIRTUAL_ENV "$HOME/envs/my-ngen" \
      --env PATH "$HOME/envs/my-ngen/bin:/srv/conda/envs/notebook/bin:/usr/local/bin:/usr/bin:/bin"
  ```

  - **How the layering works.** The `.pth` file uses `site.addsitedir`, so the ngen-bmi
    environment, including its editable `ngen_bmi` install, comes after your own packages
    and before the conda env.
  - **Keep the constraints file (`-c`).** It holds ngen's NumPy version, `pydantic<2` (for
    t-route) and `pyarrow<26`. Without it, a package could upgrade one of these, and ngen's
    embedded Python or routing would break.
  - **`ngen` follows the active environment.** While your environment is active
    (`VIRTUAL_ENV` set), the `ngen` wrapper uses it.

- **Models.** See the next section.

## Adding your own BMI model (model plugins)

ngen loads a model's library when a run starts, so you can add a BMI model without rebuilding
ngen. A model that ships an `ngen-plugin.json` file is a **model plugin**: `ngen-bmi plugin`
builds it in your home directory, prepares runs and starts ngen. The full guide, including how to
write a plugin file, is `/ngen/ngen/doc/ADDING_A_MODEL_TO_AN_INSTALLED_NGEN.md`.

Example with the UEB snow model. Run it in a terminal, with your own GeoPackage, forcing file,
dates and catchment ids:

```bash
mkdir -p "$(python -m site --user-site)"          # once, so the model's Python wrapper is found
git clone -b ngen-plugin https://github.com/UCHIC/ueb_bmi.git ~/ueb_bmi
CMAKE_GENERATOR=Ninja ngen-bmi plugin install ~/ueb_bmi
ngen-bmi plugin list

env -u PROJ_DATA -u PROJ_LIB -u GDAL_DATA \
    ngen-bmi plugin prepare ueb --gpkg basin.gpkg --forcing forcings.nc \
    --start 2010-12-01 --end 2011-01-31 --out ~/runs/basin-ueb --ids cat-1,cat-2 -- --synthetic
ngen-bmi plugin run ~/runs/basin-ueb
```

- **`--synthetic`** is an option of UEB's own prepare tool; see the `ueb_bmi` README for it and the
  others.
- **`CMAKE_GENERATOR=Ninja`** avoids a `write jobserver: Bad file descriptor` error when a model
  that uses MPI is built with `make`.
- **`env -u PROJ_DATA ...`** is for prepare tools with their own Python environment. Otherwise they
  read this image's PROJ database and can fail with `The EPSG code is unknown`.
- **Forcing times.** UEB's prepare tool expects `Time` in seconds since 1970. The example
  `/ngen/ngen/data/gauge_01073000/forcing.nc` stores nanoseconds, so it does not work unconverted.
- **Where things go.** Plugins are registered in `~/.local/share/ngen/plugins`, and the built model
  goes where the plugin file says (`~/.local/ueb` for UEB). Both survive a server restart. After
  the image is updated, install the plugin again.
- **Compilers.** Terminals and the "Python (ngen-bmi)" kernel use the system compilers, the ones
  ngen is built with. `conda activate` switches back to conda's compilers, which cannot link here;
  run `. /opt/ngen-bmi/bin/ngen-bmi-env.sh` afterwards to restore them. MPI and the NetCDF, HDF5
  and UDUNITS headers are installed, and `BOOST_ROOT` points to Boost 1.79 with the compiled
  `serialization` library. The BMI headers are in
  `/ngen/ngen/extern/bmi-cxx`, `/ngen/ngen/extern/iso_c_fortran_bmi` and `/ngen/ngen/include`.
- **Models without a plugin file** also work: build the library in your home directory and point
  `library_file` in the realization at its **absolute** path.

### Run the plugin in a notebook

Install the plugin first, as above, then start (or restart) the **Python (ngen-bmi)** kernel:

```python
import os
from pathlib import Path
from ngen_bmi import Project, plugins

for v in ("PROJ_DATA", "PROJ_LIB", "GDAL_DATA"):   # same purpose as `env -u` above
    os.environ.pop(v, None)

run = plugins.prepare("ueb", gpkg="basin.gpkg", forcing="forcings.nc",
                      start="2010-12-01", end="2011-01-31",
                      out="~/runs/basin-ueb", ids=["cat-1"], extra=["--synthetic"])
p = Project.from_run(run)
p.module("ueb").set(rho=250)                       # p.module("ueb").parameters() lists them all
result = p.run(Path.home() / "runs/ueb-exp1")
result.catchment("cat-1")                          # DataFrame of outputs
```

### Chain the plugin with another model

`chain_run` puts the plugin's model into an existing realization, in front of one of its models.
Here UEB's water output (`SWIT`) becomes CFE's rain input, in place of what supplied it before:

```python
chained = plugins.chain_run(Path.home() / "runs/basin-ueb", "realization.json", "cfe")
p = Project.from_run(chained.run_file)
p.module("cfe").set(satdk=2e-5)
result = p.run(Path.home() / "runs/ueb-cfe")
```

- **`realization.json`** is a realization that already includes CFE. If its relative paths start
  from another folder, pass `base_root=`. For the bundled example that is `base_root=REPO_ROOT`
  (`from ngen_bmi.registry import REPO_ROOT`).
- **Other models.** Give the model's name in place of `"cfe"`. If its input has a different name
  from CFE's, also pass a mapping, e.g. `mapping={"precipitation_rate": "SWIT"}` for LASAM.
- **Period and forcing** come from the plugin's run, so its forcing file must also hold the
  variables that the other models read.
- **Warnings.** `not a declared output of any module` means `chain_run` could not confirm an input's
  source from the realization alone. The bundled example prints several and still runs.

All the options are in "Chaining a model into a base realization" in
`/ngen/ngen/tools/ngen-bmi/README.md`.

## Known limitations

- **TOPMODEL.** Its BMI reports the wrong size for its 8 calibration parameters (see
  `/ngen/ngen/topmodel-issue-ticket.md`). Runs in ngen are fine. Checking a TOPMODEL
  parameter change with `ngen_bmi`'s `validate()` can fail until the upstream fix lands.
- **CFE `max_gw_storage`.** It is always applied by editing the config file (see
  `/ngen/ngen/cfe-issue-ticket.md`).
- **`ngen_bmi` does not support yet:**
  - realizations that already have a per-`catchments` block;
  - changing the simulation period through the API.
