# Simulating the Satartia CO2 release with ERF

## Overview

This guide shows how to simulate the February 22, 2020 CO2 pipeline rupture near Satartia, Mississippi with ERF, treating the released gas as a heavy gas that changes the air's density. It covers the changes to ERF's equations, getting and building the code, running wind scenarios, and making plume movies.

The case is an 8 km x 8 km domain of real terrain (SRTM, about 30 m resolution) centred on the rupture. It uses a 400 x 400 x 56 mesh with 20 m horizontal cells and a vertical grid that starts at 1.5 m at the ground. The gas is released at the digitised mass flow rate of the event: about 8,200 to 14,000 kg/s, 7.56 million kg in all, ending at 806 s. There is no single historical wind, so the case is set up to explore how the CO2 would have moved under different wind speeds and directions.

## 1. How the equations were modified for the heavy gas

The released CO2 is carried as a second gas with its own gas constant, so it changes the pressure, the buoyancy and the inertia of the air it mixes with. The changes are on the `heavy-gas-species` branch and are turned on with `erf.heavy_gas.enable = true`. With the option off, or on with no gas present, results are bit-for-bit identical to standard ERF.

### The gas variable

The first passive scalar, `rhoadv_0`, holds the CO2 mass per unit volume, written as ρ_d q_g. Here ρ_d is the dry-air density and q_g = ρ_g / ρ_d is the gas mixing ratio. The potential temperature θ stays the dry-air potential temperature, and the gas is given the c_p of dry air. The gas constant is set with `erf.heavy_gas.R`; for CO2 it is 188.9 J/kg/K, against 287 J/kg/K for dry air.

### Where the gas enters

The equation of state takes the moist form, with the water-vapour term R_v q_v replaced by R_g q_g:

```math
p = \rho_d \, T \, (R_d + q_g R_g)
```

The density in the buoyancy term (`erf.buoyancy_type = 1`) includes the gas, so a CO2-laden parcel at the ambient temperature is heavier than the air around it because of its molar mass alone:

```math
\rho' = \rho_d (1 + q_g) - \rho_0
```

The inertia in the momentum equations is the total density, ρ_d (1 + q_g). All three changes are made both in the slow right-hand side and in the acoustic substeps: the fast coefficients, the θ extrapolation with and without terrain, and the momentum reflux.

### The release

ERF's existing mass source (`erf.mass_source`) injects the gas over a cylinder: here every cell within 50 m of the rupture and less than 20 m above the ground. The rate comes from a table of time and mass flow rate. With the heavy gas on, a fraction Y (`erf.mass_source.gas_mass_fraction`, default 1) of the release goes to the gas and the rest to dry air. With S = ṁ / V, the release rate per unit volume:

```math
S_{\rho} = (1 - Y)\, S, \qquad S_{\rho q_g} = Y S, \qquad S_{\rho\theta} = (1 - Y)\, S\, \theta + \frac{\rho_d}{\rho_d + \rho_g}\, S\, (\theta_{src} - \theta)
```

The last term is zero unless `erf.mass_source.theta` is set. The Satartia case leaves it unset, so the CO2 enters at the temperature of the cells it goes into. That makes it about 1.5 times as dense as the surrounding air from its molar mass alone; the cooling of the expanding jet is not modelled. If the gas pushes the dry air almost entirely out of a source cell, q_g becomes ill-conditioned. ERF stops if the dry air falls below `erf.mass_source.min_dry_fraction` (default 0.01) of a source cell's mass.

### Restrictions

The heavy-gas option requires:

- `erf.compressibility_type = FullyCompressible` and `erf.buoyancy_type = 1`
- the `RK3_ImplicitSubstep` time integrator at every level
- `erf.transport_scalar = true` and no moisture model
- `erf.terrain_type` = `None` or `StaticFittedMesh`

ERF stops at start-up if any of these is not met. The heavy-gas inputs are not saved in checkpoints, so a restart must set them again; otherwise the gas becomes a passive tracer.

### Diagnostics and tests

With the heavy gas on, the plotfile `pressure`, `temp` and `buoyancy` include the gas. Two new plot variables are available: `heavy_gas_mass_fraction`, ρ_g / (ρ_d + ρ_g), and `total_density`, ρ_d + ρ_g. The integrated diagnostics also print `TOTAL MASS`, the dry air plus the gas.

Three test decks on the branch check the implementation:

| Deck in `Tests/test_files/` | What it checks | Result |
| --- | --- | --- |
| `HeavyGas_Layer` | a CO2 layer at rest in hydrostatic balance | \|w\| stays about 2e-13 m/s |
| `HeavyGas_LockExchange` | a gravity current from a lock of gas | front speed about 6.3 m/s, against 6.0–6.4 m/s from 0.65–0.7 √(g′h₀) |
| `HeavyGas_MassSource` | a release into a closed box | dry air, gas and total mass grow at the set rates to round-off; density excess 0.83% against 0.80% for ideal mixing |

The full input reference is the Heavy Gas section of `Docs/sphinx_doc/Inputs.rst` on the branch.

## 2. Getting and building the code

The code and the case live on the `heavy-gas-species` branch of the public fork [github.com/asalmgren/ERF](https://github.com/asalmgren/ERF). The heavy-gas changes are not yet in the main ERF repository. The branch is current with ERF's `development` branch, plus the heavy-gas commits and the Satartia case.

### Requirements

- a C++20 compiler, as ERF and AMReX now require (the case was built with GCC), GNU Make and an MPI library
- optionally CUDA for NVIDIA GPUs; HIP and SYCL builds for AMD and Intel GPUs also work in ERF
- Python 3 with numpy and matplotlib, for the scripts
- ffmpeg, only to turn movie frames into an mp4

### Clone

ERF uses AMReX as a git submodule. The case only needs that one, so you can skip the larger optional submodules:

```bash
git clone -b heavy-gas-species https://github.com/asalmgren/ERF.git
cd ERF
git submodule update --init Submodules/AMReX
```

### Build

The case builds in its own directory with ERF's generic problem setup:

```bash
cd Exec/HeavyGas/Satartia
make -j8
```

That gives a CPU executable with MPI, named like `ERF3d.gnu.TPROF.MPI.ex`. The settings are in the `GNUmakefile` there:

- **GPUs:** set `USE_CUDA = TRUE` (or `USE_HIP`/`USE_SYCL`), or pass it on the command line: `make -j8 USE_CUDA=TRUE`. Use one CUDA version for both the build and the run.
- **Compiler:** `COMP = gnu` by default; `COMP = intel-llvm` or `llvm` also work with AMReX.
- **Clean rebuild:** after changing compilers or CUDA versions, run `make realclean` first. Object files from different versions cannot be linked together.

The build takes several minutes. NetCDF and FFT are not needed: the terrain is read from a text file and the decks are fully compressible.

## 3. Running the case

Each wind scenario is one run of `run_scenario.sh`, which sets up and runs the scenario in its own subdirectory. All the inputs live in `Exec/HeavyGas/Satartia`, and each run writes its output under `scenarios/` there.

### Directory layout

```text
Exec/HeavyGas/Satartia/
├── GNUmakefile                 build settings (CPU/GPU, compiler)
├── ERF3d.gnu.TPROF.MPI.ex      the executable, after make
├── inputs_satartia_heavygas    main deck: the release as CO2
├── inputs_satartia             the release as air, a passive tracer
├── inputs_satartia_dense197    older proxy: air released at 197.5 K
├── terrain_erf.txt             terrain heights, 20 m grid
├── terrain_erf_blend600.txt    same, ramped flat over the outer 600 m
├── release_rate.txt            mass flow rate [kg/s] against time [s]
├── run_scenario.sh             runs one wind scenario
├── make_sounding.py            initial profile matching the inflow
├── make_zlevels.py             vertical grid levels
├── plume_movie.py              movie frames (section 4)
├── check_tracer_mass.py        mass check (section 4)
├── compare_release.py          compares two or more runs
├── obs/                        ASOS observations for the evening of the release
├── perlmutter/                 GPU build and batch script for NERSC Perlmutter
└── scenarios/
    └── U5_D270_heavygas/       one run: input_sounding, run.log, plt_*, chk*
```

### Run a scenario

The wind is a neutral log-law profile set by two numbers: the speed at 10 m above the local ground, and the direction it blows from in meteorological degrees (270 = from the west). All four sides of the domain are inflow/outflow boundaries, so any direction works without changing the decks.

```bash
cd Exec/HeavyGas/Satartia
INPUTS=inputs_satartia_heavygas TAG=heavygas ./run_scenario.sh 5 270
```

The arguments are `SPEED DIRECTION [NPROCS] [overrides...]`. NPROCS is the number of MPI ranks (default 4), and anything after it overrides a line in the deck. Three environment variables choose the rest:

| Variable | Default | What it sets |
| --- | --- | --- |
| `INPUTS` | `inputs_satartia` | the deck to run; use `inputs_satartia_heavygas` for CO2 |
| `TAG` | none | appended to the run directory name, e.g. `U5_D270_heavygas` |
| `EXE` | first `ERF3d*.ex` in the directory | another executable |

The script then:

1. makes `scenarios/U<speed>_D<direction>_<TAG>/` and runs there
2. links the terrain and release-rate files into it
3. writes `input_sounding`, the initial wind and temperature profile, so the initial state matches the inflow
4. runs `mpirun -np <NPROCS>` on the deck, with the wind speed and direction passed as overrides, and saves the output to `run.log`

### Useful overrides

| Override | Default in the deck | Use |
| --- | --- | --- |
| `max_step=20` | none | a quick test that everything works |
| `stop_time=300` | 1800 s | a shorter run; the release ends at 806 s |
| `erf.plot_per_1=10` | 60 s | plotfiles more often, for a smoother movie |
| `erf.plot_vars_1="heavy_gas_mass_fraction rhoadv_0 z_phys detJ"` | 15 fields | smaller plotfiles: only what the movie and mass check need |
| `erf.plot2d_int_1=-1` | every 10 steps | turns off the 2D `u_star` plotfiles |
| `erf.fixed_dt_cfl_limit=false` | false in `inputs_satartia_heavygas`, true in the others | keeps the time step you set; see below |

For example, a 5-minute run at 3 m/s from the south-east on 16 ranks, with smaller plotfiles every 10 s:

```bash
INPUTS=inputs_satartia_heavygas TAG=heavygas ./run_scenario.sh 3 135 16 \
    stop_time=300 erf.plot_per_1=10 \
    erf.plot_vars_1="heavy_gas_mass_fraction rhoadv_0 z_phys detJ"
```

### Cost and output size

The mesh has 9 million cells (400 x 400 x 56). `inputs_satartia_heavygas` fixes the time step at 0.1 s (`erf.fixed_dt`), with 10 acoustic substeps, so 1800 s takes 18,000 steps. It also sets `erf.fixed_dt_cfl_limit = false`; without it ERF would lower the step to about 0.06 s and the run would take about 30,000 steps. A plotfile with all 15 fields is about 1.3 GB; with the four fields above it is about 0.35 GB. Checkpoints (`chk*`) are written every 1,000 steps. One GPU node with 4 NVIDIA A100s is a comfortable size for this case.

**Check the time step.** ERF lowers a fixed time step that is above its CFL limit when the run starts. Look for this line near the top of `run.log`:

```bash
grep "exceeds the CFL limit" run.log
```

If it is there, the run uses a smaller step than `erf.fixed_dt` and will take more steps. `erf.fixed_dt_cfl_limit=false`, which the heavy-gas deck sets, keeps the step you set. That is safe if the limit is being set by sound waves, which the acoustic substeps already handle. If the limit comes from the flow itself, the larger step can make the run unstable.

## 4. Visualizing the results

`plume_movie.py` turns a run's plotfiles into movie frames and, optionally, an mp4. It needs only Python 3 with numpy and matplotlib, and reads the AMReX plotfiles directly.

### Make a movie

Run it in a scenario directory:

```bash
cd scenarios/U5_D270_heavygas
python3 ../../plume_movie.py --mp4 plume.mp4
```

It takes every `plt_*` plotfile in the directory and writes one PNG per plotfile to `frames/`, about a second each, rendering 8 frames in parallel. With `--mp4` it then joins them with ffmpeg. If ffmpeg is not installed, the frames are left in `frames/` to join elsewhere:

```bash
ffmpeg -framerate 6 -i frames/plume.%04d.png -pix_fmt yuv420p plume.mp4
```

Other options:

- `--dir 135` sets the wind direction for the section line. By default it is read from the directory name (`D270`), else 270.
- `--out`, `--fps` and `--np` set the frames directory, frame rate and number of parallel workers.
- Plotfiles can be listed explicitly instead: `python3 ../../plume_movie.py plt_01200 plt_02400`.

### What a frame shows

Each frame has two panels, both coloured by the CO2 mass fraction on a log scale from 0.001 to 1. Cells below 0.001 are not drawn. In this 300 s frame, the gas has spread well upwind and sideways from the release, then drained east into a valley about 1.2 km downwind, where it forms a layer about 50 m deep.

![A frame from plume_movie.py at t = 300 s for 5 m/s wind from the west: ground-level CO2 map above an along-wind section](plume_frame.png)

- **Top: map view.** The mass fraction in the lowest cell layer, about 0.75 m above the ground, over shaded terrain with 10 m elevation contours. The star marks the release point and the arrow shows the wind. The view zooms to the plume's extent in the last plotfile. The title gives the time and the CO2 mass in the domain.
- **Bottom: vertical section.** A slice through the release point along the wind (the dashed line on the map), drawn at true elevation with the terrain filled in.

The script reads four fields from each plotfile: `heavy_gas_mass_fraction`, `rhoadv_0`, `z_phys` (cell-centre heights) and `detJ` (cell volume factor). To change the colours, edit the `cmap` line in `frame()`; to change the range, edit `QMIN` and `QMAX` at the top.

### Check the mass

`check_tracer_mass.py` adds up the gas in a plotfile and compares it with the mass `release_rate.txt` says was released by that time:

```bash
python3 ../../check_tracer_mass.py plt_04941
# t = 300.000 s: tracer mass 3.841014e+06 kg, released 3.841013e+06 kg, ratio 1.000000
```

The ratio should be 1 until gas starts leaving the domain. The minimum of `rhoadv_0` shows the small negative undershoots from the advection scheme.

### Other tools

- **Compare runs:** `compare_release.py` compares two or more scenario directories at each shared time: gas in the domain, mean height, cloud depth, footprint and drift. It also writes a map per time.
- **ParaView or VisIt:** both read AMReX plotfiles. The plotfiles are on ERF's terrain-following computational grid, so to see true heights you have to use `z_phys`. With ParaView, set the colour range by hand: the automatic range includes round-off values near 1e-40, which hides the plume.
- **yt:** loads the plotfiles with `yt.load("plt_04941")`, again on the computational grid.
