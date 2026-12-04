# Satartia, MS: a heavy-gas (CO2) release over real terrain

Flow over the real terrain around the site of the 22 February 2020 CO2 pipeline rupture near
Satartia, Mississippi, with the released CO2 carried as a heavy gas (`erf.heavy_gas`).
See `GUIDE.md` for a full walk-through: the heavy-gas equations, building, running and
making movies.

## Build and run

    make -j8                                    # CPU + MPI; USE_CUDA=TRUE for NVIDIA GPUs
    INPUTS=inputs_satartia_heavygas TAG=heavygas ./run_scenario.sh 5 270      # 5 m/s from the west
    ./run_scenario.sh <speed> <direction> [nprocs] [overrides...]

Each scenario runs in its own `scenarios/U<speed>_D<direction>[_<TAG>]/` directory.
`run_scenario.sh` writes the `input_sounding` that matches the inflow, links the terrain and
release-rate files into that directory and runs `mpirun -np <nprocs>` (default 4) there.
Extra arguments override the deck, e.g. `stop_time=300 erf.plot_per_1=10`.

To make a movie of a run, in its scenario directory:

    python3 ../../plume_movie.py --mp4 plume.mp4

To check the inputs before running:
`python3 ../../Tools/check_erf_inputs.py --ranks 4 inputs_satartia_heavygas`

## Files

| File | What it is |
| --- | --- |
| `inputs_satartia_heavygas` | the release as CO2 with `erf.heavy_gas` (the main deck) |
| `inputs_satartia` | the same release as air, a passive tracer |
| `inputs_satartia_dense197` | the older dense-gas proxy: air released at 197.5 K |
| `terrain_erf.txt` | terrain heights on a 20 m grid (401 x 401 points) |
| `terrain_erf_blend600.txt` | the same terrain ramped to flat over the outer 600 m |
| `release_rate.txt` | mass flow rate of the release [kg/s] against time [s] |
| `run_scenario.sh` | runs one wind scenario in its own directory |
| `make_sounding.py` | writes the `input_sounding` that matches the log-law inflow |
| `make_zlevels.py` | writes `erf.terrain_z_levels` |
| `plume_movie.py` | movie frames: ground-level CO2 map and an along-wind section |
| `check_tracer_mass.py` | gas mass in a plotfile against the mass released by then |
| `compare_release.py` | compares where the gas goes in two or more runs |
| `obs/` | ASOS surface observations for the evening of the release |
| `perlmutter/` | GPU build and batch script for NERSC Perlmutter |

## Domain and terrain

- 8 km x 8 km, `x, y` in [-4000, 4000] m. Local (0, 0) is the rupture point,
  lat 32.657874, lon -90.536598. x points east and y points north, on a tangent
  plane: `x = (lon - lon0) * 111320 * cos(lat0)`, `y = (lat - lat0) * 111320`.
- `terrain_erf.txt` holds SRTM 1-arcsec (~30 m) heights from tile `N32W091`, resampled to a
  20 m grid in ERF's `erf.terrain_file_name` format. Heights are above sea level and range
  from 25 m to 112 m. The rupture location was fixed by matching terrain features to Fig. 5
  of the CFD paper, not taken from a published coordinate.
- `terrain_erf_blend600.txt` was a workaround for a blow-up at the north face, where steep
  terrain cut an open boundary; set `erf.terrain_file_name = "terrain_erf_blend600.txt"` to use it.
- Mesh: 400 x 400 x 56 cells, dx = dy = 20 m. In z (`erf.terrain_z_levels`, from
  `make_zlevels.py`) the first cell is 1.5 m and each cell above is 1.1 times the one
  below up to 20 m, reached at about 200 m; the top is at 761 m.

## Physics

The setup started from `Exec/CanonicalTests/Real_Terrain/Askervein`:

- fully compressible (`erf.buoyancy_type = 1`), since the anelastic projection would
  remove the mass the source injects; fixed slow step `erf.fixed_dt = 0.1` (0.25 in the other two decks) with 10
  acoustic substeps. ERF lowers a fixed dt that is above its CFL limit;
  `inputs_satartia_heavygas` sets `erf.fixed_dt_cfl_limit = false` to keep it.
- Deardorff LES, `erf.mix_isotropic = false` (the cells are 13:1 at the ground)
- `Upwind_5th`/`Upwind_3rd` for the dynamics, WENO-Z (`WENOZ5`/`WENOZ3`) for theta and
  the gas: with the upwind schemes the tracer undershot to -0.065 kg/m^3 at the edge
  of the source; WENO-Z brings that to -3e-4
- MOST surface layer at the ground and a slip wall at the top
- Rayleigh damping of w in the top 250 m

**Wind scenarios.** There is no single historical wind: the point is to explore
how the CO2 would have moved under different conditions. The wind is a neutral log
law set by two numbers, the speed at 10 m above the local ground
(`inflow_log_law.speed`) and the direction it blows from (`inflow_log_law.direction`,
meteorological degrees). All four lateral faces are `inflow_outflow` with the
log-law profile, so any direction works without changing the boundary types. The
initial state (`input_sounding`) has to match the inflow; `run_scenario.sh` writes
both from the same numbers. Stability is neutral for now; stable night-time conditions
(the event was in the evening) would need a theta profile and surface cooling.

**The release.** `erf.mass_source.*` injects the gas at the rupture (local 0, 0) from
the cells within 50 m of it and less than 20 m above the ground, at the rate in
`release_rate.txt`: the mass flow rate digitised from Fig. 7 of the CFD paper, about
8200 to 14000 kg/s, 7.56e6 kg in all, ending at 806 s.

**The heavy gas.** In `inputs_satartia_heavygas` the first passive scalar `rhoadv_0` holds
rho_d q_g, the CO2 mass per unit volume, and enters the equation of state
(R_g = 188.9 J/kg/K), the buoyancy and the inertia; see the Heavy Gas section of
`Docs/sphinx_doc/Inputs.rst`. The gas enters at the temperature of the cells it goes into,
so it is heavier than air by its molar mass only. Plot `heavy_gas_mass_fraction` and
`total_density`. In `inputs_satartia` the release is air and `rhoadv_0` is a passive tracer;
`check_tracer_mass.py <plotfile>` compares its mass with the mass released by then.
