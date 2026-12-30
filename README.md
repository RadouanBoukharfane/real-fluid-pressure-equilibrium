# Incompatibility and Optimal Error Bounds for Pressure Equilibrium in Conservative Real-Fluid Schemes

Programs and data that reproduce the numerical results, tables and figures of the paper.

## Quick start

Requirements: a C compiler with OpenMP, Python 3 with NumPy, SciPy and Matplotlib. `sympy` and `CoolProp` are only needed for three tasks, which are skipped without them.

```bash
pip install -r requirements.txt

# without any run: redraw the figures and compare the stored results with the paper
RESULTS=reference python3 check.py
RESULTS=reference python3 figures.py

# with the runs
python3 reproduce.py build                 # compiles src/ into bin/
python3 reproduce.py run                   # quick tier, results in results/
python3 check.py                           # compares results/ with the numbers printed in the paper (-v: all values)
python3 figures.py                         # figures/fig_*.pdf
```

`check.py` and `figures.py` report the items whose runs are missing, so they can be used at any stage.

## Tiers and cost

| Tier | Content | Cost on one node with 56 cores |
|---|---|---|
| `quick` (default) | theory, one-dimensional contacts and shocks, coarse two-dimensional grids | about 3 min |
| `standard` | adds the grids up to 512² and the jet with 10 and 20 cells per diameter | about 65 min |
| `heavy` | adds the shear layer on 1024², the shock-drop case on 1024² and 2048², the jet with 40 cells | about 11 h more (estimated from the original runs) |

```bash
python3 reproduce.py list --tier heavy                         # all tasks, with their commands
python3 reproduce.py run --tier standard --group shock_drop    # one group
python3 reproduce.py run --task 'jet/40_*' -j 32               # by name, on 32 cores
sbatch [-p PARTITION -A ACCOUNT] slurm/job.slurm --tier heavy  # on a cluster; see slurm/env.sh.example
```

Finished tasks are skipped, so an interrupted run can be resumed. The output of a task is `results/<group>/<name>.txt`; it exists only if the task succeeded. The error messages of a failed task are in `<name>.txt.err`.

The flags are `-O3 -march=native -fno-math-errno -fno-trapping-math -fopenmp` (variables `CC` and `CFLAGS`). `-ffast-math` and `-Ofast` must not be used, because they remove the tests that detect a divergence. If the solvers are compiled on a login node whose processor differs from that of the compute nodes, set `-march` accordingly.

## From the paper to the programs

| Paper | Tasks | Programs |
|---|---|---|
| Table 1, mixing models | `theory/mixing_*` | `mixing_models.py` |
| Section 2, thermally perfect gas | `theory/thermally_perfect_gas` | `thermally_perfect_gas.py` |
| Sections 3 and 4, numerical checks of the statements | `theory/hypotheses`, `theory/proof_checks` | `hypotheses.py`, `proof_checks.py` |
| Section 5.1, isobars and reference equations of state | `theory/isobars_*`, `theory/eos_comparison` | `pep_fronts.py`, `eos_comparison.py` |
| Section 5.2, density bounds, minimal error, entropy, mixtures | `theory/*` | `density_bounds*.py`, `minimal_error*.py`, `entropy_identity.py`, `mixtures_*.py` |
| Section 5.3, Figure 1, Table 2 | `contacts/contact1d_*`, `contacts/apec_hllc_*` | `contact1d.py`, `contact1d_apec_hllc.py` |
| Section 5.4, Table 3 | `contacts/active_flux*` | `active_flux.py`, `active_flux_table.py` |
| Sections 5.5 and 5.6, Figure 2 | `flow2d/*` | `flow2d.py` |
| Section 5.7, Figure 3, Table 4 | `shear_layer/*` | `shear_layer.c`, `shear_layer_distances.py` |
| Section 5.8, Figure 4, Table 5 | `jet/*` | `jet.c`, `jet_balance.py`, `jet_boundary.py` |
| Section 5.9, Figure 5 | `shock_drop/*` | `shock_drop.c`, `shock_drop_fields.py` |
| Section 5.10, Figure 6, Table 6 | `shock_contact/*` | `shock_contact.py` |
| Section 5.11, Figures 7 and 8, Table 7; Appendix C | `isolated_shocks/*`, `maps/*`, `shock_drop/mask_*`, `shock_drop/corrected*` | `shock_defect.c`, `shock_tube_ma.c`, `shock_model.py`, `isolated_shocks.py`, `heating_ratio_map.py`, `defect_map.py` |
| Section 5.12, Table 8 | `published/*` | `published_*.py` |
| Section 6, direction of a single contact | `contacts/single_*` | `single_contact.py`, `single_contact_stats.py` |
| Appendix D, verification of the solver | `shear_layer/thermal_*`, `shear_*`, `inviscid_64_*`, `molecular_terms` | `shear_layer.c`, `thermal_wave.py` |

Section 5.12 uses the public code of that study. The six tasks are skipped unless `PUBLISHED_CODE` gives its location:

```bash
git clone https://github.com/RadouanBoukharfane/df-thinc-mood-transcritical.git ../published
git -C ../published checkout d012cae
PUBLISHED_CODE=../published python3 reproduce.py run --group published
```

The fields computed with that code are stored in `data/published/`, with their configuration in the `.json` files.

## Files

- `reproduce.py`: list of the calculations and their execution. `check.py`: comparison with the paper. `figures.py`: figures.
- `src/`: C solvers with OpenMP (one node, no MPI). `scripts/`: Python schemes and analysis. The equation of state is in `scripts/eos.py`.
- `reference/`: stored results, with the same layout as `results/`. See below.
- `data/published/`: fields of the published study of Section 5.12.

Names used in the files: `DF` double flux, `APEC-HLLC` or `APECH` the APEC flux with the HLLC dissipation, `PAMPA` the active-flux type scheme (`B`, bounded), `ME` minimal-error variant, `SG` or `corrected` the corrected double flux of Section 5.11; cases `gas` and `dense` are nitrogen at 230 K and 120 K, `planar` is a shock crossing a planar contact, `control` is the shock-drop case without the drop.

## What is in `reference/`

All 516 values tested by `check.py` agree with the paper for this folder. Its content has two origins:

- The `quick` and `standard` results were computed with the programs of this repository.
- The `heavy` results (`jet/40_*`, `shear_layer/1024_*`, `shock_drop/*1024*`, `shock_drop/*2048*`) are the outputs of the original runs made for the paper; they were not run again. The files that combine them with coarser grids (`balance`, `boundary`, `distances`, `fields`, `L1`, `corrected`) were computed by the scripts of this repository from the original outputs. The C solvers were only renamed and their comments translated: they compile to the same machine code as the original programs.

To limit the size, the full two-dimensional fields are not stored. Only the density needed by the figures is kept, in single precision. The post-processing tasks of the two-dimensional cases therefore need the runs.

The sums over the domain depend on the number of threads through round-off. This only shows in the conservation errors, which are of order 1e-14. Two runs should be compared with `check.py`, not byte by byte.
