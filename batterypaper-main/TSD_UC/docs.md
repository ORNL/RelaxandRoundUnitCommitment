# TSD Unit Commitment Solver

## Overview

In this folder we have the code for the unit commitment version of TSD (TSD-RRUC). Provided is a `runner.py` file that orchestrates the solver, and `uc_trans_TSD.jl`, which contains the full solver. `runner.yaml` is the solver config. Fixed settings (input files, tolerances, linear solver, etc.) are edited by hand, and the per-run settings at the bottom are overwritten by `runner.py`.

## Initialization
Unlike TSD-ED, initialization is not saved or reloaded. Each run initializes a fresh instance inside `uc_trans_TSD.jl` before solving period 2 onward. Code is same as in topological RRUC. Batteries are handled without marginal cost and are forced to approximately equal to target.

## Runner

### Usage

`runner.py` orchestrates solver runs. It has two places in it where solve parameters can be adjusted. In the header area of the file, there are a number of constants that handle input/output paths, zonal demand scaling and the lookahead length.

The lookahead length is the number of periods ahead the contingencies and battery target solver see. It slides along with each period so lookahead length is constant throughout solve.

Then the main section of the script, located at the bottom, handles parameters more frequently tuned. Parameters are tuned in the `SETTINGS` struct. They are as follows

| Parameter | Example | Description |
|---|---|---|
| `test_name` | `TEST_NAME` | Experiment folder. Results go to `TSD_UC/{test_name}/{demand dir}/scenario_{scenario}/{num_periods}/{charge_case}/TSD_UC.csv` |
| `scenario` | `100` | Scenario number, picks the case in `test_cases/scenarios/{scenario}/` |
| `charge_case` | `"C_FULL"` | Starting battery charge, `C_EMPTY`, `C_HALF` or `C_FULL` |
| `num_periods` | `384` | Number of periods |
| `demand_seed` | `None` | `None` for system demand, an integer for zonal demand with that seed |
| `max_wall_time` | `3000` | Wall time limit per period solve, in seconds |
| `skip_existing` | `True` | Skip runs that already have a complete output csv |

Then the solver is run as follows
```
runCase(**SETTINGS)
```

### Structure

`runner.py` updates the per-run keys in `runner.yaml` and calls `uc_trans_TSD.jl` with it, so `runner.yaml` always has the settings of the last solve. `uc_trans_TSD.jl` initializes the instance and then, for each period, solves the commitment problem with TSD-RRUC and updates generator and battery states before moving to the next period. Results are written to `TSD_UC.csv`.
