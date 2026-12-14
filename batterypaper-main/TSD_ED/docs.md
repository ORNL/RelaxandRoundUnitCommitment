# TSD Economic Dispatch Solver

## Overview

In this folder we have the code for the economic dispatch version of TSD (TSD-ED). Provided is a `runner.py` file that orchestrates the solvers. Included is the TSD-ED solver and a TC solver used as accuracy benchmark. `runner.yaml` is the solver config. Fixed settings (input files, tolerances, linear solver, etc.) are edited by hand, and the per-run settings at the bottom are overwritten by `runner.py`.

## Initialization
Initialization is solved using the same relaxed unit commitment code from Topological RRUC. However in this model, we set the contingencies as the maximum and minimum demand levels in the forecast. This is done so that the economic dispatch solve is feasible.

Another difference in how initialization is done here is in the storage of the initialization case.
* First, when initialized instances are saved and later loaded into the solver, they are stripped of off generators. That is why instances in economic dispatch solver do not have commitment states.
* Second, upon running a TSD or TC solve, the runner checks if an initialization already exists. If it does it uses it, otherwise a new one is created. This way TSD and TC solves start from the same initialization.

## Runner

### Usage

`runner.py` orchestrates solver runs. It has two places in it where solve parameters can be adjusted. In the header area of the file, there are a number of constants that handle input/output paths along with zonal demand scaling.

Then the main section of the script, located at the bottom, handles parameters more frequently tuned. Parameters are tuned in the `SETTINGS` struct. They are as follows

| Parameter | Example | Description |
|---|---|---|
| `experiment_dir` | `f"{TESTER_DIR}/{TEST_NAME}"` | Experiment folder. Results go to `{experiment_dir}/{demand dir}/scenario_{scenario}/{num_periods}/{charge_case}/{TC_ED or TSD_ED}.csv` |
| `scenario` | `100` | Scenario number, picks the case in `test_cases/scenarios/{scenario}/` |
| `charge_case` | `"C_EMPTY"` | Starting battery charge, `C_EMPTY`, `C_HALF` or `C_FULL` |
| `num_periods` | `384` | Number of periods |
| `demand_seed` | `42` | `None` for system demand, an integer for zonal demand with that seed |
| `cuc_tol` | `0.001` | MadNLP tolerance |
| `max_wall_time` | `36000` | Wall time limit per solve, in seconds |
| `skip_existing` | `True` | Skip solves that already have a complete output csv |

Then the solvers are run as follows
```
runCase(TC, **SETTINGS) #runs TC solve
runCase(TSD, **SETTINGS) #runs TSD solve
```

### Structure

`runner.py` updates the per-run keys in `runner.yaml` and calls `run_solve.jl` with it, so `runner.yaml` always has the settings of the last solve. `run_solve.jl` loads or creates the initialization, then runs `solve_TC.jl` or `solve_TSD.jl` depending on the model in the yaml, and writes the results to `{solver}.csv`.
