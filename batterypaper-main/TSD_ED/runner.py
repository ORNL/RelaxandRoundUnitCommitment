import os
import subprocess

import pandas as pd
import yaml


#########
# CONSTANTS
#########

TESTER_DIR = "TSD_ED"
RUNNER_YAML = f"{TESTER_DIR}/runner.yaml"
SOLVE_JULIA_FILE = f"{TESTER_DIR}/run_solve.jl"

BATT_TYPE = "ZonalLoadFollow"

TC = "timeCoupled"  # one solve over whole run
TSD = "TSD"          # one solve per period
FILE_PREFIX = {TC: "TC_ED", TSD: "TSD_ED"}
PRINT_LEVEL = {TC: "INFO", TSD: "WARN"}

MAX_ITER = 500
DEMAND_SIGMA = 0.05
DEMAND_MAX_LAG_MINS = 60  # 0 is no lag
LOOKAHEAD_PERIODS = 192


#########
# SOLVE
#########

def demandDir(demand_seed):
    if demand_seed is None:
        return "sysDemand"
    return f"zonalDemand/seed_{demand_seed}/lag_{DEMAND_MAX_LAG_MINS}"


def writeRunnerYaml(run_settings):
    with open(RUNNER_YAML) as f:
        config = yaml.safe_load(f)
    config.update(run_settings)
    with open(RUNNER_YAML, "w") as f:
        yaml.dump(config, f, sort_keys=False)


def runCase(model, *, experiment_dir, scenario, charge_case, num_periods, demand_seed=None, cuc_tol,
            max_wall_time, skip_existing=False):
    print(f"===== {model} scenario {scenario} {demandDir(demand_seed)} =====", flush=True)

    csv = (f"{experiment_dir}/{demandDir(demand_seed)}/scenario_{scenario}/{num_periods}/{charge_case}/"
           f"{FILE_PREFIX[model]}.csv")

    # skip finished runs
    complete = os.path.exists(csv) and len(pd.read_csv(csv, usecols=["period"])) == num_periods - 1
    if skip_existing and complete:
        print(f"  {csv} is complete; not solving it again", flush=True)
        return

    writeRunnerYaml({
        "model": model,
        "output-file": csv,
        "dir": f"test_cases/scenarios/{scenario}/",
        "batt-file": f"battCases/{BATT_TYPE}_{scenario}.csv",
        "num-periods": num_periods,
        "charge-case": charge_case,
        "zonal-demand": demand_seed is not None,
        "cuc-tol": cuc_tol,
        "max-wall-time": max_wall_time,
        "cuc-max-iter": MAX_ITER,
        "lookahead-periods": LOOKAHEAD_PERIODS,
        "print-level": PRINT_LEVEL[model],
        "seed": demand_seed,
        "sigma": DEMAND_SIGMA,
        "max-lag-mins": DEMAND_MAX_LAG_MINS,
    })

    subprocess.run(["julia", "--project=.", SOLVE_JULIA_FILE, "--yaml", RUNNER_YAML])


#########
# MAIN
#########

if __name__ == "__main__":

    TEST_NAME = "test_noStart"

    for seed in [42]:
        for scen in [100,200]:
            SETTINGS = {
                    "experiment_dir": f"{TESTER_DIR}/{TEST_NAME}",
                    "scenario": scen,
                    "charge_case": "C_EMPTY",
                    "num_periods": 384,
                    "demand_seed": seed,  # None for sysDemand
                    "cuc_tol": 0.001,
                    "max_wall_time": 36000,
                    "skip_existing": True,
            }

            runCase(TC, **SETTINGS)
            runCase(TSD, **SETTINGS)
