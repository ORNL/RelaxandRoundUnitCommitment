import os
import subprocess

import pandas as pd
import yaml


#########
# CONSTANTS
#########

TSD_DIR = "TSD_UC"
SOLVE_JULIA_FILE = f"{TSD_DIR}/uc_trans_TSD.jl"
RUNNER_YAML = f"{TSD_DIR}/runner.yaml"

BATT_TYPE = "ZonalLoadFollow"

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


def runCase(*, test_name, scenario, charge_case, num_periods, demand_seed, max_wall_time, skip_existing=False):
    print(f"===== scenario {scenario} {demandDir(demand_seed)} =====", flush=True)
    csv = (f"{TSD_DIR}/{test_name}/{demandDir(demand_seed)}/scenario_{scenario}/{num_periods}/{charge_case}/"
           "TSD_UC.csv")

    # skip finished runs
    complete = os.path.exists(csv) and len(pd.read_csv(csv, usecols=["period"])) == num_periods - 1
    if skip_existing and complete:
        print(f"  {csv} is complete; not solving it again", flush=True)
    else:
        writeRunnerYaml({
            "dir": f"test_cases/scenarios/{scenario}/",
            "batt-file": f"battCases/{BATT_TYPE}_{scenario}.csv",
            "charge-case": charge_case,
            "num-periods": num_periods,
            "lookahead-periods": LOOKAHEAD_PERIODS,
            "max-wall-time": max_wall_time,  # seconds
            "output-file": csv,
            "seed": demand_seed,
            "sigma": DEMAND_SIGMA,
            "max-lag-mins": DEMAND_MAX_LAG_MINS,
        })

        subprocess.run(["julia", "--project=.", SOLVE_JULIA_FILE, "--yaml", RUNNER_YAML])


#########
# MAIN
#########

if __name__ == "__main__":

    TEST_NAME = "testRun"

    for seed in [None]:
        for scen in [100]:
            SETTINGS = {
                "test_name": TEST_NAME,
                "scenario": scen,
                "charge_case": "C_FULL",
                "num_periods": 384,
                "demand_seed": seed,  # None for sysDemand
                "max_wall_time": 3000,
                "skip_existing": True,
            }

            runCase(**SETTINGS)
