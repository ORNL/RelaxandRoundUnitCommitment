import subprocess
import yaml

PERIODS_PER_DAY = 24 * 4 # 15-minute periods
PATH_TO_HSL = "/Users/brody/HSL_jll.jl.v2025.7.21/HSL_jll.jl.v2025.7.21"
YAML_FILEPATH = "config.yaml"

SCENARIOS = (
    100, 200, 500, 1000, 2000, 5000, 10000, 20000
)
SCENARIOS = (
    100,
)

for s in SCENARIOS:
    with open(YAML_FILEPATH) as f:
        cfg = yaml.safe_load(f)

    cfg["dir"] = f"scalable_data/scenario_{s}/"
    cfg["output-file"] = f"results/results_{s}.csv"
    cfg["max-periods"] = PERIODS_PER_DAY * 7

    with open(YAML_FILEPATH, "w") as f:
        yaml.safe_dump(f_dict := cfg, f, sort_keys=False, default_flow_style=False)

    subprocess.run([
        "julia", "--project=.", "uc_transmission.jl"
    ])
