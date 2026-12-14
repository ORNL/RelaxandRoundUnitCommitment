from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).parent
RESULTS = HERE.parent / "data/UC_nov10/sysDemand"
MAX_PERIOD = 384


def ucRun(csv):
    n = int(csv.parts[-4].removeprefix("scenario_"))
    d = pd.read_csv(csv)
    d = d[d["period"] <= MAX_PERIOD]
    return {
        "n_bus": n,
        "complete": d["period"].max() == MAX_PERIOD,
        "mean_total_time_s": d["total_time_s"].mean(),
    }


df = pd.DataFrame([ucRun(p) for p in RESULTS.glob("scenario_*/*/*/*.csv")])
df = df[df["complete"]].sort_values("n_bus")
n = df["n_bus"].to_numpy()
t = df["mean_total_time_s"].to_numpy()
b, log_a = np.polyfit(np.log10(n), np.log10(t), 1)

fig, ax = plt.subplots(figsize=(4, 3.2), dpi=300)
ax.plot(n, t, color="#46245e", lw=2, marker="o", ms=4, label="Solve Time (s)")
ax.plot(n, 10**log_a * n**b, color="#66cc33", lw=2, ls=":", label=rf"O($n^{{{b:.2f}}}$) fit")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_title("UC Solve Time (s) vs Bus Count")
ax.set_xlabel("Bus count")
ax.set_ylabel("Per-period solve time (s)")
ax.grid(True)
ax.legend(loc="lower right")
fig.tight_layout()
fig.savefig(HERE / "UC_time_scaling.png", bbox_inches="tight")
