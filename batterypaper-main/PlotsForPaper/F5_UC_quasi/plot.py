from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).parent
RESULTS = HERE.parent / "data/UC_nov10/sysDemand"
MAX_PERIOD = 384
BASE_BUSES = 100


def ucRun(csv):
    n = int(csv.parts[-4].removeprefix("scenario_"))
    d = pd.read_csv(csv)
    d = d[d["period"] <= MAX_PERIOD]
    return {
        "n_bus": n,
        "mean_period_cost_per_bus": d["disc_cost"].mean() / n,
    }


df = pd.DataFrame([ucRun(p) for p in RESULTS.glob("scenario_*/*/*/*.csv")])
df = df.sort_values("n_bus")
base = df.loc[df["n_bus"] == BASE_BUSES, "mean_period_cost_per_bus"].item()
n_bus = df["n_bus"].tolist()
frac = (df["mean_period_cost_per_bus"] / base).tolist()
x = range(len(frac))

fig, ax = plt.subplots(figsize=(4, 3.2), dpi=300)
ax.plot(x, frac, color="#46245e", lw=2, marker="o", ms=5, zorder=3)
for i, f in enumerate(frac):
    dip = (i == 0 or f < frac[i - 1]) and (i == len(frac) - 1 or f < frac[i + 1])
    ax.annotate(f"{f:.3f}", (i, f), textcoords="offset points", xytext=(0, -11 if dip else 6),
                ha="center", fontsize=7)
ax.axhline(1.0, color="0.4", ls="--", lw=1, zorder=1)

lo, hi = min(min(frac), 1.0), max(max(frac), 1.0)
pad = (hi - lo) * 0.2
ax.set_ylim(lo - pad, hi + pad)
ax.set_xticks(list(x), [f"{n:,}" for n in n_bus])
ax.set_xlim(-0.3, len(frac) - 0.7)
ax.set_title("UC Normalized Cost")
ax.set_xlabel("Bus Count")
ax.set_ylabel("Normalized Cost")
ax.grid(True, axis="y", zorder=0)
fig.tight_layout()
fig.savefig(HERE / "UC_quasi_cost.png", bbox_inches="tight")
