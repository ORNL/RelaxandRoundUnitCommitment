import re
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).parent
DATA = HERE.parent / "data/ED_nov9"
TSD_GLOB = "LoadFollow_small/zonalDemand/seed_*/lag_*/zonal/scenario_*/*/*/TSD/TSD_battCases_*.csv"
TC_CSV = "timeCoupled/zonalDemand/seed_{seed}/lag_{lag}/scenario_{n}/{periods}/{case}/timeCoupled_battCases_{batt}.csv"


def compareToTC(vt_csv):
    seed, lag, n = (int(v) for v in re.search(r"seed_(\d+)/lag_(\d+)/zonal/scenario_(\d+)", str(vt_csv)).groups())
    periods, case = vt_csv.parts[-4], vt_csv.parts[-3]
    batt = vt_csv.stem.removeprefix("TSD_battCases_")
    tc_csv = DATA / TC_CSV.format(seed=seed, lag=lag, n=n, periods=periods, case=case, batt=batt)
    vt = pd.read_csv(vt_csv, index_col="period")
    tc = pd.read_csv(tc_csv, index_col="period")
    common = vt.index.intersection(tc.index)
    vt_cost, tc_cost = vt.loc[common, "cost"].sum(), tc.loc[common, "cost"].sum()
    return {
        "n_bus": n,
        "complete": len(common) == len(tc),
        "pct_increase_TC_all": 100 * (vt_cost - tc_cost) / tc_cost,
    }


df = pd.DataFrame([compareToTC(p) for p in sorted(DATA.glob(TSD_GLOB))])
df = df[df["complete"]]

stats = (
    df.groupby("n_bus")["pct_increase_TC_all"]
    .agg(["mean", "min", "max"])
    .sort_index()
)
n_bus = stats.index.to_numpy()
x = range(len(n_bus))

fig, ax = plt.subplots(figsize=(4, 2.4), dpi=300)
ax.bar(x, stats["mean"], width=0.6, color="#46245e", alpha=0.85, zorder=2,
       yerr=[stats["mean"] - stats["min"], stats["max"] - stats["mean"]],
       capsize=3, error_kw=dict(elinewidth=1, ecolor="black", zorder=3))
for xi, m, mx in zip(x, stats["mean"], stats["max"]):
    ax.text(xi, mx + 0.003, f"{m:.3f}", ha="center", va="bottom", fontsize=7)
ax.set_xticks(x, [f"{n:,}" for n in n_bus])
ax.set_ylim(0, 0.14)
ax.set_yticks([0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.14])
ax.set_title("Relative Difference in Objective Function")
ax.set_xlabel("Bus count")
ax.set_ylabel("Cost Increase (%)")
ax.grid(True, axis="y", zorder=0)
ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig(HERE / "ED_accuracy_wBars.png", bbox_inches="tight")
