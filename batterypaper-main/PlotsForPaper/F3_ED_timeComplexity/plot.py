import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).parent
DATA = HERE.parent / "data/ED_nov9"
TSD_GLOB = "LoadFollow_small/zonalDemand/seed_*/lag_*/zonal/scenario_*/*/*/TSD/TSD_battCases_*.csv"
TC_CSV = "timeCoupled/zonalDemand/seed_{seed}/lag_{lag}/scenario_{n}/{periods}/{case}/timeCoupled_battCases_{batt}.csv"
SERIES = [
    # (label, column, main color, fit color, marker)
    ("TSD-ED (per period)", "model_runtime_per_period_s", "#2e1640", "#b44dff", "o"),
    ("IPS (per period)", "timeCoupled_runtime_per_period_s", "#a34400", "#ff9a1f", "s"),
    ("IPS (total)", "timeCoupled_runtime_total_s", "#0b5d4b", "#2bbf9a", "^"),
]


def compareToTC(vt_csv):
    seed, lag, n = (int(v) for v in re.search(r"seed_(\d+)/lag_(\d+)/zonal/scenario_(\d+)", str(vt_csv)).groups())
    periods, case = vt_csv.parts[-4], vt_csv.parts[-3]
    batt = vt_csv.stem.removeprefix("TSD_battCases_")
    tc_csv = DATA / TC_CSV.format(seed=seed, lag=lag, n=n, periods=periods, case=case, batt=batt)
    vt = pd.read_csv(vt_csv, index_col="period")
    tc = pd.read_csv(tc_csv, index_col="period")
    common = vt.index.intersection(tc.index)
    return {
        "n_bus": n,
        "complete": len(common) == len(tc),
        "model_runtime_per_period_s": vt["runtime"].mean(),
        "timeCoupled_runtime_per_period_s": tc["runtime"].mean(),  # one solve; its runtime is repeated per period
        "timeCoupled_runtime_total_s": tc["runtime"].sum(),  # the full TC solve time
    }


df = pd.DataFrame([compareToTC(p) for p in sorted(DATA.glob(TSD_GLOB))])
df = df[df["complete"]]
means = df.groupby("n_bus")[[col for _, col, *_ in SERIES]].mean().sort_index()
n = means.index.to_numpy()
n_fit = np.linspace(n.min(), n.max(), 200)

fig, ax = plt.subplots(figsize=(4, 3.2), dpi=300)
for label, col, color, fit_color, marker in SERIES:
    t = means[col].to_numpy()
    b, log_a = np.polyfit(np.log10(n), np.log10(t), 1)
    ax.plot(n, t, color=color, lw=2, marker=marker, ms=4, label=label)
    if "total" in label:
        continue  # no fit for IPS total: same exponent as IPS per period
    ax.plot(n_fit, 10**log_a * n_fit**b, color=fit_color, lw=2.5, ls=":", label=rf"O($n^{{{b:.2f}}}$) fit")

ax.set_title("ED Solve Time (s) vs Bus Count")
ax.set_xlabel("Bus count")
ax.set_ylabel("Solve time (s)")
ax.set_yscale("log")
ax.grid(True, which="major", lw=0.4)
ax.set_ylim(bottom=0.03)  # room for the legend under the TSD-ED line
h, l = ax.get_legend_handles_labels()  # [TSD-ED, its fit, IPS pp, its fit, IPS total]
ax.legend(h, l, loc="lower right", ncol=3, fontsize=5.5, handlelength=1.6, columnspacing=0.8)  # lines on top row, fits beneath
fig.tight_layout()
fig.savefig(HERE / "ED_time_scaling_wTotal.png", bbox_inches="tight")
