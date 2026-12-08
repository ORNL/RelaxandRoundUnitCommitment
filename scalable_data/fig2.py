import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

df = pd.read_csv("scenario/gen.csv")

# Remove hydro generators (case-insensitive)
df = df[
    ~df["Fuel"].astype(str).str.strip().str.lower().eq("hydro")
].copy()

# Sort by Pmax for a cleaner graph
df = df.sort_values("Pmax")
print(len(df))

pmax = df["Pmax"]

pmax_cost = (
    df["coef_a"] * df["Pmax"] ** 2
    + df["coef_b"] * df["Pmax"]
    + df["coef_c"]
)

pmin_cost = (
    df["coef_a"] * df["Pmin"] ** 2
    + df["coef_b"] * df["Pmin"]
    + df["coef_c"]
)

# Upper section represents the added cost from Pmin to Pmax
additional_cost = pmax_cost - pmin_cost

fig, ax = plt.subplots(figsize=(8, 6))

# ===================== ADJUST BAR WIDTH HERE =====================
BAR_WIDTH = 14
# Increase this value for thicker bars.
# Decrease this value for thinner bars.
# The width uses the same units as Pmax, which is MW.
# ================================================================

ax.bar(
    pmax,
    pmin_cost,
    width=BAR_WIDTH,
    color="#2463A9",
    edgecolor="#0F172A",
    linewidth=0.9,
    label="Cost at Pmin",
    zorder=3
)

ax.bar(
    pmax,
    additional_cost,
    width=BAR_WIDTH,
    bottom=pmin_cost,
    color="#F59E0B",
    edgecolor="#0F172A",
    linewidth=0.9,
    hatch="xx",
    label="Additional Cost to Pmax",
    zorder=3
)

ax.set_xlabel("Maximum Generation Capacity, Pmax (MW)", fontsize=11)
ax.set_ylabel("Generation Cost (USD)", fontsize=11)
ax.set_title(
    "Generator Operating Cost at Minimum and Maximum Output",
    fontsize=13,
    fontweight="bold",
    pad=12
)

ax.grid(
    True,
    which="major",
    axis="both",
    linestyle="--",
    linewidth=0.6,
    alpha=0.35,
    zorder=0
)

ax.yaxis.set_major_formatter(
    FuncFormatter(lambda value, _: f"${value:,.0f}")
)

ax.legend(
    frameon=True,
    edgecolor="0.75",
    fontsize=9,
    loc="best"
)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

plt.tight_layout()
plt.show()