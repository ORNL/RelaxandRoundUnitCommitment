import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from brokenaxes import brokenaxes
from scipy.io import mmread

gen = pd.read_csv("scenario_100/gen.csv")
bus = pd.read_csv("scenario_100/bus.csv")
Smax = mmread("scenario_100/S_max.mtx")
Smax = Smax.tocsr()

# Suffix no_cost indicates that on/off costs were removed
res = pd.read_csv("results_100_no_cost.csv")
bus_res = pd.read_csv("bus_results_100_no_cost.csv")
line_res = pd.read_csv("line_results_100_no_cost.csv")

# 15-37, 19-34, 30-38, 23-24
# 65-68, 49-69, 47-69, 23-24

lines_of_interest = [(13, 33), (16, 30), (27, 34), (20, 21)]
loads_lists = [[], [], [], []]
names = ["15-37", "19-34", "30-38", "23-24"]

periods = np.array(range(1, len(res) + 1))

for period in periods:
    for i, (f, t) in enumerate(lines_of_interest):
        row_from_to = line_res.loc[(line_res.period == period) & (line_res["from"] == f) & (line_res["to"] == t)]
        row_to_from = line_res.loc[(line_res.period == period) & (line_res["from"] == t) & (line_res["to"] == f)]
        
        MVA_ft = np.sqrt(row_from_to["P"].item()**2 + row_from_to["Q"].item()**2)
        MVA_tf = np.sqrt(row_to_from["P"].item()**2 + row_to_from["Q"].item()**2)

        maxMVA = max(MVA_ft, MVA_tf)

        loads_lists[i].append(maxMVA)

loads_arrays = []
for l in loads_lists:
    loads_arrays.append(np.array(l))

fig = plt.figure(figsize=(12,4))
ax = brokenaxes(ylims=((0, 300), (1100, 1300)), hspace=0.1)

for i, la in enumerate(loads_arrays):
    ax.plot(periods, la, label=names[i])

for i, (f, t) in enumerate(lines_of_interest):
    ax.axhline(y=Smax[f-1,t-1], linestyle="--", label=f"{names[i]} limit", color=f"C{9-i}") # Python is 0-indexed

ax.set_xlabel("Period (15m)")
ax.set_ylabel("MVA")

ax.grid(True)

# LEGEND CONFIGURATION
handles, labels = [], []
for ax in fig.axes:
    for handle, label in zip(*ax.get_legend_handles_labels()):
        if label not in labels:
            handles.append(handle)
            labels.append(label)
fig.legend(handles, labels, loc='upper right', bbox_to_anchor=(0.9, 0.88))

plt.title("Line Loads vs. Limits")
plt.show()