import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

gen = pd.read_csv("scenario_100/gen.csv")
bus = pd.read_csv("scenario_100/bus.csv")

# Suffix no_cost indicates that on/off costs were removed
res = pd.read_csv("results_100.csv")
bus_res = pd.read_csv("bus_results_100.csv")
line_res = pd.read_csv("line_results_100.csv")

periods = np.array(range(1, len(res) + 1))

for period in periods:
    hydro_pct = 0.0
    ng_pct = 0.0
    coal_pct = 0.0