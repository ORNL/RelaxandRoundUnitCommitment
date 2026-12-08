import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

gen = pd.read_csv("scenario_100/gen.csv")
bus = pd.read_csv("scenario_100/bus.csv")

# Suffix no_cost indicates that on/off costs were removed
res = pd.read_csv("results_100.csv")
bus_res = pd.read_csv("bus_results_100.csv")

total_Pg_list = []
total_Pmin_list = []
total_Pmax_list = []

total_Pd_list = []
upper_Pd_list = []
lower_Pd_list = []

periods = np.array(range(1, len(res) + 1))
base_total_Pd = bus["Pd"].sum()

max_gen_fraction = {1:None, 2:None, 3:None}
max_load_fraction = {1:None, 2:None, 3:None}

zone_names = {
    1 : "West",
    2 : "North",
    3 : "South"
}

for zone in (1, 2, 3):
    base_zone_Pd = bus.loc[bus.zone == zone, "Pd"].sum()
    zone_buses = set(bus.loc[bus.zone == zone, "bus"])

    zone_capacity = gen.loc[gen.bus.isin(zone_buses), "Pmax"].sum()
    max_gen_capacity = gen.loc[gen.bus.isin(zone_buses), "Pmax"].max()
    max_gen_fraction[zone] = max_gen_capacity / zone_capacity
    base_max_load = bus.loc[bus.bus.isin(zone_buses), "Pd"].max()
    max_load_fraction[zone] = base_max_load / base_zone_Pd


for period in periods:
    committed = set(bus_res.loc[(bus_res.period == period) & (bus_res.committed == True), "bus"])

    # Generation / capacity
    total_Pg = bus_res.loc[bus_res.period == period, "Pg"].sum()
    total_Pmin = gen.loc[gen.bus.isin(committed), "Pmin"].sum()
    total_Pmax = gen.loc[gen.bus.isin(committed), "Pmax"].sum()

    total_Pg_list.append(total_Pg)
    total_Pmin_list.append(total_Pmin)
    total_Pmax_list.append(total_Pmax)

    # Demand
    ratio = res.loc[res.period == period, "ratio"].item()
    max_ratio = res.loc[res.period == period, "max_ratio"].item()
    min_ratio = res.loc[res.period == period, "min_ratio"].item()
    total_Pd = base_total_Pd * ratio
    upper_Pd = 0.0
    lower_Pd = 0.0
    for index, row in bus.iterrows():
        upper_Pd += row.Pd * max_ratio * (1.0 + 0.05 + max_gen_fraction[row.zone])
        lower_Pd += row.Pd * min_ratio * (1.0 - 0.02 - max_load_fraction[row.zone])

    total_Pd_list.append(total_Pd)
    upper_Pd_list.append(upper_Pd)
    lower_Pd_list.append(lower_Pd)

total_Pg_array = np.array(total_Pg_list)
total_Pmin_array = np.array(total_Pmin_list)
total_Pmax_array = np.array(total_Pmax_list)

total_Pd_array = np.array(total_Pd_list)
upper_Pd_array = np.array(upper_Pd_list)
lower_Pd_array = np.array(lower_Pd_list)

fig, ax = plt.subplots(figsize=(12,4))

ax.set_ylabel("MW")
ax.plot(periods, total_Pmin_array, color="blue", label=r"$\sum_iP_{\min,i}u_i$")
ax.plot(periods, total_Pmax_array, color="green", label=r"$\sum_iP_{\max,i}u_i$")
ax.plot(periods, total_Pg_array, color="yellow", label=r"$\sum_iP_iu_i$")

ax.set_xlabel("Period (15m)")
ax.plot(periods, total_Pd_array, color="red", label=r"$\sum_iP_{Di}$")
ax.fill_between(periods, lower_Pd_array, upper_Pd_array, color="red", alpha=0.3, label="Contingency demand")

ax.set_title("All Zones")
ax.set_aspect("auto")


ax.grid(True)
plt.legend()
plt.show()

# PER ZONE
for zone in (1, 2, 3):
    base_zone_Pd = bus.loc[bus.zone == zone, "Pd"].sum()
    zone_buses = set(bus.loc[bus.zone == zone, "bus"])

    total_Pg_list = []
    total_Pmin_list = []
    total_Pmax_list = []

    total_Pd_list = []
    upper_Pd_list = []
    lower_Pd_list = []

    for period in periods:
        committed = set(bus_res.loc[(bus_res.period == period) & (bus_res.committed == True), "bus"])

        # Generation / capacity
        total_Pg = bus_res.loc[(bus_res.period == period) & (bus_res.bus.isin(zone_buses)), "Pg"].sum()
        total_Pmin = gen.loc[gen.bus.isin(committed) & gen.bus.isin(zone_buses), "Pmin"].sum()
        total_Pmax = gen.loc[gen.bus.isin(committed) & gen.bus.isin(zone_buses), "Pmax"].sum()

        total_Pg_list.append(total_Pg)
        total_Pmin_list.append(total_Pmin)
        total_Pmax_list.append(total_Pmax)

        # Demand
        ratio = res.loc[res.period == period, "ratio"].item()
        total_Pd = base_zone_Pd * ratio
        max_ratio = res.loc[res.period == period, "max_ratio"].item()
        min_ratio = res.loc[res.period == period, "min_ratio"].item()

        upper_Pd = total_Pd * (max_ratio/ratio) * (1.0 + 0.05 + max_gen_fraction[zone])
        lower_Pd = total_Pd * (min_ratio/ratio) * (1.0 - 0.02 - max_load_fraction[zone])

        total_Pd_list.append(total_Pd)
        upper_Pd_list.append(upper_Pd)
        lower_Pd_list.append(lower_Pd)

    total_Pg_array = np.array(total_Pg_list)
    total_Pmin_array = np.array(total_Pmin_list)
    total_Pmax_array = np.array(total_Pmax_list)

    total_Pd_array = np.array(total_Pd_list)
    upper_Pd_array = np.array(upper_Pd_list)
    lower_Pd_array = np.array(lower_Pd_list)

    fig, ax = plt.subplots(figsize=(12,4))

    ax.set_ylabel("MW")
    ax.plot(periods, total_Pg_array, color="yellow", label=r"$\sum_iP_iu_i$")
    ax.plot(periods, total_Pmin_array, color="blue", label=r"$\sum_iP_{\min,i}u_i$")
    ax.plot(periods, total_Pmax_array, color="green", label=r"$\sum_iP_{\max,i}u_i$")

    ax.set_xlabel("Period (15m)")
    ax.plot(periods, total_Pd_array, color="red", label=r"$\sum_iP_{Di}$")
    ax.fill_between(periods, lower_Pd_array, upper_Pd_array, color="red", alpha=0.3, label="Contingency demand")

    ax.set_title(f"{zone_names[zone]} Zone")

    ax.grid(True)
    plt.legend()
    plt.show()


