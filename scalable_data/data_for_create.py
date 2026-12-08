import pandas as pd
import numpy as np
import random
import argparse
from scipy.interpolate import griddata


# CONSTANTS
min_hydro_coeff = 10e-8
max_hydro_coeff = 10e-7
k = 1

ibr = {"solar", "wind"}

p_min_low_percent = 0.2
p_min_high_percent = 0.5
ramp_percent_incr_per_min_low = 1
ramp_percent_incr_per_min_high = 2.5


averaged_coeffs_csv = "input_data/coefficients_and_ramping.csv"
gas_csv = "input_data/gas_ramping_info.csv"

coeff_df = pd.read_csv(averaged_coeffs_csv)
gas_df = pd.read_csv(gas_csv)




def get_power_coefficients(p_min, p_max, type_gen):
    type_gen = str(type_gen).lower().strip()

    if type_gen in ibr:
        return -1, -1, -1

    if type_gen in {"ng", "dfo"}:
        type_gen = "gas"

    if type_gen == "hydro":
        a = random.uniform(min_hydro_coeff, max_hydro_coeff)
        b = random.uniform(min_hydro_coeff, max_hydro_coeff)
        c = 0.0
        return a, b, c

    elif type_gen == "nuclear":
        return 0.0, 0.0, 0.0

    sub = coeff_df[coeff_df["fuel"] == type_gen].copy()
    sub = sub.dropna(subset=["Pmin", "Pmax", "a", "b", "c"])

    points = sub[["Pmin", "Pmax"]].to_numpy(dtype=float)
    query = np.array([[float(p_min)*k, float(p_max)*k]], dtype=float)

    out = []
    for coef in ["a", "b", "c"]:
        values = sub[coef].to_numpy(dtype=float)

        linear_val = griddata(points, values, query, method="linear")
        nearest_val = griddata(points, values, query, method="nearest")

        if np.isnan(linear_val[0]):
            out.append(float(nearest_val[0]))
        else:
            out.append(float(linear_val[0]))

    return tuple(out)


def get_daily_starts(p_min, p_max, type_gen):
    type_gen = str(type_gen).lower().strip()

    if type_gen in ibr:
        return -1

    if type_gen in {"ng", "dfo"}:
        type_gen = "gas"

    if type_gen == "nuclear":
        return 0
    elif type_gen == "hydro":
        return 24

    sub = coeff_df[coeff_df["fuel"] == type_gen].copy()
    sub = sub.dropna(subset=["Pmin", "Pmax", "max_daily_starts"])

    points = sub[["Pmin", "Pmax"]].to_numpy(dtype=float)
    query = np.array([[float(p_min) * k, float(p_max) * k]], dtype=float)

    values = sub["max_daily_starts"].to_numpy(dtype=float)

    linear_val = griddata(points, values, query, method="linear")
    nearest_val = griddata(points, values, query, method="nearest")

    if np.isnan(linear_val[0]):
        return int(round(float(nearest_val[0])))
    else:
        return int(round(float(linear_val[0])))


def get_min_runtime(p_min, p_max, type_gen):
    type_gen = str(type_gen).lower().strip()

    if type_gen in ibr:
        return -1

    if type_gen in {"ng", "dfo"}:
        type_gen = "gas"

    if type_gen == "nuclear":
        return 0
    elif type_gen == "hydro":
        return 1

    sub = coeff_df[coeff_df["fuel"] == type_gen].copy()
    sub = sub.dropna(subset=["Pmin", "Pmax", "min_runtime"])

    points = sub[["Pmin", "Pmax"]].to_numpy(dtype=float)
    query = np.array([[float(p_min) * k, float(p_max) * k]], dtype=float)

    values = sub["min_runtime"].to_numpy(dtype=float)

    linear_val = griddata(points, values, query, method="linear")
    nearest_val = griddata(points, values, query, method="nearest")

    if np.isnan(linear_val[0]):
        return int(round(float(nearest_val[0])))
    else:
        return int(round(float(linear_val[0])))


def get_inter_start_cost(p_min, p_max, type_gen):
    type_gen = str(type_gen).lower().strip()

    if type_gen in ibr:
        return -1

    if type_gen in {"ng", "dfo"}:
        type_gen = "gas"

    if type_gen == "nuclear":
        return 0
    elif type_gen == "hydro":
        return 0

    sub = coeff_df[coeff_df["fuel"] == type_gen].copy()
    sub = sub.dropna(subset=["Pmin", "Pmax", "inter_start_cost"])

    points = sub[["Pmin", "Pmax"]].to_numpy(dtype=float)
    query = np.array([[float(p_min) * k, float(p_max) * k]], dtype=float)

    values = sub["inter_start_cost"].to_numpy(dtype=float)

    linear_val = griddata(points, values, query, method="linear")
    nearest_val = griddata(points, values, query, method="nearest")

    if np.isnan(linear_val[0]):
        return float(nearest_val[0])
    else:
        return float(linear_val[0])


def get_warm_start_min(p_min, p_max, type_gen):
    type_gen = str(type_gen).lower().strip()

    if type_gen in ibr:
        return -1

    if type_gen in {"ng", "dfo"}:
        type_gen = "gas"

    if type_gen == "nuclear":
        return 0
    elif type_gen == "hydro":
        return random.randint(5, 8)

    sub = coeff_df[coeff_df["fuel"] == type_gen].copy()
    sub = sub.dropna(subset=["Pmin", "Pmax", "warm_start_min"])

    points = sub[["Pmin", "Pmax"]].to_numpy(dtype=float)
    query = np.array([[float(p_min) * k, float(p_max) * k]], dtype=float)

    values = sub["warm_start_min"].to_numpy(dtype=float)

    linear_val = griddata(points, values, query, method="linear")
    nearest_val = griddata(points, values, query, method="nearest")

    if np.isnan(linear_val[0]):
        return int(round(float(nearest_val[0])))
    else:
        return int(round(float(linear_val[0])))


def get_ramp_up_const(p_min, p_max, type_gen):
    if type_gen in {"ng", "dfo"}:
        type_gen = "gas"

    if type_gen in ibr:
        return -1

    if type_gen == "nuclear":
        return 0
    elif type_gen == "hydro":
        return random.uniform(45, 55)

    elif type_gen == "coal":
        p_percent = p_min / p_max

        if p_percent < p_min_low_percent:
            expected = ramp_percent_incr_per_min_high
        elif p_percent <= p_min_high_percent:
            slope = (ramp_percent_incr_per_min_high - ramp_percent_incr_per_min_low) / (
                p_min_low_percent - p_min_high_percent
            )
            b = ramp_percent_incr_per_min_high - slope * p_min_low_percent
            expected = slope * p_percent + b
        else:
            expected = ramp_percent_incr_per_min_low

        return p_min * (expected / 100)

    else:
        gas_df["Pmin_frac"] = (
            gas_df["Pmin %"].str.replace("%", "", regex=False).astype(float) / 100.0
        )

        pmin_frac = p_min / p_max

        points = gas_df[["Pmax MW", "Pmin_frac"]].to_numpy(dtype=float)
        query = np.array([[float(p_max), float(pmin_frac)]], dtype=float)

        values = gas_df["Ramp MW/min"].to_numpy(dtype=float)

        linear_val = griddata(points, values, query, method="linear")
        nearest_val = griddata(points, values, query, method="nearest")

        if np.isnan(linear_val[0]):
            return float(nearest_val[0])
        else:
            return float(linear_val[0])

    


def get_ramp_down_const(ramp_up, type_gen):
    type_gen = str(type_gen).lower().strip()

    if type_gen in ibr:
        return -1

    if type_gen in {"ng", "dfo"}:
        type_gen = "gas"

    if type_gen == "nuclear":
        return 0
    elif type_gen == "hydro":
        return ramp_up * 2.5


    
     # These numbers represent the min, median and max ratios of the input_data\supply_curves_06_2024_in_.csv
    elif type_gen == "coal":
        rng = np.random.default_rng()
        ratio = rng.triangular(1.8547, 2.4948, 5.4155)
        return ramp_up * ratio

    elif type_gen == "gas":
        rng = np.random.default_rng()
        ratio = rng.triangular(0.1383, 1.5957, 8.1347)
        return ramp_up * ratio



def create_gen_data(df):


    mask = ~df["Fuel"].isin(ibr)
    gen_filt = df.loc[mask].copy().reset_index(drop=True)

    new_cols = [
        "a","b","c_no_load","min_runtime","max_daily_starts",
        "inter_start_cost","warm_start_min",
        "ramp_up_const","ramp_down_const",
        "flat_mins","off_ramp_mins"
    ]

    for col in new_cols:
        gen_filt[col] = pd.NA

    for index, row in gen_filt.iterrows():
        fuel = row["Fuel"]
        p_min = row["Pmin"]
        p_max = row["Pmax"]

        a,b,c = get_power_coefficients(p_min, p_max, fuel)

        gen_filt.at[index,"a"] = a
        gen_filt.at[index,"b"] = b
        gen_filt.at[index,"c_no_load"] = c

        gen_filt.at[index,"min_runtime"] = 60.0 * get_min_runtime(p_min, p_max, fuel) # Convert hours to minutes
        gen_filt.at[index,"max_daily_starts"] = get_daily_starts(p_min, p_max, fuel)
        gen_filt.at[index,"inter_start_cost"] = get_inter_start_cost(p_min, p_max, fuel)
        gen_filt.at[index,"warm_start_min"] = get_warm_start_min(p_min, p_max, fuel)

        ramp_up = get_ramp_up_const(p_min, p_max, fuel)
        # ramp_up = row["startup_ramp"]
        # if pd.isna(ramp_up):
        #     ramp_up = get_ramp_up_const(df, p_min, p_max, fuel)
        # tolerance = random.uniform(-0.01, 0.01)
        # ramp_up = ramp_up * (1 + tolerance)
        gen_filt.at[index,"ramp_up_const"] = ramp_up
        gen_filt.at[index,"ramp_down_const"] = get_ramp_down_const(ramp_up, fuel)

        gen_filt.at[index,"flat_mins"] = max(1.0, int(0.25 * ramp_up))
        gen_filt.at[index,"off_ramp_mins"] = max(1.0, int(0.5 * ramp_up))

    cols = [
        "a","b","c_no_load","min_runtime","max_daily_starts",
        "inter_start_cost","warm_start_min",
        "ramp_up_const","ramp_down_const",
        "flat_mins","off_ramp_mins"
    ]

    df.loc[mask, cols] = gen_filt[cols].to_numpy()

    # gen_filt.drop(columns=["startup_ramp"], inplace=True)

    gen_filt.rename(columns={
        "inter_start_cost": "on_cost",
        "min_mw": "Pmin",
        "max_mw": "Pmax",
        "Min Mvar": "Qmin",
        "Max Mvar": "Qmax",
        "warm_start_min": "ramp_mins",
        "max_daily_starts": "max_daily_start",
        "a": "coef_a",
        "b": "coef_b",
        "c_no_load": "coef_c",
        "ramp_up_const": "startup_ramp",
        "ramp_down_const": "shutdown_ramp",
        "status_m": "final_committed",
        "Gen MW": "final_p",
        "Gen Mvar": "final_q",
    }, inplace=True)

    gen_filt['bus'] = gen_filt['bus'].astype(int)
    return gen_filt


