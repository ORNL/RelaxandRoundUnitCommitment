# Page 23 for info on the types of generators

# RUN IN /transmission_constraints/scalable_data
# Main data generated with get_coefficients.py

# WORKFLOW:
# Use scale_network.py
# Parse the .m into csvs
# Slightly randomize those csvs except the generator one
# Output G,B,S matricies and bus.csv
# Create a sample file with all of the "archetypes" for each of the generators
# Add randomness depending on the archetype of the generator


# Use data_for_create.py to output the generator file


#!/usr/bin/env python3

import argparse, subprocess, random
import pandas as pd
import re
import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from scipy.io import mmwrite
import os
import sys
from math import ceil, floor
from data_for_create import create_gen_data
from scale_network import scale

# DATA SOURCES AND INFORMATION

# This file auto expands the bus system and generates bus data and generator data automatically while adding randomness
# Primary data comes from: https://electricgrids.engr.tamu.edu/electric-grid-test-cases/ieee-118-bus-system/
# Generator info comes from the sister program data_for_create
# scale_network is used to scale the network -> you must have already generated the .m

# Headers for the .m

_BUS_COLS    = ['bus_i', 'Name', 'type','Pd','Qd','Gs','Bs','area','Vm','Va','baseKV','zone','Vmax','Vmin']
_GEN_COLS    = ['bus','Pg','Qg','Qmax','Qmin','Vg','mBase','status','Pmax','Pmin']
_BRANCH_COLS = ['fbus','tbus','r','x','b','rateA','rateB','rateC','ratio','angle','status','angmin','angmax']

# Important info for adding randomness

BUS_RAND_COLS =       {3, 4, 5, 6}                 # Pd,Qd,Gs,Bs
GEN_RAND_COLS = {1,2,3,4,8,9,13,14,15,18,20,21}# Pg,Qg,Qmax,Qmin,Pmax,Pmin,a,b,c,on_cost,startup_ramp,shutdown_ramp
BRANCH_RAND_COLS = {2, 3, 4, 5, 6, 7}           # r,x,b,rateA,rateB,rateC

random.seed(42)

# Busses to zone -> Learned from given data and then checking which buses only had edges in that zone
# Ambiguous buses were manually checked from the data sheet

WOA = {*range(1, 24), *range(25, 33), *range(113, 116), 117} # Zone 1
NOA = {*range(33, 68)} # Zone 2
SOA = {24, *range(68, 113), 116, 118 } # Zone 3

# General Constants

dir_types = {"both", "v", "h"}

# Important CSVs

fuel_csv = "input_data/fuel_info.csv" # Given fuel types of generators (not in .raw)

# General conversions

fuel_convert = {
    "Gas Turbine": "ng",
    "Coal": "coal",
    "Combined Cycle": "ng",
    "Hydro": "hydro"

}


def rename_bus_ids(bus_df, gen_df, branch_df):
    bus_map = dict(zip(bus_df['bus_i'], bus_df['bus']))
    gen_df['bus_i'] = gen_df['bus']
    gen_df['bus'] = gen_df['bus'].map(bus_map)
    branch_df['fbus'] = branch_df['fbus'].map(bus_map)
    branch_df['tbus'] = branch_df['tbus'].map(bus_map)

def add_fuel_to_generators(gen_df, bus_df):

    fuel_df = load_fuel_csv()

    bus_df["Name"] = bus_df["Name"].replace("", "unknown")
    gen_bus = gen_df.merge(bus_df[["bus", "Name"]], on="bus", how="left")

    gen_bus['Name'] = gen_bus['Name'].str.strip()


    # Match the original bus_i to its given fuel type
    gen_bus['bus_i_mod'] = gen_bus['bus_i'] % 200

    gen_fuel = gen_bus.merge(
        fuel_df[['Bus', 'Fuel']],
        left_on='bus_i_mod',
        right_on='Bus',
        how='left'
    ).drop(columns='Bus')

    gen_fuel = gen_fuel.drop(columns=['bus_i_mod'])

    gen_fuel["Fuel"] = gen_fuel.apply(resolve_fuel, axis=1)

    gen_fuel['Fuel'] = gen_fuel['Fuel'].replace(fuel_convert)
    return gen_fuel

def determine_zone(bus_i, bus):
    bus_og_index = bus_i % 200
    starting_zone = 0
    if bus_og_index in WOA:
        starting_zone = 1
    elif bus_og_index in NOA:
        starting_zone = 2
    elif bus_og_index in SOA:
        starting_zone = 3
    else:
        raise ValueError("Bus I original index not in defined ranges")

    return starting_zone + floor((bus-1) / 100)*3


def resolve_fuel(row):
    if pd.notna(row["Fuel"]):
        return row["Fuel"]
    return determine_fuel(row["Pmin"])

def determine_fuel(pmin):
    if pmin < 25:
        return "hydro"

    elif pmin < 80:
        return "ng"

    else:
        return "coal"

def load_fuel_csv():
    df = pd.read_csv(fuel_csv)
    df["Name"] = df["Name"].astype(str).str.strip().str.capitalize()
    df["Fuel"] = df["Fuel"].astype(str).str.strip()

    fuel_lookup = df[["Bus", "Fuel"]].drop_duplicates()

    dupes = fuel_lookup[fuel_lookup.duplicated(subset="Bus", keep=False)]
    if not dupes.empty:
        conflicting = sorted(dupes["Bus"].unique())
        print(
            "Warning: the following bus numbers map to more than one "
            f"Fuel value in {fuel_csv}; using the first occurrence for "
            f"each: {conflicting}"
        )

    fuel_lookup = fuel_lookup.drop_duplicates(subset="Bus", keep="first")
    return fuel_lookup


# Functions to add randomness



def _rand_row(row, cols, pct):
    new_row = list(row)
    for idx in cols:
        if idx >= len(new_row):
            continue
        try:
            val = float(new_row[idx])
        except ValueError:
            continue
        factor = 1.0 + random.uniform(-pct, pct)
        new_val = val * factor
        if val == int(val) and abs(val) >= 1:
            new_row[idx] = new_val
        else:
            new_row[idx] = new_val
    return new_row


def make_dirty_copy(parsed, pct):
    dirty = {}
    dirty["bus"] = pd.DataFrame(
        [_rand_row(r, BUS_RAND_COLS, pct) for r in parsed["bus"].values.tolist()],
        columns=parsed["bus"].columns
    )
    dirty["branch"] = pd.DataFrame(
        [_rand_row(r, BRANCH_RAND_COLS, pct) for r in parsed["branch"].values.tolist()],
        columns=parsed["branch"].columns
    )
    return dirty

def make_gens_dirty(gen_df, pct):
    dirty = pd.DataFrame(
        [_rand_row(r, GEN_RAND_COLS, pct) for r in gen_df.values.tolist()],
        columns=gen_df.columns
    )
    return dirty


# EXTREMELY DEPENDENT ON THE IDEA WE ARE DEALING WITH A 100 BUS SYSTEM
def add_gen_data(gen_df, gen_data):
    gen_df["_bus_mod"] = ((gen_df["bus"] - 1) % 100) + 1
    added_cols = [
    "coef_a", "coef_b", "coef_c", "min_runtime", "max_daily_start",
    "on_cost", "ramp_mins", "startup_ramp", "shutdown_ramp",
    "flat_mins", "off_ramp_mins"
    ]

    gen_merged = gen_df.merge(
        gen_data[["bus"] + added_cols],
        left_on="_bus_mod",
        right_on="bus",
        how="left",
        suffixes=("", "_coef")
    )

    gen_merged = gen_merged.drop(columns=["_bus_mod", "bus_coef"])
    return gen_merged





# Output functions


def build_gbmatrices(df):
    # df = pd.read_csv(branch)
    buses = sorted(set(df['fbus']).union(set(df['tbus'])))
    bus_index = {bus: i for i, bus in enumerate(buses)}
    n = len(buses)

    # smax = df[['fbus', 'tbus', 'rateA', 'angmin', 'angmax']].copy()
    # smax.to_csv("s_max.csv", index=False)

    # Initialize lists for COO format (row, col, value)
    g_rows, g_cols, g_vals = [], [], []
    b_rows, b_cols, b_vals = [], [], []
    
    # Diagonal elements storage (to handle accumulation)
    g_diag = np.zeros(n)
    b_diag = np.zeros(n)

    # Build G and B matrices directly in sparse format
    for _, row in df.iterrows():
        i = bus_index[row['fbus']]
        j = bus_index[row['tbus']]

        z = complex(row['r'], row['x'])
        y = 1 / z if z != 0 else 0
        b_shunt = complex(0, row['b'] / 2)

        g_val = -y.real  # Off-diagonal conductance
        b_val = -y.imag  # Off-diagonal susceptance

        # Off-diagonal elements
        g_rows.append(i)
        g_cols.append(j)
        g_vals.append(g_val)
        
        g_rows.append(j)
        g_cols.append(i)
        g_vals.append(g_val)
        
        b_rows.append(i)
        b_cols.append(j)
        b_vals.append(b_val)
        
        b_rows.append(j)
        b_cols.append(i)
        b_vals.append(b_val)

        # Diagonal elements
        g_diag[i] += y.real + b_shunt.real
        g_diag[j] += y.real + b_shunt.real
        
        b_diag[i] += y.imag + b_shunt.imag
        b_diag[j] += y.imag + b_shunt.imag

    # Add diagonal elements
    for diag_idx in range(n):
        if g_diag[diag_idx] != 0:
            g_rows.append(diag_idx)
            g_cols.append(diag_idx)
            g_vals.append(g_diag[diag_idx])
        
        if b_diag[diag_idx] != 0:
            b_rows.append(diag_idx)
            b_cols.append(diag_idx)
            b_vals.append(b_diag[diag_idx])

    # Create COO matrices
    G_coo = coo_matrix((g_vals, (g_rows, g_cols)), shape=(n, n))
    B_coo = coo_matrix((b_vals, (b_rows, b_cols)), shape=(n, n))

    # Convert to CSR format
    G_csr = G_coo.tocsr()
    B_csr = B_coo.tocsr()

    mmwrite(f'scenario_{n}/G.mtx', G_csr)
    mmwrite(f'scenario_{n}/B.mtx', B_csr)

def build_s_matrix(df):
    # df = pd.read_csv(branch_file)

    buses = sorted(set(df["fbus"]).union(set(df["tbus"])))
    bus_index = {bus: i for i, bus in enumerate(buses)}
    n = len(buses)

    rows, cols, vals = [], [], []

    for _, row in df.iterrows():
        i = bus_index[row["fbus"]]
        j = bus_index[row["tbus"]]
        smax = float(row["rateA"])

        # Store only one triangle for a symmetric matrix
        r, c = (i, j) if i >= j else (j, i)

        rows.append(r)
        cols.append(c)
        vals.append(smax)

    S_coo = coo_matrix((vals, (rows, cols)), shape=(n, n))
    S_csr = S_coo.tocsr()

    mmwrite(f"scenario_{n}/S_max.mtx", S_csr, symmetry="symmetric")
    
# Parsing functions



def _clean_line(line: str):
    line = line.strip()
    if not line or line.startswith('%') or line.startswith('%%'):
        return None
    line = line.replace('[', '').replace(']', '')
    line = line.replace(';', '')
    return line


def _parse_bus_line(line):
    name_match = re.search(r"'([^']*)'", line)
    name = name_match.group(1).strip() if name_match else ""

    line = re.sub(r"'[^']*'", "", line)

    nums = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", line)
    nums = [float(x) for x in nums]

    if len(nums) < 13:
        return None

    return [
        int(nums[0]), name, int(nums[1]),
        nums[2], nums[3], nums[4], nums[5],
        int(nums[6]), nums[7], nums[8],
        nums[9], int(nums[10]), nums[11], nums[12]
    ]


def _parse_gen_line(line):
    nums = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", line)
    nums = [float(x) for x in nums]

    if len(nums) < 10:
        return None

    return [
        int(nums[0]), nums[1], nums[2], nums[3], nums[4],
        nums[5], nums[6], int(nums[7]), nums[8], nums[9]
    ]


def _parse_branch_line(line):
    nums = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", line)
    nums = [float(x) for x in nums]

    if len(nums) < 13:
        return None

    return [
        int(nums[0]), int(nums[1]),
        nums[2], nums[3], nums[4],
        nums[5], nums[6], nums[7],
        nums[8], nums[9], int(nums[10]),
        nums[11], nums[12]
    ]


def parse_mpc_file(path):
    mode = None
    bus, gen, branch = [], [], []

    with open(path, 'r') as f:
        for raw in f:
            line = _clean_line(raw)
            if line is None:
                continue

            # detect section
            if 'mpc.bus' in line:
                mode = 'bus'
                continue
            if 'mpc.gen' in line:
                mode = 'gen'
                continue
            if 'mpc.branch' in line:
                mode = 'branch'
                continue
            if 'mpc.gencost' in line:
                mode = None
                continue

            if mode == 'bus':
                row = _parse_bus_line(line)
                if row:
                    bus.append(row)

            elif mode == 'gen':
                row = _parse_gen_line(line)
                if row:
                    gen.append(row)

            elif mode == 'branch':
                row = _parse_branch_line(line)
                if row:
                    branch.append(row)

    bus_df = pd.DataFrame(bus, columns=_BUS_COLS)
    bus_df['bus'] = np.arange(1, len(bus_df) + 1)  # true 0-based positional index

    return (
        bus_df,
        pd.DataFrame(gen, columns=_GEN_COLS),
        pd.DataFrame(branch, columns=_BRANCH_COLS)
    )


def parse_args():
    parser = argparse.ArgumentParser(
        description="Create a csv with 118*n number of busses"
    )

    # Required positional arguments
    parser.add_argument(
        "n",
        type=str, # Has to be str to be passes as cmd line argument later
        help="Input file"
    )

    parser.add_argument(
        "dir",
        type=str,
        help="Can be both, v, or h"
    )

    parser.add_argument(
        "--pct",
        type=float,
        default=0.01,
        help="The percent numerical data will vary by"
    )

    

    return parser.parse_args()


def main():
    subprocess.run(
        [
            "python3", "transform_ieee118_raw_to_100bus_m.py",
            "--input", "input_data/ieee-118-bus_v1.raw",
            "--output", "input_data/ieee_118_bus_v10.m"
        ]
    )

    args = parse_args()

    if args.dir not in dir_types:
        raise ValueError("The direction must be either both, v, or h")

    try:
        int(args.n)
    except (ValueError, TypeError):
        raise ValueError("n should be an integer")

    subprocess.run(
        ["mkdir", f"scenario_{int(args.n)*100}"]
    )

    # Create the .m file and parse it
    input_m = f'scaled_{args.n}_{args.dir}.m'
    scale(n_scale=int(args.n), direction=args.dir, output=input_m)
    bus_df, gen_df, branch_df = parse_mpc_file(input_m)


    # Rename bus ids and add zones
    bus_df['zone'] = bus_df.apply(
        lambda row: determine_zone(row['bus_i'], row['bus']), axis=1
    )
    rename_bus_ids(bus_df, gen_df, branch_df)

    # Add slight randomness to the data based on args.pct
    temp_dict = {
        "bus": bus_df,
        "branch": branch_df
    }
    final_dict = make_dirty_copy(temp_dict, args.pct)
    bus_df = final_dict["bus"]
    branch_df = final_dict["branch"]


    # Add the fuel/name to the generator file for later use
    gen_fuel = add_fuel_to_generators(gen_df, bus_df)

    # Output our three matrices and bus.csv
    build_gbmatrices(branch_df)
    build_s_matrix(branch_df)
    bus_df.to_csv(f"scenario_{int(args.n)*100}/bus.csv", index=False)

    # Reduce to the original generators and calculate their attributes
    gen_fuel_reduced = gen_fuel[gen_fuel['bus']<=100]
    gen_data = create_gen_data(gen_fuel_reduced)

    # Add in the data and add in some randomness
    gen2 = add_gen_data(gen_fuel, gen_data)
    gen2 = make_gens_dirty(gen2, args.pct)

    # Output generator file and clean up
    gen2.to_csv(f"scenario_{int(args.n)*100}/gen.csv", index=False)
    os.remove(input_m)

    print("\nDone. Files written.")


if __name__ == "__main__":
    main()

