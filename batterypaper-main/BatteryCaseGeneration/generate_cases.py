######################
# NOTES
#####################

# builds battCases/ZonalLoadFollow_{n}.csv for every scenario
# each 100 bus copy is treated as its own network, tie lines ignored


######################
# SETUP
#####################

SCENARIOS = [100, 200, 500, 1000, 2000, 5000, 10000, 20000]

SCENARIO_PATH = "test_cases/scenarios/{n}"

OUT_PATH = "test_cases/scenarios/{n}/battCases/ZonalLoadFollow_{n}.csv"

RATIOS_PATH = "test_cases/demand_curve/ratios.txt"

COPY_SIZE = 100

ZONES_PER_COPY = 3

######################
# IMPORTS
#####################

from pathlib import Path

import numpy as np
import pandas as pd

from generate_case import generateCase, readLines, readSusceptance

######################
# CODE
#####################

ROOT = Path(__file__).resolve().parents[1]


##### HELPERS #####

def copyIndex(bus):
    return (bus - 1) // COPY_SIZE

def loadScenario(n):
    path = ROOT / SCENARIO_PATH.format(n=n)
    buses = pd.read_csv(path / "bus.csv")
    gens = pd.read_csv(path / "gen.csv")
    lines = readLines(path / "S_max.mtx")
    lines["b"] = readSusceptance(path / "B.mtx", lines)

    assert (buses.bus.values == np.arange(1, len(buses) + 1)).all(), "bus column must be 1..n in row order"
    return buses, gens, lines

def splitCopies(buses, gens, lines):
    buses = buses.assign(copy=copyIndex(buses.bus))
    gens = gens.assign(copy=copyIndex(gens.bus))

    inside = copyIndex(lines.i) == copyIndex(lines.j)
    lines = lines[inside].assign(copy=copyIndex(lines.i[inside]))

    bus_by, gen_by, line_by = (dict(list(df.groupby("copy"))) for df in (buses, gens, lines))

    for k in sorted(bus_by):
        shift = COPY_SIZE * k

        bus_k = bus_by[k].drop(columns="copy").reset_index(drop=True)
        bus_k["bus"] -= shift
        bus_k["zone"] -= ZONES_PER_COPY * k

        gen_k = gen_by[k].drop(columns="copy").reset_index(drop=True)
        gen_k["bus"] -= shift

        line_k = line_by[k].drop(columns="copy").reset_index(drop=True)
        line_k[["i", "j"]] -= shift

        yield k, bus_k, gen_k, line_k


##### RUN #####

ratios = np.loadtxt(ROOT / RATIOS_PATH)

for n in SCENARIOS:
    buses, gens, lines = loadScenario(n)

    cases = []
    for k, bus_k, gen_k, line_k in splitCopies(buses, gens, lines):
        case = generateCase(gen_k, bus_k, line_k, ratios)
        case["bus_i"] += COPY_SIZE * k
        cases.append(case)

    case = pd.concat(cases, ignore_index=True)

    out_path = ROOT / OUT_PATH.format(n=n)
    case.to_csv(out_path, index=False)
    print(f"scenario {n}: wrote {len(case)} batts across {len(cases)} copies, {case.PF.sum():.2f} MW, to {out_path}")
