######################
# SIZING (ERCOT)
#####################


# data from MODOENERGY.com as of Q3 2026

# ERCOT's total battery MW is 18,700
# ERCOT recorded peak demand of 91,155
# Works out to about 20.5% of peak demand

# Peak demand is total Pmax / RESERVE_MARGIN
# In 100 bus case, max total system demand is 5,529 MW
# So following ERCOT, we place batteries with 0.205 * 5529 = 1133.6 MW

# Then ERCOT had about 33.4 GWh and 18.7 GW
# So average capacity of 1.8 hrs

# Then ERCOT has 957 generation plants and 349 battery plants
# So can expect a ratio of 0.365 batteries per generator
# Working out to 54 * 0.365 = 19.69
# Thus we will use 20 batteries

# generateCase places batteries on one 100 bus copy


######################
# SETUP
#####################


N = 20

BATT_SHARE = 0.205

RESERVE_MARGIN = 2.0

CAP_R = 1.8 # battery duration in hours, C_max = PF * CAP_R

######################
# IMPORTS
#####################

import numpy as np
import pandas as pd

from screens import screenHydro, screenN1DC

######################
# CODE
#####################

##### HELPERS #####

def readLines(path):
    with open(path) as f:
        rows = [l.split() for l in f if not l.startswith("%")][1:]
    return pd.DataFrame([(int(i), int(j), float(v)) for i, j, v in rows if i != j], columns=["i", "j", "smax"])

def readSusceptance(path, lines):
    with open(path) as f:
        rows = [l.split() for l in f if not l.startswith("%")][1:]
    b = {(int(i), int(j)): abs(float(v)) for i, j, v in rows}
    return [b[(i, j)] for i, j in zip(lines.i, lines.j)]

def splitCount(weights, n):
    share = weights / weights.sum() * n
    count = np.floor(share).astype(int)
    leftover = n - count.sum()
    count[(share - count).nlargest(leftover).index] += 1
    return count

def topWeighted(weights, n, mw):
    top = weights.nlargest(n)
    return top / top.sum() * mw

def placeBatts(load, zone, zone_n, zone_mw):
    pf = pd.concat([topWeighted(load[zone[load.index] == z], zone_n[z], zone_mw[z]) for z in zone_n.index])
    assert len(pf) == zone_n.sum(), "a zone ran out of screened buses"
    return pf


##### GENERATE ONE COPY #####


def generateCase(gens, buses, lines, ratios):

    by_bus = buses.set_index("bus")
    zone = by_bus.zone
    sink = by_bus.Pd

    ##### SPLIT BATTERIES BY ZONE #####

    zone_load = buses.groupby("zone").Pd.sum()

    batt_mw = BATT_SHARE * gens.Pmax.sum() / RESERVE_MARGIN
    zone_n = splitCount(zone_load, N)
    zone_mw = zone_load / zone_load.sum() * batt_mw

    ##### DEMAND SCALE #####

    # Pd scaling at peak and min demand
    peak_scale = gens.Pmax.sum() / (RESERVE_MARGIN * buses.Pd.sum())

    min_scale = peak_scale * ratios.min() / ratios.max()

    ##### SCREEN AND PLACE BATTERIES #####

    load = screenHydro(sink, gens)

    pf = placeBatts(load, zone, zone_n, zone_mw)
    while True:
        kept = screenN1DC(load[pf.index], lines, gens, sink, pf, min_scale)
        if len(kept) == len(pf):
            break
        load = load.drop(pf.index.difference(kept.index))
        pf = placeBatts(load, zone, zone_n, zone_mw)

    ##### BUILD CASE TABLE #####

    case = pd.DataFrame({"bus_i": pf.index, "PF": pf.values.round(6)})
    case["C_max"] = (case.PF * CAP_R).round(6)

    case["C_EMPTY"] = 0.0
    case["C_FULL"] = case.C_max
    case["C_HALF"] = (case.C_max / 2).round(6)

    return case
