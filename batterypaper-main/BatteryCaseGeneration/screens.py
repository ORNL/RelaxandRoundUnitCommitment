######################
# SCREENS
#####################

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

######################
# SCREEN HYDRO BUSES
#####################

def screenHydro(load, gens):
    hydro_buses = gens[gens.Fuel == "hydro"].bus
    fail = load.index.isin(hydro_buses)
    return load[~fail]


######################
# SCREEN N1 EXACT DC
#####################

def incidenceMatrix(lines, n_bus):
    A = np.zeros((len(lines), n_bus))
    A[np.arange(len(lines)), lines.i.values - 1] = 1.0
    A[np.arange(len(lines)), lines.j.values - 1] = -1.0
    return A


def ptdfMatrix(A, susceptance, slack=0):
    Bf = susceptance[:, None] * A
    Bbus = A.T @ Bf
    keep = np.arange(A.shape[1]) != slack
    ptdf = np.zeros(A.shape)
    ptdf[:, keep] = Bf[:, keep] @ np.linalg.inv(Bbus[np.ix_(keep, keep)])
    return ptdf


def lodfMatrix(ptdf, A):
    transfer = ptdf @ A.T
    with np.errstate(divide="ignore", invalid="ignore"):
        lodf = transfer / (1.0 - np.diag(transfer))[None, :]
    np.fill_diagonal(lodf, -1.0)
    return lodf


def radialLines(lines, n_bus):
    from_row = lines.i.values - 1
    to_row = lines.j.values - 1

    cut_off = {}
    for m in range(len(lines)):
        keep = np.arange(len(lines)) != m
        graph = coo_matrix((np.ones(keep.sum()), (from_row[keep], to_row[keep])), shape=(n_bus, n_bus))
        n_islands, label = connected_components(graph, directed=False)
        if n_islands > 1:
            cut_off[m] = label != np.bincount(label).argmax()
    return cut_off


def screenN1DC(load, lines, gens, sink, batt_mw, min_scale):

    ##### WORST CASE EXPORT #####

    gen_max = gens.groupby("bus").Pmax.sum().reindex(load.index, fill_value=0.0)
    net_export = gen_max + batt_mw - load * min_scale

    ##### DC GRID SETUP #####

    # bus b is matrix row b - 1
    n_bus = len(sink)
    assert (sink.index == np.arange(1, n_bus + 1)).all(), "sink must be indexed by every bus 1..n in order"

    A = incidenceMatrix(lines, n_bus)
    ptdf = ptdfMatrix(A, lines.b.values)
    lodf = lodfMatrix(ptdf, A)

    # dict of lines : bus mask
    # lines that island buses, True for islanded buses
    cut_off = radialLines(lines, n_bus)

    smax = lines.smax.values

    ##### APPROX POWER FLOW SETUP #####

    # line flows to every bus, all lines in
    sink_weight = sink.values.astype(float)
    sink_flow = ptdf @ (sink_weight / sink_weight.sum())

    # line flows to main grid only, for each radial outage
    outage_sink_flow = {}
    for m, cut in cut_off.items():
        main_weight = np.where(cut, 0.0, sink_weight)
        outage_sink_flow[m] = ptdf @ (main_weight / main_weight.sum())

    ##### OVERLOAD CASE SEARCH #####

    fail = pd.Series(False, index=load.index)

    # checks each bus for overloading
    for bus in load.index:
        k = bus - 1
        export = net_export[bus]

        ##### BASE CASE, ALL LINES IN #####

        # checks for overloading with all lines intact

        base = export * (ptdf[:, k] - sink_flow)
        if (np.abs(base) / smax).max() > 1.0:
            fail[bus] = True
            continue

        ##### EACH LINE OUT #####

        # checks for overloading after chopping each line

        for m in range(len(lines)):
            if m in cut_off:

                # skips if removal of line m results in islanding of bus k
                if cut_off[m][k]:
                    continue

                # runs flow to main grid, bus k is not islanded
                flow = export * (ptdf[:, k] - outage_sink_flow[m])
            else:
                # runs flow to whole grid
                flow = base + lodf[:, m] * base[m]

            # chops the line
            flow[m] = 0.0

            # checks for overload
            if (np.abs(flow) / smax).max() > 1.0:
                fail[bus] = True
                break

    return load[~fail]
