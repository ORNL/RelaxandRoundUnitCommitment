# Solver Helpers

## Overview

In this folder we have code shared by the TSD-ED and TSD-RRUC solvers. `demand_transform.jl` builds the demand forecasts and the zonal demand. `batt_decision.jl` is the TSD battery decision, which sets each zone's battery target for the current period.

## demand_transform.jl

Builds the demand forecast for every bus from the base demand in `bus.csv` and the demand ratios file. If zonal demand is on, each zone then gets its own demand curve. TSD-ED calls `prepare_demand!` from `uc_init.jl`. TSD-RRUC calls `populate_forecast!` and `zonal_swing_transform!` from `init_forecasts!`.

### Functions

| Function | Description |
|---|---|
| `prepare_demand!` | TSD-ED entry point. Builds forecasts, applies the zonal transform, runs the checks and sets starting demand |
| `init_demand_from_forecast!` | Sets each bus's starting, max and min demand, used by the initialization |
| `populate_forecast!` | Forecast is base demand times the demand ratio for each period |
| `zonal_swing_transform!` | Gives each zone its own demand curve. Each zone keeps its mean demand and swings with the system curve by a random weight (spread set by σ). Weights sum to 1 so system demand is unchanged. With `max_lag > 0` each zone follows the system curve shifted a random number of periods |

## batt_decision.jl

The TSD battery decision. Each zone's batteries are solved separately over the lookahead window to flatten the zone's net demand (demand minus battery output), with each battery ending at its starting charge. The first period of the solution is the zone's battery target. Both solvers include it as the `BattTSD` module.

TSD-RRUC uses the targets and the contingency scalings. TSD-ED uses only the targets.

### Functions

| Function | Description |
|---|---|
| `Zone` | Struct for one zone's batteries and demand over the lookahead |
| `solveZoneBatteries` | Solves one zone's battery problem |
| `zonal_extrema_scaling` | Net demand at the zone's peak and min demand periods, scaled by current demand. Used for the contingencies |
| `batteryDecision` | Entry point. Returns each zone's battery target and the contingency scalings |
