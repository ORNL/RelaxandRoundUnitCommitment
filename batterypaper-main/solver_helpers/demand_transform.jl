using Statistics, Random

############################################################
######### PREPARE DEMAND ###################################
############################################################

# Builds demand forecasts, applies zonal transform, then checks
function prepare_demand!(inst, ratios, num_periods; transform::Bool = true, σ = 0.1, seed = 42, max_lag = 0)

    ### FORECASTS ###
    isempty(inst.buses[1].forecast_Pd) && populate_forecast!(inst, ratios, num_periods)

    # SYSTEM DEMAND BEFORE TRANSFORM
    D_original = zeros(Float64, length(inst.buses[1].forecast_Pd))
    for b in inst.buses
        D_original .+= b.forecast_Pd
    end

    ### ZONAL TRANSFORM AND CHECKS ###
    transform && zonal_swing_transform!(inst; σ = σ, seed = seed, ratios = ratios, max_lag = max_lag)
    verify_system_preserved(inst, D_original; max_lag = transform ? max_lag : 0)
    check_zone_feasibility(inst)

    ### STARTING DEMAND ###
    init_demand_from_forecast!(inst)

    inst.prev_total_Pd = sum(bus.Pd_start for bus in inst.buses; init = 0.0)

    return inst
end

############################################################
######### DEMAND INIT ######################################
############################################################

# Start, max, min demand per bus
function init_demand_from_forecast!(inst)
    for bus in inst.buses
        bus.Pd_start = bus.forecast_Pd[1]
        bus.Pd_max = maximum(bus.forecast_Pd)
        bus.Pd_min = minimum(bus.forecast_Pd)

        bus.Qd_start = bus.forecast_Qd[1]
        bus.Qd_max = maximum(bus.forecast_Qd)
        bus.Qd_min = minimum(bus.forecast_Qd)
    end
end

# Per bus demand = base demand * ratio
function populate_forecast!(inst, ratios, num_periods)
    # skip period 1 (init)
    solved_ratios = ratios[2:num_periods]

    for bus in inst.buses
        bus.og_Pd = bus.Pd
        bus.og_Qd = bus.Qd

        bus.forecast_Pd = bus.og_Pd .* solved_ratios
        bus.forecast_Qd = bus.og_Qd .* solved_ratios
    end

    recompute_totals!(inst)
    return inst
end

# System demand per period (TSD_ED only)
function recompute_totals!(inst)
    hasproperty(inst, :forecast_total_Pd) || return inst
    inst.forecast_total_Pd = sum(b.forecast_Pd for b in inst.buses)
    inst.forecast_total_Qd = sum(b.forecast_Qd for b in inst.buses)
    return inst
end

############################################################
######### ZONAL TRANSFORM ##################################
############################################################

# Gives each zone its own demand curve, keeping system demand the same
#   new zone demand(t) = μ_z + α_z (D(t) - mean(D))
#   μ_z: zone mean demand
#   α_z: random swing weight per zone, sums to 1
# With max_lag > 0 each zone follows the system curve shifted 0:max_lag periods,
# so only total energy is preserved
function zonal_swing_transform!(inst; σ=.1, seed=1, ratios=nothing, max_lag=0, mean_periods=nothing)
    ### ZONE DEMAND ###
    rng = MersenneTwister(seed)
    buses = inst.buses
    Z = maximum(b.zone for b in buses)
    T = length(buses[1].forecast_Pd)
    zt = [zeros(Float64, T) for _ in 1:Z] # zone demand

    for b in buses
        zt[b.zone] .+= b.forecast_Pd
    end

    D = sum(zt) # system demand
    avg(x) = isnothing(mean_periods) ? mean(x) : mean(view(x, mean_periods))
    D_mean = avg(D)
    μ = avg.(zt)

    ### SWING WEIGHTS ###
    k = exp.(σ .* randn(rng, Z))
    α = (μ ./ D_mean) .* k
    α ./= sum(α)

    ### NEW ZONE CURVES ###
    new = [μ[z] .+ α[z] .* (D .- D_mean) for z in 1:Z]

    ### LAG ###
    if max_lag > 0
        L = rand(rng, 0:max_lag, Z)
        idx = 2:T+1
        @assert last(idx) + max_lag <= length(ratios) "ratios file too short for max_lag $(max_lag)"
        D_base = sum(b.og_Pd for b in buses)
        D_lag = [D_base .* ratios[idx .+ L[z]] for z in 1:Z]
        new = [μ[z] .+ α[z] .* (D_lag[z] .- avg(D_lag[z])) for z in 1:Z]
        println("Zonal demand lags (periods ahead of the system curve): $(L)")
    end
    @assert all(minimum(n) >= 0 for n in new) "σ too large: zone demand < 0"

    ### APPLY TO BUSES ###
    # scale each bus by new / old zone demand
    for b in buses
        z = b.zone
        r = [zt[z][t] > 1e-9 ? new[z][t] / zt[z][t] : 1.0 for t in 1:T]
        b.forecast_Pd .*= r
        b.forecast_Qd .*= r
    end

    recompute_totals!(inst)

end

############################################################
######### VERIFIERS ########################################
############################################################

# Errors if the zonal transform changed system demand
function verify_system_preserved(inst, D_sys, tol = 1e-9; max_lag = 0)

    ### DEMAND AFTER TRANSFORM ###
    buses = inst.buses
    Z = maximum(b.zone for b in buses)
    T = length(buses[1].forecast_Pd)

    D_sys_actual = zeros(Float64, T)
    zt = [zeros(Float64, T) for _ in 1:Z]
    for bus in buses
        D_sys_actual .+= bus.forecast_Pd
        zt[bus.zone] .+= bus.forecast_Pd
    end

    ### WITH LAG: TOTAL ENERGY ###
    if max_lag > 0
        err_energy = abs(sum(D_sys_actual) - sum(D_sys)) / sum(D_sys)
        @assert err_energy < tol "System energy not preserved (relative error = $(err_energy))"
        return
    end

    ### NO LAG: EVERY PERIOD ###
    err_sys = maximum(abs.(D_sys_actual .- D_sys))
    @assert err_sys < tol "System demand not preserved (error = $(err_sys))"

    # zones should match system curve
    D = sum(zt)
    for z in eachindex(zt)
        if std(zt[z]) > 1e-12 && std(D) > 1e-12
            @assert cor(zt[z], D) > 1 - 1e-12 "Zone $(z) is no longer coincident with the system curve"
        end
    end
end

# Errors if zone peak demand > gen + batteries + tie-line imports
function check_zone_feasibility(inst)
    buses = inst.buses
    Z = maximum(b.zone for b in buses)
    T = length(buses[1].forecast_Pd)

    gen_cap = zeros(Float64, Z)
    batt_cap = zeros(Float64, Z)
    import_cap = zeros(Float64, Z)
    peak = zeros(Float64, Z)

    ### SUPPLY IN ZONE ###
    for b in buses
        gen_cap[b.zone] += b.Pmax
        batt_cap[b.zone] += b.r_max
    end

    ### PEAK DEMAND ###
    zt = [zeros(Float64, T) for _ in 1:Z]
    for b in buses
        zt[b.zone] .+= b.forecast_Pd
    end
    for z in 1:Z
        peak[z] = maximum(zt[z])
    end

    ### TIE-LINE IMPORTS ###
    for e in edges(inst.graph)
        i, j = src(e), dst(e)
        zi, zj = buses[i].zone, buses[j].zone
        zi == zj && continue
        s = max(inst.S_max[i, j], inst.S_max[j, i])
        if s <= 0.0
            import_cap[zi] = Inf
            import_cap[zj] = Inf
        else
            import_cap[zi] += s
            import_cap[zj] += s
        end
    end

    ### CHECK ###
    for z in 1:Z
        cap = gen_cap[z] + batt_cap[z] + import_cap[z]
        peak[z] <= cap + 1e-9 || error(
            "Zone $(z) is infeasible by a cut bound: peak demand $(peak[z]) pu > generation $(gen_cap[z]) + " *
            "batteries $(batt_cap[z]) + tie-line import $(import_cap[z]) pu. Lower zonal-sigma or check the data."
        )
    end
end
