
using MadNLP, MadNLPHSL, JuMP, Statistics

const CONT_OPTIMIZER = optimizer_with_attributes(
    MadNLP.Optimizer,
    "print_level" => MadNLP.WARN,
    "linear_solver" => MadNLPHSL.Ma97Solver,
    "ma97_num_threads" => Sys.CPU_THREADS
)

macro unpack_struct(T, inst)
    Tval = Core.eval(__module__, T)
    Tval isa Type || error("@unpack_struct: first argument must name a type, got $(repr(Tval))")
    fields = fieldnames(Tval)
    obj = gensym(:obj)
    assignments = [:($(esc(field)) = $obj.$field) for field in fields]
    return quote
        $obj = $(esc(inst))
        $(assignments...)
        nothing
    end
end

############################################################
######### ZONE STRUCT ######################################
############################################################

@kwdef mutable struct Zone
    T::Int = 0 # lookahead periods
    B::Int = 0 # num batteries

    r_max::Vector{Float64} = Float64[]
    C_max::Vector{Float64} = Float64[]
    C_min::Vector{Float64} = Float64[]
    C_start::Vector{Float64} = Float64[]

    PD::Vector{Float64} = Float64[] # zone demand
end

############################################################
######### BATTERY SOLVER ###################################
############################################################

function solveZoneBatteries(inst::Zone)

    ### SETUP ###
    @unpack_struct(Zone, inst)

    if B == 0
        return zeros(Float64, B, T)
    end

    model = Model(CONT_OPTIMIZER)
    set_string_names_on_creation(model, false)
  
    ### VARIABLES ###

    # POWER FLOW RATE #
    @variable(model, -r_max[i] <= r[i in 1:B, t in 1:T] <= r_max[i], start = 0.0)

    # STATE OF CHARGE #
    @variable(model, C_min[i] <= C[i in 1:B, t in 1:T] <= C_max[i])

    ### CHARGE CONSTRAINTS ###

    @constraint(model, [i in 1:B],             C[i, 1] == C_start[i] - r[i, 1])
    @constraint(model, [i in 1:B, t in 2:T],   C[i, t] == C[i, t-1] - r[i, t])
    @constraint(model, [i in 1:B],             C_start[i] == C[i,T])

    ### EXPRESSIONS ###

    @expression(model, r_fleet[t in 1:T], sum(r[i, t] for i in 1:B))

    @expression(model, net[t in 1:T],
        PD[t] - r_fleet[t]
    )

    ### OBJECTIVE ###

    @objective(model, Min,
        sum(
            net[t] * net[t]
            for t in 1:T
        )
    )

    ### RUNNING SOLVE ###

    optimize!(model)

    if !(result_count(model) > 0 && primal_status(model) == MOI.FEASIBLE_POINT)
        println(stderr, "solveZoneBatteries failed ($(termination_status(model))")
        return zeros(Float64, B, T)
    end

    return value.(r)

end

############################################################
######### ZONAL SETUP ######################################
############################################################

function get_zone_groupings(inst)
    locs = [bus.zone for bus in inst.buses]

    groups = [Int[] for _ in 1:maximum(locs)]
    for (i, k) in enumerate(locs)
        push!(groups[k], i)
    end

    return groups
end

function build_zone(inst, group, lookahead)
    batts = intersect(group, inst.batteries)
    T = min(lookahead, length(inst.buses[1].forecast_Pd))
    return Zone(
        T = T,
        B = length(batts),
        r_max = [inst.buses[k].r_max for k in batts],
        C_max = [inst.buses[k].C_max for k in batts],
        C_min = [inst.buses[k].C_min for k in batts],
        C_start = [inst.buses[k].C for k in batts],
        PD = [sum(inst.buses[k].forecast_Pd[t] for k in group) for t in 1:T]
    )
end

############################################################
######### CONTINGENCY SCALING ##############################
############################################################

function zonal_extrema_scaling(zones, r_zones)
    oo_r = zeros(length(zones))
    u_r = zeros(length(zones))

    for idx in eachindex(zones)
        zone = zones[idx]
        max_i = argmax(zone.PD)
        min_i = argmin(zone.PD)

        max_BF = sum(r_zones[idx][:,max_i])
        min_BF = sum(r_zones[idx][:,min_i])

        oo_r[idx] = (zone.PD[max_i] - max_BF) / zone.PD[1]
        u_r[idx] = (zone.PD[min_i] - min_BF) / zone.PD[1]
    end

    return oo_r, u_r
end

############################################################
######### SOLVER CALLOUT    ################################
############################################################

function batteryDecision(inst, lookahead)
    zones = [build_zone(inst, group, lookahead) for group in get_zone_groupings(inst)]
    r_zones = [solveZoneBatteries(zone) for zone in zones]
    targs = [sum(r_zone[:, 1]) for r_zone in r_zones]
    oo_r, u_r = zonal_extrema_scaling(zones, r_zones)
    return targs, oo_r, u_r
end
