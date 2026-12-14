using MadNLP, JuMP, CSV, YAML, DataFrames, ArgParse, Statistics, Random, MatrixMarket, Graphs, SparseArrays

const S_DIGITS = 3

MINS_PER_PERIOD = nothing
HOURS_PER_PERIOD = nothing
PERIODS_PER_DAY = nothing # Must be an Int

NUM_PERIODS = nothing

# Zonal demand defaults
const DEFAULT_DEMAND_SIGMA = 0.1
const DEFAULT_DEMAND_SEED = 42
const DEFAULT_DEMAND_MAX_LAG_MINS = 0 # 0 is no lag

LOOKAHEAD_PERIODS = nothing

γ = nothing # Time-coupling penalty

charge_case = nothing

# All quantities are in per-unit
const BASE_MVA = 100.0 # Base unit for power

const V_MIN = 0.9
const V_MAX = 1.1
HIGH_BASEKV = nothing # basekV >= to this is eligible for a line outage in a contingency

const RESERVE_MARGIN = 2.0
OVERLOAD_FRACTION = nothing
UNDERLOAD_FRACTION = nothing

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


# ============================================================================
# Structs / Enums
# ============================================================================

@enum GeneratorState OFF RAMPING_UP ON RAMPING_DOWN NOT_GENERATOR

@kwdef mutable struct SolverConfig
    max_wall_time::Float64 = MINS_PER_PERIOD * 60.0
    cuc_max_iter::Int64 = 100000
    opflow_max_iter::Int64 = 100000

    cuc_tol::Float64 = 1e-3           # Solver tolerance
    opflow_tol::Float64 = 1e-3        # Opflow solver tolerance
    rounding_tol::Float64 = 1e-3      # Tolerance for the rounding stage
    bound_tol::Float64 = 1e-6         # tolerance for forcing value in dual computation
    

    linear_solver = MadNLP.MumpsSolver
    barrier = MadNLP.QualityFunctionUpdate()
    print_level = MadNLP.WARN
end

@kwdef mutable struct Bus
    coef_a::Float64 = 0.0
    coef_b::Float64 = 0.0
    coef_c::Float64 = 0.0
    on_off_cost::Float64 = 0.0

    Pmin::Float64 = 0.0
    Pmax::Float64 = 0.0
    Qmin::Float64 = 0.0
    Qmax::Float64 = 0.0
    effective_Pmax::Float64 = 0.0 # Current power plus how much we can increase generation in 1 period
    effective_Pmin::Float64 = 0.0 # Current power minus how much we can decrease generation in 1 period

    Pd::Float64 = 0.0 # Equal to forecast_Pd[1]
    Qd::Float64 = 0.0 # Equal to forecast_Qd[1]
    basekV::Float64 = 0.0 # Base kilo-voltage

    zone::Int64 = 0 # Which zone this bus is in

    state::GeneratorState = NOT_GENERATOR
    periods_in_state::Int64 = 0 # Periods spent in the current state
    flat_periods::Int64 = 0 # Periods needed while preparing to start, i.e. 0 produced power, but considered RAMPING_UP by state
    ramp_up_periods::Int64 = 0 # Periods needed while ramping up power to Pmin
    ramp_down_periods::Int64 = 0 # Periods needed while ramping down power to 0
    min_run_periods::Int64 = 0 # Once started, how many periods must this generator be run for?
    max_daily_starts::Int64 = 0 # How many times can this generator be started up within 24 hours?

    start_p::Float64 = 0.0
    start_q::Float64 = 0.0
    start_V::Float64 = 1.0
    start_θ::Float64 = 0.0

    operational_up::Float64 = 0.0 # While running, how much can we increase power by in 1 period?
    operational_down::Float64 = 0.0 # While running, how much can we decrease power by in 1 period?

    r_max::Float64 = 0.0 # Max discharge / charge rate, per unit power
    C::Float64 = 0.0 # Stored energy, per unit periods
    C_max::Float64 = 0.0 # Energy capacity, per unit periods
    C_min::Float64 = 0.0

    forecast_Pd::Vector{Float64} = Float64[] # inclusive of current Pd
    forecast_Qd::Vector{Float64} = Float64[] # inclusive of current Qd
    unseen_Pd::Vector{Float64} = Float64[] # demand past the lookahead
    unseen_Qd::Vector{Float64} = Float64[]

    og_Pd::Float64 = 0.0
    og_Qd::Float64 = 0.0
end

@kwdef mutable struct UnitCommitmentInstance
    solver_config::SolverConfig = SolverConfig()

    buses::Vector{Bus} = Bus[]
    gens::Vector{Int64} = Int64[]
    batteries::Vector{Int64} = Int64[]
   
    # Classifications of generators
    # The following form a partition of generators, but not buses
    must_run_gens::Vector{Int64} = Int64[] # Indices of must run generators
    ramp_down_gens::Vector{Int64} = Int64[] # Indices of ramping down generators
    ramp_up_gens::Vector{Int64} = Int64[] # Indices of ramping up generators
    cant_start_gens::Vector{Int64} = Int64[] # Indices of can't-start generators
    disc_on_gens::Vector{Int64} = Int64[] # Indices of discretionary-on generators
    disc_off_gens::Vector{Int64} = Int64[] # Indices of discretionary-off generators

    graph::SimpleGraph{Int64} = SimpleGraph()
    G::SparseMatrixCSC{Float64, Int64} = spzeros(Float64, Int64, 0, 0) 
    B::SparseMatrixCSC{Float64, Int64} = spzeros(Float64, Int64, 0, 0)
    G_sh::Vector{Float64} = Float64[]
    B_sh::Vector{Float64} = Float64[]
    S_max::SparseMatrixCSC{Float64, Int64} = spzeros(Float64, Int64, 0, 0)

    # Data useful for initializing per-edge variables, e.g. P[i,j]
    digraph::DiGraph{Int64} = DiGraph()
    edge_list::Vector{Graphs.SimpleEdge{Int64}} = Graphs.SimpleEdge{Int64}[]
    ij_edge_map::Dict{Tuple{Int,Int},Graphs.SimpleEdge} = Dict{Tuple{Int,Int},Graphs.SimpleEdge}()
    ij_to_k::Dict{Tuple{Int,Int},Int} = Dict{Tuple{Int,Int},Int}()
    outage_edge_set::Set{Int64} = Set{Int64}()

    # Hot start values
    start_Pij::Vector{Float64} = Float64[]
    start_Qij::Vector{Float64} = Float64[]

    max_gen_fraction::Vector{Float64} = Float64[]
    max_load_fraction::Vector{Float64} = Float64[]

    # Battery zones
    zonalIdxs::Vector{Vector{Int64}} = Vector{Int64}[] # bus indices per zone
    battZonalIdxs::Vector{Vector{Int64}} = Vector{Int64}[] # positions in batteries per zone

end

@kwdef mutable struct UCContSol
    succeeded::Bool = false
    optimal::Bool = false
    obj_val::Float64 = Inf
    cost::Float64 = Inf

    disc_on_y::Vector{Float64} = Float64[]
    disc_off_y::Vector{Float64} = Float64[]

    relaxed_r::Vector{Float64} = Float64[]

    targs::Vector{Float64} = Float64[] # Battery target per zone

    oo_r::Vector{Float64} = Float64[]
    u_r::Vector{Float64} = Float64[]
end

@kwdef mutable struct UCDiscSol
    succeeded::Bool = false
    optimal::Bool = false
    obj_val::Float64 = Inf
    cost::Float64 = Inf
    selected_indices::Vector{Int64} = Int64[]

    # These three should be the same length
    selected_on::Vector{Int64} = Int64[]
    p_g::Vector{Float64} = Float64[]
    q_g::Vector{Float64} = Float64[]

    # These two should be the same length
    V::Vector{Float64} = Float64[]
    θ::Vector{Float64} = Float64[]

    # Should be as many as the number of edges
    Pij::Vector{Float64} = Float64[]
    Qij::Vector{Float64} = Float64[]

    r::Vector{Float64} = Float64[] # Per-bus battery discharge rate
end

# ============================================================================
# Ramping State Management
# ============================================================================

# Handles ramping / state change logic
function update_generator_state!(inst::UnitCommitmentInstance, committed::Vector{Int64}, previous_24_hours_commits)
    for i in eachindex(inst.buses)
        bus = inst.buses[i]
        bus.state == NOT_GENERATOR && continue

        if bus.state == OFF
            if i ∈ committed
                bus.state = RAMPING_UP
                bus.periods_in_state = 0

                @assert(i ∈ inst.disc_off_gens)
                @assert(i ∉ inst.ramp_up_gens)
                filter!(j -> j != i, inst.disc_off_gens)
                push!(inst.ramp_up_gens, i)
            else
                bus.periods_in_state += 1
            end
        elseif bus.state == RAMPING_UP
            @assert(bus.periods_in_state <= bus.flat_periods + bus.ramp_up_periods)
            if bus.periods_in_state == bus.flat_periods + bus.ramp_up_periods
                bus.state = ON
                bus.start_p = bus.Pmin
                bus.periods_in_state = 0

                @assert(i ∈ inst.ramp_up_gens)
                filter!(j -> j != i, inst.ramp_up_gens)
            else
                bus.periods_in_state += 1
                if bus.periods_in_state > bus.flat_periods
                    periods_power_has_been_increasing = bus.periods_in_state - bus.flat_periods
                    bus.start_p = bus.Pmin * (periods_power_has_been_increasing / bus.ramp_up_periods)
                    @assert(periods_power_has_been_increasing <= bus.ramp_up_periods)
                end
            end
        elseif bus.state == ON
            if i ∉ committed
                bus.state = RAMPING_DOWN
                bus.start_p = bus.Pmin
                bus.start_q = 0.0
                bus.periods_in_state = 0

                @assert(i ∈ inst.disc_on_gens)
                filter!(j -> j != i, inst.disc_on_gens)
                push!(inst.ramp_down_gens, i)
            else
                bus.periods_in_state += 1
            end
        elseif bus.state == RAMPING_DOWN
            @assert(bus.periods_in_state <= bus.ramp_down_periods)
            if bus.periods_in_state == bus.ramp_down_periods
                bus.state = OFF
                bus.start_p = 0.0
                bus.periods_in_state = 0

                @assert(i ∈ inst.ramp_down_gens)
                filter!(j -> j != i, inst.ramp_down_gens)
            else
                bus.periods_in_state += 1
                bus.start_p = bus.Pmin * (1.0 - bus.periods_in_state / bus.ramp_down_periods)
            end
        end
    end

    # After the loop above, ramp_up_gens and ramp_down_gens are updated
    inst.must_run_gens = find_must_run_generators(inst.buses)
    inst.disc_on_gens = findall(
        i -> inst.buses[i].state == ON && i ∉ inst.must_run_gens,
        eachindex(inst.buses)
    )
    # Now must_run and disc_on are updated
    inst.cant_start_gens = find_cant_start_generators(inst.buses, previous_24_hours_commits)
    inst.disc_off_gens = findall(
        i -> inst.buses[i].state == OFF && i ∉ inst.cant_start_gens,
        eachindex(inst.buses)
    )
end

# ============================================================================
# Battery Decision
# ============================================================================

module BattTSD
    include("../solver_helpers/batt_decision.jl")
end

include("../solver_helpers/demand_transform.jl")

# returns targs, oo_r, u_r
function get_batt_dec(inst)
    return BattTSD.batteryDecision(inst, LOOKAHEAD_PERIODS)
end

# ============================================================================
# Battery State Management
# ============================================================================

function update_battery_state!(inst::UnitCommitmentInstance, r)

    @unpack_struct(UnitCommitmentInstance, inst)

    tol = solver_config.cuc_tol

    for idx in eachindex(batteries)
        i = batteries[idx]

        buses[i].C = buses[i].C - r[i]
        @assert(buses[i].C <= buses[i].C_max + tol)
        @assert(buses[i].C >= -tol)

        if buses[i].C > buses[i].C_max
            buses[i].C = buses[i].C_max
        elseif buses[i].C < 0
            buses[i].C = 0.0
        end
    end
end

# ============================================================================
# Optimization Functions
# ============================================================================

macro add_physics_constraints_init!()
esc(quote
    # For edge (i,j)
    # P[(i,j)]: power from i to j, measured at node i
    @variable(model, P[k in eachindex(edge_list)], start=start_Pij[k])
    @variable(model, Q[k in eachindex(edge_list)], start=start_Qij[k])

    @variable(model, V_MIN <= V[i in eachindex(buses)] <= V_MAX, start=buses[i].start_V)
    @variable(model, θ[i in eachindex(buses)], start=buses[i].start_θ)

    # Reference angle
    @constraint(model, θ[1] == 0.0)

    # Physics constraints
    @constraint(model, [k in eachindex(edge_list), i=src(edge_list[k]), j=dst(edge_list[k])],
        P[k] == -G[i,j] * V[i]^2 +
        V[i] * V[j] * (
            G[i,j] * cos(θ[i] - θ[j]) + B[i,j] * sin(θ[i] - θ[j])
        )
    )
    @constraint(model, [k in eachindex(edge_list), i=src(edge_list[k]), j=dst(edge_list[k])],
        Q[k] == B[i,j] * V[i]^2 +
        V[i] * V[j] * (
            G[i,j] * sin(θ[i] - θ[j]) - B[i,j] * cos(θ[i] - θ[j])
        )
    )

    # Thermal constraints
    @constraint(model, [k in eachindex(edge_list), i=src(edge_list[k]), j=dst(edge_list[k]); S_max[i,j] > 0], 
        P[k]^2 + Q[k]^2 <= S_max[i,j]^2
    )

    # Battery injection per bus, r is indexed over batteries
    battP = [AffExpr(0.0) for _ in eachindex(buses)]
    for idx in eachindex(batteries)
        i = batteries[idx]
        add_to_expression!(battP[i], r[idx])
    end

    # Power in == power out constraints, for different types of buses

    # All generators
    @constraint(model, [idx in eachindex(gens), i=gens[idx]], # idx is local, i is global
        y[idx] * p_g[idx] - buses[i].Pd + battP[i] ==
        G_sh[i] * V[i]^2 + sum(P[ij_to_k[(i,j)]] for j in neighbors(graph, i); init=0.0)
    )
    @constraint(model, [idx in eachindex(gens), i=gens[idx]],
        y[idx] * q_g[idx] - buses[i].Qd ==
        -B_sh[i] * V[i]^2 + sum(Q[ij_to_k[(i,j)]] for j in neighbors(graph, i); init=0.0)
    )

    # Handle the indices that aren't producing
    not_producing = setdiff(eachindex(buses), gens)
    @constraint(model, [i in not_producing],
        -buses[i].Pd + battP[i] ==
        G_sh[i] * V[i]^2 + sum(P[ij_to_k[(i,j)]] for j in neighbors(graph, i); init=0.0)
    )
    @constraint(model, [i in not_producing],
        -buses[i].Qd ==
        -B_sh[i] * V[i]^2 + sum(Q[ij_to_k[(i,j)]] for j in neighbors(graph, i); init=0.0)
    )
end)
end

# Constructs the outage + overload (oo) instance
macro add_oo_contingency_init!()
esc(quote


    # Generators that are already fully committed for the purposes of this contingency
    @variable(model,
        buses[gens[idx]].Pmin <= oo_p_g[idx in eachindex(gens)] <= buses[gens[idx]].Pmax,
    )
    @variable(model, 
        buses[gens[idx]].Qmin <= oo_q_g[idx in eachindex(gens)] <= buses[gens[idx]].Qmax,
    )

    # == PHYSICS ==

    # P[i,j]: power from i to j, measured at node i
    @variable(model, oo_P[k in eachindex(edge_list); k ∉ outage_edge_set])
    @variable(model, oo_Q[k in eachindex(edge_list); k ∉ outage_edge_set])

    @variable(model, V_MIN <= oo_V[i in eachindex(buses)] <= V_MAX, start=buses[i].start_V)
    @variable(model, oo_θ[i in eachindex(buses)], start=buses[i].start_θ)

    # Reference angle
    @constraint(model, oo_θ[1] == 0.0)

    # Physics constraints
    @constraint(model, [k in eachindex(edge_list), i=src(edge_list[k]), j=dst(edge_list[k]); k ∉ outage_edge_set],
        oo_P[k] == -G[i,j] * oo_V[i]^2 +
        oo_V[i] * oo_V[j] * (
            G[i,j] * cos(oo_θ[i] - oo_θ[j]) + B[i,j] * sin(oo_θ[i] - oo_θ[j])
        )
    )
    @constraint(model, [k in eachindex(edge_list), i=src(edge_list[k]), j=dst(edge_list[k]); k ∉ outage_edge_set],
        oo_Q[k] == B[i,j] * oo_V[i]^2 +
        oo_V[i] * oo_V[j] * (
            G[i,j] * sin(oo_θ[i] - oo_θ[j]) - B[i,j] * cos(oo_θ[i] - oo_θ[j])
        )
    )

    # Thermal constraints
    @constraint(model, [k in eachindex(edge_list), i=src(edge_list[k]), j=dst(edge_list[k]); S_max[i,j] > 0 && k ∉ outage_edge_set], 
        oo_P[k]^2 + oo_Q[k]^2 <= S_max[i,j]^2
    )

    # Power in == power out constraints, for different types of buses

    @constraint(model, [idx in eachindex(gens), i=gens[idx]],
        y[idx] * oo_p_g[idx] - buses[i].Pd *
        (oo_r[buses[i].zone] * (1.0 + OVERLOAD_FRACTION + max_gen_fraction[buses[i].zone])) ==
        G_sh[i] * oo_V[i]^2 + sum(oo_P[ij_to_k[(i,j)]] for j in neighbors(graph, i) if ij_to_k[(i,j)] ∉ outage_edge_set; init=0.0)
    )
    @constraint(model, [idx in eachindex(gens), i=gens[idx]],
        y[idx] * oo_q_g[idx] - buses[i].Qd *
        (oo_r[buses[i].zone] * (1.0 + OVERLOAD_FRACTION + max_gen_fraction[buses[i].zone])) == 
        -B_sh[i] * oo_V[i]^2 + sum(oo_Q[ij_to_k[(i,j)]] for j in neighbors(graph, i) if ij_to_k[(i,j)] ∉ outage_edge_set; init=0.0)
    )

    # Handle the indices that aren't producing
    not_producing = setdiff(eachindex(buses), gens)
    @constraint(model, [i in not_producing],
        -buses[i].Pd *
        (oo_r[buses[i].zone] * (1.0 + OVERLOAD_FRACTION + max_gen_fraction[buses[i].zone])) ==
        G_sh[i] * oo_V[i]^2 + sum(oo_P[ij_to_k[(i,j)]] for j in neighbors(graph, i) if ij_to_k[(i,j)] ∉ outage_edge_set; init=0.0)
    )
    @constraint(model, [i in not_producing],
        -buses[i].Qd *
        (oo_r[buses[i].zone] * (1.0 + OVERLOAD_FRACTION + max_gen_fraction[buses[i].zone])) ==
        -B_sh[i] * oo_V[i]^2 + sum(oo_Q[ij_to_k[(i,j)]] for j in neighbors(graph, i) if ij_to_k[(i,j)] ∉ outage_edge_set; init=0.0)
    )
end)
end

macro add_underload_contingency_init!()
esc(quote

    # All generators are available
    @variable(model,
        buses[gens[idx]].Pmin <= u_p_g[idx in eachindex(gens)] <= buses[gens[idx]].Pmax,
    )
    @variable(model,
        buses[gens[idx]].Qmin <= u_q_g[idx in eachindex(gens)] <= buses[gens[idx]].Qmax,
    )

    # == PHYSICS ==

    # P[i,j]: power from i to j, measured at node i
    @variable(model, u_P[k in eachindex(edge_list)])
    @variable(model, u_Q[k in eachindex(edge_list)])

    @variable(model, V_MIN <= u_V[i in eachindex(buses)] <= V_MAX, start=buses[i].start_V)
    @variable(model, u_θ[i in eachindex(buses)], start=buses[i].start_θ)

    # Reference angle
    @constraint(model, u_θ[1] == 0.0)

    # Physics constraints
    @constraint(model, [k in eachindex(edge_list), i=src(edge_list[k]), j=dst(edge_list[k])],
        u_P[k] == -G[i,j] * u_V[i]^2 +
        u_V[i] * u_V[j] * (
            G[i,j] * cos(u_θ[i] - u_θ[j]) + B[i,j] * sin(u_θ[i] - u_θ[j])
        )
    )
    @constraint(model, [k in eachindex(edge_list), i=src(edge_list[k]), j=dst(edge_list[k])],
        u_Q[k] == B[i,j] * u_V[i]^2 +
        u_V[i] * u_V[j] * (
            G[i,j] * sin(u_θ[i] - u_θ[j]) - B[i,j] * cos(u_θ[i] - u_θ[j])
        )
    )

    # Thermal constraints
    @constraint(model, [k in eachindex(edge_list), i=src(edge_list[k]), j=dst(edge_list[k]); S_max[i,j] > 0], 
        u_P[k]^2 + u_Q[k]^2 <= S_max[i,j]^2
    )

    # Power in == power out constraints, for different types of buses

    @constraint(model, [idx in eachindex(gens), i=gens[idx]], # idx is local, i is global
        y[idx] * u_p_g[idx] - buses[i].Pd * 
        (u_r[buses[i].zone] * (1.0 - UNDERLOAD_FRACTION - max_load_fraction[buses[i].zone])) ==
        G_sh[i] * u_V[i]^2 + sum(u_P[ij_to_k[(i,j)]] for j in neighbors(graph, i); init=0.0)
    )
    @constraint(model, [idx in eachindex(gens), i=gens[idx]],
        y[idx] * u_q_g[idx] - buses[i].Qd * 
        (u_r[buses[i].zone] * (1.0 - UNDERLOAD_FRACTION - max_load_fraction[buses[i].zone])) ==
        -B_sh[i] * u_V[i]^2 + sum(u_Q[ij_to_k[(i,j)]] for j in neighbors(graph, i); init=0.0)
    )

    # Handle the indices that aren't producing
    not_producing = setdiff(eachindex(buses), gens)
    @constraint(model, [i in not_producing],
        -buses[i].Pd * 
        (u_r[buses[i].zone] * (1.0 - UNDERLOAD_FRACTION - max_load_fraction[buses[i].zone])) ==
        G_sh[i] * u_V[i]^2 + sum(u_P[ij_to_k[(i,j)]] for j in neighbors(graph, i); init=0.0)
    )
    @constraint(model, [i in not_producing],
        -buses[i].Qd *
        (u_r[buses[i].zone] * (1.0 - UNDERLOAD_FRACTION - max_load_fraction[buses[i].zone])) ==
        -B_sh[i] * u_V[i]^2 + sum(u_Q[ij_to_k[(i,j)]] for j in neighbors(graph, i); init=0.0)
    )
end)
end

function initialize!(inst::UnitCommitmentInstance)


    @unpack_struct(UnitCommitmentInstance, inst) # Allows referencing the fields without inst. prefix

    targs, oo_r, u_r = get_batt_dec(inst)

    model = Model(
        optimizer_with_attributes(
            MadNLP.Optimizer,
            "linear_solver" => solver_config.linear_solver,
            "nlp_scaling" => true,
            "print_level" => solver_config.print_level,
            "max_iter" => solver_config.cuc_max_iter,
            "max_wall_time" => solver_config.max_wall_time,
            "tol" => solver_config.cuc_tol,
            "acceptable_tol" => solver_config.cuc_tol,
            "barrier" => solver_config.barrier
        )
    )
    set_string_names_on_creation(model, false) # This makes setup slightly faster

    @variable(model, 0.0 <= y[idx in eachindex(gens)] <= 1.0, start=0.5) # Selection

    # Power generation
    @variable(model,
        buses[gens[idx]].Pmin <= p_g[idx in eachindex(gens)] <= buses[gens[idx]].Pmax
    )
    @variable(model,
        buses[gens[idx]].Qmin <= q_g[idx in eachindex(gens)] <= buses[gens[idx]].Qmax
    )

    @variable(model,
        max(-buses[batteries[i]].r_max, buses[batteries[i]].C - buses[batteries[i]].C_max) <=
        r[i in eachindex(batteries)] <=
        min(buses[batteries[i]].r_max, buses[batteries[i]].C - buses[batteries[i]].C_min),
        start = 0.0
    )

    @expression(model, BF[z in eachindex(zonalIdxs)], sum(r[i] for i in battZonalIdxs[z]; init = 0.0))

    targ_tol = (solver_config.bound_tol) .* abs.(targs)
    @constraint(model, [z in eachindex(zonalIdxs)],
        targs[z] - targ_tol[z]  <= BF[z] <= targs[z] + targ_tol[z]
    )


    # Contingencies
    @add_physics_constraints_init!()
    @add_oo_contingency_init!()
    @add_underload_contingency_init!()

    @objective(model, Min,
        # Power generation costs
        sum(
            (
                buses[i].coef_a * p_g[idx]^2 +
                buses[i].coef_b * p_g[idx] + 
                buses[i].coef_c
            ) * y[idx]
            for (idx, i) in enumerate(gens);
            init = 0.0
        ) + 
        # == Penalty terms for contingency planning ==
        γ * sum(
            (
                buses[i].coef_a * (oo_p_g[idx]^2 + u_p_g[idx]^2) +
                buses[i].coef_b * (oo_p_g[idx] + u_p_g[idx]) +
                buses[i].coef_c * 2.0 # Multiply c by 2 since we're adding both contingencies' costs
            ) * y[idx]
            for (idx, i) in enumerate(gens);
            init = 0.0
        )
    )

    optimize!(model)

    if !(result_count(model) > 0 && primal_status(model) == MOI.FEASIBLE_POINT)
        println(stderr, "\nMadNLP failed to solve initialization")
        println(stderr, "Termination status: ", termination_status(model))
        println(stderr, "Raw status:         ", raw_status(model))
        println(stderr, "Primal status:      ", primal_status(model))
        println(stderr, "Dual status:        ", dual_status(model))
        println(stderr, "Result count:       ", result_count(model))
        println(stderr, "\nSolution summary:")
        println(stderr, solution_summary(model))

        error("Initialization failed during continuous relaxation")
    end

    y_values = value.(y)
    y_values_sortperm = sortperm(y_values; rev=true) # Local indices
    y_values_sorted = y_values[y_values_sortperm]
    gens_sorted = gens[y_values_sortperm] # Global indices
    last_fractional = findlast(y -> y > solver_config.rounding_tol, y_values_sorted)
    @assert(!isnothing(last_fractional))
    
    # Initialize generator states
    for i in gens_sorted[1:last_fractional]
        buses[i].state = ON
        buses[i].periods_in_state = PERIODS_PER_DAY
    end
    for i in gens_sorted[last_fractional+1:end]
        buses[i].state = OFF
        buses[i].periods_in_state = PERIODS_PER_DAY
    end

    # Builds r into global form
    relaxed_r = zeros(length(buses))
    relaxed_r[batteries] .= value.(r)

    optimal_flow_init!(inst, gens_sorted[1:last_fractional], relaxed_r, oo_r, u_r)
end

macro opflow_oo_contingency_init!()
esc(quote

    @variable(model,
        buses[selected_indices[idx]].Pmin <= oo_p_g[idx in eachindex(selected_indices)] <= buses[selected_indices[idx]].Pmax
    )
    @variable(model, 
        buses[selected_indices[idx]].Qmin <= oo_q_g[idx in eachindex(selected_indices)] <= buses[selected_indices[idx]].Qmax
    )

    # == PHYSICS ==

    # P[i,j]: power from i to j, measured at node i
    @variable(model, oo_P[k in eachindex(edge_list); k ∉ outage_edge_set], start=0.0)
    @variable(model, oo_Q[k in eachindex(edge_list); k ∉ outage_edge_set], start=0.0)

    @variable(model, V_MIN <= oo_V[i in eachindex(buses)] <= V_MAX, start=buses[i].start_V)
    @variable(model, oo_θ[i in eachindex(buses)], start=buses[i].start_θ)

    # Reference angle
    @constraint(model, oo_θ[1] == 0.0)

    # Physics constraints
    @constraint(model, [k in eachindex(edge_list), i=src(edge_list[k]), j=dst(edge_list[k]); k ∉ outage_edge_set],
        oo_P[k] == -G[i,j] * oo_V[i]^2 +
        oo_V[i] * oo_V[j] * (
            G[i,j] * cos(oo_θ[i] - oo_θ[j]) + B[i,j] * sin(oo_θ[i] - oo_θ[j])
        )
    )
    @constraint(model, [k in eachindex(edge_list), i=src(edge_list[k]), j=dst(edge_list[k]); k ∉ outage_edge_set],
        oo_Q[k] == B[i,j] * oo_V[i]^2 +
        oo_V[i] * oo_V[j] * (
            G[i,j] * sin(oo_θ[i] - oo_θ[j]) - B[i,j] * cos(oo_θ[i] - oo_θ[j])
        )
    )

    # Thermal constraints
    @constraint(model, [k in eachindex(edge_list), i=src(edge_list[k]), j=dst(edge_list[k]); S_max[i,j] > 0 && k ∉ outage_edge_set], 
        oo_P[k]^2 + oo_Q[k]^2 <= S_max[i,j]^2
    )

    # Power in == power out constraint for all considered generators
    @constraint(model, [idx in eachindex(selected_indices), i=selected_indices[idx]],
        oo_p_g[idx] - buses[i].Pd *
        (oo_r[buses[i].zone] * (1.0 + OVERLOAD_FRACTION + max_gen_fraction[buses[i].zone])) ==
        G_sh[i] * oo_V[i]^2 + sum(oo_P[ij_to_k[(i,j)]] for j in neighbors(graph, i) if ij_to_k[(i,j)] ∉ outage_edge_set; init=0.0)
    )
    @constraint(model, [idx in eachindex(selected_indices), i=selected_indices[idx]],
        oo_q_g[idx] - buses[i].Qd *
        (oo_r[buses[i].zone] * (1.0 + OVERLOAD_FRACTION + max_gen_fraction[buses[i].zone])) == 
        -B_sh[i] * oo_V[i]^2 + sum(oo_Q[ij_to_k[(i,j)]] for j in neighbors(graph, i) if ij_to_k[(i,j)] ∉ outage_edge_set; init=0.0)
    )

    # Handle the indices that we haven't yet
    not_considered = setdiff(eachindex(buses), selected_indices)
    @constraint(model, [i in not_considered],
        -buses[i].Pd *
        (oo_r[buses[i].zone] * (1.0 + OVERLOAD_FRACTION + max_gen_fraction[buses[i].zone])) ==
        G_sh[i] * oo_V[i]^2 + sum(oo_P[ij_to_k[(i,j)]] for j in neighbors(graph, i) if ij_to_k[(i,j)] ∉ outage_edge_set; init=0.0)
    )
    @constraint(model, [i in not_considered],
        -buses[i].Qd *
        (oo_r[buses[i].zone] * (1.0 + OVERLOAD_FRACTION + max_gen_fraction[buses[i].zone])) ==
        -B_sh[i] * oo_V[i]^2 + sum(oo_Q[ij_to_k[(i,j)]] for j in neighbors(graph, i) if ij_to_k[(i,j)] ∉ outage_edge_set; init=0.0)
    )
end)
end

macro opflow_underload_contingency_init!()
esc(quote

    @variable(model,
        buses[selected_indices[idx]].Pmin <= u_p_g[idx in eachindex(selected_indices)] <= buses[selected_indices[idx]].Pmax
    )
    @variable(model, 
        buses[selected_indices[idx]].Qmin <= u_q_g[idx in eachindex(selected_indices)] <= buses[selected_indices[idx]].Qmax
    )
    
    # == PHYSICS ==

    # P[i,j]: power from i to j, measured at node i
    @variable(model, u_P[k in eachindex(edge_list)], start=0.0)
    @variable(model, u_Q[k in eachindex(edge_list)], start=0.0)

    @variable(model, V_MIN <= u_V[i in eachindex(buses)] <= V_MAX, start=buses[i].start_V)
    @variable(model, u_θ[i in eachindex(buses)], start=buses[i].start_θ)

    # Reference angle
    @constraint(model, u_θ[1] == 0.0)

    # Physics constraints
    @constraint(model, [k in eachindex(edge_list), i=src(edge_list[k]), j=dst(edge_list[k])],
        u_P[k] == -G[i,j] * u_V[i]^2 +
        u_V[i] * u_V[j] * (
            G[i,j] * cos(u_θ[i] - u_θ[j]) + B[i,j] * sin(u_θ[i] - u_θ[j])
        )
    )
    @constraint(model, [k in eachindex(edge_list), i=src(edge_list[k]), j=dst(edge_list[k])],
        u_Q[k] == B[i,j] * u_V[i]^2 +
        u_V[i] * u_V[j] * (
            G[i,j] * sin(u_θ[i] - u_θ[j]) - B[i,j] * cos(u_θ[i] - u_θ[j])
        )
    )

    # Thermal constraints
    @constraint(model, [k in eachindex(edge_list), i=src(edge_list[k]), j=dst(edge_list[k]); S_max[i,j] > 0], 
        u_P[k]^2 + u_Q[k]^2 <= S_max[i,j]^2
    )

    # Power in == power out constraint for all selected generators
    @constraint(model, [idx in eachindex(selected_indices), i=selected_indices[idx]],
        u_p_g[idx] - buses[i].Pd * 
        (u_r[buses[i].zone] * (1.0 - UNDERLOAD_FRACTION - max_load_fraction[buses[i].zone])) ==
        G_sh[i] * u_V[i]^2 + sum(u_P[ij_to_k[(i,j)]] for j in neighbors(graph, i); init=0.0)
    )
    @constraint(model, [idx in eachindex(selected_indices), i=selected_indices[idx]],
        u_q_g[idx] - buses[i].Qd * 
        (u_r[buses[i].zone] * (1.0 - UNDERLOAD_FRACTION - max_load_fraction[buses[i].zone])) == 
        -B_sh[i] * u_V[i]^2 + sum(u_Q[ij_to_k[(i,j)]] for j in neighbors(graph, i); init=0.0)
    )

    # Handle the indices that we haven't yet
    # Only selected generators are considered to produce power because this is a contingency
    not_considered = setdiff(eachindex(buses), selected_indices)
    @constraint(model, [i in not_considered],
        -buses[i].Pd * 
        (u_r[buses[i].zone] * (1.0 - UNDERLOAD_FRACTION - max_load_fraction[buses[i].zone])) ==
        G_sh[i] * u_V[i]^2 + sum(u_P[ij_to_k[(i,j)]] for j in neighbors(graph, i); init=0.0)
    )
    @constraint(model, [i in not_considered],
        -buses[i].Qd * 
        (u_r[buses[i].zone] * (1.0 - UNDERLOAD_FRACTION - max_load_fraction[buses[i].zone])) ==
        -B_sh[i] * u_V[i]^2 + sum(u_Q[ij_to_k[(i,j)]] for j in neighbors(graph, i); init=0.0)
    )
end)
end

function optimal_flow_init!(inst::UnitCommitmentInstance, selected_indices, r, oo_r, u_r)
    @unpack_struct(UnitCommitmentInstance, inst)
    
    model = Model(
        optimizer_with_attributes(
            MadNLP.Optimizer,
            "linear_solver" => solver_config.linear_solver,
            "nlp_scaling" => true,
            "print_level" => solver_config.print_level,
            "max_iter" => solver_config.opflow_max_iter,
            "tol" => solver_config.opflow_tol,
            "acceptable_tol" => solver_config.opflow_tol,
            "barrier" => solver_config.barrier
        )
    )
    set_string_names_on_creation(model, false) # This makes setup slightly faster
    
    # On & selected power generation, real and reactive
    @variable(model,
        buses[selected_indices[idx]].Pmin <= p_g[idx in eachindex(selected_indices)] <= buses[selected_indices[idx]].Pmax
    )
    @variable(model, 
        buses[selected_indices[idx]].Qmin <= q_g[idx in eachindex(selected_indices)] <= buses[selected_indices[idx]].Qmax
    )

    @variable(model, P[k in eachindex(edge_list)], start=start_Pij[k])
    @variable(model, Q[k in eachindex(edge_list)], start=start_Qij[k])

    @variable(model, V_MIN <= V[i in eachindex(buses)] <= V_MAX, start=buses[i].start_V)
    @variable(model, θ[i in eachindex(buses)], start=buses[i].start_θ)

    # Reference angle
    @constraint(model, θ[1] == 0.0)

    # Physics constraints
    @constraint(model, [k in eachindex(edge_list), i=src(edge_list[k]), j=dst(edge_list[k])],
        P[k] == -G[i,j] * V[i]^2 +
        V[i] * V[j] * (
            G[i,j] * cos(θ[i] - θ[j]) + B[i,j] * sin(θ[i] - θ[j])
        )
    )
    @constraint(model, [k in eachindex(edge_list), i=src(edge_list[k]), j=dst(edge_list[k])],
        Q[k] == B[i,j] * V[i]^2 +
        V[i] * V[j] * (
            G[i,j] * sin(θ[i] - θ[j]) - B[i,j] * cos(θ[i] - θ[j])
        )
    )

    # Thermal constraint
    @constraint(model, [k in eachindex(edge_list), i=src(edge_list[k]), j=dst(edge_list[k]); S_max[i,j] > 0],
        P[k]^2 + Q[k]^2 <= S_max[i,j]^2
    )

    # Power balance constraints for SELECTED generators
    @constraint(model, [idx in eachindex(selected_indices), i=selected_indices[idx]],
        p_g[idx] - buses[i].Pd + r[i] ==
        G_sh[i] * V[i]^2 + sum(P[ij_to_k[(i,j)]] for j in neighbors(graph, i); init=0.0)
    )
    @constraint(model, [idx in eachindex(selected_indices), i=selected_indices[idx]],
        q_g[idx] - buses[i].Qd ==
        -B_sh[i] * V[i]^2 + sum(Q[ij_to_k[(i,j)]] for j in neighbors(graph, i); init=0.0)
    )

    # Power balance constraints for unselected buses
    not_selected = setdiff(eachindex(buses), selected_indices)
    @constraint(model, [i in not_selected],
        -buses[i].Pd + r[i] ==
        G_sh[i] * V[i]^2 + sum(P[ij_to_k[(i,j)]] for j in neighbors(graph, i); init=0.0)
    )
    @constraint(model, [i in not_selected],
        -buses[i].Qd == 
        -B_sh[i] * V[i]^2 + sum(Q[ij_to_k[(i,j)]] for j in neighbors(graph, i); init=0.0)
    )

    # Contingencies
    @opflow_oo_contingency_init!()
    @opflow_underload_contingency_init!()
    
    @objective(model, Min,
        # Power production cost
        sum(
            buses[i].coef_a * p_g[idx]^2 +
            buses[i].coef_b * p_g[idx] +
            buses[i].coef_c
            for (idx, i) in enumerate(selected_indices); 
            init=0.0
        )
    )

    optimize!(model)

    if !(result_count(model) > 0 && primal_status(model) == MOI.FEASIBLE_POINT)
        println(stderr, "\nMadNLP failed to solve initialization")
        println(stderr, "Termination status: ", termination_status(model))
        println(stderr, "Raw status:         ", raw_status(model))
        println(stderr, "Primal status:      ", primal_status(model))
        println(stderr, "Dual status:        ", dual_status(model))
        println(stderr, "Result count:       ", result_count(model))
        println(stderr, "\nSolution summary:")
        println(stderr, solution_summary(model))

        error("Initialization failed during opflow")
    end

    # BUS STATES
    for i in eachindex(buses)
        buses[i].start_V = value(V[i])
        buses[i].start_θ = rem2pi(value(θ[i]), RoundNearest) # Regularize to [-pi, pi]
    end

    # EDGE STATES
    for k in eachindex(edge_list)
        start_Pij[k] = value(P[k])
        start_Qij[k] = value(Q[k])
    end

    # GENERATOR STATES
    for (idx, i) in enumerate(selected_indices)
        buses[i].start_p = value(p_g[idx])
        buses[i].start_q = value(q_g[idx])
    end
    for i in setdiff(eachindex(buses), selected_indices)
        buses[i].start_p = 0.0
        buses[i].start_q = 0.0
    end
end

##############################################################################################################################
#####################      CONTINUOUS RRUC
##############################################################################################################################

macro add_physics_constraints!()
esc(quote
    # For edge (i,j)
    # P[(i,j)]: power from i to j, measured at node i
    @variable(model, P[k in eachindex(edge_list)], start=start_Pij[k])
    @variable(model, Q[k in eachindex(edge_list)], start=start_Qij[k])

    @variable(model, V_MIN <= V[i in eachindex(buses)] <= V_MAX, start=buses[i].start_V)
    @variable(model, θ[i in eachindex(buses)], start=buses[i].start_θ)

    # Reference angle
    @constraint(model, θ[1] == 0.0)

    # Physics constraints
    @constraint(model, [k in eachindex(edge_list), i=src(edge_list[k]), j=dst(edge_list[k])],
        P[k] == -G[i,j] * V[i]^2 +
        V[i] * V[j] * (
            G[i,j] * cos(θ[i] - θ[j]) + B[i,j] * sin(θ[i] - θ[j])
        )
    )
    @constraint(model, [k in eachindex(edge_list), i=src(edge_list[k]), j=dst(edge_list[k])],
        Q[k] == B[i,j] * V[i]^2 +
        V[i] * V[j] * (
            G[i,j] * sin(θ[i] - θ[j]) - B[i,j] * cos(θ[i] - θ[j])
        )
    )

    # Thermal constraints
    @constraint(model, [k in eachindex(edge_list), i=src(edge_list[k]), j=dst(edge_list[k]); S_max[i,j] > 0], 
        P[k]^2 + Q[k]^2 <= S_max[i,j]^2
    )

    # Power in == power out constraints, for different types of buses

    # Setup for nodal aff expression 

    busFlowP = [zero(QuadExpr) for _ in eachindex(buses)]
    busFlowQ = [zero(QuadExpr) for _ in eachindex(buses)]

    # Adding must_run
    for idx in eachindex(must_run_gens)
        i = must_run_gens[idx]
        add_to_expression!(busFlowP[i], 1.0, p_g_must[idx])
        add_to_expression!(busFlowQ[i], 1.0, q_g_must[idx])
    end

    # Adding disc_on
    for idx in eachindex(disc_on_gens)
        i = disc_on_gens[idx]
        add_to_expression!(busFlowP[i], 1.0, v[idx], p_g_disc[idx])
        add_to_expression!(busFlowQ[i], 1.0, v[idx], q_g_disc[idx])

        add_to_expression!(busFlowP[i], buses[i].Pmin)
        add_to_expression!(busFlowP[i], -buses[i].Pmin, v[idx])
    end 

    # Adding ramping gens
    ramp_gens = union(ramp_up_gens, ramp_down_gens)
    for idx in eachindex(ramp_gens)
        i = ramp_gens[idx]
        add_to_expression!(busFlowP[i], buses[i].start_p)
    end 

    # Adding battery term
    for idx in eachindex(batteries)
        i = batteries[idx]
        add_to_expression!(busFlowP[i], r[idx])
    end

    # Power in == power out constraints, for different types of buses

    # All generators using aff expr
    @constraint(model, [i in eachindex(buses)], # idx is local, i is global
        busFlowP[i] - buses[i].Pd ==
        G_sh[i] * V[i]^2 + sum(P[ij_to_k[(i,j)]] for j in neighbors(graph, i); init=0.0)
    )
    @constraint(model, [i in eachindex(buses)], # idx is local, i is global
        busFlowQ[i] - buses[i].Qd ==
        -B_sh[i] * V[i]^2 + sum(Q[ij_to_k[(i,j)]] for j in neighbors(graph, i); init=0.0)
    )

end)
end

# Constructs the outage + overload (oo) instance
macro add_oo_contingency!()
esc(quote

    # Generators that are already fully committed for the purposes of this contingency
    @variable(model,
        buses[fully_available[idx]].Pmin <= oo_p_g_fa[idx in eachindex(fully_available)] <= buses[fully_available[idx]].Pmax,
        start = buses[fully_available[idx]].start_p
    )
    @variable(model, 
        buses[fully_available[idx]].Qmin <= oo_q_g_fa[idx in eachindex(fully_available)] <= buses[fully_available[idx]].Qmax,
        start = buses[fully_available[idx]].start_q
    )

    # Discretionary on real power
    @variable(model, 
        buses[disc_on_gens[idx]].Pmin <= oo_p_g_disc_on[idx in eachindex(disc_on_gens)] <= buses[disc_on_gens[idx]].Pmax, 
        start = buses[disc_on_gens[idx]].start_p
    )
    # Discretionary on reactive power
    @variable(model, 
        buses[disc_on_gens[idx]].Qmin <= oo_q_g_disc_on[idx in eachindex(disc_on_gens)] <= buses[disc_on_gens[idx]].Qmax, 
        start = buses[disc_on_gens[idx]].start_q
    )

    # Discretionary off real power
    # Counted because we are considering contingency
    @variable(model, 
        buses[disc_off_gens[idx]].Pmin <= oo_p_g_disc_off[idx in eachindex(disc_off_gens)] <= buses[disc_off_gens[idx]].Pmax, 
        start = buses[disc_off_gens[idx]].Pmin
    )
    # Discretionary off reactive power
    @variable(model, 
        buses[disc_off_gens[idx]].Qmin <= oo_q_g_disc_off[idx in eachindex(disc_off_gens)] <= buses[disc_off_gens[idx]].Qmax, 
        start = buses[disc_off_gens[idx]].Qmin
    )

    # == PHYSICS ==

    # P[i,j]: power from i to j, measured at node i
    @variable(model, oo_P[k in eachindex(edge_list); k ∉ outage_edge_set])
    @variable(model, oo_Q[k in eachindex(edge_list); k ∉ outage_edge_set])

    @variable(model, V_MIN <= oo_V[i in eachindex(buses)] <= V_MAX, start=buses[i].start_V)
    @variable(model, oo_θ[i in eachindex(buses)], start=buses[i].start_θ)

    # Reference angle
    @constraint(model, oo_θ[1] == 0.0)

    # Physics constraints
    @constraint(model, [k in eachindex(edge_list), i=src(edge_list[k]), j=dst(edge_list[k]); k ∉ outage_edge_set],
        oo_P[k] == -G[i,j] * oo_V[i]^2 +
        oo_V[i] * oo_V[j] * (
            G[i,j] * cos(oo_θ[i] - oo_θ[j]) + B[i,j] * sin(oo_θ[i] - oo_θ[j])
        )
    )
    @constraint(model, [k in eachindex(edge_list), i=src(edge_list[k]), j=dst(edge_list[k]); k ∉ outage_edge_set],
        oo_Q[k] == B[i,j] * oo_V[i]^2 +
        oo_V[i] * oo_V[j] * (
            G[i,j] * sin(oo_θ[i] - oo_θ[j]) - B[i,j] * cos(oo_θ[i] - oo_θ[j])
        )
    )

    # Thermal constraints
    @constraint(model, [k in eachindex(edge_list), i=src(edge_list[k]), j=dst(edge_list[k]); S_max[i,j] > 0 && k ∉ outage_edge_set], 
        oo_P[k]^2 + oo_Q[k]^2 <= S_max[i,j]^2
    )

    # Power in == power out constraints, for different types of buses

    # Setup for nodal aff expression

    oo_busFlowP = [zero(QuadExpr) for _ in eachindex(buses)]
    oo_busFlowQ = [zero(QuadExpr) for _ in eachindex(buses)]

    # Adding fully_available
    for idx in eachindex(fully_available)
        i = fully_available[idx]
        add_to_expression!(oo_busFlowP[i], 1.0, oo_p_g_fa[idx])
        add_to_expression!(oo_busFlowQ[i], 1.0, oo_q_g_fa[idx])
    end

    # Adding disc_on
    for idx in eachindex(disc_on_gens)
        i = disc_on_gens[idx]
        add_to_expression!(oo_busFlowP[i], 1.0, v[idx], oo_p_g_disc_on[idx])
        add_to_expression!(oo_busFlowQ[i], 1.0, v[idx], oo_q_g_disc_on[idx])
    end

    # Adding disc_off
    for idx in eachindex(disc_off_gens)
        i = disc_off_gens[idx]
        add_to_expression!(oo_busFlowP[i], 1.0, w[idx], oo_p_g_disc_off[idx])
        add_to_expression!(oo_busFlowQ[i], 1.0, w[idx], oo_q_g_disc_off[idx])
    end

    # All generators using aff expr
    @constraint(model, [i in eachindex(buses)],
        oo_busFlowP[i] - buses[i].Pd *
        (oo_r[buses[i].zone] * (1.0 + OVERLOAD_FRACTION + max_gen_fraction[buses[i].zone])) ==
        G_sh[i] * oo_V[i]^2 + sum(oo_P[ij_to_k[(i,j)]] for j in neighbors(graph, i) if ij_to_k[(i,j)] ∉ outage_edge_set; init=0.0)
    )
    @constraint(model, [i in eachindex(buses)],
        oo_busFlowQ[i] - buses[i].Qd *
        (oo_r[buses[i].zone] * (1.0 + OVERLOAD_FRACTION + max_gen_fraction[buses[i].zone])) ==
        -B_sh[i] * oo_V[i]^2 + sum(oo_Q[ij_to_k[(i,j)]] for j in neighbors(graph, i) if ij_to_k[(i,j)] ∉ outage_edge_set; init=0.0)
    )
end)
end

macro add_underload_contingency!()
esc(quote

    # Generators that are already fully committed for the purposes of this contingency
    @variable(model,
        buses[fully_available[idx]].Pmin <= u_p_g_fa[idx in eachindex(fully_available)] <= buses[fully_available[idx]].Pmax,
        start = buses[fully_available[idx]].start_p
    )
    @variable(model,
        buses[fully_available[idx]].Qmin <= u_q_g_fa[idx in eachindex(fully_available)] <= buses[fully_available[idx]].Qmax,
        start = buses[fully_available[idx]].start_q
    )

    # Discretionary on real power
    @variable(model, 
        buses[disc_on_gens[idx]].Pmin <= u_p_g_disc_on[idx in eachindex(disc_on_gens)] <= buses[disc_on_gens[idx]].Pmax, 
        start = buses[disc_on_gens[idx]].start_p
    )
    # Discretionary on reactive power
    @variable(model, 
        buses[disc_on_gens[idx]].Qmin <= u_q_g_disc_on[idx in eachindex(disc_on_gens)] <= buses[disc_on_gens[idx]].Qmax, 
        start = buses[disc_on_gens[idx]].start_q
    )

    # Discretionary off real power
    # Counted because we are considering contingency
    @variable(model, 
        buses[disc_off_gens[idx]].Pmin <= u_p_g_disc_off[idx in eachindex(disc_off_gens)] <= buses[disc_off_gens[idx]].Pmax, 
        start = buses[disc_off_gens[idx]].Pmin
    )
    # Discretionary off reactive power
    @variable(model, 
        buses[disc_off_gens[idx]].Qmin <= u_q_g_disc_off[idx in eachindex(disc_off_gens)] <= buses[disc_off_gens[idx]].Qmax, 
        start = buses[disc_off_gens[idx]].Qmin
    )

    # == PHYSICS ==

    # P[i,j]: power from i to j, measured at node i
    @variable(model, u_P[k in eachindex(edge_list)])
    @variable(model, u_Q[k in eachindex(edge_list)])

    @variable(model, V_MIN <= u_V[i in eachindex(buses)] <= V_MAX, start=buses[i].start_V)
    @variable(model, u_θ[i in eachindex(buses)], start=buses[i].start_θ)

    # Reference angle
    @constraint(model, u_θ[1] == 0.0)

    # Physics constraints
    @constraint(model, [k in eachindex(edge_list), i=src(edge_list[k]), j=dst(edge_list[k])],
        u_P[k] == -G[i,j] * u_V[i]^2 +
        u_V[i] * u_V[j] * (
            G[i,j] * cos(u_θ[i] - u_θ[j]) + B[i,j] * sin(u_θ[i] - u_θ[j])
        )
    )
    @constraint(model, [k in eachindex(edge_list), i=src(edge_list[k]), j=dst(edge_list[k])],
        u_Q[k] == B[i,j] * u_V[i]^2 +
        u_V[i] * u_V[j] * (
            G[i,j] * sin(u_θ[i] - u_θ[j]) - B[i,j] * cos(u_θ[i] - u_θ[j])
        )
    )

    # Thermal constraints
    @constraint(model, [k in eachindex(edge_list), i=src(edge_list[k]), j=dst(edge_list[k]); S_max[i,j] > 0], 
        u_P[k]^2 + u_Q[k]^2 <= S_max[i,j]^2
    )

    # Power in == power out constraints, for different types of buses

    # Setup for nodal aff expression

    u_busFlowP = [zero(QuadExpr) for _ in eachindex(buses)]
    u_busFlowQ = [zero(QuadExpr) for _ in eachindex(buses)]

    # Adding fully_available
    for idx in eachindex(fully_available)
        i = fully_available[idx]
        add_to_expression!(u_busFlowP[i], 1.0, u_p_g_fa[idx])
        add_to_expression!(u_busFlowQ[i], 1.0, u_q_g_fa[idx])
    end

    # Adding disc_on
    for idx in eachindex(disc_on_gens)
        i = disc_on_gens[idx]
        add_to_expression!(u_busFlowP[i], 1.0, v[idx], u_p_g_disc_on[idx])
        add_to_expression!(u_busFlowQ[i], 1.0, v[idx], u_q_g_disc_on[idx])
    end

    # Adding disc_off
    for idx in eachindex(disc_off_gens)
        i = disc_off_gens[idx]
        add_to_expression!(u_busFlowP[i], 1.0, w[idx], u_p_g_disc_off[idx])
        add_to_expression!(u_busFlowQ[i], 1.0, w[idx], u_q_g_disc_off[idx])
    end

    # All generators using aff expr
    @constraint(model, [i in eachindex(buses)],
        u_busFlowP[i] - buses[i].Pd *
        (u_r[buses[i].zone] * (1.0 - UNDERLOAD_FRACTION - max_load_fraction[buses[i].zone])) ==
        G_sh[i] * u_V[i]^2 + sum(u_P[ij_to_k[(i,j)]] for j in neighbors(graph, i); init=0.0)
    )
    @constraint(model, [i in eachindex(buses)],
        u_busFlowQ[i] - buses[i].Qd *
        (u_r[buses[i].zone] * (1.0 - UNDERLOAD_FRACTION - max_load_fraction[buses[i].zone])) ==
        -B_sh[i] * u_V[i]^2 + sum(u_Q[ij_to_k[(i,j)]] for j in neighbors(graph, i); init=0.0)
    )
end)
end

# ============================================================================
# Computing System MC
# ============================================================================

function solve_opf_presolve_free(inst::UnitCommitmentInstance, targs, targ_tol)

    @unpack_struct(UnitCommitmentInstance, inst)

    model = Model(
        optimizer_with_attributes(
            MadNLP.Optimizer,
            "linear_solver" => solver_config.linear_solver,
            "nlp_scaling" => true,
            "print_level" => solver_config.print_level,
            "max_iter" => solver_config.cuc_max_iter,
            "max_wall_time" => solver_config.max_wall_time,
            # Tighter tol for duals
            "tol" => 1e-6,
            "acceptable_tol" => 1e-6,
            "barrier" => solver_config.barrier
        )
    )
    set_string_names_on_creation(model, false)

    # Hold disc on gens on
    @variable(model, v[idx in eachindex(disc_on_gens)] == 1.0)

    # Power generation
    @variable(model,
        buses[must_run_gens[idx]].effective_Pmin <= p_g_must[idx in eachindex(must_run_gens)] <= buses[must_run_gens[idx]].effective_Pmax,
        start = buses[must_run_gens[idx]].start_p
    )
    @variable(model,
        buses[must_run_gens[idx]].Qmin <= q_g_must[idx in eachindex(must_run_gens)] <= buses[must_run_gens[idx]].Qmax,
        start = buses[must_run_gens[idx]].start_q
    )
    @variable(model,
        buses[disc_on_gens[idx]].effective_Pmin <= p_g_disc[idx in eachindex(disc_on_gens)] <= buses[disc_on_gens[idx]].effective_Pmax,
        start = buses[disc_on_gens[idx]].start_p
    )
    @variable(model,
        buses[disc_on_gens[idx]].Qmin <= q_g_disc[idx in eachindex(disc_on_gens)] <= buses[disc_on_gens[idx]].Qmax,
        start = buses[disc_on_gens[idx]].start_q
    )

    @variable(model,
        max(-buses[batteries[i]].r_max, buses[batteries[i]].C - buses[batteries[i]].C_max) <=
        r[i in eachindex(batteries)] <=
        min(buses[batteries[i]].r_max, buses[batteries[i]].C - buses[batteries[i]].C_min)
    )

    @expression(model, BF[z in eachindex(zonalIdxs)], sum(r[i] for i in battZonalIdxs[z]; init = 0.0))

    targ_band = @constraint(model, [z in eachindex(zonalIdxs)],
        targs[z] - targ_tol[z] <= BF[z] <= targs[z] + targ_tol[z]
    )

    @add_physics_constraints!()

    cost_expr = @expression(model,
        sum(
            buses[must_run_gens[idx]].coef_a * p_g_must[idx]^2 +
            buses[must_run_gens[idx]].coef_b * p_g_must[idx] +
            buses[must_run_gens[idx]].coef_c
            for idx in eachindex(must_run_gens);
            init = 0.0
        ) +
        sum(
            buses[disc_on_gens[idx]].coef_a * p_g_disc[idx]^2 +
            buses[disc_on_gens[idx]].coef_b * p_g_disc[idx] +
            buses[disc_on_gens[idx]].coef_c
            for idx in eachindex(disc_on_gens);
            init = 0.0
        )
    )

    @objective(model, Min, cost_expr)

    optimize!(model)

    if !(result_count(model) > 0 && primal_status(model) == MOI.FEASIBLE_POINT)
        println(stderr, "\nMadNLP failed to solve the free-battery OPF presolve (targs = $(targs), targ_tol = $(targ_tol)).")
        println(stderr, "Termination status: ", termination_status(model))
        println(stderr, "Raw status:         ", raw_status(model))

        return nothing
    end

    return -dual.(targ_band)
end

function get_system_mc_free(inst::UnitCommitmentInstance, targs)


    targ_tol = max.((inst.solver_config.bound_tol .* abs.(targs)), inst.solver_config.bound_tol)

    for attempt in 1:3
        system_MC = solve_opf_presolve_free(inst, targs, targ_tol)
        !isnothing(system_MC) && return system_MC

        if attempt < 3
            targ_tol .*= relax
            println(stderr, "Retrying the presolve with targ_tol = $(targ_tol) (attempt $(attempt + 1) of 3)")
        end
    end

    error("OPF presolve failed 3 times for targs = $(targs), last targ_tol = $(targ_tol)")
end

# ============================================================================
# Continuous Unit Commitment
# ============================================================================

function continuous_unit_commitment(inst::UnitCommitmentInstance)

    @unpack_struct(UnitCommitmentInstance, inst) # Allows referencing the fields without inst. prefix

    varTime = @elapsed targs, oo_r, u_r = get_batt_dec(inst)
    println("Battery flow targets solved for in $(round(varTime; digits=S_DIGITS))s")

    model = Model(
        optimizer_with_attributes(
            MadNLP.Optimizer,
            "linear_solver" => solver_config.linear_solver,
            "nlp_scaling" => true,
            "print_level" => MadNLP.WARN,
            "max_iter" => solver_config.cuc_max_iter,
            "max_wall_time" => solver_config.max_wall_time,
            "tol" => solver_config.cuc_tol,
            "acceptable_tol" => solver_config.cuc_tol,
            "barrier" => solver_config.barrier,
            "ma97_num_threads" => 8
        )
    )
    set_string_names_on_creation(model, false) # This makes setup slightly faster

    @variable(model, 0.0 <= v[idx in eachindex(disc_on_gens)] <= 1.0, start=0.8) # Selection for discretionary on generators
    @variable(model, 0.0 <= w[idx in eachindex(disc_off_gens)] <= 1.0, start=0.2) # Selection for discretionary off generators

    # Power generation, must-run
    @variable(model,
        buses[must_run_gens[idx]].effective_Pmin <= p_g_must[idx in eachindex(must_run_gens)] <= buses[must_run_gens[idx]].effective_Pmax, 
        start = buses[must_run_gens[idx]].start_p
    )
    @variable(model,
        buses[must_run_gens[idx]].Qmin <= q_g_must[idx in eachindex(must_run_gens)] <= buses[must_run_gens[idx]].Qmax,
        start = buses[must_run_gens[idx]].start_q
    )

    # Power generation, discretionary on
    @variable(model, 
        buses[disc_on_gens[idx]].effective_Pmin <= p_g_disc[idx in eachindex(disc_on_gens)] <= buses[disc_on_gens[idx]].effective_Pmax,
        start = buses[disc_on_gens[idx]].start_p
    )
    @variable(model,
        buses[disc_on_gens[idx]].Qmin <= q_g_disc[idx in eachindex(disc_on_gens)] <= buses[disc_on_gens[idx]].Qmax, 
        start = buses[disc_on_gens[idx]].start_q
    )

    @variable(model,
        max(-buses[batteries[i]].r_max, buses[batteries[i]].C - buses[batteries[i]].C_max) <=
        r[i in eachindex(batteries)] <=
        min(buses[batteries[i]].r_max, buses[batteries[i]].C - buses[batteries[i]].C_min),
        start = 0.0
    )

    @expression(model, BF[z in eachindex(zonalIdxs)], sum(r[i] for i in battZonalIdxs[z]; init = 0.0))

    # System MC per zone
    MC_opt = get_system_mc_free(inst, targs)

    # Contingencies
    fully_available = union(must_run_gens, ramp_up_gens) # Generators considered to be unconditionally usable in contingencies
    @add_physics_constraints!()
    @add_oo_contingency!()
    @add_underload_contingency!()

    @objective(model, Min,
        # Power generation costs
        sum(
            buses[must_run_gens[idx]].coef_a * p_g_must[idx]^2 +
            buses[must_run_gens[idx]].coef_b * p_g_must[idx] + 
            buses[must_run_gens[idx]].coef_c
            for idx in eachindex(must_run_gens);
            init = 0.0
        ) + 
        sum(
            (buses[disc_on_gens[idx]].coef_a * p_g_disc[idx]^2 +
            buses[disc_on_gens[idx]].coef_b * p_g_disc[idx] +
            buses[disc_on_gens[idx]].coef_c) * v[idx]
            for idx in eachindex(disc_on_gens);
            init = 0.0
        ) +
        # Turn-off costs
        sum(
            buses[disc_on_gens[idx]].on_off_cost * (1.0 - v[idx])
            for idx in eachindex(disc_on_gens);
            init = 0.0
        ) + 
        # Turn-on costs
        sum(
            buses[disc_off_gens[idx]].on_off_cost * w[idx]
            for idx in eachindex(disc_off_gens);
            init = 0.0
        ) + 
        # == Penalty terms for contingency planning ==
        sum( # Fully available
            γ * (buses[fully_available[idx]].coef_a * (oo_p_g_fa[idx]^2 + u_p_g_fa[idx]^2) +
            buses[fully_available[idx]].coef_b * (oo_p_g_fa[idx] + u_p_g_fa[idx]) +
            buses[fully_available[idx]].coef_c * 2.0) # Multiply c by 2 since we're adding both contingencies' costs
            for idx in eachindex(fully_available);
            init = 0.0
        ) +
        sum( # Discretionary on
            γ * (buses[disc_on_gens[idx]].coef_a * (oo_p_g_disc_on[idx]^2 + u_p_g_disc_on[idx]^2) +
            buses[disc_on_gens[idx]].coef_b * (oo_p_g_disc_on[idx] + u_p_g_disc_on[idx]) +
            buses[disc_on_gens[idx]].coef_c * 2.0) * v[idx]
            for idx in eachindex(disc_on_gens);
            init = 0.0
        ) +
        sum( # Discretionary off
            γ * (buses[disc_off_gens[idx]].coef_a * (oo_p_g_disc_off[idx]^2 + u_p_g_disc_off[idx]^2) +
            buses[disc_off_gens[idx]].coef_b * (oo_p_g_disc_off[idx] + u_p_g_disc_off[idx]) +
            buses[disc_off_gens[idx]].coef_c * 2.0) * w[idx]
            for idx in eachindex(disc_off_gens);
            init = 0.0
        )
        + sum(MC_opt[z] * BF[z] for z in eachindex(zonalIdxs); init = 0.0)
    )

    optimize!(model)

    if !(result_count(model) > 0 && primal_status(model) == MOI.FEASIBLE_POINT)
        println(stderr, "\nMadNLP failed to solve the continuous relaxation.")
        println(stderr, "Termination status: ", termination_status(model))
        println(stderr, "Raw status:         ", raw_status(model))
        println(stderr, "Primal status:      ", primal_status(model))
        println(stderr, "Dual status:        ", dual_status(model))
        println(stderr, "Result count:       ", result_count(model))
        println(stderr, "\nSolution summary:")
        println(stderr, solution_summary(model))

        return UCContSol()
    end
    
    # Power generation costs for the current period
    cost_expr = sum(
                buses[must_run_gens[i]].coef_a * p_g_must[i]^2 +
                buses[must_run_gens[i]].coef_b * p_g_must[i] + 
                buses[must_run_gens[i]].coef_c
                for i in eachindex(must_run_gens);
                init = 0.0
            ) + 
            sum(
                (buses[disc_on_gens[i]].coef_a * p_g_disc[i]^2 +
                buses[disc_on_gens[i]].coef_b * p_g_disc[i] +
                buses[disc_on_gens[i]].coef_c) * v[i]
                for i in eachindex(disc_on_gens);
                init = 0.0
            ) +
            # Turn-off costs
            sum(
                buses[disc_on_gens[i]].on_off_cost * (1.0 - v[i])
                for i in eachindex(disc_on_gens);
                init = 0.0
            ) + 
            # Turn-on costs
            sum(
                buses[disc_off_gens[i]].on_off_cost * w[i]
                for i in eachindex(disc_off_gens);
                init = 0.0
            ) 


    # Builds r into global form
    relaxed_r = zeros(length(buses))
    relaxed_r[batteries] .= value.(r)

    return UCContSol(
        succeeded = result_count(model) > 0 && primal_status(model) == MOI.FEASIBLE_POINT,
        optimal = is_solved_and_feasible(model),
        obj_val = objective_value(model),
        cost = value(cost_expr),
        disc_on_y = value.(v),
        disc_off_y = value.(w),
        relaxed_r = relaxed_r,
        targs = targs,
        oo_r = oo_r,
        u_r = u_r
    )
end

##############################################################################################################################
#####################      DISCRETE RECOVERY
##############################################################################################################################

macro opflow_oo_contingency!()
esc(quote

    considered = union(selected_indices, ramp_up_gens)
    @variable(model,
        buses[considered[idx]].Pmin <= oo_p_g[idx in eachindex(considered)] <= buses[considered[idx]].Pmax,
        start = buses[considered[idx]].start_p
    )
    @variable(model, 
        buses[considered[idx]].Qmin <= oo_q_g[idx in eachindex(considered)] <= buses[considered[idx]].Qmax,
        start = buses[considered[idx]].start_q
    )

    # == PHYSICS ==

    # P[i,j]: power from i to j, measured at node i
    @variable(model, oo_P[k in eachindex(edge_list); k ∉ outage_edge_set], start=0.0)
    @variable(model, oo_Q[k in eachindex(edge_list); k ∉ outage_edge_set], start=0.0)

    @variable(model, V_MIN <= oo_V[i in eachindex(buses)] <= V_MAX, start=buses[i].start_V)
    @variable(model, oo_θ[i in eachindex(buses)], start=buses[i].start_θ)

    # Reference angle
    @constraint(model, oo_θ[1] == 0.0)

    # Physics constraints
    @constraint(model, [k in eachindex(edge_list), i=src(edge_list[k]), j=dst(edge_list[k]); k ∉ outage_edge_set],
        oo_P[k] == -G[i,j] * oo_V[i]^2 +
        oo_V[i] * oo_V[j] * (
            G[i,j] * cos(oo_θ[i] - oo_θ[j]) + B[i,j] * sin(oo_θ[i] - oo_θ[j])
        )
    )
    @constraint(model, [k in eachindex(edge_list), i=src(edge_list[k]), j=dst(edge_list[k]); k ∉ outage_edge_set],
        oo_Q[k] == B[i,j] * oo_V[i]^2 +
        oo_V[i] * oo_V[j] * (
            G[i,j] * sin(oo_θ[i] - oo_θ[j]) - B[i,j] * cos(oo_θ[i] - oo_θ[j])
        )
    )

    # Thermal constraints
    @constraint(model, [k in eachindex(edge_list), i=src(edge_list[k]), j=dst(edge_list[k]); S_max[i,j] > 0 && k ∉ outage_edge_set], 
        oo_P[k]^2 + oo_Q[k]^2 <= S_max[i,j]^2
    )

    # Power in == power out constraint for all considered generators
    @constraint(model, [idx in eachindex(considered), i=considered[idx]],
        oo_p_g[idx] - buses[i].Pd *
        (oo_r[buses[i].zone] * (1.0 + OVERLOAD_FRACTION + max_gen_fraction[buses[i].zone])) == 
        G_sh[i] * oo_V[i]^2 + sum(oo_P[ij_to_k[(i,j)]] for j in neighbors(graph, i) if ij_to_k[(i,j)] ∉ outage_edge_set; init=0.0)
    )
    @constraint(model, [idx in eachindex(considered), i=considered[idx]],
        oo_q_g[idx] - buses[i].Qd *
        (oo_r[buses[i].zone] * (1.0 + OVERLOAD_FRACTION + max_gen_fraction[buses[i].zone])) == 
        -B_sh[i] * oo_V[i]^2 + sum(oo_Q[ij_to_k[(i,j)]] for j in neighbors(graph, i) if ij_to_k[(i,j)] ∉ outage_edge_set; init=0.0)
    )

    # Handle the indices that we haven't yet
    not_considered = setdiff(eachindex(buses), considered)
    @constraint(model, [i in not_considered], 
        -buses[i].Pd *
        (oo_r[buses[i].zone] * (1.0 + OVERLOAD_FRACTION + max_gen_fraction[buses[i].zone])) ==
        G_sh[i] * oo_V[i]^2 + sum(oo_P[ij_to_k[(i,j)]] for j in neighbors(graph, i) if ij_to_k[(i,j)] ∉ outage_edge_set; init=0.0)
    )
    @constraint(model, [i in not_considered],
        -buses[i].Qd *
        (oo_r[buses[i].zone] * (1.0 + OVERLOAD_FRACTION + max_gen_fraction[buses[i].zone]))  ==
        -B_sh[i] * oo_V[i]^2 + sum(oo_Q[ij_to_k[(i,j)]] for j in neighbors(graph, i) if ij_to_k[(i,j)] ∉ outage_edge_set; init=0.0)
    )
end)
end

macro opflow_underload_contingency!()
esc(quote

    # "considered" is the generators that are on in this contingency
    considered = union(selected_indices, ramp_up_gens)
    @variable(model,
        buses[considered[idx]].Pmin <= u_p_g[idx in eachindex(considered)] <= buses[considered[idx]].Pmax,
        start = buses[considered[idx]].start_p
    )
    @variable(model, 
        buses[considered[idx]].Qmin <= u_q_g[idx in eachindex(considered)] <= buses[considered[idx]].Qmax,
        start = buses[considered[idx]].start_q
    )
    
    # == PHYSICS ==

    # P[i,j]: power from i to j, measured at node i
    @variable(model, u_P[k in eachindex(edge_list)], start=0.0)
    @variable(model, u_Q[k in eachindex(edge_list)], start=0.0)

    @variable(model, V_MIN <= u_V[i in eachindex(buses)] <= V_MAX, start=buses[i].start_V)
    @variable(model, u_θ[i in eachindex(buses)], start=buses[i].start_θ)

    # Reference angle
    @constraint(model, u_θ[1] == 0.0)

    # Physics constraints
    @constraint(model, [k in eachindex(edge_list), i=src(edge_list[k]), j=dst(edge_list[k])],
        u_P[k] == -G[i,j] * u_V[i]^2 +
        u_V[i] * u_V[j] * (
            G[i,j] * cos(u_θ[i] - u_θ[j]) + B[i,j] * sin(u_θ[i] - u_θ[j])
        )
    )
    @constraint(model, [k in eachindex(edge_list), i=src(edge_list[k]), j=dst(edge_list[k])],
        u_Q[k] == B[i,j] * u_V[i]^2 +
        u_V[i] * u_V[j] * (
            G[i,j] * sin(u_θ[i] - u_θ[j]) - B[i,j] * cos(u_θ[i] - u_θ[j])
        )
    )

    # Thermal constraints
    @constraint(model, [k in eachindex(edge_list), i=src(edge_list[k]), j=dst(edge_list[k]); S_max[i,j] > 0], 
        u_P[k]^2 + u_Q[k]^2 <= S_max[i,j]^2
    )

    # Power in == power out constraint for all considered generators
    @constraint(model, [idx in eachindex(considered), i=considered[idx]],
        u_p_g[idx] - buses[i].Pd *
        (u_r[buses[i].zone] * (1.0 - UNDERLOAD_FRACTION - max_load_fraction[buses[i].zone])) == 
        G_sh[i] * u_V[i]^2 + sum(u_P[ij_to_k[(i,j)]] for j in neighbors(graph, i); init=0.0)
    )
    @constraint(model, [idx in eachindex(considered), i=considered[idx]],
        u_q_g[idx] - buses[i].Qd *
        (u_r[buses[i].zone] * (1.0 - UNDERLOAD_FRACTION - max_load_fraction[buses[i].zone])) == 
        -B_sh[i] * u_V[i]^2 + sum(u_Q[ij_to_k[(i,j)]] for j in neighbors(graph, i); init=0.0)
    )

    # Handle the indices that we haven't yet
    # Only selected / ramping up generators are considered to produce power because this is a contingency
    not_considered = setdiff(eachindex(buses), considered)
    @constraint(model, [i in not_considered], 
        -buses[i].Pd *
        (u_r[buses[i].zone] * (1.0 - UNDERLOAD_FRACTION - max_load_fraction[buses[i].zone])) ==
        G_sh[i] * u_V[i]^2 + sum(u_P[ij_to_k[(i,j)]] for j in neighbors(graph, i); init=0.0)
    )
    @constraint(model, [i in not_considered],
        -buses[i].Qd *
        (u_r[buses[i].zone] * (1.0 - UNDERLOAD_FRACTION - max_load_fraction[buses[i].zone])) ==
        -B_sh[i] * u_V[i]^2 + sum(u_Q[ij_to_k[(i,j)]] for j in neighbors(graph, i); init=0.0)
    )
end)
end

function optimal_flow_series(inst::UnitCommitmentInstance, selected_indices, r, oo_r, u_r)
    @unpack_struct(UnitCommitmentInstance, inst)

    @assert(must_run_gens ⊆ selected_indices)
    @assert(selected_indices ⊆ union(must_run_gens, disc_on_gens, disc_off_gens))
    @assert(all(buses[i].state == ON || buses[i].state == OFF for i in selected_indices))


    selected_on = filter(i -> buses[i].state == ON, selected_indices)
    selected_off = filter(i -> buses[i].state == OFF, selected_indices)

    model = Model(
        optimizer_with_attributes(
            MadNLP.Optimizer,
            "linear_solver" => solver_config.linear_solver,
            "nlp_scaling" => true,
            "print_level" => solver_config.print_level,
            "max_iter" => solver_config.opflow_max_iter,
            "tol" => solver_config.opflow_tol,
            "acceptable_tol" => solver_config.opflow_tol,
            "barrier" => solver_config.barrier
        )
    )
    set_string_names_on_creation(model, false) # This makes setup slightly faster
    
    # On & selected power generation, real and reactive
    @variable(model,
        buses[selected_on[idx]].effective_Pmin <= p_g[idx in eachindex(selected_on)] <= buses[selected_on[idx]].effective_Pmax,
        start = buses[selected_on[idx]].start_p
    )
    @variable(model, 
        buses[selected_on[idx]].Qmin <= q_g[idx in eachindex(selected_on)] <= buses[selected_on[idx]].Qmax,
        start = buses[selected_on[idx]].start_q
    )

    @variable(model, P[k in eachindex(edge_list)], start=start_Pij[k])
    @variable(model, Q[k in eachindex(edge_list)], start=start_Qij[k])

    @variable(model, V_MIN <= V[i in eachindex(buses)] <= V_MAX, start=buses[i].start_V)
    @variable(model, θ[i in eachindex(buses)], start=buses[i].start_θ)

    # Reference angle
    @constraint(model, θ[1] == 0.0)

    # Physics constraints
    @constraint(model, [k in eachindex(edge_list), i=src(edge_list[k]), j=dst(edge_list[k])],
        P[k] == -G[i,j] * V[i]^2 +
        V[i] * V[j] * (
            G[i,j] * cos(θ[i] - θ[j]) + B[i,j] * sin(θ[i] - θ[j])
        )
    )
    @constraint(model, [k in eachindex(edge_list), i=src(edge_list[k]), j=dst(edge_list[k])],
        Q[k] == B[i,j] * V[i]^2 +
        V[i] * V[j] * (
            G[i,j] * sin(θ[i] - θ[j]) - B[i,j] * cos(θ[i] - θ[j])
        )
    )

    # Thermal constraint
    @constraint(model, [k in eachindex(edge_list), i=src(edge_list[k]), j=dst(edge_list[k]); S_max[i,j] > 0],
        P[k]^2 + Q[k]^2 <= S_max[i,j]^2
    )

    # Power balance constraints for SELECTED ON generators
    @constraint(model, [idx in eachindex(selected_on), i=selected_on[idx]],
        p_g[idx] - buses[i].Pd + r[i] ==
        G_sh[i] * V[i]^2 + sum(P[ij_to_k[(i,j)]] for j in neighbors(graph, i); init=0.0)
    )
    @constraint(model, [idx in eachindex(selected_on), i=selected_on[idx]],
        q_g[idx] - buses[i].Qd ==
        -B_sh[i] * V[i]^2 + sum(Q[ij_to_k[(i,j)]] for j in neighbors(graph, i); init=0.0)
    )

    # Power balance constraints for UNSELECTED ON generators
    # assumed to drop to real=Pmin, reactive=0 for their first period off
    unselected_on = setdiff(disc_on_gens, selected_on)
    @assert(Set(unselected_on) == Set([i for i in eachindex(buses) if i ∉ selected_indices && buses[i].state == ON]))
    @constraint(model, [i in unselected_on],
        buses[i].Pmin - buses[i].Pd + r[i] ==
        G_sh[i] * V[i]^2 + sum(P[ij_to_k[(i,j)]] for j in neighbors(graph, i); init=0.0)
    )
    @constraint(model, [i in unselected_on],
        -buses[i].Qd == 
        -B_sh[i] * V[i]^2 + sum(Q[ij_to_k[(i,j)]] for j in neighbors(graph, i); init=0.0)
    )

    # Power balance constraints for RAMPING generators
    # Different between real and reactive because reactive is not ramp-constrained
    ramp_gens = union(ramp_up_gens, ramp_down_gens)
    @constraint(model, [i in ramp_gens],
        buses[i].start_p - buses[i].Pd + r[i] ==
        G_sh[i] * V[i]^2 + sum(P[ij_to_k[(i,j)]] for j in neighbors(graph, i); init=0.0)
    )
    @constraint(model, [i in ramp_gens],
        -buses[i].Qd == 
        -B_sh[i] * V[i]^2 + sum(Q[ij_to_k[(i,j)]] for j in neighbors(graph, i); init=0.0)
    )

    # The above handled all PRODUCING generators
    # Power balance constraints for NON-PRODUCING generators
    producing = union(selected_on, unselected_on, ramp_gens)
    not_producing = setdiff(eachindex(buses), producing)
    @constraint(model, [i in not_producing],
        -buses[i].Pd + r[i] ==
        G_sh[i] * V[i]^2 + sum(P[ij_to_k[(i,j)]] for j in neighbors(graph, i); init=0.0)
    )
    @constraint(model, [i in not_producing],
        -buses[i].Qd == 
        -B_sh[i] * V[i]^2 + sum(Q[ij_to_k[(i,j)]] for j in neighbors(graph, i); init=0.0)
    )

    # Contingencies
    @opflow_oo_contingency!()
    @opflow_underload_contingency!()

    @objective(model, Min,
        sum(
            buses[selected_on[idx]].coef_a * p_g[idx]^2 + 
            buses[selected_on[idx]].coef_b * p_g[idx] + 
            buses[selected_on[idx]].coef_c
            for idx in eachindex(selected_on); 
            init=0.0
        # Turn-on cost
        ) + sum(
            buses[selected_off[idx]].on_off_cost 
            for idx in eachindex(selected_off); 
            init=0.0
        # Shut-off cost
        ) + sum(
            buses[i].on_off_cost
            for i in setdiff(disc_on_gens, selected_on);
            init=0.0
        )
    )

    optimize!(model)
    is_solved_and_feasible(model) || return UCDiscSol()
    
    sol = UCDiscSol(
        succeeded=is_solved_and_feasible(model),
        cost=objective_value(model),
        selected_indices=selected_indices,
        selected_on=selected_on,
        p_g=value.(p_g),
        q_g=value.(q_g),
        V=value.(V),
        θ=value.(θ),
        Pij=value.(P),
        Qij=value.(Q),
        r = r
    )

    return sol
end

# Rounds a continuous solution to a discrete solution
function round_continuous_solution(inst::UnitCommitmentInstance, cont_sol::UCContSol)
    @unpack_struct(UnitCommitmentInstance, inst)

    r = cont_sol.relaxed_r

    disc_gens = [disc_on_gens; disc_off_gens]
    disc_y = [cont_sol.disc_on_y; cont_sol.disc_off_y]

    @assert(length(disc_gens) == length(disc_y))

    # Sort discretionary generators according to their y-values
    disc_sorted = disc_gens[sortperm(disc_y; rev=true)]
    disc_y_sorted = sort(disc_y; rev=true)

    # Index array is partitioned into must-run, disc on, and disc off
    sorted_indices = [must_run_gens; disc_sorted]

    # Find the first prefix solution that includes all must-run generators
    # as well as disc-on generators that have y = 1
    first_fractional_disc = findfirst(y -> 1.0 - y > solver_config.rounding_tol, disc_y_sorted)
    isnothing(first_fractional_disc) && (first_fractional_disc = length(disc_sorted) + 1)
    start_i = length(must_run_gens) + first_fractional_disc - 1 # -1 because we shouldn't include the first fractional generator
    @assert(0 <= start_i <= length(sorted_indices)) # start_i could be zero since it's the last fully 1 y-value

    # Find where we hit the all-zero portion of sorted_indices
    last_fractional_disc = findlast(y -> y > solver_config.rounding_tol, disc_y_sorted)
    end_i = isnothing(last_fractional_disc) ? start_i : length(must_run_gens) + last_fractional_disc
    @assert(start_i <= end_i <= length(sorted_indices))

    # Capacity and demand
    selected_P_capacity = sum(buses[i].Pmax for i in sorted_indices[1:start_i]; init=0.0) +
                          sum(buses[i].Pmax for i in union(ramp_up_gens, ramp_down_gens); init=0.0) +
                          sum(r)
    total_P_demand = sum(buses[i].Pd * cont_sol.oo_r[buses[i].zone] * (1.0 + OVERLOAD_FRACTION + max_gen_fraction[buses[i].zone]) + min(G_sh[i] * V_MIN^2, G_sh[i] * V_MAX^2) for i in eachindex(buses); init=0.0)

    lo = nothing # Lower bound on where the first feasible solution lies
    for i in start_i:length(sorted_indices)
        # Necessary conditions that are efficient to check
        if selected_P_capacity >= total_P_demand
            lo = i
            break
        end

        if i < length(sorted_indices)
            selected_P_capacity += buses[sorted_indices[i+1]].Pmax # Add capacity for the next iteration
        end
    end

    isnothing(lo) && error("Necessary conditions not met for feasibility in rounding stage")
    (lo <= end_i) || error("Rounding stage: end_i = $(end_i) but lo = $(lo)")
    
    failed_solves = Set() # Indices of selections known to be infeasible

    # First check is rounding all fractional selections up
    
    println("Solving rounding #$(end_i)...")
    solve_time_s = @elapsed this_sol = optimal_flow_series(inst, sorted_indices[1:end_i], r, cont_sol.oo_r, cont_sol.u_r)
    if this_sol.succeeded
        println(" succeeded in $(round(solve_time_s; digits=S_DIGITS))s")
        return this_sol, end_i - start_i # Recall: start_i is the last fully selected generator
    else
        println(" failed in $(round(solve_time_s; digits=S_DIGITS))s")
        push!(failed_solves, end_i)
    end
    

    # Linear scan
    for i in lo:end_i
        i ∈ failed_solves && continue
        println("Solving rounding #", i)
        solve_time_s = @elapsed this_sol = optimal_flow_series(inst, sorted_indices[1:i], r, cont_sol.oo_r, cont_sol.u_r)
        if this_sol.succeeded
            println(" succeeded in $(round(solve_time_s; digits=S_DIGITS))s")
            return this_sol, i - start_i # Return first valid solution
        else
            println(" failed in $(round(solve_time_s; digits=S_DIGITS))s")
        end
    end

    # Would have returned if a feasible solution was found
    error("No feasible discrete solution found")
end

# ============================================================================
# Generator Constraint Functions
# ============================================================================

# Determine which generators are must-run based on minimum runtime and previous commitments.
# If they are sufficiently far from p_min, they are also considered must-run.
function find_must_run_generators(buses::Vector{Bus})
    must_run = Int64[]
    # A generator must be on to be must-run
    # Can be must-run either if runtime not satisfied or if current power is significantly above p_min
    for i in eachindex(buses)
        if buses[i].state == NOT_GENERATOR continue end
        if (buses[i].state == ON) &&
           (buses[i].periods_in_state < buses[i].min_run_periods || 
            buses[i].start_p - buses[i].operational_down > buses[i].Pmin)
            push!(must_run, i)
        end
    end

    return must_run
end

# Determine which generators are can't-start based on maximum starts and previous commitments
function find_cant_start_generators(buses::Vector{Bus}, previous_24_hours_commits)
    cant_start_gens = Int64[]
    for i in eachindex(buses)
        # We only care if the bus is a generator, and is off
        (buses[i].state != OFF) && continue
        # If it was just committed, it's not can't-run
        (previous_24_hours_commits[i, end] == true) && continue
        
        starts = 0
        for j in 1:(PERIODS_PER_DAY - 1)
            # Detects and counts startups
            if previous_24_hours_commits[i, j+1] - previous_24_hours_commits[i, j] == 1
                starts += 1
            end
        end
        if starts >= buses[i].max_daily_starts
            push!(cant_start_gens, i)
        end
    end
    return cant_start_gens
end

# ============================================================================
# Data Processing Functions
# ============================================================================

function bus_shunts(G, B)
    G_sh = vec(sum(G; dims=2)) # Row sums
    B_sh = vec(sum(B; dims=2))
    return G_sh, B_sh
end

function load_network_data(G_filepath, B_filepath, S_filepath)
    G = MatrixMarket.mmread(G_filepath)
    B = MatrixMarket.mmread(B_filepath)
    S_max = MatrixMarket.mmread(S_filepath) ./ BASE_MVA # Normalize to per-unit

    # Nonzero off-diagonal B indices are a superset of nonzero G indices
    node_count = size(B, 1)

    # Build graph based off of nonzero B[i,j] values
    graph = SimpleGraph(node_count)
    for col in 1:size(B, 2)
        for idx in nzrange(B, col)
            row = rowvals(B)[idx]
            row != col && add_edge!(graph, row, col)
        end
    end

    return G, B, S_max, graph
end


function create_instance(G, B, S_max, graph, gen_df, demand_df, batt_df)
    # Init buses to be empty
    num_buses = size(G, 1)
    buses = [ Bus() for _ in 1:num_buses ]

    # Fill in info from generators
    # Input data is in MW, so we use BASE_MVA to convert to per unit
    buses_with_generators = Set() # Used to assert at most 1 generator per bus
    for row in eachrow(gen_df)
        i = Int(row.bus)
        @assert(i ∉ buses_with_generators)
        push!(buses_with_generators, i)

        @assert(row.mBase == BASE_MVA)

        # IMPORTANT: this assumes there is at most 1 generator per bus
        buses[i].coef_a = row.coef_a * BASE_MVA^2 * HOURS_PER_PERIOD
        buses[i].coef_b = row.coef_b * BASE_MVA * HOURS_PER_PERIOD
        buses[i].coef_c = row.coef_c * HOURS_PER_PERIOD
        buses[i].on_off_cost = row.on_cost / 2.0
        buses[i].Pmin = row.Pmin / BASE_MVA
        buses[i].Pmax = row.Pmax / BASE_MVA
        buses[i].Qmin = row.Qmin / BASE_MVA
        buses[i].Qmax = row.Qmax / BASE_MVA
        buses[i].state = buses[i].state == NOT_GENERATOR ? (row.Pg > 0.0 ? ON : OFF) : buses[i].state
        buses[i].periods_in_state = PERIODS_PER_DAY
        buses[i].flat_periods = ceil(Int, row.flat_mins / MINS_PER_PERIOD)
        buses[i].ramp_up_periods = max(1, ceil(Int, row.ramp_mins / MINS_PER_PERIOD))
        buses[i].ramp_down_periods = max(1, ceil(Int, row.off_ramp_mins / MINS_PER_PERIOD))
        buses[i].min_run_periods = ceil(Int, row.min_runtime / MINS_PER_PERIOD)
        buses[i].max_daily_starts = row.max_daily_start
        buses[i].start_p = row.Pg > 0.0 ? clamp(row.Pg, row.Pmin, row.Pmax) / BASE_MVA : 0.0
        buses[i].start_q = row.Pg > 0.0 ? clamp(row.Qg, row.Qmin, row.Qmax) / BASE_MVA : 0.0 # Checking Pg > 0.0 instead of Qg > 0.0 is not a typo
        buses[i].start_V = row.Vg
        buses[i].operational_up = (row.startup_ramp * MINS_PER_PERIOD) / BASE_MVA
        buses[i].operational_down = (row.shutdown_ramp * MINS_PER_PERIOD) / BASE_MVA
    end

    # Fill in general bus information, including demand
    for row in eachrow(demand_df)
        i = Int(row.bus)
        buses[i].Pd = row.Pd / BASE_MVA
        buses[i].Qd = row.Qd / BASE_MVA
        buses[i].zone = row.zone
        buses[i].basekV = row.baseKV

        # Shunt values
        G[i,i] += row.Gs / BASE_MVA
        B[i,i] += row.Bs / BASE_MVA
    end

    # Fill in battery information
    @assert(charge_case ∈ ["C_EMPTY", "C_FULL", "C_HALF"])
    buses_with_batteries = Set() # Used to assert at most 1 battery per bus
    batteries = Int64[]
    for row in eachrow(batt_df)
        i = Int(row.bus_i)
        @assert(i ∉ buses_with_batteries)
        push!(buses_with_batteries, i)
        push!(batteries, i)

        # Currently we assume same base MVA as generators
        # C in per unit periods
        buses[i].r_max = row.PF / BASE_MVA
        buses[i].C = row[charge_case] / (HOURS_PER_PERIOD * BASE_MVA)
        buses[i].C_max = row.C_max / (HOURS_PER_PERIOD * BASE_MVA)
    end

    # Digraph for per-edge variables
    digraph = DiGraph(graph)
    edge_list = collect(edges(digraph))

    ij_edge_map = Dict{Tuple{Int,Int},Graphs.SimpleEdge}()
    ij_to_k = Dict{Tuple{Int,Int},Int}()
    for k in eachindex(edge_list)
        e = edge_list[k]
        ij_to_k[(src(e),dst(e))] = k
        ij_edge_map[(src(e),dst(e))] = e
    end

    outage_edge_set = Set{Int64}()
    for k in eachindex(edge_list)
        i = src(edge_list[k])
        j = dst(edge_list[k])

        # The lines that are out during the outage+overload contingency are those that have a high base voltage and cross between zones
        min(buses[i].basekV, buses[j].basekV) >= HIGH_BASEKV && buses[i].zone != buses[j].zone && push!(outage_edge_set, k)
    end

    # Configure generator classifications
    must_run_gens = find_must_run_generators(buses)
    ramp_down_gens = Int64[]
    ramp_up_gens = Int64[]
    cant_start_gens = Int64[]
    disc_on_gens = filter(i -> i ∉ must_run_gens && buses[i].state == ON, eachindex(buses))
    disc_off_gens = findall(b -> b.state == OFF, buses) # No can't-start generators at the beginning

    # Get shunt values
    # Important that this happens after Gs, Bs values are read from bus.csv and added to G, B matrices
    G_sh, B_sh = bus_shunts(G, B)

    # Find max generator, load in each zone
    num_zones = maximum(buses[i].zone for i in eachindex(buses))
    max_gen_fraction = zeros(num_zones)
    max_load_fraction = zeros(num_zones)
    for z in eachindex(max_gen_fraction) # For each zone
        # Max generator
        max_gen = maximum(buses[i].Pmax for i in eachindex(buses) if buses[i].zone == z)
        total_capacity = sum(buses[i].Pmax for i in eachindex(buses) if buses[i].zone == z; init=0.0)
        @assert(total_capacity > 0.0)
        max_gen_fraction[z] = max_gen / total_capacity

        # Max load
        max_load = maximum(buses[i].Pd for i in eachindex(buses) if buses[i].zone == z)
        total_load = sum(buses[i].Pd for i in eachindex(buses) if buses[i].zone == z; init=0.0)
        @assert(total_load > 0.0)
        max_load_fraction[z] = max_load / total_load
    end

    inst = UnitCommitmentInstance(
        buses = buses,
        batteries = batteries,
        gens = filter(i -> buses[i].state != NOT_GENERATOR, eachindex(buses)),
        must_run_gens = must_run_gens,
        ramp_down_gens = ramp_down_gens,
        ramp_up_gens = ramp_up_gens,
        cant_start_gens = cant_start_gens,
        disc_on_gens = disc_on_gens,
        disc_off_gens = disc_off_gens,
        graph = graph,
        G = G,
        B = B,
        G_sh = G_sh,
        B_sh = B_sh,
        S_max = S_max,
        digraph = digraph,
        edge_list = edge_list,
        ij_edge_map = ij_edge_map,
        ij_to_k = ij_to_k,
        outage_edge_set = outage_edge_set,
        start_Pij = zeros(ne(digraph)),
        start_Qij = zeros(ne(digraph)),
        max_gen_fraction = max_gen_fraction,
        max_load_fraction = max_load_fraction
    )

    inst.zonalIdxs = BattTSD.get_zone_groupings(inst)
    inst.battZonalIdxs = [findall(in(zone), inst.batteries) for zone in inst.zonalIdxs]

    return inst
end

function init_instance_data(gen_fp, demand_fp, G_fp, B_fp, S_fp, batt_fp)
    # Load data frames and sparse matrices, then create instance
    gen_df = CSV.read(gen_fp, DataFrame)
    demand_df = CSV.read(demand_fp, DataFrame)
    batt_df = CSV.read(batt_fp, DataFrame)
    G, B, S_max, graph = load_network_data(G_fp, B_fp, S_fp)
    return create_instance(G, B, S_max, graph, gen_df, demand_df, batt_df)
end

function get_ratios(ratios_fp, inst::UnitCommitmentInstance)
    # Gives the ratio, relative to a base period, that the current demand should be scaled by
    ratios = parse.(Float64, readlines(ratios_fp)) # Important that the file has no trailing newline

    max_period_ratio = maximum(ratios)
    base_total_demand = sum(inst.buses[i].Pd for i in eachindex(inst.buses); init=0.0)
    total_capacity = sum(inst.buses[i].Pmax for i in eachindex(inst.buses); init=0.0)

    ratios .*= total_capacity / (RESERVE_MARGIN * base_total_demand * max_period_ratio)

    return ratios
end

# ============================================================================
# Benchmark Functions
# ============================================================================

function init_forecasts!(inst::UnitCommitmentInstance, ratios::Vector{Float64}; σ, seed, max_lag)
    populate_forecast!(inst, ratios, NUM_PERIODS + LOOKAHEAD_PERIODS)

    seed === nothing || zonal_swing_transform!(inst; σ = σ, seed = seed, ratios = ratios, max_lag = max_lag,
                                               mean_periods = 1:NUM_PERIODS-1)

    for bus in inst.buses
        bus.unseen_Pd = bus.forecast_Pd[LOOKAHEAD_PERIODS+1:end]
        bus.unseen_Qd = bus.forecast_Qd[LOOKAHEAD_PERIODS+1:end]
        bus.forecast_Pd = bus.forecast_Pd[1:LOOKAHEAD_PERIODS]
        bus.forecast_Qd = bus.forecast_Qd[1:LOOKAHEAD_PERIODS]

        bus.Pd = bus.forecast_Pd[1]
        bus.Qd = bus.forecast_Qd[1]
    end
end


function advance_period!(inst::UnitCommitmentInstance)
    for bus in inst.buses
        popfirst!(bus.forecast_Pd)
        popfirst!(bus.forecast_Qd)

        bus.Pd = bus.forecast_Pd[1]
        bus.Qd = bus.forecast_Qd[1]

        # refill end of forecast
        next_Pd = popfirst!(bus.unseen_Pd)
        next_Qd = popfirst!(bus.unseen_Qd)

        push!(bus.forecast_Pd, next_Pd)
        push!(bus.forecast_Qd, next_Qd)

        @assert(length(bus.forecast_Pd) == LOOKAHEAD_PERIODS)
        @assert(length(bus.forecast_Qd) == LOOKAHEAD_PERIODS)
    end
end

function benchmark!(inst::UnitCommitmentInstance, ratios, results_filename; σ, seed, max_lag)
    
    NUM_PERIODS isa Integer || error(
        "num-periods must be a whole number of periods, got $(repr(NUM_PERIODS))"
    )
    NUM_PERIODS >= 1 || error("num-periods must be at least 1, got $(NUM_PERIODS)")

    println("""
        Run configuration
            periods solved       $(NUM_PERIODS)
            lookahead periods    $(LOOKAHEAD_PERIODS)
    """)

    init_forecasts!(inst, ratios; σ = σ, seed = seed, max_lag = max_lag)

    println("Initializing...")
    init_time_s = @elapsed initialize!(inst)
    println("Initialization complete in $(round(init_time_s; digits=S_DIGITS))s\n")

    # Tracks which generators were selected in the past 24 hours
    previous_24_hours_commits = falses(length(inst.buses), PERIODS_PER_DAY)
    for i in eachindex(inst.buses)
        previous_24_hours_commits[i, :] .= inst.buses[i].state == ON
    end

    # Update instance partitions
    # Need inst. prefix here so that the modifications stay
    inst.must_run_gens = find_must_run_generators(inst.buses)
    inst.disc_on_gens = findall(
        i -> inst.buses[i].state == ON && i ∉ inst.must_run_gens,
        eachindex(inst.buses)
    )
    # Now must_run and disc_on are updated
    inst.cant_start_gens = find_cant_start_generators(inst.buses, previous_24_hours_commits)
    inst.disc_off_gens = findall(
        i -> inst.buses[i].state == OFF && i ∉ inst.cant_start_gens,
        eachindex(inst.buses)
    )

    @assert(
        all(inst.buses[i].state == ON || inst.buses[i].state == OFF for i in inst.gens)
    )
    @assert(
        all(inst.buses[i].state == NOT_GENERATOR for i in setdiff(eachindex(inst.buses), inst.gens))
    )
    @assert(
        Set(union(
            inst.must_run_gens, inst.ramp_down_gens, inst.ramp_up_gens, 
            inst.cant_start_gens, inst.disc_on_gens, inst.disc_off_gens
        )) == Set(inst.gens)
    )

    results = DataFrame(
        period = Int[],
        solved = Bool[],
        cont_obj = Float64[],
        cont_cost = Float64[],
        disc_cost = Float64[], # Discrete cost = discrete objective value
        rounded = Int[], # Number of selection variables that were rounded
        total_Pd = Float64[], 
        targ = Float64[], # Battery fleet target, MW
        total_gen = Int[],
        must_run = Int[],
        disc_on = Int[],
        ramp_up = Int[],
        ramp_down = Int[],
        disc_off = Int[],
        cant_start = Int[],
        cuc_time_s = Float64[],
        rcs_time_s = Float64[],
        total_time_s = Float64[]
    )

    # Create the output directory if it does not exist
    results_dir = dirname(results_filename)
    isempty(results_dir) || mkpath(results_dir)

    batt_state_log = zeros(Float64, NUM_PERIODS - 1, length(inst.batteries))

    start_time = time()
    for period in 2:NUM_PERIODS
        println("=================================================================")
        println("Solving period $(period)...")

        for bus in inst.buses
            bus.effective_Pmin = max(bus.Pmin, bus.start_p - bus.operational_down)
            bus.effective_Pmax = min(bus.Pmax, bus.start_p + bus.operational_up)
        end

        # Solve continuous, then discrete
        cont_time = @elapsed cont_sol = continuous_unit_commitment(inst)
        cont_sol.succeeded || error("Continuous relaxation infeasibility at period $(period).")

        println("Continuous relaxation solved in $(cont_time)")
            
        rcs_time_s = @elapsed disc_sol, num_rounded = round_continuous_solution(inst, cont_sol)
        disc_sol.succeeded || error("Failed to recover discrete solution at period $(period).")
        println("Discrete solution recovered in $(round(rcs_time_s; digits=S_DIGITS))s")

        total_Pd = sum(bus.Pd for bus in inst.buses; init=0.0) * BASE_MVA
        advance_period!(inst)

        # Update starting values
        # Some of these may be overwritten by update_generator_states!()
        # p_g is only defined for selected_on
        for (idx, i) in enumerate(disc_sol.selected_on)
            inst.buses[i].start_p = disc_sol.p_g[idx]
            inst.buses[i].start_q = disc_sol.q_g[idx]
        end

        # Buswise physics
        for i in eachindex(inst.buses)
            inst.buses[i].start_V = disc_sol.V[i]
            inst.buses[i].start_θ = disc_sol.θ[i]
        end

        # Edgewise physics
        for k in eachindex(inst.edge_list)
            inst.start_Pij[k] = disc_sol.Pij[k]
            inst.start_Qij[k] = disc_sol.Qij[k]
        end

        end_time = time()
        println("Period $(period) solved in $(round(end_time - start_time; digits=S_DIGITS))s\n")

        batt_state_log[period-1, :] .= view(disc_sol.r, inst.batteries)

        # Update results
        push!(results, (
            period = period,
            solved = cont_sol.succeeded && disc_sol.succeeded,
            cont_obj = cont_sol.obj_val,
            cont_cost = cont_sol.cost,
            disc_cost = disc_sol.cost,
            rounded = num_rounded,
            total_Pd = total_Pd,
            targ = sum(cont_sol.targs) * BASE_MVA,
            total_gen = length(inst.gens),
            must_run = length(inst.must_run_gens),
            disc_on = length(inst.disc_on_gens),
            ramp_up = length(inst.ramp_up_gens),
            ramp_down = length(inst.ramp_down_gens),
            disc_off = length(inst.disc_off_gens),
            cant_start = length(inst.cant_start_gens),
            cuc_time_s = cont_time,
            rcs_time_s = rcs_time_s,
            total_time_s = end_time - start_time
        ))

        # Save partial results
        partial_results = copy(results)
        for (idx, i) in enumerate(inst.batteries)
            partial_results[!, "batt_$(i)"] = batt_state_log[1:nrow(partial_results), idx]
        end
        isempty(results_dir) || mkpath(results_dir)
        CSV.write(results_filename, partial_results)

        start_time = time()

        previous_24_hours_commits[:, 1:end-1] = previous_24_hours_commits[:, 2:end]
        for i in eachindex(inst.buses)
            previous_24_hours_commits[i, end] = i ∈ disc_sol.selected_indices || 
                                                inst.buses[i].state == RAMPING_UP # Ramping up generators are selected, but have no associated y variable
        end

        # == GENERATOR STATES & INDEX PARTITIONS ==

        update_generator_state!(inst, disc_sol.selected_indices, previous_24_hours_commits)
        update_battery_state!(inst, disc_sol.r)
        
        combined_parts = union(inst.must_run_gens, inst.ramp_down_gens, inst.ramp_up_gens, 
                               inst.cant_start_gens, inst.disc_on_gens, inst.disc_off_gens)
        @assert(Set(combined_parts) == Set(inst.gens))
        @assert(
            length(inst.must_run_gens) + length(inst.ramp_down_gens) + length(inst.ramp_up_gens) +
            length(inst.cant_start_gens) + length(inst.disc_on_gens) + length(inst.disc_off_gens) ==
            length(union(inst.must_run_gens, inst.ramp_down_gens, inst.ramp_up_gens, 
            inst.cant_start_gens, inst.disc_on_gens, inst.disc_off_gens))
        ) 
    end

    # Save results
    for (idx, i) in enumerate(inst.batteries)
        results[!, "batt_$(i)"] = batt_state_log[:, idx]
    end
    isempty(results_dir) || mkpath(results_dir)
    CSV.write(results_filename, results)
end

# ============================================================================
# Command Line Interface
# ============================================================================

# Global Julia flag: set number of threads with -t
function parse_commandline()
    s = ArgParseSettings()
    @add_arg_table! s begin
        "--yaml", "-y"
            help = "Filepath to YAML config"
            arg_type = String
            default = "config.yaml"
    end
    return parse_args(s)
end

function assign_globals!(yaml_args)
    global MINS_PER_PERIOD = get(yaml_args, "mins-per-period", 15)
    60 % MINS_PER_PERIOD == 0 || error("mins-per-period must divide 60")
    global HOURS_PER_PERIOD = 1 / (60 ÷ MINS_PER_PERIOD) # Must be an Int
    global PERIODS_PER_DAY = 24 * (60 ÷ MINS_PER_PERIOD) # Must be an Int

    global LOOKAHEAD_PERIODS = get(yaml_args, "lookahead-periods", 48)
    global NUM_PERIODS = get(yaml_args, "num-periods", 48)

    global γ = get(yaml_args, "gamma", 1.0)

    global HIGH_BASEKV = get(yaml_args, "high-basekv", 345)

    global charge_case = get(yaml_args, "charge-case", "C_FULL")

    global OVERLOAD_FRACTION = get(yaml_args, "overload-fraction", 0.05)
    global UNDERLOAD_FRACTION = get(yaml_args, "underload-fraction", 0.02)
end

function init_solver_config!(inst::UnitCommitmentInstance, yaml_args)
    inst.solver_config.max_wall_time = get(yaml_args, "max-wall-time", MINS_PER_PERIOD * 60.0) # In seconds
    inst.solver_config.cuc_max_iter = get(yaml_args, "cuc-max-iter", 100_000)
    inst.solver_config.opflow_max_iter = get(yaml_args, "opflow-max-iter", 100_000)

    inst.solver_config.cuc_tol = get(yaml_args, "cuc-tol", 1e-3)
    inst.solver_config.opflow_tol = get(yaml_args, "opflow-tol", inst.solver_config.cuc_tol)
    inst.solver_config.rounding_tol = get(yaml_args, "rounding-tol", inst.solver_config.cuc_tol)

    s_linear_solver = lowercase(get(yaml_args, "linear-solver", "mumps"))
    if s_linear_solver ∈ ["ma27", "ma57", "ma77", "ma86", "ma97"]
        if HSL.LIBHSL_isfunctional()
            println("LIBHSL functional.")
        else
            error("LIBHSL not functional.")
        end
    end
    inst.solver_config.linear_solver = if s_linear_solver == "mumps"
        MadNLP.MumpsSolver
    elseif s_linear_solver == "lapack"
        MadNLP.LapackCPUSolver
    elseif s_linear_solver == "ma27"
        MadNLPHSL.Ma27Solver
    elseif s_linear_solver == "ma57"
        MadNLPHSL.Ma57Solver
    elseif s_linear_solver == "ma77"
        MadNLPHSL.Ma77Solver
    elseif s_linear_solver == "ma86"
        @warn "HSL's MA86 is not deterministic, and therefore not recommended."
        MadNLPHSL.Ma86Solver
    elseif s_linear_solver == "ma97"
        MadNLPHSL.Ma97Solver
    else
        error("Linear solver '$(s_linear_solver)' is not available.\nAvailable: {MUMPS, LAPACK, MA27, MA57, MA77, MA86, MA97}")
    end

    s_barrier = lowercase(get(yaml_args, "barrier", "qfu"))
    inst.solver_config.barrier = if s_barrier == "qfu"
        MadNLP.QualityFunctionUpdate()
    elseif s_barrier == "loqo"
        MadNLP.LOQOUpdate()
    elseif s_barrier == "monotone"
        MadNLP.MonotoneUpdate()
    else
        error("Barrier method '$(s_barrier)' is not available.\nAvailable: {QFU, LOQO, MONOTONE}")
    end

    s_print_level = lowercase(get(yaml_args, "print-level", "warn"))
    inst.solver_config.print_level = if s_print_level == "warn"
        MadNLP.WARN
    elseif s_print_level == "error"
        MadNLP.ERROR
    elseif s_print_level == "info"
        MadNLP.INFO
    else
        error("Print level '$(s_print_level)' is not available.\nAvailable: {ERROR, WARN, INFO}")
    end
end

function load_optional_packages!(yaml_args)
    linear_solver = lowercase(get(yaml_args, "linear-solver", "mumps"))

    if linear_solver ∈ ["ma27", "ma57", "ma77", "ma86", "ma97"]
        @eval import HSL
        @eval import MadNLPHSL
    end
end

# ============================================================================
# Main Entry Point
# ============================================================================

function main(yaml_args)
    assign_globals!(yaml_args)

    println("Loading data...")

    dir = yaml_args["dir"]
    inst = init_instance_data(
        abspath(joinpath(dir, yaml_args["gen-file"])), 
        abspath(joinpath(dir, yaml_args["bus-file"])),
        abspath(joinpath(dir, yaml_args["G-file"])),
        abspath(joinpath(dir, yaml_args["B-file"])),
        abspath(joinpath(dir, yaml_args["S_max-file"])),
        abspath(joinpath(dir, yaml_args["batt-file"]))
    )
    ratios = get_ratios(abspath(yaml_args["ratios-file"]), inst)

    σ = get(yaml_args, "sigma", DEFAULT_DEMAND_SIGMA)
    seed = get(yaml_args, "seed", DEFAULT_DEMAND_SEED)
    max_lag_mins = get(yaml_args, "max-lag-mins", DEFAULT_DEMAND_MAX_LAG_MINS)
    max_lag_mins % MINS_PER_PERIOD == 0 || error("max-lag-mins ($(max_lag_mins)) must be a multiple of mins-per-period ($(MINS_PER_PERIOD))")
    println(seed === nothing ? "System demand: no zonal spread, no lag" :
            "Zonal demand: seed $(seed), sigma $(σ), max lag $(max_lag_mins) min")

    println("Loaded $(length(inst.buses)) buses")

    # Important that this is called after assign_globals!()
    init_solver_config!(inst, yaml_args)

    benchmark_time_s = @elapsed benchmark!(inst, ratios, get(yaml_args, "output-file", "results.csv");
        σ = σ, seed = seed, max_lag = max_lag_mins ÷ MINS_PER_PERIOD)
    println("Benchmark complete in $(round(benchmark_time_s; digits=S_DIGITS))s")
end

# Run if called as script
if abspath(PROGRAM_FILE) == @__FILE__
    args = parse_commandline()
    yaml_args = YAML.load_file(abspath(args["yaml"]))

    load_optional_packages!(yaml_args)

    Base.invokelatest(main, yaml_args) # Needed in case new packages (e.g. HSL) were just loaded
end
