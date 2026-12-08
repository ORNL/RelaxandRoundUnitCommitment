using Pkg, InteractiveUtils, MadNLP, JuMP, CSV, YAML, DataFrames, ArgParse, Statistics, MatrixMarket, Graphs, SparseArrays, JACC

# Parallelization configuration
JACC.set_backend("threads")
JACC.@init_backend

const NUM_THREADS = Base.Threads.nthreads()
const S_DIGITS = 3 # When printing timing information in seconds, how many digits?

# These are reassigned in assign_globals based on inputs from the YAML file
MINS_PER_PERIOD = nothing
PERIODS_PER_HOUR = nothing
HOURS_PER_PERIOD = nothing
PERIODS_PER_DAY = nothing # Must be an Int
DAYS_PER_WINDOW = nothing
PERIODS_PER_WINDOW = nothing # Must be an Int

γ = nothing # Time-coupling penalty

# All quantities are in per-unit
const BASE_MVA = 100.0 # Base unit for power

const V_MIN = 0.9
const V_MAX = 1.1
HIGH_BASEKV = nothing # basekV >= to this is eligible for a line outage in a contingency

const RESERVE_MARGIN = 2.0
OVERLOAD_FRACTION = nothing
UNDERLOAD_FRACTION = nothing

# Macro for automating boilerplate code of the form
# field_a = struct_instance.field_a
# field_b = struct_instance.field_b
# ...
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

@enum Solver RRUC GUROBI

@enum GeneratorState OFF RAMPING_UP ON RAMPING_DOWN NOT_GENERATOR

@kwdef mutable struct SolverConfig
    solver::Solver = RRUC

    max_wall_time::Float64 = MINS_PER_PERIOD * 60.0
    cuc_max_iter::Int64 = 100000
    opflow_max_iter::Int64 = 100000

    cuc_tol::Float64 = 1e-3           # Solver tolerance
    opflow_tol::Float64 = 1e-3        # Opflow solver tolerance
    rounding_tol::Float64 = 1e-3      # Tolerance for the rounding stage
    grb_tol::Float64 = 1e-3           # Gurobi MIP solver tolerance
    grb_print::Bool = false

    linear_solver = MadNLP.MumpsSolver
    barrier = MadNLP.QualityFunctionUpdate()
    print_level = MadNLP.WARN
    grb_env = nothing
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

    Pd::Float64 = 0.0 # Real power demand
    Qd::Float64 = 0.0 # Reactive power demand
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
end

@kwdef mutable struct UnitCommitmentInstance
    solver_config::SolverConfig = SolverConfig()

    buses::Vector{Bus} = Bus[]
    gens::Vector{Int64} = Int64[]
   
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

    current_ratio::Float64 = 0.0
    max_ratio_in_window::Float64 = 0.0
    min_ratio_in_window::Float64 = 0.0

    max_gen_fraction::Vector{Float64} = Float64[]
    max_load_fraction::Vector{Float64} = Float64[]
end

@kwdef mutable struct UCContSol
    succeeded::Bool = false
    optimal::Bool = false
    obj_val::Float64 = Inf
    cost::Float64 = Inf

    disc_on_y::Vector{Float64} = Float64[]
    disc_off_y::Vector{Float64} = Float64[]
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

                # Move between parts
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

                # Moving into either must_run_gens or disc_on_gens
                # will be handled by find_must_run_generators()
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

                # Move between parts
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

                # Moving into either cant_start_gens or disc_off_gens
                # will be handled by find_cant_start_generators()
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
    # Now cant_start and disc_off are updated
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

    # Power in == power out constraints, for different types of buses

    # All generators
    @constraint(model, [idx in eachindex(gens), i=gens[idx]], # idx is local, i is global
        y[idx] * p_g[idx] - buses[i].Pd ==
        G_sh[i] * V[i]^2 + sum(P[ij_to_k[(i,j)]] for j in neighbors(graph, i); init=0.0)
    )
    @constraint(model, [idx in eachindex(gens), i=gens[idx]],
        y[idx] * q_g[idx] - buses[i].Qd ==
        -B_sh[i] * V[i]^2 + sum(Q[ij_to_k[(i,j)]] for j in neighbors(graph, i); init=0.0)
    )

    # Handle the indices that aren't producing
    not_producing = setdiff(eachindex(buses), gens)
    @constraint(model, [i in not_producing],
        -buses[i].Pd ==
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
    reserve_multiplier = max_ratio_in_window / current_ratio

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
        (reserve_multiplier * (1.0 + OVERLOAD_FRACTION + max_gen_fraction[buses[i].zone])) == 
        G_sh[i] * oo_V[i]^2 + sum(oo_P[ij_to_k[(i,j)]] for j in neighbors(graph, i) if ij_to_k[(i,j)] ∉ outage_edge_set; init=0.0)
    )
    @constraint(model, [idx in eachindex(gens), i=gens[idx]],
        y[idx] * oo_q_g[idx] - buses[i].Qd * 
        (reserve_multiplier * (1.0 + OVERLOAD_FRACTION + max_gen_fraction[buses[i].zone])) == 
        -B_sh[i] * oo_V[i]^2 + sum(oo_Q[ij_to_k[(i,j)]] for j in neighbors(graph, i) if ij_to_k[(i,j)] ∉ outage_edge_set; init=0.0)
    )

    # Handle the indices that aren't producing
    not_producing = setdiff(eachindex(buses), gens)
    @constraint(model, [i in not_producing], 
        -buses[i].Pd * 
        (reserve_multiplier * (1.0 + OVERLOAD_FRACTION + max_gen_fraction[buses[i].zone])) ==
        G_sh[i] * oo_V[i]^2 + sum(oo_P[ij_to_k[(i,j)]] for j in neighbors(graph, i) if ij_to_k[(i,j)] ∉ outage_edge_set; init=0.0)
    )
    @constraint(model, [i in not_producing],
        -buses[i].Qd * 
        (reserve_multiplier * (1.0 + OVERLOAD_FRACTION + max_gen_fraction[buses[i].zone])) ==
        -B_sh[i] * oo_V[i]^2 + sum(oo_Q[ij_to_k[(i,j)]] for j in neighbors(graph, i) if ij_to_k[(i,j)] ∉ outage_edge_set; init=0.0)
    )
end)
end

macro add_underload_contingency_init!()
esc(quote
    underload_multiplier = min_ratio_in_window / current_ratio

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
        (underload_multiplier * (1.0 - UNDERLOAD_FRACTION - max_load_fraction[buses[i].zone])) ==
        G_sh[i] * u_V[i]^2 + sum(u_P[ij_to_k[(i,j)]] for j in neighbors(graph, i); init=0.0)
    )
    @constraint(model, [idx in eachindex(gens), i=gens[idx]],
        y[idx] * u_q_g[idx] - buses[i].Qd * 
        (underload_multiplier * (1.0 - UNDERLOAD_FRACTION - max_load_fraction[buses[i].zone])) ==
        -B_sh[i] * u_V[i]^2 + sum(u_Q[ij_to_k[(i,j)]] for j in neighbors(graph, i); init=0.0)
    )

    # Handle the indices that aren't producing
    not_producing = setdiff(eachindex(buses), gens)
    @constraint(model, [i in not_producing], 
        -buses[i].Pd * 
        (underload_multiplier * (1.0 - UNDERLOAD_FRACTION - max_load_fraction[buses[i].zone])) ==
        G_sh[i] * u_V[i]^2 + sum(u_P[ij_to_k[(i,j)]] for j in neighbors(graph, i); init=0.0)
    )
    @constraint(model, [i in not_producing],
        -buses[i].Qd * 
        (underload_multiplier * (1.0 - UNDERLOAD_FRACTION - max_load_fraction[buses[i].zone])) ==
        -B_sh[i] * u_V[i]^2 + sum(u_Q[ij_to_k[(i,j)]] for j in neighbors(graph, i); init=0.0)
    )
end)
end

function initialize!(inst::UnitCommitmentInstance)
    @unpack_struct(UnitCommitmentInstance, inst) # Allows referencing the fields without inst. prefix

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

    optimal_flow_init!(inst, gens_sorted[1:last_fractional])
end

macro opflow_oo_contingency_init!()
esc(quote
    reserve_multiplier = max_ratio_in_window / current_ratio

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
        (reserve_multiplier * (1.0 + OVERLOAD_FRACTION + max_gen_fraction[buses[i].zone])) == 
        G_sh[i] * oo_V[i]^2 + sum(oo_P[ij_to_k[(i,j)]] for j in neighbors(graph, i) if ij_to_k[(i,j)] ∉ outage_edge_set; init=0.0)
    )
    @constraint(model, [idx in eachindex(selected_indices), i=selected_indices[idx]],
        oo_q_g[idx] - buses[i].Qd * 
        (reserve_multiplier * (1.0 + OVERLOAD_FRACTION + max_gen_fraction[buses[i].zone])) == 
        -B_sh[i] * oo_V[i]^2 + sum(oo_Q[ij_to_k[(i,j)]] for j in neighbors(graph, i) if ij_to_k[(i,j)] ∉ outage_edge_set; init=0.0)
    )

    # Handle the indices that we haven't yet
    not_considered = setdiff(eachindex(buses), selected_indices)
    @constraint(model, [i in not_considered], 
        -buses[i].Pd * 
        (reserve_multiplier * (1.0 + OVERLOAD_FRACTION + max_gen_fraction[buses[i].zone])) ==
        G_sh[i] * oo_V[i]^2 + sum(oo_P[ij_to_k[(i,j)]] for j in neighbors(graph, i) if ij_to_k[(i,j)] ∉ outage_edge_set; init=0.0)
    )
    @constraint(model, [i in not_considered],
        -buses[i].Qd * 
        (reserve_multiplier * (1.0 + OVERLOAD_FRACTION + max_gen_fraction[buses[i].zone])) ==
        -B_sh[i] * oo_V[i]^2 + sum(oo_Q[ij_to_k[(i,j)]] for j in neighbors(graph, i) if ij_to_k[(i,j)] ∉ outage_edge_set; init=0.0)
    )
end)
end

macro opflow_underload_contingency_init!()
esc(quote
    underload_multiplier = min_ratio_in_window / current_ratio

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
        (underload_multiplier * (1.0 - UNDERLOAD_FRACTION - max_load_fraction[buses[i].zone])) == 
        G_sh[i] * u_V[i]^2 + sum(u_P[ij_to_k[(i,j)]] for j in neighbors(graph, i); init=0.0)
    )
    @constraint(model, [idx in eachindex(selected_indices), i=selected_indices[idx]],
        u_q_g[idx] - buses[i].Qd * 
        (underload_multiplier * (1.0 - UNDERLOAD_FRACTION - max_load_fraction[buses[i].zone])) == 
        -B_sh[i] * u_V[i]^2 + sum(u_Q[ij_to_k[(i,j)]] for j in neighbors(graph, i); init=0.0)
    )

    # Handle the indices that we haven't yet
    # Only selected generators are considered to produce power because this is a contingency
    not_considered = setdiff(eachindex(buses), selected_indices)
    @constraint(model, [i in not_considered], 
        -buses[i].Pd * 
        (underload_multiplier * (1.0 - UNDERLOAD_FRACTION - max_load_fraction[buses[i].zone])) ==
        G_sh[i] * u_V[i]^2 + sum(u_P[ij_to_k[(i,j)]] for j in neighbors(graph, i); init=0.0)
    )
    @constraint(model, [i in not_considered],
        -buses[i].Qd * 
        (underload_multiplier * (1.0 - UNDERLOAD_FRACTION - max_load_fraction[buses[i].zone])) ==
        -B_sh[i] * u_V[i]^2 + sum(u_Q[ij_to_k[(i,j)]] for j in neighbors(graph, i); init=0.0)
    )
end)
end

function optimal_flow_init!(inst::UnitCommitmentInstance, selected_indices)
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
        p_g[idx] - buses[i].Pd ==
        G_sh[i] * V[i]^2 + sum(P[ij_to_k[(i,j)]] for j in neighbors(graph, i); init=0.0)
    )
    @constraint(model, [idx in eachindex(selected_indices), i=selected_indices[idx]],
        q_g[idx] - buses[i].Qd ==
        -B_sh[i] * V[i]^2 + sum(Q[ij_to_k[(i,j)]] for j in neighbors(graph, i); init=0.0)
    )

    # Power balance constraints for unselected buses
    not_selected = setdiff(eachindex(buses), selected_indices)
    @constraint(model, [i in not_selected],
        -buses[i].Pd == 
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

    # Must-run generators
    @constraint(model, [idx in eachindex(must_run_gens), i=must_run_gens[idx]], # idx is local, i is global
        p_g_must[idx] - buses[i].Pd ==
        G_sh[i] * V[i]^2 + sum(P[ij_to_k[(i,j)]] for j in neighbors(graph, i); init=0.0)
    )
    @constraint(model, [idx in eachindex(must_run_gens), i=must_run_gens[idx]],
        q_g_must[idx] - buses[i].Qd ==
        -B_sh[i] * V[i]^2 + sum(Q[ij_to_k[(i,j)]] for j in neighbors(graph, i); init=0.0)
    )

    # Discretionary on generators
    @constraint(model, [idx in eachindex(disc_on_gens), i=disc_on_gens[idx]], # idx is local, i is global
        v[idx] * p_g_disc[idx] + (1.0 - v[idx]) * buses[i].Pmin - buses[i].Pd ==
        G_sh[i] * V[i]^2 + sum(P[ij_to_k[(i,j)]] for j in neighbors(graph, i); init=0.0)
    )
    @constraint(model, [idx in eachindex(disc_on_gens), i=disc_on_gens[idx]],
        v[idx] * q_g_disc[idx] - buses[i].Qd ==
        -B_sh[i] * V[i]^2 + sum(Q[ij_to_k[(i,j)]] for j in neighbors(graph, i); init=0.0)
    )

    # Ramping
    ramp_gens = union(ramp_up_gens, ramp_down_gens)
    @constraint(model, [idx in eachindex(ramp_gens), i=ramp_gens[idx]],
        buses[i].start_p - buses[i].Pd ==
        G_sh[i] * V[i]^2 + sum(P[ij_to_k[(i,j)]] for j in neighbors(graph, i); init=0.0)
    )
    @constraint(model, [idx in eachindex(ramp_gens), i=ramp_gens[idx]],
        -buses[i].Qd ==
        -B_sh[i] * V[i]^2 + sum(Q[ij_to_k[(i,j)]] for j in neighbors(graph, i); init=0.0)
    )

    # Handle the indices we haven't yet
    handled = union(must_run_gens, disc_on_gens, ramp_gens)
    not_handled = setdiff(eachindex(buses), handled)
    @constraint(model, [i in not_handled],
        -buses[i].Pd ==
        G_sh[i] * V[i]^2 + sum(P[ij_to_k[(i,j)]] for j in neighbors(graph, i); init=0.0)
    )
    @constraint(model, [i in not_handled],
        -buses[i].Qd ==
        -B_sh[i] * V[i]^2 + sum(Q[ij_to_k[(i,j)]] for j in neighbors(graph, i); init=0.0)
    )
end)
end

# Constructs the outage + overload (oo) instance
macro add_oo_contingency!()
esc(quote
    reserve_multiplier = max_ratio_in_window / current_ratio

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

    @constraint(model, [idx in eachindex(fully_available), i=fully_available[idx]],
        oo_p_g_fa[idx] - buses[i].Pd * 
        (reserve_multiplier * (1.0 + OVERLOAD_FRACTION + max_gen_fraction[buses[i].zone])) == 
        G_sh[i] * oo_V[i]^2 + sum(oo_P[ij_to_k[(i,j)]] for j in neighbors(graph, i) if ij_to_k[(i,j)] ∉ outage_edge_set; init=0.0)
    )
    @constraint(model, [idx in eachindex(fully_available), i=fully_available[idx]],
        oo_q_g_fa[idx] - buses[i].Qd * 
        (reserve_multiplier * (1.0 + OVERLOAD_FRACTION + max_gen_fraction[buses[i].zone])) == 
        -B_sh[i] * oo_V[i]^2 + sum(oo_Q[ij_to_k[(i,j)]] for j in neighbors(graph, i) if ij_to_k[(i,j)] ∉ outage_edge_set; init=0.0)
    )

    # Discretionary on generators
    @constraint(model, [idx in eachindex(disc_on_gens), i=disc_on_gens[idx]], # idx is local, i is global
        v[idx] * oo_p_g_disc_on[idx] - buses[i].Pd * 
        (reserve_multiplier * (1.0 + OVERLOAD_FRACTION + max_gen_fraction[buses[i].zone])) ==
        G_sh[i] * oo_V[i]^2 + sum(oo_P[ij_to_k[(i,j)]] for j in neighbors(graph, i) if ij_to_k[(i,j)] ∉ outage_edge_set; init=0.0)
    )
    @constraint(model, [idx in eachindex(disc_on_gens), i=disc_on_gens[idx]],
        v[idx] * oo_q_g_disc_on[idx] - buses[i].Qd * 
        (reserve_multiplier * (1.0 + OVERLOAD_FRACTION + max_gen_fraction[buses[i].zone])) == 
        -B_sh[i] * oo_V[i]^2 + sum(oo_Q[ij_to_k[(i,j)]] for j in neighbors(graph, i) if ij_to_k[(i,j)] ∉ outage_edge_set; init=0.0)
    )

    # Discretionary off generators
    @constraint(model, [idx in eachindex(disc_off_gens), i=disc_off_gens[idx]], # idx is local, i is global
        w[idx] * oo_p_g_disc_off[idx] - buses[i].Pd * 
        (reserve_multiplier * (1.0 + OVERLOAD_FRACTION + max_gen_fraction[buses[i].zone])) ==
        G_sh[i] * oo_V[i]^2 + sum(oo_P[ij_to_k[(i,j)]] for j in neighbors(graph, i) if ij_to_k[(i,j)] ∉ outage_edge_set; init=0.0)
    )
    @constraint(model, [idx in eachindex(disc_off_gens), i=disc_off_gens[idx]],
        w[idx] * oo_q_g_disc_off[idx] - buses[i].Qd * 
        (reserve_multiplier * (1.0 + OVERLOAD_FRACTION + max_gen_fraction[buses[i].zone])) == 
        -B_sh[i] * oo_V[i]^2 + sum(oo_Q[ij_to_k[(i,j)]] for j in neighbors(graph, i) if ij_to_k[(i,j)] ∉ outage_edge_set; init=0.0)
    )

    # Handle the indices that we haven't yet
    handled = union(fully_available, disc_on_gens, disc_off_gens)
    not_handled = setdiff(eachindex(buses), handled)
    @constraint(model, [i in not_handled], 
        -buses[i].Pd * 
        (reserve_multiplier * (1.0 + OVERLOAD_FRACTION + max_gen_fraction[buses[i].zone])) ==
        G_sh[i] * oo_V[i]^2 + sum(oo_P[ij_to_k[(i,j)]] for j in neighbors(graph, i) if ij_to_k[(i,j)] ∉ outage_edge_set; init=0.0)
    )
    @constraint(model, [i in not_handled],
        -buses[i].Qd * 
        (reserve_multiplier * (1.0 + OVERLOAD_FRACTION + max_gen_fraction[buses[i].zone])) ==
        -B_sh[i] * oo_V[i]^2 + sum(oo_Q[ij_to_k[(i,j)]] for j in neighbors(graph, i) if ij_to_k[(i,j)] ∉ outage_edge_set; init=0.0)
    )
end)
end

macro add_underload_contingency!()
esc(quote
    underload_multiplier = min_ratio_in_window / current_ratio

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

    @constraint(model, [idx in eachindex(fully_available), i=fully_available[idx]], # idx is local, i is global
        u_p_g_fa[idx] - buses[i].Pd * 
        (underload_multiplier * (1.0 - UNDERLOAD_FRACTION - max_load_fraction[buses[i].zone])) ==
        G_sh[i] * u_V[i]^2 + sum(u_P[ij_to_k[(i,j)]] for j in neighbors(graph, i); init=0.0)
    )
    @constraint(model, [idx in eachindex(fully_available), i=fully_available[idx]],
        u_q_g_fa[idx] - buses[i].Qd * 
        (underload_multiplier * (1.0 - UNDERLOAD_FRACTION - max_load_fraction[buses[i].zone])) ==
        -B_sh[i] * u_V[i]^2 + sum(u_Q[ij_to_k[(i,j)]] for j in neighbors(graph, i); init=0.0)
    )

    # Discretionary on generators
    @constraint(model, [idx in eachindex(disc_on_gens), i=disc_on_gens[idx]], # idx is local, i is global
        v[idx] * u_p_g_disc_on[idx] - buses[i].Pd * 
        (underload_multiplier * (1.0 - UNDERLOAD_FRACTION - max_load_fraction[buses[i].zone])) ==
        G_sh[i] * u_V[i]^2 + sum(u_P[ij_to_k[(i,j)]] for j in neighbors(graph, i); init=0.0)
    )
    @constraint(model, [idx in eachindex(disc_on_gens), i=disc_on_gens[idx]],
        v[idx] * u_q_g_disc_on[idx] - buses[i].Qd * 
        (underload_multiplier * (1.0 - UNDERLOAD_FRACTION - max_load_fraction[buses[i].zone])) == 
        -B_sh[i] * u_V[i]^2 + sum(u_Q[ij_to_k[(i,j)]] for j in neighbors(graph, i); init=0.0)
    )

    # Discretionary off generators
    @constraint(model, [idx in eachindex(disc_off_gens), i=disc_off_gens[idx]], # idx is local, i is global
        w[idx] * u_p_g_disc_off[idx] - buses[i].Pd * 
        (underload_multiplier * (1.0 - UNDERLOAD_FRACTION - max_load_fraction[buses[i].zone])) ==
        G_sh[i] * u_V[i]^2 + sum(u_P[ij_to_k[(i,j)]] for j in neighbors(graph, i); init=0.0)
    )
    @constraint(model, [idx in eachindex(disc_off_gens), i=disc_off_gens[idx]],
        w[idx] * u_q_g_disc_off[idx] - buses[i].Qd * 
        (underload_multiplier * (1.0 - UNDERLOAD_FRACTION - max_load_fraction[buses[i].zone])) == 
        -B_sh[i] * u_V[i]^2 + sum(u_Q[ij_to_k[(i,j)]] for j in neighbors(graph, i); init=0.0)
    )

    # Handle the indices that we haven't yet
    handled = union(fully_available, disc_on_gens, disc_off_gens)
    not_handled = setdiff(eachindex(buses), handled)
    @constraint(model, [i in not_handled], 
        -buses[i].Pd * 
        (underload_multiplier * (1.0 - UNDERLOAD_FRACTION - max_load_fraction[buses[i].zone])) ==
        G_sh[i] * u_V[i]^2 + sum(u_P[ij_to_k[(i,j)]] for j in neighbors(graph, i); init=0.0)
    )
    @constraint(model, [i in not_handled],
        -buses[i].Qd * 
        (underload_multiplier * (1.0 - UNDERLOAD_FRACTION - max_load_fraction[buses[i].zone])) ==
        -B_sh[i] * u_V[i]^2 + sum(u_Q[ij_to_k[(i,j)]] for j in neighbors(graph, i); init=0.0)
    )
end)
end

# Continuous relaxation of the unit commitment problem,
# returns fractional commitments and power outputs to be rounded later,
# respecting must-run, can't-run, ramping up, and ramping down constraints
function continuous_unit_commitment(inst::UnitCommitmentInstance)
    @unpack_struct(UnitCommitmentInstance, inst) # Allows referencing the fields without inst. prefix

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
        γ * (sum( # Fully available
            buses[fully_available[idx]].coef_a * (oo_p_g_fa[idx]^2 + u_p_g_fa[idx]^2) +
            buses[fully_available[idx]].coef_b * (oo_p_g_fa[idx] + u_p_g_fa[idx]) +
            buses[fully_available[idx]].coef_c * 2.0 # Multiply c by 2 since we're adding both contingencies' costs
            for idx in eachindex(fully_available);
            init = 0.0
        ) +
        sum( # Discretionary on
            (buses[disc_on_gens[idx]].coef_a * (oo_p_g_disc_on[idx]^2 + u_p_g_disc_on[idx]^2) +
            buses[disc_on_gens[idx]].coef_b * (oo_p_g_disc_on[idx] + u_p_g_disc_on[idx]) +
            buses[disc_on_gens[idx]].coef_c * 2.0) * v[idx]
            for idx in eachindex(disc_on_gens);
            init = 0.0
        ) +
        sum( # Discretionary off
            (buses[disc_off_gens[idx]].coef_a * (oo_p_g_disc_off[idx]^2 + u_p_g_disc_off[idx]^2) +
            buses[disc_off_gens[idx]].coef_b * (oo_p_g_disc_off[idx] + u_p_g_disc_off[idx]) +
            buses[disc_off_gens[idx]].coef_c * 2.0) * w[idx]
            for idx in eachindex(disc_off_gens);
            init = 0.0
        ))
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
    
    return UCContSol(
        succeeded = result_count(model) > 0 && primal_status(model) == MOI.FEASIBLE_POINT,
        optimal = is_solved_and_feasible(model),
        obj_val = objective_value(model),
        cost = value(cost_expr),
        disc_on_y = value.(v),
        disc_off_y = value.(w)
    )
end

macro add_physics_constraints_grb!()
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

    # Must-run generators
    @constraint(model, [idx in eachindex(must_run_gens), i=must_run_gens[idx]], # idx is local, i is global
        p_g_must[idx] - buses[i].Pd ==
        G_sh[i] * V[i]^2 + sum(P[ij_to_k[(i,j)]] for j in neighbors(graph, i); init=0.0)
    )
    @constraint(model, [idx in eachindex(must_run_gens), i=must_run_gens[idx]],
        q_g_must[idx] - buses[i].Qd ==
        -B_sh[i] * V[i]^2 + sum(Q[ij_to_k[(i,j)]] for j in neighbors(graph, i); init=0.0)
    )

    # Discretionary on generators
    @constraint(model, [idx in eachindex(disc_on_gens), i=disc_on_gens[idx]], # idx is local, i is global
        p_g_disc[idx] + (1.0 - v[idx]) * buses[i].Pmin - buses[i].Pd ==
        G_sh[i] * V[i]^2 + sum(P[ij_to_k[(i,j)]] for j in neighbors(graph, i); init=0.0)
    )
    @constraint(model, [idx in eachindex(disc_on_gens), i=disc_on_gens[idx]],
        q_g_disc[idx] - buses[i].Qd ==
        -B_sh[i] * V[i]^2 + sum(Q[ij_to_k[(i,j)]] for j in neighbors(graph, i); init=0.0)
    )

    # Ramping
    ramp_gens = union(ramp_up_gens, ramp_down_gens)
    @constraint(model, [idx in eachindex(ramp_gens), i=ramp_gens[idx]],
        buses[i].start_p - buses[i].Pd ==
        G_sh[i] * V[i]^2 + sum(P[ij_to_k[(i,j)]] for j in neighbors(graph, i); init=0.0)
    )
    @constraint(model, [idx in eachindex(ramp_gens), i=ramp_gens[idx]],
        -buses[i].Qd ==
        -B_sh[i] * V[i]^2 + sum(Q[ij_to_k[(i,j)]] for j in neighbors(graph, i); init=0.0)
    )

    # Handle the indices we haven't yet
    handled = union(must_run_gens, disc_on_gens, ramp_gens)
    not_handled = setdiff(eachindex(buses), handled)
    @constraint(model, [i in not_handled],
        -buses[i].Pd ==
        G_sh[i] * V[i]^2 + sum(P[ij_to_k[(i,j)]] for j in neighbors(graph, i); init=0.0)
    )
    @constraint(model, [i in not_handled],
        -buses[i].Qd ==
        -B_sh[i] * V[i]^2 + sum(Q[ij_to_k[(i,j)]] for j in neighbors(graph, i); init=0.0)
    )
end)
end

# Constructs the outage + overload (oo) instance
macro add_oo_contingency_grb!()
esc(quote
    reserve_multiplier = max_ratio_in_window / current_ratio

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
        oo_p_g_disc_on[idx in eachindex(disc_on_gens)]
    )
    @constraint(model, [idx in eachindex(disc_on_gens), i=disc_on_gens[idx]],
        buses[i].Pmin * v[idx] <= oo_p_g_disc_on[idx]
    )
    @constraint(model, [idx in eachindex(disc_on_gens), i=disc_on_gens[idx]],
        oo_p_g_disc_on[idx] <= buses[i].Pmax * v[idx]
    )
    # Discretionary on reactive power
    @variable(model, 
        oo_q_g_disc_on[idx in eachindex(disc_on_gens)]
    )
    @constraint(model, [idx in eachindex(disc_on_gens), i=disc_on_gens[idx]],
        buses[i].Qmin * v[idx] <= oo_q_g_disc_on[idx]
    )
    @constraint(model, [idx in eachindex(disc_on_gens), i=disc_on_gens[idx]],
        oo_q_g_disc_on[idx] <= buses[i].Qmax * v[idx]
    )

    # Discretionary off real power
    # Counted because we are considering contingency
    @variable(model, 
        oo_p_g_disc_off[idx in eachindex(disc_off_gens)]
    )
    @constraint(model, [idx in eachindex(disc_off_gens), i=disc_off_gens[idx]],
        buses[i].Pmin * w[idx] <= oo_p_g_disc_off[idx]
    )
    @constraint(model, [idx in eachindex(disc_off_gens), i=disc_off_gens[idx]],
        oo_p_g_disc_off[idx] <= buses[i].Pmax * w[idx]
    )
    # Discretionary off reactive power
    @variable(model, 
        oo_q_g_disc_off[idx in eachindex(disc_off_gens)]
    )
    @constraint(model, [idx in eachindex(disc_off_gens), i=disc_off_gens[idx]],
        buses[i].Qmin * w[idx] <= oo_q_g_disc_off[idx]
    )
    @constraint(model, [idx in eachindex(disc_off_gens), i=disc_off_gens[idx]],
        oo_q_g_disc_off[idx] <= buses[i].Qmax * w[idx]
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

    @constraint(model, [idx in eachindex(fully_available), i=fully_available[idx]],
        oo_p_g_fa[idx] - buses[i].Pd * 
        (reserve_multiplier * (1.0 + OVERLOAD_FRACTION + max_gen_fraction[buses[i].zone])) == 
        G_sh[i] * oo_V[i]^2 + sum(oo_P[ij_to_k[(i,j)]] for j in neighbors(graph, i) if ij_to_k[(i,j)] ∉ outage_edge_set; init=0.0)
    )
    @constraint(model, [idx in eachindex(fully_available), i=fully_available[idx]],
        oo_q_g_fa[idx] - buses[i].Qd * 
        (reserve_multiplier * (1.0 + OVERLOAD_FRACTION + max_gen_fraction[buses[i].zone])) == 
        -B_sh[i] * oo_V[i]^2 + sum(oo_Q[ij_to_k[(i,j)]] for j in neighbors(graph, i) if ij_to_k[(i,j)] ∉ outage_edge_set; init=0.0)
    )

    # Discretionary on generators
    @constraint(model, [idx in eachindex(disc_on_gens), i=disc_on_gens[idx]], # idx is local, i is global
        oo_p_g_disc_on[idx] - buses[i].Pd * 
        (reserve_multiplier * (1.0 + OVERLOAD_FRACTION + max_gen_fraction[buses[i].zone])) ==
        G_sh[i] * oo_V[i]^2 + sum(oo_P[ij_to_k[(i,j)]] for j in neighbors(graph, i) if ij_to_k[(i,j)] ∉ outage_edge_set; init=0.0)
    )
    @constraint(model, [idx in eachindex(disc_on_gens), i=disc_on_gens[idx]],
        oo_q_g_disc_on[idx] - buses[i].Qd * 
        (reserve_multiplier * (1.0 + OVERLOAD_FRACTION + max_gen_fraction[buses[i].zone])) == 
        -B_sh[i] * oo_V[i]^2 + sum(oo_Q[ij_to_k[(i,j)]] for j in neighbors(graph, i) if ij_to_k[(i,j)] ∉ outage_edge_set; init=0.0)
    )

    # Discretionary off generators
    @constraint(model, [idx in eachindex(disc_off_gens), i=disc_off_gens[idx]], # idx is local, i is global
        oo_p_g_disc_off[idx] - buses[i].Pd * 
        (reserve_multiplier * (1.0 + OVERLOAD_FRACTION + max_gen_fraction[buses[i].zone])) ==
        G_sh[i] * oo_V[i]^2 + sum(oo_P[ij_to_k[(i,j)]] for j in neighbors(graph, i) if ij_to_k[(i,j)] ∉ outage_edge_set; init=0.0)
    )
    @constraint(model, [idx in eachindex(disc_off_gens), i=disc_off_gens[idx]],
        oo_q_g_disc_off[idx] - buses[i].Qd * 
        (reserve_multiplier * (1.0 + OVERLOAD_FRACTION + max_gen_fraction[buses[i].zone])) == 
        -B_sh[i] * oo_V[i]^2 + sum(oo_Q[ij_to_k[(i,j)]] for j in neighbors(graph, i) if ij_to_k[(i,j)] ∉ outage_edge_set; init=0.0)
    )

    # Handle the indices that we haven't yet
    handled = union(fully_available, disc_on_gens, disc_off_gens)
    not_handled = setdiff(eachindex(buses), handled)
    @constraint(model, [i in not_handled], 
        -buses[i].Pd * 
        (reserve_multiplier * (1.0 + OVERLOAD_FRACTION + max_gen_fraction[buses[i].zone])) ==
        G_sh[i] * oo_V[i]^2 + sum(oo_P[ij_to_k[(i,j)]] for j in neighbors(graph, i) if ij_to_k[(i,j)] ∉ outage_edge_set; init=0.0)
    )
    @constraint(model, [i in not_handled],
        -buses[i].Qd * 
        (reserve_multiplier * (1.0 + OVERLOAD_FRACTION + max_gen_fraction[buses[i].zone])) ==
        -B_sh[i] * oo_V[i]^2 + sum(oo_Q[ij_to_k[(i,j)]] for j in neighbors(graph, i) if ij_to_k[(i,j)] ∉ outage_edge_set; init=0.0)
    )
end)
end

macro add_underload_contingency_grb!()
esc(quote
    underload_multiplier = min_ratio_in_window / current_ratio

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
        u_p_g_disc_on[idx in eachindex(disc_on_gens)]
    )
    @constraint(model, [idx in eachindex(disc_on_gens), i=disc_on_gens[idx]],
        buses[i].Pmin * v[idx] <= u_p_g_disc_on[idx]
    )
    @constraint(model, [idx in eachindex(disc_on_gens), i=disc_on_gens[idx]],
        u_p_g_disc_on[idx] <= buses[i].Pmax * v[idx]
    )
    # Discretionary on reactive power
    @variable(model, 
        u_q_g_disc_on[idx in eachindex(disc_on_gens)]
    )
    @constraint(model, [idx in eachindex(disc_on_gens), i=disc_on_gens[idx]],
        buses[i].Qmin * v[idx] <= u_q_g_disc_on[idx]
    )
    @constraint(model, [idx in eachindex(disc_on_gens), i=disc_on_gens[idx]],
        u_q_g_disc_on[idx] <= buses[i].Qmax * v[idx]
    )

    # Discretionary off real power
    # Counted because we are considering contingency
    @variable(model, 
        u_p_g_disc_off[idx in eachindex(disc_off_gens)]
    )
    @constraint(model, [idx in eachindex(disc_off_gens), i=disc_off_gens[idx]],
        buses[i].Pmin * w[idx] <= u_p_g_disc_off[idx]
    )
    @constraint(model, [idx in eachindex(disc_off_gens), i=disc_off_gens[idx]],
        u_p_g_disc_off[idx] <= buses[i].Pmax * w[idx]
    )
    # Discretionary off reactive power
    @variable(model, 
        u_q_g_disc_off[idx in eachindex(disc_off_gens)]
    )
    @constraint(model, [idx in eachindex(disc_off_gens), i=disc_off_gens[idx]],
        buses[i].Qmin * w[idx] <= u_q_g_disc_off[idx]
    )
    @constraint(model, [idx in eachindex(disc_off_gens), i=disc_off_gens[idx]],
        u_q_g_disc_off[idx] <= buses[i].Qmax * w[idx]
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

    @constraint(model, [idx in eachindex(fully_available), i=fully_available[idx]], # idx is local, i is global
        u_p_g_fa[idx] - buses[i].Pd * 
        (underload_multiplier * (1.0 - UNDERLOAD_FRACTION - max_load_fraction[buses[i].zone])) ==
        G_sh[i] * u_V[i]^2 + sum(u_P[ij_to_k[(i,j)]] for j in neighbors(graph, i); init=0.0)
    )
    @constraint(model, [idx in eachindex(fully_available), i=fully_available[idx]],
        u_q_g_fa[idx] - buses[i].Qd * 
        (underload_multiplier * (1.0 - UNDERLOAD_FRACTION - max_load_fraction[buses[i].zone])) ==
        -B_sh[i] * u_V[i]^2 + sum(u_Q[ij_to_k[(i,j)]] for j in neighbors(graph, i); init=0.0)
    )

    # Discretionary on generators
    @constraint(model, [idx in eachindex(disc_on_gens), i=disc_on_gens[idx]], # idx is local, i is global
        u_p_g_disc_on[idx] - buses[i].Pd * 
        (underload_multiplier * (1.0 - UNDERLOAD_FRACTION - max_load_fraction[buses[i].zone])) ==
        G_sh[i] * u_V[i]^2 + sum(u_P[ij_to_k[(i,j)]] for j in neighbors(graph, i); init=0.0)
    )
    @constraint(model, [idx in eachindex(disc_on_gens), i=disc_on_gens[idx]],
        u_q_g_disc_on[idx] - buses[i].Qd * 
        (underload_multiplier * (1.0 - UNDERLOAD_FRACTION - max_load_fraction[buses[i].zone])) == 
        -B_sh[i] * u_V[i]^2 + sum(u_Q[ij_to_k[(i,j)]] for j in neighbors(graph, i); init=0.0)
    )

    # Discretionary off generators
    @constraint(model, [idx in eachindex(disc_off_gens), i=disc_off_gens[idx]], # idx is local, i is global
        u_p_g_disc_off[idx] - buses[i].Pd * 
        (underload_multiplier * (1.0 - UNDERLOAD_FRACTION - max_load_fraction[buses[i].zone])) ==
        G_sh[i] * u_V[i]^2 + sum(u_P[ij_to_k[(i,j)]] for j in neighbors(graph, i); init=0.0)
    )
    @constraint(model, [idx in eachindex(disc_off_gens), i=disc_off_gens[idx]],
        u_q_g_disc_off[idx] - buses[i].Qd * 
        (underload_multiplier * (1.0 - UNDERLOAD_FRACTION - max_load_fraction[buses[i].zone])) == 
        -B_sh[i] * u_V[i]^2 + sum(u_Q[ij_to_k[(i,j)]] for j in neighbors(graph, i); init=0.0)
    )

    # Handle the indices that we haven't yet
    handled = union(fully_available, disc_on_gens, disc_off_gens)
    not_handled = setdiff(eachindex(buses), handled)
    @constraint(model, [i in not_handled], 
        -buses[i].Pd * 
        (underload_multiplier * (1.0 - UNDERLOAD_FRACTION - max_load_fraction[buses[i].zone])) ==
        G_sh[i] * u_V[i]^2 + sum(u_P[ij_to_k[(i,j)]] for j in neighbors(graph, i); init=0.0)
    )
    @constraint(model, [i in not_handled],
        -buses[i].Qd * (underload_multiplier * (1.0 - UNDERLOAD_FRACTION - max_load_fraction[buses[i].zone])) ==
        -B_sh[i] * u_V[i]^2 + sum(u_Q[ij_to_k[(i,j)]] for j in neighbors(graph, i); init=0.0)
    )
end)
end

function unit_commitment(inst::UnitCommitmentInstance)
    @unpack_struct(UnitCommitmentInstance, inst)

    model = Model(
        optimizer_with_attributes(
            () -> Gurobi.Optimizer(solver_config.grb_env),
            MOI.Silent() => false,
            "TimeLimit" => solver_config.max_wall_time,
            "MIPGap" => solver_config.grb_tol,
            "Threads" => 0,          # Automatic
            "OutputFlag" => 1,       # Enable Gurobi logging
            "LogToConsole" => solver_config.grb_print ? 1 : 0, # Print logging to the terminal
            "DisplayInterval" => 5,  # Progress update interval in seconds
        ),
    )
    set_string_names_on_creation(model, false) # This makes setup slightly faster

    @variable(model, v[idx in eachindex(disc_on_gens)], Bin) # Selection for discretionary on generators
    @variable(model, w[idx in eachindex(disc_off_gens)], Bin) # Selection for discretionary off generators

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
        p_g_disc[idx in eachindex(disc_on_gens)]
    )
    @constraint(model, [idx in eachindex(disc_on_gens), i=disc_on_gens[idx]],
        buses[i].effective_Pmin * v[idx] <= p_g_disc[idx]
    )
    @constraint(model, [idx in eachindex(disc_on_gens), i=disc_on_gens[idx]],
        p_g_disc[idx] <= buses[i].effective_Pmax * v[idx]
    )
    @variable(model,
        q_g_disc[idx in eachindex(disc_on_gens)]
    )
    @constraint(model, [idx in eachindex(disc_on_gens), i=disc_on_gens[idx]],
        buses[i].Qmin * v[idx] <= q_g_disc[idx]
    )
    @constraint(model, [idx in eachindex(disc_on_gens), i=disc_on_gens[idx]],
        q_g_disc[idx] <= buses[i].Qmax * v[idx]
    )

    # Contingencies
    fully_available = union(must_run_gens, ramp_up_gens) # Generators considered to be unconditionally usable in contingencies
    @add_physics_constraints_grb!()
    @add_oo_contingency_grb!()
    @add_underload_contingency_grb!()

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
            buses[disc_on_gens[idx]].coef_a * p_g_disc[idx]^2 +
            buses[disc_on_gens[idx]].coef_b * p_g_disc[idx] +
            buses[disc_on_gens[idx]].coef_c * v[idx]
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
        γ * (sum( # Fully available
            buses[fully_available[idx]].coef_a * (oo_p_g_fa[idx]^2 + u_p_g_fa[idx]^2) +
            buses[fully_available[idx]].coef_b * (oo_p_g_fa[idx] + u_p_g_fa[idx]) +
            buses[fully_available[idx]].coef_c * 2.0 # Multiply c by 2 since we're adding both contingencies' costs
            for idx in eachindex(fully_available);
            init = 0.0
        ) +
        sum( # Discretionary on
            buses[disc_on_gens[idx]].coef_a * (oo_p_g_disc_on[idx]^2 + u_p_g_disc_on[idx]^2) +
            buses[disc_on_gens[idx]].coef_b * (oo_p_g_disc_on[idx] + u_p_g_disc_on[idx]) +
            buses[disc_on_gens[idx]].coef_c * 2.0 * v[idx]
            for idx in eachindex(disc_on_gens);
            init = 0.0
        ) +
        sum( # Discretionary off
            buses[disc_off_gens[idx]].coef_a * (oo_p_g_disc_off[idx]^2 + u_p_g_disc_off[idx]^2) +
            buses[disc_off_gens[idx]].coef_b * (oo_p_g_disc_off[idx] + u_p_g_disc_off[idx]) +
            buses[disc_off_gens[idx]].coef_c * 2.0 * w[idx]
            for idx in eachindex(disc_off_gens);
            init = 0.0
        ))
    )
    
    optimize!(model)

    if !(result_count(model) > 0 && primal_status(model) == MOI.FEASIBLE_POINT)
        println(stderr, "\nGurobi failed to solve the MIP.")
        println(stderr, "Termination status: ", termination_status(model))
        println(stderr, "Raw status:         ", raw_status(model))
        println(stderr, "Primal status:      ", primal_status(model))
        println(stderr, "Dual status:        ", dual_status(model))
        println(stderr, "Result count:       ", result_count(model))
        println(stderr, "\nSolution summary:")
        println(stderr, solution_summary(model))

        return UCDiscSol()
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
    
    selected_on = [
        must_run_gens;
        [i for (idx, i) in enumerate(disc_on_gens) if value(v[idx]) > 0.5] # Don't use == 1 because integrality is only true up to tolerance
    ]

    selected_indices = [
        selected_on;
        [i for (idx, i) in enumerate(disc_off_gens) if value(w[idx]) > 0.5]
    ]

    p_g = [
        value.(p_g_must);
        [value(p_g_disc[idx]) for idx in eachindex(disc_on_gens) if value(v[idx]) > 0.5]
    ]
    q_g = [
        value.(q_g_must);
        [value(q_g_disc[idx]) for idx in eachindex(disc_on_gens) if value(v[idx]) > 0.5]
    ]
    
    return UCDiscSol(
        succeeded = result_count(model) > 0 && primal_status(model) == MOI.FEASIBLE_POINT,
        optimal = is_solved_and_feasible(model),
        obj_val = objective_value(model),
        cost = value(cost_expr),
        selected_indices = selected_indices,
        selected_on = selected_on,
        p_g = p_g,
        q_g = q_g,
        V = [ value(V[i]) for i in eachindex(buses) ],
        θ = [ value(θ[i]) for i in eachindex(buses) ],
        Pij = [ value(P[k]) for k in eachindex(edge_list) ],
        Qij = [ value(Q[k]) for k in eachindex(edge_list) ]
    )
end

macro opflow_oo_contingency!()
esc(quote
    reserve_multiplier = max_ratio_in_window / current_ratio

    # "considered" is the generators that are on in this contingency
    # naming is the same between macros but this is OK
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
        (reserve_multiplier * (1.0 + OVERLOAD_FRACTION + max_gen_fraction[buses[i].zone])) == 
        G_sh[i] * oo_V[i]^2 + sum(oo_P[ij_to_k[(i,j)]] for j in neighbors(graph, i) if ij_to_k[(i,j)] ∉ outage_edge_set; init=0.0)
    )
    @constraint(model, [idx in eachindex(considered), i=considered[idx]],
        oo_q_g[idx] - buses[i].Qd * 
        (reserve_multiplier * (1.0 + OVERLOAD_FRACTION + max_gen_fraction[buses[i].zone])) == 
        -B_sh[i] * oo_V[i]^2 + sum(oo_Q[ij_to_k[(i,j)]] for j in neighbors(graph, i) if ij_to_k[(i,j)] ∉ outage_edge_set; init=0.0)
    )

    # Handle the indices that we haven't yet
    not_considered = setdiff(eachindex(buses), considered)
    @constraint(model, [i in not_considered], 
        -buses[i].Pd * 
        (reserve_multiplier * (1.0 + OVERLOAD_FRACTION + max_gen_fraction[buses[i].zone])) ==
        G_sh[i] * oo_V[i]^2 + sum(oo_P[ij_to_k[(i,j)]] for j in neighbors(graph, i) if ij_to_k[(i,j)] ∉ outage_edge_set; init=0.0)
    )
    @constraint(model, [i in not_considered],
        -buses[i].Qd * 
        (reserve_multiplier * (1.0 + OVERLOAD_FRACTION + max_gen_fraction[buses[i].zone])) ==
        -B_sh[i] * oo_V[i]^2 + sum(oo_Q[ij_to_k[(i,j)]] for j in neighbors(graph, i) if ij_to_k[(i,j)] ∉ outage_edge_set; init=0.0)
    )
end)
end

macro opflow_underload_contingency!()
esc(quote
    underload_multiplier = min_ratio_in_window / current_ratio

    # "considered" is the generators that are on in this contingency
    # naming is the same between macros but this is OK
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
        (underload_multiplier * (1.0 - UNDERLOAD_FRACTION - max_load_fraction[buses[i].zone])) == 
        G_sh[i] * u_V[i]^2 + sum(u_P[ij_to_k[(i,j)]] for j in neighbors(graph, i); init=0.0)
    )
    @constraint(model, [idx in eachindex(considered), i=considered[idx]],
        u_q_g[idx] - buses[i].Qd * 
        (underload_multiplier * (1.0 - UNDERLOAD_FRACTION - max_load_fraction[buses[i].zone])) == 
        -B_sh[i] * u_V[i]^2 + sum(u_Q[ij_to_k[(i,j)]] for j in neighbors(graph, i); init=0.0)
    )

    # Handle the indices that we haven't yet
    # Only selected / ramping up generators are considered to produce power because this is a contingency
    not_considered = setdiff(eachindex(buses), considered)
    @constraint(model, [i in not_considered], 
        -buses[i].Pd * 
        (underload_multiplier * (1.0 - UNDERLOAD_FRACTION - max_load_fraction[buses[i].zone])) ==
        G_sh[i] * u_V[i]^2 + sum(u_P[ij_to_k[(i,j)]] for j in neighbors(graph, i); init=0.0)
    )
    @constraint(model, [i in not_considered],
        -buses[i].Qd * 
        (underload_multiplier * (1.0 - UNDERLOAD_FRACTION - max_load_fraction[buses[i].zone])) ==
        -B_sh[i] * u_V[i]^2 + sum(u_Q[ij_to_k[(i,j)]] for j in neighbors(graph, i); init=0.0)
    )
end)
end

function optimal_flow_series(inst::UnitCommitmentInstance, selected_indices)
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
        p_g[idx] - buses[i].Pd ==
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
        buses[i].Pmin - buses[i].Pd == 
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
        buses[i].start_p - buses[i].Pd ==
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
        -buses[i].Pd == 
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
        Qij=value.(Q)
    )

    return sol
end

function optimal_flow_parallel!(thread_index, batch_size, inst::UnitCommitmentInstance, selected_indices, opflow_sols)
    @unpack_struct(UnitCommitmentInstance, inst)

    # selected_indices starts the same for every thread in the batch,
    # so we need to adjust it depending on which thread we are
    low_index = length(selected_indices) - batch_size + 1
    selected_indices = selected_indices[1:low_index+thread_index-1]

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
        p_g[idx] - buses[i].Pd ==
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
        buses[i].Pmin - buses[i].Pd == 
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
        buses[i].start_p - buses[i].Pd ==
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
        -buses[i].Pd == 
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
    is_solved_and_feasible(model) || return # The entry in opflow_sols already has a default struct in it
    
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
        Qij=value.(Q)
    )

    opflow_sols[thread_index] = sol
end

# Rounds a continuous solution to a discrete solution
function round_continuous_solution(inst::UnitCommitmentInstance, cont_sol::UCContSol; parallel::Bool=false)
    @unpack_struct(UnitCommitmentInstance, inst)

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
    # Not checking Q demand because there are complications with lines generating Q
    selected_P_capacity = sum(buses[i].Pmax for i in sorted_indices[1:start_i]; init=0.0) + 
                          sum(buses[i].Pmax for i in union(ramp_up_gens, ramp_down_gens); init=0.0)
    demand_scale = max_ratio_in_window / current_ratio
    total_P_demand = sum(buses[i].Pd * demand_scale * (1.0 + OVERLOAD_FRACTION + max_gen_fraction[buses[i].zone]) + min(G_sh[i] * V_MIN^2, G_sh[i] * V_MAX^2) for i in eachindex(buses); init=0.0)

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
    
    if !parallel
        failed_solves = Set() # Indices of selections known to be infeasible

        # First check is rounding all fractional selections up
        print("Solving rounding #$(end_i)...")
        solve_time_s = @elapsed this_sol = optimal_flow_series(inst, sorted_indices[1:end_i])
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
            print("Solving rounding #", i)
            solve_time_s = @elapsed this_sol = optimal_flow_series(inst, sorted_indices[1:i])
            if this_sol.succeeded
                println(" succeeded in $(round(solve_time_s; digits=S_DIGITS))s")
                return this_sol, i - start_i # Return first valid solution
            else
                println(" failed in $(round(solve_time_s; digits=S_DIGITS))s")
            end
        end
    else
        # Solve batches of opflow instances in parallel
        num_indices_to_try = length(sorted_indices) - lo + 1
        opflow_sols = JACC.array([ UCDiscSol() for _ in 1:NUM_THREADS ])
        for i in 1:(num_indices_to_try ÷ NUM_THREADS)
            # First iteration checks [lo, lo + 1, ..., lo + NUM_THREADS - 1]
            # Second iteration checks [lo + NUM_THREADS, ... lo + 2*NUM_THREADS - 1]
            # etc.
            println("Max sol in batch: ", lo - 1 + (i*NUM_THREADS))
            JACC.@parallel_for range=NUM_THREADS optimal_flow_parallel!(NUM_THREADS, inst, sorted_indices[1:lo-1+(i*NUM_THREADS)], opflow_sols)
            for sol in opflow_sols # Return the first feasible solution
                sol.succeeded && return sol, length(sol.selected_indices) - start_i
            end
        end

        # Handle the last few dispatches separately, since length(sorted_indices) may not be divisible by NUM_THREADS
        num_indices_not_checked = num_indices_to_try % NUM_THREADS
        JACC.@parallel_for range=num_indices_not_checked optimal_flow_parallel!(num_indices_not_checked, inst, sorted_indices, opflow_sols)
        for i in 1:num_indices_not_checked
            opflow_sols[i].succeeded && return opflow_sols[i], length(opflow_sols[i].selected_indices) - start_i
        end
    end

    # Would have returned if a feasible solution was found
    error("No feasible discrete solution found; parallel=$(parallel)")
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


function create_instance(G, B, S_max, graph, gen_df, demand_df)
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

    return UnitCommitmentInstance(
        buses = buses,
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
end

function init_instance_data(gen_fp, demand_fp, G_fp, B_fp, S_fp)
    # Load data frames and sparse matrices, then create instance
    gen_df = CSV.read(gen_fp, DataFrame)
    demand_df = CSV.read(demand_fp, DataFrame)
    G, B, S_max, graph = load_network_data(G_fp, B_fp, S_fp)
    return create_instance(G, B, S_max, graph, gen_df, demand_df)
end

function get_ratios(ratios_fp, inst::UnitCommitmentInstance)
    # Gives the ratio, relative to a base period, that the current demand should be scaled by
    ratios = parse.(Float64, readlines(ratios_fp)) # Important that the file has no trailing newline

    max_period_ratio = maximum(ratios)
    base_total_demand = sum(inst.buses[i].Pd for i in eachindex(inst.buses); init=0.0)
    total_capacity = sum(inst.buses[i].Pmax for i in eachindex(inst.buses); init=0.0)

    # We want that, after uniformly multiplying by "mul", the maximum demand period
    # multiplied by RESERVE_MARGIN the total capacity
    # Including a derivation here as a sanity check
    # max_period_ratio * base_total_demand * mult * RESERVE_MARGIN == total_capacity
    # mult = total_capacity / (RESERVE_MARGIN * base_total_demand * max_period_ratio)
    ratios .*= total_capacity / (RESERVE_MARGIN * base_total_demand * max_period_ratio)

    println("\nMin ratio\t$(round(minimum(ratios); digits=5))")
    println("Median ratio\t$(round(median(ratios); digits=5))")
    println("Max ratio\t$(round(maximum(ratios); digits=5))\n")

    return ratios
end

# ============================================================================
# Benchmark Functions
# ============================================================================

function benchmark!(inst::UnitCommitmentInstance, ratios, results_filename; max_periods=nothing, parallel=false, log_all=false)
    # Demands per bus without ratio scaling
    base_Pd = getproperty.(inst.buses, :Pd)
    base_Qd = getproperty.(inst.buses, :Qd)

    if inst.solver_config.solver == RRUC
        # Scale demand
        inst.current_ratio = ratios[1]
        setproperty!.(inst.buses, :Pd, base_Pd .* inst.current_ratio)
        setproperty!.(inst.buses, :Qd, base_Qd .* inst.current_ratio)

        last_period_in_window = min(1 + PERIODS_PER_WINDOW, length(ratios))
        inst.max_ratio_in_window = maximum(@view ratios[1:last_period_in_window])
        inst.min_ratio_in_window = minimum(@view ratios[1:last_period_in_window])

        println("Initializing...")
        init_time_s = @elapsed initialize!(inst)
        println("Initialization complete in $(round(init_time_s; digits=S_DIGITS))s\n")
    end
    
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

    if inst.solver_config.solver == RRUC
        results = DataFrame(
            period = Int[],
            solved = Bool[],
            cont_obj = Float64[],
            cont_cost = Float64[],
            disc_cost = Float64[], # Discrete cost = discrete objective value
            rounded = Int[], # Number of selection variables that were rounded
            min_ratio = Float64[],
            ratio = Float64[],
            max_ratio = Float64[],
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
    elseif inst.solver_config.solver == GUROBI
        results = DataFrame(
            period = Int[],
            solved = Bool[],
            obj_val = Float64[],
            cost = Float64[],
            min_ratio = Float64[],
            ratio = Float64[],
            max_ratio = Float64[],
            total_gen = Int[],
            must_run = Int[],
            disc_on = Int[],
            ramp_up = Int[],
            ramp_down = Int[],
            disc_off = Int[],
            cant_start = Int[],
            uc_time_s = Float64[],
            total_time_s = Float64[]
        )
    end

    if log_all
        bus_results = DataFrame(
            period = Int[],
            bus = Int[],
            state = GeneratorState[],
            committed = Bool[],
            Pg = Float64[],
            Qg = Float64[],
            V = Float64[],
            theta = Float64[] # Don't use unicode here because we'll need to process the CSV with Python
        )

        line_results = DataFrame(
            period = Int[],
            from = Int[],
            to = Int[],
            P = Float64[],
            Q = Float64[]
        )
    end

    available_periods = length(ratios) - PERIODS_PER_WINDOW
    num_periods = isnothing(max_periods) ? available_periods : min(available_periods, max_periods)
    @assert(num_periods > 0)

    # Create the output directory if it does not exist
    results_dir = dirname(results_filename)
    isempty(results_dir) || mkpath(results_dir)

    start_time = time()
    for period in 1:num_periods
        println("Solving period $(period)...")

        # Scale demand
        inst.current_ratio = ratios[period]
        setproperty!.(inst.buses, :Pd, base_Pd .* inst.current_ratio)
        setproperty!.(inst.buses, :Qd, base_Qd .* inst.current_ratio)

        last_period_in_window = min(period + PERIODS_PER_WINDOW, length(ratios))
        inst.max_ratio_in_window = maximum(@view ratios[period:last_period_in_window])
        inst.min_ratio_in_window = minimum(@view ratios[period:last_period_in_window])

        # We're restricted by both the stated minimum, maximum (Pmin, Pmax)
        # and how quickly we can ramp down or up in one period
        for bus in inst.buses
            bus.effective_Pmin = max(bus.Pmin, bus.start_p - bus.operational_down)
            bus.effective_Pmax = min(bus.Pmax, bus.start_p + bus.operational_up)
        end

        if inst.solver_config.solver == RRUC
            # Solve continuous, then discrete
            cuc_time_s = @elapsed cont_sol = continuous_unit_commitment(inst)
            cont_sol.succeeded || error("Continuous relaxation infeasibility at period $(period).")
            println("Continuous relaxation solved in $(round(cuc_time_s; digits=S_DIGITS))s")
                
            rcs_time_s = @elapsed disc_sol, num_rounded = round_continuous_solution(inst, cont_sol; parallel=parallel)
            disc_sol.succeeded || error("Failed to recover discrete solution at period $(period).")
            println("Discrete solution recovered in $(round(rcs_time_s; digits=S_DIGITS))s")
        elseif inst.solver_config.solver == GUROBI
            uc_time_s = @elapsed disc_sol = unit_commitment(inst)
            disc_sol.succeeded || error("MIP infeasibility at period $(period).")
            println("MIP solved in $(round(uc_time_s; digits=S_DIGITS))s")
        end

        # Update starting values
        # Some of these may be overwritten by update_generator_states!(), but this doesn't matter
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

        # Update results
        if inst.solver_config.solver == RRUC
            push!(results, (
                period = period,
                solved = cont_sol.succeeded && disc_sol.succeeded,
                cont_obj = cont_sol.obj_val,
                cont_cost = cont_sol.cost,
                disc_cost = disc_sol.cost,
                rounded = num_rounded,
                min_ratio = inst.min_ratio_in_window,
                ratio = inst.current_ratio,
                max_ratio = inst.max_ratio_in_window,
                total_gen = length(inst.gens),
                must_run = length(inst.must_run_gens),
                disc_on = length(inst.disc_on_gens),
                ramp_up = length(inst.ramp_up_gens),
                ramp_down = length(inst.ramp_down_gens),
                disc_off = length(inst.disc_off_gens),
                cant_start = length(inst.cant_start_gens),
                cuc_time_s = cuc_time_s,
                rcs_time_s = rcs_time_s,
                total_time_s = end_time - start_time
            ))
        elseif inst.solver_config.solver == GUROBI
            push!(results, (
                period = period,
                solved = disc_sol.succeeded,
                obj_val = disc_sol.obj_val,
                cost = disc_sol.cost,
                min_ratio = inst.min_ratio_in_window,
                ratio = inst.current_ratio,
                max_ratio = inst.max_ratio_in_window,
                total_gen = length(inst.gens),
                must_run = length(inst.must_run_gens),
                disc_on = length(inst.disc_on_gens),
                ramp_up = length(inst.ramp_up_gens),
                ramp_down = length(inst.ramp_down_gens),
                disc_off = length(inst.disc_off_gens),
                cant_start = length(inst.cant_start_gens),
                uc_time_s = uc_time_s,
                total_time_s = end_time - start_time
            ))
        end

        start_time = time()

        if log_all
            # Update buswise results
            for (i, bus) in enumerate(inst.buses)
                push!(bus_results, (
                    period = period,
                    bus = i,
                    state = bus.state,
                    # Can't fully infer committed from states because states aren't updated yet
                    committed = i ∈ disc_sol.selected_indices || inst.buses[i].state == RAMPING_UP,
                    Pg = bus.start_p * BASE_MVA,
                    Qg = bus.start_q * BASE_MVA,
                    V = bus.start_V,
                    theta = bus.start_θ
                ))
            end
            
            # Update edgewise results
            for (k, edge) in enumerate(inst.edge_list)
                push!(line_results, (
                    period = period,
                    from = src(edge),
                    to = dst(edge),
                    P = inst.start_Pij[k] * BASE_MVA,
                    Q = inst.start_Qij[k] * BASE_MVA
                ))
            end
        end

        # The following should happen after logging because the Pg values etc. were
        # calculated for the previous generator states
        
        # Shift history, and add in new selections
        # Important that this happens before updating generator states
        previous_24_hours_commits[:, 1:end-1] = previous_24_hours_commits[:, 2:end]
        for i in eachindex(inst.buses)
            previous_24_hours_commits[i, end] = i ∈ disc_sol.selected_indices || 
                                                inst.buses[i].state == RAMPING_UP # Ramping up generators are selected, but have no associated y variable
        end

        # == GENERATOR STATES & INDEX PARTITIONS ==

        update_generator_state!(inst, disc_sol.selected_indices, previous_24_hours_commits)
        
        # Sanity checks: all generators are classified, and all parts are disjoint
        combined_parts = union(inst.must_run_gens, inst.ramp_down_gens, inst.ramp_up_gens, 
                               inst.cant_start_gens, inst.disc_on_gens, inst.disc_off_gens)
        @assert(Set(combined_parts) == Set(inst.gens))
        @assert(
            length(inst.must_run_gens) + length(inst.ramp_down_gens) + length(inst.ramp_up_gens) +
            length(inst.cant_start_gens) + length(inst.disc_on_gens) + length(inst.disc_off_gens) ==
            length(union(inst.must_run_gens, inst.ramp_down_gens, inst.ramp_up_gens, 
            inst.cant_start_gens, inst.disc_on_gens, inst.disc_off_gens))
        ) # True iff the sets are disjoint
    end

    # Save results
    CSV.write(results_filename, results)
    if log_all
        CSV.write("bus_results_$(length(inst.buses)).csv", bus_results)
        CSV.write("line_results_$(length(inst.buses)).csv", line_results)
    end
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
    global PERIODS_PER_HOUR = 60 / MINS_PER_PERIOD
    global HOURS_PER_PERIOD = 1 / PERIODS_PER_HOUR
    global PERIODS_PER_DAY = 24 * (60 ÷ MINS_PER_PERIOD) # Must be an Int
    global DAYS_PER_WINDOW = 2
    global PERIODS_PER_WINDOW = DAYS_PER_WINDOW * PERIODS_PER_DAY # Must be an Int

    global γ = get(yaml_args, "gamma", 1.0)

    global HIGH_BASEKV = get(yaml_args, "high-basekv", 345)

    global OVERLOAD_FRACTION = get(yaml_args, "overload-fraction", 0.05)
    global UNDERLOAD_FRACTION = get(yaml_args, "underload-fraction", 0.02)
end

function init_solver_config!(inst::UnitCommitmentInstance, yaml_args)
    s_solver = lowercase(get(yaml_args, "solver", "rruc"))
    inst.solver_config.solver = if s_solver == "rruc"
        RRUC
    elseif s_solver == "gurobi"
        @eval import Gurobi
        inst.solver_config.grb_env = Gurobi.Env()
        GUROBI
    else
        error("Solver '$(s_solver)' is not available.\nAvailable: {RRUC, GUROBI}")
    end

    # The following line is why this function must be called after assign_globals!()
    inst.solver_config.max_wall_time = get(yaml_args, "max-wall-time", MINS_PER_PERIOD * 60.0) # In seconds
    inst.solver_config.cuc_max_iter = get(yaml_args, "cuc-max-iter", 100_000)
    inst.solver_config.opflow_max_iter = get(yaml_args, "opflow-max-iter", 100_000)

    inst.solver_config.cuc_tol = get(yaml_args, "cuc-tol", 1e-3)
    inst.solver_config.opflow_tol = get(yaml_args, "opflow-tol", inst.solver_config.cuc_tol)
    inst.solver_config.rounding_tol = get(yaml_args, "rounding-tol", inst.solver_config.cuc_tol)
    inst.solver_config.grb_tol = get(yaml_args, "grb-tol", inst.solver_config.cuc_tol)
    inst.solver_config.grb_print = get(yaml_args, "grb-print", false)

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
    solver = lowercase(get(yaml_args, "solver", "rruc"))
    linear_solver = lowercase(get(yaml_args, "linear-solver", "mumps"))

    if solver == "gurobi"
        @eval import Gurobi
    end

    if linear_solver ∈ ["ma27", "ma57", "ma77", "ma86", "ma97"]
        @eval import HSL
        @eval import MadNLPHSL
    end
end

# ============================================================================
# Main Entry Point
# ============================================================================

function main(yaml_args)
    # Log system info
    open("system_info.txt", "w") do io
        versioninfo(io; verbose=true)
    end
    println("Wrote system info to system_info.txt")

    # Log current package versions
    open("packages.txt", "w") do io
        Pkg.status(; mode=Pkg.PKGMODE_PROJECT, io=io)
    end
    println("Wrote package info to packages.txt")

    assign_globals!(yaml_args)

    println("Loading data...")

    dir = yaml_args["dir"]
    inst = init_instance_data(
        abspath(joinpath(dir, yaml_args["gen-file"])), 
        abspath(joinpath(dir, yaml_args["bus-file"])),
        abspath(joinpath(dir, yaml_args["G-file"])),
        abspath(joinpath(dir, yaml_args["B-file"])),
        abspath(joinpath(dir, yaml_args["S_max-file"]))
    )
    ratios = get_ratios(abspath(yaml_args["ratios-file"]), inst)
    
    println("Loaded $(length(inst.buses)) buses")

    # Important that this is called after assign_globals!()
    init_solver_config!(inst, yaml_args)

    parallel = get(yaml_args, "parallel", false)
    log_all = get(yaml_args, "log-all", false)

    benchmark_time_s = @elapsed benchmark!(
        inst, ratios, get(yaml_args, "output-file", "results.csv");
        max_periods=yaml_args["max-periods"], parallel=parallel, log_all=log_all
    )
    println("Benchmark complete in $(round(benchmark_time_s; digits=S_DIGITS))s")
end

# Run if called as script
if abspath(PROGRAM_FILE) == @__FILE__
    args = parse_commandline()
    yaml_args = YAML.load_file(abspath(args["yaml"]))

    load_optional_packages!(yaml_args)

    Base.invokelatest(main, yaml_args) # Needed in case new packages (e.g. HSL) were just loaded
end