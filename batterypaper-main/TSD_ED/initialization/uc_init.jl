using MadNLP, JuMP, ExaModels, CSV, YAML, DataFrames, ArgParse, MatrixMarket, Graphs, SparseArrays
import HSL, MadNLPHSL

const S_DIGITS = 3

MINS_PER_PERIOD = nothing
HOURS_PER_PERIOD = nothing

const DEFAULT_DEMAND_SIGMA = 0.1
const DEFAULT_DEMAND_SEED = 42
const DEFAULT_DEMAND_MAX_LAG_MINS = 0 

NUM_PERIODS = nothing

charge_case = nothing 

# All quantities are in per-unit
const BASE_MVA = 100.0 # Base unit for power

const V_MIN = 0.9
const V_MAX = 1.1

const RESERVE_MARGIN = 2.0

const HSL_SOLVERS = ["ma27", "ma57", "ma77", "ma86", "ma97"]

# Saved initializations
const INSTANCES_DIR = joinpath(@__DIR__, "instances")

const META_KEYS = [
    "dir", "gen-file", "bus-file", "G-file", "B-file", "S_max-file", "ratios-file",
    "num-periods", "mins-per-period", "sigma", "seed", "zonal-demand"
]

const INIT_SETTING_KEYS = [
    "init-tol", "opflow-tol", "rounding-tol", "cuc-max-iter", "opflow-max-iter",
    "linear-solver", "barrier"
]

macro unpack_struct(T, inst)
    fields = fieldnames(Core.eval(__module__, T))
    obj = gensym(:obj)
    assignments = [:($(esc(field)) = $obj.$field) for field in fields]
    return quote
        $obj = $(esc(inst))
        $(assignments...)
        nothing
    end
end

include(joinpath(@__DIR__, "..", "..", "solver_helpers", "demand_transform.jl"))

# ============================================================================
# Structs / Enums
# ============================================================================

@enum GeneratorState OFF ON NOT_GENERATOR

@kwdef mutable struct SolverConfig
    max_wall_time::Float64 = MINS_PER_PERIOD * 60.0
    cuc_max_iter::Int64 = 100000
    opflow_max_iter::Int64 = 100000

    cuc_tol::Float64 = 1e-3           # Solver tolerance
    init_tol::Float64 = 1e-3          # Initialization's continuous relaxation tolerance
    opflow_tol::Float64 = 1e-3        # Opflow solver tolerance
    rounding_tol::Float64 = 1e-3      # Tolerance for the rounding stage
    bound_tol::Float64 = 1e-6         # Allowed slack past a variable bound

    linear_solver = MadNLP.MumpsSolver
    barrier = MadNLP.QualityFunctionUpdate()
    print_level = MadNLP.WARN
end

@kwdef mutable struct Bus
    coef_a::Float64 = 0.0
    coef_b::Float64 = 0.0
    coef_c::Float64 = 0.0

    Pmin::Float64 = 0.0
    Pmax::Float64 = 0.0
    Qmin::Float64 = 0.0
    Qmax::Float64 = 0.0
    effective_Pmax::Float64 = 0.0 # Current power plus how much we can increase generation in 1 period
    effective_Pmin::Float64 = 0.0 # Current power minus how much we can decrease generation in 1 period

    Pd::Float64 = 0.0 # Base demand from bus.csv, scaled by ratios to get each period's demand
    Qd::Float64 = 0.0

    zone::Int64 = 0 # Which zone this bus is in

    state::GeneratorState = NOT_GENERATOR

    start_p::Float64 = 0.0
    start_q::Float64 = 0.0
    start_V::Float64 = 1.0
    start_θ::Float64 = 0.0

    operational_up::Float64 = 0.0 # While running, how much can we increase power by in 1 period?
    operational_down::Float64 = 0.0 # While running, how much can we decrease power by in 1 period?

    forecast_Pd::Vector{Float64} = Float64[] # inclusive of current Pd
    forecast_Qd::Vector{Float64} = Float64[] # inclusive of current Qd

    og_Pd::Float64 = 0.0
    og_Qd::Float64 = 0.0

    # Set by prepare_demand!
    Pd_start::Float64 = 0.0
    Pd_max::Float64 = 0.0
    Pd_min::Float64 = 0.0

    Qd_start::Float64 = 0.0
    Qd_max::Float64 = 0.0
    Qd_min::Float64 = 0.0

    r_max::Float64 = 0.0
    C::Float64 = 0.0
    C_max::Float64 = 0.0
    C_min::Float64 = 0.0
    start_r::Float64 = 0.0
end

@kwdef mutable struct UnitCommitmentInstance
    solver_config::SolverConfig = SolverConfig()

    buses::Vector{Bus} = Bus[]
    gens::Vector{Int64} = Int64[] # Only on generators after simplifyInstance!
    batteries::Vector{Int64} = Int64[]
    T::Int64 = 0 # Number of solved periods

    graph::SimpleGraph{Int64} = SimpleGraph()
    G::SparseMatrixCSC{Float64, Int64} = spzeros(Float64, Int64, 0, 0)
    B::SparseMatrixCSC{Float64, Int64} = spzeros(Float64, Int64, 0, 0)
    G_sh::Vector{Float64} = Float64[]
    B_sh::Vector{Float64} = Float64[]
    S_max::SparseMatrixCSC{Float64, Int64} = spzeros(Float64, Int64, 0, 0)

    # Data useful for initializing per-edge variables, e.g. P[i,j]
    edge_list::Vector{Graphs.SimpleEdge{Int64}} = Graphs.SimpleEdge{Int64}[]
    ij_to_k::Dict{Tuple{Int,Int},Int} = Dict{Tuple{Int,Int},Int}()

    # Hot start values
    start_Pij::Vector{Float64} = Float64[]
    start_Qij::Vector{Float64} = Float64[]

    forecast_total_Pd::Vector{Float64} = Float64[]
    forecast_total_Qd::Vector{Float64} = Float64[]

    prev_total_Pd::Float64 = 0.0
end

# ============================================================================
# Optimization Functions
# ============================================================================

macro add_startCase_init!()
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
        y[idx] * p_g[idx] - buses[i].Pd_start ==
        G_sh[i] * V[i]^2 + sum(P[ij_to_k[(i,j)]] for j in neighbors(graph, i); init=0.0)
    )
    @constraint(model, [idx in eachindex(gens), i=gens[idx]],
        y[idx] * q_g[idx] - buses[i].Qd_start ==
        -B_sh[i] * V[i]^2 + sum(Q[ij_to_k[(i,j)]] for j in neighbors(graph, i); init=0.0)
    )

    # Handle the indices that aren't producing
    not_producing = setdiff(eachindex(buses), gens)
    @constraint(model, [i in not_producing],
        -buses[i].Pd_start ==
        G_sh[i] * V[i]^2 + sum(P[ij_to_k[(i,j)]] for j in neighbors(graph, i); init=0.0)
    )
    @constraint(model, [i in not_producing],
        -buses[i].Qd_start ==
        -B_sh[i] * V[i]^2 + sum(Q[ij_to_k[(i,j)]] for j in neighbors(graph, i); init=0.0)
    )
end)
end

# Same as the average case, but with max forecast demand
macro add_maxCase_init!()
esc(quote
    # Power generation
    @variable(model,
        buses[gens[idx]].Pmin <= max_p_g[idx in eachindex(gens)] <= buses[gens[idx]].Pmax,
    )
    @variable(model,
        buses[gens[idx]].Qmin <= max_q_g[idx in eachindex(gens)] <= buses[gens[idx]].Qmax,
    )

    # For edge (i,j)
    # P[(i,j)]: power from i to j, measured at node i
    @variable(model, max_P[k in eachindex(edge_list)], start=start_Pij[k])
    @variable(model, max_Q[k in eachindex(edge_list)], start=start_Qij[k])

    @variable(model, V_MIN <= max_V[i in eachindex(buses)] <= V_MAX, start=buses[i].start_V)
    @variable(model, max_θ[i in eachindex(buses)], start=buses[i].start_θ)

    # Reference angle
    @constraint(model, max_θ[1] == 0.0)

    # Physics constraints
    @constraint(model, [k in eachindex(edge_list), i=src(edge_list[k]), j=dst(edge_list[k])],
        max_P[k] == -G[i,j] * max_V[i]^2 +
        max_V[i] * max_V[j] * (
            G[i,j] * cos(max_θ[i] - max_θ[j]) + B[i,j] * sin(max_θ[i] - max_θ[j])
        )
    )
    @constraint(model, [k in eachindex(edge_list), i=src(edge_list[k]), j=dst(edge_list[k])],
        max_Q[k] == B[i,j] * max_V[i]^2 +
        max_V[i] * max_V[j] * (
            G[i,j] * sin(max_θ[i] - max_θ[j]) - B[i,j] * cos(max_θ[i] - max_θ[j])
        )
    )

    # Thermal constraints
    @constraint(model, [k in eachindex(edge_list), i=src(edge_list[k]), j=dst(edge_list[k]); S_max[i,j] > 0],
        max_P[k]^2 + max_Q[k]^2 <= S_max[i,j]^2
    )

    # Power in == power out constraints, for different types of buses

    # All generators
    @constraint(model, [idx in eachindex(gens), i=gens[idx]], # idx is local, i is global
        y[idx] * max_p_g[idx] - buses[i].Pd_max ==
        G_sh[i] * max_V[i]^2 + sum(max_P[ij_to_k[(i,j)]] for j in neighbors(graph, i); init=0.0)
    )
    @constraint(model, [idx in eachindex(gens), i=gens[idx]],
        y[idx] * max_q_g[idx] - buses[i].Qd_max ==
        -B_sh[i] * max_V[i]^2 + sum(max_Q[ij_to_k[(i,j)]] for j in neighbors(graph, i); init=0.0)
    )

    # Handle the indices that aren't producing
    not_producing = setdiff(eachindex(buses), gens)
    @constraint(model, [i in not_producing],
        -buses[i].Pd_max ==
        G_sh[i] * max_V[i]^2 + sum(max_P[ij_to_k[(i,j)]] for j in neighbors(graph, i); init=0.0)
    )
    @constraint(model, [i in not_producing],
        -buses[i].Qd_max ==
        -B_sh[i] * max_V[i]^2 + sum(max_Q[ij_to_k[(i,j)]] for j in neighbors(graph, i); init=0.0)
    )
end)
end

# Same as the average case, but with min forecast demand
macro add_minCase_init!()
esc(quote
    # Power generation
    @variable(model,
        buses[gens[idx]].Pmin <= min_p_g[idx in eachindex(gens)] <= buses[gens[idx]].Pmax,
    )
    @variable(model,
        buses[gens[idx]].Qmin <= min_q_g[idx in eachindex(gens)] <= buses[gens[idx]].Qmax,
    )

    # For edge (i,j)
    # P[(i,j)]: power from i to j, measured at node i
    @variable(model, min_P[k in eachindex(edge_list)], start=start_Pij[k])
    @variable(model, min_Q[k in eachindex(edge_list)], start=start_Qij[k])

    @variable(model, V_MIN <= min_V[i in eachindex(buses)] <= V_MAX, start=buses[i].start_V)
    @variable(model, min_θ[i in eachindex(buses)], start=buses[i].start_θ)

    # Reference angle
    @constraint(model, min_θ[1] == 0.0)

    # Physics constraints
    @constraint(model, [k in eachindex(edge_list), i=src(edge_list[k]), j=dst(edge_list[k])],
        min_P[k] == -G[i,j] * min_V[i]^2 +
        min_V[i] * min_V[j] * (
            G[i,j] * cos(min_θ[i] - min_θ[j]) + B[i,j] * sin(min_θ[i] - min_θ[j])
        )
    )
    @constraint(model, [k in eachindex(edge_list), i=src(edge_list[k]), j=dst(edge_list[k])],
        min_Q[k] == B[i,j] * min_V[i]^2 +
        min_V[i] * min_V[j] * (
            G[i,j] * sin(min_θ[i] - min_θ[j]) - B[i,j] * cos(min_θ[i] - min_θ[j])
        )
    )

    # Thermal constraints
    @constraint(model, [k in eachindex(edge_list), i=src(edge_list[k]), j=dst(edge_list[k]); S_max[i,j] > 0],
        min_P[k]^2 + min_Q[k]^2 <= S_max[i,j]^2
    )

    # Power in == power out constraints, for different types of buses

    # All generators
    @constraint(model, [idx in eachindex(gens), i=gens[idx]], # idx is local, i is global
        y[idx] * min_p_g[idx] - buses[i].Pd_min ==
        G_sh[i] * min_V[i]^2 + sum(min_P[ij_to_k[(i,j)]] for j in neighbors(graph, i); init=0.0)
    )
    @constraint(model, [idx in eachindex(gens), i=gens[idx]],
        y[idx] * min_q_g[idx] - buses[i].Qd_min ==
        -B_sh[i] * min_V[i]^2 + sum(min_Q[ij_to_k[(i,j)]] for j in neighbors(graph, i); init=0.0)
    )

    # Handle the indices that aren't producing
    not_producing = setdiff(eachindex(buses), gens)
    @constraint(model, [i in not_producing],
        -buses[i].Pd_min ==
        G_sh[i] * min_V[i]^2 + sum(min_P[ij_to_k[(i,j)]] for j in neighbors(graph, i); init=0.0)
    )
    @constraint(model, [i in not_producing],
        -buses[i].Qd_min ==
        -B_sh[i] * min_V[i]^2 + sum(min_Q[ij_to_k[(i,j)]] for j in neighbors(graph, i); init=0.0)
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
            "tol" => solver_config.init_tol,
            "acceptable_tol" => solver_config.init_tol,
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
    @add_startCase_init!()
    @add_maxCase_init!()
    @add_minCase_init!()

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
    end
    for i in gens_sorted[last_fractional+1:end]
        buses[i].state = OFF
    end

    optimal_flow_init!(inst, gens_sorted[1:last_fractional])
end

# Same as the opflow base case, but with max forecast demand
macro opflow_maxCase_init!()
esc(quote
    # On & selected power generation, real and reactive
    @variable(model,
        buses[selected_indices[idx]].Pmin <= max_p_g[idx in eachindex(selected_indices)] <= buses[selected_indices[idx]].Pmax
    )
    @variable(model,
        buses[selected_indices[idx]].Qmin <= max_q_g[idx in eachindex(selected_indices)] <= buses[selected_indices[idx]].Qmax
    )

    # P[i,j]: power from i to j, measured at node i
    @variable(model, max_P[k in eachindex(edge_list)], start=start_Pij[k])
    @variable(model, max_Q[k in eachindex(edge_list)], start=start_Qij[k])

    @variable(model, V_MIN <= max_V[i in eachindex(buses)] <= V_MAX, start=buses[i].start_V)
    @variable(model, max_θ[i in eachindex(buses)], start=buses[i].start_θ)

    # Reference angle
    @constraint(model, max_θ[1] == 0.0)

    # Physics constraints
    @constraint(model, [k in eachindex(edge_list), i=src(edge_list[k]), j=dst(edge_list[k])],
        max_P[k] == -G[i,j] * max_V[i]^2 +
        max_V[i] * max_V[j] * (
            G[i,j] * cos(max_θ[i] - max_θ[j]) + B[i,j] * sin(max_θ[i] - max_θ[j])
        )
    )
    @constraint(model, [k in eachindex(edge_list), i=src(edge_list[k]), j=dst(edge_list[k])],
        max_Q[k] == B[i,j] * max_V[i]^2 +
        max_V[i] * max_V[j] * (
            G[i,j] * sin(max_θ[i] - max_θ[j]) - B[i,j] * cos(max_θ[i] - max_θ[j])
        )
    )

    # Thermal constraint
    @constraint(model, [k in eachindex(edge_list), i=src(edge_list[k]), j=dst(edge_list[k]); S_max[i,j] > 0],
        max_P[k]^2 + max_Q[k]^2 <= S_max[i,j]^2
    )

    # Power balance constraints for SELECTED generators
    @constraint(model, [idx in eachindex(selected_indices), i=selected_indices[idx]],
        max_p_g[idx] - buses[i].Pd_max ==
        G_sh[i] * max_V[i]^2 + sum(max_P[ij_to_k[(i,j)]] for j in neighbors(graph, i); init=0.0)
    )
    @constraint(model, [idx in eachindex(selected_indices), i=selected_indices[idx]],
        max_q_g[idx] - buses[i].Qd_max ==
        -B_sh[i] * max_V[i]^2 + sum(max_Q[ij_to_k[(i,j)]] for j in neighbors(graph, i); init=0.0)
    )

    # Power balance constraints for unselected buses
    not_selected = setdiff(eachindex(buses), selected_indices)
    @constraint(model, [i in not_selected],
        -buses[i].Pd_max ==
        G_sh[i] * max_V[i]^2 + sum(max_P[ij_to_k[(i,j)]] for j in neighbors(graph, i); init=0.0)
    )
    @constraint(model, [i in not_selected],
        -buses[i].Qd_max ==
        -B_sh[i] * max_V[i]^2 + sum(max_Q[ij_to_k[(i,j)]] for j in neighbors(graph, i); init=0.0)
    )
end)
end

# Same as the opflow base case, but with min forecast demand
macro opflow_minCase_init!()
esc(quote
    # On & selected power generation, real and reactive
    @variable(model,
        buses[selected_indices[idx]].Pmin <= min_p_g[idx in eachindex(selected_indices)] <= buses[selected_indices[idx]].Pmax
    )
    @variable(model,
        buses[selected_indices[idx]].Qmin <= min_q_g[idx in eachindex(selected_indices)] <= buses[selected_indices[idx]].Qmax
    )

    # P[i,j]: power from i to j, measured at node i
    @variable(model, min_P[k in eachindex(edge_list)], start=start_Pij[k])
    @variable(model, min_Q[k in eachindex(edge_list)], start=start_Qij[k])

    @variable(model, V_MIN <= min_V[i in eachindex(buses)] <= V_MAX, start=buses[i].start_V)
    @variable(model, min_θ[i in eachindex(buses)], start=buses[i].start_θ)

    # Reference angle
    @constraint(model, min_θ[1] == 0.0)

    # Physics constraints
    @constraint(model, [k in eachindex(edge_list), i=src(edge_list[k]), j=dst(edge_list[k])],
        min_P[k] == -G[i,j] * min_V[i]^2 +
        min_V[i] * min_V[j] * (
            G[i,j] * cos(min_θ[i] - min_θ[j]) + B[i,j] * sin(min_θ[i] - min_θ[j])
        )
    )
    @constraint(model, [k in eachindex(edge_list), i=src(edge_list[k]), j=dst(edge_list[k])],
        min_Q[k] == B[i,j] * min_V[i]^2 +
        min_V[i] * min_V[j] * (
            G[i,j] * sin(min_θ[i] - min_θ[j]) - B[i,j] * cos(min_θ[i] - min_θ[j])
        )
    )

    # Thermal constraint
    @constraint(model, [k in eachindex(edge_list), i=src(edge_list[k]), j=dst(edge_list[k]); S_max[i,j] > 0],
        min_P[k]^2 + min_Q[k]^2 <= S_max[i,j]^2
    )

    # Power balance constraints for SELECTED generators
    @constraint(model, [idx in eachindex(selected_indices), i=selected_indices[idx]],
        min_p_g[idx] - buses[i].Pd_min ==
        G_sh[i] * min_V[i]^2 + sum(min_P[ij_to_k[(i,j)]] for j in neighbors(graph, i); init=0.0)
    )
    @constraint(model, [idx in eachindex(selected_indices), i=selected_indices[idx]],
        min_q_g[idx] - buses[i].Qd_min ==
        -B_sh[i] * min_V[i]^2 + sum(min_Q[ij_to_k[(i,j)]] for j in neighbors(graph, i); init=0.0)
    )

    # Power balance constraints for unselected buses
    not_selected = setdiff(eachindex(buses), selected_indices)
    @constraint(model, [i in not_selected],
        -buses[i].Pd_min ==
        G_sh[i] * min_V[i]^2 + sum(min_P[ij_to_k[(i,j)]] for j in neighbors(graph, i); init=0.0)
    )
    @constraint(model, [i in not_selected],
        -buses[i].Qd_min ==
        -B_sh[i] * min_V[i]^2 + sum(min_Q[ij_to_k[(i,j)]] for j in neighbors(graph, i); init=0.0)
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
        p_g[idx] - buses[i].Pd_start ==
        G_sh[i] * V[i]^2 + sum(P[ij_to_k[(i,j)]] for j in neighbors(graph, i); init=0.0)
    )
    @constraint(model, [idx in eachindex(selected_indices), i=selected_indices[idx]],
        q_g[idx] - buses[i].Qd_start ==
        -B_sh[i] * V[i]^2 + sum(Q[ij_to_k[(i,j)]] for j in neighbors(graph, i); init=0.0)
    )

    # Power balance constraints for unselected buses
    not_selected = setdiff(eachindex(buses), selected_indices)
    @constraint(model, [i in not_selected],
        -buses[i].Pd_start ==
        G_sh[i] * V[i]^2 + sum(P[ij_to_k[(i,j)]] for j in neighbors(graph, i); init=0.0)
    )
    @constraint(model, [i in not_selected],
        -buses[i].Qd_start ==
        -B_sh[i] * V[i]^2 + sum(Q[ij_to_k[(i,j)]] for j in neighbors(graph, i); init=0.0)
    )

    # Contingencies
    @opflow_maxCase_init!()
    @opflow_minCase_init!()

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

# ============================================================================
# Data Processing Functions
# ============================================================================

function simplifyInstance!(inst::UnitCommitmentInstance)
    off_gens = filter(i -> inst.buses[i].state == OFF, inst.gens)

    for i in off_gens
        bus = inst.buses[i]

        bus.coef_a = 0.0
        bus.coef_b = 0.0
        bus.coef_c = 0.0

        bus.Pmin = 0.0
        bus.Pmax = 0.0
        bus.Qmin = 0.0
        bus.Qmax = 0.0
        bus.effective_Pmax = 0.0
        bus.effective_Pmin = 0.0

        bus.state = NOT_GENERATOR

        bus.start_p = 0.0
        bus.start_q = 0.0

        bus.operational_up = 0.0
        bus.operational_down = 0.0
    end

    filter!(i -> i ∉ off_gens, inst.gens)
end

function load_network_data(G_filepath, B_filepath, S_filepath)
    G = MatrixMarket.mmread(G_filepath)
    B = MatrixMarket.mmread(B_filepath)
    S_max = MatrixMarket.mmread(S_filepath) ./ BASE_MVA # Normalize to per-unit

    # Build graph based off of nonzero B[i,j] values
    graph = SimpleGraph(size(B, 1))
    rows, cols, _ = findnz(B)
    for (i, j) in zip(rows, cols)
        i != j && add_edge!(graph, i, j)
    end

    return G, B, S_max, graph
end

function build_instance(yaml_args)
    global MINS_PER_PERIOD = get(yaml_args, "mins-per-period", 15)
    global HOURS_PER_PERIOD = MINS_PER_PERIOD / 60
    global NUM_PERIODS = get(yaml_args, "num-periods", 48)
    global charge_case = get(yaml_args, "charge-case", "C_FULL")

    println("Loading data...")

    dir = yaml_args["dir"]
    G, B, S_max, graph = load_network_data(
        joinpath(dir, yaml_args["G-file"]),
        joinpath(dir, yaml_args["B-file"]),
        joinpath(dir, yaml_args["S_max-file"])
    )
    gen_df = CSV.read(joinpath(dir, yaml_args["gen-file"]), DataFrame)
    demand_df = CSV.read(joinpath(dir, yaml_args["bus-file"]), DataFrame)
    batt_df = CSV.read(joinpath(dir, yaml_args["batt-file"]), DataFrame)

    buses = [ Bus() for _ in 1:size(G, 1) ]

    # Fill in info from generators
    # Input data is in MW, so we use BASE_MVA to convert to per unit
    for row in eachrow(gen_df)
        i = Int(row.bus)
        @assert(buses[i].state == NOT_GENERATOR) # At most 1 generator per bus
        @assert(row.mBase == BASE_MVA)

        buses[i].coef_a = row.coef_a * BASE_MVA^2 * HOURS_PER_PERIOD
        buses[i].coef_b = row.coef_b * BASE_MVA * HOURS_PER_PERIOD
        buses[i].coef_c = row.coef_c * HOURS_PER_PERIOD
        buses[i].Pmin = row.Pmin / BASE_MVA
        buses[i].Pmax = row.Pmax / BASE_MVA
        buses[i].Qmin = row.Qmin / BASE_MVA
        buses[i].Qmax = row.Qmax / BASE_MVA
        buses[i].state = row.Pg > 0.0 ? ON : OFF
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

        # Shunt values
        G[i,i] += row.Gs / BASE_MVA
        B[i,i] += row.Bs / BASE_MVA
    end

    # Fill in battery information
    has_cmin = hasproperty(batt_df, :C_min)
    batteries = Int64[]
    for row in eachrow(batt_df)
        i = Int(row.bus_i)
        @assert(i ∉ batteries) # At most 1 battery per bus
        push!(batteries, i)

        # C in per unit periods
        buses[i].r_max = row.PF / BASE_MVA
        buses[i].C = row[charge_case] / (HOURS_PER_PERIOD * BASE_MVA)
        buses[i].C_max = row.C_max / (HOURS_PER_PERIOD * BASE_MVA)
        buses[i].C_min = has_cmin ? row.C_min / (HOURS_PER_PERIOD * BASE_MVA) : 0.0
    end

    # Directed edges for per-edge variables
    edge_list = collect(edges(DiGraph(graph)))
    ij_to_k = Dict{Tuple{Int,Int},Int}()
    for (k, e) in enumerate(edge_list)
        ij_to_k[(src(e), dst(e))] = k
    end

    # Shunt values, row sums
    # Important that this happens after Gs, Bs values are read from bus.csv and added to G, B matrices
    G_sh = vec(sum(G; dims=2))
    B_sh = vec(sum(B; dims=2))

    inst = UnitCommitmentInstance(
        buses = buses,
        gens = [i for i in eachindex(buses) if buses[i].state != NOT_GENERATOR],
        batteries = batteries,
        T = NUM_PERIODS - 1, # Period 1 is the initialization
        graph = graph,
        G = G,
        B = B,
        G_sh = G_sh,
        B_sh = B_sh,
        S_max = S_max,
        edge_list = edge_list,
        ij_to_k = ij_to_k,
        start_Pij = zeros(length(edge_list)),
        start_Qij = zeros(length(edge_list))
    )

    # Must happen before simplifyInstance!
    ratios = get_ratios(yaml_args["ratios-file"], inst)

    println("Loaded $(length(inst.buses)) buses")

    # Important that this is called after the globals are set above
    init_solver_config!(inst, yaml_args)

    prepare_demand!(inst, ratios, NUM_PERIODS, transform=get(yaml_args, "zonal-demand", false),
                    σ=get(yaml_args, "sigma", DEFAULT_DEMAND_SIGMA), seed=get(yaml_args, "seed", DEFAULT_DEMAND_SEED),
                    max_lag=max_lag_periods(yaml_args))

    return inst, ratios
end

function get_ratios(ratios_fp, inst::UnitCommitmentInstance)
    # Gives the ratio, relative to a base period, that the current demand should be scaled by
    ratios = parse.(Float64, readlines(ratios_fp)) # Important that the file has no trailing newline

    base_total_demand = sum(bus.Pd for bus in inst.buses)
    total_capacity = sum(bus.Pmax for bus in inst.buses)

    ratios .*= total_capacity / (RESERVE_MARGIN * base_total_demand * maximum(ratios))

    return ratios
end

# ============================================================================
# Command Line Interface / Config
# ============================================================================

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

function init_solver_config!(inst::UnitCommitmentInstance, yaml_args)
    config = inst.solver_config

    config.max_wall_time = get(yaml_args, "max-wall-time", MINS_PER_PERIOD * 60.0) # In seconds
    config.cuc_max_iter = get(yaml_args, "cuc-max-iter", 100_000)
    config.opflow_max_iter = get(yaml_args, "opflow-max-iter", 100_000)

    config.cuc_tol = get(yaml_args, "cuc-tol", 1e-3)
    # Default to cuc-tol
    config.init_tol = get(yaml_args, "init-tol", config.cuc_tol)
    config.opflow_tol = get(yaml_args, "opflow-tol", config.init_tol)
    config.rounding_tol = get(yaml_args, "rounding-tol", config.init_tol)

    s_linear_solver = lowercase(get(yaml_args, "linear-solver", "mumps"))
    if s_linear_solver ∈ HSL_SOLVERS
        HSL.LIBHSL_isfunctional() || error("LIBHSL not functional.")
    end
    config.linear_solver = if s_linear_solver == "mumps"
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
    config.barrier = if s_barrier == "qfu"
        MadNLP.QualityFunctionUpdate()
    elseif s_barrier == "loqo"
        MadNLP.LOQOUpdate()
    elseif s_barrier == "monotone"
        MadNLP.MonotoneUpdate()
    else
        error("Barrier method '$(s_barrier)' is not available.\nAvailable: {QFU, LOQO, MONOTONE}")
    end

    s_print_level = lowercase(get(yaml_args, "print-level", "warn"))
    config.print_level = if s_print_level == "warn"
        MadNLP.WARN
    elseif s_print_level == "error"
        MadNLP.ERROR
    elseif s_print_level == "info"
        MadNLP.INFO
    else
        error("Print level '$(s_print_level)' is not available.\nAvailable: {ERROR, WARN, INFO}")
    end
end

# ============================================================================
# Saving / Loading the Initialization
# ============================================================================

function demand_settings(yaml_args)
    zonal = get(yaml_args, "zonal-demand", false)
    return Dict{String,Any}(
        "zonal-demand" => zonal,
        "sigma" => zonal ? get(yaml_args, "sigma", DEFAULT_DEMAND_SIGMA) : nothing,
        "seed" => zonal ? get(yaml_args, "seed", DEFAULT_DEMAND_SEED) : nothing,
        "max-lag-mins" => zonal && max_lag_mins(yaml_args) > 0 ? max_lag_mins(yaml_args) : nothing,
    )
end

max_lag_mins(yaml_args) = get(yaml_args, "max-lag-mins", DEFAULT_DEMAND_MAX_LAG_MINS)

function max_lag_periods(yaml_args)
    mins = max_lag_mins(yaml_args)
    mins % MINS_PER_PERIOD == 0 || error("max-lag-mins ($(mins)) must be a multiple of mins-per-period ($(MINS_PER_PERIOD))")
    return mins ÷ MINS_PER_PERIOD
end

function instance_dir(yaml_args)
    haskey(yaml_args, "init-dir") && return abspath(yaml_args["init-dir"])
    scenario = "scenario_" * last(splitpath(normpath(yaml_args["dir"])))
    demand = demand_settings(yaml_args)
    demand_dir = demand["zonal-demand"] ? joinpath("zonalDemand", "seed_$(demand["seed"])") : "sysDemand"
    isnothing(demand["max-lag-mins"]) || (demand_dir = joinpath(demand_dir, "lag_$(demand["max-lag-mins"])"))
    return joinpath(INSTANCES_DIR, scenario, string(get(yaml_args, "num-periods", 48)), demand_dir)
end

function save_init(inst::UnitCommitmentInstance, yaml_args, init_time_s)
    # Must run before simplifyInstance!
    out_dir = instance_dir(yaml_args)
    mkpath(out_dir)

    buses_df = DataFrame(
        bus = collect(eachindex(inst.buses)),
        state = [string(bus.state) for bus in inst.buses],
        start_p = [bus.start_p for bus in inst.buses],
        start_q = [bus.start_q for bus in inst.buses],
        start_V = [bus.start_V for bus in inst.buses],
        start_theta = [bus.start_θ for bus in inst.buses] # Don't use unicode here because we'll need to process the CSV with Python
    )

    edges_df = DataFrame(
        from = [src(e) for e in inst.edge_list],
        to = [dst(e) for e in inst.edge_list],
        Pij = inst.start_Pij,
        Qij = inst.start_Qij
    )

    meta = Dict{String,Any}(k => get(yaml_args, k, nothing) for k in [META_KEYS; INIT_SETTING_KEYS])
    meta["init-tol"] = inst.solver_config.init_tol
    meta["opflow-tol"] = inst.solver_config.opflow_tol
    meta["rounding-tol"] = inst.solver_config.rounding_tol
    meta["init-time-s"] = init_time_s
    merge!(meta, demand_settings(yaml_args))

    CSV.write(joinpath(out_dir, "buses.csv"), buses_df)
    CSV.write(joinpath(out_dir, "edges.csv"), edges_df)
    YAML.write_file(joinpath(out_dir, "meta.yaml"), meta)

    println("Saved initialization to $(out_dir)")
end

function apply_init!(inst::UnitCommitmentInstance, yaml_args)
    in_dir = instance_dir(yaml_args)
    meta = YAML.load_file(joinpath(in_dir, "meta.yaml"))

    # Check saved init matches this run
    current = Dict{String,Any}(k => get(yaml_args, k, nothing) for k in META_KEYS)
    merge!(current, demand_settings(yaml_args))
    for (k, v) in current
        saved = get(meta, k, nothing)
        saved == v || error(
            "Saved initialization at $(in_dir) was made with $(k) = $(repr(saved)), but this run has $(repr(v))"
        )
    end

    buses_df = CSV.read(joinpath(in_dir, "buses.csv"), DataFrame)
    edges_df = CSV.read(joinpath(in_dir, "edges.csv"), DataFrame)

    nrow(buses_df) == length(inst.buses) || error(
        "Saved initialization has $(nrow(buses_df)) buses, the data has $(length(inst.buses))"
    )
    nrow(edges_df) == length(inst.edge_list) || error(
        "Saved initialization has $(nrow(edges_df)) edges, the data has $(length(inst.edge_list))"
    )

    state_by_name = Dict(string(s) => s for s in instances(GeneratorState))

    for row in eachrow(buses_df)
        bus = inst.buses[row.bus]
        bus.state = state_by_name[String(row.state)]
        bus.start_p = row.start_p
        bus.start_q = row.start_q
        bus.start_V = row.start_V
        bus.start_θ = row.start_theta
    end

    saved_gens = [row.bus for row in eachrow(buses_df) if String(row.state) != string(NOT_GENERATOR)]
    Set(saved_gens) == Set(inst.gens) || error("Saved initialization's generators don't match the data's generators")

    for row in eachrow(edges_df)
        k = inst.ij_to_k[(row.from, row.to)]
        inst.start_Pij[k] = row.Pij
        inst.start_Qij[k] = row.Qij
    end

    println("Loaded initialization from $(in_dir) (originally took $(round(meta["init-time-s"]; digits=S_DIGITS))s)")
end

# ============================================================================
# Entry Points
# ============================================================================

function generate_instance(yaml_args)
    inst, ratios = build_instance(yaml_args)

    println("Initializing...")
    init_time_s = @elapsed initialize!(inst)
    println("Initialization complete in $(round(init_time_s; digits=S_DIGITS))s\n")

    save_init(inst, yaml_args, init_time_s)

    # Drop off generators
    simplifyInstance!(inst)

    return inst, ratios
end

function load_instance(yaml_args)
    inst, ratios = build_instance(yaml_args)

    apply_init!(inst, yaml_args)

    # Drop off generators
    simplifyInstance!(inst)

    return inst, ratios
end
