module BattTSD
    include("../solver_helpers/batt_decision.jl")
end


function get_system_mc(inst::UnitCommitmentInstance, targs, battZonesIdxs)
    @unpack_struct(UnitCommitmentInstance, inst)

    # similar to isapprox function
    # small tolerance is introduced to compute dual
    targ_tol = max.((solver_config.bound_tol) .* abs.(targs), solver_config.bound_tol)
    attempts = 3

    for attempt in 1:attempts
        model = Model(
            optimizer_with_attributes(
                MadNLP.Optimizer,
                "linear_solver" => solver_config.linear_solver,
                "nlp_scaling" => true,
                "print_level" => solver_config.print_level,
                "max_iter" => solver_config.cuc_max_iter,
                "max_wall_time" => solver_config.max_wall_time,
                "tol" => 1e-6,
                "acceptable_tol" => 1e-6,
                "barrier" => solver_config.barrier
            )
        )
        set_string_names_on_creation(model, false)

        @variable(model,
            buses[gens[idx]].effective_Pmin <= p_g[idx in eachindex(gens)] <= buses[gens[idx]].effective_Pmax,
            start = buses[gens[idx]].start_p
        )
        @variable(model,
            buses[gens[idx]].Qmin <= q_g[idx in eachindex(gens)] <= buses[gens[idx]].Qmax,
            start = buses[gens[idx]].start_q
        )


        @variable(model,
            max(-buses[batteries[i]].r_max, buses[batteries[i]].C - buses[batteries[i]].C_max) <=
            r[i in eachindex(batteries)] <=
            min(buses[batteries[i]].r_max, buses[batteries[i]].C - buses[batteries[i]].C_min)
        )

        @expression(model, BF[z in eachindex(battZonesIdxs)], sum(r[idx] for idx in battZonesIdxs[z]; init = 0.0))

        targ_band = @constraint(model, [z in eachindex(battZonesIdxs)], targs[z] - targ_tol[z] <= BF[z] <= targs[z] + targ_tol[z])

        @variable(model, P[k in eachindex(edge_list)], start=start_Pij[k])
        @variable(model, Q[k in eachindex(edge_list)], start=start_Qij[k])

        @variable(model, V_MIN <= V[i in eachindex(buses)] <= V_MAX, start=buses[i].start_V)
        @variable(model, θ[i in eachindex(buses)], start=buses[i].start_θ)

        @constraint(model, θ[1] == 0.0)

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

        @constraint(model, [k in eachindex(edge_list), i=src(edge_list[k]), j=dst(edge_list[k]); S_max[i,j] > 0],
            P[k]^2 + Q[k]^2 <= S_max[i,j]^2
        )

        busFlowP = [zero(AffExpr) for _ in eachindex(buses)]
        busFlowQ = [zero(AffExpr) for _ in eachindex(buses)]
        for (idx, i) in enumerate(gens)
            add_to_expression!(busFlowP[i], 1.0, p_g[idx])
            add_to_expression!(busFlowQ[i], 1.0, q_g[idx])
        end
        for (idx, i) in enumerate(batteries)
            add_to_expression!(busFlowP[i], r[idx])
        end

        @constraint(model, [i in eachindex(buses)],
            busFlowP[i] - buses[i].Pd ==
            G_sh[i] * V[i]^2 + sum(P[ij_to_k[(i,j)]] for j in neighbors(graph, i); init=0.0)
        )
        @constraint(model, [i in eachindex(buses)],
            busFlowQ[i] - buses[i].Qd ==
            -B_sh[i] * V[i]^2 + sum(Q[ij_to_k[(i,j)]] for j in neighbors(graph, i); init=0.0)
        )

        cost_expr = @expression(model,
            sum(
                buses[gens[idx]].coef_a * p_g[idx]^2 +
                buses[gens[idx]].coef_b * p_g[idx] +
                buses[gens[idx]].coef_c
                for idx in eachindex(gens);
                init = 0.0
            )
        )
        @objective(model, Min, cost_expr)

        optimize!(model)

        if result_count(model) > 0 && primal_status(model) == MOI.FEASIBLE_POINT
            return -dual.(targ_band)
        end

        println(stderr, "\nMadNLP failed to solve the free-battery OPF presolve (targs = $(targs), targ_tol = $(targ_tol)).")
        println(stderr, "Termination status: ", termination_status(model))
        println(stderr, "Raw status:         ", raw_status(model))

        # Fallback in case of infeasibility
        if attempt < attempts
            targ_tol .*= 10.0
            println(stderr, "Retrying the presolve with targ_tol = $(targ_tol) (attempt $(attempt + 1) of $(attempts))")
        end
    end

    error("OPF presolve failed $(attempts) times for targs = $(targs), last targ_tol = $(targ_tol)")
end

function solve_period_TSD(inst::UnitCommitmentInstance, battZonesIdxs, lookahead)
    @unpack_struct(UnitCommitmentInstance, inst)

    targs, _, _ = BattTSD.batteryDecision(inst, lookahead)

    MC_opt = get_system_mc(inst, targs, battZonesIdxs)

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
    set_string_names_on_creation(model, false)

    @variable(model,
        buses[gens[idx]].effective_Pmin <= p_g[idx in eachindex(gens)] <= buses[gens[idx]].effective_Pmax,
        start = buses[gens[idx]].start_p
    )
    @variable(model,
        buses[gens[idx]].Qmin <= q_g[idx in eachindex(gens)] <= buses[gens[idx]].Qmax,
        start = buses[gens[idx]].start_q
    )

    @variable(model,
        max(-buses[batteries[i]].r_max, buses[batteries[i]].C - buses[batteries[i]].C_max) <=
        r[i in eachindex(batteries)] <=
        min(buses[batteries[i]].r_max, buses[batteries[i]].C - buses[batteries[i]].C_min),
        start = 0.0
    )

    @expression(model, BF[z in eachindex(battZonesIdxs)], sum(r[idx] for idx in battZonesIdxs[z]; init = 0.0))

    cost_expr = @expression(model,
        sum(
            buses[gens[idx]].coef_a * p_g[idx]^2 +
            buses[gens[idx]].coef_b * p_g[idx] +
            buses[gens[idx]].coef_c
            for idx in eachindex(gens);
            init = 0.0
        )
    )

    @variable(model, P[k in eachindex(edge_list)], start=start_Pij[k])
    @variable(model, Q[k in eachindex(edge_list)], start=start_Qij[k])

    @variable(model, V_MIN <= V[i in eachindex(buses)] <= V_MAX, start=buses[i].start_V)
    @variable(model, θ[i in eachindex(buses)], start=buses[i].start_θ)

    @constraint(model, θ[1] == 0.0)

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

    @constraint(model, [k in eachindex(edge_list), i=src(edge_list[k]), j=dst(edge_list[k]); S_max[i,j] > 0],
        P[k]^2 + Q[k]^2 <= S_max[i,j]^2
    )

    busFlowP = [zero(AffExpr) for _ in eachindex(buses)]
    busFlowQ = [zero(AffExpr) for _ in eachindex(buses)]
    for (idx, i) in enumerate(gens)
        add_to_expression!(busFlowP[i], 1.0, p_g[idx])
        add_to_expression!(busFlowQ[i], 1.0, q_g[idx])
    end
    for (idx, i) in enumerate(batteries)
        add_to_expression!(busFlowP[i], r[idx])
    end

    @constraint(model, [i in eachindex(buses)],
        busFlowP[i] - buses[i].Pd ==
        G_sh[i] * V[i]^2 + sum(P[ij_to_k[(i,j)]] for j in neighbors(graph, i); init=0.0)
    )
    @constraint(model, [i in eachindex(buses)],
        busFlowQ[i] - buses[i].Qd ==
        -B_sh[i] * V[i]^2 + sum(Q[ij_to_k[(i,j)]] for j in neighbors(graph, i); init=0.0)
    )

    @objective(model, Min, cost_expr + sum(BF[z] * MC_opt[z] for z in eachindex(battZonesIdxs)))

    optimize!(model)

    if !(result_count(model) > 0 && primal_status(model) == MOI.FEASIBLE_POINT)
        println(stderr, "\nMadNLP failed to solve the period.")
        println(stderr, solution_summary(model))
        error("TSD period solve failed")
    end

    return (
        status = string(termination_status(model)),
        cost = value(cost_expr),
        p_g = value.(p_g),
        q_g = value.(q_g),
        V = value.(V),
        θ = value.(θ),
        Pij = value.(P),
        Qij = value.(Q),
        r = value.(r),
        targ = sum(targs)
    )
end

function run_TSD(inst::UnitCommitmentInstance, yaml_args, results_filename)
    @assert(
        all(inst.buses[i].state == ON for i in inst.gens)
    )

    zonal_demand = get(yaml_args, "zonal-demand", false)
    println("TSD: zonal-demand = $(zonal_demand)")
    lookahead = yaml_args["lookahead-periods"]
    println("TSD: lookahead-periods = $(lookahead)")

    results = DataFrame(
        period = Int[],
        total_Pd = Float64[],
        cost = Float64[],
        runtime = Float64[],
        targ = Float64[],
        status = String[]
    )

    batt_state_log = zeros(Float64, NUM_PERIODS - 1, length(inst.batteries))

    battZonesIdxs = [findall(in(zone), inst.batteries) for zone in BattTSD.get_zone_groupings(inst)]
    
    for period in 2:NUM_PERIODS
        println("Solving period $(period)...")

        for bus in inst.buses
            bus.Pd = bus.forecast_Pd[1]
            bus.Qd = bus.forecast_Qd[1]

            bus.effective_Pmin = max(bus.Pmin, bus.start_p - bus.operational_down)
            bus.effective_Pmax = min(bus.Pmax, bus.start_p + bus.operational_up)
        end

        period_time_s = @elapsed sol = solve_period_TSD(inst, battZonesIdxs, lookahead)

        push!(results, (
            period = period,
            total_Pd = sum(bus.Pd for bus in inst.buses; init=0.0) * BASE_MVA,
            cost = sol.cost,
            runtime = period_time_s,
            targ = sol.targ * BASE_MVA,
            status = sol.status
        ))
        batt_state_log[period-1, :] .= sol.r

        partial_results = copy(results)
        for (idx, i) in enumerate(inst.batteries)
            partial_results[!, "batt_$(i)"] = batt_state_log[1:nrow(partial_results), idx]
        end
        CSV.write(results_filename, partial_results)

        for (idx, i) in enumerate(inst.gens)
            inst.buses[i].start_p = sol.p_g[idx]
            inst.buses[i].start_q = sol.q_g[idx]
        end
        for i in eachindex(inst.buses)
            inst.buses[i].start_V = sol.V[i]
            inst.buses[i].start_θ = sol.θ[i]
        end
        inst.start_Pij .= sol.Pij
        inst.start_Qij .= sol.Qij

        for (idx, i) in enumerate(inst.batteries)
            bus = inst.buses[i]
            bus.C -= sol.r[idx]

            @assert(
                bus.C_min - inst.solver_config.bound_tol <= bus.C <= bus.C_max + inst.solver_config.bound_tol
            )
            bus.C = clamp(bus.C, bus.C_min, bus.C_max)
        end

        popfirst!(inst.forecast_total_Pd)
        popfirst!(inst.forecast_total_Qd)
        for bus in inst.buses
            popfirst!(bus.forecast_Pd)
            popfirst!(bus.forecast_Qd)
        end
    end

    for (idx, i) in enumerate(inst.batteries)
        results[!, "batt_$(i)"] = batt_state_log[:, idx]
    end

    return results
end
