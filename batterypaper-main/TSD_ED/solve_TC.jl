function solveTC(inst::UnitCommitmentInstance)
    @unpack_struct(UnitCommitmentInstance, inst)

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


    @variable(model, -buses[i].r_max <= r[i in batteries, t in 1:T] <= buses[i].r_max, start=0.0)

    @variable(model,
        buses[gens[idx]].Pmin <= P_g[idx in eachindex(gens), t in 1:T] <= buses[gens[idx]].Pmax,
        start = buses[gens[idx]].Pmin 
    )
    @variable(model,
        buses[gens[idx]].Qmin <= Q_g[idx in eachindex(gens), t in 1:T] <= buses[gens[idx]].Qmax, start=buses[gens[idx]].start_q
    )

    @expression(model, BF[i in eachindex(buses), t in 1:T], AffExpr(0.0))
    for i in batteries
        for t in 1:T
            add_to_expression!(BF[i,t], r[i,t])
        end
    end

    @variable(model, buses[i].C_min <= C[i in batteries, t in 1:T] <= buses[i].C_max, start=buses[i].C)

    @constraint(model, [i in batteries], C[i,1] == buses[i].C - r[i,1])
    @constraint(model, [i in batteries, t in 2:T], C[i,t] == C[i,t-1] - r[i,t])

    @constraint(model, [idx in eachindex(gens), i=gens[idx], t in 2:T],
        P_g[idx,t] - P_g[idx,t-1] <= buses[i].operational_up
    )
    @constraint(model, [idx in eachindex(gens), i=gens[idx], t in 2:T],
        P_g[idx,t-1] - P_g[idx,t] <= buses[i].operational_down
    )


    @variable(model, P[k in eachindex(edge_list), t in 1:T], start=start_Pij[k])
    @variable(model, Q[k in eachindex(edge_list), t in 1:T], start=start_Qij[k])

    @variable(model, V_MIN <= V[i in eachindex(buses), t in 1:T] <= V_MAX, start=buses[i].start_V)
    @variable(model, θ[i in eachindex(buses), t in 1:T], start=buses[i].start_θ) 

    @constraint(model, [t in 1:T], θ[1,t] == 0.0)

    @constraint(model, [k in eachindex(edge_list), i=src(edge_list[k]), j=dst(edge_list[k]), t in 1:T],
        P[k,t] == -G[i,j] * V[i,t]^2 +
        V[i,t] * V[j,t] * (
            G[i,j] * cos(θ[i,t] - θ[j,t]) + B[i,j] * sin(θ[i,t] - θ[j,t])
        )
    )
    @constraint(model, [k in eachindex(edge_list), i=src(edge_list[k]), j=dst(edge_list[k]), t in 1:T],
        Q[k,t] == B[i,j] * V[i,t]^2 +
        V[i,t] * V[j,t] * (
            G[i,j] * sin(θ[i,t] - θ[j,t]) - B[i,j] * cos(θ[i,t] - θ[j,t])
        )
    )

    @constraint(model, [k in eachindex(edge_list), i=src(edge_list[k]), j=dst(edge_list[k]), t in 1:T; S_max[i,j] > 0],
        P[k,t]^2 + Q[k,t]^2 <= S_max[i,j]^2
    )


    @constraint(model, [idx in eachindex(gens), i=gens[idx], t in 1:T],
        P_g[idx,t] - buses[i].forecast_Pd[t] + BF[i,t] ==
        G_sh[i] * V[i,t]^2 + sum(P[ij_to_k[(i,j)],t] for j in neighbors(graph, i); init=0.0)
    )
    @constraint(model, [idx in eachindex(gens), i=gens[idx], t in 1:T],
        Q_g[idx,t] - buses[i].forecast_Qd[t] ==
        -B_sh[i] * V[i,t]^2 + sum(Q[ij_to_k[(i,j)],t] for j in neighbors(graph, i); init=0.0)
    )

    not_producing = setdiff(eachindex(buses), gens)
    @constraint(model, [i in not_producing, t in 1:T],
        -buses[i].forecast_Pd[t] + BF[i,t] ==
        G_sh[i] * V[i,t]^2 + sum(P[ij_to_k[(i,j)],t] for j in neighbors(graph, i); init=0.0)
    )
    @constraint(model, [i in not_producing, t in 1:T],
        -buses[i].forecast_Qd[t] ==
        -B_sh[i] * V[i,t]^2 + sum(Q[ij_to_k[(i,j)],t] for j in neighbors(graph, i); init=0.0)
    )

    @objective(model, Min,
        sum(
            buses[gens[idx]].coef_a * P_g[idx,t]^2 +
            buses[gens[idx]].coef_b * P_g[idx,t] +
            buses[gens[idx]].coef_c
            for idx in eachindex(gens), t in 1:T;
            init = 0.0
        )
    )

    optimize!(model)

    converged = termination_status(model) == MOI.LOCALLY_SOLVED
    status = raw_status(model)

    if !converged
        println(stderr, "\nMadNLP failed to solve the time coupled problem")
        println(stderr, solution_summary(model))
        result_count(model) > 0 || error("Time coupled solve failed with no iterate to save")
    end

    P_g_values = value.(P_g)

    per_period_cost = [sum(
            buses[gens[idx]].coef_a * P_g_values[idx,t]^2 +
            buses[gens[idx]].coef_b * P_g_values[idx,t] +
            buses[gens[idx]].coef_c
            for idx in eachindex(gens);
            init = 0.0
        ) for t in 1:T]

    r_values = zeros(Float64, length(buses), T)
    for i in batteries, t in 1:T
        r_values[i,t] = value(r[i,t])
    end

    return r_values, per_period_cost, converged, status
end

function run_TC(inst::UnitCommitmentInstance, yaml_args, results_filename)
    println("Solving time coupled problem...")
    tc_time_s = @elapsed r_values, per_period_cost, converged, status = solveTC(inst)
    println("Time coupled solve finished in $(round(tc_time_s; digits=S_DIGITS))s\n")

    results = DataFrame(
        period = 2:inst.T+1,
        total_Pd = inst.forecast_total_Pd .* BASE_MVA,
        cost = per_period_cost,
        runtime = fill(tc_time_s / inst.T, inst.T)
    )

    for i in inst.batteries
        results[!, "batt_$(i)"] = Vector(r_values[i, :])
    end

    if !converged
        results.status = fill(status, inst.T)
        unconverged_filename = replace(results_filename, r"\.csv$" => "_unconverged.csv")
        CSV.write(unconverged_filename, results)
        println(stderr, "Saved the last iterate to $(unconverged_filename)")
        error("Time coupled solve failed")
    end

    return results
end
