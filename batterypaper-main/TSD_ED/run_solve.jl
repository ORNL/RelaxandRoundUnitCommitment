# julia -t 8 --project=. TSD_ED/run_solve.jl --yaml TSD_ED/runner.yaml

include("initialization/uc_init.jl")
include("solve_TC.jl")
include("solve_TSD.jl")

yaml_args = YAML.load_file(parse_commandline()["yaml"])

model = yaml_args["model"]
solve = Dict("timeCoupled" => run_TC, "TSD" => run_TSD)[model]

# load saved init if there is one
inst, _ = isdir(instance_dir(yaml_args)) ? load_instance(yaml_args) : generate_instance(yaml_args)

results_filename = yaml_args["output-file"]
mkpath(dirname(results_filename))

println("Solving $(model) over $(inst.T) periods")
solve_time_s = @elapsed results = solve(inst, yaml_args, results_filename)
CSV.write(results_filename, results)
println("Solve complete in $(round(solve_time_s; digits=S_DIGITS))s")
