# A Fast and Accurate Time-Space Decomposition for Unit Commitment With Storage

## Version Requirements

```
Julia  >= 1.12
MadNLP == 0.10.1
```
If you're using one of HSL's linear solvers:
```
LibHSL >= 2025.7.21
```

## Install and Run

Run all commands from the directory containing `Project.toml` and `Manifest.toml`. First, install Julia 1.12:

```sh
curl -fsSL https://install.julialang.org | sh
juliaup add 1.12
juliaup default 1.12
```

Ensure you reload the PATH environment variable after installing Julia, so that the `julia` command will work. Start the Julia REPL using the local project environment:

```sh
julia --project=.
```

In the Julia REPL, press `]` to enter package mode. Install and precompile its packages:

```text
pkg> add MadNLP, JuMP, CSV, YAML, DataFrames, ArgParse, Statistics, Random, MatrixMarket, Graphs, SparseArrays
pkg> precompile
```

Run all scenarios using:

```sh
python3 TSD_UC/runner.py
```

or 

```sh
python3 TSD_ED/runner.py
```

Alternatively, you can run

```sh
julia --project=. TSD_UC/uc_trans_TSD.jl
```

to run the code using the current setup of `config.yaml`. The ED approaches follow the same format. If you want to use your own config file (say, `my_config.yaml`), execute

```sh
julia --project=. TSD_UC/uc_trans_TSD.jl --yaml my_config.yaml
```

with the same format for the ED approach.

## HSL Setup

To use an HSL linear solver, obtain the appropriate HSL license, download `HSL_jll.jl.v2025.7.21` with support for  `libblastrampoline`, and extract the . On macOS, remove the quarantine attribute:

```sh
xattr -dr com.apple.quarantine /full/path/to/HSL_jll.jl.v2025.7.21
```

Where the path is to the outermost HSL directory. Then, start the Julia REPL using the local project environment:

```sh
julia --project=.
```

In the Julia REPL, press `]` to enter package mode, then install the local HSL binary package and its Julia interfaces:

```text
pkg> develop /full/path/to/HSL_jll.jl.v2025.7.21/HSL_jll.jl.v2025.7.21
pkg> add HSL@0.5.5 MadNLPHSL@0.7.3
pkg> precompile
```

The `develop` path must be the extracted HSL package directory containing its `Project.toml` (this will be one directory deeper than the macOS quarantine command).

Press Backspace to exit package mode, then verify HSL:

```julia
julia> import HSL
julia> HSL.LIBHSL_isfunctional()
true
```

Then run the scenarios as described above.

## Options

The Julia script accepts `--yaml FILE` (or `-y FILE`); the default is `config.yaml`.
Defaults below are used when a key is omitted; `required` means there is no fallback.

### Files and execution

| YAML key | Meaning | Default |
|---|---|---|
| `dir` | Base directory for generator, bus, and matrix files. | required |
| `gen-file`, `bus-file`, `batt-file` | Generator, bus and battery CSV files, relative to `dir`. | required |
| `G-file`, `B-file`, `S_max-file` | Matrix Market network files, relative to `dir`. | required |
| `ratios-file` | Demand-ratio text file; path is relative to the working directory. | required |
| `output-file` | Main results CSV. | `results.csv` |
| `num-periods` | Maximum periods to solve. | 48 |
| `mins-per-period` | Period length in minutes; must divide 60. | `15` |

### Solver

| YAML key | Meaning | Default |
|---|---|---|
| `linear-solver` | `MUMPS`, `LAPACK`, `MA27`, `MA57`, `MA77`, `MA86`, or `MA97` | MUMPS |
| `barrier` | MadNLP update: `QFU` (QualityFunctionUpdate), `LOQO` (LOQOUpdate), or `MONOTONE` | QFU |
| `print-level` | MadNLP output: `ERROR`, `WARN`, or `INFO` | WARN |
| `max-wall-time` | CUC/Gurobi time limit in seconds | `60 × mins-per-period` |
| `cuc-max-iter`, `opflow-max-iter` | MadNLP iteration limits | `100000` |
| `cuc-tol` | CUC tolerance | `1e-3` |
| `opflow-tol` | Optimal-power-flow tolerance | `cuc-tol` |
| `rounding-tol` | RRUC rounding tolerance | `cuc-tol` |

### Model

| YAML key | Meaning | Default |
|---|---|---|
| `gamma` | Time-coupling penalty weight | `1.0` |
| `sigma` | Demand transform spread | `0.1` |
| `seed` | Seed for random normal dist in demand transform | `42` |
| `max-lag-mins` | Maximum lag for demand transform | `0` |
| `high-basekv` | Minimum line voltage, in kV, eligible for an outage | `345` |
| `overload-fraction` | Overload-contingency fraction | `0.05` |
| `underload-fraction` | Underload-contingency fraction | `0.02` |
| `charge-case` | Battery starting charge case | `C_FULL` |
