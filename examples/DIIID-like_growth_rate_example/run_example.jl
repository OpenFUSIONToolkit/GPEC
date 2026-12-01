#!/usr/bin/env julia
"""
    run_example.jl — ideal growth rate against toroidal mode number

Runs the `gpec.toml` beside this script once per toroidal mode number and prints the growth rate
of the least-stable free-boundary ideal mode at each. All runs share one Julia process, so GPEC is
loaded and compiled once; each run writes its own `runs/nXX/gpec.h5`.

Usage:
    julia -t 4 run_example.jl

A stable n costs one ideal solve. An unstable n costs about ten more solves for the root find:
several minutes each for n = 8 on four threads, rising with n.
"""

using Pkg
Pkg.activate(joinpath(@__DIR__, "../.."))

using GeneralizedPerturbedEquilibrium
using TOML
using Printf

# Toroidal mode numbers to run. Edit this list.
const TOROIDAL_MODE_NUMBERS = [4, 8]

const EXAMPLE_DIR = @__DIR__
const BASE_DECK = TOML.parsefile(joinpath(EXAMPLE_DIR, "gpec.toml"))

"""
    growth_rate_at(n; deck=BASE_DECK, deck_dir=EXAMPLE_DIR, run_dir) -> IdealGrowthRateResult

Run `deck` at toroidal mode number `n` in `run_dir` and return its growth-rate result. Input file
paths in the deck are taken relative to `deck_dir`.
"""
function growth_rate_at(n::Int; deck=BASE_DECK, deck_dir=EXAMPLE_DIR, run_dir)
    point = deepcopy(deck)
    point["ForceFreeStates"]["nn"] = n
    for key in ("eq_filename", "kinetic_file")
        haskey(point["Equilibrium"], key) && (point["Equilibrium"][key] = abspath(deck_dir, point["Equilibrium"][key]))
    end
    mkpath(run_dir)
    open(io -> TOML.print(io, point), joinpath(run_dir, "gpec.toml"), "w")
    return GeneralizedPerturbedEquilibrium.main([run_dir]).growth_rate
end

function print_table(io, results)
    println(io, "   n     gamma [1/s]   gamma/(omega_*pi/4)   converged   note")
    for (n, g) in results
        note = g.below_floor ? "unstable, below gamma_sq_min" : g.gamma == 0 ? "stable" : ""
        @printf(io, "%4d   %13.5e   %19.4f   %9s   %s\n", n, g.gamma, g.gamma / (g.omega_star_pi / 4), g.converged, note)
    end
end

function run_mode_numbers(mode_numbers=TOROIDAL_MODE_NUMBERS)
    results = [n => growth_rate_at(n; run_dir=joinpath(EXAMPLE_DIR, "runs", @sprintf("n%02d", n))) for n in mode_numbers]
    print_table(stdout, results)
    return results
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_mode_numbers()
end

# The ratio in the third column is the growth rate over a quarter of the peak ion diamagnetic
# frequency, the form pedestal stability diagrams contour at 1. docs/src/stability.md describes the
# conventions and their limits. GPEC applies no threshold itself.
#
# Scanning a two-dimensional pedestal grid
#
# A pedestal stability diagram needs this growth rate on a grid of equilibria, for example pedestal
# pressure gradient against edge current, each grid point an equilibrium file with its kinetic
# profiles. `growth_rate_at` takes any deck, so the scan is a loop over grid points and mode numbers:
#
#     points = [(; name="p1.00_j1.00", gfile="/path/to/g_p1.00_j1.00", kinetic="/path/to/k_p1.00_j1.00.h5"), ...]
#     chunk = parse(Int, get(ENV, "SLURM_ARRAY_TASK_ID", "0"))     # one job-array task per chunk of points
#     nchunks = parse(Int, get(ENV, "SLURM_ARRAY_TASK_COUNT", "1"))
#     for point in points[(chunk+1):nchunks:end], n in TOROIDAL_MODE_NUMBERS
#         deck = deepcopy(BASE_DECK)
#         deck["Equilibrium"]["eq_filename"] = point.gfile
#         deck["Equilibrium"]["kinetic_file"] = point.kinetic
#         g = growth_rate_at(n; deck, run_dir=joinpath("scan", point.name, @sprintf("n%02d", n)))
#         # append point.name, n, g.gamma, g.omega_star_pi, g.converged to a results file here
#     end
#
# The diagram is then the maximum over n of the chosen ratio at each grid point, contoured at 1.
#
# What to hold fixed and what to check:
#   - Keep the deck, the thread count and the code version the same at every point.
#   - One Julia process per job-array task, looping over its points. Starting Julia per point pays
#     the load and compile time every time; docs/development/running-scans.md has measurements.
#   - Each point writes into its own directory, so tasks never share an output file.
#   - A result with `converged == false` is not a growth rate. Record the flag and look at the log.
#   - Resolution at high n: raise mtheta and mtheta_vacuum to 512–1024 and confirm γ is unchanged
#     on a few points before trusting the grid.
#   - The mode-number range is part of the result: say which n were run.
#   - A comparison with another code is like for like only if both see the same safety-factor
#     profile, the same density and the same diamagnetic-frequency convention.
