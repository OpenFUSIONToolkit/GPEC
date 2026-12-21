"""
    Analysis

Post-processing and visualization utilities for GPEC simulation outputs.

Every registered plot takes a result in memory or the path of the `gpec.h5` it was saved to, and throws an
`ArgumentError` naming what to change in the run when that source lacks the data it draws. `available_plots(src)`
lists the plots for a result, a path, or the named tuple `main` returns. Every plot is exported here and from the
package, so `plot_qprofile(eq)` needs no module prefix.

## Submodules

  - `ForceFreeStates`: Plotting functions for ForceFreeStates (DCON-style ideal MHD stability) results
  - `Equilibrium`: Plotting functions for equilibrium profiles and flux surfaces
  - `CoilForcing`: Plotting functions for coil forcing spectra
  - `PerturbedEquilibrium`: Plotting functions for perturbed equilibrium and singular coupling results
  - `PerturbedEquilibriumModes`: Data helpers to convert modal GPEC output to (ψ, θ) and (ψ, θ, φ) grids
  - `PerturbedFields`: R–Z plots of the off-surface perturbed and equilibrium fields
  - `ErrorFields`: Plotting functions for the error-field assessment (coil sensitivities, tolerance Monte Carlo, locking risk, phasing maps)
  - `EnergyDecomposition`: Decomposition of the plasma energy of free-boundary eigenmodes on the (ψ, θ) grid
"""
module Analysis

# Whether a Makie backend is loaded. The plots draw through the GPECMakieExt extension, which supplies the method.
function _has_backend end

"""
    _draw(plotter, args...; save_path=nothing, kwargs...)

Draw a figure with `plotter`, a drawing function the GPECMakieExt extension defines, and save it when `save_path`
is given. Throws an `ArgumentError` when no Makie backend is loaded.
"""
function _draw(plotter, args...; save_path=nothing, kwargs...)
    hasmethod(_has_backend, Tuple{}) && _has_backend() ||
        throw(ArgumentError("plotting needs a Makie backend: `using CairoMakie` for files or `using GLMakie` for interactive windows"))
    fig = plotter(args...; kwargs...)
    isnothing(save_path) || _save(fig, save_path)
    return fig
end

"""
    _save(fig, path)

Save a figure with the loaded Makie backend; defined by the GPECMakieExt extension.
"""
function _save end

import ..Utilities: hdf5_open

include("Registry.jl")
include("ForceFreeStates.jl")
include("Equilibrium.jl")
include("CoilForcing.jl")
include("PerturbedEquilibrium.jl")
include("PerturbedEquilibriumModes.jl")
include("PerturbedFields.jl")
include("ErrorFields.jl")
include("EnergyDecomposition.jl")

# Every public plot of the submodules, callable as `plot_x` without its module; two modules defining one name is an error.
for m in (ForceFreeStates, Equilibrium, CoilForcing, PerturbedEquilibrium, PerturbedFields, ErrorFields), name in names(m; all=true)
    startswith(string(name), "plot_") || continue
    isdefined(@__MODULE__, name) && error("Analysis: $name is defined by $(nameof(m)) and another plot module")
    @eval using .$(nameof(m)): $name
    @eval export $name
end

export available_plots

end # module Analysis
