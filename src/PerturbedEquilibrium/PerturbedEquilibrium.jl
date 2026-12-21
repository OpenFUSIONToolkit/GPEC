module PerturbedEquilibrium

# Imports
using HDF5
using Printf
using LinearAlgebra
using Statistics
using AdaptiveArrayPools
using FastInterpolations

# Import parent modules
import ..Equilibrium
import ..ForceFreeStates
import ..ForceFreeStates: SolutionProfiles, ForceFreeStatesResult, MatrixSplines, MetricData
import ..Vacuum
import ..ForcingTerms
import ..ForcingTerms: ForcingMode, CoilSet, load_forcing_data!, convert_forcing_normalization
import ..Utilities
import ..Utilities.FourierTransforms

# Include module files
include("PerturbedEquilibriumStructs.jl")
include("ResponseMatrices.jl")
include("TorqueResponse.jl")
include("FieldReconstruction.jl")
include("Response.jl")
include("SingularCoupling.jl")
include("ResonantCoupling.jl")
include("Utils.jl")
include("PerturbedFields.jl")

# Export main types
export PlasmaResponse
export PerturbedEquilibriumState
export ForcingMode
export PerturbedField, MagneticField, FieldTargets

# Export main functions
export plasma_response, perturbed_equilibrium
export perturbed_field, resonant_fields, equilibrium_field, harmonics, field_points, field_grid, perturbed_field_operators, control_surface_flux, read_perturbed_field
export compute_perturbed_equilibrium
export save_to_hdf5
export ResonantCoupling, DominantCoupling, dominant_coupling, rootarea_field, coupling_overlap, check_mode_basis, CORE_PSI_LOW, CORE_PSI_HIGH
export TorqueResponse, torque_response_matrix, torque_profile

"""
    plasma_response(ffs; compute_singular_coupling=true, compute_torque_response=false, verbose=false) -> PlasmaResponse

Build the source-independent half of a perturbed equilibrium from a force-free-states result: the
control-surface response operators (inductances, permeability, reluctance; Park et al., Phys.
Plasmas 14, 052110 (2007)) and, with `compute_singular_coupling`, the singular-coupling matrices and
their dominant modes (Park, Phys. Plasmas 16, 056115 (2009)), and with `compute_torque_response` the
ψ-resolved torque response `T_xe` of a single-`n` forward kinetic solve. Apply it to an external field
with `perturbed_equilibrium(resp, rmp)` as many times as needed.

A result without a ξ solution leaves the operators empty: the step warns and is skipped. A result without
the free-boundary δW is an error (it needs `vac_flag`), and so is
a solve with a wall: the surface inductance is free-space, and the response needs Λ from the same no-wall vacuum.
A `:matched` result gets only the `_asymptotic` singular-coupling metrics and the penetrated field. A result whose least
stable free-boundary eigenvalue is negative (ideal-unstable without a wall) warns that the response is not physical.
"""
function plasma_response(ffs::ForceFreeStatesResult; compute_singular_coupling::Bool=true, compute_torque_response::Bool=false,
    verbose::Bool=false)::PlasmaResponse
    ffs.wall_settings === nothing ||
        error(
            "plasma_response needs a force-free-states solve without a wall: its surface inductance L is free-space, " *
            "so Λ from a wall run would mix two vacuum models. Solve with wall=nothing (no [Wall] section)."
        )
    ffs.free_boundary === nothing &&
        error(
            "plasma_response needs the free-boundary δW, which this $(ffs.closure === :matched ? "matched " : "")$(ffs.integrator) result " *
            "does not carry: solve with vac_flag=true" *
            (ffs.closure === :matched ? ", then match that result" : "")
        )
    e1 = real(first(ffs.free_boundary.et))
    e1 < 0 &&
        @warn "The least stable free-boundary eigenvalue is $(@sprintf("%.3g", e1)) < 0: the plasma is ideal-unstable without a wall, " *
              "so it has no perturbed equilibrium and the response is not physical. Move the edge (truncate_at_dW_peak) or change the equilibrium."

    m_modes, n_modes = mode_arrays(ffs)
    # A run has at most one ξ solution, already closed at the rationals and carrying populated
    # Ξ′ / Ξ_s stores. A unit-edge solution's stored Ξ′ is used as is downstream.
    solution = ffs.solution
    resp = PlasmaResponse(; ffs, m_modes, n_modes, compute_singular_coupling, compute_torque_response,
        unit_edge_basis=solution !== nothing && solution.basis === :unit_edge)

    if ForceFreeStates.require_solution(ffs, "plasma response calculation")
        build_response_operators!(resp; verbose)
        resp.geometric_matrices = ForceFreeStates.build_kinetic_metric_matrices(ffs.equil, ffs, ffs.metric)
        if compute_singular_coupling
            build_coupling_operators!(resp; verbose)
            build_dominant_coupling!(resp; verbose)
        end
    end
    compute_torque_response && build_torque_response!(resp; verbose)
    return resp
end

"""
    perturbed_equilibrium(resp, rmp; regularization_width=0.0, verbose=false, coil_sets=nothing)
        -> PerturbedEquilibriumState

Drive the plasma response `resp` (from [`plasma_response`](@ref)) with the external field `rmp`, an
[`RMPField`](@ref GeneralizedPerturbedEquilibrium.ForcingTerms.RMPField), and return the perturbed-equilibrium result. One response serves any number of
fields, so a scan rebuilds no operator.

`regularization_width` smooths the ideal 1/(m−nq) divergence in the profile reconstruction (Fortran
`reg_spot`); its default is 0, and 0.05 is typical for driving KineticForces with an ideal solve.
Call `save_to_hdf5(target, pe)` to save the result. `coil_sets` injects already-built coil geometry (the gpec.h5 replay path), bypassing the geometry read.

```julia
resp = plasma_response(ffs)
pe = perturbed_equilibrium(resp, RMPField("forcing.dat"))
```
"""
function perturbed_equilibrium(
    resp::PlasmaResponse,
    rmp::ForcingTerms.RMPField;
    regularization_width::Real=0.0,
    verbose::Bool=false,
    coil_sets::Union{Nothing,Vector{CoilSet}}=nothing
)
    # Injected coil geometry (gpec.h5 replay with `--coil-source coils`) lets the coil field
    # be recomputed from stored geometry without the .dat/.h5 files.
    pe_state = compute_perturbed_equilibrium(resp, rmp; regularization_width, verbose,
        preloaded_coil_sets=coil_sets === nothing ? CoilSet[] : copy(coil_sets))

    return pe_state
end

"""
    compute_perturbed_equilibrium(resp, forcing; regularization_width=0.0, verbose=true,
                                  preloaded_coil_sets=CoilSet[])::PerturbedEquilibriumState

Drive the operators of `resp` with one external field: materialize `forcing` (a `ForcingTermsControl`
or any [`ForcingTerms.RMPField`](@ref)) on the control surface, then apply the response and the
singular coupling to it, reconstruct the perturbed profiles, and contract any torque response with
the forcing sources. Steps whose operators `resp` does not carry are skipped, leaving only the
forcing spectrum.

## Arguments

  - `regularization_width`: width of the ideal 1/(m−nq) smoothing in the profile reconstruction
    (Fortran `reg_spot`); must be ≥ 0
  - `preloaded_coil_sets`: coil geometry to integrate instead of reading it (the gpec.h5 replay path)
"""
function compute_perturbed_equilibrium(
    resp::PlasmaResponse,
    forcing::Union{ForcingTerms.ForcingTermsControl,ForcingTerms.RMPField};
    regularization_width::Real=0.0,
    verbose::Bool=true,
    preloaded_coil_sets::Vector{CoilSet}=CoilSet[]
)::PerturbedEquilibriumState
    ffs = resp.ffs
    modes, coil_sets = materialize_forcing_modes(ffs, forcing; preloaded_coil_sets, verbose)
    state = PerturbedEquilibriumState(; response=resp, forcing=forcing isa ForcingTerms.RMPField ? forcing : ForcingTerms.RMPField(forcing),
        forcing_modes=modes,
        coil_sets=isempty(coil_sets) ? preloaded_coil_sets : coil_sets, regularization_width=Float64(regularization_width))

    isempty(resp.permeability_flux) || apply_response!(state; verbose)
    isempty(resp.coupling_flux) || apply_coupling!(state; verbose)
    isempty(resp.T_xe) || apply_torque_response!(state, forcing; verbose)
    if !isempty(resp.dominant_right_singular_vectors) && !isempty(state.forcing_b_rootarea)
        state.dominant_forcing_overlap = resp.dominant_right_singular_vectors' * state.forcing_b_rootarea
    end
    return state
end

"""
    materialize_forcing_modes(ffs, forcing; preloaded_coil_sets=CoilSet[], psi=ffs.psilim, verbose=false)
        -> (modes::Vector{ForcingMode}, coil_sets::Vector{CoilSet})

Pure computation of the control-surface forcing spectrum: turn a forcing description into
fresh `ForcingMode`s, for every toroidal mode of the solve and in the unit-norm convention
the response step consumes. Nothing is mutated — the caller owns where the result lands.

Coil formats build the geometry (or reuse `preloaded_coil_sets` from the gpec.h5 replay
path) and integrate the Biot-Savart field on the flux surface `psi`; file formats read the
modes from `forcing_data_file` and convert their normalization onto the run's `mlow:mhigh`. Both branches evaluate on
`ffs.psilim`, the integration limit, by default; only coil formats can evaluate inside it, giving the coils' vacuum
field there. The second return value is the coil geometry actually used (empty for file formats), which the writer
snapshots for replay.
"""
function materialize_forcing_modes(
    ffs::ForceFreeStatesResult,
    forcing::ForcingTerms.ForcingTermsControl;
    preloaded_coil_sets::Vector{ForcingTerms.CoilSet}=ForcingTerms.CoilSet[],
    psi::Float64=ffs.psilim,
    verbose::Bool=false
)
    equil = ffs.equil
    modes = ForcingMode[]
    coil_sets = ForcingTerms.CoilSet[]

    if forcing.forcing_data_format == "coil"
        cfg = ForcingTerms.CoilConfig(forcing)
        coil_sets = isempty(preloaded_coil_sets) ?
                    ForcingTerms.load_coil_sets(cfg, ffs.nlow; equil=equil) : preloaded_coil_sets
        for n in ffs.nlow:ffs.nhigh
            modes_n = ForcingMode[]
            ForcingTerms.compute_coil_forcing_modes!(
                modes_n, coil_sets, equil, cfg, n, ffs.mlow, ffs.mhigh;
                psi, verbose=verbose
            )
            append!(modes, modes_n)
        end
    else
        psi == ffs.psilim || throw(ArgumentError("a $(forcing.forcing_data_format) forcing is known only on the control surface"))
        file_modes = ForcingMode[]
        norm_tag = load_forcing_data!(file_modes, forcing.forcing_data_file, forcing.forcing_data_format, verbose)
        for n in ffs.nlow:ffs.nhigh
            modes_n = filter(m -> m.n == n, file_modes)
            isempty(modes_n) && continue
            # Normalize on the same control surface as the coil branch: psilim, the integration limit.
            append!(modes, convert_forcing_normalization(modes_n, norm_tag, equil, n, ffs.mlow:ffs.mhigh; psi=ffs.psilim))
        end
    end

    return modes, coil_sets
end

"""
    materialize_forcing_modes(ffs, rmp::ForcingTerms.RMPSource; kwargs...) -> (modes, coil_sets)

Materialize a single-source [`ForcingTerms.RMPField`](@ref) leaf and apply its weight. The
returned modes are fresh objects, so weighting never reaches back into any caller state.
"""
function materialize_forcing_modes(ffs::ForceFreeStatesResult, rmp::ForcingTerms.RMPSource; kwargs...)
    modes, coil_sets = materialize_forcing_modes(ffs, rmp.ctrl; kwargs...)
    if rmp.scale != 1
        modes = [ForcingMode(; n=mode.n, m=mode.m, amplitude=rmp.scale * mode.amplitude) for mode in modes]
    end
    return modes, coil_sets
end

"""
    materialize_forcing_modes(ffs, rmp::ForcingTerms.RMPSpectrum; kwargs...) -> (modes, coil_sets)

Materialize a spectrum-literal leaf: fresh copies of its unit-norm modes, weighted. Nothing is read
or integrated, and no coil geometry is produced.
"""
function materialize_forcing_modes(ffs::ForceFreeStatesResult, rmp::ForcingTerms.RMPSpectrum; psi::Float64=ffs.psilim, kwargs...)
    psi == ffs.psilim || throw(ArgumentError("a spectrum forcing is known only on the control surface"))
    return [ForcingMode(; n=mode.n, m=mode.m, amplitude=rmp.scale * mode.amplitude) for mode in rmp.modes], ForcingTerms.CoilSet[]
end

"""
    materialize_forcing_modes(ffs, rmp::ForcingTerms.RMPFieldSum; kwargs...) -> (modes, coil_sets)

Materialize a lazy linear combination of forcing sources: each weighted leaf is evaluated
independently and the mode amplitudes are summed per (n, m), sorted by (n, m). Coil geometry from
every coil-format leaf is concatenated in the second return value; `preloaded_coil_sets` is ignored for sums.
"""
function materialize_forcing_modes(ffs::ForceFreeStatesResult, rmp::ForcingTerms.RMPFieldSum;
    preloaded_coil_sets::Vector{ForcingTerms.CoilSet}=ForcingTerms.CoilSet[],
    psi::Float64=ffs.psilim,
    verbose::Bool=false)
    amplitudes = Dict{Tuple{Int,Int},ComplexF64}()
    coil_sets = ForcingTerms.CoilSet[]
    for term in rmp.terms
        term_modes, term_coils = materialize_forcing_modes(ffs, term; psi, verbose=verbose)
        for mode in term_modes
            key = (mode.n, mode.m)
            amplitudes[key] = get(amplitudes, key, 0.0 + 0.0im) + mode.amplitude
        end
        append!(coil_sets, term_coils)
    end
    modes = [ForcingMode(; n=n, m=m, amplitude=amplitudes[(n, m)]) for (n, m) in sort!(collect(keys(amplitudes)))]
    return modes, coil_sets
end

end # module PerturbedEquilibrium
