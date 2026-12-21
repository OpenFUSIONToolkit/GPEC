# GeneralizedPerturbedEquilibrium.jl
module GeneralizedPerturbedEquilibrium

# External dependencies used by main and the rerun helpers
using TOML
using Printf
using HDF5
using FastInterpolations
import IMASdd

import CommonSolve: solve

const _BANNER = "="^60
const _SECTION = "-"^40

include("Utilities/Utilities.jl")
import .Utilities as Utilities
export Utilities
import .Utilities: save_to_hdf5
export save_to_hdf5

include("Equilibrium/Equilibrium.jl")
import .Equilibrium as Equilibrium
export Equilibrium

# Local high-n stability (Mercier, resistive interchange, ballooning Δ'); depends only on Equilibrium.
include("LocalStability/LocalStability.jl")
import .LocalStability as LocalStability
export LocalStability

include("Vacuum/Vacuum.jl")
import .Vacuum as Vacuum
export Vacuum

# InnerLayer holds the pure inner-region solvers and must load before
# ForceFreeStates, which calls them for the matched-Δ′ Galerkin solve.
include("InnerLayer/InnerLayer.jl")
import .InnerLayer as InnerLayer
export InnerLayer

include("ForcingTerms/ForcingTerms.jl")
import .ForcingTerms as ForcingTerms
export ForcingTerms

include("ForceFreeStates/ForceFreeStates.jl")
import .ForceFreeStates as ForceFreeStates
export ForceFreeStates

include("Tearing/Tearing.jl")
import .Tearing as Tearing
export Tearing
import .Tearing.CriticalResonantField as CriticalResonantField

include("PerturbedEquilibrium/PerturbedEquilibrium.jl")
import .PerturbedEquilibrium as PerturbedEquilibrium
export PerturbedEquilibrium

include("KineticForces/KineticForces.jl")
import .KineticForces as KineticForces
export KineticForces

include("ErrorFields/ErrorFields.jl")
import .ErrorFields as ErrorFields
export ErrorFields

include("Analysis/Analysis.jl")
import .Analysis as Analysis
export Analysis

include("Rerun.jl")

# Scripting-API surface: the integrator selectors, the published result, the equilibrium
# constructor and the forcing description, re-exported so a user needs one `using`.
using .ForceFreeStates: AbstractIntegrator, Forward, Riccati, Galerkin, TestKineticMatrices, KineticMatrices, ForceFreeStatesResult
using .ForceFreeStates: MatchProblem
using .InnerLayer: GGJModel, CCCModel, SLAYERModel
using .Tearing: TearingProblem, TearingConfig, TearingResult, CriticalResonantFieldControl
using .LocalStability: LocalStabilityProblem, Ballooning, LocalStabilityResult
using .Equilibrium: PlasmaEquilibrium, KineticProfileData, IonSpecies, attach_kinetic_profiles!
using .ForcingTerms: ForcingField
using .PerturbedEquilibrium: plasma_response, perturbed_equilibrium, PlasmaResponse, PerturbedEquilibriumState, PerturbedField,
    MagneticField, FieldTargets, perturbed_field, resonant_fields, equilibrium_field, harmonics, field_grid, field_points,
    read_perturbed_field
import DelimitedFiles: readdlm, writedlm
using .KineticForces: kinetic_torque, KineticForcesControl, KineticForcesResult
using .ErrorFields: error_fields, ErrorFieldsResult
# The plots and `available_plots`, so one `using` reaches every figure.
for name in names(Analysis)
    name === :Analysis && continue
    @eval using .Analysis: $name
    @eval export $name
end

using .Utilities: threading_enabled, set_threading!, with_threading
export threading_enabled, set_threading!, with_threading

using .ForceFreeStates: ForceBalanceProblem, kinetic_matrices, _prepare_solve, maybe_reform_equilibrium, ForceFreeStatesControl, kinetic_source
include("Deck.jl")
include("Display.jl")

function main(args::Vector{String}=String[]; dd::Union{IMASdd.dd,Nothing}=nothing)
    # Every input source builds a ready `(inputs, eq_config, additional_input)` and hands it to
    # `main_from_inputs`: a gpec.toml working directory, an IMAS `dd`, or a gpec.h5 snapshot.
    if !isempty(args) && endswith(lowercase(args[1]), ".h5")
        inputs, eq_config, additional_input, path, git_version, preloaded_coils = build_inputs_from_h5(args)
        return main_from_inputs(inputs, eq_config, additional_input, path, git_version; preloaded_coil_sets=preloaded_coils)
    end

    path = length(args) >= 1 ? args[1] : "./"

    # Capture git version for reproducibility
    git_version = _gpec_git_version()

    @info "\n$_BANNER\n  GPEC - Generalized Perturbed Equilibrium Code  [$git_version]\n$_BANNER"

    inputs, eq_config, additional_input = build_inputs_from_toml(path; dd=dd)
    return main_from_inputs(inputs, eq_config, additional_input, path, git_version)
end

"""
    build_inputs_from_toml(path; dd=nothing) -> (inputs, eq_config, additional_input)

Build the pipeline inputs from a working directory containing `gpec.toml`. Returns the
parsed `inputs` dict, the `EquilibriumConfig`, and the `additional_input` consumed by
`PlasmaEquilibrium` — the analytic `*Config` a `[Solovev]`, `[LargeAspectRatio]` or
`[TJAnalytic]` section states, the `dd` data dictionary for IMAS, or `nothing` for file-based
equilibria (efit, chease) that `PlasmaEquilibrium` reads from disk.
"""
function build_inputs_from_toml(path::String; dd::Union{IMASdd.dd,Nothing}=nothing)
    inputs = TOML.parsefile(joinpath(path, "gpec.toml"))

    _stop_on_deprecated_deck_keys(inputs)
    eq_config = equilibrium_config(inputs, path)

    # An equilibrium is IMAS-fed (via the dd kwarg), analytic (stated by its section), or read from a file (nothing).
    additional_input = eq_config.eq_type == "imas" ? dd : analytic_config(inputs)

    return inputs, eq_config, additional_input
end

# The forcing of a replay whose coil sets come from stored geometry: their leaf skips the source checks, which read the
# geometry files the deck names and which may be gone, and every other source of the deck is added as usual.
function _replayed_forcing(ctrl::ForcingTerms.ForcingTermsControl)
    coils = ForcingTerms.ForcingCoils(ForcingTerms.CoilConfig(ctrl), 1)
    rest = ForcingTerms.ForcingTermsControl(; (f => getfield(ctrl, f) for f in fieldnames(ForcingTerms.ForcingTermsControl) if f != :coil_sets_raw)...)
    isempty(rest.forcing_data_file) && isempty(rest.magnetic_materials_raw) && isempty(rest.thincurr_raw) && return coils
    return coils + ForcingField(rest)
end

"""
    main_from_inputs(inputs, eq_config, additional_input, path, git_version;
                     preloaded_coil_sets=nothing)

Run the pipeline every input source (`build_inputs_from_*`) funnels into. `additional_input` is forwarded
to `PlasmaEquilibrium`: a prebuilt `DirectRunInput`/`InverseRunInput` (rerun), an analytic `*Config` or
IMAS `dd`, or `nothing` for file-based equilibria.

Each section present runs its stage through the public API, exactly as a script would, and saves
the result into the one `[Run] output_file`; a deck without `[ForceFreeStates]` stops after the
equilibrium and writes nothing. The raw forcing file contents are captured in
`Input/RawInputs/ForcingTerms/`, and `preloaded_coil_sets` lets the rerun path inject the coil
geometry stored in `Input/RawInputs/Coils/`.

Returns `(; equil, local_stability, ffs, match, resp, pe, perturbed_field, kinetic, error_fields, tearing)`, each
`nothing` when its section is absent. `equil` is the equilibrium the stages used (the solve's, on
the two-pass grid), `ffs` the result the later stages read (the matched one when the deck has
`[Match]`), and `match` its `MatchResult`.
"""
function main_from_inputs(
    inputs::Dict{String,Any},
    eq_config::Equilibrium.EquilibriumConfig,
    additional_input,
    path::String,
    git_version::String;
    preloaded_coil_sets::Union{Nothing,Vector{ForcingTerms.CoilSet}}=nothing
)
    total_start = time()
    # Per-stage wall-clock seconds, written to Info/Runtimes at the end of the run.
    runtimes = Vector{Pair{String,Float64}}()
    deck = parse_deck(inputs, path)
    (; output_file, verbose) = deck.run
    local_stability = ffs = match = resp = pe = perturbed_field = kinetic = error_fields = tearing = nothing

    equil = _timed_stage(runtimes, "equilibrium", "Equilibrium") do
        Equilibrium.PlasmaEquilibrium(eq_config, additional_input)
    end
    # The KineticForces stage needs the NTV view; stop before any solve rather than after the perturbed equilibrium.
    deck.kinetic_forces !== nothing && equil.kinetic !== nothing && !Equilibrium.has_ntv_fields(equil.kinetic) &&
        error("[KineticForces] needs n_e, T_i, T_e and omega_E in the kinetic profiles; the kinetic file lacks at least one")

    if deck.force_balance !== nothing
        ffs = _timed_stage(runtimes, "force_free_states", "Force-Free States") do
            solve(ForceBalanceProblem(equil; deck.force_balance.keywords...), deck.force_balance.algorithm; verbose)
        end
        # Every later stage, local stability included, sees the equilibrium the solve formed (re-formed on the two-pass grid).
        equil = ffs.equil
        if deck.local_stability !== nothing
            local_stability = _timed_stage(runtimes, "local_stability", "Local Stability") do
                solve(LocalStabilityProblem(equil; deck.local_stability.problem...), deck.local_stability.algorithm; verbose)
            end
        end
        if deck.match !== nothing
            ffs = _timed_stage(runtimes, "match", "Match") do
                solve(MatchProblem(ffs; deck.match.problem...), deck.match.model)
            end
            match = ffs.match
        end
        Utilities.hdf5_open(output_file, "w") do target
            save_to_hdf5(target, ffs; git_version, local_stability)
        end
        @info "Results written to $output_file"
    end

    if deck.perturbed_equilibrium !== nothing
        pe = _timed_stage(runtimes, "perturbed_equilibrium", "Perturbed Equilibrium") do
            field = preloaded_coil_sets === nothing ? ForcingField(deck.forcing) : _replayed_forcing(deck.forcing)
            perturbed_equilibrium(plasma_response(ffs; verbose, deck.perturbed_equilibrium.response...), field;
                coil_sets=preloaded_coil_sets, verbose, deck.perturbed_equilibrium.drive...)
        end
        resp = pe.response
        save_to_hdf5(output_file, pe)
    end

    if deck.perturbed_fields !== nothing
        pf = deck.perturbed_fields
        perturbed_field = _timed_stage(runtimes, "perturbed_fields", "Perturbed Fields") do
            δB = PerturbedEquilibrium.perturbed_field(pe; singular_surfaces=pf.singular_surfaces, pf.operators...)
            points = pf.points === nothing ? nothing : field_points(pf.points...)
            save_to_hdf5(output_file, δB; grid=field_grid(δB; pf.grid...), points, pf.parts, singular_surfaces=pf.singular_surfaces)
            δB
        end
    end

    # Without [PerturbedEquilibrium], [KineticForces] only sets the kinetic source of the force-free-states solve.
    if deck.kinetic_forces !== nothing && pe !== nothing
        kinetic = _timed_stage(runtimes, "kinetic_forces", "KineticForces") do
            kinetic_torque(pe, deck.kinetic_forces; verbose)
        end
        save_to_hdf5(output_file, kinetic)
    end

    if deck.error_fields !== nothing
        ef = deck.error_fields
        error_fields = _timed_stage(runtimes, "error_fields", "ErrorFields") do
            scenario = ef.scenario === nothing ? nothing : ErrorFields.ScenarioParameters(equil; ef.scenario...)
            ErrorFields.error_fields(pe; ef.ctrl, ef.tolerances, ef.monte_carlo,
                scenario, ef.risk, ef.ntv, kinetic=something(deck.kinetic_forces, KineticForcesControl()), pe.regularization_width, verbose)
        end
        save_to_hdf5(output_file, error_fields)
    end

    if deck.tearing !== nothing
        tearing = _timed_stage(runtimes, "tearing", "Tearing") do
            solve(TearingProblem(ffs; deck.tearing.problem...), deck.tearing.model; config=deck.tearing.config)
        end
        save_to_hdf5(output_file, tearing)
    end

    total_dt = time() - total_start
    push!(runtimes, "total" => total_dt)
    ffs === nothing || _write_runtimes!(output_file, runtimes)
    @info "\n$_BANNER\n  GPEC completed successfully in $(@sprintf("%.3f", total_dt)) s\n$_BANNER"

    return (; equil, local_stability, ffs, match, resp, pe, perturbed_field, kinetic, error_fields, tearing)
end

"""
    _timed_stage(f, runtimes, key, label) -> f()

Run the pipeline stage `f` under a `label` section banner, log its wall-clock time and record
it in `runtimes` as `key => seconds` for the `Info/Runtimes` record.
"""
function _timed_stage(f, runtimes::Vector{Pair{String,Float64}}, key::String, label::String)
    @info "\n  $label\n$_SECTION"
    start = time()
    out = f()
    dt = time() - start
    push!(runtimes, key => dt)
    @info "$label completed in $(@sprintf("%.3f", dt)) s"
    return out
end

"""
    _write_runtimes!(h5_path::String, runtimes)

Write the `stage => seconds` pairs of `runtimes` into `Info/Runtimes/` of an existing gpec.h5. The
timings are informational, never a regression quantity. Call it only when this run produced the file:
the `isfile` guard alone would also stamp a stale gpec.h5.
"""
function _write_runtimes!(h5_path::String, runtimes)
    isfile(h5_path) || return nothing
    Utilities.hdf5_open(h5_path, "r+") do out_h5
        haskey(out_h5, "Info/Runtimes") && HDF5.delete_object(out_h5, "Info/Runtimes")
        for (stage, dt) in runtimes
            out_h5["Info/Runtimes/$stage"] = dt
        end
        Utilities.HDF5Annotations.annotate!(out_h5, Utilities.RUNTIME_H5_ANNOTATIONS)
    end
    return nothing
end

"""
    write_imas(dd, result)

Write the key results of a run into the IMAS data dictionary `dd`. `result` is the named tuple `main` returns;
a stage that did not run writes nothing.

  - `dd.mhd_linear` `toroidal_mode[j]`, one per toroidal mode number n: the least-stable (minimum real part)
    free-boundary `energy_perturbed` of that n and, after a perturbed-equilibrium solve, the response's normal
    displacement ξ_n [m] (`plasma.displacement_perpendicular`) and normal field b_n [T]
    (`plasma.b_field_perturbed.coordinate1`) by poloidal harmonic on the code's ψ grid
    (`plasma.grid.dim1` = √ψ_N, `dim2` = m; grid type 25 for the equal-arc poloidal angle, 24 otherwise). The
    coefficients are the code's own, of exp(i(mθ − nζ)) in its magnetic angles; they are not converted to the
    dictionary's exp(i(nφ − mθ)) in COCOS 11 angles.
  - Further `toroidal_mode` entries after those, `perturbation_type` 13 (`Tearing`), one per tearing root
    (one per surface uncoupled, one coupled): `growthrate` [1/s] and `frequency` [Hz]. `ideal_flag` is then 0.
  - `dd.core_sources` `source`, identifier `neoclassical`, one per kinetic-torque method: the NTV torque density
    `momentum_tor` [N m⁻²] and the torque inside each surface `torque_tor_inside` [N m] on `grid.rho_tor_norm`
    (interpolated from `dd.equilibrium` when the dd holds the equilibrium, else from Φ ∝ ∫q dψ of the code's
    equilibrium, normalized at its outermost surface) and `grid.rho_pol_norm` = √ψ_N.

`code.name` is "GPEC" and `ids_properties.homogeneous_time` is 1 on each IDS written, unless already set.

Δ' and the resonant fields at the rational surfaces have no IMAS slot and are not written.
"""
function write_imas(dd, result)
    ffs = result.ffs
    if ffs.free_boundary === nothing
        @warn "Skipping IMAS mhd_linear write: the $(ffs.integrator) run produced no free-boundary energies. " *
              "Set vac_flag=true in [ForceFreeStates]."
        return
    end
    free_energies = ffs.free_boundary

    # Top-level metadata
    dd.mhd_linear.code.name = "GPEC"
    dd.mhd_linear.ideal_flag = 1
    _set_homogeneous_time!(dd.mhd_linear)

    # Time slice at the current global_time; wipe=false reuses an existing one or appends.
    ts = resize!(dd.mhd_linear.time_slice; wipe=false)

    # n_tor_idx[i] (0-based) is the n-block of eigenvalue i.
    resize!(ts.toroidal_mode, ffs.npert)
    for j in 0:(ffs.npert-1)
        n_indices = findall(==(j), free_energies.n_tor_idx) # indices of eigenvalues in the j-th n-block
        mode = ts.toroidal_mode[j+1]
        mode.n_tor = ffs.nlow + j
        mode.energy_perturbed = minimum(real.(free_energies.et[n_indices])) # least-stable energy for this n-toroidal mode
    end

    pe = get(result, :pe, nothing)
    pe === nothing || _write_imas_response!(ts, ffs, pe, result.equil)
    tearing = get(result, :tearing, nothing)
    tearing === nothing || _write_imas_tearing!(dd.mhd_linear, ts, ffs, tearing)
    kinetic = get(result, :kinetic, nothing)
    kinetic === nothing || _write_imas_torque!(dd, result.equil, kinetic)
    return dd
end

# Response ξ_n and b_n of each n by poloidal harmonic, on √ψ_N × m (a Fourier grid in the working poloidal angle).
function _write_imas_response!(ts, ffs, pe, equil)
    (pe.xi_n_modes === nothing || pe.b_n_modes === nothing || isempty(pe.psi_grid)) && return nothing
    ms = collect(Float64, ffs.mlow:ffs.mhigh)
    grid_type = equil.config.jac_type == "equal_arc" ? (25, "inverse_rhopolnorm_equal_arc_fourier") :
                (24, "inverse_rhopolnorm_straight_field_line_fourier")
    for j in 0:(ffs.npert-1)
        cols = (j*ffs.mpert+1):((j+1)*ffs.mpert)    # mode index i ↔ (m, n) = ((i-1)%mpert + mlow, (i-1)÷mpert + nlow)
        plasma = ts.toroidal_mode[j+1].plasma
        plasma.grid_type.index, plasma.grid_type.name = grid_type
        plasma.grid.dim1 = sqrt.(pe.psi_grid)
        plasma.grid.dim2 = ms
        xi, bn = pe.xi_n_modes[:, cols], pe.b_n_modes[:, cols]
        plasma.displacement_perpendicular.real = real.(xi)
        plasma.displacement_perpendicular.imaginary = imag.(xi)
        plasma.b_field_perturbed.coordinate1.real = real.(bn)
        plasma.b_field_perturbed.coordinate1.imaginary = imag.(bn)
    end
    return nothing
end

# One toroidal_mode per tearing root, after the ideal entries; tearing is solved for a single n.
function _write_imas_tearing!(mhd_linear, ts, ffs, tearing)
    (tearing.enabled && !isempty(tearing.gamma) && ffs.npert == 1) || return nothing
    mhd_linear.ideal_flag = 0    # the tearing roots are resistive
    coupled = tearing.coupled_extraction !== nothing
    nideal = length(ts.toroidal_mode)
    resize!(ts.toroidal_mode, nideal + length(tearing.gamma))
    for (k, (γ, ω)) in enumerate(zip(tearing.gamma, tearing.omega))
        mode = ts.toroidal_mode[nideal+k]
        mode.n_tor = ffs.nlow
        mode.perturbation_type.index = 13
        mode.perturbation_type.name = "Tearing"
        mode.perturbation_type.description = coupled ? "coupled tearing root of all rational surfaces" :
                                             "uncoupled tearing root of one rational surface"
        coupled || isempty(tearing.rational_q) || (mode.m_pol_dominant = round(tearing.rational_q[k] * ffs.nlow))
        mode.growthrate = γ
        mode.frequency = ω / (2π)
    end
    return nothing
end

# ρ_tor,N at the given ψ_N from the dd's active equilibrium slice (the IMAS-fed case), or nothing without one.
function _rho_tor_norm(dd, psi_norm)
    isempty(dd.equilibrium.time_slice) && return nothing
    eqt = dd.equilibrium.time_slice[]
    p = eqt.profiles_1d
    (IMASdd.hasdata(p, :psi) && IMASdd.hasdata(p, :rho_tor_norm)) || return nothing
    g = eqt.global_quantities
    pn = (p.psi .- g.psi_axis) ./ (g.psi_boundary - g.psi_axis)
    return linear_interp(pn, p.rho_tor_norm).(psi_norm)
end

# ρ_tor,N at the given ψ_N from the code's equilibrium, Φ ∝ ∫q dψ normalized at its outermost surface.
function _rho_tor_norm_from_q(equil, psi_norm)
    xs, q = equil.profiles.xs, equil.profiles.q_spline
    phi = cumulative_integrate(q) .+ xs[1] * q(xs[1])    # the core inside xs[1] taken at q(xs[1])
    return linear_interp(xs, sqrt.(phi ./ phi[end])).(psi_norm)
end

# Mark an IDS time-homogeneous unless the caller already chose.
_set_homogeneous_time!(ids) = IMASdd.hasdata(ids.ids_properties, :homogeneous_time) || (ids.ids_properties.homogeneous_time = 1)

# NTV torque (real part) of each method as a neoclassical core source: density per volume and torque inside ψ_N.
function _write_imas_torque!(dd, equil, kinetic)
    for (method, r) in sort!(collect(kinetic.total.method_results); by=first)
        isempty(r.psi_grid) && continue
        dd.core_sources.code.name = "GPEC"
        _set_homogeneous_time!(dd.core_sources)
        src = resize!(dd.core_sources.source, :neoclassical, "identifier.description" => "GPEC NTV torque, method $method"; wipe=false)
        src.identifier.name = "neoclassical"
        p1 = resize!(src.profiles_1d; wipe=false)
        rho = _rho_tor_norm(dd, r.psi_grid)
        p1.grid.rho_tor_norm = rho === nothing ? _rho_tor_norm_from_q(equil, r.psi_grid) : rho
        p1.grid.rho_pol_norm = sqrt.(r.psi_grid)
        dVdpsi = [equil.profiles.dVdpsi_spline(ψ) for ψ in r.psi_grid]
        p1.momentum_tor = real.(r.dtdpsi) ./ dVdpsi
        p1.torque_tor_inside = real.(r.t_cumulative)
    end
    return nothing
end

export main, write_imas
export solve, plasma_response, perturbed_equilibrium, perturbed_field, resonant_fields, equilibrium_field, harmonics,
    field_grid, field_points, read_perturbed_field, kinetic_torque, error_fields
export KineticProfileData, IonSpecies, attach_kinetic_profiles!
export PlasmaEquilibrium, ForceBalanceProblem, Forward, Riccati, Galerkin, TestKineticMatrices, KineticMatrices, kinetic_matrices,
    ForceFreeStatesResult, ForcingField, PlasmaResponse, PerturbedEquilibriumState, PerturbedField, MagneticField, FieldTargets
export MatchProblem, TearingProblem, TearingConfig, TearingResult, GGJModel, CCCModel, SLAYERModel
export LocalStabilityProblem, Ballooning, LocalStabilityResult
export KineticForcesControl, KineticForcesResult, ErrorFieldsResult
export available_plots

include("Precompile.jl")

end # module GeneralizedPerturbedEquilibrium
