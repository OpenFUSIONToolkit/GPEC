# Construction.jl
#
# How a PlasmaEquilibrium is formed: the solver input for each source type, the constructors,
# and re-forming on a new grid.

"""
    run_input(eq_config::EquilibriumConfig, source) -> DirectRunInput or InverseRunInput

Build the solver input for `eq_config` from `source`: `nothing` reads `eq_config.eq_filename`, an
[`AnalyticEquilibriumConfig`](@ref) runs its analytic solver, an `IMASdd.dd` is read by
[`read_imas`](@ref), and a run input rebuilt from a stored ingest is rebound onto `eq_config`.
"""
function run_input(eq_config::EquilibriumConfig, ::Nothing)
    eq_type = eq_config.eq_type
    haskey(REMOVED_EQ_TYPES, eq_type) && error("eq_type=\"$eq_type\" was removed: $(REMOVED_EQ_TYPES[eq_type]). Use eq_type=\"efit\".")
    # The field-line tracer follows the flux spline to the requested edge, so psihigh is not clamped.
    eq_type == "efit" && return read_efit(eq_config)
    eq_type in ("chease2", "chease_ascii") && return read_chease_ascii(eq_config)
    eq_type in ("chease", "chease_binary") && return read_chease_binary(eq_config)
    eq_type == "ifile" && return resolve_psihigh!(read_ifile(eq_config))
    if haskey(ANALYTIC_EQ, eq_type)
        spec = ANALYTIC_EQ[eq_type]
        error("analytic eq_type=\"$eq_type\" needs its $(spec.config_type) as the source (a deck states it as a [$(spec.section)] section)")
    end
    eq_type == "imas" && error("eq_type=\"imas\" needs an IMASdd.dd as the source")
    return error("Equilibrium type $(eq_type) is not implemented")
end

function run_input(eq_config::EquilibriumConfig, cfg::AnalyticEquilibriumConfig)
    spec = get(ANALYTIC_EQ, eq_config.eq_type, nothing)
    spec !== nothing && cfg isa spec.config_type ||
        error("eq_type=\"$(eq_config.eq_type)\" is not an analytic kind solved from a $(typeof(cfg))")
    return spec.run_fn(eq_config, cfg)
end

function run_input(eq_config::EquilibriumConfig, dd::IMASdd.dd)
    eq_config.eq_type == "imas" || error("an IMASdd.dd source needs eq_type=\"imas\", not \"$(eq_config.eq_type)\"")
    input = read_imas(eq_config, dd)
    return input isa InverseRunInput ? resolve_psihigh!(input) : input
end

# A run input rebuilt from an ingest is rebound onto the current config, resetting psihigh so the
# first pass's value does not shadow a psihigh overridden in the rerun TOML.
function run_input(eq_config::EquilibriumConfig, input::DirectRunInput)
    input.config = eq_config
    input.psihigh_resolved = requested_psihigh(eq_config)
    return input
end

function run_input(eq_config::EquilibriumConfig, input::InverseRunInput)
    input.config = eq_config
    input.psihigh_resolved = requested_psihigh(eq_config)
    return resolve_psihigh!(input)
end

# eq_type values that no longer exist, with the reason shown to a deck that still names one.
const REMOVED_EQ_TYPES = Dict(
    "efit_arclength" => "it traced the same surfaces as \"efit\" to tracer tolerance",
    "efit_by_inversion" => "its ideal eigenvalue and Δ′ disagreed with the field-line tracer"
)

"""
    PlasmaEquilibrium(eq_config::EquilibriumConfig, source=nothing; override_psi_nodes=nothing, kinetic=nothing) -> PlasmaEquilibrium

Form the equilibrium `eq_config` describes from `source` (see [`run_input`](@ref)), run the
solver, and return it with global parameters, q-profile, and GSE diagnostics. Every other
constructor ends here.

`override_psi_nodes` bypasses the config-driven radial grid (`grid_type`/`mpsi`) and forms
the equilibrium on the given strictly increasing ψ_N node vector (used by [`reform`](@ref)). It must start at `psilow` and end at the
resolved `psihigh`; a traced (direct) equilibrium may also end inside it. The kinetic profiles named by `kinetic_file` are read
and attached, unless `kinetic` passes already-read ones.
"""
function PlasmaEquilibrium(eq_config::EquilibriumConfig, source=nothing; override_psi_nodes::Union{Nothing,Vector{Float64}}=nothing,
    kinetic::Union{Nothing,KineticProfileData}=nothing)
    eq_input = run_input(eq_config, source)
    # A re-form may end a traced equilibrium inside the first pass's edge, or at the boundary itself.
    override_psi_nodes !== nothing && eq_input isa DirectRunInput && override_psi_nodes[end] <= 1.0 &&
        (eq_input.psihigh_resolved = override_psi_nodes[end])

    plasma_equilibrium = equilibrium_solver(eq_input; override_psi_nodes)

    # Forward the captured ingest so the gpec.h5 writer can snapshot it (nothing for analytic).
    plasma_equilibrium.ingest = eq_input.ingest
    plasma_equilibrium.flux_map = flux_map(eq_input)   # after the solver, so a direct input is rescaled at the axis
    # Snapshot analytic configs so caller mutations cannot affect a later re-form.
    source isa AnalyticEquilibriumConfig && (plasma_equilibrium.analytic = deepcopy(source))
    # Kinetic profiles: as passed, else the config's kinetic_file, else an IMAS dd's core_profiles
    plasma_equilibrium.kinetic = if kinetic !== nothing
        kinetic
    elseif !isempty(eq_config.kinetic_file) || !(source isa IMASdd.dd)
        configured_kinetic_profiles(eq_config)
    else
        read_imas_kinetic(eq_config, source, plasma_equilibrium.params.bt_sign * plasma_equilibrium.params.ip_sign)
    end

    equilibrium_global_parameters!(plasma_equilibrium)
    equilibrium_qfind!(plasma_equilibrium)
    equilibrium_gse!(plasma_equilibrium)

    return plasma_equilibrium
end

"""
    reform(equil::PlasmaEquilibrium, psi_nodes::Vector{Float64}; mtheta=equil.config.mtheta) -> PlasmaEquilibrium

Re-form `equil` on the ψ_N nodes `psi_nodes` from the source it remembers: the stored
`analytic` config, else its raw `ingest`, so no file is re-read; with neither it re-reads
`config.eq_filename`. Its kinetic profiles carry over. The nodes start at `psilow` and end at the edge `equil` was
formed to, or, for a traced equilibrium, inside it. `mtheta` sets the poloidal knot count of the re-formed equilibrium.
"""
function reform(equil::PlasmaEquilibrium, psi_nodes::Vector{Float64}; mtheta::Int=equil.config.mtheta)
    source = if equil.analytic !== nothing
        equil.analytic
    elseif equil.ingest !== nothing
        build_from_ingest(equil.config, equil.ingest)
    else
        nothing
    end
    config = mtheta == equil.config.mtheta ? equil.config :
             EquilibriumConfig(; (k => getfield(equil.config, k) for k in fieldnames(EquilibriumConfig))..., mtheta)
    return PlasmaEquilibrium(config, source; override_psi_nodes=psi_nodes, kinetic=equil.kinetic)
end

"""
    PlasmaEquilibrium(path::AbstractString; eq_type="efit", kwargs...) -> PlasmaEquilibrium

Read the equilibrium file at `path` and return the processed equilibrium. Convenience entry
point of the scripting API: `kwargs` are [`EquilibriumConfig`](@ref) fields, so
`PlasmaEquilibrium("g000001.00001"; jac_type="hamada", mpsi=128)` is the whole setup.

Only file-based equilibria go through this constructor. Analytic and IMAS equilibria have
their own `PlasmaEquilibrium(::AnalyticEquilibriumConfig)` and `PlasmaEquilibrium(::IMASdd.dd)` forms.

```julia
eq = PlasmaEquilibrium("input.geqdsk"; jac_type="hamada")
```
"""
function PlasmaEquilibrium(path::AbstractString; eq_type::String="efit", kwargs...)
    haskey(ANALYTIC_EQ, eq_type) &&
        error("$eq_type is an analytic equilibrium: build it with PlasmaEquilibrium($(ANALYTIC_EQ[eq_type].config_type)(...)) instead")
    return PlasmaEquilibrium(EquilibriumConfig(; eq_type, eq_filename=abspath(path), kwargs...))
end

"""
    analytic_eq_type(cfg::AnalyticEquilibriumConfig) -> String

The internal `eq_type` token of the `ANALYTIC_EQ` row whose config type `cfg` is.
"""
analytic_eq_type(cfg::AnalyticEquilibriumConfig) = only(k for (k, spec) in ANALYTIC_EQ if spec.config_type === typeof(cfg))

"""
    PlasmaEquilibrium(cfg::AnalyticEquilibriumConfig; kwargs...) -> PlasmaEquilibrium

Solve the analytic equilibrium described by `cfg` and return the processed equilibrium. The
`eq_type` is implied by the config type. `kwargs` are [`EquilibriumConfig`](@ref) fields.

```julia
eq = PlasmaEquilibrium(Equilibrium.SolovevConfig(; elongation=1.5); mpsi=0, psi_accuracy=1e-3)
```
"""
function PlasmaEquilibrium(cfg::AnalyticEquilibriumConfig; kwargs...)
    return PlasmaEquilibrium(EquilibriumConfig(; eq_type=analytic_eq_type(cfg), kwargs...), cfg)
end

"""
    PlasmaEquilibrium(dd::IMASdd.dd; kwargs...) -> PlasmaEquilibrium

Read the active equilibrium time slice of the IMAS data dictionary `dd` and return the processed
equilibrium (see [`read_imas`](@ref)): from its inverse flux-surface grid when it has one, keeping its
rectangular flux map for the field outside the plasma, else from the rectangular map. `kwargs` are
[`EquilibriumConfig`](@ref) fields; `imas_cocos` sets the ψ convention and `imas_use_inverse=false`
forms the equilibrium from the rectangular map.

```julia
eq = PlasmaEquilibrium(dd; imas_cocos=11, jac_type="hamada")
```
"""
function PlasmaEquilibrium(dd::IMASdd.dd; kwargs...)
    return PlasmaEquilibrium(EquilibriumConfig(; eq_type="imas", kwargs...), dd)
end
