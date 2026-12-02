"""
    PerturbedEquilibrium

Post-processing and visualization functions for GPEC perturbed equilibrium results. Each plot takes the
`PerturbedEquilibriumState` in memory or the path of a `gpec.h5` it was saved to, and throws an `ArgumentError`
naming what to change in the run when the source lacks the data it draws (see `Analysis.available_plots`).
"""
module PerturbedEquilibrium

using HDF5

using ..Analysis: register!, _require, _can, capabilities, REASONS, _draw
import ...PerturbedEquilibrium: PerturbedEquilibriumState, PlasmaResponse, dominant_coupling, vacuum_resonant_field
import ..CoilForcing: plot_control_surface, _control_surface_data, _equil_helicity

const Source = Union{AbstractString,PerturbedEquilibriumState}

const _COUPLING = "PerturbedEquilibrium/SingularCoupling/"
const _RESPONSE = "PerturbedEquilibrium/Response/"

# The penetrated field when the run carries a nonzero one (matched runs), otherwise `nothing`.
_penetrated(v) = isempty(v) || all(iszero, v) ? nothing : v

# The asymptotic set by default when the source carries no finite-width one (a matched result).
_default_asymptotic(s::PerturbedEquilibriumState) = isempty(s.resonant_area_weighted_field)
_default_asymptotic(h5path::AbstractString) = h5open(fid -> !haskey(fid, _COUPLING * "resonant_area_weighted_field"), h5path, "r")

_set_name(asymptotic::Bool) = asymptotic ? "asymptotic" : "finite-width"

# The applied resonant rows of one coupling set: from the finite-width ∂b^ψ/∂ψ jump, or with `asymptotic` from the asymptotic small solution.
function _coupling_data(s::PerturbedEquilibriumState, asymptotic::Bool)
    r = s.response
    sfx = asymptotic ? "_asymptotic" : ""
    pick(name) = getfield(s, Symbol(name, sfx))
    isempty(pick(:resonant_area_weighted_field)) && throw(ArgumentError("this result carries no $(_set_name(asymptotic)) resonant coupling"))
    return (; asymptotic, field=pick(:resonant_area_weighted_field), penetrated=_penetrated(s.penetrated_area_weighted_field), current=pick(:resonant_current),
        island_hw=pick(:island_half_width), chirikov=pick(:chirikov_parameter), delta_mn=pick(:delta_mn), psi=r.rational_psi, q=r.rational_q,
        m=r.rational_m_res, n=r.rational_n)
end

function _coupling_data(h5path::AbstractString, asymptotic::Bool)
    h5open(h5path, "r") do fid
        sfx = asymptotic ? "_asymptotic" : ""
        haskey(fid, _COUPLING * "resonant_area_weighted_field" * sfx) || throw(ArgumentError("$h5path carries no $(_set_name(asymptotic)) resonant coupling"))
        rd(name) = read(fid[_COUPLING*name])
        pen = haskey(fid, _COUPLING * "penetrated_area_weighted_field") ? _penetrated(rd("penetrated_area_weighted_field")) : nothing
        (; asymptotic, field=rd("resonant_area_weighted_field" * sfx), penetrated=pen, current=rd("resonant_current" * sfx),
            island_hw=rd("island_half_width" * sfx), chirikov=rd("chirikov_parameter" * sfx), delta_mn=rd("Delta_mn" * sfx), psi=rd("rational_psi"),
            q=rd("rational_q"), m=rd("rational_m"), n=rd("rational_n"))
    end
end
_coupling_data(src, asymptotic::Nothing=nothing) = _coupling_data(src, _default_asymptotic(src))

const _COMPONENTS = Dict(
    :xi_psi => (dataset="xi_psi", field=:psi, modes=:xi_modes, needs=:response_xi),
    :b_psi => (dataset="b_psi_area_weighted", field=:b_psi_area_weighted, modes=:b_modes, needs=:response_b),  # area-normalized b^ψ
    :Jb_theta => (dataset="Jb_theta", field=:theta, modes=:b_modes, needs=:response_b),
    :Jb_zeta => (dataset="Jb_zeta", field=:zeta, modes=:b_modes, needs=:response_b)
)

# A response component with q on the equilibrium's profile nodes and the rational surfaces the coupling resolved.
function _response_data(s::PerturbedEquilibriumState, component)
    c = _COMPONENTS[component]
    ffs = s.response.ffs
    prof = ffs.equil.profiles
    return (; data=getfield(getfield(s, c.modes), c.field), psi=s.psi_grid, mlow=ffs.mlow, mhigh=ffs.mhigh, nhigh=ffs.nhigh,
        q_psi=prof.xs, q=prof.q_spline.y, rational_psi=s.response.rational_psi, rational_m=s.response.rational_m_res)
end

function _response_data(h5path::AbstractString, component)
    h5open(h5path, "r") do fid
        coupled = haskey(fid, _COUPLING * "rational_psi")
        (; data=read(fid[_RESPONSE*_COMPONENTS[component].dataset]), psi=read(fid[_RESPONSE*"psi"]), mlow=read(fid["Info/mlow"]),
            mhigh=read(fid["Info/mhigh"]), nhigh=read(fid["Info/nhigh"]), q_psi=read(fid["Equilibrium/Profiles/psi"]),
            q=read(fid["Equilibrium/Profiles/q"]), rational_psi=coupled ? read(fid[_COUPLING*"rational_psi"]) : Float64[],
            rational_m=coupled ? read(fid[_COUPLING*"rational_m"]) : Int[])
    end
end

# Check `component` names a response field `src` holds; `_require` covers ξ, which every component's run also has.
function _require_component(fn, src, component)
    haskey(_COMPONENTS, component) || throw(ArgumentError("component must be one of :xi_psi, :b_psi, :Jb_theta, :Jb_zeta"))
    _require(fn, src)
    need = _COMPONENTS[component].needs
    need in capabilities(src) || throw(ArgumentError("$(nameof(fn)): $(REASONS[need])"))
    return nothing
end

# Drawing functions, defined by the GPECMakieExt extension.
function _plot_resonant_coupling end
function _plot_mode_spectrogram end
function _plot_perturbed_equilibrium_summary end

const _COUPLING_ROWS = (:field, :current, :island_hw, :chirikov, :delta_mn)

"""
    plot_resonant_area_weighted_field(src; asymptotic=nothing, save_path=nothing)

Plot the resonant coupling at each rational surface in rows sharing a q = m/n axis: the resonant area-weighted field
|b̄_res|, the resonant current |I_res|, the island half-width w/2, the effective island-overlap Chirikov parameter
and the forcing-driven Re Δ_mn. Toroidal mode numbers are distinguished by colour; the title counts the surfaces with
overlapping islands.

### Arguments

  - `src`: A `PerturbedEquilibriumState`, or the path of a `gpec.h5` it was saved to

### Keyword arguments

  - `asymptotic`: Draw the coupling from the asymptotic small solution (the `_asymptotic` outputs) instead of the finite-width
    jump (default: the asymptotic set when the result carries only that one, as a matched result does)
  - `save_path`: If given, save the figure to this path (default: `nothing`)

### Returns

A Makie `Figure`.
"""
function plot_resonant_area_weighted_field(src::Source; asymptotic::Union{Nothing,Bool}=nothing, save_path=nothing)
    _require(plot_resonant_area_weighted_field, src)
    return _draw(_plot_resonant_coupling, _coupling_data(src, asymptotic), _COUPLING_ROWS; save_path)
end

"""
    plot_resonant_area_weighted_field_amplitude(src; asymptotic=nothing, save_path=nothing)

Plot the resonant area-weighted field |b̄_res| = |Φ_res|/A at each rational surface [Pharr 2026], in tesla, beside the
penetrated field |b̄_pen| when the run carries one.

### Arguments

  - `src`: A `PerturbedEquilibriumState`, or the path of a `gpec.h5` it was saved to

### Keyword arguments

  - `asymptotic`: Draw the coupling from the asymptotic small solution (the `_asymptotic` outputs) instead of the finite-width
    jump (default: the asymptotic set when the result carries only that one, as a matched result does)
  - `save_path`: If given, save the figure to this path (default: `nothing`)

### Returns

A Makie `Figure`.
"""
function plot_resonant_area_weighted_field_amplitude(src::Source; asymptotic::Union{Nothing,Bool}=nothing, save_path=nothing)
    _require(plot_resonant_area_weighted_field_amplitude, src)
    return _draw(_plot_resonant_coupling, _coupling_data(src, asymptotic), (:field,); save_path)
end

"""
    plot_island_widths(src; asymptotic=nothing, save_path=nothing)

Plot the island half-width w/2 at each rational surface, in ψ_N.

### Arguments

  - `src`: A `PerturbedEquilibriumState`, or the path of a `gpec.h5` it was saved to

### Keyword arguments

  - `asymptotic`: Draw the coupling from the asymptotic small solution (the `_asymptotic` outputs) instead of the finite-width
    jump (default: the asymptotic set when the result carries only that one, as a matched result does)
  - `save_path`: If given, save the figure to this path (default: `nothing`)

### Returns

A Makie `Figure`.
"""
function plot_island_widths(src::Source; asymptotic::Union{Nothing,Bool}=nothing, save_path=nothing)
    _require(plot_island_widths, src)
    return _draw(_plot_resonant_coupling, _coupling_data(src, asymptotic), (:island_hw,); save_path)
end

"""
    plot_chirikov_parameter(src; asymptotic=nothing, save_path=nothing)

Plot the effective island-overlap Chirikov parameter at each rational surface, with the overlap threshold 1 marked.

### Arguments

  - `src`: A `PerturbedEquilibriumState`, or the path of a `gpec.h5` it was saved to

### Keyword arguments

  - `asymptotic`: Draw the coupling from the asymptotic small solution (the `_asymptotic` outputs) instead of the finite-width
    jump (default: the asymptotic set when the result carries only that one, as a matched result does)
  - `save_path`: If given, save the figure to this path (default: `nothing`)

### Returns

A Makie `Figure`.
"""
function plot_chirikov_parameter(src::Source; asymptotic::Union{Nothing,Bool}=nothing, save_path=nothing)
    _require(plot_chirikov_parameter, src)
    return _draw(_plot_resonant_coupling, _coupling_data(src, asymptotic), (:chirikov,); save_path)
end

"""
    plot_driven_delta_mn(src; asymptotic=nothing, save_path=nothing)

Plot the forcing-driven Re Δ_mn at each rational surface, the jump of ∂b^ψ/∂ψ across it that the applied forcing
drives; for the equilibrium's Δ′ matrix of a Riccati or Galerkin solve, see `ForceFreeStates.plot_delta_prime`.

### Arguments

  - `src`: A `PerturbedEquilibriumState`, or the path of a `gpec.h5` it was saved to

### Keyword arguments

  - `asymptotic`: Draw the coupling from the asymptotic small solution (the `_asymptotic` outputs) instead of the finite-width
    jump (default: the asymptotic set when the result carries only that one, as a matched result does)
  - `save_path`: If given, save the figure to this path (default: `nothing`)

### Returns

A Makie `Figure`.
"""
function plot_driven_delta_mn(src::Source; asymptotic::Union{Nothing,Bool}=nothing, save_path=nothing)
    _require(plot_driven_delta_mn, src)
    return _draw(_plot_resonant_coupling, _coupling_data(src, asymptotic), (:delta_mn,); save_path)
end

const _STYLES = (:log_heatmap, :linear_heatmap, :lines)

"""
    plot_mode_spectrogram(src; component=:xi_psi, style=:log_heatmap, save_path=nothing)

Plot a response component's poloidal harmonics against ψ_N, with the rational surfaces and the resonance m = n q(ψ)
marked.

### Arguments

  - `src`: A `PerturbedEquilibriumState` with the reconstructed response, or the path of a `gpec.h5` it was saved to

### Keyword arguments

  - `component`: `:xi_psi` (ξ^ψ, default), `:b_psi` (the area-weighted b̄^ψ, in T), `:Jb_theta` or `:Jb_zeta` (J·b^θ and
    J·b^ζ, in T m²)
  - `style`: `:log_heatmap` (default), `:linear_heatmap`, or `:lines` (the eight largest harmonics)
  - `save_path`: If given, save the figure to this path (default: `nothing`)

### Returns

A Makie `Figure`.
"""
function plot_mode_spectrogram(src::Source; component=:xi_psi, style=:log_heatmap, save_path=nothing)
    style in _STYLES || throw(ArgumentError("style must be :log_heatmap, :linear_heatmap or :lines"))
    _require_component(plot_mode_spectrogram, src, component)
    return _draw(_plot_mode_spectrogram, _response_data(src, component), component; style, save_path)
end

"""
    plot_perturbed_equilibrium_summary(src; save_path=nothing)

Plot the panels the source supplies: the resonant field at each rational surface, the edge b̄^ψ spectrum, the
ξ^ψ spectrogram and, from a state in memory, b_n on the poloidal plane at φ = 0.

### Arguments

  - `src`: A `PerturbedEquilibriumState`, or the path of a `gpec.h5` it was saved to

### Keyword arguments

  - `save_path`: If given, save the figure to this path (default: `nothing`)

### Returns

A Makie `Figure`. Throws an `ArgumentError` when no panel can be drawn.
"""
function plot_perturbed_equilibrium_summary(src::Source; save_path=nothing)
    _require(plot_perturbed_equilibrium_summary, src)
    caps = capabilities(src)
    coupling = _can(plot_resonant_area_weighted_field_amplitude, caps) ? _coupling_data(src, nothing) : nothing
    edge = :response_b in caps ? _response_data(src, :b_psi) : nothing
    xi = _can(plot_mode_spectrogram, caps) ? _response_data(src, :xi_psi) : nothing
    rz = src isa PerturbedEquilibriumState && _can(plot_perturbed_field_rz, caps) ? _poloidal_data(src, :b_n) : nothing
    return _draw(_plot_perturbed_equilibrium_summary, coupling, edge, xi, rz; save_path)
end

# (R, Z) of the flux surface ψ at SFL angle θ ∈ [0, 1).
function _rz(equil, psi, theta, hint)
    r = sqrt(max(0.0, equil.rzphi_rsquared((psi, theta); hint)))
    eta = 2π * (theta + equil.rzphi_offset((psi, theta); hint))
    return equil.ro + r * cos(eta), equil.zo + r * sin(eta)
end

# A closed flux-surface outline in (R, Z).
function _outline(equil, psi; ntheta=256)
    hint = (Ref(1), Ref(1))
    pts = [_rz(equil, psi, θ, hint) for θ in range(0, 1; length=ntheta + 1)]
    return first.(pts), last.(pts)
end

const _NORMAL = Dict(:b_n => :b_n_modes, :xi_n => :xi_n_modes)

# The stored normal field or displacement summed over harmonics into real space on the poloidal plane at toroidal angle
# φ, on the flux-surface grid (every `every`-th ψ), with outlines of the rational surfaces and the boundary.
function _poloidal_data(pe::PerturbedEquilibriumState, component; phi=0.0, ntheta=256, every=4)
    haskey(_NORMAL, component) || throw(ArgumentError("component must be :b_n or :xi_n"))
    X = getfield(pe, _NORMAL[component])
    resp = pe.response
    equil = resp.ffs.equil
    rows = 1:every:length(pe.psi_grid)
    θs = range(0, 1; length=ntheta + 1)
    R, Z, V = (zeros(length(rows), length(θs)) for _ in 1:3)
    hint = (Ref(1), Ref(1))
    for (a, i) in enumerate(rows), (b, θ) in enumerate(θs)
        psi = pe.psi_grid[i]
        R[a, b], Z[a, b] = _rz(equil, psi, θ, hint)
        ν = equil.rzphi_nu((psi, θ); hint)
        V[a, b] = real(sum(X[i, k] * cis(2π * resp.m_modes[k] * θ + resp.n_modes[k] * (ν - phi)) for k in axes(X, 2)))
    end
    outlines = [_outline(equil, psi) for psi in vcat(resp.rational_psi, pe.psi_grid[end])]
    return (; R, Z, values=V, outlines, phi)
end

# The boundary in (R, Z) at toroidal angle φ with its normal displacement ξ_n there.
function _boundary_displacement(pe::PerturbedEquilibriumState; phi=0.0, ntheta=720)
    resp = pe.response
    equil = resp.ffs.equil
    psi = pe.psi_grid[end]
    X = pe.xi_n_modes[end, :]
    hint = (Ref(1), Ref(1))
    θs = range(0, 1; length=ntheta + 1)
    pts = [_rz(equil, psi, θ, hint) for θ in θs]
    xi = [real(sum(X[k] * cis(2π * resp.m_modes[k] * θ + resp.n_modes[k] * (equil.rzphi_nu((psi, θ); hint) - phi)) for k in eachindex(X))) for θ in θs]
    return (; R=first.(pts), Z=last.(pts), xi)
end

# Island chains between ψ_s ∓ (w/2)|cos(ξ/2)|, ξ = mθ − nζ + α with α the phase of `field` on that surface: against the
# helical angle mθ − nζ (O-point at −α), and as (R, Z) polygons at toroidal angle φ; ψ is clipped to the last flux surface.
function _island_chains(pe::PerturbedEquilibriumState, halfwidth, field; phi=0.0, ntheta=1440)
    resp = pe.response
    equil = resp.ffs.equil
    psimax = pe.psi_grid[end]
    hint = (Ref(1), Ref(1))
    θs = collect(range(0, 1; length=ntheta + 1))
    helical = collect(range(-180, 180; length=721))
    chains = NamedTuple[]
    for row in eachindex(resp.rational_psi)
        psis, m, n, w = resp.rational_psi[row], resp.rational_m_res[row], resp.rational_n[row], halfwidth[row]
        w > 0 || continue
        α = angle(field[row])
        band(half) = (clamp.(psis .- half, 0.0, psimax), clamp.(psis .+ half, 0.0, psimax))
        lo, hi = band([w * abs(cos((deg2rad(h) + α) / 2)) for h in helical])
        rlo, rhi = band([w * abs(cos((2π * m * θ + n * (equil.rzphi_nu((psis, θ); hint) - phi) + α) / 2)) for θ in θs])
        outer = [_rz(equil, p, θ, hint) for (p, θ) in zip(rhi, θs)]
        inner = [_rz(equil, p, θ, hint) for (p, θ) in zip(rlo, θs)]
        push!(chains, (; label="$m/$n", psis, w, helical, lo, hi, polygon=vcat(outer, reverse(inner))))
    end
    return (; chains, phi, surfaces=[_outline(equil, p * psimax) for p in range(0.1, 1; length=10)])
end

# Drawing functions, defined by the GPECMakieExt extension.
function _plot_perturbed_field_rz end
function _plot_islands end

"""
    plot_perturbed_field_rz(pe; component=:b_n, phi=0.0, deform=false, clip=0.9, save_path=nothing)

Plot the perturbed normal field b_n or normal displacement ξ_n on the poloidal plane at toroidal angle φ, drawn on the
flux-surface grid with the rational surfaces outlined; with `deform`, also the boundary displaced along its normal by
a scaled ξ_n over the equilibrium outline.

### Arguments

  - `pe`: A `PerturbedEquilibriumState` with the stored normal field and displacement

### Keyword arguments

  - `component`: `:b_n` (T, default) or `:xi_n` (m)
  - `phi`: Toroidal angle in radians (default: `0.0`)
  - `deform`: Draw the displaced boundary, scaled so its largest displacement is 5 % of the minor radius (default: `false`)
  - `clip`: Quantile of |value| that sets the symmetric colour range; larger values saturate. `1` shows the full range (default: `0.9`)
  - `save_path`: If given, save the figure to this path (default: `nothing`)

### Returns

A Makie `Figure`.
"""
function plot_perturbed_field_rz(pe::PerturbedEquilibriumState; component=:b_n, phi=0.0, deform=false, clip=0.9, save_path=nothing)
    _require(plot_perturbed_field_rz, pe)
    0 < clip <= 1 || throw(ArgumentError("plot_perturbed_field_rz: clip must be in (0, 1], got $clip"))
    d = _poloidal_data(pe, component; phi)
    boundary = deform ? _boundary_displacement(pe; phi) : nothing
    return _draw(_plot_perturbed_field_rz, d, component, boundary; clip, save_path)
end

"""
    plot_effective_islands(pe; asymptotic=nothing, vacuum=false, phi=0.0, save_path=nothing)

Plot the island chains the effective resonant flux would open, against the helical angle mθ − nζ and on the poloidal
plane at toroidal angle φ, with each chain's half-width w/2 (in ψ_N) listed. The chains take the phase of the stored effective field.

### Arguments

  - `pe`: A `PerturbedEquilibriumState` with the singular coupling

### Keyword arguments

  - `asymptotic`: Use the coupling from the asymptotic small solution (the `_asymptotic` outputs) instead of the finite-width
    jump (default: the asymptotic set when the result carries only that one, as a matched result does)
  - `vacuum`: Also outline the islands the coils alone would open, with no plasma response; needs a coil forcing
    (default: `false`)
  - `phi`: Toroidal angle in radians (default: `0.0`)
  - `save_path`: If given, save the figure to this path (default: `nothing`)

### Returns

A Makie `Figure`.
"""
function plot_effective_islands(pe::PerturbedEquilibriumState; asymptotic::Union{Nothing,Bool}=nothing, vacuum::Bool=false, phi=0.0, save_path=nothing)
    _require(plot_effective_islands, pe)
    d = _coupling_data(pe, asymptotic)
    title = d.asymptotic ? "Effective islands (asymptotic)" : "Effective islands"
    return _draw(_plot_islands, _island_chains(pe, d.island_hw, d.field; phi), title; vacuum=_vacuum_chains(pe, vacuum; phi), save_path)
end

# The islands the coils alone would open, or nothing.
function _vacuum_chains(pe, vacuum; phi)
    vacuum || return nothing
    v = vacuum_resonant_field(pe)
    return _island_chains(pe, v.island_half_width, v.field; phi)
end

"""
    plot_islands(pe; asymptotic=nothing, vacuum=false, phi=0.0, save_path=nothing)

Plot the island chains of the penetrated field over those the effective resonant flux would open, against the helical
angle mθ − nζ and on the
poloidal plane at toroidal angle φ. The penetrated half-width scales from the effective one as w² ∝ |b̄|:
w_pen = w_eff √(|b̄_pen| / |b̄_res|). Each chain takes the phase of its own field.

### Arguments

  - `pe`: A `PerturbedEquilibriumState` from a matched run, which carries a penetrated field

### Keyword arguments

  - `asymptotic`: Use the effective coupling from the asymptotic small solution (the `_asymptotic` outputs) instead of the
    finite-width jump (default: the asymptotic set when the result carries only that one, as a matched result does)
  - `vacuum`: Also outline the islands the coils alone would open, with no plasma response; needs a coil forcing
    (default: `false`)
  - `phi`: Toroidal angle in radians (default: `0.0`)
  - `save_path`: If given, save the figure to this path (default: `nothing`)

### Returns

A Makie `Figure`.
"""
function plot_islands(pe::PerturbedEquilibriumState; asymptotic::Union{Nothing,Bool}=nothing, vacuum::Bool=false, phi=0.0, save_path=nothing)
    _require(plot_islands, pe)
    d = _coupling_data(pe, asymptotic)
    pen = pe.penetrated_area_weighted_field
    w_pen = d.island_hw .* sqrt.(abs.(pen) ./ max.(abs.(d.field), floatmin()))
    effective = _island_chains(pe, d.island_hw, d.field; phi)
    return _draw(_plot_islands, _island_chains(pe, w_pen, pen; phi), "Penetrated and effective islands"; effective,
        vacuum=_vacuum_chains(pe, vacuum; phi), save_path)
end

# The coupling matrices a response can carry, by their name without the `C_` prefix.
const _MATRICES = (:resonant_area_weighted_field, :resonant_current, :island_width_sq, :delta_mn, :penetrated_area_weighted_field,
    :resonant_area_weighted_field_asymptotic, :resonant_current_asymptotic, :island_width_sq_asymptotic, :delta_mn_asymptotic)

# The named coupling matrix of `resp` and its SVD over the core window, as the stored dominant mode is taken.
function _coupling_svd(resp::PlasmaResponse, matrix, fn)
    name = something(matrix, isempty(resp.C_resonant_area_weighted_field) ? :resonant_area_weighted_field_asymptotic : :resonant_area_weighted_field)
    name in _MATRICES || throw(ArgumentError("$(nameof(fn)): matrix must be one of $(_MATRICES), got :$name"))
    C = getfield(resp, Symbol(:C_, name))
    (isempty(C) || all(iszero, C)) && throw(ArgumentError("$(nameof(fn)): the plasma response carries no C_$name"))
    return (; name, C, dom=dominant_coupling(C, resp.rational_psi))
end

"""
    plot_dominant_mode_surface(src; matrix=nothing, mode=1, n=nothing, save_path=nothing)

Plot dominant mode `mode` of a coupling matrix, its right singular vector, as the normal field it represents on the
control surface: toroidal angle φ against poloidal angle θ, in arbitrary units (the vector has unit norm).

### Arguments

  - `src`: A `PlasmaResponse`, or a `PerturbedEquilibriumState` (its response's modes)

### Keyword arguments

  - `matrix`: The coupling matrix, a `C_` field of the response without the prefix: `:resonant_area_weighted_field`,
    `:resonant_current`, `:island_width_sq`, `:delta_mn`, their `_asymptotic` forms, or `:penetrated_area_weighted_field`
    (default: `:resonant_area_weighted_field`, or `:resonant_area_weighted_field_asymptotic` for a response that carries only
    the asymptotic set, as a matched one does)
  - `mode`: Which dominant mode, 1 the strongest (default: `1`)
  - `n`: Toroidal mode number drawn (default: the first)
  - `save_path`: If given, save the figure to this path (default: `nothing`)

### Returns

A Makie `Figure`.
"""
function plot_dominant_mode_surface(src::Union{PlasmaResponse,PerturbedEquilibriumState}; matrix::Union{Nothing,Symbol}=nothing, mode::Int=1, n=nothing,
    save_path=nothing)
    _require(plot_dominant_mode_surface, src)
    resp = src isa PlasmaResponse ? src : src.response
    c = _coupling_svd(resp, matrix, plot_dominant_mode_surface)
    nk = length(c.dom.singular_values)
    1 <= mode <= nk || throw(ArgumentError("plot_dominant_mode_surface: mode must be 1 to $nk"))
    σ = c.dom.singular_values[mode]
    return plot_control_surface(resp, c.dom.right_singular_vectors[:, mode]; n, arb=true,
        label="dominant mode $mode of C_$(c.name) (σ = $(round(σ; sigdigits=3)))", save_path)
end

# Each dominant mode's b_n at toroidal angle `phi` around the control-surface cross-section, normalized to its peak there,
# with the boundary in (R, Z). The map's φ = 0 column of the spectrum rotated by e^{i n h φ} is the field at φ.
function _singular_mode_rz_data(resp::PlasmaResponse, c, modes, phi; mtheta=512)
    equil = resp.ffs.equil
    hint = (Ref(1), Ref(1))
    turn = cis(first(resp.n_modes) * _equil_helicity(equil) * phi)
    return map(modes) do k
        v = c.dom.right_singular_vectors[:, k]
        d = _control_surface_data(resp, v .* turn; nphi=1, mtheta)
        b = d.field[:, 1] ./ maximum(abs, d.field[:, 1])
        pts = [_rz(equil, equil.rzphi_xs[end], mod(θ / 360, 1), hint) for θ in d.theta]
        R, Z = first.(pts), last.(pts)
        (; mode=k, matrix=c.name, sigma=c.dom.singular_values[k], phi, R=[R; R[1]], Z=[Z; Z[1]], b=[b; b[1]])
    end
end

function _plot_singular_mode_rz end

"""
    plot_singular_mode_rz(src; matrix=nothing, modes=nothing, phi=0.0, save_path=nothing)

Plot the dominant modes of a coupling matrix on the control-surface cross-section: the boundary in (R, Z) as a band
coloured by each mode's normal field b_n at toroidal angle φ, normalized to its peak, one panel per mode. The modes come
from the matrix's SVD over the rational surfaces with ψ_N ≤ 0.9.

### Arguments

  - `src`: A `PlasmaResponse`, or a `PerturbedEquilibriumState` (its response's modes)

### Keyword arguments

  - `matrix`: The coupling matrix, a `C_` field of the response without the prefix: `:resonant_area_weighted_field`,
    `:resonant_current`, `:island_width_sq`, `:delta_mn`, their `_asymptotic` forms, or `:penetrated_area_weighted_field`
    (default: `:resonant_area_weighted_field`, or `:resonant_area_weighted_field_asymptotic` for a response that carries only
    the asymptotic set, as a matched one does)
  - `modes`: Which dominant modes, 1 the strongest (default: the first three that exist)
  - `phi`: Toroidal angle in radians (default: `0.0`)
  - `save_path`: If given, save the figure to this path (default: `nothing`)

### Returns

A Makie `Figure`.
"""
function plot_singular_mode_rz(src::Union{PlasmaResponse,PerturbedEquilibriumState}; matrix::Union{Nothing,Symbol}=nothing, modes=nothing, phi=0.0,
    save_path=nothing)
    _require(plot_singular_mode_rz, src)
    resp = src isa PlasmaResponse ? src : src.response
    c = _coupling_svd(resp, matrix, plot_singular_mode_rz)
    nk = length(c.dom.singular_values)
    ks = something(modes, 1:min(3, nk))
    all(k -> 1 <= k <= nk, ks) || throw(ArgumentError("plot_singular_mode_rz: modes must lie in 1 to $nk"))
    return _draw(_plot_singular_mode_rz, _singular_mode_rz_data(resp, c, collect(ks), phi); save_path)
end

# Coupling matrix `c` of toroidal mode number `n` and its SVD C = U Σ Vᴴ: rows are rational surfaces, columns poloidal
# harmonics; U has rows only for the surfaces inside the SVD's core window, at `retained` in the row order.
function _coupling_matrix_data(resp::PlasmaResponse, c, n)
    n = something(n, first(resp.n_modes))
    n in resp.n_modes || throw(ArgumentError("plot_coupling_matrix: n = $n is not one of the response's toroidal mode numbers $(unique(resp.n_modes))"))
    cols = findall(==(n), resp.n_modes)
    rows = findall(==(n), resp.rational_n)
    dom = c.dom
    inwindow = [i for (i, r) in enumerate(dom.rational_index) if r in rows]
    return (; matrix=c.name, m=resp.m_modes[cols], labels=["$(resp.rational_m_res[r])/$n" for r in rows], m_res=resp.rational_m_res[rows],
        C=c.C[rows, cols], sigma=dom.singular_values, U=dom.left_singular_vectors[inwindow, :],
        retained=[findfirst(==(dom.rational_index[i]), rows) for i in inwindow], V=dom.right_singular_vectors[cols, :])
end

function _plot_coupling_matrix end

"""
    plot_coupling_matrix(src; matrix=nothing, n=nothing, save_path=nothing)

Plot a coupling matrix C, the response at each rational surface per unit applied harmonic b̃_m (by default the resonant
area-weighted field b̄_res), with its singular value decomposition C = U Σ Vᴴ: |C| against surface and m, the left
singular vectors |U| on the same surface axis, the right singular vectors |V| on the same m axis (V₁ is the dominant
mode), and the singular values σ. Surfaces outside the decomposition's core window are shaded.

### Arguments

  - `src`: A `PlasmaResponse`, or a `PerturbedEquilibriumState` (its response's matrix)

### Keyword arguments

  - `matrix`: The coupling matrix, a `C_` field of the response without the prefix: `:resonant_area_weighted_field`,
    `:resonant_current`, `:island_width_sq`, `:delta_mn`, their `_asymptotic` forms, or `:penetrated_area_weighted_field`
    (default: `:resonant_area_weighted_field`, or `:resonant_area_weighted_field_asymptotic` for a response that carries only
    the asymptotic set, as a matched one does)
  - `n`: Toroidal mode number drawn (default: the first)
  - `save_path`: If given, save the figure to this path (default: `nothing`)

### Returns

A Makie `Figure`.
"""
function plot_coupling_matrix(src::Union{PlasmaResponse,PerturbedEquilibriumState}; matrix::Union{Nothing,Symbol}=nothing, n=nothing, save_path=nothing)
    _require(plot_coupling_matrix, src)
    resp = src isa PlasmaResponse ? src : src.response
    return _draw(_plot_coupling_matrix, _coupling_matrix_data(resp, _coupling_svd(resp, matrix, plot_coupling_matrix), n); save_path)
end

const _PE_SOURCES = (PerturbedEquilibriumState, AbstractString)
register!(plot_perturbed_equilibrium_summary, _PE_SOURCES, (), "resonant field, edge b̄^ψ spectrum, ξ^ψ spectrogram and b_n on the poloidal plane";
    any_of=((:singular_coupling,), (:response_b,), (:response_xi,), (:response_n,)))
register!(plot_resonant_area_weighted_field, _PE_SOURCES, (:singular_coupling,), "resonant coupling rows per rational surface")
register!(plot_resonant_area_weighted_field_amplitude, _PE_SOURCES, (:singular_coupling,), "|b̄_res| per rational surface")
register!(plot_island_widths, _PE_SOURCES, (:singular_coupling,), "island half-width per rational surface")
register!(plot_chirikov_parameter, _PE_SOURCES, (:singular_coupling,), "effective island-overlap Chirikov parameter per rational surface")
register!(plot_driven_delta_mn, _PE_SOURCES, (:singular_coupling,), "forcing-driven Δ_mn per rational surface")
register!(plot_mode_spectrogram, _PE_SOURCES, (:response_xi,), "response harmonics against ψ_N (component = :xi_psi, :b_psi, :Jb_theta, :Jb_zeta)")
register!(plot_dominant_mode_surface, (PlasmaResponse, PerturbedEquilibriumState), (:coupling_matrices,),
    "a dominant mode of a coupling matrix as b_n on the control surface (matrix = which C_)")
register!(plot_singular_mode_rz, (PlasmaResponse, PerturbedEquilibriumState), (:coupling_matrices,),
    "dominant modes of a coupling matrix as b_n on the control-surface cross-section (matrix = which C_)")
register!(plot_coupling_matrix, (PlasmaResponse, PerturbedEquilibriumState), (:coupling_matrices,),
    "a coupling matrix |C| with its singular values and left and right singular vectors (matrix = which C_)")
register!(plot_perturbed_field_rz, (PerturbedEquilibriumState,), (:response_n,), "b_n or ξ_n on the poloidal plane (deform = true for the displaced boundary)")
register!(plot_effective_islands, (PerturbedEquilibriumState,), (:singular_coupling,), "island chains from the effective resonant flux")
register!(plot_islands, (PerturbedEquilibriumState,), (:singular_coupling, :penetrated_field), "island chains from the penetrated field over the effective ones")

end # module PerturbedEquilibrium
