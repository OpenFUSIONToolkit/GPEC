# LayerOverlap.jl
#
# Resistive-layer overlap scan: where adjacent rational surfaces' resistive layers run into each other,
# past which the matched-asymptotic treatment is not defined. Criterion: Fitzpatrick, Nucl. Fusion 2025
# (doi 10.1088/1741-4326/ae4fdd) Sect. 5.9, with the diffusive-resistive width of its Eq. (100).
# Usage is documented in the integration-domain truncation section of docs/src/stability.md.
# Lives in `Tearing` because it needs `ForceFreeStates._find_rational_surfaces`, and `InnerLayer` loads first.
# The scan only recommends a domain; nothing here re-forms the equilibrium.
using ..Utilities: KineticProfiles
using ..ForceFreeStates: _find_rational_surfaces, SingType
using ..InnerLayer.SLAYER: SLAYERParameters, build_slayer_inputs, slayer_algebraic_widths, riccati_del_s,
    surface_minor_radius, surface_da_dpsi, radial_label
using ..Utilities.NeoclassicalResistivity: NeoResistivityModel, SauterNeoModel
using ..Equilibrium: separatrix_q_law, separatrix_q, separatrix_q_psi, separatrix_q_dqdpsi, InverseIngest, CombinedIngest
using FastInterpolations: cubic_interp, ExtendExtrap, DerivOp
using Roots: find_zero, Brent
using Printf: @sprintf

"""
    LayerOverlapScan

Per-surface resistive layer widths and the `psihigh` they imply, from
[`resistive_layer_overlap`](@ref).

All widths are in **normalized flux**, converted from metres by `Δψ = w / |da/dψ|` so they compare
against surface separations in ψ.

## Fields

  - `m`, `n` -- resonant mode numbers per surface, ordered by increasing ψ
  - `psi` -- surface location in normalized flux
  - `rs` -- minor radius at the surface in meters
  - `delta_s_m` -- `|δ_s|`, the Riccati resistive layer width, in meters
  - `width_delta_s` -- the same width in normalized flux, `|δ_s|/|da/dψ|`
  - `width_visco` -- the visco-resistive comparison scale as a Δψ width
  - `width_dr` -- the diffusive-resistive width of Fitzpatrick (2025) Eq. (100) as a Δψ width; the
    criterion the recommendation uses (Sect. 5.6: strong shear near the separatrix puts every layer in the DR regime)
  - `extrapolated` -- true when the surface was located outside the
    equilibrium's ψ grid via the edge q-law
  - `psihigh_delta_s`, `psihigh_visco`, `psihigh_dr` -- domain implied by each width
    channel, `nothing` when that channel never overlaps within the scanned range
  - `psihigh` -- the recommendation, equal to `psihigh_dr`; the other two channels are reported
    for comparison and do not set the domain
  - `first_overlap` -- index of the first surface that overlaps its inner
    neighbour, `nothing` when none do
  - `caveats` -- reasons the verdict itself is qualified: an overlap that could not be
    established or excluded, or one decided by a surface placed on the separatrix law
  - `notes` -- per-surface and bookkeeping detail that does not qualify the verdict
  - `stand_in` -- plasma the widths were scored on: 0 the run's kinetic profiles, 1 those profiles held flat beyond
    their last point, 2 the separatrix estimate made from the equilibrium
  - `unscored` -- number of surfaces that could not be scored and may hide an overlap: those inside the overlap point,
    or all of them when no overlap was found
"""
struct LayerOverlapScan
    m::Vector{Int}
    n::Vector{Int}
    psi::Vector{Float64}
    rs::Vector{Float64}
    delta_s_m::Vector{Float64}
    width_delta_s::Vector{Float64}
    width_visco::Vector{Float64}
    width_dr::Vector{Float64}
    extrapolated::Vector{Bool}
    psihigh_delta_s::Union{Float64,Nothing}
    psihigh_visco::Union{Float64,Nothing}
    psihigh_dr::Union{Float64,Nothing}
    psihigh::Union{Float64,Nothing}
    first_overlap::Union{Int,Nothing}
    caveats::Vector{String}
    notes::Vector{String}
    stand_in::Int
    unscored::Int
end

# Keyword constructor, so an empty scan names only the fields it sets.
LayerOverlapScan(; m=Int[], n=Int[], psi=Float64[], rs=Float64[], delta_s_m=Float64[],
    width_delta_s=Float64[], width_visco=Float64[], width_dr=Float64[], extrapolated=Bool[],
    psihigh_delta_s=nothing, psihigh_visco=nothing, psihigh_dr=nothing, psihigh=nothing,
    first_overlap=nothing, caveats=String[], notes=String[], stand_in=0, unscored=0) =
    LayerOverlapScan(m, n, psi, rs, delta_s_m, width_delta_s, width_visco, width_dr, extrapolated,
        psihigh_delta_s, psihigh_visco, psihigh_dr, psihigh, first_overlap, caveats, notes, stand_in, unscored)

# Real q spline of an inverse equilibrium, which carries q out to ψ = 1 (the direct path traces q only to psihigh).
_inverse_q_spline(ingest::InverseIngest) =
    cubic_interp(collect(Float64, ingest.sq_xs), collect(Float64, ingest.sq_fs[:, 3]);
        extrap=ExtendExtrap())

# Locate q = q_target on the real q profile, between `psi_lo` and `psi_hi`. Returns nothing when
# the target is outside the range this equilibrium actually reaches.
function _real_q_surface(qspl, q_target::Real, psi_lo::Float64, psi_hi::Float64)
    q_lo, q_hi = Float64(qspl(psi_lo)), Float64(qspl(psi_hi))
    (q_lo - q_target) * (q_hi - q_target) <= 0 || return nothing
    return find_zero(p -> Float64(qspl(p)) - q_target, (psi_lo, psi_hi), Brent())
end

"""
    resistive_layer_overlap(equil, profiles::KineticProfiles; n_tor, kwargs...)
        -> LayerOverlapScan

Locate the q = m/`n_tor` rational surfaces, compute each one's resistive layer
width, and report the outermost `psihigh` at which adjacent layers are still
separated.

Surfaces beyond the grid come from the inverse equilibrium's own q, or from
[`separatrix_q_law`](@ref) on the direct path, when `extrapolate=true`; only the first rational
past ψ = 1 is placed, and it is scored only if the kinetic profiles reach it. The recommendation
never exceeds ψ = 1, and when no overlap is established the domain keeps its requested limit.
Widths come from [`slayer_algebraic_widths`](@ref) via [`build_slayer_inputs`](@ref), with the
same plasma inputs and resistivity closure as the SLAYER analysis; `delta_s` is a Riccati
comparison only.

## Arguments

  - `equil` -- a formed `PlasmaEquilibrium`
  - `profiles` -- `KineticProfiles` spanning the scanned ψ range

## Keyword arguments

  - `n_tor` -- toroidal mode number; surfaces are q = m/`n_tor`

  - `m_max` -- runaway backstop on the poloidal mode number (default `2000`), not a physics limit;
    if it stops the outward search, `caveats` says so
  - `max_layer_solves` -- maximum number of surfaces scored, innermost kept (default `64`); `caveats`
    records when it truncates
  - `psihigh_safe` -- treat this as the outer edge of trusted equilibrium data
    (default `equil.profiles.xs[end]`)
  - `psi_gap` -- minimum distance from the separatrix flux for a placed surface on the direct path
    (default `1e-9`, numerical); inverse equilibria ignore it
  - `extrapolate` -- search past `psihigh_safe` on the separatrix q-law (default `true`)
  - `theta` -- poloidal angle for the minor-radius chord, used only by `rs_method=:midplane` (default `0.0`)
  - `rs_method` -- radial label of the widths and their ψ Jacobian (default `:flux`, the label
    Fitzpatrick Eq. (100) is anchored to; see `radial_label`)
  - `bt`, `mu_i`, `mu_rho`, `zeff`, `chi_perp_e`, `chi_perp_i`, `chi_tor`, `tau_E`, `P_perp_model`, `resistivity_model`, `lnLambda_form`
    -- passed through to `build_slayer_inputs`. The defaults are placeholders: pass the run's own values

Surface `k` overlaps its inner neighbour when `ψ_k − w_k/2 < ψ_{k-1} + w_{k-1}/2`. Both surfaces are
then contaminated, so the recommendation is surface `k-1`'s own ψ.
"""
function resistive_layer_overlap(equil, profiles::KineticProfiles;
    n_tor::Integer,
    m_max::Integer=2000,
    max_layer_solves::Integer=64,
    psihigh_safe::Real=Float64(equil.profiles.xs[end]),
    psi_gap::Real=1e-9,
    extrapolate::Bool=true,
    theta::Real=0.0,
    rs_method::Symbol=:flux,
    bt=nothing,
    mu_i::Real=2.0,
    mu_rho=mu_i,
    zeff=1.0,
    chi_perp_e=1.0,
    chi_perp_i=nothing,
    chi_tor=1.0,
    tau_E::Union{Real,Nothing}=nothing,
    P_perp_model::Symbol=:D_perp,
    resistivity_model::NeoResistivityModel=SauterNeoModel(),
    lnLambda_form::Symbol=:nrl)

    n_tor > 0 || throw(ArgumentError("resistive_layer_overlap: n_tor must be positive, got $n_tor"))
    psihigh_safe = Float64(psihigh_safe)
    caveats, notes = String[], String[]

    # In-grid surfaces for this n, ordered outward.
    found = [(m=s.m, psi=s.psifac, extrap=false)
             for s in _find_rational_surfaces(equil, Int(n_tor), Int(n_tor))
             if s.psifac <= psihigh_safe && s.m <= m_max]
    sort!(found; by=s -> s.psi)

    # Surfaces past the grid. An inverse equilibrium already knows its real q out to ψ = 1, so
    # it is read rather than modelled; only the direct path needs the edge law.
    edge_fit = nothing
    inv_ingest = equil.ingest isa CombinedIngest ? equil.ingest.inverse : equil.ingest
    inv_q = inv_ingest isa InverseIngest ? _inverse_q_spline(inv_ingest) : nothing
    if extrapolate && inv_q !== nothing
        psi_top = 1.0                      # a prescribed boundary, not a separatrix
        m_start = isempty(found) ? 1 : maximum(s.m for s in found) + 1
        n_before = length(found)
        reached_end = false
        for m in m_start:Int(m_max)
            psi_m = _real_q_surface(inv_q, m / n_tor, psihigh_safe, psi_top)
            if psi_m === nothing
                reached_end = true         # q never reaches m/n inside this equilibrium
                break
            end
            psi_m > psihigh_safe || continue
            push!(found, (m=m, psi=psi_m, extrap=true))
        end
        !reached_end && m_start <= m_max &&
            push!(caveats,
                "outward search stopped at the m_max = $m_max backstop rather than at the boundary " *
                "q; a \"no overlap\" result here is not conclusive -- raise m_max")
        length(found) > n_before &&
            push!(notes, "inverse equilibrium: surfaces beyond ψ = $(@sprintf("%.6f", psihigh_safe)) " *
                         "read from the real q profile out to ψ = 1 (no edge-law extrapolation)")
    elseif extrapolate
        edge_fit = separatrix_q_law(equil; psi_max=psihigh_safe)
        if edge_fit === nothing
            push!(
                notes,
                "no separatrix q-law: no X-point was found from the outermost flux surface, " *
                "or the law it gives does not reproduce the traced shear " *
                "there, so no surfaces are placed beyond ψ = $(@sprintf("%.6f", psihigh_safe))"
            )
        else
            # Every q = m/n above the anchor lies beyond the grid, so start at the first such m.
            m_start = floor(Int, n_tor * abs(edge_fit.q_anchor)) + 1
            m_grid = isempty(found) ? 0 : maximum(s.m for s in found)
            n_before = length(found)
            # Should stop within psi_gap of the separatrix flux; stopping on m_max is recorded as a caveat.
            reached_separatrix = false
            for m in m_start:Int(m_max)
                psi_m = separatrix_q_psi(edge_fit, sign(edge_fit.q_anchor) * m / n_tor; psi_gap=psi_gap)
                if psi_m === nothing
                    reached_separatrix = true
                    break
                end
                push!(found, (m=m, psi=psi_m, extrap=true))
                # One rational past ψ = 1 decides whether the outermost surface inside is clean.
                if psi_m > 1.0
                    reached_separatrix = true
                    break
                end
            end
            if !reached_separatrix && m_start <= m_max
                push!(caveats,
                    "outward search stopped at the m_max = $m_max backstop rather than at the " *
                    "separatrix; a \"no overlap\" result here is not conclusive -- raise m_max")
            end
            0 < m_grid < m_start - 1 &&
                push!(caveats,
                    "q = $(m_grid + 1)/$n_tor through $(m_start - 1)/$n_tor lie inside the grid but were " *
                    "not located there; an overlap between them may be missed")
            length(found) > n_before && last(found).psi > 1.0 &&
                push!(notes,
                    "q = $(last(found).m)/$n_tor lies beyond the equilibrium's own boundary (ψ = 1), inside its " *
                    "X-point flux ψ = $(@sprintf("%.6f", edge_fit.psi_x[1])); it is placed only to judge whether the " *
                    "outermost surface inside is clean, and needs kinetic profiles past ψ = 1 to be scored")
        end
    end

    if isempty(found)
        push!(notes, "no q = m/$n_tor surfaces found")
        return LayerOverlapScan(; caveats=caveats, notes=notes)
    end

    # Beyond the grid the radial label takes q from whichever source placed the surfaces.
    q_beyond = inv_q !== nothing ? (ψ -> Float64(inv_q(ψ))) :
               edge_fit !== nothing ? (ψ -> separatrix_q(edge_fit, ψ)) : nothing
    # Widths are in metres of the `rs_method` label, so convert to flux with that label's Jacobian.
    _, _dr_dpsi = radial_label(equil; rs_method=rs_method, theta=theta, q_beyond=q_beyond)

    ms, ns, psis, rss = Int[], Int[], Float64[], Float64[]
    dels_m, w_dels, w_visc, w_dr, extraps = Float64[], Float64[], Float64[], Float64[], Bool[]
    unscored = Float64[]

    # Bound the per-surface work; a "no overlap" verdict from a truncated list is not conclusive.
    if length(found) > max_layer_solves
        push!(caveats,
            "surface list truncated from $(length(found)) to the innermost $max_layer_solves for " *
            "the layer solve (max_layer_solves); a \"no overlap\" verdict here is not conclusive")
        found = found[1:max_layer_solves]
    end

    for s in found
        q_val = s.m / n_tor
        # dq/dψ from the equilibrium spline in-grid, from the edge law outside it.
        q1_val = if !s.extrap
            Float64(equil.profiles.q_deriv(s.psi))
        elseif inv_q !== nothing
            Float64(inv_q(s.psi; deriv=DerivOp(1)))   # real profile, not a model
        else
            separatrix_q_dqdpsi(edge_fit, s.psi)
        end
        da_dpsi = _dr_dpsi(s.psi)
        if !isfinite(da_dpsi) || da_dpsi == 0.0
            push!(notes, "m=$(s.m): da/dψ = $da_dpsi at ψ=$(@sprintf("%.6f", s.psi)); cannot convert width to flux units")
            push!(unscored, s.psi)
            continue
        end

        sing = SingType(; m=[s.m], n=[Int(n_tor)], psifac=s.psi, rho=sqrt(s.psi), q=q_val, q1=q1_val)
        # One surface at a time, so a degenerate surface (e.g. ω_*e == ω_*i) is skipped, not fatal.
        params = try
            build_slayer_inputs(equil, [sing], profiles; rs_method=rs_method, q_beyond=q_beyond,
                bt=bt, mu_i=mu_i, mu_rho=mu_rho, zeff=zeff, chi_perp_e=chi_perp_e, chi_perp_i=chi_perp_i, chi_tor=chi_tor,
                tau_E=tau_E, P_perp_model=P_perp_model,
                dr_val=0.0, dc_type=:none, theta=theta,
                resistivity_model=resistivity_model, lnLambda_form=lnLambda_form)
        catch err
            # Typically a DomainError: profiles that stop short of the surface, or negative shear under a sqrt.
            err isa Union{ArgumentError,DomainError} || rethrow()
            msg = err isa ArgumentError ? err.msg : sprint(showerror, err)
            push!(notes, "m=$(s.m) at ψ=$(@sprintf("%.6f", s.psi)): skipped -- $(replace(msg, '\n' => ' '))")
            push!(unscored, s.psi)
            continue
        end

        # The criterion needs only the algebraic DR width; a Riccati failure must not drop the surface,
        # or _first_overlap_limit would compare its neighbours across a doubled gap and miss an overlap.
        alg = slayer_algebraic_widths(params[1])
        if !isfinite(alg.delta_dr)
            push!(
                notes,
                "m=$(s.m) at ψ=$(@sprintf("%.6f", s.psi)): Eq. (100) width is not finite, so this " *
                "surface could not be scored"
            )
            push!(unscored, s.psi)
            continue
        end
        # delta_s is a comparison only; a failure leaves it NaN without touching the DR criterion.
        delta_s_m = try
            w = abs(riccati_del_s(params[1]) * params[1].d_beta)
            isfinite(w) || push!(notes, "m=$(s.m) at ψ=$(@sprintf("%.6f", s.psi)): del_s Riccati did not converge; " *
                                        "delta_s channel only, criterion unaffected")
            w
        catch err
            err isa Union{ArgumentError,DomainError} || rethrow()
            push!(notes, "m=$(s.m) at ψ=$(@sprintf("%.6f", s.psi)): del_s Riccati failed; delta_s channel only, " *
                         "criterion unaffected")
            NaN
        end
        lw = (; delta_s_m=delta_s_m, delta_dr=alg.delta_dr, delta_visco=alg.delta_visco)

        # Metres → normalized flux, so widths and surface separations are comparable.
        push!(ms, s.m)
        push!(ns, Int(n_tor))
        push!(psis, s.psi)
        push!(rss, params[1].rs)
        push!(dels_m, lw.delta_s_m)
        push!(w_dels, lw.delta_s_m / abs(da_dpsi))
        push!(w_visc, lw.delta_visco / abs(da_dpsi))
        push!(w_dr, lw.delta_dr / abs(da_dpsi))
        push!(extraps, s.extrap)
    end

    ph_dels, _ = _first_overlap_limit(psis, w_dels)
    ph_visc, _ = _first_overlap_limit(psis, w_visc)
    ph_dr, k_dr = _first_overlap_limit(psis, w_dr)
    # The DR channel is the criterion; the other two are for comparison.
    recommended = ph_dr
    # An unscored surface inside the overlap point (or anywhere, if none) may hide an overlap.
    n_hidden = count(p -> k_dr === nothing || p < psis[k_dr], unscored)
    n_hidden > 0 &&
        push!(caveats,
            k_dr === nothing ?
            "no overlap was established, with $n_hidden surface(s) that could not be scored (typically " *
            "kinetic profiles that stop short of them); the domain keeps its requested limit" :
            "$n_hidden surface(s) inside the reported overlap point could not be scored (typically " *
            "kinetic profiles that stop short of them); the first overlap may lie further in, so " *
            "this result is an outer bound")
    k_dr !== nothing && (extraps[k_dr] || extraps[k_dr-1]) &&
        push!(caveats,
            "the overlap point is decided by a surface placed on the separatrix law (q = $(ms[k_dr-1])/$n_tor " *
            "against $(ms[k_dr])/$n_tor), not by one traced inside the grid")

    return LayerOverlapScan(ms, ns, psis, rss, dels_m, w_dels, w_visc, w_dr, extraps,
        ph_dels, ph_visc, ph_dr, recommended, k_dr, caveats, notes, 0, n_hidden)
end

# Walk outward and return (recommended psilim, index of first overlapping surface).
# Overlap at k contaminates both k and k-1, so the limit is surface k-1's own position
# (Fitzpatrick 2025 Sect. 5.9 retains 0 < psi < 1 - eps_c with psi[k-1] as 1 - eps_c);
# offsetting by ±w[k-1]/2 either drops the last clean surface or can exceed psi = 1.
function _first_overlap_limit(psi::Vector{Float64}, w::Vector{Float64})
    for k in 2:length(psi)
        if psi[k] - w[k] / 2 < psi[k-1] + w[k-1] / 2
            return (psi[k-1], k)
        end
    end
    return (nothing, nothing)
end

function Base.show(io::IO, ::MIME"text/plain", s::LayerOverlapScan)
    println(io, "LayerOverlapScan: $(length(s.psi)) surface(s), n = ",
        isempty(s.n) ? "-" : string(s.n[1]))
    if !isempty(s.psi)
        println(io, rpad("q", 8), rpad("psi", 13), rpad("r_s [m]", 11),
            rpad("dpsi(del_s)", 14), rpad("dpsi(visco)", 14), rpad("dpsi(DR)", 14), "source")
        for i in eachindex(s.psi)
            println(io,
                rpad("$(s.m[i])/$(s.n[i])", 8),
                rpad(@sprintf("%.7f", s.psi[i]), 13),
                rpad(@sprintf("%.5f", s.rs[i]), 11),
                rpad(@sprintf("%.4e", s.width_delta_s[i]), 14),
                rpad(@sprintf("%.4e", s.width_visco[i]), 14),
                rpad(@sprintf("%.4e", s.width_dr[i]), 14),
                s.extrapolated[i] ? "extrapolated" : "in-grid")
        end
    end
    _fmt(x) = x === nothing ? "none (no overlap in range)" : @sprintf("%.7f", x)
    println(io, "  psihigh from |del_s| : ", _fmt(s.psihigh_delta_s))
    println(io, "  psihigh from visco   : ", _fmt(s.psihigh_visco))
    println(io, "  psihigh from Eq.(100): ", _fmt(s.psihigh_dr))
    println(io, "  recommended psihigh  : ", _fmt(s.psihigh))
    for note in s.notes
        println(io, "  note: ", note)
    end
    return nothing
end

# E×B rotation of the edge plasma standing in for missing kinetic profiles.
const NOMINAL_EDGE_OMEGA_E = 0.0
# Flux the stand-in profiles reach, past ψ = 1 so the surface that decides the last one inside is scored.
const NOMINAL_PROFILE_END = 1.001
# Stand-in profiles: d ln n/dψ (small, so the estimate stays the separatrix value across the edge) and η = d ln T/d ln n.
const NOMINAL_LOG_GRADIENT = 1e-3
const NOMINAL_ETA = 1.0

"""
    nominal_edge_plasma(estimate) -> KineticProfileData

Flat kinetic profiles at the separatrix temperature, density and diffusivity of a [`separatrix_plasma_estimate`](@ref),
for the layer-overlap scan of a run without kinetic profiles.
"""
function nominal_edge_plasma(estimate)
    psi = collect(range(0.0, NOMINAL_PROFILE_END; length=16))
    flat(x) = fill(x, length(psi))
    # Density and temperature fall off together, weakly: the gradient-weighted closures need the ratio of the two
    # log-gradients, which exactly flat profiles leave to rounding, while the diamagnetic frequencies stay negligible.
    falling(x, eta) = x .* exp.(-NOMINAL_LOG_GRADIENT .* eta .* psi)
    return KineticProfileData(; psi, n_e=falling(estimate.n_e, 1.0), n_i=falling(estimate.n_e / 1.2, 1.0),
        T_e=falling(estimate.T_e, NOMINAL_ETA), T_i=falling(estimate.T_e, NOMINAL_ETA), omega_E=flat(NOMINAL_EDGE_OMEGA_E),
        zeff_default=EDGE_ZEFF_SEPARATRIX, chi_e_default=estimate.chi, chi_i_default=estimate.chi, chi_phi_default=estimate.chi,
        provenance="separatrix estimate from the equilibrium")
end

# `data` with every profile held at its last value out to `psi_end`.
function flat_extended(data::KineticProfileData, psi_end::Real)
    data.psi[end] < psi_end || return data
    n = length(data.psi)
    held(v) = v isa Vector{Float64} && length(v) == n ? vcat(v, v[end]) : v
    profiles = (f => held(getfield(data, f)) for f in fieldnames(KineticProfileData) if f ∉ (:psi, :species_densities))
    species = data.species_densities === nothing ? nothing : Dict(k => held(v) for (k, v) in data.species_densities)
    return KineticProfileData(data; profiles..., psi=vcat(data.psi, Float64(psi_end)), species_densities=species)
end

"""
    layer_overlap_scan(equil, model::SLAYERModel, ns) -> Union{Nothing,LayerOverlapScan}

The binding resistive-layer overlap scan over the toroidal mode numbers `ns`: the one with the
innermost overlap point, or the first scan when none overlaps. Uses the equilibrium's kinetic data
and `model`'s layer closures, as the SLAYER tearing solve does, in the flux label Fitzpatrick (2025)
Eq. (100) is anchored to. Caveats are logged as warnings and notes as info. A run without
kinetic profiles is scored on the [`separatrix_plasma_estimate`](@ref) of its equilibrium, profiles that stop short of
the edge are held flat beyond their last point, and a missing ion diffusivity takes the estimated one; each is recorded as a caveat.
"""
function layer_overlap_scan(equil, model::SLAYERModel, ns)
    data = equil.kinetic
    stand_in = String[]
    stand_in_code = 0
    if data === nothing
        estimate = separatrix_plasma_estimate(equil)
        data = nominal_edge_plasma(estimate)
        stand_in_code = 2
        push!(
            stand_in,
            "no kinetic profiles: layer widths use a separatrix estimate from the equilibrium (T = $(@sprintf("%.0f", estimate.T_e)) eV, " *
            "n_e = $(@sprintf("%.1e", estimate.n_e)) m⁻³, " *
            "χ⊥ = $(@sprintf("%.2g", estimate.chi)) m²/s)"
        )
    else
        if data.psi[end] < NOMINAL_PROFILE_END
            push!(stand_in, "kinetic profiles end at ψ = $(data.psi[end]); held flat beyond it for the layer widths")
            data = flat_extended(data, NOMINAL_PROFILE_END)
            stand_in_code = 1
        end
        if data.chi_i === nothing && data.chi_i_default === nothing && model.P_perp_model in (:chi_perp_i, :D_perp)
            chi = separatrix_plasma_estimate(equil).chi
            push!(stand_in, "no ion diffusivity in the kinetic profiles: layer widths use the separatrix estimate χ⊥,i = $(@sprintf("%.2g", chi)) m²/s")
            data = KineticProfileData(data; chi_i_default=chi)
        end
    end
    loaded = _slayer_profiles(data, model)
    chi = _slayer_chi_inputs(loaded, model, data; warn=false)
    zeff = loaded.zeff === nothing ? data.zeff_default : loaded.zeff
    scans = [
        resistive_layer_overlap(equil, loaded.profiles; n_tor=n, rs_method=:flux, chi..., tau_E=data.tau_E,
            P_perp_model=model.P_perp_model, mu_i=_layer_ion_mass(data), mu_rho=_layer_mass_per_electron(data, zeff), zeff=zeff,
            theta=model.theta_sample,
            resistivity_model=_build_resistivity_model(data.resistivity_model), lnLambda_form=data.lnLambda_form)
        for n in ns
    ]
    scans = [LayerOverlapScan((f === :stand_in ? stand_in_code : getfield(scan, f) for f in fieldnames(LayerOverlapScan))...) for scan in scans]
    for (n, scan) in zip(ns, scans)
        append!(scan.caveats, stand_in)
        foreach(msg -> @warn("Layer-overlap scan (n = $n): $msg"), scan.caveats)
        foreach(msg -> @info("Layer-overlap scan (n = $n): $msg"), scan.notes)
    end
    isempty(scans) && return nothing
    overlapping = filter(sc -> sc.psihigh !== nothing, scans)
    isempty(overlapping) && return first(scans)
    return overlapping[argmin([sc.psihigh for sc in overlapping])]
end
