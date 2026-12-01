# Concise REPL display for the published result types: a one-line `show(io, x)` used inside
# containers (the named tuple `main` returns, nested fields) and a short labelled `text/plain`
# summary. Arrays are summarized by shape or range and never printed. Absent products read
# "not computed" (not requested or not producible) or "none" (computed, but empty). Results with
# registered plots end with how many of them they can draw.
#
# Included directly into the GeneralizedPerturbedEquilibrium module, after every submodule.

using .ForceFreeStates: SolutionProfiles, FreeBoundaryResult, DeltaPrimeData, GalerkinResult, MatchResult, SingType, OdeState
using .PerturbedEquilibrium: PerturbedEquilibriumState, PerturbedField, MagneticField, FieldTargets
using .KineticForces: MethodResult, KineticForcesState
using .ErrorFields: MonteCarloResult, RiskResult, EFCCoupling
using .Tearing: GrowthRateResult
using .ForcingTerms: ForcingFile, ForcingCoils, ForcingSpectrum, ForcingMagneticMaterial, ForcingThinCurr, ForcingLeaf, ForcingFieldSum

_fmt(x::Real) = @sprintf("%.4g", x)
_fmt(::Nothing) = "—"
_fmt(z::Complex) = iszero(imag(z)) ? _fmt(real(z)) : string(_fmt(real(z)), imag(z) < 0 ? " - " : " + ", _fmt(abs(imag(z))), "im")

_span(v) = isempty(v) ? "empty" : string("[", _fmt(minimum(v)), ", ", _fmt(maximum(v)), "]")
# "name ∈ [a, b]", or "name = a" when the values are a single point.
_in(name, v) = !isempty(v) && minimum(v) == maximum(v) ? "$name = $(_fmt(first(v)))" : "$name ∈ $(_span(v))"
_shape(a) = join(size(a), "×")
_plural(k, word) = string(k, " ", word, k == 1 ? "" : "s")
# A percentage, keeping a nonzero probability below display precision visible.
_pct(x) = 0 < x < 0.01 ? "<0.01 %" : "$(_fmt(x)) %"
# "a:b", or "a" when the range is a single value.
_irange(v) = isempty(v) ? "none" : minimum(v) == maximum(v) ? string(first(v)) : "$(minimum(v)):$(maximum(v))"

# Comma-joined items, truncated after `max` with a count of the rest.
function _list(items; max::Int=6)
    s = join(Iterators.take(items, max), ", ")
    extra = length(items) - max
    return extra > 0 ? string(s, ", … ", extra, " more") : s
end

_row(io, label, value) = print(io, "\n  ", rpad(label, 19), value)

# How many registered plots `x` can draw, pointing at the catalog that names them.
function _plots_row(io, x)
    ok, n = Analysis.plot_counts(x)
    n == 0 || _row(io, "Plots", "$ok of $n available (see available_plots)")
    return nothing
end

# Range of `ψ` where `mask` holds, as "k/N points, ψ ∈ [a, b]"; "none" when nowhere.
function _where(psi, mask)
    k = count(mask)
    k == 0 && return "none"
    return string(k, "/", length(mask), " points, ", _in("ψ", psi[mask]))
end

# Equilibrium

function _eq_source(eq::PlasmaEquilibrium)
    c = eq.config
    eq.analytic === nothing || return "analytic $(c.eq_type)"
    return string(c.eq_type, " ", basename(c.eq_filename))
end

const _KINETIC_PROFILES = (:n_i, :n_e, :T_i, :T_e, :omega_E, :omega_tor, :chi_e, :chi_i, :chi_phi, :zeff, :lnLambda, :nu_i, :nu_e)

function _kinetic_names(k::KineticProfileData)
    names = [String(f) for f in _KINETIC_PROFILES if getfield(k, f) !== nothing]
    k.species_densities === nothing || push!(names, "species densities ($(join(sort!(collect(keys(k.species_densities))), ", ")))")
    return names
end

function Base.show(io::IO, eq::PlasmaEquilibrium)
    p = eq.params
    return print(io, "PlasmaEquilibrium(", _eq_source(eq), ", q₉₅ = ", _fmt(p.q95), ", β_N = ", _fmt(p.betan), ")")
end

function Base.show(io::IO, ::MIME"text/plain", eq::PlasmaEquilibrium)
    p = eq.params
    print(io, "PlasmaEquilibrium  ", _eq_source(eq))
    _row(io, "Safety factor", "q₀ = $(_fmt(p.q0)), q_min = $(_fmt(p.qmin)), q₉₅ = $(_fmt(p.q95)), q_edge = $(_fmt(p.qa))")
    betat = p.betat === nothing ? "—" : _fmt(100 * p.betat) * " %"
    _row(io, "Beta", "β_N = $(_fmt(p.betan)), β_t = $betat, β_p(1) = $(_fmt(p.betap1)), l_i(1) = $(_fmt(p.li1))")
    _row(io, "Field/current", "B_T = $(_fmt(p.bt0)) T, I_p = $(_fmt(p.crnt)) MA")
    _row(io, "Shape", "R = $(_fmt(p.rmean)) m, a = $(_fmt(p.amean)) m, κ = $(_fmt(p.kappa)), δ_upper = $(_fmt(p.delta1)), δ_lower = $(_fmt(p.delta2))")
    _row(io, "Grid", "$(length(eq.rzphi_xs)) ψ × $(length(eq.rzphi_ys)) θ, ψ ∈ $(_span(eq.rzphi_xs)), $(eq.config.jac_type) coordinates")
    _row(io, "Kinetic", eq.kinetic === nothing ? "none attached" : _list(_kinetic_names(eq.kinetic); max=14))
    _plots_row(io, eq)
    return nothing
end

function Base.show(io::IO, k::KineticProfileData)
    return print(io, "KineticProfileData(", length(k.psi), " ψ points; ", _list(_kinetic_names(k); max=14), ")")
end

# LocalStability

_ballooning_margin(r::LocalStability.LocalStabilityResult) =
    filter(isfinite, r.alpha_critical ./ r.alpha)

function _ballooning_note(r::LocalStability.LocalStabilityResult)
    isempty(r.ballooning_psi) && return "not computed (α-boundary scan off)"
    window = r.ballooning_psi[isfinite.(r.alpha)]
    isempty(window) && return "none (the α-boundary scan window held no points)"
    margin = _ballooning_margin(r)
    isempty(margin) && return "no α_crit found on $(length(window)) scan points ($(_in("ψ", window)))"
    return "min α_crit/α = $(_fmt(minimum(margin))) over $(length(window)) scan points ($(_in("ψ", window)))"
end

function Base.show(io::IO, r::LocalStability.LocalStabilityResult)
    bal = isempty(r.ballooning_psi) ? "no α scan" : isempty(_ballooning_margin(r)) ? "α scan (no boundary)" : "α scan"
    return print(io, "LocalStabilityResult(", length(r.psi), " ψ, D_I>0 at ", count(>(0), r.D_I), "/", length(r.D_I), " ψ, ", bal, ")")
end

function Base.show(io::IO, ::MIME"text/plain", r::LocalStability.LocalStabilityResult)
    print(io, "LocalStabilityResult  ", length(r.psi), " ψ points ∈ ", _span(r.psi))
    _row(io, "Mercier", "D_I > 0 (unstable): " * _where(r.psi, r.D_I .> 0))
    _row(io, "Resistive", "D_R > 0 (unstable): " * _where(r.psi, r.D_R .> 0))
    _row(io, "Ballooning", _ballooning_note(r))
    _plots_row(io, r)
    return nothing
end

# ForceFreeStates

_surface_label(s::SingType) = isempty(s.m) || isempty(s.n) ? "?/?" : string(s.m[1], "/", s.n[1])

function Base.show(io::IO, s::SingType)
    return print(io, "SingType(m/n = ", _surface_label(s), ", ψ = ", _fmt(s.psifac), ", q = ", _fmt(s.q), ")")
end

function Base.show(io::IO, s::SolutionProfiles)
    return print(io, "SolutionProfiles(", s.basis, ", ", s.step, " ψ nodes ∈ ", _span(s.psi_store), ", ξ ", _shape(s.u_store), ")")
end

function Base.show(io::IO, fb::FreeBoundaryResult)
    return print(io, "FreeBoundaryResult(Re(et₁) = ", _fmt(real(first(fb.et))), ", ", _plural(length(fb.et), "eigenmode"), ")")
end

function Base.show(io::IO, d::DeltaPrimeData)
    boundaries = join([b for (b, blocks) in (("free", d.freeboundary), ("fixed", d.fixedboundary)) if blocks !== nothing], " + ")
    msing = size(something(d.freeboundary, d.fixedboundary).Delta, 1)
    return print(io, "DeltaPrimeData(", boundaries, " boundary, ", _plural(msing, "surface"), isempty(d.ef) ? "" : ", Δ_EF", ")")
end

function Base.show(io::IO, g::GalerkinResult)
    return print(io, "GalerkinResult(", _plural(g.msing, "surface"), ", solver = ", g.solver, ")")
end

function Base.show(io::IO, o::OdeState)
    return print(io, "OdeState(", o.step, " stored steps, ", _plural(o.nzero, "crit sign change"), ")")
end

_integrator_name(r::ForceFreeStates.ForceFreeStatesResult) = nameof(typeof(r.algorithm))

_wall_label(::Nothing) = "none"
_wall_label(w::Vacuum.ConformalWall) = "ConformalWall, standoff = $(_fmt(w.standoff_fraction)) a"
_wall_label(w::Vacuum.WallSettings) = "custom wall ($(nameof(typeof(w))))"

# How the singularities at the rationals were closed, naming the inner-layer model of a matched closure.
function _closure_label(r::ForceFreeStates.ForceFreeStatesResult)
    r.closure === :matched && r.match !== nothing && return "matched closure ($(InnerLayer.model_name(r.match.model)))"
    return "$(r.closure) closure"
end

function _physics_label(r::ForceFreeStates.ForceFreeStatesResult)
    k = r.control.kinetic
    k === nothing && return "ideal MHD"
    factor = r.control.kinetic_factor == 1 ? "" : ", factor $(_fmt(r.control.kinetic_factor))"
    return "kinetic ($(nameof(typeof(k)))$factor)"
end
_nrange(r) = r.nlow == r.nhigh ? "n = $(r.nlow)" : "n = $(r.nlow):$(r.nhigh)"

# Kinetic and matched energies are complex; an ideal result's imaginary parts are round-off.
_complex_energies(r::ForceFreeStates.ForceFreeStatesResult) = r.control.kinetic !== nothing || r.closure === :matched
_energy(r::ForceFreeStates.ForceFreeStatesResult, z) = _complex_energies(r) ? _fmt(z) : _fmt(real(z))

function Base.show(io::IO, r::ForceFreeStates.ForceFreeStatesResult)
    print(io, "ForceFreeStatesResult(", _integrator_name(r), ", ", _nrange(r), ", ", _plural(length(r.surfaces), "surface"))
    r.control.kinetic === nothing || print(io, ", kinetic")
    r.closure === :matched && r.match !== nothing && print(io, ", matched ", InnerLayer.model_name(r.match.model))
    r.free_boundary === nothing || print(io, ", et₁ = ", _energy(r, first(r.free_boundary.et)))
    return print(io, ")")
end

function _solution_note(r::ForceFreeStates.ForceFreeStatesResult)
    r.solution === nothing || return "ξ profiles stored ($(r.solution.step) ψ nodes, $(r.solution.basis) basis)"
    return "not computed ($(r.integrator) without a match)"
end

# The crit sign-change count is not yet a validated stability verdict, so it is reported raw.
function _fixed_boundary_note(r::ForceFreeStates.ForceFreeStatesResult)
    r.diagnostics === nothing && return "not computed by the $(r.integrator) integrator"
    r.control.kinetic === nothing || return "not reported (crit assumes a Hermitian W)"
    return "$(_plural(r.diagnostics.nzero, "crit sign change")) (unvalidated, not a stability verdict)"
end

function _free_boundary_note(r::ForceFreeStates.ForceFreeStatesResult)
    fb = r.free_boundary
    if fb === nothing
        return r.control.vac_flag ? "not computed by the $(r.integrator) integrator" : "not computed (vac_flag = false)"
    end
    e(z) = _energy(r, first(z))
    energies = "et₁ = $(e(fb.et)), ep₁ = $(e(fb.ep)), ev₁ = $(e(fb.ev)), vacuum λ = $(_fmt(fb.vacuum_eigenvalue))"
    # A matched closure's non-Hermitian W carries no stability verdict.
    r.closure === :matched && return energies
    return (real(first(fb.et)) < 0 ? "unstable" : "stable") * ": " * energies
end

# m/n of each row of the Δ′ matrix: Galerkin solves across its in-band subset of the surfaces.
function _delta_prime_labels(r::ForceFreeStates.ForceFreeStatesResult)
    k = size(something(r.delta_prime.freeboundary, r.delta_prime.fixedboundary).Delta, 1)
    g = r.galerkin
    g !== nothing && length(g.sing_m) == k && return ["$(m)/$(n)" for (m, n) in zip(g.sing_m, g.sing_n)]
    length(r.surfaces) == k && return _surface_label.(r.surfaces)
    return ["#$i" for i in 1:k]
end

function Base.show(io::IO, ::MIME"text/plain", r::ForceFreeStates.ForceFreeStatesResult)
    print(io, "ForceFreeStatesResult  ", _integrator_name(r), ", ", _closure_label(r))
    _row(io, "Physics", _physics_label(r))
    _row(io, "Modes", "$(_nrange(r)), m = $(r.mlow):$(r.mhigh) ($(r.numpert_total) total)")
    _row(io, "Domain", "ψ ∈ [$(_fmt(r.psilow)), $(_fmt(r.psilim))], q_lim = $(_fmt(r.qlim))" * (r.layer_overlap === nothing ? "" : " (capped by layer overlap)"))
    surf = isempty(r.surfaces) ? "none" : _list(["$(_surface_label(s)) @ ψ = $(_fmt(s.psifac))" for s in r.surfaces]; max=4)
    _row(io, "Surfaces", "$(length(r.surfaces)): " * surf)
    isempty(r.surfaces) || any(s -> isempty(s.alpha), r.surfaces) ||
        _row(io, "Mercier α − ½", _list(["$(_surface_label(s)): $(_fmt(real(s.alpha[1]) - 0.5))" for s in r.surfaces]; max=4))
    _row(io, "Fixed boundary", _fixed_boundary_note(r))
    _row(io, "Free boundary", _free_boundary_note(r))
    if r.delta_prime !== nothing
        free = r.delta_prime.freeboundary !== nothing
        dp = something(r.delta_prime.freeboundary, r.delta_prime.fixedboundary).Delta
        _row(io, free ? "Δ′_ii (ψ_N)" : "Δ′_ii fixed boundary (ψ_N)", _list(["$l: $(_fmt(real(dp[i, i])))" for (i, l) in enumerate(_delta_prime_labels(r))]; max=4))
    end
    _row(io, "Solution", _solution_note(r))
    r.galerkin === nothing || _row(io, "Galerkin", "$(_plural(r.galerkin.msing, "surface")), $(r.galerkin.solver) factorization")
    r.match === nothing || _row(io, "Match", sprint(show, r.match))
    r.kinetic.kmsing > 0 && _row(io, "Kinetic", "$(_plural(r.kinetic.kmsing, "kinetic singular surface"))")
    _row(io, "Wall", _wall_label(r.wall_settings))
    _plots_row(io, r)
    return nothing
end

function Base.show(io::IO, m::MatchResult)
    return print(io, "MatchResult(", InnerLayer.model_name(m.model), ", ", _plural(size(m.deltar, 1), "surface"), ", residual = ", _fmt(m.residual), ")")
end

function Base.show(io::IO, ::MIME"text/plain", m::MatchResult)
    print(io, "MatchResult  ", InnerLayer.model_name(m.model))
    _row(io, "Surfaces", "$(size(m.deltar, 1)) matched, $(size(m.cout, 2)) edge drives")
    _row(io, "Residual", _fmt(m.residual))
    _row(io, "Forced γ [rad/s]", isempty(m.forced_eigenvalue) ? "none" : _list(_fmt.(m.forced_eigenvalue); max=3))
    outer = isempty(m.xi) ? "not computed" : "$(_shape(m.xi)) (one column per edge drive)"
    _row(io, "Stored", "matched outer ξ $outer, inner profiles $(isempty(m.inner_psi) ? "not computed" : "on $(length(m.inner_psi)) surfaces")")
    return nothing
end

# PerturbedEquilibrium

_resonances(r::PlasmaResponse) = ["$(m)/$(n)" for (m, n) in zip(r.rational_m_res, r.rational_n)]

function _missing_operators_note(r::PlasmaResponse)
    r.ffs.free_boundary === nothing && return "not computed (needs a free-boundary result)"
    r.ffs.solution === nothing && return "not computed (needs stored ξ profiles)"
    return "not computed"
end

function _missing_coupling_note(r::PlasmaResponse)
    r.compute_singular_coupling || return "not computed (singular coupling off)"
    isempty(r.permeability_flux) && return _missing_operators_note(r)
    isempty(r.rational_psi) && return "none (no resonant surfaces)"
    return "not computed"
end

function Base.show(io::IO, r::PlasmaResponse)
    return print(io, "PlasmaResponse(", length(r.m_modes), " modes, ", _plural(length(r.rational_psi), "resonant surface"), ")")
end

function Base.show(io::IO, ::MIME"text/plain", r::PlasmaResponse)
    print(io, "PlasmaResponse  on ", r.ffs)
    _row(io, "Modes", "n = $(_irange(r.n_modes)), m = $(_irange(r.m_modes)) ($(length(r.m_modes)) total)")
    _row(io, "Operators", isempty(r.permeability_flux) ? _missing_operators_note(r) : "permeability, inductances $(_shape(r.permeability_flux))")
    _row(io, "Resonances", isempty(r.rational_psi) ? "none" : _list(_resonances(r)))
    coupling =
        !isempty(r.C_resonant_area_weighted_field) ? "C $(_shape(r.C_resonant_area_weighted_field))" :
        !isempty(r.C_delta_mn_asymptotic) ? "asymptotic only, C $(_shape(r.C_delta_mn_asymptotic))" : _missing_coupling_note(r)
    _row(io, "Coupling", coupling)
    isempty(r.dominant_singular_values) || _row(io, "Dominant σ", _list(_fmt.(r.dominant_singular_values); max=3))
    _row(io, "Torque resp.", isempty(r.T_xe) ? "not computed" : "T_xe $(_shape(r.T_xe))")
    r.unit_edge_basis && _row(io, "Basis", "unit edge displacement")
    _plots_row(io, r)
    return nothing
end

# Forcing sources: the source, and its weight when it is not 1 (always in a sum, where the weights are the point).

_weight(w) = string(iszero(real(w)) && !iszero(imag(w)) ? _fmt(imag(w)) * "im" : _fmt(w), " × ")

_field_label(f::ForcingFile) = string(basename(f.path), " (", f.format, ")")
function _field_label(f::ForcingCoils)
    c = f.config
    sets = [!isempty(sc.name) ? sc.name : !isempty(sc.source) ? sc.source : "coil set" for sc in c.coil_sets]
    return string(isempty(c.machine) ? "" : c.machine * " ", "coils ", _list(sets))
end
_field_label(f::ForcingMagneticMaterial) = string("magnetic material ", _list([m.name for m in f.materials]))
_field_label(f::ForcingThinCurr) = string("ThinCurr currents ", _list([c.name for c in f.sources]))
_field_label(f::ForcingSpectrum) =
    string(f.name == "spectrum" ? "spectrum" : "spectrum \"$(f.name)\"", " of ", _plural(length(f.modes), "mode"), ", n = ", _irange([m.n for m in f.modes]))

Base.show(io::IO, f::ForcingLeaf) = print(io, "ForcingField(", f.scale == 1 ? "" : _weight(f.scale), _field_label(f), ")")
Base.show(io::IO, f::ForcingFieldSum) = print(io, "ForcingField(sum of ", _plural(length(f.terms), "term"), ")")

function Base.show(io::IO, ::MIME"text/plain", f::ForcingFieldSum)
    print(io, "ForcingField  sum of ", _plural(length(f.terms), "term"))
    for t in f.terms
        print(io, "\n  ", _weight(t.scale), _field_label(t))
    end
    return nothing
end

function _forcing_label(s::PerturbedEquilibriumState)
    isempty(s.coil_sets) || return "coils: " * _list([c.name for c in s.coil_sets])
    s.forcing === nothing && return "none"
    return sprint(show, s.forcing)
end

# The finite-width resonant metrics, or the asymptotic ones when only those exist (a matched result), with a label suffix.
function _shown_resonances(s::PerturbedEquilibriumState)
    isempty(s.island_half_width) || return (; field=s.resonant_area_weighted_field, hw=s.island_half_width, chirikov=s.chirikov_parameter, tag="")
    return (; field=s.resonant_area_weighted_field_asymptotic, hw=s.island_half_width_asymptotic, chirikov=s.chirikov_parameter_asymptotic,
        tag=" (asymptotic)")
end

function Base.show(io::IO, s::PerturbedEquilibriumState)
    print(io, "PerturbedEquilibriumState(", _forcing_label(s), ", ", _plural(length(s.response.rational_psi), "resonant surface"))
    chirikov = _shown_resonances(s).chirikov
    isempty(chirikov) || print(io, ", max Chirikov = ", _fmt(maximum(chirikov)))
    return print(io, ")")
end

function Base.show(io::IO, ::MIME"text/plain", s::PerturbedEquilibriumState)
    r = s.response
    print(io, "PerturbedEquilibriumState  forcing from ", _forcing_label(s))
    if isempty(r.permeability_flux)
        _row(io, "Energy", _missing_operators_note(r))
    else
        _row(io, "Energy", "vacuum $(_fmt(s.vacuum_energy)) J, surface $(_fmt(s.surface_energy)) J, plasma $(_fmt(s.plasma_energy)) J")
        _row(io, "Torque", "$(_fmt(s.toroidal_torque)) N·m (boundary response; not the KineticForces NTV torque)")
    end
    res = _shown_resonances(s)
    if isempty(res.hw)
        _row(io, "Resonances", _missing_coupling_note(r))
    else
        _row(io, "Resonances", _list(_resonances(r)) * res.tag)
        _row(io, "|b̄_res| [T]", _list(_fmt.(abs.(res.field))))
        isempty(s.penetrated_area_weighted_field) || _row(io, "|b̄_pen| [T]", _list(_fmt.(abs.(s.penetrated_area_weighted_field))))
        _row(io, "Island w/2 [ψ_N]", _list(_fmt.(res.hw)))
        _row(io, "Chirikov", "max $(_fmt(maximum(res.chirikov)))")
    end
    isempty(s.dominant_forcing_overlap) || _row(io, "Dominant", "overlap with mode 1 = $(_fmt(abs(first(s.dominant_forcing_overlap)))) T")
    length(s.source_names) > 1 && _row(io, "Sources",
        isempty(s.dominant_source_overlap) ? _list(s.source_names) :
        _list(["$(n) $(_fmt(abs(s.dominant_source_overlap[1, k]))) T" for (k, n) in enumerate(s.source_names)]))
    _row(io, "Profiles", s.xi_modes === nothing ? "not computed" : "ξ, b on $(length(s.psi_grid)) ψ nodes")
    s.torque_response === nothing || _row(io, "Torque resp.", "computed")
    iszero(s.regularization_width) || _row(io, "Regularized", "width $(_fmt(s.regularization_width))")
    _plots_row(io, s)
    return nothing
end

# PerturbedFields
Base.show(io::IO, t::FieldTargets) = print(io, "FieldTargets(",
    t.axes === nothing ? _plural(length(t.R), "point") : "$(length(t.axes[1]))×$(length(t.φ))×$(length(t.axes[2])) grid",
    ", R ∈ ", _span(t.R), " m, Z ∈ ", _span(t.Z), " m)")
function Base.show(io::IO, ::MIME"text/plain", t::FieldTargets)
    print(io, "FieldTargets  ", t.axes === nothing ? _plural(length(t.R), "point") : "$(length(t.axes[1]))×$(length(t.φ))×$(length(t.axes[2])) grid")
    foreach(((k, v),) -> _row(io, k, _span(v)), (("R [m]", t.R), ("Z [m]", t.Z), ("φ [rad]", t.φ)))
end

_field_tag(f::MagneticField) =
    haskey(f.label, :row) ? "resonant m/n = $(f.label.m)/$(f.label.n) @ ψ = $(_fmt(f.label.psi))" : String(get(f.label, :part, _plural(length(f.sources), "term")))
Base.show(io::IO, f::MagneticField) = print(io, "MagneticField(", _field_tag(f), ", n = ", _irange(f.n_modes), ", mtheta = ", f.mtheta, ")")
function Base.show(io::IO, ::MIME"text/plain", f::MagneticField)
    print(io, "MagneticField  ", _field_tag(f))
    _row(io, "Modes", "n = $(_irange(f.n_modes)), helicity = $(f.helicity > 0 ? "+1" : "-1")")
    _row(io, "Surface", "$(f.mtheta) θ nodes, R ∈ $(_span(f.surface.x)) m, Z ∈ $(_span(f.surface.z)) m")
    haskey(f.label, :current) && _row(io, "Sheet current", "$(_fmt(abs(f.label.current))) A")
    _plots_row(io, f)
end

Base.show(io::IO, f::PerturbedField) = print(io, "PerturbedField([",
    f.coil === nothing ? "plasma, total, equilibrium" : "plasma, coil, total, equilibrium",
    "], n = ", _irange(f.plasma.n_modes), ", ", _plural(length(f.resonant), "resonant sheet"), ")")
function Base.show(io::IO, ::MIME"text/plain", f::PerturbedField)
    print(io, "PerturbedField  n = ", _irange(f.plasma.n_modes), ", mtheta = ", f.plasma.mtheta)
    _row(io, "Parts", f.coil === nothing ? "plasma, total, equilibrium (no coil geometry)" : "plasma, coil, total, equilibrium")
    _row(io, "Control surface", "R ∈ $(_span(f.plasma.surface.x)) m, Z ∈ $(_span(f.plasma.surface.z)) m, helicity = $(f.plasma.helicity > 0 ? "+1" : "-1")")
    _row(io, "Resonant sheets", isempty(f.resonant) ? "none" : _list(["$(r.label.m)/$(r.label.n) @ ψ = $(_fmt(r.label.psi))" for r in f.resonant]))
    _plots_row(io, f)
end

# KineticForces

function Base.show(io::IO, m::MethodResult)
    return print(io, "MethodResult(", m.method, ", n = ", m.nn, ", T_φ = ", _fmt(real(m.total_torque)), " N·m, δW_k = ", _fmt(m.total_energy), " J)")
end

Base.show(io::IO, s::KineticForcesState) = print(io, "KineticForcesState(", _list(sort!(collect(keys(s.method_results)))), ")")

function _method_lines(io, s::KineticForcesState; indent="")
    for k in sort!(collect(keys(s.method_results)))
        m = s.method_results[k]
        _row(io, indent * k, "T_φ = $(_fmt(real(m.total_torque))) N·m, δW_k = $(_fmt(m.total_energy)) J")
    end
end

function Base.show(io::IO, r::KineticForcesResult)
    torques = ["$k: T_φ = $(_fmt(real(r.total.method_results[k].total_torque))) N·m" for k in sort!(collect(keys(r.total.method_results)))]
    return print(io, "KineticForcesResult(", _list(torques; max=3), isempty(r.species) ? "" : ", $(length(r.species)) species", ")")
end

function Base.show(io::IO, ::MIME"text/plain", r::KineticForcesResult)
    print(io, "KineticForcesResult  ", _plural(length(r.total.method_results), "method"), isempty(r.species) ? "" : ", summed over $(length(r.species)) species")
    _method_lines(io, r.total)
    for (label, st) in r.species
        _row(io, "  " * label, sprint(show, st))
    end
    _row(io, "Axis cutoff", "ψ_c = $(_fmt(r.axis_psi_c))")
    return nothing
end

# ErrorFields

function Base.show(io::IO, mc::MonteCarloResult)
    return print(io, "MonteCarloResult(", mc.nsample, " samples, mean |δ| = ", _fmt(mc.abs_delta_sampled_mean), ", with EFC ", _fmt(mc.abs_delta_efc_sampled_mean), ")")
end

function Base.show(io::IO, r::RiskResult)
    return print(io, "RiskResult(P_lock = ", _pct(r.locking_probability_percent), " intrinsic, ", _pct(r.locking_probability_efc_percent), " with EFC)")
end

function Base.show(io::IO, c::EFCCoupling)
    return print(io, "EFCCoupling(", c.coil_name, ", |δ| = ", _fmt(c.delta_per_kat), "/kAt, T = ", _fmt(c.torque_full_per_kat2), " N·m/kAt²)")
end

function Base.show(io::IO, r::ErrorFieldsResult)
    print(io, "ErrorFieldsResult(", _plural(length(r.sensitivities.coil_names), "coil"))
    r.risk === nothing || print(io, ", P_lock = ", _pct(r.risk.locking_probability_percent))
    return print(io, ")")
end

function Base.show(io::IO, ::MIME"text/plain", r::ErrorFieldsResult)
    print(io, "ErrorFieldsResult  ", _plural(length(r.sensitivities.coil_names), "coil"))
    _row(io, "Dominant σ", isempty(r.dominant.singular_values) ? "none" : _list(_fmt.(r.dominant.singular_values); max=3))
    if r.monte_carlo === nothing
        _row(io, "Monte Carlo", "not computed")
    else
        mc = r.monte_carlo
        _row(
            io,
            "Monte Carlo",
            "$(mc.nsample) samples; |δ| as designed $(_fmt(mc.abs_delta_total_as_designed)), mean $(_fmt(mc.abs_delta_sampled_mean)), with EFC $(_fmt(mc.abs_delta_efc_sampled_mean))"
        )
    end
    if r.risk === nothing
        _row(io, "Locking risk", "not computed")
    else
        rk = r.risk
        _row(
            io,
            "Locking risk",
            "intrinsic $(_pct(rk.locking_probability_percent)), with EFC $(_pct(rk.locking_probability_efc_percent)), as designed $(_pct(rk.locking_probability_as_designed_percent))"
        )
        _row(io, "Threshold", "fit |δ| = $(_fmt(rk.threshold_fit)) ($(ErrorFields.scaling_label(rk.scaling)))")
    end
    r.scan === nothing || _row(io, "Tolerance scan", "$(length(r.scan.tolerance_scale)) points, $(_in("scale", r.scan.tolerance_scale))")
    r.couplings === nothing || _row(io, "EFC coils", _list([c.coil_name for c in r.couplings]))
    _plots_row(io, r)
    return nothing
end

# Tearing

function Base.show(io::IO, g::GrowthRateResult)
    :no_root in g.warning_flags && return print(io, "GrowthRateResult(no root, ", g.classification, ")")
    return print(io, "GrowthRateResult(γ = ", _fmt(g.gamma), " 1/s, ω = ", _fmt(g.omega), " rad/s, ", g.classification, ")")
end

_tearing_mode(r::TearingResult) = r.coupled_extraction === nothing ? "uncoupled" : "coupled"

# The root extraction behind each entry of `gamma`: one per surface uncoupled, the single global root coupled.
_extractions(r::TearingResult) = r.coupled_extraction === nothing ? r.per_surface_extraction : [r.coupled_extraction]

# Whether each entry of `gamma` found no root; its γ and ω are then 0 placeholders.
function _no_root(r::TearingResult)
    ex = _extractions(r)
    length(ex) == length(r.gamma) || return falses(length(r.gamma))
    return [:no_root in g.warning_flags for g in ex]
end

# A label per surface, `k` of them: q when it is known, else the index.
_tearing_surface_names(r::TearingResult, k) = length(r.rational_q) == k ? ["q = $(_fmt(q))" for q in r.rational_q] : ["#$i" for i in 1:k]

_root_names(r::TearingResult) = r.coupled_extraction === nothing ? _tearing_surface_names(r, length(r.gamma)) : ["coupled"]

_rooted(v, none) = [n ? "—" : _fmt(x) for (x, n) in zip(v, none)]

function Base.show(io::IO, r::TearingResult)
    r.enabled || return print(io, "TearingResult(disabled)")
    print(io, "TearingResult(", InnerLayer.model_name(r.model), ", ", _tearing_mode(r), ", ", _plural(length(r.params), "surface"))
    found = r.gamma[.!_no_root(r)]
    isempty(found) || print(io, ", max γ = ", _fmt(maximum(found)), " 1/s")
    return print(io, ")")
end

function Base.show(io::IO, ::MIME"text/plain", r::TearingResult)
    r.enabled || return print(io, "TearingResult  disabled (the analysis did not run)")
    print(io, "TearingResult  ", InnerLayer.model_name(r.model), ", ", _tearing_mode(r))
    isempty(r.rational_q) || _row(io, "Surfaces", "q = " * _list(_fmt.(r.rational_q)))
    none = _no_root(r)
    found = r.gamma[.!none]
    verdict = isempty(found) ? "  (no roots found)" : any(>(0), found) ? "  (unstable)" : "  (stable)"
    _row(io, "γ [1/s]", _list(_rooted(r.gamma, none)) * verdict)
    _row(io, "ω_labframe [rad/s]", _list(_rooted(r.omega, none)))
    # Uncoupled roots are solved in each layer's E×B frame; show that frame when rotation moved them.
    ex = r.per_surface_extraction
    if r.coupled_extraction === nothing && length(ex) == length(r.omega) && any(g.omega != w for (g, w) in zip(ex, r.omega))
        _row(io, "ω_ExBframe [rad/s]", _list(_rooted([g.omega for g in ex], none)))
    end
    if !isempty(r.dp_matrix)
        k = minimum(size(r.dp_matrix))
        reference = r.model isa InnerLayer.SLAYERModel ? "r_s" : "ψ_N"
        _row(io, "Δ′_ii ($reference)", _list(["$l: $(_fmt(real(r.dp_matrix[i, i])))" for (i, l) in enumerate(_tearing_surface_names(r, k))]; max=4))
    end
    isempty(r.layer_widths) || _row(io, "Layer δ [m]", _list([_fmt(w.delta_s_m) for w in r.layer_widths]))
    roots = _extractions(r)
    if length(roots) == length(r.gamma)
        flagged = ["$name: $(join(g.warning_flags, ", "))" for (name, g) in zip(_root_names(r), roots) if !isempty(g.warning_flags)]
        isempty(flagged) || _row(io, "Warnings", _list(flagged; max=4))
    end
    crf = r.critical_resonant_field
    crf.enabled && _row(io, "B_r,crit [T]", _list(_fmt.(crf.br_crit_tesla)))
    isempty(r.scan_data) || _row(io, "Scan data", "$(length(r.scan_data)) stored")
    return nothing
end
