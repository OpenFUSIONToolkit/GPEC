# Bootstrap current on an equilibrium's flux surfaces: the Redl closure of `Utilities.BootstrapCurrent` fed with the surface
# geometry of `flux_surface_samples` and the kinetic profiles attached to the equilibrium, assembled as TokaMaker does.

using ..Utilities.TrappedFraction: TrappedFractionMethod, HirshmanSigmar, trapped_fraction
using ..Utilities.BootstrapCurrent: nu_star_e_floored, nu_star_i_koh, jdotB_bootstrap

"""
    surface_moments(equil, psi_N) -> NamedTuple

Geometry of the flux surface `psi_N` of a `PlasmaEquilibrium`, sampled on its θ grid: `B` (|B| per θ), `weights` (Jacobian), `R`,
and `q`, `F = R B_φ`, `R_max`, `R_min`, `R_geo = (R_max + R_min)/2`, `eps = (R_max − R_min)/(R_max + R_min)`, `avg_B2 = ⟨B²⟩`,
`avg_invR = ⟨1/R⟩`, `avg_invR2 = ⟨1/R²⟩`. Hamada-style metric as in the equilibrium construction; `profiles.F_spline` is 2πF.
"""
function surface_moments(equil::PlasmaEquilibrium, psi_N::Real)
    profiles = equil.profiles
    psi = Float64(psi_N)
    q = profiles.q_spline(psi)
    F = profiles.F_spline(psi) / 2π
    # The distinct θ knots; the sampler's last point repeats the first.
    s = flux_surface_samples(equil, psi)
    B, w, R = sqrt.(s.bsq[1:(end-1)]), s.jac[1:(end-1)], s.R[1:(end-1)]
    wsum = sum(w)
    avg(x) = sum(w .* x) / wsum
    R_max, R_min = maximum(R), minimum(R)
    return (; B, weights=w, R, q, F, R_max, R_min, R_geo=(R_max + R_min) / 2, eps=(R_max - R_min) / (R_max + R_min),
        avg_B2=avg(B .^ 2), avg_invR=avg(1 ./ R), avg_invR2=avg(1 ./ R .^ 2))
end

# Second-order differences on a non-uniform grid, as TokaMaker's gradient_ (numpy.gradient, edge_order=2)
function _gradient(x::AbstractVector, y::AbstractVector)
    n = length(x)
    d = zeros(n)
    for i in 2:(n-1)
        hl, hr = x[i] - x[i-1], x[i+1] - x[i]
        d[i] = (hl^2 * y[i+1] - hr^2 * y[i-1] + (hr^2 - hl^2) * y[i]) / (hl * hr * (hl + hr))
    end
    h1, h2 = x[2] - x[1], x[3] - x[2]
    d[1] = -(2h1 + h2) / (h1 * (h1 + h2)) * y[1] + (h1 + h2) / (h1 * h2) * y[2] - h1 / (h2 * (h1 + h2)) * y[3]
    h1, h2 = x[n-1] - x[n-2], x[n] - x[n-1]
    d[n] = h2 / (h1 * (h1 + h2)) * y[n-2] - (h1 + h2) / (h1 * h2) * y[n-1] + (2h2 + h1) / (h2 * (h1 + h2)) * y[n]
    return d
end

# Z_eff as the inner layers take it: the file's profile, else quasi-neutrality with one impurity and a charge-1 main ion;
# the floor at 1 hides an n_i > n_e inconsistency in the file. An all-zero `zeff` column counts as absent.
function _zeff_closure(kinetic)
    if kinetic.zeff !== nothing && !all(iszero, kinetic.zeff)
        minimum(kinetic.zeff) >= 1 - 1e-8 || throw(ArgumentError("bootstrap_current: zeff = $(minimum(kinetic.zeff)) < 1 is unphysical"))
        itp = cubic_interp(kinetic.psi, kinetic.zeff)
        return (ni, ne, x) -> itp(x)
    end
    zimp = Float64(kinetic.impurity_charge)
    zimp >= 1 || throw(ArgumentError("bootstrap_current: impurity_charge = $zimp < 1 is unphysical"))
    return (ni, ne, x) -> max(zimp - (ni / ne) * (zimp - 1), 1.0)
end

function _check_kinetic(kinetic)
    kinetic === nothing && throw(ArgumentError("bootstrap_current: no kinetic profiles attached"))
    for name in (:n_e, :n_i, :T_e, :T_i)
        getfield(kinetic, name) === nothing && throw(ArgumentError("bootstrap_current: kinetic profile $name is missing"))
    end
end

# The ψ_N span of the equilibrium's profile grid, starting at its first interior knot when the grid starts on the axis.
_surface_range(equil) = (xs = equil.profiles.xs; (xs[1] > 0 ? xs[1] : xs[2], min(xs[end], prevfloat(1.0))))

function _check_surfaces(caller, x, lo, hi)
    (lo <= minimum(x) && maximum(x) <= hi) ||
        throw(ArgumentError("$caller: psi_N ∈ [$(minimum(x)), $(maximum(x))] reaches outside the equilibrium's surfaces [$lo, $hi]"))
    return nothing
end

# Redl ⟨j_bs·B⟩ on one surface from its geometry `g` (surface_moments), local profiles and their d/dψ.
function _bootstrap_point(g, ne, ni, Te, Ti, Zeff, dne, dni, dTe, dTi, method, Z_dom)
    f_t = trapped_fraction(g.B, g.weights, method)
    nue = nu_star_e_floored(ne, Te, g.R_geo, g.eps, g.q, Zeff)
    nui = nu_star_i_koh(ne, ni, Ti, g.R_geo, g.eps, g.q, Zeff; Z_dom)
    r = jdotB_bootstrap(; T_e=Te, T_i=Ti, n_e=ne, n_i=ni, Z_eff=Zeff, f_t, nu_e_star=nue, nu_i_star=nui, I_psi=g.F, dT_e=dTe, dT_i=dTi, dn_e=dne, dn_i=dni)
    return (; r.jdotB, jphi_bs=r.jdotB * g.F * g.avg_invR / g.avg_B2, f_t, nu_e_star=nue, nu_i_star=nui, Z_eff=Zeff, r.L31, r.L32, r.L34, r.alpha)
end

"""
    bootstrap_current(equil, kinetic=equil.kinetic; psi_N=nothing, trapped_fraction_method=HirshmanSigmar(), Z_dom=1) -> NamedTuple

Bootstrap current profiles on `psi_N` for a `PlasmaEquilibrium` and its `KineticProfileData` (needs `n_e`, `n_i`, `T_e`, `T_i`; `Z_eff` is the
`zeff` profile, else quasi-neutrality with one impurity of `impurity_charge` and a charge-1 main ion). The kinetic columns are cubic-spline interpolated onto `psi_N` and differentiated by
second-order finite differences in ψ = psio ψ_N, as TokaMaker does, so a fine `psi_N` grid is needed for smooth gradients.
`psi_N` defaults to 91 evenly spaced surfaces spanning the equilibrium's own grid, [psilow, psihigh] (from its first interior knot
when psilow = 0), so an H-mode pedestal is included; a given `psi_N` must hold at least three strictly increasing points inside
that grid and inside (0, 1). `trapped_fraction_method` is a `TrappedFractionMethod`;
`LinLiuMiller()` reproduces TokaMaker. For one surface with spline derivatives use [`bootstrap_current_surface`](@ref).
The pressure gradient of the L31 term is (n_e T_e + n_i T_i)′ with `n_i` the main-ion density, as in TokaMaker, so it leaves out
the impurity pressure (about 2 % of p for carbon at Z_eff = 2) that Redl's total pressure includes.
Returns `psi_N`, `jdotB` (⟨j_bs·B⟩ [T A/m²]), `jphi_bs = ⟨j_bs·B⟩ F⟨1/R⟩/⟨B²⟩` [A/m²], `f_t`, `nu_e_star`, `nu_i_star`, `eps`, `R_geo`, `q`, `F`,
`avg_B2`, `avg_invR`, `avg_invR2`, `L31`, `L32`, `L34`, `alpha`. `jphi_bs` is the field-aligned part only; TokaMaker's `jphi_bs`
also adds the pressure-driven term P′(⟨R⟩ − F²⟨1/R⟩/⟨B²⟩).
"""
function bootstrap_current(equil::PlasmaEquilibrium, kinetic=equil.kinetic; psi_N=nothing, trapped_fraction_method::TrappedFractionMethod=HirshmanSigmar(),
    Z_dom::Real=1)
    _check_kinetic(kinetic)
    lo, hi = _surface_range(equil)
    x = psi_N === nothing ? collect(range(lo, hi; length=91)) : collect(Float64, psi_N)
    (length(x) >= 3 && all(>(0), diff(x))) || throw(ArgumentError("bootstrap_current: psi_N needs at least three strictly increasing points"))
    _check_surfaces("bootstrap_current", x, lo, hi)
    interp(y) = (itp = cubic_interp(kinetic.psi, y); [itp(xi) for xi in x])
    ne, ni, Te, Ti = interp(kinetic.n_e), interp(kinetic.n_i), interp(kinetic.T_e), interp(kinetic.T_i)
    zeff = _zeff_closure(kinetic)
    psi = equil.psio .* x
    dne, dni, dTe, dTi = _gradient(psi, ne), _gradient(psi, ni), _gradient(psi, Te), _gradient(psi, Ti)
    geo = [surface_moments(equil, xi) for xi in x]
    n = length(x)
    out = (; psi_N=x, jdotB=zeros(n), jphi_bs=zeros(n), f_t=zeros(n), nu_e_star=zeros(n), nu_i_star=zeros(n), eps=[g.eps for g in geo], R_geo=[g.R_geo for g in geo],
        q=[g.q for g in geo], F=[g.F for g in geo], avg_B2=[g.avg_B2 for g in geo], avg_invR=[g.avg_invR for g in geo], avg_invR2=[g.avg_invR2 for g in geo],
        L31=zeros(n), L32=zeros(n), L34=zeros(n), alpha=zeros(n))
    for i in 1:n
        r = _bootstrap_point(geo[i], ne[i], ni[i], Te[i], Ti[i], zeff(ni[i], ne[i], x[i]), dne[i], dni[i], dTe[i], dTi[i], trapped_fraction_method, Z_dom)
        out.jdotB[i], out.jphi_bs[i] = r.jdotB, r.jphi_bs
        out.f_t[i], out.nu_e_star[i], out.nu_i_star[i] = r.f_t, r.nu_e_star, r.nu_i_star
        out.L31[i], out.L32[i], out.L34[i], out.alpha[i] = r.L31, r.L32, r.L34, r.alpha
    end
    return out
end

"""
    bootstrap_current_surface(equil, psi_N, kinetic=equil.kinetic; trapped_fraction_method=HirshmanSigmar(), Z_dom=1) -> NamedTuple

Redl ⟨j_bs·B⟩ on the single surface `psi_N`, inside the equilibrium's grid, as [`bootstrap_current`](@ref) assembles it but with the profile gradients taken
from the cubic splines of the kinetic columns, so no grid of neighbouring surfaces is needed. The spline gradient differs from the
second-order finite difference of `bootstrap_current` by that difference's O(h²) error, largest where the profiles are steep. Returns `jdotB` [T A/m²], `jphi_bs` [A/m²],
`f_t`, `nu_e_star`, `nu_i_star`, `Z_eff`, `L31`, `L32`, `L34`, `alpha` and the surface geometry `geometry` of [`surface_moments`](@ref).
"""
function bootstrap_current_surface(equil::PlasmaEquilibrium, psi_N::Real, kinetic=equil.kinetic; trapped_fraction_method::TrappedFractionMethod=HirshmanSigmar(), Z_dom::Real=1)
    _check_kinetic(kinetic)
    _check_surfaces("bootstrap_current_surface", [psi_N], _surface_range(equil)...)
    x = Float64(psi_N)
    val_deriv(y) = (itp = cubic_interp(kinetic.psi, y); (itp(x), itp(x; deriv=DerivOp(1)) / equil.psio))
    (ne, dne), (ni, dni), (Te, dTe), (Ti, dTi) = val_deriv(kinetic.n_e), val_deriv(kinetic.n_i), val_deriv(kinetic.T_e), val_deriv(kinetic.T_i)
    g = surface_moments(equil, x)
    r = _bootstrap_point(g, ne, ni, Te, Ti, _zeff_closure(kinetic)(ni, ne, x), dne, dni, dTe, dTi, trapped_fraction_method, Z_dom)
    return (; r..., geometry=g)
end
