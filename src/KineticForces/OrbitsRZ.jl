"""
OrbitsRZ.jl - guiding-center orbits in cylindrical (R, Z, φ), for orbits that leave the control surface.

The same Littlejohn equations and constants of motion as `Orbits.jl`, with the field from ψ(R, Z) of a direct
equilibrium instead of the flux-coordinate tables, which are singular on the separatrix. With (R, φ, Z) right-handed
and φ the geometric toroidal angle of `Orbits.jl`, B = s psio ∇φ×∇ψ_N + F∇φ, so P_φ = m v∥ F/B − Z e s psio ψ_N is
the same constant. F is the vacuum F(1) outside the last closed flux surface.

This field has F > 0 and the poloidal sign s of the internal coordinates, so it is the machine field with B_φ multiplied
by bt_sign and the poloidal field by ip_sign·s (the machine's I_p is along +φ when ip_sign > 0, this field's along s).
Flipping the poloidal field alone is a mirror image of the machine (φ → −φ), whose orbits trace the same (R, Z) paths in
the same direction. Flipping B_φ alone is that mirror image with time reversed (B → −B), whose orbits trace the same
paths backwards. So when bt_sign < 0 the machine's particle runs each orbit in the opposite direction: closed orbits,
and so the torque, are unchanged, but a lost orbit leaves through its other end, which [`machine_orbit_end`](@ref)
follows. The pitch sign σ is v∥ along this field's B, which is the machine's σ times bt_sign·ip_sign·s, so totals over
both signs of σ are the machine's for any f₀ even in σ (Maxwellian, isotropic slowing-down). The potential Φ(ψ_N) comes
from ω_E as given, in the same frame as the ω_E of the surface-local resonance.
"""

# Points per integration step at which the wall, box and section events are checked.
const ORBIT_RZ_EVENT_POINTS = 8

"""
    CylindricalOrbitField

Equilibrium field for guiding-center orbits in (R, Z), from ψ(R, Z) of a direct equilibrium.

## Fields

  - `psi`: ψ(R, Z) in Wb/rad, `psio` at the axis and zero on the boundary, so ψ_N = 1 − ψ/psio (the interpolant of
    the equilibrium's `flux_map`)
  - `F`, `dFdpsi`: R B_φ in T·m and its ψ_N derivative, used inside the last closed flux surface
  - `F_edge`: F on the last closed flux surface, the vacuum value outside it
  - `zlcfs`: Z extent of the last closed flux surface; a point is inside it when ψ_N ≤ 1 within this extent, which
    excludes the private-flux region beyond an X-point
  - `phi`: electrostatic potential Φ(ψ_N) in V, continued linearly past its last knot `psi_phi`, or `nothing`
  - `wall`: the wall as a [`WallPolygon`](@ref), or `nothing` for no wall
  - `box`: (R_min, R_max, Z_min, Z_max) of the ψ grid, outside which ψ is extrapolated
  - `s`, `psio`, `bo`, `ro`, `zo`: sign in B^θ = s psio/𝒥, flux per radian, axis field, magnetic axis
  - `q`: safety factor q(ψ_N), for the field-line advance of a passing orbit
  - `time_reversed`: whether the machine's particles run the orbits of this field backwards (bt_sign < 0)
  - `ip_sign`: sign of the machine's plasma current (along +φ when positive); this field's poloidal field is the
    machine's times `ip_sign·s`
"""
struct CylindricalOrbitField{P,S,D,Q,W,QS}
    psi::P
    F::S
    dFdpsi::D
    F_edge::Float64
    zlcfs::Tuple{Float64,Float64}
    phi::Q
    psi_phi::Float64
    wall::W
    box::NTuple{4,Float64}
    s::Float64
    psio::Float64
    bo::Float64
    ro::Float64
    zo::Float64
    q::QS
    time_reversed::Bool
    ip_sign::Int
end

"""
    cylindrical_orbit_field(equil, g::GuidingCenterField; wall=nothing) → CylindricalOrbitField

The (R, Z) field of `equil` with the sign, axis field and potential of the flux-coordinate field `g`, so the two
pushers integrate the same orbit. `wall` is an (R, Z) contour, one point per row, or `nothing`.
"""
function cylindrical_orbit_field(equil, g::GuidingCenterField; wall=nothing)
    fmap = equil.flux_map
    fmap === nothing && throw(ArgumentError("orbits in (R, Z) need the equilibrium's flux map, which an inverse source alone lacks"))
    psi, xs, ys = fmap.interp, fmap.R, fmap.Z
    ing = equil.ingest
    zlcfs = ing isa Equilibrium.DirectIngest && size(ing.boundary_rz, 1) > 2 ? extrema(ing.boundary_rz[:, 2]) : (-Inf, Inf)
    psi_phi = Float64(last(equil.rzphi_xs))
    q = equil.profiles.q_spline
    return CylindricalOrbitField(psi, g.F, g.dFdpsi, g.F(1.0), zlcfs, g.phi, psi_phi, wall === nothing ? nothing : WallPolygon(wall),
        (first(xs), last(xs), first(ys), last(ys)), g.s, g.psio, g.bo, g.ro, equil.zo, q, equil.params.bt_sign < 0,
        equil.params.ip_sign)
end

"""
    WallPolygon(rz)

A closed wall contour, one (R, Z) point per row in m. Called at a point `(R, Z)`, it returns the exact signed distance
to the polygon in m, positive inside, so a wall strike is the zero of a continuous function on the polygon itself.
"""
struct WallPolygon
    r::Vector{Float64}
    z::Vector{Float64}
end
function WallPolygon(rz::AbstractMatrix)
    closed = size(rz, 1) > 1 && rz[1, :] == rz[end, :]
    n = size(rz, 1) - closed
    return WallPolygon(Float64.(rz[1:n, 1]), Float64.(rz[1:n, 2]))
end
function (w::WallPolygon)(pt)
    r, z = pt
    n, d2, inside = length(w.r), Inf, false
    for i in 1:n
        k = i == n ? 1 : i + 1
        r1, z1, r2, z2 = w.r[i], w.z[i], w.r[k], w.z[k]
        dr, dz = r2 - r1, z2 - z1
        t = clamp(((r - r1) * dr + (z - z1) * dz) / (dr^2 + dz^2), 0.0, 1.0)
        d2 = min(d2, (r - r1 - t * dr)^2 + (z - z1 - t * dz)^2)
        ((z1 > z) != (z2 > z)) && r < r1 + (z - z1) * dr / dz && (inside = !inside)
    end
    return inside ? sqrt(d2) : -sqrt(d2)
end

"""
    orbit_wall(equil; fallback=nothing) → Matrix or nothing

The wall for orbits past the control surface, as an (R, Z) contour: the limiter of a direct (g-file) equilibrium if it
encloses the magnetic axis and the whole boundary contour (a fixed-boundary g-file, whose limiter is its boundary, has
none); otherwise `fallback`, the vacuum calculation's [Wall] contour around the control surface, if it encloses the axis;
otherwise `nothing`, and orbits reaching ψ_lim stay lost.
"""
function orbit_wall(equil; fallback=nothing)
    ing = equil.ingest
    if ing isa Equilibrium.DirectIngest && size(ing.limiter_rz, 1) >= 3 && size(ing.boundary_rz, 1) >= 3
        w = WallPolygon(ing.limiter_rz)
        w((equil.ro, equil.zo)) > 0 && all(w((r, z)) > 0 for (r, z) in eachrow(ing.boundary_rz)) && return ing.limiter_rz
    end
    (fallback === nothing || size(fallback, 1) < 3) && return nothing
    return WallPolygon(fallback)((equil.ro, equil.zo)) > 0 ? fallback : nothing
end

_inside_lcfs(c::CylindricalOrbitField, ψN, Z) = ψN <= 1 && c.zlcfs[1] <= Z <= c.zlcfs[2]
_rz_F(c, ψN, Z) = _inside_lcfs(c, ψN, Z) ? (c.F(ψN), c.dFdpsi(ψN)) : (c.F_edge, 0.0)
function _rz_dphi(c, ψN)
    c.phi === nothing && return 0.0
    return c.phi(min(ψN, c.psi_phi); deriv=DerivOp(1))
end
function _rz_phi(c, ψN)
    c.phi === nothing && return 0.0
    ψN <= c.psi_phi && return c.phi(ψN)
    return c.phi(c.psi_phi) + c.phi(c.psi_phi; deriv=DerivOp(1)) * (ψN - c.psi_phi)
end

"""
    cylindrical_field(c, R, Z) → NamedTuple

B, its gradient, ∇×b and ψ_N at (R, Z), all as physical (R, φ, Z) components in T, T/m and 1/m.
"""
function cylindrical_field(c::CylindricalOrbitField, R, Z; hint=nothing)
    pt = (R, Z)
    ψ = c.psi(pt; hint)
    ψr, ψz = c.psi(pt; deriv=DerivOp(1, 0), hint), c.psi(pt; deriv=DerivOp(0, 1), hint)
    ψrr, ψrz, ψzz = c.psi(pt; deriv=DerivOp(2, 0), hint), c.psi(pt; deriv=DerivOp(1, 1), hint), c.psi(pt; deriv=DerivOp(0, 2), hint)
    ψN = 1 - ψ / c.psio
    F, Fp = _rz_F(c, ψN, Z)
    s = c.s
    BR, BZ, Bφ = -s * ψz / R, s * ψr / R, F / R
    BR_r, BR_z = -s * (ψrz / R - ψz / R^2), -s * ψzz / R
    BZ_r, BZ_z = s * (ψrr / R - ψr / R^2), s * ψrz / R
    F_r, F_z = -Fp * ψr / c.psio, -Fp * ψz / c.psio
    Bφ_r, Bφ_z = F_r / R - F / R^2, F_z / R
    B = sqrt(BR^2 + Bφ^2 + BZ^2)
    B_r = (BR * BR_r + Bφ * Bφ_r + BZ * BZ_r) / B
    B_z = (BR * BR_z + Bφ * Bφ_z + BZ * BZ_z) / B
    # ∇×B of an axisymmetric field, then ∇×b = ∇×B/B − ∇B×B/B², with ∇B = (B_r, 0, B_z).
    jR, jφ, jZ = -Bφ_z, BR_z - BZ_r, Bφ_r + Bφ / R
    cR = jR / B - (-B_z * Bφ) / B^2
    cφ = jφ / B - (B_z * BR - B_r * BZ) / B^2
    cZ = jZ / B - (B_r * Bφ) / B^2
    return (; ψN, ψN_r=-ψr / c.psio, ψN_z=-ψz / c.psio, B, B_r, B_z, BR, Bφ, BZ, cR, cφ, cZ, F)
end

"""
Parameters of one (R, Z) orbit integration: species, μ, reference speed, the launch point and the event bookkeeping.
"""
mutable struct _RZOrbitParams{C}
    c::C
    mass::Float64
    chrg::Float64
    mu::Float64
    v::Float64
    theta0::Float64
    psi0::Float64
    dir0::Float64
    ncross::Int
    winding::Int
    status::Symbol
    h::NTuple{2,Base.RefValue{Int}}
end

"""
Right-hand side in τ = t v/R₀; state (R, Z, φ, v∥/v, ∫ψ_N dτ, ϑ), with ϑ the geometric poloidal angle about the magnetic
axis in turns, unwrapped, which carries the closure section and the winding.
"""
function _gc_rhs_rz!(du, u, p::_RZOrbitParams, t)
    c = p.c
    R, Z, w = u[1], u[2], u[4]
    f = cylindrical_field(c, R, Z; hint=p.h)
    vpar = p.v * w
    k = p.mass * vpar / p.chrg
    bR, bφ, bZ = f.BR / f.B, f.Bφ / f.B, f.BZ / f.B
    BsR, Bsφ, BsZ = f.BR + k * f.cR, f.Bφ + k * f.cφ, f.BZ + k * f.cZ
    Bspar = bR * BsR + bφ * Bsφ + bZ * BsZ
    dΦ = _rz_dphi(c, f.ψN)
    HR = p.mu * f.B_r + p.chrg * dΦ * f.ψN_r
    HZ = p.mu * f.B_z + p.chrg * dΦ * f.ψN_z
    # b × ∇H with ∇H = (HR, 0, HZ)
    xR, xφ, xZ = bφ * HZ, bZ * HR - bR * HZ, -bφ * HR
    sc = c.ro / p.v
    Rd = sc * (vpar * BsR + xR / p.chrg) / Bspar
    Zd = sc * (vpar * BsZ + xZ / p.chrg) / Bspar
    du[1] = Rd
    du[2] = Zd
    du[3] = sc * (vpar * Bsφ + xφ / p.chrg) / Bspar / R
    du[4] = -sc * (BsR * HR + BsZ * HZ) / (p.mass * Bspar * p.v)
    du[5] = f.ψN
    dr, dz = R - c.ro, Z - c.zo
    du[6] = (dr * Zd - dz * Rd) / (twopi * (dr^2 + dz^2))
    return nothing
end

function _energy_rz(c, p, u)
    f = cylindrical_field(c, u[1], u[2])
    return 0.5 * p.mass * (p.v * u[4])^2 + p.mu * f.B + p.chrg * _rz_phi(c, f.ψN)
end
function _pphi_rz(c, p, u)
    f = cylindrical_field(c, u[1], u[2])
    return p.mass * p.v * u[4] * f.F / f.B - p.chrg * c.s * c.psio * f.ψN
end

function _rz_condition!(out, u, t, integ)
    p = integ.p
    c = p.c
    out[1] = sinpi(u[6] - p.theta0)
    out[2] = c.wall === nothing ? 1.0 : c.wall((u[1], u[2]))
    out[3] = min(u[1] - c.box[1], c.box[2] - u[1], u[2] - c.box[3], c.box[4] - u[2])
    return nothing
end

function _rz_event!(integ, idx, up::Bool)
    p = integ.p
    if idx == 1 && abs(integ.t) > 1e-6
        k = round(Int, integ.u[6] - p.theta0)
        dir = (up ? 1.0 : -1.0) * (isodd(k) ? -1.0 : 1.0)
        p.ncross += 1
        if dir == p.dir0 && abs(1 - p.c.psi((integ.u[1], integ.u[2])) / p.c.psio - p.psi0) < ORBIT_CLOSE_PSI_TOL
            p.winding = k
            p.status = k == 0 ? :trapped : abs(k) == 1 ? :passing : :unclosed
            terminate!(integ)
        end
    elseif idx == 2 && !up
        p.status = :wall
        terminate!(integ)
    elseif idx == 3 && !up
        p.status = :box
        terminate!(integ)
    end
    return nothing
end

"""
    guiding_center_orbit_rz(c, R0, Z0, lambda, energy, sigma; mass, chrg, rtol=1e-10, tau_max=2e4, dense=true)
        → GuidingCenterOrbit

Integrate the orbit through (`R0`, `Z0`) with kinetic energy `energy` (J) there, pitch `lambda` = μB₀/E and sign
`sigma` of v∥, until it closes, crosses the wall (`:wall`), leaves the ψ grid (`:box`), or `tau_max` (in R₀/v) passes.
Returns `nothing` if the start point is forbidden. A negative `tau_max` integrates backwards in time. The orbit closes on its return to the ray from the magnetic axis
through the start point, at the start ψ_N and in the start direction, as in `guiding_center_orbit`. The solution's
state is (R, Z, φ, v∥/v, ∫ψ_N dτ, ϑ) in τ = t v/R₀, ϑ the poloidal angle about the axis in turns.
"""
function guiding_center_orbit_rz(c::CylindricalOrbitField, R0::Real, Z0::Real, lambda::Real, energy::Real, sigma::Real;
    mass::Real, chrg::Real, rtol::Real=1e-10, tau_max::Real=2e4, dense::Bool=true)
    f0 = cylindrical_field(c, R0, Z0)
    w2 = 1 - lambda * f0.B / c.bo
    w2 < 0 && return nothing
    v = sqrt(2 * energy / mass)
    mu = lambda * energy / c.bo
    theta0 = atan(Z0 - c.zo, R0 - c.ro) / twopi
    u0 = [Float64(R0), Float64(Z0), 0.0, sign(sigma) * sqrt(w2), 0.0, theta0]
    p = _RZOrbitParams(c, Float64(mass), Float64(chrg), mu, v, theta0, f0.ψN, 0.0, 0, 0, :unclosed, (Ref(1), Ref(1)))
    du = similar(u0)
    _gc_rhs_rz!(du, u0, p, 0.0)
    p.dir0 = sign(du[6]) * sign(tau_max)
    H0, P0 = _energy_rz(c, p, u0), _pphi_rz(c, p, u0)
    # The event functions are also checked at points inside each step, so a step that grazes the wall (out and back in
    # within one step) is not missed.
    cb = VectorContinuousCallback(_rz_condition!, (i, idx) -> _rz_event!(i, idx, true),
        (i, idx) -> _rz_event!(i, idx, false), 3; save_positions=(false, false), interp_points=ORBIT_RZ_EVENT_POINTS)
    prob = ODEProblem(_gc_rhs_rz!, u0, (0.0, Float64(tau_max)), p)
    sol = solve(prob, Vern9(); reltol=rtol, abstol=rtol * 1e-2, callback=cb, dense, save_everystep=dense)
    uend, τn = sol.u[end], sol.t[end]
    tau = τn * c.ro / v
    psis = [1 - c.psi((u[1], u[2])) / c.psio for u in sol.u]
    turn = p.winding * twopi * c.q(f0.ψN)
    return GuidingCenterOrbit(p.status, tau, twopi / tau, uend[3] / tau, (uend[3] - turn) / tau, uend[5] / τn, extrema(psis),
        p.status == :passing ? Float64(p.winding) : p.dir0, p.ncross, abs(_energy_rz(c, p, uend) / H0 - 1),
        abs(_pphi_rz(c, p, uend) - P0) / abs(chrg * c.psio), sol)
end

"""
    machine_orbit_end(c, R0, Z0, lambda, energy, sigma; mass, chrg, rtol=1e-10) → (status, R, Z)

Where the machine's particle on the orbit through (`R0`, `Z0`) goes: the orbit integrated forwards, or backwards when
`c.time_reversed`, returning its status (`:trapped`, `:passing`, `:wall`, `:box`, `:unclosed`) and end point. Use it
for the outcome and wall strike of a lost orbit; a closed orbit is the same in either direction.
"""
function machine_orbit_end(c::CylindricalOrbitField, R0::Real, Z0::Real, lambda::Real, energy::Real, sigma::Real;
    mass::Real, chrg::Real, rtol::Real=1e-10, tau_max::Real=2e4)
    o = guiding_center_orbit_rz(c, R0, Z0, lambda, energy, sigma; mass, chrg, rtol, tau_max=c.time_reversed ? -tau_max : tau_max,
        dense=false)
    o === nothing && return nothing
    uend = o.sol.u[end]
    return (o.status, uend[1], uend[2])
end
