const SOLOVEV_COORDINATES = ("hamada", "pest", "boozer")

"""
    SolovevGeometry

Straight-field-line chart of a Solov'ev equilibrium.

## Fields

  - `r0`, `a`, `elongation`: major radius, minor radius and elongation.
  - `qc`: magnetic axis safety factor including the toroidal field scaling.
  - `jac_type`: straight-field-line coordinate (Hamada, PEST or Boozer).
  - `rule`: Gauss–Legendre nodes and weights for the angular integrals.
"""
struct SolovevGeometry
    r0::Float64
    a::Float64
    elongation::Float64
    qc::Float64
    jac_type::Symbol
    rule::Tuple{Vector{Float64},Vector{Float64}}
end

function SolovevGeometry(src::SolovevConfig, config::EquilibriumConfig)
    config.jac_type in SOLOVEV_COORDINATES || throw(ArgumentError("Unsupported Solov'ev coordinate $(config.jac_type)"))
    qc = config.newq0 > 0 ? config.newq0 : src.q0 * src.f0fac
    qc > 0 || throw(ArgumentError("Analytic geometry requires positive on-axis safety factor"))
    ratio = src.a * sqrt(config.psihigh) / src.r0
    0 < ratio < 0.5 || throw(ArgumentError("The requested outer Solov'ev surface must satisfy 0 < a√ψ_N/R₀ < 1/2"))
    # Resolve the narrow inboard peak as the innermost R approaches zero.
    order = max(32, ceil(Int, 28 / (1 - 2ratio)^0.25))
    return SolovevGeometry(src.r0, src.a, src.elongation, qc, Symbol(config.jac_type), gausslegendre(order))
end

# The working angle has weight H/X, X = R/R₀. Return H and its derivatives in x = ρ cos α, y = ρ sin α.
@inline function angle_factor(chart, x, y)
    z = inv(1 + 2x)
    chart.jac_type === :hamada && return 1.0, zero(SVector{2,Float64}), zero(SMatrix{2,2,Float64,4})
    dz = SVector(-2z^2, 0.0)
    Hz = SMatrix{2,2}(8z^3, 0.0, 0.0, 0.0)
    chart.jac_type === :pest && return z, dz, Hz

    # Boozer: H = |B|²/(F/R₀)² = X⁻² + [y² + κ²(x + y²/X²)²]/q_c².
    κ2, q2 = chart.elongation^2, chart.qc^2
    l = x + y^2 * z
    dl = SVector(1 - 2y^2 * z^2, 2y * z)
    Hl = SMatrix{2,2}(8y^2 * z^3, -4y * z^2, -4y * z^2, 2z)
    H = z + (y^2 + κ2 * l^2) / q2
    grad = dz + 2 * (SVector(0.0, y) + κ2 * l * dl) / q2
    hess = Hz + 2 * (SMatrix{2,2}(0.0, 0.0, 0.0, 1.0) + κ2 * (dl * dl' + l * Hl)) / q2
    return H, grad, hess
end

# Integrate each angular weight and its first two radial derivatives at fixed α.
function angle_integrals(chart, rho, alpha)
    nodes, weights = chart.rule
    h = alpha / 2
    data = sum(eachindex(nodes)) do i
        sn, c = sincos(h * (nodes[i] + 1))
        z = inv(1 + 2 * rho * c)
        t = c * z
        pest = SVector(z, -3t * z, 15t^2 * z)
        work = if chart.jac_type === :pest
            pest
        elseif chart.jac_type === :hamada
            SVector(1.0, -t, 3t^2)
        else
            H, grad, hess = angle_factor(chart, rho * c, rho * sn)
            e = SVector(c, sn)
            Hr = dot(e, grad)
            SVector(H, Hr - t * H, dot(e, hess * e) - 2t * Hr + 3t^2 * H)
        end
        weights[i] * sqrt(z) * SVector(work..., pest..., 1.0)
    end
    v = h * data
    return (; work=SVector(v[1], v[2], v[3]), pest=SVector(v[4], v[5], v[6]), volume=v[7])
end

function solovev_surface(chart, psi)
    rho = chart.a * sqrt(psi) / chart.r0
    0 < rho < 0.5 || throw(DomainError(rho, "Solov'ev geometry requires 0 < ρ < 1/2"))
    integrals = angle_integrals(chart, rho, π)
    means = map(x -> x / π, integrals)
    return (; chart, rho, means)
end

# Solve I(α) = M θ on the principal period. θ is in radians.
function invert_angle(surface, theta)
    (; chart, rho, means) = surface
    alpha = rem2pi(theta, RoundNearest)
    target = alpha * means.work[1]
    lo, hi = -Float64(π), Float64(π)
    for _ in 1:60
        integrals = angle_integrals(chart, rho, alpha)
        sn, c = sincos(alpha)
        H = first(angle_factor(chart, rho * c, rho * sn))
        step = (integrals.work[1] - target) * sqrt(1 + 2 * rho * c) / H
        abs(step) < 8e-15 && return alpha, integrals
        step > 0 ? (hi = alpha) : (lo = alpha)
        alpha = lo < alpha - step < hi ? alpha - step : (lo + hi) / 2
    end
    error("Solov'ev angle inversion failed at ρ=$rho, θ=$theta")
end

# Differentiate θ = I/M with I_α = weight in (ρ, α).
function angle_partials(integral, mean, weight, wr, wa)
    M, Mr, Mrr = mean
    theta = integral[1] / M
    radial = (integral[2] - theta * Mr) / M
    angular = weight / M
    rr = (integral[3] - theta * Mrr - 2 * radial * Mr) / M
    ra = (wr - angular * Mr) / M
    return theta, SVector(radial, angular), SMatrix{2,2}(rr, ra, ra, wa / M)
end

# Map a scalar's derivatives to (s, θ/2π) with the inverse function theorem.
function _pullback(d, H, T, Hs, Ht)
    grad = T' * d
    return grad, T' * (H - grad[1] * Hs - grad[2] * Ht) * T
end

# Coordinate derivatives in (ψ_N, θ in turns). R and Z are dimensionless until the final scaling.
function solovev_point(surface, theta)
    (; chart, rho, means) = surface
    (; r0, a, elongation, qc) = chart
    alpha, integrals = invert_angle(surface, theta)
    sn, c = sincos(alpha)
    R = sqrt(1 + 2 * rho * c)
    Z = rho * sn / R
    dR = SVector(c, -rho * sn) / R
    dZ = (SVector(sn, rho * c) - Z * dR) / R
    HR = (SMatrix{2,2}(0.0, -sn, -sn, -rho * c) - dR * dR') / R
    HZ = (SMatrix{2,2}(0.0, c, c, -rho * sn) - Z * HR - dZ * dR' - dR * dZ') / R

    H, grad, hess = angle_factor(chart, rho * c, rho * sn)
    xy = SMatrix{2,2}(c, sn, -rho * sn, rho * c)
    dH = xy' * grad
    mixed = -sn * grad[1] + c * grad[2]
    HH = xy' * hess * xy + SMatrix{2,2}(0.0, mixed, mixed, -rho * dH[1])
    dw = dH / R - H * dR / R^2
    angle, dt, Htheta = angle_partials(integrals.work, means.work, H / R, dw[1], dw[2])
    rp = (a / r0)^2 / (2rho)
    T = SMatrix{2,2}(rp, -rp * dt[1] / dt[2], 0.0, 2π / dt[2])
    Hs = SMatrix{2,2}(2 * (r0 / a)^2, 0.0, 0.0, 0.0)
    Ht = Htheta / (2π)
    r, rr = _pullback(dR, HR, T, Hs, Ht)
    z, zz = _pullback(dZ, HZ, T, Hs, Ht)

    # ν = q(θ_P - θ), φ_internal = 2πζ + ν.
    pest, dp, Hp = chart.jac_type === :pest ? (angle, dt, Htheta) :
                   angle_partials(integrals.pest, means.pest, R^-3, -3c / R^5, 3 * rho * sn / R^5)
    q = qc * means.pest[1]
    dq = SVector(qc * means.pest[2], 0.0)
    Hq = SMatrix{2,2}(qc * means.pest[3], 0.0, 0.0, 0.0)
    dnu = q * (dp - dt) + (pest - angle) * dq
    Hnu = q * (Hp - Htheta) + (pest - angle) * Hq + dq * (dp - dt)' + (dp - dt) * dq'
    v, vv = _pullback(dnu, Hnu, T, Hs, Ht)
    # Differentiate J H = 2π² κ a² R₀ M at fixed working coordinates.
    dh, hh = _pullback(dH, HH, T, Hs, Ht)
    scale = 2π^2 * elongation * a^2 * r0
    J = scale * means.work[1] / H
    dJ = (SVector(scale * rp * means.work[2], 0.0) - J * dh) / H
    Jst = -(J * hh[1, 2] + dJ[1] * dh[2] + dJ[2] * dh[1]) / H
    # Rationalize R-R₀ near the axis.
    x = 2 * r0 * rho * c / (R + 1)
    height = r0 * elongation
    return (; R=r0 * R, x, Z=height * Z, nu=q * (pest - angle), J, dJ, Jst, r=r0 * r, rr=r0 * rr, z=height * z, zz=height * zz, v, vv)
end

"""
    SolovevCoordinate

One coordinate of the analytic map with the same node layout as the spline evaluator.

## Fields

  - `chart`: shared Solov'ev geometry.
  - `channel`: index into (squared minor radius, poloidal offset, toroidal offset, Jacobian).
  - `nodal_derivs`: cached value, radial, poloidal and mixed derivatives at each grid point.
"""
struct SolovevCoordinate
    chart::SolovevGeometry
    channel::Int
    nodal_derivs::@NamedTuple{partials::Array{Float64,3}}
end

function solovev_channels(p, t)
    (; x, Z, nu, J, dJ, Jst, r, rr, z, zz, v, vv) = p
    r2 = x^2 + Z^2
    dr2 = 2 * (x * r + Z * z)
    mixed = 2 * (x * rr[1, 2] + Z * zz[1, 2] + r[1] * r[2] + z[1] * z[2])
    offset = rem(atan(Z, x) / (2π) - t, 1.0, RoundNearest)
    eta = (x * z - Z * r) / r2
    eta_st = (r[2] * z[1] + x * zz[1, 2] - z[2] * r[1] - Z * rr[1, 2] - eta[1] * dr2[2]) / r2
    return (SVector(r2, dr2[1], dr2[2], mixed), SVector(offset, eta[1] / (2π), eta[2] / (2π) - 1, eta_st / (2π)),
        SVector(nu, v[1], v[2], vv[1, 2]), SVector(J, dJ[1], dJ[2], Jst))
end

function _channel_values(c::SolovevCoordinate, pt)
    psi, theta = pt
    p = solovev_point(solovev_surface(c.chart, psi), 2π * theta)
    return solovev_channels(p, theta)[c.channel]
end

function (c::SolovevCoordinate)(pt; hint=nothing, deriv=DerivOp(0, 0))
    p = _channel_values(c, pt)
    deriv == DerivOp(0, 0) && return p[1]
    deriv == DerivOp(1, 0) && return p[2]
    deriv == DerivOp(0, 1) && return p[3]
    deriv == DerivOp(1, 1) && return p[4]
    throw(ArgumentError("Unsupported Solov'ev coordinate derivative $deriv"))
end

function FastInterpolations.value_gradient(c::SolovevCoordinate, pt; hint=nothing)
    p = _channel_values(c, pt)
    return p[1], (p[2], p[3])
end

function solovev_grid(src, config, xs, ys)
    chart = SolovevGeometry(src, config)
    fields = ntuple(i -> SolovevCoordinate(chart, i, (; partials=zeros(4, length(xs), length(ys)))), 4)
    q = similar(xs)
    volume = similar(xs)
    for (i, psi) in enumerate(xs)
        surface = solovev_surface(chart, psi)
        q[i] = chart.qc * surface.means.pest[1]
        volume[i] = 2π^2 * src.elongation * src.a^2 * src.r0 * surface.means.volume
        for j in 1:(length(ys)-1)
            p = solovev_point(surface, 2π * ys[j])
            values = solovev_channels(p, ys[j])
            for k in 1:4
                fields[k].nodal_derivs.partials[:, i, j] .= values[k]
            end
        end
        for field in fields
            @views field.nodal_derivs.partials[:, i, end] .= field.nodal_derivs.partials[:, i, 1]
        end
    end
    return fields, q, volume
end

function analytic_equilibrium(input::DirectRunInput, src::SolovevConfig; override_psi_nodes=nothing)
    config = input.config
    xs = override_psi_nodes === nothing ? _build_psi_grid(config, config.psilow, config.psihigh) :
         _validate_psi_nodes(override_psi_nodes, config.psilow, config.psihigh)
    theta = range(0.0, 1.0; length=config.mtheta + 1)
    ys = collect(theta)
    fields, q, volume = solovev_grid(src, config, xs, ys)
    F = 2 * fields[1].chart.qc * input.psio * src.r0 / (src.elongation * src.a^2)
    pressure = [input.sq_in(x)[2] for x in xs]
    profiles = ProfileSplines(xs, fill(2π * F, length(xs)), pressure, volume, q)
    opts = (; bc=(CubicFit(), PeriodicBC()), extrap=(ExtendExtrap(), WrapExtrap()))
    eqfun = _eqfun_from_geometry(profiles, fields..., src.r0, input.psio, (xs, theta), opts)
    geometry = compute_geometry_profiles(xs, ys, fields[1], fields[2], fields[4], src.r0)
    params = EquilibriumParameters(; bt_sign=input.bt_sign, ip_sign=input.ip_sign, psihigh_resolved=config.psihigh, geometry_method_resolved="analytic")
    return PlasmaEquilibrium(config, params, profiles, geometry, xs, ys, fields..., eqfun..., src.r0, 0.0, input.psio)
end
