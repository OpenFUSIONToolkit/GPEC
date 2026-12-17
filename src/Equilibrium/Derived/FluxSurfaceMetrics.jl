"""
    rzphi_primitives(equil, psi, theta; hint=(Ref(1), Ref(1))) -> (; r2, deta, jac, r2_y, deta_y)

Evaluate the smooth `rzphi` primitives at `(psi, theta)`: `r²`, the `η`-offset, the Jacobian and the
θ-derivatives of `r²` and the offset; `metric_from_primitives` turns them into the metric.
ψ-derivatives are not provided because the bicubic is only C¹ in ψ; differentiate a ψ-resample instead.
"""
function rzphi_primitives(equil::PlasmaEquilibrium, psi::Float64, theta::Float64; hint=(Ref(1), Ref(1)))
    pt = (psi, theta)
    r2 = equil.rzphi_rsquared(pt; hint=hint)
    deta = equil.rzphi_offset(pt; hint=hint)
    jac = equil.rzphi_jac(pt; hint=hint)
    r2_y = equil.rzphi_rsquared(pt; deriv=DerivOp(0, 1), hint=hint)
    deta_y = equil.rzphi_offset(pt; deriv=DerivOp(0, 1), hint=hint)
    return (; r2, deta, jac, r2_y, deta_y)
end

"""
    metric_from_primitives(ro, theta, p) -> (; rfac, r, jac, delpsi)

The gpout.f flux-surface metric at one point from the `rzphi` primitives `p` (the fields of
`rzphi_primitives`): minor radius `rfac = √r²`, major radius `r`, Jacobian `jac` and
`delpsi = |∇ψ|`. The primitives may come from evaluating the bicubic or from its nodal values.
"""
function metric_from_primitives(ro::Float64, theta::Float64, p)
    rfac = sqrt(abs(p.r2))
    r = ro + rfac * cos(2π * (theta + p.deta))
    w11 = (1.0 + p.deta_y) * (2π)^2 * rfac * r / p.jac
    w12 = rfac > 0 ? -p.r2_y * π * r / (rfac * p.jac) : 0.0
    return (; rfac, r, jac=p.jac, delpsi=sqrt(w11^2 + w12^2))
end

"""
    metric_rows(ro, theta, r2, deta; r2_y, deta_y, nu_y=0.0, r2_x=0.0, deta_x=0.0, nu_x=0.0, jac=1.0)
        -> (; rfac, r, v11, v12, v13, v21, v22, v23, v33)

The fourfit.f metric-tensor rows at one point from the `rzphi` primitives `r²` and the `η`-offset,
their θ-derivatives (`_y`) and ψ-derivatives (`_x`), and the θ- and ψ-derivatives of `ν`. Returns
the minor radius `rfac = √r²`, the major radius `r` and the rows `v1j` (ψ), `v2j` (θ) and `v33`,
divided by `jac`. A row built from an omitted derivative is zero; `v11` and `v21` are zero at `rfac = 0`.
"""
function metric_rows(ro::Float64, theta::Float64, r2::Float64, deta::Float64; r2_y::Float64, deta_y::Float64, nu_y::Float64=0.0,
    r2_x::Float64=0.0, deta_x::Float64=0.0, nu_x::Float64=0.0, jac::Float64=1.0)
    rfac = sqrt(max(0.0, r2))
    r = ro + rfac * cos(2π * (theta + deta))
    v11 = rfac > 0 ? r2_x / (2 * rfac * jac) : 0.0
    v12 = deta_x * 2π * rfac / jac
    v13 = nu_x * r / jac
    v21 = rfac > 0 ? r2_y / (2 * rfac * jac) : 0.0
    v22 = (1 + deta_y) * 2π * rfac / jac
    v23 = nu_y * r / jac
    v33 = 2π * r / jac
    return (; rfac, r, v11, v12, v13, v21, v22, v23, v33)
end

"""
    flux_surface_metric(equil, psi, theta; hint=(Ref(1), Ref(1))) -> (; r, jac, delpsi)

Evaluate the flux-surface geometry at `(psi, theta)`: major radius `r`, Jacobian `jac`, and the
flux-gradient magnitude `delpsi = |∇ψ|`, by `metric_from_primitives` on the bicubic at that point.
"""
function flux_surface_metric(equil::PlasmaEquilibrium, psi::Float64, theta::Float64; hint=(Ref(1), Ref(1)))
    (; r, jac, delpsi) = metric_from_primitives(equil.ro, theta, rzphi_primitives(equil, psi, theta; hint=hint))
    return (; r, jac, delpsi)
end

"""
    flux_surface_area(equil, psi, mtheta) -> Float64

Compute ⟨J·|∇ψ|⟩_θ on the flux surface at `psi`: the periodic trapezoidal rule on `mtheta` equally
spaced θ points (θ = 1 duplicates θ = 0).
"""
function flux_surface_area(equil::PlasmaEquilibrium, psi::Float64, mtheta::Int)
    hint = (Ref(1), Ref(1))
    area = 0.0
    for itheta in 0:(mtheta-1)
        m = flux_surface_metric(equil, psi, itheta / mtheta; hint=hint)
        area += m.jac * m.delpsi
    end
    return area / mtheta
end

"""
    flux_surface_samples(equil, psi) -> (; theta, rfac, R, Z, jac, bsq, bpolsq, dpsisq)

The geometry of the flux surface `psi` (ψ_N) at the `rzphi` θ knots `equil.rzphi_ys`, whose last point repeats the
first: minor radius `rfac`, major radius `R` and height `Z` in m, Jacobian `jac`, `bsq = |B|²` and `bpolsq = |B_p|²`
in T², and `dpsisq = (2πR)²(v21² + v22²)`, the |∇ψ|² of the resistive-layer coefficients. Callers form their own
flux-surface averages from these samples.
"""
function flux_surface_samples(equil::PlasmaEquilibrium, psi::Real)
    psi_f = Float64(psi)
    chi1 = 2π * equil.psio
    q = equil.profiles.q_spline(psi_f)
    theta = equil.rzphi_ys
    n = length(theta)
    rfac, R, Z, jac, bsq, bpolsq, dpsisq = (zeros(n) for _ in 1:7)
    for (i, th) in enumerate(theta)
        pt = (psi_f, th)
        deta = equil.rzphi_offset(pt)
        jac[i] = equil.rzphi_jac(pt)
        fy1 = FastInterpolations.deriv_view(equil.rzphi_rsquared, (0, 1))(pt)
        fy2 = FastInterpolations.deriv_view(equil.rzphi_offset, (0, 1))(pt)
        fy3 = FastInterpolations.deriv_view(equil.rzphi_nu, (0, 1))(pt)
        m = metric_rows(equil.ro, th, equil.rzphi_rsquared(pt), deta; r2_y=fy1, deta_y=fy2, nu_y=fy3, jac=jac[i])
        rfac[i], R[i] = m.rfac, m.r
        Z[i] = equil.zo + m.rfac * sin(2π * (th + deta))
        bpolsq[i] = chi1^2 * (m.v21^2 + m.v22^2)
        bsq[i] = chi1^2 * (m.v21^2 + m.v22^2 + (m.v23 + q * m.v33)^2)
        dpsisq[i] = (2π * m.r)^2 * (m.v21^2 + m.v22^2)
    end
    return (; theta, rfac, R, Z, jac, bsq, bpolsq, dpsisq)
end
