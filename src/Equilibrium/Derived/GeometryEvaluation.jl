function resolve_geometry_method(config, source)
    config.geometry_method == "numerical" && return "numerical"
    if source isa SolovevConfig && config.jac_type in SOLOVEV_COORDINATES &&
       config.psilow > 0 && 0 < source.a * sqrt(config.psihigh) / source.r0 < 0.5
        return "analytic"
    end
    config.geometry_method == "auto" && return "numerical"
    throw(
        ArgumentError(
            "No analytic geometry for $(config.eq_type) with $(config.jac_type) on the requested domain. Use Solov'ev with Hamada, PEST or Boozer, psilow > 0 and a√psihigh/R₀ < 1/2."
        )
    )
end

# A surface evaluator lets reconstruction reuse the angle integrals for all points at one ψ.
analytic_surface(eq::PlasmaEquilibrium, psi) = solovev_surface(eq.rzphi_rsquared.chart, psi)
surface_point(surface, theta) = solovev_point(surface, 2π * theta)

# Common coordinate interface. Angles in turns, ν in radians.
function _geometry_point(c::SolovevCoordinate, eq, psi, theta)
    return solovev_point(solovev_surface(c.chart, psi), 2π * theta)
end

function _geometry_point(c::FastInterpolations.CubicInterpolantND, eq, psi, theta)
    pt = (psi, theta)
    hint = (Ref(1), Ref(1))
    function partials(field)
        value, grad = value_gradient(field, pt; hint)
        mixed = field(pt; deriv=DerivOp(1, 1), hint)
        H = SMatrix{2,2}(field(pt; deriv=DerivOp(2, 0), hint), mixed, mixed, field(pt; deriv=DerivOp(0, 2), hint))
        return value, SVector(grad...), H
    end
    r2, d2, H2 = partials(c)
    offset, doffset, Hoff = partials(eq.rzphi_offset)
    nu, v, vv = partials(eq.rzphi_nu)
    J, dJ = value_gradient(eq.rzphi_jac, pt; hint)
    radius = sqrt(r2)
    dr = d2 / (2radius)
    Hr = (H2 - 2 * dr * dr') / (2radius)
    sn, cs = sincos(2π * (theta + offset))
    eta = 2π * (doffset + SVector(0.0, 1.0))
    radial = Hr - radius * eta * eta'
    angular = dr * eta' + eta * dr' + 2π * radius * Hoff
    return (; R=eq.ro + radius * cs, Z=eq.zo + radius * sn, nu, J, dJ=SVector(dJ...),
        r=cs * dr - radius * sn * eta, z=sn * dr + radius * cs * eta,
        rr=cs * radial - sn * angular, zz=sn * radial + cs * angular, v, vv)
end

"""
    geometry_at(eq, psi, theta)

Return `(; R, Z, nu, J)` at normalized poloidal flux and poloidal angle in turns.
The toroidal offset is in radians and the volume Jacobian uses both angles in turns.
"""
function geometry_at(eq::PlasmaEquilibrium, psi, theta)
    (; R, Z, nu, J) = _geometry_point(eq.rzphi_rsquared, eq, psi, theta)
    return (; R, Z, nu, J)
end

"""
    metric_at(eq, psi, theta)

Return the covariant metric `g` in (normalized poloidal flux, poloidal turns, toroidal turns)
and volume Jacobian `J`. Use positive flux away from the magnetic axis.
"""
function metric_at(eq::PlasmaEquilibrium, psi, theta)
    (; g, J) = metric_derivatives_at(eq, psi, theta)
    return (; g, J)
end

"""
    metric_derivatives_at(eq, psi, theta)

Return `(; g, ds, dt, J, dJ)`. The matrices `ds` and `dt` differentiate the covariant metric
with respect to normalized poloidal flux and poloidal turns. The vector `dJ` follows the same order.
Spline second derivatives at knots are those of the interpolation cell selected by the evaluator.
"""
function metric_derivatives_at(eq::PlasmaEquilibrium, psi, theta)
    (; R, r, rr, z, zz, v, vv, J, dJ) = _geometry_point(eq.rzphi_rsquared, eq, psi, theta)
    basis = SMatrix{3,3}(r[1], z[1], R * v[1], r[2], z[2], R * v[2], 0.0, 0.0, 2π * R)
    g = basis' * basis
    function partial(i)
        w = r[i] * v + R * vv[:, i]
        d = SMatrix{3,3}(rr[1, i], zz[1, i], w[1], rr[2, i], zz[2, i], w[2], 0.0, 0.0, 2π * r[i])
        return d' * basis + basis' * d
    end
    return (; g, ds=partial(1), dt=partial(2), J, dJ)
end

# Fill the six covariant components divided by J, followed by J and ∂J/∂ψ_N.
function metric_grid!(fs, equil::PlasmaEquilibrium)
    mpsi, mtheta = length(equil.rzphi_xs), length(equil.rzphi_ys)
    size(fs) == (mpsi, mtheta, 8) || throw(DimensionMismatch("Expected an equilibrium grid with eight metric channels"))
    # Temporary array for the covariant basis vectors over J
    v = @MMatrix zeros(Float64, 3, 3)

    # Both geometry methods cache values and derivatives on the working grid.
    for ipsi in 1:mpsi
        for jtheta in 1:mtheta
            theta_norm = equil.rzphi_ys[jtheta] # θ is from 0 to 1

            # Grid point values: nodal_derivs.partials[1,:,:] = f, [2,:,:] = ∂f/∂ψ, [3,:,:] = ∂f/∂θ
            r_coord_sq = equil.rzphi_rsquared.nodal_derivs.partials[1, ipsi, jtheta]
            eta_offset = equil.rzphi_offset.nodal_derivs.partials[1, ipsi, jtheta]
            jac = equil.rzphi_jac.nodal_derivs.partials[1, ipsi, jtheta]
            jac1 = equil.rzphi_jac.nodal_derivs.partials[2, ipsi, jtheta] # ∂J/∂ψ

            rfac = sqrt(r_coord_sq)
            eta = 2π * (theta_norm + eta_offset)
            r_major = equil.ro + rfac * cos(eta) # This is the R coordinate

            # --- Covariant basis vectors e_ψ, e_θ, e_ζ divided by J ---
            fx1 = equil.rzphi_rsquared.nodal_derivs.partials[2, ipsi, jtheta]
            fx2 = equil.rzphi_offset.nodal_derivs.partials[2, ipsi, jtheta]
            fx3 = equil.rzphi_nu.nodal_derivs.partials[2, ipsi, jtheta]
            fy1 = equil.rzphi_rsquared.nodal_derivs.partials[3, ipsi, jtheta]
            fy2 = equil.rzphi_offset.nodal_derivs.partials[3, ipsi, jtheta]
            fy3 = equil.rzphi_nu.nodal_derivs.partials[3, ipsi, jtheta]

            v[1, 1] = fx1 / (2.0 * rfac * jac)
            v[1, 2] = fx2 * 2π * rfac / jac
            v[1, 3] = fx3 * r_major / jac
            v[2, 1] = fy1 / (2.0 * rfac * jac)
            v[2, 2] = (1.0 + fy2) * 2π * rfac / jac
            v[2, 3] = fy3 * r_major / jac
            v[3, 3] = 2π * r_major / jac

            v1 = @view v[1, :]
            v2 = @view v[2, :]
            fs[ipsi, jtheta, 1] = dot(v1, v1) * jac
            fs[ipsi, jtheta, 2] = dot(v2, v2) * jac
            fs[ipsi, jtheta, 3] = v[3, 3] * v[3, 3] * jac
            fs[ipsi, jtheta, 4] = v[2, 3] * v[3, 3] * jac
            fs[ipsi, jtheta, 5] = v[3, 3] * v[1, 3] * jac
            fs[ipsi, jtheta, 6] = dot(v1, v2) * jac
            fs[ipsi, jtheta, 7] = jac
            fs[ipsi, jtheta, 8] = jac1
        end
    end

    return fs
end
