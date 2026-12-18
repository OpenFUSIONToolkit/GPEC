"""
Arc-length parameterized field-line integration for the direct (EFIT) equilibrium path.

Provides `arclength_fieldline_int`, a drop-in replacement for `direct_fieldline_int` selected by
`eq_type = "efit_arclength"` in `gpec.toml`. Integrating along the tangent to ψ = const avoids the
denominator singularity of the geometric-angle ODE near x-points.
"""

"""
    arclength_fieldline_der!(dy, y, params, s)

RHS for the arc-length-parameterized level-set ODE.

State `y = [R, Z, ∫dl/Bp, ∫dl/(R²Bp), ∫jac·dl/Bp]`.
The independent variable `s` is arc length, in m.

The tangent direction `(dR/ds, dZ/ds) = (∂ψ/∂Z, −∂ψ/∂R) / |∇ψ|` follows the
ψ = const level set counterclockwise; per-step and per-sample normal projection
(`_arclength_refine_normal`) removes accumulated drift off the level set.

Near x-points where Bp → 0, the position integration (dy[1:2]) remains well-behaved
because `grad_norm` never appears in the denominator alone. dy[3:5] use abstol=1e20
so the solver never restricts step size for them.
"""
@with_pool pool function arclength_fieldline_der!(dy, y, params::FieldLineDerivParams, _s)
    R, Z = y[1], y[2]
    direct_get_bfield!(params.bfield, R, Z, params.psi_in, params.sq_in, params.sq_in_deriv, params.psio; derivs=1)

    psir = params.bfield.psir  # ∂ψ/∂R
    psiz = params.bfield.psiz  # ∂ψ/∂Z
    grad_norm = sqrt(psir^2 + psiz^2)

    if grad_norm < 1e-14
        fill!(dy, 0.0)
        @warn "Near-zero |∇ψ| at (R=$R, Z=$Z) in arc-length ODE — likely near O-point."
        return
    end

    # Level-set tangent (CCW orientation)
    dy[1] = psiz / grad_norm   # dR/ds
    dy[2] = -psir / grad_norm  # dZ/ds

    # Bp = |∇ψ| / R (poloidal field [T])
    Bp = grad_norm / R

    Bp_eff = max(Bp, eps(Float64))  # absolute guard against exact Bp=0 only
    dy[3] = 1.0 / Bp_eff           # d/ds [∫dl/Bp]
    dy[4] = 1.0 / (R^2 * Bp_eff)  # d/ds [∫dl/(R²Bp)]

    # d/ds [∫jac·dl/Bp]: integrand = Bp^(power_bp−1) · B^power_b / (R^power_r · rfac^power_rc)
    Bt = params.bfield.f / R
    B_val = sqrt(Bp^2 + Bt^2)
    rfac = sqrt((R - params.ro)^2 + (Z - params.zo)^2)
    rfac_eff = max(rfac, eps(Float64))
    dy[5] = Bp_eff^(params.power_bp - 1) * B_val^params.power_b / (R^params.power_r * rfac_eff^params.power_rc)
end

# Normal-gradient Newton projection of (R, Z) onto the ψ = psi0 level set.
@inline function _arclength_refine_normal(R::Float64, Z::Float64, psi0::Float64, params::FieldLineDerivParams)
    rc, zc = R, Z
    tol_psi = 1e-13 * max(abs(params.psio), 1e-30)
    for _ in 1:10
        direct_get_bfield!(params.bfield, rc, zc, params.psi_in, params.sq_in, params.sq_in_deriv, params.psio; derivs=1)
        f = params.bfield.psi - psi0
        abs(f) <= tol_psi && return rc, zc
        g2 = params.bfield.psir^2 + params.bfield.psiz^2
        g2 <= 1e-28 && break
        step = f / g2
        rc -= step * params.bfield.psir
        zc -= step * params.bfield.psiz
        abs(step) * sqrt(g2) <= 1e-13 * max(abs(rc), 1.0) && break
    end
    df = params.psi_in((rc, zc)) - psi0
    !(abs(df) <= 1e-9 * max(abs(params.psio), 1e-30)) && error("Flux-surface projection onto ψ = $psi0 failed to converge (|Δψ| = $(abs(df)), |ψ_axis| = $(abs(params.psio)))")
    return rc, zc
end

"""
    arclength_fieldline_int(psifac, raw_profile, ro, zo, rs2, theta_nodes) -> (y_out, bfield)

Arc-length-parameterized flux surface integration. Drop-in replacement for
`direct_fieldline_int` with identical return format, sampled at the straight-fieldline angles
`theta_nodes` (see `sample_trace_at_sfl_angles`):

  - `y_out[:, 1]`: geometric angle η ∈ 0 to 2π (CCW from outboard midplane)
  - `y_out[:, 2]`: accumulated ∫dl/Bp
  - `y_out[:, 3]`: rfac = √((R−ro)² + (Z−zo)²)
  - `y_out[:, 4]`: accumulated ∫dl/(R²Bp)
  - `y_out[:, 5]`: accumulated ∫jac·dl/Bp

The ODE is terminated by a `ContinuousCallback` that detects the return to the
outboard midplane (Z = zo, R > ro) after a minimum arc-length guard.
"""
@with_pool pool function arclength_fieldline_int(
    psifac::Float64, raw_profile::DirectRunInput, ro::Float64, zo::Float64, rs2::Float64, theta_nodes
)::Tuple{Matrix{Float64},DirectBField}

    psi0_guess = raw_profile.psio * (1.0 - psifac)
    r = ro + sqrt(psifac) * (rs2 - ro)
    z = zo
    bfield = DirectBField()
    sq_in_deriv = deriv1(raw_profile.sq_in)

    # Refine starting point — same Newton solve as direct_fieldline_int
    r = find_zero(
        (r_in -> (direct_get_bfield!(bfield, r_in, z, raw_profile.psi_in, raw_profile.sq_in, sq_in_deriv, raw_profile.psio; derivs=1); bfield.psi - psi0_guess),
            _ -> bfield.psir),
        r, Roots.Newton()
    )

    direct_get_bfield!(bfield, r, z, raw_profile.psi_in, raw_profile.sq_in, sq_in_deriv, raw_profile.psio; derivs=2)

    # Initial state: [R, Z, ∫dl/Bp, ∫dl/(R²Bp), ∫jac·dl/Bp]
    u0 = Float64[r, z, 0.0, 0.0, 0.0]

    equil_config = raw_profile.config
    bfield_ode = DirectBField()
    params = FieldLineDerivParams(ro, zo, raw_profile.psi_in, raw_profile.sq_in, sq_in_deriv, raw_profile.psio,
        equil_config.power_bp, equil_config.power_b, equil_config.power_r, equil_config.power_rc, bfield_ode)

    t_min = π * (r - ro)  # minimum arc before termination (half-circumference lower bound)
    condition(u, _t, integrator) = u[2] - zo
    function affect_upward!(integrator)
        if integrator.t > t_min
            terminate!(integrator)
        end
    end
    cb_term = ContinuousCallback(condition, affect_upward!, nothing; save_positions=(true, false))
    cb_refine = DiscreteCallback((u, t, i) -> true, ig -> begin
            rc, zc = _arclength_refine_normal(ig.u[1], ig.u[2], psi0_guess, params)
            ig.u[1] = rc
            ig.u[2] = zc
        end; save_positions=(false, false))
    callback = CallbackSet(cb_term, cb_refine)

    prob = ODEProblem{true}(arclength_fieldline_der!, u0, (0.0, 1.0e4), params)
    # Tight tolerances on position (y[1:2]); integrals (y[3:5]) effectively unconstrained near x-points
    reltol_vec = [equil_config.flux_surface_rtol, equil_config.flux_surface_rtol, 1e20, 1e20, 1e20]
    abstol_vec = [equil_abstol(equil_config.flux_surface_rtol), equil_abstol(equil_config.flux_surface_rtol), 1e20, 1e20, 1e20]
    sol = solve(prob, Vern9(); callback=callback, reltol=reltol_vec, abstol=abstol_vec,
        dt=2π / 200, adaptive=true, dense=true)
    # The only complete ending is the callback's terminate! on return to the midplane; Success means it never fired.
    sol.retcode == ReturnCode.Terminated || error(
        "arclength_fieldline_int: field line at psifac = $(@sprintf("%.6f", psifac)) did not return to the midplane " *
        "(retcode $(sol.retcode) at arc length $(sol.t[end])); the flux surface did not close. " *
        "This usually means psihigh is too close to the separatrix for the equilibrium grid to resolve."
    )

    n = length(sol.u)
    y_out = Matrix{Float64}(undef, n, 5)

    # Compute geometric angles and unwrap to monotone [0, 2π]
    η_atan = [atan(sol.u[i][2] - zo, sol.u[i][1] - ro) for i in 1:n]
    η_raw = copy(η_atan)
    for i in 2:n
        Δ = η_raw[i] - η_raw[i-1]
        if Δ > π
            η_raw[i:end] .-= 2π
        elseif Δ < -π
            η_raw[i:end] .+= 2π
        end
    end
    η_unwrapped = η_raw .- η_raw[1]  # shift so first point is 0
    η_unwrapped[end] = 2π            # enforce exact 2π at the closed endpoint

    for i in 1:n
        R_i, Z_i = sol.u[i][1], sol.u[i][2]
        y_out[i, 1] = η_unwrapped[i]
        y_out[i, 2] = sol.u[i][3]
        y_out[i, 3] = sqrt((R_i - ro)^2 + (Z_i - zo)^2)
        y_out[i, 4] = sol.u[i][4]
        y_out[i, 5] = sol.u[i][5]
    end

    # Project resampled SFL points back onto ψ = psi0_guess and unwrap η against the bracketing step.
    function state_row(u, _s, lo)
        R_s, Z_s = _arclength_refine_normal(u[1], u[2], psi0_guess, params)
        η = y_out[lo, 1] + rem2pi(atan(Z_s - zo, R_s - ro) - η_atan[lo], RoundNearest)
        return (η, u[3], sqrt((R_s - ro)^2 + (Z_s - zo)^2), u[4], u[5])
    end

    # bfield at the starting point carries F and P for the surface-averaged quantities
    return sample_trace_at_sfl_angles(sol, y_out, 5, theta_nodes, state_row), bfield
end
