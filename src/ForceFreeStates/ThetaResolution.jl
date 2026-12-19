# Poloidal grid resolution of the equilibrium, judged by the error of the stability metric built from it.

# Largest poloidal knot count the automatic θ grid may choose; reaching it is reported.
const MTHETA_AUTO_MAX = 8192

# Radial nodes the θ-error estimate samples: this many outermost, where the geometry is sharpest, and as many again spread inside.
const THETA_PROBE_EDGE = 8
const THETA_PROBE_CORE = 16

"""
    probe_surfaces(npsi::Int) -> Vector{Int}

Radial nodes of an `npsi`-node equilibrium on which [`theta_error_estimate`](@ref) samples the metric: the `THETA_PROBE_EDGE` outermost
and `THETA_PROBE_CORE` spread over the rest.
"""
probe_surfaces(npsi::Int) =
    unique!(sort!([round.(Int, range(1, max(1, npsi - THETA_PROBE_EDGE); length=THETA_PROBE_CORE)); max(1, npsi - THETA_PROBE_EDGE + 1):npsi]))

"""
    periodic_spline_derivative(f::AbstractVector) -> Vector{Float64}

θ-derivative at its knots of the periodic cubic spline through the `N` uniformly spaced samples `f` of one period θ ∈ [0, 1), as the
equilibrium's `PeriodicBC` splines take it: harmonic m of the samples times 3iN sin x / (2 + cos x), with x = 2πm/N.
"""
function periodic_spline_derivative(f::AbstractVector)
    N = length(f)
    c = FFTW.rfft(f)
    for m in 0:(N÷2)
        x = 2π * m / N
        c[m+1] *= im * 3N * sin(x) / (2 + cos(x))
    end
    return FFTW.irfft(c, N)
end

"""
    metric_band(equil::PlasmaEquilibrium, ipsi::Int, stride::Int, mpert::Int) -> Matrix{ComplexF64}

Harmonics 0 to `mpert - 1` (rows) of the eight [`make_metric`](@ref) quantities (columns) on radial node `ipsi`, from every `stride`-th
θ knot of `equil` with the θ splines refit through those knots alone. With `stride = 1` it is the band `make_metric` keeps.
"""
function metric_band(equil::Equilibrium.PlasmaEquilibrium, ipsi::Int, stride::Int, mpert::Int)
    knots = 1:stride:(length(equil.rzphi_ys)-1)
    n = length(knots)
    fy = [periodic_spline_derivative(f.nodal_derivs.partials[1, ipsi, knots]) for f in (equil.rzphi_rsquared, equil.rzphi_offset, equil.rzphi_nu)]
    values = zeros(n, 8)
    v = @MMatrix zeros(Float64, 3, 3)
    for (k, j) in enumerate(knots)
        jac = equil.rzphi_jac.nodal_derivs.partials[1, ipsi, j]
        metric_entries!(@view(values[k, 1:6]), v, equil, ipsi, j, fy[1][k], fy[2][k], fy[3][k], jac)
        values[k, 7] = jac
        values[k, 8] = equil.rzphi_jac.nodal_derivs.partials[2, ipsi, j]
    end
    return FFTW.rfft(values, 1)[1:mpert, :] ./ n
end

"""
    theta_error_estimate(equil::PlasmaEquilibrium, mpert::Int) -> Float64

Relative error that the `N` poloidal knots of `equil` leave in the [`make_metric`](@ref) harmonics below `mpert`, estimated without
forming another equilibrium. The knot values do not depend on `N`, only the θ splines fit through them do, so [`metric_band`](@ref) on
every second knot is what an `N/2` grid would give. The change from `N/2` to `N`, divided by 2² − 1, estimates the error at `N`: the
cubic splines converge as `N^-4` once they resolve the geometry, but no faster than `N^-2` before, so the estimate errs high. Measured on the [`probe_surfaces`](@ref), for each quantity relative to its largest coefficient.
`Inf` when `N/2` cannot hold the band.
"""
function theta_error_estimate(equil::Equilibrium.PlasmaEquilibrium, mpert::Int)
    N = length(equil.rzphi_ys) - 1
    N ÷ 2 >= 2mpert || return Inf
    change, scale = zeros(8), zeros(8)
    for ipsi in probe_surfaces(length(equil.rzphi_xs))
        fine, coarse = metric_band(equil, ipsi, 1, mpert), metric_band(equil, ipsi, 2, mpert)
        for q in 1:8
            change[q] = max(change[q], maximum(abs, @view(fine[:, q]) .- @view(coarse[:, q])))
            scale[q] = max(scale[q], maximum(abs, @view(fine[:, q])))
        end
    end
    return maximum(change[q] / scale[q] for q in 1:8 if scale[q] > 0) / 3
end

"""
    theta_target(equil::PlasmaEquilibrium, mpert::Int) -> Int

Poloidal knot count for `equil` from one [`theta_error_estimate`](@ref) and the `N^-4` law: the present count `N` doubled until it reaches
`N (err / tol)^(1/4)` with `tol = config.theta_accuracy`, and at least the `4mpert` knots the estimate needs, capped at `MTHETA_AUTO_MAX`.
Never below `N`; `N` when `theta_accuracy` is 0. Costs milliseconds and forms no equilibrium.
"""
function theta_target(equil::Equilibrium.PlasmaEquilibrium, mpert::Int)
    N = length(equil.rzphi_ys) - 1
    tol = equil.config.theta_accuracy
    tol > 0 || return N
    err = theta_error_estimate(equil, mpert)
    need = isfinite(err) ? N * (err / tol)^(1 / 4) : 4.0mpert
    target = N
    while target < max(need, 4mpert) && target < MTHETA_AUTO_MAX
        target *= 2
    end
    return min(target, MTHETA_AUTO_MAX)
end

"""
    report_theta_grid(before::PlasmaEquilibrium, after::PlasmaEquilibrium, mpert::Int)

Log the poloidal knot count [`theta_target`](@ref) chose and the [`theta_error_estimate`](@ref) on both grids; warn when the cap
`MTHETA_AUTO_MAX` leaves the estimate above `theta_accuracy`.
"""
function report_theta_grid(before::Equilibrium.PlasmaEquilibrium, after::Equilibrium.PlasmaEquilibrium, mpert::Int)
    N, M = length(before.rzphi_ys) - 1, length(after.rzphi_ys) - 1
    tol = after.config.theta_accuracy
    err = theta_error_estimate(after, mpert)
    @info @sprintf("Automatic θ grid: mtheta %d → %d (metric error estimate %.1e → %.1e)", N, M, theta_error_estimate(before, mpert), err)
    M >= MTHETA_AUTO_MAX && err > tol &&
        @warn @sprintf("Automatic θ grid: mtheta is capped at %d with a metric error estimate of %.1e against theta_accuracy = %.0e; ", M, err, tol) *
              "lower psihigh or loosen theta_accuracy."
    return nothing
end

"""
    resolve_theta_grid(equil::PlasmaEquilibrium, mpert::Int) -> PlasmaEquilibrium

`equil` re-formed on its own radial nodes at the [`theta_target`](@ref) poloidal knot count, or `equil` itself when that is no larger
or `theta_accuracy` is 0. The configured `mtheta` is then a minimum. For a fixed radial grid; the two-pass grid takes the target in its
second pass instead, so choosing it costs no formation there.

The target follows the cubic splines' `N^-4` convergence, which a grid that does not yet resolve the geometry has not reached, so the
estimate on the final grid, which is logged, can sit somewhat above `theta_accuracy`. Close to a separatrix δW is a small difference of
large terms, so the eigenvalue error can exceed `theta_accuracy` a hundredfold.
"""
function resolve_theta_grid(equil::Equilibrium.PlasmaEquilibrium, mpert::Int)
    target = theta_target(equil, mpert)
    target > length(equil.rzphi_ys) - 1 || return equil
    resolved = Equilibrium.reform(equil, collect(equil.rzphi_xs); mtheta=target)
    report_theta_grid(equil, resolved, mpert)
    return resolved
end
