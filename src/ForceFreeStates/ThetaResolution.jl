# Poloidal grid resolution of the equilibrium, judged by the stability metric built from it.

# Largest poloidal knot count the automatic θ grid may choose; reaching it is reported.
const MTHETA_AUTO_MAX = 8192

# A doubling of mtheta whose metric change shrinks by less than this factor has stopped converging (the spline error falls 16×).
const THETA_MIN_CONVERGENCE = 4

"""
    metric_change(a::MetricData, b::MetricData) -> Float64

Largest difference between the kept Fourier coefficients of the metrics `a` and `b`, on the same radial nodes, relative to the
largest coefficient of each metric quantity.
"""
function metric_change(a::MetricData, b::MetricData)
    ca, cb = a.fourier_coeffs, b.fourier_coeffs
    change = 0.0
    for q in axes(ca.cos_coeffs, 3)
        cos_a, sin_a = @view(ca.cos_coeffs[:, :, q]), @view(ca.sin_coeffs[:, :, q])
        scale = max(maximum(abs, cos_a), maximum(abs, sin_a))
        scale > 0 || continue
        diff = max(maximum(abs, cos_a .- @view(cb.cos_coeffs[:, :, q])), maximum(abs, sin_a .- @view(cb.sin_coeffs[:, :, q])))
        change = max(change, diff / scale)
    end
    return change
end

"""
    resolve_theta_grid(equil::PlasmaEquilibrium, mpert::Int) -> PlasmaEquilibrium

Double the poloidal knot count of `equil` until the metric it gives ([`make_metric`](@ref), harmonics below `mpert`) changes by less
than `config.theta_accuracy` ([`metric_change`](@ref)) from one doubling to the next, re-forming `equil` on its own radial nodes.
The spline θ-derivatives the metric is built from converge as `mtheta^-4`, so that change is the error of the coarser grid, which
is returned. The configured `mtheta` is a minimum, first doubled to at least `2mpert` knots, which the kept harmonics need. A
`theta_accuracy` of 0 returns `equil` unchanged.

The doubling stops with a warning at `MTHETA_AUTO_MAX`, and when a doubling shrinks the change by less than
`THETA_MIN_CONVERGENCE`: the input equilibrium, not the grid, then limits the metric's accuracy, and the finer grid is returned.
Close to a separatrix δW is a small difference of large terms, so the eigenvalue error can exceed `theta_accuracy` a hundredfold.
"""
function resolve_theta_grid(equil::Equilibrium.PlasmaEquilibrium, mpert::Int)
    tol = equil.config.theta_accuracy
    tol > 0 || return equil
    nodes = collect(equil.rzphi_xs)
    mtheta0 = length(equil.rzphi_ys) - 1
    # The metric keeps harmonics below mpert, which a grid of fewer than 2mpert knots cannot hold.
    mfloor = mtheta0
    while mfloor < 2mpert
        mfloor *= 2
    end
    mfloor > mtheta0 && (equil = Equilibrium.reform(equil, nodes; mtheta=mfloor))
    metric = make_metric(equil, mpert)
    previous = Inf
    while true
        mtheta = length(equil.rzphi_ys) - 1
        if 2mtheta > MTHETA_AUTO_MAX
            @warn "Automatic θ grid: the metric still changes by more than theta_accuracy = $tol at mtheta = $mtheta, and the next " *
                  "doubling exceeds $MTHETA_AUTO_MAX. Lower psihigh or loosen theta_accuracy."
            return equil
        end
        finer = Equilibrium.reform(equil, nodes; mtheta=2mtheta)
        finer_metric = make_metric(finer, mpert)
        change = metric_change(metric, finer_metric)
        if change <= tol
            mtheta > mtheta0 && @info "Automatic θ grid: mtheta $mtheta0 → $mtheta (metric change $(@sprintf("%.1e", change)) at the next doubling)"
            return equil
        end
        if previous / change < THETA_MIN_CONVERGENCE
            @warn "Automatic θ grid: the metric stopped converging at mtheta = $(2mtheta) (change $(@sprintf("%.1e", change)) against " *
                  "theta_accuracy = $tol). The input equilibrium limits its accuracy; loosen theta_accuracy."
            return finer
        end
        equil, metric, previous = finer, finer_metric, change
    end
end
