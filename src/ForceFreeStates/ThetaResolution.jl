# Poloidal grid resolution of the equilibrium, judged by the error of the stability metric built from it.

# Largest poloidal knot count the automatic θ grid may choose; reaching it is reported.
const MTHETA_AUTO_MAX = 8192

# Radial nodes the θ-error estimate samples: this many outermost, where the geometry is sharpest, and as many again spread inside.
const THETA_PROBE_EDGE = 8
const THETA_PROBE_CORE = 16

# The one-step choice lands near theta_accuracy by design; an estimate this many times above it on the chosen grid is warned about.
const THETA_MISS_FACTOR = 10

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
    decimated_spline_derivative(g::AbstractVector, stride::Int) -> Vector{Float64}

Knot values at every `stride`-th knot that a coarser grid gives for `g`, the knot values of the derivative of a periodic cubic spline
plus a constant: the spline's samples are recovered from `g` by inverting [`periodic_spline_derivative`](@ref) and the spline is refit
through every `stride`-th one. This is how the direct tracer forms the Jacobian, from the field-line integral, and its ψ-derivative.
"""
function decimated_spline_derivative(g::AbstractVector, stride::Int)
    N = length(g)
    c = FFTW.rfft(g)
    mean = real(c[1]) / N
    for m in 1:(N÷2)
        x = 2π * m / N
        d = 3N * sin(x) / (2 + cos(x))
        c[m+1] = abs(d) > 1e-8 * N ? c[m+1] / (im * d) : zero(eltype(c))
    end
    c[1] = 0
    return mean .+ periodic_spline_derivative(FFTW.irfft(c, N)[1:stride:end])
end

"""
    metric_band(equil::PlasmaEquilibrium, ipsi::Int, stride::Int, kmax::Int) -> Matrix{ComplexF64}

Harmonics 0 to `kmax - 1` (rows) of the eight [`make_metric`](@ref) quantities (columns) on radial node `ipsi`, from every `stride`-th
θ knot of `equil` with the θ splines refit through those knots alone, the Jacobian of a directly traced equilibrium included
([`decimated_spline_derivative`](@ref)). With `stride = 1` it is the band `make_metric` keeps.
"""
function metric_band(equil::Equilibrium.PlasmaEquilibrium, ipsi::Int, stride::Int, kmax::Int)
    knots = 1:stride:(length(equil.rzphi_ys)-1)
    n = length(knots)
    fy = [periodic_spline_derivative(f.nodal_derivs.partials[1, ipsi, knots]) for f in (equil.rzphi_rsquared, equil.rzphi_offset, equil.rzphi_nu)]
    jac, jac_psi = (equil.rzphi_jac.nodal_derivs.partials[d, ipsi, 1:(end-1)] for d in 1:2)
    if stride > 1 && equil.ingest isa Equilibrium.DirectIngest
        jac, jac_psi = decimated_spline_derivative(jac, stride), decimated_spline_derivative(jac_psi, stride)
    else
        jac, jac_psi = jac[knots], jac_psi[knots]
    end
    values = zeros(n, 8)
    v = @MMatrix zeros(Float64, 3, 3)
    for (k, j) in enumerate(knots)
        metric_entries!(@view(values[k, 1:6]), v, equil, ipsi, j, fy[1][k], fy[2][k], fy[3][k], jac[k])
        values[k, 7] = jac[k]
        values[k, 8] = jac_psi[k]
    end
    return FFTW.rfft(values, 1)[1:kmax, :] ./ n
end

"""
    theta_convergence(equil::PlasmaEquilibrium, mpert::Int; psimax=Inf) -> (error, order)

Relative error that the `N` poloidal knots of `equil` leave in the [`make_metric`](@ref) harmonics below `mpert`, and the order at which
it falls with `N`, estimated without forming another equilibrium. The knot values of r², the angle offset, ν and the field-line integral do not depend on `N`, only the θ
splines fit through them do, so [`metric_band`](@ref) on every second and every fourth knot is what grids of `N/2` and `N/4` knots would give. The changes
from `N/4` to `N/2` and from `N/2` to `N` give the order p, held between 2 and 4 (the cubic splines' `N^-4` once they resolve the
geometry), and the error at `N` is the second change over 2ᵖ − 1. Each change is measured on the [`probe_surfaces`](@ref), for each
quantity relative to its largest coefficient, over the harmonics the coarser grid holds. Only the knots out to the first at or past `psimax`
are probed, so an equilibrium formed further out than the one it is the choice for does not ask for its sharper outer surfaces.
"""
function theta_convergence(equil::Equilibrium.PlasmaEquilibrium, mpert::Int; psimax::Real=Inf)
    N = length(equil.rzphi_ys) - 1
    k1, k2 = min(mpert, N ÷ 4), min(mpert, N ÷ 8)
    k2 >= 1 || return Inf, 2.0
    d1, d1low, d2, scale = zeros(8), zeros(8), zeros(8), zeros(8)
    npsi = min(searchsortedlast(equil.rzphi_xs, psimax) + 1, length(equil.rzphi_xs))
    for ipsi in probe_surfaces(npsi)
        b1, b2, b4 = metric_band(equil, ipsi, 1, k1), metric_band(equil, ipsi, 2, k1), metric_band(equil, ipsi, 4, k2)
        for q in 1:8
            d1[q] = max(d1[q], maximum(abs, @view(b1[:, q]) .- @view(b2[:, q])))
            d1low[q] = max(d1low[q], maximum(abs, @view(b1[1:k2, q]) .- @view(b2[1:k2, q])))
            d2[q] = max(d2[q], maximum(abs, @view(b2[1:k2, q]) .- @view(b4[:, q])))
            scale[q] = max(scale[q], maximum(abs, @view(b1[:, q])))
        end
    end
    worst = argmax([scale[q] > 0 ? d1[q] / scale[q] : 0.0 for q in 1:8])
    ratio = d1low[worst] > 0 ? d2[worst] / d1low[worst] : 16.0
    order = clamp(log2(ratio), 2.0, 4.0)
    return d1[worst] / scale[worst] / (2^order - 1), order
end

"""
    theta_error_estimate(equil::PlasmaEquilibrium, mpert::Int) -> Float64

The error of [`theta_convergence`](@ref) alone.
"""
theta_error_estimate(equil::Equilibrium.PlasmaEquilibrium, mpert::Int) = first(theta_convergence(equil, mpert))

"""
    theta_target(equil::PlasmaEquilibrium, mpert::Int; psimax=Inf) -> Int

Poloidal knot count for `equil` from one [`theta_convergence`](@ref) estimate: the present count `N` doubled until it reaches
`N (err / tol)^(1/p)` with `tol = config.theta_accuracy` and the measured order p, and at least `4mpert`, capped at `MTHETA_AUTO_MAX`.
Never below `N`; `N` when `theta_accuracy` is 0. Costs milliseconds and forms no equilibrium. `psimax` is the outer flux of the
equilibrium the count is for, when that ends inside `equil`.
"""
function theta_target(equil::Equilibrium.PlasmaEquilibrium, mpert::Int; psimax::Real=Inf)
    N = length(equil.rzphi_ys) - 1
    tol = equil.config.theta_accuracy
    tol > 0 || return N
    err, order = theta_convergence(equil, mpert; psimax)
    need = isfinite(err) ? N * (err / tol)^(1 / order) : 4.0mpert
    target = N
    while target < max(need, 4mpert) && target < MTHETA_AUTO_MAX
        target *= 2
    end
    return min(target, MTHETA_AUTO_MAX)
end

"""
    report_theta_grid(before::PlasmaEquilibrium, after::PlasmaEquilibrium, mpert::Int; psimax=Inf)

Log the poloidal knot count [`theta_target`](@ref) chose and the [`theta_error_estimate`](@ref) on both grids, noting a larger start
when the estimate on the chosen grid is still above `theta_accuracy`, and warn when it is more than `THETA_MISS_FACTOR` times above.
`psimax` is passed to the estimate on `before`, as in [`theta_target`](@ref).
"""
function report_theta_grid(before::Equilibrium.PlasmaEquilibrium, after::Equilibrium.PlasmaEquilibrium, mpert::Int; psimax::Real=Inf)
    N, M = length(before.rzphi_ys) - 1, length(after.rzphi_ys) - 1
    tol = after.config.theta_accuracy
    err = theta_error_estimate(after, mpert)
    advice = M >= MTHETA_AUTO_MAX ? "mtheta is capped there, so lower psihigh or loosen theta_accuracy" : "start from mtheta = $(theta_target(after, mpert)) to reach it"
    @info @sprintf("Automatic θ grid: mtheta %d → %d (metric error estimate %.1e → %.1e)", N, M, first(theta_convergence(before, mpert; psimax)), err) *
          (err > tol ? "; above theta_accuracy, $advice" : "")
    err > THETA_MISS_FACTOR * tol &&
        @warn @sprintf("Automatic θ grid: the metric error estimate %.1e at mtheta = %d is more than %d× theta_accuracy = %.0e; ", err, M, THETA_MISS_FACTOR, tol) * advice
    return nothing
end

"""
    resolve_theta_grid(equil::PlasmaEquilibrium, mpert::Int) -> PlasmaEquilibrium

`equil` re-formed on its own radial nodes at the [`theta_target`](@ref) poloidal knot count, or `equil` itself when that is no larger
or `theta_accuracy` is 0. The configured `mtheta` is then a minimum. For a fixed radial grid; the two-pass grid takes the target in its
second pass instead, so choosing it costs no formation there.

The target extrapolates the measured convergence order, so the estimate on the chosen grid can still sit above `theta_accuracy`;
[`report_theta_grid`](@ref) logs it. Close to a separatrix δW is a small difference of
large terms, so the eigenvalue error can exceed `theta_accuracy` a hundredfold.
"""
function resolve_theta_grid(equil::Equilibrium.PlasmaEquilibrium, mpert::Int)
    target = theta_target(equil, mpert)
    target > length(equil.rzphi_ys) - 1 || return equil
    resolved = Equilibrium.reform(equil, collect(equil.rzphi_xs); mtheta=target)
    report_theta_grid(equil, resolved, mpert)
    return resolved
end
