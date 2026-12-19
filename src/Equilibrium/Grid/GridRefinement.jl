"""
Radial grid refinement utilities for the two-pass auto ψ grid.

Pass 1 forms the equilibrium on a coarse grid; `refined_psi_grid` then derives a knot
density from the measured nodal data (1D profiles, 2D geometry channels, and optional
kinetic profiles) and equidistributes it, pinning mandatory knots (e.g. rational surfaces)
via `merge_mandatory_nodes`. Pass 2 re-forms the equilibrium on the refined grid through
the `override_psi_nodes` keyword of `PlasmaEquilibrium`.

Knot spacing follows the cubic spline *derivative* error model err(f′) ≈ h³|f''''|/24 ≤ τ·f_scale
(the stability physics consumes spline derivatives), so knot counts scale as psi_accuracy^(-1/3).
The curvature |f''''| comes from three sources:

 1. *Measured* (mid-radius and edge): 5-point divided differences on physical-stride ρ stencils.
 2. *Separatrix model* (edge floor, ψ ≥ 0.9): q ≈ −A·ln(1−ψ) gives geometric packing in log(1−ψ),
    independent of A; applied only when `edge_q_law` finds a diverging edge.
 3. *Axis model* (core, ψ ≤ 0.03): a power law in ψ gives geometric packing in log(ψ). It replaces
    the measurement there, since the smallest surfaces' nodal data is dominated by integration noise.

Measured curvature is taken against ρ = √ψ_N, in which the equilibrium is regular at the axis, and
mapped back to a ψ density through dψ/dρ = 2√ψ_N.
"""

# Cubic spline derivative interpolation error constant: err(f′) ≈ h³|f''''|/24
const CUBIC_DERIV_ERR_CONST = 24.0
# |f''''|/f_scale below max(D4_NOISE_FLOOR, NODE_NOISE_REL/hst⁴) is treated as noise; 1.0 matches
# NODE_NOISE_REL/Δρ⁴ at the coarse Δρ = 0.01 stride so NODE_NOISE_REL/hst⁴ governs tighter stencils.
const D4_NOISE_FLOOR = 1.0
const NODE_NOISE_REL = 1e-8
# Relative span below which a channel is constant/roundoff noise and skipped by curvature refinement
const CHANNEL_FLAT_REL = 1e-12
# Smooth-equilibrium ψ spacing ceiling (~100 intervals at τ = 1e-3 when d⁴/dρ⁴ is small), floored at 2/REFINED_N_CAP
const SMOOTH_H_MAX_REF = 0.01
const SMOOTH_TAU_REF = 1e-3
# Per-quantity target spacing clamp (ψ_N units)
const H_TARGET_MIN = 1e-4
const H_TARGET_MAX = 0.2
# Model-region splits (ψ_N): below CORE the axis model replaces measured curvature; above EDGE the
# separatrix model floors it.
const CORE_MODEL_PSI_MAX = 0.03
const EDGE_MODEL_PSI_MIN = 0.9
# θ-lines subsample stride for the 2D geometry channels
const THETA_STRIDE = 8
# Edge q-law gate.
# Minimum knots in the edge band before a fit is attempted.
const EDGE_FIT_MIN_KNOTS = 4
# Weak backstop against a fit that describes nothing; no absolute r2 separates diverted from limited
# edges, so that discrimination is the r2_log > r2_linear comparison.
const EDGE_FIT_MIN_R2 = 0.5
# Accepted factor between the fitted `A` and the measured local log shear -(1-psi)*q'(psi).
const EDGE_FIT_SHEAR_RATIO = 2.0

# Least-squares slope and coefficient of determination for y = a + b*x.
function _linfit_r2(x::Vector{Float64}, y::Vector{Float64})
    x_bar = sum(x) / length(x)
    y_bar = sum(y) / length(y)
    sxx = sum((x .- x_bar) .^ 2)
    sxx > 0 || return (NaN, NaN, NaN, NaN)
    b = sum((x .- x_bar) .* (y .- y_bar)) / sxx
    ss_res = sum((y .- (y_bar .+ b .* (x .- x_bar))) .^ 2)
    ss_tot = sum((y .- y_bar) .^ 2)
    r2 = ss_tot > 0 ? 1 - ss_res / ss_tot : NaN
    return (b, r2, x_bar, y_bar)
end

"""
    edge_q_law(equil; psi_max, psi_min=EDGE_MODEL_PSI_MIN, min_knots=EDGE_FIT_MIN_KNOTS,
               min_r2=EDGE_FIT_MIN_R2, shear_ratio=EDGE_FIT_SHEAR_RATIO)
        -> nothing | (; A, q_bar, u_bar, n_knots, r2_log, r2_linear)

Least-squares fit of the separatrix edge law `q = q̄ + A·(ln(1−ψ) − ū)` over the equilibrium's
outer knots. It only gates the grid-refinement edge density floor; placing surfaces beyond the grid
is [`separatrix_q_law`](@ref), and geometric X-point detection is [`boundary_saddles`](@ref).

Returns `nothing` when the diverging model does not describe the edge:

  - fewer than `min_knots` knots in the band;
  - `A ≥ 0`, i.e. q not rising toward ψ = 1;
  - `r2_log < min_r2`;
  - `r2_log ≤ r2_linear` (a linear-in-ψ fit does at least as well, as for a limited plasma);
  - the fitted `A` and the measured `-(1−ψ)·q′` differ by more than `shear_ratio`.
"""
function edge_q_law(equil::PlasmaEquilibrium;
    psi_max::Real=Float64(equil.profiles.xs[end]),
    psi_min::Real=EDGE_MODEL_PSI_MIN,
    min_knots::Int=EDGE_FIT_MIN_KNOTS,
    min_r2::Real=EDGE_FIT_MIN_R2,
    shear_ratio::Real=EDGE_FIT_SHEAR_RATIO)
    xs = collect(Float64, equil.profiles.xs)
    band = findall(x -> x >= psi_min && x < psi_max, xs)
    if length(band) < min_knots
        n_tail = max(min_knots, length(xs) ÷ 10)
        band = filter(i -> xs[i] < psi_max, collect(max(1, length(xs) - n_tail + 1):length(xs)))
    end
    length(band) >= min_knots || return nothing

    q = [Float64(equil.profiles.q_spline(xs[i])) for i in band]
    u = [log(1.0 - xs[i]) for i in band]
    all(isfinite, u) && all(isfinite, q) || return nothing

    A, r2_log, u_bar, q_bar = _linfit_r2(u, q)
    _, r2_linear, _, _ = _linfit_r2([xs[i] for i in band], q)
    (isfinite(A) && A < 0) || return nothing            # q must rise toward the edge
    (isfinite(r2_log) && r2_log >= min_r2) || return nothing
    (isfinite(r2_linear) && r2_log > r2_linear) || return nothing

    # The fitted slope is the local logarithmic shear; it must match the profile's -(1-psi)*q'.
    hint = Ref(1)
    A_meas = median([-(1.0 - xs[i]) * Float64(equil.profiles.q_deriv(xs[i]; hint=hint)) for i in band])
    isfinite(A_meas) && A_meas < 0 || return nothing
    ratio = A / A_meas
    (ratio >= inv(shear_ratio) && ratio <= shear_ratio) || return nothing

    return (A=A, q_bar=q_bar, u_bar=u_bar, n_knots=length(band), r2_log=r2_log, r2_linear=r2_linear)
end


# Rational-surface bracket half-width in units of the Δ′ matching stencil dpsi = singfac_min/|n·q′|.
# A knot inside the stencil makes the cubic 3rd derivative jump mid-stencil and Δ′ non-convergent;
# > 1 leaves margin for the pass-1 → pass-2 shift of ψ_s.
const BRACKET_COEF = 4.0
# Global minimum knot spacing ceiling in the interior (0.005 ≤ ψ ≤ 0.995); tapers toward axis and separatrix.
const MIN_KNOT_SPACING = 1.0e-4
const MIN_KNOT_SPACING_EDGE = 1.0e-7
# ~8× below the τ = 1e-3 core/edge log-model spacing dlog = (4τ)^(1/3) ≈ 0.16, joining 1e-4 at min(ψ, 1−ψ) = 0.005.
const MIN_KNOT_SPACING_EDGE_FRAC = 0.02
# Outermost flux at which knots can still follow profiles that vary on the distance to the separatrix: beyond it the
# floor exceeds 0.02·(1−ψ). A diverted equilibrium is not formed past it.
const PSIHIGH_RESOLVED_MAX = 1.0 - MIN_KNOT_SPACING_EDGE / MIN_KNOT_SPACING_EDGE_FRAC

"""
    min_knot_spacing(psi::Real, hmin::Real=MIN_KNOT_SPACING) -> Float64

Minimum knot spacing at normalized flux `psi`: `hmin` in the interior (`0.005 ≤ psi ≤ 0.995`),
tapering linearly with `hmin` as `(hmin / 0.005)·min(psi, 1 - psi)` near the axis and separatrix (floored at `1e-7`).
"""
function min_knot_spacing(psi::Real, hmin::Real=MIN_KNOT_SPACING)
    h = Float64(hmin)
    return min(h, max(MIN_KNOT_SPACING_EDGE, ((h / MIN_KNOT_SPACING) * MIN_KNOT_SPACING_EDGE_FRAC) * min(Float64(psi), 1.0 - Float64(psi))))
end

# Fixed (τ-independent) knot spacing within RATIONAL_RES_RADIUS of each rational surface, so Δ′ gets the
# local resolution it needs at any accuracy target.
const RATIONAL_RES_SPACING = 5.0e-4
const RATIONAL_RES_RADIUS = 5.0e-3
# Cap on the refined pass-2 interval count (density integral is clamped to this).
const REFINED_N_CAP = 1024
# Physical-stride ρ targets (dr_max, edge_frac) for 5-point curvature stencils, canonical core/edge
# log-quadrature subintervals, and pass-1 interval count (pass 2 is grid-invariant above ~256).
const D4_STRIDE_SCALES = ((0.002, 0.2), (0.01, 0.0))
const D4_STRIDE_MIN = 1.0e-6
const CDF_LOG_SUBINTERVALS = 128
# Canonical-grid step across discontinuous zone edges, and smaller dedup/patch-edge tolerance (< CDF_STEP_EPS).
const CDF_STEP_EPS = 1.0e-11
const CDF_DEDUP_EPS = 1.0e-13
const PASS1_INTERVALS = 256

"""
    wants_two_pass(config::EquilibriumConfig) -> Bool

True when the config requests the automatic two-pass grid: `grid_type = "auto"` with `mpsi = 0`
and a positive `psi_accuracy`.
"""
wants_two_pass(config::EquilibriumConfig) =
    config.grid_type == "auto" && config.mpsi == 0 && config.psi_accuracy > 0

# Outer flux an equilibrium is formed to when `psihigh = 1` and the edge is not chosen automatically.
const DEFAULT_PSIHIGH = 0.9995
# Closest the automatic edge comes to ψ = 1, in normalized flux. Closer in, the stability integration at a
# tolerance of 1e-10 was seen to take 1e3–1e5 steps per rational surface.
const AUTO_EDGE_GAP = 1.0e-5
# Normalized flux between ψ = 1 and the nearest X-point above which a plasma is treated as limited. With an X-point
# closer than this, q still rises steeply at the boundary and the stability energy has no limit as the domain end nears it.
const LIMITED_PLASMA_GAP = 0.05

"""
    wants_auto_edge(config::EquilibriumConfig) -> Bool

True when the outer edge is left to the code: `psihigh = 1` (the default) on an `"efit"` equilibrium with the
two-pass auto grid. Pass 1 is then formed to `1 - AUTO_EDGE_GAP` and the stability setup cuts pass 2 back to
where its domain ends. A fixed grid cannot resolve that edge, so it keeps `DEFAULT_PSIHIGH`.
"""
wants_auto_edge(config::EquilibriumConfig) = config.psihigh >= 1.0 && config.eq_type == "efit" && wants_two_pass(config)

"""
    requested_psihigh(config::EquilibriumConfig) -> Float64

Outer flux the first equilibrium is formed to: `config.psihigh` when set below 1, else `1 - AUTO_EDGE_GAP`
with the automatic edge and `DEFAULT_PSIHIGH` without.
"""
requested_psihigh(config::EquilibriumConfig) =
    config.psihigh < 1.0 ? config.psihigh : wants_auto_edge(config) ? 1.0 - AUTO_EDGE_GAP : DEFAULT_PSIHIGH

"""
    truncate_psi_grid(grid, psi_edge; min_spacing=MIN_KNOT_SPACING) -> Vector{Float64}

`grid` cut to end at `psi_edge`, dropping knots closer to it than the local minimum spacing.
"""
function truncate_psi_grid(grid::Vector{Float64}, psi_edge::Real; min_spacing::Float64=MIN_KNOT_SPACING)
    psi_edge = Float64(psi_edge)
    psi_edge < grid[end] || return grid
    kept = filter(<(psi_edge - min_knot_spacing(psi_edge, min_spacing)), grid)
    return push!(kept, psi_edge)
end

"""
    _validate_psi_nodes(psi_nodes, psilow, psihigh) -> Vector{Float64}

Check that an externally supplied ψ node vector is strictly increasing and spans exactly
`psilow` to `psihigh`; errors otherwise.
"""
function _validate_psi_nodes(psi_nodes::Vector{Float64}, psilow::Real, psihigh::Real)
    length(psi_nodes) >= 2 || error("override_psi_nodes must contain at least 2 nodes")
    all(diff(psi_nodes) .> 0) || error("override_psi_nodes must be strictly increasing")
    isapprox(psi_nodes[1], psilow; atol=1e-12) ||
        error("override_psi_nodes[1]=$(psi_nodes[1]) must equal psilow=$psilow")
    isapprox(psi_nodes[end], psihigh; atol=1e-12) ||
        error("override_psi_nodes[end]=$(psi_nodes[end]) must equal psihigh=$psihigh")
    return psi_nodes
end

@inline _step_l(xs, k, dx) = k > 1 ? min(searchsortedlast(xs, xs[k] - dx), k - 1) : 0
@inline _step_r(xs, n, k, dx) = k < n ? max(searchsortedfirst(xs, xs[k] + dx), k + 1) : n + 1

"""
    _fourth_derivative_nodes(xs, ys; dx_max=0.0, edge_frac=0.0) -> (d4, hst)

Estimate `|f''''|` and mean stencil spacing `hst = (x₄ - x₀)/4` by 5-point Newton divided differences
on nodes spaced by at least `min(dx_max, max(D4_STRIDE_MIN, edge_frac*(1 - x)))` (adjacent when `dx_max = 0`).
"""
function _fourth_derivative_nodes(xs::AbstractVector{Float64}, ys::AbstractVector{<:Real}; dx_max::Float64=0.0, edge_frac::Float64=0.0)
    n = length(xs)
    d4 = zeros(Float64, n)
    hst = zeros(Float64, n)
    n < 5 && return d4, hst
    c = Vector{Float64}(undef, 5)
    @inbounds for i in 1:n
        dx = edge_frac > 0.0 ? min(dx_max, max(D4_STRIDE_MIN, edge_frac * (1.0 - xs[i]))) : dx_max
        l1 = _step_l(xs, i, dx)
        l2 = _step_l(xs, l1, dx)
        r1 = _step_r(xs, n, i, dx)
        r2 = _step_r(xs, n, r1, dx)
        idx = if l2 < 1
            p2 = _step_r(xs, n, 1, dx)
            p3 = _step_r(xs, n, p2, dx)
            p4 = _step_r(xs, n, p3, dx)
            p5 = _step_r(xs, n, p4, dx)
            p5 <= n ? (1, p2, p3, p4, p5) : (1, 2, 3, 4, 5)
        elseif r2 > n
            p4 = _step_l(xs, n, dx)
            p3 = _step_l(xs, p4, dx)
            p2 = _step_l(xs, p3, dx)
            p1 = _step_l(xs, p2, dx)
            p1 >= 1 ? (p1, p2, p3, p4, n) : (n - 4, n - 3, n - 2, n - 1, n)
        else
            (l2, l1, i, r1, r2)
        end
        for k in 1:5
            c[k] = Float64(ys[idx[k]])
        end
        for order in 1:4, k in 4:-1:order
            c[k+1] = (c[k+1] - c[k]) / (xs[idx[k+1]] - xs[idx[k+1-order]])
        end
        d4[i] = abs(24.0 * c[5])
        hst[i] = (xs[idx[5]] - xs[idx[1]]) / 4.0
    end
    return d4, hst
end

"""
    _density_from_curvature!(rho, rs, xs, vals, f_scale, tau) -> rho

Accumulate (in place, by max over `D4_STRIDE_SCALES`) the ρ = √ψ_N knot density `1/h` from the h³
derivative error model above `max(D4_NOISE_FLOOR, NODE_NOISE_REL/hst⁴)`, skipping `ψ ≤ CORE_MODEL_PSI_MAX`.
"""
function _density_from_curvature!(rho::Vector{Float64}, rs::Vector{Float64}, xs::Vector{Float64},
    vals::AbstractVector{<:Real}, f_scale::Float64, tau::Float64)
    n = length(rho)
    for (dr_max, edge_frac) in D4_STRIDE_SCALES
        d4, hst = _fourth_derivative_nodes(rs, vals; dx_max=dr_max, edge_frac)
        @inbounds for i in 1:n
            xs[i] <= CORE_MODEL_PSI_MAX && continue
            d4n = d4[i] / f_scale
            d4n < max(D4_NOISE_FLOOR, NODE_NOISE_REL / hst[i]^4) && continue
            jac = 2.0 * rs[i]
            h = clamp((CUBIC_DERIV_ERR_CONST * tau / d4n)^(1 / 3), min_knot_spacing(xs[i], H_TARGET_MIN) / jac, H_TARGET_MAX / jac)
            rho[i] = max(rho[i], 1.0 / h)
        end
    end
    return rho
end

# Scale a channel for normalized curvature, returning 0.0 to skip exact-zero or flat/roundoff channels.
function _channel_scale(vals; kind::Symbol=:general, b_ref2::Float64=0.0)
    lo, hi = extrema(vals)
    raw = max(abs(lo), abs(hi))
    span = hi - lo
    if kind === :angle
        # Skip roundoff/constant angles (e.g. PEST ν) without diluting real O(0.08)-turn shaping to 1.0
        (raw == 0.0 || span <= CHANNEL_FLAT_REL * max(raw, 1.0)) && return 0.0
        return raw
    elseif kind === :pressure
        scale = max(raw, 1e-6 * b_ref2)
        span <= CHANNEL_FLAT_REL * scale && return 0.0
        return scale
    else
        (raw == 0.0 || span <= CHANNEL_FLAT_REL * raw) && return 0.0
        return raw
    end
end

"""
    _knot_density(equil::PlasmaEquilibrium; tau, kin=nothing, mandatory=Float64[]) -> (xs, rho)

Knot density ρ(ψ) on a canonical quadrature grid `xs` (pass-1 nodes augmented with geometric
core/edge subintervals and rational-surface patch edges so trapezoid integration is pass-1 invariant).
"""
function _knot_density(equil::PlasmaEquilibrium; tau::Float64, kin::Union{Nothing,KineticProfileSplines}=nothing, mandatory::Vector{Float64}=Float64[])
    xs = equil.profiles.xs
    n = length(xs)
    # Curvature is measured against ρ = √ψ (regular at the axis) and converted to a ψ density at the end.
    rs = sqrt.(xs)
    rho_r = zeros(Float64, n)
    b_ref2 = (maximum(abs, equil.profiles.F_spline.y) / (2π * max(equil.ro, 1e-6)))^2

    # 1D profiles
    for (spl, kind) in ((equil.profiles.F_spline, :general), (equil.profiles.P_spline, :pressure),
        (equil.profiles.dVdpsi_spline, :general), (equil.profiles.q_spline, :general))
        vals = spl.y
        f_scale = _channel_scale(vals; kind, b_ref2)
        f_scale == 0.0 && continue
        _density_from_curvature!(rho_r, rs, xs, vals, f_scale, tau)
    end

    # 2D geometry channels: per-θ-line curvature along ρ, max over θ, plane-wide scale
    for (interp, kind) in ((equil.rzphi_rsquared, :general), (equil.rzphi_offset, :angle),
        (equil.rzphi_nu, :angle), (equil.rzphi_jac, :general))
        vals2d = @view interp.nodal_derivs.partials[1, :, :]
        f_scale = _channel_scale(vals2d; kind, b_ref2)
        f_scale == 0.0 && continue
        for itheta in 1:THETA_STRIDE:size(vals2d, 2)
            _density_from_curvature!(rho_r, rs, xs, @view(vals2d[:, itheta]), f_scale, tau)
        end
    end

    # Kinetic profiles on their own grid, rebroadcast onto xs
    if kin !== nothing
        rs_kin = sqrt.(kin.xs)
        rho_kin = zeros(Float64, length(kin.xs))
        for spl in (kin.ni_spline, kin.ne_spline, kin.Ti_spline, kin.Te_spline, kin.omegaE_spline)
            vals = spl.y
            f_scale = _channel_scale(vals)
            f_scale == 0.0 && continue
            _density_from_curvature!(rho_kin, rs_kin, kin.xs, vals, f_scale, tau)
        end
        kin_vals = linear_interp(rs_kin, rho_kin; extrap=ClampExtrap()).(rs)
        @inbounds for i in 1:n
            (rs_kin[1] <= rs[i] <= rs_kin[end]) || continue
            rho_r[i] = max(rho_r[i], kin_vals[i])
        end
    end

    # Convert the ρ-space density to ψ space: ρ_ψ(ψ) = ρ_ρ(ρ)·dρ/dψ = ρ_ρ/(2√ψ)
    rho = [rs[i] > 0.0 ? rho_r[i] / (2.0 * rs[i]) : 0.0 for i in 1:n]

    # Running max over ±1 node
    rho_s = copy(rho)
    @inbounds for i in 1:n
        i > 1 && (rho_s[i] = max(rho_s[i], rho[i-1]))
        i < n && (rho_s[i] = max(rho_s[i], rho[i+1]))
    end

    # Canonical quadrature grid resolving core/edge log models and rational patch edges independently of pass 1
    lo, hi = xs[1], xs[end]
    edge_diverges = edge_q_law(equil) !== nothing
    pts = copy(xs)
    if lo > 0.0 && lo < CORE_MODEL_PSI_MAX
        c_hi = min(hi, CORE_MODEL_PSI_MAX)
        append!(pts, (lo * (c_hi / lo)^(j / CDF_LOG_SUBINTERVALS) for j in 1:CDF_LOG_SUBINTERVALS))
        c_hi + CDF_STEP_EPS < hi && push!(pts, c_hi + CDF_STEP_EPS)
    end
    if edge_diverges && hi < 1.0 && hi > EDGE_MODEL_PSI_MIN
        e_lo = max(lo, EDGE_MODEL_PSI_MIN)
        e_lo - CDF_STEP_EPS > lo && push!(pts, e_lo - CDF_STEP_EPS)
        append!(pts, (1.0 - (1.0 - e_lo) * ((1.0 - hi) / (1.0 - e_lo))^(j / CDF_LOG_SUBINTERVALS) for j in 0:(CDF_LOG_SUBINTERVALS-1)))
    end
    for m in mandatory
        lo < m < hi || continue
        l, r = clamp(m - RATIONAL_RES_RADIUS, lo, hi), clamp(m + RATIONAL_RES_RADIUS, lo, hi)
        push!(pts, max(lo, l - CDF_STEP_EPS), l, r, min(hi, r + CDF_STEP_EPS))
    end
    sort!(pts)
    xq = Float64[pts[1]]
    @inbounds for j in 2:length(pts)
        pts[j] - xq[end] > CDF_DEDUP_EPS && push!(xq, pts[j])
    end
    xq[end] = hi
    rho_s = linear_interp(xs, rho_s; extrap=ClampExtrap()).(xq)
    xs = xq

    # Model regions: geometric core (replaces measurement) and geometric edge floor.
    dlog = (4.0 * tau)^(1 / 3)
    h_max = clamp(SMOOTH_H_MAX_REF * (tau / SMOOTH_TAU_REF)^(1 / 3), 2.0 / REFINED_N_CAP, H_TARGET_MAX)
    @inbounds for i in eachindex(xs)
        if xs[i] <= CORE_MODEL_PSI_MAX
            rho_s[i] = 1.0 / (dlog * xs[i])
        elseif edge_diverges && xs[i] >= EDGE_MODEL_PSI_MIN
            rho_s[i] = max(rho_s[i], 1.0 / (dlog * max(1.0 - xs[i], MIN_KNOT_SPACING_EDGE)))
        end
        rho_s[i] = max(rho_s[i], 1.0 / h_max)
    end

    return xs, rho_s
end

"""
    _equidistribute(xs, rho, N) -> Vector{Float64}

Place N+1 nodes from `xs[1]` to `xs[end]` by equidistributing the density integral M(ψ) = ∫ρ dψ
(trapezoid, piecewise-linear inversion). Requires ρ > 0 everywhere.
"""
function _equidistribute(xs::Vector{Float64}, rho::Vector{Float64}, N::Int)
    all(>(0), rho) || error("_equidistribute requires strictly positive density")
    n = length(xs)
    M = zeros(Float64, n)
    @inbounds for i in 2:n
        M[i] = M[i-1] + 0.5 * (rho[i] + rho[i-1]) * (xs[i] - xs[i-1])
    end
    nodes = Vector{Float64}(undef, N + 1)
    nodes[1] = xs[1]
    nodes[end] = xs[end]
    k = 2
    @inbounds for j in 1:(N-1)
        target = M[end] * j / N
        while M[k] < target
            k += 1
        end
        frac = (target - M[k-1]) / (M[k] - M[k-1])
        nodes[j+1] = xs[k-1] + frac * (xs[k] - xs[k-1])
    end
    return nodes
end

"""
    merge_mandatory_nodes(grid, mandatory; delta_frac=0.25, collapse_atol=1e-7) -> Vector{Float64}

Insert mandatory knots into a base grid without moving them: non-mandatory nodes within
δ_min = `delta_frac` × (containing base-grid interval) of a mandatory node are dropped. Endpoints
always win, so mandatory nodes outside the open span or within δ_min of an endpoint are discarded.
Mandatory nodes within `collapse_atol` of an earlier one are treated as duplicates and collapsed.
"""
function merge_mandatory_nodes(grid::Vector{Float64}, mandatory::Vector{Float64}; delta_frac::Float64=0.25, collapse_atol::Float64=1e-7)
    isempty(mandatory) && return copy(grid)
    lo, hi = grid[1], grid[end]
    mand = sort(unique(mandatory))

    # Local base spacing of the interval containing x (from the original base grid)
    base_h = function (x)
        k = clamp(searchsortedlast(grid, x), 1, length(grid) - 1)
        return grid[k+1] - grid[k]
    end

    kept = Tuple{Float64,Bool}[(g, false) for g in grid]  # (value, is_mandatory)
    last_mand = -Inf
    for m in mand
        (lo < m < hi) || continue
        δ = delta_frac * base_h(m)
        (m - lo < δ || hi - m < δ) && continue
        if m - last_mand < collapse_atol
            @debug "merge_mandatory_nodes: collapsing mandatory node ψ=$m onto ψ=$last_mand (spacing < collapse_atol)"
            continue
        end
        # Snap: drop non-mandatory, non-endpoint nodes within δ of the mandatory node
        filter!(t -> t[2] || t[1] == lo || t[1] == hi || abs(t[1] - m) >= δ, kept)
        push!(kept, (m, true))
        last_mand = m
    end
    sort!(kept; by=first)

    merged = [t[1] for t in kept]
    all(diff(merged) .> 0) || error("merge_mandatory_nodes produced a non-increasing grid")
    return merged
end

"""
    enforce_min_spacing(grid, hmin=MIN_KNOT_SPACING) -> Vector{Float64}

Drop interior nodes closer than `min_knot_spacing(ψ, hmin)` (interior ceiling `hmin`, tapering
near axis and separatrix), preserving both endpoints. Guards against noise-level packing, e.g.
the edge of a `core_edge_packed`/`pow1` grid at high mpsi.
"""
function enforce_min_spacing(grid::Vector{Float64}, hmin::Float64=MIN_KNOT_SPACING)
    n = length(grid)
    (n < 3 || hmin <= 0) && return copy(grid)
    kept = Float64[grid[1]]
    for i in 2:(n-1)
        h_loc = min_knot_spacing(0.5 * (grid[i] + kept[end]), hmin)
        grid[i] - kept[end] >= h_loc && push!(kept, grid[i])
    end
    # Keep the far endpoint; if the last retained interior node crowds it, drop that node instead.
    if length(kept) > 1
        h_end = min_knot_spacing(0.5 * (grid[n] + kept[end]), hmin)
        grid[n] - kept[end] < h_end && pop!(kept)
    end
    push!(kept, grid[n])
    return kept
end

"""
    bracket_mandatory_nodes(grid, centers, min_half_widths, min_spacing; collapse_atol=1e-7) -> Vector{Float64}

Center each rational `centers[i]` inside a single clean spline interval by replacing the knots
straddling it with a symmetric pair at `centers[i] ± w`, so the cubic 3rd derivative the Δ′
extraction samples does not jump mid-stencil. `w` is the larger of `min_half_widths[i]` (the
Δ′-stencil floor) and half the local grid spacing, capped at half the distance to neighboring centers
(and, for the stencil part, to the nearer domain edge). Knots within `w` of the center or within
`min_knot_spacing(c, min_spacing)` of a new bracket knot are dropped; endpoints always win. Warns
when a cap cuts a bracket below its stencil floor, since Δ′ there is less accurate.
"""
function bracket_mandatory_nodes(grid::Vector{Float64}, centers::Vector{Float64}, min_half_widths::Vector{Float64}, min_spacing::Float64; collapse_atol::Float64=1e-7)
    isempty(centers) && return copy(grid)
    length(centers) == length(min_half_widths) || error("bracket_mandatory_nodes: centers and min_half_widths length mismatch")
    lo, hi = grid[1], grid[end]
    # In-domain centers in increasing order; centers closer than collapse_atol share one bracket.
    cs, hws = Float64[], Float64[]
    for idx in sortperm(centers)
        c = centers[idx]
        (lo < c < hi) || continue
        (isempty(cs) || c - cs[end] >= collapse_atol) || continue
        push!(cs, c)
        push!(hws, min_half_widths[idx])
    end
    kept = Tuple{Float64,Bool}[(g, false) for g in grid]  # (value, is_bracket_knot)
    capped = Tuple{Float64,Float64,Float64}[]  # (center, capped half-width, stencil floor)
    for (i, c) in enumerate(cs)
        k = clamp(searchsortedlast(grid, c), 1, length(grid) - 1)
        cap_nb = 0.5 * min(i > 1 ? c - cs[i-1] : Inf, i < length(cs) ? cs[i+1] - c : Inf)
        cap_edge = 0.5 * min(c - lo, hi - c)
        # Stencil floor capped by neighbors and edges; blend to half the local spacing capped by neighbors only.
        w = max(min(hws[i], cap_nb, cap_edge), min(0.5 * (grid[k+1] - grid[k]), cap_nb))
        w < hws[i] && push!(capped, (c, w, hws[i]))
        left, right = c - w, c + w
        ms_c = min_knot_spacing(c, min_spacing)
        # Drop non-bracket, non-endpoint knots inside the zone or crowding a new bracket knot.
        filter!(kept) do t
            t[2] || t[1] == lo || t[1] == hi ||
                !(left < t[1] < right || abs(t[1] - left) < ms_c || abs(t[1] - right) < ms_c)
        end
        left > lo && push!(kept, (left, true))
        right < hi && push!(kept, (right, true))
    end
    isempty(capped) || @warn "$(length(capped)) rational surface(s) have grid bracket half-widths capped below their Δ′ stencil " *
          "(neighboring surface or domain edge too close, or a near-tangent surface with q′ ≈ 0); Δ′ there is less accurate. " *
          "(ψ, half-width, stencil): $(join(capped, ", "))"
    sort!(kept; by=first)
    merged = Float64[]
    for (v, _) in kept
        (isempty(merged) || v - merged[end] > collapse_atol) && push!(merged, v)
    end
    all(diff(merged) .> 0) || error("bracket_mandatory_nodes produced a non-increasing grid")
    return merged
end

"""
    refined_psi_grid(equil::PlasmaEquilibrium; tau, kin=nothing, mandatory=Float64[], pinned=Float64[],
                     singfac_min=5e-4, n_min=1, bracket_coef=BRACKET_COEF,
                     min_spacing=MIN_KNOT_SPACING, N_cap=REFINED_N_CAP) -> Vector{Float64}

Build the refined pass-2 ψ grid from a formed pass-1 equilibrium: knot density, equidistribution,
`enforce_min_spacing`, then `bracket_mandatory_nodes` around rational surfaces.

## Arguments

  - `tau` - target interpolation accuracy (`psi_accuracy`)
  - `kin` - optional kinetic profiles whose gradients attract knots
  - `mandatory` - rational-surface ψ values to bracket (never knotted on)
  - `pinned` - ψ values inserted as plain knots without a cleared zone
  - `singfac_min`, `n_min` - set each surface's half-stencil `dpsi = singfac_min/(n_min·|q′|)`; the
    bracket half-width is `bracket_coef·dpsi`, floored at `min_knot_spacing(m, min_spacing)`
"""
function refined_psi_grid(equil::PlasmaEquilibrium;
    tau::Float64,
    kin::Union{Nothing,KineticProfileSplines}=nothing,
    mandatory::Vector{Float64}=Float64[],
    pinned::Vector{Float64}=Float64[],
    singfac_min::Float64=5e-4,
    n_min::Int=1,
    bracket_coef::Float64=BRACKET_COEF,
    min_spacing::Float64=MIN_KNOT_SPACING,
    N_cap::Int=REFINED_N_CAP)
    xs, rho = _knot_density(equil; tau, kin, mandatory)
    # Fixed fine patch around each rational surface (see RATIONAL_RES_SPACING).
    if !isempty(mandatory)
        @inbounds for m in mandatory
            h_rat = max(RATIONAL_RES_SPACING, min_knot_spacing(m, min_spacing))
            for i in eachindex(xs)
                abs(xs[i] - m) <= RATIONAL_RES_RADIUS + CDF_DEDUP_EPS && (rho[i] = max(rho[i], 1.0 / h_rat))
            end
        end
    end
    M_total = sum(0.5 * (rho[i] + rho[i-1]) * (xs[i] - xs[i-1]) for i in 2:length(xs))
    N = clamp(ceil(Int, M_total), 32, N_cap)
    N == N_cap && M_total > N_cap &&
        @warn "refined_psi_grid: knot count capped at $N_cap (density integral wants $(ceil(Int, M_total))); psi_accuracy=$tau may not be attainable"
    grid = enforce_min_spacing(_equidistribute(xs, rho, N), min_spacing)
    # Pinned knots go in before bracketing so a rational's bracket wins where the two overlap.
    grid = isempty(pinned) ? grid : merge_mandatory_nodes(grid, pinned)
    isempty(mandatory) && return grid
    min_half_widths = [max(bracket_coef * singfac_min / (n_min * abs(equil.profiles.q_deriv(m))), min_knot_spacing(m, min_spacing)) for m in mandatory]
    return bracket_mandatory_nodes(grid, mandatory, min_half_widths, min_spacing)
end

"""
    implied_knot_count(equil::PlasmaEquilibrium; tau, kin=nothing) -> Int

Knot count the density model implies for a formed equilibrium; a post-refinement diagnostic that
flags a pass-1 grid that under- or over-sampled a feature.
"""
function implied_knot_count(equil::PlasmaEquilibrium; tau::Float64, kin::Union{Nothing,KineticProfileSplines}=nothing)
    xs, rho = _knot_density(equil; tau, kin)
    return ceil(Int, sum(0.5 * (rho[i] + rho[i-1]) * (xs[i] - xs[i-1]) for i in 2:length(xs)))
end
