# Off-surface 2D vacuum field evaluation from Green's representation formula on the plasma boundary:
#   χ(R, Z) = (σ / 4π) ∮ dθ′ [D χ′ - K b′]
# where σ = +1 outside the plasma and -1 inside, normal-flux density b = R |∂_θ x| B·n̂ (outward normal n̂),
# and fields carry e^{i(mθ - nϕ)} so B_φ = -i n χ / R on ϕ = 0.
# Beyond NEAR_GAP node spacings we use periodic trapezoid; below NEAR_GAP we use sinh-graded Gauss on ±NEAR_WINDOW
# intervals + GL8 elsewhere; below _NEAR_ZONE (Utilities.jl) degree-_LINE_ORDER normal-line interpolation anchored at
# the exact surface limit.

"""
    _vacuum_field_operator_2d(inputs; n, compute_Iv=false)

Solve the 2D no-wall boundary integral system for mode `n` and store the surface potentials per unit flux mode `Φ_m`
(`compute_Iv=true` also solves the interior potential).
"""
function _vacuum_field_operator_2d(inputs::VacuumInput; n::Int, compute_Iv::Bool=false)
    n in inputs.n_modes || throw(ArgumentError("n = $n not in inputs.n_modes"))

    mtheta = inputs.mtheta
    mpert = length(inputs.m_modes)
    mlow = inputs.m_modes[1]

    plasma_surf = PlasmaGeometry(inputs)
    wall = WallGeometry(inputs, plasma_surf, nothing)
    ft = FourierTransform(mtheta, mpert, mlow; n, ζ=(-plasma_surf.ν))

    chi_ext = zeros(ComplexF64, mtheta, mpert)
    chi_int = zeros(ComplexF64, compute_Iv ? mtheta : 0, mpert)
    _solve_vacuum_2d!(chi_ext, compute_Iv ? chi_int : nothing, plasma_surf, wall, ft, n)

    # _solve_vacuum_2d! returns -(2π)²χ; rescale to surface potential per unit flux mode Φ_m
    chi_ext ./= -(2π)^2
    chi_int ./= -(2π)^2

    # Normal-flux density b = Σ_m Φ_m e^{i(mθ - nζ)} / (2π)², matching the RHS projected by the solve (χ = chi_ext * Φ)
    flux_basis = Matrix(ft.basis') ./ (2π)^2
    return VacuumFieldOperator([n], 1, plasma_surf, flux_basis, chi_ext, chi_int)
end

"""
    _FieldSource2D

2D plasma boundary with its surface potential `χ` and normal-flux density `b`, pre-evaluated at the boundary nodes
and 8-point Gauss–Legendre panel nodes for repeated target evaluation. Density arrays are stored `num_rhs × mtheta`
(and `num_rhs × 8 × mtheta`) for contiguous column views.
"""
struct _FieldSource2D{C<:PlasmaGeometry}
    curve::C
    region_sign::Float64
    chi_nodes::Matrix{ComplexF64}
    b_nodes::Matrix{ComplexF64}
    chi_interp::TrigInterp
    b_interp::TrigInterp
    gl_points::Matrix{NTuple{4,Float64}}
    gl_chi::Array{ComplexF64,3}
    gl_b::Array{ComplexF64,3}
end

function _FieldSource2D(curve::PlasmaGeometry, region_sign::Real, chi_nodal::AbstractMatrix, b_nodal::AbstractMatrix)
    mtheta = length(curve.x)
    mtheta > 2 * NEAR_WINDOW + 1 || throw(ArgumentError("vacuum fields need mtheta > $(2 * NEAR_WINDOW + 1)"))
    dθ = 2π / mtheta
    num_rhs = size(chi_nodal, 2)

    # Trigonometric interpolants for off-grid evaluation on GL8 panels, sinh nodes, and the foot point
    chi_interp = TrigInterp(chi_nodal)
    b_interp = TrigInterp(b_nodal)

    # Pre-evaluate geometry and densities on the 8-point Gauss–Legendre nodes of every boundary interval
    theta_gl = [(interval + (GL8_X[q] + 1) / 2) * dθ for q in 1:8, interval in 0:(mtheta-1)]
    gl_basis = [cis(m * θ) for m in chi_interp.m_modes, θ in vec(theta_gl)]
    gl_chi = reshape(chi_interp.coeffs * gl_basis, num_rhs, 8, mtheta)
    gl_b = reshape(b_interp.coeffs * gl_basis, num_rhs, 8, mtheta)
    gl_points = curve_point.(Ref(curve), theta_gl)

    return _FieldSource2D(
        curve,
        Float64(region_sign),
        Matrix{ComplexF64}(transpose(chi_nodal)),
        Matrix{ComplexF64}(transpose(b_nodal)),
        chi_interp,
        b_interp,
        gl_points,
        gl_chi,
        gl_b
    )
end

"""
Accumulate `weight * (D χ - K b, ∂_R(…), ∂_Z(…))` for every RHS column into `acc` (`3 × num_rhs`).
"""
@inline function _accumulate_2d_kernel!(acc, weight, kernel_vals, chi_vals, b_vals)
    K, dK_dR, dK_dZ, D, dD_dR, dD_dZ = kernel_vals
    @inbounds for col in axes(acc, 2)
        acc[1, col] += weight * (D * chi_vals[col] - K * b_vals[col])
        acc[2, col] += weight * (dD_dR * chi_vals[col] - dK_dR * b_vals[col])
        acc[3, col] += weight * (dD_dZ * chi_vals[col] - dK_dZ * b_vals[col])
    end
end

"""
    _evaluate_2d_integral!(out, source, R_obs, Z_obs, closest, n, gamma_prefactor, pn_cache, chi_buf, b_buf)

Evaluate `(χ, B_R, B_Z)` into `out` (`3 × num_rhs`) by direct quadrature of Green's representation formula:
periodic trapezoid in the far zone (`|d| ≥ NEAR_GAP * h`), or 8-point Gauss panels outside `±NEAR_WINDOW`
plus sinh-graded Gauss nodes inside `±NEAR_WINDOW` around `closest`.
"""
function _evaluate_2d_integral!(
    out::Matrix{ComplexF64},
    source::_FieldSource2D,
    R_obs::Float64,
    Z_obs::Float64,
    closest,
    n::Int,
    gamma_prefactor::Float64,
    pn_cache::PnQuadEntry,
    chi_buf::Vector{ComplexF64},
    b_buf::Vector{ComplexF64}
)
    fill!(out, 0)
    curve = source.curve
    mtheta = length(curve.x)
    dθ = 2π / mtheta

    if abs(closest.d) ≥ NEAR_GAP * closest.h
        # Far zone: smooth periodic integrand, so the trapezoidal rule on boundary nodes converges exponentially
        weight = source.region_sign * dθ
        @inbounds for j in 1:mtheta
            kernel_vals = green_gradients(R_obs, Z_obs, curve.x[j], curve.z[j], curve.dx_dθ[j], curve.dz_dθ[j], n; gamma_prefactor, pn_cache)
            _accumulate_2d_kernel!(out, weight, kernel_vals, view(source.chi_nodes, :, j), view(source.b_nodes, :, j))
        end
        out ./= 4π
        return out
    end

    # Intermediate zone: 8-point Gauss–Legendre on the panels outside ±NEAR_WINDOW around the closest interval
    nearest_interval = floor(Int, closest.θ / dθ)
    @inbounds for offset in (NEAR_WINDOW+1):(mtheta-NEAR_WINDOW-1)
        panel = mod(nearest_interval + offset, mtheta) + 1
        for q in 1:8
            R_src, Z_src, dR_dθ, dZ_dθ = source.gl_points[q, panel]
            kernel_vals = green_gradients(R_obs, Z_obs, R_src, Z_src, dR_dθ, dZ_dθ, n; gamma_prefactor, pn_cache)
            weight = source.region_sign * GL8_W[q] * dθ / 2
            _accumulate_2d_kernel!(out, weight, kernel_vals, view(source.gl_chi, :, q, panel), view(source.gl_b, :, q, panel))
        end
    end

    # Near window: sinh-graded Gauss on each interval within ±NEAR_WINDOW, split at the closest point.
    # The kernel peak has angular width ε = |d| / |∂_θ x| = |d| dθ / h at the foot point.
    ε = abs(closest.d) * dθ / closest.h
    for interval in (nearest_interval-NEAR_WINDOW):(nearest_interval+NEAR_WINDOW)
        θ_lo = interval * dθ - closest.θ
        θ_hi = (interval + 1) * dθ - closest.θ
        subintervals = θ_lo < 0 < θ_hi ? ((θ_lo, 0.0), (0.0, θ_hi)) : ((θ_lo, θ_hi),)
        for (sub_lo, sub_hi) in subintervals
            for (δθ, sinh_w) in sinh_nodes(ε, sub_lo, sub_hi, NEAR_SINH)
                θ_src = closest.θ + δθ
                R_src, Z_src, dR_dθ, dZ_dθ = curve_point(curve, θ_src)
                kernel_vals = green_gradients(R_obs, Z_obs, R_src, Z_src, dR_dθ, dZ_dθ, n; gamma_prefactor, pn_cache)
                trig_eval!(chi_buf, source.chi_interp, θ_src)
                trig_eval!(b_buf, source.b_interp, θ_src)
                _accumulate_2d_kernel!(out, source.region_sign * sinh_w, kernel_vals, chi_buf, b_buf)
            end
        end
    end

    out ./= 4π
    return out
end

"""
    _surface_limit_2d!(out, source, θ, chi_buf, dchi_buf, b_buf)

Evaluate the exact one-sided boundary limit `(χ, B_R, B_Z)` at angle `θ` into `out` (`3 × num_rhs`).
Uses `B = B_n n̂ + B_t t̂` with `B_n = b / (R |∂_θ x|)`, `B_t = ∂_θ χ / |∂_θ x|`, outward normal
`n̂ = (Z_θ, -R_θ) / |∂_θ x|`, and unit tangent `t̂ = (R_θ, Z_θ) / |∂_θ x|`.
"""
function _surface_limit_2d!(
    out::Matrix{ComplexF64},
    source::_FieldSource2D,
    θ::Float64,
    chi_buf::Vector{ComplexF64},
    dchi_buf::Vector{ComplexF64},
    b_buf::Vector{ComplexF64}
)
    R_foot, _, dR_dθ, dZ_dθ = curve_point(source.curve, θ)
    ds_dθ = hypot(dR_dθ, dZ_dθ)

    trig_eval_with_deriv!(chi_buf, dchi_buf, source.chi_interp, θ)
    trig_eval!(b_buf, source.b_interp, θ)

    inv_R_ds2 = 1 / (R_foot * ds_dθ^2)
    inv_ds2 = 1 / ds_dθ^2
    @inbounds for col in axes(out, 2)
        Bn_scaled = b_buf[col] * inv_R_ds2
        Bt_scaled = dchi_buf[col] * inv_ds2
        out[1, col] = chi_buf[col]
        out[2, col] = Bn_scaled * dZ_dθ + Bt_scaled * dR_dθ
        out[3, col] = -Bn_scaled * dR_dθ + Bt_scaled * dZ_dθ
    end
    return out
end

"""
    _evaluate_2d_target!(out, sample_buf, source, R_obs, Z_obs, closest, n, gamma_prefactor, pn_cache, chi_buf, dchi_buf, b_buf)

Evaluate `(χ, B_R, B_Z)` at target `(R_obs, Z_obs)` into `out` (`3 × num_rhs`). Targets within `_NEAR_ZONE`
node spacings of the boundary use degree-`_LINE_ORDER` Lagrange interpolation along the normal, anchored at the
exact surface limit; all other targets use [`_evaluate_2d_integral!`](@ref) directly.
"""
function _evaluate_2d_target!(
    out::Matrix{ComplexF64},
    sample_buf::Matrix{ComplexF64},
    source::_FieldSource2D,
    R_obs::Float64,
    Z_obs::Float64,
    closest,
    n::Int,
    gamma_prefactor::Float64,
    pn_cache::PnQuadEntry,
    chi_buf::Vector{ComplexF64},
    dchi_buf::Vector{ComplexF64},
    b_buf::Vector{ComplexF64}
)
    if abs(closest.d) ≥ _NEAR_ZONE * closest.h
        return _evaluate_2d_integral!(out, source, R_obs, Z_obs, closest, n, gamma_prefactor, pn_cache, chi_buf, b_buf)
    end

    # Normal-line interpolation on nodes 0, h_step, 2 h_step, ..., _LINE_ORDER * h_step along ±n̂
    step_spacing = _NEAR_ZONE * closest.h
    interp_weights = lagrange_weights(abs(closest.d) / step_spacing, Val(_LINE_ORDER + 1))

    # Node 0: exact one-sided surface limit at the closest foot point
    _surface_limit_2d!(out, source, closest.θ, chi_buf, dchi_buf, b_buf)
    out .*= interp_weights[1]

    # Off-surface nodes evaluated directly by near-zone quadrature
    side = closest.d < 0 ? -1.0 : 1.0
    for step in 1:_LINE_ORDER
        offset = step * step_spacing
        R_sample = closest.R_foot + side * offset * closest.normal_R
        Z_sample = closest.Z_foot + side * offset * closest.normal_Z
        sample_closest = closest_point(source.curve, R_sample, Z_sample)
        _evaluate_2d_integral!(sample_buf, source, R_sample, Z_sample, sample_closest, n, gamma_prefactor, pn_cache, chi_buf, b_buf)
        out .+= interp_weights[step+1] .* sample_buf
    end
    return out
end

"""
    _vacuum_field_2d(ext_source, int_source, n, R, Z; targets=nothing) -> (; χ, B_R, B_Z, B_φ, region)

Evaluate 2D complex harmonics `(χ, B_R, B_Z, B_φ)` on `ϕ = 0` at targets `(R, Z)`, threaded over target chunks.
Each target is classified into plasma interior (`region = 0`) or exterior (`region = 1`) and evaluated against
the corresponding source (zero if that source is `nothing`).
"""
function _vacuum_field_2d(
    ext_source::Union{Nothing,_FieldSource2D},
    int_source::Union{Nothing,_FieldSource2D},
    n::Int,
    R::AbstractArray,
    Z::AbstractArray;
    targets=nothing
)
    n ≥ 1 || throw(ArgumentError("vacuum fields need n ≥ 1"))
    size(R) == size(Z) || throw(DimensionMismatch("R and Z differ in size"))
    all(>(0), R) || throw(ArgumentError("targets need R > 0"))

    ref_source = ext_source === nothing ? int_source : ext_source
    num_rhs = size(ref_source.chi_nodes, 1)
    num_targets = length(R)

    # Precompute n-dependent Green's-function constants once across all targets
    gamma_prefactor = 2 * sqrt(π) * gamma(0.5 - n)
    pn_cache = get_pn_quad_cache(n)

    χ = zeros(ComplexF64, num_targets, num_rhs)
    B_R = zeros(ComplexF64, num_targets, num_rhs)
    B_Z = zeros(ComplexF64, num_targets, num_rhs)
    region = zeros(Int8, num_targets)

    if num_targets > 0
        num_chunks = min(num_targets, Threads.nthreads())
        chunks = collect(Iterators.partition(1:num_targets, cld(num_targets, num_chunks)))
        Utilities.@gpec_threads for chunk in chunks
            # Per-thread scratch buffers for target evaluation
            field_buf = zeros(ComplexF64, 3, num_rhs)
            sample_buf = zeros(ComplexF64, 3, num_rhs)
            chi_buf = zeros(ComplexF64, num_rhs)
            dchi_buf = zeros(ComplexF64, num_rhs)
            b_buf = zeros(ComplexF64, num_rhs)

            for i in chunk
                R_obs = Float64(R[i])
                Z_obs = Float64(Z[i])
                closest = targets === nothing ? closest_point(ref_source.curve, R_obs, Z_obs) : targets[i]

                region_code = closest.d < 0 ? Int8(0) : Int8(1)
                region[i] = region_code
                source = region_code == 0 ? int_source : ext_source
                if source !== nothing
                    _evaluate_2d_target!(field_buf, sample_buf, source, R_obs, Z_obs, closest, n, gamma_prefactor, pn_cache, chi_buf, dchi_buf, b_buf)
                    @inbounds for col in 1:num_rhs
                        χ[i, col] = field_buf[1, col]
                        B_R[i, col] = field_buf[2, col]
                        B_Z[i, col] = field_buf[3, col]
                    end
                end
            end
        end
    end

    B_φ = (-im * n) .* χ ./ vec(R)
    return (; χ, B_R, B_Z, B_φ, region)
end
