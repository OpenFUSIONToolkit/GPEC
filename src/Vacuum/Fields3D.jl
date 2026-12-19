# Off-surface 3D vacuum field evaluation from Green's representation formula on the full-torus plasma boundary:
#   χ(x) = (σ / 4π) ∮ dθ dζ [χ_s (x - y)·N_out / |x - y|³ - b / |x - y|]
# where σ = +1 outside the plasma and -1 inside, and b = B·N_out is the normal-flux density for outward normal N_out = -N_inward.
# Each toroidal residue class k = mod(n, nfp) is Bloch-periodic with phase ω^{kd} (ω = exp(-2πi/nfp)) across field
# periods d = 0:(nfp - 1), so grids only evaluate unique planes modulo one field period.

"""
    _vacuum_field_operator_3d(inputs; compute_Iv=false)

Solve the 3D no-wall boundary integral system across all modes in `inputs.n_modes` via [`_solve_vacuum_3d!`](@ref)
and store the field-period-0 surface potentials per unit flux mode `Φ_mn` (`compute_Iv=true` also solves the interior
potential).
"""
function _vacuum_field_operator_3d(inputs::VacuumInput; compute_Iv::Bool=false)
    full = expand_field_periods(inputs)
    plasma_surf = PlasmaGeometry3D(full)
    wall = WallGeometry3D(full, plasma_surf, nothing)

    num_points_per_fp = inputs.mtheta * inputs.nzeta
    plasma_surf.mtheta * plasma_surf.nzeta == num_points_per_fp * inputs.nfp ||
        throw(ArgumentError("full-torus grid is not nfp field periods"))
    num_modes = length(inputs.m_modes) * length(inputs.n_modes)

    chi_ext = zeros(ComplexF64, num_points_per_fp, num_modes)
    chi_int = zeros(ComplexF64, compute_Iv ? num_points_per_fp : 0, num_modes)

    _solve_vacuum_3d!(inputs, plasma_surf, wall; compute_Iv) do mode_cols, partner, blocks
        sides = compute_Iv ? ((chi_ext, :ext), (chi_int, :int)) : ((chi_ext, :ext),)
        for (chi_mat, side_key) in sides
            chi_cols = fill!(view(chi_mat, :, mode_cols), 0)
            # Map each symmetry block back to grid points (χ = U · y), undo conjugation for partner classes,
            # and divide by -(2π)² to match the 2D surface-potential normalization
            for block in blocks
                add_grid_solution!(chi_cols, getfield(block, side_key), block.sym_basis, block.b)
            end
            partner && conj!(chi_cols)
            chi_cols ./= -(2π)^2
        end
    end

    fourier_basis = compute_fourier_coefficients(inputs.mtheta, inputs.m_modes, inputs.nzeta * inputs.nfp, inputs.n_modes; nfp=inputs.nfp)
    flux_basis = Matrix(fourier_basis') ./ (2π)^2
    return VacuumFieldOperator(inputs.n_modes, inputs.nfp, plasma_surf, flux_basis, chi_ext, chi_int)
end

"""
    _FieldSource3D

Full-torus 3D plasma boundary and surface potential `χ` and normal-flux density `b` for off-surface field evaluation, together with
the 2× trigonometrically upsampled densities used by the near-field polar patch (`SourceQuadrature`). Density
arrays are stored transposed (`num_total_cols × num_points`) for contiguous column views; `classes` lists the
toroidal residue classes `k = mod(n, nfp)` packed into the columns.
"""
struct _FieldSource3D{Q<:SourceQuadrature}
    quad::Q
    region_sign::Float64
    chi_nodes::Matrix{ComplexF64}
    b_nodes::Matrix{ComplexF64}
    chi_up::Matrix{ComplexF64}
    b_up::Matrix{ComplexF64}
    classes::Vector{Int}
    nfp::Int
end

function _FieldSource3D(
    surf::PlasmaGeometry3D,
    region_sign::Real,
    chi_nodal::AbstractMatrix,
    b_nodal::AbstractMatrix,
    classes::Vector{Int}=[0],
    nfp::Int=1
)
    (; mtheta, nzeta) = surf
    patch_rad, rad_dim, interp_order = singular_quadrature_params(mtheta, nzeta ÷ nfp, nfp)
    quad = SourceQuadrature(surf, [1.0], patch_rad, rad_dim, interp_order)

    # Upsample densities 2× in θ and ζ to match the upsampled geometry in `quad.points_up`
    Uθ = trig_interp_matrix(mtheta, 2 * mtheta)
    Uζ = trig_interp_matrix(nzeta, 2 * nzeta)
    chi_up = Matrix{ComplexF64}(transpose(trig_upsample(chi_nodal, Uθ, Uζ, mtheta, nzeta)))
    b_up = Matrix{ComplexF64}(transpose(trig_upsample(b_nodal, Uθ, Uζ, mtheta, nzeta)))

    return _FieldSource3D(
        quad,
        Float64(region_sign),
        Matrix{ComplexF64}(transpose(chi_nodal)),
        Matrix{ComplexF64}(transpose(b_nodal)),
        chi_up,
        b_up,
        classes,
        nfp
    )
end

function _FieldSource3D(op::VacuumFieldOperator{PlasmaGeometry3D}, flux_mat::AbstractMatrix, interior::Bool=false)
    (; n_modes, nfp, plasma, flux_basis) = op
    chi_op = interior ? op.chi_int : op.chi_ext
    interior && isempty(chi_op) && throw(ArgumentError("interior field needs compute_Iv=true"))
    size(flux_mat, 1) == size(flux_basis, 2) || throw(DimensionMismatch("flux needs $(size(flux_basis, 2)) rows"))

    num_points_per_fp = size(flux_basis, 1)
    num_rhs = size(flux_mat, 2)
    mpert = size(flux_basis, 2) ÷ length(n_modes)
    classes = unique(mod.(n_modes, nfp))

    # Build full-torus densities by residue class so each class can be Bloch-rotated independently across field periods
    chi_full = zeros(ComplexF64, num_points_per_fp * nfp, length(classes) * num_rhs)
    b_full = zeros(ComplexF64, num_points_per_fp * nfp, length(classes) * num_rhs)

    for (class_idx, residue_k) in enumerate(classes)
        mode_cols = [m_idx + (n_idx - 1) * mpert for (n_idx, n) in enumerate(n_modes) if mod(n, nfp) == residue_k for m_idx in 1:mpert]
        chi_fp0 = chi_op[:, mode_cols] * flux_mat[mode_cols, :]
        b_fp0 = flux_basis[:, mode_cols] * flux_mat[mode_cols, :]

        col_range = ((class_idx-1)*num_rhs+1):(class_idx*num_rhs)
        for period_idx in 0:(nfp-1)
            row_range = (period_idx*num_points_per_fp+1):((period_idx+1)*num_points_per_fp)
            bloch_phase = cis(-2π * residue_k * period_idx / nfp)
            chi_full[row_range, col_range] .= bloch_phase .* chi_fp0
            b_full[row_range, col_range] .= bloch_phase .* b_fp0
        end
    end

    return _FieldSource3D(plasma, interior ? -1 : 1, chi_full, b_full, classes, nfp)
end

"""
Accumulate `weight * (χ D + b S, ∇(…))` at observer `x_obs` from source `y_src` with stored inward normal
`inward_normal`, where `S = 1 / ρ` and `D = (x_obs - y_src) · inward_normal / ρ³`. Returns `weight * D`
(contribution to the solid angle).
"""
@inline function _accumulate_3d_kernel!(
    acc::Matrix{ComplexF64},
    x_obs::SVector{3,Float64},
    y_src::SVector{3,Float64},
    inward_normal::SVector{3,Float64},
    weight::Float64,
    chi_vals,
    b_vals
)
    S, grad_S, D, grad_D = laplace_kernel_gradients(x_obs, y_src, inward_normal)
    @inbounds for col in axes(acc, 2)
        chi_c = chi_vals[col]
        b_c = b_vals[col]
        acc[1, col] += weight * (chi_c * D + b_c * S)
        acc[2, col] += weight * (chi_c * grad_D[1] + b_c * grad_S[1])
        acc[3, col] += weight * (chi_c * grad_D[2] + b_c * grad_S[2])
        acc[4, col] += weight * (chi_c * grad_D[3] + b_c * grad_S[3])
    end
    return weight * D
end

"""
Interpolate every column of the 2× upsampled density array `density_up` onto the `N × N` Lagrange stencil
`(corner_u, corner_v, weights_u, weights_v)` of the patch centred on collocation node `(i_center, j_center)`.
"""
function _interp_upsampled_patch!(
    out::Vector{ComplexF64},
    density_up::Matrix{ComplexF64},
    source::_FieldSource3D,
    i_center::Int,
    j_center::Int,
    corner_u::Int,
    weights_u::SVector{N,Float64},
    corner_v::Int,
    weights_v::SVector{N,Float64}
) where {N}
    mtheta_up = 2 * source.quad.source.mtheta
    nzeta_up = 2 * source.quad.source.nzeta
    patch_rad_up = 2 * source.quad.patch_rad

    fill!(out, 0)
    @inbounds for b in 1:N, a in 1:N
        idx_u = periodic_wrap(2 * i_center - 1 - patch_rad_up + corner_u + a - 1, mtheta_up)
        idx_v = periodic_wrap(2 * j_center - 1 - patch_rad_up + corner_v + b - 1, nzeta_up)
        node_idx = idx_u + mtheta_up * (idx_v - 1)
        stencil_w = weights_u[a] * weights_v[b]
        for col in eachindex(out)
            out[col] += stencil_w * density_up[col, node_idx]
        end
    end
    return out
end

"""
    _evaluate_3d_integral!(out, source, patch, x_obs, closest, chi_buf, b_buf) -> Float64

Evaluate `(χ, ∇χ)` into `out` (`4 × num_total_cols`) using the full-torus periodic trapezoidal rule, plus the
sinh-graded polar patch correction around `closest` when `closest !== nothing`. Returns the trapezoidal solid angle
`Σ w · D` (`4π` inside the plasma, `0` outside).
"""
function _evaluate_3d_integral!(
    out::Matrix{ComplexF64},
    source::_FieldSource3D,
    patch::Matrix{SurfacePoint},
    x_obs::SVector{3,Float64},
    closest,
    chi_buf::Vector{ComplexF64},
    b_buf::Vector{ComplexF64}
)
    fill!(out, 0)
    quad = source.quad
    mtheta = quad.source.mtheta
    nzeta = quad.source.nzeta
    normal_orient = quad.source.normal_orient
    dθdζ = 4π^2 / (mtheta * nzeta)

    # Full-torus trapezoidal rule over all collocation nodes; also accumulates the solid angle
    solid_angle = 0.0
    @inbounds for node_idx in axes(source.chi_nodes, 2)
        solid_angle += _accumulate_3d_kernel!(
            out,
            x_obs,
            quad.points[node_idx],
            quad.normals[node_idx],
            dθdζ,
            view(source.chi_nodes, :, node_idx),
            view(source.b_nodes, :, node_idx)
        )
    end

    if closest !== nothing
        patch_rad = quad.patch_rad
        patch_dim = 2 * patch_rad + 1
        up_dim = size(patch, 1)

        # Near-field polar correction centred at (closest.U, closest.V) with radial nodes sinh-graded to d
        radial_width = closest.d / (patch_rad * min(closest.hθ, closest.hζ))
        radial_nodes = sinh_nodes(radial_width, 0.0, 1.0, quad.cross_radial_rule)
        foreach_polar_node(patch, closest.U, closest.V, radial_nodes, patch_rad, quad.ANG_DIM, quad.cross_order) do surf_pt, corner_u, corner_v, weights_u, weights_v, polar_w
            _interp_upsampled_patch!(chi_buf, source.chi_up, source, closest.i, closest.j, corner_u, weights_u, corner_v, weights_v)
            _interp_upsampled_patch!(b_buf, source.b_up, source, closest.i, closest.j, corner_u, weights_u, corner_v, weights_v)
            inward_normal = normal_orient * cross(surf_pt.rθ, surf_pt.rζ)
            _accumulate_3d_kernel!(out, x_obs, surf_pt.r, inward_normal, polar_w * dθdζ, chi_buf, b_buf)
        end

        # Subtract the trapezoidal sum under the partition of unity centred at (closest.U, closest.V)
        offset_center_u = (closest.U - (up_dim - 1) / 2) / 2
        offset_center_v = (closest.V - (up_dim - 1) / 2) / 2
        @inbounds for offset_ζ in (-patch_rad-1):(patch_rad+1), offset_θ in (-patch_rad-1):(patch_rad+1)
            pou_weight = patch_pou(hypot(offset_θ - offset_center_u, offset_ζ - offset_center_v) / patch_rad, patch_dim)
            pou_weight == 0 && continue
            node_idx = periodic_wrap(closest.i + offset_θ, mtheta) + mtheta * (periodic_wrap(closest.j + offset_ζ, nzeta) - 1)
            _accumulate_3d_kernel!(
                out,
                x_obs,
                quad.points[node_idx],
                quad.normals[node_idx],
                -pou_weight * dθdζ,
                view(source.chi_nodes, :, node_idx),
                view(source.b_nodes, :, node_idx)
            )
        end
    end

    # Stored normals point inward (out of the vacuum), introducing a minus sign relative to outward Green's formula
    out ./= (-4π * source.region_sign)
    return solid_angle
end

"""
    _surface_limit_3d!(out, source, patch, closest, chi_buf, b_buf, dchi_dθ_buf, dchi_dζ_buf)

Evaluate the exact one-sided surface limit `(χ, ∇χ)` at `closest` into `out` (`4 × num_total_cols`):
`B = (b / |N|) n̂_out + ∂_θ χ ∇θ + ∂_ζ χ ∇ζ`.
"""
function _surface_limit_3d!(
    out::Matrix{ComplexF64},
    source::_FieldSource3D,
    patch::Matrix{SurfacePoint},
    closest,
    chi_buf::Vector{ComplexF64},
    b_buf::Vector{ComplexF64},
    dchi_dθ_buf::Vector{ComplexF64},
    dchi_dζ_buf::Vector{ComplexF64}
)
    interp_order = source.quad.cross_order
    surf_pt, corner_u, corner_v, weights_u, weights_v = interpolate_patch(patch, closest.U, closest.V, interp_order)
    dweights_u = lagrange_derivative_weights(closest.U - corner_u, interp_order)
    dweights_v = lagrange_derivative_weights(closest.V - corner_v, interp_order)

    # Dual (contravariant) surface basis vectors ∇θ and ∇ζ orthogonal to N = r_θ × r_ζ
    raw_normal = cross(surf_pt.rθ, surf_pt.rζ)
    norm_sq = dot(raw_normal, raw_normal)
    inv_norm = inv(sqrt(norm_sq))
    e_θ_contra = cross(surf_pt.rζ, raw_normal) / norm_sq
    e_ζ_contra = cross(raw_normal, surf_pt.rθ) / norm_sq
    normal_outward = -source.quad.source.normal_orient * raw_normal * inv_norm

    _interp_upsampled_patch!(chi_buf, source.chi_up, source, closest.i, closest.j, corner_u, weights_u, corner_v, weights_v)
    _interp_upsampled_patch!(b_buf, source.b_up, source, closest.i, closest.j, corner_u, weights_u, corner_v, weights_v)
    _interp_upsampled_patch!(dchi_dθ_buf, source.chi_up, source, closest.i, closest.j, corner_u, dweights_u, corner_v, weights_v)
    _interp_upsampled_patch!(dchi_dζ_buf, source.chi_up, source, closest.i, closest.j, corner_u, weights_u, corner_v, dweights_v)

    # Upsampled grid spacing is π/mtheta in θ and π/nzeta in ζ, so ∂/∂θ = (mtheta/π) ∂/∂U
    dU_dθ = source.quad.source.mtheta / π
    dV_dζ = source.quad.source.nzeta / π

    @inbounds for col in axes(out, 2)
        grad_χ = (b_buf[col] * inv_norm) * normal_outward + (dchi_dθ_buf[col] * dU_dθ) * e_θ_contra + (dchi_dζ_buf[col] * dV_dζ) * e_ζ_contra
        out[1, col] = chi_buf[col]
        out[2, col] = grad_χ[1]
        out[3, col] = grad_χ[2]
        out[4, col] = grad_χ[3]
    end
    return out
end

"""
    _evaluate_3d_target!(out, sample_buf, source, patch, x_obs, chi_buf, b_buf, dchi_dθ_buf, dchi_dζ_buf) -> Int8

Classify target `x_obs` (`0` inside plasma, `1` outside) and write `(χ, ∇χ)` into `out` (zero if outside the
evaluated region). Uses the trapezoid rule beyond `NEAR_GAP`, polar patch correction between `_NEAR_ZONE` and
`NEAR_GAP`, and surface-limit-anchored normal-line interpolation below `_NEAR_ZONE`.
"""
function _evaluate_3d_target!(
    out::Matrix{ComplexF64},
    sample_buf::Matrix{ComplexF64},
    source::_FieldSource3D,
    patch::Matrix{SurfacePoint},
    x_obs::SVector{3,Float64},
    chi_buf::Vector{ComplexF64},
    b_buf::Vector{ComplexF64},
    dchi_dθ_buf::Vector{ComplexF64},
    dchi_dζ_buf::Vector{ComplexF64}
)
    target_region = source.region_sign > 0 ? Int8(1) : Int8(0)
    nearest_node = nearest_source_node(source.quad, x_obs)

    if nearest_node.d > NEAR_GAP * nearest_node.h
        # Far zone: trapezoidal rule alone; the solid angle (4π inside, 0 outside) classifies the region
        solid_angle = _evaluate_3d_integral!(out, source, patch, x_obs, nothing, chi_buf, b_buf)
        region_code = solid_angle > 2π ? Int8(0) : Int8(1)
        if region_code != target_region
            fill!(out, 0)
        end
        return region_code
    end

    # Refine closest boundary point on the upsampled patch and check which side of the boundary the target lies on
    closest = closest_source_point!(patch, source.quad, x_obs, nearest_node.i, nearest_node.j)
    region_code = closest.signed_d < 0 ? Int8(0) : Int8(1)
    if region_code != target_region
        fill!(out, 0)
        return region_code
    end

    if closest.d ≥ _NEAR_ZONE * closest.h
        # Near zone: trapezoid plus sinh-graded polar patch correction
        _evaluate_3d_integral!(out, source, patch, x_obs, closest, chi_buf, b_buf)
        return region_code
    end

    # Very-near zone: degree-_LINE_ORDER Lagrange interpolation along ±n̂ anchored at the surface limit.
    # Reuses `closest` and `patch` (updating only the distance `d` for the sinh width), assuming κ·h < 1 across the step.
    step_spacing = _NEAR_ZONE * closest.h
    interp_weights = lagrange_weights(closest.d / step_spacing, Val(_LINE_ORDER + 1))

    _surface_limit_3d!(out, source, patch, closest, chi_buf, b_buf, dchi_dθ_buf, dchi_dζ_buf)
    out .*= interp_weights[1]

    for step in 1:_LINE_ORDER
        offset = step * step_spacing
        sample_pt = closest.foot + (source.region_sign * offset) * closest.normal_outward
        sample_closest = merge(closest, (; d=offset))
        _evaluate_3d_integral!(sample_buf, source, patch, sample_pt, sample_closest, chi_buf, b_buf)
        out .+= interp_weights[step+1] .* sample_buf
    end
    return region_code
end

"""
    _vacuum_field_3d_cartesian(source, target_pts) -> (fields, region)

Evaluate complex `(χ, B_x, B_y, B_z)` per source column at Cartesian points `target_pts`, returning a
`4 × num_total_cols × num_targets` array and per-target `region` codes (`0` inside, `1` outside).
"""
function _vacuum_field_3d_cartesian(source::_FieldSource3D, target_pts::AbstractVector{<:SVector{3}})
    num_total_cols = size(source.chi_nodes, 1)
    num_targets = length(target_pts)
    fields = zeros(ComplexF64, 4, num_total_cols, num_targets)
    region = zeros(Int8, num_targets)
    up_dim = size(source.quad.Uθ_patch, 1)

    if num_targets > 0
        # Oversubscribe chunks (4× threads) because near-surface targets cost more than far targets
        num_chunks = min(num_targets, max(1, 4 * Threads.nthreads()))
        chunks = collect(Iterators.partition(1:num_targets, cld(num_targets, num_chunks)))
        Utilities.@gpec_threads for chunk in chunks
            # Per-thread patch and scratch buffers
            patch = Matrix{SurfacePoint}(undef, up_dim, up_dim)
            field_buf = zeros(ComplexF64, 4, num_total_cols)
            sample_buf = zeros(ComplexF64, 4, num_total_cols)
            chi_buf = zeros(ComplexF64, num_total_cols)
            b_buf = zeros(ComplexF64, num_total_cols)
            dchi_dθ_buf = zeros(ComplexF64, num_total_cols)
            dchi_dζ_buf = zeros(ComplexF64, num_total_cols)

            for i in chunk
                region[i] = _evaluate_3d_target!(field_buf, sample_buf, source, patch, target_pts[i], chi_buf, b_buf, dchi_dθ_buf, dchi_dζ_buf)
                @views fields[:, :, i] .= field_buf
            end
        end
    end
    return fields, region
end

"""
    _synthesize_cylindrical!(χ, B_R, B_φ, B_Z, cart_field, target_idx, source, ϕ, period_shift; part=real)

Sum residue classes of `cart_field` (`4 × num_total_cols`) with Bloch phase `exp(-2πi k · period_shift / nfp)` and
project Cartesian `(B_x, B_y, B_z)` onto cylindrical `(B_R, B_φ, B_Z)` at toroidal angle `ϕ`.
"""
function _synthesize_cylindrical!(
    χ::Matrix,
    B_R::Matrix,
    B_φ::Matrix,
    B_Z::Matrix,
    cart_field::AbstractMatrix{ComplexF64},
    target_idx::Int,
    source::_FieldSource3D,
    ϕ::Float64,
    period_shift::Int;
    part=real
)
    num_rhs = size(source.chi_nodes, 1) ÷ length(source.classes)
    cos_ϕ, sin_ϕ = cos(ϕ), sin(ϕ)

    @inbounds for rhs_idx in 1:num_rhs
        field_sum = zero(SVector{4,ComplexF64})
        for (class_idx, residue_k) in enumerate(source.classes)
            col = (class_idx - 1) * num_rhs + rhs_idx
            bloch_phase = cis(-2π * residue_k * period_shift / source.nfp)
            field_sum += bloch_phase * SVector(cart_field[1, col], cart_field[2, col], cart_field[3, col], cart_field[4, col])
        end
        χ[target_idx, rhs_idx] = part(field_sum[1])
        B_R[target_idx, rhs_idx] = part(field_sum[2] * cos_ϕ + field_sum[3] * sin_ϕ)
        B_φ[target_idx, rhs_idx] = part(-field_sum[2] * sin_ϕ + field_sum[3] * cos_ϕ)
        B_Z[target_idx, rhs_idx] = part(field_sum[4])
    end
end

"""
Evaluate 3D cylindrical field components `(χ, B_R, B_φ, B_Z, region)` at arbitrary target lists `(R, ϕ, Z)`.
"""
function _vacuum_field_3d_points(source::_FieldSource3D, R::AbstractArray, ϕ::AbstractArray, Z::AbstractArray; part=real)
    size(R) == size(ϕ) == size(Z) || throw(DimensionMismatch("R, ϕ and Z differ in size"))
    target_pts = [SVector(R[i] * cos(ϕ[i]), R[i] * sin(ϕ[i]), Z[i]) for i in eachindex(R)]
    cart_fields, region = _vacuum_field_3d_cartesian(source, target_pts)

    T = part === real ? Float64 : ComplexF64
    num_rhs = size(source.chi_nodes, 1) ÷ length(source.classes)
    num_targets = length(R)
    χ = zeros(T, num_targets, num_rhs)
    B_R = zeros(T, num_targets, num_rhs)
    B_φ = zeros(T, num_targets, num_rhs)
    B_Z = zeros(T, num_targets, num_rhs)

    for (target_idx, array_idx) in enumerate(eachindex(R))
        _synthesize_cylindrical!(χ, B_R, B_φ, B_Z, view(cart_fields, :, :, target_idx), target_idx, source, Float64(ϕ[array_idx]), 0; part)
    end
    return (; χ, B_R, B_φ, B_Z, region)
end

"""
Evaluate 3D cylindrical fields on the `R × ϕ × Z` tensor grid, folding `ϕ` planes onto field period 0 and rotating
each residue class into the remaining periods.
"""
function _vacuum_field_3d_grid(
    op::VacuumFieldOperator{PlasmaGeometry3D},
    flux::AbstractVecOrMat,
    R::AbstractVector,
    ϕ::AbstractVector,
    Z::AbstractVector;
    interior::Bool=false
)
    flux_mat = reshape(flux, size(flux, 1), :)
    source = _FieldSource3D(op, flux_mat, interior)

    # Fold every requested toroidal plane onto field period 0 so equivalent planes are evaluated only once
    period_angle = 2π / op.nfp
    raw_period = floor.(Int, round.(ϕ ./ period_angle; digits=12))
    ϕ_in_period = ϕ .- raw_period .* period_angle
    period_shift = mod.(raw_period, op.nfp)

    # Adding 0.0 normalizes -0.0 to +0.0 so planes at 0 and 2π deduplicate identically
    ϕ_key = round.(ϕ_in_period; digits=12) .+ 0.0
    unique_plane_indices = unique(i -> ϕ_key[i], eachindex(ϕ))
    unique_ϕ = ϕ_in_period[unique_plane_indices]

    # Evaluate Cartesian (χ, ∇χ) on the unique planes only
    plane_targets = [SVector(r * cos(p), r * sin(p), z) for r in R, p in unique_ϕ, z in Z]
    cart_fields, plane_regions = _vacuum_field_3d_cartesian(source, vec(plane_targets))
    cart_fields = reshape(cart_fields, 4, size(cart_fields, 2), size(plane_targets)...)
    plane_regions = reshape(plane_regions, size(plane_targets))

    # Reconstruct the full R × ϕ × Z tensor grid by Bloch-rotating each unique plane into its target field period
    nR, nϕ, nZ = length(R), length(ϕ), length(Z)
    num_rhs = size(flux_mat, 2)
    χ = zeros(nR * nϕ * nZ, num_rhs)
    B_R = zeros(nR * nϕ * nZ, num_rhs)
    B_φ = zeros(nR * nϕ * nZ, num_rhs)
    B_Z = zeros(nR * nϕ * nZ, num_rhs)
    region = zeros(Int8, nR, nϕ, nZ)

    linear_idx = LinearIndices((nR, nϕ, nZ))
    plane_lookup = [findfirst(j -> ϕ_key[unique_plane_indices[j]] == ϕ_key[i_ϕ], eachindex(unique_plane_indices)) for i_ϕ in 1:nϕ]

    for i_Z in 1:nZ, i_ϕ in 1:nϕ, i_R in 1:nR
        i_unique = plane_lookup[i_ϕ]
        region[i_R, i_ϕ, i_Z] = plane_regions[i_R, i_unique, i_Z]
        _synthesize_cylindrical!(
            χ,
            B_R,
            B_φ,
            B_Z,
            view(cart_fields, :, :, i_R, i_unique, i_Z),
            linear_idx[i_R, i_ϕ, i_Z],
            source,
            Float64(unique_ϕ[i_unique]),
            period_shift[i_ϕ]
        )
    end

    return (;
        χ=reshape(χ, nR, nϕ, nZ, num_rhs),
        B_R=reshape(B_R, nR, nϕ, nZ, num_rhs),
        B_φ=reshape(B_φ, nR, nϕ, nZ, num_rhs),
        B_Z=reshape(B_Z, nR, nϕ, nZ, num_rhs),
        region
    )
end
