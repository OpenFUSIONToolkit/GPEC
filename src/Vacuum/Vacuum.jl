module Vacuum

using TOML, SpecialFunctions, LinearAlgebra, Printf
using FastInterpolations
using FastGaussQuadrature: gausslegendre
using StaticArrays: SVector
using SparseArrays
using AdaptiveArrayPools

import ..Equilibrium
using ..Utilities.FourierTransforms: FourierTransform, compute_fourier_coefficients

include("Utilities.jl")
include("DataTypes.jl")
include("Symmetry3D.jl")
include("PnQuadCache.jl")
include("Kernel2D.jl")
include("Kernel3D.jl")
include("Fields2D.jl")
include("Fields3D.jl")

export VacuumInput, VacuumResponse, WallSettings
export compute_vacuum_response, compute_vacuum_response!
export extract_plasma_surface_at_psi
export PlasmaGeometry
export VacuumFieldOperator, vacuum_field, vacuum_field_grid

# Relative anti-Hermitian residual above which we warn that the vacuum grid should be refined.
const _HERMITICITY_WARN_TOL = 1e-4

"""
    _warn_and_symmetrize!(mat, name)

Replace `mat` by its Hermitian part in place, warning first if the anti-Hermitian residual exceeds
`_HERMITICITY_WARN_TOL`.

The matrices passed here are Hermitian in exact arithmetic — δW_v = ξ†Wᵛξ is a real energy, and Iᵛ
is the inverse of the Hermitian surface inductance up to a real scalar — so any anti-Hermitian part
is a discretization artifact that vanishes as the vacuum grid is refined.
"""
function _warn_and_symmetrize!(mat::AbstractMatrix, name::String)
    herm_norm = norm(mat + mat')
    if herm_norm > 0
        # Relative anti-Hermitian residual ‖½(M−M†)‖/‖½(M+M†)‖
        rel_residual = norm(mat - mat') / herm_norm
        if rel_residual > _HERMITICITY_WARN_TOL
            @warn "$name is non-Hermitian above tolerance $(rel_residual) > $(_HERMITICITY_WARN_TOL) before " *
                  "symmetrization. Increase vacuum grid resolution to reduce it."
        end
    end
    hermitianpart!(mat)
end

"""
    _solve_vacuum_2d!(grre, grri, plasma_surf, wall, ft, n)

Assemble the 2D kernel matrices for mode `n` and solve into `grre = -(2π)²χ^(vo)` (and `grri = -(2π)²χ^(vi)` when
`grri !== nothing`).
"""
@with_pool pool function _solve_vacuum_2d!(
    grre::AbstractMatrix{ComplexF64},
    grri::Union{Nothing,AbstractMatrix{ComplexF64}},
    plasma_surf::PlasmaGeometry,
    wall::WallGeometry,
    ft::FourierTransform,
    n::Int
)
    num_points_surf = length(plasma_surf.x)
    num_points_total = size(grre, 1)
    grad_green = zeros!(pool, num_points_total, num_points_total)
    green_temp = zeros!(pool, num_points_surf, num_points_surf)

    # Plasma–Plasma block
    compute_2D_kernel_matrices!(grad_green, green_temp, plasma_surf, plasma_surf, n)

    # Project plasma observer onto source basis exp(i*(mθ - nζ))
    mul!(view(grre, 1:num_points_surf, :), green_temp, ft.basis')

    if !wall.nowall
        # Plasma–Wall block
        compute_2D_kernel_matrices!(grad_green, green_temp, plasma_surf, wall, n)
        # Wall–Wall block
        compute_2D_kernel_matrices!(grad_green, green_temp, wall, wall, n)
        # Wall–Plasma block
        compute_2D_kernel_matrices!(grad_green, green_temp, wall, plasma_surf, n)
        # Project wall observer onto source basis exp(i*(mθ - nζ))
        mul!(view(grre, (num_points_surf+1):num_points_total, :), green_temp, ft.basis')
    end

    if grri !== nothing
        # Copy RHS before exterior solve overwrites grre; keep a kernel copy for interior
        grri .= grre
        grad_green_interior = similar!(pool, grad_green)
        grad_green_interior .= grad_green

        # Exterior operator D_ext = 2I + 𝒦 (Chance 1997 eq. 89), normals out of the vacuum so δB·n = -b. Green's identity has
        # -𝒢·b on the right and the solve uses +𝒢·b, so grre = -(2π)²χ^(vo); (2π)² from GPEC's Jacobian in turns. Overwrites the block.
        ldiv!(lu!(grad_green), grre)

        # Interior: same 𝒦 and right-hand side, diagonal lowered by the double-layer jump 2I, so grri = -(2π)²χ^(vi).
        for i in 1:num_points_total
            grad_green_interior[i, i] -= 2.0
        end
        ldiv!(lu!(grad_green_interior), grri)
    else
        # Exterior operator D_ext = 2I + 𝒦 (Chance 1997 eq. 89), normals out of the vacuum so δB·n = -b. Green's identity has
        # -𝒢·b on the right and the solve uses +𝒢·b, so grre = -(2π)²χ^(vo); (2π)² from GPEC's Jacobian in turns. Overwrites the block.
        ldiv!(lu!(grad_green), grre)
    end
end

"""
    _compute_vacuum_response_2d!(vac_data::VacuumResponse, inputs::VacuumInput, wall_settings::Union{Nothing,WallSettings}; compute_Iv=false)

2D (axisymmetric) vacuum response. Each toroidal mode `n` decouples, so each is one exterior solve for its
`wv` block, plus an interior solve for `I_v` when `compute_Iv=true`.
"""
@with_pool pool function _compute_vacuum_response_2d!(vac_data::VacuumResponse, inputs::VacuumInput, wall_settings::Union{Nothing,WallSettings}; compute_Iv::Bool=false)

    mpert = length(inputs.m_modes)
    mlow = inputs.m_modes[1]
    inputs.m_modes == mlow:(mlow+mpert-1) ||
        throw(ArgumentError("2D vacuum response needs contiguous ascending poloidal modes, got $(inputs.m_modes)"))
    num_points_surf = inputs.mtheta

    fill!(vac_data.wv, 0)
    fill!(vac_data.I_v, 0)

    # Form the plasma and wall geometries
    plasma_surf = PlasmaGeometry(inputs)
    wall = WallGeometry(inputs, plasma_surf, wall_settings)

    # Loop over all decoupled toroidal modes
    for (idx_n, n) in enumerate(inputs.n_modes)
        # On the ϕ = 0 plane, each point sits at ζ = ϕ - ν = -ν
        ft = FourierTransform(inputs.mtheta, mpert, mlow; n=n, ζ=(-plasma_surf.ν))

        # Diagonal block of wv (and I_v when requested)
        block_idx = ((idx_n-1)*mpert+1):(idx_n*mpert)
        wv_block = @view vac_data.wv[block_idx, block_idx]

        # Active rows for computation (plasma only if no wall, plasma+wall if wall present)
        num_points_total = wall.nowall ? num_points_surf : 2 * num_points_surf
        grre = zeros!(pool, ComplexF64, num_points_total, mpert)
        grri = compute_Iv ? zeros!(pool, ComplexF64, num_points_total, mpert) : nothing
        _solve_vacuum_2d!(grre, grri, plasma_surf, wall, ft, n)

        if compute_Iv
            # Surface-current matrix, Park 2007 eq. 21b: μ₀I^v = χ^(vi) - χ^(vo), so grre - grri = (2π)²μ₀I^v
            g_diff = @view grri[1:num_points_surf, :]
            g_diff .= @view(grre[1:num_points_surf, :]) .- g_diff
            I_v_block = @view vac_data.I_v[block_idx, block_idx]
            mul!(I_v_block, ft.basis, g_diff)
            I_v_block ./= num_points_surf
        end

        # Project exterior kernel onto observer basis exp(-i*(mθ - nζ)) and scale to get the response matrix
        mul!(wv_block, ft.basis, @view(grre[1:num_points_surf, :]))
        wv_block .*= 4π^2 / num_points_surf
    end

    # Remove any non-Hermitian residual from Hermitian matrices due to discretization
    _warn_and_symmetrize!(vac_data.wv, "Wᵛ")
    compute_Iv && _warn_and_symmetrize!(vac_data.I_v, "Iᵛ")

    # Populate coordinate arrays
    @views begin
        vac_data.plasma_pts[:, 1] .= plasma_surf.x
        vac_data.plasma_pts[:, 2] .= 0.0
        vac_data.plasma_pts[:, 3] .= plasma_surf.z
        vac_data.wall_pts[:, 1] .= wall.x
        vac_data.wall_pts[:, 2] .= 0.0
        vac_data.wall_pts[:, 3] .= wall.z
    end
end

"""
    _unsplit!(dest, split)

Recombine a real `[Re Im]` column pair into the complex `dest`.
"""
function _unsplit!(dest::AbstractMatrix{<:Complex}, split::AbstractMatrix{Float64})
    mc = size(split, 2) ÷ 2
    @views dest .= complex.(split[:, 1:mc], split[:, (mc+1):(2mc)])
    return dest
end

"""
    _solve_projected_rhs!(grre, grri, Ẽ, op, scratch)

Form `S Ẽᴴ` and solve `D \\ ·` into `grre` (exterior) and optionally `grri` (interior).
`op = (; green, lu_ext, lu_int)` with `lu_int === nothing` when `I_v` is not needed.
`scratch = (; basis_real, rhs_real, rhs_real_int)` holds the `[Re Im]` workspace for a real operator.
A real `green` uses that split because BLAS has no mixed real/complex product.
"""
function _solve_projected_rhs!(
    grre::AbstractMatrix{<:Complex},
    grri::AbstractMatrix{<:Complex},
    Ẽ::AbstractMatrix{<:Complex},
    op::NamedTuple,
    scratch::NamedTuple
)
    (; green, lu_ext, lu_int) = op
    ncols, sz = size(Ẽ)
    nrow = size(grre, 1)
    compute_Iv = lu_int !== nothing

    if eltype(green) === Float64
        (; basis_real, rhs_real, rhs_real_int) = scratch
        Er = @view basis_real[1:sz, 1:(2ncols)]
        @views Er[:, 1:ncols] .= real.(Ẽ')
        @views Er[:, (ncols+1):(2ncols)] .= imag.(Ẽ')
        grre_real = @view rhs_real[1:nrow, 1:(2ncols)]
        mul!(grre_real, green, Er)
        grri_real = @view rhs_real_int[1:nrow, 1:(2ncols)]
        compute_Iv && (grri_real .= grre_real)
        ldiv!(lu_ext, grre_real)
        _unsplit!(grre, grre_real)
        if compute_Iv
            ldiv!(lu_int, grri_real)
            _unsplit!(grri, grri_real)
        end
    else
        mul!(grre, green, Ẽ')
        compute_Iv && (grri .= grre)
        ldiv!(lu_ext, grre)
        compute_Iv && ldiv!(lu_int, grri)
    end
end

"""
    _solve_vacuum_3d!(f, inputs, plasma_surf, wall; compute_Iv=false)

Solve the 3D boundary integral system class by class, the 3D counterpart of `_solve_vacuum_2d!`.

The `nfp`-periodic boundary makes the layer operators block-circulant in the field-period index, so
the problem block-diagonalizes by toroidal residue class `k = mod(n, nfp)`:

    D̂ₖ = Σ_d D_d ω^{k d},   Ŝₖ = Σ_d S_d ω^{k d},   ω = exp(-2πi/nfp),

with `D_d`, `S_d` coupling observers in field period 0 to sources in period `d`. The phase sum is folded into
the kernel write, so only the reduced operator is stored. Real `D_d`, `S_d` give `D̂₋ₖ = conj(D̂ₖ)`, so class
`mod(nfp - k, nfp)` reuses this factorization with a conjugated mode basis. A stellarator-symmetric boundary
gets a [`StellSymBasis`](@ref), making the class operator real and splitting a self-conjugate class into two
half-size blocks.

For each class, `f(mode_cols, partner, blocks)` receives the class's mode columns, whether it is a conjugate
partner (its results are conjugated), and per basis block `(; Ẽ, ext, int, sym_basis, b)`: the transformed mode
basis `Ẽ = conj?(E)·U` and the plasma rows of `-(2π)²χ^(vo)` and `-(2π)²χ^(vi)` in that basis. Valid only during the call.
"""
@with_pool pool function _solve_vacuum_3d!(f, inputs::VacuumInput, plasma_surf::PlasmaGeometry3D, wall::WallGeometry3D; compute_Iv::Bool=false)

    (; mtheta, nzeta, nfp, m_modes, n_modes) = inputs
    num_points_per_fp = mtheta * nzeta
    mpert = length(m_modes)
    nb = wall.nowall ? 1 : 2  # plasma, or [plasma; wall]
    n_obs = nb * num_points_per_fp
    num_modes = mpert * length(n_modes)

    # exp(-i(mθ − nζ)) on one field period
    exp_mn_basis = compute_fourier_coefficients(mtheta, m_modes, nzeta * nfp, n_modes; nfp=nfp)

    PATCH_RAD, RAD_DIM, INTERP_ORDER = singular_quadrature_params(mtheta, nzeta, nfp)

    # Shared within-period reflection when both surfaces allow it; `nothing` leaves the operator untransformed
    σ_map = stell_sym_map(plasma_surf, wall, nfp)

    # Find all mode families that share one vacuum operator D̂ₖ, and group them by conjugate pairs
    classes = unique(mod.(n_modes, nfp))
    groups = get_conjugate_groups(classes, nfp)

    # A class operator is real under stellarator symmetry, or when the class is self-conjugate (ω^k = ±1)
    real_class(k) = σ_map !== nothing || is_self_conjugate(k, nfp)
    any_real = any(real_class, classes)

    # grre/grri are O(n_obs · num_modes), small beside the O(n_obs²) operator, so both are allocated unconditionally
    grre = zeros!(pool, ComplexF64, n_obs, num_modes)
    grri = zeros!(pool, ComplexF64, n_obs, num_modes)
    # Holds this class's mode basis, symmetry-transformed and/or conjugated as the class requires
    basis_buffer = zeros!(pool, ComplexF64, num_modes, num_points_per_fp)
    # Split [Re Im] scratch; zero-sized (unallocated) when no class operator is real
    rhs_real = zeros!(pool, Float64, any_real ? n_obs : 0, 2 * num_modes)
    rhs_real_int = zeros!(pool, Float64, any_real ? n_obs : 0, 2 * num_modes)
    basis_real = zeros!(pool, Float64, any_real ? num_points_per_fp : 0, 2 * num_modes)
    real_scratch = (; basis_real, rhs_real, rhs_real_int)

    for group in groups
        # This class's operator is the only large allocation; rewind so peak memory stays at one class
        checkpoint!(pool)
        k = classes[group[1]]
        T = real_class(k) ? Float64 : ComplexF64
        sym_basis = σ_map === nothing ? nothing : StellSymBasis(σ_map, mtheta, k, nfp)
        sizes = sym_basis === nothing ? [num_points_per_fp] : sym_basis.block_sizes
        offsets = cumsum([0; sizes])
        block_cols = [(offsets[i]+1):offsets[i+1] for i in eachindex(sizes)]

        # Field-period phases ω^{k d}. Real ±1 for a self-conjugate class, which keeps it off the complex path.
        ωkd = ComplexF64[cis(-2π * (k * d) / nfp) for d in 0:(nfp-1)]
        phases = is_self_conjugate(k, nfp) ? round.(real.(ωkd)) : ωkd

        # `sym_basis` makes each reduced block real even when `phases` are complex
        grad_blocks = [zeros!(pool, T, nb * sz, nb * sz) for sz in sizes]
        green_blocks = [zeros!(pool, T, nb * sz, sz) for sz in sizes]

        # The kernel's small per-row BLAS products run inside its threaded loop; a threaded BLAS would oversubscribe the cores
        blas_nthreads = BLAS.get_num_threads()
        BLAS.set_num_threads(1)
        try
            # Plasma–Plasma block
            compute_3D_kernel_matrices!(grad_blocks, green_blocks, plasma_surf, plasma_surf, PATCH_RAD, RAD_DIM, INTERP_ORDER, phases, sym_basis)

            if !wall.nowall
                # Plasma–Wall block
                compute_3D_kernel_matrices!(grad_blocks, green_blocks, plasma_surf, wall, PATCH_RAD, RAD_DIM, INTERP_ORDER, phases, sym_basis)
                # Wall–Wall block
                compute_3D_kernel_matrices!(grad_blocks, green_blocks, wall, wall, PATCH_RAD, RAD_DIM, INTERP_ORDER, phases, sym_basis)
                # Wall–Plasma block
                compute_3D_kernel_matrices!(grad_blocks, green_blocks, wall, plasma_surf, PATCH_RAD, RAD_DIM, INTERP_ORDER, phases, sym_basis)
            end
        finally
            BLAS.set_num_threads(blas_nthreads)
        end

        # Factor once per group (conjugate partner reuses it)
        # D_ext = 2I + 𝒦 (Chance 1997 eq. 89); lu! overwrites, so copy D_int = D_ext - 2I first
        lu_int = if compute_Iv
            map(grad_blocks) do g
                interior = similar!(pool, g)
                interior .= g
                for i in axes(interior, 1)
                    interior[i, i] -= 2
                end
                lu!(interior)
            end
        else
            LU{T,Matrix{T},Vector{Int}}[]
        end
        lu_ext = [lu!(g) for g in grad_blocks]

        for (member, idx_class) in enumerate(group)
            # Conjugate class: conj(D̂ₖ)x = conj(Ŝₖ)Eᴴ ⇔ D̂ₖ acts on conj(E); conjugate the result back.
            partner = member > 1
            # Columns of wv for this class; collapse to a range when contiguous for cheaper indexing
            n_idxs = findall(n -> mod(n, nfp) == classes[idx_class], n_modes)
            cols = [idx_m + (idx_n - 1) * mpert for idx_n in n_idxs for idx_m in 1:mpert]
            mode_cols = length(cols) == cols[end] - cols[1] + 1 ? (cols[1]:cols[end]) : cols
            E = @view exp_mn_basis[mode_cols, :]

            # E_out = conj?(E)·U carries the change of basis through the solve. U is unitary, so the
            # right-hand side, the wv projection and I_v are all unchanged by it.
            E_out = [view(basis_buffer, 1:length(mode_cols), r) for r in block_cols]
            transform_mode_basis!(E_out, E, sym_basis; conjugate=partner)

            ncols = length(mode_cols)
            row_offset = 0
            blocks = map(enumerate(sizes)) do (b, sz)
                rows = (row_offset+1):(row_offset+nb*sz)
                row_offset += nb * sz
                grre_k = @view grre[rows, 1:ncols]
                grri_k = @view grri[rows, 1:ncols]
                # Project S onto Ẽ before the solve: (D⁻¹S)Ẽᴴ = D⁻¹(SẼᴴ), so the RHS is this class's modes, not one column per point
                op = (; green=green_blocks[b], lu_ext=lu_ext[b], lu_int=compute_Iv ? lu_int[b] : nothing)
                _solve_projected_rhs!(grre_k, grri_k, E_out[b], op, real_scratch)
                return (; Ẽ=E_out[b], ext=@view(grre_k[1:sz, :]), int=@view(grri_k[1:sz, :]), sym_basis, b)
            end
            f(mode_cols, partner, blocks)
        end
        rewind!(pool)
    end
end

"""
    _compute_vacuum_response_3d!(vac_data, inputs, wall_settings; compute_Iv=false)

3D (`inputs.nzeta > 1`) vacuum response: each class of [`_solve_vacuum_3d!`](@ref) gives
`wv[k] = (4π²/M)·Ẽᴴ·(D̂ₖ \\ Ŝₖ)|_plasma·Ẽ`, the 3D analogue of the 2D loop over decoupled `n`.
"""
@with_pool pool function _compute_vacuum_response_3d!(vac_data::VacuumResponse, inputs::VacuumInput, wall_settings::Union{Nothing,WallSettings}; compute_Iv::Bool=false)

    fill!(vac_data.wv, 0)
    fill!(vac_data.I_v, 0)

    # Full-torus geometry for sources; observers are one field period
    full = expand_field_periods(inputs)
    plasma_surf = PlasmaGeometry3D(full)
    wall = WallGeometry3D(full, plasma_surf, wall_settings)
    num_points_per_fp = inputs.mtheta * inputs.nzeta
    num_modes = length(inputs.m_modes) * length(inputs.n_modes)

    # Dense per-class accumulators: a non-contiguous class would make the vac_data view non-strided and drop the projections off BLAS
    wv_acc = zeros!(pool, ComplexF64, num_modes, num_modes)
    Iv_acc = zeros!(pool, ComplexF64, num_modes, num_modes)

    _solve_vacuum_3d!(inputs, plasma_surf, wall; compute_Iv) do mode_cols, partner, blocks
        ncols = length(mode_cols)
        wv_block = @view wv_acc[1:ncols, 1:ncols]
        Iv_block = @view Iv_acc[1:ncols, 1:ncols]
        fill!(wv_block, 0)
        compute_Iv && fill!(Iv_block, 0)

        for (; Ẽ, ext, int) in blocks
            if compute_Iv
                # μ₀Iᵛ = χ^(vi) - χ^(vo) (Park 2007 eq. 21b), so grre - grri = (2π)²μ₀Iᵛ as in the 2D path; accumulated over the blocks
                int .= ext .- int
                mul!(Iv_block, Ẽ, int, 1, 1)
            end
            # Project the exterior kernel onto the observer basis exp(-i(mθ-nζ)), summed over the blocks
            mul!(wv_block, Ẽ, ext, 1, 1)
        end

        wv_block .*= 4π^2 / num_points_per_fp
        # Partner solved the conjugated system: conjugate wv and I_v back
        partner && conj!(wv_block)
        @views vac_data.wv[mode_cols, mode_cols] .= wv_block

        if compute_Iv
            partner && conj!(Iv_block)
            Iv_block ./= num_points_per_fp
            @views vac_data.I_v[mode_cols, mode_cols] .= Iv_block
        end
    end

    # Remove any non-Hermitian residual from Hermitian matrices due to discretization
    _warn_and_symmetrize!(vac_data.wv, "Wᵛ")
    compute_Iv && _warn_and_symmetrize!(vac_data.I_v, "Iᵛ")

    # Populate coordinate arrays
    vac_data.plasma_pts .= plasma_surf.r
    vac_data.wall_pts .= wall.r
end

"""
    compute_vacuum_response(inputs::VacuumInput, wall_settings::Union{Nothing,WallSettings}; compute_Iv=false) -> VacuumResponse

Allocating version of [`compute_vacuum_response!`](@ref).
"""
function compute_vacuum_response(inputs::VacuumInput, wall_settings::Union{Nothing,WallSettings}; compute_Iv::Bool=false)
    vac = VacuumResponse(inputs)
    compute_vacuum_response!(vac, inputs, wall_settings; compute_Iv)
    return vac
end

"""
    compute_vacuum_response!(vac_data::VacuumResponse, inputs::VacuumInput, wall_settings::Union{Nothing,WallSettings}; compute_Iv=false)

Compute the vacuum response into `vac_data`. 2D (`inputs.nzeta == 1`) and 3D otherwise. Pass
`compute_Iv=true` to also fill the surface-current matrix `I_v`.
"""
function compute_vacuum_response!(vac_data::VacuumResponse, inputs::VacuumInput, wall_settings::Union{Nothing,WallSettings}; compute_Iv::Bool=false)
    if inputs.nzeta == 1
        _compute_vacuum_response_2d!(vac_data, inputs, wall_settings; compute_Iv)
    else
        _compute_vacuum_response_3d!(vac_data, inputs, wall_settings; compute_Iv)
    end
end

"""
    VacuumFieldOperator(inputs; n=nothing, compute_Iv=false)

Solve the no-wall boundary integral system (for mode `n` in 2D, defaulting to `only(inputs.n_modes)`, or all
`inputs.n_modes` in 3D) and store the surface potentials per unit flux mode (`compute_Iv=true` also solves the
interior potential).
"""
function VacuumFieldOperator(inputs::VacuumInput; n::Union{Nothing,Int}=nothing, compute_Iv::Bool=false)
    if inputs.nzeta == 1
        return _vacuum_field_operator_2d(inputs; n=(n === nothing ? only(inputs.n_modes) : n), compute_Iv)
    else
        n === nothing || throw(ArgumentError("3D VacuumFieldOperator solves every mode in inputs.n_modes; omit n"))
        return _vacuum_field_operator_3d(inputs; compute_Iv)
    end
end

"""
    vacuum_field(op::VacuumFieldOperator, flux, R, Z; interior=false) -> (; χ, B_R, B_Z, B_φ, region)
    vacuum_field(op::VacuumFieldOperator, flux, R, ϕ, Z; interior=false) -> (; χ, B_R, B_φ, B_Z, region)

Vacuum field of the normal-flux spectra `flux` (`Φ = A·b̄`, `num_modes × k`, columns ordered as `wv`). In 2D, `(R, Z)`
returns complex harmonics `exp(i(mθ - nϕ))` on `ϕ = 0`; `(R, ϕ, Z)` returns the real cylindrical field in 2D and 3D at
GPEC's internal toroidal angle `ϕ` (`B_φ` along `+ϕ`; machine angle `φ = -helicity·ϕ` and `B_φ,lab = -helicity·B_φ`).
Outputs are `length(R) × k`; `region` is 0 inside the plasma and 1 outside, with unevaluated regions (`interior=true`
needs `compute_Iv=true`) zeroed.
"""
function vacuum_field(
    op::VacuumFieldOperator{<:PlasmaGeometry},
    flux::AbstractVecOrMat,
    R::AbstractArray,
    Z::AbstractArray;
    interior::Bool=false
)
    return _vacuum_field(op, flux, R, Z; interior)
end

# Internal 2D harmonic evaluation supporting `both=true` (exterior + interior) and precomputed `closest_point` `targets`.
function _vacuum_field(
    op::VacuumFieldOperator{<:PlasmaGeometry},
    flux::AbstractVecOrMat,
    R::AbstractArray,
    Z::AbstractArray;
    interior::Bool=false,
    both::Bool=false,
    targets=nothing
)
    Φ = reshape(flux, size(flux, 1), :)
    (interior || both) && isempty(op.chi_int) && throw(ArgumentError("interior field needs compute_Iv=true"))
    b_nodal = op.flux_basis * Φ
    ext_source = (!interior || both) ? _FieldSource2D(op.plasma, 1, op.chi_ext * Φ, b_nodal) : nothing
    int_source = (interior || both) ? _FieldSource2D(op.plasma, -1, op.chi_int * Φ, b_nodal) : nothing
    return _vacuum_field_2d(ext_source, int_source, only(op.n_modes), R, Z; targets)
end

function vacuum_field(
    op::VacuumFieldOperator{<:PlasmaGeometry},
    flux::AbstractVecOrMat,
    R::AbstractArray,
    ϕ::AbstractArray,
    Z::AbstractArray;
    interior::Bool=false
)
    size(R) == size(ϕ) == size(Z) || throw(DimensionMismatch("R, ϕ and Z differ in size"))
    harmonics = vacuum_field(op, flux, R, Z; interior)
    phase = cis.(-only(op.n_modes) .* vec(ϕ))
    return (;
        χ=real.(harmonics.χ .* phase),
        B_R=real.(harmonics.B_R .* phase),
        B_φ=real.(harmonics.B_φ .* phase),
        B_Z=real.(harmonics.B_Z .* phase),
        region=harmonics.region
    )
end

function vacuum_field(
    op::VacuumFieldOperator{PlasmaGeometry3D},
    flux::AbstractVecOrMat,
    R::AbstractArray,
    ϕ::AbstractArray,
    Z::AbstractArray;
    interior::Bool=false
)
    flux_mat = reshape(flux, size(flux, 1), :)
    source = _FieldSource3D(op, flux_mat, interior)
    return _vacuum_field_3d_points(source, R, ϕ, Z)
end

"""
    vacuum_field(plasma::PlasmaGeometry, n, χ, b, R, Z; interior=false)
    vacuum_field(plasma::PlasmaGeometry3D, χ, b, R, ϕ, Z; interior=false)

Same, from nodal densities: surface potential `χ` and normal-flux density `b` (`R|∂_θx|B·n̂` in 2D,
`|∂_θr × ∂_ζr|B·n̂` in 3D, with outward unit normal `n̂`).
"""
function vacuum_field(
    plasma::PlasmaGeometry,
    n::Int,
    χ::AbstractVecOrMat,
    b::AbstractVecOrMat,
    R::AbstractArray,
    Z::AbstractArray;
    interior::Bool=false
)
    chi_mat = reshape(χ, size(χ, 1), :)
    b_mat = reshape(b, size(b, 1), :)
    source = _FieldSource2D(plasma, interior ? -1 : 1, chi_mat, b_mat)
    return _vacuum_field_2d(interior ? nothing : source, interior ? source : nothing, n, R, Z)
end

function vacuum_field(
    plasma::PlasmaGeometry3D,
    χ::AbstractVecOrMat,
    b::AbstractVecOrMat,
    R::AbstractArray,
    ϕ::AbstractArray,
    Z::AbstractArray;
    interior::Bool=false
)
    chi_mat = reshape(χ, size(χ, 1), :)
    b_mat = reshape(b, size(b, 1), :)
    part = (eltype(χ) <: Real && eltype(b) <: Real) ? real : identity
    source = _FieldSource3D(plasma, interior ? -1 : 1, chi_mat, b_mat)
    return _vacuum_field_3d_points(source, R, ϕ, Z; part)
end

"""
    vacuum_field_grid(op::VacuumFieldOperator, flux, R, ϕ, Z; interior=false) -> (; χ, B_R, B_φ, B_Z, region)

[`vacuum_field`](@ref) on the tensor grid `R × ϕ × Z` in internal toroidal angle `ϕ` (outputs `nR × nϕ × nZ × k`). In 3D,
each `ϕ` plane is evaluated once per field period and Bloch-rotated into the remaining periods.
"""
function vacuum_field_grid(
    op::VacuumFieldOperator{<:PlasmaGeometry},
    flux::AbstractVecOrMat,
    R::AbstractVector,
    ϕ::AbstractVector,
    Z::AbstractVector;
    interior::Bool=false
)
    nR, nϕ, nZ = length(R), length(ϕ), length(Z)
    num_rhs = size(flux, 2)
    R_plane = vec([r for r in R, _ in Z])
    Z_plane = vec([z for _ in R, z in Z])
    harmonics = vacuum_field(op, flux, R_plane, Z_plane; interior)
    phase = reshape(cis.(-only(op.n_modes) .* ϕ), 1, nϕ, 1, 1)

    return (;
        χ=real.(reshape(harmonics.χ, nR, 1, nZ, num_rhs) .* phase),
        B_R=real.(reshape(harmonics.B_R, nR, 1, nZ, num_rhs) .* phase),
        B_φ=real.(reshape(harmonics.B_φ, nR, 1, nZ, num_rhs) .* phase),
        B_Z=real.(reshape(harmonics.B_Z, nR, 1, nZ, num_rhs) .* phase),
        region=repeat(reshape(harmonics.region, nR, 1, nZ), 1, nϕ, 1)
    )
end

function vacuum_field_grid(
    op::VacuumFieldOperator{PlasmaGeometry3D},
    flux::AbstractVecOrMat,
    R::AbstractVector,
    ϕ::AbstractVector,
    Z::AbstractVector;
    interior::Bool=false
)
    return _vacuum_field_3d_grid(op, flux, R, ϕ, Z; interior)
end
end
