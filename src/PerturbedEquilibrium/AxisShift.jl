# AxisShift.jl: n = 1 rigid-body axis shift/tilt readout and iterative coil-frame centering
# for PerturbedEquilibrium (Halpern et al. 2025 frame-invariance / magnetic-axis displacement).

const _AXIS_SHIFT_R2_FLOOR = 1e-30
const _AXIS_SHIFT_DEFAULT_PSI = 0.01
const _AXIS_SHIFT_SING_FRAC = 0.2

"""
    AxisShiftResult

Rigid-body `n = 1` shift and tilt extracted by [`compute_axis_shift`](@ref). Tilts are right-handed
rotations about the machine origin `(0, 0, 0)` (matching [`transform_coil_sets`](@ref)).

## Fields

  - `dX`, `dY` - Rigid translation in Cartesian `(X, Y)` [m] (of `(0, 0, 0)` when `equil.zo ≠ 0`)
  - `dtheta_x`, `dtheta_y` - Right-handed rigid tilt angles about Cartesian `(X, Y)` [rad]
  - `c_R`, `c_tilt` - Complex `n = 1` projection amplitudes on the `:R` and `:tilt` basis modes [m]
  - `psi_eval` - Flux surface `ψ_N` where the projection was evaluated
  - `residual` - Relative non-rigid `n = 1` residual `‖ξ^ψ − c_R g_R − c_tilt g_tilt‖ / ‖ξ^ψ‖`
"""
struct AxisShiftResult
    dX::Float64
    dY::Float64
    dtheta_x::Float64
    dtheta_y::Float64
    c_R::ComplexF64
    c_tilt::ComplexF64
    psi_eval::Float64
    residual::Float64
end

# Shared single-sweep geometry + FFT evaluator for one or more basis directions (:R, :Z, :tilt).
function _eval_shift_modes(
    equil::Equilibrium.PlasmaEquilibrium, m_modes::AbstractVector{<:Integer}, psi::Float64,
    dirs::Tuple{Vararg{Symbol}}; n::Int=1, ntheta::Union{Nothing,Int}=nothing
)
    max_m = isempty(m_modes) ? 0 : maximum(abs, m_modes)
    nt = ntheta === nothing ? max(256, nextpow(2, max(2 * max_m + 1, 2))) : ntheta
    nt > 2 * max_m || throw(ArgumentError("`ntheta` ($nt) must exceed 2 * max|m| ($(2 * max_m)) to avoid poloidal aliasing."))

    need_R = :R in dirs || :tilt in dirs
    need_Z = :Z in dirs || :tilt in dirs
    R0, Z0, dtn = equil.ro, equil.zo, 1.0 / nt
    hint = (Ref(1), Ref(1))
    bufs = ntuple(_ -> Vector{ComplexF64}(undef, nt), length(dirs))

    @inbounds for k in 1:nt
        tn = (k - 1) * dtn
        pt = (psi, tn)
        r2 = equil.rzphi_rsquared(pt; hint=hint)
        r2_t = equil.rzphi_rsquared(pt; deriv=DerivOp(0, 1), hint=hint)
        off = equil.rzphi_offset(pt; hint=hint)
        off_t = equil.rzphi_offset(pt; deriv=DerivOp(0, 1), hint=hint)
        nu = equil.rzphi_nu(pt; hint=hint)
        jac = equil.rzphi_jac(pt; hint=hint)

        r = sqrt(max(r2, _AXIS_SHIFT_R2_FLOOR))
        r_t = r2_t / (2.0 * r)
        s_eta, c_eta = sincos(2π * (tn + off))
        eta_t = 2π * (1.0 + off_t)
        R = R0 + r * c_eta
        inv_jac = (2π * R) / jac
        g_R = need_R ? inv_jac * (r_t * s_eta + r * c_eta * eta_t) : 0.0
        g_Z = need_Z ? -inv_jac * (r_t * c_eta - r * s_eta * eta_t) : 0.0
        phase = cis(-n * nu)

        for (id, d) in enumerate(dirs)
            g_val = d === :R ? g_R : d === :Z ? g_Z : (R * g_Z - (Z0 + r * s_eta) * g_R) / R0
            bufs[id][k] = g_val * phase
        end
    end

    return map(bufs) do vals
        FFTW.fft!(vals)
        ComplexF64[vals[mod(m, nt)+1] * dtn for m in m_modes]
    end
end

"""
    rigid_shift_modes(equil, m_modes, psi; dir=:R, n=1, ntheta=nothing) -> Vector{ComplexF64}

Poloidal Fourier modes of `ξ^ψ = ξ · ∇ψ` for a unit axisymmetric-torus rigid displacement in JPEC's
`e^{+i(mθ - nζ)}` convention on surface `psi`. `dir` is `:R` (horizontal shift, rigid for `n = 1`),
`:Z` (vertical shift, rigid for `n = 0`), or `:tilt` (rotation about machine origin, normalized by `1/R₀`).
"""
function rigid_shift_modes(
    equil::Equilibrium.PlasmaEquilibrium, m_modes::AbstractVector{<:Integer}, psi::Real;
    dir::Symbol=:R, n::Int=1, ntheta::Union{Nothing,Int}=nothing
)::Vector{ComplexF64}
    dir in (:R, :Z, :tilt) || throw(ArgumentError("`dir` must be :R, :Z, or :tilt (got :$dir)."))
    return first(_eval_shift_modes(equil, m_modes, Float64(psi), (dir,); n=n, ntheta=ntheta))
end

# Resolve evaluation surface index/ψ_N and first n = 1 rational position on `resp`.
function _select_shift_node(resp::PlasmaResponse, psi_grid::Vector{Float64}, psi_eval::Union{Nothing,Real})
    pmin = Inf
    for (p, n) in zip(resp.rational_psi, resp.rational_n)
        n == 1 && p < pmin && (pmin = p)
    end
    if !isfinite(pmin)
        for s in resp.ffs.surfaces
            1 in s.n && s.psifac < pmin && (pmin = s.psifac)
        end
    end
    psi_sing = isfinite(pmin) ? pmin : psi_grid[end]
    psi_target = if psi_eval === nothing
        clamp(min(_AXIS_SHIFT_DEFAULT_PSI, _AXIS_SHIFT_SING_FRAC * psi_sing), psi_grid[1], psi_grid[end])
    else
        pf = Float64(psi_eval)
        psi_grid[1] <= pf <= psi_grid[end] ||
            throw(ArgumentError("`psi_eval` ($pf) lies outside `psi_grid` [$(psi_grid[1]), $(psi_grid[end])]."))
        pf
    end
    idx = argmin(i -> abs(psi_grid[i] - psi_target), eachindex(psi_grid))
    return idx, psi_grid[idx], psi_sing
end

# Project one n = 1 ξ^ψ slice onto precomputed (g_R, g_T) and unpack 4-DOF rigid shift/tilt.
function _project_shift(xi_n1::AbstractVector{ComplexF64}, basis_qr, g_R, g_T, equil, psi_use::Float64)::AxisShiftResult
    c_R, c_tilt = basis_qr \ xi_n1
    # SFL→machine handedness: φ_phys = -helicity * (ζ + ν), so e^{-i(ζ+ν)} = cos(φ_phys) + i·helicity·sin(φ_phys)
    h = equil.params.bt_sign * equil.params.ip_sign
    dX, dY = real(c_R), -h * imag(c_R)
    dtheta_y, dtheta_x = -real(c_tilt) / equil.ro, -h * imag(c_tilt) / equil.ro

    xi_norm = norm(xi_n1)
    residual = xi_norm > 0.0 ? sqrt(sum(i -> abs2(xi_n1[i] - c_R * g_R[i] - c_tilt * g_T[i]), eachindex(xi_n1))) / xi_norm : 0.0
    return AxisShiftResult(dX, dY, dtheta_x, dtheta_y, c_R, c_tilt, psi_use, residual)
end

"""
    compute_axis_shift(pe::PerturbedEquilibriumState; psi_eval=nothing, ntheta=nothing) -> AxisShiftResult

Extract the 4-DOF `n = 1` rigid translation `(dX, dY)` and tilt `(dtheta_x, dtheta_y)` about the
machine origin from `pe.xi_modes.psi` via least-squares projection onto `:R` and `:tilt` at `psi_eval`
(default `clamp(min(0.01, 0.2 * ψ_first_sing), psi_grid[1], psi_grid[end])`).
"""
function compute_axis_shift(
    pe::PerturbedEquilibriumState; psi_eval::Union{Nothing,Real}=nothing, ntheta::Union{Nothing,Int}=nothing
)::AxisShiftResult
    pe.xi_modes === nothing && throw(ArgumentError("compute_axis_shift requires reconstructed `pe.xi_modes`."))
    resp = pe.response
    equil = resp.ffs.equil
    cols = findall(==(1), resp.n_modes)
    length(cols) >= 2 || throw(ArgumentError("compute_axis_shift requires at least two n = 1 poloidal modes (got $(length(cols)))."))
    m_n1 = resp.m_modes[cols]
    (-1 in m_n1 && 1 in m_n1) ||
        @warn "compute_axis_shift: n = 1 mode band ($(first(m_n1)):$(last(m_n1))) omits m = ±1; shift/tilt separation may be rank-deficient."

    idx, psi_use, psi_sing = _select_shift_node(resp, pe.psi_grid, psi_eval)
    xi_psi = pe.xi_modes.psi::Matrix{ComplexF64}
    xi_n1 = @view xi_psi[idx, cols]
    if psi_eval === nothing && idx == 1 && iszero(xi_n1) && length(pe.psi_grid) >= 2
        idx, psi_use = 2, pe.psi_grid[2]
        xi_n1 = @view xi_psi[idx, cols]
    end
    psi_use >= psi_sing &&
        @warn "compute_axis_shift: ψ_N = $(round(psi_use; sigdigits=4)) lies at or outside the first n = 1 rational (ψ_s = $(round(psi_sing; sigdigits=4)))."

    g_R, g_T = _eval_shift_modes(equil, m_n1, psi_use, (:R, :tilt); n=1, ntheta=ntheta)
    return _project_shift(xi_n1, qr(hcat(g_R, g_T)), g_R, g_T, equil, psi_use)
end

"""
    transform_coil_sets(coil_sets, shift::AxisShiftResult; inverse=true) -> Vector{CoilSet}

Apply the rigid translation `(dX, dY)` and tilt `(dtheta_x, dtheta_y)` of `shift` to every conductor.
`inverse = true` (default) moves coils into the plasma-centered frame (`R_y(-θ_y) R_x(-θ_x) (r - Δr)`);
`inverse = false` applies the exact forward inverse (`R_x(θ_x) R_y(θ_y) r + Δr`).
"""
function transform_coil_sets(coil_sets::AbstractVector{CoilSet}, shift::AxisShiftResult; inverse::Bool=true)::Vector{CoilSet}
    sx, cx = sincos(shift.dtheta_x)
    sy, cy = sincos(shift.dtheta_y)
    # Orthogonal R_fwd = R_x(θ_x) R_y(θ_y); R_inv = R_y(-θ_y) R_x(-θ_x) = R_fwd'
    r11, r12, r13 = cy, 0.0, sy
    r21, r22, r23 = sx * sy, cx, -sx * cy
    r31, r32, r33 = -cx * sy, sx, cx * cy
    if inverse
        r12, r21 = r21, r12
        r13, r31 = r31, r13
        r23, r32 = r32, r23
    end
    dx, dy = shift.dX, shift.dY
    pre_x, pre_y = inverse ? (-dx, -dy) : (0.0, 0.0)
    post_x, post_y = inverse ? (0.0, 0.0) : (dx, dy)

    return map(coil_sets) do cs
        nx, ny, nz = similar(cs.x), similar(cs.y), similar(cs.z)
        @inbounds for i in eachindex(cs.x)
            x, y, z = cs.x[i] + pre_x, cs.y[i] + pre_y, cs.z[i]
            nx[i] = r11 * x + r12 * y + r13 * z + post_x
            ny[i] = r21 * x + r22 * y + r23 * z + post_y
            nz[i] = r31 * x + r32 * y + r33 * z
        end
        CoilSet(cs.name, cs.ncoil, cs.s, cs.nw, cs.nsec, nx, ny, nz, copy(cs.currents))
    end
end

function _extract_rmp_coil_sets(ffs::ForceFreeStatesResult, rmp::ForcingTerms.RMPField)
    coils = CoilSet[]
    mtheta_coil, nzeta_coil = 0, 0
    for term in ForcingTerms._rmp_terms(rmp)
        term isa ForcingTerms.RMPSource && term.ctrl.forcing_data_format == "coil" ||
            throw(ArgumentError("auto_center_frame requires coil-geometry forcing."))
        imag(term.scale) == 0.0 || throw(ArgumentError("auto_center_frame requires real-scaled coil sources (got $(term.scale))."))
        cfg = ForcingTerms.CoilConfig(term.ctrl)
        mtheta_coil, nzeta_coil = max(mtheta_coil, cfg.mtheta_coil), max(nzeta_coil, cfg.nzeta_coil)
        sc = real(term.scale)
        for cs in ForcingTerms.load_coil_sets(cfg, ffs.nlow; equil=ffs.equil)
            push!(coils, sc == 1.0 ? cs : CoilSet(cs.name, cs.ncoil, cs.s, cs.nw, cs.nsec, cs.x, cs.y, cs.z, sc .* cs.currents))
        end
    end
    mtheta_coil == 0 && (mtheta_coil = ForcingTerms.ForcingTermsControl().mtheta_coil)
    return coils, mtheta_coil, nzeta_coil
end

"""
    auto_center_frame(resp::PlasmaResponse, coil_sets::AbstractVector{CoilSet}; kwargs...) -> NamedTuple
    auto_center_frame(resp::PlasmaResponse, rmp::ForcingTerms.RMPField; equilibrium_coils=CoilSet[], kwargs...) -> NamedTuple

Iteratively re-center the coil frame onto the plasma's `n = 1` shifted/tilted magnetic axis without
recomputing `resp`. Intermediate iterations use a cached `n = 1` boundary grid and single-surface
linear response; full [`perturbed_equilibrium`](@ref) runs once on convergence. Physical frame
recentering requires including the axisymmetric equilibrium PF coils alongside the RMP coils.
Returns `(; pe, total_shift, residual_shift, coil_sets, iterations, converged)`.
"""
function auto_center_frame(
    resp::PlasmaResponse, coil_sets::AbstractVector{CoilSet};
    mtheta_coil::Int=480, nzeta_coil::Int=0, max_iter::Int=5, tol_m::Real=1e-5, tol_rad::Real=1e-5,
    regularization_width::Real=0.0, psi_eval::Union{Nothing,Real}=nothing, ntheta::Union{Nothing,Int}=nothing, verbose::Bool=false
)
    isempty(coil_sets) && throw(ArgumentError("auto_center_frame requires at least one CoilSet."))
    max_iter >= 1 || throw(ArgumentError("`max_iter` must be >= 1 (got $max_iter)."))
    ffs = resp.ffs
    equil, solution = ffs.equil, ffs.solution
    (!isempty(resp.permeability_flux) && solution !== nothing) ||
        throw(ArgumentError("auto_center_frame requires a PlasmaResponse with populated operators and ξ solution."))

    cols = findall(==(1), resp.n_modes)
    length(cols) >= 2 || throw(ArgumentError("auto_center_frame requires at least two n = 1 poloidal modes (got $(length(cols)))."))
    m_n1 = resp.m_modes[cols]

    npsi = size(solution.u_store, 4)
    psi_grid = solution.psi_store[1:npsi]
    idx, psi_use, psi_sing = _select_shift_node(resp, psi_grid, psi_eval)
    if psi_eval === nothing && idx == 1 && iszero(@view solution.u_store[cols, :, 1, 1]) && npsi >= 2
        idx, psi_use = 2, psi_grid[2]
    end
    psi_use >= psi_sing &&
        @warn "auto_center_frame: ψ_N = $(round(psi_use; sigdigits=4)) lies at or outside the first n = 1 rational (ψ_s = $(round(psi_sing; sigdigits=4)))."

    # Cached n = 1 boundary grid, single-surface readout operator M_n1, and rigid-shift basis
    M_n1 = (@view solution.u_store[cols, :, 1, idx]) * (resp.flux_matrix \ (@view resp.permeability_flux[:, cols]))
    g_R, g_T = _eval_shift_modes(equil, m_n1, psi_use, (:R, :tilt); n=1, ntheta=ntheta)
    basis_qr = qr(hcat(g_R, g_T))
    ft_ctrl = ForcingTerms.ForcingTermsControl(; forcing_data_format="coil", mtheta_coil, nzeta_coil)
    forcing_grid = ForcingTerms.CoilForcingGrid(equil, ForcingTerms.CoilConfig(ft_ctrl), 1; psi=ffs.psilim)
    phi_x_n1, xi_n1 = Vector{ComplexF64}(undef, length(cols)), Vector{ComplexF64}(undef, length(cols))

    function eval_shift(coils::Vector{CoilSet})::AxisShiftResult
        modes_n1 = ForcingTerms.coil_forcing_modes(coils, forcing_grid, 1, ffs.mlow, ffs.mhigh)
        @inbounds for k in eachindex(modes_n1)
            phi_x_n1[k] = modes_n1[k].amplitude
        end
        return _project_shift(mul!(xi_n1, M_n1, phi_x_n1), basis_qr, g_R, g_T, equil, psi_use)
    end

    orig_coils = cur_coils = Vector{CoilSet}(coil_sets)
    tol_m_f, tol_rad_f = Float64(tol_m), Float64(tol_rad)
    total_dX = total_dY = total_dtheta_x = total_dtheta_y = 0.0
    residual_shift = eval_shift(cur_coils)
    is_conv(s) = hypot(s.dX, s.dY) <= tol_m_f && hypot(s.dtheta_x, s.dtheta_y) <= tol_rad_f
    converged, iterations = is_conv(residual_shift), 0

    for iter in 1:max_iter
        converged && break
        iterations = iter
        # Rotate current-frame translation step back into machine frame: Δt_lab = R_x(θ_x) R_y(θ_y) δt
        sx, cx = sincos(total_dtheta_x)
        sy, cy = sincos(total_dtheta_y)
        total_dX += cy * residual_shift.dX
        total_dY += cx * residual_shift.dY + sx * sy * residual_shift.dX
        total_dtheta_x += residual_shift.dtheta_x
        total_dtheta_y += residual_shift.dtheta_y

        cum = AxisShiftResult(total_dX, total_dY, total_dtheta_x, total_dtheta_y, 0im, 0im, psi_use, residual_shift.residual)
        cur_coils = transform_coil_sets(orig_coils, cum; inverse=true)
        residual_shift = eval_shift(cur_coils)
        converged = is_conv(residual_shift)
        verbose && @info @sprintf(
            "auto_center_frame iter %d: cum (ΔX=%.3f mm, ΔY=%.3f mm, Δθx=%.3f mrad, Δθy=%.3f mrad) | rem (%.2e m, %.2e rad)",
            iter, 1e3 * total_dX, 1e3 * total_dY, 1e3 * total_dtheta_x, 1e3 * total_dtheta_y,
            hypot(residual_shift.dX, residual_shift.dY), hypot(residual_shift.dtheta_x, residual_shift.dtheta_y)
        )
    end

    converged || @warn "auto_center_frame did not converge in $max_iter iterations " *
          "(rem = $(@sprintf("%.2e", hypot(residual_shift.dX, residual_shift.dY))) m, " *
          "$(@sprintf("%.2e", hypot(residual_shift.dtheta_x, residual_shift.dtheta_y))) rad). " *
          "Ensure equilibrium PF coils are included alongside the RMP coils."

    pe = perturbed_equilibrium(resp, ForcingTerms.RMPSource(ft_ctrl, 1.0 + 0.0im); regularization_width, verbose=false, coil_sets=cur_coils)
    h, R0 = equil.params.bt_sign * equil.params.ip_sign, equil.ro
    total_shift = AxisShiftResult(
        total_dX, total_dY, total_dtheta_x, total_dtheta_y,
        complex(total_dX, -h * total_dY), complex(-R0 * total_dtheta_y, -h * R0 * total_dtheta_x),
        psi_use, residual_shift.residual
    )
    return (; pe, total_shift, residual_shift, coil_sets=cur_coils, iterations, converged)
end

function auto_center_frame(resp::PlasmaResponse, rmp::ForcingTerms.RMPField; equilibrium_coils::AbstractVector{CoilSet}=CoilSet[], kwargs...)
    coils, mtheta_coil, nzeta_coil = _extract_rmp_coil_sets(resp.ffs, rmp)
    return auto_center_frame(resp, isempty(equilibrium_coils) ? coils : vcat(coils, equilibrium_coils); mtheta_coil, nzeta_coil, kwargs...)
end
