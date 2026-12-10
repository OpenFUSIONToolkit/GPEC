# AxisShift.jl: n = 1 rigid-body axis shift/tilt readout and iterative coil-frame centering
# for PerturbedEquilibrium (Halpern et al. 2025 frame-invariance / magnetic-axis displacement).

const _AXIS_SHIFT_R2_FLOOR = 1e-30
const _AXIS_SHIFT_DEFAULT_PSI = 0.01
const _AXIS_SHIFT_SING_FRAC = 0.2

"""
    AxisShiftResult

Rigid-body `n = 1` shift and tilt of the plasma extracted by [`compute_axis_shift`](@ref). Tilts are
right-handed rotations about the machine Cartesian origin `(0, 0, 0)` (matching [`transform_coil_sets`](@ref)).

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

# Resolve and validate poloidal sampling count against Nyquist limit for `m_modes`.
function _resolve_shift_ntheta(m_modes::AbstractVector{<:Integer}, ntheta::Union{Nothing,Int})::Int
    max_m = isempty(m_modes) ? 0 : maximum(abs, m_modes)
    min_ntheta = 2 * max_m + 1
    if ntheta === nothing
        return max(256, nextpow(2, max(min_ntheta, 2)))
    end
    ntheta >= min_ntheta ||
        throw(ArgumentError("`ntheta` ($ntheta) must exceed 2 * max|m| ($(2 * max_m)) to avoid poloidal aliasing."))
    return ntheta
end

# Extract Fourier modes `m_modes` from an in-place FFT of a length-ntheta poloidal array (1/ntheta normalized).
function _extract_fft_modes!(vals::Vector{ComplexF64}, m_modes::AbstractVector{<:Integer})::Vector{ComplexF64}
    ntheta = length(vals)
    FFTW.fft!(vals)
    inv_nt = 1.0 / ntheta
    out = Vector{ComplexF64}(undef, length(m_modes))
    @inbounds for (idx, m) in enumerate(m_modes)
        out[idx] = vals[mod(m, ntheta)+1] * inv_nt
    end
    return out
end

# Evaluate both `:R` and `:tilt` rigid-shift mode vectors in a single θ-sweep over the 2D geometry splines.
function _rigid_shift_modes_pair(
    equil::Equilibrium.PlasmaEquilibrium,
    m_modes::AbstractVector{<:Integer},
    psi::Float64;
    n::Int=1,
    ntheta::Union{Nothing,Int}=nothing
)::Tuple{Vector{ComplexF64},Vector{ComplexF64}}
    nt = _resolve_shift_ntheta(m_modes, ntheta)
    R0 = equil.ro
    Z0 = equil.zo
    hint = (Ref(1), Ref(1))
    vals_R = Vector{ComplexF64}(undef, nt)
    vals_T = Vector{ComplexF64}(undef, nt)
    dtn = 1.0 / nt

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
        eta = 2π * (tn + off)
        eta_t = 2π * (1.0 + off_t)
        s_eta, c_eta = sincos(eta)
        R = R0 + r * c_eta
        Z = Z0 + r * s_eta
        R_t = r_t * c_eta - r * s_eta * eta_t
        Z_t = r_t * s_eta + r * c_eta * eta_t

        inv_jac = (2π * R) / jac
        g_R = inv_jac * Z_t
        g_Z = -inv_jac * R_t
        phase = cis(-n * nu)
        vals_R[k] = g_R * phase
        vals_T[k] = ((R * g_Z - Z * g_R) / R0) * phase
    end

    return _extract_fft_modes!(vals_R, m_modes), _extract_fft_modes!(vals_T, m_modes)
end

"""
    rigid_shift_modes(equil, m_modes, psi; dir=:R, n=1, ntheta=nothing) -> Vector{ComplexF64}

Poloidal Fourier modes of the contravariant radial displacement `ξ^ψ = ξ · ∇ψ` for a unit
axisymmetric-torus rigid displacement in JPEC's `e^{+i(mθ - nζ)}` convention on surface `psi`.

`dir` selects the basis mode:

  - `:R`: horizontal shift `(∇ψ · ê_R) e^{-inν}` (rigid for `n = 1`)
  - `:Z`: vertical shift `(∇ψ · ê_Z) e^{-inν}` (rigid for `n = 0`)
  - `:tilt`: rigid rotation about the machine origin `(R (∇ψ · ê_Z) − Z (∇ψ · ê_R)) / R₀ · e^{-inν}` (rigid for `n = 1`)
"""
function rigid_shift_modes(
    equil::Equilibrium.PlasmaEquilibrium,
    m_modes::AbstractVector{<:Integer},
    psi::Real;
    dir::Symbol=:R,
    n::Int=1,
    ntheta::Union{Nothing,Int}=nothing
)::Vector{ComplexF64}
    dir in (:R, :Z, :tilt) || throw(ArgumentError("`dir` must be :R, :Z, or :tilt (got :$dir)."))
    nt = _resolve_shift_ntheta(m_modes, ntheta)

    psi_f = Float64(psi)
    R0 = equil.ro
    Z0 = equil.zo
    hint = (Ref(1), Ref(1))
    vals = Vector{ComplexF64}(undef, nt)
    dtn = 1.0 / nt

    @inbounds for k in 1:nt
        tn = (k - 1) * dtn
        pt = (psi_f, tn)
        r2 = equil.rzphi_rsquared(pt; hint=hint)
        r2_t = equil.rzphi_rsquared(pt; deriv=DerivOp(0, 1), hint=hint)
        off = equil.rzphi_offset(pt; hint=hint)
        off_t = equil.rzphi_offset(pt; deriv=DerivOp(0, 1), hint=hint)
        nu = equil.rzphi_nu(pt; hint=hint)
        jac = equil.rzphi_jac(pt; hint=hint)

        r = sqrt(max(r2, _AXIS_SHIFT_R2_FLOOR))
        r_t = r2_t / (2.0 * r)
        eta = 2π * (tn + off)
        eta_t = 2π * (1.0 + off_t)
        s_eta, c_eta = sincos(eta)
        R = R0 + r * c_eta
        inv_jac = (2π * R) / jac

        g_val = if dir === :R
            Z_t = r_t * s_eta + r * c_eta * eta_t
            inv_jac * Z_t
        elseif dir === :Z
            R_t = r_t * c_eta - r * s_eta * eta_t
            -inv_jac * R_t
        else
            Z = Z0 + r * s_eta
            R_t = r_t * c_eta - r * s_eta * eta_t
            Z_t = r_t * s_eta + r * c_eta * eta_t
            g_R = inv_jac * Z_t
            g_Z = -inv_jac * R_t
            (R * g_Z - Z * g_R) / R0
        end
        vals[k] = g_val * cis(-n * nu)
    end

    return _extract_fft_modes!(vals, m_modes)
end

# Locate first n = 1 rational surface on `resp`, or `psi_end` if none lies in the domain.
function _first_n1_rational_psi(resp::PlasmaResponse, psi_end::Float64)::Float64
    pmin = Inf
    for (p, n) in zip(resp.rational_psi, resp.rational_n)
        n == 1 && p < pmin && (pmin = p)
    end
    if !isfinite(pmin)
        for s in resp.ffs.surfaces
            1 in s.n && s.psifac < pmin && (pmin = s.psifac)
        end
    end
    return isfinite(pmin) ? pmin : psi_end
end

# Resolve the radial grid index and ψ_N at which to project the n = 1 rigid-body displacement.
function _select_axis_shift_node(
    resp::PlasmaResponse, psi_grid::Vector{Float64}, psi_eval::Union{Nothing,Real}
)::Tuple{Int,Float64,Float64}
    psi_first_sing = _first_n1_rational_psi(resp, psi_grid[end])
    psi_target = if psi_eval === nothing
        clamp(min(_AXIS_SHIFT_DEFAULT_PSI, _AXIS_SHIFT_SING_FRAC * psi_first_sing), psi_grid[1], psi_grid[end])
    else
        pf = Float64(psi_eval)
        psi_grid[1] <= pf <= psi_grid[end] ||
            throw(ArgumentError("`psi_eval` ($pf) lies outside `psi_grid` [$(psi_grid[1]), $(psi_grid[end])]."))
        pf
    end
    idx = argmin(i -> abs(psi_grid[i] - psi_target), eachindex(psi_grid))
    return idx, psi_grid[idx], psi_first_sing
end

# Project one n = 1 ξ^ψ slice onto precomputed (g_R, g_T) and unpack 4-DOF rigid shift/tilt.
function _project_axis_shift(
    xi_n1::AbstractVector{ComplexF64},
    basis_qr,
    g_R::Vector{ComplexF64},
    g_T::Vector{ComplexF64},
    equil::Equilibrium.PlasmaEquilibrium,
    psi_use::Float64
)::AxisShiftResult
    coeffs = basis_qr \ xi_n1
    c_R = coeffs[1]
    c_tilt = coeffs[2]

    # SFL→machine handedness: φ_phys = -helicity * (ζ + ν), so e^{-i(ζ+ν)} = cos(φ_phys) + i·helicity·sin(φ_phys)
    helicity = equil.params.bt_sign * equil.params.ip_sign
    dX = real(c_R)
    dY = -helicity * imag(c_R)
    dtheta_y = -real(c_tilt) / equil.ro
    dtheta_x = -helicity * imag(c_tilt) / equil.ro

    xi_norm = norm(xi_n1)
    residual = if xi_norm > 0.0
        acc = 0.0
        @inbounds for i in eachindex(xi_n1)
            acc += abs2(xi_n1[i] - c_R * g_R[i] - c_tilt * g_T[i])
        end
        sqrt(acc) / xi_norm
    else
        0.0
    end
    return AxisShiftResult(dX, dY, dtheta_x, dtheta_y, c_R, c_tilt, psi_use, residual)
end

"""
    compute_axis_shift(pe::PerturbedEquilibriumState; psi_eval=nothing, ntheta=nothing) -> AxisShiftResult

Extract the 4-DOF `n = 1` rigid-body translation `(dX, dY)` and tilt `(dtheta_x, dtheta_y)` (about
the machine origin) from `pe.xi_modes.psi` via least-squares projection onto the exact `:R` and
`:tilt` rigid modes at `psi_eval`.

Defaults to `psi_eval = clamp(min(0.01, 0.2 * ψ_first_sing), psi_grid[1], psi_grid[end])`, avoiding
first-knot geometry-spline noise near `ψ = 1e-4` while staying well inside the first `n = 1` rational.
"""
function compute_axis_shift(
    pe::PerturbedEquilibriumState;
    psi_eval::Union{Nothing,Real}=nothing,
    ntheta::Union{Nothing,Int}=nothing
)::AxisShiftResult
    pe.xi_modes === nothing &&
        throw(ArgumentError("compute_axis_shift requires reconstructed `pe.xi_modes` (none present on this state)."))
    resp = pe.response
    ffs = resp.ffs
    equil = ffs.equil

    cols = findall(==(1), resp.n_modes)
    isempty(cols) &&
        throw(ArgumentError("compute_axis_shift requires n = 1 modes (solve has n ∈ $(ffs.nlow):$(ffs.nhigh))."))
    m_n1 = resp.m_modes[cols]
    length(m_n1) >= 2 ||
        throw(ArgumentError("compute_axis_shift requires at least two n = 1 poloidal modes (got $(length(m_n1)))."))
    (-1 in m_n1 && 1 in m_n1) ||
        @warn "compute_axis_shift: n = 1 mode band ($(first(m_n1)):$(last(m_n1))) omits m = ±1; shift/tilt separation may be rank-deficient."

    psi_grid = pe.psi_grid
    idx, psi_use, psi_first_sing = _select_axis_shift_node(resp, psi_grid, psi_eval)
    xi_psi = pe.xi_modes.psi::Matrix{ComplexF64}
    xi_n1 = @view xi_psi[idx, cols]
    # On a unit-start solve with raised qlow, node 1 has ξ^ψ(ψ₀) = 0; step to node 2 when auto-selecting
    if psi_eval === nothing && idx == 1 && iszero(xi_n1) && length(psi_grid) >= 2
        idx = 2
        psi_use = psi_grid[idx]
        xi_n1 = @view xi_psi[idx, cols]
    end
    psi_use >= psi_first_sing &&
        @warn "compute_axis_shift: evaluation surface ψ_N = $(round(psi_use; sigdigits=4)) lies at or outside the first n = 1 rational (ψ_s = $(round(psi_first_sing; sigdigits=4))); shielding currents may contaminate the rigid-shift projection."

    g_R, g_T = _rigid_shift_modes_pair(equil, m_n1, psi_use; n=1, ntheta=ntheta)
    return _project_axis_shift(xi_n1, qr(hcat(g_R, g_T)), g_R, g_T, equil, psi_use)
end

"""
    transform_coil_sets(coil_sets, shift::AxisShiftResult; inverse=true) -> Vector{CoilSet}

Apply the rigid-body translation `(dX, dY)` and tilt `(dtheta_x, dtheta_y)` of `shift` to every
conductor in `coil_sets`. With `inverse = true` (default), moves coils into the plasma-centered frame
(`r → R_y(-θ_y) R_x(-θ_x) (r - Δr)`); with `inverse = false`, applies the exact forward inverse
(`r → R_x(θ_x) R_y(θ_y) r + Δr`).
"""
function transform_coil_sets(
    coil_sets::AbstractVector{CoilSet},
    shift::AxisShiftResult;
    inverse::Bool=true
)::Vector{CoilSet}
    sgn = inverse ? -1.0 : 1.0
    dx = sgn * shift.dX
    dy = sgn * shift.dY
    ax = sgn * shift.dtheta_x
    ay = sgn * shift.dtheta_y
    sx, cx = sincos(ax)
    sy, cy = sincos(ay)

    out = Vector{CoilSet}(undef, length(coil_sets))
    for (ics, cs) in enumerate(coil_sets)
        nx = similar(cs.x)
        ny = similar(cs.y)
        nz = similar(cs.z)
        if inverse
            # Inverse transform: translate first, then R_x(-θ_x), then R_y(-θ_y)
            @inbounds for idx in eachindex(cs.x)
                x1 = cs.x[idx] + dx
                y1 = cs.y[idx] + dy
                z1 = cs.z[idx]
                y2 = cx * y1 - sx * z1
                z2 = sx * y1 + cx * z1
                nx[idx] = cy * x1 + sy * z2
                ny[idx] = y2
                nz[idx] = -sy * x1 + cy * z2
            end
        else
            # Forward transform: R_y(θ_y), then R_x(θ_x), then translate
            @inbounds for idx in eachindex(cs.x)
                x0 = cs.x[idx]
                y0 = cs.y[idx]
                z0 = cs.z[idx]
                x1 = cy * x0 + sy * z0
                z1 = -sy * x0 + cy * z0
                y2 = cx * y0 - sx * z1
                z2 = sx * y0 + cx * z1
                nx[idx] = x1 + dx
                ny[idx] = y2 + dy
                nz[idx] = z2
            end
        end
        out[ics] = CoilSet(cs.name, cs.ncoil, cs.s, cs.nw, cs.nsec, nx, ny, nz, copy(cs.currents))
    end
    return out
end

# Extract real-scaled CoilSets and coil-grid resolution from a coil-based RMPField.
function _extract_rmp_coil_sets(ffs::ForceFreeStatesResult, rmp::ForcingTerms.RMPField)
    terms = ForcingTerms._rmp_terms(rmp)
    coils = CoilSet[]
    mtheta_coil = 0
    nzeta_coil = 0
    for term in terms
        term isa ForcingTerms.RMPSource && term.ctrl.forcing_data_format == "coil" ||
            throw(ArgumentError("auto_center_frame requires coil-geometry forcing (cannot re-evaluate file/spectrum forcings in a shifted frame)."))
        imag(term.scale) == 0.0 ||
            throw(ArgumentError("auto_center_frame requires real-scaled coil sources (got complex scale $(term.scale))."))
        cfg = ForcingTerms.CoilConfig(term.ctrl)
        mtheta_coil = max(mtheta_coil, cfg.mtheta_coil)
        nzeta_coil = max(nzeta_coil, cfg.nzeta_coil)
        loaded = ForcingTerms.load_coil_sets(cfg, ffs.nlow; equil=ffs.equil)
        sc = real(term.scale)
        if sc == 1.0
            append!(coils, loaded)
        else
            for cs in loaded
                push!(coils, CoilSet(cs.name, cs.ncoil, cs.s, cs.nw, cs.nsec, cs.x, cs.y, cs.z, sc .* cs.currents))
            end
        end
    end
    mtheta_coil == 0 && (mtheta_coil = ForcingTerms.ForcingTermsControl().mtheta_coil)
    return coils, mtheta_coil, nzeta_coil
end

"""
    auto_center_frame(resp::PlasmaResponse, coil_sets::AbstractVector{CoilSet}; kwargs...) -> NamedTuple
    auto_center_frame(resp::PlasmaResponse, rmp::ForcingTerms.RMPField; equilibrium_coils=CoilSet[], kwargs...) -> NamedTuple

Iteratively re-center the coil coordinate frame onto the plasma's shifted and tilted `n = 1` magnetic
axis without recomputing `resp`. Intermediate iterations evaluate only `n = 1` Biot-Savart on a cached
boundary grid and project a single-surface linear response; full [`perturbed_equilibrium`](@ref)
reconstruction runs once on the final centered coil set.

Physical frame recentering requires the full active coil set (RMP coils plus axisymmetric equilibrium
PF coils); moving only non-axisymmetric RMP coils will not cancel a frame shift driven by PF coils.
Returns `(; pe, total_shift, residual_shift, coil_sets, iterations, converged)`.
"""
function auto_center_frame(
    resp::PlasmaResponse,
    coil_sets::AbstractVector{CoilSet};
    mtheta_coil::Int=480,
    nzeta_coil::Int=0,
    max_iter::Int=5,
    tol_m::Real=1e-5,
    tol_rad::Real=1e-5,
    regularization_width::Real=0.0,
    psi_eval::Union{Nothing,Real}=nothing,
    ntheta::Union{Nothing,Int}=nothing,
    verbose::Bool=false
)
    isempty(coil_sets) && throw(ArgumentError("auto_center_frame requires at least one CoilSet."))
    max_iter >= 1 || throw(ArgumentError("`max_iter` must be >= 1 (got $max_iter)."))
    ffs = resp.ffs
    equil = ffs.equil
    (!isempty(resp.permeability_flux) && ffs.solution !== nothing) ||
        throw(ArgumentError("auto_center_frame requires a PlasmaResponse with populated operators and ξ solution."))

    cols = findall(==(1), resp.n_modes)
    isempty(cols) &&
        throw(ArgumentError("auto_center_frame requires n = 1 modes (solve has n ∈ $(ffs.nlow):$(ffs.nhigh))."))
    m_n1 = resp.m_modes[cols]
    length(m_n1) >= 2 ||
        throw(ArgumentError("auto_center_frame requires at least two n = 1 poloidal modes (got $(length(m_n1)))."))

    # Precompute cached n = 1 boundary grid, single-surface readout operator M_n1, and rigid-shift basis once
    solution = ffs.solution
    npsi = size(solution.u_store, 4)
    psi_grid = solution.psi_store[1:npsi]
    idx, psi_use, psi_first_sing = _select_axis_shift_node(resp, psi_grid, psi_eval)
    if psi_eval === nothing && idx == 1 && iszero(@view solution.u_store[cols, :, 1, 1]) && npsi >= 2
        idx = 2
        psi_use = psi_grid[idx]
    end
    psi_use >= psi_first_sing &&
        @warn "auto_center_frame: evaluation surface ψ_N = $(round(psi_use; sigdigits=4)) lies at or outside the first n = 1 rational (ψ_s = $(round(psi_first_sing; sigdigits=4)))."

    M_n1 = (@view solution.u_store[cols, :, 1, idx]) * (resp.flux_matrix \ (@view resp.permeability_flux[:, cols]))
    g_R, g_T = _rigid_shift_modes_pair(equil, m_n1, psi_use; n=1, ntheta=ntheta)
    basis_qr = qr(hcat(g_R, g_T))

    ft_ctrl = ForcingTerms.ForcingTermsControl(; forcing_data_format="coil", mtheta_coil, nzeta_coil)
    forcing_grid = ForcingTerms.CoilForcingGrid(equil, ForcingTerms.CoilConfig(ft_ctrl), 1; psi=ffs.psilim)
    phi_x_n1 = Vector{ComplexF64}(undef, length(cols))
    xi_n1 = Vector{ComplexF64}(undef, length(cols))

    function eval_shift(coils::Vector{CoilSet})::AxisShiftResult
        modes_n1 = ForcingTerms.coil_forcing_modes(coils, forcing_grid, 1, ffs.mlow, ffs.mhigh)
        @inbounds for k in eachindex(modes_n1)
            phi_x_n1[k] = modes_n1[k].amplitude
        end
        mul!(xi_n1, M_n1, phi_x_n1)
        return _project_axis_shift(xi_n1, basis_qr, g_R, g_T, equil, psi_use)
    end

    orig_coils = Vector{CoilSet}(coil_sets)
    cur_coils = orig_coils
    tol_m_f = Float64(tol_m)
    tol_rad_f = Float64(tol_rad)

    total_dX = 0.0
    total_dY = 0.0
    total_dtheta_x = 0.0
    total_dtheta_y = 0.0
    residual_shift = eval_shift(cur_coils)
    converged = hypot(residual_shift.dX, residual_shift.dY) <= tol_m_f &&
                hypot(residual_shift.dtheta_x, residual_shift.dtheta_y) <= tol_rad_f
    iterations = 0

    for iter in 1:max_iter
        converged && break
        iterations = iter

        # Rotate the current-frame translation step back into the machine frame: Δt_lab = R_x(θ_x) R_y(θ_y) δt
        sx, cx = sincos(total_dtheta_x)
        sy, cy = sincos(total_dtheta_y)
        dx_cur = residual_shift.dX
        dy_cur = residual_shift.dY
        total_dX += cy * dx_cur
        total_dY += cx * dy_cur + sx * sy * dx_cur
        total_dtheta_x += residual_shift.dtheta_x
        total_dtheta_y += residual_shift.dtheta_y

        cum = AxisShiftResult(total_dX, total_dY, total_dtheta_x, total_dtheta_y,
            zero(ComplexF64), zero(ComplexF64), psi_use, residual_shift.residual)
        cur_coils = transform_coil_sets(orig_coils, cum; inverse=true)
        residual_shift = eval_shift(cur_coils)
        converged = hypot(residual_shift.dX, residual_shift.dY) <= tol_m_f &&
                    hypot(residual_shift.dtheta_x, residual_shift.dtheta_y) <= tol_rad_f
        if verbose
            @info @sprintf(
                "auto_center_frame iter %d: cum (ΔX=%.3f mm, ΔY=%.3f mm, Δθx=%.3f mrad, Δθy=%.3f mrad) | rem (%.2e m, %.2e rad)",
                iter, 1e3 * total_dX, 1e3 * total_dY, 1e3 * total_dtheta_x, 1e3 * total_dtheta_y,
                hypot(residual_shift.dX, residual_shift.dY), hypot(residual_shift.dtheta_x, residual_shift.dtheta_y)
            )
        end
    end

    converged || @warn "auto_center_frame did not converge in $max_iter iterations " *
          "(remaining shift = $(@sprintf("%.2e", hypot(residual_shift.dX, residual_shift.dY))) m, " *
          "tilt = $(@sprintf("%.2e", hypot(residual_shift.dtheta_x, residual_shift.dtheta_y))) rad). " *
          "Ensure the equilibrium PF coils are included alongside the RMP coils."

    rmp_stub = ForcingTerms.RMPSource(ft_ctrl, 1.0 + 0.0im)
    pe = perturbed_equilibrium(resp, rmp_stub; regularization_width, verbose=false, coil_sets=cur_coils)

    helicity = equil.params.bt_sign * equil.params.ip_sign
    R0 = equil.ro
    total_shift = AxisShiftResult(
        total_dX, total_dY, total_dtheta_x, total_dtheta_y,
        complex(total_dX, -helicity * total_dY),
        complex(-R0 * total_dtheta_y, -helicity * R0 * total_dtheta_x),
        psi_use, residual_shift.residual
    )
    return (; pe, total_shift, residual_shift, coil_sets=cur_coils, iterations, converged)
end

function auto_center_frame(
    resp::PlasmaResponse,
    rmp::ForcingTerms.RMPField;
    equilibrium_coils::AbstractVector{CoilSet}=CoilSet[],
    kwargs...
)
    coils, mtheta_coil, nzeta_coil = _extract_rmp_coil_sets(resp.ffs, rmp)
    all_coils = isempty(equilibrium_coils) ? coils : vcat(coils, equilibrium_coils)
    return auto_center_frame(resp, all_coils; mtheta_coil, nzeta_coil, kwargs...)
end
