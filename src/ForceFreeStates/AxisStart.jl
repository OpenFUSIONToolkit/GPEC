# Variational regular-subspace core cap on [0, ψ₀] for the ideal Euler-Lagrange axis boundary condition.
# Condenses δW over [0, ψ₀] onto ψ₀ in the regular radial basis φ_0(x) = x^{e_m}, φ_1(x) = x^{e_m}(1 - x²)
# (x = √(ψ / ψ₀), e_m = |m| for m ≠ 0, e_0 = 2), dropping from P = 1 to P = 0 (W_cap = K_bb) whenever
# no interior spline knots lie inside (0, ψ₀) or K_ii is indefinite or near-singular.

const _AXIS_CAP_DIAG_FLOOR = 1e-300
const _AXIS_RATIONAL_SCAN_PTS = 16
const _AXIS_EXTRAP_WARN_PSI = 0.05

"""
    AxisCapResult

Variational core-cap boundary condition on `[0, ψ₀]` returned by [`compute_axis_cap`](@ref).

## Fields

  - `W_cap::Union{Nothing,Matrix{ComplexF64}}` - Hermitian core stiffness at `ψ₀` (`U2 = W_cap * U1`), or `nothing` when guarded.
  - `core_nneg::Int` - Negative-eigenvalue count of `K_ii` before any `P = 0` drop (diagnostic; not added to `nzero`).
  - `U1::Matrix{ComplexF64}` - Displacement block at `ψ₀` (`zeros` when guarded).
  - `U2::Matrix{ComplexF64}` - Conjugate-momentum block at `ψ₀` (`I` when guarded).
  - `p0_fallback::Bool` - `true` when indefinite or near-singular `K_ii` caused a drop to `P = 0` (`W_cap = K_bb`).
  - `guard_reason::Symbol` - `:none`, `:excised_core`, `:inner_rational`, or `:kinetic_active`.
"""
struct AxisCapResult
    W_cap::Union{Nothing,Matrix{ComplexF64}}
    core_nneg::Int
    U1::Matrix{ComplexF64}
    U2::Matrix{ComplexF64}
    p0_fallback::Bool
    guard_reason::Symbol
end

function _axis_cap_guard_message(reason::Symbol)::String
    reason === :excised_core && return "core excised below starting surface"
    reason === :inner_rational && return "an active rational surface lies inside [0, ψ₀]"
    reason === :kinetic_active && return "kinetic forces are not suppressed inside [0, ψ₀]"
    return string(reason)
end

# Guard when `qlow` excised the core (`intr.psilow > profiles.xs[1]`), kinetic forces are active,
# or an active rational surface q(ψ) = m / n lies inside [profiles.xs[1], psi0].
function _axis_cap_guard(profiles::Equilibrium.ProfileSplines, intr::ForceFreeStatesInternal, psi0::Float64, kinetic_active::Bool)::Symbol
    kinetic_active && return :kinetic_active
    x1 = profiles.xs[1]
    intr.psilow > x1 && return :excised_core
    for s in @view intr.sing[1:intr.msing]
        s.psifac <= psi0 && any(m -> intr.mlow <= m <= intr.mhigh, s.m) && return :inner_rational
    end

    hint = Ref(1)
    q_min = q_max = profiles.q_spline.y[1]
    if psi0 > x1
        @inbounds for i in 2:profiles.npts
            profiles.xs[i] > psi0 && break
            q_min, q_max = min(q_min, profiles.q_spline.y[i]), max(q_max, profiles.q_spline.y[i])
        end
        for k in 1:_AXIS_RATIONAL_SCAN_PTS
            qk = profiles.q_spline(x1 + (psi0 - x1) * (k / _AXIS_RATIONAL_SCAN_PTS); hint=hint)
            q_min, q_max = min(q_min, qk), max(q_max, qk)
        end
    end
    for n in intr.nlow:intr.nhigh
        n == 0 && continue
        lo, hi = minmax(n * q_min, n * q_max)
        max(intr.mlow, ceil(Int, lo - 1e-11)) <= min(intr.mhigh, floor(Int, hi + 1e-11)) && return :inner_rational
    end
    return :none
end

# Extract one Hermitian (F, K, K†, G) block for toroidal mode `n_val` (F̄ and L are block-diagonal in n).
function _extract_fkg_block!(Fb, Kb, Kb_adj, Gb, L_buf, K_buf, G_buf, mlow::Int, n_val::Int, q::Float64, r::UnitRange{Int})
    @views begin
        Lb = LowerTriangular(L_buf[r, r])
        mul!(Fb, Lb, adjoint(Lb))
        Kb .= K_buf[r, r]
        Gb .= G_buf[r, r]
    end
    @inbounds for j in axes(Fb, 2), i in axes(Fb, 1)
        sfi = Float64(mlow + i - 1) - q * Float64(n_val)
        sfj = Float64(mlow + j - 1) - q * Float64(n_val)
        Fb[i, j] *= sfi * sfj
        Kb[i, j] *= sfi
    end
    hermitianpart!(Fb)
    hermitianpart!(Gb)
    adjoint!(Kb_adj, Kb)
    return nothing
end

# Closed-form sub-cap inner product ⟨x^{p_i}, x^{q_j}⟩ on [0, x_s] under leading-order near-axis scaling.
function _subcap_monomial!(M::Matrix{ComplexF64}, Fb, Kb, Kb_adj, Gb, p, q, s, x_s::Float64, alpha_eq::Float64)
    inv_alpha = 1.0 / alpha_eq
    @inbounds for j in eachindex(q), i in eachindex(p)
        pi, qj, pq, cross = p[i], q[j], p[i] + q[j], Int(s[i] != s[j])
        M[i, j] = x_s^pq * (
            (pi * qj * inv_alpha / (pq + s[i] + s[j])) * Fb[i, j] +
            (pi * Kb[i, j] + qj * Kb_adj[i, j]) / (pq - cross) +
            (alpha_eq / (pq + cross)) * Gb[i, j]
        )
    end
    return M
end

function _accum_quad!(Out::Matrix{ComplexF64}, Fb, Kb, Kb_adj, Gb, φa, dφa, φb, dφb, w::Float64)
    @inbounds for j in eachindex(φb), i in eachindex(φa)
        Out[i, j] += w * (dφa[i] * (Fb[i, j] * dφb[j] + Kb[i, j] * φb[j]) + φa[i] * (Kb_adj[i, j] * dφb[j] + Gb[i, j] * φb[j]))
    end
    return nothing
end

function _lagrangian_basis_from_stiffness(W_cap::Matrix{ComplexF64})
    mpert = size(W_cap, 1)
    U1 = zeros(ComplexF64, mpert, mpert)
    U2 = copy(W_cap)
    @inbounds for j in 1:mpert
        sc = max(norm(@view U2[:, j]), 1.0)
        U1[j, j] = 1.0 / sc
        @views U2[:, j] ./= sc
    end
    return U1, U2
end

# Condense (K_bb, K_bi, K_ii) into (W_cap, core_nneg, U1, U2, p0_fallback), dropping to P = 0 on indefinite/singular K_ii.
function _condense_block_cap!(K_bb::Matrix{ComplexF64}, K_bi::Matrix{ComplexF64}, K_ii::Matrix{ComplexF64}, P::Int, sing_tol::Float64)
    hermitianpart!(K_bb)
    P == 0 && return copy(K_bb), 0, _lagrangian_basis_from_stiffness(K_bb)..., false

    hermitianpart!(K_ii)
    d_i = [1.0 / sqrt(max(abs(K_ii[k, k]), _AXIS_CAP_DIAG_FLOOR)) for k in axes(K_ii, 1)]
    F_eig = eigen!(Hermitian(d_i .* K_ii .* d_i'))
    min_e, max_e = extrema(abs, F_eig.values)
    core_nneg = count(<(-sing_tol * max_e), F_eig.values)
    if core_nneg > 0 || max_e <= 0.0 || min_e <= sing_tol * max_e
        W_cap = copy(K_bb)
        return W_cap, core_nneg, _lagrangian_basis_from_stiffness(W_cap)..., true
    end

    Y = adjoint(F_eig.vectors) * (d_i .* adjoint(K_bi))
    W_cap = copy(K_bb)
    mul!(W_cap, adjoint(Y), Y ./ F_eig.values, -1.0, 1.0)
    hermitianpart!(W_cap)
    return W_cap, 0, _lagrangian_basis_from_stiffness(W_cap)..., false
end

"""
    compute_axis_cap(mats, profiles, intr, psi0; P=nothing, sing_tol=1e-12, kinetic_active=false) -> AxisCapResult

Assemble the variational regular-subspace core cap on `[0, psi0]` (normalized poloidal flux `ψ_N`)
per toroidal mode `n`, combining the closed-form sub-cap integral over `[0, ψ_eq]` (`ψ_eq = profiles.xs[1]`)
with open Gauss-Legendre quadrature over `[ψ_eq, psi0]` and diagonally equilibrated Schur condensation.

Uses `P = 1` (`φ_0 = x^e, φ_1 = x^e(1 - x²)`) when `psi0 > ψ_eq` and `P = 0` (`W_cap = K_bb`) when
`psi0 ≤ ψ_eq`, dropping `P = 1 → 0` (`p0_fallback = true`) if `K_ii` is indefinite or near-singular.
"""
function compute_axis_cap(
    mats::MatrixSplines, profiles::Equilibrium.ProfileSplines, intr::ForceFreeStatesInternal, psi0::Float64;
    P::Union{Nothing,Int}=nothing, sing_tol::Float64=1e-12, kinetic_active::Bool=false
)::AxisCapResult
    psi0 > 0.0 || throw(ArgumentError("`psi0` must be positive (got $psi0)."))
    P === nothing || P in (0, 1) || throw(ArgumentError("`P` must be 0, 1, or nothing (got $P)."))

    N_tot = intr.numpert_total
    reason = _axis_cap_guard(profiles, intr, psi0, kinetic_active)
    if reason !== :none
        return AxisCapResult(nothing, 0, zeros(ComplexF64, N_tot, N_tot), Matrix{ComplexF64}(I, N_tot, N_tot), false, reason)
    end

    psi_eq = max(profiles.xs[1], 0.0)
    x_s = min(sqrt(psi_eq / psi0), 1.0)
    psi_eval_eq = x_s < 1.0 ? psi_eq : psi0
    P_use = P === nothing ? (x_s < 1.0 ? 1 : 0) : P

    mpert, npert = intr.mpert, intr.npert
    e = [m == 0 ? 2 : abs(m) for m in intr.mlow:intr.mhigh]
    e2 = e .+ 2
    s = [m == 0 ? -1 : 0 for m in intr.mlow:intr.mhigh]

    K_bb = [zeros(ComplexF64, mpert, mpert) for _ in 1:npert]
    K_bi = [zeros(ComplexF64, mpert, mpert) for _ in 1:npert]
    K_ii = [zeros(ComplexF64, mpert, mpert) for _ in 1:npert]
    L_buf, K_buf, G_buf = Matrix{ComplexF64}(undef, N_tot, N_tot), Matrix{ComplexF64}(undef, N_tot, N_tot), Matrix{ComplexF64}(undef, N_tot, N_tot)
    Fb, Kb, Kb_adj, Gb = (Matrix{ComplexF64}(undef, mpert, mpert) for _ in 1:4)
    I01 = Matrix{ComplexF64}(undef, mpert, mpert)
    hint_m, hint_q = Ref(1), Ref(1)

    if x_s > 0.0
        mats.ideal.F_spline_lower(vec(L_buf), psi_eval_eq; hint=hint_m)
        mats.ideal.K_spline(vec(K_buf), psi_eval_eq; hint=hint_m)
        mats.ideal.G_spline(vec(G_buf), psi_eval_eq; hint=hint_m)
        q_eq = profiles.q_spline(psi_eval_eq; hint=hint_q)
        alpha_eq = 2.0 * psi_eval_eq
        for (in_idx, n_val) in enumerate(intr.nlow:intr.nhigh)
            _extract_fkg_block!(Fb, Kb, Kb_adj, Gb, L_buf, K_buf, G_buf, intr.mlow, n_val, q_eq, ((in_idx-1)*mpert+1):(in_idx*mpert))
            _subcap_monomial!(K_bb[in_idx], Fb, Kb, Kb_adj, Gb, e, e, s, x_s, alpha_eq)
            if P_use == 1
                _subcap_monomial!(I01, Fb, Kb, Kb_adj, Gb, e, e2, s, x_s, alpha_eq)
                _subcap_monomial!(K_ii[in_idx], Fb, Kb, Kb_adj, Gb, e2, e2, s, x_s, alpha_eq)
                K_bi[in_idx] .= K_bb[in_idx] .- I01
                K_ii[in_idx] .+= K_bb[in_idx] .- I01 .- adjoint(I01)
            end
        end
    end

    if x_s < 1.0
        nq = max(12, maximum(e) + 2 * P_use + 4)
        gl_x, gl_w = gausslegendre(nq)
        half = 0.5 * (1.0 - x_s)
        φ0, dφ0, φ1, dφ1 = (Vector{Float64}(undef, mpert) for _ in 1:4)
        for iq in 1:nq
            x = x_s + half * (gl_x[iq] + 1.0)
            psi = psi0 * x^2
            two_psi0_x = 2.0 * psi0 * x
            w_psi, dscale = half * gl_w[iq] * two_psi0_x, 1.0 / two_psi0_x
            @inbounds for j in 1:mpert
                ej = e[j]
                xe_m1 = x^(ej - 1)
                φ0[j] = xe_m1 * x
                dφ0[j] = ej * xe_m1 * dscale
                if P_use == 1
                    φ1[j] = φ0[j] * (1.0 - x^2)
                    dφ1[j] = (ej - (ej + 2) * x^2) * xe_m1 * dscale
                end
            end
            mats.ideal.F_spline_lower(vec(L_buf), psi; hint=hint_m)
            mats.ideal.K_spline(vec(K_buf), psi; hint=hint_m)
            mats.ideal.G_spline(vec(G_buf), psi; hint=hint_m)
            q_val = profiles.q_spline(psi; hint=hint_q)
            for (in_idx, n_val) in enumerate(intr.nlow:intr.nhigh)
                _extract_fkg_block!(Fb, Kb, Kb_adj, Gb, L_buf, K_buf, G_buf, intr.mlow, n_val, q_val, ((in_idx-1)*mpert+1):(in_idx*mpert))
                _accum_quad!(K_bb[in_idx], Fb, Kb, Kb_adj, Gb, φ0, dφ0, φ0, dφ0, w_psi)
                if P_use == 1
                    _accum_quad!(K_bi[in_idx], Fb, Kb, Kb_adj, Gb, φ0, dφ0, φ1, dφ1, w_psi)
                    _accum_quad!(K_ii[in_idx], Fb, Kb, Kb_adj, Gb, φ1, dφ1, φ1, dφ1, w_psi)
                end
            end
        end
    end

    W_tot, U1_tot, U2_tot = zeros(ComplexF64, N_tot, N_tot), zeros(ComplexF64, N_tot, N_tot), zeros(ComplexF64, N_tot, N_tot)
    core_nneg_tot = 0
    any_p0_fallback = false
    for in_idx in 1:npert
        r = ((in_idx-1)*mpert+1):(in_idx*mpert)
        Wb, cnb, U1b, U2b, p0_fb = _condense_block_cap!(K_bb[in_idx], K_bi[in_idx], K_ii[in_idx], P_use, sing_tol)
        core_nneg_tot += cnb
        any_p0_fallback |= p0_fb
        @views U1_tot[r, r] .= U1b
        @views U2_tot[r, r] .= U2b
        @views W_tot[r, r] .= Wb
    end
    return AxisCapResult(W_tot, core_nneg_tot, U1_tot, U2_tot, any_p0_fallback, :none)
end

function _warn_axis_cap(cap::AxisCapResult, profiles::Equilibrium.ProfileSplines, psi0::Float64)
    where = "on [0, ψ_N = $(round(psi0; sigdigits=4))]"
    if profiles.xs[1] > _AXIS_EXTRAP_WARN_PSI
        @warn "Equilibrium grid starts at ψ_N = $(round(profiles.xs[1]; sigdigits=4)) > $(_AXIS_EXTRAP_WARN_PSI); " *
              "using P = 0 regular power-law axis cap $where."
    end
    if cap.p0_fallback
        detail = cap.core_nneg > 0 ? "$(cap.core_nneg) negative-energy interior bubble direction(s)" : "a singular interior bubble block"
        @warn "Variational axis cap found $detail $where (often unresolved near-axis equilibrium data; check Mercier D_I there); " *
              "dropping to P = 0 regular power-law cap (not counted in nzero)."
    end
    return nothing
end

"""
    axis_cap_start(ctrl, mats, profiles, intr, psi_base) -> (cap, psi0)

Select the ODE starting surface `psi0 ≥ psi_base` and evaluate [`compute_axis_cap`](@ref) for Forward
and Riccati integration, clamping `psi0` inside `intr.psilim`, `axis_psi_c`, and all active crossing standoffs.
"""
function axis_cap_start(
    ctrl::ForceFreeStatesControl, mats::MatrixSplines, profiles::Equilibrium.ProfileSplines,
    intr::ForceFreeStatesInternal, psi_base::Float64
)
    psi_bound = intr.psilim > 0.0 ? intr.psilim : Inf
    for sg in @view intr.sing[1:intr.msing]
        sg.psifac > psi_base && any(m -> intr.mlow <= m <= intr.mhigh, sg.m) || continue
        standoff = (ctrl.singfac_min > 0.0 && sg.q1 != 0.0) ? ctrl.singfac_min / abs(minimum(sg.n) * sg.q1) : 0.0
        psi_bound = min(psi_bound, sg.psifac - standoff)
    end
    if ctrl.kinetic !== nothing && ctrl.singfac_min > 0.0
        for ks in @view intr.kinsing[1:intr.kmsing]
            ks.psifac > psi_base || continue
            standoff = ks.q1 == 0.0 ? 0.0 : ctrl.singfac_min / abs(minimum(ks.n) * ks.q1)
            psi_bound = min(psi_bound, ks.psifac - standoff)
        end
    end

    psi0 = max(psi_base, ctrl.axis_cap_psi)
    if psi0 > psi_base
        if ctrl.kinetic !== nothing && mats.kinetic !== nothing && ctrl.kinetic_factor != 0.0 && mats.kinetic.axis_psi_c >= psi_base
            psi0 = min(psi0, mats.kinetic.axis_psi_c)
        end
        if psi0 >= psi_bound
            psi0 = psi_bound > psi_base ? 0.5 * (psi_base + psi_bound) : psi_base
        end
    end

    kinetic_active = !(ctrl.kinetic === nothing || mats.kinetic === nothing || ctrl.kinetic_factor == 0.0 ||
                       (mats.kinetic.axis_psi_c > 0.0 && psi0 <= mats.kinetic.axis_psi_c))
    cap = compute_axis_cap(mats, profiles, intr, psi0; kinetic_active=kinetic_active)
    return cap.guard_reason === :none ? (cap, psi0) : (cap, psi_base)
end
