# Variational regular-subspace core cap on [0, ψ₀] for the ideal Euler-Lagrange axis boundary condition.
# Evaluates the Schur-complement Dirichlet-to-Neumann stiffness W_cap of δW over [0, ψ₀] in the regular
# Zernike/Jacobi radial basis φ_a(x) = x^{e_m} P(x²) (x = √(ψ / ψ₀), e_m = |m| for m ≠ 0, e_0 = 2).

const _AXIS_CAP_DIAG_FLOOR = 1e-300
const _AXIS_RATIONAL_SCAN_PTS = 64
const _AXIS_EXTRAP_PSI_MAX = 0.05

"""
    AxisCapResult

Output of [`compute_axis_cap`](@ref): Dirichlet-to-Neumann core stiffness `W_cap` (`nothing` when
guarded or when any `n`-block fell back to the saddle-point kernel), negative-eigenvalue count
`core_nneg` of the interior core block `K_ii`, regular Lagrangian subspace basis `(U1, U2)` at `ψ₀`,
guard flags (`guarded`, `guard_reason`), and maximum equilibrated condition number `cond_eq` of `K_ii`.
"""
struct AxisCapResult
    W_cap::Union{Nothing,Matrix{ComplexF64}}
    core_nneg::Int
    U1::Matrix{ComplexF64}
    U2::Matrix{ComplexF64}
    guarded::Bool
    guard_reason::Symbol
    cond_eq::Float64
end

function _axis_cap_guard_message(reason::Symbol)::String
    reason === :inner_rational && return "an active rational surface lies inside [0, ψ₀]"
    reason === :kinetic_active && return "kinetic forces are not suppressed inside [0, ψ₀]"
    reason === :coarse_equilibrium_grid && return "equilibrium grid starts beyond ψ_N = $(_AXIS_EXTRAP_PSI_MAX)"
    return string(reason)
end

# Fill monomial coefficient matrix `C` (P+1 × P+1) in place using caller-provided length-P scratch vectors.
function _zernike_table!(C::AbstractMatrix{Float64}, q_prev::Vector{Float64}, q_curr::Vector{Float64},
    q_next::Vector{Float64}, e::Float64, P::Int)
    fill!(C, 0.0)
    C[1, 1] = 1.0
    P == 0 && return C

    fill!(q_prev, 0.0)
    fill!(q_curr, 0.0)
    q_curr[1] = 1.0
    @inbounds for p in 1:P
        for l in 1:p
            qcl = q_curr[l]
            C[p+1, l] += qcl
            C[p+1, l+1] -= qcl
        end
        p == P && break

        k = p - 1
        fill!(q_next, 0.0)
        if k == 0
            q_next[1] = -(e + 1.0)
            q_next[2] = e + 4.0
        else
            a = 2.0 * k + 2.0 + e
            c1 = (a + 1.0) * (a + 2.0) * a
            c0 = (a + 1.0) * (4.0 - e^2 - (a + 2.0) * a)
            cm = 2.0 * (k + 2.0) * (k + e) * (a + 2.0)
            inv_den = 1.0 / (2.0 * (k + 1.0) * (k + 3.0 + e) * a)
            for l in 1:(k+1)
                qcl = q_curr[l]
                q_next[l] += (c0 * qcl - cm * q_prev[l]) * inv_den
                q_next[l+1] += (2.0 * c1 * qcl) * inv_den
            end
        end
        q_prev, q_curr, q_next = q_curr, q_next, q_prev
    end
    return C
end

"""
    zernike_table(e::Real, P::Int) -> Matrix{Float64}

Monomial coefficient matrix `C` of size `(P + 1, P + 1)` for the regular radial basis on `[0, 1]`,
`φ_a(x) = Σ_{ℓ=0}^P C[a+1, ℓ+1] x^{e + 2ℓ}`: `φ_0(x) = x^e` (unit boundary value at `x = 1`) and
`φ_p(x) = x^e (1 - x²) P_{p-1}^{(2, e)}(2x² - 1)` for interior bubbles `p = 1:P`.
"""
function zernike_table(e::Real, P::Int)::Matrix{Float64}
    P >= 0 || throw(ArgumentError("`P` must be non-negative (got $P)."))
    nb = P + 1
    C = Matrix{Float64}(undef, nb, nb)
    _zernike_table!(C, zeros(Float64, P), zeros(Float64, P), zeros(Float64, P), Float64(e), P)
    return C
end

# Detect any active resonant surface q(ψ) = m / n inside [0, ψ₀], including surfaces pruned from
# `intr.sing` by `remove_singular_surfs!` when `qlow > q₀`.
function _has_inner_rational(profiles::Equilibrium.ProfileSplines, intr::ForceFreeStatesInternal, psi0::Float64)::Bool
    for s in intr.sing
        s.psifac <= psi0 && any(m -> intr.mlow <= m <= intr.mhigh, s.m) && return true
    end

    x1 = profiles.xs[1]
    hint = Ref(1)
    q1 = profiles.q_spline.y[1]
    q_min = q1
    q_max = q1
    # Linear Taylor estimate down to ψ = 0 (only when x1 is near the axis so extrapolation stays accurate)
    if 0.0 < x1 <= _AXIS_EXTRAP_PSI_MAX
        q0_est = q1 - x1 * profiles.q_deriv(x1; hint=hint)
        q_min = min(q_min, q0_est)
        q_max = max(q_max, q0_est)
    end
    if psi0 > x1
        @inbounds for i in 2:profiles.npts
            profiles.xs[i] > psi0 && break
            qk = profiles.q_spline.y[i]
            q_min = min(q_min, qk)
            q_max = max(q_max, qk)
        end
        for k in 1:_AXIS_RATIONAL_SCAN_PTS
            qk = profiles.q_spline(x1 + (psi0 - x1) * (k / _AXIS_RATIONAL_SCAN_PTS); hint=hint)
            q_min = min(q_min, qk)
            q_max = max(q_max, qk)
        end
    end

    for n in intr.nlow:intr.nhigh
        n == 0 && continue
        lo, hi = minmax(n * q_min, n * q_max)
        m_lo = max(intr.mlow, ceil(Int, lo))
        m_hi = min(intr.mhigh, floor(Int, hi))
        m_lo <= m_hi && return true
    end
    return false
end

# Ideal variational core cap is valid on kinetic runs only while kinetic forces are suppressed
# inside [0, ψ₀] (ψ₀ ≤ axis_psi_c with axis_psi_c > 0, or kinetic_factor == 0).
function _kinetic_suppressed_at_axis(ctrl::ForceFreeStatesControl, mats::MatrixSplines, psi0::Float64)::Bool
    (ctrl.kinetic === nothing || mats.kinetic === nothing || ctrl.kinetic_factor == 0.0) && return true
    return mats.kinetic.axis_psi_c > 0.0 && psi0 <= mats.kinetic.axis_psi_c
end

# Extract one Hermitian (F, K, G) block and K† for toroidal mode `n_val` from evaluated spline buffers.
# In axisymmetric equilibria F̄ (and its Cholesky factor L) is strictly block-diagonal in n.
function _extract_fkg_block!(
    Fb::Matrix{ComplexF64}, Kb::Matrix{ComplexF64}, Kb_adj::Matrix{ComplexF64}, Gb::Matrix{ComplexF64},
    L_buf::Matrix{ComplexF64}, K_buf::Matrix{ComplexF64}, G_buf::Matrix{ComplexF64},
    sf::Vector{Float64}, mlow::Int, n_val::Int, q::Float64, r::UnitRange{Int}
)
    mpert = length(sf)
    @views begin
        Lb = LowerTriangular(L_buf[r, r])
        mul!(Fb, Lb, adjoint(Lb))
        Kb .= K_buf[r, r]
        Gb .= G_buf[r, r]
    end
    @inbounds for i in 1:mpert
        sf[i] = Float64(mlow + i - 1) - q * Float64(n_val)
    end
    @inbounds for j in 1:mpert, i in 1:mpert
        Fb[i, j] *= sf[i] * sf[j]
        Kb[i, j] *= sf[i]
    end
    @inbounds for j in 1:mpert, i in 1:j
        fij = 0.5 * (Fb[i, j] + conj(Fb[j, i]))
        Fb[i, j] = fij
        Fb[j, i] = conj(fij)
        gij = 0.5 * (Gb[i, j] + conj(Gb[j, i]))
        Gb[i, j] = gij
        Gb[j, i] = conj(gij)
    end
    adjoint!(Kb_adj, Kb)
    return nothing
end

# Column-scaled regular Lagrangian basis (U₁, U₂) for a Hermitian stiffness W_cap (U₂ = W_cap U₁).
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

# Closed-form analytic integral over the equilibrium sub-cap [0, x_s] using near-axis power-law scaling
# of (F, K, G) evaluated at ψ_eval_eq: F ~ x^{2 + s_i + s_j}, K ~ x^{-δ(s_i ≠ s_j)}, G ~ x^{-2 + δ(s_i ≠ s_j)},
# with s_0 = -1 and s_{m ≠ 0} = 0 (preserves integration by parts on K_{00} ~ x^0 and exact G_{00}, G_{0,±1} scaling).
function _assemble_subcap_analytic!(
    K_globs::Array{ComplexF64,3}, mats::MatrixSplines, profiles::Equilibrium.ProfileSplines,
    intr::ForceFreeStatesInternal, e::Vector{Int}, s::Vector{Int}, C_all::Array{Float64,3},
    x_s::Float64, psi_eval_eq::Float64, P::Int,
    L_buf::Matrix{ComplexF64}, K_buf::Matrix{ComplexF64}, G_buf::Matrix{ComplexF64},
    Fb::Matrix{ComplexF64}, Kb::Matrix{ComplexF64}, Kb_adj::Matrix{ComplexF64}, Gb::Matrix{ComplexF64},
    sf::Vector{Float64}, xs_pow::Vector{Float64}, hint_m::Base.RefValue{Int}, hint_q::Base.RefValue{Int}
)
    mpert = intr.mpert
    nb = P + 1
    alpha_eq = 2.0 * psi_eval_eq
    inv_alpha = 1.0 / alpha_eq

    xs_pow[1] = 1.0
    @inbounds for k in 2:length(xs_pow)
        xs_pow[k] = xs_pow[k-1] * x_s
    end

    mats.ideal.F_spline_lower(vec(L_buf), psi_eval_eq; hint=hint_m)
    mats.ideal.K_spline(vec(K_buf), psi_eval_eq; hint=hint_m)
    mats.ideal.G_spline(vec(G_buf), psi_eval_eq; hint=hint_m)
    q_eq = profiles.q_spline(psi_eval_eq; hint=hint_q)

    for (in_idx, n_val) in enumerate(intr.nlow:intr.nhigh)
        r = ((in_idx-1)*mpert+1):(in_idx*mpert)
        _extract_fkg_block!(Fb, Kb, Kb_adj, Gb, L_buf, K_buf, G_buf, sf, intr.mlow, n_val, q_eq, r)
        Kg = @view K_globs[:, :, in_idx]
        @inbounds for b in 1:nb
            col0 = (b - 1) * mpert
            for j in 1:mpert
                col = col0 + j
                sj = s[j]
                ej = e[j]
                for l2 in 0:P
                    cbj = C_all[j, b, l2+1]
                    cbj == 0.0 && continue
                    qj = ej + 2 * l2
                    xqj = xs_pow[qj+1]
                    for l1 in 0:P
                        for i in 1:mpert
                            si = s[i]
                            pi = e[i] + 2 * l1
                            pq = pi + qj
                            is_0_cross = (si != sj)
                            dF = pq + si + sj
                            dK = pq + (is_0_cross ? -1 : 0)
                            dG = pq + (is_0_cross ? 1 : 0)
                            xpq = xs_pow[pi+1] * xqj
                            val = (cbj * xpq) * (
                                (pi * qj * inv_alpha / dF) * Fb[i, j] +
                                (pi * Kb[i, j] + qj * Kb_adj[i, j]) / dK +
                                (alpha_eq / dG) * Gb[i, j]
                            )
                            for a in 1:b
                                cai = C_all[i, a, l1+1]
                                cai == 0.0 && continue
                                Kg[(a-1)*mpert+i, col] += cai * val
                            end
                        end
                    end
                end
            end
        end
    end
    return nothing
end

# Open Gauss-Legendre quadrature over the resolved annulus [x_s, 1] in x = √(ψ / ψ₀).
function _assemble_annulus_quadrature!(
    K_globs::Array{ComplexF64,3}, mats::MatrixSplines, profiles::Equilibrium.ProfileSplines,
    intr::ForceFreeStatesInternal, e::Vector{Int}, C_all::Array{Float64,3},
    x_s::Float64, psi0::Float64, P::Int,
    L_buf::Matrix{ComplexF64}, K_buf::Matrix{ComplexF64}, G_buf::Matrix{ComplexF64},
    Fb::Matrix{ComplexF64}, Kb::Matrix{ComplexF64}, Kb_adj::Matrix{ComplexF64}, Gb::Matrix{ComplexF64},
    sf::Vector{Float64}, xpows::Vector{Float64}, phi::Matrix{Float64}, dphi::Matrix{Float64},
    t1::Vector{ComplexF64}, t2::Vector{ComplexF64}, hint_m::Base.RefValue{Int}, hint_q::Base.RefValue{Int}
)
    mpert = intr.mpert
    nb = P + 1
    # Exactness floor max(e) + 2P + 1 for integrand polynomial degree in x, plus spline margin
    nq = max(12, maximum(e) + 2 * P + 4)
    gl_x, gl_w = gausslegendre(nq)
    half = 0.5 * (1.0 - x_s)
    L_vec = vec(L_buf)
    K_vec = vec(K_buf)
    G_vec = vec(G_buf)

    for iq in 1:nq
        x = x_s + half * (gl_x[iq] + 1.0)
        psi = psi0 * x^2
        two_psi0_x = 2.0 * psi0 * x
        w_psi = half * gl_w[iq] * two_psi0_x
        dscale = 1.0 / two_psi0_x

        xpows[1] = 1.0
        @inbounds for k in 2:length(xpows)
            xpows[k] = xpows[k-1] * x
        end

        fill!(phi, 0.0)
        fill!(dphi, 0.0)
        @inbounds for a in 1:nb, l in 0:P, j in 1:mpert
            ca = C_all[j, a, l+1]
            ca == 0.0 && continue
            pl = e[j] + 2 * l
            phi[j, a] += ca * xpows[pl+1]
            dphi[j, a] += ca * (pl * xpows[pl] * dscale)
        end

        mats.ideal.F_spline_lower(L_vec, psi; hint=hint_m)
        mats.ideal.K_spline(K_vec, psi; hint=hint_m)
        mats.ideal.G_spline(G_vec, psi; hint=hint_m)
        q_val = profiles.q_spline(psi; hint=hint_q)

        for (in_idx, n_val) in enumerate(intr.nlow:intr.nhigh)
            r = ((in_idx-1)*mpert+1):(in_idx*mpert)
            _extract_fkg_block!(Fb, Kb, Kb_adj, Gb, L_buf, K_buf, G_buf, sf, intr.mlow, n_val, q_val, r)
            Kg = @view K_globs[:, :, in_idx]
            @inbounds for b in 1:nb
                col0 = (b - 1) * mpert
                for j in 1:mpert
                    pbj = phi[j, b]
                    dpbj = dphi[j, b]
                    col = col0 + j
                    for i in 1:mpert
                        t1[i] = w_psi * (Fb[i, j] * dpbj + Kb[i, j] * pbj)
                        t2[i] = w_psi * (Kb_adj[i, j] * dpbj + Gb[i, j] * pbj)
                    end
                    for a in 1:b
                        row0 = (a - 1) * mpert
                        for i in 1:mpert
                            Kg[row0+i, col] += dphi[i, a] * t1[i] + phi[i, a] * t2[i]
                        end
                    end
                end
            end
        end
    end
    return nothing
end

# Condense one assembled (nb*mpert × nb*mpert) upper-block-triangle Hermitian stiffness K_glob
# into (W_cap, core_nneg, U1, U2, cond_eq) via equilibrated Schur complement (or SVD saddle-point fallback).
@with_pool pool function _condense_block_cap(K_glob::AbstractMatrix{ComplexF64}, mpert::Int, P::Int, sing_tol::Float64)
    nb = P + 1
    # Symmetrize diagonal blocks; off-diagonal lower blocks are never read (K_bi is upper, K_ii uses :U)
    @inbounds for a in 1:nb
        r0 = (a - 1) * mpert
        for j in 1:mpert, i in 1:j
            v = 0.5 * (K_glob[r0+i, r0+j] + conj(K_glob[r0+j, r0+i]))
            K_glob[r0+i, r0+j] = v
            K_glob[r0+j, r0+i] = conj(v)
        end
    end

    K_bb = @view K_glob[1:mpert, 1:mpert]
    if P == 0
        W_cap = Matrix{ComplexF64}(K_bb)
        U1, U2 = _lagrangian_basis_from_stiffness(W_cap)
        return W_cap, 0, U1, U2, 1.0
    end

    K_bi = @view K_glob[1:mpert, (mpert+1):end]
    K_ii = @view K_glob[(mpert+1):end, (mpert+1):end]
    n_int = size(K_ii, 1)

    d_i = acquire!(pool, Float64, n_int)
    @inbounds for k in 1:n_int
        d_i[k] = 1.0 / sqrt(max(abs(K_ii[k, k]), _AXIS_CAP_DIAG_FLOOR))
    end

    K_ii_eq = acquire!(pool, ComplexF64, n_int, n_int)
    @inbounds for j in 1:n_int
        dj = d_i[j]
        for i in 1:j
            K_ii_eq[i, j] = (d_i[i] * dj) * K_ii[i, j]
        end
    end

    K_bi_eq = acquire!(pool, ComplexF64, mpert, n_int)
    @inbounds for j in 1:n_int
        dj = d_i[j]
        for i in 1:mpert
            K_bi_eq[i, j] = K_bi[i, j] * dj
        end
    end

    F_eig = eigen!(Hermitian(K_ii_eq, :U))
    min_e, max_e = extrema(abs, F_eig.values)
    cond_eq = max_e == 0.0 ? Inf : max_e / max(min_e, _AXIS_CAP_DIAG_FLOOR)
    core_nneg = count(<(-sing_tol * max_e), F_eig.values)

    if max_e > 0.0 && min_e > sing_tol * max_e
        # 2-GEMM Schur complement: Y = V† K_bi_eq†, W_cap = K_bb - Y† (Λ⁻¹ Y)
        Y = acquire!(pool, ComplexF64, n_int, mpert)
        Y_s = acquire!(pool, ComplexF64, n_int, mpert)
        mul!(Y, adjoint(F_eig.vectors), adjoint(K_bi_eq))
        @inbounds for j in 1:mpert, i in 1:n_int
            Y_s[i, j] = Y[i, j] / F_eig.values[i]
        end
        W_cap = Matrix{ComplexF64}(K_bb)
        mul!(W_cap, adjoint(Y), Y_s, -1.0, 1.0)
        hermitianpart!(W_cap)
        U1, U2 = _lagrangian_basis_from_stiffness(W_cap)
        return W_cap, core_nneg, U1, U2, cond_eq
    end

    # Saddle-point kernel fallback when K_ii is singular/near-singular (reconstruct full K_ii_eq overwritten by eigen!)
    @inbounds for j in 1:n_int
        dj = d_i[j]
        for i in 1:j
            v = (d_i[i] * dj) * K_ii[i, j]
            K_ii_eq[i, j] = v
            K_ii_eq[j, i] = conj(v)
        end
    end
    d_b = [1.0 / sqrt(max(abs(K_bb[k, k]), _AXIS_CAP_DIAG_FLOOR)) for k in 1:mpert]
    A_sad = hcat(adjoint(K_bi_eq) .* transpose(d_b), K_ii_eq)
    sv = svd(A_sad; full=true)
    Z = @view sv.V[:, (end-mpert+1):end]
    U1 = d_b .* Z[1:mpert, :]
    C_int = d_i .* Z[(mpert+1):end, :]
    U2 = K_bb * U1 + K_bi * C_int
    for j in 1:mpert
        sc = max(hypot(norm(@view U1[:, j]), norm(@view U2[:, j])), _AXIS_CAP_DIAG_FLOOR)
        @views U1[:, j] ./= sc
        @views U2[:, j] ./= sc
    end
    return nothing, core_nneg, U1, U2, cond_eq
end

"""
    compute_axis_cap(mats, profiles, intr, psi0; P=1, sing_tol=1e-12, kinetic_active=false) -> AxisCapResult

Assemble the variational regular-subspace core cap on `[0, psi0]` (normalized poloidal flux `ψ_N`)
per toroidal mode `n`, combining the closed-form sub-cap integral over `[0, ψ_eq]` with open
Gauss-Legendre quadrature over `[ψ_eq, psi0]` and diagonally equilibrated Schur condensation of the
`P` interior Jacobi bubble modes. `sing_tol` sets the relative eigenvalue threshold below which `K_ii`
switches to the equilibrated saddle-point kernel fallback.

Falls back to the unit start (`U1 = 0, U2 = I`, `guarded = true`) if an active rational surface lies
in `[0, psi0]`, if `kinetic_active` is true, or if the equilibrium grid starts past `ψ_N = 0.05`.
"""
@with_pool pool function compute_axis_cap(
    mats::MatrixSplines, profiles::Equilibrium.ProfileSplines, intr::ForceFreeStatesInternal, psi0::Float64;
    P::Int=1, sing_tol::Float64=1e-12, kinetic_active::Bool=false
)::AxisCapResult
    psi0 > 0.0 || throw(ArgumentError("`psi0` must be positive (got $psi0)."))
    P >= 0 || throw(ArgumentError("`P` must be non-negative (got $P)."))

    N_tot = intr.numpert_total
    if kinetic_active
        return AxisCapResult(nothing, 0, zeros(ComplexF64, N_tot, N_tot), Matrix{ComplexF64}(I, N_tot, N_tot), true, :kinetic_active, NaN)
    end
    if profiles.xs[1] > _AXIS_EXTRAP_PSI_MAX
        return AxisCapResult(nothing, 0, zeros(ComplexF64, N_tot, N_tot), Matrix{ComplexF64}(I, N_tot, N_tot), true, :coarse_equilibrium_grid, NaN)
    end
    if _has_inner_rational(profiles, intr, psi0)
        return AxisCapResult(nothing, 0, zeros(ComplexF64, N_tot, N_tot), Matrix{ComplexF64}(I, N_tot, N_tot), true, :inner_rational, NaN)
    end

    mpert = intr.mpert
    npert = intr.npert
    nb = P + 1

    # Regularity exponents e_m and near-axis F-scaling shifts s_m (F_{ij} ~ ψ^{1 + (s_i + s_j)/2})
    e = [m == 0 ? 2 : abs(m) for m in intr.mlow:intr.mhigh]
    s = [m == 0 ? -1 : 0 for m in intr.mlow:intr.mhigh]
    C_all = acquire!(pool, Float64, mpert, nb, nb)
    q_prev = acquire!(pool, Float64, P)
    q_curr = acquire!(pool, Float64, P)
    q_next = acquire!(pool, Float64, P)
    for j in 1:mpert
        _zernike_table!(@view(C_all[j, :, :]), q_prev, q_curr, q_next, Float64(e[j]), P)
    end

    psi_eq = max(profiles.xs[1], 0.0)
    x_s = min(sqrt(psi_eq / psi0), 1.0)
    psi_eval_eq = x_s < 1.0 ? psi_eq : psi0

    K_globs = acquire!(pool, ComplexF64, nb * mpert, nb * mpert, npert)
    fill!(K_globs, zero(ComplexF64))
    L_buf = acquire!(pool, ComplexF64, N_tot, N_tot)
    K_buf = acquire!(pool, ComplexF64, N_tot, N_tot)
    G_buf = acquire!(pool, ComplexF64, N_tot, N_tot)
    Fb = acquire!(pool, ComplexF64, mpert, mpert)
    Kb = acquire!(pool, ComplexF64, mpert, mpert)
    Kb_adj = acquire!(pool, ComplexF64, mpert, mpert)
    Gb = acquire!(pool, ComplexF64, mpert, mpert)
    sf = acquire!(pool, Float64, mpert)
    pows = acquire!(pool, Float64, maximum(e) + 2 * P + 1)
    hint_m = Ref(1)
    hint_q = Ref(1)

    if x_s > 0.0
        _assemble_subcap_analytic!(
            K_globs, mats, profiles, intr, e, s, C_all, x_s, psi_eval_eq, P,
            L_buf, K_buf, G_buf, Fb, Kb, Kb_adj, Gb, sf, pows, hint_m, hint_q
        )
    end

    if x_s < 1.0
        phi = acquire!(pool, Float64, mpert, nb)
        dphi = acquire!(pool, Float64, mpert, nb)
        t1 = acquire!(pool, ComplexF64, mpert)
        t2 = acquire!(pool, ComplexF64, mpert)
        _assemble_annulus_quadrature!(
            K_globs, mats, profiles, intr, e, C_all, x_s, psi0, P,
            L_buf, K_buf, G_buf, Fb, Kb, Kb_adj, Gb, sf, pows, phi, dphi, t1, t2, hint_m, hint_q
        )
    end

    # Condense each toroidal mode block independently into the full block-diagonal result
    W_tot = zeros(ComplexF64, N_tot, N_tot)
    U1_tot = zeros(ComplexF64, N_tot, N_tot)
    U2_tot = zeros(ComplexF64, N_tot, N_tot)
    all_have_W = true
    core_nneg_tot = 0
    max_cond = 1.0
    for in_idx in 1:npert
        r = ((in_idx-1)*mpert+1):(in_idx*mpert)
        Wb, cnb, U1b, U2b, cb = _condense_block_cap(@view(K_globs[:, :, in_idx]), mpert, P, sing_tol)
        core_nneg_tot += cnb
        max_cond = max(max_cond, cb)
        @views begin
            U1_tot[r, r] .= U1b
            U2_tot[r, r] .= U2b
        end
        if Wb === nothing
            all_have_W = false
        else
            @views W_tot[r, r] .= Wb
        end
    end

    return AxisCapResult(all_have_W ? W_tot : nothing, core_nneg_tot, U1_tot, U2_tot, false, :none, max_cond)
end
