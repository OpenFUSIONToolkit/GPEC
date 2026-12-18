"""
    evaluate_stability_criterion!(odet, profiles) -> nzero

Fill `odet.crit_store` over all saved steps and return the number of zero crossings of the
critical eigenvalue (each signals a fixed-boundary instability). Warns with a count if W⁻¹ was
non-Hermitian beyond tolerance at any step.
"""
function evaluate_stability_criterion!(odet::OdeState, profiles::Equilibrium.ProfileSplines)

    resize!(odet.crit_store, odet.step)
    nonherm = fill(false, odet.step)
    # The criterion of each stored state is independent of the others.
    nblas = BLAS.get_num_threads()
    BLAS.set_num_threads(1)
    try
        Threads.@threads for istep in 1:odet.step
            crit, nonherm[istep] = compute_smallest_eigenvalue(@view odet.u_store[:, :, :, istep])
            odet.crit_store[istep] = crit * profiles.dVdpsi_spline(odet.psi_store[istep])^2
        end
    finally
        BLAS.set_num_threads(nblas)
    end
    nzero = count(istep -> is_zero_crossing(odet, profiles, istep), 2:odet.step)

    nonherm_count = count(nonherm)
    if nonherm_count > 0
        @warn "W inverse matrix was non-Hermitian beyond tolerance at $nonherm_count integration step(s)"
    end

    return nzero
end

"""
    is_zero_crossing(odet, profiles, istep) -> Bool

Whether `odet.crit_store` (the smallest-magnitude eigenvalue of W⁻¹, scaled by (dV/dψ)²) changes sign between steps
`istep - 1` and `istep` at a genuine crossing rather than noise: its value at the interpolated crossing must lie
between its two neighbors and well below both.
"""
function is_zero_crossing(odet::OdeState, profiles::Equilibrium.ProfileSplines, istep::Int)
    crit, crit_prev = odet.crit_store[istep], odet.crit_store[istep-1]
    crit * crit_prev < 0 || return false
    psi = odet.psi_store[istep]
    fac = crit / (crit - crit_prev)
    psi_mid = psi - fac * (psi - odet.psi_store[istep-1])
    # A reduction between the two stored steps rescaled the columns; bring the previous step to the same scales
    u_prev = odet.u_store[:, :, :, istep-1]
    for ifix in 1:odet.ifix
        odet.fixstep[ifix] == istep - 1 || continue
        @views for jsol in axes(u_prev, 2)
            u_prev[:, jsol, :] .*= odet.fixfac[jsol, jsol, ifix]
        end
    end
    u_mid = @views odet.u_store[:, :, :, istep] .- fac .* (odet.u_store[:, :, :, istep] .- u_prev)
    crit_mid = first(compute_smallest_eigenvalue(u_mid)) * profiles.dVdpsi_spline(psi_mid; hint=odet.spline_hint)^2
    confirmed = (crit_mid - crit) * (crit_mid - crit_prev) < 0 && abs(crit_mid) < 0.5 * min(abs(crit), abs(crit_prev))
    confirmed && @info "Zero crossing detected at ψ = $(@sprintf("%.3f", psi_mid))"
    return confirmed
end

"""
    compute_smallest_eigenvalue(u) -> crit, nonherm

Form W⁻¹ = U₁U₂⁻¹ from the solution `u`, symmetrize it, and return its signed eigenvalue of
smallest magnitude. Also flags whether W⁻¹ was non-Hermitian beyond tolerance before symmetrizing.

### Returns

  - `crit::Float64`: the computed scaled critical eigenvalue
  - `nonherm::Bool`: true if W⁻¹ was non-Hermitian beyond tolerance (> 1e-3)
"""
@with_pool pool function compute_smallest_eigenvalue(u::AbstractArray{ComplexF64,3})

    # In-place wp_inverse = u[:, :, 1] / u[:, :, 2]
    wp_inverse = acquire!(pool, ComplexF64, size(u, 1), size(u, 2))
    U2_tmp = similar!(pool, wp_inverse)
    wp_inverse .= @view u[:, :, 1]
    U2_tmp .= @view u[:, :, 2]
    rdiv!(wp_inverse, lu!(U2_tmp))

    # Measure non-Hermiticity; taking the Hermitian part differs from Hermitian(), which reads one triangle only
    adjoint_wp_inverse = similar!(pool, wp_inverse)
    tmp_mat1 = similar!(pool, wp_inverse)
    tmp_mat2 = similar!(pool, wp_inverse)
    adjoint!(adjoint_wp_inverse, wp_inverse)
    @. tmp_mat1 = 0.5 * (wp_inverse + adjoint_wp_inverse)
    @. tmp_mat2 = 0.5 * (wp_inverse - adjoint_wp_inverse)

    nonherm_error = norm(tmp_mat2) / norm(tmp_mat1)
    nonherm = nonherm_error > 1e-3

    hermitianpart!(wp_inverse)

    # Return the eigenvalue of smallest magnitude, keeping its sign so the caller can detect crossings
    evals = eigvals!(Hermitian(wp_inverse))
    crit = evals[findmin(abs, evals)[2]]
    return crit, nonherm
end

"""
    cayley_eigen!(θ, V, u1, u2, s) -> defect

Eigen-decompose the Cayley transform Ψ = (U₁ − i s U₂)(U₁ + i s U₂)⁻¹ of the solution frame `[U₁; U₂]`,
writing the eigenphases in (−π, π] to `θ` and the eigenvectors to the columns of `V`, and return the
unitarity defect max| |λ| − 1 |. For a Lagrangian frame Ψ is unitary; an eigenvalue −1 occurs exactly where
det U₁ = 0, a conjugate point, while an eigenvalue +1 marks a singular U₂, a harmless pole of W⁻¹ (Arnold
1967, Funct. Anal. Appl. 1, 1; Robbin & Salamon 1993, Topology 32, 827). Ψ is invariant under U → U·T for
any invertible T, so Gaussian reduction leaves it unchanged and the frame can be passed with normalized
columns (see `normalized_frame`). When U₁†U₂ drifts from Hermitian, Ψ is not exactly unitary; the
eigenpairs are used regardless and the defect reports the drift.
"""
function cayley_eigen!(θ::AbstractVector{Float64}, V::AbstractMatrix{ComplexF64}, u1::AbstractMatrix{ComplexF64}, u2::AbstractMatrix{ComplexF64}, s::Real)
    psi = (u1 .- (im * s) .* u2) / (u1 .+ (im * s) .* u2)
    E = eigen!(psi)
    defect = 0.0
    for (j, l) in enumerate(E.values)
        defect = max(defect, abs(abs(l) - 1))
        a = angle(l)
        θ[j] = a <= -π ? Float64(π) : a
    end
    V .= E.vectors
    return defect
end

"""
    normalized_frame(u) -> (u1, u2)

Copies of the two halves of the solution frame `u = [U₁; U₂]` with each column of the stacked frame scaled
to unit norm, so that the Cayley inverse is conditioned by the frame's directions and not by the column
norms, which span many decades between Gaussian reductions.
"""
function normalized_frame(u::AbstractArray{ComplexF64,3})
    u1 = copy(@view u[:, :, 1])
    u2 = copy(@view u[:, :, 2])
    for j in axes(u1, 2)
        c = hypot(norm(@view u1[:, j]), norm(@view u2[:, j]))
        c > 0 && (u1[:, j] ./= c; u2[:, j] ./= c)
    end
    return u1, u2
end

"""
    maslov_match(θold, Vold, θnew, Vnew) -> (up, down, maxrot, overlap)

Follow each eigenphase from one step to the next through the eigenvectors, assigning old to new by greatest
overlap |⟨v_old, v_new⟩| first until every pair is matched (the eigenvectors of a unitary Ψ are orthonormal,
so a clear step gives overlaps near 1; within a cluster of nearly equal phases the assignment is arbitrary
but harmless, since swapped partners rotate by the same small arcs). Each phase moves along the shortest arc
δ = angle(exp(i(θnew − θold))); return the numbers of arcs that cross π upward and downward (each a conjugate
point), the largest |δ|, and the smallest overlap used.
"""
function maslov_match(θold::AbstractVector{Float64}, Vold::AbstractMatrix{ComplexF64}, θnew::AbstractVector{Float64}, Vnew::AbstractMatrix{ComplexF64})
    O = abs.(Vold' * Vnew)
    N = length(θnew)
    partner = zeros(Int, N)
    overlap = 1.0
    for _ in 1:N
        o, idx = findmax(O)
        j, k = Tuple(idx)
        partner[k] = j
        overlap = min(overlap, o)
        O[j, :] .= -1.0
        O[:, k] .= -1.0
    end
    up, down, maxrot = 0, 0, 0.0
    for k in 1:N
        d = angle(cis(θnew[k] - θold[partner[k]]))
        maxrot = max(maxrot, abs(d))
        target = θold[partner[k]] + d
        up += target > π
        down += target <= -π
    end
    return up, down, maxrot, overlap
end

"""
    maslov_seed!(odet)

Mark the conjugate-point count for reseeding at the next accepted step. At a chunk start U₁ has vanishing
columns (every column at the axis, the zeroed resonant column after an ideal crossing), so eigenphases sit
exactly at π there; seeding one step later counts conjugate points in the open interval, as Newcomb's
theorem states it, and sets the Cayley scale s = ‖U₁‖/‖U₂‖ from a nonsingular frame.
"""
function maslov_seed!(odet::OdeState)
    odet.maslov_pending = true
    return odet
end

"""
    maslov_advance!(odet, u; refine=nothing, depth=0)

Advance the conjugate-point count from the stored eigenpairs to those of frame `u`: add the signed number
of eigenphases that crossed π to `odet.nconj`, and the upward and downward wraps to `odet.nconj_up` and
`odet.nconj_down`. A phase that rotated by more than π/4 in the step leaves its
direction of travel in doubt (an eigenvalue of W⁻¹ passing zero or infinity quickly), so when `refine(τ)`
can supply the frame at fraction τ of the step (the integrator's dense output), the step is bisected, up to
six times, until every arc is short. The step is counted in `odet.nconj_flags` when a rotation above π/2
remains or the unitarity defect exceeds 1e-3 (the frame is not Lagrangian to working precision, so its
eigenphases are unreliable). A pending seed stores the eigenpairs and the scale instead.
"""
function maslov_advance!(odet::OdeState, u::AbstractArray{ComplexF64,3}; refine=nothing, depth::Int=0)
    u1, u2 = normalized_frame(u)
    if odet.maslov_pending
        n1, n2 = norm(u1), norm(u2)
        odet.maslov_s = n1 > 0 && n2 > 0 ? n1 / n2 : 1.0
        odet.maslov_defect = max(odet.maslov_defect, cayley_eigen!(odet.maslov_theta, odet.maslov_vecs, u1, u2, odet.maslov_s))
        odet.maslov_pending = false
        return odet
    end
    θnew, Vnew = similar(odet.maslov_theta), similar(odet.maslov_vecs)
    defect = cayley_eigen!(θnew, Vnew, u1, u2, odet.maslov_s)
    up, down, maxrot, _ = maslov_match(odet.maslov_theta, odet.maslov_vecs, θnew, Vnew)
    if maxrot > π / 4 && refine !== nothing && depth < 6
        maslov_advance!(odet, refine(0.5); refine=τ -> refine(0.5 * τ), depth=depth + 1)
        return maslov_advance!(odet, u; refine=τ -> refine(0.5 + 0.5 * τ), depth=depth + 1)
    end
    odet.maslov_defect = max(odet.maslov_defect, defect)
    (maxrot > π / 2 || defect > 1e-3) && (odet.nconj_flags += 1)
    odet.nconj += up - down
    odet.nconj_up += up
    odet.nconj_down += down
    odet.maslov_theta .= θnew
    odet.maslov_vecs .= Vnew
    return odet
end
