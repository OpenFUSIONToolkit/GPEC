"""
    FreeBoundaryResult

Result of the free-boundary calculation, returned by `free_run`. All matrices are in the ξ Fourier
basis and are `numpert_total × numpert_total`; the energies are generalized (W, N) pencil values,
power-normalized and invariant to the working (Jacobian) coordinate.

## Fields

  - `wt::Matrix{ComplexF64}` - Eigenvector matrix of W·v = λ·N·v. Columns are eigenmodes sorted most-unstable first, normalized to unit power norm v†·N·v = 1.
  - `wt0::Matrix{ComplexF64}` - Total-energy matrix W = wp + wv before diagonalisation
  - `wp::Matrix{ComplexF64}` - Plasma energy matrix
  - `wv::Matrix{ComplexF64}` - Vacuum energy matrix, singfac-scaled at `qlim`
  - `ep::Vector{ComplexF64}` - Plasma energy per eigenmode (power quotient v†·wp·v with v†·N·v = 1)
  - `ev::Vector{ComplexF64}` - Vacuum energy per eigenmode (power quotient v†·wv·v with v†·N·v = 1)
  - `et::Vector{ComplexF64}` - Total energy eigenvalues of the pencil (W, N); et = ep + ev per mode
  - `n_tor_idx::Vector{Int}` - 0-based toroidal mode number index of each sorted eigenvalue
  - `vacuum_eigenvalue::Float64` - Least stable (minimum) eigenvalue of the pencil (wv, N), clamped to zero
  - `plasma_pts`, `wall_pts::Matrix{Float64}` - Cartesian (x, y, z) surface coordinates, `numpoints × 3`, retained for HDF5 output
"""
struct FreeBoundaryResult
    wt::Matrix{ComplexF64}
    wt0::Matrix{ComplexF64}
    wp::Matrix{ComplexF64}
    wv::Matrix{ComplexF64}
    ep::Vector{ComplexF64}
    ev::Vector{ComplexF64}
    et::Vector{ComplexF64}
    n_tor_idx::Vector{Int}
    vacuum_eigenvalue::Float64
    plasma_pts::Matrix{Float64}
    wall_pts::Matrix{Float64}
end

"""
    power_norm_matrix!(Nmat, jmat, mpert, npert, dV_dpsi) -> Nmat

Assemble the power-normalization (surface-norm) matrix N from the conjugate-symmetric Jacobian
Fourier band `jmat` (length 2·mpert−1, evaluated from the `mats.ideal.J_spline` spline), such that

    ξ†·N·ξ = ∮ J |ξ(θ)|² dθ / (dV/dψ) = ⟨|ξ|²⟩

is the flux-surface average of the squared boundary displacement. N is Hermitian Toeplitz within each
n-block, block-diagonal over n, and positive definite. It is the metric of the pencil W·v = λ·N·v in
`free_run` and `free_compute_total`, whose eigenvalues are therefore invariant to the working (Jacobian)
coordinate.
"""
function power_norm_matrix!(Nmat::AbstractMatrix{ComplexF64}, jmat::AbstractVector{ComplexF64}, mpert::Int, npert::Int, dV_dpsi::Float64)
    fill!(Nmat, 0.0 + 0.0im)
    for ipert_n in 1:npert
        off = (ipert_n - 1) * mpert
        # N[m, m'] = J_{m−m'}; jmat stores J_d at index mpert − d, so J_0 sits at mpert
        for ipert_m in 1:mpert, jpert_m in 1:mpert
            Nmat[off+jpert_m, off+ipert_m] = jmat[ipert_m-jpert_m+mpert] / dV_dpsi
        end
    end
    return Nmat
end

"""
    plasma_response_matrix(u::AbstractArray{ComplexF64,3}) -> Matrix{ComplexF64}

Return the plasma response matrix `W = U₂ U₁⁻¹` of the Euler-Lagrange frame `u`. Each column is scaled to unit `U₁` norm before the
solve, which leaves `W` unchanged and keeps the solve accurate when the column magnitudes differ by many decades.
"""
function plasma_response_matrix(u::AbstractArray{ComplexF64,3})
    @views u1, u2 = u[:, :, 1], u[:, :, 2]
    column_scale = Diagonal([inv(norm(column)) for column in eachcol(u1)])
    return (u2 * column_scale) / (u1 * column_scale)
end

"""
    normalize_eigenfunctions!(odet::OdeState, wt::AbstractMatrix{ComplexF64}, psio::Float64) -> OdeState

Rescale the stored EL solution vectors in `odet.u_store` (and `du_store`/`xi_s_store` when a
path has already filled them) so the edge displacement matches the free-boundary eigenvectors
`wt` (scaled by `2π·psio·1e-3`). Modifies `odet` in place. Call after `free_run` when
downstream code consumes the stored ξ profiles.
"""
@with_pool pool function normalize_eigenfunctions!(odet::OdeState, wt::AbstractMatrix{ComplexF64}, psio::Float64)
    N = size(wt, 1)
    tmp_mat = zeros!(pool, ComplexF64, N, N)
    coeffs = odet.u[:, :, 1, end] \ (wt .* (2π * psio * 1e-3))
    @views for istep in 1:odet.step
        mul!(tmp_mat, odet.u_store[:, :, 1, istep], coeffs)
        odet.u_store[:, :, 1, istep] .= tmp_mat
        mul!(tmp_mat, odet.u_store[:, :, 2, istep], coeffs)
        odet.u_store[:, :, 2, istep] .= tmp_mat
        # Only the galerkin path carries derivative stores this early; materialized ones
        # are built from the normalized u_store afterwards.
        if !isempty(odet.du_store)
            mul!(tmp_mat, odet.du_store[:, :, istep], coeffs)
            odet.du_store[:, :, istep] .= tmp_mat
            mul!(tmp_mat, odet.xi_s_store[:, :, istep], coeffs)
            odet.xi_s_store[:, :, istep] .= tmp_mat
        end
    end
    return odet
end

"""
    compute_scaled_wv(ctrl::ForceFreeStatesControl, equil::Equilibrium.PlasmaEquilibrium, intr::ForceFreeStatesInternal) -> (wv, vac)

Vacuum response matrix at the control surface `intr.psilim`, scaled by the singular factors
`(m - n·q)(m' - n'·q)` [Chance Phys. Plasmas 1997 2161 eq. 126]. Handles 2D single-n, 2D
multi-n block-diagonal and 3D vacuum problems through `Vacuum.compute_vacuum_response`.

Needs no ODE state, so both the free-boundary calculation and the standalone Galerkin solve
share it. Returns the scaled `wv` alongside the full vacuum response `vac`, whose surface
point clouds the free-boundary result carries to HDF5. `wv` aliases `vac.wv`, which is
scaled in place.
"""
function compute_scaled_wv(ctrl::ForceFreeStatesControl, equil::Equilibrium.PlasmaEquilibrium, intr::ForceFreeStatesInternal)
    (; mlow, mhigh, nlow, nhigh, psilim, qlim, wall_settings) = intr
    vac_inputs = Vacuum.VacuumInput(equil, psilim, ctrl.mtheta_vacuum, ctrl.nzeta_vacuum, mlow:mhigh, nlow:nhigh)
    vac = Vacuum.compute_vacuum_response(vac_inputs, wall_settings)
    wv = vac.wv
    singfac = vec((mlow:mhigh) .- qlim .* (nlow:nhigh)')
    wv .*= singfac .* singfac'
    return wv, vac
end

"""
    free_run(odet::OdeState, ctrl::ForceFreeStatesControl, equil::Equilibrium.PlasmaEquilibrium, mats::MatrixSplines, intr::ForceFreeStatesInternal) -> FreeBoundaryResult

Free-boundary energies at `intr.psilim`: the plasma response from the ODE edge state plus the
singfac-scaled vacuum matrix, diagonalized as the pencil (W, N). Returns the eigenmodes and their
plasma/vacuum/total energies as a [`FreeBoundaryResult`](@ref).
"""
@with_pool pool function free_run(odet::OdeState, ctrl::ForceFreeStatesControl, equil::Equilibrium.PlasmaEquilibrium, mats::MatrixSplines, intr::ForceFreeStatesInternal)

    # Initializations and allocations
    (; mpert, numpert_total, psilim, npert) = intr
    wpt = zeros!(pool, ComplexF64, numpert_total, numpert_total)
    wvt = zeros!(pool, ComplexF64, numpert_total, numpert_total)
    tmp_mat = zeros!(pool, ComplexF64, numpert_total, numpert_total)

    # Evaluate dV/dpsi at the plasma edge
    dV_dpsi = equil.profiles.dVdpsi_spline(psilim)

    # Compute plasma response matrix W = U₂ * U₁⁻¹
    wp = zeros(ComplexF64, numpert_total, numpert_total)
    wp .= plasma_response_matrix(odet.u) ./ equil.psio^2

    wv, vac = compute_scaled_wv(ctrl, equil, intr)

    # Power-normalization matrix N at the plasma edge: ξ†·N·ξ = ⟨|ξ|²⟩ (see power_norm_matrix!).
    # The Jacobian band is evaluated at psilim (same surface as W), not at the last grid surface.
    Nmat = zeros!(pool, ComplexF64, numpert_total, numpert_total)
    jmat_edge = zeros!(pool, ComplexF64, 2 * mpert - 1)
    mats.ideal.J_spline(jmat_edge, psilim; hint=mats._hint)
    power_norm_matrix!(Nmat, jmat_edge, mpert, npert, dV_dpsi)

    # Least stable eigenvalue of the vacuum matrix alone, power-normalized via the pencil
    # (wv, N) so it shares the units of the mode energies (should be PSD; clamp noise to zero)
    vacuum_eigenvalue = max(0.0, minimum(real.(eigvals(Hermitian(wv), Hermitian(Nmat)))))

    # Generalized eigenproblem W·v = λ·N·v: eigenvalues are power-normalized, Jacobian-invariant mode energies
    wt = wp .+ wv
    wt0 = copy(wt)
    Ev = eigen(wt, Nmat)
    et = Ev.values
    eindex = sortperm(real.(et); rev=true)

    # Rearrange wt columns for ascending real eigenvalues (most unstable first)
    etemp = copy(et)
    n_tor_idx = zeros(Int, numpert_total)
    for ipert in 1:numpert_total
        orig = eindex[numpert_total+1-ipert]
        wt[:, ipert] .= Ev.vectors[:, orig]
        et[ipert] = etemp[orig]
        # n index of each eigenvector from its dominant entry (relies on n-block-diagonal W)
        imax = argmax(abs.(Ev.vectors[:, orig]))
        n_tor_idx[ipert] = (imax - 1) ÷ mpert
    end

    # Normalize eigenvectors to unit power norm v†·N·v = 1. The generalized eigenvalues are
    # already the power-normalized energies, so et is not rescaled here.
    for isol in 1:numpert_total
        v = @view wt[:, isol]
        v ./= sqrt(real(dot(v, Nmat, v)))
    end

    # Normalize phase
    imax = 0
    for isol in 1:numpert_total
        imax = argmax(abs.(wt[:, isol]))
        phase = abs(wt[imax, isol]) / wt[imax, isol]
        wt[:, isol] .*= phase
    end

    # Project W_p and W_v into the eigenmode basis. Diagonal entries give
    # the plasma/vacuum energy split for each mode: et[i] = ep[i] + ev[i]
    mul!(tmp_mat, wp, wt)
    mul!(wpt, wt', tmp_mat)
    mul!(tmp_mat, wv, wt)
    mul!(wvt, wt', tmp_mat)
    ep = diag(wpt)
    ev = diag(wvt)

    # Write energies to screen
    if intr.verbose
        @info "Least Stable Eigenmode Energies:\n" *
              "  Plasma = $((@sprintf "%+.3e %+.3ei" real(ep[1]) imag(ep[1])))\n" *
              "  Vacuum = $((@sprintf "%+.3e %+.3ei" real(ev[1]) imag(ev[1])))\n" *
              "  Total  = $((@sprintf "%+.3e %+.3ei" real(et[1]) imag(et[1])))"
    end

    return FreeBoundaryResult(wt, wt0, wp, wv, ep, ev, et, n_tor_idx, vacuum_eigenvalue, vac.plasma_pts, vac.wall_pts)
end

"""
    free_compute_wv_spline(ctrl::ForceFreeStatesControl, equil::Equilibrium.PlasmaEquilibrium, intr::ForceFreeStatesInternal)

Cubic ψ-spline of the raw (not singfac-scaled) vacuum response matrices from
`ctrl.dW_edge_scan_start` to `intr.psilim`, sampled evenly in q with at least 4 points per q-window,
for fast evaluation in `free_compute_total` during the edge dW scan.
"""
@with_pool pool function free_compute_wv_spline(ctrl::ForceFreeStatesControl, equil::Equilibrium.PlasmaEquilibrium, intr::ForceFreeStatesInternal)

    profiles = equil.profiles

    # Number of psi grid points for the spline: 4 per q-window minimum
    qedge = profiles.q_spline(ctrl.dW_edge_scan_start)
    npsi = max(4, ceil(Int, (intr.qlim - qedge) * intr.nhigh * 4))
    psi_array = zeros!(pool, Float64, npsi + 1)
    wv_array = zeros!(pool, ComplexF64, npsi + 1, intr.numpert_total, intr.numpert_total)

    # Points evenly spaced in q over [qedge, qlim]; q is monotonic over the scan band, which brackets each root
    psi_array[1], psi_array[npsi+1] = ctrl.dW_edge_scan_start, intr.psilim
    for i in 2:npsi
        qi = qedge + (intr.qlim - qedge) * ((i - 1) / npsi)
        psi_array[i] = find_zero(psi -> profiles.q_spline(psi) - qi, (ctrl.dW_edge_scan_start, intr.psilim), Roots.Brent())
    end

    # Raw vacuum matrix at each scan psi (singfac NOT applied; free_compute_total applies it analytically)
    function vacuum_matrix!(i)
        vac_inputs = Vacuum.VacuumInput(equil, psi_array[i], ctrl.mtheta_vacuum, ctrl.nzeta_vacuum, intr.mlow:intr.mhigh, intr.nlow:intr.nhigh)
        @views wv_array[i, :, :] .= Vacuum.compute_vacuum_response(vac_inputs, intr.wall_settings).wv
    end
    if ctrl.nzeta_vacuum == 1
        # The matrices are independent, so each is its own task. The 3D kernel threads internally instead.
        nblas = BLAS.get_num_threads()
        BLAS.set_num_threads(1)
        try
            Threads.@threads :greedy for i in 1:(npsi+1)
                vacuum_matrix!(i)
            end
        finally
            BLAS.set_num_threads(nblas)
        end
    else
        foreach(vacuum_matrix!, 1:(npsi+1))
    end

    # Flatten 3D array to (npsi+1 × numpert_total^2) for series interpolant
    wv_flat = reshape(wv_array, npsi + 1, intr.numpert_total^2)

    # Complex series interpolant; the default CubicFit handles the endpoints
    wvmat = cubic_interp(psi_array, Series(wv_flat); extrap=ExtendExtrap())

    return wvmat
end

"""
    free_compute_total(equil::Equilibrium.PlasmaEquilibrium, mats::MatrixSplines, intr::ForceFreeStatesInternal, odet::OdeState) -> NamedTuple

Energies of the least stable mode at `odet.psifac`: a trimmed `free_run` called by `findmax_dW_edge!` at
each step of the edge dW scan. The raw vacuum matrix comes from `odet.edge_scan.wvmat`
(see `free_compute_wv_spline`) and is singfac-scaled here.

## Returns

NamedTuple `(total_eigenvalue, plasma_energy, vacuum_energy, vacuum_eigenvalue)`.
"""
@with_pool pool function free_compute_total(equil::Equilibrium.PlasmaEquilibrium, mats::MatrixSplines, intr::ForceFreeStatesInternal, odet::OdeState)

    Npert = intr.numpert_total
    wp = zeros!(pool, ComplexF64, Npert, Npert)
    eigenvalues = zeros!(pool, ComplexF64, Npert)
    wt = zeros!(pool, ComplexF64, Npert, Npert)
    wv = zeros!(pool, ComplexF64, Npert, Npert)
    Nmat = zeros!(pool, ComplexF64, Npert, Npert)
    jmat_local = zeros!(pool, ComplexF64, 2 * intr.mpert - 1)
    eindex = zeros!(pool, Int, Npert)
    evals_real = zeros!(pool, Float64, Npert)
    tmp_v = zeros!(pool, ComplexF64, Npert)

    dV_dpsi = equil.profiles.dVdpsi_spline(odet.psifac)

    # Compute plasma response matrix
    wp .= plasma_response_matrix(odet.u) ./ equil.psio^2

    # Retrieve raw vacuum matrix from spline and apply singfac analytically at the local q.
    # Singfac is not pre-applied in the spline (see free_compute_wv_spline) to avoid interpolating
    # a zero-crossing function near rational surfaces, which would distort the peaks.
    es = odet.edge_scan
    es.wvmat(vec(wv), odet.psifac; hint=es.wv_hint)
    q_at_psifac = equil.profiles.q_spline(odet.psifac)
    # Scale by (m - n*q)(m' - n'*q) [Chance Phys. Plasmas 1997 2161 eq. 126]
    singfac = vec((intr.mlow:intr.mhigh) .- q_at_psifac .* (intr.nlow:intr.nhigh)')
    wv .*= singfac .* singfac'

    # Local power-normalization matrix N(ψ) from the Jacobian Fourier band spline, so the
    # power quotient uses the same surface as W (see power_norm_matrix!)
    mats.ideal.J_spline(jmat_local, odet.psifac; hint=mats._hint)
    power_norm_matrix!(Nmat, jmat_local, intr.mpert, intr.npert, dV_dpsi)

    # Total energy matrix and generalized eigen-decomposition of the pencil (W, N) — the
    # eigenvalues are power-normalized, Jacobian-invariant mode energies
    wt .= wp .+ wv
    Ev = eigen(wt, Nmat)

    # Sort eigenvalues by descending real part
    @inbounds for i in 1:Npert
        evals_real[i] = real(Ev.values[i])
    end
    sortperm!(eindex, evals_real; rev=true)
    for ipert in 1:Npert
        wt[:, ipert] .= Ev.vectors[:, eindex[Npert+1-ipert]]
        eigenvalues[ipert] = Ev.values[eindex[Npert+1-ipert]]
    end

    # Plasma and vacuum energy components for the leading eigenvector via power quotients:
    # plasma_energy + vacuum_energy = total_eigenvalue (wt = wp + wv; λ = v'*wt*v / v'*N*v).
    v = @view wt[:, 1]
    vnorm = real(dot(v, Nmat, v))
    mul!(tmp_v, wp, v)
    plasma_energy = ComplexF64(dot(v, tmp_v)) / vnorm
    mul!(tmp_v, wv, v)
    vacuum_energy = ComplexF64(dot(v, tmp_v)) / vnorm

    # Smallest eigenvalue of the vacuum matrix alone via the pencil (wv, N), so all four outputs
    # share the power-normalized units. The singfac-scaled wv should be PSD by construction
    # (congruence of PSD wv_raw); clamp numerical noise to zero.
    vacuum_eigenvalue = max(0.0, minimum(real.(eigvals(Hermitian(wv), Hermitian(Nmat)))))

    return (total_eigenvalue=eigenvalues[1], plasma_energy=plasma_energy, vacuum_energy=vacuum_energy, vacuum_eigenvalue=vacuum_eigenvalue)
end
