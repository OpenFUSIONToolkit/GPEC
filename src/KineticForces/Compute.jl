"""
    Compute

High-level computation functions for KineticForces.
Orchestrates torque/energy calculations across multiple methods
using adaptive Gauss-Kronrod quadrature at all levels (ψ, λ, energy).
"""

# ============================================================================
# Adaptive Gauss-Kronrod ψ integration via QuadGK.BatchIntegrand
# ============================================================================

# Minimum ψ separation for quadrature panel boundaries: interior points closer than this to
# each other or to a domain bound are merged/dropped, so coincident rational and kinetic-
# resonance surfaces do not create degenerate (near-zero-width) Gauss-Kronrod panels.
const PANEL_MERGE_ATOL = 1e-8

"""
    psi_panel_points(interior, x0, xout) → Vector{Float64}

Build the ψ-quadrature node list `[x0, interior points strictly inside (x0, xout), xout]`.
`interior` is the unsorted union of resonant-surface locations; points closer than `PANEL_MERGE_ATOL`
to each other or to a bound are dropped to avoid degenerate panels. Paneling at these surfaces puts
the narrow resonant torque-density peaks on Gauss-Kronrod interval endpoints.
"""
function psi_panel_points(interior::Vector{Float64}, x0::Float64, xout::Float64)
    pts = sort(filter(p -> x0 + PANEL_MERGE_ATOL < p < xout - PANEL_MERGE_ATOL, interior))
    deduped = [p for (i, p) in enumerate(pts) if i == 1 || p - pts[i-1] > PANEL_MERGE_ATOL]
    return [x0; deduped; xout]
end

"""
    check_psi_quadrature_convergence(total, quad_err, ctrl, method)

Warn when the ψ torque quadrature terminated without satisfying the requested tolerances
(hit `maxevals_psi`), or when a nonzero user-set `atol_psi` dominated termination — the
silent-garbage scenario for weak applied fields, since NTV scales as δB². Error when the
torque or its error estimate is not finite, which the tolerance comparisons cannot catch.
"""
function check_psi_quadrature_convergence(total::ComplexF64, quad_err::Float64,
    ctrl::KineticForcesControl, method::String)
    isfinite(total) && isfinite(quad_err) || error("ψ torque quadrature ($method) returned a non-finite torque $total (error estimate $quad_err).")
    if quad_err > max(ctrl.atol_psi, ctrl.rtol_psi * abs(total))
        @warn "ψ torque quadrature ($method) did not converge within maxevals_psi=$(ctrl.maxevals_psi): " *
              "error estimate $quad_err vs |T|=$(abs(total)) N·m. Raise maxevals_psi or loosen rtol_psi."
    elseif ctrl.atol_psi > ctrl.rtol_psi * abs(total)
        @warn "atol_psi=$(ctrl.atol_psi) N·m dominated ψ quadrature termination ($method): " *
              "|T|=$(abs(total)) N·m is small relative to atol_psi, so the relative error is uncontrolled. " *
              "NTV scales as δB², so weak applied fields shrink the torque quadratically — recommend atol_psi=0 (rtol-only)."
    end
    return nothing
end

"""
    integrate_psi_quadgk(n, nl, zi, mi, wdfac, divxfac, electron, method,
                          equil, intr, ctrl, kinetic_profiles; psi_min, psi_max, axis_psi_c) → NamedTuple

Integrate torque over ψ using adaptive Gauss-Kronrod quadrature with
`QuadGK.BatchIntegrand`. Every integrand evaluation is logged as a diagnostic T(ψ) profile.

# Returns

NamedTuple with:

  - `total::ComplexF64`: Total integrated torque
  - `torque_profile`: NamedTuple `(psi, dtdpsi, t_cumulative, dtdpsi_ell, ell)` from the evaluation points
  - `matrix_integrated`: Trapezoidal-integrated mpert×mpert×6 matrix (if matrix method)
  - `psi_nsteps::Int`: Number of integrand evaluations
  - `psi_quad_error::Float64`: Quadrature error estimate for the total torque
  - `panel_psis::Vector{Float64}`: Quadrature panel boundaries actually used (bounds + interior resonant surfaces)
  - `resonance_psis::Vector{Float64}`: Located kinetic-resonance ψ surfaces (Ω_ℓ(x=1)=0), for diagnostics/plotting

The integral is paneled at the rational surfaces (`intr.sing_psis`) and kinetic resonances, and capped
at `ctrl.maxevals_psi` evaluations; a warning is emitted if the quadrature fails to reach
`ctrl.rtol_psi`/`ctrl.atol_psi` or if a nonzero `atol_psi` dominates termination.
"""
function integrate_psi_quadgk(
    n::Int, nl::Int, zi::Int, mi::Int,
    wdfac::Float64, divxfac::Float64, electron::Bool,
    method::String, equil, intr::KineticForcesInternal, ctrl::KineticForcesControl,
    kinetic_profiles::Equilibrium.KineticProfileSplines;
    psi_min::Float64=0.0, psi_max::Float64=1.0, axis_psi_c::Float64=0.0,
    f0type::String=ctrl.f0type, ebirth::Float64=Inf
)
    is_matrix_method = occursin("mm", method)
    mpert = intr.mpert

    # Start at psilow (degenerate bounce/drift frequencies at the axis) or where the perturbation data starts, if later;
    # stop at intr.psilim, where it ends.
    x0 = max(psi_min, equil.config.psilow, intr.psilow)
    xout = min(psi_max, intr.psilim, 1.0 - 1e-6)

    if x0 >= xout
        return (total=ComplexF64(0.0), torque_profile=nothing, matrix_integrated=nothing, psi_nsteps=0, psi_quad_error=0.0,
            panel_psis=Float64[], resonance_psis=Float64[])
    end

    # Near-axis validity suppression on the torque density. `axis_psi_c` is the run's single
    # boundary (widest-orbit species, cleared of rationals), so the quadrature domain matches the
    # EL kinetic matrices and the Validity output; below it the integrand is identically zero.
    # The orbit-averaged method has no orbit-width limit and is never suppressed.
    psi_c = ctrl.axis_validity_suppression && method_kind(method) != :orbit ? axis_psi_c : 0.0
    x0 = max(x0, psi_c)
    if x0 >= xout
        return (total=ComplexF64(0.0), torque_profile=nothing, matrix_integrated=nothing, psi_nsteps=0, psi_quad_error=0.0,
            panel_psis=Float64[], resonance_psis=Float64[])
    end
    psi_c > 0 && @info "Kinetic axis-validity suppression in ψ torque quadrature: domain starts at psi_c=$(round(psi_c; sigdigits=3))"

    # Each batch is threaded in two passes, `chunk` nodes at a time: per-node surface setup, then every
    # (node, ℓ) pitch quadrature. Harmonics are reduced in fixed ℓ order, so the sum is independent of
    # thread count. `:static` keeps the threadid()-indexed slots sound; never nest it.
    nharm = 1 + 2 * nl
    rtol_pitch = torque_pitch_rtol(ctrl)
    nth = Threads.maxthreadid()
    chunk = is_matrix_method ? nth : 2 * nth
    thread_tpsi = [Ref{ComplexF64}(0.0im) for _ in 1:nth]
    thread_wtw = is_matrix_method ? [zeros(ComplexF64, mpert, mpert, 6) for _ in 1:nth] : nothing

    logged_psi = Float64[]
    logged_dtdpsi = ComplexF64[]
    logged_dtdpsi_ell = Vector{Vector{ComplexF64}}()
    logged_elems = is_matrix_method ? Vector{Array{ComplexF64,3}}() : nothing
    logged_lost = Float64[]
    logged_ext, logged_extmax, logged_strikes = NTuple{3,Float64}[], Float64[], Matrix{Float64}[]
    logged_core = Float64[]

    function psi_batch!(y::AbstractVector{ComplexF64}, x::AbstractVector)
        for c0 in 1:chunk:length(x)
            idx = c0:min(c0 + chunk - 1, length(x))
            nc = length(idx)

            surfaces = Vector{Any}(undef, nc)
            Threads.@threads :static for j in 1:nc
                surfaces[j] = _torque_surface(Float64(x[idx[j]]), zi, mi, electron, method, equil, intr, kinetic_profiles;
                    need_matrices=is_matrix_method, n, wdfac, divxfac, ebirth)
            end

            harm_vals = Matrix{ComplexF64}(undef, nharm, nc)
            harm_elems = is_matrix_method ? [zeros(ComplexF64, mpert, mpert, 6) for _ in 1:nharm, _ in 1:nc] : nothing
            Threads.@threads :static for item in 1:(nc*nharm)
                j, ell_idx = divrem(item - 1, nharm) .+ 1
                tid = Threads.threadid()
                l = ell_idx - 1 - nl
                w = is_matrix_method ? thread_wtw[tid] : nothing
                is_matrix_method && fill!(w, 0)
                tpsi!(thread_tpsi[tid], Float64(x[idx[j]]), n, l, zi, mi, wdfac, divxfac,
                    electron, method, equil, intr, kinetic_profiles;
                    op_wmats=w, surface=surfaces[j],
                    nutype=ctrl.nutype, f0type, nufac=ctrl.collisionality_factor, ebirth,
                    atol_xlmda=ctrl.atol_pitch, rtol_xlmda=rtol_pitch,
                    atol_x=ctrl.atol_x, rtol_x=ctrl.rtol_x,
                    nested_tolerance_margin=ctrl.nested_tolerance_margin)
                harm_vals[ell_idx, j] = thread_tpsi[tid][]
                is_matrix_method && (harm_elems[ell_idx, j] .= w)
            end

            for j in 1:nc
                k = idx[j]
                psi = Float64(x[k])
                # Reduce in fixed ℓ order (bit-identical to the serial sum).
                total = ComplexF64(0.0)
                for ell_idx in 1:nharm
                    total += harm_vals[ell_idx, j]
                end
                envelope = kinetic_axis_validity_envelope(psi, psi_c)
                total *= envelope
                y[k] = total

                push!(logged_psi, psi)
                push!(logged_dtdpsi, total)
                orb = get(surfaces[j], :orbit, nothing)
                push!(logged_lost, orb === nothing ? NaN : orb.lost_fraction)
                push!(logged_core, orb === nothing ? NaN : orb.core_fraction)
                push!(logged_ext, orb === nothing ? (NaN, NaN, NaN) : orb.exterior_fraction)
                push!(logged_extmax, orb === nothing ? NaN : orb.exterior_psi_max)
                orb === nothing || isempty(orb.wall_strikes) || push!(logged_strikes, hcat(fill(psi, size(orb.wall_strikes, 1)), orb.wall_strikes))
                # Same envelope as `total` so Σ_ℓ still reproduces it.
                push!(logged_dtdpsi_ell, harm_vals[:, j] .* envelope)
                if is_matrix_method
                    elems_accum = zeros(ComplexF64, mpert, mpert, 6)
                    for ell_idx in 1:nharm
                        elems_accum .+= harm_elems[ell_idx, j]
                    end
                    elems_accum .*= envelope
                    push!(logged_elems, elems_accum)
                end
            end
        end
    end

    # Panels at the rational surfaces the run resolved plus the kinetic-resonance
    # surfaces (thermal-energy Ω_ℓ = 0 for ℓ ∈ -nl:nl) — both are torque-density peaks.
    resonance_psis = kinetic_resonance_psi_nodes(kinetic_profiles, equil; n, nl, zi, mi, electron, wdfac)
    pts = psi_panel_points(vcat(intr.sing_psis, resonance_psis, [2 * psi_c]), x0, xout)

    bi = QuadGK.BatchIntegrand(psi_batch!, ComplexF64[], Float64[])
    total, quad_err = quadgk(bi, pts...; atol=ctrl.atol_psi, rtol=ctrl.rtol_psi, maxevals=ctrl.maxevals_psi)

    check_psi_quadrature_convergence(total, quad_err, ctrl, method)

    # Sort logs by ψ for the diagnostic torque profile.
    perm = sortperm(logged_psi)
    sorted_psi = logged_psi[perm]
    sorted_dtdpsi = logged_dtdpsi[perm]
    # Per-ℓ profile, permuted by the SAME `perm`: QuadGK visits nodes in refinement order, not in
    # ψ order, so a per-ℓ log left unsorted would misalign with `sorted_psi` without any error.
    # `reduce(hcat, ...)` builds (nharm, npsi); transpose so ψ is the first axis, as `dtdpsi` is.
    sorted_dtdpsi_ell = isempty(logged_dtdpsi_ell) ? zeros(ComplexF64, 0, 0) :
                        permutedims(reduce(hcat, logged_dtdpsi_ell[perm]))

    # Cumulative trapezoidal integration for T(ψ) profile
    npts = length(sorted_psi)
    t_cumulative = Vector{ComplexF64}(undef, npts)
    if npts >= 1
        t_cumulative[1] = ComplexF64(0.0)
        for i in 2:npts
            dpsi = sorted_psi[i] - sorted_psi[i-1]
            t_cumulative[i] = t_cumulative[i-1] + 0.5 * (sorted_dtdpsi[i-1] + sorted_dtdpsi[i]) * dpsi
        end
    end

    torque_profile =
        npts > 1 ?
        (psi=sorted_psi, dtdpsi=sorted_dtdpsi, t_cumulative=t_cumulative,
            dtdpsi_ell=sorted_dtdpsi_ell, ell=collect(-nl:nl), lost_fraction=logged_lost[perm], core_fraction=logged_core[perm],
            exterior_fraction=[logged_ext[perm][i][k] for i in 1:npts, k in 1:3], exterior_psi_max=logged_extmax[perm],
            wall_strikes=isempty(logged_strikes) ? zeros(0, 4) : reduce(vcat, logged_strikes)) : nothing

    # Trapezoidal integration of kinetic matrices over ψ (matrix methods only)
    matrix_integrated = nothing
    if is_matrix_method && !isnothing(logged_elems) && length(logged_elems) > 1
        sorted_elems = logged_elems[perm]
        matrix_integrated = zeros(ComplexF64, mpert, mpert, 6)
        for i in 2:npts
            dpsi = sorted_psi[i] - sorted_psi[i-1]
            matrix_integrated .+= 0.5 .* (sorted_elems[i-1] .+ sorted_elems[i]) .* dpsi
        end
    end

    in_span(p) = x0 + PANEL_MERGE_ATOL < p < xout - PANEL_MERGE_ATOL
    n_rational = count(in_span, intr.sing_psis)
    n_resonance = count(in_span, resonance_psis)
    @info "ψ torque quadrature ($method): T=$total N·m, error estimate $quad_err, $npts integrand evaluations over " *
          "$(length(pts) - 1) panels ($n_rational rational + $n_resonance kinetic resonance surfaces)"

    return (total=total, torque_profile=torque_profile, matrix_integrated=matrix_integrated, psi_nsteps=npts, psi_quad_error=quad_err,
        panel_psis=pts, resonance_psis=sort(resonance_psis))
end


# ============================================================================
# High-level orchestration
# ============================================================================

"""
    _accumulate_interp!(acc, grid, xs, ys)

Add the linear interpolant of `(xs, ys)` onto `grid` into `acc`, contributing zero outside
`[xs[1], xs[end]]`. `xs` must be sorted ascending. A duplicate node or the right endpoint takes
`ys[j]` directly rather than dividing by a zero interval. Shared by the total and per-ℓ profiles in
[`combine_species_states`](@ref) so both use identical interpolation.
"""
function _accumulate_interp!(acc, grid, xs::AbstractVector{Float64}, ys::AbstractVector{ComplexF64})
    for (k, ψ) in enumerate(grid)
        (ψ < xs[1] || ψ > xs[end]) && continue
        j = searchsortedlast(xs, ψ)
        if j == length(xs) || xs[j+1] == xs[j]   # endpoint or duplicate node: no interpolation
            acc[k] += ys[j]
        else
            t = (ψ - xs[j]) / (xs[j+1] - xs[j])
            acc[k] += (1 - t) * ys[j] + t * ys[j+1]
        end
    end
    return acc
end

"""
    combine_species_states(states) -> KineticForcesState

Sum per-species [`KineticForcesState`](@ref) results into a single total (τ = Σ_s τ_s). Per
method the scalar `total_torque`/`total_energy` are summed exactly; dT/dψ is summed by linear
interpolation onto the union of the species ψ grids and `t_cumulative` re-integrated by trapezoid, so
its endpoint need not equal the summed `total_torque`. Per-species diagnostics (`torque_profile`,
`records`, `panel_psis`, `resonance_psis`) are not aggregated and are left at their defaults.
"""
function combine_species_states(states::AbstractVector{KineticForcesState})
    combined = KineticForcesState()
    isempty(states) && return combined
    method_names = sort(unique(Iterators.flatten(keys(s.method_results) for s in states)))
    for mname in method_names
        results = [s.method_results[mname] for s in states if haskey(s.method_results, mname)]
        isempty(results) && continue
        grid = sort(unique(reduce(vcat, (r.psi_grid for r in results); init=Float64[])))
        # Sum each species' dT/dψ onto the union grid; zero outside a species' ψ range.
        dtdpsi = zeros(ComplexF64, length(grid))
        for r in results
            length(r.psi_grid) >= 2 || continue
            o = sortperm(r.psi_grid)
            _accumulate_interp!(dtdpsi, grid, r.psi_grid[o], r.dtdpsi[o])
        end

        # Per-ℓ profile, interpolated onto the same union grid column by column. Only combined
        # when every species carries it on an identical ℓ range; otherwise left empty.
        ell = first(results).ell
        has_ell = !isempty(ell) && all(r -> r.ell == ell && size(r.dtdpsi_ell, 2) == length(ell) &&
                                                size(r.dtdpsi_ell, 1) == length(r.psi_grid), results)
        dtdpsi_ell = zeros(ComplexF64, has_ell ? length(grid) : 0, has_ell ? length(ell) : 0)
        if has_ell
            for r in results
                length(r.psi_grid) >= 2 || continue
                o = sortperm(r.psi_grid)
                xs = r.psi_grid[o]
                for j in eachindex(ell)
                    _accumulate_interp!(view(dtdpsi_ell, :, j), grid, xs, r.dtdpsi_ell[o, j])
                end
            end
            # Take the total from the per-ℓ row sum so Σ_ℓ ≡ dtdpsi holds exactly rather than to
            # interpolation roundoff. Linear interpolation commutes with the sum, so this is the
            # same quantity the loop above produced.
            dtdpsi = vec(sum(dtdpsi_ell; dims=2))
        end

        tcum = zeros(ComplexF64, length(grid))
        for j in 2:length(grid)
            tcum[j] = tcum[j-1] + 0.5 * (dtdpsi[j] + dtdpsi[j-1]) * (grid[j] - grid[j-1])
        end
        combined.method_results[mname] = MethodResult(;
            method=mname, nn=first(results).nn,
            total_torque=sum(r.total_torque for r in results),
            total_energy=sum(r.total_energy for r in results),
            psi_grid=grid, dtdpsi=dtdpsi, t_cumulative=tcum,
            dtdpsi_ell=dtdpsi_ell, ell=(has_ell ? ell : Int[]),
            psi_nsteps=sum(r.psi_nsteps for r in results))
    end
    return combined
end

"""
    compute_torque_all_methods!(state::KineticForcesState, intr::KineticForcesInternal,
                                ctrl::KineticForcesControl, equil, kinetic_profiles;
                                axis_psi_c=0.0, z, m, electron)

Calculate torque/energy for all enabled methods by ψ quadrature (`integrate_psi_quadgk`), summing over
toroidal mode numbers and assembling block-diagonal kinetic matrices for the matrix methods.

# Arguments

  - `state::KineticForcesState`: Accumulates results for all methods
  - `intr::KineticForcesInternal`: Internal state with equilibrium data
  - `ctrl::KineticForcesControl`: Control parameters specifying which methods to run
  - `equil`: PlasmaEquilibrium with 2D interpolants
  - `kinetic_profiles::Equilibrium.KineticProfileSplines`: Named kinetic-profile splines
  - `axis_psi_c`: the run's near-axis validity boundary, suppressing the torque density below it
    (`KineticForces.axis_validity_boundary`); 0 disables the suppression
  - `z`, `m`, `electron`: the species whose torque this is; default the equilibrium's main ion, with
    `ctrl.electron`. The species sum calls this once per resolved species.
  - `f0type`, `ebirth`: the species' equilibrium distribution (default `ctrl.f0type`) and, for `"slowingdown"`, its birth
    energy in J; the slowing-down species carries its critical energy in the temperature slot of `kinetic_profiles`
"""
function compute_torque_all_methods!(state::KineticForcesState, intr::KineticForcesInternal,
    ctrl::KineticForcesControl, equil,
    kinetic_profiles::Equilibrium.KineticProfileSplines;
    axis_psi_c::Float64=0.0, z::Int=main_ion(equil)[1], m::Int=main_ion(equil)[2], electron::Bool=ctrl.electron,
    f0type::String=ctrl.f0type, ebirth::Float64=Inf)

    if ctrl.forb_flag && intr.orbit_field === nothing
        intr.orbit_potential = ctrl.orbit_potential
        intr.orbit_field = guiding_center_field(equil; omegaE=ctrl.orbit_potential ? kinetic_profiles.omegaE_spline : nothing, psi_max=intr.psilim)
        intr.orbit_lmax, intr.orbit_nlambda, intr.orbit_nenergy = ctrl.bounce_harmonic_max, ctrl.orbit_nlambda, ctrl.orbit_nenergy
        intr.orbit_energy_tol, intr.orbit_umax = ctrl.orbit_energy_tol, ctrl.orbit_umax
        wall = orbit_wall(equil; fallback=intr.vacuum_wall)
        wall === nothing && @warn "forb: no wall (a g-file limiter enclosing the plasma, or a [Wall] shape); orbits reaching ψ_lim are lost there"
        intr.orbit_field_rz = wall === nothing ? nothing : cylindrical_orbit_field(equil, intr.orbit_field; wall)
        pe = intr.perturbed_state
        if intr.orbit_field_rz !== nothing && pe !== nothing
            if isempty(pe.response_b_rootarea)
                @warn "forb: no free-boundary response, so no field outside ψ_lim; orbits that cross it are not followed back"
            else
                intr.orbit_exterior = exterior_drive(pe, intr.orbit_field_rz, orbit_switch_surface(intr.orbit_field.psi_max, intr.sing_psis);
                    psi_lim=intr.orbit_field.psi_max)
            end
        end
    end

    for entry in METHOD_REGISTRY
        getfield(ctrl, entry.flag) || continue

        method = entry.name
        intr.method = method
        is_matrix_method = occursin("mm", method)

        if intr.verbose
            println("---------------------------------------------")
            println("$method - $(entry.doc)")
        end

        # Allocate full block-diagonal matrix if needed
        op_wmats_full = nothing
        if is_matrix_method && intr.numpert_total > 0
            op_wmats_full = zeros(ComplexF64, intr.numpert_total, intr.numpert_total, 6)
        end

        total_torque = ComplexF64(0.0)
        npert = max(intr.npert, 1)

        # Capture per-ψ profile and step count from the single-n case (or the
        # first n when npert > 1) for output diagnostics.
        psi_grid_out = Float64[]
        dtdpsi_out = ComplexF64[]
        t_cum_out = ComplexF64[]
        dtdpsi_ell_out = zeros(ComplexF64, 0, 0)
        ell_out = Int[]
        psi_nsteps_total = 0
        panel_psis_out = Float64[]
        resonance_psis_out = Float64[]
        lost_out, core_out = Float64[], Float64[]
        ext_out, extmax_out, strikes_out = zeros(0, 3), Float64[], zeros(0, 4)

        for n_idx in 1:npert
            n = intr.nlow + n_idx - 1

            # Adaptive QuadGK integration over ψ
            result = integrate_psi_quadgk(
                n, ctrl.bounce_harmonic_max, z, m,
                ctrl.magnetic_drift_factor, ctrl.divxi_factor, electron,
                method, equil, intr, ctrl, kinetic_profiles;
                psi_min=ctrl.psilims[1], psi_max=ctrl.psilims[2], axis_psi_c=axis_psi_c, f0type, ebirth)

            total_torque += result.total
            psi_nsteps_total += result.psi_nsteps

            if n_idx == 1
                panel_psis_out = result.panel_psis
                resonance_psis_out = result.resonance_psis
                if !isnothing(result.torque_profile)
                    psi_grid_out = result.torque_profile.psi
                    dtdpsi_out = result.torque_profile.dtdpsi
                    t_cum_out = result.torque_profile.t_cumulative
                    # Profiles come from the first n only, while `total_torque` sums over all n.
                    # So sum(dtdpsi_ell; dims=2) == dtdpsi always, but neither integrates to
                    # `total_torque` when npert > 1.
                    dtdpsi_ell_out = result.torque_profile.dtdpsi_ell
                    ell_out = result.torque_profile.ell
                    if method_kind(method) == :orbit
                        lost_out, core_out = result.torque_profile.lost_fraction, result.torque_profile.core_fraction
                        if intr.orbit_field_rz !== nothing
                            ext_out, extmax_out = result.torque_profile.exterior_fraction, result.torque_profile.exterior_psi_max
                            strikes_out = result.torque_profile.wall_strikes
                        end
                    end
                end
            end

            # Insert n-block into full matrix
            if is_matrix_method && !isnothing(result.matrix_integrated) && !isnothing(op_wmats_full)
                i_start = (n_idx - 1) * intr.mpert + 1
                i_end = n_idx * intr.mpert
                op_wmats_full[i_start:i_end, i_start:i_end, :] .= result.matrix_integrated
            end
        end

        # Eq. (19) Logan et al. PoP 20, 122507 (2013): Im(T) = 2n·δW_k. δW_k is real.
        total_energy = imag(total_torque) / (2 * intr.nlow)

        result_entry = MethodResult(;
            method=method,
            nn=intr.nlow,
            total_torque=total_torque,
            total_energy=total_energy,
            psi_grid=psi_grid_out,
            dtdpsi=dtdpsi_out,
            t_cumulative=t_cum_out,
            dtdpsi_ell=dtdpsi_ell_out,
            ell=ell_out,
            psi_nsteps=psi_nsteps_total,
            panel_psis=panel_psis_out,
            resonance_psis=resonance_psis_out,
            lost_fraction=lost_out,
            core_fraction=core_out,
            exterior_fraction=ext_out,
            exterior_psi_max=extmax_out,
            wall_strikes=strikes_out
        )
        state.method_results[method] = result_entry

        if is_matrix_method && !isnothing(op_wmats_full)
            state.kinetic_matrices[method] = op_wmats_full
        end

        if intr.verbose
            @printf("%-24s%11.3e\n", "Total torque = ", real(total_torque))
            @printf("%-24s%11.3e\n", "Total Kinetic Energy = ", imag(total_torque) / (2 * intr.nlow))
            if imag(total_torque) != 0.0
                @printf("%-24s%11.3e\n", "alpha/s  = ", real(total_torque) / (-1 * imag(total_torque)))
            end
            println("$method - Finished")
            println("---------------------------------------------")
        end
    end
end

"""
    kinetic_torque(pe, ctrl::KineticForcesControl; verbose=false) -> KineticForcesResult

The kinetic (NTV) torque of the perturbed equilibrium `pe`, evaluated with the model settings `ctrl` on the
kinetic profiles attached to its equilibrium. A multi-species plasma adds each species' contribution.
Call `save_to_hdf5(target, kf)` to save the result.

```julia
pe = perturbed_equilibrium(plasma_response(ffs), RMPField("forcing.dat"))
kf = kinetic_torque(pe, KineticForcesControl())
```
"""
function kinetic_torque(pe::PerturbedEquilibrium.PerturbedEquilibriumState, ctrl::KineticForcesControl; verbose::Bool=false)
    ffs = pe.response.ffs
    equil = ffs.equil
    equil.kinetic === nothing && error("kinetic_torque needs kinetic profiles on the equilibrium: set kinetic_file or call attach_kinetic_profiles!")
    kinetic_profiles = ntv_profiles(ctrl, equil)
    species = ntv_species(ctrl, equil)
    # One boundary for the whole run, shared with the EL kinetic matrices and the Validity output.
    axis_psi_c = axis_validity_boundary(ctrl, species, kinetic_profiles, equil, Float64[sng.psifac for sng in ffs.surfaces])

    kf_intr = KineticForcesInternal(equil; verbose)
    set_perturbation_data!(kf_intr, pe, ffs, equil, ffs.metric)
    fb = ffs.free_boundary
    ffs.wall_settings === nothing || fb === nothing || (kf_intr.vacuum_wall = fb.wall_pts[:, [1, 3]])
    if ctrl.alpha
        species === nothing && error("alpha = true needs D and T entries in ion_species")
        alpha = alpha_species(species, kinetic_profiles; ebirth=ctrl.alpha_birth_energy * eV)
    end
    if species === nothing
        total = KineticForcesState()
        compute_torque_all_methods!(total, kf_intr, ctrl, equil, kinetic_profiles; axis_psi_c)
        return KineticForcesResult(total, Pair{String,KineticForcesState}[], axis_psi_c, pe, ctrl)
    end
    per_species = Pair{String,KineticForcesState}[]
    for sp in species
        state = KineticForcesState()
        compute_torque_all_methods!(state, kf_intr, ctrl, equil, sp.profiles; axis_psi_c, z=sp.z, m=sp.m, electron=sp.electron)
        push!(per_species, String(sp.label) => state)
    end
    if ctrl.alpha
        state = KineticForcesState()
        compute_torque_all_methods!(state, kf_intr, ctrl, equil, alpha.profiles; axis_psi_c, z=alpha.z, m=alpha.m, electron=false,
            f0type="slowingdown", ebirth=ctrl.alpha_birth_energy * eV)
        push!(per_species, String(alpha.label) => state)
    end
    return KineticForcesResult(combine_species_states(last.(per_species)), per_species, axis_psi_c, pe, ctrl)
end
