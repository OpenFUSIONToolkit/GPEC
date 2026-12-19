"""
    SolutionProfiles

The solve's ξ solution on its radial grid, in the exact shape PerturbedEquilibrium consumes.
Field names mirror the `OdeState` store subset so the consumers read the same names whichever
formalism produced the solution.

## Fields

  - `basis::Symbol` - The basis the profiles are in: `:el_axis` (an ODE integrator's solution columns) or
    `:unit_edge` (the ideal Galerkin solution or a `MatchProblem` solution; each column has unit displacement of one
    edge mode).
  - `step::Int` - Number of stored radial nodes.
  - `psi_store::Vector{Float64}` - ψ at each node.
  - `q_store::Vector{Float64}` - Safety factor at each node.
  - `u_store::Array{ComplexF64,4}` - `(N, N, 2, step)` solution state: Ξ_ψ in the first
    component and its conjugate momentum in the second.
  - `du_store::Array{ComplexF64,3}` - `(N, N, step)` dΞ_ψ/dψ.
  - `xi_s_store::Array{ComplexF64,3}` - `(N, N, step)` Clebsch displacement Ξ_s.
"""
struct SolutionProfiles
    basis::Symbol
    step::Int
    psi_store::Vector{Float64}
    q_store::Vector{Float64}
    u_store::Array{ComplexF64,4}
    du_store::Array{ComplexF64,3}
    xi_s_store::Array{ComplexF64,3}
end

"""
    ForceFreeStatesResult

The published product of a force-free-states solve: everything downstream stages
(PerturbedEquilibrium, KineticForces, SLAYER, the HDF5 writer) are allowed to read.
`ForceFreeStatesInternal` remains solve-time scratch and does not cross a module boundary
once this has been built.

Optional fields are `Union{Nothing,T}` and follow a presence-equals-capability rule: a
consumer that needs one gates on [`require`](@ref) (or [`require_solution`](@ref) for the
ξ profiles) and warns-and-skips rather than erroring, so a result from an integrator that
cannot supply a given product still flows through the pipeline. PerturbedEquilibrium refuses
Galerkin results without `free_boundary`, and builds only the asymptotic singular-coupling metrics for `:matched` results.

Every final result records how its basis crosses the rational surfaces, so `penetrated_area_weighted_field` and `closure` are always present.
A Forward or Riccati solve applies the ideal jump condition at the rationals; a Galerkin solve
is ideal-closed by its EF columns.

## Fields

  - `integrator::Symbol` - `:forward`, `:riccati`, or `:galerkin`.
  - `control::ForceFreeStatesControl` - Provenance snapshot of the controls the solve ran with.
  - `equil::Equilibrium.PlasmaEquilibrium` - The equilibrium actually integrated against (the re-formed one on the two-pass path).
  - `mlow`, `mhigh`, `mpert`, `nlow`, `nhigh`, `npert`, `numpert_total` - Resolved (m, n) mode space; see `ModeSpace`.
  - `psilow`, `psilim`, `qlim`, `q1lim` - Integration bounds, and q with its ψ-derivative at `psilim`.
  - `problem`, `algorithm` - Problem and integrator retained by the public solve for reproducible output.
  - `wall_settings::Union{Nothing,Vacuum.WallSettings}` - Wall shape used by the vacuum calculation.
  - `metric::MetricData`, `mats::MatrixSplines` - Metric data and Euler-Lagrange matrix interpolants.
  - `surfaces::Vector{SingType}` - Ideal singular surfaces in the integration domain, with asymptotic bases and GGJ coefficients.
  - `kinetic::NamedTuple` - Kinetic singular-surface scan (`kmsing`, `kinsing`, `scan_psi`, `scan_cond`, `scan_threshold`); empty unless the finder ran.
  - `closure::Symbol` - How the basis crosses the rationals: `:ideal` (the ideal jump
    condition was imposed), `:regular` (kinetic terms regularize the force balance equations so no closure is needed) or
    `:matched` (an inner-layer solution was matched in). A `:matched` result carries the matched edge response as `wp`.
  - `penetrated_area_weighted_field::Matrix{ComplexF64}` - `(msing × numpert_total)` penetrated 𝒥b^ψ at each
    layer center over the surface area, in T, per surface (rows follow `surfaces`) and driving mode; all zeros under `:ideal` and `:regular` closure.
  - `match::Union{Nothing,MatchResult}` - The [`MatchResult`](@ref) of a `MatchProblem` solve; `nothing` otherwise.
  - `solution::Union{Nothing,SolutionProfiles}` - THE solve's ξ solution; `nothing` when the
    formalism produced none.
  - `basis::Union{Nothing,OuterSolutionBasis}` - The outer-region solutions a `MatchProblem` combines, from a
    Galerkin solve or a Riccati solve that computed Δ_EF; `nothing` otherwise.
  - `diagnostics::Union{Nothing,OdeState}` - The integrator's raw ODE state (ψ trace, `crit`,
    edge scan, asymptotic coefficients). Written to HDF5; not a consumable solution.
  - `wp::Union{Nothing,Matrix{ComplexF64}}` - Fixed-boundary plasma energy matrix at `psilim`, the edge
    displacement → edge momentum map over ψ₀² [Glasser 2016 PoP 23 072505, Eq. 66]: `(U₂·U₁⁻¹)/ψ₀²` for an
    Euler-Lagrange sweep (regardless of `vac_flag`; equals `free_boundary.wp` when that ran), the EF-column
    edge response over ψ₀² for Galerkin. Under `:matched` closure it is the complex matched edge response, whose
    anti-Hermitian part is the torque the inner layers absorb [Logan 2013, eq. 19].
  - `free_boundary::Union{Nothing,FreeBoundaryResult}` - Free-boundary energies and eigenmodes; `nothing` when the vacuum step was skipped or the formalism computes none.
  - `delta_prime::Union{Nothing,DeltaPrimeData}` - Δ′/outer-region matching payload from
    whichever formalism ran (Riccati BVP or Galerkin); `nothing` when neither produced one.
  - `galerkin::Union{Nothing,GalerkinResult}` - RDCON Galerkin solver internals and FEM
    diagnostics. Its Δ′ payload lives in `delta_prime`, not here.
  - `layer_overlap` - The binding resistive-layer overlap scan (`Tearing.LayerOverlapScan`) when
    `psilim_from_layer_overlap` or the automatic edge capped the domain; `nothing` otherwise.
"""
struct ForceFreeStatesResult{E<:Equilibrium.PlasmaEquilibrium,F<:MatrixSplines,P,A,C<:ForceFreeStatesControl,L} <: ModeSpace
    problem::P
    algorithm::A
    integrator::Symbol
    control::C
    equil::E

    # Mode space and integration domain, copied out of the solve-time scratch.
    mlow::Int
    mhigh::Int
    mpert::Int
    nlow::Int
    nhigh::Int
    npert::Int
    numpert_total::Int
    psilow::Float64
    psilim::Float64
    qlim::Float64
    q1lim::Float64
    wall_settings::Union{Nothing,Vacuum.WallSettings}

    # Assembly products, always present.
    metric::MetricData
    mats::F
    surfaces::Vector{SingType}
    kinetic::@NamedTuple{kmsing::Int, kinsing::Vector{SingType}, scan_psi::Vector{Float64}, scan_cond::Vector{Float64}, scan_threshold::Float64}

    # Closure of the basis at the rationals, always present.
    closure::Symbol
    penetrated_area_weighted_field::Matrix{ComplexF64}
    match::Union{Nothing,MatchResult}

    # Per-formalism products; presence is the capability signal.
    solution::Union{Nothing,SolutionProfiles}
    diagnostics::Union{Nothing,OdeState}
    wp::Union{Nothing,Matrix{ComplexF64}}
    free_boundary::Union{Nothing,FreeBoundaryResult}
    delta_prime::Union{Nothing,DeltaPrimeData}
    basis::Union{Nothing,OuterSolutionBasis}
    galerkin::Union{Nothing,GalerkinResult}
    layer_overlap::L
end

"""
    require(result::ForceFreeStatesResult, field::Symbol, calc::AbstractString) -> Bool

Warn-and-skip gate: `true` iff the optional field `field` was populated by the integrator
that produced `result`. Warns naming the calculation being skipped otherwise.
"""
function require(result::ForceFreeStatesResult, field::Symbol, calc::AbstractString)
    getfield(result, field) === nothing || return true
    @warn "Skipping $calc: `$field` was not produced by the $(result.integrator) integrator"
    return false
end

"""
    require_solution(result::ForceFreeStatesResult, calc::AbstractString) -> Bool

Warn-and-skip gate for ξ-profile consumers: [`require`](@ref) specialized to `solution`,
with a message naming what a solution takes to produce.
"""
function require_solution(result::ForceFreeStatesResult, calc::AbstractString)
    result.solution === nothing || return true
    @warn "Skipping $calc: no ξ solution — dense profiles require a Forward, Riccati or matched Galerkin run; " *
          "this result came from the $(result.integrator) integrator"
    return false
end

# Columns of the Galerkin error-field (EF) drives.
gal_ef_columns(gal::GalerkinResult) = (2gal.msing+1):size(gal.edge_response, 2)

# Plasma energy matrix W_P of the Galerkin EF columns, in the units of `(U₂·U₁⁻¹)/ψ₀²`.
gal_wp(gal::GalerkinResult, psio::Float64) = gal.edge_response[:, gal_ef_columns(gal)] ./ psio^2

# `SolutionProfiles` of the closed columns `xi`, `xi_deriv` (npert, ngrid, ncol) on the grid of `basis`: on-surface
# `issing` points are dropped and Ξ_s = −A⁻¹(B·Ξ′ + C·Ξ) as in `sing_der!`.
function _unit_edge_profiles(basis::OuterSolutionBasis, xi::AbstractArray{ComplexF64,3}, xi_deriv::AbstractArray{ComplexF64,3}, mats::MatrixSplines)
    npert = size(xi, 1)

    keep = .!basis.issing
    psi_f = basis.psi[keep]
    q_f = basis.q[keep]
    xi_f = xi[:, keep, :]          # (npert, ngrid_f, ncol)
    dxi_f = xi_deriv[:, keep, :]
    ngrid_f = length(psi_f)

    # u_store[:, :, 2] stays zero: the conjugate momentum has no consumer on this path.
    u_store = zeros(ComplexF64, npert, npert, 2, ngrid_f)
    du_store = zeros(ComplexF64, npert, npert, ngrid_f)
    xi_s_store = zeros(ComplexF64, npert, npert, ngrid_f)

    hint = Ref(1)
    for ip in 1:ngrid_f
        ξ = @view xi_f[:, ip, :]
        ξ′ = @view dxi_f[:, ip, :]
        @views u_store[:, :, 1, ip] .= ξ
        @views du_store[:, :, ip] .= ξ′
        @views compute_node_xi_s!(xi_s_store[:, :, ip], ξ′, ξ, mats, psi_f[ip]; hint=hint)
    end

    return SolutionProfiles(:unit_edge, ngrid_f, psi_f, q_f, u_store, du_store, xi_s_store)
end

"""
    build_result(integrator, ctrl, equil, intr, metric, mats, odet, free_energies, gal_data, delta_prime, basis)
        -> ForceFreeStatesResult

Assemble the published result once the solve is finished, with the ideal or regular closure (a
`MatchProblem` solve transforms it afterwards). Materializes the ODE integrators' derivative stores, packs the
Galerkin EF columns as the solution, and forms `W_p` when the free-boundary stage did not run; everything else
is copied or aliased.

`odet` is the ODE state (`nothing` for Galerkin), `gal_data` the Galerkin internals (`nothing` otherwise),
and `delta_prime` and `basis` the Δ′ payload and outer solutions of a Riccati or Galerkin solve (`nothing` otherwise).
"""
function build_result(
    integrator::Symbol,
    ctrl::ForceFreeStatesControl,
    equil::Equilibrium.PlasmaEquilibrium,
    intr::ForceFreeStatesInternal,
    metric::MetricData,
    mats::MatrixSplines,
    odet::Union{Nothing,OdeState},
    free_energies::Union{Nothing,FreeBoundaryResult},
    gal_data::Union{Nothing,GalerkinResult},
    delta_prime::Union{Nothing,DeltaPrimeData},
    basis::Union{Nothing,OuterSolutionBasis}
)
    # The Galerkin EF columns (ξ = eⱼ at the edge, no big-solution drive) are its ideal closure.
    gal_ef = gal_data === nothing || basis === nothing ? (1:0) : gal_ef_columns(gal_data)

    # The ODE integrators' stores need materializing; doing it here keeps
    # `SolutionProfiles.du_store`/`xi_s_store` populated by construction.
    solution = if odet !== nothing
        materialize_derivative_stores!(odet, equil, mats, intr)
        SolutionProfiles(:el_axis, odet.step, odet.psi_store, odet.q_store,
            odet.u_store, odet.du_store, odet.xi_s_store)
    elseif !isempty(gal_ef)
        _unit_edge_profiles(basis, @view(basis.xi[:, :, gal_ef]), @view(basis.xi_deriv[:, :, gal_ef]), mats)
    else
        nothing
    end

    kinetic = (kmsing=intr.kmsing, kinsing=intr.kinsing, scan_psi=intr.kinsing_scan_psi,
        scan_cond=intr.kinsing_scan_cond, scan_threshold=intr.kinsing_scan_threshold)

    closure = ctrl.kinetic === nothing ? :ideal : :regular
    penetrated_area_weighted_field = zeros(ComplexF64, intr.msing, intr.numpert_total)

    # Fixed-boundary plasma energy matrix at the edge; free of any vacuum dependence, so a
    # vac_flag=false run still publishes its energy product. Aliases free_run's when it ran.
    wp = if free_energies !== nothing
        free_energies.wp
    elseif odet !== nothing
        plasma_energy_matrix(odet.u, equil.psio)
    elseif !isempty(gal_ef)
        gal_wp(gal_data, equil.psio)
    else
        nothing
    end

    return ForceFreeStatesResult(
        nothing, nothing, integrator, ctrl, equil,
        intr.mlow, intr.mhigh, intr.mpert, intr.nlow, intr.nhigh, intr.npert, intr.numpert_total,
        intr.psilow, intr.psilim, intr.qlim, intr.q1lim, intr.wall_settings,
        metric, mats, intr.sing, kinetic,
        closure, penetrated_area_weighted_field, nothing,
        solution, odet, wp, free_energies, delta_prime, basis, gal_data, nothing
    )
end

"""
    solution_state_at(ffs, psi; rtol=ffs.control.algorithm.eulerlagrange_tolerance) -> Array{ComplexF64,3}

State `(u₁, u₂)` of a Forward or Riccati run's stored Euler-Lagrange solution at `psi`, in the basis of
`ffs.solution.u_store`. A saved step is returned as stored; otherwise the system is integrated to
`psi` from the nearest saved step that no singular surface separates from it. The stored basis is a
constant right-multiple of the integrated one and the system is linear in `u`, so this is the state
the integrator would have saved at `psi`, without interpolating between saved steps.
"""
function solution_state_at(ffs::ForceFreeStatesResult, psi::Float64; rtol::Float64=ffs.control.algorithm.eulerlagrange_tolerance)
    sol = ffs.solution
    sol !== nothing && sol.basis === :el_axis ||
        throw(ArgumentError("solution_state_at needs an ODE integrator's ξ solution; a matched solution stores no conjugate momentum"))
    psis = @view sol.psi_store[1:sol.step]
    i = searchsortedlast(psis, psi)
    (i >= 1 && psis[i] == psi) && return sol.u_store[:, :, :, i]
    sing = [s.psifac for s in ffs.surfaces]
    reachable(j) = 1 <= j <= sol.step && !any(s -> min(psis[j], psi) < s < max(psis[j], psi), sing)
    from = filter(reachable, [i, i + 1])
    isempty(from) && throw(ArgumentError("ψ = $psi is cut off from both neighbouring saved steps by a singular surface"))
    j = argmin(j -> abs(psis[j] - psi), from)
    kinetic = ffs.mats.kinetic !== nothing
    hints = (Ref(1), Ref(1))
    rhs!(du, u, _, t) = (el_derivatives!(du, u, kinetic, ffs.equil, ffs.mats, ffs, t, hints...); nothing)
    prob = ODEProblem(rhs!, sol.u_store[:, :, :, j], (psis[j], psi))
    return solve_el(prob, rtol).u[end]
end
