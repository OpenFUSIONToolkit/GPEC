"""
    TorqueResponse

ψ-resolved torque response of a forward kinetic Euler-Lagrange solve, expressed on the
root-area-weighted control-surface field b̃ (the basis of `forcing_b_rootarea` and of the
stored response matrices). The matrices are cumulative in ψ: `T_xe[:, :, k]` is the response
of the plasma inside `psi[k]`, and the last slice is the total.

The quadratic form `b̃†·T_xe(ψ)·b̃` is the complex "2×" torque, matching the Fortran GPEC
`T_xe` array: the physical torque and energy of the applied spectrum `b̃` are recovered with a
factor 1/2 (`torque_profile`), `T(ψ) = b̃†·T_xe(ψ)·b̃/2`, whose real part is the toroidal torque
on the plasma inside ψ and whose imaginary part is `2n·δW` of that plasma (ideal plus kinetic).

## Fields

  - `psi::Vector{Float64}` - ψ_N of each stored node of the solve `[npsi]`
  - `m_modes`, `n_modes::Vector{Int}` - (m, n) of each row and column of `T_xe` `[numpert_total]`
  - `T_xe::Array{ComplexF64,3}` - torque response on b̃, N·m/T² `[numpert_total × numpert_total × npsi]`
  - `source_names::Vector{String}` - name of each forcing source of `T_source`, as `PerturbedEquilibriumState.source_names` `[nsource]`
  - `T_source::Array{ComplexF64,3}` - torque response in forcing-source space `[nsource × nsource × npsi]`,
    N·m per squared scale factor of each source as built: driving the sources at `s` times their deck
    currents or file amplitudes gives the complex 2× torque `s†·T_source·s`. Empty without forcing.
  - `T_applied::Vector{ComplexF64}` - the run's own forcing contracted, `b̃ₓ†·T_xe(ψ)·b̃ₓ/2` `[npsi]`;
    empty when no forcing spectrum was supplied
"""
struct TorqueResponse
    psi::Vector{Float64}
    m_modes::Vector{Int}
    n_modes::Vector{Int}
    T_xe::Array{ComplexF64,3}
    source_names::Vector{String}
    T_source::Array{ComplexF64,3}
    T_applied::Vector{ComplexF64}
end

"""
    PlasmaResponse

The source-independent half of a perturbed equilibrium: the control-surface response and
singular-coupling operators of one force-free-states result, built once by
[`plasma_response`](@ref) and applied to any number of external fields by
`perturbed_equilibrium(resp, field)` (Park et al., Phys. Plasmas 14, 052110 (2007); Park,
Phys. Plasmas 16, 056115 (2009)). Operators the result could not supply (no free-boundary
energies or no ξ solution) are left empty, and forcing such a response yields only the forcing
spectra.

## Fields

  - `ffs::ForceFreeStatesResult` - The result the operators were built from.
  - `m_modes`, `n_modes` - Poloidal and toroidal mode number of each entry of a spectrum [numpert_total].
  - `unit_edge_basis::Bool` - The solution is a Galerkin or `MatchProblem` one (`basis = :unit_edge`); the singular coupling
    then takes Ξ′ from its `du_store`.
  - `compute_singular_coupling::Bool`, `compute_torque_response::Bool` - The [`plasma_response`](@ref) options it was built with.
  - `flux_matrix::Matrix{ComplexF64}` - Control-surface flux of the free-boundary eigenmodes [mode × eigenmode].
  - `plasma_inductance_flux`, `surface_inductance_flux`, `permeability_flux` - Λ, L and P = Λ·L⁻¹ acting
    on the physical control-surface flux Φ_x; the applied quantities and energies are evaluated with these.
  - `geometric_matrices` - The S, T, X, Y, Z interpolants of `ForceFreeStates.build_kinetic_metric_matrices`, which turn a
    displacement into δ|B|/B and ∇·ξ⊥ (`compute_field_strength_modes`); `nothing` without a ξ solution.

Control surface matrices [numpert_total × numpert_total], stored in the coordinate-invariant
root-area-weighted field (b̃) space (Pharr 2026). Writing `S ≡ rootarea_to_area_weight`
(b̃→b̄) and `A ≡ surface_area`, the brief internal flux-conform operator is `R = S·A` (Φ = R·b̃).
Recover the area-weighted (b̄) forms by conforming with `S` (e.g. `L_b̄ = S·L̃·S†`); recover flux
with `Φ = A·b̄`.

  - `plasma_inductance` - Λ̃ = R⁻¹·Λ·R⁻† (wt0-based plasma inductance, congruence)
  - `surface_inductance` - L̃ = R⁻¹·L·R⁻† (vacuum surface inductance, congruence)
  - `permeability` - P̃ = R⁻¹·P·R (plasma response operator P=Λ·L⁻¹, similarity)
  - `reluctance` - ϱ̃ = R†·ϱ·R (ϱ = L⁻¹·(Λ†−L)·L⁻¹, congruence)
  - `rootarea_to_area_weight` - S = Σ/√A at psilim (b̃→b̄ recovery operator)
  - `surface_area` - scalar A = ∫J|∇ψ|dθ at psilim (flux recovery Φ = A·b̄)
  - `field_operators` - control-surface field operators per `mtheta`, filled by [`perturbed_field_operators`](@ref)

Coupling matrices [n_rational × numpert_total] — one row per resonant (surface, n) pair, mapping the
applied root-area-weighted field b̃_x to the resonant response at that surface. Matches Fortran
`C_f_x_out`, `C_i_x_out`, etc. (shape [mode_C, m_out]).

  - `C_resonant_area_weighted_field`   - Φ_r/A^r coupling (resonant area-weighted field b^r in tesla; singcoup row 1) [Pharr 2026]:
    the applied resonant field the shielding current cancels, the negative of Fortran's (the current's own flux)
  - `C_resonant_current` - Resonant current coupling (singcoup row 2)
  - `C_island_width_sq`  - (w/2)² coupling (singcoup row 3)
  - `C_penetrated_area_weighted_field` - Penetrated area-weighted field coupling (singcoup row 4)
  - `C_delta_mn`         - Δ_mn coupling, the ∂b^ψ/∂ψ jump across |m − nq| = 5e-4 over 2π·χ₁ (singcoup row 5)
    The four finite-width matrices above are empty for a `:matched` result.
  - `coupling_flux::NamedTuple` - The same matrices acting on the physical flux Φ_x (keys without the
    `C_` prefix), used for the applied resonant vectors; empty when the coupling was not built.
  - `C_resonant_area_weighted_field_asymptotic`, `C_resonant_current_asymptotic`, `C_island_width_sq_asymptotic`,
    `C_delta_mn_asymptotic` - The same four built from the jump of the asymptotic small solution,
    −2πi·χ₁·n·q′·(C_R − C_L), in place of the ∂b^ψ/∂ψ jump across |m − nq| = 5e-4. The two agree where D_I = −1/4.
    Empty unless the result is single-`n` and carries `Delta_EF`; a `:matched` result takes C_L, C_R from its matched
    small coefficients `match.small_coefficients`.
  - `C_coeffs::Matrix{ComplexF64}` - Edge-to-solution coefficients `u_bnd⁻¹·edge_mn` of each unit forcing mode.

Metadata [n_rational] — identifies each (surface, n) row:

  - `rational_psi`, `rational_q`, `rational_m_res`, `rational_n`, `rational_surface_idx`, `rational_area`

Dominant resonant-coupling modes — the run summary SVD `U·diag(σ)·Vᴴ` of
`C_resonant_area_weighted_field` over the core window (window post hoc with `dominant_coupling`
on a `ResonantCoupling`):

  - `dominant_singular_values` - σ, descending [rank]
  - `dominant_right_singular_vectors` - V, applied-b̃ spectra ranked by resonant drive [numpert_total × rank]
  - `dominant_left_singular_vectors` - U, resonant-field patterns over the retained surfaces [n_retained × rank]
  - `dominant_rational_index` - rows of the `rational_*` arrays retained in the window [n_retained]
  - `T_xe` - ψ-resolved torque response on b̃ of a single-`n` forward kinetic solve, cumulative in ψ
    [numpert_total × numpert_total × npsi]; built only when `plasma_response` is asked for it, else empty.
    Each `perturbed_equilibrium` call contracts it with its forcing into a [`TorqueResponse`](@ref).
"""
@kwdef mutable struct PlasmaResponse
    ffs::ForceFreeStatesResult
    m_modes::Vector{Int} = Int[]
    n_modes::Vector{Int} = Int[]
    unit_edge_basis::Bool = false
    compute_singular_coupling::Bool = true
    compute_torque_response::Bool = false

    # Flux-space operators [numpert_total × numpert_total]
    flux_matrix::Matrix{ComplexF64} = zeros(ComplexF64, 0, 0)
    plasma_inductance_flux::Matrix{ComplexF64} = zeros(ComplexF64, 0, 0)
    surface_inductance_flux::Matrix{ComplexF64} = zeros(ComplexF64, 0, 0)
    permeability_flux::Matrix{ComplexF64} = zeros(ComplexF64, 0, 0)
    geometric_matrices::Union{Nothing,NamedTuple} = nothing

    # Control surface matrices, root-area-weighted field (b̃) space
    plasma_inductance::Matrix{ComplexF64} = zeros(ComplexF64, 0, 0)
    surface_inductance::Matrix{ComplexF64} = zeros(ComplexF64, 0, 0)
    permeability::Matrix{ComplexF64} = zeros(ComplexF64, 0, 0)
    reluctance::Matrix{ComplexF64} = zeros(ComplexF64, 0, 0)
    rootarea_to_area_weight::Matrix{ComplexF64} = zeros(ComplexF64, 0, 0)
    surface_area::Float64 = 0.0

    field_operators::Dict{Int,Vector{Vacuum.VacuumFieldOperator}} = Dict{Int,Vector{Vacuum.VacuumFieldOperator}}()

    # Coupling matrices [n_rational × numpert_total], b̃ input basis and flux input basis
    C_resonant_area_weighted_field::Matrix{ComplexF64} = zeros(ComplexF64, 0, 0)
    C_resonant_current::Matrix{ComplexF64} = zeros(ComplexF64, 0, 0)
    C_island_width_sq::Matrix{ComplexF64} = zeros(ComplexF64, 0, 0)
    C_penetrated_area_weighted_field::Matrix{ComplexF64} = zeros(ComplexF64, 0, 0)
    C_delta_mn::Matrix{ComplexF64} = zeros(ComplexF64, 0, 0)
    C_resonant_area_weighted_field_asymptotic::Matrix{ComplexF64} = zeros(ComplexF64, 0, 0)
    C_resonant_current_asymptotic::Matrix{ComplexF64} = zeros(ComplexF64, 0, 0)
    C_island_width_sq_asymptotic::Matrix{ComplexF64} = zeros(ComplexF64, 0, 0)
    C_delta_mn_asymptotic::Matrix{ComplexF64} = zeros(ComplexF64, 0, 0)
    coupling_flux::NamedTuple = (;)
    C_coeffs::Matrix{ComplexF64} = zeros(ComplexF64, 0, 0)

    # Metadata [n_rational]
    rational_psi::Vector{Float64} = Float64[]
    rational_q::Vector{Float64} = Float64[]
    rational_m_res::Vector{Int} = Int[]
    rational_n::Vector{Int} = Int[]
    rational_surface_idx::Vector{Int} = Int[]
    rational_area::Vector{Float64} = Float64[]

    # Dominant resonant-coupling modes
    dominant_singular_values::Vector{Float64} = Float64[]
    dominant_right_singular_vectors::Matrix{ComplexF64} = zeros(ComplexF64, 0, 0)
    dominant_left_singular_vectors::Matrix{ComplexF64} = zeros(ComplexF64, 0, 0)
    dominant_rational_index::Vector{Int} = Int[]

    # Torque response of a kinetic forward solve, opt-in [numpert_total × numpert_total × npsi]
    T_xe::Array{ComplexF64,3} = zeros(ComplexF64, 0, 0, 0)
end

"""
    PerturbedEquilibriumState

The perturbed equilibrium driven by one external field: the forcing materialized against a
[`PlasmaResponse`](@ref) and the response, profiles and resonant quantities it produces.

## Fields

  - `response::PlasmaResponse` - The operators this field was applied to.
  - `forcing` - The [`ForcingTerms.ForcingField`](@ref) applied.
  - `forcing_modes::Vector{ForcingMode}` - The materialized control-surface forcing Φ_x.
  - `source_names::Vector{String}` - The forcing sources whose spectra sum to `forcing_modes`: one per coil set, forcing file,
    spectrum literal and magnetic material set, sets sharing a `group` as one source named by it `[nsource]`.
  - `source_modes::Vector{Vector{ForcingMode}}` - Each source's materialized control-surface forcing Φ_x `[nsource]`.
  - `source_replay` - What a replay of each source reads back `[nsource]`, as named tuples of `kind`, `modes` and
    `normalization`: `"coils"` for a coil set at unit weight, rebuilt from its stored geometry (`modes` is its Φ_x);
    `"file"` for a source of a forcing file at unit weight, the file's modes and normalization; `"modes"` otherwise,
    its Φ_x with normalization `"unit_flux"`.
  - `source_leaf::Vector{Int}` - Index of the leaf of `forcing` (its terms, in order) each source came from `[nsource]`.
  - `coil_sets::Vector{CoilSet}` - Coil geometry used (coil-format forcing); captured for the gpec.h5 rerun snapshot.
  - `regularization_width::Float64` - Width the profiles were reconstructed with (Fortran `reg_spot`): 0, no
    regularization (Fortran `reg_flag = f`). Set it, typically to 0.05, only to drive KineticForces with an
    ideal solve, whose 1/(m−nq) divergence leaves the NTV torque integral unconverged; a kinetic solve has
    none to smooth (Park & Logan, Phys. Plasmas 24, 032505 (2017) §III D).

Response fields (mode space):

  - `psi_grid` - FFS ODE integration ψ_n values [npsi]
  - `xi_modes::Union{Nothing, NamedTuple}` - Displacement (psi, theta, zeta) [npsi, numpert_total]
  - `b_modes::Union{Nothing, NamedTuple}` - Magnetic field; psi=J·b^ψ, b_psi_area_weighted=J·b^ψ/⟨J·|∇ψ|⟩_θ,
    theta/zeta=unregularized, theta_reg/zeta_reg=regularized [npsi, numpert_total]
  - `b_n_modes::Union{Nothing, Matrix{ComplexF64}}` - Physical normal field b_n [npsi, numpert_total]
  - `xi_n_modes::Union{Nothing, Matrix{ComplexF64}}` - Physical normal displacement xi_n [npsi, numpert_total]
  - `delta_B_over_B_lagrangian_modes`, `div_xi_perp_modes` - Lagrangian δ|B|/B and ∇·ξ⊥ [npsi, numpert_total], the perturbation a
    neoclassical-transport calculation is driven by (see `compute_field_strength_modes`). They carry `regularization_width`.

Applied resonant vectors [n_rational] = C · forcing, on the rows of `response`.
Matches Fortran `Phi_res` (with the opposite sign, as for its coupling matrix), `w_isl`, `K_isl`, `Delta`.

  - `resonant_area_weighted_field`, `resonant_current`, `island_width_sq`, `penetrated_area_weighted_field`, `delta_mn`
  - `forcing_solution_weights` - `C_coeffs`·Φ_x, the forcing's weights on the edge-driven solutions
  - `resonant_area_weighted_field_asymptotic`, `resonant_current_asymptotic`, `island_width_sq_asymptotic`, `delta_mn_asymptotic` -
    the same from the response's `_asymptotic` matrices; empty when it has none

Diagnostics [n_rational]:

  - `island_half_width::Vector{Float64}` - w/2 = sqrt(|island_width_sq|) from applied forcing
  - `chirikov_parameter::Vector{Float64}` - Island overlap metric
  - `island_half_width_asymptotic`, `chirikov_parameter_asymptotic` - the same from `island_width_sq_asymptotic`
  - `dominant_forcing_overlap` - Vᴴ·b̃_x, the applied forcing's coefficient on each dominant mode [rank]
  - `dominant_source_overlap` - Vᴴ·b̃ of each forcing source `[rank × nsource]`; its columns sum to `dominant_forcing_overlap`

Control-surface forcing/response spectra [numpert_total], in the three Pharr (2026) field
representations (all tesla; no flux/weber is stored):

  - `forcing_b`/`response_b` - bare normal field b (S⁻¹·b̃ = √A·Σ⁻¹·b̃)
  - `forcing_b_rootarea`/`response_b_rootarea` - root-area-weighted field b̃ (coordinate-invariant)
  - `forcing_b_area`/`response_b_area` - area-weighted field b̄ (= S·b̃; flux is Φ = A·b̄)
  - `source_b_rootarea` - b̃ of each forcing source `[numpert_total × nsource]`; its columns sum to `forcing_b_rootarea`

Energies (Joules; Fortran gpout convention). Congruence-invariant scalars
(energy = Φ†·G⁻¹·Φ = b̃†·G̃⁻¹·b̃), evaluated from the brief internal flux vectors Φ_x, Φ_tot with the
well-conditioned flux-space inductances L, Λ:

  - `vacuum_energy`  - Re( ⟨Φ_x,  L⁻¹·Φ_x⟩ ) / 4   (energy to perturb the vacuum)
  - `surface_energy` - Re( ⟨Φ_tot, L⁻¹·Φ_tot⟩ ) / 4 (energy at the control surface)
  - `plasma_energy`  - Σₙ Re( ⟨Φ_tot,n, Λₙₙ⁻¹·Φ_tot,n⟩ ) / 4 over the diagonal n blocks of Λ (energy to
    perturb the plasma; Fortran's "total energy")
  - `toroidal_torque` - Σₙ −2n·Im( ⟨Φ_tot,n, Λₙₙ⁻¹·Φ_tot,n⟩ / 4 ) [Park 2011 PoP 18 110702, eq. 1] —
    the boundary-response torque, zero for ideal (Hermitian) runs. For a kinetic run it equals the volume-integrated
    Euler-Lagrange kinetic torque of a converged self-consistent solution; for a matched run it is the torque absorbed in
    the resistive inner layers. Distinct from the KineticForces NTV torque.

Torque response (kinetic forward solves with `compute_torque_response`):

  - `torque_response::Union{Nothing,TorqueResponse}` - the ψ-resolved torque response matrices on the
    applied b̃ and on the forcing sources, with the run's own forcing contracted; see [`TorqueResponse`](@ref)
"""
@kwdef mutable struct PerturbedEquilibriumState
    response::PlasmaResponse
    forcing::Union{Nothing,ForcingTerms.ForcingField} = nothing
    forcing_modes::Vector{ForcingMode} = ForcingMode[]
    source_names::Vector{String} = String[]
    source_modes::Vector{Vector{ForcingMode}} = Vector{ForcingMode}[]
    source_replay::Vector{@NamedTuple{kind::String, modes::Vector{ForcingMode}, normalization::String}} =
        @NamedTuple{kind::String, modes::Vector{ForcingMode}, normalization::String}[]
    source_leaf::Vector{Int} = Int[]
    coil_sets::Vector{CoilSet} = CoilSet[]
    regularization_width::Float64 = 0.0

    # Radial grid (FFS ODE integration ψ_n values) [npsi]
    psi_grid::Vector{Float64} = Float64[]

    # Response fields in mode space [npsi, numpert_total]
    xi_modes::Union{Nothing,NamedTuple} = nothing
    b_modes::Union{Nothing,NamedTuple} = nothing
    b_n_modes::Union{Nothing,Matrix{ComplexF64}} = nothing  # physical normal field b_n [npsi, numpert_total]
    xi_n_modes::Union{Nothing,Matrix{ComplexF64}} = nothing  # physical normal displacement xi_n [npsi, numpert_total]
    delta_B_over_B_lagrangian_modes::Union{Nothing,Matrix{ComplexF64}} = nothing  # Lagrangian δ|B|/B [npsi, numpert_total]
    div_xi_perp_modes::Union{Nothing,Matrix{ComplexF64}} = nothing  # ∇·ξ⊥ [npsi, numpert_total]

    # Applied resonant vectors [n_rational] = C · amp_vec
    resonant_area_weighted_field::Vector{ComplexF64} = ComplexF64[]
    resonant_current::Vector{ComplexF64} = ComplexF64[]
    island_width_sq::Vector{ComplexF64} = ComplexF64[]
    penetrated_area_weighted_field::Vector{ComplexF64} = ComplexF64[]
    delta_mn::Vector{ComplexF64} = ComplexF64[]
    forcing_solution_weights::Vector{ComplexF64} = ComplexF64[]
    resonant_area_weighted_field_asymptotic::Vector{ComplexF64} = ComplexF64[]
    resonant_current_asymptotic::Vector{ComplexF64} = ComplexF64[]
    island_width_sq_asymptotic::Vector{ComplexF64} = ComplexF64[]
    delta_mn_asymptotic::Vector{ComplexF64} = ComplexF64[]

    # Diagnostics [n_rational]
    island_half_width::Vector{Float64} = Float64[]
    chirikov_parameter::Vector{Float64} = Float64[]
    island_half_width_asymptotic::Vector{Float64} = Float64[]
    chirikov_parameter_asymptotic::Vector{Float64} = Float64[]
    dominant_forcing_overlap::Vector{ComplexF64} = ComplexF64[]  # Vᴴ·b̃_x [rank]
    dominant_source_overlap::Matrix{ComplexF64} = zeros(ComplexF64, 0, 0)

    # Control-surface forcing/response spectra in the three weightings of field representations [numpert_total], tesla
    forcing_b::Vector{ComplexF64} = ComplexF64[]  # bare normal field b (forcing Φ_x)
    forcing_b_rootarea::Vector{ComplexF64} = ComplexF64[]  # root-area-weighted field b̃ (coordinate-invariant)
    source_b_rootarea::Matrix{ComplexF64} = zeros(ComplexF64, 0, 0)
    forcing_b_area::Vector{ComplexF64} = ComplexF64[]  # area-weighted field b̄
    response_b::Vector{ComplexF64} = ComplexF64[]  # bare normal field b (response Φ_tot = P·Φ_x)
    response_b_rootarea::Vector{ComplexF64} = ComplexF64[]  # root-area-weighted field b̃
    response_b_area::Vector{ComplexF64} = ComplexF64[]  # area-weighted field b̄

    # Energies — see the struct docstring for formulas
    vacuum_energy::Float64 = 0.0
    surface_energy::Float64 = 0.0
    plasma_energy::Float64 = 0.0
    toroidal_torque::Float64 = 0.0

    # ψ-resolved torque response matrices of a kinetic forward solve
    torque_response::Union{Nothing,TorqueResponse} = nothing
end
