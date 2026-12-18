"""
    ErrorFieldsControl

Control parameters for the `[ErrorFields]` TOML section. The sweep needs a coil-forced
perturbed-equilibrium solve (`[ForcingTerms]` coil sets, with the singular-coupling step on);
everything here concerns only how the coil linearization is taken and where it is written.
Analysis choices (which resonant surfaces count, which singular mode, which normalization) are
never inputs: the full spectra are stored and projected post hoc with [`sensitivity_table`](@ref).

## Fields

  - `fd_step_shift_m`: central-difference step for the shifts, in metres
  - `fd_step_tilt_deg`: central-difference step for the tilts, in degrees
  - `rotation_center`: pivot of the tilt taps — `"conductor"` rotates every conductor of a set
    about its own arc-length centre, `"set"` rotates the whole set rigidly about its common
    arc-length centre (a winding pack moving as one body)
  - `exclude_coils`: coil sets of the run that are not error-field sources (e.g. a correction array).
    Their sensitivities are tabulated, but they are left out of the error field, Monte Carlo,
    worst-case bound and scans, and no tolerance may name them. `[ErrorFields.NTV] efc_coils` are always excluded
"""
Base.@kwdef struct ErrorFieldsControl
    fd_step_shift_m::Float64 = 1e-3
    fd_step_tilt_deg::Float64 = 0.1
    rotation_center::String = "conductor"
    exclude_coils::Vector{String} = String[]
end

"""
    CoilSensitivities

Field names follow the ErrorFields result grammar `<quantity>[_instance][_efc][_statistic][_unit]` (see the manual's
"Result names"); every field name is also its HDF5 dataset name.

Linearization of each coil set's control-surface spectrum with respect to its six placement
degrees of freedom, on the (m, n) column ordering of the [`ResonantCoupling`](@ref) it was built
against. Spectra are root-area-weighted fields b̃ in tesla, the vector the coupling matrix and
its singular vectors act on, so projecting any of them onto a mode is one inner product.

At n = 1, and for any set that does not wind around the machine axis, shifts are Cartesian translations of the whole set
and tilts are rotations about the machine x, y, z axes through the pivot selected by `ErrorFieldsControl.rotation_center`.
When the run's lowest toroidal mode n is 2 or more, a set that winds around the axis (a coil, or a ring of arcs), whose rigid
motion drives harmonic n only at second order, is displaced in the n-fold shapes of `apply_transforms` centred on the machine axis instead, the
misalignment that drives harmonic n at first order: the x and y shifts move R by `Δx cos nφ` and `Δy sin nφ` (elongation),
the x and y tilts move z by `Rθx sin nφ` and `Rθy cos nφ` (saddle), while the z shift and z tilt stay rigid.
`distortion_harmonic` records which was used. A coil set's
spectrum is proportional to its currents, so the table is specific to the current pattern it
was evaluated with; `peak_current` and `winding_multiplier` let a user renormalize per ampere-turn.

## Fields

  - `coil_names`: name of each coil set `[ncoil_set]`
  - `m_modes`, `n_modes`: poloidal and toroidal mode number of each spectrum entry `[numpert_total]`
  - `b_t0`: toroidal field magnitude on axis, tesla — the normalization that makes the overlap a
    dimensionless δ
  - `field_as_designed`: b̃ of each set as built, tesla `[numpert_total × ncoil_set]`
  - `shift_sensitivity_per_m`: ∂b̃/∂(Δx, Δy, Δz), tesla per metre `[numpert_total × 3 × ncoil_set]`
  - `tilt_sensitivity_per_deg`: ∂b̃/∂(θx, θy, θz), tesla per degree `[numpert_total × 3 × ncoil_set]`
  - `shift_linearity_residual`, `tilt_linearity_residual`: ‖b̃(+h) + b̃(−h) − 2b̃(0)‖ of each tap
    relative to the set's largest first difference ‖b̃(+h) − b̃(−h)‖ over all six taps, a
    window-independent measure of how much second-order response the linearization drops at
    the step taken `[3 × ncoil_set]`
  - `peak_current`: largest conductor current magnitude of each set, amperes `[ncoil_set]`
  - `winding_multiplier`: turns per conductor element of each set `[ncoil_set]`
  - `major_radius_m`: arc-length-weighted major radius of each set, metres `[ncoil_set]` — the lever
    arm that turns a tilt angle into the rim displacement engineering tolerances are written in
  - `distortion_harmonic`: toroidal harmonic of each set's shift and tilt shapes, 1 for rigid motion and n for the
    n-fold shapes `[ncoil_set]`
  - `movable`: whether each column is a coil set that can be displaced `[ncoil_set]`; a fixed source (a magnetic
    material, a ThinCurr or file source) contributes its as-designed field only, with zero sensitivities, no
    tolerance, `NaN` current, winding and radius, and `distortion_harmonic` 0
"""
struct CoilSensitivities
    coil_names::Vector{String}
    m_modes::Vector{Int}
    n_modes::Vector{Int}
    b_t0::Float64
    field_as_designed::Matrix{ComplexF64}
    shift_sensitivity_per_m::Array{ComplexF64,3}
    tilt_sensitivity_per_deg::Array{ComplexF64,3}
    shift_linearity_residual::Matrix{Float64}
    tilt_linearity_residual::Matrix{Float64}
    peak_current::Vector{Float64}
    winding_multiplier::Vector{Float64}
    major_radius_m::Vector{Float64}
    distortion_harmonic::Vector{Int}
    movable::Vector{Bool}
end

"""
    SensitivityTable

Field names follow the ErrorFields result grammar `<quantity>[_instance][_efc][_statistic][_unit]` (see the manual's
"Result names"); every field name is also its HDF5 dataset name.

A [`CoilSensitivities`](@ref) projected onto one singular mode of a [`DominantCoupling`](@ref)
and normalized by the axis toroidal field: the dimensionless overlap δ of each coil set and its
derivatives, which is all a tolerance Monte Carlo consumes. Built by [`sensitivity_table`](@ref).

With `S = (S_x, S_y)` the in-plane shift sensitivities, a shift `(Δx, Δy)` moves the overlap
by `S_x·Δx + S_y·Δy`; the same holds for the tilts. Shifts and tilts are rigid or n-fold as
`distortion_harmonic` says (see [`CoilSensitivities`](@ref)). Singular vectors carry an arbitrary phase, so
only magnitudes and relative phases within one table are meaningful.

## Fields

  - `coil_names`: name of each coil set `[ncoil_set]`
  - `mode`: index of the singular mode projected onto (1 is the dominant mode)
  - `delta_as_designed`: overlap of each set as built `[ncoil_set]`
  - `shift_sensitivity_per_m`: ∂δ/∂(Δx, Δy, Δz), per metre `[3 × ncoil_set]`
  - `tilt_sensitivity_per_deg`: ∂δ/∂(θx, θy, θz), per degree `[3 × ncoil_set]`
  - `abs_delta_shift_per_mm`: direction-averaged in-plane magnitude `√((|S_x|² + |S_y|²)/2)` of the
    shift sensitivity, per millimetre `[ncoil_set]` — the single-number sensitivity to placement
  - `abs_delta_tilt_per_deg`: the same average over the tilt sensitivities, per degree `[ncoil_set]`
  - `abs_delta_rim_per_mm`: that tilt sensitivity expressed as rim displacement at `major_radius_m`,
    per millimetre `[ncoil_set]` — the unit mechanical tolerances usually arrive in
  - `cancelling_shift_m`: the in-plane shift `(Δx, Δy)` that cancels `delta_as_designed`, metres
    `[2 × ncoil_set]`, see [`cancelling_offset`](@ref)
  - `cancelling_tilt_deg`: the in-plane tilt `(θx, θy)` that cancels `delta_as_designed`, degrees `[2 × ncoil_set]`
  - `distortion_harmonic`: toroidal harmonic of each set's shift and tilt shapes, 1 for rigid motion `[ncoil_set]`
"""
struct SensitivityTable
    coil_names::Vector{String}
    mode::Int
    delta_as_designed::Vector{ComplexF64}
    shift_sensitivity_per_m::Matrix{ComplexF64}
    tilt_sensitivity_per_deg::Matrix{ComplexF64}
    abs_delta_shift_per_mm::Vector{Float64}
    abs_delta_tilt_per_deg::Vector{Float64}
    abs_delta_rim_per_mm::Vector{Float64}
    cancelling_shift_m::Matrix{Float64}
    cancelling_tilt_deg::Matrix{Float64}
    distortion_harmonic::Vector{Int}
end
