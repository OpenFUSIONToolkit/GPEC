module ErrorFields

"""
ErrorFields - Error-field sensitivity of a perturbed equilibrium to coil misalignment

Given one perturbed-equilibrium solve and its coil sets, the module linearizes the resonant
drive of each named coil set with respect to its placement degrees of freedom (rigid motion, or the n-fold distortions at n ≥ 2), so that any
tolerance question downstream (Monte Carlo over manufacturing tolerances, locking risk,
allowable-tolerance scans) reduces to cheap linear algebra on a small table instead of a new
plasma solve or a new Biot-Savart integration.

## Module Structure

- `ErrorFieldsStructs.jl`: `ErrorFieldsControl` (the `[ErrorFields]` TOML section),
  `CoilSensitivities` (the cached linearization: as-designed spectra and their derivatives),
  `SensitivityTable` (that linearization projected onto one dominant coupling mode)
- `Overlap.jl`: `ResonantDriveContext` (everything a finished run offers for judging coil geometry,
  gathered once), `coil_overlaps`, `combine_overlaps`, `applied_spectrum` — the entry point for
  evaluating a coil design against a stored solve without re-running the plasma
- `Sensitivity.jl`: `compute_coil_sensitivities` (central-difference sweep of every placement
  shift and tilt of every coil set on one shared boundary grid), `sensitivity_table`
- `Output.jl`: HDF5 writer under `ErrorFields/CoilSensitivities/` and the matching reader
- `ToleranceTOML.jl`: the tolerance input file — `read_tolerance_toml`, `ToleranceSet`,
  `validate_tolerances`, and the tilt unit conversion `tilt_tolerance_deg`
- `Sampling.jl`: random misalignment draws within a tolerance — the `RadialDistribution`
  shapes, `sample_disk`, `sample_uncertainty`, and the additive and cylinder tolerance models
- `MonteCarlo.jl`: `run_monte_carlo`, the batched, seeded recombination of a `SensitivityTable`
  with a `ToleranceSet` into intrinsic and corrected `|δ|` histograms
- `Linearity.jl`: `linearity_check`, the linear model against finite displacements out to the
  tolerance edge, one Biot–Savart pass per row
- `Risk.jl`: the ITPA penetration-threshold scalings, keyed by publication year (the 2020 n = 1
  and n = 2 fits, the 2026 n = 1 OLS and WLS fits), `locking_risk` (the overlap distribution
  convolved with the threshold distribution), `tolerance_scan` and `allowable_tolerance`
- `Phasing.jl`: `phasing_map`, the closed-form overlap of several coil arrays against their
  relative current-pattern phases
- `NTVLimits.jl`: how much error field a correction coil can cancel before its own NTV torque
  costs the rotation that holds the threshold up (`EFCCoupling`, `correction_current`)
- `Correction.jl`: `correction_requirement`, the currents a set of arrays needs to cancel an error
  field on every rational surface and what remains, and `uncorrectable_probability`, how often the
  Monte Carlo's overlap exceeds what an NTV-limited array can correct

The stored primitive is the derivative of each coil set's root-area-weighted control-surface
spectrum b̃, not a scalar: the overlap with any dominant mode is linear in b̃, so the ψ_N window,
the mode index, and the field normalization stay post-hoc analysis choices.
"""

using LinearAlgebra
using HDF5
using Printf
using TOML
using Random
import Random: AbstractRNG
using FastInterpolations: cubic_interp, linear_interp
using Roots: find_zero, Brent

import ..Equilibrium
import ..ForcingTerms
import ..ForcingTerms: CoilSet, CoilSetConfig, CoilConfig, ForcingMode, CoilForcingGrid, coil_forcing_modes, apply_transforms
import ..PerturbedEquilibrium
import ..KineticForces
import ..PerturbedEquilibrium: ResonantCoupling, DominantCoupling, dominant_coupling, rootarea_field, coupling_overlap
import ..Utilities

include("ErrorFieldsStructs.jl")
include("Overlap.jl")
include("Sensitivity.jl")
include("ToleranceTOML.jl")
include("Sampling.jl")
include("MonteCarlo.jl")
include("Linearity.jl")
include("Risk.jl")
include("Phasing.jl")
include("NTVLimits.jl")
include("Correction.jl")
include("Assessment.jl")
include("Output.jl")

export ErrorFieldsControl, CoilSensitivities, SensitivityTable
export compute_coil_sensitivities, with_fixed_sources, sensitivity_table, without_coils, excluded_coil_names, cancelling_offset, LinearityCheck, linearity_check
export ResonantDriveContext, CoilOverlap, coil_overlaps, combine_overlaps, resonant_fraction_percent
export applied_spectrum, forcing_grids, regrid, MIN_NZETA_PER_PERIOD
export ToleranceSet, CoilTolerance, CoherentGroupTolerance, OtherFieldBudget
export read_tolerance_toml, parse_tolerance_toml, validate_tolerances, check_excluded_tolerances, tilt_tolerance_deg
export RadialDistribution, Flat, UniformArea, Hollow, Ring, PowerLaw, randpow, radial_distribution
export disk_radius, sample_disk, sample_uncertainty, sample_additive, sample_cylinder
export MonteCarloControl, MonteCarloResult, run_monte_carlo, worst_case_terms, apply_current_factors, update
export ThresholdScaling, ITPA_THRESHOLD_SCALINGS, threshold_scaling, scaling_label, ScenarioParameters, fitted_threshold, threshold_samples
export RiskControl, RiskResult, locking_risk, ToleranceScan, tolerance_scan, allowable_tolerance, risk_convergence, single_toroidal_mode
export PhasingMap, phasing_map, extreme_phasing
export error_fields, ErrorFieldsResult, efc_couplings
export NTVControl, EFCCoupling, residual_spectrum, correction_current, correction_current_upper, max_correctable_overlap, efc_current_curve, read_efc_couplings
export CorrectionRequirement, correction_requirement, needed_current_distribution, uncorrectable_probability
export has_rotation_scan, rotation_scan_span, torque_at, torque_zero_crossings, rotation_shift, threshold_factor

end # module ErrorFields
