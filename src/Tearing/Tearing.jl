# Tearing.jl
#
# Tearing-mode stability of a finished force-balance solve:
#
#   Dispersion  -- physics-agnostic scan + contour-intersection root
#                  extraction (consumes any InnerLayerModel)
#   CriticalResonantField -- real-Q torque-balance scan for the critical
#                  resonant field of error-field penetration
#   IslandFlattening -- static pressure flattening across islands of given
#                  width, and the stored energy it removes
#   TearingProblem / TearingConfig / TearingResult -- the public solve,
#                  `solve(TearingProblem(ffs; ...), model; config)`, with one
#                  method for SLAYERModel and one for every ToroidalLayerModel (GGJ, CCC)
#
# `InnerLayer` itself lives at the top level (`src/InnerLayer/`) and is loaded
# before `ForceFreeStates`, which depends on it for the matched-Δ′ Galerkin
# solve. Tearing re-binds it here so `Dispersion` reaches it via `..InnerLayer`.

module Tearing

using LinearAlgebra
using Statistics: mean, median
using HDF5

import CommonSolve
using FastInterpolations: cubic_interp
using ..Utilities
using ..Utilities: KineticProfiles
using ..Equilibrium: KineticProfileData
using ..ForceFreeStates: ForceFreeStatesResult
# The force-balance solve's layer-overlap cap calls this scan, so Tearing adds its method.
import ..ForceFreeStates: layer_overlap_scan

import ..InnerLayer as InnerLayer
using .InnerLayer: InnerLayerParameters, InnerLayerResponse, solve_inner, layer_response,
    SLAYERModel, SLAYERParameters, build_slayer_inputs,
    ToroidalLayerModel, ToroidalLayerParameters,
    LayerWidths, slayer_layer_thickness
using .InnerLayer.SLAYER: _slayer_profiles, _layer_zeff, _layer_ion_mass, _layer_mass_per_electron, _build_resistivity_model

include("LayerOverlap.jl")
include("Dispersion/Dispersion.jl")
include("CriticalResonantField/CriticalResonantField.jl")
include("IslandFlattening/IslandFlattening.jl")

import .Dispersion as Dispersion
import .CriticalResonantField as CriticalResonantField
import .IslandFlattening as IslandFlattening
using .Dispersion: SurfaceCoupling, surface_coupling,
    MultiSurfaceCoupling, multi_surface_coupling,
    ScanResult, brute_force_scan,
    AMRResult, amr_scan,
    MultiBoxAMRResult, multi_box_amr_scan, as_amr_result,
    GrowthRateResult, find_growth_rates
using .CriticalResonantField: TorqueBalance, torque_balance_scan
using .IslandFlattening: IslandFlatteningResult, island_flattening

include("Config.jl")
include("Result.jl")
include("TearingProblem.jl")
include("SLAYERTearing.jl")
include("GGJTearing.jl")
include("HDF5Output.jl")

export InnerLayer, Dispersion, CriticalResonantField, IslandFlattening
export resistive_layer_overlap, layer_overlap_scan, LayerOverlapScan
export TearingProblem, TearingConfig, TearingResult
export run_slayer_from_inputs
export save_to_hdf5
export CriticalResonantFieldControl, CriticalResonantFieldScan, CriticalResonantFieldResult
export run_critical_resonant_field
export IslandFlatteningResult, island_flattening

end # module Tearing
