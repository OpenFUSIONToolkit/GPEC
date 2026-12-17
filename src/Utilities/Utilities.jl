"""
    Utilities

Shared mathematical and computational utilities for GPEC modules.

This module provides common functionality used across multiple GPEC modules,
including efficient Fourier transforms, numerical integration, and other
mathematical utilities.

# Submodules

  - `FourierTransforms`: Efficient Fourier transforms with pre-computed basis functions
  - `PhysicalConstants`: SI physical constants matching Fortran GPEC/SLAYER values
  - `NeoclassicalResistivity`: Spitzer/Sauter/Redl resistivity closures shared by
    the GGJ and SLAYER inner-layer models
  - `TrappedFraction`: the flux-surface trapped-particle fraction shared by the neoclassical closures
  - `BootstrapCurrent`: Redl bootstrap current ⟨j_bs·B⟩ as OpenFUSIONToolkit TokaMaker computes it
  - `HDF5Annotations`: self-describing metadata (long_name/units/dims attributes and
    HDF5 Dimension Scales) for the gpec.h5 output
  - `HermiteFEM`: the Hermite-cubic basis and packed grid shared by the Galerkin solvers
"""
module Utilities

"""
    flux_surface_samples(equil, psi) -> NamedTuple

The geometry of one flux surface at the equilibrium's θ knots. Its method is in `Equilibrium`, which loads after
`Utilities`, so the neoclassical closures here can sample an equilibrium's surfaces.
"""
function flux_surface_samples end
export flux_surface_samples

include("FourierTransforms.jl")
include("FourierCoefficients.jl")
include("PhysicalConstants.jl")
include("KineticProfiles.jl")
include("TrappedFraction.jl")
include("NeoclassicalResistivity.jl")
include("BootstrapCurrent.jl")
include("HDF5Annotations.jl")
include("Output.jl")
include("HDF5Schema.jl")
include("AdaptiveSampling.jl")
include("HermiteFEM.jl")

using .FourierTransforms
export FourierTransform, inverse, compute_fourier_coefficients

export FourierCoefficients, empty_FourierCoefficients, get_complex_coeff, get_complex_coeffs!

using .PhysicalConstants
export PhysicalConstants
export MU_0, M_E, M_P, E_CHG, K_B, EPS_0

export KineticProfiles

using .HDF5Annotations
export HDF5Annotations
export save_to_hdf5, deck_sections, record_inputs!

# Adaptive one-dimensional sampling for expensive scans
using .AdaptiveSampling
export AdaptiveSampling, adaptive_sample

using .NeoclassicalResistivity
export NeoclassicalResistivity
export NeoResistivityModel, SpitzerModel, SpitzerHarmModel, SauterNeoModel, RedlNeoModel
export coulomb_log_e, eta_spitzer, tau_ee_spitzer_harm, eta_spitzer_harm
export nu_star_e, eta_neoclassical

using .TrappedFraction
export TrappedFraction
export TrappedFractionMethod, HirshmanSigmar, LinLiuMiller
export trapped_fraction, trapped_fraction_nodes, trapped_fraction_eps

using .BootstrapCurrent
export BootstrapCurrent
export redl_coefficients, jdotB_bootstrap, bootstrap_current, bootstrap_current_surface

end # module Utilities
