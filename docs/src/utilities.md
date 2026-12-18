# Utilities

`Utilities` holds the helpers shared by the physics modules: Fourier transforms and adaptive sampling, physical constants, the neoclassical resistivity closures and trapped fraction, the HDF5 annotation layer of `gpec.h5`, the Hermite finite-element basis, and the IMAS export.

## Fourier transforms and sampling

```@autodocs
Modules = [GeneralizedPerturbedEquilibrium.Utilities, GeneralizedPerturbedEquilibrium.Utilities.FourierTransforms, GeneralizedPerturbedEquilibrium.Utilities.AdaptiveSampling]
```

## Physical constants

```@autodocs
Modules = [GeneralizedPerturbedEquilibrium.Utilities.PhysicalConstants]
```

## Neoclassical resistivity

Parallel-resistivity closures (Spitzer, Spitzer-Härm, and the Sauter and Redl
neoclassical models) used to set the Lundquist number in the tearing stack.

```@autodocs
Modules = [GeneralizedPerturbedEquilibrium.Utilities.NeoclassicalResistivity]
```

## Trapped fraction

The flux-surface trapped-particle fraction f_t, computed from |B| on the surface and shared by every neoclassical
closure: the exact pitch-angle integral by default, or the Lin-Liu & Miller form TokaMaker evaluates.

```@autodocs
Modules = [GeneralizedPerturbedEquilibrium.Utilities.TrappedFraction]
```

## Bootstrap current

The Redl et al. (2021) closure for the flux-surface-averaged bootstrap current ``\langle j_{bs}\cdot B\rangle``, as OpenFUSIONToolkit TokaMaker evaluates it: exact Redl coefficients with ``L_{34}=L_{31}``, the Koh ion collisionality and NRL Coulomb logarithms floored at 10.
These functions take local values: the trapped fraction (from [Trapped fraction](#Trapped-fraction)), densities in m⁻³, temperatures in eV and their gradients in ψ, the poloidal flux per radian increasing outward; ``I(\psi)=RB_\phi`` is signed and the result is co-directed with the equilibrium ``\langle j\cdot B\rangle`` of the same convention.
`Equilibrium.bootstrap_current` and `Equilibrium.bootstrap_current_surface` supply them from an equilibrium's surfaces and its kinetic profiles; see [Equilibrium](equilibrium.md#Bootstrap-current).
See Redl et al., Phys. Plasmas **28**, 022502 (2021).

```@autodocs
Modules = [GeneralizedPerturbedEquilibrium.Utilities.BootstrapCurrent]
```

## HDF5 annotations

Self-describing metadata for `gpec.h5` (long_name/units/dims attributes and HDF5
Dimension Scales); see the metadata contract in `docs/development/hdf5-conventions.md`.

```@autodocs
Modules = [GeneralizedPerturbedEquilibrium.Utilities.HDF5Annotations]
```

## Hermite FEM

The Hermite-cubic basis and packed grid shared by the outer-region and inner-layer Galerkin solvers.

```@autodocs
Modules = [GeneralizedPerturbedEquilibrium.Utilities.HermiteFEM]
```

## IMAS output

```@docs
GeneralizedPerturbedEquilibrium.write_imas
```
