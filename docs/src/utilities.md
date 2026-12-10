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

The flux-surface-averaged bootstrap current ``\langle j_{bs}\cdot B\rangle`` from the Redl et al. (2021) closure, assembled as OpenFUSIONToolkit TokaMaker assembles it: exact Redl coefficients with ``L_{34}=L_{31}``, the Koh ion collisionality, NRL Coulomb logarithms floored at 10, and the trapped fraction of [Trapped fraction](#Trapped-fraction): the exact pitch-angle integral by default, or `trapped_fraction_method = LinLiuMiller()` for TokaMaker's own form.
ψ is the poloidal flux per radian, increasing from the axis to the edge, so ``\psi = \psi_o\hat\psi``; ``I(\psi)=RB_\phi`` is signed and the result is co-directed with the equilibrium ``\langle j\cdot B\rangle`` of the same convention.
Temperatures are in eV and densities in m⁻³.
`bootstrap_current` evaluates a grid of surfaces with second-order finite-difference profile gradients, as TokaMaker does; `bootstrap_current_surface` evaluates one surface with the gradients of the profile splines, which agree with the grid result to within the finite-difference error.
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
