# Architecture

## Computational Workflow

GPEC follows a three-stage analysis pipeline:

1. **Equilibrium** → Solve Grad-Shafranov equation, compute flux surfaces, safety factor q-profile
2. **Stability Analysis** → Solve ideal MHD eigenvalue problem (DCON-style), identify singular surfaces
3. **Perturbed Equilibrium** → Compute plasma response to external fields, analyze singular coupling and island formation

This workflow is reflected in the modular structure and data flow.

## Module Structure

GPEC consists of physics modules organized in `src/`. These names are the canonical Areas used in commit subjects and PR titles; see [`naming.md`](naming.md).

Splines are provided by the external `FastInterpolations` package rather than by a module here.

### Foundation Modules

1. **Utilities** (`src/Utilities/`) - Shared computational tools
   - `FourierTransforms.jl` - Efficient Fourier transform utilities with pre-computed basis functions
   - Provides type-stable functor pattern for repeated transforms
   - Used by Vacuum and PerturbedEquilibrium modules

### Core Physics Modules

2. **Equilibrium** (`src/Equilibrium/`) - MHD equilibrium solvers
   - Main entry point: `PlasmaEquilibrium(file; eq_type)`, `PlasmaEquilibrium(analytic_config)`, `PlasmaEquilibrium(dd)`, or `PlasmaEquilibrium(config, source)`
   - Supports multiple equilibrium types:
     - `efit` - EFIT g-file format
     - `chease`, `chease2` - CHEASE equilibrium code formats
     - analytic models, selected by their deck section rather than `eq_type`: `[Solovev]`,
       `[LargeAspectRatio]`, `[TJAnalytic]`
   - Key files, by pipeline stage:
     - `Config.jl` - `EquilibriumConfig`, `EquilibriumParameters`
     - `PlasmaEquilibrium.jl` - The result type and its profile and geometry splines
     - `Construction.jl` - Solver input for each source type, the `PlasmaEquilibrium` constructors, `reform`
     - `Sources/` - One file per input format (`GFile.jl`, `Chease.jl`, `IFile.jl`, `IMAS.jl`), the ingest and
       run-input types (`Ingest.jl`), and `Analytic/` (the analytic registry plus one file per model with its config and solver)
     - `Grid/` - First-pass ψ grids (`PsiGrid.jl`) and the two-pass refinement (`GridRefinement.jl`)
     - `Axisymmetric/` - The 2D solvers (`Direct.jl`, `DirectArcLength.jl`, `DirectByInversion.jl`, `Inverse.jl`),
       the Grad-Shafranov residual, and separatrix finding
     - `Derived/` - Global parameters and q extrema, flux-surface metrics, geometry profiles, coordinate-invariant weights
   - Status: Stable and feature-complete

3. **Vacuum** (`src/Vacuum/`) - Vacuum field calculations and Green's functions
   - Computes vacuum response matrices for ideal MHD analysis
   - Solves the exterior boundary-integral system for the vacuum energy matrix `wv`, and optionally
     (`compute_Iv=true`) the interior system as well to build the surface-current matrix `I_v`
     (Park 2007 eq. 21b). The interior/exterior Green's functions themselves are internal scratch.
   - Main functions:
     - `compute_vacuum_response()` / `compute_vacuum_response!()` - allocating and in-place entry points
   - Key files:
     - `DataTypes.jl` - Data structures (`VacuumInput`, `PlasmaGeometry`, `WallGeometry`)
     - `Kernel2D.jl` / `Kernel3D.jl` - Single-/double-layer kernel assembly
     - `Field.jl` - Vacuum field and potential evaluation off the surface
   - Status: **Pure Julia implementation complete and available**

4. **ForceFreeStates** (`src/ForceFreeStates/`) - Ideal MHD stability analysis (DCON-style)
   - Solves ideal MHD eigenvalue problem with force-free boundary conditions
   - Identifies singular surfaces where ξ·∇ψ = 0
   - Key files:
     - `CoreTypes.jl` - Module-wide types (`ForceFreeStatesControl`, `ForceFreeStatesInternal`)
     - `Result.jl` - `ForceFreeStatesResult`, the published solve product every downstream stage reads
     - `EulerLagrange.jl` - ODE integration of the Euler-Lagrange equations (`OdeState`, derivative kernel)
     - `Surfaces/` - Singular-surface finding, Frobenius asymptotics, and GGJ coefficients
     - `Riccati/` - Chunked fundamental-matrix (STRIDE) driver and Δ' boundary-value problem
     - `Galerkin/` - RDCON outer-region singular Galerkin Δ' solver
     - `Matching/` - Outer↔inner resistive matching (`DeltaPrimeData`, `MatchProblem`, `MatchResult`)
     - `Fourfit.jl` - Fourier fitting routines (`MatrixSplines`)
     - `FixedBoundaryStability.jl` - Fixed boundary analysis
     - `Free.jl` - Free boundary stability
   - Status: Stable, core DCON functionality implemented

5. **LocalStability** (`src/LocalStability/`) - Local high-n stability
   - `Ballooning.jl` - Local stability scan: Mercier D_I, resistive interchange D_R, and high-n ballooning Δ' (s–α). Replaces the former standalone `Mercier.jl`.
   - Depends only on Equilibrium (plus math libraries); carries no stability-solver state
   - `Problem.jl` - `solve(LocalStabilityProblem(equil), Ballooning())` → `LocalStabilityResult`; a deck's `[LocalStability]` section runs the same solve
   - Kernels: `compute_ballooning_stability!`, `ballooning_alpha_boundary`
   - Status: Stable

### Perturbed Equilibrium Modules

6. **ForcingTerms** (`src/ForcingTerms/`) - External field specification
   - Handles external magnetic field perturbations (coils, RMP, etc.)
   - Supports ASCII and HDF5 forcing data formats
   - `ForcingMode` data structure specifies amplitude and phase for each (m,n) component
   - Status: Complete and functional

7. **PerturbedEquilibrium** (`src/PerturbedEquilibrium/`) - **GPEC-style plasma response**
   - Computes plasma response to external forcing
   - Calculates singular coupling metrics at rational surfaces
   - Key files:
     - `PerturbedEquilibrium.jl` - Main entry point
     - `PerturbedEquilibriumStructs.jl` - Data structures
     - `ResponseMatrices.jl` - Permeability matrix calculation
     - `FieldReconstruction.jl` - Mode-space field reconstruction
     - `Response.jl` - Plasma response computation
     - `SingularCoupling.jl` - **Singular surface analysis** including:
       - Delta prime (Δ') tearing stability parameter
       - Resonant flux and currents at rational surfaces
       - Island half-widths and Chirikov parameters
       - Green's functions at interior flux surfaces
       - Surface inductance for singular surfaces
     - `ResonantCoupling.jl` - `ResonantCoupling` (in-memory or from gpec.h5): windowed SVD for the dominant applied-field mode, and the normalization/overlap helpers that project coil spectra onto it
     - `PerturbedFields.jl` - Off-surface perturbed, coil, equilibrium, and resonant current-sheet magnetic fields (`PerturbedField`, `MagneticField`, `FieldTargets`, `PerturbedFields/` HDF5 output)
     - `Utils.jl` - Helper functions
   - Status: Core plasma response and singular coupling calculations implemented; active area of development

### Resistive and Kinetic Modules

8. **InnerLayer** (`src/InnerLayer/`) - Resistive inner-layer physics
   - `ToroidalLayer/` - Shared library for toroidal layer models: the Wasow far-field construction, the rotated-ray
     solver and the Galerkin (Hermite) solver, reached through a model interface
   - `GGJ/` - Glasser-Greene-Johnson layer model, the reference ToroidalLayer model
   - `SLAYER/` - Layer solver used for growth-rate extraction
   - All are submodules and are valid Areas in their own right (`InnerLayer.ToroidalLayer`, `InnerLayer.GGJ`, `InnerLayer.SLAYER`)

9. **Tearing** (`src/Tearing/`) - Tearing mode dispersion and drivers
   - `Dispersion/` - Dispersion relation solvers
   - `TearingProblem.jl`, `GGJTearing.jl`, `SLAYERTearing.jl` - The tearing problem and its solve with each inner-layer model
   - `CriticalResonantField/` - Critical resonant field (field penetration threshold)
   - Re-binds `InnerLayer` and exposes it alongside its own submodules

10. **KineticForces** (`src/KineticForces/`) - Kinetic contributions to the force balance
    - Neoclassical toroidal viscosity (NTV) torque and kinetic energy contributions
    - `Orbits.jl` - guiding-center orbits in the constants of motion; `OrbitTorque.jl` - the `forb` orbit tables and their energy integral
    - `SlowingDown.jl` - the D–T fusion-alpha species
    - Reads kinetic profiles configured under `[KineticForces]`

11. **ErrorFields** (`src/ErrorFields/`) - Error-field sensitivity to coil misalignment
    - `Sensitivity.jl` - exact linearization of every coil set's control-surface spectrum with respect to its rigid shifts and tilts, from the Biot–Savart field and its gradient on one shared boundary grid
    - `sensitivity_table` projects that linearization onto any windowed dominant mode post hoc (in memory or from `gpec.h5`); consumes `PerturbedEquilibrium.ResonantCoupling` and `ForcingTerms.coil_forcing_modes`
    - Configured under `[ErrorFields]`; writes `ErrorFields/CoilSensitivities/`

### Post-processing

12. **Analysis** (`src/Analysis/`) - Plotting and post-processing
    - Submodules mirror the physics modules they visualize, so their names shadow them
    - Not part of the solve path; consumes `gpec.h5`

## Configuration

**Unified Configuration File**: `gpec.toml`

All GPEC modules are configured via a single TOML file with the following sections:

- `[Equilibrium]` - Equilibrium solver settings
- `[Wall]` - Wall geometry and vacuum region
- `[ForceFreeStates]` - Stability analysis parameters
- `[PerturbedEquilibrium]` - Perturbed equilibrium settings
- `[PerturbedFields]` - Off-surface magnetic field evaluation grid, points, and field parts
- `[ForcingTerms]` - External field specification

The `[Run]` section holds the run-wide settings: `output_file` (default `gpec.h5`), the one file every
stage saves into, and `verbose`. A stage runs when its section is present, so a deck stops early by
omitting the later sections.

Example configuration files are provided in:
- `examples/Solovev_ideal_example/gpec.toml`
- `examples/DIIID-like_ideal_example/gpec.toml`

**Note**: Legacy configuration files (`equil.toml`, `vac.in`) are not read; `gpec.toml` is the only input deck.

## Data Flow

The complete GPEC analysis pipeline:

1. **Equilibrium Setup**:
   - `PlasmaEquilibrium(config, source)` forms the equilibrium from the `[Equilibrium]` section of `gpec.toml`
   - Parses equilibrium data (EFIT, CHEASE, or analytical)
   - Runs Grad-Shafranov solver (direct or inverse)
   - Computes global parameters: q-profile, pressure, current density, β
   - Creates bicubic splines for (ψ, θ, φ) → (R, Z, Φ) mapping
   - Outputs: `PlasmaEquilibrium` object

2. **Vacuum Response**:
   - Initialize plasma and wall surfaces from equilibrium
   - Compute the vacuum energy matrix `wv` (and `I_v` when `compute_Iv=true`)
   - Pure Julia implementation

3. **Stability Analysis** (ForceFreeStates):
   - Solve ideal MHD Euler-Lagrange equations via ODE integration
   - Identify singular surfaces where q = m/n
   - Compute Δ' at each singular surface
   - Calculate potential and kinetic energies
   - Check Mercier and ballooning stability criteria
   - Outputs: `ForceFreeStatesResult` carrying the eigenmode structure ξ(ψ,θ) and the per-integrator products

4. **Perturbed Equilibrium** (GPEC-style):
   - Load external forcing data (coil fields, RMP configuration)
   - Compute plasma response using permeability matrices
   - Reconstruct mode-space fields (ξ_modes, b_modes)
   - Calculate singular coupling metrics at rational surfaces:
     - Δ' (tearing stability parameter)
     - Island half-widths
     - Chirikov overlap parameter
     - Resonant flux and currents
   - Outputs: `PerturbedEquilibriumState` with response fields and diagnostics

5. **Output**:
   - All results saved to single HDF5 file (default: `gpec.h5`)
   - Top-level HDF5 groups: `Info/`, `Input/`, `Equilibrium/`, `ForceFreeStates/`, `LocalStability/`, `SingularSurfaces/`, `PerturbedEquilibrium/`, `PerturbedFields/`, `KineticForces/`, `ErrorFields/`, `Tearing/`, `SurfaceGeometries/` (see `docs/development/hdf5-conventions.md`)

## Key Data Structures

### Equilibrium
- `PlasmaEquilibrium` - Main equilibrium container with bicubic splines (rzphi), 1D profiles (sq), and global parameters
- `EquilibriumConfig` - Configuration loaded from TOML files

### Vacuum
- `VacuumInput` - Input parameters for vacuum calculations
- `WallSettings` - Wall geometry configuration

### Stability
- `SingType` - Singular surface data including:
  - Rational surface location (ψ, ρ, q = m/n, dq/dψ)
  - Δ' (tearing stability parameter) — **stub**; the valid Δ' is `ForceFreeStatesResult.delta_prime` (`DeltaPrimeData`)
  - Asymptotic solution bases at the inner-layer boundaries
- `ForceFreeStatesResult` - Published product of a solve: mode space, metric/matrix fits, singular
  surfaces, and the per-integrator products (ξ solution and its basis, free-boundary energies,
  STRIDE Δ', Galerkin solve). Optional products are `nothing` when the integrator that ran cannot
  supply them, and consumers warn-and-skip via `require` / `require_solution`.
- `ForceFreeStatesInternal` - Solve-time scratch; does not cross a module boundary once the result
  is built

### Perturbed Equilibrium
- `PlasmaResponse` - Source-independent operators of one FFS result (`plasma_response`): inductances,
  permeability and reluctance, the singular coupling matrices [n_rational × numpert_total] and their
  dominant modes; applied to any number of external fields
- `PerturbedEquilibriumState` - The perturbed equilibrium driven by one field (`perturbed_equilibrium`), including:
  - Response fields (ξ_modes, b_modes) in mode space
  - Applied resonant vectors and island diagnostics (half-widths, Chirikov parameters)
- `ForcingMode` - External forcing specification (m, n, amplitude, phase)

## Module Dependencies

```
GeneralizedPerturbedEquilibrium
├── Splines (foundation)
├── Utilities (shared tools)
│   └── FourierTransforms
├── Equilibrium (uses Splines)
├── LocalStability (uses Equilibrium)
├── Vacuum (uses Splines, Equilibrium, Utilities)
├── ForcingTerms (data I/O)
├── ForceFreeStates (uses Equilibrium, Vacuum, Splines)
├── PerturbedEquilibrium (uses ForceFreeStates, Vacuum, ForcingTerms, Utilities)
└── ErrorFields (uses PerturbedEquilibrium, ForcingTerms, Equilibrium, Utilities)
```
