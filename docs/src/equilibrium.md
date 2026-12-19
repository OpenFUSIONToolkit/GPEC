# Equilibrium

`Equilibrium` reads or constructs the axisymmetric MHD equilibrium, maps it to the straight-field-line coordinates every later stage works in, and returns a `PlasmaEquilibrium` holding the flux-surface splines, the profiles and the global parameters of the plasma.
It is the first stage of every run and the only one that reads physics input files: the equilibrium itself and, optionally, the kinetic profiles.

## What it computes

From the poloidal flux ``\psi(R, Z)`` and the profiles ``F = R B_\phi`` and ``p`` of a Grad–Shafranov solution, the module traces the closed flux surfaces, finds the magnetic axis and the separatrix, integrates the safety factor ``q(\psi)`` and the surface quantities ``dV/d\psi``, and builds bicubic splines of the surface geometry ``R(\psi, \theta)``, ``Z(\psi, \theta)`` and of the toroidal-angle offset ``\nu(\psi, \theta)`` in the coordinates selected by `jac_type` (`"hamada"`, `"pest"`, `"boozer"`, `"equal_arc"`, …; see the [Conventions Reference](conventions.md) page).
The normalized flux ``\psi_N \in [0, 1]`` runs from the axis to the boundary, and the rational surfaces q = m/n of the run are located on it.

## Inputs

`[Equilibrium] eq_type` selects the file format of `eq_filename`:

| `eq_type` | Format | Notes |
|---|---|---|
| `"efit"` | EFIT g-file | flux surfaces traced by a field-line ODE in the geometric angle; the default |
| `"chease"` (`"chease_binary"`) | CHEASE binary output | inverse solver |
| `"chease2"` (`"chease_ascii"`) | CHEASE ASCII output | inverse solver |
| `"ifile"` | inverse i-file, as TokaMaker writes | inverse solver |
| `"imas"` | an `IMASdd.dd` passed from a script | inverse solver on its flux-surface grid when it has one, else direct solver on its rectangular ψ(R,Z) map; `PlasmaEquilibrium(dd; kwargs...)`; see `examples/DIIID-like_ideal_example_IMAS` |

An IMAS equilibrium with both grids is formed from the inverse one and keeps the rectangular map for the field outside the plasma; `imas_use_inverse = false` forms it from the map instead.

An analytic equilibrium is selected by its own section instead of `eq_type`: `[Solovev]` (the Solov'ev solution), `[LargeAspectRatio]` (a large-aspect-ratio model with prescribed profiles) or `[TJAnalytic]` (the profile family of Fitzpatrick's TJ code, `solver = "inverse" | "direct"`); their keys are the fields of `SolovevConfig`, `LargeAspectRatioConfig` and `TJAnalyticConfig`.

### Kinetic profiles

`[Equilibrium] kinetic_file` attaches the density, temperature, rotation and transport profiles that the kinetic solve, [Kinetic Forces](kinetic_forces.md) and the `SLAYER` layer of [Tearing](inner_layer.md) read, so every kinetic consumer sees one plasma.
An IMAS equilibrium without a `kinetic_file` takes them from the dd's `core_profiles`: thermal densities, the hydrogenic ions as the main ions, the densest other ion as the impurity, and `rotation_frequency_tor_sonic` as `omega_E` (see `Equilibrium.read_imas_kinetic`). JETTO writes the mechanical rotation v_tor/R there, so `omega_E` from JETTO data omits the diamagnetic part near the edge; supply a `kinetic_file` where that matters.
Two formats are read, by extension:

- **HDF5** (`.h5`, `.hdf5`), the GPEC kinetic schema: datasets at the file root, each with a `units` attribute, on the normalized flux `psi`: required `n_e`, `T_i`, `T_e`, `omega_E` (and `n_i`, defaulting to `n_e`); optional `omega_tor`, `chi_e`, `chi_i`, `chi_phi` (perpendicular heat and momentum diffusivities), `zeff`, and the supplied collision rates `lnLambda`, `nu_i` and `nu_e` (see [Kinetic Forces](kinetic_forces.md)); further `n_*` datasets are named per-species densities. Densities in m⁻³, temperatures in eV, frequencies in rad/s, collision rates in 1/s, diffusivities in m²/s. `write_kinetic_h5` writes the format.
- **ASCII** (`.gpeckf`, `.kin`, `.dat`): the six-column table `psi_n n_i n_e T_i T_e omega_E`, or with `kinetic_format = "rates-v1"` nine columns that append `lnLambda nu_i nu_e` (the Fortran PENTRC rates-v1 table); the column count must match `kinetic_format`, and header rows are skipped.

The ion composition is part of the same data: `[[Equilibrium.ion_species]]` lists the main ions, each with `z`, `m` and either `fraction` (its share of the file's total `n_i`) or `density` (a named `n_*` dataset), and `impurity_charge` and `impurity_mass` describe the impurity that closes quasineutrality; the default is one deuterium ion carrying all of `n_i` with a carbon impurity.
``Z_\mathrm{eff}(\psi)`` is taken from the `zeff` dataset when present, else from `n_i/n_e` with the impurity charge.
In a script the same data is attached with `attach_kinetic_profiles!(equil, "kinetic.h5"; ion_species=[IonSpecies(; z=1, m=2, fraction=0.5), IonSpecies(; z=1, m=3, fraction=0.5)], impurity_charge=6, impurity_mass=12)`.

### Radial grid

With `grid_type = "auto"` and `mpsi = 0` (the defaults) the radial knots are placed by a two-pass refinement driven by one accuracy knob, `psi_accuracy`: the equilibrium is formed on a coarse grid, the curvature of the profiles, of the surface geometry and of the kinetic profiles is measured on it, and the knot density that keeps the cubic-spline derivative error below the tolerance is equidistributed, with geometric packing toward the axis and the separatrix and a mandatory knot at every rational surface of the run.
Every region's knot count scales as `psi_accuracy^(-1/3)`, so tightening it refines the core, the pedestal and the edge together; the rational-surface knots are what converge the Δ′ boundary-value problem.
The fixed layouts `grid_type = "core_edge_packed"`, `"pow1"` and `"uniform"` with an explicit `mpsi` remain available.

![Radial knot packing on the DIII-D-like example: the automatic two-pass grid against a fixed core_edge_packed grid.](assets/grid_knot_placement.png)

### Poloidal grid

The surfaces are sampled at `mtheta` knots uniform in the straight-field-line angle θ, and every poloidal Fourier consumer (the stability metric, the kinetic matrices, the field reconstruction and the vacuum boundary) inherits that sampling.
The stability metric is built from cubic-spline θ-derivatives of the surface geometry, whose error falls as `mtheta^-4`.
Close to a separatrix the energy is a small difference of large terms, so the same metric error moves the eigenvalue up to a hundred times more than in the core.
On the DIII-D-like example formed to ψ_N = 0.99999, 256 knots leave a relative error of 1e-3 in λ₁ and Δ′ that 1024 knots bring to 5e-6, while at ψ_N = 0.995 256 knots already reach 4e-6.

Setting `theta_accuracy` to a positive tolerance makes `mtheta` a minimum, raised before the stability solve without a search.
For a directly traced equilibrium (a g-file) the knot values of r², the angle offset, ν and the field-line integral behind the Jacobian do not depend on `mtheta`, only the θ splines fit through them do.
Refitting the splines through every second and every fourth knot therefore gives the metric of grids two and four times coarser, to roundoff.
The two changes in the kept Fourier coefficients of the metric, on two dozen surfaces packed toward the edge, give the error of the present grid and the order at which it falls, in a few tens of milliseconds.
`mtheta` is then doubled to the count at which that order brings the error below `theta_accuracy`, at most 8192, and the equilibrium is formed once at that count.
On the automatic radial grid this happens in its second pass, so choosing `mtheta` costs no formation; on a fixed radial grid it costs one.
The estimate on both grids is logged, with a larger starting `mtheta` when the estimate on the chosen grid is still above `theta_accuracy`, and a warning when it is more than ten times above.
A starting grid far from resolving the geometry can overshoot: equal-arc coordinates formed to ψ_N = 0.99999 go straight to 8192 knots.
The inverse tracers (CHEASE, i-files) interpolate their knot values from the input grid, which changes them by 1e-5 to 1e-4 between 256 and 1024 knots; the estimate does not see that part.
On the DIII-D-like example, `theta_accuracy = 1e-6` from 256 knots keeps λ₁ within 2e-6 of a 4096-knot reference at ψ_N = 0.995 in all four coordinates.
At ψ_N = 0.99999, where δW amplifies the metric error, Hamada coordinates reach 5e-6 at 1024 knots, while PEST and Boozer level off near 1e-5 to 1e-4 whatever `mtheta` is.
The default `theta_accuracy = 0` keeps `mtheta` fixed.
Raising `mtheta` itself costs little: from 512 to 2048 the DIII-D-like ideal run takes 1.6× as long, mostly in the ballooning scan, and the output grows by about 2.8 MB per 256 knots.

## Running it

From `examples/DIIID-like_ideal_example/gpec.toml`:

```toml
[Equilibrium]
eq_type = "efit"
eq_filename = "TkMkr_D3Dlike_Hmode.geqdsk"
kinetic_file = "TkMkr_D3Dlike_Hmode_kinetic.h5"
jac_type = "hamada"
grid_type = "auto"
psilow = 1e-4                # innermost flux surface
psihigh = 0.995              # outermost flux surface
mpsi = 0                     # 0: automatic radial grid
psi_accuracy = 0.001         # spline accuracy that sizes the automatic grid
mtheta = 256                 # poloidal resolution (a minimum when theta_accuracy > 0)
impurity_charge = 6
impurity_mass = 12

[[Equilibrium.ion_species]]
z = 1
m = 2
fraction = 1.0
```

`psihigh` may be left out: its default of 1 lets the stability step choose the edge of an `"efit"` equilibrium on the auto grid (see [Automatic edge](@ref)), and forms every other equilibrium to 0.9995.
A `psihigh` set within ``5\times10^{-6}`` of 1 is clamped to that distance with a warning, because the radial grid does not resolve a separatrix more closely.

The same from a script, with the deck keys as keywords:

```julia
using GeneralizedPerturbedEquilibrium

eq = PlasmaEquilibrium("examples/DIIID-like_ideal_example/TkMkr_D3Dlike_Hmode.geqdsk"; jac_type="hamada", psihigh=0.995)
eq = PlasmaEquilibrium(Equilibrium.LargeAspectRatioConfig(; r0=10.0, a=1.0, beta0=1e-3))   # an analytic equilibrium
```

Relative paths in the deck are resolved against the deck directory.
A `PlasmaEquilibrium` built with `mpsi = 0` keeps the coarse first-pass grid until a `solve` re-forms it; `Equilibrium.reform` with the nodes of `refined_psi_grid` does the same by hand.

## Outputs

The group is written once `[ForceFreeStates]` has run, on the grid of the solve.

| Dataset | Meaning | Units |
|---|---|---|
| `Equilibrium/R_axis`, `Z_axis`, `B_T_axis`, `R_mean`, `a_mean`, `aspect_ratio`, `kappa`, `delta_upper`, `delta_lower` | axis position and field, mean radii and shape parameters | m, T |
| `Equilibrium/I_p`, `volume` | plasma current and volume | MA, m³ |
| `Equilibrium/beta_N`, `beta_t`, `beta_p_1`, `l_i_1`, … | normalized, toroidal and poloidal beta and internal inductance | |
| `Equilibrium/q_axis`, `q_95`, `q_edge`, `q_min`, `q_max`, `q_extrema_psi` | the safety factor at the axis, the 95% surface and the edge, and its extrema | |
| `Equilibrium/psi_boundary`, `psi_total`, `I_p_sign`, `B_T_sign` | the flux normalization and the sign conventions of the file | |
| `Equilibrium/Profiles/psi`, `q`, `2piF`, `mu0p`, `dVdpsi` | the 1-D profiles on ψ_N: q, 2πF, μ₀p and dV/dψ_N | T·m (`2piF`), T² (`mu0p`), m³ (`dVdpsi`) |
| `Equilibrium/Geometry/psi`, `theta`, `rcoords`, `offset`, `nu`, `jac` | the 2-D surface geometry on (ψ_N, θ): the radial coordinate, the angle offset, the toroidal offset ν and the Jacobian | |

## API reference

```@autodocs
Modules = [GeneralizedPerturbedEquilibrium.Equilibrium]
```
