# Equilibrium

`Equilibrium` reads or constructs the axisymmetric MHD equilibrium, maps it to the straight-field-line coordinates every later stage works in, and returns a `PlasmaEquilibrium` holding the flux-coordinate geometry, the profiles and the global parameters of the plasma.
It is the first stage of every run and the only one that reads physics input files: the equilibrium itself and, optionally, the kinetic profiles.

## What it computes

On the default numerical path, starting from the poloidal flux ``\psi(R, Z)`` and the profiles ``F = R B_\phi`` and ``p`` of a Grad–Shafranov solution, the module traces the closed flux surfaces, finds the magnetic axis and the separatrix, integrates the safety factor ``q(\psi)`` and the surface quantities ``dV/d\psi``, and builds bicubic splines of the surface geometry ``R(\psi, \theta)``, ``Z(\psi, \theta)`` and of the toroidal-angle offset ``\nu(\psi, \theta)`` in the coordinates selected by `jac_type` (`"hamada"`, `"pest"`, `"boozer"`, `"equal_arc"`, …; see the [Conventions Reference](conventions.md) page).
The normalized flux ``\psi_N \in [0, 1]`` runs from the axis to the boundary, and the rational surfaces q = m/n of the run are located on it.

## Inputs

`[Equilibrium] eq_type` selects the file format of `eq_filename`:

| `eq_type` | Format | Notes |
|---|---|---|
| `"efit"` | EFIT g-file | flux surfaces traced by a field-line ODE in the geometric angle; the default |
| `"efit_arclength"` | EFIT g-file | the same traced in arc length, which stays regular near the separatrix and reaches higher `psihigh` |
| `"efit_by_inversion"` | EFIT g-file | level sets traced by marching squares and fed to the inverse solver; the most accurate geometry |
| `"chease"` (`"chease_binary"`) | CHEASE binary output | inverse solver |
| `"chease2"` (`"chease_ascii"`) | CHEASE ASCII output | inverse solver |
| `"ifile"` | inverse i-file, as TokaMaker writes | inverse solver |
| `"imas"` | an `IMASdd.dd` passed from a script | inverse solver on its flux-surface grid when it has one, else direct solver on its rectangular ψ(R,Z) map; `PlasmaEquilibrium(dd; kwargs...)`; see `examples/DIIID-like_ideal_example_IMAS` |

An IMAS equilibrium with both grids is formed from the inverse one and keeps the rectangular map for the field outside the plasma; `imas_use_inverse = false` forms it from the map instead.

An analytic equilibrium is selected by its own section instead of `eq_type`: `[Solovev]` (the Solov'ev solution), `[LargeAspectRatio]` (a large-aspect-ratio model with prescribed profiles) or `[TJAnalytic]` (the profile family of Fitzpatrick's TJ code, `solver = "inverse" | "direct"`); their keys are the fields of `SolovevConfig`, `LargeAspectRatioConfig` and `TJAnalyticConfig`.

### Flux-coordinate geometry

The `[Equilibrium]` key `geometry_method` controls how GPEC evaluates positions and derivatives in flux coordinates.
The default `"numerical"` keeps the existing traced or tabulated geometry and bicubic splines.
`"analytic"` requires a Solov'ev source with Hamada, PEST or Boozer angles and a radial grid satisfying
``0 < a\sqrt{\psi_N}/R_0 < 1/2``. The magnetic axis itself is a coordinate singularity.
`"auto"` selects analytic geometry when supported and otherwise uses numerical geometry.
The Solov'ev poloidal flux map in cylindrical coordinates stays analytic in all three modes.

For major radius ``R_0`` and elongation ``\kappa``, put ``\rho=a\sqrt{\psi_N}/R_0`` and
``X=\sqrt{1+2\rho\cos\alpha}``. The analytic path evaluates ``R=R_0X``, ``Z=\kappa R_0\rho\sin\alpha/X``
and their derivatives directly. The volume element before changing angles is
``\kappa R_0 a^2/(2X)\,d\psi_N\,d\alpha\,d\phi``, and the field-line pitch is ``q_{\rm axis}/X^3``.
The on-axis safety factor is `q0 * f0fac` unless a positive `newq0` sets it explicitly.
The profile splines, angular Fourier grid and radial force-balance matrix splines still require convergence checks.

```toml
[Equilibrium]
geometry_method = "auto"
jac_type = "hamada"

[Solovev]
a = 0.2
q0 = 1.5
```

```julia
src = Equilibrium.SolovevConfig(; a=0.2, q0=1.5)
eq = PlasmaEquilibrium(src; jac_type="hamada", geometry_method="auto")
eq.params.geometry_method_resolved
point = Equilibrium.geometry_at(eq, 0.6, 0.25)
metric = Equilibrium.metric_derivatives_at(eq, 0.6, 0.25)
```

Angles are in turns and the toroidal offset is in radians. The resolved method is stored at
`Equilibrium/geometry_method_resolved` in `gpec.h5`.

### Analytic Hamada, PEST and Boozer metrics

First take ``R_0=\kappa=1`` and ``q_c=3/2``. Use ``s=\psi_N``, ``\rho=a\sqrt{s}`` and an auxiliary angle ``\alpha``.
The identities ``(R^2-1)/2=\rho\cos\alpha`` and ``RZ=\rho\sin\alpha`` give
``R=\sqrt{1+2\rho\cos\alpha}`` and ``Z=\rho\sin\alpha/R``.
The cylindrical volume element is ``a^2\,ds\,d\alpha\,d\phi/(2R)``.
Hamada makes the Jacobian constant on a surface. PEST instead uses the field-line pitch
``d\phi_{\rm int}/d\alpha=3/(2R^3)``. Both angles start at the outboard midplane.

```math
I_k(\rho,\alpha)=\int_0^\alpha R(\rho,u)^{-k}\,du,\quad
M_k=I_k(\rho,\pi)/\pi,\quad
\theta_k=I_k/M_k,\qquad
\theta_H=\theta_1,\quad\theta_P=\theta_3 .
```

Write ``t=\theta_k/(2\pi)`` and ``\zeta`` in turns. Straight field lines require
``q=3M_3/2`` and ``\phi_{\rm int}=2\pi\zeta+\nu`` with
``\nu=q(\theta_P-\theta_k)``. The laboratory angle is ``-\phi_{\rm int}`` for this equilibrium.
Hence the projection of a laboratory amplitude uses ``\exp[-i(m\theta_k+3\nu)]\,d\theta_k/(2\pi)``.
The positive Jacobian in GPEC units and its two nontrivial derivatives are

```math
J=2\pi^2 a^2 M_k R^{k-1},\qquad
\frac{J_i}{J}=\frac{M_k'}{M_k}\rho_i+(k-1)\frac{R_i}{R},\quad i\in\{s,t\}.
```

In particular ``J_t=0`` in Hamada and ``\nu=0`` in PEST. To differentiate at fixed working angle,
let ``x=(\rho,\alpha)``, ``y=(s,t)`` and ``T=\partial x/\partial y``. Differentiating ``I_k=M_k\theta_k``
uses ``\partial_\rho R^{-k}=-k\cos\alpha\,R^{-k-2}`` and
``\partial_{\rho\rho}R^{-k}=k(k+2)\cos^2\alpha\,R^{-k-4}`` under the integral.
The chain rule for any ``f\in\{R,Z,\nu\}`` gives

```math
T=\begin{pmatrix}
a^2/(2\rho)&0\\
-\theta_{k,\rho}a^2/(2\rho\,\theta_{k,\alpha})&2\pi/\theta_{k,\alpha}
\end{pmatrix},\quad
\nabla_y f=T^T\nabla_x f,\qquad
H_y f=T^T(H_x f-f_s H_x s-f_t H_x t)T .
```

For ``i,j\in\{s,t,\zeta\}`` take ``E_i=(R_i,Z_i,R\phi_{{\rm int},i})^T``.
The covariant metric and its derivatives follow from
``g_{ij}=E_i^T E_j`` and ``\partial_l g_{ij}=(\partial_l E_i)^T E_j+E_i^T\partial_l E_j``.
All toroidal derivatives of the metric vanish.

The Boozer angle uses the field strength in the volume element. For arbitrary elongation
``\kappa`` and major radius ``R_0``, set ``\rho=a\sqrt{s}/R_0``, ``x=\rho\cos\alpha``,
``y=\rho\sin\alpha`` and ``X=R/R_0=\sqrt{1+2x}``. Then ``Z=\kappa R_0 y/X``.
With ``B_c=F/R_0`` and on-axis safety factor ``q_c``, differentiating the poloidal flux gives
``B_R/B_c=y/q_c``, ``B_Z/B_c=-\kappa(x+y^2/X^2)/q_c`` and ``B_\phi/B_c=1/X``
in the laboratory convention for positive current and toroidal field. Thus

```math
H=\frac{B^2}{B_c^2}
=X^{-2}+\frac{y^2+\kappa^2(x+y^2/X^2)^2}{q_c^2}.
```

The volume element in ``(s,\alpha,\phi)`` is proportional to ``1/X``.
Requiring ``JB^2`` to be a flux function therefore fixes the normalized Boozer angle and Jacobian.
For ``W=H/X`` and ``M=\pi^{-1}\int_0^\pi W\,d\alpha``,

```math
\theta_B=\frac{1}{M}\int_0^\alpha W(\rho,u)\,du,\qquad
J_B=2\pi^2\kappa R_0 a^2\frac{M}{H},\qquad
\nu_B=q(\theta_P-\theta_B).
```

The safety factor still comes from the pitch integral ``q=q_c\langle X^{-3}\rangle_\alpha``.
Using ``H=1`` gives Hamada and ``H=X^{-2}`` gives PEST.
For any of these weights, differentiate the integral at fixed ``\alpha`` using
``u=\cos\alpha/X^2``,

```math
W_\rho=(H_\rho-uH)/X,\qquad
W_{\rho\rho}=(H_{\rho\rho}-2uH_\rho+3u^2H)/X .
```

Then use the same inverse coordinate transformation as above. In working coordinates
``J_i/J=M_i/M-H_i/H`` and ``J_{st}=-(JH_{st}+J_sH_t+J_tH_s)/H`` because ``M_t=0``.

The angle integrals use Gauss–Legendre quadrature with at least 32 points and a safeguarded Newton solve
for the inverse angle. The grid evaluator caches the geometry and its derivatives on the working grid.
The safety factor and volume derivative follow from the same angular integrals.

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
mtheta = 256                 # poloidal resolution
impurity_charge = 6
impurity_mass = 12

[[Equilibrium.ion_species]]
z = 1
m = 2
fraction = 1.0
```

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
