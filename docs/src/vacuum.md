# Vacuum

`Vacuum` computes the magnetostatic response of the region between the plasma boundary and a conducting wall, or of free space when there is no wall, following [Chance (1997)](citations.md#Vacuum) and [Chance et al. (2007)](citations.md#Vacuum).
It runs inside `ForceFreeStates` whenever `vac_flag = true`, and its matrices are shared with `PerturbedEquilibrium`.

## What it computes

For a normal displacement ``\xi`` of the plasma boundary, expanded in the poloidal harmonics of the run, the perturbed vacuum field is found from a Green's-function integral over the boundary and the wall, and the vacuum energy is the quadratic form ``\delta W_v = \xi^\dagger W_v \xi``.
``W_v`` is the vacuum part of the free-boundary energy, ``W = W_\mathrm{plasma} + W_\mathrm{vacuum}``, whose eigenvalues decide the ideal kink stability on the [Stability](stability.md) page: a close conducting wall raises ``W_v`` and stabilizes external modes, no wall gives the free-space limit.
`ForceFreeStates` scales `wv` by the resonance factors ``(m - nq)(m' - nq)`` of its row and column harmonics, the convention of Chance (1997), before adding it to the plasma energy; `compute_vacuum_response` returns it unscaled.
When the run needs it, the module also returns the vacuum surface-current matrix ``I_v``, which `PerturbedEquilibrium` inverts into the surface inductance ``L`` of the plasma response.

## Running it

The wall is the optional `[Wall]` section of the deck; omit it for no wall.
`shape` selects one of five shapes, each with its own keys, and `equal_arc_wall` (default `true`) distributes the wall nodes by equal arc length:

```toml
# one [Wall] section per deck; the five shapes:
[Wall]
shape = "conformal"       # the plasma boundary expanded by standoff_fraction minor radii
standoff_fraction = 0.3

[Wall]
shape = "elliptical"      # an ellipse of the given minor radius
minor_radius = 0.3

[Wall]
shape = "dee"             # a D-shaped wall: standoff_fraction, half_thickness, elongation, center_offset, triangularity, corner_sharpness
standoff_fraction = 0.3
elongation = 1.5
triangularity = 0.5

[Wall]
shape = "mod_dee"         # the same shape placed by minor_radius instead of standoff_fraction
minor_radius = 0.3

[Wall]
shape = "file"            # a wall contour read from a file
file = "wall.dat"
```

`examples/Solovev_ideal_example` holds a near-marginal kink by a conformal wall; the DIII-D-like examples run without one.
In a script the shapes are `ConformalWall`, `EllipticalWall`, `DeeWall`, `ModDeeWall` and `FileWall`, passed as the `wall` keyword of the solve (`nothing` for no wall), and the response itself is

```julia
using GeneralizedPerturbedEquilibrium

inputs = Vacuum.VacuumInput(eq, 0.995, 256, 1, 1:10, [1])   # the surface at ψ_N = 0.995: mtheta, nzeta, m_modes, n_modes
vac = Vacuum.compute_vacuum_response(inputs, Vacuum.ConformalWall(; standoff_fraction=0.3); compute_Iv=true)
vac.wv, vac.I_v, vac.plasma_pts, vac.wall_pts            # I_v is zero unless compute_Iv=true
```

with `eq` a `PlasmaEquilibrium`; `VacuumInput(; x, z, ν, mtheta_in, m_modes, n_modes, mtheta, nzeta)` takes a boundary given point by point instead, where `ν(ψ, θ)` is the toroidal-angle offset of the straight-field-line coordinates, ``\phi = 2\pi\zeta + \nu`` with ``\phi`` the internal toroidal angle of the [Conventions Reference](conventions.md) (the laboratory angle carries the helicity sign).
With `[ForceFreeStates] nzeta_vacuum > 1` the response is evaluated on a toroidal grid, with the singular correction of the [3D kernel](citations.md#3D-vacuum-singular-correction) (`examples/Solovev_ideal_example_3D`).

## Outputs

| Dataset | Meaning |
|---|---|
| `ForceFreeStates/FreeBoundaryStability/W_vacuum`, `vacuum_eigenvalue` | the vacuum energy matrix on the control surface and its least eigenvalue |
| `PerturbedEquilibrium/ResponseMatrices/surface_inductance` | the surface inductance ``L`` derived from ``I_v`` |
| `SurfaceGeometries/Plasma/x`, `y`, `z` and `SurfaceGeometries/Wall/x`, `y`, `z` | the plasma boundary and wall point clouds, for visualization |

## Numerical notes

- The Legendre functions of the Green's function are evaluated from Bulirsch's elliptic integrals, and by 32-point Gaussian quadrature for large arguments (``n\hat\rho \geq 0.1``).
- For n = 0 with a closed wall the kernel is regularized automatically.
- Close walls: plasma–wall rows are integrated about the closest point of the source surface, so the wall's node placement (`equal_arc_wall`, wall files, a revolved wall with ν ≠ 0) does not matter. Both use Gauss nodes on the sinh map of [Johnston & Elliott, Int. J. Numer. Meth. Engng 62 (2005) 564], which follows the kernel peak over the gap: in 2D on ±6 node intervals about the closest point, in 3D radially in the polar patch centred at the closest point. Rows more than 4 source node spacings from the source take the plain trapezoidal rule. ``W^v`` keeps its far-wall convergence down to gaps of a few hundredths of a node spacing; a wall touching the plasma is rejected. Each observer uses its single closest point, so a wall close to two separate parts of the plasma is treated only at the nearer one.

## Off-Surface Vacuum Field Evaluation

`vacuum_field` and `vacuum_field_grid` evaluate the off-surface vacuum field ``\mathbf{B} = \nabla\chi`` at arbitrary
targets from Green's representation formula on the plasma boundary, using analytic kernel gradients
(`green_gradients` in 2D, `laplace_kernel_gradients` in 3D) rather than finite differences of ``\chi``.

In both 2D and 3D, the quadrature adapts to the target's distance from the boundary: far targets use the periodic
trapezoidal rule on the boundary nodes, nearer targets use sinh-graded quadrature around the closest boundary point,
and targets very close to the surface use normal-line interpolation anchored at the exact one-sided surface limit.

Two entry points are supported:

- From a no-wall vacuum solve: build a `VacuumFieldOperator(inputs)` (which reuses `_solve_vacuum_2d!` or
  `_solve_vacuum_3d!`) and pass normal-flux spectra ``\Phi = A\,\bar b`` (`num_modes × k`; see
  [Field amplitudes and units](@ref) on the [Conventions Reference](conventions.md)).
- From nodal densities: pass a `PlasmaGeometry` or `PlasmaGeometry3D` together with surface potential ``\chi`` and
  normal-flux density ``b`` on its nodes.

The operator solves without a wall, matching the free-space perturbed-equilibrium model. Passing `(R, ϕ, Z)` or using
`vacuum_field_grid` evaluates the real cylindrical field at GPEC's internal toroidal angle ``\phi`` (laboratory angle
``\phi_\mathrm{lab} = -\mathrm{helicity}\cdot\phi``, toroidal component
``B_{\phi,\mathrm{lab}} = -\mathrm{helicity}\cdot B_\phi``; see the [Conventions Reference](conventions.md)). The
returned `region` flag is `0` inside the plasma and `1` outside, with targets outside the evaluated region set to zero;
evaluating the interior field (`interior=true`) requires `compute_Iv=true`. A run produces these fields on grids and
point sets through `perturbed_field` or a deck's `[PerturbedFields]` section ([Perturbed fields off the flux surfaces](@ref)).

```julia
using GeneralizedPerturbedEquilibrium.Vacuum

op = VacuumFieldOperator(inputs)                  # 2D (nzeta == 1) or 3D (nzeta > 1)
f_2d = vacuum_field(op, Φ, R, Z)                  # 2D complex harmonics on ϕ = 0
f = vacuum_field(op, Φ, R, ϕ, Z)                  # real cylindrical field at points (R, ϕ, Z)
g = vacuum_field_grid(op, Φ, Rs, ϕs, Zs)          # real cylindrical field on R × ϕ × Z
```

### 2D vs. 3D differences

- **2D (`nzeta == 1`):** Solves a single toroidal mode ``n`` with normal-flux density
  ``b = R|\partial_\theta\mathbf{x}|\,\mathbf{B}\cdot\hat{\mathbf n}`` (outward unit normal ``\hat{\mathbf n}``).
  Passing `(R, Z)` returns complex harmonics carrying ``e^{i(m\theta - n\phi)}`` on ``\phi = 0`` (with
  `B_φ` ``= -in\chi/R`` along ``+\phi``); passing `(R, ϕ, Z)` or using `vacuum_field_grid` returns the real cylindrical
  field. Near targets integrate over ``\pm`` `NEAR_WINDOW` boundary intervals using sinh-graded Gauss nodes.
- **3D (`nzeta > 1`):** Solves every mode in `inputs.n_modes` by residue class ``k = n \bmod n_\mathrm{fp}`` with
  normal-flux density ``b = |\partial_\theta\mathbf{r}\times\partial_\zeta\mathbf{r}|\,\mathbf{B}\cdot\hat{\mathbf n}``
  (i.e. ``-\mathbf{B}\cdot\mathbf{N}_\mathrm{inward}`` for `plasma.normal`). Far targets use the trapezoidal solid angle
  to classify `region`; near targets use the solve's `SourceQuadrature` polar patch on 2× trigonometrically upsampled
  densities. Because each residue class is Bloch-periodic with phase ``e^{-2\pi i k d/n_\mathrm{fp}}`` across field
  periods ``d``, `vacuum_field_grid` evaluates each ``\phi`` plane once per field period and rotates the result.

## API reference

```@autodocs
Modules = [GeneralizedPerturbedEquilibrium.Vacuum]
```

```@docs
GeneralizedPerturbedEquilibrium.Vacuum.compute_vacuum_response
```
