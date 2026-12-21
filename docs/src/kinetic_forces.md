# Kinetic Forces

`KineticForces` computes the neoclassical toroidal viscosity (NTV) of a perturbed equilibrium: the toroidal torque and the kinetic energy that a non-axisymmetric field exerts on the plasma through the drift-kinetic response of its particles.
It implements the PENTRC formulation of [Park et al. (2009)](citations.md#KineticForces), [Logan et al. (2013)](citations.md#KineticForces) and [Park and Logan (2017)](citations.md#KineticForces).

## What it computes

A non-axisymmetric perturbation ``\delta B`` breaks the toroidal symmetry that conserves the canonical angular momentum of each particle.
The resulting non-ambipolar radial transport, dominated by trapped particles whose bounce and precession motion resonates with the E×B rotation, carries toroidal momentum out of the plasma: the NTV torque ``T_\phi``, which brakes or spins up the rotation, together with a kinetic contribution ``\delta W_k`` to the perturbed energy that stabilizes or destabilizes the response.
Both are halves of one complex quantity, ``T = T_\phi + 2in\,\delta W_k``, and the module integrates it over the plasma for one or more torque `method`s.

The torque enters the pipeline in two ways:

| Workflow | Deck | What it gives |
|---|---|---|
| Torque of a perturbed equilibrium | `[KineticForces]` after `[PerturbedEquilibrium]` | ``T(\psi)`` integrated over the stored response; the stage of the [Workflow](workflow.md) |
| Self-consistent kinetic solve | `[ForceFreeStates] kinetic = "KineticForces"` | the drift-kinetic energy matrices replace the ideal ones inside the stability solve, so the response itself carries the torque (see [Stability](stability.md) and `TorqueResponse/` on the [Perturbed Equilibrium](perturbed_equilibrium.md) page) |

Both need the kinetic profiles of `[Equilibrium] kinetic_file` (n_e, T_i, T_e, ω_E, and n_i when it differs from n_e) and the ion composition of `[[Equilibrium.ion_species]]`; the file schema is on the [Equilibrium](equilibrium.md) page.

## Governing equations

The torque is a sum over species of three nested integrals, over flux ``\psi``, over the pitch variable ``\Lambda`` separating trapped from passing particles and over the normalized energy ``x = \varepsilon/T``, with a sum over the bounce harmonics ``\ell`` up to `bounce_harmonic_max`.
The integrand is the bounce-averaged perturbation of the field strength ``\langle \delta B_\parallel / B \rangle_\ell``, evaluated from the displacement ``\xi`` of the perturbed equilibrium, weighted by the Maxwellian and by the resonance factor ``1/(i\Omega(x) - \nu)``: the energy integral is Eq. 8 of [Logan et al. (2013)](citations.md#KineticForces) and the torque and its normalization Eq. 19, ``\operatorname{Im} T = 2n\,\delta W_k``.
The resonance frequency ``\Omega(x)``, and the diamagnetic frequencies that relate the E×B rotation ``\omega_E`` of the kinetic file to the toroidal rotation, are given with their sign conventions under [KineticForces rotation conventions](conventions.md#KineticForces-rotation-conventions).
The collision operator is selected by `nutype`: `"harmonic"` (the default), `"krook"`, `"small"` or `"zero"` (the collisionless limit), with the collision frequencies computed from the density and temperature profiles; `f0type` selects the equilibrium distribution, `"maxwellian"` (the default), `"park"` or `"cgl"`.
The kinetic file may also supply the Coulomb logarithm and collision rates `lnLambda`, `nu_i` and `nu_e`, which then replace the collision model of the NTV calculation (Logan et al. (2013), Eq. 6) that otherwise computes them from ``n`` and ``T``.
Each is optional and must be positive; they are interpolated, and extended past the table's ψ range, in log space, so supply them over the whole range.
A supplied `nu_i` is the first main ion's rate, and the other ions and the impurity keep the model's ``(Z_s/Z_1)^2\sqrt{m_1/m_s}`` ratio to it.
They feed only the NTV calculation (the tearing layers' resistivity keeps its `lnLambda_form` closure), the density and temperature scaling factors do not rescale them, and `collisionality_factor` still multiplies them.

### Torque methods

Each `method` is one evaluation of the same integral under a different model, switched on by its `<method>_flag` in `[KineticForces]`; the first letter selects the particle population, `f` full, `t` trapped only, `p` passing only.

| Method | Model |
|---|---|
| `fgar` (default), `tgar`, `pgar` | general-aspect-ratio calculation of the torque and energy |
| `fcgl` | fluid Chew–Goldberger–Low limit |
| `fwmm`, `twmm`, `pwmm` | energy from the Euler–Lagrange kinetic matrix |
| `ftmm`, `ttmm`, `ptmm` | torque from the Euler–Lagrange kinetic matrix |
| `fkmm`, `tkmm`, `pkmm` | norm of the kinetic energy matrix |
| `frmm`, `trmm`, `prmm` | norm of the kinetic torque matrix |
| `forb` | general-aspect-ratio torque with the action, frequencies and drive taken along guiding-center orbits |

### The orbit path (`forb`)

`forb` replaces the bounce average on a flux surface with a time average along guiding-center orbits labelled by their constants of motion ``(E, \mu, P_\phi)``, launched on the outboard midplane of each ψ node.
The orbits are integrated with the electrostatic potential built from ``\omega_E`` (`orbit_potential`, on by default), the distribution is a function of the energy and the orbit-averaged flux ``\bar\psi``, and the resonance operator and energy integral are those of `fgar`.
As the orbit width goes to zero it reproduces `fgar`.
It returns the torque and its ψ profile by launch surface, and its resolution is set by `orbit_nlambda` (pitch nodes, 128), `orbit_nenergy` (starting energy nodes per orbit class, 12), `orbit_energy_tol` (energy refinement tolerance, 1e-2) and `orbit_umax` (top of the energy range in ``\sqrt{E/T}``, 6.5).

An orbit that reaches the last surface of the ideal response ψ_lim is followed again in cylindrical coordinates in the equilibrium field to the wall, taken as the g-file limiter when it encloses the plasma and otherwise the `[Wall]` contour of the vacuum calculation (see [`orbit_wall`](@ref GeneralizedPerturbedEquilibrium.KineticForces.orbit_wall)).
The wall and the exterior path need no deck key.
Without a wall the orbit is lost at ψ_lim and carries no torque.
With a wall but a fixed-boundary response, an orbit that returns is kept with no drive outside ψ_lim.
With a wall and a free-boundary response, an orbit that returns is kept and driven outside ψ_lim by the perturbed field of the response and the coils (see [`exterior_drive`](@ref GeneralizedPerturbedEquilibrium.KineticForces.exterior_drive)), with these limits:

- the drive switches from the Lagrangian to the Eulerian form ``\mu\,\mathbf{b}\cdot\delta\mathbf{B} - Ze\,\mathbf{v}_{gc}\cdot\delta\mathbf{A} + Ze\,\delta\Phi`` on a switch surface just inside ψ_lim (`orbit_switch_surface`): ``2\times10^{-3}`` in ψ_N inside it (`ORBIT_SWITCH_MARGIN`), or, when a rational surface lies in that band, half way between the outermost such surface and ψ_lim, because the gauge function below has no single value across a regularized rational layer; the perturbed potential ``\delta\Phi`` is zero beyond the switch;
- the two forms differ by a total time derivative, which does not change the action at a resonance; outside the plasma its gauge function is blended between its values where the orbit leaves and returns, which changes the action away from a resonance;
- past ψ_N = 1 the density and temperature decay with a width equal to their edge gradient length, and ``\omega_E`` is held at its edge value;
- a single toroidal mode number.

Orbits that strike the wall are dropped from the torque and counted in `exterior_fraction`.
For a fast-ion source, [`first_orbit_loss`](@ref GeneralizedPerturbedEquilibrium.KineticForces.first_orbit_loss) counts the births on orbits that strike the wall and returns the torque of the return current that balances their loss, which does not depend on the applied field.

## Running it

From `examples/DIIID-like_ideal_example/gpec.toml`, after the `[PerturbedEquilibrium]` section (`examples/TJ_kinetic_NTV_example` is the same stage on an analytic equilibrium):

```toml
[KineticForces]
bounce_harmonic_max = 6          # bounce harmonics summed over ℓ = -max:max
electron = false                 # add the electron NTV to the ion species
nutype = "harmonic"              # collision operator: "zero", "small", "krook", "harmonic"
f0type = "maxwellian"            # distribution function: "maxwellian", "park", "cgl"
atol_pitch = 1e-9                # absolute tolerance of the pitch integration
axis_validity_suppression = true # suppress the near-axis terms where the model is not valid
```

To add the orbit path and the fusion alphas, set in the same section (the alphas need D and T entries in `ion_species`):

```toml
forb_flag = true                 # torque along guiding-center orbits
alpha = true                     # add the D-T fusion alphas
```

In a script the stage is one call on the perturbed equilibrium:

```julia
using GeneralizedPerturbedEquilibrium

kinetic = kinetic_torque(pe, KineticForcesControl(; bounce_harmonic_max=6, nutype="harmonic"))
```

The torque is three nested adaptive Gauss–Kronrod integrals, and each inner tolerance is derived from the outer one unless set: `rtol_psi` (1e-2, the primary knob; two significant figures match the model's validity), `rtol_pitch` (`psi_tolerance_margin × rtol_psi`) and `rtol_x` (`nested_tolerance_margin × rtol_pitch`).
Tightening `rtol_psi` tightens the whole ladder; tightening an inner level alone only multiplies evaluations.
The kinetic matrix build of a `kinetic = "KineticForces"` solve has no ψ quadrature and uses `rtol_pitch` (1e-3 when unset).

### Profile scaling

Seven factors on `KineticForcesControl` scale the kinetic inputs for sensitivity studies.
`density_factor`, `temperature_factor`, `ExB_rotation_factor` and `toroidal_rotation_factor` act on the profiles before any physics evaluation: the diamagnetic frequencies are formed from the unscaled profiles, ``\omega_E`` is rebuilt from the scaled total rotation ``\omega_\phi`` minus the scaled diamagnetic terms and then multiplied by `ExB_rotation_factor`, and the collision frequencies are recomputed from the scaled density and temperature.
`magnetic_drift_factor`, `collisionality_factor` and `divxi_factor` multiply the magnetic drift, the collisionality and ``\nabla\cdot\xi_\perp`` at evaluation time; use `collisionality_factor` to scale the collisionality alone.
The four profile factors are not supported together with a multi-ion `ion_species` list; the three evaluation-time factors are.

### Multi-ion runs

With several main-ion species the NTV is computed per species under one shared ``Z_\mathrm{eff}`` and summed over the main ions, the quasineutrality-closing impurity and, with `electron = true`, the electrons (`electron` always means in addition to the ions).
The sum is written to `KineticForces/<method>/` as in a single-ion run and each species to `KineticForces/PerSpecies/<label>/<method>/`, with labels `ion_z<z>_m<m>`, `impurity_z<z>_m<m>` and `electron`; the summed `total_torque` is the exact quadrature value, the summed profiles a linear interpolation onto the union grid.

### Regularization

`[PerturbedEquilibrium] regularization_width` multiplies ``\xi^{\psi\prime}`` and ``\xi^\alpha`` by ``Q^2/(Q^2 + w^2)`` with ``Q = m - nq`` before they drive the NTV integrand.
It exists because the ideal response diverges as ``1/Q`` at every rational surface, so the torque integral of an ideal solve does not converge; the self-consistent kinetic solve has no such singularity, since the finite torque moves the zeros of the kinetic coefficient off the real ``\psi`` axis ([Park and Logan (2017)](citations.md#KineticForces)).
The default is 0; set it, typically to 0.05, only for the torque of an ideal solve, and leave it at 0 for a kinetic run, where it would suppress a finite physical response.

## Outputs

| Dataset | Meaning | Units |
|---|---|---|
| `KineticForces/<method>/total_torque` | the NTV torque ``T_\phi`` on the plasma | N·m |
| `KineticForces/<method>/total_energy` | the kinetic energy ``\delta W_k = \operatorname{Im}(T)/(2n)`` | J |
| `KineticForces/<method>/n`, `psi_nsteps` | the toroidal mode number and the ψ quadrature count | |
| `KineticForces/<method>/dTdpsi`, `T` | the complex torque density and its cumulative integral in ψ, ``T = T_\phi + 2in\,\delta W_k`` | N·m |
| `KineticForces/<method>/dTdpsi_ell` | the torque density resolved by bounce harmonic on the `ell` scale | N·m |
| `KineticForces/forb/lost_fraction`, `core_fraction` | shares of the launch phase space on orbits that reach ψ_lim and on orbits that enter the axis region | |
| `KineticForces/forb/exterior_fraction` | of those, the shares that return, strike the wall or leave the ψ grid (with a wall), in columns (return, wall, box) | |
| `KineticForces/forb/exterior_psi_max`, `wall_strikes` | the farthest ψ_N a returning orbit reaches, and sampled strike points in columns (ψ_N of launch, R, Z, share of that surface's launch phase space) | m (R, Z) |
| `KineticForces/Orbits/` | the `orbit_diagnostic` orbits: class, bounce frequency, toroidal rate and orbit-averaged ψ | |
| `KineticForces/<method>/KineticMatrices/` | the kinetic energy and torque matrices of the matrix methods | |
| `KineticForces/PerSpecies/<label>/<method>/` | the same layout per species in a multi-ion run | |

The `TorqueResponse/` matrices of a kinetic forward solve, which refer the torque back to the applied field, are described on the [Perturbed Equilibrium](perturbed_equilibrium.md) page.

## API reference

```@autodocs
Modules = [GeneralizedPerturbedEquilibrium.KineticForces]
```
