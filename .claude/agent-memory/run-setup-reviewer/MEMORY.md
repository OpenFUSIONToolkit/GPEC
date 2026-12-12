# run-setup-reviewer: pitfalls

Each entry is a setup mistake that produced a plausible-looking wrong answer, with where the code explains it.
Add one entry per lesson in a small PR, device-free and without anyone's data. Re-check the cited lines when the code moves.

## Julia decks

- **A fixed grid turns off resonance-aware gridding.** The two-pass ψ grid, which refines on profile and kinetic-profile curvature,
  brackets rational surfaces and pins kinetic-resonance surfaces, runs only with `grid_type = "auto"`, `mpsi = 0` and
  `psi_accuracy > 0` (`src/Equilibrium/Grid/GridRefinement.jl`, `wants_two_pass`; `src/ForceFreeStates/ForceBalance.jl`,
  `maybe_reform_equilibrium`). Copying `grid_type` and `mpsi` from a Fortran `equil.in` disables it silently, and an mpsi convergence
  test inside the fixed-grid family does not test it. Leave both at their defaults unless there is a stated reason.
- **Do not port PENTRC tolerances.** `[KineticForces]` uses a nested ladder, ψ ⊃ pitch ⊃ energy, derived from `rtol_psi`
  (`src/KineticForces/KineticForcesStructs.jl`, `KineticForcesControl` docstring). PENTRC's `atol_xlmda`, `rtol_xlmda` and `atol_psi`
  do not map onto it. Keep the defaults and test convergence by tightening `rtol_psi`.
- **`axis_validity_suppression` defaults to true** for a reason: the zero-orbit-width kernel is invalid near the axis. Turning it off
  to match Fortran adds unphysical core terms (usually small, but say so when it is done).
- **`bounce_harmonic_max` defaults to 1.** NTV in the low-collisionality regimes can need more bounce harmonics; check convergence in ℓ
  rather than copying a number from another code.
- **Species in the response and in the torque.** `[KineticForces] electron` defaults to false. When the kinetic response includes
  electrons, either include them in the torque or state that the torque is ions only.
- **`mtheta` defaults to 512.** Lowering it to a Fortran value is a numerics change, not a physics choice.

## Decks translated from Fortran, and Fortran runs under review

- **An unrecognized `jac_out` string is silently accepted.** In Fortran GPEC (v1.6.1, `gpec/gpec.f` `SELECT CASE(jac_out)`), a value that
  matches no case (for example `"PENT"`) leaves the output powers unset (zero, i.e. Hamada), and because `jac_out /= jac_type` every output,
  including `gpec_xclebsch`, is transformed (`gpec/gpeq.f`, `gpeq_bcoordsout`). PENTRC then reads it with whatever `jac_in` its namelist
  says and does no transform if that equals the working coordinates (`pentrc/inputs.f90`, `read_peq`). The torque kernel sees the wrong
  poloidal spectrum. The written ξ^ψ′ column is also the PEST derivative relabelled, so it no longer matches its own ξ^ψ. Check that GPEC's
  `jac_out`/`tmag_out`/`jsurf_out` and PENTRC's `jac_in`/`tmag_in`/`jsurf_in` name the same system, spelled as the code expects.
- **`force_xialpha` is not a test of a kinetic response.** It rebuilds ξ^α from ξ^ψ and ξ^ψ′ with the *ideal* A, B, C matrices
  (`pentrc/inputs.f90`, `read_peq`, Park & Logan PoP 2017 Eq. 21). On a kinetic response it changes the physics as well as any file error.
- **Fortran `reg_flag` defaults to true** and multiplies ξ^ψ′ and ξ^α, but not ξ^ψ, by (m−nq)²/((m−nq)²+reg_spot²) (`gpec/gpeq.f`, `gpeq_sol`).
  On a kinetic response the resonant harmonics are finite, so this is an artificial and internally inconsistent filter near every rational.
- **DCON `electron_flag` and PENTRC `electron`** are set separately; a response with electrons and a torque without them is common.
- **DCON `euler_stride` > 1** coarsens the radial grid of every GPEC profile output, including the displacement file PENTRC reads.

## Cross-checks that catch setup errors

- **Two outputs of one run should agree.** A Fortran GPEC kinetic run reports its own toroidal torque (`gpec_control_fun`, `gpec_dw_profile`).
  If PENTRC on the same run's displacement file gives a very different number, suspect the file handoff before the physics.
- **At low β, ∇·ξ⊥/(δB_L/B) ≈ −2 mode by mode** (∇·ξ⊥ + 2κ·ξ⊥ ≈ 0). Julia's `KineticForces` inputs satisfy it to a few percent. A corrupted
  displacement handoff shows up as a large scatter in this ratio long before it shows up in the torque.
- **Reproducing a number is not validating a setup.** It separates "the setup" from "the code"; it never shows the setup is right.
