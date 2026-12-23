# run-setup-reviewer: pitfalls

Each entry is a setup mistake that produced a plausible-looking wrong answer, with where the code explains it.
Add one entry per lesson in a small PR, device-free and without anyone's data. Re-check the cited lines when the code moves.

## Truncation and harmonic range (check on every run)

- **Edge truncation is the most common source of a wrong answer.** Best practice: `psihigh` as far out as the equilibrium is resolved,
  `truncate_at_rational_offset = false`, `truncate_at_dW_peak = true`, with `dW_edge_scan_start` in the pedestal foot. The edge must land in
  the foot, past the bootstrap-current peak and steep p′; an edge inside the pedestal cuts away plasma. Too-high `psihigh` shows as ragged
  surfaces and an edge-scan δW(ψ) that jumps or moves with the grid; pull it back. An edge past
  the δW peak inflates the response. A case unstable or marginal at its edge gives a meaningless or untrustworthy perturbed equilibrium.
  Always read `FreeBoundaryStability/eigenmode_energies` and the `EdgeScan` energies, and quote the spread over a few edges in the foot.
- **Core truncation is set by `qlow`**: code default 0, shipped examples 1.02 (exclude the q < 1 core, whose 1/1 kink sawteeth remove).
  It can cut a large volume and is often unnecessary for n > 1 or q₀ well above 1. Report what it excludes and test a lower value when the
  result has weight near the cut.
- **Too few poloidal harmonics, especially negative ones.** `delta_mlow = delta_mhigh = 0` gives m = −4 … n·q_max (`delta_mhigh` is
  doubled internally). Stability is usually fine with that; forcing from real coils needs many negative m, so perturbed-equilibrium runs
  often need a large `delta_mlow`, and higher n needs both widened. Check the applied, total and plasma-response spectra are small at
  both ends of the range before trusting the result.
- **GPEC's edge q will differ from a g-file's, even for a good reconstruction.** The file's q table is coarse near the separatrix and often
  ends with a finite slope where the true q diverges. GPEC recomputes q by field-line integration on a grid packed toward the separatrix,
  so the two part ways near the edge by design. That difference is expected, not a sign of a bad equilibrium or a bad run. Trust GPEC's q
  there; a rational surface that appears only in GPEC's q near the edge is real.

## Deck settings

- **A fixed grid turns off resonance-aware gridding.** The two-pass ψ grid, which refines on profile and kinetic-profile curvature,
  brackets rational surfaces and pins kinetic-resonance surfaces, runs only with `grid_type = "auto"`, `mpsi = 0` and
  `psi_accuracy > 0` (`src/Equilibrium/Grid/GridRefinement.jl`, `wants_two_pass`; `src/ForceFreeStates/ForceBalance.jl`,
  `maybe_reform_equilibrium`). Setting `grid_type` or `mpsi` by hand disables it silently, and an mpsi convergence test inside the fixed-grid
  family does not test it. When the run logs that the refined equilibrium "implies" many more knots than it used, tighten `psi_accuracy`
  and check the result moves less than you need. Leave both at their defaults unless there is a stated reason.
- **Leave the KineticForces tolerance ladder alone.** `[KineticForces]` nests ψ ⊃ pitch ⊃ energy tolerances, each derived from `rtol_psi`
  (`src/KineticForces/KineticForcesStructs.jl`, `KineticForcesControl` docstring). Setting inner tolerances by hand breaks the margins.
  Keep the defaults and test convergence by tightening `rtol_psi`.
- **`axis_validity_suppression` defaults to true** for a reason: the zero-orbit-width kernel is invalid near the axis. Turning it off
  adds unphysical core terms (usually small, but say so when it is done).
- **`bounce_harmonic_max` defaults to 1.** NTV in the low-collisionality regimes can need more bounce harmonics; check convergence in ℓ
  rather than copying a number from another study.
- **Species in the response and in the torque.** `[KineticForces] electron` defaults to false. When the kinetic response includes
  electrons, either include them in the torque or state that the torque is ions only.
- **`mtheta` defaults to 512.** Lowering it is a numerics change, not a physics choice.
- **A kinetic torque near an edge stability limit rises as the edge δW falls.** When the total δW at the chosen edge is small, the torque depends on the
  edge truncation and on the grid resolution near the separatrix. Check the `ForceFreeStates/EdgeScan` δW at the edge used, and show the
  result's sensitivity to `psihigh` and grid accuracy before quoting a number.

## Cross-checks that catch setup errors

- **Reproducing a number is not validating a setup.** It separates "the setup" from "the code"; it never shows the setup is right.
