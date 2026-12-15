# Stability

`ForceFreeStates` determines the ideal MHD stability of the equilibrium and produces the force-free states, the displacement fields that every later stage builds on.
It implements the direct Newcomb criterion of the Fortran DCON ([Glasser (2016)](citations.md#ForceFreeStates)): rather than solving an eigenvalue problem for the growth rate, it integrates the Euler–Lagrange equations of the perturbed potential energy across the plasma and reads stability from the solutions themselves.

## What it computes

For a toroidal mode number n, the perturbation is expanded in poloidal harmonics m over a window around the resonant range, and the displacement ``\xi(\psi)`` becomes a vector of harmonic amplitudes.
The ideal MHD potential energy ``\delta W[\xi]`` is a quadratic functional of ``\xi``, and its extrema satisfy a linear system of ODEs in ``\psi`` whose coefficients are singular at every rational surface q = m/n, where the resonant harmonic decouples from the field-line bending.
Integrating that system from the axis outward with the prescribed crossing of each rational surface gives the force-free states: the set of displacements that satisfy force balance everywhere inside the plasma for arbitrary boundary values.

Three results follow from them:

- **Fixed-boundary stability.** A zero of the determinant of the solution matrix between the axis and the edge means a displacement vanishing at the boundary with negative energy, so the plasma is unstable even with a perfectly conducting wall on its surface (the `crit` scan).
- **Free-boundary stability.** With `vac_flag = true`, the [Vacuum](vacuum.md) module supplies the vacuum energy of the `[Wall]` section (no wall when the section is absent), and the total energy ``W = W_\mathrm{plasma} + W_\mathrm{vacuum}`` on the control surface is a Hermitian matrix in the boundary harmonics. Its generalized eigenvalues with respect to the power norm are the free-boundary eigenmode energies; a negative least eigenvalue means an ideal external kink.
- **The tearing index Δ′.** Across each rational surface the solution has a large and a small asymptotic part. The Δ′ matrix of the outer region, assembled from the force-free states, gives the jump of the small solution driven by a unit tearing perturbation at each surface; it is the outer-region input of every resistive calculation ([Tearing](inner_layer.md), `[Match]`).

## Governing equations

Ideal stability is decided by the sign of the perturbed potential energy

```math
\delta W[\xi] = \int_0^{\psi_\mathrm{lim}} \mathcal{F}(\xi, \xi')\, d\psi ,
```

whose extrema over all admissible ``\xi`` satisfy a first-order system in the harmonic amplitudes ``U_1 = \xi`` and their conjugate momenta ``U_2`` (Glasser 2016, Eq. 24):

```math
\frac{d}{d\psi}\begin{pmatrix} U_1 \\ U_2 \end{pmatrix}
= \mathbf{L}(\psi)\begin{pmatrix} U_1 \\ U_2 \end{pmatrix},
```

where ``\mathbf{L}`` is built from the Fourier-space metric matrices ``\bar{F}``, ``\bar{K}`` and ``\bar{G}`` of the equilibrium and the resonance factor ``Q = \mathrm{diag}(m - nq)``.
The resonance factor vanishes at each rational surface, so the solutions there behave as ``|\psi - \psi_s|^{-1/2 \pm \sqrt{-D_I}}``, a large and a small solution governed by the Mercier index ``D_I``; GPEC assembles the right-hand side from reduced matrices that carry explicit ``(m - nq)`` factors rather than their inverses, the convention used on every page.
The Newcomb criterion states that the plasma is fixed-boundary stable if and only if the solution that is regular at the axis remains nonsingular across every rational surface and up to the edge.

The Riccati integrator works with the matrix ``S = U_1 U_2^{-1}`` ([Glasser, Kolemen and Glasser (2018)](citations.md#ForceFreeStates), Eq. 36), which obeys a quadratic matrix ODE and stays bounded where ``U_1`` and ``U_2`` grow exponentially, so that the rational surfaces can be crossed without the Gaussian reduction of the forward integration.
Its global boundary-value problem over all surfaces gives the Δ′ matrix of [Glasser and Kolemen (2018)](citations.md#Tearing), stored in the PEST-3 convention: the diagonal entry of each surface is its outer-region Δ′, positive when the outer region drives the tearing mode, and the off-diagonal entries couple the surfaces.

## Integrators

`[ForceFreeStates] integrator` selects the radial method; its numerical settings sit in a section of the same name.

- `"Riccati"` (the default; `[Riccati]`) splits the domain into independent chunks integrated in parallel, crosses each rational surface in its asymptotic basis and assembles the Δ′ matrix. It stores the solution at every solver step, like Forward, so its result carries ``\xi`` profiles and `plasma_response` accepts it.
- `"Forward"` (`[Forward]`) integrates the system directly in ``(U_1, U_2)`` with Gaussian reduction as the solutions grow, crossing each rational surface in its asymptotic basis as Riccati does. It returns dense displacement profiles, and is the only integrator that supports the kinetic solve.
- `"Galerkin"` (`[Galerkin]`) solves the outer region variationally on a finite-element basis, giving the resistive Δ′ matrix and the PEST-3 blocks, and with `vac_flag = true` the free-boundary energies; see [Galerkin Solver](galerkin.md).

`kinetic = "KineticForces"` replaces the ideal energy matrices by their drift-kinetic form, which needs `[Equilibrium] kinetic_file`; see [Kinetic Forces](kinetic_forces.md).

## Running it

From `examples/DIIID-like_ideal_example/gpec.toml` (abridged):

```toml
[ForceFreeStates]
nn = 1                   # toroidal mode number, or consecutive numbers as a list ([1, 2, 3])
vac_flag = true          # free-boundary energies with the [Wall] vacuum response
qlow = 1.02              # inner edge of the integration domain
qhigh = 1e3              # outer bound of qlim (see Integration domain)
delta_mlow = 8           # extra poloidal modes below the resonant range
delta_mhigh = 8          # extra poloidal modes above it
integrator = "Forward"   # "Riccati" is the default; [PerturbedEquilibrium] takes any of the three, and no [Wall]
truncate_at_rational_offset = true
rational_offset_fraction = 0.2

[Forward]
eulerlagrange_tolerance = 1e-10
save_interval = 1        # save every Nth ODE step; steps near rational surfaces are always saved
renorm_threshold = 1e6   # Gaussian reduction when the condition number of u₁ exceeds this
```

`examples/DIIID-like_riccati_deltaprime_example` sets `eulerlagrange_tolerance` and `save_interval` under `[Riccati]`; `renorm_threshold` belongs to `[Forward]` only.

The same solve from a script takes the deck keys as keywords of the problem and the integrator:

```julia
using GeneralizedPerturbedEquilibrium

eq  = PlasmaEquilibrium("examples/DIIID-like_ideal_example/TkMkr_D3Dlike_Hmode.geqdsk"; jac_type="hamada")
ffs = solve(eq, Riccati(; eulerlagrange_tolerance=1e-10); nn=1, delta_mlow=8, delta_mhigh=8, vac_flag=true, qlow=1.02)

real(ffs.free_boundary.et[1])                 # least free-boundary eigenmode energy: negative is unstable
for (s, sing) in enumerate(ffs.surfaces)
    println("q = $(sing.m[1])/$(sing.n[1]) at ψ_N = $(sing.psifac): Δ′ = $(real(ffs.delta_prime.freeboundary.Delta[s, s]))")
end
```

`main(["examples/DIIID-like_riccati_deltaprime_example"]).ffs` returns the same result from a deck.
The number of Julia threads is set at startup (`-t N` or `JULIA_NUM_THREADS`); the chunking never depends on it, so threads change the wall-clock time only.

## Outputs

| Dataset | Meaning |
|---|---|
| `ForceFreeStates/FreeBoundaryStability/W_plasma`, `W_vacuum`, `W_freeboundary` | plasma, vacuum and total energy matrices on the control surface, power-normalized (per unit ⟨\|ξ\|²⟩) |
| `ForceFreeStates/FreeBoundaryStability/eigenmode_energies` | generalized eigenvalues of ``W``, most unstable first; `eigenmode_plasma_energies` and `eigenmode_vacuum_energies` split each one |
| `ForceFreeStates/FreeBoundaryStability/W_freeboundary_eigenmodes` | the eigenvectors, unit power norm |
| `ForceFreeStates/FreeBoundaryStability/vacuum_eigenvalue` | least eigenvalue of the vacuum energy matrix |
| `ForceFreeStates/EdgeScan/` | `total_energy`, `plasma_energy`, `vacuum_energy` and `vacuum_eigenvalue` against `psi` and `q` as the control surface moves outward from `dW_edge_scan_start` |
| `ForceFreeStates/Solutions/ForwardIntegration/` | the forward integrator's `psi`, `q`, `xi_psi`, `xi_s`, `dxi_psidpsi` profiles and the `crit` scan whose zero crossings mark fixed-boundary instability |
| `ForceFreeStates/EulerLagrangeMatrices/` | the ``\bar{F}``, ``\bar{K}``, ``\bar{G}`` matrices on `psi`, written when `write_el_matrices = true` |
| `ForceFreeStates/LayerOverlap/` | the resistive-layer overlap scan, when `psilim_from_layer_overlap` is set (table below) |
| `SingularSurfaces/rational_psi`, `rational_q`, `rational_m`, `rational_n`, `dqdpsi` | the rational surfaces of the domain, core to edge |
| `SingularSurfaces/D_I`, `E`, `F`, `G`, `H`, `K`, `M` | the Mercier index and the Glasser–Greene–Johnson layer coefficients at each surface |
| `SingularSurfaces/alpha` | the Mercier exponent ``\alpha = \sqrt{-D_I}`` the solve's asymptotic series used at each surface; it approaches the value from `D_I` as `delta_mlow` and `delta_mhigh` are raised |
| `SingularSurfaces/ca_left`, `ca_right` | the asymptotic (large, small) coefficients on either side of each surface, from ideal crossings |
| `SingularSurfaces/Delta_prime_matrix` | the free-boundary Δ′ matrix in the PEST-3 convention, from `"Riccati"` or `"Galerkin"`, with `pest3_A`, `pest3_B`, `pest3_Gamma`; `Delta_prime_raw_freeboundary` is the side-major (left, right) matrix they are folded from. The same set with a `_fixedboundary` suffix is the Δ′ with a conformal wall on the plasma, `Delta_EF` the error-field response, and `edge_response` the edge momentum of each fixed-boundary big-solution column (what matching needs for the matched `W_plasma`) |
| `SingularSurfaces/Kinetic/` | the surfaces of a kinetic solve |

The energy matrices are power-normalized: the eigenmode energies are the generalized eigenvalues of the pencil ``W v = \lambda N v``, with ``N`` the surface-norm matrix ``\xi^\dagger N \xi = \langle|\xi|^2\rangle`` built from the Jacobian Fourier coefficients, so each is an energy per unit surface-averaged squared displacement rather than joules, and the spectrum is invariant to the working coordinate because ``W`` and ``N`` transform by the same congruence.
`Info/psilim` and `Info/qlim` record the outer edge of the integration domain.

## Integration domain

The integration runs from the axis (`qlow` sets the inner edge) to `psilim`, the flux of the target safety factor `qlim`.
`qlim` starts at `min(qmax, qhigh)`, with `qmax` the largest q on the equilibrium grid.
When `qlim` reaches `qmax`, the domain ends at `psihigh` and `qlim` is q there, which lies below `qmax` when q peaks inside the plasma.
With `truncate_at_rational_offset = true` (the default, for diverted equilibria where q diverges at the separatrix), `qlim` moves to `(m_last + rational_offset_fraction)/n`, a fixed fraction of a rational spacing past the last surface, stepped back by `1/n` until it no longer exceeds the bound it started from; a bound that falls on a rational, or less than `rational_offset_fraction/n` above one, therefore excludes that surface.
With `truncate_at_rational_offset = false` (limited or analytic equilibria with finite edge q), `qhigh` and `psihigh` set the domain directly.

### Resistive-layer overlap cap

Near the separatrix the rational surfaces crowd faster than their resistive layers narrow, and past the point where adjacent layers touch the matched-asymptotic treatment is not defined (the diverted-plasma response paper of Fitzpatrick (2025), listed under [Tearing](citations.md#Tearing)).
`psilim_from_layer_overlap = true` locates that point: each rational surface of each n in the run, including surfaces beyond the equilibrium grid placed on the logarithmic divergence of q at the X-points, gets a layer width from the kinetic profiles with the closures of `[SLAYER]` (a `SLAYERModel` in a script), and the domain is cut at the last surface before two adjacent layers overlap.
The cap needs kinetic profiles, acts before the `rational_offset_fraction` step, and can only narrow the domain; `examples/DIIID-like_truncation_example` exercises it.
The scan is written to `ForceFreeStates/LayerOverlap/`:

| Dataset | Contents |
|---|---|
| `psi`, `m`, `n`, `r_s` | scanned surfaces and their minor radius √(2ψ_t/B₀) |
| `delta_s_abs`, `width_delta_s` | Riccati layer thickness, in metres and as a Δψ width |
| `width_visco`, `width_dr` | visco-resistive and diffusive-resistive Δψ widths; `width_dr` sets the cut |
| `extrapolated` | 1 where the surface lies beyond the equilibrium grid |
| `psilim_overlap`, `first_overlap_index` | the cut, and the first surface whose layer overlaps its neighbour |
| `applied` | 1 when the cap was passed to the truncation |

The perpendicular diffusivities that set the layer widths are described with the SLAYER inputs on the [Tearing](inner_layer.md) page.

## Numerical notes

- The Riccati integrator splits the domain into chunks whose count is derived from the number of singular surfaces (`[Riccati] nchunks` overrides the target, `0` is automatic); every chunk integrates from its own start (the identity, or the asymptotic solutions of [Glasser and Kolemen (2018)](citations.md#Tearing) for the two chunks next to a rational surface), so the result is independent of the thread count.
- The chunk ending at each rational surface is integrated backward, from the surface inward, because the forward propagator is ill-conditioned there; the Δ′ boundary-value problem is assembled from products of the same propagators, matched midway between the surfaces.
- With `vac_flag = true` the solutions of that boundary-value problem are rebuilt on the stored grid from the same propagators and published as `ffs.basis`, the outer solutions a `[Match]` combines.
- Both integrators use the adaptive ninth-order `Vern9` solver at `eulerlagrange_tolerance`; the Riccati integrator reduces its state to ``(S, I)`` after every chunk, and Forward applies Gaussian reduction when the condition number of u₁ exceeds `renorm_threshold`.
- Both ODE integrators cross a rational surface in its asymptotic series: the solutions are expanded in the series on the near side, the one carrying the large solution ends there, and the nonresonant coefficients continue into the series on the far side (Glasser and Kolemen (2018), Eq. 36). Their energies therefore agree and do not depend on `singfac_min`, the distance at which the crossing is made. The default, 5e-4, keeps the crossing inside the radial-grid cell that holds the surface, where the series matches the splined equilibrium; much smaller values cost steps and lose accuracy in Δ′. Inside that distance the stored solution is filled in from the series, at `crossing_fill_points` log-spaced distances per side down to `crossing_fill_min`. Kinetic crossings still take a trapezoidal step and get no fill.

### Counting fixed-boundary modes

Two counts of the conjugate points (fixed-boundary modes fitting inside the ψ interval) come out of the forward integration.

- `nzero` is DCON's criterion: a sign change of the smallest-magnitude eigenvalue of W⁻¹ = U₁U₂⁻¹ between stored steps, confirmed at the interpolated zero. It is cheap and is what the `crit` scan in the output records, but it misses a crossing whenever a stiff harmonic holds a tiny eigenvalue of W⁻¹ near zero at every stored step, and it can report crossings where the frame has lost its Hermitian structure.
- `nzero_conj` is the Maslov index of the solution frame (Arnold 1967; Robbin & Salamon 1993), computed at every accepted step and exact for a Lagrangian frame. The Cayley transform Ψ = (U₁ − i s U₂)(U₁ + i s U₂)⁻¹ of the column-normalized frame is unitary when U₁†U₂ is Hermitian, has an eigenvalue −1 exactly where det U₁ = 0 (a conjugate point) and +1 where U₂ is singular (a pole of W⁻¹, harmless), and is invariant under U → U·T, so the Gaussian reductions do not disturb it. Each eigenphase is followed through its eigenvector from one step to the next and counts one conjugate point when its shortest arc crosses π. The phases are seeded one accepted step into each chunk, because at the axis start and after an ideal crossing U₁ has vanishing columns whose phases sit exactly at π and belong to the interval's end, not its interior; a step in which a phase rotates by more than π/4 is bisected on the integrator's dense output until the arcs are short, since an eigenvalue of W⁻¹ can pass zero within one step near a conjugate point. The scale s is set from the frame one step into the chunk and never changed within it: a change of s moves every phase but none through π, yet a large s squashes the phases toward π until a pole of W⁻¹ becomes indistinguishable from a zero crossing, so rescaling is not a substitute for bisection.

`nconj_flags` counts the steps where the count cannot be trusted: a rotation above π/2 after bisection, or a unitarity defect max||λ|−1| of Ψ above 1e-3, which means the integrated frame is no longer Lagrangian to working precision (the Solovev regression fixture shows this after its q = 2 crossing, where `nzero` also misfires). `maslov_defect` records the largest defect seen. The count costs two matrix inversions and one eigendecomposition per accepted step, roughly 10–15 % of a solve, so it is off by default; `growth_rate` switches it on for all of its solves and uses it, with the sign of the least free-boundary energy, as the number of modes faster than the trial γ, which is what makes its bracket monotone. Checked on the TJ analytic equilibrium at `qa = 2.9, p0 = 0.8`, where a fixed-boundary mode at γ² ≈ 1.2e8 is invisible to `nzero`: `nzero_conj` is 1 below that eigenvalue and 0 above, and the Morse index `nzero_conj` + (negative free-boundary eigenvalues) is non-increasing in γ² and continuous across the pole, as it must be.

### What the growth rate is, and how to resolve it

- **Model.** `growth_rate` keeps the perpendicular inertia only, as ELITE does ([Wilson (2002)](citations.md#ForceFreeStates)). Since the energy principle has already been minimized over the parallel displacement, this γ is the exact eigenvalue of ideal MHD with adiabatic index Γ = 0. For Γ = 5/3 it is an upper bound: compressibility adds to δW and parallel motion adds to the kinetic energy, so the true rate is lower, and the two share only the marginal point γ = 0.
- **Root search.** At each trial γ² the inertia enters the force-balance equations as a kinetic source scaled by γ². The number of modes growing faster than γ is the index of δW + γ²K with a free end point: the conjugate points of the solve (counted exactly, see below) plus its negative free-boundary energy eigenvalues. This extends the σ-stability principle of [Goedbloed and Sakanaka (1974)](citations.md#ForceFreeStates), who proved the oscillation theorem behind it for a diffuse linear pinch with one harmonic; for coupled harmonics with a free boundary the count is checked numerically here, not taken from a published proof. It needs K positive definite on the perpendicular displacement. The count is non-increasing in γ², so `growth_rate` brackets the fastest root by decades on it, bisects on it past any fixed-boundary mode inside the bracket, and finishes with a safeguarded secant iteration on the least free-boundary energy until the bracket is narrower than `rtol` in γ². The sign of that energy alone is not enough: just below a fixed-boundary mode it can be positive while a faster mode exists. `history` stores both terms of the count at every evaluated γ², the result carries the final bracket, and `below_floor` marks an unstable plasma whose root lies below `gamma_sq_min`.
- **Poloidal angle.** γ does not depend on `jac_type`, although the inertia bands do; on the TJ analytic kink fixture the four built-in angles agree to 4e-5 in γ². The radial resolution needed does depend on it. For high-n edge modes on a diverted equilibrium, `"pest"` needs several times more ψ knots than `"hamada"`, more than the automatic grid will supply, and an under-resolved grid has moved γ by 10–15 % at n = 10–20. Use `"hamada"` there, and treat the automatic grid's warning that it is capped as a statement that γ is not converged.
- **Harmonics.** Peeling–ballooning modes at n ≥ 10 need `mtheta` and `mtheta_vacuum` of 512–1024; γ² then changes by less than 0.1 % between `delta_mhigh` 8 and 32 in `"hamada"`.

### Diamagnetic stabilization thresholds

`growth_rate` returns the ideal-MHD γ and the peak ion diamagnetic frequency `omega_star_pi` (the maximum of |ω_*pi| over the integration domain, at the mode's n). It applies no stability threshold. Pedestal models call a peeling–ballooning mode unstable only when γ exceeds half of an effective diamagnetic frequency, and the choice of that frequency moves the stability boundary, so every boundary quoted from these numbers must name the convention it used.

| Convention | Unstable when | Ratio in terms of the outputs |
|:--|:--|:--|
| Ideal | γ > 0 | none |
| EPED1 ([Snyder (2009)](citations.md#ForceFreeStates)) | γ > ω_eff/2 with ω_eff half the pedestal maximum of ω_*pi, so ω_eff ∝ n | R₁ = `gamma / (omega_star_pi/4)` > 1 |
| EPED1.6 ([Snyder (2011)](citations.md#ForceFreeStates)) | γ > ω_eff/2 with ω_eff from a two-segment fit to two-fluid calculations: ∝ n up to n_crit, a weaker slope above | R₁.₆ = R₁/√2 for n ≤ n_crit, and R₁/(√2 (n_crit/n + 0.168 (n − n_crit)/n)) above; unstable when > 1 |

R₁ is the quantity ELITE prints as γ/(ω_*pi,max/4). The EPED1.6 row is written in the form used by the stability-map post-processing of the OMFIT ELITE module, which defaults to n_crit = 6 and is what the conventional pedestal stability diagrams (pressure gradient α against edge current, contour at 1, maximum over n) show.

The motivation for the second fit is that ω_*pi varies strongly across a pedestal while a high-n mode is radially narrow, so the frequency the mode feels grows more slowly than n; a threshold linear in n over-stabilizes high n.

Points to keep in view when using either ratio:

- The two ratios are equal at n ≈ 1.54 n_crit (n ≈ 9 for n_crit = 6). Below that the EPED1.6 form is the more stable one, by √2 at n ≤ n_crit; above it the less stable, by a factor 1.92 at n = 25 and 2.64 at n = 50. The boundary of a map taken as the maximum over n therefore moves, and so does the most-unstable n.
- With the EPED1.6 form the maximum over n is often set by the highest n computed, so the n range is part of the result.
- n_crit is a model parameter, not a constant: the value 6 is a default, and a published DIII-D analysis scales it with the edge safety factor (n_crit ≈ 21.7/q at the peak pressure gradient).
- The factor √2 and the slope 0.168 are quoted from that post-processing; check them against the fit in [Snyder (2011)](citations.md#ForceFreeStates) before relying on them outside a like-for-like comparison.
- `omega_star_pi` comes from the attached kinetic profiles with n_i ∝ n_e and Z_i = 1, and its peak is taken over `[psilow, psilim]`; a truncated domain can cut off part of the pedestal gradient.
- A comparison of two codes is independent of the convention as long as both growth rates go through the same one; the boundary location is not.

Local stability (Mercier, resistive interchange and ballooning) is a separate stage on the same equilibrium; see [Local Stability](ballooning.md).

## API reference

The Galerkin solver's functions are documented on the [Galerkin Solver](galerkin.md) page.

```@autodocs
Modules = [GeneralizedPerturbedEquilibrium.ForceFreeStates]
Pages = ["ForceFreeStates.jl", "CoreTypes.jl", "Surfaces/Types.jl", "Riccati/Types.jl", "Matching/DeltaPrime.jl", "Result.jl", "Surfaces/ResistEval.jl", "Matching/ResonantMatch.jl", "Matching/MatchProblem.jl", "EulerLagrange.jl", "Surfaces/Finding.jl", "Surfaces/Asymptotics.jl", "Surfaces/Crossing.jl", "Fourfit.jl", "Kinetic.jl", "Inertia.jl", "FixedKineticMatrices.jl", "FixedBoundaryStability.jl", "Utils.jl", "Free.jl", "Riccati/Propagators.jl", "Riccati/Crossings.jl", "Riccati/DeltaPrimeBVP.jl", "Riccati/OuterBasis.jl", "Riccati/Driver.jl"]
```
