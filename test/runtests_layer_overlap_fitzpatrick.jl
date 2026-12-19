# External-reference check of the diffusive-resistive layer width against a published
# result: Fitzpatrick, Nucl. Fusion 2025 (doi 10.1088/1741-4326/ae4fdd), Sect. 5.8-5.9.
#
# The paper reports that for its model JET equilibrium the resistive layers of adjacent
# rational surfaces first overlap at Psi = 0.9985 for n = 1 (its Fig. 9) and Psi = 0.9952
# for n = 4 (its Fig. 10). This rebuilds that equilibrium from the paper's own definitions
# and drives GPEC's `delta_dr` through `slayer_parameters`, so the width formula and the
# tau_R / tau_A / d_beta chain feeding it are checked against a number in print rather than
# against GPEC's own history.
@testset "Layer overlap vs Fitzpatrick (2025) JET model" begin
    using GeneralizedPerturbedEquilibrium.InnerLayer.SLAYER: slayer_parameters,
        slayer_layer_thickness, slayer_algebraic_widths, SpitzerHarmModel
    using QuadGK: quadgk
    using Roots: find_zero, Bisection

    # Sect. 5.8 parameters.
    B0, R0, A_MIN = 3.45, 2.96, 1.25
    ZEFF, MNUM, CHI = 10.0, 2.0, 1.0
    Q0, Q95, Q105 = 1.01, 3.5, 4.0

    # Model safety factor, Eqs. (32)-(35). alpha- depends on rhat95, which depends on the
    # profile through Eq. (36), so the pair is solved self-consistently.
    q_in(r, am) = Q0 - am * log(1 - r^2)
    q_out(r, ap) = -ap * log(r^2 - 1)
    q_any(r, am, ap) = r < 1 ? q_in(r, am) : q_out(r, ap)
    psi_raw(r, am, ap) = quadgk(x -> x / q_any(x, am, ap), 0.0, r; rtol=1e-11)[1]

    am, ap = 1.0, 1.0
    fp_converged = false
    for _ in 1:200
        psi_sep = psi_raw(1.0 - 1e-12, am, ap)
        r95 = find_zero(r -> psi_raw(r, am, ap) / psi_sep - 0.95, (0.5, 1 - 1e-9), Bisection())
        f105(r) = (psi_sep + quadgk(x -> x / q_out(x, ap), 1 + 1e-12, r; rtol=1e-10)[1]) / psi_sep - 1.05
        hi = 1.0 + 1e-9
        while hi < 1.40 && f105(hi) < 0     # q_out turns negative past r = sqrt(2)
            hi += 0.005
        end
        hi < 1.40 || error("Fitzpatrick JET model: failed to bracket the Psi = 1.05 surface before q_out degenerates")
        r105 = find_zero(f105, (1 + 1e-9, hi), Bisection())
        am_new = -(Q95 - Q0) / log(1 - r95^2)
        ap_new = -Q105 / log(r105^2 - 1)
        fp_converged = abs(am_new - am) < 1e-12 && abs(ap_new - ap) < 1e-12
        am, ap = am_new, ap_new
        fp_converged && break
    end
    fp_converged || error("Fitzpatrick JET model: the alpha-/alpha+ fixed point did not converge in 200 iterations")
    psi_sep = psi_raw(1.0 - 1e-12, am, ap)
    q_of(r) = q_any(r, am, ap)
    Psi_of(r) = r < 1 ? psi_raw(r, am, ap) / psi_sep :
                (psi_sep + quadgk(x -> x / q_out(x, ap), 1 + 1e-12, r; rtol=1e-10)[1]) / psi_sep
    dq_dr(r) = r < 1 ? am * 2r / (1 - r^2) : -ap * 2r / (r^2 - 1)
    s_of(r) = r * dq_dr(r) / q_of(r)

    # mtanh edge profiles read off the paper's Fig. 8, anchored at Psi = 0.96 and at the
    # separatrix (Sect. 5.9 states Te ~ 100 eV there).
    function make_tanh(f096, f100, f_ped, f_sol)
        a = (f_ped - f_sol) / 2
        x1 = atanh(clamp(1 - (f096 - f_sol) / a, -0.999, 0.999))
        x2 = atanh(clamp(1 - (f100 - f_sol) / a, -0.999, 0.999))
        d = 0.04 / (x2 - x1)
        p0 = 0.96 - x1 * d
        return P -> f_sol + a * (1 - tanh((P - p0) / d))
    end
    te_of = make_tanh(400.0, 100.0, 600.0, 20.0)
    ne_of = make_tanh(3.5e19, 1.2e19, 5.0e19, 3.0e18)

    # Width in units of rhat, through the shipped code path. Eq. (100) is algebraic, so this takes
    # the no-ODE path; the two are asserted equal once below.
    function params_at(r, n)
        P = Psi_of(r)
        te = te_of(P)
        ne = ne_of(P)
        p = slayer_parameters(; P_perp_model=:chi_perp_e, n_e=ne, t_e=te, t_i=te,
            omega_e=1.0e4, omega_i=5.0e3,
            qval=q_of(r), sval_r=s_of(r), bt=B0,
            rs=r * A_MIN, R0=R0, mu_i=MNUM, zeff=ZEFF,
            chi_perp_e=CHI, chi_tor=CHI, m=1, n=n,
            resistivity_model=SpitzerHarmModel(), lnLambda_form=:nrl)
        return p
    end
    width_hat(r, n) = slayer_algebraic_widths(params_at(r, n)).delta_dr / A_MIN

    # The scan's criterion channel must be exactly what the full width routine reports, so the
    # no-ODE path cannot drift from it.
    let p = params_at(0.9, 1)
        @test slayer_algebraic_widths(p).delta_dr == slayer_layer_thickness(p).delta_dr
        @test slayer_algebraic_widths(p).delta_visco == slayer_layer_thickness(p).delta_visco
    end

    function surfaces(n; rmin=0.90, rmax=1.35)
        out = Tuple{Int,Float64}[]
        for m in 1:400
            qt = m / n
            qt < q_of(rmin) && continue
            r = if qt < q_of(1 - 1e-13)
                find_zero(x -> q_of(x) - qt, (rmin, 1 - 1e-13), Bisection())
            elseif qt > q_of(1 + 1e-13) && qt < q_of(rmax)
                find_zero(x -> q_of(x) - qt, (1 + 1e-13, rmax), Bisection())
            else
                nothing
            end
            r === nothing || push!(out, (m, r))
        end
        sort!(out; by=t -> t[2])
        return out
    end

    # Inner boundary of the overlap region: the first surface whose layer runs into its
    # inner neighbour, reported at that neighbour's location.
    function overlap_psi(n)
        S = surfaces(n)
        for k in 2:length(S)
            gap = S[k][2] - S[k-1][2]
            (width_hat(S[k-1][2], n) + width_hat(S[k][2], n)) / 2 >= gap && return Psi_of(S[k-1][2])
        end
        return nothing
    end

    # The self-consistent profile must reproduce the paper's own inputs before the widths
    # mean anything.
    @test isapprox(q_of(0.0), Q0; atol=1e-10)
    @test am > 0 && ap > 0

    psi1 = overlap_psi(1)
    @test psi1 !== nothing
    psi1 === nothing || @info "Fitzpatrick 2025 overlap, n = 1" psi = psi1 paper = 0.9985 deviation = abs(psi1 - 0.9985) atol = 1e-4
    # Paper: Psi = 0.9985 (n = 1); measured deviation 1.1e-5. The bound covers the pedestal read
    # off Fig. 8 and the resistivity closure (Spitzer-Harm here against the paper's Eqs. 70-72),
    # and still leaves ~9x margin. Pure quadrature and root-finding, no BLAS, so platform spread
    # sits far below this.
    @test isapprox(psi1, 0.9985; atol=1e-4)

    psi4 = overlap_psi(4)
    @test psi4 !== nothing
    psi4 === nothing || @info "Fitzpatrick 2025 overlap, n = 4" psi = psi4 paper = 0.9952 deviation = abs(psi4 - 0.9952) atol = 1e-3
    # Paper: Psi = 0.9952 (n = 4); measured deviation 2.3e-4. Looser than n = 1 because these
    # surfaces sit further in, where the digitised pedestal shape matters more.
    @test isapprox(psi4, 0.9952; atol=1e-3)
    # The overlap region must move inward with n, which is the paper's reported scaling.
    @test psi4 < psi1
end

# Wiring of the overlap cap into the integration domain. The scan itself is checked against the
# paper above; this checks that the cap reaches `sing_lim!` and behaves as an upper bound.
@testset "Layer-overlap cap wiring" begin
    using GeneralizedPerturbedEquilibrium.ForceFreeStates: sing_lim!, ForceFreeStatesInternal,
        ForceFreeStatesControl
    using GeneralizedPerturbedEquilibrium
    using GeneralizedPerturbedEquilibrium.Equilibrium
    using TOML

    dir_path = joinpath(dirname(@__DIR__), "examples", "Solovev_ideal_example")
    inputs = TOML.parsefile(joinpath(dir_path, "gpec.toml"))
    equil = Equilibrium.PlasmaEquilibrium(
        GeneralizedPerturbedEquilibrium.equilibrium_config(inputs, dir_path),
        GeneralizedPerturbedEquilibrium.analytic_config(inputs))

    _fresh() = (i = ForceFreeStatesInternal(); i.nlow = 1; i.nhigh = 1; i)
    ctrl = ForceFreeStatesControl(; truncate_at_rational_offset=false, qhigh=1e3)

    # Baseline: no cap.
    base = _fresh()
    sing_lim!(base, ctrl, equil)

    # A cap inside the domain must pull qlim down and move psilim inward.
    inside = _fresh()
    cap = 0.5 * (equil.profiles.xs[1] + base.psilim)
    sing_lim!(inside, ctrl, equil; psilim_cap=cap)
    @test inside.qlim < base.qlim
    @test inside.psilim < base.psilim
    @test isapprox(inside.psilim, cap; rtol=1e-6)

    # A cap beyond psihigh is inert by construction -- the bound never widens the domain.
    beyond = _fresh()
    sing_lim!(beyond, ctrl, equil; psilim_cap=base.psilim + 1e-3)
    @test beyond.qlim == base.qlim
    @test beyond.psilim == base.psilim

    # nothing is the same as not passing it at all.
    none = _fresh()
    sing_lim!(none, ctrl, equil; psilim_cap=nothing)
    @test none.qlim == base.qlim

    # The rational-offset rule returns its own output unchanged, so the second pass of the automatic edge, which is
    # capped at the first pass's qlim, ends on the same rational surface.
    offset_ctrl = ForceFreeStatesControl(; truncate_at_rational_offset=true, rational_offset_fraction=0.2, qhigh=floor(base.qlim) + 1e-9)
    first_pass = _fresh()
    sing_lim!(first_pass, offset_ctrl, equil)
    @test first_pass.qlim == floor(base.qlim) - 1 + 0.2
    second_pass = _fresh()
    second_pass.qlim_cap = first_pass.qlim
    sing_lim!(second_pass, offset_ctrl, equil)
    @test second_pass.qlim == first_pass.qlim
    @test none.psilim == base.psilim

    # A limited plasma's domain ends at its boundary: the rational-offset rule is skipped.
    to_boundary = _fresh()
    to_boundary.domain_to_boundary = true
    sing_lim!(to_boundary, ForceFreeStatesControl(; truncate_at_rational_offset=true, qhigh=1e3), equil)
    @test to_boundary.psilim == base.psilim && to_boundary.qlim == base.qlim

    # The shear step across the last knot intervals is the knot spacing over the distance to the separatrix.
    FFS = GeneralizedPerturbedEquilibrium.ForceFreeStates
    log_q(spacing) = (; xs=1 .- 1e-3 .* (1 - spacing) .^ (0:20), q_deriv=(x; hint = nothing) -> 1 / (1 - x))
    @test FFS.edge_shear_step(log_q(0.02), 1 - 1e-3 * 0.98^20) ≈ 0.02 / 0.98 rtol = 1e-6
    @test FFS.edge_shear_step(log_q(0.02), 1 - 1e-3 * 0.98^20) < FFS.EDGE_SHEAR_STEP_MAX < FFS.edge_shear_step(log_q(0.2), 1 - 1e-3 * 0.8^20)
    @test FFS.edge_shear_step(equil.profiles, base.psilim) < FFS.EDGE_SHEAR_STEP_MAX

    # With rational_offset_fraction on, the (last rational + rational_offset_fraction)/n offset must never step past qhigh or the cap.
    ctrl_dm = ForceFreeStatesControl(; truncate_at_rational_offset=true, rational_offset_fraction=0.2, qhigh=1e3)
    dm_base = _fresh()
    sing_lim!(dm_base, ctrl_dm, equil)
    N = floor(Int, equil.params.qmax - 0.15)
    @test N >= 2
    for qh in (Float64(N), N + 0.1)
        c = ForceFreeStatesControl(; truncate_at_rational_offset=true, rational_offset_fraction=0.2, qhigh=qh)
        i = _fresh()
        sing_lim!(i, c, equil)
        @test i.qlim ≈ N - 1 + 0.2
        @test i.qlim <= qh
    end

    # No rational surface far enough below the bound leaves nothing to truncate at: a clear error, not a failed root find.
    # The offset puts the last rational's truncation point above qhigh and the one before it below q_min.
    qmin = equil.params.qmin
    c_none = ForceFreeStatesControl(; truncate_at_rational_offset=true, rational_offset_fraction=mod(qmin, 1) + 0.04,
        qhigh=qmin + 0.02)
    @test_throws r"lies below q_min" sing_lim!(_fresh(), c_none, equil)
    # Without truncation, a qhigh below q_min fails the same way.
    @test_throws r"lies below q_min" sing_lim!(_fresh(), ForceFreeStatesControl(; truncate_at_rational_offset=false, qhigh=qmin - 0.1), equil)

    # A cap placed exactly on a rational must exclude it on either side of the float knife-edge.
    q_of = equil.profiles.q_spline
    lo, hi = equil.profiles.xs[1], equil.params.psihigh_resolved
    for _ in 1:200
        mid = 0.5 * (lo + hi)
        q_of(mid) < N ? (lo = mid) : (hi = mid)
    end
    psi_N = 0.5 * (lo + hi)
    for cap_k in (prevfloat(psi_N, 1000), psi_N, nextfloat(psi_N, 1000))
        i = _fresh()
        sing_lim!(i, ctrl_dm, equil; psilim_cap=cap_k)
        @test i.qlim ≈ N - 1 + 0.2
        @test i.psilim <= cap_k
    end
    @test dm_base.qlim > N - 1 + 0.2

    # Without the single-n rule (several n here), a cap on a rational surface still ends the domain off it.
    multi_n = ForceFreeStatesInternal(; nlow=1, nhigh=2)
    sing_lim!(multi_n, ForceFreeStatesControl(; truncate_at_rational_offset=false, rational_offset_fraction=0.2, qhigh=1e3), equil; psilim_cap=psi_N)
    @test multi_n.qlim ≈ N - 0.5 + 0.2 * 0.5

    # The control flag exists and is opt-in.
    @test ForceFreeStatesControl().psilim_from_layer_overlap == false

    # The scan sees the run's own plasma, the equilibrium's kinetic data, through the [SLAYER] closures.
    trunc_dir = joinpath(dirname(@__DIR__), "examples", "DIIID-like_truncation_example")
    trunc_deck = TOML.parsefile(joinpath(trunc_dir, "gpec.toml"))
    kin = Equilibrium.read_kinetic_file(joinpath(trunc_dir, trunc_deck["Equilibrium"]["kinetic_file"]))
    model = GeneralizedPerturbedEquilibrium.slayer_model(trunc_deck)
    @test model.P_perp_model === :chi_perp_e
    # theta_sample only matters for the :midplane label; the flux label the layers use ignores it, so a nonzero value warns.
    @test (@test_logs (:warn, r"theta_sample") match_mode = :any SLAYERModel(; theta_sample=0.3)).theta_sample == 0.3
    scan(data, ns=1:1; m=model) = (attach_kinetic_profiles!(equil, data); GeneralizedPerturbedEquilibrium.Tearing.layer_overlap_scan(equil, m, ns))
    widths(; kwargs...) = scan(KineticProfileData(kin; kwargs...)).width_dr
    w_ref = widths()
    @test !isempty(w_ref) && all(isfinite, w_ref)
    for over in ((; impurity_charge=10), (; resistivity_model=:spitzer), (; lnLambda_form=:sauter))
        @test all(.!isapprox.(widths(; over...), w_ref; rtol=1e-3))
    end
    # Ion mass cancels between the Lundquist number and the ion sound radius in Eq. (100) when the main ions and the
    # impurity scale together, so halving both leaves the width unchanged; zeff_default is only a fallback, inert while
    # the file carries n_i.
    for over in ((; ion_species=[IonSpecies(; z=1, m=1, fraction=1.0)], impurity_mass=6), (; zeff_default=3.0))
        @test all(isapprox.(widths(; over...), w_ref; rtol=1e-10))
    end

    # Z_eff(ψ): the file's profile wins, else Z_imp − (n_i/n_e)(Z_imp − 1), else nothing (the zeff_default fallback).
    layer_view(data) = GeneralizedPerturbedEquilibrium.InnerLayer.SLAYER._slayer_profiles(data, model)
    j = length(kin.psi) ÷ 2
    closure = layer_view(KineticProfileData(kin))
    @test closure.zeff_source === :closure
    @test closure.zeff(kin.psi[j]) ≈ 6.0 - kin.n_i[j] / kin.n_e[j] * 5.0
    @test layer_view(KineticProfileData(kin; impurity_charge=10)).zeff(kin.psi[j]) ≈ 10.0 - kin.n_i[j] / kin.n_e[j] * 9.0
    own = layer_view(KineticProfileData(kin; impurity_charge=10, zeff=fill(3.2, length(kin.psi))))
    @test own.zeff_source === :file && own.zeff(kin.psi[j]) ≈ 3.2
    no_ni = layer_view(KineticProfileData(kin; n_i=nothing))
    @test no_ni.zeff === nothing && no_ni.zeff_source === :scalar

    # The scan stands in a separatrix estimate for missing kinetic profiles and records it, whoever sets the edge.
    overlap_mod = GeneralizedPerturbedEquilibrium.Tearing
    equil.kinetic = nothing
    nominal = @test_logs (:warn, r"separatrix estimate") match_mode = :any overlap_mod.layer_overlap_scan(equil, model, 1:1)
    @test any(contains("separatrix estimate"), nominal.caveats) && all(isfinite, nominal.width_dr)
    # The estimate follows the two-point scalings: T ∝ P^(2/7), a density of one sixth the Greenwald density,
    # a hotter, higher-field device has the smaller diffusivity, and the diffusivity never exceeds Bohm's.
    estimate = overlap_mod.separatrix_plasma_estimate
    mid = (; rmajor=1.7, aminor=0.6, kappa=1.8, bt=2.0, ip_ma=1.2)
    base = estimate(; mid..., p_sol=4e6)
    @test estimate(; mid..., p_sol=8e6).T_e / base.T_e ≈ 2^(2 / 7)
    @test 40 < estimate(; mid...).T_e < 150
    @test base.n_e ≈ 0.5 / 3 * 1.2 / (π * 0.6^2) * 1e20
    compact = estimate(; rmajor=1.85, aminor=0.57, kappa=1.97, bt=12.2, ip_ma=8.7)
    @test compact.T_e > 2 * base.T_e && compact.chi < base.chi / 3
    hot = estimate(; mid..., p_sol=4e9)
    @test hot.chi ≈ hot.T_e / (16 * hypot(2.0 * 1.7 / 2.3, hot.bp_omp))
    @test overlap_mod.separatrix_plasma_estimate(equil).T_e > 0
    # Profiles that stop short of the edge are held flat, so the outer surfaces are still scored.
    short = findlast(<(0.99), kin.psi)
    cut_kin = KineticProfileData(kin; (f => getfield(kin, f)[1:short] for f in (:psi, :n_i, :n_e, :T_i, :T_e, :omega_E))...)
    held = overlap_mod.flat_extended(cut_kin, 1.001)
    @test held.psi[end] == 1.001 && held.T_e[end] == cut_kin.T_e[end] && length(held.n_e) == short + 1
    @test overlap_mod.flat_extended(held, 1.0) === held
    # A missing ion diffusivity takes the nominal one instead of stopping the default edge.
    equil.kinetic = KineticProfileData(kin; chi_i=nothing, chi_i_default=nothing)
    d_perp = SLAYERModel(; P_perp_model=:D_perp)
    @test any(contains("no ion diffusivity"), overlap_mod.layer_overlap_scan(equil, d_perp, 1:1).caveats)

    # Multi-n: the innermost overlap point binds; scans with no overlap never do.
    per_n = [scan(KineticProfileData(kin), n:n) for n in 1:2]
    overlapping = [sc.psihigh for sc in per_n if sc.psihigh !== nothing]
    both = scan(KineticProfileData(kin), 1:2)
    @test both.psihigh == (isempty(overlapping) ? nothing : minimum(overlapping))

    # A P_perp_model whose χ⊥,i the profiles lack, and missing profiles, take the separatrix estimate with a caveat,
    # the same with psihigh set as under the automatic edge.
    no_chi_i = KineticProfileData(; psi=kin.psi, n_e=kin.n_e, n_i=kin.n_i, T_i=kin.T_i, T_e=kin.T_e, omega_E=kin.omega_E, chi_e=kin.chi_e, chi_phi=kin.chi_phi)
    @test any(contains("no ion diffusivity"), scan(no_chi_i; m=SLAYERModel(; P_perp_model=:D_perp)).caveats)
    equil.kinetic = nothing
    @test GeneralizedPerturbedEquilibrium.Tearing.layer_overlap_scan(equil, model, 1:1).stand_in == 2
    # The estimate carries a defined gradient ratio, so the gradient-weighted closure scores every surface on it;
    # exactly flat profiles leave that ratio to rounding and are refused surface by surface.
    estimated = GeneralizedPerturbedEquilibrium.Tearing.layer_overlap_scan(equil, SLAYERModel(; P_perp_model=:D_perp), 1:1)
    @test estimated.unscored == 0 && !any(contains("skipped"), estimated.notes)
    flat = KineticProfileData(; psi=kin.psi, (f => fill(first(getfield(kin, f)), length(kin.psi)) for f in (:n_e, :n_i, :T_e, :T_i, :omega_E))...,
        chi_e_default=1.0, chi_i_default=1.0, chi_phi_default=1.0)
    @test isempty(scan(flat; m=SLAYERModel(; P_perp_model=:D_perp)).psi) && scan(flat; m=SLAYERModel(; P_perp_model=:D_perp)).unscored > 0

    # The no-surfaces path must return an empty scan with a note, not throw (m_max=0 with
    # extrapolation off forces it deterministically).
    @testset "resistive_layer_overlap: empty surface list" begin
        using GeneralizedPerturbedEquilibrium: Tearing, Utilities
        npsi = 8
        psi_grid = collect(range(0.0, 1.0; length=npsi))
        profs = Utilities.KineticProfiles(; psi=psi_grid,
            n_e=fill(1.0e19, npsi), T_e=fill(500.0, npsi), T_i=fill(500.0, npsi),
            omega_E=zeros(npsi))
        scan = Tearing.resistive_layer_overlap(equil, profs; P_perp_model=:chi_perp_e, n_tor=1, m_max=0, extrapolate=false)
        @test scan isa Tearing.LayerOverlapScan
        @test isempty(scan.psi)
        @test scan.psihigh === nothing && scan.first_overlap === nothing
        @test any(contains("no q ="), scan.notes)
    end
end

# Surfaces beyond the grid are placed on the X-point law. Checked against the equilibrium's own
# traced q: a law built on a short grid must land where a longer grid actually finds the surfaces.
@testset "Separatrix q-law" begin
    using GeneralizedPerturbedEquilibrium.Equilibrium: separatrix_q_law, separatrix_q, separatrix_q_psi, separatrix_q_dqdpsi
    using GeneralizedPerturbedEquilibrium.ForceFreeStates: ForceFreeStatesInternal

    # The functions themselves, on a two-X-point law with known parameters.
    law2 = (psi_x=[1.0002, 1.01], A=[0.5, 0.3], psi_anchor=0.995, q_anchor=4.3)
    @test separatrix_q(law2, law2.psi_anchor) == law2.q_anchor
    for q_target in (4.5, 6.0, 9.0)
        psi_q = separatrix_q_psi(law2, q_target)
        @test law2.psi_anchor < psi_q < law2.psi_x[1]
        @test separatrix_q(law2, psi_q) ≈ q_target rtol = 1e-10
    end
    @test separatrix_q_dqdpsi(law2, 0.999) ≈ 0.5 / (1.0002 - 0.999) + 0.3 / (1.01 - 0.999)
    @test separatrix_q_psi(law2, 4.3) === nothing            # not beyond the anchor
    @test separatrix_q_psi(law2, 4.0) === nothing
    @test separatrix_q_psi(law2, 40.0) === nothing           # closer to the separatrix than psi_gap
    @test separatrix_q_psi(law2, 40.0; psi_gap=1e-40) !== nothing

    trunc_dir = joinpath(dirname(@__DIR__), "examples", "DIIID-like_truncation_example")
    trunc_inputs = TOML.parsefile(joinpath(trunc_dir, "gpec.toml"))
    diiid(psihigh) = Equilibrium.PlasmaEquilibrium(
        GeneralizedPerturbedEquilibrium.equilibrium_config(Dict{String,Any}("Equilibrium" => merge(trunc_inputs["Equilibrium"], Dict("psihigh" => psihigh))), trunc_dir),
        nothing)
    long, short = diiid(0.9999), diiid(0.995)

    # One lower X-point, 1e-4 outside this file's boundary; the law reproduces the traced shear.
    law = separatrix_q_law(short)
    @test law !== nothing
    @test law.psi_x[1] ≈ 1.0001 atol = 2e-5
    @test law.A[1] ≈ 0.640 rtol = 1e-2
    @test law.z_x[1] < 0
    @test law.shear_ratio ≈ 1.0 atol = 0.05
    @test separatrix_q_law(short; shear_ratio=1.001) === nothing
    # The diverted example's X-point sits at its boundary; only a gap well beyond it marks a limited plasma.
    @test abs(GeneralizedPerturbedEquilibrium.Equilibrium.separatrix_gap(short)) < GeneralizedPerturbedEquilibrium.Equilibrium.LIMITED_PLASMA_GAP
    @test GeneralizedPerturbedEquilibrium.Equilibrium.outboard_poloidal_field(short) > 0

    # Anchored at psi = 0.995, it must place q = 7 and q = 8 where the grid to 0.9999 traces them.
    for q_target in (7.0, 8.0)
        psi_traced = find_zero(p -> long.profiles.q_spline(p) - q_target, (0.99, 0.9999), Bisection())
        gap_traced = law.psi_x[1] - psi_traced
        @test law.psi_x[1] - separatrix_q_psi(law, q_target) ≈ gap_traced rtol = 0.05
    end

    # The scan's overlap point must therefore not depend on where the grid stops, and no
    # rational may fall between the in-grid search and the law.
    model = GeneralizedPerturbedEquilibrium.slayer_model(trunc_inputs)
    scan_long = GeneralizedPerturbedEquilibrium.Tearing.layer_overlap_scan(long, model, 1:1)
    scan_short = GeneralizedPerturbedEquilibrium.Tearing.layer_overlap_scan(short, model, 1:1)
    @test scan_short.psihigh ≈ scan_long.psihigh atol = 5e-5
    @test scan_short.first_overlap == scan_long.first_overlap
    @test all(diff(scan_short.m) .== 1) && all(diff(scan_long.m) .== 1)
    @test any(scan_short.extrapolated) && any(occursin("separatrix law", note) for note in scan_short.caveats)
    # psihigh stays the upper limit: at most one rational is placed past the equilibrium boundary,
    # and the recommendation is never beyond it.
    for scan in (scan_long, scan_short)
        @test count(note -> occursin("skipped", note), scan.notes) <= 1
        @test scan.psihigh < 1.0
    end

    # Left at its default, psihigh hands the edge to the stability step: with no kinetic profiles the overlap is scored
    # on the separatrix estimate, and the equilibrium is re-formed once, a fixed margin in q past the domain end.
    GPEC = GeneralizedPerturbedEquilibrium
    auto_dir = joinpath(dirname(@__DIR__), "examples", "DIIID-like_auto_edge_example")
    auto_eq = Equilibrium.PlasmaEquilibrium(GPEC.equilibrium_config(TOML.parsefile(joinpath(auto_dir, "gpec.toml")), auto_dir), nothing)
    @test GPEC.Equilibrium.wants_auto_edge(auto_eq.config) && auto_eq.params.psihigh_resolved == 1 - GPEC.Equilibrium.AUTO_EDGE_GAP
    auto = GPEC.solve(auto_eq, GPEC.ForceFreeStates.Riccati(); nn=1, delta_mlow=4, delta_mhigh=4, vac_flag=false, verbose=false)
    formed_edge = auto.equil.profiles.xs[end]
    @test auto.layer_overlap.stand_in == 2 && auto.layer_overlap.psihigh !== nothing
    @test auto.psilim < formed_edge < auto_eq.params.psihigh_resolved
    # The automatic edge refuses a domain end deep in the plasma; a domain end the user set is not checked.
    deep = GPEC.ForceFreeStates.ForceFreeStatesInternal(; auto_edge=true, psilim=0.97, qlim=3.2)
    @test_throws "unphysical" GPEC.ForceFreeStates.check_auto_edge_depth(deep)
    deep.auto_edge = false
    @test GPEC.ForceFreeStates.check_auto_edge_depth(deep) === nothing
    # A diverted single-n run ends at the δW peak of the last rational interval: an interior maximum of the edge scan,
    # inside the searched band, with the equilibrium formed a fixed margin past the band.
    FFS = GPEC.ForceFreeStates
    q_last = auto.surfaces[end].q
    @test q_last + FFS.AUTO_PEAK_BAND_START < auto.qlim < q_last + FFS.AUTO_PEAK_BAND_END
    @test auto.equil.profiles.q_spline(formed_edge) ≈ q_last + FFS.AUTO_PEAK_BAND_END + FFS.AUTO_PEAK_MARGIN rtol = 1e-3
    scan = auto.diagnostics.edge_scan
    in_band = scan.q .>= q_last + FFS.AUTO_PEAK_BAND_START
    @test auto.qlim < maximum(scan.q) && real(scan.total_eigenvalue[findfirst(>=(auto.qlim - 1e-9), scan.q)]) ≈ maximum(real, scan.total_eigenvalue[in_band])
    @test auto_eq.profiles.xs[end] == 1 - GPEC.Equilibrium.AUTO_EDGE_GAP

    # No 2D flux, no X-point: an analytic equilibrium is not extrapolated.
    sol_dir = joinpath(dirname(@__DIR__), "examples", "Solovev_ideal_example")
    sol_inputs = TOML.parsefile(joinpath(sol_dir, "gpec.toml"))
    solovev = Equilibrium.PlasmaEquilibrium(
        GeneralizedPerturbedEquilibrium.equilibrium_config(sol_inputs, sol_dir), GeneralizedPerturbedEquilibrium.analytic_config(sol_inputs))
    @test separatrix_q_law(solovev) === nothing
end
