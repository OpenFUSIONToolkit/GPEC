using TOML
using LinearAlgebra
using HDF5
include("h5_metadata_check.jl")

# Perpendicular inertia (ELITE's kinetic energy K = ½∫ρ|ξ_⊥|² dV) as a kinetic source of the force-balance
# equations: the A, C, H bands it adds, the B² identity they rely on, the γ²-scaled solves and growth_rate.
@testset "perpendicular inertia" begin
    GPEC = GeneralizedPerturbedEquilibrium
    FFS = GPEC.ForceFreeStates
    template = joinpath(@__DIR__, "test_data", "regression_tj_ideal_example")
    deck = TOML.parsefile(joinpath(template, "gpec.toml"))
    equil = GPEC.Equilibrium.PlasmaEquilibrium(GPEC.equilibrium_config(deck, template), GPEC.analytic_config(deck))
    wall = GPEC.Vacuum.parse_wall(get(deck, "Wall", nothing))
    ffs_kwargs = Dict{Symbol,Any}(p.first => p.second for p in GPEC.force_balance_keywords(deck, template) if !(p.first in (:nn, :wall)))
    ffs_kwargs[:vac_flag] = true
    forward = Forward(; eulerlagrange_tolerance=1e-8)

    mlow, mhigh = -3, 4
    mpert = mhigh - mlow + 1
    metric = FFS.make_metric(equil, mpert)
    intr = FFS.ForceFreeStatesInternal(; mpert, numpert_total=mpert, mlow, mhigh, nlow=1, nhigh=1, npert=1)
    ipsi_mid = cld(metric.mpsi, 2)
    bands(kw, ic, ipsi) = reshape(kw[ipsi, :, ic], mpert, mpert)

    @testset "A, C, H bands" begin
        kw, kt = FFS.inertia_kinetic_matrices(FFS.PerpendicularInertia(; rho=1e-7), equil, intr, metric)
        @test size(kw) == (metric.mpsi, mpert^2, 6)
        @test all(iszero, kt)
        @test all(iszero, kw[:, :, [2, 4, 5]])
        for ic in (1, 3, 6)
            m = bands(kw, ic, ipsi_mid)
            @test norm(m - m') <= 1e-12 * norm(m)
            @test norm(m) > 0
        end
        @test all(>(0), eigvals(Hermitian(bands(kw, 1, ipsi_mid))))
        @test all(>(0), eigvals(Hermitian(bands(kw, 6, ipsi_mid))))
        # K is positive definite on (ξ_s, Ξ) jointly, not only on each block; the cross band C enters only here and through γ
        for ipsi in (2, ipsi_mid, metric.mpsi - 1)
            A, C, H = bands(kw, 1, ipsi), bands(kw, 3, ipsi), bands(kw, 6, ipsi)
            @test isposdef(Hermitian([A C; C' H]))
        end
        # Pointwise |∇ψ × u|² = B²: AH − C² = (Jμ₀ρ)²/B², to the accuracy of the metric's Jacobian (4.8e-5 measured here)
        chi1, mu0rho = 2π * equil.psio, GPEC.Utilities.MU_0 * 1e-7
        worst = maximum(Iterators.product(1:metric.mpsi, 1:metric.mtheta)) do (ipsi, jtheta)
            g = metric.fs[ipsi, jtheta, 1:7]
            a, c, h, b2 = FFS._inertia_integrands(g..., equil.profiles.q_spline(metric.xs[ipsi]), chi1, mu0rho)
            return abs((a * h - c^2) / ((g[7] * mu0rho)^2 / b2) - 1)
        end
        @test worst <= 2e-4

        kw2, _ = FFS.inertia_kinetic_matrices(FFS.PerpendicularInertia(; rho=2e-7), equil, intr, metric)
        @test kw2 ≈ 2kw rtol = 1e-12

        # A ψ-dependent density scales each surface's bands by ρ(ψ)/ρ₀ and so lowers them toward the edge
        kwf, _ = FFS.inertia_kinetic_matrices(FFS.PerpendicularInertia(; rho=psi -> 1e-7 * (1 - psi)), equil, intr, metric)
        for ipsi in (2, ipsi_mid, metric.mpsi - 1), ic in (1, 3, 6)
            @test bands(kwf, ic, ipsi) ≈ (1 - metric.xs[ipsi]) * bands(kw, ic, ipsi) rtol = 1e-12
        end
        diagA = [real(kwf[ipsi, 1, 1]) / real(kw[ipsi, 1, 1]) for ipsi in 1:metric.mpsi]
        @test issorted(diagA; rev=true)
    end

    @testset "B² from the metric matches the equilibrium field" begin
        chi1 = 2π * equil.psio
        bnodes = equil.eqfun_B.nodal_derivs.partials
        @test size(bnodes)[2:3] == (metric.mpsi, metric.mtheta)
        for ipsi in (3, ipsi_mid, metric.mpsi - 2), jtheta in (1, cld(metric.mtheta, 3), cld(metric.mtheta, 2))
            g11, g22, g33, g23, g31, g12, jac = metric.fs[ipsi, jtheta, 1:7]
            q = equil.profiles.q_spline(metric.xs[ipsi])
            @test chi1^2 * (g22 + 2q * g23 + q^2 * g33) / jac ≈ bnodes[1, ipsi, jtheta]^2 rtol = 1e-3
        end
    end

    lambda_min(r) = minimum(real, r.free_boundary.et)
    ideal = solve(equil, forward; nn=1, wall, ffs_kwargs...)
    inertial_kwargs = merge(ffs_kwargs, Dict{Symbol,Any}(:kinetic => FFS.PerpendicularInertia(; rho=1e-7), :singfac_min => 0.0))

    @testset "inertial solves" begin
        @test equil.kinetic === nothing
        weak = solve(equil, forward; nn=1, wall, inertial_kwargs..., kinetic_factor=1e4)
        @test weak.closure === :regular
        @test weak.kinetic.kmsing == 0

        # The inertial layers at the rational surfaces add a term linear in γ, so λ_min approaches the
        # ideal value as √γ²: a decade in γ² shrinks the offset by √10, and the offset at γ² = 1e2 is ~1.5e-4
        # of λ (measured 6.5e-5 absolute on this fixture).
        weaker = solve(equil, forward; nn=1, wall, inertial_kwargs..., kinetic_factor=1e2)
        offset_weak = lambda_min(weak) - lambda_min(ideal)
        offset_weaker = lambda_min(weaker) - lambda_min(ideal)
        @test 0 < offset_weaker < 3e-4 * lambda_min(ideal)
        @test 8 < offset_weak / offset_weaker < 12

        strong = solve(equil, forward; nn=1, wall, inertial_kwargs..., kinetic_factor=1e10)
        @test lambda_min(strong) > lambda_min(weak)

        # The kinetic crossing machinery (singfac_min > 0, det F̄ near-zeros) and the single chunk agree
        crossed = solve(equil, forward; nn=1, wall, merge(inertial_kwargs, Dict{Symbol,Any}(:singfac_min => 1e-4))..., kinetic_factor=1e4)
        @test crossed.kinetic.kmsing > 0
        @test lambda_min(crossed) ≈ lambda_min(weak) rtol = 1e-5
    end

    @testset "growth_rate" begin
        @test_throws ErrorException solve(equil, forward; nn=1, wall, ffs_kwargs..., kinetic_factor=2.0)

        # The fixture is ideal-stable, so growth_rate stops after the marginal solve
        @test lambda_min(ideal) > 0
        prob = ForceBalanceProblem(equil; nn=1, wall, ffs_kwargs...)
        gr = FFS.growth_rate(prob, forward; inertia=FFS.PerpendicularInertia(; rho=1e-7))
        @test gr.gamma == 0
        @test !gr.below_floor && gr.bracket == (0.0, 0.0)
        @test gr.gamma_sq == 0
        @test gr.result === nothing
        @test length(gr.history) == 1
        @test gr.history[1].lambda ≈ lambda_min(ideal) rtol = 1e-12
    end

    @testset "rho and omega_star_pi from kinetic profiles" begin
        ktemplate = joinpath(@__DIR__, "test_data", "regression_tj_kinetic_calculated")
        kdeck = TOML.parsefile(joinpath(ktemplate, "gpec.toml"))
        kequil = GPEC.Equilibrium.PlasmaEquilibrium(GPEC.equilibrium_config(kdeck, ktemplate), GPEC.analytic_config(kdeck))
        @test kequil.kinetic !== nothing
        src = FFS.PerpendicularInertia(kequil)
        # The density the SLAYER layer uses at a rational surface
        @test FFS._rho_at(src, 0.5) ≈ only(GPEC.InnerLayer.layer_rho(kequil, [(psifac=0.5,)])) rtol = 1e-12
        @test FFS._rho_at(src, 0.3) > 0
        # ω_*pi = n (dp_i/dΨ)/(Z e n_i) with p_i = n_e T_i, against a finite difference of the profile splines
        p = GPEC.InnerLayer.SLAYER._slayer_profiles(kequil.kinetic, nothing).profiles
        p_i(ψ) = p.n_e(ψ) * p.T_i(ψ)
        h = 1e-4
        for n in (1, 3)
            omega = FFS.ion_diamagnetic_frequency(kequil, n)
            fd = -n / kequil.psio * (p_i(0.5 + h) - p_i(0.5 - h)) / (2h) / p.n_e(0.5)
            @test omega(0.5) ≈ fd rtol = 1e-6
        end
        @test FFS.ion_diamagnetic_frequency(kequil, 2)(0.5) ≈ 2 * FFS.ion_diamagnetic_frequency(kequil, 1)(0.5)
        @test FFS.ion_diamagnetic_frequency(kequil, 1)(0.5) > 0   # outward-decreasing p_i: the layer sign convention
        @test_throws ArgumentError FFS.ion_diamagnetic_frequency(equil, 1)   # the ideal fixture carries no kinetic data
        @test_throws ArgumentError FFS.PerpendicularInertia(equil)

        # The kinetic TJ fixture is ideal-stable too: γ = 0 with the domain's peak ω_*pi reported
        kkw = Dict{Symbol,Any}(q.first => q.second for q in GPEC.force_balance_keywords(kdeck, ktemplate) if !(q.first in (:nn, :wall, :kinetic, :kinetic_factor)))
        kkw[:vac_flag] = true
        kprob = ForceBalanceProblem(kequil; nn=1, wall=GPEC.Vacuum.parse_wall(get(kdeck, "Wall", nothing)), kkw...)
        gr = FFS.growth_rate(kprob, forward; inertia=src)
        @test gr.gamma == 0 && isfinite(gr.omega_star_pi) && gr.omega_star_pi > 0
        omega1 = FFS.ion_diamagnetic_frequency(kequil, 1)
        @test gr.omega_star_pi ≈ maximum(abs ∘ omega1, filter(x -> gr.marginal.psilow <= x <= gr.marginal.psilim, gr.marginal.metric.xs))
        # The config form reuses a marginal solve and derives the same inertia
        cfg = FFS.GrowthRateConfig()
        gr2 = FFS.growth_rate(kprob, forward, cfg; marginal=gr.marginal)
        @test gr2.gamma == gr.gamma && gr2.omega_star_pi == gr.omega_star_pi && gr2.marginal === gr.marginal
        @test gr.config === nothing && gr.inertia === src && gr2.config === cfg && isnan(gr2.config.rho)
        @test FFS._rho_at(FFS.inertia_source(cfg, kequil), 0.4) == FFS._rho_at(src, 0.4)
        @test FFS._rho_at(FFS.inertia_source(FFS.GrowthRateConfig(; rho=2.0), kequil), 0.4) == 2.0
        # The HDF5 writer: the group, its annotations and the recorded [GrowthRate] inputs
        mktempdir() do dir
            path = joinpath(dir, "gpec.h5")
            FFS.save_to_hdf5(path, gr2)
            h5open(path, "r") do f
                @test isempty(_collect_metadata_violations(f))
                @test read(f["ForceFreeStates/GrowthRate/gamma"]) == 0.0
                @test read(f["ForceFreeStates/GrowthRate/converged"]) == 1
                @test read(f["ForceFreeStates/GrowthRate/omega_star_pi"]) == gr2.omega_star_pi
                @test length(read(f["ForceFreeStates/GrowthRate/History/lambda_min"])) == 1
                @test read(f["ForceFreeStates/GrowthRate/rho"]) ≈ [FFS._rho_at(src, x) for x in read(f["ForceFreeStates/GrowthRate/psi"])]
                @test haskey(TOML.parse(read(f["Input/gpec_toml_raw"])), "GrowthRate")
            end
        end
    end

    @testset "root search on a free-boundary-unstable fixture" begin
        # q_a = 2.9 makes the TJ fixture external-kink unstable at n = 1
        kink_deck = merge(deck, Dict{String,Any}("TJAnalytic" => merge(deck["TJAnalytic"], Dict{String,Any}("qa" => 2.9))))
        kink_equil = GPEC.Equilibrium.PlasmaEquilibrium(GPEC.equilibrium_config(kink_deck, template), GPEC.analytic_config(kink_deck))
        kink_prob = ForceBalanceProblem(kink_equil; nn=1, wall, ffs_kwargs...)
        inertia = FFS.PerpendicularInertia(; rho=1e-7)
        gr = FFS.growth_rate(kink_prob, forward; inertia)
        @test gr.gamma > 0 && gr.converged && gr.result !== nothing
        @test all(h.nzero == 0 for h in gr.history)
        @test abs(minimum(real, gr.result.free_boundary.et)) <= 1e-6 * abs(gr.history[1].lambda)
        @test gr.result.closure == :regular && isnan(gr.omega_star_pi)
        # The bracket closed to rtol around the reported root, and the count is the full Morse index
        lo, hi = gr.bracket
        @test lo <= gr.gamma_sq <= hi && hi - lo <= 1e-3 * hi && !gr.below_floor
        @test all(h.nneg >= (h.lambda < 0) for h in gr.history)
        @test all(r.diagnostics.nconj_up == 0 || r.diagnostics.nconj_down == 0 for r in (gr.marginal, gr.result))
        # Running out of iterations is reported, not hidden
        short = @test_logs (:warn, r"no convergence in 1 steps") match_mode = :any FFS.growth_rate(kink_prob, forward; inertia, maxiter=1, marginal=gr.marginal)
        @test !short.converged && short.gamma > 0 && short.result !== nothing
        # A root below gamma_sq_min counts as marginal: γ = 0, no inertial solve reported
        floor = FFS.growth_rate(kink_prob, forward; inertia, gamma_sq_min=1e12, marginal=gr.marginal)
        @test floor.gamma == 0 && floor.gamma_sq == 0 && floor.result === nothing && floor.converged
        @test floor.below_floor && floor.bracket[1] == 0 && floor.bracket[2] < 1e12
        @test all(h.lambda > 0 for h in floor.history[2:end])
        # The marginal problem must be ideal, and the density positive
        @test_throws "ideal marginal problem" FFS.growth_rate(ForceBalanceProblem(kink_equil; nn=1, wall, ffs_kwargs..., kinetic=GPEC.KineticForcesControl()), forward; inertia)
        @test_throws "finite and positive" FFS.inertia_kinetic_matrices(FFS.PerpendicularInertia(; rho=0.0), equil, intr, metric)
        @test_throws "must be positive" solve(ForceBalanceProblem(kink_equil; nn=1, wall, ffs_kwargs..., kinetic=inertia, kinetic_factor=-1.0), forward)
    end

    @testset "growth rate is independent of the poloidal angle" begin
        # The A, C, H bands differ between angles (the cross band C is 12–16 % of √(|A||H|) here), γ² must not
        gamma_sq = map(("hamada", "pest", "boozer", "equal_arc")) do jac_type
            angle_deck = merge(
                deck,
                Dict{String,Any}("TJAnalytic" => merge(deck["TJAnalytic"], Dict{String,Any}("qa" => 2.9)),
                    "Equilibrium" => merge(deck["Equilibrium"], Dict{String,Any}("jac_type" => jac_type)))
            )
            angle_equil = GPEC.Equilibrium.PlasmaEquilibrium(GPEC.equilibrium_config(angle_deck, template), GPEC.analytic_config(angle_deck))
            gr = FFS.growth_rate(ForceBalanceProblem(angle_equil; nn=1, wall, ffs_kwargs...), forward; inertia=FFS.PerpendicularInertia(; rho=1e-7))
            @test gr.converged
            gr.gamma_sq
        end
        @test maximum(gamma_sq) - minimum(gamma_sq) <= 1e-4 * minimum(gamma_sq)
    end

    @testset "a fixed-boundary mode inside the bracket" begin
        # p0 = 0.8 adds a fixed-boundary mode at γ² ≈ 1.2e8 (ρ = 1e-7) below the external kink at ≈ 4.9e9, a pole of λ_min
        # between them. The crossing counter watches the smallest-magnitude eigenvalue of W⁻¹, which a stiff harmonic holds
        # near zero on this fixture, so it misses the conjugate point; until the count is exact these pin the wrong answers.
        hp_deck = merge(deck, Dict{String,Any}("TJAnalytic" => merge(deck["TJAnalytic"], Dict{String,Any}("qa" => 2.9, "p0" => 0.8))))
        hp_equil = GPEC.Equilibrium.PlasmaEquilibrium(GPEC.equilibrium_config(hp_deck, template), GPEC.analytic_config(hp_deck))
        inertia = FFS.PerpendicularInertia(; rho=1e-7)
        # Starting below the pole, only the count can carry the search past it to the fastest mode
        low_start = FFS.growth_rate(ForceBalanceProblem(hp_equil; nn=1, wall, ffs_kwargs...), forward; inertia, gamma_sq_init=1e8)
        @test low_start.converged
        @test low_start.gamma_sq > 4e9
        # A close wall makes the marginal free-boundary energy positive, so only the count says the plasma is unstable, and the
        # bracket [1e8, 1e9] then holds the pole: the count bisection must lift its lower end before the sign iteration
        close_wall = GPEC.Vacuum.ConformalWall(; standoff_fraction=0.05)
        walled = FFS.growth_rate(ForceBalanceProblem(hp_equil; nn=1, wall=close_wall, ffs_kwargs...), forward; inertia, gamma_sq_init=1e8)
        @test walled.gamma > 0
        @test any(h.nzero > 0 for h in walled.history)
        # Below the fixed-boundary eigenvalue the least free-boundary energy is positive, yet modes are faster: only the full count says so
        r9 = FFS._solve_force_balance(ForceBalanceProblem(hp_equil; nn=1, wall, ffs_kwargs..., kinetic=inertia, kinetic_factor=9e7), forward;
            count_conjugate_points=true)
        @test minimum(real, r9.free_boundary.et) > 0
        @test r9.diagnostics.nzero_conj + count(<(0), real.(r9.free_boundary.et)) > 0
    end

    @testset "Riccati agrees with Forward" begin
        riccati = Riccati(; eulerlagrange_tolerance=1e-8)
        inertia = FFS.PerpendicularInertia(; rho=1e-7)
        hp_deck = merge(deck, Dict{String,Any}("TJAnalytic" => merge(deck["TJAnalytic"], Dict{String,Any}("qa" => 2.9, "p0" => 0.8))))
        hp_equil = GPEC.Equilibrium.PlasmaEquilibrium(GPEC.equilibrium_config(hp_deck, template), GPEC.analytic_config(hp_deck))
        hp_prob = ForceBalanceProblem(hp_equil; nn=1, wall, ffs_kwargs...)
        # The fastest root, found past the fixed-boundary pole, with the marginal count taken from a Forward solve
        gr_forward = FFS.growth_rate(hp_prob, forward; inertia, gamma_sq_init=1e8)
        gr_riccati = FFS.growth_rate(hp_prob, riccati; inertia, gamma_sq_init=1e8)
        @test gr_riccati.converged && gr_riccati.marginal.diagnostics.nzero_conj >= 0
        @test gr_riccati.gamma_sq ≈ gr_forward.gamma_sq rtol = 1e-5
        @test gr_riccati.result.algorithm isa Riccati
        # The same count and least free-boundary energy on both sides of the pole
        for gamma_sq in (9e7, 1e9)
            fixed = map((forward, riccati)) do alg
                r = FFS._solve_force_balance(ForceBalanceProblem(hp_equil; nn=1, wall, ffs_kwargs..., kinetic=inertia, kinetic_factor=gamma_sq), alg; count_conjugate_points=true)
                (; nzero=r.diagnostics.nzero_conj, nneg=count(<(0), real.(r.free_boundary.et)), lambda=minimum(real, r.free_boundary.et), flags=r.diagnostics.nconj_flags)
            end
            @test fixed[1].nzero == fixed[2].nzero && fixed[1].nneg == fixed[2].nneg && fixed[2].flags == 0
            @test fixed[2].lambda ≈ fixed[1].lambda rtol = 1e-5
        end
        # Sharing the γ²-independent setup across the search leaves each solve unchanged
        fresh = FFS._solve_force_balance(
            ForceBalanceProblem(hp_equil; nn=1, wall, ffs_kwargs..., kinetic=inertia, kinetic_factor=gr_forward.gamma_sq),
            forward;
            count_conjugate_points=true
        )
        @test minimum(real, fresh.free_boundary.et) == only(h.lambda for h in gr_forward.history if h.gamma_sq == gr_forward.gamma_sq)
    end

    @testset "root iteration with a dominant end value" begin
        # An end value 21 orders above the other puts the interpolated point on the opposite end in floating point
        f(x) = x < 1.5e11 ? -1e21 : log(x / 3e11)
        x, converged, lo, hi = FFS._sign_change_root(f, 1e11, 1e12, f(1e11), f(1e12); rtol=1e-3, ftol=1e-6, scale=1.0, maxiter=30)
        @test converged
        @test abs(x / 3e11 - 1) < 2e-3
        # A well-conditioned sign change keeps the plain interpolation steps; one probe across the ftol hit closes the bracket
        nev = Ref(0)
        g(x) = (nev[] += 1; x / 4e10 - 1)
        x, converged, lo, hi = FFS._sign_change_root(g, 1e10, 1e11, g(1e10), g(1e11); rtol=1e-3, ftol=1e-6, scale=1.0, maxiter=30)
        @test converged
        @test x ≈ 4e10 rtol = 1e-6
        @test nev[] == 4 && hi - lo <= 1e-3 * hi
        # A small |λ| next to a pole (large scale) no longer stops a wide bracket
        x, converged, lo, hi = FFS._sign_change_root(g, 1e10, 1e11, g(1e10), g(1e11); rtol=1e-3, ftol=1.0, scale=1.0, maxiter=30)
        @test converged && hi - lo <= 1e-3 * hi && lo <= 4e10 <= hi
        # maxiter exhausted is reported, never an end of the bracket as converged
        x, converged, lo, hi = FFS._sign_change_root(f, 1e11, 1e12, f(1e11), f(1e12); rtol=1e-12, ftol=0.0, scale=1.0, maxiter=3)
        @test !converged && lo < x <= hi && x < 1e12
    end

    @testset "kinetic data without T_e" begin
        ktemplate = joinpath(@__DIR__, "test_data", "regression_tj_kinetic_calculated")
        kdeck = TOML.parsefile(joinpath(ktemplate, "gpec.toml"))
        kequil = GPEC.Equilibrium.PlasmaEquilibrium(GPEC.equilibrium_config(kdeck, ktemplate), GPEC.analytic_config(kdeck))
        data = kequil.kinetic
        GPEC.attach_kinetic_profiles!(kequil, GPEC.Equilibrium.KineticProfileData(; psi=data.psi, n_e=data.n_e, T_i=data.T_i))
        @test_throws ArgumentError FFS.PerpendicularInertia(kequil)
        @test_throws ArgumentError FFS.ion_diamagnetic_frequency(kequil, 1)
        kkw = Dict{Symbol,Any}(q.first => q.second for q in GPEC.force_balance_keywords(kdeck, ktemplate) if !(q.first in (:nn, :wall, :kinetic, :kinetic_factor)))
        kkw[:vac_flag] = true
        gr = FFS.growth_rate(
            ForceBalanceProblem(kequil; nn=1, wall=GPEC.Vacuum.parse_wall(get(kdeck, "Wall", nothing)), kkw...),
            forward;
            inertia=FFS.PerpendicularInertia(; rho=1e-7)
        )
        @test gr.gamma == 0 && isnan(gr.omega_star_pi)
    end
end
