using TOML

# The modified Rutherford terms: the limits and signs each term must show
# alone, and the surface geometry against Fortran RDCON (MRE_flag output) on the DIII-D-like example.
@testset "ModifiedRutherford terms" begin
    MR = GeneralizedPerturbedEquilibrium.ModifiedRutherford

    @testset "classical term: Mercier power and its zero-pressure limit" begin
        @test MR.classical_term(-3.0, -0.25, 0.01) ≈ -3.0
        @test MR.classical_term(-3.0, -0.3, 0.01; model=:constant) == -3.0
        # Slope of log Δ′(w) is −2α₋ = 2√(−D_I) − 1.
        D_I = -0.3
        slope = log(MR.classical_term(2.0, D_I, 0.02) / MR.classical_term(2.0, D_I, 0.01)) / log(2)
        @test slope ≈ 2 * sqrt(-D_I) - 1 rtol = 1e-12
    end

    @testset "bootstrap term: positive, peaked, k1·D_nc/w far above w_d" begin
        D_nc, w_d, k1 = 0.4, 1e-3, 1.7
        w = exp.(range(log(1e-5), log(0.2); length=400))
        b = MR.bootstrap_term.(D_nc, w_d, w; k1)
        @test all(>(0), b)
        @test w[argmax(b)] ≈ sqrt(k1 / 0.5) * w_d rtol = 0.02
        @test MR.bootstrap_term(D_nc, w_d, 1e3 * w_d; k1) ≈ k1 * D_nc / (1e3 * w_d) rtol = 1e-5
        @test MR.bootstrap_term(D_nc, w_d, 1e-3 * w_d; k1) ≈ 0.5 * D_nc * 1e-3 * w_d / w_d^2 rtol = 1e-5
    end

    @testset "curvature term: k₁D_R/((α₊ − H) w) far above w_d, stabilizing for D_R < 0" begin
        D_R, H, D_I, w_d = -0.02, 0.01, -0.27, 1e-3
        alpha_plus = 0.5 + sqrt(-D_I)
        @test MR.curvature_term(D_R, H, D_I, w_d, 1e4 * w_d) ≈ 1.7 * D_R / ((alpha_plus - H) * 1e4 * w_d) rtol = 1e-3
        @test MR.curvature_term(D_R, H, D_I, w_d, 0.01) < 0 < MR.curvature_term(-D_R, H, D_I, w_d, 0.01)
    end

    @testset "polarization term: sign follows ω̂(ω̂ − ω̂_pi), zero at ω̂ = 0" begin
        args = (; c_pol=1.0, eps=0.2, rho_theta_psi=0.012, beta_p=0.5, gradient_ratio=-0.8, omega_hat_pi=1.5, w_ib=1e-3)
        pol(ω̂) = MR.polarization_term(0.02; args..., omega_hat=ω̂)
        @test pol(0.0) == 0
        @test pol(1.5) == 0
        @test pol(0.7) > 0          # ω̂ inside (0, ω̂_pi): destabilizing
        @test pol(2.0) < 0 && pol(-1.0) < 0
        @test MR.reduced_polarization_term(0.01; c_pol=1.0, C_pol=1.9, w_ib=1e-3) ≈ -(1.9e-3)^2 / 1e-6
    end

    @testset "Lütjens curvature: SLAYER's critical offset at small w, 6.35 D_R/W at large w" begin
        D_R, D_c, K = -0.02, 1.5, 0.9
        W_d = MR.layer_transport_width(D_R, D_c)
        @test MR.lutjens_curvature_term(D_R, -0.25, K, W_d, 1e-9) * K ≈ -D_c rtol = 1e-3
        @test MR.lutjens_curvature_term(D_R, -0.25, K, W_d, 1e3 * W_d * K) ≈ 6.35 * D_R / (1e3 * W_d * K) rtol = 1e-6
        # Away from D_I = −¼, classical plus curvature still change sign where SLAYER's gate does, at any small w.
        for D_I in (-0.3, -0.4), w in (1e-6, 1e-3 * W_d * K), f in (0.99, 1.01)
            dp = f * D_c * K^(-2 * sqrt(-D_I))
            @test sign(MR.classical_term(dp, D_I, w) + MR.lutjens_curvature_term(D_R, D_I, K, W_d, w)) == sign(f - 1)
        end
        @test MR.layer_transport_width(D_R, 0.0) == Inf
    end

    @testset "Fitzpatrick bootstrap: 4I₂D_B/W at large w, Urso's cut-offs at small w" begin
        D_B, D_R, K, W_d, W_b = 0.3, -0.02, 0.9, 2e-3, 1e-3
        big = 1e4 * W_d * K
        @test MR.fitzpatrick_bootstrap_term(D_B, -0.25, K, W_d, W_b, big) ≈ 4 * 1.5835 * D_B / big rtol = 1e-6
        # Eq. 14.196: bootstrap over curvature tends to 4I₂D_B/(6.35 D_R), with Urso's 6.35 for 4I₂ = 6.334 in the curvature term.
        ratio = MR.fitzpatrick_bootstrap_term(D_B, -0.3, K, W_d, W_b, big) / MR.lutjens_curvature_term(D_R, -0.3, K, W_d, big)
        @test ratio ≈ 4 * 1.5835 * D_B / (6.35 * D_R) rtol = 1e-6
        # Below both widths the term is linear in w: 2I₂D_B (1/W_d² + 1/(28W_b²)) w/K², referred by 1/K.
        w = 1e-4 * W_b * K
        @test MR.fitzpatrick_bootstrap_term(D_B, -0.25, K, W_d, W_b, w) ≈ 2 * 1.5835 * D_B * (1 / W_d^2 + 1 / (28 * W_b^2)) * w / K^2 rtol = 1e-6
        @test MR.fitzpatrick_bootstrap_term(-D_B, -0.25, K, W_d, W_b, 0.01) < 0 < MR.fitzpatrick_bootstrap_term(D_B, -0.25, K, W_d, W_b, 0.01)
    end

    @testset "Fitzpatrick D_B: μ₀L_q j_bs/B_θ in a large-aspect-ratio cylinder, independent of the signs of q and I" begin
        # Circular surface of radius r: dψ/dr = R₀B_θ, B_θ = rB₀/(R₀q), F = B₀R₀, ⟨j_bs·B⟩ = j_bs B₀.
        R0, B0, r, q, dq_dr, j_bs, psio = 3.0, 5.0, 0.6, 2.0, 4.0, 2e5, 1.2
        B_theta = r * B0 / (R0 * q)
        dpsiN_dr = R0 * B_theta / psio
        K, q1 = r * dpsiN_dr, dq_dr / dpsiN_dr
        D_B = MR.fitzpatrick_bootstrap_coefficient(q, q1, K, R0, B0 * R0, j_bs * B0)
        @test D_B ≈ GeneralizedPerturbedEquilibrium.Utilities.MU_0 * (q / dq_dr) * j_bs / B_theta rtol = 1e-12
        @test MR.fitzpatrick_bootstrap_coefficient(q, q1, K, R0, -B0 * R0, -j_bs * B0) ≈ D_B rtol = 1e-14
        @test MR.fitzpatrick_bootstrap_coefficient(-q, -q1, K, R0, B0 * R0, j_bs * B0) ≈ D_B rtol = 1e-14
        @test MR.fitzpatrick_bootstrap_coefficient(q, -q1, K, R0, B0 * R0, j_bs * B0) ≈ -D_B rtol = 1e-14
    end

    @testset "saturation term: Wesson cylinder of Fitzpatrick 2023 Fig. 9.2" begin
        # q0 = 0.8, q(a) = 4.4, r = √ψ (a = 1), J_z = (2/q0)(1 − r²)^ν, whose α_s and β_s have closed forms in r.
        q0, qa = 0.8, 4.4
        nu = qa / q0 - 1
        q(x) = qa * x / (1 - (1 - x)^(nu + 1))
        dq(x) = (q(x + 1e-7) - q(x - 1e-7)) / 2e-7
        lo, hi = 0.1, 0.9
        for _ in 1:60
            mid = (lo + hi) / 2
            q(mid) < 2 ? (lo = mid) : (hi = mid)
        end
        psi_s = (lo + hi) / 2
        sc = MR.saturation_coefficient(x -> (2 / q0) * (1 - x)^nu, sqrt, x -> 0.5 / sqrt(x), q, dq, psi_s; window=0.005)
        @test sc.converged
        @test sqrt(psi_s) ≈ 0.65942681 rtol = 1e-6
        rs = sqrt(psi_s)
        u, D = 1 - rs^2, 1 - (1 - rs^2)^(nu + 1)
        s = 2 - 2 * rs^2 * (nu + 1) * u^nu / D
        J1 = -(4 * nu * rs / q0) * u^(nu - 1)
        J2 = -(4 * nu / q0) * (u^(nu - 1) - 2 * (nu - 1) * rs^2 * u^(nu - 2))
        @test sc.alpha_s ≈ -rs * q(psi_s) * J1 / s rtol = 1e-4
        @test sc.beta_s ≈ -rs^2 * q(psi_s) * J2 / s rtol = 1e-3
        # Classical plus saturation vanish at W_pw/r_s = r_sΔ′(0)/C_sat (Eq. 9.21); r_sΔ′(0) = 1.64 from the cylindrical
        # tearing equation, which puts W_pw/a at the 0.27 peak of the r_w = a curve. K = r_s dψ/dr = 2ψ_s.
        E_ss, K = 1.64, 2 * psi_s
        grid = exp.(range(log(1e-4), log(2.0); length=200))
        r = MR.mre_roots(w -> MR.classical_term(E_ss / K, -0.25, w) + MR.saturation_term(sc.C_sat, K, -0.25, w), 1e-4, grid)
        @test r.w_sat / K ≈ E_ss / sc.C_sat rtol = 1e-8
        @test sqrt(psi_s) * r.w_sat / K ≈ 0.27 rtol = 0.02
    end

    @testset "transport width grows as w^(1/4)" begin
        kw = (; c_wd=1.0, chi_perp=1.0, v_te=5e7, R0=1.7, q=2.0, q1=3.0, n=1, m=2, Wc_prefac=3e4)
        @test MR.transport_width(16e-3; kw...) / MR.transport_width(1e-3; kw...) ≈ 2 rtol = 1e-12
    end

    @testset "roots: seed threshold rises through zero, saturation falls through it" begin
        grid = exp.(range(log(1e-5), log(0.2); length=60))
        r = MR.mre_roots(w -> (w - 3e-3) * (0.05 - w) / w^2, 1e-5, grid)
        @test r.w_m ≈ 3e-3 rtol = 1e-10
        @test r.w_sat ≈ 0.05 rtol = 1e-10
        @test !r.fully_stabilized && !r.unstable_any_seed
        @test MR.mre_roots(w -> -1 / w, 1e-5, grid).fully_stabilized
        s = MR.mre_roots(w -> (0.05 - w) / w, 1e-5, grid)
        @test s.unstable_any_seed && isnan(s.w_m)
        @test s.w_sat ≈ 0.05 rtol = 1e-10
        # Roots at 2e-3 (falling), 3e-3 (rising), 0.02 (falling), 0.05 (rising): from w_lo the island saturates at 2e-3; F > 0 at the top.
        f4(w) = (2e-3 - w) * (w - 3e-3) * (0.02 - w) * (w - 0.05) / w^4
        u = MR.mre_roots(f4, 1e-5, grid)
        @test u.unstable_any_seed
        @test u.w_m ≈ 3e-3 rtol = 1e-10
        @test u.w_sat ≈ 2e-3 rtol = 1e-10
        @test u.unsaturated
        # Every branch: 2e-3 from any seed below 3e-3, 0.02 from seeds in (3e-3, 0.05), growth past the grid above 0.05.
        @test u.w_sat_all ≈ [2e-3, 0.02] rtol = 1e-10
        @test isnan(u.w_seed_all[1])
        @test u.w_seed_all[2] ≈ 3e-3 rtol = 1e-10
        @test u.w_seed_unsaturated ≈ 0.05 rtol = 1e-10
        # With F < 0 at w_lo the island starts at w_m = 2e-3 and saturates at the next falling root, 3e-3, not at 0.05.
        v = MR.mre_roots(w -> -f4(w), 1e-5, grid)
        @test v.w_m ≈ 2e-3 rtol = 1e-10
        @test v.w_sat ≈ 3e-3 rtol = 1e-10
        @test !v.unsaturated
        @test v.w_sat_all ≈ [3e-3, 0.05] rtol = 1e-10
        @test v.w_seed_all ≈ [2e-3, 0.02] rtol = 1e-10
        @test isnan(v.w_seed_unsaturated)
        # One rising root and F > 0 at the top: w_m is also the seed of unbounded growth; a stable branch has none.
        @test MR.mre_roots(w -> (w - 3e-3) / w, 1e-5, grid).w_seed_unsaturated ≈ 3e-3 rtol = 1e-10
        @test isnan(s.w_seed_unsaturated)
        @test s.w_sat_all ≈ [0.05] rtol = 1e-10
    end

    @testset "Callen's steady state: the root finder recovers his Fig. 8 widths" begin
        # Callen 2016 Fig. 8 (DIII-D 158115, ρ = 71.88 cm), the cubic Δ_c w³ + Δ_RMP w_v² w − w_pol² = 0 over w³, in cm:
        # full widths w_min ≈ 1.28 cm, w_sat ≈ 2.24 cm.
        a, b, c = -16 / 71.88, 26.4 / 71.88 * 2.45^2, -1.5^2
        r = MR.mre_roots(w -> a + b / w^2 + c / w^3, 0.1, exp.(range(log(0.1), log(10.0); length=200)))
        @test abs(a * r.w_m^3 + b * r.w_m + c) < 1e-10
        @test abs(a * r.w_sat^3 + b * r.w_sat + c) < 1e-10
        @test r.w_m ≈ 1.28 rtol = 0.1
        @test r.w_sat ≈ 2.24 rtol = 0.1
    end

    @testset "forcing thresholds: Callen's B_crit, and a forced window below an intrinsic seed" begin
        RF = GeneralizedPerturbedEquilibrium.Tearing.ResonantForcing
        grid = exp.(range(log(1e-5), log(0.2); length=200))
        # Callen's F0 = Δ_c + c/w³: the window opens where the cubic's roots merge, b = 3|a| (c/2a)^(2/3).
        a, c = -40.0, -(1.5e-2)^2
        th = RF.forcing_thresholds(w -> a + c / w^3, 2.0, 1e-5, grid, NaN)
        @test th.b_crit ≈ 3 * abs(a) * (c / (2a))^(2 / 3) / 2 rtol = 1e-8
        @test th.w_crit ≈ cbrt(c / (2a)) rtol = 1e-6
        @test isnan(th.b_trigger)
        # G = −F0 w² with a local minimum near 0.01 and a barrier before the intrinsic seed threshold 0.03.
        G(w) = (0.03 - w) * ((w - 0.01)^2 + 1e-5)
        th = RF.forcing_thresholds(w -> -G(w) / w^2, 2.0, 1e-5, grid, 0.03)
        fine = range(1e-5, 0.03; length=100_001)
        @test th.b_crit ≈ minimum(G, filter(<(0.02), fine)) / 2 rtol = 1e-6
        @test th.b_trigger ≈ maximum(G, filter(>=(th.w_crit), fine)) / 2 rtol = 1e-6
        @test th.w_crit < 0.03
        # G rising from w_lo opens the window there; G falling all the way to the seed threshold has none, so any field
        # lowers it and b_trigger is the field that needs no seed. F0 > 0 at w_lo: no seed is needed.
        th = RF.forcing_thresholds(w -> (w - 0.03) / w, 2.0, 1e-5, grid, 0.03)
        @test th.w_crit == 1e-5
        @test th.b_crit ≈ 1e-5 * (0.03 - 1e-5) / 2 rtol = 1e-12
        @test th.b_trigger ≈ 0.015^2 / 2 rtol = 1e-8
        th = RF.forcing_thresholds(w -> (w - 0.03) / w^3, 2.0, 1e-5, grid, 0.03)
        @test th.b_crit == 0 && isnan(th.w_crit)
        @test th.b_trigger ≈ (0.03 - 1e-5) / 1e-5 / 2 rtol = 1e-12
        @test RF.forcing_thresholds(w -> 1 / w, 2.0, 1e-5, grid, NaN).b_trigger == 0
        @test isnan(RF.forcing_thresholds(w -> -1 / w, 0.0, 1e-5, grid, NaN).b_crit)
    end

    @testset "surface geometry matches Fortran RDCON on the DIII-D-like example" begin
        # Fortran values at q = 2 (ψ_N = 0.5183), interpolated from rdcon_output_n1.nc with MRE_flag = t and Z_eff = 1.52.
        dir = joinpath(@__DIR__, "..", "examples", "DIIID-like_gal_resistive_example")
        deck = TOML.parsefile(joinpath(dir, "gpec.toml"))
        equil = GeneralizedPerturbedEquilibrium.Equilibrium.PlasmaEquilibrium(GeneralizedPerturbedEquilibrium.equilibrium_config(deck, dir),
            GeneralizedPerturbedEquilibrium.analytic_config(deck))
        psi = 0.51830565
        rg = GeneralizedPerturbedEquilibrium.ForceFreeStates.resist_geometry(equil, psi, equil.profiles.q_deriv(psi))
        g = MR.mre_geometry(equil, psi, equil.profiles.q_deriv(psi), rg.f_trap)
        # RDCON uses the Sauter 2002 fit; the exact trapped fraction here sits 0.16 % below it.
        @test g.f_trap ≈ 0.61419 rtol = 2e-3
        @test g.overbar_Rsq ≈ 3.0113 rtol = 2e-3
        @test g.avg_bpol ≈ 0.28709 rtol = 2e-3
        @test g.Wc_prefac ≈ 33565 rtol = 2e-3
        D_nc, mu_ratio = MR.bootstrap_coefficient(g, 1.52)
        @test mu_ratio ≈ 0.68255 rtol = 2e-3
        @test D_nc ≈ 0.38065 rtol = 2e-3
    end
end
