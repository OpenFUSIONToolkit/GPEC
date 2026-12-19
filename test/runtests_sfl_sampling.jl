using Test
using GeneralizedPerturbedEquilibrium

# The straight-fieldline coordinate a traced equilibrium produces must not depend on where the ODE
# solver happened to place its steps. Sampling each surface at its own solver steps and resampling
# leaves an error that varies from surface to surface (white noise in ψ). These checks fail by
# 10–1000× when that happens, against either tracer.
@testset "Straight-fieldline sampling is independent of solver steps" begin
    Eq = GeneralizedPerturbedEquilibrium.Equilibrium
    psis = range(0.21, 0.89; length=23)
    thetas = range(0.013, 0.97; length=17)
    # Max over off-grid points of |a − b|, relative to the largest |a|.
    function max_rel_diff(a, b)
        va = [a((p, t)) for p in psis, t in thetas]
        vb = [b((p, t)) for p in psis, t in thetas]
        return maximum(abs.(va .- vb)) / maximum(abs.(va))
    end

    @testset "Solovev: rzphi independent of ψ resolution and on the exact surfaces" begin
        sc = Eq.SolovevConfig(64, 64, 64, 1.6, 0.33, 1.0, 1.9, 1.0, 1.0, 1.0)
        sol_eq(mpsi) = Eq.equilibrium_solver(
            Eq.sol_run(
                Eq.EquilibriumConfig(; eq_type="sol", eq_filename="unused", jac_type="pest", grid_type="core_edge_packed",
                    psilow=1e-4, psihigh=0.99999, mpsi=mpsi, mtheta=128),
                sc)
        )
        coarse, fine = sol_eq(64), sol_eq(128)
        # ν is identically zero for this equilibrium, so it carries no signal.
        for field in (:rzphi_offset, :rzphi_jac, :rzphi_rsquared)
            # Measured: ≤ 2.2e-7 with common SFL abscissae, ≥ 2.1e-4 with per-surface resampling.
            @test max_rel_diff(getfield(coarse, field), getfield(fine, field)) < 1e-5
        end

        # Each (ψ, θ) point maps to (R, Z) on the exact analytic surface.
        # Normalized flux of the Solovev solution that `sol_run` generates (0 on the axis).
        psi_exact(R, Z) = ((R * Z / sc.elongation)^2 + (R^2 - sc.r0^2)^2 / 4) / (sc.a * sc.r0)^2
        for eq in (coarse, fine)
            function rz(p, t)
                r, eta = sqrt(eq.rzphi_rsquared((p, t))), 2π * (t + eq.rzphi_offset((p, t)))
                return eq.ro + r * cos(eta), eq.zo + r * sin(eta)
            end
            # Measured: 1.4e-5 (the floor of the ψ(R, Z) spline) with common SFL abscissae, ≥ 4.2e-4 with per-surface resampling.
            @test maximum(abs(psi_exact(rz(p, t)...) - p) for p in psis, t in thetas) < 1e-4
        end
    end

    @testset "EFIT: resampled SFL knots lie on their flux surface" begin
        efit_file = joinpath(@__DIR__, "test_data", "CHEASE_test_data", "EQDSK_COCOS_02")
        efit_eq(jac="boozer") = Eq.PlasmaEquilibrium(
            Eq.EquilibriumConfig(; eq_filename=efit_file, eq_type="efit",
                jac_type=jac, grid_type="core_edge_packed", psilow=0.01, psihigh=0.994, mpsi=64, mtheta=128)
        )
        direct = efit_eq()

        # Equal-arc uses Bp in the SFL weight (power_bp = 1). The knot average of J is dV/dψ to rounding, because J is the
        # θ-derivative of a periodic fit.
        direct_ea = efit_eq("equal_arc")
        dVdpsi_err = maximum(eachindex(direct_ea.rzphi_xs)) do i
            J_avg = sum(@view(direct_ea.rzphi_jac.nodal_derivs.partials[1, i, 1:128])) / 128
            abs(J_avg - direct_ea.profiles.dVdpsi_spline.y[i]) / abs(direct_ea.profiles.dVdpsi_spline.y[i])
        end
        @test dVdpsi_err < 1e-12

        # Resampled SFL knots are projected onto ψ = const along their ray.
        function knot_err(eq, raw_in)
            err = 0.0
            for i in eachindex(eq.rzphi_xs), j in eachindex(eq.rzphi_ys)
                r = sqrt(eq.rzphi_rsquared.nodal_derivs.partials[1, i, j])
                eta = 2π * (eq.rzphi_ys[j] + eq.rzphi_offset.nodal_derivs.partials[1, i, j])
                psi_n = 1 - raw_in.psi_in((eq.ro + r * cos(eta), eq.zo + r * sin(eta))) / raw_in.psio
                err = max(err, abs(psi_n - eq.rzphi_xs[i]))
            end
            return err
        end
        raw = Eq.read_efit(Eq.EquilibriumConfig(; eq_filename=efit_file, eq_type="efit"))
        Eq.direct_position!(raw)
        @test knot_err(direct, raw) < 1e-11

        # Near-separatrix DIII-D trace at loose flux_surface_rtol = 1e-7 stays on ψ = const.
        d3d_file = joinpath(@__DIR__, "..", "examples", "DIIID-like_ideal_example", "TkMkr_D3Dlike_Hmode.geqdsk")
        dir_d3d = Eq.PlasmaEquilibrium(
            Eq.EquilibriumConfig(; eq_filename=d3d_file, eq_type="efit", jac_type="hamada",
                grid_type="core_edge_packed", psilow=0.01, psihigh=0.9995, mpsi=32, mtheta=64, flux_surface_rtol=1e-7)
        )
        raw_d3d = Eq.read_efit(Eq.EquilibriumConfig(; eq_filename=d3d_file, eq_type="efit"))
        Eq.direct_position!(raw_d3d)
        @test knot_err(dir_d3d, raw_d3d) < 1e-11

        # The refine solver throws rather than returning silently when Newton stalls at a stationary point (∇ψ = 0 at axis).
        params = Eq.FieldLineDerivParams(dir_d3d.ro, dir_d3d.zo, raw_d3d.psi_in, raw_d3d.sq_in,
            Eq.FastInterpolations.deriv1(raw_d3d.sq_in), raw_d3d.psio, 0, 0, 0, 0, Eq.DirectBField())
        @test_throws Eq.Roots.ConvergenceFailed Eq.direct_refine(0.0, 0.0, 0.5 * raw_d3d.psio, params)
    end
end
