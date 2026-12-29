using QuadGK: quadgk

@testset "Solov'ev flux-coordinate geometry" begin
    psi_s = 0.6632835361644967
    @testset "Geometry selection and radial re-form" begin
        src = Equilibrium.SolovevConfig(; a=0.38, r0=1.7, elongation=1.6, q0=1.8, f0fac=1.1)
        opts = (; mpsi=48, mtheta=64)
        @test_throws ArgumentError PlasmaEquilibrium(src; opts..., geometry_method="unknown")
        @test_throws ArgumentError PlasmaEquilibrium(src; opts..., geometry_method="analytic", jac_type="equal_arc")
        fallback = PlasmaEquilibrium(src; opts..., geometry_method="auto", jac_type="equal_arc")
        @test fallback.params.geometry_method_resolved == "numerical"
        @test PlasmaEquilibrium(src; opts...).params.geometry_method_resolved == "numerical"
        for jac_type in ("hamada", "pest", "boozer")
            eq = PlasmaEquilibrium(src; opts..., jac_type, geometry_method="auto")
            @test eq.params.geometry_method_resolved == "analytic"
            nodes = collect(range(first(eq.rzphi_xs), last(eq.rzphi_xs); length=73))
            other = Equilibrium.reform(eq, nodes)
            @test other.params.geometry_method_resolved == "analytic"
            @test other.rzphi_xs == nodes
            for (s, t) in ((0.12, 0.137), (0.83, 0.689))
                p = Equilibrium.geometry_at(eq, s, t)
                @test Equilibrium.geometry_at(other, s, t) == p
                @test (1 - eq.flux_map((p.R, p.Z)) / eq.psio) ≈ s atol = 1e-13
                @test Equilibrium.metric_at(eq, s, t).J ≈ p.J
                @test Equilibrium.flux_surface_metric(eq, s, t).r ≈ p.R
                @test eq.rzphi_nu((s, t)) ≈ p.nu
            end
            s = nodes[11]
            rho = src.a * sqrt(s) / src.r0
            pitch = first(quadgk(u -> (1 + 2 * rho * cos(u))^(-1.5), 0, π; rtol=1e-13)) / π
            @test other.profiles.q_spline(s) ≈ src.q0 * src.f0fac * pitch rtol = 1e-12
            # Independently trace the same elongated surface at common grid nodes.
            traced = PlasmaEquilibrium(src; jac_type, mpsi=48, mtheta=256, geometry_method="numerical")
            for t in (0.125, 0.25, 0.625)
                x = traced.rzphi_xs[33]
                p = Equilibrium.geometry_at(eq, x, t)
                n = Equilibrium.geometry_at(traced, x, t)
                @test [p.R, p.Z, p.nu] ≈ [n.R, n.Z, n.nu] atol = 2e-7
                @test p.J ≈ n.J rtol = 2e-6
            end
            # The field transform uses the exact derivatives even between equilibrium knots.
            trans = PerturbedEquilibrium._build_rzphi_geometry(eq, [0.413], 16)
            p = Equilibrium.geometry_at(eq, 0.413, 0.1875)
            @test trans.J_theta[4, 1] ≈ p.J rtol = 1e-13
            @test trans.t33[4, 1] ≈ -1 / (2π * p.R)
            dR = (Equilibrium.geometry_at(eq, 0.41301, 0.1875).R - Equilibrium.geometry_at(eq, 0.41299, 0.1875).R) / 2e-5
            @test trans.t11[4, 1] ≈ dR atol = 1e-9
        end
    end

    @testset "Metric and partials in $coord" for coord in ("hamada", "pest", "boozer")
        src = Equilibrium.SolovevConfig(; a=0.2, q0=1.5, b0fac=3.0, elongation=1.0)
        eq = PlasmaEquilibrium(src; geometry_method="analytic", jac_type=coord, mpsi=48, mtheta=64)
        point(s, t) = merge(Equilibrium.geometry_at(eq, s, t), Equilibrium.metric_derivatives_at(eq, s, t))
        function position(s, t, zeta)
            p = point(s, t)
            phi = 2π * zeta + p.nu
            return [p.R * cos(phi), p.R * sin(phi), p.Z]
        end
        h = 1e-5
        diff4(f) = (f(-2h) - 8 * f(-h) + 8 * f(h) - f(2h)) / (12h)
        for (s, t) in ((0.08, 0.0), (psi_s, 0.23), (0.99, 0.5), (0.4, 0.82))
            p = point(s, t)
            basis = hcat(diff4(x -> position(s + x, t, 0)), diff4(x -> position(s, t + x, 0)), diff4(x -> position(s, t, x)))
            @test p.g ≈ basis' * basis rtol = 1e-9
            @test p.J ≈ abs(det(basis)) rtol = 1e-9
            @test p.ds ≈ diff4(x -> point(s + x, t).g) rtol = 1e-8
            @test p.dt ≈ diff4(x -> point(s, t + x).g) rtol = 1e-8 atol = 1e-8
            @test p.dJ ≈ [diff4(x -> point(s + x, t).J), diff4(x -> point(s, t + x).J)] atol = 1e-9
            Jst = diff4(x -> point(s, t + x).dJ[1])
            @test eq.rzphi_jac((s, t); deriv=DerivOp(1, 1)) ≈ Jst atol = 1e-8
            if coord == "hamada"
                @test p.J == point(s, 0.0).J
                @test p.dJ[2] == 0
            elseif coord == "pest"
                @test p.nu == 0
                @test p.g[1:2, 3] == zeros(2)
            else
                B2 = x -> (2 * x.R * x.Z)^2 + (3 / x.R)^2 + (1 - x.R^2 - 2 * x.Z^2)^2
                outboard = point(s, 0.0)
                @test p.J * B2(p) ≈ outboard.J * B2(outboard) rtol = 1e-12
                @test abs(diff4(x -> B2(point(s, t + x))) * p.J + p.dJ[2] * B2(p)) < 1e-8
            end
        end
    end
end
