include(joinpath(@__DIR__, "verification", "solovev_ideal.jl"))

@testset "Analytic n=3 Solov'ev ideal response" begin
    ref = SolovevIdeal.reference
    psi_s = 0.6632835361644967
    @testset "Projection of the closed form in $coord" for coord in ("hamada", "pest", "boozer")
        @test ref(0.1, 1.0, 1:1; jac_type=coord).q ≈ 1.5585564733421204
        @test ref(0.2, 1.0, 1:1; jac_type=coord).q ≈ 1.7671359545244778
        at_surface = ref(0.2, psi_s, 5:5; jac_type=coord)
        @test at_surface.q ≈ 5 / 3 atol = 1e-13
        xi5 = (; hamada=0.3020526453008091, pest=0.228336125791416, boozer=0.240713608569)
        @test only(at_surface.xi) ≈ xi5[Symbol(coord)] atol = 1e-11
        @test abs(only(at_surface.flux)) < 1e-12
        modes = -10:16
        for psi in (0.25, 0.64, 0.7225, 1.0)
            r = ref(0.2, psi, modes; jac_type=coord)
            @test r.flux ≈ -im * 0.2^2 .* (modes .- 3 * r.q) .* r.xi rtol = 1e-12
        end
    end

    @testset "Ideal $alg, $coord, analytic metric = $exact" for alg in (Forward(), Riccati()),
        (coord, exact) in (("pest", false), ("hamada", true), ("pest", true), ("boozer", true))

        settings = (; alg, jac_type=coord, geometry_method=exact ? "analytic" : "numerical", width=exact ? (11, 5) : (5, 5))
        @testset "Nonresonant a = 0.1" begin
            ffs = SolovevIdeal.run_case(0.1; settings...)
            @test isempty(ffs.surfaces)
            result = SolovevIdeal.compare(ffs, 0.1)
            @test maximum(t.xi for t in result.interior) < 5e-6
            @test maximum(t.flux for t in result.interior) < 5e-6
        end

        @testset "Ideal Frobenius crossing at q = 5/3" begin
            ffs = SolovevIdeal.run_case(0.2; settings...)
            @test ffs.closure === :ideal
            surface = only(ffs.surfaces)
            @test surface.psifac ≈ psi_s atol = 1e-9
            @test surface.q1 ≈ 0.2806478736818518 rtol = 1e-6
            if exact
                metric = ffs.metric
                i = searchsortedfirst(metric.xs, psi_s)
                j = metric.mtheta ÷ 5
                p = Equilibrium.metric_derivatives_at(ffs.equil, metric.xs[i], metric.ys[j] / (2π))
                @test metric.fs[i, j, 7] ≈ p.J rtol = 1e-13
                @test metric.fs[i, j, 8] ≈ p.dJ[1] rtol = 1e-13
                @test metric.fs[i, j, 1:6] ≈ p.g[[1, 5, 9, 8, 3, 2]] / p.J rtol = 1e-11
            end
            result = SolovevIdeal.compare(ffs, 0.2)
            @test maximum(t.xi for t in result.interior) < (exact ? 5e-6 : 6e-5)
            @test maximum(t.flux for t in result.interior) < (exact ? 5e-6 : 1.5e-4)
            distance = ffs.control.singfac_min / abs(3 * surface.q1)
            for (sig, side) in zip((-1, 1), result.crossing)
                @test side.psi ≈ surface.psifac + sig * distance atol = 1e-12
                @test side.xi < 1e-3
                @test side.derivative < 6e-3
                @test side.big < 1e-10
                @test side.small < 1e-2
            end
        end
    end
end
