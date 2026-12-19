@testset "Trapped fraction" begin
    using GeneralizedPerturbedEquilibrium.Utilities.TrappedFraction: trapped_fraction, trapped_fraction_nodes,
        HirshmanSigmar, LinLiuMiller

    # Model surface |B| = 1/(1 + ε cos θ) on a uniform θ grid; reference f_t from an adaptive QuadGK integral in λ.
    theta = range(0, 2π; length=4097)[1:end-1]
    w = ones(length(theta))
    model_B(eps) = @. 1 / (1 + eps * cos(theta))

    @testset "exact pitch-angle integral" begin
        refs = ((0.6, 0.852350745554), (0.36, 0.729882018970), (0.27, 0.659837024682), (0.124, 0.482295253813),
            (0.05, 0.318778452240), (1e-2, 0.145562849918), (1e-4, 0.014623642822), (1e-6, 0.001462424358))
        for (eps, ft_ref) in refs
            B = model_B(eps)
            @test sum(trapped_fraction_nodes(minimum(B) / maximum(B))[2]) ≈ 0.5 atol = 1e-14   # ∫₀¹ λ dλ
            ft = trapped_fraction(B, w)
            @test isapprox(ft, ft_ref; atol=1e-10)
            # Weak trapping (f_t ≈ 1.46√ε) needs the panels: doubling the nodes per panel must not move f_t.
            @test isapprox(trapped_fraction(B, w, HirshmanSigmar(; n=32)), ft; atol=1e-10)
            eps >= 0.05 || continue
            @test isapprox(trapped_fraction(B, w, LinLiuMiller()), ft; atol=1e-3)
        end
        # Independent small-ε limit f_t → C√ε + O(ε^3/2), C = ¾∫₀^∞ [y^(-1/2) − 1/⟨√(y + 1 + cos θ)⟩] dy from the layer at λ → 1.
        for eps in (1e-5, 1e-6, 1e-7)
            @test isapprox(trapped_fraction(model_B(eps), w) / sqrt(eps), 1.4624249524405; atol=eps)
        end
        # Uniform |B|: no trapped particles, and a single panel integrates the polynomial integrand exactly.
        @test trapped_fraction(ones(length(theta)), w) ≈ 0.0 atol = 1e-14
    end

    @testset "samples and weights" begin
        B = model_B(0.3)
        for method in (HirshmanSigmar(), LinLiuMiller())
            ft = trapped_fraction(B, w, method)
            # Only the normalized average enters: scaling the weights or |B| leaves f_t unchanged.
            @test trapped_fraction(B, 3.7 .* w, method) ≈ ft rtol = 1e-13
            @test trapped_fraction(2.5 .* B, w, method) ≈ ft rtol = 1e-13
        end
        # The weights carry the quadrature: a non-uniform grid θ(s) = s + a sin s with weights dθ/ds gives the same f_t.
        # Exact method only; the Lin-Liu & Miller lower bound has a √(1 − h) kink at B_max, so its θ sum is second order.
        s = theta
        @test isapprox(trapped_fraction(@.(1 / (1 + 0.3 * cos(s + 0.4 * sin(s)))), @.(1 + 0.4 * cos(s))), trapped_fraction(B, w); atol=1e-12)
        @test_throws ArgumentError trapped_fraction(B, w[1:end-1])
        @test_throws ArgumentError trapped_fraction(-B, w)
        @test_throws ArgumentError trapped_fraction(B, zero(w))
        @test_throws "is removed" trapped_fraction(1.0, 1.1, 0.9, 1.2)
    end
end
