using StaticArrays: SVector

@testset "Vacuum fields (2D)" begin
    V = GeneralizedPerturbedEquilibrium.Vacuum

    # D-shaped plasma; truth χ = ∫cos(nφ)/|x − x_ring(φ)|dφ by direct φ-quadrature, independent of `green`
    # (512-point periodic trapezoid: rings stay ≳ 0.3 from targets, so it is converged to ~1e-11 at n = 20)
    M, n = 256, 2
    θ = 2π .* (0:(M-1)) ./ M
    dshape(a; t=θ, R0=1.7) = (R0 .+ a .* cos.(t .+ 0.41 .* sin.(t)), 1.8a .* sin.(t))
    plasma = PlasmaGeometry(dshape(0.6)...)
    function ring_field(R, Z, rings; n=n)
        sum(rings) do (R1, Z1)
            f(φ) = (d2 = R^2 + R1^2 - 2R * R1 * cos(φ) + (Z - Z1)^2;
            c = cos(n * φ);
            SVector(c / sqrt(d2), -c * (R - R1 * cos(φ)) / d2^1.5, -c * (Z - Z1) / d2^1.5))
            sum(f, 2π .* (0:511) ./ 512) .* (2π / 512)
        end
    end
    # Exact nodal densities χ and normal-flux density b = R|∂_θx|B·n̂
    function densities(c, rings; n=n)
        t = [ring_field(c.x[j], c.z[j], rings; n) for j in eachindex(c.x)]
        return getindex.(t, 1), [c.x[j] * (c.dz_dθ[j] * t[j][2] - c.dx_dθ[j] * t[j][3]) for j in eachindex(c.x)]
    end
    # Targets along ±n̂ at nodes and mid-intervals, d/h ∈ [1e-4, 20]
    function normal_lines(c, sgn; dh=10 .^ range(-4, log10(20); length=12))
        pts = [
            (X + sgn * q * 2π / M * Zt, Z - sgn * q * 2π / M * Xt)
            for t0 in 2π .* ((0:3) ./ 4 .+ isodd.(0:3) .* 0.5 / M) for (X, Z, Xt, Zt) in (V.curve_point(c, t0),) for q in dh
        ]
        return first.(pts), last.(pts)
    end
    # max |ΔB| / max_S|B| over targets with region `reg`
    function field_error(f, R, Z, rings, reg; c=plasma, n=n)
        Bs = maximum(hypot(t[2], t[3]) for t in ring_field.(c.x, c.z, Ref(rings); n))
        maximum(i -> (t = ring_field(R[i], Z[i], rings; n);
            hypot(f.B_R[i] - t[2], f.B_Z[i] - t[3], n * (f.χ[i] - t[1]) / R[i]) / Bs), findall(==(reg), f.region))
    end
    inner, outer = [(1.85, 0.10)], [(3.1, 0.5)]
    R, Z = normal_lines(plasma, 1)

    @testset "green_gradients" begin
        pc = V.get_pn_quad_cache(n)
        x, z, xs, zs, xθ, zθ = 1.9, 0.3, 1.6, -0.2, 0.3, 0.5
        K6 = V.green_gradients(x, z, xs, zs, xθ, zθ, n; pn_cache=pc)
        G_n, coupling_n, _ = V.green(x, z, xs, zs, xθ, zθ, n; pn_cache=pc)
        @test K6[1] ≈ G_n rtol = 1e-14
        @test K6[4] ≈ -2π * coupling_n rtol = 1e-14
        @test K6[1] ≈ ring_field(x, z, [(xs, zs)])[1] rtol = 1e-10
        δ = 1e-5
        K(a, b, c, d) = V.green_gradients(a, b, c, d, xθ, zθ, n; pn_cache=pc)
        fd(f) = (f(δ) - f(-δ)) / 2δ
        @test K6[2] ≈ fd(e -> K(x + e, z, xs, zs)[1]) rtol = 1e-8
        @test K6[3] ≈ fd(e -> K(x, z + e, xs, zs)[1]) rtol = 1e-8
        @test K6[4] ≈ xs * (zθ * fd(e -> K(x, z, xs + e, zs)[1]) - xθ * fd(e -> K(x, z, xs, zs + e)[1])) rtol = 1e-8
        @test K6[5] ≈ fd(e -> K(x + e, z, xs, zs)[4]) rtol = 1e-7
        @test K6[6] ≈ fd(e -> K(x, z + e, xs, zs)[4]) rtol = 1e-7
        # coincidence guard: green_gradients returns zero instead of NaN when obs == source
        @test iszero(V.green_gradients(x, z, x, z, xθ, zθ, n; pn_cache=pc))
        # high n: Gaussian-quadrature branch of the Legendre functions
        pc20 = V.get_pn_quad_cache(20)
        K20 = V.green_gradients(x, z, xs, zs, xθ, zθ, 20; pn_cache=pc20)
        @test K20[2] ≈ (V.green_gradients(x + δ, z, xs, zs, xθ, zθ, 20; pn_cache=pc20)[1] -
                        V.green_gradients(x - δ, z, xs, zs, xθ, zθ, 20; pn_cache=pc20)[1]) / 2δ rtol = 1e-6
    end

    @testset "VacuumFieldOperator" begin
        x, z = dshape(0.6)
        inputs = VacuumInput(; x, z, ν=0.1 .* sin.(θ), mtheta_in=M, m_modes=collect(-8:12), n_modes=[1, 2], mtheta=M)
        for compute_Iv in (true, false)
            op = VacuumFieldOperator(inputs; n=1, compute_Iv)
            @test size(op.chi_ext) == (M, 21)
            @test !isempty(op.chi_int) == compute_Iv
        end
        @test_throws ArgumentError VacuumFieldOperator(inputs)
        @test_throws ArgumentError VacuumFieldOperator(inputs; n=3)
        inputs3d = VacuumInput(; x, z, ν=zero(θ), mtheta_in=M, m_modes=[1], n_modes=[1], mtheta=16, nzeta=4)
        @test_throws ArgumentError VacuumFieldOperator(inputs3d; n=1)
    end

    @testset "T1a: exact densities, exterior down to the surface" begin
        χ, b = densities(plasma, inner)
        f = vacuum_field(plasma, n, χ, b, R, Z)
        @test all(==(1), f.region)
        @test field_error(f, R, Z, inner, 1) < 1e-7
        @test f.B_φ ≈ -im * n .* f.χ ./ R
        f_empty = vacuum_field(plasma, n, χ, b, Float64[], Float64[])
        @test isempty(f_empty.χ) && isempty(f_empty.region)
        @test_throws ArgumentError vacuum_field(plasma, 0, χ, b, R, Z)
        @test_throws ArgumentError vacuum_field(plasma, n, χ, b, [-0.1], [0.0])
        @test_throws DimensionMismatch vacuum_field(plasma, n, χ, b, R[1:2], Z[1:3])
    end

    @testset "T1a: exact densities, interior" begin
        χ, b = densities(plasma, outer)
        Ri, Zi = normal_lines(plasma, -1; dh=10 .^ range(-4, log10(5); length=12))
        f = vacuum_field(plasma, n, χ, b, Ri, Zi; interior=true)
        @test all(==(0), f.region)
        @test field_error(f, Ri, Zi, outer, 0) < 1e-7
        @test all(iszero, vacuum_field(plasma, n, χ, b, R, Z; interior=true).χ)
    end

    @testset "T3: surface limit and zone continuity" begin
        χ, b = densities(plasma, inner)
        j = 20
        J = hypot(plasma.dx_dθ[j], plasma.dz_dθ[j])
        nR, nZ = plasma.dz_dθ[j] / J, -plasma.dx_dθ[j] / J
        at(q) = vacuum_field(plasma, n, χ, b, [plasma.x[j] + q * J * 2π / M * nR], [plasma.z[j] + q * J * 2π / M * nZ])
        f0 = at(1e-10)  # just outside: a target on the node has a round-off sign of d
        @test f0.χ[1] ≈ χ[j] rtol = 1e-9
        @test f0.B_R[1] * nR + f0.B_Z[1] * nZ ≈ b[j] / (plasma.x[j] * J) rtol = 1e-9
        Bs = maximum(abs, b ./ (plasma.x .* hypot.(plasma.dx_dθ, plasma.dz_dθ)))
        for q in (V._NEAR_ZONE, V.NEAR_GAP)
            lo, hi = at(q * (1 - 1e-9)), at(q * (1 + 1e-9))
            @test hypot(lo.B_R[1] - hi.B_R[1], lo.B_Z[1] - hi.B_Z[1]) < 1e-7 * Bs
        end
    end

    m = collect(-40:40)
    spectrum(b; ν=zeros(M)) = [(2π)^2 * sum(b .* cis.(-(mm .* θ .+ n .* ν))) / M for mm in m]
    inputs = VacuumInput(; x=plasma.x, z=plasma.z, ν=zeros(M), mtheta_in=M, m_modes=m, n_modes=[n], mtheta=M)

    @testset "T1b: solved densities through the flux spectrum" begin
        for (interior, rings) in ((false, inner), (true, outer))
            op = VacuumFieldOperator(inputs; compute_Iv=interior)
            Rt, Zt = interior ? normal_lines(plasma, -1; dh=10 .^ range(-4, log10(5); length=12)) : (R, Z)
            f = vacuum_field(op, spectrum(densities(plasma, rings)[2]), Rt, Zt; interior)
            # F8: the 2D single-layer matrix limits χ_s to O(h): ≈ 1.4e-5 exterior, 2.7e-5 interior at mtheta 256
            @test field_error(map(real, f), Rt, Zt, rings, interior ? 0 : 1) < 5e-5
        end
        # Nonzero toroidal-angle offset ν: verifies ζ = -ν phase convention in flux_basis
        ν_test = 0.25 .* sin.(θ)
        op_ν = VacuumFieldOperator(VacuumInput(; x=plasma.x, z=plasma.z, ν=ν_test, mtheta_in=M, m_modes=m, n_modes=[n], mtheta=M))
        f_ν = vacuum_field(op_ν, spectrum(densities(plasma, inner)[2]; ν=ν_test), R[1:12], Z[1:12])
        @test field_error(map(real, f_ν), R[1:12], Z[1:12], inner, 1) < 5e-5

        op = VacuumFieldOperator(inputs)
        Φ = spectrum(densities(plasma, inner)[2])
        f1, f2 = vacuum_field(op, Φ, R[1:4], Z[1:4]), vacuum_field(op, [Φ 2im .* Φ], R[1:4], Z[1:4])
        @test f2.B_R[:, 1] ≈ f1.B_R[:, 1] && f2.B_R[:, 2] ≈ 2im .* f1.B_R[:, 1]
        @test_throws ArgumentError vacuum_field(op, Φ, R, Z; interior=true)

        # Real cylindrical (R, ϕ, Z) points and R × ϕ × Z tensor grid
        ϕ_pts = [0.0, 0.3, 0.9, 1.7]
        f3d = vacuum_field(op, Φ, R[1:4], ϕ_pts, Z[1:4])
        @test f3d.B_R ≈ real.(f1.B_R .* cis.(-n .* ϕ_pts)) && f3d.B_φ ≈ real.(f1.B_φ .* cis.(-n .* ϕ_pts))
        @test_throws DimensionMismatch vacuum_field(op, Φ, R[1:4], ϕ_pts[1:2], Z[1:4])
        Rg, ϕg, Zg = [2.4, 2.6], [0.0, 0.5, 1.2], [-0.2, 0.3]
        g = vacuum_field_grid(op, [Φ 2im .* Φ], Rg, ϕg, Zg)
        @test size(g.B_R) == (2, 3, 2, 2) && size(g.region) == (2, 3, 2)
        pts = vec([(r, p, z) for r in Rg, p in ϕg, z in Zg])
        gd = vacuum_field(op, [Φ 2im .* Φ], first.(pts), getindex.(pts, 2), last.(pts))
        @test reshape(g.B_R, :, 2) ≈ gd.B_R && reshape(g.B_φ, :, 2) ≈ gd.B_φ && vec(g.region) == gd.region

        op_both = VacuumFieldOperator(inputs; compute_Iv=true)
        Rm = vcat(R[1:4], [1.8, 1.9])
        Zm = vcat(Z[1:4], [0.0, 0.1])
        fe = vacuum_field(op_both, Φ, Rm, Zm)
        fi = vacuum_field(op_both, Φ, Rm, Zm; interior=true)
        precomputed = [V.closest_point(op_both.plasma, Rm[i], Zm[i]) for i in eachindex(Rm)]
        fb = V._vacuum_field(op_both, Φ, Rm, Zm; both=true, targets=precomputed)
        @test fb.region == fe.region
        @test fb.B_R ≈ fe.B_R .+ fi.B_R && fb.B_Z ≈ fe.B_Z .+ fi.B_Z && fb.χ ≈ fe.χ .+ fi.χ
    end

    @testset "Reciprocity on offset curves" begin
        # ∮R(χ₁∂ₙχ₂ − χ₂∂ₙχ₁)dl = 0 for two exterior solutions, on curves at d/h in every zone
        (χ1, b1), (χ2, b2) = densities(plasma, inner), densities(plasma, [(1.6, -0.3), (1.9, 0.4)])
        for q in (0.05, 0.5, 2.0, 10.0)
            o = PlasmaGeometry(plasma.x .+ q * 2π / M .* plasma.dz_dθ, plasma.z .- q * 2π / M .* plasma.dx_dθ)
            f1, f2 = vacuum_field(plasma, n, χ1, b1, o.x, o.z), vacuum_field(plasma, n, χ2, b2, o.x, o.z)
            # R|∂_θx|∂ₙχ on the offset curve
            Bn(f) = o.x .* (o.dz_dθ .* f.B_R .- o.dx_dθ .* f.B_Z)
            @test abs(sum(f1.χ .* Bn(f2) .- f2.χ .* Bn(f1))) < 1e-8 * sum(abs.(f1.χ .* Bn(f2)))
        end
    end

    @testset "Reparametrized boundary, high n, small R" begin
        # non-uniform, shifted θ: same curve, densities resampled
        p2 = PlasmaGeometry(dshape(0.6; t=θ .+ 0.3 .* sin.(θ) .+ 0.7)...)
        f = vacuum_field(p2, n, densities(p2, inner)..., R, Z)
        @test field_error(f, R, Z, inner, 1; c=p2) < 2e-6
        for nn in (1, 20)
            f = vacuum_field(plasma, nn, densities(plasma, inner; n=nn)..., R, Z)
            @test field_error(f, R, Z, inner, 1; n=nn) < 1e-7
        end
        ps = PlasmaGeometry(dshape(0.6; R0=0.65)...)
        rs = [(0.75, 0.1)]
        Rs, Zs = normal_lines(ps, 1)
        keep = Rs .> 0.02
        f = vacuum_field(ps, n, densities(ps, rs)..., Rs[keep], Zs[keep])
        @test field_error(f, Rs[keep], Zs[keep], rs, 1; c=ps) < 1e-7
    end
end
