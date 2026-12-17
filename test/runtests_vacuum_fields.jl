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

@testset "Vacuum fields (3D)" begin
    V = GeneralizedPerturbedEquilibrium.Vacuum

    # Rotating ellipse, nfp 3 (stellarator symmetric unless `tilt` ≠ 0); field-period-0 input grid
    nfp = 3
    ell_R(θ, ζ; tilt=0.0) = 1 + 0.3cos(θ) + 0.08cos(θ - nfp * ζ) + tilt * sin(θ + nfp * ζ)
    ell_Z(θ, ζ) = 0.3sin(θ) - 0.08sin(θ - nfp * ζ)
    ell_r(θ, ζ; tilt=0.0) = SVector(ell_R(θ, ζ; tilt) * cos(ζ), ell_R(θ, ζ; tilt) * sin(ζ), ell_Z(θ, ζ))
    function ellipse(mt, nz; tilt=0.0, m_modes=[1], n_modes=[1])
        g = [(θ, ζ) for θ in 2π .* (0:(mt-1)) ./ mt, ζ in 2π / nfp .* (0:(nz-1)) ./ nz]
        return VacuumInput(;
            x=vec([ell_R(t...; tilt) * cos(t[2]) for t in g]),
            y=vec([ell_R(t...; tilt) * sin(t[2]) for t in g]),
            z=vec([ell_Z(t...) for t in g]),
            mtheta_in=mt, nzeta_in=nz, m_modes, n_modes, mtheta=mt, nzeta=nz, nfp
        )
    end
    # Truth: line sources on the circle R = R0 with density e^{−inφ}, one per (n, amplitude); class mod(n, nfp)
    function line_field(x, lines; R0=1.0)
        χ, B = zero(ComplexF64), zero(SVector{3,ComplexF64})
        for (n, a) in lines, φ in 2π .* (0:191) ./ 192
            r = x - SVector(R0 * cos(φ), R0 * sin(φ), 0.0)
            q = a * cis(-n * φ) * 2π / 192
            χ += q / sqrt(sum(abs2, r))
            B -= q * r / sqrt(sum(abs2, r))^3
        end
        return χ, B
    end
    node(A, j) = SVector(A[j, 1], A[j, 2], A[j, 3])
    # Point, outward unit normal and larger node spacing of the ellipse at fractional 0-based node (u, v)
    function foot(surf, u, v; tilt=0.0)
        r(θ, ζ) = ell_r(θ, ζ; tilt)
        θ, ζ, δ = 2π * u / surf.mtheta, 2π * v / surf.nzeta, 1e-6
        rθ, rζ = (r(θ + δ, ζ) - r(θ - δ, ζ)) / 2δ, (r(θ, ζ + δ) - r(θ, ζ - δ)) / 2δ
        return r(θ, ζ), -surf.normal_orient * normalize(rθ × rζ), max(norm(rθ) * 2π / surf.mtheta, norm(rζ) * 2π / surf.nzeta)
    end
    # Nodal χ and normal-flux density b = -B·surf.normal (outward)
    function densities(surf, lines; R0=1.0)
        t = [line_field(node(surf.r, j), lines; R0) for j in axes(surf.r, 1)]
        return first.(t), [sum(t[j][2] .* -node(surf.normal, j)) for j in axes(surf.r, 1)]
    end
    # Targets along ±n̂ at off-node points, d/h ∈ [1e-4, 20]
    function normal_lines(surf, sgn; dh=10 .^ range(-4, log10(20); length=10), tilt=0.0)
        T = SVector{3,Float64}[]
        for (u, v) in ((3.0, 2.0), (10.5, 7.3), (20.25, 30.6))
            y, n̂, h = foot(surf, u, v; tilt)
            append!(T, [y + sgn * q * h * n̂ for q in dh])
        end
        return T
    end
    cyl(x, B) = (φ = atan(x[2], x[1]);
    SVector(B[1]cos(φ) + B[2]sin(φ), -B[1]sin(φ) + B[2]cos(φ), B[3]))
    to_rφz(T) = ([hypot(x[1], x[2]) for x in T], [atan(x[2], x[1]) for x in T], [x[3] for x in T])
    Bsurf(surf, lines; R0=1.0) = maximum(norm(line_field(node(surf.r, j), lines; R0)[2]) for j in axes(surf.r, 1))

    lines = [(1, 1.0)]
    # 64 × 96 per period resolves the line field to 2e-6 down to the surface (3.9e-4 at 32 × 32)
    surf = V.PlasmaGeometry3D(V.expand_field_periods(ellipse(64, 96)))
    Bs = Bsurf(surf, lines)

    @testset "laplace_kernel_gradients and lagrange_derivative_weights" begin
        x, y, n = SVector(1.9, 0.2, 0.3), SVector(1.5, -0.1, -0.2), SVector(0.3, -0.4, 0.5)
        S, ∇S, D, ∇D = V.laplace_kernel_gradients(x, y, n)
        S0, D0 = V.laplace_kernel(x, y, n)
        @test S ≈ S0 && D ≈ D0
        δ = 1e-6
        for j in 1:3
            e = SVector(ntuple(i -> i == j ? δ : 0.0, 3))
            Sp, _, Dp, _ = V.laplace_kernel_gradients(x + e, y, n)
            Sm, _, Dm, _ = V.laplace_kernel_gradients(x - e, y, n)
            @test ∇S[j] ≈ (Sp - Sm) / 2δ rtol = 1e-8
            @test ∇D[j] ≈ (Dp - Dm) / 2δ rtol = 1e-8
        end
        @test all(iszero, V.laplace_kernel_gradients(x, x, n))
        @test sum(V.lagrange_derivative_weights(2.3, Val(9)) .* (0:8) .^ 3) ≈ 3 * 2.3^2 rtol = 1e-12
        @test sum(V.lagrange_derivative_weights(4.0, Val(9))) ≈ 0 atol = 1e-12
    end

    @testset "T1a: exact densities, exterior and interior down to the surface" begin
        χ, b = densities(surf, lines)
        T = normal_lines(surf, 1)
        f = vacuum_field(surf, χ, b, to_rφz(T)...)
        @test all(==(1), f.region)
        err = maximum(i -> norm(SVector(f.B_R[i], f.B_φ[i], f.B_Z[i]) - cyl(T[i], line_field(T[i], lines)[2])) / Bs, eachindex(T))
        @test err < 3e-6  # 2.0e-6
        # Real nodal densities return real Float64 arrays matching real.(f); empty targets and shape mismatches
        f_re = vacuum_field(surf, real.(χ), real.(b), to_rφz(T[1:4])...)
        @test eltype(f_re.B_R) === Float64 && f_re.B_R ≈ real.(f.B_R[1:4]) && f_re.B_φ ≈ real.(f.B_φ[1:4])
        f_empty = vacuum_field(surf, χ, b, Float64[], Float64[], Float64[])
        @test isempty(f_empty.χ) && isempty(f_empty.region)
        @test_throws DimensionMismatch vacuum_field(surf, χ, b, [1.5], [0.0, 0.1], [0.0])

        Ti = normal_lines(surf, -1; dh=[0.01, 0.5, 2.0])
        @test all(==(0), vacuum_field(surf, χ, b, to_rφz(Ti)...).region)
        Tf = [SVector(0.0, 0.0, 0.0), SVector(1.0, 0.0, 0.01), SVector(3.0, 1.0, 0.5)]
        @test vacuum_field(surf, χ, b, to_rφz(Tf)...).region == [1, 0, 1]
        # Interior field from an exterior ring at R0 = 1.65
        χi, bi = densities(surf, lines; R0=1.65)
        fi = vacuum_field(surf, χi, bi, to_rφz(Ti)...; interior=true)
        @test all(==(0), fi.region)
        Bsi = Bsurf(surf, lines; R0=1.65)
        erri = maximum(i -> norm(SVector(fi.B_R[i], fi.B_φ[i], fi.B_Z[i]) - cyl(Ti[i], line_field(Ti[i], lines; R0=1.65)[2])) / Bsi, eachindex(Ti))
        @test erri < 1.5e-5
        # Closest point off the nodes: exact in the normal-line zone (0.2 h, where the foot point anchors the field), and to
        # well within a cell at 3 h, where it only centres the polar correction
        s1 = V._FieldSource3D(surf, 1, reshape(χ, :, 1), reshape(b, :, 1))
        patch = Matrix{V.SurfacePoint}(undef, size(s1.quad.Uθ_patch, 1), size(s1.quad.Uθ_patch, 1))
        y0, n̂0, h0 = foot(surf, 0.35, 1.4)
        for (q, tol) in ((0.2, 1e-10), (3.0, 1e-2))
            x_near = y0 + q * h0 * n̂0
            nn = V.nearest_source_node(s1.quad, x_near)
            cp0 = V.closest_source_point!(patch, s1.quad, x_near, nn.i, nn.j)
            @test norm(cp0.foot - y0) < tol * h0
            @test cp0.signed_d ≈ q * h0 rtol = 1e-6
        end
        # Anisotropic grid (hζ/hθ ≈ 7 on 128 × 32/period): physically circular patch radii keep near-field accuracy
        surf_aniso = V.PlasmaGeometry3D(V.expand_field_periods(ellipse(128, 32)))
        χa, ba = densities(surf_aniso, lines)
        ya, n̂a, ha = foot(surf_aniso, 21.0, 7.3)
        Ta = [ya + q * ha * n̂a for q in (0.1, 0.25, 0.5)]
        fa = vacuum_field(surf_aniso, χa, ba, to_rφz(Ta)...)
        erra = maximum(i -> norm(SVector(fa.B_R[i], fa.B_φ[i], fa.B_Z[i]) - cyl(Ta[i], line_field(Ta[i], lines)[2])) / Bs, eachindex(Ta))
        @test erra < 1e-5
    end

    @testset "T3: surface limit and zone continuity" begin
        χ, b = densities(surf, lines)
        # Node (5, 7) (0-based (4, 6)): just outside reproduces the nodal densities, and zone edges stay continuous
        j = 5 + surf.mtheta * 6
        y, N = node(surf.r, j), -node(surf.normal, j)
        n̂ = N / norm(N)
        h = max(norm(node(surf.dr_dθ, j)) * 2π / surf.mtheta, norm(node(surf.dr_dζ, j)) * 2π / surf.nzeta)
        f0 = vacuum_field(surf, χ, b, to_rφz([y + 1e-10 * h * n̂])...)
        @test f0.χ[1] ≈ χ[j] rtol = 1e-9
        @test sum(SVector(f0.B_R[1], f0.B_φ[1], f0.B_Z[1]) .* cyl(y, n̂)) ≈ b[j] / norm(N) rtol = 1e-8
        for q in (V._NEAR_ZONE, V.NEAR_GAP)
            T = [y + q * (1 - 1e-9) * h * n̂, y + q * (1 + 1e-9) * h * n̂]
            f = vacuum_field(surf, χ, b, to_rφz(T)...)
            @test hypot(f.B_R[1] - f.B_R[2], f.B_φ[1] - f.B_φ[2], f.B_Z[1] - f.B_Z[2]) < 1e-6 * Bs
        end
    end

    # Flux spectrum of the truth on the full torus
    function spectrum(op, lines; R0=1.0)
        surf = op.plasma
        _, b = densities(surf, lines; R0)
        mpert = size(op.flux_basis, 2) ÷ length(op.n_modes)
        θ = [2π * mod(j - 1, surf.mtheta) / surf.mtheta for j in eachindex(b)]
        ζ = [2π * ((j - 1) ÷ surf.mtheta) / surf.nzeta for j in eachindex(b)]
        m_modes = round.(Int, imag.(log.(op.flux_basis[2, 1:mpert] ./ op.flux_basis[1, 1:mpert])) ./ (2π / surf.mtheta))
        return [sum(b .* cis.(-(m .* θ .- n .* ζ))) * 4π^2 / length(b) for n in op.n_modes for m in m_modes]
    end
    function solved_error(op, lines; interior=false, R0=1.0, tilt=0.0)
        T = normal_lines(op.plasma, interior ? -1 : 1; dh=10 .^ range(-3, log10(interior ? 2 : 20); length=6), tilt)
        f = vacuum_field(op, spectrum(op, lines; R0), to_rφz(T)...; interior)
        return maximum(i -> norm(SVector(f.B_R[i], f.B_φ[i], f.B_Z[i]) - real.(cyl(T[i], line_field(T[i], lines; R0)[2]))), eachindex(T)) /
               Bsurf(op.plasma, lines; R0)
    end

    @testset "T1b: solved densities through the flux spectrum" begin
        # Stellarator-symmetric class 1, truncated at |m| ≤ 14: B error tracks the b truncation (2e-3)
        inp = ellipse(32, 32; m_modes=collect(-14:14), n_modes=collect(-11:3:13))
        op = VacuumFieldOperator(inp; compute_Iv=true)
        @test op isa VacuumFieldOperator{V.PlasmaGeometry3D}
        @test solved_error(op, lines) < 3e-3
        @test solved_error(op, lines; interior=true, R0=2.0) < 3e-3
        # Self-conjugate class k = 0 (n = 3 on nfp = 3, stellarator-symmetric: exercises both StellSymBasis blocks)
        inp0 = ellipse(32, 32; m_modes=collect(-14:14), n_modes=collect(-15:3:15))
        @test solved_error(VacuumFieldOperator(inp0), [(3, 1.0 + 0.5im)]) < 3e-3
        # Conjugate classes 1 and 2 together, on a non-symmetric boundary
        both = [(1, 1.0), (-1, 0.5im)]
        inp2 = ellipse(32, 32; tilt=0.02, m_modes=collect(-14:14), n_modes=sort([collect(-11:3:13); collect(-13:3:14)]))
        full = V.expand_field_periods(inp2)
        ps2 = V.PlasmaGeometry3D(full)
        @test V.stell_sym_map(ps2, V.WallGeometry3D(full, ps2, nothing), nfp) === nothing
        @test solved_error(VacuumFieldOperator(inp2), both; tilt=0.02) < 3e-3
        @test_throws ArgumentError vacuum_field(VacuumFieldOperator(inp), spectrum(op, lines), [1.0], [0.0], [0.0]; interior=true)
        @test_throws DimensionMismatch vacuum_field(op, zeros(ComplexF64, 2), [1.5], [0.0], [0.0])
    end

    @testset "One-period synthesis ≡ direct evaluation" begin
        inp = ellipse(24, 24; m_modes=collect(-8:8), n_modes=[-5, -2, 1, 2, 4])
        op = VacuumFieldOperator(inp; compute_Iv=true)
        Φ = [spectrum(op, [(1, 1.0), (2, 0.3)]) spectrum(op, [(-2, 1.0)])]
        Rg, φg, Zg = [1.0, 1.45, 1.6], 2π .* (0:8) ./ 9 .+ 0.1, [-0.1, 0.2]
        pts = vec([(r, p, z) for r in Rg, p in φg, z in Zg])
        for interior in (false, true)
            g = vacuum_field_grid(op, Φ, Rg, φg, Zg; interior)
            d = vacuum_field(op, Φ, first.(pts), getindex.(pts, 2), last.(pts); interior)
            @test size(g.B_R) == (3, 9, 2, 2)
            for c in (:χ, :B_R, :B_φ, :B_Z)
                @test reshape(getfield(g, c), :, 2) ≈ getfield(d, c) rtol = 1e-12
            end
            @test vec(g.region) == d.region
        end
        # -0.0 vs 0.0 deduplication near a period boundary (2π ≡ 0 mod 2π)
        g0 = vacuum_field_grid(op, Φ, Rg, [0.0, 2π - 1e-13], Zg)
        @test g0.B_R[:, 1, :, :] ≈ g0.B_R[:, 2, :, :] rtol = 1e-10
    end

    @testset "2D ≡ 3D on an axisymmetric boundary" begin
        M, n = 64, 2
        θ = 2π .* (0:(M-1)) ./ M
        x, z = 1.7 .+ 0.6 .* cos.(θ .+ 0.41 .* sin.(θ)), 1.08 .* sin.(θ)
        m = collect(-12:12)
        op2 = VacuumFieldOperator(VacuumInput(; x, z, ν=zeros(M), mtheta_in=M, m_modes=m, n_modes=[n], mtheta=M))
        op3 = VacuumFieldOperator(VacuumInput(; x, z, ν=zeros(M), mtheta_in=M, m_modes=m, n_modes=[n], mtheta=M, nzeta=48))
        Φ = ComplexF64[mm == 3 ? 1.0 : mm == 1 ? 0.4im : 0.0 for mm in m]
        R, Z, φ = [2.5, 2.45, 1.0, 1.75], [0.0, 0.6, 0.1, 1.3], [0.0, 0.4, 1.0, 2.0]
        f2 = vacuum_field(op2, Φ, R, φ, Z)
        f3 = vacuum_field(op3, Φ, R, φ, Z)
        Bmax = maximum(hypot.(f2.B_R, f2.B_φ, f2.B_Z))
        for (a, b) in ((f2.B_R, f3.B_R), (f2.B_Z, f3.B_Z), (f2.B_φ, f3.B_φ))
            @test maximum(abs, a .- b) < 2e-4 * Bmax
        end
        g2 = vacuum_field_grid(op2, Φ, [2.45, 2.5], [0.0, 0.4], [0.0, 0.6])
        g3 = vacuum_field_grid(op3, Φ, [2.45, 2.5], [0.0, 0.4], [0.0, 0.6])
        @test maximum(abs, g2.B_R .- g3.B_R) < 2e-4 * Bmax
    end
end
