using GeneralizedPerturbedEquilibrium: Vacuum
using QuadGK: quadgk
using HDF5: h5open
using AdaptiveArrayPools: @with_pool, ones!
using GeneralizedPerturbedEquilibrium.Vacuum: ConformalWall, EllipticalWall, DeeWall, ModDeeWall, FileWall

@testset "Vacuum.jl Unit Tests" begin

    @testset "Vacuum.jl (2D)" begin

        @testset "VacuumInput" begin
            @testset "default constructor" begin
                vac = VacuumInput()
                @test vac.x == Float64[]
                @test vac.y == Float64[]
                @test vac.z == Float64[]
                @test vac.ν == Float64[]
                @test vac.mtheta_in == 0
                @test vac.nzeta_in == 1
                @test vac.m_modes == [1]
                @test vac.n_modes == [1]
                @test vac.mtheta == 1
                @test vac.nzeta == 1
            end

            @testset "keyword constructor" begin
                vac = VacuumInput(; mtheta=32, m_modes=[1, 2, 3], n_modes=[2, 3], nzeta=1)
                @test vac.mtheta == 32
                @test length(vac.m_modes) == 3
                @test vac.m_modes[1] == 1
                @test vac.n_modes[1] == 2
                @test length(vac.n_modes) == 2
                @test vac.nzeta == 1
            end
        end

        @testset "WallSettings" begin
            @test Vacuum.parse_wall(nothing) === nothing
            for (shape, T) in Vacuum.WALL_SHAPES
                params = Dict{String,Any}("shape" => shape)
                shape == "file" && (params["file"] = "wall.dat")
                @test Vacuum.parse_wall(params) isa T
                params["unused"] = 1
                err = try
                    Vacuum.parse_wall(params)
                catch err
                    err
                end
                @test err isa ErrorException
                @test occursin(shape, sprint(showerror, err))
                @test occursin("allowed parameters", sprint(showerror, err))
            end
            @test_throws ErrorException Vacuum.parse_wall(Dict("shape" => "file"))
            @test_throws ErrorException Vacuum.parse_wall(Dict("shape" => "nowall"))
            @test_throws ErrorException Vacuum.parse_wall(Dict{String,Any}())
            @test_throws ErrorException Vacuum.parse_wall(Dict("shape" => "wall.dat"))
            @test_throws ErrorException Vacuum.parse_wall(Dict("shape" => "conformal", "minor_radius" => 0.2))
            w = Vacuum.parse_wall(Dict("shape" => "conformal", "standoff_fraction" => 1, "equal_arc_wall" => false))
            @test w.standoff_fraction === 1.0
            @test !w.equal_arc_wall
            @test ConformalWall().standoff_fraction == 0.3
            @test EllipticalWall().minor_radius == 0.3
            @test DeeWall().center_offset == 0.0
            @test ModDeeWall().center_offset == 0.0
        end

        @testset "2D response rejects non-contiguous modes" begin
            inputs = VacuumInput(; mtheta_in=5, nzeta_in=1, x=[1.0, 1.1, 1.2, 1.1, 1.0], z=[0.0, -0.1, 0.0, 0.1, 0.0], ν=zeros(5),
                mtheta=5, m_modes=[1, 3], n_modes=[1], nzeta=1)
            @test_throws ArgumentError GeneralizedPerturbedEquilibrium.Vacuum.compute_vacuum_response(inputs, nothing)
        end

        @testset "PlasmaGeometry" begin
            @testset "from VacuumInput" begin
                inputs = VacuumInput(;
                    mtheta_in=5,
                    nzeta_in=1,
                    x=[1.0, 1.1, 1.2, 1.1, 1.0],
                    z=[0.0, -0.1, 0.0, 0.1, 0.0],
                    ν=zeros(5),
                    mtheta=5,
                    m_modes=[1],
                    n_modes=[1],
                    nzeta=1
                )
                surf = GeneralizedPerturbedEquilibrium.Vacuum.PlasmaGeometry(inputs)
                @test length(surf.x) == 5
                @test length(surf.z) == 5
                @test length(surf.ν) == 5
                # Interpolation onto [0, 2π) grid: first point should be near inputs.r[1], inputs.z[1]
                @test isapprox(surf.x[1], 1.0, atol=0.02)
                @test isapprox(surf.z[1], 0.0, atol=0.02)
            end

            @testset "edge: mtheta larger than input length" begin
                # Periodic spline requires at least 4 points
                inputs = VacuumInput(;
                    x=[1.0, 1.1, 1.2, 1.1, 1.0],
                    z=[0.0, -0.1, 0.0, 0.1, 0.0],
                    mtheta_in=5,
                    nzeta_in=1,
                    ν=zeros(5),
                    mtheta=8,
                    m_modes=[0],
                    n_modes=[0],
                    nzeta=1
                )
                surf = GeneralizedPerturbedEquilibrium.Vacuum.PlasmaGeometry(inputs)
                @test length(surf.x) == 8
                @test all(isfinite, surf.x)
                @test all(isfinite, surf.z)
            end
        end

        @testset "WallGeometry" begin
            _circle_inputs(mtheta) = VacuumInput(;
                mtheta_in=mtheta,
                nzeta_in=1,
                x=1.7 .+ 0.3 .* cos.(range(0, 2π; length=mtheta + 1)[1:mtheta]),
                z=0.3 .* sin.(range(0, 2π; length=mtheta + 1)[1:mtheta]),
                ν=zeros(mtheta),
                mtheta=mtheta,
                nzeta=1
            )

            @testset "nowall" begin
                inputs = _circle_inputs(16)
                plasma_surf = GeneralizedPerturbedEquilibrium.Vacuum.PlasmaGeometry(inputs)
                wall_settings = nothing
                wall = GeneralizedPerturbedEquilibrium.Vacuum.WallGeometry(inputs, plasma_surf, wall_settings)
                @test wall.nowall == true
                @test length(wall.x) == 16
                @test length(wall.z) == 16
            end

            @testset "conformal" begin
                inputs = _circle_inputs(16)
                plasma_surf = GeneralizedPerturbedEquilibrium.Vacuum.PlasmaGeometry(inputs)
                wall_settings = ConformalWall(; standoff_fraction=0.2)
                wall = GeneralizedPerturbedEquilibrium.Vacuum.WallGeometry(inputs, plasma_surf, wall_settings)
                @test wall.nowall == false
                @test length(wall.x) == 16
                @test length(wall.z) == 16
                @test all(isfinite, wall.x)
                @test all(isfinite, wall.z)
                # Conformal wall is offset outward from plasma
                @test !isapprox(wall.x, plasma_surf.x)
                @test !isapprox(wall.z, plasma_surf.z)
            end

            @testset "elliptical" begin
                inputs = _circle_inputs(16)
                plasma_surf = GeneralizedPerturbedEquilibrium.Vacuum.PlasmaGeometry(inputs)
                wall_settings = EllipticalWall(; minor_radius=0.5)
                wall = GeneralizedPerturbedEquilibrium.Vacuum.WallGeometry(inputs, plasma_surf, wall_settings)
                @test wall.nowall == false
                @test length(wall.x) == 16
                @test all(isfinite, wall.x)
                @test all(isfinite, wall.z)
            end

            @testset "dee" begin
                inputs = _circle_inputs(16)
                plasma_surf = GeneralizedPerturbedEquilibrium.Vacuum.PlasmaGeometry(inputs)
                wall_settings = DeeWall(; standoff_fraction=0.1, center_offset=0.0)
                wall = GeneralizedPerturbedEquilibrium.Vacuum.WallGeometry(inputs, plasma_surf, wall_settings)
                @test wall.nowall == false
                @test length(wall.x) == 16
                @test all(wall.x .> 0)
            end

            @testset "edge: R <= 0 throws" begin
                inputs = _circle_inputs(16)
                plasma_surf_near_zero = GeneralizedPerturbedEquilibrium.Vacuum.PlasmaGeometry(
                    VacuumInput(;
                        mtheta_in=16,
                        nzeta_in=1,
                        x=0.05 .+ 0.03 .* cos.(range(0, 2π; length=16)),
                        z=0.03 .* sin.(range(0, 2π; length=16)),
                        ν=zeros(16),
                        mtheta=16,
                        nzeta=1
                    )
                )

                # Use a "dee" wall shape with parameters that will produce R < 0
                # Setting cw (offset) to a large negative value will shift the wall left past R=0
                wall_settings = DeeWall(; center_offset=-1.5, standoff_fraction=0.1)
                @test_throws ErrorException GeneralizedPerturbedEquilibrium.Vacuum.WallGeometry(inputs, plasma_surf_near_zero, wall_settings)
            end

            # Test that conformal wall R-coordinates are clamped by centerstack_min
            # With a very large 'a' parameter, a conformal wall would naturally go to R < 0,
            # but it should be clamped to centerstack_min = min(0.1, 0.1 * minimum(x_plasma))
            @testset "edge: conformal centerstack clamp" begin
                inputs = _circle_inputs(16)
                plasma_surf_near_zero = GeneralizedPerturbedEquilibrium.Vacuum.PlasmaGeometry(
                    VacuumInput(;
                        mtheta_in=16,
                        nzeta_in=1,
                        x=0.05 .+ 0.03 .* cos.(range(0, 2π; length=17)[1:16]),
                        z=0.03 .* sin.(range(0, 2π; length=17)[1:16]),
                        ν=zeros(16),
                        mtheta=16,
                        nzeta=1
                    )
                )
                wall_settings = ConformalWall(; standoff_fraction=10.0, equal_arc_wall=false)
                wall = GeneralizedPerturbedEquilibrium.Vacuum.WallGeometry(inputs, plasma_surf_near_zero, wall_settings)
                expected_min = min(0.1, 0.1 * minimum(plasma_surf_near_zero.x))
                @test all(wall.x .>= expected_min)
                @test any(wall.x .<= expected_min + 1e-10)
            end
        end

        @testset "distribute_to_equal_arc_grid" begin
            @testset "unit circle" begin
                theta = range(0; step=2π / 10, length=10)
                xin = cos.(theta)
                zin = sin.(theta)
                xout, zout = GeneralizedPerturbedEquilibrium.Vacuum.distribute_to_equal_arc_grid(xin, zin)
                @test length(xout) == length(xin)
                @test length(zout) == length(zin)
                r = sqrt.(xout .^ 2 .+ zout .^ 2)
                @test all(r -> isapprox(r, 1.0; atol=1e-9), r)
            end

            @testset "edge: ellipse" begin
                theta = range(0, 2π; length=32)
                xin = 2.0 .* cos.(theta)
                zin = 1.0 .* sin.(theta)
                xout, zout = GeneralizedPerturbedEquilibrium.Vacuum.distribute_to_equal_arc_grid(xin, zin)
                @test length(xout) == 32
                @test all(isfinite, xout)
                @test all(isfinite, zout)
                # Redistribution preserves curve; points should be in similar region
                @test maximum(abs.(xout)) <= 2.0 + 0.1
                @test maximum(abs.(zout)) <= 1.0 + 0.1
            end
        end

        @testset "elliptic_integral_k" begin
            @testset "domain errors" begin
                @test_throws DomainError GeneralizedPerturbedEquilibrium.Vacuum.elliptic_integral_k(-0.1)
                @test_throws DomainError GeneralizedPerturbedEquilibrium.Vacuum.elliptic_integral_k(1.1)
            end

            @testset "known value" begin
                # K(1-m1): for m1=0.5 returns K(0.5) ≈ 1.85407
                K_half = GeneralizedPerturbedEquilibrium.Vacuum.elliptic_integral_k(0.5)
                @test isapprox(K_half, 1.8540746773013719, rtol=1e-8)
                @test isfinite(K_half)
            end
        end

        @testset "elliptic_integral_e" begin
            @testset "domain errors" begin
                @test_throws DomainError GeneralizedPerturbedEquilibrium.Vacuum.elliptic_integral_e(-0.1)
                @test_throws DomainError GeneralizedPerturbedEquilibrium.Vacuum.elliptic_integral_e(1.1)
            end

            @testset "known value" begin
                # E(1-m1): for m1=0.5 returns E(0.5) ≈ 1.35064
                E_half = GeneralizedPerturbedEquilibrium.Vacuum.elliptic_integral_e(0.5)
                @test isapprox(E_half, 1.3506438810476755, rtol=1e-8)
                @test isfinite(E_half)
            end
        end

        @testset "Pn_minus_half_1997" begin
            @testset "length and finite" begin
                # Returns P^0 through P^{n+1}, so length n+2
                P = GeneralizedPerturbedEquilibrium.Vacuum.Pn_minus_half_1997(1.5, 3)
                @test length(P) == 5
                @test !any(isnan, P)
                @test all(isfinite, P)
            end

            @testset "agreement with Pn_minus_half_2007" begin
                s, n = 1.5, 3
                P_1997 = GeneralizedPerturbedEquilibrium.Vacuum.Pn_minus_half_1997(s, n)
                P_2007 = GeneralizedPerturbedEquilibrium.Vacuum.Pn_minus_half_2007(s, n)
                @test length(P_1997) == length(P_2007)
                @test isapprox(P_1997[1], P_2007[1], rtol=1e-7)
                @test isapprox(P_1997[2], P_2007[2], rtol=1e-7)
            end
        end

        @testset "Pn_minus_half_2007" begin
            @testset "length and finite" begin
                # Returns P^0 through P^{n+1}, so length n+2
                P = GeneralizedPerturbedEquilibrium.Vacuum.Pn_minus_half_2007(2.0, 2)
                @test length(P) == 4
                @test !any(isnan, P)
            end
        end

        @testset "Pn_minus_half_2007 regression (develop reference values)" begin
            # Reference values computed on develop branch (pre-optimization).
            # Tests the Gaussian quadrature branch (n*rhohat >= 0.1) across a
            # wide range of s and n values. Tolerance rtol=1e-15 allows for
            # minor FMA (muladd) rounding differences while catching real bugs.
            ref = [
                #  s         n    P^n_{-1/2}                P^{n+1}_{-1/2}
                (1.0001, 1, -1.76771171238955592e-03, 1.40617383201562789e-05),
                (1.001, 1, -5.58842369229195501e-03, 1.40548867015278633e-04),
                (1.01, 1, -1.76226399819901618e-02, 1.39867152712671921e-03),
                (1.1, 1, -5.42197386532770609e-02, 1.33378223659796936e-02),
                (2.0, 1, -1.36668749688715452e-01, 9.03013828502453597e-02),
                (5.0, 1, -1.72809674189718487e-01, 1.66308973488766609e-01),
                (1.001, 2, 1.40548867015278633e-04, -6.54586569482422801e-06),
                (1.01, 2, 1.39867152712671921e-03, -2.05551959799760283e-04),
                (1.1, 2, 1.33378223659796936e-02, -6.06985214017424779e-03),
                (2.0, 2, 9.03013828502453597e-02, -1.09579534774664561e-01),
                (1.001, 3, -6.54586569482422801e-06, 4.48148923318089893e-07),
                (1.01, 5, -1.26853325233827571e-05, 4.51118736952202167e-06),
                (1.1, 5, -3.58868753269622276e-03, 3.94937015546779815e-03),
                (2.0, 5, -4.57188154910584288e-01, 1.33433979548505799e+00),
                (1.01, 10, 3.43344970603451185e-07, -2.42729568546590492e-07),
                (1.1, 10, 2.75532184506539837e-02, -6.02683663742238918e-02),
                (2.0, 10, 4.58572088633330225e+02, -2.65592666160963245e+03),
                (5.0, 10, 1.42588782875344259e+04, -1.17035465963630311e+05),
                (1.01, 20, 3.55246831705678395e-07, -5.01443246471398338e-07),
                (1.1, 20, 2.29121454711561682e+03, -1.00059018411255292e+04),
                (2.0, 20, 6.43835513511152710e+11, -7.44072872498351758e+12),
                (1.1, 30, 4.09548864574038162e+10, -2.68188110057737183e+11),
                (2.0, 30, 1.93743177482701155e+23, -3.35704314650305262e+24),
                (1.1, 50, 1.69509814277651482e+29, -1.84969372821802429e+30),
                (2.0, 50, 2.26828572321442199e+50, -6.54892185301014281e+51)
            ]
            for (s, n, Pn_ref, Pnp1_ref) in ref
                P = GeneralizedPerturbedEquilibrium.Vacuum.Pn_minus_half_2007(s, n)
                @test isapprox(P[end-1], Pn_ref, rtol=1e-15)
                @test isapprox(P[end], Pnp1_ref, rtol=1e-15)
            end
        end

        @testset "elliptic_integrals_bulirsch" begin
            @testset "convergence and output" begin
                K, E, conv, iters = GeneralizedPerturbedEquilibrium.Vacuum.elliptic_integrals_bulirsch(0.5)
                @test K isa Float64
                @test E isa Float64
                @test isfinite(K)
                @test isfinite(E)
                @test conv < 1e-10
                @test iters >= 1
            end

            @testset "domain errors" begin
                @test_throws DomainError GeneralizedPerturbedEquilibrium.Vacuum.elliptic_integrals_bulirsch(-0.1)
                @test_throws DomainError GeneralizedPerturbedEquilibrium.Vacuum.elliptic_integrals_bulirsch(1.5)
            end
        end

        @testset "green" begin
            pn_cache = GeneralizedPerturbedEquilibrium.Vacuum.get_pn_quad_cache(1)
            @testset "basic output structure" begin
                G_n, coupling_n, coupling_0 = GeneralizedPerturbedEquilibrium.Vacuum.green(2.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1; pn_cache)
                @test G_n isa Float64
                @test coupling_n isa Float64
                @test coupling_0 isa Float64
                @test isfinite(G_n)
                @test isfinite(coupling_n)
                @test isfinite(coupling_0)
            end

            @testset "uselegacygreenfunction" begin
                G_leg, cpl_leg, c0_leg = GeneralizedPerturbedEquilibrium.Vacuum.green(2.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1; pn_cache, uselegacygreenfunction=true)
                G_new, cpl_new, c0_new = GeneralizedPerturbedEquilibrium.Vacuum.green(2.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1; pn_cache, uselegacygreenfunction=false)
                @test isfinite(G_leg) && isfinite(G_new)
                # Both implementations should give similar order of magnitude for this non-singular case
                @test isapprox(G_leg, G_new, rtol=1e-5)
            end
        end

        @testset "compute_vacuum_response" begin
            _make_inputs(; mtheta=128, mtheta_eq=17, m_modes=1:2, n_modes=[1]) = VacuumInput(;
                mtheta_in=mtheta_eq,
                nzeta_in=1,
                x=collect(1.7 .+ 0.3 .* cos.(2π .* (0:(mtheta_eq-1)) ./ mtheta_eq)),
                z=collect(0.3 .* sin.(2π .* (0:(mtheta_eq-1)) ./ mtheta_eq)),
                ν=zeros(mtheta_eq),
                m_modes=collect(Int, m_modes),
                n_modes=collect(Int, n_modes),
                nzeta=1,
                mtheta=mtheta
            )

            @testset "nowall" begin
                inputs = _make_inputs()
                wall_settings = nothing
                (; wv, I_v, plasma_pts, wall_pts) = compute_vacuum_response(inputs, wall_settings)

                numpoints = inputs.mtheta * inputs.nzeta
                num_modes = length(inputs.m_modes) * length(inputs.n_modes)

                @test size(wv) == (num_modes, num_modes)
                @test eltype(wv) == ComplexF64
                @test all(isfinite, wv)
                @test size(I_v) == (num_modes, num_modes)
                @test all(iszero, I_v)  # compute_Iv=false by default
                @test size(plasma_pts) == (numpoints, 3)
                @test all(isfinite, plasma_pts)
                @test size(wall_pts) == (numpoints, 3)

                # wv is always Hermitian-symmetrized
                @test isapprox(wv, wv', rtol=1e-12)
            end

            @testset "nowall compute_Iv=true" begin
                inputs = _make_inputs()
                wall_settings = nothing
                (; wv, I_v, plasma_pts, wall_pts) = compute_vacuum_response(inputs, wall_settings; compute_Iv=true)

                num_modes = length(inputs.m_modes) * length(inputs.n_modes)
                @test size(wv) == (num_modes, num_modes)
                @test all(isfinite, wv)
                @test size(I_v) == (num_modes, num_modes)
                @test all(isfinite, I_v)
                @test !all(iszero, I_v)
                @test isapprox(wv, wv', rtol=1e-12)
            end

            @testset "conformal wall" begin
                inputs = _make_inputs()
                wall_settings = ConformalWall(; standoff_fraction=0.5)
                (; wv, I_v, plasma_pts, wall_pts) = compute_vacuum_response(inputs, wall_settings)

                num_modes = length(inputs.m_modes) * length(inputs.n_modes)
                @test size(wv) == (num_modes, num_modes)
                @test all(iszero, I_v)
                @test all(isfinite, plasma_pts)
                @test all(isfinite, wall_pts)
                # plasma_pts layout: col1=R, col2=0, col3=Z
                @test !isapprox(plasma_pts[:, 1], wall_pts[:, 1])
                @test !isapprox(plasma_pts[:, 3], wall_pts[:, 3])
                @test isapprox(wv, wv', rtol=1e-12)
            end

            @testset "close wall: near plasma–wall pairs found by distance" begin
                # Shaped plasma, conformal wall 0.3 node spacings off at M = 128 (the old index-anchored panels erred by
                # O(1) on misaligned nodes). Wall offset along the analytic normal, so every node placement is the same curve.
                M, ms = 128, collect(-6:6)
                p(θ) = (1.7 + 0.6cos(θ + 0.41sin(θ)), 1.08sin(θ))
                dp(θ) = (-0.6sin(θ + 0.41sin(θ)) * (1 + 0.41cos(θ)), 1.08cos(θ))
                function wallpt(θ, g)
                    d = dp(θ)
                    J = hypot(d...)
                    return (p(θ)[1] + g * d[2] / J, p(θ)[2] - g * d[1] / J)
                end
                θ = 2π .* (0:(M-1)) ./ M
                g = 0.3 * sum(t -> hypot(dp(t)...), θ) * 2π / M / M
                inputs = VacuumInput(; x=first.(p.(θ)), z=last.(p.(θ)), ν=zeros(M), mtheta_in=M, m_modes=ms, n_modes=[1], mtheta=M)
                # No non-Hermitian warning: the solve itself is accurate, not just symmetrized
                wv_of(u; ea=false) =
                    mktemp() do path, io
                        println(io, M, "\n1.7\ni R Z")
                        foreach(((k, t),) -> println(io, k, " ", join(wallpt(t, g), " ")), enumerate(u))
                        close(io)
                        @test_logs min_level = Base.CoreLogging.Warn compute_vacuum_response(inputs, FileWall(; file=path, equal_arc_wall=ea)).wv
                    end
                wvs = [wv_of(θ), wv_of(θ .+ π / M), wv_of(θ .+ 0.3 .* sin.(θ)), wv_of(θ; ea=true)]
                for w in wvs[2:end]
                    @test norm(w - wvs[1]) < 3e-5 * norm(wvs[1])
                end

                # The wall is checked against the plasma when built: a crossing throws, a gap under a tenth of a cell warns
                wall_of(gap) =
                    mktemp() do path, io
                        println(io, M, "\n1.7\ni R Z")
                        foreach(((k, t),) -> println(io, k, " ", join(wallpt(t, gap), " ")), enumerate(θ))
                        close(io)
                        Vacuum.WallGeometry(inputs, PlasmaGeometry(inputs), FileWall(; file=path, equal_arc_wall=false))
                    end
                @test_throws ArgumentError wall_of(-g)
                @test_logs (:warn, r"tenth of a cell") wall_of(g / 100)

                # One near row against direct adaptive quadrature of the same kernel; (σ, res) are the normal sign and
                # Gauss's-law diagonal residue applied at the end of `compute_2D_kernel_matrices!`
                P = PlasmaGeometry(inputs.x, inputs.z, zeros(M))
                W = Vacuum.WallGeometry(false, first.(wallpt.(θ .+ π / M, g)), last.(wallpt.(θ .+ π / M, g)))
                χ(t) = cos(3t) + 0.5sin(t)
                for (obs, src, σ, res) in ((P, W, -1, -2.0), (W, P, 1, 0.0))
                    grad, green_mat = zeros(2M, 2M), zeros(M, M)
                    Vacuum.compute_2D_kernel_matrices!(grad, green_mat, obs, src, 1)
                    rows, cols = obs isa PlasmaGeometry ? (1:M) : ((M+1):2M), src isa PlasmaGeometry ? (1:M) : ((M+1):2M)
                    j = 5
                    kern(t) = Vacuum.green(obs.x[j], obs.z[j], Vacuum.curve_point(src, t)..., 1; pn_cache=Vacuum.get_pn_quad_cache(1))
                    I = quadgk(t -> (k = kern(t); [k[2] * χ(t), k[3], k[1] * χ(t)]), range(0, 2π, 65)...; rtol=1e-12)[1]
                    @test grad[rows, cols][j, :]' * χ.(θ) ≈ σ * (I[1] - χ(θ[j]) * I[2]) + res * χ(θ[j]) rtol = 1e-5
                    src isa PlasmaGeometry && @test green_mat[j, :]' * χ.(θ) ≈ I[3] / 2π rtol = 1e-5
                end
            end

            @testset "edge: single poloidal mode mpert=1" begin
                inputs = _make_inputs(; m_modes=[1], n_modes=[1])
                wall_settings = nothing
                (; wv, I_v, plasma_pts, wall_pts) = compute_vacuum_response(inputs, wall_settings)
                @test size(wv) == (1, 1)
                @test all(isfinite, wv)
                @test size(I_v) == (1, 1)
            end

            @testset "edge: small mtheta" begin
                # Keep mtheta_eq=17 so boundary has enough points for periodic spline
                inputs = _make_inputs(; mtheta=16, mtheta_eq=17)
                wall_settings = nothing
                (; wv, I_v, plasma_pts, wall_pts) = compute_vacuum_response(inputs, wall_settings)
                @test size(wv) == (2, 2)
                @test size(I_v) == (2, 2)
                @test size(plasma_pts) == (16, 3)
            end

            @testset "in-place compute_vacuum_response! matches wrapper" begin
                # The allocating wrapper is a thin caller of the in-place routine; verify the
                # in-place entry populates caller-owned storage identically.
                for wall_settings in (nothing, ConformalWall(; standoff_fraction=0.5))
                    inputs = _make_inputs()
                    ref = compute_vacuum_response(inputs, wall_settings; compute_Iv=true)

                    vac = VacuumResponse(inputs)
                    compute_vacuum_response!(vac, inputs, wall_settings; compute_Iv=true)

                    @test vac.wv ≈ ref.wv
                    @test vac.I_v ≈ ref.I_v
                    @test vac.plasma_pts ≈ ref.plasma_pts
                    @test vac.wall_pts ≈ ref.wall_pts
                end
            end

            @testset "in-place compute_vacuum_response! clears a reused buffer" begin
                # A buffer left over from an earlier run must not leak into the next result:
                # I_v in particular is only written when compute_Iv=true.
                inputs = _make_inputs()

                vac = VacuumResponse(inputs)
                compute_vacuum_response!(vac, inputs, ConformalWall(; standoff_fraction=0.5); compute_Iv=true)
                @test !all(iszero, vac.I_v)

                compute_vacuum_response!(vac, inputs, nothing)
                fresh = compute_vacuum_response(inputs, nothing)

                @test all(iszero, vac.I_v)
                @test vac.wv ≈ fresh.wv
            end
        end

        @testset "extract_plasma_surface_at_psi" begin
            # Self-contained analytic Solovev equilibrium (same recipe as runtests_equil.jl).
            eq_config = Equilibrium.EquilibriumConfig(; eq_type="sol", eq_filename="unused", jac_type="pest", grid_type="core_edge_packed",
                psilow=1e-4, psihigh=0.99999, mpsi=64, mtheta=128)
            sol_config = Equilibrium.SolovevConfig(64, 64, 64, 1.6, 0.33, 1.0, 1.9, 1.0, 1.0, 1.0)
            pe = Equilibrium.equilibrium_solver(Equilibrium.sol_run(eq_config, sol_config))

            mtheta = length(pe.rzphi_ys)
            r, z, ν = extract_plasma_surface_at_psi(pe, 0.5)
            @test length(r) == length(z) == length(ν) == mtheta
            @test all(isfinite, r) && all(isfinite, z) && all(isfinite, ν)
            @test all(r .> 0)
            @test minimum(r) < pe.ro < maximum(r)        # surface brackets the magnetic axis in R

            extent(rr, zz) = maximum(hypot.(rr .- pe.ro, zz .- pe.zo))
            r_in, z_in, _ = extract_plasma_surface_at_psi(pe, 0.2)
            r_out, z_out, _ = extract_plasma_surface_at_psi(pe, 0.8)
            @test extent(r_out, z_out) > extent(r_in, z_in)   # minor radius grows outward in ψ
        end

        @testset "calc_surface_inductance" begin
            # Same Solovev recipe as above; exercises the PerturbedEquilibrium helper end-to-end
            eq_config = Equilibrium.EquilibriumConfig(; eq_type="sol", eq_filename="unused", jac_type="pest", grid_type="core_edge_packed",
                psilow=1e-4, psihigh=0.99999, mpsi=64, mtheta=128)
            sol_config = Equilibrium.SolovevConfig(64, 64, 64, 1.6, 0.33, 1.0, 1.9, 1.0, 1.0, 1.0)
            pe = Equilibrium.equilibrium_solver(Equilibrium.sol_run(eq_config, sol_config))

            m_modes = -2:5
            L = PerturbedEquilibrium.calc_surface_inductance(pe, 0.9, 64, m_modes, 1)
            @test size(L) == (length(m_modes), length(m_modes))
            @test all(isfinite, L)
            @test isapprox(L, L', rtol=1e-8)   # Hermitian inductance

            # Several n: block-diagonal, each block the single-n L
            L12 = PerturbedEquilibrium.calc_surface_inductance(pe, 0.9, 64, m_modes, 1:2)
            L2 = PerturbedEquilibrium.calc_surface_inductance(pe, 0.9, 64, m_modes, 2)
            b1, b2 = 1:length(m_modes), (length(m_modes)+1):(2*length(m_modes))
            @test L12[b1, b1] ≈ L rtol = 1e-12
            @test L12[b2, b2] ≈ L2 rtol = 1e-12
            @test iszero(L12[b1, b2]) && iszero(L12[b2, b1])
        end

        @testset "Legendre quadrature under concurrent n" begin
            # Threads alternating n must match serial values (multi-n PE solves several n at once).
            s = 1.2
            ref = Dict(n => Vacuum.Pn_minus_half_2007(s, n) for n in 1:3)
            ok = Threads.Atomic{Bool}(true)
            Threads.@threads for k in 1:20_000
                n = 1 + k % 3
                Vacuum.Pn_minus_half_2007(s, n) == ref[n] || (ok[] = false)
            end
            @test ok[]
        end
    end

    # 3D vacuum: nzeta > 1, full (m,n) coupling, PlasmaGeometry3D, WallGeometry3D
    @testset "Vacuum.jl (3D)" begin
        _make_3d_inputs(; mtheta=32, mtheta_eq=17, m_modes=1:2, n_modes=0:1, nzeta=32) = VacuumInput(;
            mtheta_in=mtheta_eq,
            nzeta_in=1,
            x=collect(1.7 .+ 0.3 .* cos.(range(0, 2π; length=mtheta_eq + 1)[1:mtheta_eq])),
            z=collect(0.3 .* sin.(range(0, 2π; length=mtheta_eq + 1)[1:mtheta_eq])),
            ν=zeros(mtheta_eq),
            m_modes=collect(Int, m_modes),
            n_modes=collect(Int, n_modes),
            nzeta=nzeta,
            mtheta=mtheta
        )

        # Helper: simple nonaxisymmetric (3D) plasma boundary built from SFL-style (θ, ζ) coordinates.
        _make_3d_nonaxis_inputs(; mtheta=24, nzeta=24, mtheta_in=12, nzeta_in=12, mpert=2, nlow=0, npert=2) = begin
            θ_in = range(; start=0, length=mtheta_in, step=2π / mtheta_in)
            ζ_in = range(; start=0, length=nzeta_in, step=2π / nzeta_in)

            X = zeros(mtheta_in, nzeta_in)
            Y = zeros(mtheta_in, nzeta_in)
            Z = zeros(mtheta_in, nzeta_in)

            R0 = 1.7
            a = 0.3
            ε = 0.05

            for (i, θ) in enumerate(θ_in), (j, ζ) in enumerate(ζ_in)
                # Base circular cross‑section with a small toroidal corrugation
                R = R0 + a * cos(θ) + ε * cos(2ζ) * cos(θ)
                Z_ij = 0.3 * sin(θ) + ε * sin(2ζ) * sin(θ)
                X[i, j] = R * cos(ζ)
                Y[i, j] = R * sin(ζ)
                Z[i, j] = Z_ij
            end

            VacuumInput(;
                x=vec(X),
                y=vec(Y),
                z=vec(Z),
                mtheta_in=mtheta_in,
                nzeta_in=nzeta_in,
                m_modes=collect(1:mpert),
                n_modes=collect(nlow:(nlow+npert-1)),
                mtheta=mtheta,
                nzeta=nzeta
            )
        end

        @testset "VacuumInput nzeta > 1" begin
            vac = VacuumInput(; mtheta=32, nzeta=24, m_modes=[1, 2], n_modes=[1, 2])
            @test vac.nzeta == 24
            @test vac.mtheta == 32
        end

        @testset "PlasmaGeometry3D" begin
            inputs = _make_3d_inputs(; mtheta=32, nzeta=32, mtheta_eq=17)
            surf = GeneralizedPerturbedEquilibrium.Vacuum.PlasmaGeometry3D(inputs)
            num_points = inputs.mtheta * inputs.nzeta
            @test surf.mtheta == 32
            @test surf.nzeta == 32
            @test size(surf.r) == (num_points, 3)
            @test size(surf.dr_dθ) == (num_points, 3)
            @test size(surf.dr_dζ) == (num_points, 3)
            @test size(surf.normal) == (num_points, 3)
            @test surf.normal_orient in (1, -1)
            @test all(isfinite, surf.r)
            @test all(isfinite, surf.normal)
            # Toroidal extrusion: first and (1+mtheta)th points differ only in (X,Y); Z same
            @test isapprox(surf.r[1, 3], surf.r[1+32, 3])
            @test !isapprox(surf.r[1, 1], surf.r[1+32, 1]) || !isapprox(surf.r[1, 2], surf.r[1+32, 2])
        end

        @testset "PlasmaGeometry3D nonaxisymmetric input" begin
            inputs = _make_3d_nonaxis_inputs(; mtheta=24, nzeta=24, mtheta_in=12, nzeta_in=12)
            surf = GeneralizedPerturbedEquilibrium.Vacuum.PlasmaGeometry3D(inputs)
            num_points = inputs.mtheta * inputs.nzeta

            @test surf.mtheta == 24
            @test surf.nzeta == 24
            @test size(surf.r) == (num_points, 3)
            @test size(surf.normal) == (num_points, 3)
            @test surf.normal_orient in (1, -1)
            @test all(isfinite, surf.r)
            @test all(isfinite, surf.normal)
            # Nonaxisymmetric boundary should have genuine 3D structure (non‑trivial Y variation)
            @test maximum(abs, surf.r[:, 2]) > 0
        end

        @testset "WallGeometry3D nowall" begin
            inputs = _make_3d_inputs(; mtheta=32, nzeta=32, mtheta_eq=17)
            wall =
                GeneralizedPerturbedEquilibrium.Vacuum.WallGeometry3D(inputs, GeneralizedPerturbedEquilibrium.Vacuum.PlasmaGeometry3D(inputs), nothing)
            @test wall.nowall == true
            @test wall.mtheta == 32
            @test wall.nzeta == 32
            @test size(wall.r) == (32 * 32, 3)
        end

        @testset "WallGeometry3D conformal" begin
            inputs = _make_3d_inputs(; mtheta=32, nzeta=32, mtheta_eq=17)
            wall = GeneralizedPerturbedEquilibrium.Vacuum.WallGeometry3D(
                inputs,
                GeneralizedPerturbedEquilibrium.Vacuum.PlasmaGeometry3D(inputs),
                ConformalWall(; standoff_fraction=0.2)
            )
            @test wall.nowall == false
            @test wall.mtheta == 32
            @test wall.nzeta == 32
            num_points = 32 * 32
            @test size(wall.r) == (num_points, 3)
            @test size(wall.normal) == (num_points, 3)
            @test all(isfinite, wall.r)
            @test all(isfinite, wall.normal)
        end

        # Corrugated torus on an endpoint-excluded grid. `_make_3d_nonaxis_inputs` repeats the seam point, which is
        # harmless for a nowall response but leaves a kink that folds the offset surface, so wall tests need their own.
        _make_3d_periodic_inputs(; mtheta=24, nzeta=24, mtheta_in=16, nzeta_in=16, eps=0.05) = begin
            θ_in = range(; start=0, length=mtheta_in, step=2π / mtheta_in)
            ζ_in = range(; start=0, length=nzeta_in, step=2π / nzeta_in)
            X = zeros(mtheta_in, nzeta_in)
            Y = similar(X)
            Z = similar(X)
            for (i, θ) in enumerate(θ_in), (j, ζ) in enumerate(ζ_in)
                R = 1.7 + 0.3 * cos(θ) + eps * cos(2ζ) * cos(θ)
                X[i, j] = R * cos(ζ)
                Y[i, j] = R * sin(ζ)
                Z[i, j] = 0.3 * sin(θ) + eps * sin(2ζ) * sin(θ)
            end
            VacuumInput(; x=vec(X), y=vec(Y), z=vec(Z), mtheta_in=mtheta_in, nzeta_in=nzeta_in,
                m_modes=[1, 2], n_modes=[0, 1], mtheta=mtheta, nzeta=nzeta)
        end

        @testset "WallGeometry3D conformal, non-axisymmetric input" begin
            inputs = _make_3d_periodic_inputs(; mtheta=24, nzeta=24)
            settings = ConformalWall(; standoff_fraction=0.2, equal_arc_wall=false)
            plasma = GeneralizedPerturbedEquilibrium.Vacuum.PlasmaGeometry3D(inputs)
            wall = GeneralizedPerturbedEquilibrium.Vacuum.WallGeometry3D(inputs, plasma, settings)

            num_points = 24 * 24
            @test wall.nowall == false
            @test size(wall.r) == (num_points, 3)
            @test all(isfinite, wall.r) && all(isfinite, wall.normal)

            # Uniform offset along the plasma normal: every point moves the same distance, outward.
            offsets = [norm(wall.r[i, :] - plasma.r[i, :]) for i in 1:num_points]
            @test maximum(offsets) - minimum(offsets) < 1e-12
            # Each wall point stays on its own plasma point's side of the machine axis (hypot > 0 cannot fail)
            @test all(wall.r[i, 1] * plasma.r[i, 1] + wall.r[i, 2] * plasma.r[i, 2] > 0 for i in 1:num_points)
            R_wall = [hypot(wall.r[i, 1], wall.r[i, 2]) for i in 1:num_points]
            R_plasma = [hypot(plasma.r[i, 1], plasma.r[i, 2]) for i in 1:num_points]
            @test maximum(R_wall) > maximum(R_plasma)

            # Each offset point is the closest wall point to its own plasma point — the index alignment the near-field patch assumes
            for i in (1, 300, num_points)
                @test offsets[i] ≈ minimum(norm(wall.r[j, :] - plasma.r[i, :]) for j in 1:num_points)
            end

            # Wall normals face out of the vacuum region, opposite the inward plasma normals.
            aligns = [dot(wall.normal[i, :], plasma.normal[i, :]) for i in 1:num_points]
            @test all(aligns .< 0)
        end

        @testset "WallGeometry3D conformal matches the analytic offset of a circular cross-section" begin
            # A circular cross-section has an exact conformal wall: 0.5(max R - min R) is the minor radius
            # exactly, so every plane offsets to a circle of radius r_minor(1 + a) about the same centre.
            # Pins the offset direction, magnitude and orientation at once, which a uniform-offset check cannot.
            r_minor, R0 = 0.3, 1.7
            inputs = _make_3d_periodic_inputs(; mtheta=24, nzeta=24, mtheta_in=32, nzeta_in=16, eps=0.0)
            plasma = GeneralizedPerturbedEquilibrium.Vacuum.PlasmaGeometry3D(inputs)
            for a in (0.2, 0.5)
                wall = GeneralizedPerturbedEquilibrium.Vacuum.WallGeometry3D(inputs, plasma, ConformalWall(; standoff_fraction=a, equal_arc_wall=false))
                radii = [hypot(hypot(wall.r[i, 1], wall.r[i, 2]) - R0, wall.r[i, 3]) for i in axes(wall.r, 1)]
                # Residual is the 32 -> 24 poloidal resampling of the boundary spline, not the offset
                @test all(isapprox(rad, r_minor * (1 + a); atol=5e-4) for rad in radii)
            end
        end

        @testset "WallGeometry3D from an HDF5 FileWall" begin
            # An nfp = 3 period with k = 1, 2 conjugate classes tests block-circulant phases without the k = 0 walled nullspace
            make_3d(mt, nzp) = begin
                t = range(; start=0, length=mt, step=2π / mt)
                ζ = (0:(nzp-1)) .* (2π / (3nzp))
                R = [1.7 + 0.3cos(θ) + 0.04cos(θ + 3φ) for θ in t, φ in ζ]
                Z = [0.3sin(θ) + 0.04sin(θ + 3φ) for θ in t, φ in ζ]
                VacuumInput(; x=vec(R .* cos.(ζ')), y=vec(R .* sin.(ζ')), z=vec(Z), mtheta_in=mt, nzeta_in=nzp,
                    m_modes=[1, 2], n_modes=[1, 2], mtheta=mt, nzeta=nzp, nfp=3)
            end
            inputs_red = make_3d(24, 12)
            inputs = Vacuum.expand_field_periods(inputs_red)
            plasma = Vacuum.PlasmaGeometry3D(inputs)
            settings = ConformalWall(; standoff_fraction=0.2, equal_arc_wall=false)
            conformal = Vacuum.WallGeometry3D(inputs, plasma, settings)
            wv = compute_vacuum_response(inputs_red, settings).wv
            torus_pts(mt, nz; s=0.0, R0=1.7, a=0.5) = begin
                θg = range(; start=0, length=mt, step=2π / mt)
                ζg = range(; start=0, length=nz, step=2π / nz)
                u = [θ + s * sin(θ) for θ in θg, _ in ζg]
                R = R0 .+ a .* cos.(u)
                [vec(R .* cos.(ζg')) vec(R .* sin.(ζg')) vec(a .* sin.(u))]
            end

            mktempdir() do dir
                path = joinpath(dir, "wall.h5")
                write_wall(G, m, n; as_2d=false, vec_dim=false) =
                    h5open(path, "w") do f
                        for (k, name) in enumerate(("x", "y", "z"))
                            f[name] = as_2d ? reshape(G[:, k], m, n) : G[:, k]
                        end
                        f["mtheta"], f["nzeta"] = vec_dim ? [m] : m, vec_dim ? [n] : n
                    end
                file_wall() = Vacuum.WallGeometry3D(inputs, plasma, FileWall(; file=path))
                file_wv() = compute_vacuum_response(inputs_red, FileWall(; file=path)).wv

                # Exact vacuum grid round-trips (including 1-element dimension arrays); a 2× finer analytic torus resamples onto 24×36
                write_wall(conformal.r, 24, 36; vec_dim=true)
                @test maximum(abs, file_wall().r .- conformal.r) < 1e-10
                write_wall(torus_pts(48, 72), 48, 72)
                @test maximum(abs, file_wall().r .- torus_pts(24, 36)) < 1e-10

                # Reversing BOTH θ and ζ (and storing 2D arrays) preserves nfp = 3 block-circulant phases and reproduces wv
                G = reshape(conformal.r, 24, 36, 3)
                write_wall(reshape(G[[1; 24:-1:2], [1; 36:-1:2], :], :, 3), 24, 36; as_2d=true)
                @test file_wv() ≈ wv

                # Stretched poloidal parameterization of the same torus gives the same operator
                write_wall(torus_pts(24, 36), 24, 36)
                wv0 = file_wv()
                write_wall(torus_pts(24, 36; s=0.3), 24, 36)
                @test norm(file_wv() - wv0) < 1e-3 * norm(wv0)

                # Malformed, inward, non-enclosing (outer ring at R = 2.5), transposed, non-nfp-symmetric, missing and 2D-text walls are rejected
                asym_G = copy(G)
                asym_G[:, 1:4, 1] .+= 0.05
                for (bad, m, n, fn, msg) in (
                    (reshape(G[[1:24; 1], :, :], :, 3), 25, 36, file_wall, "2π endpoint"),
                    (reshape(G[:, 1:18, :], :, 3), 24, 18, file_wall, "wind once"),
                    (2 .* plasma.r .- conformal.r, 24, 36, file_wall, "not outside the plasma"),
                    (torus_pts(24, 36; R0=2.5, a=0.15), 24, 36, file_wall, "does not enclose the plasma"),
                    (reshape(asym_G, :, 3), 24, 36, file_wv, "3-field-period symmetric")
                )
                    write_wall(bad, m, n)
                    @test_throws msg fn()
                end
                h5open(path, "w") do f
                    f["mtheta"], f["nzeta"] = 24, 12
                    for k in ("x", "y", "z")
                        f[k] = zeros(12, 24)
                    end
                end
                @test_throws "expected" file_wall()
                @test_throws "does not exist" Vacuum.WallGeometry3D(inputs, plasma, FileWall(; file=joinpath(dir, "missing.h5")))
                txt = joinpath(dir, "wall.dat")
                write(txt, "4\n1.7\nindex R Z\n1 2.2 -0.6\n2 2.2 0.6\n3 1.2 0.6\n4 1.2 -0.6\n")
                @test_throws "2D text contour" Vacuum.WallGeometry3D(inputs, plasma, FileWall(; file=txt))
            end
        end

        @testset "WallGeometry3D non-axisymmetric error paths" begin
            inputs = _make_3d_periodic_inputs(; mtheta=24, nzeta=24)
            plasma = GeneralizedPerturbedEquilibrium.Vacuum.PlasmaGeometry3D(inputs)
            for settings in (EllipticalWall(), DeeWall(), ModDeeWall())
                @test_throws ErrorException GeneralizedPerturbedEquilibrium.Vacuum.WallGeometry3D(inputs, plasma, settings)
            end
            # equal_arc_wall has no meaning without a 2D contour and is ignored with a notice. It defaults to
            # true, so this fires on runs that never set it: @info, not @warn.
            @test_logs (:info, r"equal_arc_wall is ignored") match_mode = :any GeneralizedPerturbedEquilibrium.Vacuum.WallGeometry3D(
                inputs,
                plasma,
                ConformalWall(; standoff_fraction=0.2, equal_arc_wall=true)
            )
            # nfp > 1 can only reach the constructor from an axisymmetric boundary, and is rejected there
            per_period = VacuumInput(; x=inputs.x, y=inputs.y, z=inputs.z, mtheta_in=16, nzeta_in=16,
                m_modes=inputs.m_modes, n_modes=inputs.n_modes, mtheta=24, nzeta=24, nfp=3)
            @test_throws ErrorException GeneralizedPerturbedEquilibrium.Vacuum.WallGeometry3D(per_period, plasma, ConformalWall(; standoff_fraction=0.2))
            # nowall does not skip that guard
            @test_throws ErrorException GeneralizedPerturbedEquilibrium.Vacuum.WallGeometry3D(per_period, plasma, nothing)
            # a plasma surface from a different grid is rejected rather than indexed off the end
            other_grid = _make_3d_periodic_inputs(; mtheta=16, nzeta=16)
            @test_throws ErrorException GeneralizedPerturbedEquilibrium.Vacuum.WallGeometry3D(
                inputs,
                GeneralizedPerturbedEquilibrium.Vacuum.PlasmaGeometry3D(other_grid),
                ConformalWall(; standoff_fraction=0.2)
            )
            # an offset that folds the surface is rejected rather than silently returned
            folded = _make_3d_nonaxis_inputs(; mtheta=24, nzeta=24, mtheta_in=12, nzeta_in=12)
            @test_throws ErrorException GeneralizedPerturbedEquilibrium.Vacuum.WallGeometry3D(
                folded,
                GeneralizedPerturbedEquilibrium.Vacuum.PlasmaGeometry3D(folded),
                ConformalWall(; standoff_fraction=10.0, equal_arc_wall=false)
            )
        end

        @testset "WallGeometry3D shape selection" begin
            # Every shape reaches the right builder through the same chain WallGeometry uses in 2D.
            # elongated so the elliptical branch has a well-defined focal distance
            θ_eq = range(0, 2π; length=33)[1:32]
            axi = VacuumInput(; mtheta_in=32, nzeta_in=1, x=collect(1.7 .+ 0.3 .* cos.(θ_eq)),
                z=collect(0.45 .* sin.(θ_eq)), ν=zeros(32), m_modes=[1, 2], n_modes=[0, 1],
                mtheta=32, nzeta=32)
            for (shape, settings) in (("elliptical", EllipticalWall(; minor_radius=0.5)),
                ("dee", DeeWall(; standoff_fraction=0.3)),
                ("mod_dee", ModDeeWall(; minor_radius=0.5, center_offset=1.7)))
                wall = GeneralizedPerturbedEquilibrium.Vacuum.WallGeometry3D(axi, GeneralizedPerturbedEquilibrium.Vacuum.PlasmaGeometry3D(axi), settings)
                @test size(wall.r) == (32 * 32, 3)
                @test all(isfinite, wall.normal)
                # revolved shapes are axisymmetric: R and Z repeat from one toroidal plane to the next
                @test hypot(wall.r[1, 1], wall.r[1, 2]) ≈ hypot(wall.r[1+32, 1], wall.r[1+32, 2])
                @test wall.r[1, 3] ≈ wall.r[1+32, 3]
            end
            # Gap warning uses the measured same-index separation, not a conformal-only offset that
            # is 0 for these shapes. a = 1 m sits well outside one coarser cell, so no sub-cell warning.
            @test_logs min_level = Base.CoreLogging.Warn GeneralizedPerturbedEquilibrium.Vacuum.WallGeometry3D(
                axi, GeneralizedPerturbedEquilibrium.Vacuum.PlasmaGeometry3D(axi), EllipticalWall(; minor_radius=1.0)
            )
            # an unreadable wall file is still reported by the 2D reader
            @test_throws ErrorException GeneralizedPerturbedEquilibrium.Vacuum.WallGeometry3D(
                axi,
                GeneralizedPerturbedEquilibrium.Vacuum.PlasmaGeometry3D(axi),
                FileWall(; file="no_such_wall.dat")
            )
        end

        @testset "compute_vacuum_response 3D nowall" begin
            inputs = _make_3d_inputs(; mtheta=32, nzeta=32, mtheta_eq=17)
            wall_settings = nothing
            (; wv, I_v, plasma_pts, wall_pts) = @with_pool outer begin
                held_f, held_c = ones!(outer, Float64, 8), ones!(outer, ComplexF64, 8)
                res = compute_vacuum_response(inputs, wall_settings)
                @test all(==(1.0), held_f) && all(==(1.0 + 0.0im), held_c)
                res
            end

            numpoints = inputs.mtheta * inputs.nzeta
            num_modes = length(inputs.m_modes) * length(inputs.n_modes)
            @test size(wv) == (num_modes, num_modes)
            @test eltype(wv) == ComplexF64
            @test all(isfinite, wv)
            @test size(I_v) == (num_modes, num_modes)
            @test all(iszero, I_v)
            @test size(plasma_pts) == (numpoints, 3)
            @test all(isfinite, plasma_pts)
            @test size(wall_pts) == (numpoints, 3)
            # 3D plasma_pts are (X,Y,Z) Cartesian
            @test isapprox(plasma_pts[1, 1]^2 + plasma_pts[1, 2]^2, (1.7 + 0.3)^2, rtol=0.1)
            @test isapprox(plasma_pts[1, 3], 0.0, atol=0.1)
            @test isapprox(wv, wv', rtol=1e-12)
        end

        @testset "compute_vacuum_response 3D nonaxisymmetric boundary" begin
            inputs = _make_3d_nonaxis_inputs(; mtheta=24, nzeta=24, mtheta_in=12, nzeta_in=12, mpert=2, nlow=0, npert=2)
            wall_settings = nothing
            (; wv, I_v, plasma_pts, wall_pts) = compute_vacuum_response(inputs, wall_settings)

            numpoints = inputs.mtheta * inputs.nzeta
            num_modes = length(inputs.m_modes) * length(inputs.n_modes)

            @test size(wv) == (num_modes, num_modes)
            @test eltype(wv) == ComplexF64
            @test all(isfinite, wv)
            @test size(I_v) == (num_modes, num_modes)
            @test all(iszero, I_v)
            @test size(plasma_pts) == (numpoints, 3)
            @test all(isfinite, plasma_pts)
            @test size(wall_pts) == (numpoints, 3)
            @test isapprox(wv, wv', rtol=1e-12)
        end

        @testset "compute_vacuum_response 3D conformal wall" begin
            inputs = _make_3d_inputs(; mtheta=32, nzeta=32, mtheta_eq=17)
            wall_settings = ConformalWall(; standoff_fraction=0.3)
            (; wv, I_v, plasma_pts, wall_pts) = compute_vacuum_response(inputs, wall_settings)

            num_modes = length(inputs.m_modes) * length(inputs.n_modes)
            @test size(wv) == (num_modes, num_modes)
            @test size(I_v) == (num_modes, num_modes)
            @test all(isfinite, plasma_pts)
            @test all(isfinite, wall_pts)
            # Wall and plasma should differ (conformal wall offset from plasma)
            @test !isapprox(plasma_pts, wall_pts)
            @test isapprox(wv, wv', rtol=1e-12)
        end

        @testset "compute_vacuum_response 3D compute_Iv=true" begin
            inputs = _make_3d_inputs(; mtheta=32, nzeta=32, mtheta_eq=17)
            # Both wall branches: I_v was left zeroed in 3D before, and the wall adds a second source block
            for wall_settings in (nothing, ConformalWall(; standoff_fraction=0.3))
                (; I_v) = compute_vacuum_response(inputs, wall_settings; compute_Iv=true)
                @test all(isfinite, I_v)
                @test !all(iszero, I_v)
            end

            # A reused buffer must not keep a stale I_v from an earlier compute_Iv=true solve
            vac = GeneralizedPerturbedEquilibrium.Vacuum.VacuumResponse(inputs)
            compute_vacuum_response!(vac, inputs, nothing; compute_Iv=true)
            @test !all(iszero, vac.I_v)
            compute_vacuum_response!(vac, inputs, nothing)
            @test all(iszero, vac.I_v)
        end

        # The 3D interior operator is the 2D one shifted by the same scalar, D_int = D_ext - 2I, so an axisymmetric boundary
        # must give the same Iᵛ through both paths. Iᵛ differences two solves, so it needs a finer toroidal grid than wv:
        # at nzeta = 96 the measured errors are 1.9e-4 (wv) and 1.1e-3 (Iᵛ); a wrong shift or sign gives O(1).
        @testset "compute_vacuum_response 3D I_v matches the 2D path" begin
            mtheta = 48
            θ = range(; start=0, length=mtheta, step=2π / mtheta)
            # Up-down asymmetric so Iᵛ is genuinely complex and a frame mismatch between the paths is observable
            R = 1.7 .+ 0.3 .* cos.(θ)
            Z = 0.3 .* sin.(θ) .+ 0.08 .* sin.(2θ) .+ 0.08 .* cos.(θ)
            make(nzeta) = VacuumInput(; x=collect(R), z=collect(Z), ν=zeros(mtheta),
                mtheta_in=mtheta, nzeta_in=1, m_modes=[-2, -1, 0, 1, 2], n_modes=[1], mtheta=mtheta, nzeta=nzeta)
            nowall = nothing

            r2d = compute_vacuum_response(make(1), nowall; compute_Iv=true)
            r3d = compute_vacuum_response(make(96), nowall; compute_Iv=true)

            @test norm(r3d.wv - r2d.wv) / norm(r2d.wv) < 1e-3
            @test norm(r3d.I_v - r2d.I_v) / norm(r2d.I_v) < 5e-3
            # The imaginary parts must agree in sign, not be opposed — this is what pins the two paths to one frame
            @test norm(imag.(r3d.I_v) - imag.(r2d.I_v)) < norm(imag.(r3d.I_v) + imag.(r2d.I_v))
        end

        # Plasma–wall rows take a polar patch centred at the closest source point, with sinh-mapped radial nodes that resolve
        # the kernel peak over the gap (here 0.16 toroidal spacings), so the wall's node placement does not matter.
        @testset "close wall: 3D plasma–wall rows centred at the closest point" begin
            M, nz = 32, 32
            p(θ) = (1.7 + 0.6cos(θ + 0.41sin(θ)), 1.08sin(θ))
            dp(θ) = (-0.6sin(θ + 0.41sin(θ)) * (1 + 0.41cos(θ)), 1.08cos(θ))
            θ = 2π .* (0:(M-1)) ./ M
            function make(M, nzeta)
                t = 2π .* (0:(M-1)) ./ M
                return VacuumInput(; x=first.(p.(t)), z=last.(p.(t)), ν=zeros(M), mtheta_in=M, m_modes=collect(-4:4), n_modes=[1], mtheta=M, nzeta)
            end
            wall = ConformalWall(; standoff_fraction=0.1, equal_arc_wall=false)
            wv2d = compute_vacuum_response(make(512, 1), wall).wv
            @test norm(compute_vacuum_response(make(M, nz), wall).wv - wv2d) / norm(wv2d) < 3e-3

            # Same wall curve on aligned and half-node-shifted nodes: rows applied to one smooth density agree
            P = Vacuum.PlasmaGeometry3D(make(M, nz))
            g = 0.3 * sum(t -> hypot(dp(t)...), θ) * 2π / M / M
            wallpt(t) = (d = dp(t); J = hypot(d...); (p(t)[1] + g * d[2] / J, p(t)[2] - g * d[1] / J))
            function revolve(shift)
                r, rθ, rζ, n = (zeros(M * nz, 3) for _ in 1:4)
                for j in 1:nz, i in 1:M
                    k, t, ζ = i + M * (j - 1), θ[i] + shift, 2π * (j - 1) / nz
                    (R, Z), (Rp, Zp) = wallpt(t), (wallpt(t + 1e-6) .- wallpt(t - 1e-6)) ./ 2e-6
                    r[k, :], rθ[k, :], rζ[k, :] = [R * cos(ζ), R * sin(ζ), Z], [Rp * cos(ζ), Rp * sin(ζ), Zp], [-R * sin(ζ), R * cos(ζ), 0]
                    n[k, :] = cross(rθ[k, :], rζ[k, :])
                end
                return Vacuum.WallGeometry3D(false, M, nz, r, rθ, rζ, n, 1)
            end
            rows = map((0.0, π / M)) do shift
                G, S = [zeros(2M * nz, 2M * nz)], [zeros(2M * nz, M * nz)]
                Vacuum.compute_3D_kernel_matrices!(G, S, P, revolve(shift), M ÷ 3, 16, 11, [1.0])
                G[1][1:(M*nz), (M*nz+1):end] * vec([cos(θ[i] + shift) * cos(2π * (j - 1) / nz) for i in 1:M, j in 1:nz])
            end
            @test maximum(abs, rows[1] - rows[2]) < 1e-4 * maximum(abs, rows[1])
        end

        # ν enters the 3D path only through the geometry (ϕ = ζ + ν) and the 2D path only through the basis (ζ = -ν at ϕ = 0),
        # so the two agree only if both use the same relation. Negating ν in 2D alone misses by O(0.1).
        @testset "2D and 3D paths agree for a nonzero ν" begin
            mtheta = 48
            θ = range(; start=0, length=mtheta, step=2π / mtheta)
            R = 1.7 .+ 0.3 .* cos.(θ)
            Z = 0.3 .* sin.(θ) .+ 0.08 .* sin.(2θ) .+ 0.08 .* cos.(θ)
            ν = 0.25 .* sin.(θ) .+ 0.1 .* cos.(2θ) .+ 0.05
            make(nzeta, ν) = VacuumInput(; x=collect(R), z=collect(Z), ν=collect(ν),
                mtheta_in=mtheta, nzeta_in=1, m_modes=collect(-3:3), n_modes=[1], mtheta=mtheta, nzeta=nzeta)
            nowall = nothing

            r3d = compute_vacuum_response(make(48, ν), nowall)
            @test norm(compute_vacuum_response(make(1, ν), nowall).wv - r3d.wv) / norm(r3d.wv) < 1e-2
            @test norm(compute_vacuum_response(make(1, -ν), nowall).wv - r3d.wv) / norm(r3d.wv) > 1e-1
        end

        # Moving the θ origin by a multiplies every harmonic by exp(i·m·a), so both operators must follow D·A·D† with
        # D = diag(exp(i·m·a)). An operator left in the conjugate frame follows D†·A·D instead and fails this by O(0.1).
        @testset "wv and I_v follow a θ-origin shift in the same Fourier frame" begin
            mtheta, k = 64, 4
            θ = range(; start=0, length=mtheta, step=2π / mtheta)
            R = 1.7 .+ 0.5 .* cos.(θ .+ 0.3 .* sin.(θ))
            Z = 0.8 .* sin.(θ) .+ 0.08 .* cos.(θ) .+ 0.1 .* cos.(2θ)
            m_modes = collect(-4:6)
            D = Diagonal(cis.(m_modes .* (2π * k / mtheta)))
            nowall = nothing
            # 2D only: "3D I_v matches the 2D path" ties the 3D frame to this one
            make(x, z) = VacuumInput(; x, z, ν=zeros(mtheta), mtheta_in=mtheta, nzeta_in=1, m_modes, n_modes=[1], mtheta, nzeta=1)
            ref = compute_vacuum_response(make(collect(R), collect(Z)), nowall; compute_Iv=true)
            rolled = compute_vacuum_response(make(circshift(R, -k), circshift(Z, -k)), nowall; compute_Iv=true)
            for (A, B) in ((ref.wv, rolled.wv), (ref.I_v, rolled.I_v))
                @test norm(B - D * A * D') / norm(B) < 1e-3
                @test norm(B - D' * A * D) / norm(B) > 5e-2
            end
        end

        @testset "clockwise contours" begin
            mtheta = 32
            θ = range(; start=0, length=mtheta, step=2π / mtheta)
            R, Z = 1.7 .+ 0.3 .* cos.(θ), 0.4 .* sin.(θ)
            make(x, z) = VacuumInput(; x, z, ν=zeros(mtheta), mtheta_in=mtheta, nzeta_in=1, m_modes=collect(-2:2), n_modes=[1], mtheta, nzeta=1)
            @test_throws ArgumentError compute_vacuum_response(make(reverse(R), reverse(Z)), nothing)

            # A wall file written clockwise is turned round and gives the same operator as its counter-clockwise twin
            Rw, Zw = 1.7 .+ 0.6 .* cos.(θ), 0.8 .* sin.(θ)
            wall_response(x, z) =
                mktempdir() do dir
                    path = joinpath(dir, "wall.dat")
                    open(path, "w") do io
                        println(io, mtheta, "\n", 1.7, "\nindex R Z")
                        foreach(i -> println(io, i, " ", x[i], " ", z[i]), 1:mtheta)
                    end
                    compute_vacuum_response(make(collect(R), collect(Z)), FileWall(; file=path, equal_arc_wall=false))
                end
            ccw = wall_response(Rw, Zw)
            cw = @test_logs (:warn, r"runs clockwise") match_mode = :any wall_response(circshift(reverse(Rw), 1), circshift(reverse(Zw), 1))
            @test cw.wv ≈ ccw.wv
        end

        @testset "FileWall reads the whole contour and resamples it to mtheta" begin
            mtheta = 64
            θ(n) = range(; start=0, length=n, step=2π / n)
            inputs = VacuumInput(; x=collect(1.7 .+ 0.3 .* cos.(θ(mtheta))), z=collect(0.4 .* sin.(θ(mtheta))), ν=zeros(mtheta),
                mtheta_in=mtheta, nzeta_in=1, m_modes=collect(-2:2), n_modes=[1], mtheta, nzeta=1)
            plasma = PlasmaGeometry(inputs)
            mktempdir() do dir
                path = joinpath(dir, "wall.dat")
                write_wall(x, z; npts=length(x)) =
                    open(path, "w") do io
                        println(io, npts, "\n1.7\nindex R Z")
                        foreach(i -> println(io, i, " ", x[i], " ", z[i]), eachindex(x))
                    end
                geom_of(n; ea, close_loop=false) = begin
                    xw, zw = collect(1.7 .+ 0.6 .* cos.(θ(n))), collect(0.8 .* sin.(θ(n)))
                    close_loop && (push!(xw, xw[1]); push!(zw, zw[1]))
                    write_wall(xw, zw)
                    w = Vacuum.WallGeometry(inputs, plasma, FileWall(; file=path, equal_arc_wall=ea))
                    hcat(w.x, w.z)
                end

                # A 4×-oversampled or endpoint-closed file gives the same contour, not its first slice
                ref_idx = geom_of(mtheta; ea=false)
                @test geom_of(4mtheta; ea=false) ≈ ref_idx
                @test geom_of(mtheta; ea=false, close_loop=true) ≈ ref_idx
                @test maximum(abs, geom_of(4mtheta; ea=true) .- geom_of(mtheta; ea=true)) < 1e-3

                # Close-wall ∮K⁰ subtraction and Gauss residue sit on the nearest source node jc, so stretched wall nodes match uniform ones
                wv_close(s) = begin
                    u = θ(mtheta) .+ s .* sin.(θ(mtheta))
                    write_wall(1.7 .+ 0.32 .* cos.(u), 0.42 .* sin.(u))
                    compute_vacuum_response(inputs, FileWall(; file=path, equal_arc_wall=false)).wv
                end
                wv_c0 = wv_close(0.0)
                @test norm(wv_close(0.35) - wv_c0) < 3e-5 * norm(wv_c0)

                # Linear resampling keeps a 1.0 m × 1.2 m cornered box (perimeter 4.4 m) on its contour at equal arc length
                box_x, box_z, box_perimeter = [2.2, 2.2, 1.2, 1.2], [-0.6, 0.6, 0.6, -0.6], 4.4
                write_wall(box_x, box_z)
                wall = Vacuum.WallGeometry(inputs, plasma, FileWall(; file=path, equal_arc_wall=true))
                @test all(min(abs(x - 1.2), abs(x - 2.2), abs(abs(z) - 0.6)) < 1e-12 for (x, z) in zip(wall.x, wall.z))
                @test count(!≈(box_perimeter / mtheta), hypot.(diff([wall.x; wall.x[1]]), diff([wall.z; wall.z[1]]))) <= 4

                # Malformed text count and 3D HDF5 walls are rejected by the 2D reader
                write_wall([2.2, 2.2, 1.2, 1.2], [-0.6, 0.6, 0.6, -0.6]; npts=5)
                @test_throws "declares 5 points but holds 4" Vacuum.WallGeometry(inputs, plasma, FileWall(; file=path))
                h5_path = joinpath(dir, "wall3d.h5")
                h5open(f -> (f["mtheta"] = 4), h5_path, "w")
                @test_throws "HDF5 3D wall" Vacuum.WallGeometry(inputs, plasma, FileWall(; file=h5_path))
            end
        end

        @testset "compute_vacuum_response 3D conformal wall on a non-axisymmetric boundary" begin
            # The "3D conformal wall" testset above uses _make_3d_inputs (nzeta_in = 1), so it exercises the
            # revolved branch. This is the only response-level coverage of the offset branch.
            # a = 2.5 sits above the one-cell resolution floor (1.11 cells) while keeping nzeta large enough
            # that the near-field patch is not clamped. On a 24 x 24 grid those two demands cannot be met
            # by a close wall: h_ζ ~ 2π R0 / nzeta is 0.45 m here.
            inputs = _make_3d_periodic_inputs(; mtheta=24, nzeta=24)
            settings = ConformalWall(; standoff_fraction=2.5, equal_arc_wall=false)

            wv = compute_vacuum_response(inputs, settings).wv
            @test all(isfinite, wv)
            @test isapprox(wv, wv', rtol=1e-12)

            # A conducting wall is stabilizing, so Wᵛ must exceed the nowall value. Catches a flipped normal
            # or an offset built on the wrong side, which finiteness and Hermiticity both pass.
            @test real(wv[1, 1]) > real(compute_vacuum_response(inputs, nothing).wv[1, 1])

            # This configuration clears the one-cell floor, so the wall draws no sub-cell or near-fold warning.
            # The plasma is built outside the check: its 24 x 24 grid is anisotropic and warns about that.
            plasma = GeneralizedPerturbedEquilibrium.Vacuum.PlasmaGeometry3D(inputs)
            @test_logs min_level = Base.CoreLogging.Warn GeneralizedPerturbedEquilibrium.Vacuum.WallGeometry3D(inputs, plasma, settings)
        end

        # Field-periodic (layer-2) reduction: an nfp-periodic boundary makes the boundary-integral
        # operators block-circulant, so the reduced per-residue-class solve must reproduce the full
        # torus result (the n_stride=1 bridge case spans several residue classes mod nfp).
        @testset "compute_vacuum_response 3D field-periodic reduction" begin
            # Build one field period of a 3D boundary on the full-torus ζ spacing; expand_field_periods
            # tiles it by rigid rotation, so reduced and full paths share an identical full-torus surface.
            _make_periodic_period(; mtheta, nzeta_p, nfp, R0=1.7, a=0.3, b=0.3, ε=0.04) = begin
                θ = range(; start=0, length=mtheta, step=2π / mtheta)
                X = zeros(mtheta, nzeta_p)
                Y = zeros(mtheta, nzeta_p)
                Z = zeros(mtheta, nzeta_p)
                for j in 1:nzeta_p
                    ζ = (j - 1) * 2π / (nzeta_p * nfp)   # period 0 of the full-torus grid
                    for (i, θi) in enumerate(θ)
                        R = R0 + a * cos(θi) + ε * cos(θi + nfp * ζ)
                        X[i, j] = R * cos(ζ)
                        Y[i, j] = R * sin(ζ)
                        Z[i, j] = b * sin(θi) + ε * sin(θi + nfp * ζ)
                    end
                end
                return vec(X), vec(Y), vec(Z)
            end

            mtheta, nzeta_p, nfp = 24, 8, 3        # full torus nzeta = 24 ≥ the 17-point patch
            m_modes = collect(-1:1)
            n_modes = [1, 2, 3, 4]                 # residues {1, 2, 0, 1} mod nfp exercise grouping
            Xp, Yp, Zp = _make_periodic_period(; mtheta=mtheta, nzeta_p=nzeta_p, nfp=nfp)

            inputs_red = VacuumInput(;
                x=Xp, y=Yp, z=Zp,
                mtheta_in=mtheta, nzeta_in=nzeta_p,
                m_modes=m_modes, n_modes=n_modes,
                mtheta=mtheta, nzeta=nzeta_p,
                nfp=nfp
            )
            wall_settings = nothing

            # Reduced (block-circulant) path
            vac_red = compute_vacuum_response(inputs_red, wall_settings)
            wv_red, plasma_pts_red = vac_red.wv, vac_red.plasma_pts

            # Full-torus reference: pre-expand so nfp=1 forces the dense path
            inputs_full = GeneralizedPerturbedEquilibrium.Vacuum.expand_field_periods(inputs_red)
            @test inputs_full.nfp == 1
            @test inputs_full.nzeta == nzeta_p * nfp
            wv_full = compute_vacuum_response(inputs_full, wall_settings).wv

            num_modes = length(m_modes) * length(n_modes)
            @test size(wv_red) == (num_modes, num_modes)
            @test eltype(wv_red) == ComplexF64
            @test all(isfinite, wv_red)
            # plasma points are the full torus
            @test size(plasma_pts_red, 1) == mtheta * nzeta_p * nfp

            # Reduced == dense full-torus result (block-circulant solve is an exact reorganization)
            @test isapprox(wv_red, wv_full; rtol=1e-6, atol=1e-7)

            # Modes in different residue classes mod nfp do not couple in the reduced result
            classes = mod.(n_modes, nfp)
            mpert = length(m_modes)
            for in1 in eachindex(n_modes), in2 in eachindex(n_modes)
                if classes[in1] != classes[in2]
                    rows = ((in1-1)*mpert+1):(in1*mpert)
                    cols = ((in2-1)*mpert+1):(in2*mpert)
                    @test all(iszero, wv_red[rows, cols])
                end
            end

            # Hermitian part is enforced after assembly on both paths
            @test isapprox(wv_red, wv_red', rtol=1e-12)

            # The interior solve is a scalar shift of the exterior one, so it decomposes by the same
            # residue class and Iᵛ must reduce exactly like wv does.
            Iv_red = compute_vacuum_response(inputs_red, wall_settings; compute_Iv=true).I_v
            Iv_full = compute_vacuum_response(inputs_full, wall_settings; compute_Iv=true).I_v
            # Guards the degenerate case the isapprox below would pass: both paths returning zeros
            @test !all(iszero, Iv_red)
            @test isapprox(Iv_red, Iv_full; rtol=1e-6, atol=1e-7)

            # A wall adds a second source block to the operator, so repeat the check with one present:
            # the field-period fold has to land the wall columns in the right block for both to agree.
            walled = ConformalWall(; standoff_fraction=0.2, equal_arc_wall=false)
            vac_red_wall = compute_vacuum_response(inputs_red, walled; compute_Iv=true)
            vac_full_wall = compute_vacuum_response(inputs_full, walled; compute_Iv=true)
            @test isapprox(vac_red_wall.wv, vac_full_wall.wv; rtol=1e-6, atol=1e-7)
            @test isapprox(vac_red_wall.I_v, vac_full_wall.I_v; rtol=1e-6, atol=1e-7)
        end

        @testset "compute_vacuum_response 3D stellarator symmetry" begin
            # Rotating ellipse: R(-θ,-ζ) = R(θ,ζ) and Z(-θ,-ζ) = -Z(θ,ζ), so the surface is
            # stellarator symmetric. Adding `odd` breaks that symmetry without changing anything else.
            _stell_boundary(; mtheta, nzeta_p, nfp, R0=1.7, a=0.3, b=0.09, odd=0.0) = begin
                X = Float64[]
                Y = Float64[]
                Z = Float64[]
                for j in 1:nzeta_p
                    ζ = (j - 1) * 2π / (nzeta_p * nfp)
                    for i in 1:mtheta
                        θi = (i - 1) * 2π / mtheta
                        R = R0 + a * cos(θi) + b * cos(θi - nfp * ζ) + odd * sin(θi - nfp * ζ)
                        push!(X, R * cos(ζ))
                        push!(Y, R * sin(ζ))
                        push!(Z, a * sin(θi) - b * sin(θi - nfp * ζ) - odd * cos(2θi - nfp * ζ))
                    end
                end
                return X, Y, Z
            end
            _stell_inputs(; mtheta, nzeta_p, nfp, n_modes, odd=0.0) = begin
                X, Y, Z = _stell_boundary(; mtheta=mtheta, nzeta_p=nzeta_p, nfp=nfp, odd=odd)
                return VacuumInput(;
                    x=X, y=Y, z=Z,
                    mtheta_in=mtheta, nzeta_in=nzeta_p,
                    m_modes=collect(-1:1), n_modes=n_modes,
                    mtheta=mtheta, nzeta=nzeta_p,
                    nfp=nfp
                )
            end

            mtheta, nzeta_p = 24, 8
            walled = ConformalWall(; standoff_fraction=0.2, equal_arc_wall=false)

            # The whole item rests on the operator inheriting the reflection symmetry, so assert it directly.
            inputs = _stell_inputs(; mtheta=mtheta, nzeta_p=nzeta_p, nfp=3, n_modes=[1])
            full = GeneralizedPerturbedEquilibrium.Vacuum.expand_field_periods(inputs)
            plasma = GeneralizedPerturbedEquilibrium.Vacuum.PlasmaGeometry3D(full)
            wall = GeneralizedPerturbedEquilibrium.Vacuum.WallGeometry3D(full, plasma, walled)
            npts = plasma.mtheta * plasma.nzeta
            σ_full = [mod1(2 - mod1(p, plasma.mtheta), plasma.mtheta) +
                      plasma.mtheta * (mod1(2 - ((p - 1) ÷ plasma.mtheta + 1), plasma.nzeta) - 1) for p in 1:npts]
            D = zeros(npts, npts)
            S = zeros(npts, npts)
            GeneralizedPerturbedEquilibrium.Vacuum.compute_3D_kernel_matrices!([D], [S], plasma, plasma, 11, 20, 5, [1.0])
            @test isapprox(D[σ_full, σ_full], D; rtol=1e-9, atol=1e-9 * maximum(abs, D))
            @test isapprox(S[σ_full, σ_full], S; rtol=1e-9, atol=1e-9 * maximum(abs, S))

            # Detection: symmetric surfaces are recognised, an odd-parity perturbation is not
            @test GeneralizedPerturbedEquilibrium.Vacuum.stell_sym_map(plasma, wall, 3) !== nothing
            asym = _stell_inputs(; mtheta=mtheta, nzeta_p=nzeta_p, nfp=3, n_modes=[1], odd=0.07)
            asym_full = GeneralizedPerturbedEquilibrium.Vacuum.expand_field_periods(asym)
            asym_plasma = GeneralizedPerturbedEquilibrium.Vacuum.PlasmaGeometry3D(asym_full)
            asym_wall = GeneralizedPerturbedEquilibrium.Vacuum.WallGeometry3D(asym_full, asym_plasma, walled)
            @test GeneralizedPerturbedEquilibrium.Vacuum.stell_sym_map(asym_plasma, asym_wall, 3) === nothing

            # Columns of U: grid point `p` (and its partner `q`) with coefficients `cp`, `cq`.
            _basis_U(sym_basis) = begin
                nfp_pts = length(sym_basis.σ_map)
                Us = [zeros(ComplexF64, nfp_pts, sz) for sz in sym_basis.block_sizes]
                for col in sym_basis.columns
                    U = Us[col.block]
                    U[col.p, col.slot] = col.cp
                    col.q != col.p && (U[col.q, col.slot] = col.cq)
                end
                return Us
            end

            # D̂_sym = U† D̂ U. nfp = 1 and k = 0 split into two real half-size blocks, k ≠ 0 becomes real at full size, and
            # nfp = 4, k = 2 is the self-conjugate class that needs the signed reflection rather than the half-twist.
            for (nfp, k) in [(1, 0), (3, 0), (3, 1), (4, 2), (2, 1)]
                inp = _stell_inputs(; mtheta=mtheta, nzeta_p=nzeta_p, nfp=nfp, n_modes=[k])
                geom = GeneralizedPerturbedEquilibrium.Vacuum.expand_field_periods(inp)
                plas = GeneralizedPerturbedEquilibrium.Vacuum.PlasmaGeometry3D(geom)
                wal = GeneralizedPerturbedEquilibrium.Vacuum.WallGeometry3D(geom, plas, nothing)
                mirror = GeneralizedPerturbedEquilibrium.Vacuum.stell_sym_map(plas, wal, nfp)
                @test mirror !== nothing
                nfp_pts = plas.mtheta * plas.nzeta ÷ nfp
                ω = ComplexF64[cis(-2π * (k * d) / nfp) for d in 0:(nfp-1)]
                phases = GeneralizedPerturbedEquilibrium.Vacuum.is_self_conjugate(k, nfp) ? round.(real.(ω)) : ω
                T = eltype(phases)
                patch_rad = min(11, (plas.nzeta - 1) ÷ 2)   # the nfp = 1, 2 grids are narrower than 23 points
                D_k = [zeros(T, nfp_pts, nfp_pts)]
                S_k = [zeros(T, nfp_pts, nfp_pts)]
                GeneralizedPerturbedEquilibrium.Vacuum.compute_3D_kernel_matrices!(D_k, S_k, plas, plas, patch_rad, 20, 5, phases, nothing)

                sym_basis = GeneralizedPerturbedEquilibrium.Vacuum.StellSymBasis(mirror, mtheta, k, nfp)
                Ds = [zeros(Float64, sz, sz) for sz in sym_basis.block_sizes]
                Ss = [zeros(Float64, sz, sz) for sz in sym_basis.block_sizes]
                GeneralizedPerturbedEquilibrium.Vacuum.compute_3D_kernel_matrices!(Ds, Ss, plas, plas, patch_rad, 20, 5, phases, sym_basis)

                Us = _basis_U(sym_basis)
                for (b, U) in enumerate(Us)
                    Dt = U' * (D_k[1] * U)
                    St = U' * (S_k[1] * U)
                    @test isapprox(real.(Dt), Ds[b]; rtol=1e-9, atol=1e-9 * maximum(abs, Ds[b]))
                    @test isapprox(real.(St), Ss[b]; rtol=1e-9, atol=1e-9 * maximum(abs, Ss[b]))
                    @test maximum(abs, imag.(Dt)) ≤ 1e-9 * maximum(abs, Dt)
                    @test maximum(abs, imag.(St)) ≤ 1e-9 * maximum(abs, St)
                end
                if length(Us) == 2
                    cross = Us[1]' * (D_k[1] * Us[2])
                    @test maximum(abs, cross) ≤ 1e-9 * maximum(abs, D_k[1])
                end
            end

            # Every reduced-vs-full check above uses a symmetric boundary; this takes the general complex path, with pairing
            asym_red = _stell_inputs(; mtheta=mtheta, nzeta_p=nzeta_p, nfp=3, n_modes=[1, 2, 3, 4], odd=0.07)
            asym_ref = GeneralizedPerturbedEquilibrium.Vacuum.expand_field_periods(asym_red)
            for ws in (nothing, walled)
                red = compute_vacuum_response(asym_red, ws; compute_Iv=true)
                ref = compute_vacuum_response(asym_ref, ws; compute_Iv=true)
                @test isapprox(red.wv, ref.wv; rtol=1e-10)
                @test isapprox(red.I_v, ref.I_v; rtol=1e-10)
            end
        end

        @testset "Kernel3D laplace_kernel" begin
            SV = GeneralizedPerturbedEquilibrium.Vacuum.SVector
            G, K = GeneralizedPerturbedEquilibrium.Vacuum.laplace_kernel(SV(1.0, 0.0, 0.0), SV(2.0, 0.0, 0.0), SV(1.0, 0.0, 0.0))
            # Kernel returns 1/|r_obs - r_src| (4π factor applied elsewhere in BIE)
            dist = sqrt((2.0 - 1.0)^2 + 0 + 0)
            @test isapprox(G, 1.0 / dist)
            @test isfinite(G)
            @test K isa Float64
            @test isfinite(K)
        end

        @testset "Kernel3D extract_patch!" begin
            # 4×4 grid (npol=4, ntor=4), PATCH_DIM=3, center at (2,2)
            data = collect(1.0:16.0)
            patch_out = zeros(3, 3)
            GeneralizedPerturbedEquilibrium.Vacuum.extract_patch!(patch_out, data, 2, 2, 4, 4, 3)
            # Center of patch should be data at (2,2) = index 2+4*(2-1)=6
            @test patch_out[2, 2] == 6.0
            @test patch_out[1, 1] == 1.0
            # Periodic wrap: centered at (1,1), corner (0,0) wraps to (4,4) = 16
            GeneralizedPerturbedEquilibrium.Vacuum.extract_patch!(patch_out, data, 1, 1, 4, 4, 3)
            @test patch_out[1, 1] == 16.0
        end

        @testset "singular_quadrature_params clamps the patch to the toroidal grid" begin
            VAC = GeneralizedPerturbedEquilibrium.Vacuum
            @test (@test_logs VAC.singular_quadrature_params(48, 33, 1)) == (16, 24, 11)
            @test (@test_logs (:warn, r"at least 33 per field period") VAC.singular_quadrature_params(48, 24, 1)) == (11, 24, 11)
            # nzeta counts one field period: 7 × 5 = 35 full-torus points hold the 33-point patch, 6 × 5 = 30 do not
            @test (@test_logs VAC.singular_quadrature_params(48, 7, 5)) == (16, 24, 11)
            @test (@test_logs (:warn, r"at least 7 per field period") VAC.singular_quadrature_params(48, 6, 5)) == (14, 24, 11)
        end

        @testset "Kernel3D manufactured exterior solution converges at high order" begin
            # χ from point charges inside a rotating ellipse is harmonic outside it, so K χ = G b with b = ∇χ · n on the
            # surface's own (area-weighted) normals, which the kernel uses; solving for χ measures the kernel's error.
            VAC = GeneralizedPerturbedEquilibrium.Vacuum
            function surf(θ, φ)
                R = 1 + 0.3cos(θ) + 0.06cos(θ - 3φ)
                return [R * cos(φ), R * sin(φ), 0.35sin(θ) - 0.06sin(θ - 3φ)]
            end
            charges = [([cos(a), sin(a), z], q) for (a, z, q) in ((0.3, 0.05, 1.0), (2.1, -0.04, -0.7), (4.0, 0.0, 0.5))]
            χ(x) = sum(q / norm(x - y) for (y, q) in charges)
            ∇χ(x) = -sum(q * (x - y) / norm(x - y)^3 for (y, q) in charges)
            function manufactured_error(mt)
                nz = 3mt
                pts = [surf(2π * (i - 1) / mt, 2π * (j - 1) / nz) for j in 1:nz for i in 1:mt]
                inp = VacuumInput(; x=getindex.(pts, 1), y=getindex.(pts, 2), z=getindex.(pts, 3), mtheta_in=mt, nzeta_in=nz,
                    m_modes=[0], n_modes=[0], mtheta=mt, nzeta=nz, nfp=1)
                plasma = VAC.PlasmaGeometry3D(VAC.expand_field_periods(inp))
                K, G = [zeros(mt * nz, mt * nz)], [zeros(mt * nz, mt * nz)]
                VAC.compute_3D_kernel_matrices!(K, G, plasma, plasma, VAC.singular_quadrature_params(mt, nz, 1)..., [1.0])
                x = [χ(plasma.r[k, :]) for k in axes(plasma.r, 1)]
                b = [dot(∇χ(plasma.r[k, :]), plasma.normal[k, :]) for k in axes(plasma.r, 1)]
                return norm(K[1] \ (G[1] * b) - x) / norm(x)
            end
            e16, e32 = manufactured_error(16), manufactured_error(32)
            @test e16 < 1e-3
            @test e32 < 5e-6
            @test e32 < 1e-2 * e16   # faster than h⁶
        end
    end

    @testset "reset_caches! empties the run-filled caches" begin
        # The precompile workload calls these before serializing the package image, so a stale name here fails the build.
        VAC = GeneralizedPerturbedEquilibrium.Vacuum
        KF = GeneralizedPerturbedEquilibrium.KineticForces
        VAC.get_pn_quad_cache(3)
        KF._quadrature_weights(8)
        @test !isempty(VAC._PN_CACHE)
        @test !isempty(KF._QUAD_WEIGHTS)
        @test VAC.reset_caches!() === nothing
        @test isempty(VAC._PN_CACHE)
        @test KF.reset_caches!() === nothing
        @test isempty(KF._QUAD_WEIGHTS)
    end
end
