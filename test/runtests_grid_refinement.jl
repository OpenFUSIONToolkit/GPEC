using Test
using GeneralizedPerturbedEquilibrium
const GridRef = GeneralizedPerturbedEquilibrium.Equilibrium

@testset "Grid Refinement" begin

    @testset "_fourth_derivative_nodes" begin
        # Exact on a quartic over nonuniform nodes (and narrow strided domain < 4·dx_max): f'''' = 24
        xs = [0.0, 0.1, 0.25, 0.33, 0.5, 0.62, 0.8, 0.93, 1.0]
        d4, _ = GridRef._fourth_derivative_nodes(xs, xs .^ 4)
        @test all(isapprox.(d4, 24.0; rtol=1e-8))
        xs_narrow = collect(range(0.92, 0.95; length=10))
        d4n, hstn = GridRef._fourth_derivative_nodes(xs_narrow, xs_narrow .^ 4; dx_max=0.01)
        @test all(isapprox.(d4n, 24.0; rtol=1e-6)) && all(>(0), hstn)

        # Zero on a cubic (divided differences of order 4 vanish)
        d4c, _ = GridRef._fourth_derivative_nodes(xs, 2.0 .* xs .^ 3 .- xs)
        @test all(abs.(d4c) .< 1e-8)

        # Fewer than 5 nodes: returns zeros
        @test first(GridRef._fourth_derivative_nodes([0.0, 0.5, 1.0], [1.0, 2.0, 3.0])) == zeros(3)
    end

    @testset "_equidistribute" begin
        xs = collect(range(0.0, 1.0; length=101))

        # Constant density -> uniform grid
        nodes = GridRef._equidistribute(xs, fill(10.0, 101), 20)
        @test length(nodes) == 21
        @test nodes[1] == 0.0 && nodes[end] == 1.0
        @test all(isapprox.(diff(nodes), 0.05; atol=1e-10))

        # Localized density bump attracts a proportional share of the knots
        rho = fill(1.0, 101)
        rho[41:60] .= 100.0  # bump on [0.4, 0.6)
        nodes = GridRef._equidistribute(xs, rho, 50)
        @test all(diff(nodes) .> 0)
        in_bump = count(x -> 0.4 <= x <= 0.6, nodes)
        @test in_bump > 40  # bump carries ~95% of the density integral
    end

    @testset "merge_mandatory_nodes" begin
        grid = collect(range(0.0, 1.0; length=11))  # spacing 0.1, delta_min = 0.025

        # Empty mandatory is the identity
        @test GridRef.merge_mandatory_nodes(grid, Float64[]) == grid

        # Plain insertion away from existing nodes
        merged = GridRef.merge_mandatory_nodes(grid, [0.55])
        @test 0.55 in merged
        @test length(merged) == 12
        @test all(diff(merged) .> 0)

        # Snap: existing node within delta_min of the mandatory one is dropped
        merged = GridRef.merge_mandatory_nodes(grid, [0.51])
        @test (0.51 in merged) && !(0.5 in merged)
        @test length(merged) == 11

        # Endpoints always win: out-of-span and near-endpoint mandatory nodes are discarded
        merged = GridRef.merge_mandatory_nodes(grid, [-0.1, 0.0, 1.0, 1.2, 0.001, 0.999])
        @test merged == grid

        # Near-duplicate mandatory pair collapses to the first (same physical surface)
        merged = GridRef.merge_mandatory_nodes(grid, [0.55, 0.55 + 1e-15])
        @test count(x -> abs(x - 0.55) < 0.01, merged) == 1
        @test minimum(diff(merged)) > 1e-3

        # Distinct mandatory nodes farther apart than delta_min both survive
        merged = GridRef.merge_mandatory_nodes(grid, [0.42, 0.47])
        @test (0.42 in merged) && (0.47 in merged)
        @test all(diff(merged) .> 0)
    end

    @testset "psihigh is clamped where the knot floor outgrows the 2% rule" begin
        limit = GridRef.PSIHIGH_RESOLVED_MAX
        @test GridRef.min_knot_spacing(limit) ≈ GridRef.MIN_KNOT_SPACING_EDGE_FRAC * (1 - limit)
        @test GridRef.min_knot_spacing(1 - 0.5 * (1 - limit)) > GridRef.MIN_KNOT_SPACING_EDGE_FRAC * 0.5 * (1 - limit)
        config = @test_logs (:warn, r"closer to the separatrix than the radial grid resolves") match_mode = :any GridRef.EquilibriumConfig(; eq_filename="unused", psihigh=1 - 1e-6)
        @test config.psihigh == limit
        @test (@test_logs min_level = Base.CoreLogging.Warn GridRef.EquilibriumConfig(; eq_filename="unused", psihigh=limit)).psihigh == limit
        @test (@test_logs min_level = Base.CoreLogging.Warn GridRef.EquilibriumConfig(; eq_filename="unused", psihigh=1.0)).psihigh == 1.0
    end

    @testset "enforce_min_spacing" begin
        # No-op when already coarser than the floor
        g = collect(range(0.0, 1.0; length=6))  # spacing 0.2
        @test GridRef.enforce_min_spacing(g, 0.01) == g

        # Thins to respect an arbitrary hmin > 1e-4 ceiling, keeping both endpoints
        g = collect(range(0.0, 1.0; length=11))  # spacing 0.1
        f = GridRef.enforce_min_spacing(g, 0.25)
        @test f[1] == 0.0 && f[end] == 1.0
        @test minimum(diff(f)) >= 0.25 - 1e-12

        # Preserves geometric core-model knots and cep axis/separatrix knots while thinning sub-1e-7 duplicates
        core_log = [1e-4 * (0.03 / 1e-4)^(i / 36) for i in 0:36]
        @test GridRef.enforce_min_spacing(core_log) == core_log
        cep = [1e-4 + (0.9995 - 1e-4) * sin((i / 1024) * (π / 2))^2 for i in 0:1024]
        f = GridRef.enforce_min_spacing(cep, GridRef.MIN_KNOT_SPACING)
        @test f[1] == cep[1] && f[end] == cep[end]
        @test all(i -> f[i+1] - f[i] >= GridRef.min_knot_spacing(0.5 * (f[i] + f[i+1])) - 1e-12, 1:(length(f)-1))
        @test count(<(0.005), f) == count(<(0.005), cep)
        @test count(>(0.995), f) >= 40
        @test GridRef.enforce_min_spacing(sort!(vcat(f, f[1] + 1e-8, f[end] - 1e-8)), GridRef.MIN_KNOT_SPACING) == f
    end

    @testset "bracket_mandatory_nodes" begin
        grid = collect(range(0.0, 1.0; length=21))  # spacing 0.05

        # Empty centers is the identity
        @test GridRef.bracket_mandatory_nodes(grid, Float64[], Float64[], 1e-4) == grid

        # A rational is centered between a bracket pair, never on a knot, in a clean interval.
        b = GridRef.bracket_mandatory_nodes(grid, [0.5], [0.01], 1e-4)
        @test all(diff(b) .> 0)
        @test !any(g -> abs(g - 0.5) < 1e-12, b)          # 0.5 is not a knot
        k = searchsortedlast(b, 0.5)
        @test b[k] < 0.5 < b[k+1]                          # interior to one interval
        # bracket knots straddle the center symmetrically at ~half the local spacing (blended)
        @test isapprox(0.5 - b[k], b[k+1] - 0.5; rtol=0.2)

        # Two well-separated centers each get a clean interval; grid stays strictly increasing
        b = GridRef.bracket_mandatory_nodes(grid, [0.3, 0.7], [0.01, 0.01], 1e-4)
        @test all(diff(b) .> 0)
        for c in (0.3, 0.7)
            @test !any(g -> abs(g - c) < 1e-12, b)
        end

        # Close centers (e.g. two reverse-shear crossings near q_min) get brackets capped at half their gap, so each
        # still sits alone in its own interval; the cut below the stencil floor warns.
        b = @test_logs (:warn, r"capped") match_mode = :any GridRef.bracket_mandatory_nodes(grid, [0.5, 0.51], [0.01, 0.01], 1e-4)
        @test all(diff(b) .> 0)
        for c in (0.5, 0.51)
            k = searchsortedlast(b, c)
            @test b[k] < c < b[k+1] && isapprox(c - b[k], b[k+1] - c; rtol=1e-6)
        end
        @test searchsortedlast(b, 0.5) != searchsortedlast(b, 0.51)
        # A near-tangent surface (huge or infinite stencil) is capped by the domain edges instead of clearing the grid.
        for hw in (1e6, Inf)
            b = @test_logs (:warn, r"capped") match_mode = :any GridRef.bracket_mandatory_nodes(grid, [0.3], [hw], 1e-4)
            @test count(<(0.3), b) >= 3 && count(>(0.3), b) >= 3
        end
        # Centers within collapse_atol still share one bracket instead of erroring.
        @test all(diff(GridRef.bracket_mandatory_nodes(grid, [0.5, 0.5 + 1e-9], [0.01, 0.01], 1e-4)) .> 0)
    end

    @testset "_validate_psi_nodes" begin
        grid = collect(range(0.01, 0.99; length=10))
        @test GridRef._validate_psi_nodes(grid, 0.01, 0.99) === grid
        @test_throws ErrorException GridRef._validate_psi_nodes(reverse(grid), 0.01, 0.99)
        @test_throws ErrorException GridRef._validate_psi_nodes(grid, 0.02, 0.99)
        @test_throws ErrorException GridRef._validate_psi_nodes(grid, 0.01, 0.995)
        @test_throws ErrorException GridRef._validate_psi_nodes([0.5], 0.5, 0.5)
    end

    @testset "automatic edge request" begin
        cfg(; kwargs...) = GridRef.EquilibriumConfig(; eq_type="efit", eq_filename="unused", kwargs...)
        # Left at its default, psihigh is chosen by the code only where the auto grid can resolve the edge.
        @test cfg().psihigh == 1.0 && GridRef.wants_auto_edge(cfg())
        @test GridRef.requested_psihigh(cfg()) == 1.0 - GridRef.AUTO_EDGE_GAP
        for fixed in (cfg(; mpsi=128), cfg(; grid_type="core_edge_packed"), cfg(; eq_type="ifile"))
            @test !GridRef.wants_auto_edge(fixed) && GridRef.requested_psihigh(fixed) == GridRef.DEFAULT_PSIHIGH
        end
        # An explicit value is a request, not a cap on an automatic choice.
        @test !GridRef.wants_auto_edge(cfg(; psihigh=0.999)) && GridRef.requested_psihigh(cfg(; psihigh=0.999)) == 0.999

        grid = [0.01, 0.5, 0.99, 0.999, 0.9995, 0.99951, 0.9999]
        cut = GridRef.truncate_psi_grid(grid, 0.999515)
        @test cut == [0.01, 0.5, 0.99, 0.999, 0.9995, 0.999515]   # 0.99951 crowds the new edge
        @test GridRef.truncate_psi_grid(grid, 0.99995) === grid
    end

    @testset "density concentrates knots at a synthetic layer" begin
        # tanh pedestal at rho=0.9 on a nonuniform rho grid; density must peak in the layer
        xs = collect(range(0.01, 0.9995; length=201)) .^ 0.8
        sort!(xs)
        psi = xs .^ 2
        vals = tanh.((xs .- 0.9) ./ 0.05)
        rho = zeros(length(xs))
        GridRef._density_from_curvature!(rho, xs, psi, vals, 1.0, 3e-3)
        # Density peaks inside the layer and vanishes (noise floor) far from it
        layer = [0.8 <= x <= 0.99 for x in xs]
        far = [x < 0.5 for x in xs]
        @test maximum(rho[layer]) == maximum(rho)
        @test maximum(rho[layer]) > 100.0
        @test maximum(rho[far]) == 0.0

        # tau^(-1/3) scaling of the density (h^3 derivative error model); taus chosen so
        # neither endpoint hits the spacing clamps
        rho_tight = zeros(length(xs))
        GridRef._density_from_curvature!(rho_tight, xs, psi, vals, 1.0, 3e-6)
        ratio = maximum(rho_tight) / maximum(rho)
        @test isapprox(ratio, 10.0; rtol=0.3)  # (3e-3/3e-6)^(1/3) = 10
    end

    @testset "Solovev two-pass integration" begin
        eq_config = GeneralizedPerturbedEquilibrium.Equilibrium.EquilibriumConfig(;
            eq_type="sol", grid_type="auto", mpsi=0, psi_accuracy=1e-3,
            psilow=0.01, psihigh=0.995)
        sol_config = GeneralizedPerturbedEquilibrium.Equilibrium.SolovevConfig()

        @test GridRef.wants_two_pass(eq_config)

        equil1 = GridRef.PlasmaEquilibrium(eq_config, sol_config)

        # Rational nodes land exactly on q = m/n surfaces
        rat = GeneralizedPerturbedEquilibrium.ForceFreeStates.rational_psi_nodes(equil1; nlow=1, nhigh=2)
        @test !isempty(rat) && issorted(rat)
        for p in rat
            q = equil1.profiles.q_spline(p)
            @test isapprox(q, round(2q) / 2; atol=1e-6)  # m/n with n in 1:2 is a half-integer
        end

        grid = GridRef.refined_psi_grid(equil1; tau=eq_config.psi_accuracy, mandatory=rat, singfac_min=1e-4, n_min=1)
        @test all(diff(grid) .> 0)
        @test grid[1] == eq_config.psilow && grid[end] == eq_config.psihigh

        # Rationals are bracketed, not pinned: each sits strictly interior to a clean interval —
        # never on a knot — with its Δ′ matching stencil [p ± singfac_min/|n·q′|] free of knots, so
        # the cubic 3rd derivative the singular extraction samples is single-valued across it.
        for p in rat
            dpsi = 1e-4 / abs(equil1.profiles.q_deriv(p))
            @test minimum(abs.(grid .- p)) > dpsi          # no knot inside the matching stencil
            k = searchsortedlast(grid, p)
            @test 1 <= k < length(grid)                    # p interior to (grid[k], grid[k+1])
        end
        @test minimum(diff(grid)) > 0

        # Pass 2 honors the refined grid exactly
        equil2 = GridRef.PlasmaEquilibrium(eq_config, sol_config; override_psi_nodes=grid)
        @test equil2.profiles.xs == grid
        @test equil2.rzphi_xs == grid

        # The equilibrium keeps its config, so reform needs no input.
        @test equil1.analytic === sol_config
        equil2r = GridRef.reform(equil1, grid)
        @test equil2r.rzphi_xs == equil2.rzphi_xs
        @test map(equil2r.profiles.q_spline, grid) == map(equil2.profiles.q_spline, grid)
        @test equil2r.rzphi_rsquared((0.5, 0.3)) == equil2.rzphi_rsquared((0.5, 0.3))

        # The one-call constructor implies eq_type from the config type and gives the same pass 1.
        equil1c = GridRef.PlasmaEquilibrium(sol_config; grid_type="auto", mpsi=0, psi_accuracy=1e-3, psilow=0.01, psihigh=0.995)
        @test equil1c.config.eq_type == "sol" && equil1c.rzphi_xs == equil1.rzphi_xs
        @test_throws ErrorException GridRef.PlasmaEquilibrium(sol_config; eq_type="lar")
        @test_throws ErrorException GridRef.PlasmaEquilibrium(eq_config)  # analytic kind without its config
        @test GridRef.analytic_eq_type(GridRef.TJAnalyticConfig()) == "tj_analytic"

        # Solovev has finite edge q, so the auto grid must classify it as limited: no separatrix
        # log law, on either pass, even with the absolute r² floor disabled (the relative
        # log-vs-linear comparison is what rejects it).
        @test GridRef.edge_q_law(equil1) === nothing
        @test GridRef.edge_q_law(equil2) === nothing
        @test GridRef.edge_q_law(equil1; min_r2=-Inf) === nothing
    end

    @testset "edge_q_law accepts a diverted edge" begin
        using TOML
        dir_path = joinpath(dirname(@__DIR__), "examples", "DIIID-like_ideal_example")
        inputs = TOML.parsefile(joinpath(dir_path, "gpec.toml"))
        equil = GridRef.PlasmaEquilibrium(GeneralizedPerturbedEquilibrium.equilibrium_config(inputs, dir_path), nothing)
        fit = GridRef.edge_q_law(equil)
        @test fit !== nothing
        @test fit.A < 0
        @test fit.r2_log > fit.r2_linear
        # The shear-consistency check is live: this fit's slope is ~5% off the measured
        # -(1-psi)q', so a tolerance tighter than that must reject it.
        @test GridRef.edge_q_law(equil; shear_ratio=1.01) === nothing

        # Implied knot count does not depend on pass-1 resolution
        uniform_equil(m) = GridRef.PlasmaEquilibrium(
            GeneralizedPerturbedEquilibrium.equilibrium_config(
                merge(inputs, Dict("Equilibrium" => merge(inputs["Equilibrium"], Dict("grid_type" => "uniform", "mpsi" => m)))),
                dir_path), nothing)
        @test isapprox(GridRef.implied_knot_count(uniform_equil(256); tau=1e-3),
            GridRef.implied_knot_count(uniform_equil(1024); tau=1e-3); rtol=0.05)
    end

    @testset "flat channels are skipped and PEST nu is exact" begin
        # Exact-zero and constant channels carry no curvature; roundoff-level angles are skipped
        # without diluting real O(0.1)-turn shaping; a near-zero pressure is floored at 1e-6 B_ref².
        @test GridRef._channel_scale(zeros(5)) == 0.0
        @test GridRef._channel_scale(fill(2.0, 5)) == 0.0
        @test GridRef._channel_scale([0.0, 1e-16, -1e-16]; kind=:angle) == 0.0
        @test GridRef._channel_scale([0.0, 0.08, -0.03]; kind=:angle) == 0.08
        @test GridRef._channel_scale([0.0, 1e-9]; kind=:pressure, b_ref2=4.0) == 4e-6

        sol_config = GeneralizedPerturbedEquilibrium.Equilibrium.SolovevConfig()
        eq_pest = GridRef.PlasmaEquilibrium(sol_config; jac_type="pest", grid_type="auto", mpsi=0, psi_accuracy=1e-3, psilow=0.01, psihigh=0.995)
        @test all(iszero, eq_pest.rzphi_nu.nodal_derivs.partials[1, :, :])
        # The background floor bounds every refined interval by h_max(τ) = 0.01 at τ = 1e-3, so a smooth
        # equilibrium no longer collapses to a few dozen knots, and PEST no longer saturates the knot cap.
        grid = GridRef.refined_psi_grid(eq_pest; tau=1e-3)
        @test maximum(diff(grid)) <= 0.01 + GridRef.MIN_KNOT_SPACING
        @test length(grid) - 1 < GridRef.REFINED_N_CAP ÷ 2

        # Flooring h_max at 2/REFINED_N_CAP keeps tight τ from saturating the cap and thinning rational patches.
        grid_tight = GridRef.refined_psi_grid(eq_pest; tau=1e-6, mandatory=[0.5])
        @test length(grid_tight) - 1 < GridRef.REFINED_N_CAP
        @test minimum(diff(filter(x -> 0.495 <= x <= 0.505, grid_tight))) < 0.6 * maximum(diff(filter(x -> 0.2 <= x <= 0.4, grid_tight)))
    end
end
