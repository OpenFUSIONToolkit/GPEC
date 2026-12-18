using TOML
using HDF5
include("display_check.jl")

# A result that states given deck sections, for the record_inputs! ownership rule.
struct _RecordedSections
    sections::Dict{String,Any}
end
GeneralizedPerturbedEquilibrium.Utilities.deck_sections(r::_RecordedSections) = r.sections

# Static pressure flattening across islands of given width, on the coarse TJ fixture equilibrium.
@testset "island flattening" begin
    GPEC = GeneralizedPerturbedEquilibrium
    IF = GPEC.Tearing.IslandFlattening
    template = joinpath(@__DIR__, "test_data", "regression_tj_ideal_example")
    deck = TOML.parsefile(joinpath(template, "gpec.toml"))
    equil = GPEC.Equilibrium.PlasmaEquilibrium(GPEC.equilibrium_config(deck, template), GPEC.analytic_config(deck))
    prof = equil.profiles
    p(psi) = prof.P_spline(psi) / GPEC.Equilibrium.mu0
    dV(psi) = prof.dVdpsi_spline(psi)
    one = island_flattening(equil; widths=Dict("2/1" => 0.05))
    psi_s = only(one.islands).psi
    lo, hi = prof.xs[1], prof.xs[end]
    # Midpoint rule; volumes count from the axis, extrapolating dV/dψ inside psilow as the equilibrium does.
    mid(f, a, b; n=20_000) = sum(f(a + (b - a) * (k - 0.5) / n) for k in 1:n) * (b - a) / n
    volume_inside(x) = mid(dV, 0.0, x)

    @testset "the Fortran trapezoid rule converges to the closed form" begin
        # Fortran GPEC: zero dp/dψ on the island, anchor at the edge, integrate inward on a grid.
        grid = range(prof.xs[1], prof.xs[end]; length=200_001)
        dp = [abs(x - psi_s) <= 0.025 ? 0.0 : prof.P_deriv(x) / GPEC.Equilibrium.mu0 for x in grid]
        pm = similar(dp)
        pm[end] = p(grid[end])
        for i in (length(grid)-1):-1:1
            pm[i] = pm[i+1] - 0.5 * (dp[i+1] + dp[i]) * step(grid)
        end
        @test pm[1] ≈ IF.flattened_pressure(p, one.intervals, grid[1]) rtol = 1e-5
        # Inside psilow the whole drop applies.
        dW = 1.5 * (sum((p(x) - y) * dV(x) for (x, y) in zip(grid, pm)) * step(grid) + (p(lo) - pm[1]) * volume_inside(lo))
        @test dW ≈ one.delta_W rtol = 1e-3
    end

    @testset "narrow islands: ΔW → 0 and ΔW ∝ w" begin
        @test island_flattening(equil; widths=Dict("2/1" => 0.0)).delta_W == 0
        small = [island_flattening(equil; widths=Dict("2/1" => w)).delta_W for w in (1e-3, 2e-3)]
        @test small[2] / small[1] ≈ 2 rtol = 1e-2
        # Leading order: the drop −p′w across the island lowers everything inward of it.
        @test small[1] ≈ 1.5 * (-prof.P_deriv(psi_s) / GPEC.Equilibrium.mu0) * 1e-3 * volume_inside(psi_s) rtol = 2e-2
    end

    @testset "overlapping islands are flattened once" begin
        # The 2/1 (ψ_N ≈ 0.48) and 5/2 (≈ 0.79) islands overlap, so they flatten one interval.
        widths = Dict("2/1" => 0.4, "5/2" => 0.3)
        two = island_flattening(equil; widths)
        (a, b) = only(two.intervals)
        @test (a, b) == (two.islands[1].psi_in, two.islands[2].psi_out)
        alone = [island_flattening(equil; widths=Dict(k => v)).delta_W for (k, v) in widths]
        @test two.delta_W < sum(alone)
        n = 200_000
        grid = range(prof.xs[1], prof.xs[end]; length=n + 1)
        mids = (grid[1:end-1] .+ grid[2:end]) ./ 2
        # Inside psilow the whole drop applies.
        @test two.delta_W ≈ 1.5 * (sum((p(x) - IF.flattened_pressure(p, [(a, b)], x)) * dV(x) for x in mids) * step(grid) + (p(a) - p(b)) * volume_inside(lo)) rtol = 1e-6
        @test two.delta_p0 ≈ only(two.delta_p) ≈ p(a) - p(b)
        # Inside the island the pressure sits at its outer-edge value.
        @test IF.flattened_pressure(p, two.intervals, (a + b) / 2) ≈ p(b)
    end

    @testset "edges, bootstrap fraction and bad input" begin
        wide = island_flattening(equil; widths=Dict("2/1" => 4.0))
        @test only(wide.islands).clipped
        # The whole profile flattens to its boundary value.
        @test wide.delta_W ≈ 1.5 * (mid(x -> p(x) * dV(x), 0.0, hi) - p(hi) * volume_inside(hi)) rtol = 1e-7
        # A uniform ⟨j_bs·B⟩ loses the volume fraction of the flattened interval.
        frac = island_flattening(equil; widths=Dict("2/1" => 0.05), jbs_B=_ -> 1.0)
        (a, b) = only(frac.intervals)
        @test frac.jbs_fraction_lost ≈ (volume_inside(b) - volume_inside(a)) / (volume_inside(hi) - volume_inside(lo)) rtol = 1e-3
        @test all(iszero, frac.jbs_B_mod[a.<frac.psi.<b])
        # A profile peaked off the island loses less than its volume share; checked by the midpoint rule.
        g(x) = exp(-((x - 0.7) / 0.1)^2)
        peaked = island_flattening(equil; widths=Dict("2/1" => 0.05), jbs_B=g)
        @test peaked.jbs_fraction_lost ≈ mid(x -> g(x) * dV(x), a, b) / mid(x -> g(x) * dV(x), lo, hi) rtol = 1e-6
        @test peaked.jbs_fraction_lost < frac.jbs_fraction_lost
        # An island reaching inside the grid's first point is clipped there.
        core = only(island_flattening(equil; widths=Dict("2/1" => 2 * only(one.islands).psi + 0.1)).islands)
        @test core.clipped && core.psi_in == prof.xs[1]
        @test isnan(one.jbs_fraction_lost) && isempty(one.jbs_B)
        @test_throws ArgumentError island_flattening(equil; widths=Dict("2-1" => 0.05))
        @test_throws ArgumentError island_flattening(equil; widths=Dict("2/1" => -0.1))
        @test_throws ArgumentError island_flattening(equil; widths=Dict("2/1" => Inf))
        @test_throws ArgumentError island_flattening(equil; widths=Dict("2/1" => 0.05, " 2/1 " => 0.05))
        @test_throws ArgumentError island_flattening(equil; widths=Dict("2/1" => 0.05), width_factor=0.0)
        @test island_flattening(equil; widths=Dict(" 2 / 1 " => 0.05)).widths == Dict("2/1" => 0.05)
    end

    @testset "stored energy from the axis, narrow and clipped islands, belt width" begin
        # W is the equilibrium's own (3/2)∫p dV over ψ_N ∈ [0, 1], so it does not depend on psilow.
        par = equil.params
        @test one.W ≈ 0.75 * par.betat * par.b0^2 * par.volume / GPEC.Equilibrium.mu0 rtol = 1e-4
        # An island narrower than the knot spacing still has a point inside it where j_bs vanishes.
        narrow = island_flattening(equil; widths=Dict("2/1" => 0.025), jbs_B=_ -> 1.0)
        (a, b) = only(narrow.intervals)
        @test !any(a .< prof.xs .< b)
        @test count(iszero, narrow.jbs_B_mod) == 1 && narrow.jbs_B_mod[narrow.psi.==(a+b)/2] == [0.0]
        # A clipped island flattens j_bs at the grid end too.
        edge = island_flattening(equil; widths=Dict("2/1" => 4.0), jbs_B=_ -> 1.0)
        @test all(iszero, edge.jbs_B_mod)
        # width_factor scales the belt: a 0.5 factor on 0.1 is the 0.05 belt.
        half = island_flattening(equil; widths=Dict("2/1" => 0.1), width_factor=0.5)
        @test half.intervals == one.intervals && half.delta_W == one.delta_W && half.width_factor == 0.5
        _check_display(half)
        @test occursin("Width factor", repr(MIME"text/plain"(), half))
    end

    @testset "recorded inputs: the section owner replaces its sub-tables, a separate result keeps its own" begin
        mktempdir() do dir
            path = joinpath(dir, "gpec.h5")
            flat = Dict{String,Any}("widths" => Dict{String,Any}("2/1" => 0.05))
            start = Dict{String,Any}("inner_model" => "SLAYER", "CriticalResonantField" => Dict{String,Any}("n" => 2000), "IslandFlattening" => flat)
            h5open(f -> f["Input/gpec_toml_raw"] = sprint(TOML.print, Dict("Tearing" => start)), path, "w")
            record(sections) = h5open(f -> (GPEC.Utilities.record_inputs!(f, _RecordedSections(sections)); TOML.parse(read(f["Input/gpec_toml_raw"]))["Tearing"]), path, "r+")
            @test record(Dict{String,Any}("Tearing" => Dict{String,Any}("inner_model" => "GGJ"))) == Dict("inner_model" => "GGJ", "IslandFlattening" => flat)
            @test record(Dict{String,Any}("Tearing" => Dict{String,Any}())) == Dict("IslandFlattening" => flat)
            wider = Dict{String,Any}("widths" => Dict{String,Any}("2/1" => 0.1))
            record(Dict{String,Any}("Tearing" => Dict{String,Any}("inner_model" => "CCC")))
            @test record(Dict{String,Any}("Tearing" => Dict{String,Any}("IslandFlattening" => wider))) == Dict("inner_model" => "CCC", "IslandFlattening" => wider)
        end
    end

    @testset "HDF5 output keeps the rest of Tearing/" begin
        mktempdir() do dir
            path = joinpath(dir, "gpec.h5")
            h5open(path, "w") do f
                f["Tearing/enabled"] = 1
                f["Input/gpec_toml_raw"] = sprint(TOML.print, Dict("Tearing" => Dict("inner_model" => "SLAYER")))
            end
            save_to_hdf5(path, one)
            h5open(path, "r") do f
                @test read(f["Tearing/enabled"]) == 1
                @test read(f["Tearing/IslandFlattening/Delta_W"]) == one.delta_W
                @test read(f["Tearing/IslandFlattening/Profiles/p_mod"]) == one.p_mod
                recorded = TOML.parse(read(f["Input/gpec_toml_raw"]))["Tearing"]
                @test recorded["inner_model"] == "SLAYER"
                @test recorded["IslandFlattening"]["widths"] == Dict("2/1" => 0.05)
            end
            # A TearingResult saved afterwards replaces the rest of Tearing/ and keeps the flattening.
            no_surfaces = (equil=nothing, surfaces=GPEC.ForceFreeStates.SingType[], delta_prime=nothing)
            save_to_hdf5(path, solve(TearingProblem(no_surfaces), SLAYERModel()))
            h5open(path, "r") do f
                @test read(f["Tearing/enabled"]) == 0
                @test read(f["Tearing/IslandFlattening/Delta_W"]) == one.delta_W
                @test haskey(TOML.parse(read(f["Input/gpec_toml_raw"]))["Tearing"], "IslandFlattening")
            end
        end
    end
end
