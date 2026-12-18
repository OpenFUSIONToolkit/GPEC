using Statistics
using TOML

@testset "Equilibrium Unit Tests" begin

    # --- Directory Configuration ---
    # Define the data directory for easy maintenance
    data_dir = joinpath(@__DIR__, "test_data", "CHEASE_test_data")

    @testset "Load EFIT Data" begin
        efit_config = GeneralizedPerturbedEquilibrium.Equilibrium.EquilibriumConfig(;
            eq_filename=joinpath(data_dir, "EQDSK_COCOS_02"),
            eq_type="efit",
            jac_type="boozer",
            grid_type="core_edge_packed",
            psilow=0.01,
            psihigh=0.994
        )
        # A healthy g-file takes the plain Newton path to the magnetic axis, without the bisection restart.
        logger = Test.TestLogger(; min_level=Base.CoreLogging.Warn)
        global plasma_eq_efit = Base.CoreLogging.with_logger(logger) do
            GeneralizedPerturbedEquilibrium.Equilibrium.PlasmaEquilibrium(efit_config)
        end
        @test !any(occursin("bisection", log.message) for log in logger.logs)

        @test plasma_eq_efit isa GeneralizedPerturbedEquilibrium.Equilibrium.PlasmaEquilibrium
        @test 6.5 < plasma_eq_efit.ro < 7.5 # Physical sanity check
    end

    @testset "Single-precision g-file FPOL is detected" begin
        single_precision = GeneralizedPerturbedEquilibrium.Equilibrium.gfile_fpol_single_precision
        @test single_precision(joinpath(@__DIR__, "..", "examples", "DIIID-like_ideal_example", "TkMkr_D3Dlike_Hmode.geqdsk"))
        @test !single_precision(joinpath(@__DIR__, "test_data", "TokaMaker_ifile", "g65.geqdsk"))
        @test !single_precision(joinpath(data_dir, "EQDSK_COCOS_02"))
    end

    @testset "Load EFIT Data (arclength)" begin
        arclength_config = GeneralizedPerturbedEquilibrium.Equilibrium.EquilibriumConfig(;
            eq_filename=joinpath(data_dir, "EQDSK_COCOS_02"),
            eq_type="efit_arclength",
            jac_type="boozer",
            grid_type="core_edge_packed",
            psilow=0.01,
            psihigh=0.994
        )
        global plasma_eq_arclength = GeneralizedPerturbedEquilibrium.Equilibrium.PlasmaEquilibrium(arclength_config)

        @test plasma_eq_arclength isa GeneralizedPerturbedEquilibrium.Equilibrium.PlasmaEquilibrium
        @test 6.5 < plasma_eq_arclength.ro < 7.5

        # Magnetic axis should agree with the standard efit solver within 1 mm
        @test isapprox(plasma_eq_arclength.ro, plasma_eq_efit.ro, atol=1e-3)
        @test isapprox(plasma_eq_arclength.zo, plasma_eq_efit.zo, atol=1e-3)

        # B field must be finite and positive
        B_nodes = plasma_eq_arclength.eqfun_B.nodal_derivs.partials[1, :, :]
        @test all(isfinite, B_nodes)
        @test all(>(0), B_nodes)
    end

    @testset "Load EFIT Data (by_inversion)" begin
        inversion_config = GeneralizedPerturbedEquilibrium.Equilibrium.EquilibriumConfig(;
            eq_filename=joinpath(data_dir, "EQDSK_COCOS_02"),
            eq_type="efit_by_inversion",
            jac_type="boozer",
            grid_type="core_edge_packed",
            psilow=0.01,
            psihigh=0.994
        )
        global plasma_eq_inversion = GeneralizedPerturbedEquilibrium.Equilibrium.PlasmaEquilibrium(inversion_config)

        @test plasma_eq_inversion isa GeneralizedPerturbedEquilibrium.Equilibrium.PlasmaEquilibrium
        @test 6.5 < plasma_eq_inversion.ro < 7.5

        # Magnetic axis should agree with the standard efit solver within 1 mm
        @test isapprox(plasma_eq_inversion.ro, plasma_eq_efit.ro, atol=1e-3)
        @test isapprox(plasma_eq_inversion.zo, plasma_eq_efit.zo, atol=1e-3)

        # B field must be finite and positive
        B_nodes = plasma_eq_inversion.eqfun_B.nodal_derivs.partials[1, :, :]
        @test all(isfinite, B_nodes)
        @test all(>(0), B_nodes)
    end

    @testset "Round-trip check sees inter-knot ringing" begin
        flagged(k, m) = GeneralizedPerturbedEquilibrium.Equilibrium._roundtrip_verdict(k, m) !== :ok
        @test !flagged(4.10e-6, 5.02e-6) && !flagged(3.57e-6, 4.19e-6)  # clean psihigh 0.995, 0.999
        @test flagged(1.14e-5, 1.29e-3)    # 0.9999 ringing: under the tolerance, only the ratio catches it
        @test !flagged(1.61e-4, 1.58e-4)   # smooth but coarse: ratio ~1, must not be called ringing
    end

    @testset "Resolved psihigh" begin
        # The config holds the user's request and is never written to; the value the
        # equilibrium is actually formed on rides on params.psihigh_resolved.
        for eq in (plasma_eq_efit, plasma_eq_arclength, plasma_eq_inversion)
            @test eq.params.psihigh_resolved == eq.rzphi_xs[end]
            @test eq.params.psihigh_resolved <= eq.config.psihigh
        end
        # 0.994 sits inside the closed-flux region, so nothing is clamped
        @test plasma_eq_efit.params.psihigh_resolved == 0.994

        # Requesting the separatrix itself must leave the request intact on the config
        edge_config = GeneralizedPerturbedEquilibrium.Equilibrium.EquilibriumConfig(;
            eq_filename=joinpath(data_dir, "EQDSK_COCOS_02"),
            eq_type="efit",
            jac_type="boozer",
            grid_type="core_edge_packed",
            psilow=0.01,
            psihigh=1.0
        )
        plasma_eq_edge = GeneralizedPerturbedEquilibrium.Equilibrium.PlasmaEquilibrium(edge_config)
        @test edge_config.psihigh == 1.0
        @test plasma_eq_edge.params.psihigh_resolved <= 1.0
        @test plasma_eq_edge.params.psihigh_resolved == plasma_eq_edge.rzphi_xs[end]
    end

    @testset "newq0 q-profile revision" begin
        # newq0 is a target q(0), not an index: non-integer requests must survive the config,
        # and q is positive, so a negative target is rejected.
        newq0_config(newq0) = GeneralizedPerturbedEquilibrium.Equilibrium.EquilibriumConfig(;
            eq_filename=joinpath(data_dir, "EQDSK_COCOS_02"),
            eq_type="efit",
            jac_type="boozer",
            grid_type="core_edge_packed",
            mpsi=32,
            psilow=0.01,
            psihigh=0.994,
            newq0=newq0
        )

        @test_throws ErrorException newq0_config(-1)

        # A non-integer target used to throw InexactError at construction (newq0 was ::Int)
        target_config = newq0_config(1.05)
        @test target_config.newq0 == 1.05
        eq_target = GeneralizedPerturbedEquilibrium.Equilibrium.PlasmaEquilibrium(target_config)
        @test all(isfinite, eq_target.profiles.q_spline.y)
        # Extrapolated q(0) meets the target; not exact because ffac uses the first node's F
        # rather than the extrapolated axis value.
        xs = eq_target.profiles.xs
        q_axis = eq_target.profiles.q_spline.y[1] - eq_target.profiles.q_deriv(xs[1]; hint=Ref(1)) * xs[1]
        @test isapprox(q_axis, 1.05; rtol=0.02)

        # The inverse path rescales F to meet the target too.
        Eq = GeneralizedPerturbedEquilibrium.Equilibrium
        eq_inv = Eq.PlasmaEquilibrium(
            Eq.EquilibriumConfig(; eq_type="chease_binary", eq_filename=joinpath(data_dir, "INP1_binary"),
                jac_type="boozer", mpsi=16, psilow=0.01, psihigh=0.99, r0_norm=6.8, b0_norm=7.4, newq0=1.5)
        )
        xs = eq_inv.profiles.xs
        @test isapprox(eq_inv.profiles.q_spline.y[1] - eq_inv.profiles.q_deriv(xs[1]; hint=Ref(1)) * xs[1], 1.5; rtol=0.02)
        # CHEASE supplies q directly, so a non-positive q stops the read.
        @test_throws r"GPEC requires q > 0" Eq._chease_q([1.2, -0.1], (; eq_filename="INP1"))
    end

    @testset "flux_surface_rtol must be positive and finite" begin
        for rtol in (0.0, -1e-8, NaN, Inf)
            @test_throws ErrorException GeneralizedPerturbedEquilibrium.Equilibrium.EquilibriumConfig(; flux_surface_rtol=rtol)
        end
        @test GeneralizedPerturbedEquilibrium.Equilibrium.EquilibriumConfig(; flux_surface_rtol=1e-8).flux_surface_rtol == 1e-8
    end

    @testset "an equilibrium ODE solve that stops early is an error" begin
        using OrdinaryDiffEq
        check = GeneralizedPerturbedEquilibrium.Equilibrium.check_equil_solve
        prob = ODEProblem((u, p, t) -> u, 1.0, (0.0, 10.0))
        sol = solve(prob, Vern9())
        @test check(sol, "test") === sol
        stopped = @test_logs (:warn, r"maxiters") match_mode = :any solve(prob, Vern9(); maxiters=1)
        @test_throws r"stopped early at t = .* with retcode MaxIters" check(stopped, "test")
        terminated = solve(prob, Vern9(); callback=ContinuousCallback((u, t, integrator) -> t - 0.5, terminate!))
        @test check(terminated, "test") === terminated
        # Only Success and Terminated count as finished; other "successful" codes are nonlinear-solver exits.
        stalled = OrdinaryDiffEq.SciMLBase.solution_new_retcode(sol, ReturnCode.StalledSuccess)
        @test_throws r"retcode StalledSuccess" check(stalled, "test")

        # A trial shaping solve that stops early must come out of the ν root-find, not become its ν = qa/qc fallback.
        Equil = GeneralizedPerturbedEquilibrium.Equilibrium
        tj = Equil.TJAnalyticConfig(; r0=4.0, a=1.0, q0=1.5, qa=3.6, p0=0.001, pressure_peaking=2.0, B0=12.0, ma=64, mtheta=64)
        @test_throws r"stopped early at t = .* with retcode DtNaN" Equil.tj_analytic_find_nu(Equil.TJAnalyticShapeParams(tj), tj.qa; abstol=NaN)
    end

    @testset "Deprecated TOML keys stop the run" begin
        # A listed key no longer exists, so the run stops and names it instead of ignoring it.
        GPEC = GeneralizedPerturbedEquilibrium
        @test_throws r"\[ForceFreeStates\] sets `reform_eq_with_psilim`" GPEC._stop_on_deprecated_keys(
            Dict{String,Any}("reform_eq_with_psilim" => false, "nn_low" => 1), GPEC._DEPRECATED_FFS_KEYS, "ForceFreeStates")
        @test_throws r"`moment`, `save_records`, which are no longer keys" GPEC._stop_on_deprecated_keys(
            Dict{String,Any}("moment" => "pressure", "save_records" => false, "fgar_flag" => true), GPEC._DEPRECATED_KF_KEYS, "KineticForces")
        @test_throws r"\[PerturbedEquilibrium\] sets `fixed_boundary`, which is no longer a key" GPEC._stop_on_deprecated_keys(
            Dict{String,Any}("fixed_boundary" => false, "compute_singular_coupling" => false), GPEC._DEPRECATED_PE_KEYS, "PerturbedEquilibrium")
        @test GPEC._stop_on_deprecated_keys(Dict{String,Any}("nn_low" => 1), GPEC._DEPRECATED_FFS_KEYS, "ForceFreeStates") === nothing
        # The stop runs through main, before any equilibrium work.
        mktempdir() do deck_dir
            template_dir = joinpath(@__DIR__, "test_data", "regression_solovev_ideal_example")
            foreach(name -> cp(joinpath(template_dir, name), joinpath(deck_dir, name)), readdir(template_dir))
            inputs = TOML.parsefile(joinpath(deck_dir, "gpec.toml"))
            inputs["KineticForces"] = Dict{String,Any}("moment" => 1)
            open(io -> TOML.print(io, inputs), joinpath(deck_dir, "gpec.toml"), "w")
            @test_throws r"\[KineticForces\] sets `moment`, which is no longer a key; remove from gpec.toml" GPEC.main([deck_dir])
        end
        # A listed deck key must not still be a control field, or listing it would stop runs that set a live key.
        @test !any(k -> hasfield(GPEC.ForceFreeStates.ForceFreeStatesControl, Symbol(k)), GPEC._DEPRECATED_FFS_KEYS)
        @test !any(k -> hasfield(GPEC.KineticForces.KineticForcesControl, Symbol(k)), GPEC._DEPRECATED_KF_KEYS)
        # The kinetic-profile file moved to [Equilibrium]; the stop names the new home instead of "remove".
        mktempdir() do deck_dir
            template_dir = joinpath(@__DIR__, "test_data", "regression_solovev_ideal_example")
            foreach(name -> cp(joinpath(template_dir, name), joinpath(deck_dir, name)), readdir(template_dir))
            inputs = TOML.parsefile(joinpath(deck_dir, "gpec.toml"))
            inputs["SLAYER"] = Dict{String,Any}("profile_file" => "kinetic.h5")
            open(io -> TOML.print(io, inputs), joinpath(deck_dir, "gpec.toml"), "w")
            @test_throws r"\[SLAYER\] sets keys that moved: `profile_file` \(name the kinetic-profile file once, as kinetic_file" GPEC.main([deck_dir])
            delete!(inputs, "SLAYER")
            inputs["KineticForces"] = Dict{String,Any}("kinetic_file" => "kinetic.dat")
            open(io -> TOML.print(io, inputs), joinpath(deck_dir, "gpec.toml"), "w")
            @test_throws r"\[KineticForces\] sets keys that moved: `kinetic_file` \(name the kinetic-profile file once" GPEC.main([deck_dir])
        end
        pe_keywords = union((Base.kwarg_decl(m) for f in (GPEC.plasma_response, GPEC.perturbed_equilibrium) for m in methods(f))...)
        @test !any(k -> Symbol(k) in pe_keywords, GPEC._DEPRECATED_PE_KEYS)
    end

    @testset "Deck sections parse into constructor keywords" begin
        GPEC = GeneralizedPerturbedEquilibrium
        template = joinpath(@__DIR__, "test_data", "regression_solovev_ideal_example")
        deck = TOML.parsefile(joinpath(template, "gpec.toml"))
        with(f) = (d = deepcopy(deck); f(d); d)
        @test GPEC.parse_deck(deck, template).force_balance.algorithm isa Forward
        # Unknown keys and sections, keys that moved, and sections nothing reads all stop the run.
        @test_throws r"unknown key \"qlw\" in \[ForceFreeStates\]" GPEC.parse_deck(with(d -> d["ForceFreeStates"]["qlw"] = 1.0), template)
        @test_throws r"unknown section \[Galerkn\]" GPEC.parse_deck(with(d -> d["Galerkn"] = Dict{String,Any}()), template)
        @test_throws r"`nn_low` \(set nn = n" GPEC.parse_deck(with(d -> d["ForceFreeStates"]["nn_low"] = 1), template)
        @test_throws r"`gal_nx` \(moved to \[Galerkin\] as nx\)" GPEC.parse_deck(with(d -> d["ForceFreeStates"]["gal_nx"] = 32), template)
        @test_throws r"`rpec_flag` \(removed: Δ_EF is always computed\)" GPEC.parse_deck(with(d -> d["Galerkin"] = Dict{String,Any}("rpec_flag" => true)), template)
        @test_throws r"`error_field_response` \(removed: Δ_EF is always computed\)" GPEC.parse_deck(
            with(d -> d["Galerkin"] = Dict{String,Any}("error_field_response" => true)), template)
        @test_throws r"\[Match\] sets keys that moved: `ideal`" GPEC.parse_deck(with(d -> d["Match"] = Dict{String,Any}("ideal" => true)), template)
        @test_throws r"\[DEBUG\] is retired" GPEC.parse_deck(with(d -> d["DEBUG"] = Dict{String,Any}()), template)
        @test_throws r"\[Riccati\] is set but \[ForceFreeStates\] integrator = \"Forward\"" GPEC.parse_deck(with(d -> d["Riccati"] = Dict{String,Any}()), template)
        @test_throws r"\[GGJ\] is set but neither" GPEC.parse_deck(with(d -> d["GGJ"] = Dict{String,Any}()), template)
        @test_throws r"consecutive" GPEC.parse_deck(with(d -> d["ForceFreeStates"]["nn"] = [1, 3]), template)
        no_ffs = with(d -> foreach(k -> delete!(d, k), ("ForceFreeStates", "Wall", "Forward")))
        @test_throws r"\[LocalStability\] is set but there is no \[ForceFreeStates\]" GPEC.parse_deck(no_ffs, template)
        @test_throws r"\[ForcingTerms\] is set but there is no \[PerturbedEquilibrium\]" GPEC.parse_deck(with(d -> d["ForcingTerms"] = Dict{String,Any}()), template)
        @test_throws r"\[KineticForces\] is set but neither" GPEC.parse_deck(with(d -> d["KineticForces"] = Dict{String,Any}()), template)
        @test_throws r"set kinetic_file in \[Equilibrium\]" GPEC.parse_deck(with(d -> d["ForceFreeStates"]["kinetic"] = "KineticForces"), template)
        # Values take their field types: an array becomes a range or a tuple, a string a Symbol.
        @test GPEC.parse_deck(with(d -> d["ForceFreeStates"]["nn"] = [1, 2]), template).force_balance.keywords[:nn] == 1:2
        tearing = GPEC.tearing_from_deck(
            Dict{String,Any}(
                "Tearing" => Dict{String,Any}("inner_model" => "SLAYER", "coupling_mode" => "coupled",
                    "search" => Dict{String,Any}("Q_re_range" => [-2, 2]), "CriticalResonantField" => Dict{String,Any}("n" => 500))
            )
        )
        @test tearing.problem[:coupling_mode] === :coupled
        @test tearing.config.Q_re_range === (-2.0, 2.0)
        @test tearing.problem[:critical_resonant_field].n == 500
        @test tearing.model isa SLAYERModel
        # The kinetic composition rides on [Equilibrium] and needs the kinetic file it describes.
        species = Dict{String,Any}("ion_species" => [Dict{String,Any}("z" => 1, "m" => 2, "fraction" => 1.0)], "impurity_charge" => 6)
        @test_throws r"set kinetic_file" GPEC.equilibrium_config(with(d -> merge!(d["Equilibrium"], species)), template)
        config = GPEC.equilibrium_config(with(d -> merge!(d["Equilibrium"], species, Dict{String,Any}("kinetic_file" => "k.h5"))), template)
        @test config.ion_species == [IonSpecies(; z=1, m=2, fraction=1.0)]
        @test GPEC.Equilibrium.kinetic_composition(config) == (; ion_species=config.ion_species, impurity_charge=6)
    end

    @testset "Inverse grid types (original, rho)" begin
        Eq = GeneralizedPerturbedEquilibrium.Equilibrium
        cfg(grid) = Eq.EquilibriumConfig(; eq_type="chease_binary", eq_filename=joinpath(data_dir, "INP1_binary"), jac_type="boozer",
            grid_type=grid, mpsi=16, psilow=0.01, psihigh=0.99, r0_norm=6.8, b0_norm=7.4)
        splines(eq) = (eq.rzphi_rsquared, eq.rzphi_offset, eq.rzphi_nu, eq.rzphi_jac, eq.eqfun_B, eq.eqfun_metric1, eq.eqfun_metric2)
        finite(eq) = all(isfinite, eq.profiles.dVdpsi_spline.y) && all(all(isfinite, s.nodal_derivs.partials) for s in splines(eq))

        # original: the file's own ψ nodes between psilow and psihigh, whatever mpsi
        eq_o = Eq.PlasmaEquilibrium(cfg("original"))
        xs_in = Eq.read_chease_binary(cfg("original")).rz_in_xs
        @test eq_o.rzphi_xs == [0.01; filter(x -> 0.01 < x < 0.99, xs_in); 0.99]
        @test finite(eq_o)

        # rho: starts at psilow (Fortran's rho starts at psihigh/(mpsi+1)²)
        eq_r = Eq.PlasmaEquilibrium(cfg("rho"))
        @test eq_r.rzphi_xs[[1, end]] ≈ [0.01, 0.99]
        @test finite(eq_r)
    end

    @testset "Machine-frame equilibrium field" begin
        EQ = GeneralizedPerturbedEquilibrium.Equilibrium
        FT = GeneralizedPerturbedEquilibrium.ForcingTerms
        gfile = joinpath(@__DIR__, "..", "examples", "DIIID-like_ideal_example", "TkMkr_D3Dlike_Hmode.geqdsk")
        cfg = EQ.EquilibriumConfig(; eq_filename=gfile, eq_type="efit", jac_type="hamada", grid_type="core_edge_packed", psilow=0.01, psihigh=0.995, mpsi=64, mtheta=256)
        equil = EQ.PlasmaEquilibrium(cfg)
        ingest = equil.ingest

        # A flux surface at scale × its traced minor radius, counterclockwise in the (R, Z) plane.
        psi = equil.rzphi_xs[end]
        function surface(θ; scale=1.0)
            rminor = scale .* sqrt.(equil.rzphi_rsquared.(Ref(psi), θ))
            η = 2π .* (θ .+ equil.rzphi_offset.(Ref(psi), θ))
            return equil.ro .+ rminor .* cos.(η), equil.zo .+ rminor .* sin.(η)
        end

        # On the traced knots of the outermost surface: its flux, and |B| as the solver found it.
        R, Z = surface(equil.rzphi_ys)
        B = EQ.equilibrium_field(equil, R, Z)
        @test maximum(abs, B.psi_norm .- psi) < 1e-7
        @test sqrt.(B.B_R .^ 2 .+ B.B_phi .^ 2 .+ B.B_Z .^ 2) ≈ equil.eqfun_B.(Ref(psi), equil.rzphi_ys) rtol = 1e-4
        @test all(sign.(B.B_phi) .== ingest.bt_sign)

        # Ampère just outside the plasma: counterclockwise in (R, Z) circulates about -φ̂, so the loop integral is -μ₀ I_φ.
        R, Z = surface(collect(range(0, 1; length=4001)); scale=1.03)
        B = EQ.equilibrium_field(equil, R, Z)
        mid(v) = (v[1:end-1] .+ v[2:end]) ./ 2
        ip = parse(Float64, readlines(gfile)[4][1:16])     # the header's plasma current, in A
        @test sum(mid(B.B_R) .* diff(R) .+ mid(B.B_Z) .* diff(Z)) ≈ -sign(ip) * 4π * 1e-7 * abs(ip) rtol = 1e-3

        # The coil kernel's frame: a hoop at the axis carrying current with the plasma's sign gives the same B_Z outboard.
        φ = range(0, 2π; length=721)
        hoop = FT.CoilSet("hoop", 1, 1, 1.0, 721, reshape(equil.ro .* cos.(φ), 1, 1, :), reshape(equil.ro .* sin.(φ), 1, 1, :),
            fill(equil.zo, 1, 1, 721), [ingest.ip_sign * 1e6])
        r_out = [maximum(R) + 0.05]
        Bc = (zeros(1), zeros(1), zeros(1))
        FT.compute_biot_savart_boundary!(Bc..., r_out, [0.0], [equil.zo], [hoop])
        @test sign(Bc[3][1]) == sign(EQ.equilibrium_field(equil, r_out, [equil.zo]).B_Z[1]) == -ingest.ip_sign

        # Reversing the file's signs reverses the matching components.
        flipped = deepcopy(equil)
        flipped.ingest = EQ.DirectIngest(ingest.sq_xs, ingest.sq_fs, ingest.psi_xs, ingest.psi_ys, ingest.psi_rz, ingest.rmin, ingest.rmax,
            ingest.zmin, ingest.zmax, ingest.psio, -ingest.bt_sign, -ingest.ip_sign)
        Bf = EQ.equilibrium_field(flipped, R, Z)
        @test Bf.B_R == -B.B_R && Bf.B_Z == -B.B_Z && Bf.B_phi == -B.B_phi

        # F follows the profile inside the plasma and is the edge value outside it, also past the X-point where ψ_N < 1.
        law = EQ.separatrix_q_law(equil)
        rx, zx = law.r_x[1], law.z_x[1]
        d = hypot(rx - equil.ro, zx - equil.zo)
        rr = [equil.ro, ingest.rmax - 0.01, rx + 0.06 * (rx - equil.ro) / d]
        zz = [equil.zo, equil.zo, zx + 0.06 * (zx - equil.zo) / d]
        Bv = EQ.equilibrium_field(equil, rr, zz)
        @test Bv.psi_norm[1] < 1e-6 && Bv.psi_norm[2] > 1 && Bv.psi_norm[3] < 1
        @test Bv.inside_lcfs == [true, false, false]
        @test Bv.B_phi .* rr ≈ ingest.bt_sign .* ingest.sq_fs[[1, end, end], 1] rtol = 1e-6
        @test abs(ingest.sq_fs[1, 1] - ingest.sq_fs[end, 1]) > 1e-3 * ingest.sq_fs[end, 1]

        @test_throws "outside the equilibrium's flux grid" EQ.equilibrium_field(equil, [ingest.rmax + 0.1], [0.0])
        sol = EQ.PlasmaEquilibrium(EQ.EquilibriumConfig(; eq_type="sol", psilow=0.01, psihigh=0.99, mpsi=16, mtheta=32), EQ.SolovevConfig(; mr=32, mz=32, ma=32))
        @test_throws "only g-file and IMAS" EQ.equilibrium_field(sol, [1.0], [0.0])
    end

    @testset "Load TokaMaker i-file" begin
        Eq = GeneralizedPerturbedEquilibrium.Equilibrium
        # One TokaMaker solve written by save_eqdsk (g65) and save_ifile (i33x65, real*8 and real*4)
        tk_dir = joinpath(@__DIR__, "test_data", "TokaMaker_ifile")
        cfg(type, file; kw...) = Eq.EquilibriumConfig(; eq_type=type, eq_filename=joinpath(tk_dir, file), jac_type="hamada",
            grid_type="core_edge_packed", mpsi=64, psilow=0.01, psihigh=0.99, kw...)
        eq_i = Eq.PlasmaEquilibrium(cfg("ifile", "i33x65.ifile"))
        eq_g = Eq.PlasmaEquilibrium(cfg("efit", "g65.geqdsk"))
        eq_s = Eq.PlasmaEquilibrium(cfg("ifile", "i33x65_single.ifile"))

        # Same equilibrium as the g-file of the same solve
        @test isapprox(eq_i.ro, eq_g.ro; atol=1e-4) && isapprox(eq_i.zo, eq_g.zo; atol=1e-4)
        @test isapprox(eq_i.psio, eq_g.psio; rtol=1e-6)
        @test all(isapprox(eq_i.profiles.q_spline(x), eq_g.profiles.q_spline(x); rtol=1e-3) for x in (0.2, 0.5, 0.8))

        # Grad-Shafranov residual on interior surfaces
        g = Eq.equilibrium_gse!(eq_i)
        @test median(vec(maximum(g.error; dims=2))[0.05 .< g.xs .< 0.7]) < 5e-4

        # A real*4 file reads to single-precision agreement
        @test isapprox(eq_s.psio, eq_i.psio; rtol=1e-6)
        @test all(isapprox(eq_s.profiles.q_spline(x), eq_i.profiles.q_spline(x); rtol=1e-6) for x in (0.2, 0.5, 0.8))
        @test maximum(abs.(eq_s.ingest.R_nodes .- eq_i.ingest.R_nodes)) < 1e-6

        # Re-forming from the captured ingest matches re-reading the file on the same nodes
        @test eq_i.ingest isa Eq.InverseIngest
        nodes = collect(range(0.01, 0.99; length=33))
        reformed = Eq.reform(eq_i, nodes)
        fresh = Eq.PlasmaEquilibrium(cfg("ifile", "i33x65.ifile"); override_psi_nodes=nodes)
        @test reformed.rzphi_xs == fresh.rzphi_xs == nodes
        @test map(reformed.profiles.q_spline, nodes) == map(fresh.profiles.q_spline, nodes)
        @test all(reformed.rzphi_rsquared(pt) == fresh.rzphi_rsquared(pt) && reformed.rzphi_jac(pt) == fresh.rzphi_jac(pt)
                  for pt in ((0.1, 0.0), (0.5, 0.3), (0.9, 0.7)))

        # The trailing FF′ and p′ records are ignored: a file without them reads the same
        table(file) = Eq.read_ifile(cfg("ifile", file)).ingest.sq_fs
        tabulated = table("i33x65.ifile")
        raw = read(joinpath(tk_dir, "i33x65.ifile"))
        mx = Int(reinterpret(Int32, raw[5:8])[1])
        stripped = joinpath(mktempdir(), "no_derivatives.ifile")
        write(stripped, raw[1:end-2*(8mx+8)])
        @test table(stripped) == tabulated

        # q is the field-line q of the file's geometry (Fortran inverse_run), not its tabulated q record
        qrec = 16 + 3 * (8mx + 8) + 4
        bumped = copy(raw)
        bumped[(qrec+1):(qrec+8mx)] = reinterpret(UInt8, 1.1 .* reinterpret(Float64, raw[(qrec+1):(qrec+8mx)]))
        bumped_file = joinpath(mktempdir(), "bumped_q.ifile")
        write(bumped_file, bumped)
        @test Eq.read_ifile(cfg("ifile", bumped_file)).ingest.sq_fs[:, 3] ≈ 1.1 .* tabulated[:, 3]
        @test Eq.PlasmaEquilibrium(cfg("ifile", bumped_file)).profiles.q_spline.y == eq_i.profiles.q_spline.y
    end

    @testset "TokaMaker i-file ψ bounds record" begin
        Eq = GeneralizedPerturbedEquilibrium.Equilibrium
        tk_dir = joinpath(@__DIR__, "test_data", "TokaMaker_ifile")
        cfg(file; kw...) = Eq.EquilibriumConfig(; eq_type="ifile", eq_filename=file, jac_type="hamada", grid_type="core_edge_packed", mpsi=32,
            psilow=0.01, psihigh=0.99, kw...)
        raw = read(joinpath(tk_dir, "i33x65.ifile"))  # carries the FF′ and p′ records
        mx = Int(reinterpret(Int32, raw[5:8])[1])
        psi = reinterpret(Float64, raw[21:(20+8mx)])
        stripped = raw[1:(end-2*(8mx+8))]
        record(v) = vcat(reinterpret(UInt8, [Int32(8length(v))]), reinterpret(UInt8, Float64.(v)), reinterpret(UInt8, [Int32(8length(v))]))
        dir = mktempdir()
        variant(name, bytes) = (path = joinpath(dir, name); write(path, bytes); path)
        ingest(path) = Eq.read_ifile(cfg(path)).ingest

        base_s = ingest(variant("s.ifile", stripped))

        # The true LCFS beyond the padded last surface: ψ_N shrinks by (1 - pad), psio grows by 1/(1 - pad).
        # The record is read both after r, z (sb) and after FF′, p′ (db).
        pad = 0.01
        bounds = [psi[1], psi[1] + (psi[end] - psi[1]) / (1 - pad)]
        sb = variant("sb.ifile", vcat(stripped, record(bounds)))
        db = variant("db.ifile", vcat(raw, record(bounds)))
        ing_sb = @test_logs (:info, r"ψ bounds") match_mode = :any ingest(sb)
        ing_db = ingest(db)
        for ing in (ing_sb, ing_db)
            @test ing.sq_xs ≈ base_s.sq_xs .* (1 - pad)
            @test ing.psio ≈ base_s.psio / (1 - pad)
        end
        @test ing_sb.sq_fs[:, 1:3] == ing_db.sq_fs[:, 1:3] == base_s.sq_fs[:, 1:3]

        # psihigh beyond the last surface is clamped to it; a rerun from the ingest keeps the normalisation
        eq = @test_logs (:warn, r"clamped") match_mode = :any Eq.PlasmaEquilibrium(cfg(db; psihigh=0.995))
        @test eq.params.psihigh_resolved == ing_db.sq_xs[end] ≈ eq.rzphi_xs[end]
        @test all(isfinite, eq.profiles.q_spline.y) && all(isfinite, eq.eqfun_B.nodal_derivs.partials)
        rerun = Eq.PlasmaEquilibrium(cfg(db; psihigh=0.995), Eq.build_inverse_from_ingest(cfg(db), eq.ingest))
        @test rerun.rzphi_xs == eq.rzphi_xs && rerun.psio == eq.psio
        @test rerun.profiles.q_spline.y == eq.profiles.q_spline.y
    end

    @testset "EFIT Method Consistency" begin
        # All three methods solve the same equilibrium — q-profiles should broadly agree.
        # Tolerance is 10% to allow for method-specific discretisation differences.
        q_efit = plasma_eq_efit.profiles.q_spline.y
        q_arclength = plasma_eq_arclength.profiles.q_spline.y
        q_inversion = plasma_eq_inversion.profiles.q_spline.y

        @test all(isfinite, q_arclength)
        @test all(>(0), q_arclength)
        @test all(isfinite, q_inversion)
        @test all(>(0), q_inversion)

        # Edge q values should agree to within 10%
        @test isapprox(q_arclength[end], q_efit[end], rtol=0.10)
        @test isapprox(q_inversion[end], q_efit[end], rtol=0.10)
    end

    @testset "Load CHEASE Binary" begin
        binary_config = GeneralizedPerturbedEquilibrium.Equilibrium.EquilibriumConfig(;
            eq_filename=joinpath(data_dir, "INP1_binary"),
            eq_type="chease_binary",
            jac_type="boozer",
            grid_type="core_edge_packed",
            psilow=0.01,
            psihigh=0.994,
            r0_norm=6.8,
            b0_norm=7.4
        )
        global plasma_eq_binary = GeneralizedPerturbedEquilibrium.Equilibrium.PlasmaEquilibrium(binary_config)

        @test plasma_eq_binary isa GeneralizedPerturbedEquilibrium.Equilibrium.PlasmaEquilibrium
    end

    @testset "Load CHEASE ASCII" begin
        ascii_config = GeneralizedPerturbedEquilibrium.Equilibrium.EquilibriumConfig(;
            eq_filename=joinpath(data_dir, "INP1_ascii"),
            eq_type="chease_ascii",
            jac_type="boozer",
            grid_type="core_edge_packed",
            psilow=0.01,
            psihigh=0.994,
            r0_norm=6.8,
            b0_norm=7.4
        )
        global plasma_eq_ascii = GeneralizedPerturbedEquilibrium.Equilibrium.PlasmaEquilibrium(ascii_config)

        @test plasma_eq_ascii isa GeneralizedPerturbedEquilibrium.Equilibrium.PlasmaEquilibrium
    end

    @testset "CHEASE Consistency (ASCII vs Binary)" begin
        # Both formats encode the same physical data; differences arise only from
        # floating-point text serialization in the ASCII format vs exact binary storage.
        # We use rtol=1e-6 throughout as a conservative lower bound on ASCII precision.
        rtol = 1e-6

        @testset "Magnetic axis" begin
            @test isapprox(plasma_eq_ascii.ro, plasma_eq_binary.ro; rtol)
            @test isapprox(plasma_eq_ascii.zo, plasma_eq_binary.zo; rtol)
            @test isapprox(plasma_eq_ascii.psio, plasma_eq_binary.psio; rtol)
        end

        @testset "Global parameters" begin
            @test isapprox(plasma_eq_ascii.params.q0, plasma_eq_binary.params.q0; rtol)
            @test isapprox(plasma_eq_ascii.params.qmin, plasma_eq_binary.params.qmin; rtol)
            @test isapprox(plasma_eq_ascii.params.qmax, plasma_eq_binary.params.qmax; rtol)
            @test isapprox(plasma_eq_ascii.params.qa, plasma_eq_binary.params.qa; rtol)
            @test isapprox(plasma_eq_ascii.params.bt0, plasma_eq_binary.params.bt0; rtol)
            @test isapprox(plasma_eq_ascii.params.crnt, plasma_eq_binary.params.crnt; rtol)
        end

        @testset "1D profiles" begin
            @test isapprox(plasma_eq_ascii.profiles.q_spline.y, plasma_eq_binary.profiles.q_spline.y; rtol)
            @test isapprox(plasma_eq_ascii.profiles.F_spline.y, plasma_eq_binary.profiles.F_spline.y; rtol)
            @test isapprox(plasma_eq_ascii.profiles.P_spline.y, plasma_eq_binary.profiles.P_spline.y; rtol)
            @test isapprox(plasma_eq_ascii.profiles.dVdpsi_spline.y, plasma_eq_binary.profiles.dVdpsi_spline.y; rtol)
        end

        @testset "Flux surface geometry" begin
            ascii_rfac2 = plasma_eq_ascii.rzphi_rsquared.nodal_derivs.partials[1, :, :]
            binary_rfac2 = plasma_eq_binary.rzphi_rsquared.nodal_derivs.partials[1, :, :]
            ascii_offset = plasma_eq_ascii.rzphi_offset.nodal_derivs.partials[1, :, :]
            binary_offset = plasma_eq_binary.rzphi_offset.nodal_derivs.partials[1, :, :]
            @test isapprox(ascii_rfac2, binary_rfac2; rtol)
            @test isapprox(ascii_offset, binary_offset; rtol)
        end
    end

    @testset "Data Source Comparison (EFIT vs CHEASE)" begin
        # Verify consistency between different code outputs (EFIT vs CHEASE)
        # Higher tolerance (0.05m) allowed for different physics kernels
        @test isapprox(plasma_eq_efit.ro, plasma_eq_ascii.ro, atol=0.05)
        @test isapprox(plasma_eq_efit.zo, plasma_eq_ascii.zo, atol=1e-3)
    end

    # These tests are specifically designed to catch the theta radians/turns unit bug:
    # if rz_in_ys is passed in radians instead of turns, deta is corrupted (subtracting
    # values up to 2π from values in [0,0.5]), causing physically impossible B fields
    # and wildly non-constant r² on what should be closed flux surfaces.
    @testset "CHEASE Physical Validation" begin
        b0_norm = 7.4  # CHEASE normalization field [T]

        B_nodes_binary = plasma_eq_binary.eqfun_B.nodal_derivs.partials[1, :, :]
        B_nodes_ascii = plasma_eq_ascii.eqfun_B.nodal_derivs.partials[1, :, :]

        # B field must be finite and positive everywhere
        @test all(isfinite, B_nodes_binary)
        @test all(isfinite, B_nodes_ascii)
        @test all(>(0), B_nodes_binary)
        @test all(>(0), B_nodes_ascii)

        # B field must be within a factor of 3 of the normalization field
        @test all(B_nodes_binary .> b0_norm / 3)
        @test all(B_nodes_binary .< b0_norm * 3)
        @test all(B_nodes_ascii .> b0_norm / 3)
        @test all(B_nodes_ascii .< b0_norm * 3)

        # q must be finite, positive, and in a physically reasonable range
        q_binary = plasma_eq_binary.profiles.q_spline.y
        q_ascii = plasma_eq_ascii.profiles.q_spline.y
        @test all(isfinite, q_binary)
        @test all(isfinite, q_ascii)
        @test all(>(0), q_binary)
        @test all(>(0), q_ascii)
        @test all(q_binary .< 20)
        @test all(q_ascii .< 20)
    end

    @testset "LAR Equilibrium" begin
        # Build a zeroth-order (no Shafranov shift) LAR equilibrium. With zeroth=true,
        # surfaces are exactly circular: (R - R0)² + Z² = r² for each flux surface.
        lar_config = GeneralizedPerturbedEquilibrium.Equilibrium.EquilibriumConfig(;
            eq_type="lar",
            jac_type="boozer",
            grid_type="core_edge_packed",
            psilow=0.01,
            psihigh=0.99
        )
        lar_input = GeneralizedPerturbedEquilibrium.Equilibrium.LargeAspectRatioConfig(;
            r0=10.0, a=1.0, q0=1.5, beta0=1e-4,
            mtheta=64, ma=64, zeroth=true
        )
        plasma_eq_lar = GeneralizedPerturbedEquilibrium.Equilibrium.PlasmaEquilibrium(lar_config, lar_input)

        @test plasma_eq_lar isa GeneralizedPerturbedEquilibrium.Equilibrium.PlasmaEquilibrium

        # B field must be finite, positive, and near F/R ≈ 1 T (LAR default b0fac=1, R0=10)
        B_nodes = plasma_eq_lar.eqfun_B.nodal_derivs.partials[1, :, :]
        @test all(isfinite, B_nodes)
        @test all(>(0), B_nodes)
        @test all(B_nodes .> 0.3)   # at least 0.3 T everywhere
        @test all(B_nodes .< 5.0)   # no more than 5 T (far from axis, F/R grows modestly)

        # For zeroth-order LAR, flux surfaces are exactly circular, so rzphi_rsquared
        # must be nearly constant over theta on each surface. The radians/turns bug
        # causes O(1) fractional errors here since deta is corrupted by subtracting
        # values up to 2π from values in [0,0.5].
        r2_nodes = plasma_eq_lar.rzphi_rsquared.nodal_derivs.partials[1, :, :]
        for ipsi in axes(r2_nodes, 1)
            r2_row = r2_nodes[ipsi, :]
            r2_mean = sum(r2_row) / length(r2_row)
            r2_mean > 0 || continue  # skip axis region
            relative_variation = (maximum(r2_row) - minimum(r2_row)) / r2_mean
            @test relative_variation < 1e-3
        end

        # q-profile must be positive and monotone
        q_lar = plasma_eq_lar.profiles.q_spline.y
        @test all(>(0), q_lar)
        @test issorted(q_lar)

        # The "hollow" current profile keeps q(0) = q0 but drives an off-axis current peak, giving reversed shear:
        # q falls to an interior minimum and rises again, crossing q = 2 on both legs.
        hollow_input = GeneralizedPerturbedEquilibrium.Equilibrium.LargeAspectRatioConfig(;
            r0=10.0, a=1.0, q0=2.4, beta0=1e-3, p_sig=2.0, sigma_type="hollow", hollow=6.0, mtheta=64, ma=64
        )
        q_rs = GeneralizedPerturbedEquilibrium.Equilibrium.PlasmaEquilibrium(lar_config, hollow_input).profiles.q_spline.y
        jmin = argmin(q_rs)
        @test 1 < jmin < length(q_rs)
        @test q_rs[jmin] < 2 < min(q_rs[1], q_rs[end])
        @test isapprox(q_rs[1], 2.4; rtol=0.05)
    end

    @testset "Solovev Equilibrium" begin
        function make_inputs(; mr=4, mz=4, ma=4, e=1.7, a=0.3, r0=1.7, q0=1.0,
            p0fac=1.2, b0fac=1.0, f0fac=1.0)
            equil_inputs = GeneralizedPerturbedEquilibrium.Equilibrium.EquilibriumConfig()  # or mock/minimal constructor
            sol_inputs = GeneralizedPerturbedEquilibrium.Equilibrium.SolovevConfig(mr, mz, ma, e, a, r0, q0, p0fac, b0fac, f0fac)
            return equil_inputs, sol_inputs
        end

        @testset "sol_run basic functionality" begin
            equil_inputs, sol_inputs = make_inputs()
            dri = GeneralizedPerturbedEquilibrium.Equilibrium.sol_run(equil_inputs, sol_inputs)

            @test isa(dri, GeneralizedPerturbedEquilibrium.Equilibrium.DirectRunInput)
            @test hasproperty(dri, :sq_in)
            @test hasproperty(dri, :psi_in)
            @test hasproperty(dri, :rmin)
            @test hasproperty(dri, :zmax)
        end

        @testset "sol_run clamps p0fac to ≥ 1" begin
            equil_inputs, sol_inputs = make_inputs(; p0fac=0.5)
            dri = GeneralizedPerturbedEquilibrium.Equilibrium.sol_run(equil_inputs, sol_inputs)
            @test all(dri.sq_in.y[:, 2] .>= 0)  # no negative pressures
        end

        @testset "sol_run scalar relationships" begin
            equil_inputs, sol_inputs = make_inputs()
            mr, mz, ma = sol_inputs.mr, sol_inputs.mz, sol_inputs.ma
            e, a, r0, q0 = sol_inputs.elongation, sol_inputs.a, sol_inputs.r0, sol_inputs.q0
            p0fac, b0fac, f0fac = sol_inputs.p0fac, sol_inputs.b0fac, sol_inputs.f0fac

            dri = GeneralizedPerturbedEquilibrium.Equilibrium.sol_run(equil_inputs, sol_inputs)

            # Derived quantities consistency
            f0_expected = r0 * b0fac
            psio_expected = e * f0_expected * a * a / (2 * q0 * r0)

            @test isapprox(dri.psio, psio_expected; rtol=1e-10)

            # Range symmetry
            @test isapprox(dri.zmax, -dri.zmin)
            @test dri.rmax > dri.rmin

            # Proper grid size consistency (coordinates stored in DirectRunInput, not in interpolant)
            @test length(dri.psi_in_xs) == mr + 1
            @test length(dri.psi_in_ys) == mz + 1
        end

        @testset "sol_run spline integrity" begin
            equil_inputs, sol_inputs = make_inputs(; mr=6, mz=5, ma=3)
            dri = GeneralizedPerturbedEquilibrium.Equilibrium.sol_run(equil_inputs, sol_inputs)
            sq = dri.sq_in
            psi = dri.psi_in

            # Spline types (using native FastInterpolations)
            @test sq isa GeneralizedPerturbedEquilibrium.FastInterpolations.CubicSeriesInterpolant
            @test psi isa GeneralizedPerturbedEquilibrium.FastInterpolations.CubicInterpolantND

            # Domain monotonicity (coordinates are accessed via different paths)
            @test issorted(sq.cache.x)
            @test issorted(dri.psi_in_xs)  # R coordinates
            @test issorted(dri.psi_in_ys)  # Z coordinates
            # Alternatively via the grids tuple: psi.grids[1] and psi.grids[2]
            @test psi.grids[1] == dri.psi_in_xs
            @test psi.grids[2] == dri.psi_in_ys

            # Check that psi values are finite (stored in nodal_derivs.partials)
            @test all(isfinite, psi.nodal_derivs.partials)
        end

        @testset "sol_run 2D psi field properties" begin
            equil_inputs, sol_inputs = make_inputs(; mr=3, mz=3)
            dri = GeneralizedPerturbedEquilibrium.Equilibrium.sol_run(equil_inputs, sol_inputs)
            psi = dri.psi_in

            # Check psi symmetry in z (Solovev equilibrium should be up-down symmetric)
            # nodal_derivs.partials[1, :, :] contains function values on the (R,Z) grid
            # partials[deriv_idx, r_idx, z_idx] where deriv_idx=1 is the function value
            partials = psi.nodal_derivs.partials
            vals_top = partials[1, :, end]      # z = zmax
            vals_bottom = partials[1, :, 1]     # z = zmin
            @test all(abs.(vals_top .- vals_bottom) .< 1e-12)  # nearly symmetric about z=0
        end

        @testset "sol_run parameter sensitivity" begin
            equil_inputs, sol_inputs = make_inputs()
            dri1 = GeneralizedPerturbedEquilibrium.Equilibrium.sol_run(equil_inputs, sol_inputs)
            dri2 = GeneralizedPerturbedEquilibrium.Equilibrium.sol_run(
                equil_inputs,
                GeneralizedPerturbedEquilibrium.Equilibrium.SolovevConfig(sol_inputs.mr, sol_inputs.mz, sol_inputs.ma,
                    sol_inputs.elongation * 1.1, sol_inputs.a, sol_inputs.r0,
                    sol_inputs.q0, sol_inputs.p0fac, sol_inputs.b0fac,
                    sol_inputs.f0fac)
            )
            @test dri1.psio != dri2.psio  # psio should depend on elongation e
        end

        @testset "sol_run extreme inputs" begin
            # minimal grid (CubicInterpolant requires at least 4 points for extrap BC)
            # mr=3, mz=3 creates 4-point grids (mr+1 points)
            equil_inputs, sol_inputs = make_inputs(; mr=3, mz=3, ma=3)
            dri = GeneralizedPerturbedEquilibrium.Equilibrium.sol_run(equil_inputs, sol_inputs)
            @test length(dri.psi_in_xs) == 4
            @test length(dri.psi_in_ys) == 4

            # very high aspect ratio
            equil_inputs, sol_inputs = make_inputs(; e=0.8, a=0.1, r0=10.0)
            dri = GeneralizedPerturbedEquilibrium.Equilibrium.sol_run(equil_inputs, sol_inputs)
            @test isfinite(dri.psio)
        end
    end

    @testset "Separatrix geometry and kappa" begin
        # Build a full Solovev equilibrium at sufficient resolution for the
        # separatrix finder (equilibrium_separatrix_find!) to run.
        #
        # Index convention matches Fortran (equil_out.f::equil_out_sep_find):
        #   rsep[1] = outboard midplane R,  rsep[2] = inboard midplane R
        #   zsep[1] = top extremum Z (>0),  zsep[2] = bottom extremum Z (<0)
        #   rext    = R at top/bottom extrema,  zext = zsep (identical)
        #   kappa   = (zsep[1] - zsep[2]) / (rsep[1] - rsep[2])  (elongation)

        Eq = GeneralizedPerturbedEquilibrium.Equilibrium

        function build_solovev_equilibrium(; e=1.6, a=0.33, r0=1.0, q0=1.9,
            mpsi=64, mtheta=128)
            eq_config = Eq.EquilibriumConfig(;
                eq_type="sol", eq_filename="unused",
                jac_type="pest", grid_type="core_edge_packed",
                psilow=1e-4, psihigh=0.99999, mpsi=mpsi, mtheta=mtheta)
            sol_config = Eq.SolovevConfig(64, 64, 64, e, a, r0, q0, 1.0, 1.0, 1.0)
            dri = Eq.sol_run(eq_config, sol_config)
            return Eq.equilibrium_solver(dri)
        end

        @testset "Elongated Solovev (e=1.6)" begin
            pe = build_solovev_equilibrium(; e=1.6)
            rsep, zsep, rext, zext = Eq.equilibrium_separatrix_find!(pe)

            # rsep[1] = outboard (R > R₀), rsep[2] = inboard (R < R₀)
            @test rsep[1] > pe.ro
            @test rsep[2] < pe.ro
            @test rsep[1] > rsep[2]

            # rsep values consistent with r0=1.0, a=0.33 (Shafranov shift makes it approximate)
            amean = (rsep[1] - rsep[2]) / 2
            rmean = (rsep[1] + rsep[2]) / 2
            @test amean ≈ 0.33 rtol = 0.15
            @test rmean ≈ 1.0 rtol = 0.15

            # rsep should be on the midplane (Z ≈ 0)
            # (verified indirectly: R at η=0 and η=0.5 are midplane by definition)

            # zsep[1] = top (positive Z), zsep[2] = bottom (negative Z)
            @test zsep[1] > 0.0
            @test zsep[2] < 0.0
            @test zsep[1] > zsep[2]

            # zext identical to zsep
            @test zext ≈ zsep

            # Up-down symmetry of Solovev: |zsep_top| ≈ |zsep_bottom|
            @test abs(zsep[1]) ≈ abs(zsep[2]) rtol = 0.01

            # Extremum R should be near the magnetic axis
            @test abs(rext[1] - pe.ro) < 0.2 * (rsep[1] - rsep[2])
            @test abs(rext[2] - pe.ro) < 0.2 * (rsep[1] - rsep[2])

            # kappa ≈ elongation
            kappa = (zsep[1] - zsep[2]) / (rsep[1] - rsep[2])
            @test kappa > 0
            @test kappa ≈ 1.6 rtol = 0.02
        end

        @testset "Circular Solovev (e=1.0)" begin
            pe = build_solovev_equilibrium(; e=1.0)
            rsep, zsep, rext, zext = Eq.equilibrium_separatrix_find!(pe)

            @test rsep[1] > pe.ro
            @test rsep[2] < pe.ro
            @test rsep[1] > rsep[2]

            @test zsep[1] > 0.0
            @test zsep[2] < 0.0
            @test zsep[1] > zsep[2]

            # For circular cross-section, rext[1] ≈ rext[2] (top/bottom at same R)
            @test rext[1] ≈ rext[2] rtol = 0.01

            kappa = (zsep[1] - zsep[2]) / (rsep[1] - rsep[2])
            @test kappa > 0
            @test kappa ≈ 1.0 rtol = 0.02
        end

        @testset "Global scalars via equilibrium_global_parameters!" begin
            pe = build_solovev_equilibrium(; e=1.6)
            Eq.equilibrium_global_parameters!(pe)

            # Separatrix convention: rsep[1]=outboard, rsep[2]=inboard,
            # zsep[1]=top, zsep[2]=bottom (matches Fortran equil_out_sep_find).
            @test pe.params.rsep[1] > pe.params.rsep[2]
            @test pe.params.zsep[1] > pe.params.zsep[2]

            # Shape parameters — all physically positive quantities.
            @test pe.params.amean > 0
            @test pe.params.rmean > 0
            @test pe.params.aratio > 0
            @test pe.params.kappa > 0
            @test pe.params.kappa ≈ 1.6 rtol = 0.02

            # For Solovev (e=1.6, a=0.33, r0=1.0) the shape is approximately
            # recovered (Shafranov shift loosens the match).
            @test pe.params.amean ≈ 0.33 rtol = 0.15
            @test pe.params.rmean ≈ 1.0 rtol = 0.15

            # Consistency with separatrix formulae.
            @test pe.params.rmean ≈ (pe.params.rsep[1] + pe.params.rsep[2]) / 2
            @test pe.params.amean ≈ (pe.params.rsep[1] - pe.params.rsep[2]) / 2

            # Beta and field quantities — all physically positive.
            @test pe.params.bt0 > 0
            @test pe.params.crnt > 0
            @test pe.params.bwall > 0
            @test pe.params.betat > 0
            @test pe.params.betan > 0
            @test pe.params.betaj > 0
            @test pe.params.betap1 > 0
            @test pe.params.betap2 > 0
            @test pe.params.betap3 > 0
            @test pe.params.volume > 0

            # Normalized beta consistency: betan = 100 * amean * bt0 * betat / crnt
            @test pe.params.betan ≈ 100 * pe.params.amean * pe.params.bt0 *
                                    pe.params.betat / pe.params.crnt

            # Internal inductance definitions — all physically positive.
            @test pe.params.li1 > 0
            @test pe.params.li2 > 0
            @test pe.params.li3 > 0
        end
    end

    @testset "field-line ODE failure is an error, not silent truncation" begin
        # Checked in the source, since a non-closing field line is costly to synthesize; the EFIT
        # testsets above are the control that neither guard false-fires.
        src = read(joinpath(dirname(@__DIR__), "src", "Equilibrium", "Axisymmetric", "Direct.jl"), String)
        @test occursin("sol.retcode != ReturnCode.Success", src)
        @test occursin("isapprox(sol.t[end], 2π", src)
    end
end
