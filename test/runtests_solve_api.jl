using TOML
using HDF5
include("display_check.jl")

# The scripting API: `PlasmaEquilibrium` / `solve(eq, alg)` / `perturbed_equilibrium` must run the
# same pipeline the TOML driver does. Every assertion is anchored on the coarse TJ fixture
# deck (mpsi=16, mtheta_vacuum=64, delta_m=0), so an API run is compared against `main` on the same deck.
@testset "solve API" begin
    GPEC = GeneralizedPerturbedEquilibrium
    FFS = GPEC.ForceFreeStates
    template = joinpath(@__DIR__, "test_data", "regression_tj_ideal_example")
    deck = TOML.parsefile(joinpath(template, "gpec.toml"))

    # The fixture equilibrium and wall, built exactly as `build_inputs_from_toml` builds them.
    equil = GPEC.Equilibrium.PlasmaEquilibrium(
        GPEC.equilibrium_config(deck, template),
        GPEC.analytic_config(deck)
    )
    wall = GPEC.Vacuum.parse_wall(get(deck, "Wall", nothing))

    # The deck's `[ForceFreeStates]` block as `solve` keywords, less `nn` and the wall; its `[Forward]` tolerance
    # serves both ODE integrators.
    ffs_kwargs = filter(p -> !(p.first in (:nn, :wall)), GPEC.force_balance_keywords(deck, template))
    ode_kwargs = GPEC.section_keywords(deck["Forward"], "Forward", GPEC._struct_fields(Forward))
    forward = Forward(; ode_kwargs...)
    riccati_kwargs = GPEC.section_keywords(delete!(copy(deck["Forward"]), "renorm_threshold"), "Riccati", GPEC._struct_fields(Riccati))
    riccati = Riccati(; riccati_kwargs...)

    # Copy the fixture deck into `dir` and apply `[Equilibrium]` / `[ForceFreeStates]` overrides and extra sections.
    # An `integrator` override moves the `[Forward]` tolerance to `[Riccati]`, or drops the section for Galerkin.
    function _stage_deck(dir; eq_overrides=Dict{String,Any}(), ffs_overrides=Dict{String,Any}(), extra_sections=Dict{String,Any}())
        for name in readdir(template)
            cp(joinpath(template, name), joinpath(dir, name))
        end
        toml_path = joinpath(dir, "gpec.toml")
        inputs = TOML.parsefile(toml_path)
        merge!(inputs["Equilibrium"], eq_overrides)
        merge!(inputs["ForceFreeStates"], ffs_overrides)
        ode = pop!(inputs, "Forward")
        inputs["ForceFreeStates"]["integrator"] == "Forward" && (inputs["Forward"] = ode)
        inputs["ForceFreeStates"]["integrator"] == "Riccati" && (inputs["Riccati"] = delete!(ode, "renorm_threshold"))
        foreach(section -> delete!(inputs, section), ("LocalStability", "Ballooning"))
        merge!(inputs, extra_sections)
        open(io -> TOML.print(io, inputs), toml_path, "w")
        return dir
    end

    @testset "forward solve matches the TOML-driven run" begin
        mktempdir() do dir
            reference = GPEC.main([_stage_deck(dir)]).ffs
            api = solve(equil, forward; nn=1, wall=wall, ffs_kwargs...)

            @test api isa FFS.ForceFreeStatesResult
            @test api.integrator === :forward
            @test api.free_boundary !== nothing
            @test api.free_boundary.et[1] ≈ reference.free_boundary.et[1] rtol = 1e-12
            @test api.diagnostics.nzero == reference.diagnostics.nzero
            @test api.mlow == reference.mlow
            @test api.mhigh == reference.mhigh
            @test api.psilim ≈ reference.psilim rtol = 1e-12
            @test length(api.surfaces) == length(reference.surfaces)

            # The solution is the forward integrator's dense axis-basis profile set.
            @test api.solution isa FFS.SolutionProfiles
            @test api.solution.basis === :el_axis
            @test api.closure === :ideal
        end
    end

    @testset "riccati solve produces the unified delta_prime" begin
        mktempdir() do dir
            # At the default crossing distance; the fixture's own 1e-6 is below where Δ′ keeps its accuracy.
            reference = GPEC.main([_stage_deck(dir; ffs_overrides=Dict{String,Any}("integrator" => "Riccati", "singfac_min" => 5e-4))]).ffs
            prob = ForceBalanceProblem(equil; nn=1, wall=wall, ffs_kwargs..., singfac_min=5e-4)
            api = solve(prob, Riccati(; riccati_kwargs..., nchunks=40))

            @test api.integrator === :riccati
            @test api.control.algorithm.nchunks == 40
            @test api.solution !== nothing && api.solution.basis === :el_axis
            @test api.delta_prime !== nothing
            msing = length(api.surfaces)
            @test size(api.delta_prime.freeboundary.Delta) == (msing, msing)
            @test api.delta_prime.freeboundary.Delta ≈ FFS.pest3_decompose(api.delta_prime.raw_freeboundary).Delta

            # Chunking is a decomposition of the same problem, so Δ′ tracks the TOML run.
            @test size(reference.delta_prime.freeboundary.Delta) == size(api.delta_prime.freeboundary.Delta)
            @test api.delta_prime.freeboundary.Delta ≈ reference.delta_prime.freeboundary.Delta rtol = 1e-6

            # With the deck's own (auto) chunking the two runs are the same computation.
            same = solve(prob, riccati)
            @test same.delta_prime.freeboundary.Delta ≈ reference.delta_prime.freeboundary.Delta rtol = 1e-12
            @test same.delta_prime.raw_freeboundary ≈ reference.delta_prime.raw_freeboundary rtol = 1e-12
            @test same.delta_prime.ef ≈ reference.delta_prime.ef rtol = 1e-12
        end
    end

    @testset "test kinetic matrices: kinetic_factor scales the source" begin
        # Large enough that the test matrices visibly shift the free-boundary energies.
        kf = 1e-3
        scaled = solve(equil, forward; nn=1, wall=wall, ffs_kwargs..., kinetic=TestKineticMatrices(; scale=kf))
        factored = solve(equil, forward; nn=1, wall=wall, ffs_kwargs..., kinetic=TestKineticMatrices(; scale=1.0), kinetic_factor=kf)
        ideal = solve(equil, forward; nn=1, wall=wall, ffs_kwargs...)

        @test scaled.mats.kinetic !== nothing && ideal.mats.kinetic === nothing
        @test scaled.closure === :regular && ideal.closure === :ideal && iszero(scaled.penetrated_area_weighted_field)
        @test !isapprox(scaled.free_boundary.et[1], ideal.free_boundary.et[1]; rtol=1e-6)
        @test factored.free_boundary.et[1] ≈ scaled.free_boundary.et[1] rtol = 1e-10
        @test factored.kinetic.kmsing == scaled.kinetic.kmsing
        @test [s.psifac for s in factored.kinetic.kinsing] ≈ [s.psifac for s in scaled.kinetic.kinsing]
        # Matrices evaluated once rescale in a later solve exactly as the source does.
        km = kinetic_matrices(ForceBalanceProblem(equil; nn=1, wall=wall, ffs_kwargs..., kinetic=TestKineticMatrices(; scale=1.0)), forward)
        @test solve(equil, forward; nn=1, wall=wall, ffs_kwargs..., kinetic=km, kinetic_factor=kf).free_boundary.et == factored.free_boundary.et
        @test_throws "no kinetic source" kinetic_matrices(ForceBalanceProblem(equil; nn=1, ffs_kwargs...), forward)

        # Too large a scale for this coarse deck: the integration aborts near ψ = 0.4 and says so.
        @test_throws "Euler-Lagrange integration aborted" solve(equil, forward; nn=1, wall=wall, ffs_kwargs..., kinetic=TestKineticMatrices(; scale=0.1))
    end

    @testset "calculated kinetic solve matches the TOML-driven run" begin
        # The equilibrium carries the deck's kinetic profiles, so the API solves the same kinetic problem.
        kin_template = joinpath(@__DIR__, "test_data", "regression_solovev_kinetic_calculated")
        kdeck = TOML.parsefile(joinpath(kin_template, "gpec.toml"))
        kequil = GPEC.Equilibrium.PlasmaEquilibrium(
            GPEC.equilibrium_config(kdeck, kin_template),
            GPEC.analytic_config(kdeck)
        )
        @test kequil.kinetic !== nothing
        kwall = GPEC.Vacuum.parse_wall(get(kdeck, "Wall", nothing))
        kkwargs = filter(p -> !(p.first in (:nn, :wall)), GPEC.force_balance_keywords(kdeck, kin_template))
        mktempdir() do dir
            for name in readdir(kin_template)
                cp(joinpath(kin_template, name), joinpath(dir, name))
            end
            reference = GPEC.main([dir]).ffs
            api = solve(kequil, GPEC.force_balance_algorithm(kdeck); nn=1, wall=kwall, kkwargs...)
            @test api.mats.kinetic !== nothing
            @test api.free_boundary.et[1] ≈ reference.free_boundary.et[1] rtol = 1e-10
            @test api.diagnostics.nzero == reference.diagnostics.nzero
            @test api.kinetic.kmsing == reference.kinetic.kmsing
            # This fixture solves with a wall, and the free-space surface inductance cannot pair with its Λ.
            @test_throws "without a wall" plasma_response(api)

            # The KineticForces matrices evaluated once solve identically when reused, and only on the problem they were made for.
            alg = GPEC.force_balance_algorithm(kdeck)
            km = kinetic_matrices(ForceBalanceProblem(kequil; nn=1, wall=kwall, kkwargs...), alg)
            @test km.source === kkwargs[:kinetic] && size(km.kw, 1) == length(km.psi) >= length(km.problem_psi)
            reused = solve(kequil, alg; nn=1, wall=kwall, merge(kkwargs, Dict(:kinetic => km))...)
            @test reused.free_boundary.et == api.free_boundary.et && reused.free_boundary.wt == api.free_boundary.wt
            @test reused.kinetic.kmsing == api.kinetic.kmsing
            shifted = merge(kkwargs, Dict(:kinetic => km, :delta_mlow => get(kkwargs, :delta_mlow, FFS.ForceFreeStatesControl().delta_mlow) + 1))
            @test_throws "kinetic matrices were made for" solve(kequil, alg; nn=1, wall=kwall, shifted...)
        end
    end

    @testset "attached kinetic profiles refine the two-pass grid" begin
        # main and solve both re-form through maybe_reform_equilibrium, which reads equil.kinetic, so
        # the attached profiles shape the grid the same way on either path. The DIII-D-like profiles
        # add knots over the ideal ones.
        sl_dir = joinpath(@__DIR__, "..", "examples", "DIIID-like_SLAYER_example")
        sl_deck = TOML.parsefile(joinpath(sl_dir, "gpec.toml"))
        sl_config = GPEC.equilibrium_config(sl_deck, sl_dir)
        pass1 = GPEC.Equilibrium.PlasmaEquilibrium(sl_config)
        @test pass1.kinetic !== nothing
        sl_ctrl = GPEC.force_balance_control(sl_deck, sl_dir)
        sl_intr = FFS.ForceFreeStatesInternal()
        FFS.resolve_mode_space!(sl_intr, sl_ctrl)
        refined = GPEC.maybe_reform_equilibrium(pass1, sl_intr, sl_ctrl)
        @test refined.kinetic === pass1.kinetic        # carried through the re-form, not re-read
        kinetic = pass1.kinetic
        pass1.kinetic = nothing
        ideal = GPEC.maybe_reform_equilibrium(pass1, sl_intr, sl_ctrl)
        pass1.kinetic = kinetic
        @test refined.rzphi_xs != ideal.rzphi_xs
        # Profiles without omega_E (read for SLAYER, say) cannot form the NTV view: the grid follows the
        # equilibrium alone, unless the run computes calculated kinetic matrices, which need it.
        no_omega = GPEC.Equilibrium.KineticProfileData(; psi=kinetic.psi, n_i=kinetic.n_i, n_e=kinetic.n_e,
            T_i=kinetic.T_i, T_e=kinetic.T_e, chi_e=kinetic.chi_e, chi_i=kinetic.chi_i, chi_phi=kinetic.chi_phi)
        @test GPEC.Equilibrium.has_ntv_fields(kinetic)
        @test !GPEC.Equilibrium.has_ntv_fields(no_omega)
        pass1.kinetic = no_omega
        no_omega_grid = GPEC.maybe_reform_equilibrium(pass1, sl_intr, sl_ctrl)
        @test no_omega_grid.kinetic === no_omega
        @test no_omega_grid.rzphi_xs == ideal.rzphi_xs
        calc_deck = merge(sl_deck, Dict("ForceFreeStates" => merge(sl_deck["ForceFreeStates"], Dict("kinetic" => "KineticForces"))))
        calc_ctrl = GPEC.force_balance_control(calc_deck, sl_dir)
        @test_throws "missing required 'omega_E'" GPEC.maybe_reform_equilibrium(pass1, sl_intr, calc_ctrl)
        # The KineticForces source stops up front, before any solve.
        @test_throws "omega_E" solve(pass1, FFS.Forward(); nn=1, kinetic=GPEC.KineticForcesControl())
        pass1.kinetic = kinetic
    end

    @testset "galerkin solve returns a gal result with a unified delta_prime" begin
        mktempdir() do dir
            api = solve(equil, Galerkin(; nx=32); nn=1, wall=wall, ffs_kwargs...)

            @test api.integrator === :galerkin
            @test api.control.algorithm.nx == 32
            @test api.galerkin !== nothing
            # The EF columns, always solved, and the vacuum give Δ_EF, the ideal solution and its free-boundary energies.
            @test !isempty(api.delta_prime.ef) && api.solution !== nothing && api.free_boundary !== nothing
            dp = api.delta_prime
            @test dp !== nothing
            msing = api.galerkin.msing
            @test size(dp.fixedboundary.Delta) == (msing, msing)
            @test dp.fixedboundary.Delta ≈ FFS.pest3_decompose(dp.raw_fixedboundary).Delta

            reference =
                GPEC.main([
                    _stage_deck(dir; ffs_overrides=Dict{String,Any}("integrator" => "Galerkin"),
                        extra_sections=Dict{String,Any}("Galerkin" => Dict{String,Any}("nx" => 32)))
                ]).ffs
            @test reference.galerkin.msing == msing
            @test dp.raw_fixedboundary ≈ reference.delta_prime.raw_fixedboundary rtol = 1e-12
            @test dp.raw_freeboundary ≈ reference.delta_prime.raw_freeboundary rtol = 1e-12
        end
    end

    @testset "perturbed_equilibrium round-trips a forward result" begin
        forcing = joinpath(@__DIR__, "..", "examples", "TJ_ideal_example", "forcing.dat")
        pe_section = Dict{String,Any}(
            "compute_singular_coupling" => true)
        pe_kw = (; verbose=false)

        mktempdir() do dir
            _stage_deck(dir;
                extra_sections=Dict{String,Any}(
                    "ForcingTerms" => Dict{String,Any}(
                        "forcing_data_file" => "forcing.dat",
                        "forcing_data_format" => "ascii"),
                    "PerturbedEquilibrium" => pe_section))
            cp(forcing, joinpath(dir, "forcing.dat"))
            reference = GPEC.main([dir]).pe

            ffs = solve(equil, forward; nn=1, wall=wall, ffs_kwargs...)
            resp = plasma_response(ffs; verbose=false)
            pe = perturbed_equilibrium(resp, ForcingField(forcing); pe_kw...)

            # The response matrices depend on the equilibrium and the solve, not on the drive.
            @test resp isa PlasmaResponse && pe.response === resp
            @test !isempty(resp.permeability)
            @test resp.permeability ≈ reference.response.permeability rtol = 1e-10
            @test size(resp.C_delta_mn) == size(reference.response.C_delta_mn)
            @test !isempty(pe.resonant_area_weighted_field)

            # The deck reads and normalizes its forcing file exactly as a fresh ForcingField does.
            @test pe.resonant_area_weighted_field ≈ reference.resonant_area_weighted_field rtol = 1e-10
            @test pe.forcing_b ≈ reference.forcing_b rtol = 1e-10

            # Every control-surface field is in tesla with its weight only inside the Fourier integral, so a bare normal-field
            # spectrum given in tesla comes back as forcing_b, through the flux and b̃ and back.
            bare = ComplexF64[1e-4 * exp(-((m - 2) / 2)^2) * cis(0.3m) for m in resp.m_modes]
            flux = GPEC.PerturbedEquilibrium.convert_forcing_normalization(
                [GPEC.ForcingTerms.ForcingMode(; n=1, m, amplitude=b) for (m, b) in zip(resp.m_modes, bare)], "normal_field_T", equil, 1,
                ffs.mlow:ffs.mhigh; psi=ffs.psilim)
            tesla = perturbed_equilibrium(resp, ForcingField(flux); pe_kw...)
            @test tesla.forcing_b ≈ bare rtol = 1e-3
            @test tesla.forcing_b_area ≈ resp.rootarea_to_area_weight * tesla.forcing_b_rootarea rtol = 1e-10

            # One response serves any number of fields: forcing it again reproduces the result.
            again = perturbed_equilibrium(resp, ForcingField(forcing); pe_kw...)
            @test again.forcing_b == pe.forcing_b
            @test again.resonant_area_weighted_field == pe.resonant_area_weighted_field

            # `scale` is a uniform multiplier on the materialized forcing, and the response is
            # linear in it.
            scaled = perturbed_equilibrium(resp, ForcingField(forcing; scale=2.0); pe_kw...)
            @test scaled.forcing_b ≈ 2 .* pe.forcing_b rtol = 1e-10
            @test scaled.resonant_area_weighted_field ≈ 2 .* pe.resonant_area_weighted_field rtol = 1e-10

            # Lazy source algebra materializes to the combined field: 3A - A == 2A drives
            # the same perturbed equilibrium as scale=2 (exercises +, -, * and the merge).
            combo = perturbed_equilibrium(resp, 3 * ForcingField(forcing) - ForcingField(forcing); pe_kw...)
            @test combo.forcing_b ≈ scaled.forcing_b rtol = 1e-10
            @test combo.resonant_area_weighted_field ≈ scaled.resonant_area_weighted_field rtol = 1e-10

            # A spectrum-literal leaf of the materialized modes drives the same perturbed equilibrium,
            # takes a weight, and sums with a file leaf.
            literal = perturbed_equilibrium(resp, ForcingField(pe.forcing_modes); pe_kw...)
            @test literal.forcing_b == pe.forcing_b
            @test literal.resonant_area_weighted_field == pe.resonant_area_weighted_field
            @test perturbed_equilibrium(resp, 2 * ForcingField(pe.forcing_modes); pe_kw...).forcing_b ≈ scaled.forcing_b rtol = 1e-10
            @test perturbed_equilibrium(resp, ForcingField(pe.forcing_modes) + ForcingField(forcing); pe_kw...).forcing_b ≈ scaled.forcing_b rtol = 1e-10

            # No regularization by default; an explicit width changes the regularized profiles, not the control-surface quantities.
            @test pe.regularization_width == 0.0
            reg = perturbed_equilibrium(resp, ForcingField(forcing); regularization_width=0.05, pe_kw...)
            @test reg.regularization_width == 0.05
            @test reg.forcing_b == pe.forcing_b
            @test !(reg.xi_modes.clebsch_alpha ≈ pe.xi_modes.clebsch_alpha)
        end
    end

    # A forcing-mode table and its HDF5 twin, for the construction checks.
    forcing_dir = mktempdir()
    table = joinpath(forcing_dir, "forcing.dat")
    write(table, "# normalization: normal_field_T\n1 2 1e-4 0.0\n1 3 5e-5 0.0\n")
    table_h5 = joinpath(forcing_dir, "forcing.h5")
    h5open(table_h5, "w") do f
        f["n"], f["m"], f["amplitude_real"], f["amplitude_imag"] = [1, 1], [2, 3], [1e-4, 5e-5], [0.0, 0.0]
    end

    @testset "δ|B|/B and ∇·ξ⊥ spectra carry one block per n" begin
        # Each n block of a two-n run must match the single-n run of that n (the geometric matrices Y and Z carry n).
        # The two runs have different poloidal mode ranges, which matter toward the edge, so they are compared to 1e-3 in the core.
        drive(ffs, ns) = ForcingField([GPEC.ForcingTerms.ForcingMode(; n, m, amplitude=1e-4 * cis(0.3m + n)) for n in ns for m in ffs.mlow:ffs.mhigh])
        function pe_of(ns)
            ffs = solve(equil, forward; nn=ns, wall=wall, ffs_kwargs...)
            return ffs, perturbed_equilibrium(plasma_response(ffs; verbose=false), drive(ffs, ns))
        end
        ffs12, pe12 = pe_of(1:2)
        @test size(pe12.delta_B_over_B_lagrangian_modes) == size(pe12.div_xi_perp_modes) == (length(pe12.psi_grid), ffs12.numpert_total)
        for n in 1:2
            ffs1, pe1 = pe_of(n)
            ms = intersect(ffs1.mlow:ffs1.mhigh, ffs12.mlow:ffs12.mhigh)
            cols12 = (n - 1) * ffs12.mpert .+ (ms .- ffs12.mlow .+ 1)
            for (two_n, one_n) in ((pe12.delta_B_over_B_lagrangian_modes, pe1.delta_B_over_B_lagrangian_modes), (pe12.div_xi_perp_modes, pe1.div_xi_perp_modes))
                at12 = cubic_interp(pe12.psi_grid, Series(two_n[:, cols12]))
                at1 = cubic_interp(pe1.psi_grid, Series(one_n[:, ms.-ffs1.mlow.+1]))
                for psi in (0.2, 0.45)
                    @test at12(psi) ≈ at1(psi) rtol = 1e-3
                end
            end
        end
        mktempdir() do dir
            save_to_hdf5(joinpath(dir, "gpec.h5"), pe12)
            h5open(joinpath(dir, "gpec.h5"), "r") do h5
                @test read(h5["PerturbedEquilibrium/Response/delta_B_over_B_lagrangian"]) == pe12.delta_B_over_B_lagrangian_modes
                @test read(h5["PerturbedEquilibrium/Response/div_xi_perp"]) == pe12.div_xi_perp_modes
            end
        end
    end

    @testset "ForcingField algebra is lazy and flattens" begin
        a = ForcingField(table)
        b = ForcingField(table; scale=0.5)
        c = ForcingField(table_h5)
        s = a + b
        @test s isa GPEC.ForcingTerms.ForcingFieldSum
        @test length(s.terms) == 2
        @test length((a + b + c).terms) == 3
        d = 2.0 * s
        @test d.terms[1].scale == 2.0 + 0.0im
        @test d.terms[2].scale == 1.0 + 0.0im
        @test (im * a).scale == im
        @test (a * 3).scale == 3.0 + 0.0im
        @test (a-b).terms[2].scale == -0.5 + 0.0im
        @test (-a).scale == -1.0 + 0.0im
        @test repr(a) == "ForcingField(forcing.dat (ascii))" && repr(3 * a) == "ForcingField(3 × forcing.dat (ascii))"
        @test occursin("-0.5im × forcing.h5 (hdf5)", repr(MIME"text/plain"(), a - 0.5im * c))
    end

    @testset "ForcingField infers its format and carries its scale" begin
        @test ForcingField(table) isa GPEC.ForcingTerms.ForcingFile
        @test ForcingField(table).format == "ascii"
        @test ForcingField(table_h5).format == "hdf5"
        @test isabspath(ForcingField(table).path)
        @test ForcingField(table; scale=3.0).scale == 3.0
        # One coil set or several, as NamedTuples or Dicts with the [[ForcingTerms.coil_set]] keys.
        c_coil = (name="c", currents=[1e3, 500, -500, -1e3, -500, 500])
        coil_field = ForcingField(c_coil; machine="d3d")
        @test coil_field isa GPEC.ForcingTerms.ForcingCoils
        @test coil_field.config.machine == "d3d"
        @test [sc.name for sc in coil_field.config.coil_sets] == ["c"]
        @test coil_field.config.coil_sets[1].currents == c_coil.currents
        @test length(ForcingField([c_coil, Dict("name" => "iu", "currents" => fill(1e3, 6))]; machine="d3d").config.coil_sets) == 2
        @test ForcingField(coil_field.config) isa GPEC.ForcingTerms.ForcingCoils
        @test repr(coil_field) == "ForcingField(d3d coils c)"
        # A source's [ForcingTerms] table builds the same source back; the bundled geometry directory stays implicit.
        coil_table = GPEC._forcing_table(coil_field)
        @test !haskey(coil_table, "dat_dir")
        rebuilt = ForcingField(GPEC.forcing_terms_control(Dict{String,Any}("ForcingTerms" => coil_table), forcing_dir))
        @test rebuilt.config.machine == "d3d" && rebuilt.config.dat_dir == coil_field.config.dat_dir
        @test [(sc.name, sc.currents) for sc in rebuilt.config.coil_sets] == [(sc.name, sc.currents) for sc in coil_field.config.coil_sets]
        file_table = GPEC._forcing_table(ForcingField(table_h5))
        @test ForcingField(GPEC.forcing_terms_control(Dict{String,Any}("ForcingTerms" => file_table), forcing_dir)).path == table_h5
    end

    @testset "[ForcingTerms] sums every source it holds" begin
        forcing_section = section -> GPEC.forcing_terms_control(Dict{String,Any}("ForcingTerms" => section), forcing_dir)
        c_coil = Dict{String,Any}("name" => "c", "currents" => [1e3, 500, -500, -1e3, -500, 500])
        both = ForcingField(forcing_section(Dict{String,Any}("machine" => "d3d", "coil_set" => [c_coil], "forcing_data_file" => "forcing.dat")))
        @test both isa GPEC.ForcingTerms.ForcingFieldSum
        @test [typeof(t) for t in both.terms] == [GPEC.ForcingTerms.ForcingCoils, GPEC.ForcingTerms.ForcingFile]
        @test ForcingField(forcing_section(Dict{String,Any}("machine" => "d3d", "coil_set" => [c_coil]))) isa GPEC.ForcingTerms.ForcingCoils
        @test ForcingField(forcing_section(Dict{String,Any}("forcing_data_file" => "forcing.dat"))) isa GPEC.ForcingTerms.ForcingFile
        @test_throws "holds no forcing source" ForcingField(GPEC.forcing_terms_control(Dict{String,Any}(), forcing_dir))
        @test_throws "is not \"ascii\" or \"hdf5\"" ForcingField(forcing_section(Dict{String,Any}("forcing_data_format" => "coil", "machine" => "d3d", "coil_set" => [c_coil])))
    end

    @testset "ForcingField checks its source when built" begin
        @test_throws "no forcing file" ForcingField(joinpath(forcing_dir, "missing.dat"))
        geometry = joinpath(pkgdir(GPEC), "src", "ForcingTerms", "coil_geometries", "d3d_c.dat")
        @test_throws "is not a forcing-mode table" ForcingField(geometry)
        @test_throws "is not a forcing-mode table" ForcingField(table; format="hdf5")
        @test_throws "is not \"ascii\" or \"hdf5\"" ForcingField(table; format="csv")
        @test_throws "has no currents" ForcingField((name="c",); machine="d3d")
        @test_throws "currents for its 6 conductors" ForcingField((name="c", currents=ones(7)); machine="d3d")
        @test_throws "pass machine" ForcingField((name="c", currents=ones(6)))
        @test_throws "unknown keys" ForcingField((name="c", curents=ones(6)); machine="d3d")
        @test_throws "a coil set is a Dict or NamedTuple" ForcingField([1, 2])
        @test_throws "at least one forcing mode" ForcingField(GPEC.ForcingTerms.ForcingMode[])
    end

    @testset "rejected keyword combinations" begin
        @test_throws "needs kinetic profiles on the equilibrium" solve(equil, forward; nn=1, ffs_kwargs...,
            kinetic=GPEC.KineticForces.KineticForcesControl())
        @test_throws "does not support kinetic runs" solve(equil, riccati; nn=1, ffs_kwargs..., kinetic=TestKineticMatrices(; scale=1e-9))
        @test_throws "does not support kinetic runs" solve(equil, Galerkin(); nn=1, ffs_kwargs..., kinetic=TestKineticMatrices(; scale=1e-9))
        @test_throws ArgumentError solve(equil, forward; nn=1, ffs_kwargs..., integrator="riccati")
        @test_throws ArgumentError solve(equil, riccati; nn=1, ffs_kwargs..., nchunks=8)
        @test_throws ErrorException solve(equil, forward; nn=1, ffs_kwargs..., nn_low=2)
        for (key, value) in ((:frobenius_psi_max, 0.1), (:truncate_at_dW_peak, true), (:dW_edge_scan_start, 0.9))
            @test_throws ArgumentError solve(equil, Galerkin(); nn=1, ffs_kwargs..., (key => value,)...)
        end
    end

    # Path of the first field where `a` and `b` differ (recursing into structs, arrays and
    # dicts), or `nothing` when they are equal everywhere. Underscore fields are private
    # lazily-built caches (e.g. a spline's transpose) and are skipped.
    function first_diff(a, b, path="")
        typeof(a) === typeof(b) || return "$path (type)"
        a isa Union{Number,AbstractString,Symbol,Nothing,Function,Type} && return isequal(a, b) ? nothing : path
        a isa AbstractArray{<:Number} && return isequal(a, b) ? nothing : path
        if a isa AbstractArray
            size(a) == size(b) || return "$path (size)"
            for i in eachindex(a)
                d = first_diff(a[i], b[i], "$path[$i]")
                d === nothing || return d
            end
            return nothing
        end
        if a isa AbstractDict
            keys(a) == keys(b) || return "$path (keys)"
            for k in keys(a)
                d = first_diff(a[k], b[k], "$path[$k]")
                d === nothing || return d
            end
            return nothing
        end
        for f in fieldnames(typeof(a))
            startswith(string(f), "_") && continue
            isdefined(a, f) == isdefined(b, f) || return "$path.$f (definedness)"
            isdefined(a, f) || continue
            d = first_diff(getfield(a, f), getfield(b, f), "$path.$f")
            d === nothing || return d
        end
        return nothing
    end

    @testset "solves leave their inputs untouched" begin
        snap = deepcopy(equil)
        mktempdir() do dir
            gal = solve(equil, Galerkin(; nx=32, cut_solution=true); nn=1, ffs_kwargs...)
            @test first_diff(equil, snap) === nothing
            # Matching reuses the outer solve: repeated match solves must not alter it.
            gal_snap = deepcopy(gal)
            n = length(gal.surfaces)
            slow = solve(MatchProblem(gal; eta=1e-7, rho=1e-7, rotation=1.0), GGJModel())
            fast = solve(MatchProblem(gal; eta=fill(1e-7, n), rho=fill(1e-7, n), rotation=fill(10.0, n)), GGJModel())
            @test slow.penetrated_area_weighted_field != fast.penetrated_area_weighted_field
            # The result records which model it was matched with.
            @test slow.match.model === GGJModel()
            @test first_diff(gal, gal_snap) === nothing
        end
    end

    @testset "MatchProblem defaults its layer inputs from the kinetic data" begin
        gal = solve(equil, Galerkin(; nx=32, cut_solution=true); nn=1, ffs_kwargs...)
        # Without kinetic data the error names exactly the inputs still to give.
        @test_throws "MatchProblem: give eta, rho and rotation, or load kinetic profiles" MatchProblem(gal)
        @test_throws "MatchProblem: give rho, or load kinetic profiles" MatchProblem(gal; eta=1e-7, rotation=1.0)
        n = length(gal.surfaces)
        # A flat deuterium plasma rotating at 1 kHz per unit n.
        psi = collect(range(0.0, 1.0; length=64))
        flat(v) = fill(v, length(psi))
        kgal = deepcopy(gal)
        attach_kinetic_profiles!(kgal.equil, KineticProfileData(; psi, n_e=flat(5e19), n_i=flat(5e19), T_e=flat(1e3), T_i=flat(1e3),
            omega_E=flat(2π * 1e3)))
        # The defaults are the tearing problem's: η by the resistivity closure, ρ = m_i·n_i, and f = Ω_E/2π.
        prob = MatchProblem(kgal)
        @test prob.eta == GPEC.InnerLayer.layer_eta(kgal.equil, kgal.surfaces) && all(>(0), prob.eta)
        @test prob.rho ≈ fill(2 * GPEC.Utilities.M_P * 5e19, n)
        @test prob.rotation ≈ fill(1e3, n)
        # A supplied Coulomb logarithm feeds only the NTV collision model; η keeps its own closure.
        keq = deepcopy(kgal.equil)
        attach_kinetic_profiles!(keq, KineticProfileData(; psi, n_e=flat(5e19), n_i=flat(5e19), T_e=flat(1e3), T_i=flat(1e3),
            omega_E=flat(2π * 1e3), lnLambda=flat(30.0)))
        @test GPEC.InnerLayer.layer_eta(keq, kgal.surfaces) == prob.eta
        # Explicit values override each default on its own.
        given = MatchProblem(kgal; eta=1e-7, rotation=fill(3.0, n))
        @test given.eta == fill(1e-7, n) && given.rho == prob.rho && given.rotation == fill(3.0, n)
        # The derived inputs solve the same as those values given explicitly.
        explicit = MatchProblem(kgal; eta=prob.eta, rho=prob.rho, rotation=prob.rotation)
        @test solve(prob, GGJModel()).penetrated_area_weighted_field == solve(explicit, GGJModel()).penetrated_area_weighted_field
        # Data without an E×B rotation need an explicit rotation.
        attach_kinetic_profiles!(kgal.equil, KineticProfileData(; psi, n_e=flat(5e19), n_i=flat(5e19), T_e=flat(1e3), T_i=flat(1e3)))
        @test_throws "give rotation" MatchProblem(kgal)
        @test MatchProblem(kgal; rotation=1.0).rotation == fill(1.0, n)
    end

    @testset "CCC matching" begin
        ric = solve(equil, riccati; nn=1, wall=wall, ffs_kwargs...)
        n = length(ric.surfaces)
        layer = (eta=1e-7, rho=1e-7, rotation=1.0)
        ggj = solve(MatchProblem(ric; layer...), GGJModel())
        # Q* = 0, M⊥/M = 1 is the GGJ layer, through CCC's own Wasow basis and splitting solve.
        @test solve(MatchProblem(ric; layer...), CCCModel(; Qstar=0.0)).penetrated_area_weighted_field ≈ ggj.penetrated_area_weighted_field rtol = 1e-6
        drift = solve(MatchProblem(ric; layer...), CCCModel(; Qstar=0.05, mperp=1.2))
        @test drift.closure === :matched && all(isfinite, drift.penetrated_area_weighted_field) && drift.penetrated_area_weighted_field != ggj.penetrated_area_weighted_field
        @test drift.match.model === CCCModel(; Qstar=0.05, mperp=1.2) && all(p -> p.Qstar == 0.05 && p.mperp == 1.2, drift.match.inner_params)
        # Without kinetic data CCC needs Q* given.
        @test_throws "give Qstar, or load kinetic profiles" solve(MatchProblem(ric; layer...), CCCModel())
        # From kinetic data, ω*ₑ = (2π/χ₁)(T_e n_e′/n_e + T_e′) per unit n, so a flat density and T_e = 1 keV·(1 − ψ/2) give
        # (2π/χ₁)·(−500 eV); Q* = n·ω*ₑ/Q₀ at each surface.
        psi = collect(range(0.0, 1.0; length=64))
        keq = deepcopy(ric.equil)
        attach_kinetic_profiles!(
            keq,
            KineticProfileData(; psi, n_e=fill(5e19, 64), n_i=fill(5e19, 64), T_e=1e3 .* (1 .- psi ./ 2),
                T_i=1e3 .* (1 .- psi ./ 2), omega_E=fill(2π * 1e3, 64))
        )
        ωse = GPEC.InnerLayer.layer_omega_star_e(keq, ric.surfaces)
        @test ωse ≈ fill(-500 / keq.psio, n) rtol = 1e-6
        ggj1 = GPEC.InnerLayer.GGJ.ggj_parameters(ric.surfaces[1], keq; eta=1e-7, rho=1e-7, ising=1)
        p = GPEC.InnerLayer.layer_parameters(CCCModel(), ric.surfaces[1], keq; eta=1e-7, rho=1e-7, ising=1)
        @test p.ggj === ggj1 && p.mperp == 1.0
        @test p.Qstar ≈ ric.nlow * ωse[1] / GPEC.InnerLayer.growth_rate_scale(ggj1) rtol = 1e-12
    end

    @testset "CCC and SLAYER put the electron-frame resonance at the same lab frequency" begin
        # With s = γ − iω, SLAYER's layer co-rotates with the electrons where ĝ − i·Q_e = 0, and CCC's where Q + i·Q* = 0 (Kim
        # Eq. 1a). Both drift terms come from the same kinetic data, so at γ = 0 both zeros sit at ω_lab = n·Ω_E + ω*ₑ.
        ric = solve(equil, riccati; nn=1, wall=wall, ffs_kwargs...)
        psi = collect(range(0.0, 1.0; length=64))
        keq = deepcopy(ric.equil)
        attach_kinetic_profiles!(
            keq,
            KineticProfileData(; psi, n_e=fill(5e19, 64), n_i=fill(5e19, 64), T_e=1e3 .* (1 .- psi ./ 2),
                T_i=1e3 .* (1 .- psi ./ 2), omega_E=fill(2π * 1e3, 64))
        )
        TR, DS, IL = GPEC.Tearing, GPEC.Tearing.Dispersion, GPEC.InnerLayer
        sing = ric.surfaces[1]
        nn = only(sing.n)
        slayer_model = SLAYERModel(; P_perp_model=:chi_perp_e)
        sp = only(TR._tearing_params(slayer_model, keq, [sing], TR._slayer_profiles(keq.kinetic, slayer_model)))
        cp = IL.layer_parameters(CCCModel(), sing, keq; eta=1e-7, rho=1e-7, ising=1)
        ω_star_e = -sp.Q_e / sp.tauk                       # SLAYER's ω*ₑ (Q_e = −τ_k·ω*ₑ), the full mode's
        @test ω_star_e ≈ nn * IL.layer_omega_star_e(keq, [sing])[1] rtol = 1e-10
        # A linear residual's zero in the real lab frequency ω.
        zero_of(f) = (f0 = f(0.0); -real(f0 / (f(1.0) - f0)))
        for Ω_E in (0.0, 2π * 3e3)
            # SLAYER scans Q_lab = τ_k·ω_lab (γ = 0); its layer sees ĝ = −i·(Q_lab + q_shift).
            slayer = DS.surface_coupling(slayer_model, sp, 0.0; q_shift=TR._q_shift(sp, Ω_E))
            ω_slayer = zero_of(ω -> -im * DS.layer_argument(slayer, sp.tauk * ω) - im * sp.Q_e)
            # CCC's determinant takes the lab-frame s = −i·ω (γ = 0); its layer sees Q = inner_Q(s + i·n·Ω_E).
            ccc = DS.surface_coupling(CCCModel(), cp, 0.0; omega_E=Ω_E, n=nn)
            ω_ccc = zero_of(ω -> IL.inner_Q(cp, DS.layer_argument(ccc, -im * ω)) + im * cp.Qstar)
            @test ω_slayer ≈ nn * Ω_E + ω_star_e rtol = 1e-10
            @test ω_ccc ≈ nn * Ω_E + ω_star_e rtol = 1e-10
        end
    end

    @testset "matched inner profiles: opt-in, and parity columns agree across inner models" begin
        mktempdir() do dir
            gal = solve(equil, Galerkin(; nx=32, cut_solution=true); nn=1, ffs_kwargs...)
            prob = MatchProblem(gal; eta=1e-7, rho=1e-7, rotation=1.0)
            center = solve(prob, GGJModel()).match
            ray = solve(prob, GGJModel(; real_profiles=true)).match
            galm = solve(prob, GGJModel(; solver=:galerkin)).match
            # Δ and the penetrated field come from the rotated solve whether or not profiles are requested.
            @test ray.deltar == center.deltar && ray.penetrated_area_weighted_field == center.penetrated_area_weighted_field
            @test isempty(center.inner_psi) && isempty(center.inner_xi) && isempty(center.inner_b)
            @test !isempty(ray.inner_xi) && !isempty(galm.inner_xi)
            # At ψ_s the composite ξ is the even (Δ₊) column and b the odd (Δ₋) one, so a parity swap in the
            # profile assembly makes the two backends disagree here.
            for (i, sing) in enumerate(gal.surfaces)
                ir = findfirst(==(sing.psifac), ray.inner_psi[i])
                ig = findfirst(==(sing.psifac), galm.inner_psi[i])
                @test ir !== nothing && ig !== nothing
                @test isapprox(ray.inner_xi[i][ir, :], galm.inner_xi[i][ig, :]; rtol=1e-4)
                @test isapprox(ray.inner_b[i][ir, :], galm.inner_b[i][ig, :]; rtol=1e-4)
            end
        end
    end

    @testset "a Riccati match keeps its coefficients and publishes its matched edge response" begin
        mktempdir() do dir
            ric = solve(equil, riccati; nn=1, ffs_kwargs...)
            @test ric.free_boundary !== nothing && !isempty(ric.delta_prime.ef)
            matched = solve(MatchProblem(ric; eta=1e-7, rho=1e-7, rotation=1.0), GGJModel())
            @test matched.closure === :matched
            @test matched.match !== nothing && matched.penetrated_area_weighted_field == matched.match.penetrated_area_weighted_field
            # The matched ξ is built from the Riccati solve's own outer solutions, on its stored grid.
            @test ric.basis !== nothing && size(ric.basis.xi, 3) == 2 * length(ric.surfaces) + ric.numpert_total
            @test matched.solution.basis === :unit_edge && matched.solution.psi_store == ric.basis.psi
            @test matched.solution.u_store[:, :, 1, :] == permutedims(matched.match.xi, (1, 3, 2))
            # A Riccati basis always carries its cut solution, so the composite inner profiles need no option.
            @test length(solve(MatchProblem(ric; eta=1e-7, rho=1e-7, rotation=1.0), GGJModel(; real_profiles=true)).match.inner_xi) == length(ric.surfaces)
            # The edge response is W_P plus the big-solution edge momenta weighted by cout; the layers make it non-Hermitian.
            ψ₀² = ric.equil.psio^2
            @test matched.wp ≈ ric.wp + ric.delta_prime.edge_response * matched.match.cout / ψ₀² rtol = 1e-12
            @test norm(matched.wp - matched.wp') > 1e-8 * norm(matched.wp)
            @test matched.free_boundary.wt0 ≈ matched.wp + ric.free_boundary.wv rtol = 1e-12
            # Its anti-Hermitian part is the dissipation in the layers. With the per-surface energy weight w read off Δ′, W·Δ′ᵀ is
            # Hermitian and the edge momenta are κ·(W·Δ_EF)ᴴ, so Im(xᴴ·wp·x)·ψ₀² = −κ·Σ_s 2w_s·Im(Δ₊|d₊|² + Δ₋|d₋|²) for any edge x.
            dp = ric.delta_prime
            D = dp.raw_fixedboundary
            ns = length(ric.surfaces)
            W = Diagonal(repeat([real(D[2s, 1] / conj(D[1, 2s])) for s in 1:ns]; inner=2))
            @test W * transpose(D) ≈ (W * transpose(D))' rtol = 1e-6
            adjoint_ef = Matrix((W * dp.ef)')
            κ = real(dot(adjoint_ef, dp.edge_response) / dot(adjoint_ef, adjoint_ef))
            @test dp.edge_response ≈ κ * adjoint_ef rtol = 1e-6
            x = ComplexF64[(1 + k % 3) * cis(0.7k) for k in 1:matched.numpert_total]
            d, Δ = matched.match.cin * x, matched.match.deltar
            layers = sum(2W[2s, 2s] * (Δ[s, 1] * abs2(d[2s-1]) + Δ[s, 2] * abs2(d[2s])) for s in 1:ns)
            @test imag(dot(x, matched.wp * x)) * ψ₀² ≈ -κ * imag(layers) rtol = 1e-6
            # The matched small coefficients are the inner layers' response Δ₊d₊ ∓ Δ₋d₋ (Wang et al. 2020 Eqs. 11c–d).
            m = matched.match
            for i in eachindex(ric.surfaces)
                dplus, dminus = m.cin[2i-1, :], m.cin[2i, :]
                @test m.small_coefficients[2i-1, :] ≈ m.deltar[i, 1] .* dplus .- m.deltar[i, 2] .* dminus rtol = 1e-8
                @test m.small_coefficients[2i, :] ≈ m.deltar[i, 1] .* dplus .+ m.deltar[i, 2] .* dminus rtol = 1e-8
            end
            # A matched response carries only the asymptotic metrics, built from those coefficients, and drives a forcing.
            resp = plasma_response(matched)
            @test isempty(resp.C_delta_mn) && isempty(resp.C_resonant_area_weighted_field)
            @test size(resp.C_delta_mn_asymptotic) == (length(resp.rational_psi), matched.numpert_total)
            @test resp.C_delta_mn_asymptotic != plasma_response(ric).C_delta_mn_asymptotic
            pe = perturbed_equilibrium(resp, ForcingField(joinpath(@__DIR__, "..", "examples", "TJ_ideal_example", "forcing.dat")))
            @test isempty(pe.delta_mn) && length(pe.delta_mn_asymptotic) == length(resp.rational_psi)
            @test all(isfinite, pe.island_half_width_asymptotic)
            # A matched result is a new solution, not an outer solve to match again.
            @test_throws ErrorException MatchProblem(matched; eta=1e-7, rho=1e-7, rotation=1.0)
        end
    end

    @testset "MatchProblem gates on its inputs" begin
        mktempdir() do dir
            # A Forward result carries no Δ′ payload, so the problem is unconstructible.
            fwd = solve(equil, forward; nn=1, ffs_kwargs...)
            @test_throws ErrorException MatchProblem(fwd; eta=1e-7, rho=1e-7, rotation=1.0)
            # A slab model can never close a matched solution.
            gal = solve(equil, Galerkin(; nx=32); nn=1, ffs_kwargs...)
            prob = MatchProblem(gal; eta=1e-7, rho=1e-7, rotation=1.0)
            @test_throws ErrorException solve(prob, SLAYERModel())
            # A resistive match needs every layer input.
            @test_throws "give rho and rotation" MatchProblem(gal; eta=1e-7)
            @test_throws ErrorException MatchProblem(gal; eta=fill(1e-7, length(gal.surfaces) + 1), rho=1e-7, rotation=1.0)
            # The tearing model is the solve argument, never a TearingProblem keyword.
            @test_throws MethodError TearingProblem(gal; inner_model=:ggj_ray)
            # The Galerkin solve is itself ideal-closed: its EF columns, identity at the edge, with their δW.
            @test gal.closure === :ideal
            @test gal.solution !== nothing && gal.solution.basis === :unit_edge
            N = gal.numpert_total
            @test gal.solution.u_store[:, :, 1, end] ≈ Matrix{ComplexF64}(I, N, N) atol = 1e-10
            @test size(gal.wp) == (N, N) && norm(gal.wp - gal.wp') <= 1e-8 * norm(gal.wp)
            # A matched Galerkin result keeps the identity-at-edge basis and publishes its complex edge response.
            matched = solve(prob, GGJModel())
            @test matched.closure === :matched
            @test matched.solution.u_store[:, :, 1, end] ≈ Matrix{ComplexF64}(I, N, N) atol = 1e-10
            ψ₀² = gal.equil.psio^2
            F = gal.galerkin.edge_response
            @test matched.wp ≈ gal.wp + F[:, 1:(2length(gal.surfaces))] * matched.match.cout / ψ₀² rtol = 1e-12
            # Its free-boundary energies use the matched response with the solve's own vacuum.
            @test matched.free_boundary.wt0 ≈ matched.wp + gal.free_boundary.wv rtol = 1e-12
            @test isempty(plasma_response(matched).C_delta_mn)
            @test gal.delta_prime.raw_fixedboundary != gal.delta_prime.raw_freeboundary
            # Skipping the free-boundary solve leaves only the fixed-boundary Δ′: matching is unchanged, and tearing
            # runs on the fixed boundary only when asked to.
            nofree = solve(equil, Galerkin(; nx=32, free_boundary_delta_prime=false); nn=1, ffs_kwargs...)
            @test isempty(nofree.delta_prime.raw_freeboundary) && nofree.delta_prime.freeboundary === nothing
            @test nofree.delta_prime.raw_fixedboundary == gal.delta_prime.raw_fixedboundary && nofree.delta_prime.ef == gal.delta_prime.ef
            @test solve(MatchProblem(nofree; eta=1e-7, rho=1e-7, rotation=1.0), GGJModel()).match.cout == matched.match.cout
            @test_throws "free-boundary Δ′" solve(TearingProblem(nofree), SLAYERModel())
        end
    end

    @testset "a Galerkin solve drives the plasma response like a forward solve" begin
        mktempdir() do dir
            fwd = solve(equil, forward; nn=1, ffs_kwargs...)
            gal = solve(equil, Galerkin(; nx=32); nn=1, ffs_kwargs...)
            @test gal.psilim == fwd.psilim
            @test gal.wp ≈ fwd.wp rtol = 1e-5
            @test gal.free_boundary.wt0 ≈ gal.wp + gal.free_boundary.wv rtol = 1e-12
            @test gal.free_boundary.et[1] ≈ fwd.free_boundary.et[1] rtol = 1e-5
            # The edge permeability P = Λ·L⁻¹ does not depend on the solution basis.
            @test plasma_response(gal).permeability_flux ≈ plasma_response(fwd).permeability_flux rtol = 5e-4
            # Without the vacuum there is no free-boundary δW to build Λ from.
            novac = solve(equil, Galerkin(; nx=32); nn=1, merge(ffs_kwargs, Dict{Symbol,Any}(:vac_flag => false))...)
            @test novac.wp !== nothing && novac.free_boundary === nothing
            @test_throws "vac_flag=true" plasma_response(novac)
            # The same holds for every integrator.
            fwd_novac = solve(equil, forward; nn=1, merge(ffs_kwargs, Dict{Symbol,Any}(:vac_flag => false))...)
            @test fwd_novac.free_boundary === nothing
            @test_throws "vac_flag=true" plasma_response(fwd_novac)
        end
    end

    # Each workflow is run from a deck through `main` and from the same inputs through the API.
    # A known drift is `@test_broken`, so the change that removes it surfaces as an unexpected pass.
    @testset "deck and API parity" begin
        @testset "hdf5 file forcing" begin
            pe_kwargs = (; compute_singular_coupling=true)
            mktempdir() do dir
                modes = GPEC.ForcingTerms.ForcingMode[]
                GPEC.ForcingTerms.load_forcing_data!(modes, joinpath(@__DIR__, "..", "examples", "TJ_ideal_example", "forcing.dat"), "ascii", false)
                h5open(f -> GPEC.ForcingTerms.save_forcing_to_h5(modes, f), joinpath(dir, "forcing.h5"), "w")
                _stage_deck(dir;
                    extra_sections=Dict{String,Any}(
                        "ForcingTerms" => Dict{String,Any}("forcing_data_file" => "forcing.h5", "forcing_data_format" => "hdf5"),
                        "PerturbedEquilibrium" => Dict{String,Any}(String(k) => v for (k, v) in pairs(pe_kwargs))))
                reference = GPEC.main([dir])
                resp = plasma_response(reference.ffs; compute_singular_coupling=true, verbose=false)
                pe = perturbed_equilibrium(resp, ForcingField(joinpath(dir, "forcing.h5")); verbose=false)

                @test pe.response.permeability ≈ reference.pe.response.permeability rtol = 1e-10
                # The deck reads and normalizes its forcing file exactly as a fresh ForcingField does.
                @test pe.forcing_b ≈ reference.pe.forcing_b rtol = 1e-10
            end
        end

        @testset "error fields with a fixed source" begin
            mktempdir() do dir
                modes = GPEC.ForcingTerms.ForcingMode[]
                GPEC.ForcingTerms.load_forcing_data!(modes, joinpath(@__DIR__, "..", "examples", "TJ_ideal_example", "forcing.dat"), "ascii", false)
                h5open(f -> GPEC.ForcingTerms.save_forcing_to_h5(modes, f), joinpath(dir, "forcing.h5"), "w")
                hoop = Dict{String,Any}("name" => "hoop", "source" => "pf_hoop", "radius" => 12.0, "height" => 1.2, "currents" => [2.0e3], "tiltx" => [3.0])
                forcing = Dict{String,Any}("mtheta_coil" => 120, "nzeta_coil" => 32, "coil_set" => [hoop],
                    "forcing_data_file" => "forcing.h5", "forcing_data_format" => "hdf5")
                _stage_deck(dir;
                    extra_sections=Dict{String,Any}("ForcingTerms" => forcing,
                        "PerturbedEquilibrium" => Dict{String,Any}("compute_singular_coupling" => true), "ErrorFields" => Dict{String,Any}()))
                reference = GPEC.main([dir])
                resp = plasma_response(reference.ffs; compute_singular_coupling=true, verbose=false)
                pe = perturbed_equilibrium(resp, ForcingField(GPEC.forcing_terms_control(Dict{String,Any}("ForcingTerms" => forcing), dir)); verbose=false)
                api = error_fields(pe)

                @test reference.error_fields.sensitivities.coil_names == api.sensitivities.coil_names == ["hoop", "forcing.h5"]
                @test api.sensitivities.movable == [true, false]
                @test api.sensitivities.field_as_designed ≈ reference.error_fields.sensitivities.field_as_designed rtol = 1e-10
                @test api.sensitivities.tilt_sensitivity_per_deg ≈ reference.error_fields.sensitivities.tilt_sensitivity_per_deg rtol = 1e-10
            end
        end

        @testset "magnetic material forcing" begin
            mktempdir() do dir
                gfile = "TkMkr_D3Dlike_Hmode.geqdsk"
                cp(joinpath(@__DIR__, "..", "examples", "DIIID-like_ideal_example", gfile), joinpath(dir, gfile))
                # Three magnetized boxes outboard, between the separatrix and the flux grid's edge, as one broken ring (n = 1).
                corners = [-1 1 1 -1 -1 1 1 -1; -1 -1 1 1 -1 -1 1 1; -1 -1 -1 -1 1 1 1 1]
                faces = [1 4 3; 1 3 2; 5 6 7; 5 7 8; 1 2 6; 1 6 5; 2 3 7; 2 7 6; 3 4 8; 3 8 7; 4 1 5; 4 5 8]'
                rot(φ) = [cos(φ) -sin(φ) 0; sin(φ) cos(φ) 0; 0 0 1]
                boxes = [rot(φ) * ([2.38, 0.0, 0.0] .+ [0.015, 0.04, 0.05] .* corners) for φ in (0.0, π / 2, π)]
                plates = GPEC.ForcingTerms.MagneticMaterial("plates", reduce(hcat, boxes), reduce(hcat, [faces .+ 8(k - 1) for k in 1:3]), [0, 12, 24, 36], 1.6, 0.8)
                GPEC.ForcingTerms.write_magnetic_material_h5(joinpath(dir, "plates.h5"), [plates])
                block = Dict{String,Any}("name" => "plates", "h5_file" => "plates.h5", "saturation_field" => 1.6, "fill_fraction" => 0.8)
                deck_in = Dict{String,Any}(
                    "Equilibrium" => Dict{String,Any}("eq_filename" => gfile, "eq_type" => "efit", "jac_type" => "hamada",
                        "grid_type" => "core_edge_packed", "psilow" => 0.01, "psihigh" => 0.99, "mpsi" => 64, "mtheta" => 128),
                    "ForceFreeStates" => Dict{String,Any}("vac_flag" => true, "nn" => 1, "delta_mlow" => 4, "delta_mhigh" => 4,
                        "mtheta_vacuum" => 128, "integrator" => "Forward", "truncate_at_rational_offset" => true),
                    "Forward" => Dict{String,Any}("eulerlagrange_tolerance" => 1e-8),
                    "ForcingTerms" => Dict{String,Any}("mtheta_coil" => 96, "nzeta_coil" => 32, "magnetic_material" => [block]),
                    "PerturbedEquilibrium" => Dict{String,Any}("compute_singular_coupling" => false))
                open(io -> TOML.print(io, deck_in), joinpath(dir, "gpec.toml"), "w")
                reference = GPEC.main([dir])
                resp = plasma_response(reference.ffs; compute_singular_coupling=false, verbose=false)
                pe = perturbed_equilibrium(resp, ForcingField(plates; mtheta_coil=96, nzeta_coil=32); verbose=false)

                @test reference.pe.source_names == pe.source_names == ["plates"]
                @test maximum(abs, pe.forcing_b) > 0
                @test pe.forcing_b ≈ reference.pe.forcing_b rtol = 1e-10
            end
        end

        @testset "ThinCurr forcing" begin
            mktempdir() do dir
                # A tilted current strip outboard of the plasma, in the ThinCurr plot-file layout.
                nseg, w = 180, 0.05
                n_p = [sin(0.1), 0.0, cos(0.1)]
                u = [cos(0.1), 0.0, -sin(0.1)]
                v = [0.0, 1.0, 0.0]
                ring(r) = reduce(hcat, [r .* (cos(t) .* u .+ sin(t) .* v) for t in 2π .* (0:nseg-1) ./ nseg])
                V = hcat(ring(12.0 - w / 2), ring(12.0 + w / 2))
                T = reduce(hcat, [[k - 1, nseg + k - 1, nseg + mod(k, nseg)] for k in 1:nseg])
                K = reduce(hcat, [1e5 .* (V[:, mod1(k + 1, nseg)] .- V[:, k]) ./ hypot((V[:, mod1(k + 1, nseg)] .- V[:, k])...) for k in 1:nseg])
                h5open(joinpath(dir, "vv.h5"), "w") do f
                    f["thincurr/smesh/R"] = Float32.(V)
                    f["thincurr/smesh/LC"] = Int32.(T)
                    f["thincurr/smesh/0000/total"] = Float32.(K)
                    HDF5.attrs(f["thincurr/smesh/0000/total"])["CENTERING"] = "Cell"
                    HDF5.attrs(f["thincurr/smesh/0000/total"])["TYPE"] = "Vector"
                end
                block = Dict{String,Any}("name" => "vv", "h5_file" => "vv.h5", "tags" => ["total"], "ip_sign" => -1)
                _stage_deck(dir;
                    extra_sections=Dict{String,Any}(
                        "ForcingTerms" => Dict{String,Any}("mtheta_coil" => 64, "nzeta_coil" => 32, "thincurr" => [block]),
                        "PerturbedEquilibrium" => Dict{String,Any}("compute_singular_coupling" => true)))
                reference = GPEC.main([dir])
                resp = plasma_response(reference.ffs; compute_singular_coupling=true, verbose=false)
                currents = GPEC.ForcingTerms.read_thincurr(joinpath(dir, "vv.h5"); tags=["total"], ip_sign=-1, name="vv")
                pe = perturbed_equilibrium(resp, ForcingField(currents; mtheta_coil=64, nzeta_coil=32); verbose=false)

                @test reference.pe.source_names == pe.source_names == ["vv"]
                @test maximum(abs, pe.forcing_b) > 0
                @test pe.forcing_b ≈ reference.pe.forcing_b rtol = 1e-10
                @test pe.delta_B_over_B_lagrangian_modes ≈ reference.pe.delta_B_over_B_lagrangian_modes rtol = 1e-10
                @test pe.div_xi_perp_modes ≈ reference.pe.div_xi_perp_modes rtol = 1e-10
            end
        end

        @testset "analytic equilibrium on the two-pass auto grid" begin
            # A coarse psi_accuracy keeps the 1024-interval pass-1 grid cheap; the deck runs no local-stability scan.
            eq_overrides = Dict{String,Any}("grid_type" => "auto", "mpsi" => 0, "psi_accuracy" => 3e-2)
            ffs_overrides = Dict{String,Any}("vac_flag" => false)
            mktempdir() do dir
                reference = GPEC.main([_stage_deck(dir; eq_overrides=eq_overrides, ffs_overrides=ffs_overrides)]).ffs
                pass1 = GPEC.Equilibrium.PlasmaEquilibrium(
                    GPEC.equilibrium_config(merge(deck, Dict{String,Any}("Equilibrium" => merge(deck["Equilibrium"], eq_overrides))), template),
                    GPEC.analytic_config(deck)
                )
                @test reference.equil.rzphi_xs != pass1.rzphi_xs    # the deck re-formed on a refined grid

                kwargs = merge(ffs_kwargs, Dict(Symbol(k) => v for (k, v) in ffs_overrides))
                api = solve(pass1, forward; nn=1, wall=wall, kwargs...)
                # The equilibrium stores its analytic config, so `solve` re-forms it on the deck's grid.
                @test api.equil.rzphi_xs == reference.equil.rzphi_xs
            end
        end

        @testset "states filled in from the asymptotic series next to each surface" begin
            ffs_overrides = Dict{String,Any}("singfac_min" => 5e-4, "crossing_fill_points" => 3, "crossing_fill_min" => 2e-5, "vac_flag" => false)
            mktempdir() do dir
                reference = GPEC.main([_stage_deck(dir; ffs_overrides=ffs_overrides)]).ffs
                kwargs = merge(ffs_kwargs, Dict(Symbol(k) => v for (k, v) in ffs_overrides))
                api = solve(equil, forward; nn=1, wall=wall, kwargs...)
                @test api.solution.psi_store == reference.solution.psi_store
                @test api.solution.u_store ≈ reference.solution.u_store rtol = 1e-12
                # Three states on each side, the closest at crossing_fill_min, and none when switched off.
                distance(sol, s) = abs.(sol.psi_store .- s.psifac) .* abs(s.n[1] * s.q1)
                for s in api.surfaces
                    inside = filter(<(5e-4 * (1 - 1e-9)), distance(api.solution, s))
                    @test length(inside) == 6 && minimum(inside) ≈ 2e-5
                end
                bare = solve(equil, forward; nn=1, wall=wall, merge(kwargs, Dict{Symbol,Any}(:crossing_fill_points => 0))...)
                @test all(s -> minimum(distance(bare.solution, s)) ≈ 5e-4, bare.surfaces)
            end
        end

        @testset "deck tearing under [Tearing] with the CCC layer" begin
            t = GPEC.tearing_from_deck(
                Dict{String,Any}("Tearing" => Dict{String,Any}("inner_model" => "CCC"),
                    "CCC" => Dict{String,Any}("cfl" => 0.1, "Qstar" => [0.05, 0.1], "mperp" => 1.2))
            )
            @test t.model isa CCCModel{:ray} && t.model.options == (; cfl=0.1) && t.model.Qstar == [0.05, 0.1] && t.model.mperp == 1.2
            # The model's deck section round-trips.
            @test GPEC.toroidal_layer_model(GPEC.deck_sections(t.model), "CCC").Qstar == [0.05, 0.1]
            # A [CCC] section no stage uses is refused.
            mktempdir() do dir
                deck_dir = _stage_deck(dir; extra_sections=Dict{String,Any}("CCC" => Dict{String,Any}("cfl" => 0.1)))
                @test_throws "[CCC] is set but neither" GPEC.parse_deck(TOML.parsefile(joinpath(deck_dir, "gpec.toml")), deck_dir)
            end
        end

        @testset "deck matching under [Match]" begin
            layer = (eta=1e-7, rho=1e-7, rotation=1.0)
            # The deck's [Match] section for `n` surfaces and the [GGJ] solver.
            match_sections(n, solver) = Dict{String,Any}("GGJ" => Dict{String,Any}("solver" => solver),
                "Match" => Dict{String,Any}("eta" => fill(layer.eta, n), "rho" => fill(layer.rho, n), "rotation" => fill(layer.rotation, n)))

            mktempdir() do dir
                gal = solve(equil, Galerkin(; nx=32); nn=1, wall=wall, ffs_kwargs...)
                # The galerkin inner model returns real-ψ profiles, so the inner profiles are compared too.
                api = solve(MatchProblem(gal; layer...), GGJModel(; solver=:galerkin))
                n = length(gal.surfaces)
                sections = merge(Dict{String,Any}("Galerkin" => Dict{String,Any}("nx" => 32)), match_sections(n, "galerkin"))
                reference = GPEC.main([_stage_deck(dir; ffs_overrides=Dict{String,Any}("integrator" => "Galerkin"), extra_sections=sections)]).ffs

                @test reference.closure === api.closure === :matched
                @test h5open(f -> haskey(f, "Info/Runtimes/match"), joinpath(dir, "gpec.h5"))
                @test api.penetrated_area_weighted_field ≈ reference.penetrated_area_weighted_field rtol = 1e-12
                @test api.match.xi ≈ reference.match.xi rtol = 1e-12
                # The composite inner profiles need the cut solution, which Galerkin keeps only on request.
                @test isempty(reference.match.inner_xi) && isempty(api.match.inner_xi)
                cut = solve(equil, Galerkin(; nx=32, cut_solution=true); nn=1, wall=wall, ffs_kwargs...)
                @test length(solve(MatchProblem(cut; layer...), GGJModel(; solver=:galerkin)).match.inner_xi) == n
            end

            mktempdir() do dir
                ric = solve(equil, riccati; nn=1, wall=wall, ffs_kwargs...)
                api = solve(MatchProblem(ric; layer...), GGJModel(; solver=:ray))
                reference = GPEC.main([_stage_deck(dir; ffs_overrides=Dict{String,Any}("integrator" => "Riccati"),
                    extra_sections=match_sections(length(ric.surfaces), "ray"))]).ffs

                @test reference.closure === :matched
                @test api.penetrated_area_weighted_field ≈ reference.penetrated_area_weighted_field rtol = 1e-12
                @test api.match.cout ≈ reference.match.cout rtol = 1e-12
                @test !isempty(api.match.xi)
                @test api.match.xi ≈ reference.match.xi rtol = 1e-12
            end

            # The CCC layer under [Match], named by inner_model with its options in [CCC].
            mktempdir() do dir
                ric = solve(equil, riccati; nn=1, wall=wall, ffs_kwargs...)
                n = length(ric.surfaces)
                api = solve(MatchProblem(ric; layer...), CCCModel(; Qstar=fill(0.05, n), mperp=fill(1.2, n)))
                sections = Dict{String,Any}("CCC" => Dict{String,Any}("solver" => "ray", "Qstar" => fill(0.05, n), "mperp" => fill(1.2, n)),
                    "Match" => Dict{String,Any}("inner_model" => "CCC", "eta" => fill(layer.eta, n), "rho" => fill(layer.rho, n),
                        "rotation" => fill(layer.rotation, n)))
                reference = GPEC.main([_stage_deck(dir; ffs_overrides=Dict{String,Any}("integrator" => "Riccati"), extra_sections=sections)]).ffs

                @test reference.closure === :matched && reference.match.model isa CCCModel{:ray} && reference.match.model.Qstar == fill(0.05, n)
                @test api.penetrated_area_weighted_field ≈ reference.penetrated_area_weighted_field rtol = 1e-12
                @test api.match.cout ≈ reference.match.cout rtol = 1e-12
            end

            # The CCC layer under [Tearing], named by inner_model with Q* in [CCC]. The run ends below q = 3, since each
            # evaluation of the 3/1 layer costs many times the 2/1 layer's.
            mktempdir() do dir
                ric = solve(equil, riccati; nn=1, wall=wall, ffs_kwargs..., qhigh=2.5)
                n = length(ric.surfaces)
                config = TearingConfig(; gamma_range=(1600.0, 2600.0), omega_range=(-1500.0, 1500.0), nre=4, nim=4, amr_passes=1, store_scan=true)
                api = solve(TearingProblem(ric; eta=fill(1e-7, n), rho=fill(1e-7, n)), CCCModel(; Qstar=fill(0.05, n)); config)
                search = Dict{String,Any}("gamma_range" => [1600.0, 2600.0], "omega_range" => [-1500.0, 1500.0], "nre" => 4, "nim" => 4, "amr_passes" => 1,
                    "store_scan" => true)
                sections = Dict{String,Any}("CCC" => Dict{String,Any}("Qstar" => fill(0.05, n)),
                    "Tearing" => Dict{String,Any}("inner_model" => "CCC", "eta" => fill(1e-7, n), "rho" => fill(1e-7, n), "search" => search))
                reference = GPEC.main([_stage_deck(dir; ffs_overrides=Dict{String,Any}("integrator" => "Riccati", "qhigh" => 2.5), extra_sections=sections)]).tearing

                @test n == 1 && reference.model isa CCCModel{:ray} && reference.model.Qstar == api.model.Qstar
                @test eltype(reference.params) <: GPEC.InnerLayer.CCCParameters && all(p -> p.Qstar == 0.05, reference.params)
                @test isequal(reference.gamma, api.gamma) && isequal(reference.omega, api.omega)
                # The box holds no root, so the determinant on the scan grid carries the comparison.
                @test sort(abs.(only(reference.scan_data).Δ)) ≈ sort(abs.(only(api.scan_data).Δ)) rtol = 1e-8
            end

            # A forward solve has no Δ′ to match against, so the deck stops at parse time instead of after the solve.
            mktempdir() do dir
                deck_dir = _stage_deck(dir; extra_sections=Dict{String,Any}("Match" => Dict{String,Any}("eta" => 1e-7, "rho" => 1e-7, "rotation" => 1.0)))
                @test_throws "[Match] needs Δ_EF" GPEC.parse_deck(TOML.parsefile(joinpath(deck_dir, "gpec.toml")), deck_dir)
            end

            # A perturbed equilibrium with a wall stops at parse time.
            mktempdir() do dir
                walled = Dict{String,Any}("Wall" => Dict{String,Any}("shape" => "conformal", "standoff_fraction" => 0.2),
                    "PerturbedEquilibrium" => Dict{String,Any}("compute_singular_coupling" => true))
                deck_dir = _stage_deck(dir; extra_sections=walled)
                @test_throws "without a wall" GPEC.parse_deck(TOML.parsefile(joinpath(deck_dir, "gpec.toml")), deck_dir)
            end

            # Without the vacuum there is no free-boundary δW for the response, so the deck stops at parse time.
            mktempdir() do dir
                deck_dir = _stage_deck(dir; ffs_overrides=Dict{String,Any}("vac_flag" => false),
                    extra_sections=Dict{String,Any}("PerturbedEquilibrium" => Dict{String,Any}("compute_singular_coupling" => true)))
                @test_throws "[PerturbedEquilibrium] needs the free-boundary δW" GPEC.parse_deck(TOML.parsefile(joinpath(deck_dir, "gpec.toml")), deck_dir)
            end
        end

        @testset "Riccati without the vacuum matches but has no response" begin
            # The fixed-boundary Δ′ and Δ_EF need no vacuum and agree with the vacuum solve's; the free-boundary Δ′ is absent.
            novac = solve(equil, Riccati(); nn=1, merge(ffs_kwargs, Dict{Symbol,Any}(:vac_flag => false))...)
            withvac = solve(equil, Riccati(); nn=1, merge(ffs_kwargs, Dict{Symbol,Any}(:vac_flag => true))...)
            @test novac.free_boundary === nothing && isempty(novac.delta_prime.raw_freeboundary)
            @test novac.delta_prime.raw_fixedboundary ≈ withvac.delta_prime.raw_fixedboundary rtol = 1e-8
            @test novac.delta_prime.ef ≈ withvac.delta_prime.ef rtol = 1e-8
            matched = solve(MatchProblem(novac; eta=1e-7, rho=1e-7, rotation=1.0), GGJModel())
            @test matched.closure === :matched && matched.free_boundary === nothing
            @test_throws "free-boundary δW" plasma_response(matched)
        end

        @testset "kinetic_format" begin
            # A rates-v1 kinetic file read through the deck's [Equilibrium] keys and through the API keyword.
            mktempdir() do dir
                psi = range(0.0, 1.0; length=11)
                open(joinpath(dir, "rates.kin"), "w") do io
                    for x in psi
                        println(io, join((x, 5e19, 5e19, 1e3, 1e3, 1e3, 16.0 + x, 1e3 * exp(x), 1e5 * exp(-x)), " "))
                    end
                end
                eq_overrides = Dict{String,Any}("kinetic_file" => "rates.kin", "kinetic_format" => "rates-v1")
                deck_dir = _stage_deck(dir; eq_overrides=eq_overrides)
                from_deck = GPEC.Equilibrium.configured_kinetic_profiles(GPEC.equilibrium_config(TOML.parsefile(joinpath(deck_dir, "gpec.toml")), deck_dir))
                from_api = attach_kinetic_profiles!(deepcopy(equil), joinpath(dir, "rates.kin"); format="rates-v1").kinetic
                @test from_deck.nu_i == from_api.nu_i && from_deck.lnLambda == from_api.lnLambda && from_deck.nu_e == from_api.nu_e
            end
        end

        @testset "deck kinetic source names" begin
            # A deck selects only the KineticForces model; test matrices and the retired key stop the parse.
            parsed(overrides) =
                mktempdir() do dir
                    GPEC.parse_deck(TOML.parsefile(joinpath(_stage_deck(dir; ffs_overrides=overrides), "gpec.toml")), dir)
                end
            @test_throws "script-only" parsed(Dict{String,Any}("kinetic" => "TestKineticMatrices"))
            @test_throws "not a kinetic source" parsed(Dict{String,Any}("kinetic" => "fixed"))
            @test_throws "no longer a key" parsed(Dict{String,Any}("kinetic_source" => "fixed"))
            # The removed large-aspect-ratio torque methods stop the parse whatever their value.
            for key in ("rlar_flag", "clar_flag"), value in (true, false)
                mktempdir() do dir
                    deck_dir = _stage_deck(dir; extra_sections=Dict{String,Any}("KineticForces" => Dict{String,Any}(key => value)))
                    @test_throws "large-aspect-ratio methods are not ported" GPEC.parse_deck(TOML.parsefile(joinpath(deck_dir, "gpec.toml")), deck_dir)
                end
            end
        end

        @testset "kinetic torque" begin
            # The deck's [KineticForces] stage is kinetic_torque on its perturbed equilibrium, saved by its save method.
            ntv_dir = joinpath(@__DIR__, "..", "examples", "TJ_kinetic_NTV_example")
            mktempdir() do dir
                for name in readdir(ntv_dir)
                    cp(joinpath(ntv_dir, name), joinpath(dir, name))
                end
                ntv_deck = TOML.parsefile(joinpath(dir, "gpec.toml"))
                delete!(ntv_deck, "LocalStability")
                delete!(ntv_deck, "Ballooning")
                ntv_deck["Run"]["verbose"] = false
                ntv_deck["KineticForces"]["orbit_diagnostic"] = true
                # forb on a coarse orbit table over a narrow ψ window keeps the case fast.
                merge!(
                    ntv_deck["KineticForces"],
                    Dict("forb_flag" => true, "orbit_nlambda" => 4, "orbit_nenergy" => 6, "orbit_energy_tol" => 5e-2, "orbit_umax" => 5.0, "psilims" => [0.49, 0.51])
                )
                open(io -> TOML.print(io, ntv_deck), joinpath(dir, "gpec.toml"), "w")
                reference = GPEC.main([dir])
                @test reference.kinetic isa KineticForcesResult && reference.kinetic.pe === reference.pe
                _check_display(reference.kinetic)

                kf = kinetic_torque(reference.pe, GPEC.kinetic_forces_control(ntv_deck))
                @test sort!(collect(keys(kf.total.method_results))) == sort!(collect(keys(reference.kinetic.total.method_results)))
                for (method, r) in kf.total.method_results
                    @test r.total_torque == reference.kinetic.total.method_results[method].total_torque
                end

                # The collision keys reach the torque path: a zero collisionality factor is the collisionless operator.
                kf_with(kw...) =
                    kinetic_torque(reference.pe, GPEC.kinetic_forces_control(merge(ntv_deck, Dict("KineticForces" => merge(ntv_deck["KineticForces"], Dict{String,Any}(kw...))))))
                t_zero = kf_with("nutype" => "zero").total.method_results["fgar"].total_torque
                @test t_zero != reference.kinetic.total.method_results["fgar"].total_torque
                @test t_zero ≈ kf_with("collisionality_factor" => 0.0).total.method_results["fgar"].total_torque rtol = 1e-6
                @test kf.axis_psi_c == reference.kinetic.axis_psi_c

                api_file = joinpath(dir, "api.h5")
                save_to_hdf5(api_file, kf)
                h5open(joinpath(dir, "gpec.h5")) do deck_h5
                    h5open(api_file) do api_h5
                        for method in keys(kf.total.method_results)
                            @test read(api_h5["KineticForces/$method/total_torque"]) == read(deck_h5["KineticForces/$method/total_torque"])
                        end
                        @test read(api_h5["KineticForces/Validity/psi_c"]) == read(deck_h5["KineticForces/Validity/psi_c"])
                        @test isequal(read(api_h5["KineticForces/Orbits/wb"]), read(deck_h5["KineticForces/Orbits/wb"]))
                    end
                end

                # With qlow above q0 the response starts off axis, and the torque quadrature starts with it.
                ntv_deck["ForceFreeStates"]["qlow"] = 1.9
                open(io -> TOML.print(io, ntv_deck), joinpath(dir, "gpec.toml"), "w")
                raised = GPEC.main([dir])
                @test raised.pe.psi_grid[1] > ntv_deck["Equilibrium"]["psilow"]
                @test minimum(raised.kinetic.total.method_results["fgar"].psi_grid) >= raised.pe.psi_grid[1]
                @test all(f -> 0 <= f <= 1, raised.kinetic.total.method_results["forb"].core_fraction)
            end
        end

        @testset "alpha torque" begin
            # The alpha species of a D-T deck, on both torque paths; a low birth energy keeps the TJ orbits confined and the case fast.
            mi_dir = joinpath(@__DIR__, "..", "examples", "TJ_kinetic_multiion_example")
            mktempdir() do dir
                for name in readdir(mi_dir)
                    cp(joinpath(mi_dir, name), joinpath(dir, name))
                end
                deck = TOML.parsefile(joinpath(dir, "gpec.toml"))
                foreach(k -> delete!(deck, k), ("LocalStability", "Ballooning"))
                deck["Run"]["verbose"] = false
                deck["KineticForces"] = Dict{String,Any}("alpha" => true, "alpha_birth_energy" => 1e5, "forb_flag" => true, "orbit_nlambda" => 4,
                    "orbit_nenergy" => 6, "orbit_energy_tol" => 5e-2, "psilims" => [0.49, 0.51])
                open(io -> TOML.print(io, deck), joinpath(dir, "gpec.toml"), "w")
                reference = GPEC.main([dir])
                kf = kinetic_torque(reference.pe, GPEC.kinetic_forces_control(deck))
                ref_alpha = Dict(reference.kinetic.species)["alpha"].method_results
                for (method, r) in Dict(kf.species)["alpha"].method_results
                    @test r.total_torque == ref_alpha[method].total_torque
                    @test isfinite(r.total_torque) && r.total_torque != 0
                end
                @test !isempty(ref_alpha["forb"].lost_fraction)
            end
        end

        @testset "perturbed fields" begin
            # Single run exercising [PerturbedFields] deck-vs-API parity across mtheta, R_range, Z_range, points_file, all parts, and singular_surfaces.
            mktempdir() do dir
                hoop = Dict{String,Any}("name" => "hoop", "source" => "pf_hoop", "radius" => 12.0, "height" => 1.2,
                    "currents" => [2.0e3], "tiltx" => [3.0])
                _stage_deck(dir;
                    extra_sections=Dict{String,Any}(
                        "TJAnalytic" => Dict{String,Any}("solver" => "direct"),
                        "ForcingTerms" => Dict{String,Any}("mtheta_coil" => 128, "nzeta_coil" => 32,
                            "coil_set" => [hoop]),
                        "PerturbedEquilibrium" => Dict{String,Any}("compute_singular_coupling" => true),
                        "PerturbedFields" => Dict{String,Any}("mtheta" => 72, "nR" => 8, "nZ" => 10, "R_range" => [7.5, 12.5],
                            "Z_range" => [-1.8, 1.8], "points_file" => "points.txt",
                            "parts" => ["plasma", "coil", "total", "equilibrium"], "singular_surfaces" => true)))
                open(io -> println(io, "11.5 0.0\n10.0 0.0"), joinpath(dir, "points.txt"), "w")
                reference = GPEC.main([dir])
                δB = perturbed_field(reference.pe; mtheta=72, singular_surfaces=true)
                rf = resonant_fields(reference.pe; mtheta=72)
                eq_f = equilibrium_field(reference.equil; psilim=reference.ffs.psilim, mtheta=72)
                grid = field_grid(δB; nR=8, nZ=10, R_range=[7.5, 12.5], Z_range=[-1.8, 1.8])
                pts = field_points([11.5, 10.0], [0.0, 0.0])
                api_file = joinpath(dir, "api.h5")
                save_to_hdf5(api_file, δB; grid, points=pts, parts=[:plasma, :coil, :total, :equilibrium])
                @test !isempty(rf) && [f.label.m for f in rf] == [f.label.m for f in reference.perturbed_field.resonant]
                @test harmonics(eq_f, grid).B_R ≈ harmonics(δB.equilibrium, grid).B_R rtol = 1e-12
                for p in ("R", "Z", "region", "Plasma/B_R", "Coil/B_phi", "Total/B_Z", "Equilibrium/B_phi",
                    "Points/R", "Points/Total/B_R", "Singular/rational_m", "Singular/B_R", "Singular/Points/B_phi")
                    @test h5read(api_file, "PerturbedFields/$p") ≈ h5read(joinpath(dir, "gpec.h5"), "PerturbedFields/$p") rtol = 1e-12
                end
            end
        end

        @testset "perturbed fields" begin
            # Single run exercising [PerturbedFields] deck-vs-API parity across mtheta, R_range, Z_range, points_file, all parts, and singular_surfaces.
            mktempdir() do dir
                hoop = Dict{String,Any}("name" => "hoop", "source" => "pf_hoop", "radius" => 12.0, "height" => 1.2,
                    "currents" => [2.0e3], "tiltx" => [3.0])
                _stage_deck(dir;
                    extra_sections=Dict{String,Any}(
                        "TJAnalytic" => Dict{String,Any}("solver" => "direct"),
                        "ForcingTerms" => Dict{String,Any}("forcing_data_format" => "coil", "mtheta_coil" => 128, "nzeta_coil" => 32,
                            "coil_set" => [hoop]),
                        "PerturbedEquilibrium" => Dict{String,Any}("compute_singular_coupling" => true),
                        "PerturbedFields" => Dict{String,Any}("mtheta" => 72, "nR" => 8, "nZ" => 10, "R_range" => [7.5, 12.5],
                            "Z_range" => [-1.8, 1.8], "points_file" => "points.h5",
                            "parts" => ["plasma", "coil", "total", "equilibrium"], "singular_surfaces" => true)))
                h5open(f -> (f["R"] = [11.5, 10.0]; f["Z"] = [0.0, 0.0]), joinpath(dir, "points.h5"), "w")
                reference = GPEC.main([dir])
                δB = perturbed_field(reference.pe; mtheta=72, singular_surfaces=true)
                rf = resonant_fields(reference.pe; mtheta=72)
                eq_f = equilibrium_field(reference.equil; psilim=reference.ffs.psilim, mtheta=72)
                grid = field_grid(δB; nR=8, nZ=10, R_range=[7.5, 12.5], Z_range=[-1.8, 1.8])
                pts = field_points([11.5, 10.0], [0.0, 0.0])
                api_file = joinpath(dir, "api.h5")
                save_to_hdf5(api_file, δB; grid, points=pts, parts=[:plasma, :coil, :total, :equilibrium])
                @test !isempty(rf) && [f.label.m for f in rf] == [f.label.m for f in reference.perturbed_field.resonant]
                # The tabulated ψ(R, Z) of the direct solve does not cover the whole grid: B₀ is NaN off it, on both paths alike.
                B0_R = harmonics(eq_f, grid).B_R
                @test any(isnan, B0_R) && count(isfinite, B0_R) > 20 && isapprox(B0_R, harmonics(δB.equilibrium, grid).B_R; rtol=1e-12, nans=true)
                for p in ("R", "Z", "region", "Plasma/B_R", "Coil/B_phi", "Total/B_Z", "Equilibrium/B_phi",
                    "Points/R", "Points/Total/B_R", "Singular/rational_m", "Singular/B_R", "Singular/Points/B_phi")
                    @test isapprox(h5read(api_file, "PerturbedFields/$p"), h5read(joinpath(dir, "gpec.h5"), "PerturbedFields/$p"); rtol=1e-12, nans=true)
                end
            end
        end

        @testset "IMAS equilibrium" begin
            # A deck cannot load an IMAS dd yet (eq_type = "imas" takes one only through the API), so
            # imas_use_inverse and the kinetic profiles read from core_profiles are API-only for now.
            mktempdir() do dir
                _stage_deck(dir; eq_overrides=Dict{String,Any}("eq_type" => "imas", "eq_filename" => "equilibrium.h5"))
                imas_deck = TOML.parsefile(joinpath(dir, "gpec.toml"))
                delete!(imas_deck, "TJAnalytic")
                open(io -> TOML.print(io, imas_deck), joinpath(dir, "gpec.toml"), "w")
                @test_throws "needs an IMASdd.dd" GPEC.main([dir])   # the gap below, not a malformed deck
                @test_broken GPEC.main([dir]) !== nothing
            end
        end
    end
end
