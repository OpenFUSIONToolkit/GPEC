# Unit tests for IMAS integration (read_imas and write_imas).
# These use mock data only — no actual GPEC ODE runs.
# Each test verifies one specific piece of the data pipeline.
using Test
using IMASdd
using HDF5
using GeneralizedPerturbedEquilibrium
using GeneralizedPerturbedEquilibrium.Equilibrium

@testset "IMAS integration" begin

    # Helpers: build a minimal mock IMASdd.dd with a simple circular equilibrium
    function make_mock_dd(; cocos=11)
        dd = IMASdd.dd()
        dd.global_time = 1.0

        # One time-slice
        resize!(dd.equilibrium.time_slice, 1.0; wipe=true)
        eqt = dd.equilibrium.time_slice[1]
        eqt.time = 1.0

        # COCOS 11: ψ_IMAS = 2π × ψ_internal
        psi_axis_int = 0.0
        psi_bnd_int = 1.5   # Wb/rad
        cf = cocos == 11 ? 2π : 1.0

        eqt.global_quantities.psi_axis = psi_axis_int * cf
        eqt.global_quantities.psi_boundary = psi_bnd_int * cf

        nw = 64
        psi_1d = collect(LinRange(psi_axis_int, psi_bnd_int, nw))
        eqt.profiles_1d.psi = psi_1d .* cf
        eqt.profiles_1d.f = fill(5.0, nw)
        eqt.profiles_1d.pressure = collect(LinRange(1e4, 0.0, nw))
        eqt.profiles_1d.q = collect(LinRange(1.0, 3.0, nw))

        # Minimal 2D ψ(R,Z) — rough circular flux surfaces
        nR, nZ = 32, 40
        R_grid = collect(LinRange(1.0, 2.5, nR))
        Z_grid = collect(LinRange(-0.8, 0.8, nZ))
        Rmag = 1.75
        psi_rz = [min((R - Rmag)^2 / 0.6 + Z^2 / 0.7, psi_bnd_int * 1.4) for R in R_grid, Z in Z_grid]

        resize!(eqt.profiles_2d, 1; wipe=true)
        prof2d = eqt.profiles_2d[1]
        prof2d.grid_type.index = 1
        prof2d.grid.dim1 = R_grid
        prof2d.grid.dim2 = Z_grid
        prof2d.psi = psi_rz .* cf

        return dd, psi_bnd_int
    end

    # Test 1: read_imas — COCOS 11 conversion produces correct psio
    @testset "read_imas: COCOS 11 conversion" begin
        dd, psi_bnd_int = make_mock_dd(; cocos=11)

        config = EquilibriumConfig(; eq_type="imas", eq_filename="mock", imas_cocos=11)
        result = Equilibrium.read_imas(config, dd)

        # psio should equal |psi_boundary - psi_axis| in internal (COCOS 2) units
        @test isapprox(result.psio, psi_bnd_int; rtol=1e-6)
        @test result.rmin ≈ 1.0 atol = 1e-9
        @test result.rmax ≈ 2.5 atol = 1e-9
    end

    # Test 2: read_imas — COCOS 2 input requires no conversion
    @testset "read_imas: COCOS 2 no-op conversion" begin
        dd, psi_bnd_int = make_mock_dd(; cocos=2)

        config = EquilibriumConfig(; eq_type="imas", eq_filename="mock", imas_cocos=2)
        result = Equilibrium.read_imas(config, dd)

        @test isapprox(result.psio, psi_bnd_int; rtol=1e-6)
    end

    # Test 3: read_imas — splines are callable after construction
    @testset "read_imas: splines callable" begin
        dd, _ = make_mock_dd()
        config = EquilibriumConfig(; eq_type="imas", eq_filename="mock", imas_cocos=11)
        result = Equilibrium.read_imas(config, dd)

        # sq_in is a CubicSeriesInterpolant: in-place call sq_in(output_buf, x)
        # Returns 4 values: F, μ₀P, q, √ψ_norm
        buf = zeros(4)
        result.sq_in(buf, 0.5)
        @test all(isfinite, buf)
        @test buf[1] > 0   # F = R·|Bt| must be positive

        # psi_in is a 2D CubicInterpolantND: called with a tuple (R, Z)
        psi_center = result.psi_in((1.75, 0.0))
        @test isfinite(psi_center)
        @test psi_center >= 0.0   # ψ should be non-negative at magnetic axis region
    end

    # An imas run started via `main(; dd)` must thread the dd through to `additional_input`;
    # guards against the dispatch silently dropping it.
    @testset "main dd dispatch: dd reaches additional_input" begin
        dd, _ = make_mock_dd()
        mktempdir() do dir
            write(joinpath(dir, "gpec.toml"), "[Equilibrium]\neq_type = \"imas\"\nimas_cocos = 11\n")
            inputs, eq_config, additional_input =
                GeneralizedPerturbedEquilibrium.build_inputs_from_toml(dir; dd=dd)
            @test eq_config.eq_type == "imas"
            @test additional_input === dd
            # Without a dd, an imas config leaves additional_input === nothing.
            _, _, no_dd = GeneralizedPerturbedEquilibrium.build_inputs_from_toml(dir)
            @test no_dd === nothing
        end
    end

    # Re-forming from the captured ingest must match re-reading the dd on the same nodes. The mock's
    # surfaces close inside its R grid only to psihigh ≈ 0.5, below the auto grid's edge region.
    @testset "reform from ingest matches a fresh read_imas" begin
        dd, _ = make_mock_dd()
        equil = PlasmaEquilibrium(dd; imas_cocos=11, grid_type="core_edge_packed", mpsi=64, psilow=0.01, psihigh=0.5)
        @test equil.config.eq_type == "imas"
        @test equil.ingest isa Equilibrium.DirectIngest && equil.analytic === nothing
        @test_throws ErrorException PlasmaEquilibrium(EquilibriumConfig(; eq_type="efit"), dd)  # dd needs eq_type="imas"

        nodes = Equilibrium.refined_psi_grid(equil; tau=1e-3, mandatory=Float64[], singfac_min=1e-4, n_min=1)
        reformed = Equilibrium.reform(equil, nodes)
        fresh = PlasmaEquilibrium(equil.config, dd; override_psi_nodes=nodes)
        @test reformed.rzphi_xs == fresh.rzphi_xs == nodes
        @test map(reformed.profiles.q_spline, nodes) == map(fresh.profiles.q_spline, nodes)
        for pt in ((0.1, 0.0), (0.3, 0.2), (0.45, 0.7))
            @test reformed.rzphi_rsquared(pt) == fresh.rzphi_rsquared(pt)
            @test reformed.rzphi_jac(pt) == fresh.rzphi_jac(pt)
        end
    end

    # An IMAS equilibrium with an inverse grid (TokaMaker's i-file content as a grid_type 23 profiles_2d entry) is
    # formed from it, as the same i-file: the angle reversed from the Data Dictionary orientation, ψ_N normalized to
    # the LCFS from profiles_1d.psi_norm (not boundary.psi_norm, which is normalized to the separatrix). A rectangular
    # map next to it is kept, normalized to the same flux.
    @testset "IMAS inverse grid matches the i-file, keeping the rectangular map" begin
        tk_dir = joinpath(@__DIR__, "test_data", "TokaMaker_ifile")
        # The fixture's last surface becomes a padded boundary at ψ_N = 0.99 through an appended ψ-bounds record
        raw = read(joinpath(tk_dir, "i33x65.ifile"))
        mx = Int(reinterpret(Int32, raw[5:8])[1])
        psi_file = reinterpret(Float64, raw[21:(20+8mx)])
        psi_lcfs = psi_file[1] + (psi_file[end] - psi_file[1]) / 0.99
        bounded = joinpath(mktempdir(), "padded.ifile")
        write(bounded, vcat(raw, reinterpret(UInt8, Int32[16]), reinterpret(UInt8, [psi_file[1], psi_lcfs]), reinterpret(UInt8, Int32[16])))
        kw = (; jac_type="hamada", grid_type="core_edge_packed", mpsi=64, psilow=0.01, psihigh=0.98)
        eq_i = PlasmaEquilibrium(EquilibriumConfig(; eq_type="ifile", eq_filename=bounded, kw...))
        ing = eq_i.ingest
        @test ing.sq_xs[end] ≈ 0.99

        # The rectangular map of the g-file of the same solve, as internal flux rising from 0 at the axis
        gin = Equilibrium.read_efit(EquilibriumConfig(; eq_type="efit", eq_filename=joinpath(tk_dir, "g65.geqdsk"))).ingest
        psi_map = gin.psio .- gin.psi_rz

        function imas_dd(; sign=1, inverse=true, rectangular=true)
            dd = IMASdd.dd()
            dd.global_time = 1.0
            resize!(dd.equilibrium.time_slice, 1.0; wipe=true)
            eqt = dd.equilibrium.time_slice[1]
            eqt.time = 1.0
            xs = ing.sq_xs
            eqt.global_quantities.psi_axis = 0.0
            eqt.global_quantities.psi_boundary = 2π * ing.psio * xs[end]
            eqt.global_quantities.ip = sign * 1e6
            eqt.global_quantities.magnetic_axis.r = ing.ro
            eqt.global_quantities.magnetic_axis.z = ing.zo
            eqt.boundary.psi_norm = 0.9   # normalized to a separatrix outside the LCFS: must not be used
            eqt.profiles_1d.psi = 2π * ing.psio .* xs
            eqt.profiles_1d.psi_norm = xs
            eqt.profiles_1d.f = sign .* ing.sq_fs[:, 1]
            eqt.profiles_1d.pressure = ing.sq_fs[:, 2] ./ (4π * 1e-7)
            eqt.profiles_1d.q = ing.sq_fs[:, 3]
            resize!(eqt.profiles_2d, inverse + rectangular; wipe=true)
            if rectangular
                p2 = eqt.profiles_2d[1]
                p2.grid_type.index = 1
                p2.grid.dim1 = gin.psi_xs
                p2.grid.dim2 = gin.psi_ys
                p2.psi = 2π .* psi_map
            end
            if inverse
                # Data Dictionary angle: clockwise from +R without the repeated periodic point (column k is i-file point -k)
                n = length(ing.rz_ys) - 1
                order = [mod(-k, n) + 1 for k in 0:(n-1)]
                p2 = eqt.profiles_2d[end]
                p2.grid_type.index = 23
                p2.grid.dim1 = sqrt.(xs)
                p2.grid.dim2 = collect(range(0, 2π; length=n + 1))[1:n]
                p2.r = ing.R_nodes[:, order]
                p2.z = ing.Z_nodes[:, order]
            end
            return dd
        end

        eq_d = PlasmaEquilibrium(imas_dd(); kw...)
        @test eq_d.ingest isa Equilibrium.CombinedIngest
        @test eq_d.psio ≈ eq_i.psio rtol = 1e-12
        @test eq_d.ro == eq_i.ro && eq_d.zo == eq_i.zo
        @test eq_d.rzphi_xs == eq_i.rzphi_xs
        @test all(isapprox(eq_d.profiles.q_spline(x), eq_i.profiles.q_spline(x); rtol=1e-10) for x in (0.1, 0.5, 0.9))
        @test all(
            isapprox(eq_d.rzphi_rsquared(pt), eq_i.rzphi_rsquared(pt); rtol=1e-10) &&
            isapprox(eq_d.rzphi_jac(pt), eq_i.rzphi_jac(pt); rtol=1e-10) for pt in ((0.1, 0.0), (0.5, 0.3), (0.9, 0.7))
        )

        # The kept flux map is normalized to the equilibrium's LCFS flux: 0 there and psio at the axis
        fmap = eq_d.flux_map
        @test fmap.R == gin.psi_xs && fmap.Z == gin.psi_ys
        @test fmap.psio ≈ eq_d.psio rtol = 1e-12
        @test fmap.psi ≈ ing.psio .- psi_map atol = 1e-12 * eq_d.psio   # the test dd has ψ = 0 at the axis, psio at the LCFS
        @test fmap.F_edge == abs(ing.sq_fs[end, 1])
        @test eq_i.flux_map === nothing

        # Field and current signs are kept (the i-file states neither)
        @test (eq_d.params.bt_sign, eq_d.params.ip_sign) == (1, 1)
        eq_neg = PlasmaEquilibrium(imas_dd(; sign=-1); kw...)
        @test (eq_neg.params.bt_sign, eq_neg.params.ip_sign) == (-1, -1)
        @test eq_neg.profiles.q_spline(0.5) == eq_d.profiles.q_spline(0.5)

        # The inverse grid alone; imas_use_inverse=false forms the equilibrium from the map, normalized to psi_boundary
        @test PlasmaEquilibrium(imas_dd(; rectangular=false); kw...).ingest isa Equilibrium.InverseIngest
        eq_r = PlasmaEquilibrium(imas_dd(); kw..., imas_use_inverse=false, psihigh=0.9)
        @test eq_r.ingest isa Equilibrium.DirectIngest && eq_r.flux_map !== nothing
        @test eq_r.psio ≈ ing.psio * ing.sq_xs[end] rtol = 1e-12
        @test_throws "imas_use_inverse = false" PlasmaEquilibrium(imas_dd(; rectangular=false); kw..., imas_use_inverse=false)

        # Both parts survive a re-form and the gpec.h5 snapshot
        nodes = collect(range(0.01, 0.98; length=33))
        reformed = Equilibrium.reform(eq_d, nodes)
        @test reformed.ingest === eq_d.ingest && reformed.rzphi_xs == nodes && reformed.flux_map.psi == fmap.psi
        mktempdir() do dir
            h5path = joinpath(dir, "snapshot.h5")
            h5open(f -> GeneralizedPerturbedEquilibrium.ForceFreeStates.save_equilibrium_ingest!(f, eq_d), h5path, "w")
            restored = h5open(GeneralizedPerturbedEquilibrium.read_equilibrium_ingest, h5path, "r")
            @test restored isa Equilibrium.CombinedIngest
            @test all(getfield(restored.inverse, f) == getfield(eq_d.ingest.inverse, f) for f in fieldnames(Equilibrium.InverseIngest))
            @test all(getfield(restored.direct, f) == getfield(eq_d.ingest.direct, f) for f in fieldnames(Equilibrium.DirectIngest))
        end

        # Deck and API reach the same equilibrium
        mktempdir() do dir
            write(
                joinpath(dir, "gpec.toml"),
                "[Equilibrium]\neq_type = \"imas\"\njac_type = \"hamada\"\n" *
                "grid_type = \"core_edge_packed\"\nmpsi = 64\npsilow = 0.01\npsihigh = 0.98\n"
            )
            dd = imas_dd()
            _, eq_config, additional_input = GeneralizedPerturbedEquilibrium.build_inputs_from_toml(dir; dd=dd)
            @test additional_input === dd
            eq_deck = PlasmaEquilibrium(eq_config, additional_input)
            @test eq_deck.rzphi_xs == eq_d.rzphi_xs
            @test map(eq_deck.profiles.q_spline, eq_d.rzphi_xs) == map(eq_d.profiles.q_spline, eq_d.rzphi_xs)
        end

        # Kinetic profiles from core_profiles: thermal densities, the hydrogenic main ion, the densest other ion as the
        # impurity, and the E × B rotation per radian of ψ along ζ
        function with_core_profiles!(dd; ip=1.0)
            dd.equilibrium.time_slice[1].global_quantities.ip = ip
            resize!(dd.core_profiles.profiles_1d, 1.0; wipe=true)
            cp = dd.core_profiles.profiles_1d[1]
            cp.time = 1.0
            x = collect(range(0, 0.99; length=21))
            cp.grid.rho_tor_norm = sqrt.(x ./ 0.99)   # IMASdd needs the coordinate first
            cp.grid.psi = 2π * ing.psio .* x
            cp.electrons.density_thermal = 1e20 .* (1 .- 0.5 .* x)
            cp.electrons.temperature = 2e3 .* (1 .- x)
            cp.zeff = fill(1.8, 21)
            cp.rotation_frequency_tor_sonic = 1e3 .* (1 .- x)
            resize!(cp.ion, 2)
            d, c = cp.ion[1], cp.ion[2]
            resize!(d.element, 1)
            d.element[1].z_n, d.element[1].a, d.label = 1.0, 2.0, "D"
            d.density = 0.9e20 .* (1 .- 0.5 .* x)
            d.density_fast = fill(0.1e20, 21)   # no density_thermal: thermal is density - density_fast
            d.temperature = 1.5e3 .* (1 .- x)
            d.rotation_frequency_tor = 2e3 .* (1 .- x)
            resize!(c.element, 1)
            c.element[1].z_n, c.element[1].a, c.z_ion, c.label = 6.0, 12.0, 6.0, "C"
            c.density_thermal = fill(1e18, 21)
            return dd, x
        end
        dd, x = with_core_profiles!(imas_dd())
        kin = PlasmaEquilibrium(dd; kw...).kinetic
        @test kin.psi ≈ x atol = 1e-12                       # the equilibrium's ψ_N (normalized to the LCFS)
        @test kin.n_i ≈ 0.9e20 .* (1 .- 0.5 .* x) .- 0.1e20
        @test kin.T_i ≈ 1.5e3 .* (1 .- x) && kin.T_e ≈ 2e3 .* (1 .- x) && kin.zeff == fill(1.8, 21)
        @test kin.ion_species == [Equilibrium.IonSpecies(; z=1, m=2, fraction=1.0)]
        @test (kin.impurity_charge, kin.impurity_mass) == (6, 12)
        @test kin.omega_E ≈ -1e3 .* (1 .- x)              # helicity +1: ζ against the machine φ
        @test kin.omega_tor ≈ -2e3 .* (1 .- x)
        # The opposite plasma current reverses the helicity, so the rotation along ζ
        @test PlasmaEquilibrium(first(with_core_profiles!(imas_dd(); ip=-1.0)); kw...).kinetic.omega_E ≈ 1e3 .* (1 .- x)
        # The deck's composition overrides the dd's
        deck_species = [Equilibrium.IonSpecies(; z=1, m=1, fraction=1.0)]
        @test PlasmaEquilibrium(dd; kw..., ion_species=deck_species).kinetic.ion_species == deck_species
        # A lumped main ion (eg. FUSE's DT, a ≈ 2.515) is rounded, with a warning
        dd_dt, _ = with_core_profiles!(imas_dd())
        dd_dt.core_profiles.profiles_1d[1].ion[1].element[1].a = 2.515
        kin_dt = @test_logs (:warn, r"non-integer mass") match_mode = :any PlasmaEquilibrium(dd_dt; kw...).kinetic
        @test kin_dt.ion_species[1].m == 3
        @test PlasmaEquilibrium(imas_dd(); kw...).kinetic === nothing   # no core_profiles

        # psi_norm is required with an inverse grid, and must match it
        dd = imas_dd()
        dd.equilibrium.time_slice[1].profiles_1d.psi_norm = 0.5 .* ing.sq_xs
        @test_throws ErrorException PlasmaEquilibrium(dd; kw...)
    end

    # Test 4: write_imas — single n, correct metadata and energy_perturbed
    @testset "write_imas: single n_tor" begin
        dd = IMASdd.dd()

        # Mock result: npert=1 (n=1 only), 3 eigenvalues sorted ascending
        mock_et = [0.4 + 0im, 0.7 + 0im, 1.1 + 0im]
        mock_n_idx = [0, 0, 0]   # all belong to n=1 (j=0)
        mock_result = (
            ffs=(integrator=:forward, free_boundary=(et=mock_et, n_tor_idx=mock_n_idx),
                numpert_total=3, npert=1, nlow=1),
        )

        GeneralizedPerturbedEquilibrium.write_imas(dd, mock_result)

        @test dd.mhd_linear.code.name == "GPEC"
        @test dd.mhd_linear.ideal_flag == 1
        @test length(dd.mhd_linear.time_slice) == 1

        ts = dd.mhd_linear.time_slice[1]
        @test length(ts.toroidal_mode) == 1   # one entry per n_tor

        mode = ts.toroidal_mode[1]
        @test mode.n_tor == 1
        # Least stable for n=1 is the minimum real part = real(et[1]) = 0.4
        @test mode.energy_perturbed ≈ 0.4
    end

    # Test 5: write_imas — multiple n, each gets its own least-stable δW
    @testset "write_imas: multi-n least-stable per n_tor" begin
        dd = IMASdd.dd()

        # Mock result: npert=2 (n=1,2), 4 eigenvalues interleaved across n-blocks.
        # et sorted ascending (least stable globally first).
        # n=1 (j=0) has eigenvalues: real=0.3 (idx 1) and real=0.6 (idx 3)
        # n=2 (j=1) has eigenvalues: real=0.5 (idx 2) and real=0.7 (idx 4)
        mock_et = [0.3 + 0im, 0.5 + 0im, 0.6 + 0im, 0.7 + 0im]
        mock_n_idx = [0, 1, 0, 1]
        mock_result = (
            ffs=(integrator=:forward, free_boundary=(et=mock_et, n_tor_idx=mock_n_idx),
                numpert_total=4, npert=2, nlow=1),
        )

        GeneralizedPerturbedEquilibrium.write_imas(dd, mock_result)

        ts = dd.mhd_linear.time_slice[1]
        @test length(ts.toroidal_mode) == 2   # one entry per n_tor

        # Mode ordering: j=0 → index 1, j=1 → index 2
        @test ts.toroidal_mode[1].n_tor == 1
        @test ts.toroidal_mode[2].n_tor == 2

        # Each n gets the minimum real(et) for that n-block
        @test ts.toroidal_mode[1].energy_perturbed ≈ 0.3   # min over {0.3, 0.6}
        @test ts.toroidal_mode[2].energy_perturbed ≈ 0.5   # min over {0.5, 0.7}
    end

    # Test 6: write_imas — consistency between n=1 alone and combined n=1,2 run
    # Proves the n=1 result from a multi-n run matches a single-n run.
    @testset "write_imas: multi-n consistent with individual runs" begin
        # Single n=1 run
        dd_single = IMASdd.dd()
        result_single = (
            ffs=(integrator=:forward, free_boundary=(et=[0.3 + 0im, 0.6 + 0im], n_tor_idx=[0, 0]),
                numpert_total=2, npert=1, nlow=1),
        )
        GeneralizedPerturbedEquilibrium.write_imas(dd_single, result_single)

        # Single n=2 run
        dd_single2 = IMASdd.dd()
        result_single2 = (
            ffs=(integrator=:forward, free_boundary=(et=[0.5 + 0im, 0.7 + 0im], n_tor_idx=[0, 0]),
                numpert_total=2, npert=1, nlow=2),
        )
        GeneralizedPerturbedEquilibrium.write_imas(dd_single2, result_single2)

        # Combined n=1,2 run (same eigenvalues, now interleaved)
        dd_multi = IMASdd.dd()
        result_multi = (
            ffs=(integrator=:forward, free_boundary=(et=[0.3 + 0im, 0.5 + 0im, 0.6 + 0im, 0.7 + 0im], n_tor_idx=[0, 1, 0, 1]),
                numpert_total=4, npert=2, nlow=1),
        )
        GeneralizedPerturbedEquilibrium.write_imas(dd_multi, result_multi)

        ts_single = dd_single.mhd_linear.time_slice[1]
        ts_single2 = dd_single2.mhd_linear.time_slice[1]
        ts_multi = dd_multi.mhd_linear.time_slice[1]

        # n=1 energy from combined run must match the standalone n=1 run
        @test ts_multi.toroidal_mode[1].energy_perturbed == ts_single.toroidal_mode[1].energy_perturbed
        # n=2 energy from combined run must match the standalone n=2 run
        @test ts_multi.toroidal_mode[2].energy_perturbed == ts_single2.toroidal_mode[1].energy_perturbed
    end

    # Test 7: write_imas warns and skips when the run produced no free-boundary energies
    @testset "write_imas: warn-and-skip without free-boundary energies" begin
        dd = IMASdd.dd()
        no_fb = (ffs=(integrator=:riccati, free_boundary=nothing, numpert_total=2, npert=1, nlow=1),)
        @test_logs (:warn,) match_mode = :any GeneralizedPerturbedEquilibrium.write_imas(dd, no_fb)
        @test isempty(dd.mhd_linear.time_slice)
    end

    # Test 8: write_imas — later stages: each n's response block, tearing roots after the ideal entries,
    # and the torque density, whose volume integral must give the torque inside the edge.
    @testset "write_imas: response, tearing and torque" begin
        npsi, mpert, npert = 5, 3, 2
        psi = collect(range(0.1, 0.9; length=npsi))
        xi = [complex(ψ, 10j) for ψ in psi, j in 1:(mpert*npert)]
        dVdpsi(ψ) = 2.0 + ψ                                  # m³ per unit ψ_N
        dtdpsi = complex.(3.0 .* dVdpsi.(psi))                # uniform torque density of 3 N m⁻²
        t_cum = complex.([3.0 * (2.0 * (ψ - psi[1]) + (ψ^2 - psi[1]^2) / 2) for ψ in psi])
        xs = collect(range(0.05, 1.0; length=20))           # equilibrium grid, uniform q so ρ_tor,N = √ψ_N
        mr = (psi_grid=psi, dtdpsi=dtdpsi, t_cumulative=t_cum, total_torque=t_cum[end])
        result = (
            ffs=(integrator=:forward, free_boundary=(et=[0.3 + 0im, 0.5 + 0im, 0.6 + 0im, 0.7 + 0im, 0.8 + 0im, 0.9 + 0im],
                    n_tor_idx=[0, 1, 0, 1, 0, 1]), numpert_total=mpert * npert, npert=npert, nlow=1, mlow=-1, mhigh=1, mpert=mpert),
            pe=(psi_grid=psi, xi_n_modes=xi, b_n_modes=2 .* xi),
            kinetic=(total=(method_results=Dict("fgar" => mr),),),
            equil=(
                profiles=(dVdpsi_spline=dVdpsi, xs=xs, q_spline=GeneralizedPerturbedEquilibrium.FastInterpolations.cubic_interp(xs, fill(2.0, length(xs)))),
                config=(jac_type="hamada",)
            )
        )
        dd = IMASdd.dd()
        dd.global_time = 0.0
        GeneralizedPerturbedEquilibrium.write_imas(dd, result)
        tm = dd.mhd_linear.time_slice[1].toroidal_mode
        @test length(tm) == npert
        @test tm[2].plasma.displacement_perpendicular.real == real.(xi[:, 4:6])   # the n = 2 block
        @test tm[1].plasma.b_field_perturbed.coordinate1.imaginary == imag.(2 .* xi[:, 1:3])
        @test tm[1].plasma.grid.dim1 ≈ sqrt.(psi)
        @test tm[1].plasma.grid.dim2 == [-1.0, 0.0, 1.0]
        @test tm[1].plasma.grid_type.index == 24
        @test dd.mhd_linear.ideal_flag == 1
        p1 = dd.core_sources.source[1].profiles_1d[1]
        @test dd.core_sources.source[1].identifier.index == 401
        @test dd.core_sources.source[1].identifier.name == "neoclassical"
        @test p1.momentum_tor ≈ fill(3.0, npsi)
        @test p1.torque_tor_inside[end] ≈ real(mr.total_torque)
        @test p1.grid.rho_tor_norm ≈ sqrt.(psi)               # from ∫q dψ: no equilibrium in the dd
        @test p1.grid.rho_pol_norm ≈ sqrt.(psi)
        @test !IMASdd.hasdata(p1.grid, :psi_norm)             # not in the data dictionary
        @test dd.core_sources.code.name == "GPEC"
        @test dd.core_sources.ids_properties.homogeneous_time == 1
        @test dd.mhd_linear.ids_properties.homogeneous_time == 1

        # With the equilibrium in the dd (COCOS 11), ρ_tor,N is interpolated onto the torque grid
        dde, _ = make_mock_dd()
        eqp = dde.equilibrium.time_slice[1].profiles_1d
        eqp.rho_tor_norm = range(0, 1; length=length(eqp.psi))   # differs from the ∫q dψ fallback, so the dd wins
        dde.mhd_linear.ids_properties.homogeneous_time = 0      # a caller's choice is kept
        GeneralizedPerturbedEquilibrium.write_imas(dde, result)
        @test dde.core_sources.source[1].profiles_1d[1].grid.rho_tor_norm ≈ psi rtol = 1e-2
        @test dde.mhd_linear.ids_properties.homogeneous_time == 0

        # Tearing is single n: two uncoupled roots follow the one ideal entry
        tr = (enabled=true, gamma=[12.0, -3.0], omega=[2π * 100, 0.0], coupled_extraction=nothing, rational_q=[2.0, 3.0])
        result1 = (ffs=(integrator=:forward, free_boundary=(et=[0.4 + 0im], n_tor_idx=[0]), numpert_total=1, npert=1, nlow=1),
            tearing=tr)
        dd1 = IMASdd.dd()
        GeneralizedPerturbedEquilibrium.write_imas(dd1, result1)
        tm1 = dd1.mhd_linear.time_slice[1].toroidal_mode
        @test length(tm1) == 3
        @test tm1[1].energy_perturbed == 0.4
        @test [m.growthrate for m in tm1[2:3]] == tr.gamma
        @test tm1[2].frequency ≈ 100.0
        @test [m.m_pol_dominant for m in tm1[2:3]] == [2.0, 3.0]
        @test all(m.perturbation_type.index == 13 && m.perturbation_type.name == "Tearing" for m in tm1[2:3])
        @test dd1.mhd_linear.ideal_flag == 0                 # tearing roots are resistive

        # The equal-arc poloidal angle has its own Fourier grid type
        dda = IMASdd.dd()
        GeneralizedPerturbedEquilibrium.write_imas(dda, merge(result, (equil=merge(result.equil, (config=(jac_type="equal_arc",),)),)))
        @test dda.mhd_linear.time_slice[1].toroidal_mode[1].plasma.grid_type.index == 25
    end

end
