using Test
using LinearAlgebra
using HDF5
using GeneralizedPerturbedEquilibrium

const _U = GeneralizedPerturbedEquilibrium.Utilities
const _VAC = GeneralizedPerturbedEquilibrium.Vacuum
const _EQ = GeneralizedPerturbedEquilibrium.Equilibrium
const _FT = GeneralizedPerturbedEquilibrium.ForcingTerms
const _TD = GeneralizedPerturbedEquilibrium.Tearing.Dispersion

@testset "Threading Switch, BLAS Guard, HDF5 Lock, and Concurrent API Solves" begin
    orig_threading = threading_enabled()
    orig_blas = BLAS.get_num_threads()

    try
        @testset "set_threading! and with_threading scoping" begin
            set_threading!(true)
            @test threading_enabled() === true
            @test _U.effective_nthreads() == Threads.nthreads()

            set_threading!(false)
            @test threading_enabled() === false
            @test _U.effective_nthreads() == 1

            # Task-local override wins over global default and propagates into spawned child tasks.
            @test with_threading(true) do
                fetch(Threads.@spawn (threading_enabled(), _U.effective_nthreads()))
            end == (true, Threads.nthreads())
            @test threading_enabled() === false

            set_threading!(true)
            @test with_threading(false) do
                fetch(Threads.@spawn (threading_enabled(), _U.effective_nthreads(), BLAS.get_num_threads()))
            end == (false, 1, 1)
            @test threading_enabled() === true
            @test BLAS.get_num_threads() == orig_blas

            # Scoped state restores on exception.
            @test_throws ErrorException with_threading(false) do
                @test threading_enabled() === false
                error("boom")
            end
            @test threading_enabled() === true
            @test BLAS.get_num_threads() == orig_blas

            # Global set_threading!(false) pins BLAS=1 idempotently and restores on set_threading!(true).
            BLAS.set_num_threads(2)
            try
                set_threading!(false)
                @test BLAS.get_num_threads() == 1
                set_threading!(false)  # idempotent double-disable
                @test BLAS.get_num_threads() == 1
                with_threading(false) do
                    @test BLAS.get_num_threads() == 1
                end
                @test BLAS.get_num_threads() == 1  # global pin still held
                set_threading!(true)
                @test BLAS.get_num_threads() == 2

                # serial_blas=false leaves BLAS thread count untouched.
                set_threading!(false; serial_blas=false)
                @test threading_enabled() === false
                @test BLAS.get_num_threads() == 2
                set_threading!(true)
                @test threading_enabled() === true
                @test BLAS.get_num_threads() == 2
            finally
                set_threading!(true)
                BLAS.set_num_threads(orig_blas)
            end
        end

        @testset "with_serial_blas reference counting" begin
            BLAS.set_num_threads(2)
            try
                ev1 = Threads.Event()
                ev2 = Threads.Event()
                ev1_done = Threads.Event()
                seen_inside = Ref(0)

                # Two staggered tasks pin BLAS=1 concurrently.
                t1 = Threads.@spawn _U.with_serial_blas() do
                    notify(ev1)
                    wait(ev2)
                    @test BLAS.get_num_threads() == 1
                end
                t2 = Threads.@spawn begin
                    wait(ev1)
                    _U.with_serial_blas() do
                        notify(ev2)
                        wait(ev1_done)
                        seen_inside[] = BLAS.get_num_threads()
                    end
                end
                wait(t1)
                notify(ev1_done)
                wait(t2)

                @test seen_inside[] == 1
                @test BLAS.get_num_threads() == 2

                # Exception safety inside with_serial_blas.
                @test_throws ErrorException _U.with_serial_blas() do
                    @test BLAS.get_num_threads() == 1
                    error("abort")
                end
                @test BLAS.get_num_threads() == 2
            finally
                BLAS.set_num_threads(orig_blas)
            end
        end

        @testset "@gpec_threads and parallel_for_workspace" begin
            # Macro rejects :static at expansion time.
            @test_throws LoadError @eval _U.@gpec_threads :static for i in 1:2
            end

            out_serial = with_threading(false) do
                v = zeros(Int, 32)
                _U.@gpec_threads for i in 1:32
                    iseven(i) && continue
                    v[i] = 2 * i
                end
                v
            end
            out_threaded = with_threading(true) do
                v = zeros(Int, 32)
                _U.@gpec_threads :greedy for i in 1:32
                    iseven(i) && continue
                    v[i] = 2 * i
                end
                v
            end
            @test out_serial == out_threaded

            # parallel_for_workspace allocates once when threading is disabled and runs safely nested.
            ws_inits = Threads.Atomic{Int}(0)
            ws_serial = zeros(Int, 20)
            with_threading(false) do
                _U.parallel_for_workspace(() -> (Threads.atomic_add!(ws_inits, 1); Ref(3)), 1:20) do i, ws
                    ws_serial[i] = i * ws[]
                end
            end
            @test ws_inits[] == 1
            @test ws_serial == [3 * i for i in 1:20]

            # Nested inside outer Threads.@threads for both greedy=false and greedy=true.
            nested_res = Vector{Vector{Int}}(undef, 4)
            Threads.@threads for k in 1:4
                buf = zeros(Int, 25)
                _U.parallel_for_workspace(() -> Ref(k), 1:25; greedy=iseven(k)) do i, ws
                    buf[i] = i * ws[]
                end
                nested_res[k] = buf
            end
            for k in 1:4
                @test nested_res[k] == [k * i for i in 1:25]
            end

            # Exclusive per-task workspaces even across yields.
            for greedy_flag in (false, true)
                failures = Threads.Atomic{Int}(0)
                with_threading(true) do
                    _U.parallel_for_workspace(() -> Ref(0), 1:64; greedy=greedy_flag) do i, ws
                        ws[] = i
                        yield()
                        ws[] == i || Threads.atomic_add!(failures, 1)
                    end
                end
                @test failures[] == 0
            end

            # @gpec_threads and parallel_for_workspace auto-pin BLAS=1 only when running in parallel.
            BLAS.set_num_threads(2)
            try
                macro_blas = Vector{Int}(undef, 4)
                with_threading(true) do
                    _U.@gpec_threads for i in 1:4
                        macro_blas[i] = BLAS.get_num_threads()
                    end
                end
                @test all(==(1), macro_blas)
                @test BLAS.get_num_threads() == 2

                for greedy_flag in (false, true)
                    ws_blas = Vector{Int}(undef, 4)
                    with_threading(true) do
                        _U.parallel_for_workspace(() -> nothing, 1:4; greedy=greedy_flag) do i, _
                            ws_blas[i] = BLAS.get_num_threads()
                        end
                    end
                    @test all(==(1), ws_blas)
                    @test BLAS.get_num_threads() == 2
                end

                # Serial execution with serial_blas=false leaves BLAS thread count untouched.
                with_threading(false; serial_blas=false) do
                    serial_macro_blas = Vector{Int}(undef, 4)
                    _U.@gpec_threads for i in 1:4
                        serial_macro_blas[i] = BLAS.get_num_threads()
                    end
                    @test all(==(2), serial_macro_blas)

                    serial_ws_blas = Vector{Int}(undef, 4)
                    _U.parallel_for_workspace(() -> nothing, 1:4) do i, _
                        serial_ws_blas[i] = BLAS.get_num_threads()
                    end
                    @test all(==(2), serial_ws_blas)
                end

                # Dispersion scans leave BLAS untouched when serial and obey with_threading(false).
                bf_seen = Threads.Atomic{Int}(0)
                _TD.brute_force_scan((-1.0, 1.0), (-1.0, 1.0); nre=2, nim=2, threaded=false) do q
                    Threads.atomic_max!(bf_seen, BLAS.get_num_threads())
                    q
                end
                @test bf_seen[] == 2
                @test BLAS.get_num_threads() == 2

                amr_seen = Threads.Atomic{Int}(0)
                _TD.amr_scan((-1.0, 1.0), (-1.0, 1.0); nre0=2, nim0=2, passes=0, parallel=false) do q
                    Threads.atomic_max!(amr_seen, BLAS.get_num_threads())
                    q
                end
                @test amr_seen[] == 2
                @test BLAS.get_num_threads() == 2

                with_threading(false; serial_blas=false) do
                    seen_tasks = Set{Task}()
                    seen_lock = ReentrantLock()
                    _TD.brute_force_scan((-1.0, 1.0), (-1.0, 1.0); nre=3, nim=3, threaded=true) do q
                        @lock seen_lock push!(seen_tasks, current_task())
                        q
                    end
                    @test length(seen_tasks) == 1
                end
                @test BLAS.get_num_threads() == 2
            finally
                BLAS.set_num_threads(orig_blas)
            end
        end

        @testset "Vacuum singular quadrature multi-key cache" begin
            _VAC.reset_caches!()
            @test isempty(_VAC.SINGULAR_QUAD_CACHE)
            keys_in = [(3, 12, 5), (5, 14, 7), (3, 12, 5), (5, 14, 7)]
            results = Vector{Any}(undef, 4)
            Threads.@threads for i in 1:4
                pr, rd, io = keys_in[i]
                results[i] = _VAC.get_singular_quadrature(pr, rd, io)
            end
            @test results[1] === results[3]
            @test results[2] === results[4]
            @test length(_VAC.SINGULAR_QUAD_CACHE) == 2
        end

        @testset "Concurrent outer-threaded API solves match sequential baselines" begin
            eq_fixed = PlasmaEquilibrium(_EQ.SolovevConfig(; mr=48, mz=48, ma=48); mpsi=24, mtheta=64)
            eq_twopass = PlasmaEquilibrium(_EQ.SolovevConfig(; mr=48, mz=48, ma=48); mpsi=0, mtheta=64, psi_accuracy=1e-2)

            # Riccati (fixed & two-pass mpsi=0) under outer threading with internal threading disabled.
            rofs = [0.05, 0.15, 0.25, 0.35]
            seq_ric = [solve(eq_fixed, Riccati(; nchunks=4); nn=1, delta_mlow=4, delta_mhigh=4, rational_offset_fraction=r, vac_flag=true, mtheta_vacuum=32) for r in rofs]
            par_ric = Vector{Any}(undef, 4)
            Threads.@threads for i in 1:4
                with_threading(false) do
                    par_ric[i] = solve(eq_fixed, Riccati(; nchunks=4); nn=1, delta_mlow=4, delta_mhigh=4, rational_offset_fraction=rofs[i], vac_flag=true, mtheta_vacuum=32)
                end
            end
            for i in 1:4
                @test isapprox(par_ric[i].free_boundary.et, seq_ric[i].free_boundary.et; rtol=1e-12, atol=1e-14)
            end

            seq_tp = [solve(eq_twopass, Riccati(; nchunks=4); nn=1, delta_mlow=4, delta_mhigh=4, rational_offset_fraction=r, vac_flag=false) for r in rofs]
            par_tp = Vector{Any}(undef, 4)
            Threads.@threads for i in 1:4
                with_threading(false) do
                    par_tp[i] = solve(eq_twopass, Riccati(; nchunks=4); nn=1, delta_mlow=4, delta_mhigh=4, rational_offset_fraction=rofs[i], vac_flag=false)
                end
            end
            for i in 1:4
                @test isapprox(par_tp[i].wp, seq_tp[i].wp; rtol=1e-12, atol=1e-14)
            end

            # Nested threaded paths: plasma_response, perturbed_equilibrium, 3D Vacuum, kinetic reuse.
            # Test both with default threading enabled (nested inside Threads.@threads) and with_threading(false).
            ffs_fwd = solve(eq_fixed, Forward(); nn=1, delta_mlow=4, delta_mhigh=4, vac_flag=true, mtheta_vacuum=32)
            resp_seq = plasma_response(ffs_fwd; compute_singular_coupling=true)
            rmp = RMPField([_FT.ForcingMode(; n=1, m=2, amplitude=1e-4 + 0.0im)])
            pe_seq = perturbed_equilibrium(resp_seq, rmp)

            par_resps = Vector{Any}(undef, 4)
            par_pes = Vector{Any}(undef, 4)
            Threads.@threads for i in 1:4
                r_fn = () -> plasma_response(ffs_fwd; compute_singular_coupling=true)
                par_resps[i] = iseven(i) ? with_threading(false) do
                    r_fn()
                end : r_fn()
                p_fn = () -> perturbed_equilibrium(resp_seq, rmp)
                par_pes[i] = iseven(i) ? with_threading(false) do
                    p_fn()
                end : p_fn()
            end
            for i in 1:4
                @test par_resps[i].permeability_flux ≈ resp_seq.permeability_flux
                @test par_resps[i].C_delta_mn ≈ resp_seq.C_delta_mn
                @test par_pes[i].b_modes.R ≈ pe_seq.b_modes.R
                @test par_pes[i].xi_modes.R ≈ pe_seq.xi_modes.R
            end

            # 3D Vacuum nested inside Threads.@threads.
            vac_seq = solve(eq_fixed, Riccati(; nchunks=4); nn=1, delta_mlow=4, delta_mhigh=4, vac_flag=true, mtheta_vacuum=24, nzeta_vacuum=8)
            par_vac = Vector{Any}(undef, 4)
            Threads.@threads for i in 1:4
                par_vac[i] = solve(eq_fixed, Riccati(; nchunks=4); nn=1, delta_mlow=4, delta_mhigh=4, vac_flag=true, mtheta_vacuum=24, nzeta_vacuum=8)
            end
            for i in 1:4
                @test par_vac[i].free_boundary.et ≈ vac_seq.free_boundary.et
            end

            # Reused KineticMatrices nested inside Threads.@threads.
            km = kinetic_matrices(ForceBalanceProblem(eq_fixed; nn=1, delta_mlow=4, delta_mhigh=4, kinetic=TestKineticMatrices(; scale=1e-4)))
            k_factors = [0.5, 1.0, 1.5, 2.0]
            seq_kin = [
                solve(ForceBalanceProblem(eq_fixed; nn=1, delta_mlow=4, delta_mhigh=4, kinetic=km, kinetic_factor=f), Forward(; eulerlagrange_tolerance=1e-4))
                for f in k_factors
            ]
            par_kin = Vector{Any}(undef, 4)
            Threads.@threads for i in 1:4
                par_kin[i] = solve(
                    ForceBalanceProblem(eq_fixed; nn=1, delta_mlow=4, delta_mhigh=4, kinetic=km, kinetic_factor=k_factors[i]),
                    Forward(; eulerlagrange_tolerance=1e-4)
                )
            end
            for i in 1:4
                @test par_kin[i].wp ≈ seq_kin[i].wp
            end

            # LocalStability (Ballooning) & MatchProblem concurrently.
            thetas = [0.0, 0.1, 0.2, 0.3]
            seq_ls = [solve(LocalStabilityProblem(eq_fixed; theta_k=tk, alpha_boundary_scan=true), Ballooning(; n_scan=8)) for tk in thetas]
            par_ls = Vector{Any}(undef, 4)
            Threads.@threads for i in 1:4
                par_ls[i] = with_threading(false) do
                    solve(LocalStabilityProblem(eq_fixed; theta_k=thetas[i], alpha_boundary_scan=true), Ballooning(; n_scan=8))
                end
            end
            for i in 1:4
                @test isapprox(par_ls[i].D_I, seq_ls[i].D_I; rtol=1e-12, atol=1e-14)
                @test isapprox(par_ls[i].ballooning_Delta_prime, seq_ls[i].ballooning_Delta_prime; rtol=1e-12, atol=1e-14)
            end

            ffs_gal = solve(eq_fixed, Galerkin(; nx=32, cut_solution=true); nn=1, delta_mlow=4, delta_mhigh=4, vac_flag=true, mtheta_vacuum=32)
            rots = [1.0, 2.0, 5.0, 10.0]
            seq_match = [solve(MatchProblem(ffs_gal; eta=1e-7, rho=1e-7, rotation=r), GGJModel()) for r in rots]
            par_match = Vector{Any}(undef, 4)
            Threads.@threads for i in 1:4
                par_match[i] = solve(MatchProblem(ffs_gal; eta=1e-7, rho=1e-7, rotation=rots[i]), GGJModel())
            end
            for i in 1:4
                @test isapprox(par_match[i].penetrated_area_weighted_field, seq_match[i].penetrated_area_weighted_field; rtol=1e-12, atol=1e-14)
            end

            # Concurrent efit_by_inversion solves.
            gfile_path = joinpath(@__DIR__, "test_data", "CHEASE_test_data", "EQDSK_COCOS_02")
            seq_inv = PlasmaEquilibrium(gfile_path; eq_type="efit_by_inversion", jac_type="boozer", psilow=0.01, psihigh=0.994, mpsi=32, mtheta=64)
            par_inv = Vector{Any}(undef, 4)
            Threads.@threads for i in 1:4
                par_inv[i] = PlasmaEquilibrium(gfile_path; eq_type="efit_by_inversion", jac_type="boozer", psilow=0.01, psihigh=0.994, mpsi=32, mtheta=64)
            end
            for i in 1:4
                @test isapprox(par_inv[i].profiles.q_spline.(seq_inv.profiles.xs), seq_inv.profiles.q_spline.(seq_inv.profiles.xs); rtol=1e-12, atol=1e-14)
            end

            # Concurrent HDF5 saves to distinct files.
            mktempdir() do tmpdir
                paths = [joinpath(tmpdir, "case_$(i).h5") for i in 1:4]
                Threads.@threads for i in 1:4
                    save_to_hdf5(paths[i], seq_ric[i])
                    save_to_hdf5(paths[i], pe_seq)
                end
                for i in 1:4
                    @test isfile(paths[i])
                    et_read = _U.hdf5_open(paths[i], "r") do f
                        read(f["ForceFreeStates/FreeBoundaryStability/eigenmode_energies"])
                    end
                    @test et_read == seq_ric[i].free_boundary.et
                end
            end
        end
    finally
        set_threading!(orig_threading)
        BLAS.set_num_threads(orig_blas)
    end
end
