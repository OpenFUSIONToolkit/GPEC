using Test
using TOML
using Printf
using FastInterpolations: cubic_interp, CubicFit, LinearBinarySearch, Series, ExtendExtrap

@testset "Sing Tests" begin

    # minimal helpers

    function read_complex_fortran(fname)
        lines = readlines(fname)

        # Parse all numbers into a flat vector
        vals = Float64[]
        for line in lines
            isempty(strip(line)) && continue
            for x in split(line)
                push!(vals, parse(Float64, replace(x, 'D' => 'E')))
            end
        end

        m = Int(vals[1])
        n = Int(vals[2])

        entries = vals[3:end]
        mat = reshape([complex(entries[2k-1], entries[2k]) for k in 1:(m*n)], m, n)

        return transpose(mat)
    end

    function extract_value(filename::String, item::String)
        for line in eachline(filename)
            parts = split(line, '=')
            if length(parts) >= 2 && strip(parts[1]) == item
                val = strip(parts[2])
                return parse(Float64, replace(val, 'D' => 'E'))
            end
        end
        return NaN
    end

    function read_solutions_3d(fname::String)
        lines = readlines(fname)
        blocks = Vector{Vector{Vector{Float64}}}()
        current = Vector{Vector{Float64}}()
        for s in lines
            t = strip(s)
            isempty(t) && continue
            if occursin("Solution index", t)
                if !isempty(current)
                    push!(blocks, current)
                    current = Vector{Vector{Float64}}()
                end
                continue
            end
            if occursin("=", t)
                continue
            end
            vals = [parse(Float64, replace(x, 'D' => 'E')) for x in split(t)]
            push!(current, vals)
        end
        if !isempty(current)
            push!(blocks, current)
        end
        mpert = length(blocks[1])
        nsol = length(blocks)
        result = Array{ComplexF64}(undef, mpert, nsol, 2)
        for (j, block) in enumerate(blocks), (i, row) in enumerate(block)
            result[i, j, 1] = complex(row[2], row[3])
            result[i, j, 2] = complex(row[4], row[5])
        end
        return result
    end

    function copyForSplines(prev_mat, num_range)
        mmat = zeros(ComplexF64, length(num_range), size(prev_mat, 1) * size(prev_mat, 2))
        for i in 1:length(num_range)
            mmat[i, :] .= vec(prev_mat)
        end
        return mmat
    end

    function load_equilibrium_from_gpec(gpec_path::String)
        inputs = TOML.parsefile(gpec_path)
        eq_config = GeneralizedPerturbedEquilibrium.equilibrium_config(inputs, dirname(gpec_path))
        addl = GeneralizedPerturbedEquilibrium.analytic_config(inputs)
        return GeneralizedPerturbedEquilibrium.Equilibrium.PlasmaEquilibrium(eq_config, addl)
    end

    @testset "sing_der" begin

        equil = load_equilibrium_from_gpec(joinpath(@__DIR__, "test_data", "regression_solovev_ideal_example", "gpec.toml"))
        # default single toroidal mode used in test data; matches intr.nlow set below
        ctrl = GeneralizedPerturbedEquilibrium.ForceFreeStates.ForceFreeStatesControl(; nn_low=1, algorithm=GeneralizedPerturbedEquilibrium.Forward())
        intr = GeneralizedPerturbedEquilibrium.ForceFreeStates.ForceFreeStatesInternal()
        intr.numpert_total = 32 # replacing mpert (we set equal to 32). This is the same as msol
        # set mode ranges so sing_der can form singfac_vec consistently
        intr.mpert = intr.numpert_total
        intr.mlow = -12
        intr.mhigh = intr.mlow + intr.mpert - 1
        # default single toroidal mode used in test data
        intr.nlow = 1
        intr.nhigh = 1
        intr.npert = intr.nhigh - intr.nlow + 1
        odet = GeneralizedPerturbedEquilibrium.ForceFreeStates.OdeState(; numpert_total=intr.numpert_total,
            numsteps_init=ctrl.algorithm.numsteps_init, numunorms_init=ctrl.algorithm.numunorms_init, msing=intr.msing)

        psifac_dummy = collect(range(0, 1, 10))
        points = length(psifac_dummy)
        amat = read_complex_fortran(joinpath(@__DIR__, "test_data/sing_der_testing/mat_dat/amat.dat"))
        amats = copyForSplines(amat, psifac_dummy)
        bmat = read_complex_fortran(joinpath(@__DIR__, "test_data/sing_der_testing/mat_dat/bmat.dat"))
        bmats = copyForSplines(bmat, psifac_dummy)
        cmat = read_complex_fortran(joinpath(@__DIR__, "test_data/sing_der_testing/mat_dat/cmat.dat"))
        cmats = copyForSplines(cmat, psifac_dummy)

        fmat = read_complex_fortran(joinpath(@__DIR__, "test_data/sing_der_testing/mat_dat/fmat.dat"))
        fmat .= cholesky(Hermitian(fmat)).L
        fmats = copyForSplines(fmat, psifac_dummy)
        kmat = read_complex_fortran(joinpath(@__DIR__, "test_data/sing_der_testing/mat_dat/kmat.dat"))
        kmats = copyForSplines(kmat, psifac_dummy)
        gmat = read_complex_fortran(joinpath(@__DIR__, "test_data/sing_der_testing/mat_dat/gmat.dat"))
        gmats = copyForSplines(gmat, psifac_dummy)

        umat_p1 = read_complex_fortran(joinpath(@__DIR__, "test_data/sing_der_testing/mat_dat/umat_p1.dat"))
        umat_p2 = read_complex_fortran(joinpath(@__DIR__, "test_data/sing_der_testing/mat_dat/umat_p2.dat"))
        odet.psifac = extract_value(joinpath(@__DIR__, "test_data/sing_der_testing/mat_dat/sing_der_output_normal.dat"), "psifac")
        odet.u[:, :, 1] .= umat_p1
        odet.u[:, :, 2] .= umat_p2

        itp_opts = (; extrap=ExtendExtrap())
        # Only the six matrices sing_der! reads are physical here; the rest are unused placeholders.
        unused = cubic_interp(psifac_dummy, Series(zeros(ComplexF64, points, intr.numpert_total^2)); itp_opts...)
        ideal = GeneralizedPerturbedEquilibrium.ForceFreeStates.IdealMatrices(;
            A_spline=cubic_interp(psifac_dummy, Series(reshape(amats, points, :)); itp_opts...),
            B_spline=cubic_interp(psifac_dummy, Series(reshape(bmats, points, :)); itp_opts...),
            C_spline=cubic_interp(psifac_dummy, Series(reshape(cmats, points, :)); itp_opts...),
            F_spline_lower=cubic_interp(psifac_dummy, Series(reshape(fmats, points, :)); itp_opts...),
            K_spline=cubic_interp(psifac_dummy, Series(reshape(kmats, points, :)); itp_opts...),
            G_spline=cubic_interp(psifac_dummy, Series(reshape(gmats, points, :)); itp_opts...),
            D_spline_prim=unused, E_spline_prim=unused, H_spline=unused, F_spline_prim=unused,
            F_spline_gal=unused, J_spline=unused)
        mats = GeneralizedPerturbedEquilibrium.ForceFreeStates.MatrixSplines(; ideal)

        du = zeros(ComplexF64, intr.numpert_total, intr.numpert_total, 2)
        chunk = GeneralizedPerturbedEquilibrium.ForceFreeStates.IntegrationChunk(; psi_start=odet.psifac, psi_end=odet.psifac, needs_crossing=false)
        params = (ctrl, equil, mats, intr, odet, chunk)
        GeneralizedPerturbedEquilibrium.ForceFreeStates.sing_der!(du, odet.u, params, odet.psifac)

        du_fortran = read_solutions_3d(joinpath(@__DIR__, "test_data/sing_der_testing/mat_dat/sing_der_output_du.dat"))

        for sol_idx in 1:size(du_fortran, 2)
            @test isapprox(du[:, sol_idx, 1], du_fortran[:, sol_idx, 1]; rtol=1e-2)
            @test isapprox(du[:, sol_idx, 2], du_fortran[:, sol_idx, 2]; rtol=1e-2)
        end
    end

    @testset "sing_find" begin
        equil = load_equilibrium_from_gpec(joinpath(@__DIR__, "test_data", "regression_solovev_ideal_example", "gpec.toml"))
        intr = GeneralizedPerturbedEquilibrium.ForceFreeStates.ForceFreeStatesInternal()
        intr.nlow = 1
        intr.nhigh = 1
        intr.npert = 1
        intr.msing = 0
        intr.sing = GeneralizedPerturbedEquilibrium.ForceFreeStates.SingType[]
        GeneralizedPerturbedEquilibrium.ForceFreeStates.sing_find!(intr, equil)
        @test intr.msing > 0
        @test length(intr.sing) == intr.msing
        for s in intr.sing
            @test isfinite(s.psifac)
            @test s.q >= equil.params.qmin - 1e-8 && s.q <= equil.params.qmax + 1e-8
        end
    end

    @testset "q extrema of a quadratic profile and flat segments" begin
        FFS = GeneralizedPerturbedEquilibrium.ForceFreeStates
        equil = load_equilibrium_from_gpec(joinpath(@__DIR__, "test_data", "regression_solovev_ideal_example", "gpec.toml"))
        # On a uniform grid a quadratic q is fit exactly, so most cells have q‴ = 0; put the minimum on a knot.
        xs = collect(range(0.0, 1.0; length=129))
        ψmin = xs[52]
        q_quad = @. 1.8 + 3 * (xs - ψmin)^2
        equil.profiles = GeneralizedPerturbedEquilibrium.Equilibrium.ProfileSplines(xs, ones(129), zeros(129), ones(129), q_quad)
        GeneralizedPerturbedEquilibrium.Equilibrium.equilibrium_qfind!(equil)
        @test equil.params.qmin ≈ 1.8 atol = 1e-10
        @test any(ψ -> isapprox(ψ, ψmin; atol=1e-10), equil.params.qextrema_psi)
        @test count(s -> s.m == 2, FFS._find_rational_surfaces(equil, 1, 1)) == 2
        # Two extrema at the same rational q bound no isolated crossing, and the search must still end.
        equil.params.qextrema_psi = [xs[1], xs[end]]
        equil.params.qextrema_q = [2.0, 2.0]
        equil.params.mextrema = 2
        @test isempty(FFS._find_rational_surfaces(equil, 1, 1))
    end

    @testset "a rational at the first grid node is found and the start moved off it" begin
        FFS = GeneralizedPerturbedEquilibrium.ForceFreeStates
        equil = load_equilibrium_from_gpec(joinpath(@__DIR__, "test_data", "regression_solovev_ideal_example", "gpec.toml"))
        pr = equil.profiles
        q_lin = @. 1.5 + 0.4 * (pr.xs - pr.xs[1]) / (pr.xs[end] - pr.xs[1])
        equil.profiles = GeneralizedPerturbedEquilibrium.Equilibrium.ProfileSplines(pr.xs, pr.F_spline.y, pr.P_spline.y, pr.dVdpsi_spline.y, q_lin)
        GeneralizedPerturbedEquilibrium.Equilibrium.equilibrium_qfind!(equil)
        @test [(s.m, s.n) for s in FFS._find_rational_surfaces(equil, 2, 2)] == [(3, 2)]

        intr = FFS.ForceFreeStatesInternal(; nlow=2, nhigh=2, npert=1, psilim=1.0)
        FFS.sing_find!(intr, equil)
        @test intr.msing == 1 && intr.sing[1].psifac ≈ pr.xs[1]
        # A kinetic run leaves the start on the ideal rational; it is checked against the kinetic surfaces once found
        kctrl = FFS.ForceFreeStatesControl(; qlow=1.5, singfac_min=1e-4, kinetic=FFS.TestKineticMatrices(; scale=1.0))
        @test (@test_logs FFS.sing_min!(intr, kctrl, equil)) == pr.xs[1]
        ctrl = FFS.ForceFreeStatesControl(; qlow=1.5, singfac_min=1e-4)
        @test_logs (:warn, r"lands on the q=1.5000 rational surface") match_mode = :any FFS.sing_min!(intr, ctrl, equil)
        @test intr.psilow ≈ pr.xs[1] + 1e-4 / abs(2 * intr.sing[1].q1)
        FFS.remove_singular_surfs!(intr; psimin=intr.psilow)
        @test intr.msing == 0
    end

    @testset "sing_find reverse shear" begin
        FFS = GeneralizedPerturbedEquilibrium.ForceFreeStates
        equil = load_equilibrium_from_gpec(joinpath(@__DIR__, "test_data", "regression_solovev_ideal_example", "gpec.toml"))
        # Swap in a synthetic reverse-shear q (q_min = 1.8 at ψ = 0.4) so q = 2 is crossed twice.
        # sing_find! reads only q, so F, P and geometry are left inconsistent with it.
        pr = equil.profiles
        q_rs = @. 1.8 + 3 * (pr.xs - 0.4)^2
        equil.profiles = GeneralizedPerturbedEquilibrium.Equilibrium.ProfileSplines(pr.xs, pr.F_spline.y, pr.P_spline.y, pr.dVdpsi_spline.y, q_rs)
        GeneralizedPerturbedEquilibrium.Equilibrium.equilibrium_qfind!(equil)

        intr = FFS.ForceFreeStatesInternal()
        intr.nlow = 1
        intr.nhigh = 2
        intr.msing = 0
        intr.sing = FFS.SingType[]
        FFS.sing_find!(intr, equil)

        q2 = filter(s -> isapprox(s.q, 2.0; atol=1e-8), intr.sing)
        psi_q2 = 0.4 .+ [-1, 1] .* sqrt(0.2 / 3)
        @test length(q2) == 2
        @test isapprox([s.psifac for s in q2], psi_q2; atol=1e-6)
        @test q2[1].q1 < 0 < q2[2].q1
        # (2,1) and (4,2) still merge onto each crossing.
        @test all(s -> sort(s.m) == [2, 4] && sort(s.n) == [1, 2], q2)
        @test length(intr.sing) == intr.msing

        nodes = FFS.rational_psi_nodes(equil; nlow=1, nhigh=2)
        @test count(p -> any(isapprox.(p, psi_q2; atol=1e-6)), nodes) == 2
        @test length(nodes) == intr.msing

        # qlow sets one lower bound, the outermost crossing of q = qlow, for every q_min < qlow: a qlow between q_min and q0
        # excludes the reversed-shear ring and the core inside it, and the surfaces there are dropped by ψ.
        q0 = equil.profiles.q_spline.y[1]
        @test equil.params.qmin < 2.1 < q0
        @test FFS.qlow_start_psi(1.5, equil) == equil.profiles.xs[1]
        @test isapprox(FFS.qlow_start_psi(2.1, equil), 0.4 + sqrt(0.3 / 3); atol=1e-6)
        @test isapprox(FFS.qlow_start_psi(q0 + 0.1, equil), 0.4 + sqrt((q0 + 0.1 - 1.8) / 3); atol=1e-6)
        intr_min = FFS.ForceFreeStatesInternal()
        FFS.sing_min!(intr_min, FFS.ForceFreeStatesControl(; qlow=2.1), equil)
        intr.psilim = 1.0
        FFS.remove_singular_surfs!(intr; psimin=intr_min.psilow)
        @test intr.msing > 0 && all(s -> s.psifac >= intr_min.psilow, intr.sing)
        @test !any(s -> isapprox(s.q, 2.0; atol=1e-8), intr.sing)

        # A qhigh below the axis value is crossed on both legs; the domain ends on the outer one.
        intr_lim = FFS.ForceFreeStatesInternal()
        FFS.sing_lim!(intr_lim, FFS.ForceFreeStatesControl(; qhigh=2.0, truncate_at_rational_offset=false), equil)
        @test isapprox(intr_lim.psilim, psi_q2[2]; atol=1e-6)
    end

    # ---------------------------------
    # sing_lim
    # ---------------------------------
    @testset "sing_lim" begin
        equil = load_equilibrium_from_gpec(joinpath(@__DIR__, "test_data", "regression_solovev_ideal_example", "gpec.toml"))
        ctrl = GeneralizedPerturbedEquilibrium.ForceFreeStates.ForceFreeStatesControl(; qhigh=equil.params.qmax, truncate_at_rational_offset=false)
        intr = GeneralizedPerturbedEquilibrium.ForceFreeStates.ForceFreeStatesInternal()
        GeneralizedPerturbedEquilibrium.ForceFreeStates.sing_lim!(intr, ctrl, equil)
        @test isapprox(intr.qlim, equil.params.qmax; atol=1e-12)
        @test isapprox(intr.psilim, equil.params.psihigh_resolved; atol=1e-12)

        ctrl =
            GeneralizedPerturbedEquilibrium.ForceFreeStates.ForceFreeStatesControl(; qhigh=max(equil.params.qmin + 0.1, equil.params.qmax - 0.5), truncate_at_rational_offset=false)
        GeneralizedPerturbedEquilibrium.ForceFreeStates.sing_lim!(intr, ctrl, equil)
        @test intr.qlim < equil.params.qmax + 1e-12
        @test intr.psilim <= equil.params.psihigh_resolved
        q_at_psilim = equil.profiles.q_spline(intr.psilim)
        @test isapprox(q_at_psilim, intr.qlim; atol=1e-6)
        # q peaking inside the domain: a qhigh above qmax ends the domain at psihigh, with the q found there.
        pr = equil.profiles
        q_peak = @. 2 + 3 * pr.xs - 2 * pr.xs^2
        equil_peak = deepcopy(equil)
        equil_peak.profiles = GeneralizedPerturbedEquilibrium.Equilibrium.ProfileSplines(pr.xs, pr.F_spline.y, pr.P_spline.y, pr.dVdpsi_spline.y, q_peak)
        GeneralizedPerturbedEquilibrium.Equilibrium.equilibrium_qfind!(equil_peak)
        @test equil_peak.params.qmax > equil_peak.profiles.q_spline(equil_peak.params.psihigh_resolved) + 0.01
        intr_peak = GeneralizedPerturbedEquilibrium.ForceFreeStates.ForceFreeStatesInternal()
        GeneralizedPerturbedEquilibrium.ForceFreeStates.sing_lim!(intr_peak,
            GeneralizedPerturbedEquilibrium.ForceFreeStates.ForceFreeStatesControl(; qhigh=10.0, truncate_at_rational_offset=false), equil_peak)
        @test intr_peak.psilim == equil_peak.params.psihigh_resolved
        @test isapprox(intr_peak.qlim, equil_peak.profiles.q_spline(intr_peak.psilim); atol=1e-12)
        ctrl_dmlim = GeneralizedPerturbedEquilibrium.ForceFreeStates.ForceFreeStatesControl(; qhigh=equil.params.qmax, truncate_at_rational_offset=true)
        intr_unresolved = GeneralizedPerturbedEquilibrium.ForceFreeStates.ForceFreeStatesInternal()
        @test_throws ErrorException GeneralizedPerturbedEquilibrium.ForceFreeStates.sing_lim!(intr_unresolved, ctrl_dmlim, equil)
    end

end
