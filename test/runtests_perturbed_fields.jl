using Test
using TOML
using HDF5
using LinearAlgebra
using GeneralizedPerturbedEquilibrium
const GPE, PE, FT, V =
    GeneralizedPerturbedEquilibrium, GeneralizedPerturbedEquilibrium.PerturbedEquilibrium, GeneralizedPerturbedEquilibrium.ForcingTerms, GeneralizedPerturbedEquilibrium.Vacuum

write_forcing(dir) = write(joinpath(dir, "forcing.dat"), "# normalization: normal_field_T\n# Format: n  m  amplitude_real  amplitude_imag\n1  2  1e-4  0.0\n")

function perturbed_fields_run(dir, section)
    template = joinpath(@__DIR__, "test_data", "regression_solovev_ideal_example")
    foreach(name -> cp(joinpath(template, name), joinpath(dir, name)), readdir(template))
    write_forcing(dir)
    inputs = TOML.parsefile(joinpath(dir, "gpec.toml"))
    foreach(k -> delete!(inputs, k), ("Wall", "LocalStability", "Ballooning", "ErrorFields", "KineticForces"))
    inputs["ForcingTerms"] = Dict{String,Any}("forcing_data_file" => "forcing.dat", "forcing_data_format" => "ascii")
    inputs["PerturbedEquilibrium"] = Dict{String,Any}("compute_singular_coupling" => true)
    inputs["PerturbedFields"] = section
    open(io -> TOML.print(io, inputs), joinpath(dir, "gpec.toml"), "w")
    return GPE.main([dir])
end

surface_normals(c) = (c.dz_dθ ./ hypot.(c.dx_dθ, c.dz_dθ), -c.dx_dθ ./ hypot.(c.dx_dθ, c.dz_dθ), hypot.(c.dx_dθ, c.dz_dθ))
mode_proj(v, c, ms, n=1) = [sum(v .* cis.(-(m .* (2π .* (0:(length(c.x)-1)) ./ length(c.x)) .+ n .* c.ν))) / length(c.x) for m in ms]

function check_div_curl(f, R, Z; curl::Bool=true, tol::Real=1e-6, curl_tol::Real=1e-5, δ::Real=1e-5)
    n = length(R)
    H = harmonics(f, vcat(R, R .+ δ, R .- δ, R, R), vcat(Z, Z, Z, Z .+ δ, Z .- δ))
    m = H.n_modes[1]
    dR_RBR = ((R .+ δ) .* H.B_R[(n+1):2n, 1] .- (R .- δ) .* H.B_R[(2n+1):3n, 1]) ./ (2δ .* R)
    dZ_BZ = (H.B_Z[(3n+1):4n, 1] .- H.B_Z[(4n+1):5n, 1]) ./ (2δ)
    @test maximum(abs.(dR_RBR .+ dZ_BZ .- (im * m ./ R) .* H.B_ϕ[1:n, 1]) ./ (abs.(dR_RBR) .+ abs.(dZ_BZ) .+ abs.(H.B_ϕ[1:n, 1] ./ R))) < tol
    if curl
        @test ((R .+ δ) .* H.B_ϕ[(n+1):2n, 1] .- (R .- δ) .* H.B_ϕ[(2n+1):3n, 1]) ./ (2δ) ≈ -im * m .* H.B_R[1:n, 1] rtol = curl_tol
        @test (H.B_ϕ[(3n+1):4n, 1] .- H.B_ϕ[(4n+1):5n, 1]) ./ (2δ) ≈ -im * m .* H.B_Z[1:n, 1] ./ R rtol = curl_tol
        @test (H.B_R[(3n+1):4n, 1] .- H.B_R[(4n+1):5n, 1]) ./ (2δ) ≈ (H.B_Z[(n+1):2n, 1] .- H.B_Z[(2n+1):3n, 1]) ./ (2δ) rtol = curl_tol
    end
end

function check_div_3d(f, r0, p0, z0; tol::Real=1e-6, δ::Real=1e-5)
    dR = ((r0 + δ) * f([r0 + δ], [p0], [z0]).B_R[1] - (r0 - δ) * f([r0 - δ], [p0], [z0]).B_R[1]) / (2δ * r0)
    dP = (f([r0], [p0 + δ], [z0]).B_φ[1] - f([r0], [p0 - δ], [z0]).B_φ[1]) / (2δ * r0)
    dZ = (f([r0], [p0], [z0 + δ]).B_Z[1] - f([r0], [p0], [z0 - δ]).B_Z[1]) / (2δ)
    @test abs(dR + dP + dZ) / (abs(dR) + abs(dP) + abs(dZ)) < tol
end

include("h5_metadata_check.jl")
include("display_check.jl")

@testset "Perturbed fields" begin
    mktempdir() do dir
        h5open(f -> (f["R"] = [1.33, 1.45, 0.90]; f["Z"] = zeros(3)), joinpath(dir, "points.h5"), "w")
        run = perturbed_fields_run(dir,
            Dict{String,Any}("nR" => 12, "nZ" => 16, "points_file" => "points.h5", "parts" => ["plasma", "total", "equilibrium"], "singular_surfaces" => true))
        pe, ffs, resp, δB, rf = run.pe, run.ffs, run.pe.response, run.perturbed_field, run.perturbed_field.resonant
        ops = PE.perturbed_field_operators(resp)
        op, grid, pts = ops[1], field_grid(δB; nR=12, nZ=16), field_points([1.33, 1.45, 0.90], [0.0, 0.0, 0.0])

        @testset "Display and argument checks" begin
            _check_main_display(run)
            foreach(_check_display, (δB, δB.plasma, δB.equilibrium, grid, pts, rf[1]))
            @test δB isa PerturbedField && δB.plasma isa MagneticField && grid isa FieldTargets
            other_surf = MagneticField(δB.plasma.sources, V.PlasmaGeometry(op.plasma.x .+ 0.01, copy(op.plasma.z)), δB.plasma.helicity, [1], δB.plasma.mtheta, (;))
            ffs_wall = GPE.ForceFreeStates.ForceFreeStatesResult((nm === :wall_settings ? V.ConformalWall() : getfield(ffs, nm) for nm in fieldnames(typeof(ffs)))...)
            resp_wall = PE.PlasmaResponse(; ffs=ffs_wall, m_modes=resp.m_modes, n_modes=resp.n_modes)
            pe_wall = PE.PerturbedEquilibriumState(; response=resp_wall, response_b_rootarea=pe.response_b_rootarea)
            @test equilibrium_field(ffs_wall; mtheta=32) isa MagneticField
            for bad in (() -> field_grid(δB; R_range=[-1.0, 2.0], Z_range=[-1.0, 1.0]), () -> field_grid(δB; R_range=[1.0, 2.0]), () -> field_grid(δB; nR=1),
                () -> field_points([0.0], [0.0]), () -> harmonics(δB.equilibrium, [0.0], [0.0]), () -> PE.perturbed_field_operators(resp; mtheta=0),
                () -> PE.perturbed_field_operators(resp_wall), () -> perturbed_field(pe_wall), () -> resonant_fields(pe_wall),
                () -> PE.control_surface_flux(pe, :vbrzphi), () -> δB.plasma + other_surf, () -> δB.plasma + equilibrium_field(ffs; mtheta=ffs.control.mtheta_vacuum + 8),
                () -> resonant_fields(pe; rows=[3]), () -> resonant_fields(pe; rows=Int[]), () -> save_to_hdf5(joinpath(dir, "x.h5"), δB; grid, parts=[:coil]),
                () -> save_to_hdf5(joinpath(dir, "x.h5"), δB; grid, points=grid))
                @test_throws ArgumentError bad()
            end
            @test_throws DimensionMismatch δB([1.0, 2.0], [0.0], [0.0, 0.0])
            deck(pf; extra...) = GPE.perturbed_fields_from_deck(Dict{String,Any}("PerturbedFields" => Dict{String,Any}(pf), (String(k) => v for (k, v) in extra)...), dir)
            @test_throws ArgumentError deck("n_R" => 10)
            @test_throws ErrorException deck("parts" => ["coil"])
            @test_throws "HDF5 file with vectors R and Z" deck("points_file" => "forcing.dat")
            @test_throws ErrorException deck("singular_surfaces" => true; Match=Dict{String,Any}("inner_model" => "GGJ"))
            @test_throws ErrorException deck("singular_surfaces" => true; PerturbedEquilibrium=Dict{String,Any}("compute_singular_coupling" => false))
        end

        @testset "Caching, null control, regions and 3D synthesis" begin
            @test PE.perturbed_field_operators(resp) === ops && haskey(resp.field_operators, ffs.control.mtheta_vacuum)
            rmp_file = ForcingField(joinpath(dir, "forcing.dat"); format="ascii")
            @test harmonics(perturbed_field(perturbed_equilibrium(resp, 2.0 * rmp_file; verbose=false)).plasma, grid).B_R ≈ 2 .* harmonics(δB.plasma, grid).B_R rtol = 1e-10
            δB0 = perturbed_field(perturbed_equilibrium(resp, 0.0 * rmp_file; verbose=false))
            @test all(H0 -> all(iszero, H0.B_R) && all(iszero, H0.B_Z) && all(iszero, H0.B_ϕ), (harmonics(δB0.plasma, grid), harmonics(δB0.total, grid)))
            @test (δB0.equilibrium + δB0.total)(pts).B_Z == δB0.equilibrium(pts).B_Z

            shared_cache = IdDict()
            H, Ht = harmonics(δB.plasma, grid; cache=shared_cache), harmonics(δB, grid; cache=shared_cache)
            @test harmonics(δB.plasma, pts; cache=shared_cache).B_R ≈ harmonics(δB.plasma, pts).B_R
            pts_copy = copy(pts.R)
            H_before = harmonics(δB.plasma, pts_copy, pts.Z; cache=shared_cache)
            pts_copy[1] += 0.05
            H_after = harmonics(δB.plasma, pts_copy, pts.Z; cache=shared_cache)
            @test H_after.B_R ≈ harmonics(δB.plasma, pts_copy, pts.Z).B_R && !(H_after.B_R ≈ H_before.B_R)
            out = Ht.region .== 1
            @test size(H.B_R) == (12 * 16, 1) && H.n_modes == [1] && δB.coil === nothing
            @test count(out) > 0 && count(.!out) > 0 && all(iszero, H.B_R[.!out, :]) && Ht.B_R[out, :] == H.B_R[out, :] && !any(iszero, Ht.B_R[.!out, 1])
            @test PE.control_surface_flux(pe, :plasma) ≈ PE.control_surface_flux(pe, :surface_total) .- PE.control_surface_flux(pe, :surface_external)
            check_div_curl(δB.plasma, [1.45, 1.52], [0.05, -0.18])

            h, φ = δB.plasma.helicity, [0.0, 0.7, 2.1]
            Hp, B, G = harmonics(δB, pts), δB(pts.R, φ, pts.Z), δB(field_grid(grid.axes...; φ))
            @test B.B_R ≈ real.(Hp.B_R[:, 1] .* cis.(h .* φ)) && B.B_φ ≈ -h .* real.(Hp.B_ϕ[:, 1] .* cis.(h .* φ)) && Hp.region == [1, 1, 0]
            @test size(G.B_Z) == (12, 3, 16) && vec(G.B_Z[:, 2, :]) ≈ δB(grid.R, fill(φ[2], length(grid.R)), grid.Z).B_Z
            @test size(δB(field_grid(δB; nR=4, nZ=5, φ=0.7)).B_Z) == (4, 1, 5)
            check_div_3d(δB, 1.48, 0.4, 0.1; tol=1e-6)
            check_div_3d(δB, 1.12, 0.4, 0.08; tol=3e-3)
        end

        @testset "Equilibrium field and signed orientation" begin
            eq, p = ffs.equil, ffs.equil.params
            ψθ = vec([(ψ, θ) for ψ in (0.1, 0.5, 0.9), θ in (0.0, 0.25, 0.6)])
            x = [PE._rz(eq, q...) for q in ψθ]
            H0 = harmonics(δB.equilibrium, first.(x), last.(x))
            ref = map(ψθ) do q
                g = GPE.Equilibrium.rzphi_primitives(eq, q...)
                (; rfac, r, jac) = GPE.Equilibrium.metric_from_primitives(eq.ro, q[2], g)
                s, c = sincos(2π * (q[2] + g.deta))
                v21, v22 = g.r2_y / (2rfac), (1 + g.deta_y) * 2π * rfac
                -p.ip_sign .* ((c * v21 - s * v22) * 2π * eq.psio / jac, (s * v21 + c * v22) * 2π * eq.psio / jac, eq.profiles.F_spline(q[1]) / (2π * r))
            end
            Bmax = maximum(k -> hypot(ref[k]...), eachindex(ref))
            @test all(==(0), H0.region) && all(maximum(abs, real.(X[:, 1]) .- getindex.(ref, j)) < 1e-3 * Bmax for (j, X) in enumerate((H0.B_R, H0.B_Z, H0.B_ϕ)))
            check_div_curl(δB.equilibrium, [eq.ro + 0.15], [eq.zo + 0.1]; curl=false, tol=1e-8)
            Hg = harmonics(δB.equilibrium, grid)
            out = findall(==(1), Hg.region)
            @test real.(Hg.B_ϕ[out, 1]) .* grid.R[out] ≈ fill(-p.ip_sign * eq.flux_map.F_edge, length(out))
            @test harmonics(δB.equilibrium + δB.total, pts).n_modes == [0, 1]
            @test all(isfinite, harmonics(δB.equilibrium, [eq.flux_map.R[1] - 0.01], [eq.zo]).B_Z)

            # DirectIngest EFIT orientation checks (bt_sign = -1, ip_sign = ±1) without extra PDE solves
            gfile = joinpath(@__DIR__, "..", "examples", "DIIID-like_ideal_example", "TkMkr_D3Dlike_Hmode.geqdsk")
            eq_d3d = GPE.Equilibrium.PlasmaEquilibrium(
                GPE.Equilibrium.EquilibriumConfig(; eq_filename=gfile, eq_type="efit", grid_type="core_edge_packed", psilow=0.01, psihigh=0.95, mpsi=8, mtheta=32))
            B_d3d = equilibrium_field(eq_d3d; mtheta=32)([eq_d3d.ro + 0.2], [0.0], [eq_d3d.zo])
            @test eq_d3d.params.ip_sign == 1 && eq_d3d.params.bt_sign == -1 && sign(B_d3d.B_φ[1]) == -1 && sign(B_d3d.B_Z[1]) == -1
            B_off = equilibrium_field(eq_d3d; mtheta=32)([eq_d3d.flux_map.R[end] + 0.01], [0.0], [eq_d3d.zo])
            @test all(isnan, (B_off.B_R[1], B_off.B_φ[1], B_off.B_Z[1]))
            neg_gfile = joinpath(dir, "neg_ip.geqdsk")
            write(neg_gfile, replace(read(gfile, String), " 1.150000120E+06" => "-1.150000120E+06"; count=1))
            eq_neg = GPE.Equilibrium.PlasmaEquilibrium(
                GPE.Equilibrium.EquilibriumConfig(; eq_filename=neg_gfile, eq_type="efit", grid_type="core_edge_packed", psilow=0.01, psihigh=0.95, mpsi=8, mtheta=32))
            B_neg = equilibrium_field(eq_neg; mtheta=32)([eq_neg.ro + 0.2], [0.0], [eq_neg.zo])
            @test eq_neg.params.ip_sign == -1 && sign(B_neg.B_φ[1]) == -1 && sign(B_neg.B_Z[1]) == 1
            eq_inv = GPE.Equilibrium.PlasmaEquilibrium(GPE.Equilibrium.LargeAspectRatioConfig(; ma=16, mtheta=32); grid_type="core_edge_packed", mpsi=8, mtheta=32)
            @test_throws ArgumentError harmonics(equilibrium_field(eq_inv; mtheta=32), pts)
        end

        panes(name, Z, I) =
            Dict{String,Any}("name" => name, "source" => "window_pane", "n_coils" => 6, "rz_corners" => [[1.5, Z[1]], [1.5, Z[2]]], "gap_fraction" => 0.15, "currents" => I)
        coils = [panes("upper", (0.05, 0.45), [1000.0, 500, -500, -1000, -500, 500]), panes("lower", (-0.45, -0.05), [1000.0, 0, -1000, -1000, 0, 1000])]
        field = ForcingField(coils; mtheta_coil=64, nzeta_coil=32)
        pe_c = perturbed_equilibrium(resp, field; verbose=false)
        δC = perturbed_field(pe_c)

        @testset "Coil, interior inversion and boundary continuity" begin
            coil_cache = IdDict()
            Hc, Hp, Ht = (harmonics(f, grid; cache=coil_cache) for f in (δC.coil, δC.plasma, δC.total))
            out = Hc.region .== 1
            @test all(getfield(Ht, k)[out, 1] ≈ getfield(Hp, k)[out, 1] .+ getfield(Hc, k)[out, 1] for k in (:B_R, :B_Z, :B_ϕ))
            @test PE.control_surface_flux(pe_c, :surface_external)[:, 1] ≈ [m.amplitude for m in pe_c.forcing_modes] rtol = 1e-12

            eq, c = ffs.equil, op.plasma
            ψθ = vec([(ψ, θ) for ψ in (0.05, 0.4, 0.9), θ in (0.0, 0.3, 0.77)])
            x = [PE._rz(eq, q...) for q in ψθ]
            fc = PE._flux_coordinates(pe_c, first.(x), last.(x))
            @test maximum(abs, fc.psi .- first.(ψθ)) < 1e-10 && maximum(abs, fc.theta .- last.(ψθ)) < 1e-10 && maximum(fc.residual) < 1e-12

            nR, nZ, h = surface_normals(c)
            @test_logs (:warn, r"off the equilibrium map") PE._flux_coordinates(pe_c, [c.x[1] + 0.01nR[1]], [c.z[1] + 0.01nZ[1]])
            ax_R, ax_Z = [eq.ro, eq.ro + 1e-4, PE._rz(eq, pe_c.psi_grid[1], 0.0)[1]], [eq.zo, eq.zo, PE._rz(eq, pe_c.psi_grid[1], 0.0)[2]]
            @test_logs PE._flux_coordinates(pe_c, ax_R, ax_Z)
            H_ax = harmonics(δC.total, ax_R, ax_Z)
            B_ax = [hypot(abs(H_ax.B_R[k, 1]), abs(H_ax.B_Z[k, 1]), abs(H_ax.B_ϕ[k, 1])) for k in 1:3]
            @test all(isfinite, B_ax) && isapprox(B_ax[2], B_ax[3]; rtol=1e-2)

            Rs, Zs = vcat(c.x .- 1e-7 .* nR, c.x .+ 1e-7 .* nR), vcat(c.z .- 1e-7 .* nZ, c.z .+ 1e-7 .* nZ)
            edge_cache = IdDict()
            Hs, Hcs = harmonics(δC.total, Rs, Zs; cache=edge_cache), harmonics(δC.coil, Rs, Zs; cache=edge_cache)
            M, b_n = length(c.x), pe_c.b_n_modes[end, 1:ffs.mpert]
            Bn(X, k) = X.B_R[k, 1] .* nR .+ X.B_Z[k, 1] .* nZ
            Φ(X, k) = op.flux_basis \ (c.x .* h .* Bn(X, k))
            Φ_resp, Φ_x = PE.control_surface_flux(pe_c, :surface_total)[:, 1], PE.control_surface_flux(pe_c, :surface_external)[:, 1]
            @test norm(mode_proj(Bn(Hs, 1:M), c, ffs.mlow:ffs.mhigh) .- b_n) / norm(b_n) < 1e-4
            @test norm((Φ(Hs, (M+1):2M) .- Φ(Hs, 1:M)) .- (Φ(Hcs, (M+1):2M) .- Φ_x)) / norm(Φ_resp) < 1e-3

            pts_in = [PE._rz(eq, ψ, t) for (ψ, t) in ((0.35, 0.1), (0.55, 0.37), (0.72, 0.81))]
            check_div_curl(δC.total, first.(pts_in), last.(pts_in); curl=false, tol=3e-3)
            pe_reg = perturbed_equilibrium(resp, ForcingField(pe.forcing_modes); regularization_width=0.05, verbose=false)
            pts_q2 = [PE._rz(eq, resp.rational_psi[1] + 2e-3, t) for t in (0:7) ./ 8]
            check_div_curl(perturbed_field(pe_reg).total, first.(pts_q2), last.(pts_q2); curl=false, tol=2e-3)
        end

        check_sheet_jumps = function (sheet, mrange, m, n, I)
            μ₀, c = 4π * 1e-7, sheet.surface
            nR, nZ, h = surface_normals(c)
            Rs, Zs = vcat(c.x .+ 1e-7 .* nR, c.x .- 1e-7 .* nR), vcat(c.z .+ 1e-7 .* nZ, c.z .- 1e-7 .* nZ)
            H, M = harmonics(sheet, Rs, Zs), length(c.x)
            Bn = H.B_R[:, 1] .* vcat(nR, nR) .+ H.B_Z[:, 1] .* vcat(nZ, nZ)
            @test maximum(abs, Bn[1:M] .- Bn[(M+1):end]) / maximum(abs, Bn) < 1e-5
            θ, ks = 2π .* (0:(M-1)) ./ M, (-M÷2+1):(M÷2-1)
            dν = real.([sum((sum(c.ν .* cis.(-k .* θ)) / M) * im * k * cis(k * t) for k in ks) for t in θ])
            Bt_jump = (H.B_R[1:M, 1] .- H.B_R[(M+1):end, 1]) .* (-nZ) .+ (H.B_Z[1:M, 1] .- H.B_Z[(M+1):end, 1]) .* nR
            Bp_jump = (H.B_ϕ[1:M, 1] .- H.B_ϕ[(M+1):end, 1]) .* c.x
            proj_Bθ, proj_Bp = mode_proj(h .* Bt_jump .+ dν .* Bp_jump, c, mrange, n), mode_proj(Bp_jump, c, mrange, n)
            @test proj_Bθ[m-first(mrange)+1] ≈ im * m * μ₀ * I / (2π * n) rtol = 5e-4
            @test proj_Bp[m-first(mrange)+1] ≈ -im * μ₀ * I / (2π) rtol = 5e-4
            @test maximum(abs, proj_Bp[mrange.!=m]) / abs(proj_Bp[m-first(mrange)+1]) < 1e-3
        end

        @testset "Multi-n modes and summed coil sources" begin
            hoop(name) = [Dict{String,Any}("name" => name, "source" => "pf_hoop", "radius" => 1.5, "height" => 0.2, "currents" => [1e3], "tiltx" => [4.0])]
            rmp_t, rmp_t2 = ForcingField(hoop("hoop1"); mtheta_coil=64, nzeta_coil=32), ForcingField(hoop("hoop2"); mtheta_coil=64, nzeta_coil=32)
            ffs_mn = solve(ForceBalanceProblem(ffs.equil; nn=1:2, mtheta_vacuum=32, delta_mlow=0, delta_mhigh=0, vac_flag=true), Forward())
            resp_mn = plasma_response(ffs_mn; compute_singular_coupling=true)
            pe_single, pe_sum = perturbed_equilibrium(resp_mn, rmp_t; verbose=false), perturbed_equilibrium(resp_mn, 0.5 * rmp_t + 0.5 * rmp_t2; verbose=false)
            δ_mn, δ_sum = perturbed_field(pe_single), perturbed_field(pe_sum)
            @test harmonics(δ_sum.coil, pts).B_R ≈ harmonics(δ_mn.coil, pts).B_R rtol = 1e-12
            @test δ_sum(pts.R, [0.4, 0.4, 0.4], pts.Z).B_Z ≈ δ_mn(pts.R, [0.4, 0.4, 0.4], pts.Z).B_Z rtol = 1e-12
            fc_mn = PE._flux_coordinates(pe_single, [pts.R[3]], [pts.Z[3]])
            @test PE._interior_fields(pe_single, fc_mn, [2])[1].B_R ≈ PE._interior_fields(pe_single, fc_mn, [1, 2])[2].B_R rtol = 1e-12

            row_n2 = argmax(r -> resp_mn.rational_n[r] == 2 ? abs(pe_single.resonant_current[r]) : -Inf, eachindex(pe_single.resonant_current))
            m2, n2, ψ2, I2 = resp_mn.rational_m_res[row_n2], resp_mn.rational_n[row_n2], resp_mn.rational_psi[row_n2], pe_single.resonant_current[row_n2]
            @test n2 == 2 && abs(I2) > 0
            rf2 = only(resonant_fields(pe_single; rows=[row_n2], mtheta=128))
            L2_ref = PE.calc_surface_inductance(ffs_mn.equil, ψ2, 128, ffs_mn.mlow:ffs_mn.mhigh, 2)
            @test PE._surface_source(rf2).flux[:, 1] ≈ L2_ref[:, m2-ffs_mn.mlow+1] .* (-I2 / (2π * 2)) rtol = 1e-12
            check_sheet_jumps(rf2, ffs_mn.mlow:ffs_mn.mhigh, m2, 2, I2)

            sum_h5 = joinpath(dir, "summed_coil.h5")
            foreach(x -> save_to_hdf5(sum_h5, x), (ffs_mn, pe_sum, δ_sum))
            h5open(f -> (@test haskey(f["PerturbedFields"], "Plasma") && !haskey(f["PerturbedFields"], "Coil")), sum_h5)
        end

        @testset "Resonant current sheets" begin
            @test resp.rational_m_res == [2, 3] && [s.label.m for s in rf] == [2, 3] && [s.label.current for s in rf] == pe.resonant_current
            @test harmonics(resonant_fields(pe; rows=[1])[1], pts).B_R ≈ harmonics(rf[1], pts).B_R rtol = 1e-12
            L_ref = PE.calc_surface_inductance(ffs.equil, resp.rational_psi[1], ffs.control.mtheta_vacuum, ffs.mlow:ffs.mhigh, 1)
            @test PE._surface_source(rf[1]).flux[:, 1] ≈ L_ref[:, resp.rational_m_res[1]-ffs.mlow+1] .* (-pe.resonant_current[1] / 2π) rtol = 1e-12

            for row in 1:2
                check_sheet_jumps(rf[row], ffs.mlow:ffs.mhigh, resp.rational_m_res[row], resp.rational_n[row], pe.resonant_current[row])
            end
        end

        @testset "HDF5 metadata, operator reload and deck replay" begin
            coil_h5 = joinpath(dir, "coil_fields.h5")
            save_to_hdf5(coil_h5, δC; grid, points=pts)
            h5open(h5 -> (@test isempty(_collect_metadata_violations(h5["PerturbedFields"])) && keys(h5["PerturbedFields"]) ⊇ ["Plasma", "Coil", "Total", "Points", "Operator"]),
                coil_h5)

            gpec_h5 = joinpath(dir, "gpec.h5")
            h5open(gpec_h5, "r") do h5
                @test isempty(_collect_metadata_violations(h5)) && haskey(h5, "Info/Runtimes/perturbed_fields")
                @test haskey(h5, "Input/RawInputs/PerturbedFields/R") && haskey(h5, "Input/RawInputs/PerturbedFields/Z")
                g = h5["PerturbedFields"]
                @test read(g["Equilibrium/B_phi"]) isa Matrix{Float64} && size(read(g["Singular/B_Z"])) == (12, 16, 2)
                @test δB.plasma.helicity == 1 && ffs.equil.params.bt_sign == 1 && all(>(0), read(g["Equilibrium/B_phi"]))
                Hf = harmonics(read_perturbed_field(gpec_h5), read(g["Points/R"]), read(g["Points/Z"]))
                @test isapprox(Hf.B_R, read(g["Points/Plasma/B_R"]); rtol=1e-12) && Hf.region == [1, 1, 0]
                @test isapprox(read(g["Points/Plasma/B_phi"]), (-δB.plasma.helicity) .* Hf.B_ϕ; rtol=1e-12)
                @test isapprox(read(g["Singular/Points/B_phi"])[:, 1], (-δB.plasma.helicity) .* harmonics(rf[1], pts).B_ϕ[:, 1]; rtol=1e-12)
            end
            rm(joinpath(dir, "points.h5"))
            replay = GPE.main([gpec_h5, "--output-dir", joinpath(dir, "replay")])
            @test harmonics(replay.perturbed_field.plasma, pts).B_R ≈ harmonics(δB.plasma, pts).B_R
            @test harmonics(replay.perturbed_field.resonant[2], grid).B_R ≈ harmonics(rf[2], grid).B_R
            @test h5open(f -> read(f["PerturbedFields/Total/B_R"]), joinpath(dir, "replay", "gpec_rerun.h5")) ≈ h5open(f -> read(f["PerturbedFields/Total/B_R"]), gpec_h5)

            save_to_hdf5(gpec_h5, δB; grid, parts=[:plasma])
            h5open(
                f -> (@test !haskey(f["PerturbedFields"], "Points") && !haskey(f, "Input/RawInputs/PerturbedFields") &&
                            !occursin("points_file", read(f["Input/gpec_toml_raw"]))), gpec_h5)
        end
    end
end
