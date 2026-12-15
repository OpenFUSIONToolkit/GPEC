using Test
using TOML
using HDF5
using LinearAlgebra
using GeneralizedPerturbedEquilibrium
const GPE, PE, FT, V =
    GeneralizedPerturbedEquilibrium, GeneralizedPerturbedEquilibrium.PerturbedEquilibrium, GeneralizedPerturbedEquilibrium.ForcingTerms, GeneralizedPerturbedEquilibrium.Vacuum

# Single-mode forcing matching the Fortran references: n = 1, m = 2, 1e-4 T
write_forcing(dir) = write(joinpath(dir, "forcing.dat"), "# normalization: normal_field_T\n# Format: n  m  amplitude_real  amplitude_imag\n1  2  1e-4  0.0\n")

# Stage a no-wall deck with [PerturbedFields] (default: Solov'ev regression deck, mtheta_vacuum = 64) and run `main`
function perturbed_fields_run(dir, section; template=joinpath(@__DIR__, "test_data", "regression_solovev_ideal_example"),
    singular_coupling::Bool=false, eq=Dict{String,Any}(), ffs=Dict{String,Any}())
    foreach(name -> cp(joinpath(template, name), joinpath(dir, name)), readdir(template))
    write_forcing(dir)
    inputs = TOML.parsefile(joinpath(dir, "gpec.toml"))
    foreach(k -> delete!(inputs, k), ("Wall", "LocalStability", "Ballooning", "ErrorFields", "KineticForces", "PerturbedFields"))
    haskey(inputs, "Run") && (inputs["Run"]["verbose"] = false)
    merge!(inputs["Equilibrium"], eq)
    merge!(inputs["ForceFreeStates"], ffs)
    inputs["ForcingTerms"] = Dict{String,Any}("forcing_data_file" => "forcing.dat", "forcing_data_format" => "ascii")
    inputs["PerturbedEquilibrium"] = Dict{String,Any}("compute_singular_coupling" => singular_coupling)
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

function check_deck_roundtrip(dir)
    inputs = TOML.parsefile(joinpath(dir, "gpec.toml"))
    deck = GPE.parse_deck(inputs, dir)
    recorded = GPE.deck_inputs(deck, GPE.equilibrium_config(inputs, dir), GPE.analytic_config(inputs))
    @test GPE.parse_deck(TOML.parse(sprint(TOML.print, recorded)), dir).perturbed_fields == deck.perturbed_fields
end

include("h5_metadata_check.jl")
include("display_check.jl")

@testset "Perturbed fields" begin
    mktempdir() do dir
        write(joinpath(dir, "points.txt"), "# R Z\n1.33 0.00\n1.45 0.00\n0.90 0.00\n")
        run = perturbed_fields_run(dir, Dict{String,Any}("nR" => 24, "nZ" => 32, "points_file" => "points.txt", "parts" => ["plasma", "equilibrium"]))
        pe, ffs, δB = run.pe, run.ffs, run.perturbed_field
        ops = PE.perturbed_field_operators(pe.response)
        op, grid, pts = ops[1], field_grid(δB; nR=24, nZ=32), field_points([1.33, 1.45, 0.90], [0.0, 0.0, 0.0])

        @testset "Display and exports" begin
            _check_main_display(run)
            foreach(_check_display, (δB, δB.plasma, δB.equilibrium, grid, pts))
            @test δB isa PerturbedField && δB.plasma isa MagneticField && grid isa FieldTargets
        end

        @testset "Argument checks" begin
            other_surf = MagneticField(δB.plasma.terms, V.PlasmaGeometry(op.plasma.x .+ 0.01, copy(op.plasma.z)), δB.plasma.helicity, [1], δB.plasma.mtheta, (;))
            for bad in (() -> field_grid(δB; R_range=[2.0, 1.0], Z_range=[-1.0, 1.0]), () -> field_grid(δB; R_range=[1.0, 2.0]),
                () -> field_grid(δB; R_range=[-1.0, 2.0], Z_range=[-1.0, 1.0]), () -> field_grid(δB; nR=1), () -> field_grid([0.0, 1.0], [-1.0, 1.0]),
                () -> field_points([0.0], [0.0]), () -> δB.equilibrium([-0.5], [0.0], [0.0]), () -> harmonics(δB.equilibrium, [0.0], [0.0]),
                () -> PE.perturbed_field_operators(pe.response; mtheta=0), () -> equilibrium_field(ffs.equil; mtheta=0),
                () -> PE.control_surface_flux(pe, :vbrzphi), () -> resonant_fields(pe), () -> δB.plasma + other_surf,
                () -> δB.plasma + equilibrium_field(ffs; mtheta=ffs.control.mtheta_vacuum + 8),
                () -> save_to_hdf5(joinpath(dir, "x.h5"), δB; grid, parts=[:coil]), () -> save_to_hdf5(joinpath(dir, "x.h5"), δB; grid, parts=[:vbrzphi]),
                () -> save_to_hdf5(joinpath(dir, "x.h5"), δB; grid, points=grid))
                @test_throws ArgumentError bad()
            end
            @test_throws DimensionMismatch δB([1.0, 2.0], [0.0], [0.0, 0.0])
            @test_throws MethodError field_points(1.0, 0.0, 0.0)
            deck(pf; extra...) = GPE.perturbed_fields_from_deck(Dict{String,Any}("PerturbedFields" => Dict{String,Any}(pf), (String(k) => v for (k, v) in extra)...), dir)
            foreach(pf -> (@test_throws ArgumentError deck(pf)), ("n_R" => 10, "parts" => ["vbrzphi"], "mtheta" => 0, "nR" => 1, "R_range" => [1.0, 2.0]))
            @test_throws ErrorException deck("points_file" => "missing.txt")
            @test_throws ErrorException deck("parts" => ["coil"])
            @test_throws ErrorException deck("singular_surfaces" => true; PerturbedEquilibrium=Dict{String,Any}("compute_singular_coupling" => false))
            @test_throws ErrorException deck("singular_surfaces" => true; Match=Dict{String,Any}("inner_model" => "GGJ"),
                PerturbedEquilibrium=Dict{String,Any}("compute_singular_coupling" => true))
        end

        @testset "Operators cached on the response and zero-forcing null control" begin
            @test PE.perturbed_field_operators(pe.response) === ops && haskey(pe.response.field_operators, ffs.control.mtheta_vacuum)
            rmp_file = RMPField(joinpath(dir, "forcing.dat"); format="ascii")
            pe2 = perturbed_equilibrium(pe.response, 2.0 * rmp_file; verbose=false)
            @test harmonics(perturbed_field(pe2).plasma, grid).B_R ≈ 2 .* harmonics(δB.plasma, grid).B_R rtol = 1e-10
            @test pe2.response.field_operators[ffs.control.mtheta_vacuum] === ops
            # Null control: zero external forcing produces identically zero perturbed fields while preserving B₀
            δB0 = perturbed_field(perturbed_equilibrium(pe.response, 0.0 * rmp_file; verbose=false))
            @test all(H0 -> all(iszero, H0.B_R) && all(iszero, H0.B_Z) && all(iszero, H0.B_ϕ), (harmonics(δB0.plasma, grid), harmonics(δB0.total, grid)))
            @test (δB0.equilibrium + δB0.total)(pts).B_Z == δB0.equilibrium(pts).B_Z
        end

        grid_cache = IdDict()
        H = harmonics(δB.plasma, grid; cache=grid_cache)
        @testset "Parts, regions and vacuum curl/divergence" begin
            @test size(H.B_R) == (24 * 32, 1) && H.n_modes == [1] && δB.coil === nothing && isempty(δB.resonant)
            @test count(==(1), H.region) > 0 && count(==(0), H.region) > 0 && all(iszero, H.B_R[H.region.==0, :])
            region = reshape(H.region, 24, 32)
            @test all(==(1), region[[1, end], :]) && all(==(1), region[:, [1, end]])
            Φ = stack(PE.control_surface_flux(pe, w)[:, 1] for w in (:plasma, :surface_total, :surface_external))
            @test Φ[:, 1] ≈ Φ[:, 2] .- Φ[:, 3]
            f = V.vacuum_field(op, Φ, grid.R, grid.Z)
            @test f.B_R[:, 1] ≈ H.B_R[:, 1] && f.B_φ[:, 1] ≈ H.B_ϕ[:, 1] && f.region == H.region
            @test f.B_Z[:, 1] ≈ f.B_Z[:, 2] .- f.B_Z[:, 3] rtol = 1e-12
            Ht = harmonics(δB, grid; cache=grid_cache)
            out = Ht.region .== 1
            @test Ht.B_R[out, :] == H.B_R[out, :] && !any(iszero, Ht.B_R[.!out, 1]) && harmonics(δB.plasma, pts).region == [1, 1, 0]
            # Exterior free-space plasma response satisfies ∇×δB = 0 and ∇·δB = 0 (Chance 1997; ideal no-wall vacuum)
            check_div_curl(δB.plasma, [1.45, 1.52], [0.05, -0.18])
        end

        @testset "Machine-angle synthesis and 3D solenoidal signature" begin
            h = δB.plasma.helicity
            @test h == ffs.equil.params.bt_sign * ffs.equil.params.ip_sign
            φ = [0.0, 0.7, 2.1]
            Hp, B = harmonics(δB, pts), δB(pts.R, φ, pts.Z)
            @test B.B_R ≈ real.(Hp.B_R[:, 1] .* cis.(h .* φ)) && B.B_φ ≈ -h .* real.(Hp.B_ϕ[:, 1] .* cis.(h .* φ)) && B.region == Hp.region
            G = δB(field_grid(grid.axes...; φ))
            @test size(G.B_Z) == (24, 3, 32) && size(G.region) == (24, 32) && size(δB(field_grid(δB; nR=4, nZ=5, φ=0.7)).B_Z) == (4, 1, 5)
            @test vec(G.B_Z[:, 2, :]) ≈ δB(grid.R, fill(φ[2], length(grid.R)), grid.Z).B_Z
            # 3D machine-frame cylindrical divergence ∂_R(R B_R)/R + ∂_φ B_φ/R + ∂_Z B_Z = 0 in vacuum and plasma
            check_div_3d(δB, 1.48, 0.4, 0.1; tol=1e-6)
            check_div_3d(δB, 1.12, 0.4, 0.08; tol=3e-3)
        end

        # Exterior B·n̂ just outside S_p matches interior pe.b_n_modes at psilim (Park et al. 2007a).
        @testset "Exterior limit matches the interior b_n" begin
            c = op.plasma
            nR, nZ, _ = surface_normals(c)
            f = V.vacuum_field(op, PE.control_surface_flux(pe, :surface_total)[:, 1], c.x .+ 1e-7 .* nR, c.z .+ 1e-7 .* nZ)
            @test all(==(1), f.region)
            proj, b_n = mode_proj(f.B_R[:, 1] .* nR .+ f.B_Z[:, 1] .* nZ, c, ffs.mlow:ffs.mhigh), pe.b_n_modes[end, 1:ffs.mpert]
            @test norm(proj .- b_n) / norm(b_n) < 1e-4
        end

        @testset "Equilibrium field" begin
            eq, p = ffs.equil, ffs.equil.params
            @test δB.equilibrium.n_modes == [0] && equilibrium_field(ffs).n_modes == [0]
            @test harmonics(equilibrium_field(eq; psilim=ffs.psilim, mtheta=ffs.control.mtheta_vacuum), pts).B_Z ≈ harmonics(δB.equilibrium, pts).B_Z rtol = 1e-12
            ψθ = vec([(ψ, θ) for ψ in (0.1, 0.5, 0.9), θ in (0.0, 0.25, 0.6)])
            x = [PE._rz(eq, q...) for q in ψθ]
            H0 = harmonics(δB.equilibrium, first.(x), last.(x))
            @test all(==(0), H0.region)
            ref = map(ψθ) do q
                g = GPE.Equilibrium.rzphi_primitives(eq, q...)
                (; rfac, r, jac) = GPE.Equilibrium.metric_from_primitives(eq.ro, q[2], g)
                s, c = sincos(2π * (q[2] + g.deta))
                v21, v22 = g.r2_y / (2rfac), (1 + g.deta_y) * 2π * rfac
                -p.ip_sign .* ((c * v21 - s * v22) * 2π * eq.psio / jac, (s * v21 + c * v22) * 2π * eq.psio / jac, eq.profiles.F_spline(q[1]) / (2π * r))
            end
            Bmax = maximum(k -> hypot(ref[k]...), eachindex(ref))
            @test all(maximum(abs, real.(X[:, 1]) .- getindex.(ref, j)) < 1e-3 * Bmax for (j, X) in enumerate((H0.B_R, H0.B_Z, H0.B_ϕ)))
            B = δB.equilibrium([eq.ro + 0.2], [0.0], [eq.zo])
            @test sign(B.B_φ[1]) == p.bt_sign && sign(B.B_Z[1]) == -p.ip_sign
            check_div_curl(δB.equilibrium, [eq.ro + 0.15], [eq.zo + 0.1]; curl=false, tol=1e-8)
            Hg = harmonics(δB.equilibrium, grid; cache=grid_cache)
            out = findall(==(1), Hg.region)
            @test real.(Hg.B_ϕ[out, 1]) .* grid.R[out] ≈ fill(-p.ip_sign * eq.profiles.F_spline(ffs.psilim) / 2π, length(out))
            @test harmonics(δB.equilibrium + δB.total, pts).n_modes == [0, 1]
        end

        panes(name, Z, I; R=1.5, gap=0.15) =
            Dict{String,Any}("name" => name, "source" => "window_pane", "n_coils" => 6, "rz_corners" => [[R, Z[1]], [R, Z[2]]], "gap_fraction" => gap, "currents" => I)
        coils = [panes("upper", (0.05, 0.45), [1000.0, 500, -500, -1000, -500, 500]), panes("lower", (-0.45, -0.05), [1000.0, 0, -1000, -1000, 0, 1000])]
        ft = Dict{String,Any}("forcing_data_format" => "coil", "mtheta_coil" => 128, "nzeta_coil" => 32)
        rmp = RMPField(coils; mtheta_coil=128, nzeta_coil=32)
        pe_c = perturbed_equilibrium(pe.response, rmp; verbose=false)
        δC, cfg = perturbed_field(pe_c), FT.CoilConfig(rmp.ctrl)
        coil_at(R, Z) = FT.coil_field_harmonic(pe_c.coil_sets, ffs.equil, cfg, 1, R, Z)
        coil_cache = IdDict()
        Hc, Hp, Ht = (harmonics(f, vcat(grid.R, pts.R), vcat(grid.Z, pts.Z); cache=coil_cache) for f in (δC.coil, δC.plasma, δC.total))

        @testset "Coil and total parts" begin
            out = Hc.region .== 1
            for k in (:B_R, :B_Z, :B_ϕ)
                @test getfield(Ht, k)[out, 1] ≈ getfield(Hp, k)[out, 1] .+ getfield(Hc, k)[out, 1] rtol = 1e-12
                @test !any(iszero, getfield(Ht, k)[.!out, 1])
            end
            X, np = coil_at(pts.R, pts.Z), length(pts.R)
            @test Hc.B_R[(end-np+1):end, 1] ≈ X.B_R && Hc.B_ϕ[(end-np+1):end, 1] ≈ X.B_φ
            @test PE.control_surface_flux(pe_c, :surface_external)[:, 1] ≈ [m.amplitude for m in pe_c.forcing_modes] rtol = 1e-12
            δC0 = perturbed_field(perturbed_equilibrium(pe.response, 0.0 * rmp; verbose=false))
            @test all(iszero, harmonics(δC0.coil, pts).B_R) && all(iszero, harmonics(δC0.total, pts).B_R)
        end

        # Interior total field reconstructs pe.b_modes via Newton (R, Z) -> (ψ, θ) inversion (Park et al. 2007a Eqs. 8-10).
        @testset "Total inside the plasma" begin
            eq, c = ffs.equil, op.plasma
            ψθ = [(ψ, θ) for ψ in (0.05, 0.4, 0.9), θ in (0.0, 0.3, 0.77)]
            x = [PE._rz(eq, p...) for p in ψθ]
            fc = PE._flux_coordinates(pe_c, vec(first.(x)), vec(last.(x)))
            @test maximum(abs, fc.psi .- vec(first.(ψθ))) < 1e-10 && maximum(abs, fc.theta .- vec(last.(ψθ))) < 1e-10 && maximum(fc.residual) < 1e-12

            nR, nZ, h = surface_normals(c)
            @test all(maximum(PE._flux_coordinates(pe_c, c.x .- d .* nR, c.z .- d .* nZ).residual) < 1e-12 for d in (2e-3, 2e-2))
            edge_pts = map(((X, Z, Xθ, Zθ),) -> (X - 1e-7 * Zθ / hypot(Xθ, Zθ), Z + 1e-7 * Xθ / hypot(Xθ, Zθ)), V.curve_point.(Ref(c), ((0:255) .+ 0.5) ./ 256 .* 2π))
            filter!(p -> V.closest_point(c, p...).d < 0, edge_pts)
            @test maximum(PE._flux_coordinates(pe_c, first.(edge_pts), last.(edge_pts)).residual) < 1e-4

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
            @test all(==(0), Hs.region[1:M]) && all(==(1), Hs.region[(M+1):end])
            Bn(X, k) = X.B_R[k, 1] .* nR .+ X.B_Z[k, 1] .* nZ
            @test norm(mode_proj(Bn(Hs, 1:M), c, ffs.mlow:ffs.mhigh) .- b_n) / norm(b_n) < 1e-4
            # Normal-flux continuity across psilim holds in [mlow, mhigh]; out-of-band coil harmonics remain a truncation jump
            Φ(X, k) = op.flux_basis \ (c.x .* h .* Bn(X, k))
            Φ_resp, Φ_x = PE.control_surface_flux(pe_c, :surface_total)[:, 1], PE.control_surface_flux(pe_c, :surface_external)[:, 1]
            @test norm(Φ(Hs, 1:M) .- Φ_resp) / norm(Φ_resp) < 1e-3
            @test norm((Φ(Hs, (M+1):2M) .- Φ(Hs, 1:M)) .- (Φ(Hcs, (M+1):2M) .- Φ_x)) / norm(Φ_resp) < 1e-3
            f_ext = V.vacuum_field(op, Φ_resp, c.x .+ 1e-7 .* nR, c.z .+ 1e-7 .* nZ)
            Bn_ext = f_ext.B_R[:, 1] .* nR .+ f_ext.B_Z[:, 1] .* nZ
            @test maximum(abs, Bn(Hs, 1:M) .- Bn_ext) / maximum(abs, Bn_ext) < 1e-3

            pts_ψ = vec([PE._rz(eq, ψ, t) for t in (0:31) ./ 32, ψ in (0.35, 0.55, 0.72)])
            check_div_curl(δB.total, first.(pts_ψ), last.(pts_ψ); curl=false, tol=3e-3)
        end

        # Independent cross-check: interior potential continuation of wide-m coil Φ_x reproduces free-space Biot-Savart inside S_p.
        @testset "Interior continuation of the coil flux equals the coil field" begin
            ms, M = -32:32, 256
            modes = FT.ForcingMode[]
            FT.compute_coil_forcing_modes!(modes, pe_c.coil_sets, ffs.equil, FT.CoilConfig(; mtheta_coil=M, nzeta_coil=64), 1, first(ms), last(ms); psi=ffs.psilim)
            opI = V.VacuumFieldOperator(V.VacuumInput(ffs.equil, ffs.psilim, M, 1, ms, [1]); n=1, compute_Iv=true)
            c, R0, Z0 = opI.plasma, ffs.equil.ro, ffs.equil.zo
            R_in, Z_in = vec([R0 + s * (x - R0) for x in c.x[1:8:end], s in (0.3, 0.6)]), vec([Z0 + s * (z - Z0) for z in c.z[1:8:end], s in (0.3, 0.6)])
            f, X = V.vacuum_field(opI, [m.amplitude for m in modes], R_in, Z_in; interior=true), coil_at(R_in, Z_in)
            @test all(==(0), f.region) && all(norm(a .- b) < 3e-3 * norm(b) for (a, b) in ((f.B_R[:, 1], X.B_R), (f.B_Z[:, 1], X.B_Z), (f.B_φ[:, 1], X.B_φ)))
        end

        @testset "Signed (ip_sign, bt_sign), helicity = -1 and psilow = 0.01 axis safety" begin
            gfile = joinpath(@__DIR__, "..", "examples", "DIIID-like_ideal_example", "TkMkr_D3Dlike_Hmode.geqdsk")
            d3d_coils = [panes("wp", (-0.4, 0.4), [2000.0, 1000, -1000, -2000, -1000, 1000]; R=2.45, gap=0.1)]
            eq_s = GPE.Equilibrium.PlasmaEquilibrium(
                GPE.Equilibrium.EquilibriumConfig(; eq_filename=gfile, eq_type="efit", jac_type="hamada",
                    grid_type="core_edge_packed", psilow=0.01, psihigh=0.95, mpsi=16, mtheta=64)
            )
            @test eq_s.params.ip_sign == 1 && eq_s.params.bt_sign == -1
            ffs_s = solve(ForceBalanceProblem(eq_s; nn=1, mtheta_vacuum=64, delta_mlow=3, delta_mhigh=3, vac_flag=true), Forward())
            pe_s = perturbed_equilibrium(plasma_response(ffs_s; compute_singular_coupling=false), RMPField(d3d_coils; mtheta_coil=128, nzeta_coil=64); verbose=false)
            δS = perturbed_field(pe_s)
            B0 = δS.equilibrium([eq_s.ro + 0.2], [0.0], [eq_s.zo])
            @test δS.plasma.helicity == -1 && sign(B0.B_φ[1]) == -1 && sign(B0.B_Z[1]) == -1 && all(isfinite, harmonics(δS.total, [eq_s.ro], [eq_s.zo]).B_R)
            Nφ, r_p, z_p, φ_chk = 512, 2.35, 0.12, 0.65
            φs, bR_bs, bP_bs, bZ_bs = collect(2π .* (0:(Nφ-1)) ./ Nφ), zeros(Nφ), zeros(Nφ), zeros(Nφ)
            FT.compute_biot_savart_boundary!(bR_bs, bP_bs, bZ_bs, fill(r_p, Nφ), φs, fill(z_p, Nφ), pe_s.coil_sets)
            c1(b) = (2 / Nφ) * real(sum(b .* cis.(-φs)) * cis(φ_chk))
            Bc = δS.coil([r_p], [φ_chk], [z_p])
            @test isapprox(Bc.B_R[1], c1(bR_bs); rtol=1e-4) && isapprox(Bc.B_φ[1], c1(bP_bs); rtol=1e-4)
            check_div_3d(δS.total, r_p, φ_chk, z_p)
            neg_gfile = joinpath(dir, "neg_ip.geqdsk")
            write(neg_gfile, replace(read(gfile, String), " 1.150000120E+06" => "-1.150000120E+06"; count=1))
            eq_neg = GPE.Equilibrium.PlasmaEquilibrium(
                GPE.Equilibrium.EquilibriumConfig(; eq_filename=neg_gfile, eq_type="efit",
                    grid_type="core_edge_packed", psilow=0.01, psihigh=0.95, mpsi=16, mtheta=64)
            )
            B0_neg = equilibrium_field(eq_neg)([eq_neg.ro + 0.2], [0.0], [eq_neg.zo])
            @test eq_neg.params.ip_sign == -1 && sign(B0_neg.B_φ[1]) == -1 && sign(B0_neg.B_Z[1]) == 1
        end

        @testset "Multi-n coil tilting and interior blk_off" begin
            tilted = [Dict{String,Any}("name" => "hoop", "source" => "pf_hoop", "radius" => 1.5, "height" => 0.2, "currents" => [1e3], "tiltx" => [4.0])]
            rmp_t = RMPField(tilted; mtheta_coil=64, nzeta_coil=32)
            ffs_mn = solve(ForceBalanceProblem(ffs.equil; nn=1:2, mtheta_vacuum=64, delta_mlow=1, delta_mhigh=1, vac_flag=true), Forward())
            resp_mn = plasma_response(ffs_mn; compute_singular_coupling=false)
            pe_single, pe_sum = perturbed_equilibrium(resp_mn, rmp_t; verbose=false), perturbed_equilibrium(resp_mn, 0.5 * rmp_t + 0.5 * rmp_t; verbose=false)
            @test harmonics(perturbed_field(pe_sum).coil, pts).B_R ≈ harmonics(perturbed_field(pe_single).coil, pts).B_R rtol = 1e-12
            r_in, z_in = PE._rz(ffs.equil, 0.5, 0.2)
            fc_mn = PE._flux_coordinates(pe_single, [r_in], [z_in])
            @test PE._interior_fields(pe_single, fc_mn, [2])[1].B_R ≈ PE._interior_fields(pe_single, fc_mn, [1, 2])[2].B_R rtol = 1e-12
        end

        @testset "Coil part errors, leaves and HDF5 replay" begin
            @test perturbed_field(perturbed_equilibrium(pe.response, RMPField(pe_c.forcing_modes); verbose=false)).coil === nothing
            pe_h = perturbed_equilibrium(pe.response,
                1.0 * RMPField([coils[1]]; mtheta_coil=128, nzeta_coil=32) + 1.0 * RMPField([coils[2]]; mtheta_coil=128, nzeta_coil=32); verbose=false)
            δH = perturbed_field(pe_h)
            @test harmonics(δH.coil, vcat(grid.R, pts.R), vcat(grid.Z, pts.Z)).B_R ≈ Hc.B_R rtol = 1e-7
            # Scaled/summed coil RMPField defaults save_to_hdf5 to [:plasma] so recorded hdf5 forcing stays replayable
            sum_h5 = joinpath(dir, "summed_coil.h5")
            foreach(x -> save_to_hdf5(sum_h5, x), (ffs, pe_h))
            @test save_to_hdf5(sum_h5, δH) === nothing
            h5open(f -> (@test haskey(f["PerturbedFields"], "Plasma") && !haskey(f["PerturbedFields"], "Coil")), sum_h5)

            section = Dict{String,Any}("PerturbedFields" => Dict{String,Any}())
            @test GPE.perturbed_fields_from_deck(section, dir).parts == [:plasma]
            coil_deck = merge(section, Dict{String,Any}("ForcingTerms" => merge(ft, Dict{String,Any}("coil_set" => coils))))
            @test GPE.perturbed_fields_from_deck(coil_deck, dir).parts == [:plasma, :coil, :total]

            path = joinpath(dir, "coil_fields.h5")
            @test save_to_hdf5(path, δC; grid, points=pts) === nothing
            h5open(path, "r") do h5
                g = h5["PerturbedFields"]
                @test isempty(_collect_metadata_violations(g)) && !haskey(g, "mtheta")
                @test keys(g) ⊇ ["Plasma", "Coil", "Total", "Points", "Operator"] && !haskey(g, "Equilibrium")
                ng = length(grid.R)
                @test vec(read(g["Total/B_phi"])) == Ht.B_ϕ[1:ng, 1] && read(g["Points/Coil/B_R"])[:, 1] == Hc.B_R[(ng+1):end, 1]
                @test read(g["helicity"]) == δC.total.helicity
            end
        end

        @testset "HDF5 output, full-file metadata and deck replay" begin
            h5open(joinpath(dir, "gpec.h5"), "r") do h5
                @test isempty(_collect_metadata_violations(h5)) && haskey(h5, "Info/Runtimes/perturbed_fields")
                g = h5["PerturbedFields"]
                @test !haskey(g, "mtheta") && keys(g) ⊇ ["Plasma", "Equilibrium", "Points", "Operator"]
                check_camel(node) = foreach(k -> node[k] isa HDF5.Group && (@test occursin(r"^[A-Z][A-Za-z0-9]*$", k); check_camel(node[k])), keys(node))
                check_camel(g)
                @test read(g["n"]) == [1] && read(g["R"]) == grid.axes[1] && vec(read(g["region"])) == H.region
                @test vec(read(g["Plasma/B_R"])) == H.B_R[:, 1]
                @test read(g["Equilibrium/B_phi"]) isa Matrix{Float64} && size(read(g["Equilibrium/B_Z"])) == (24, 32)
                Hf = harmonics(read_perturbed_field(h5), read(g["Points/R"]), read(g["Points/Z"]))
                @test Hf.B_R ≈ read(g["Points/Plasma/B_R"]) rtol = 1e-12
                @test Hf.region == read(g["Points/region"]) == [1, 1, 0]
            end

            check_deck_roundtrip(dir)
            replay = GPE.main([joinpath(dir, "gpec.h5"), "--output-dir", joinpath(dir, "replay")])
            @test harmonics(replay.perturbed_field.plasma, grid).B_R ≈ H.B_R && harmonics(replay.perturbed_field.plasma, pts).B_R ≈ harmonics(δB.plasma, pts).B_R
            @test h5read(joinpath(dir, "replay", "gpec_rerun.h5"), "PerturbedFields/Equilibrium/B_R") ≈ h5read(joinpath(dir, "gpec.h5"), "PerturbedFields/Equilibrium/B_R")

            # Re-saving without points removes stale points_file from Input/gpec_toml_raw so replay still succeeds
            save_to_hdf5(joinpath(dir, "gpec.h5"), δB; grid, parts=[:plasma])
            h5open(f -> (@test !haskey(f["PerturbedFields"], "Points") && !occursin("points_file", read(f["Input/gpec_toml_raw"]))), joinpath(dir, "gpec.h5"))
        end
    end
end

# Solov'ev example matched to the Fortran vsbrzphi reference (test_data/solovev_vsbrzphi_fortran.txt), singular coupling on
@testset "Resonant fields" begin
    mktempdir() do dir
        run = perturbed_fields_run(dir,
            Dict{String,Any}("nR" => 12, "nZ" => 14, "R_range" => [0.6, 1.4], "Z_range" => [-0.6, 0.6], "parts" => ["plasma"], "singular_surfaces" => true);
            template=joinpath(@__DIR__, "..", "examples", "Solovev_ideal_example"), singular_coupling=true,
            eq=Dict("psihigh" => 0.99999, "mpsi" => 16, "grid_type" => "core_edge_packed"), ffs=Dict("delta_mlow" => 0, "delta_mhigh" => 0, "mtheta_vacuum" => 64))
        pe, ffs, resp, rf = run.pe, run.ffs, run.pe.response, run.perturbed_field.resonant
        @test resp.rational_m_res == [2, 3] && resp.rational_n == [1, 1]
        grid = field_grid(range(0.6, 1.4; length=12), range(-0.6, 0.6; length=14))
        _check_main_display(run)
        _check_display(rf[1])

        @testset "Argument checks, matched closure and nsing == 0" begin
            foreach(kw -> (@test_throws ArgumentError resonant_fields(pe; kw...)), ((; rows=[3]), (; rows=Int[]), (; mtheta=0)))
            ffs_ric = solve(ForceBalanceProblem(ffs.equil; nn=1, qhigh=2.5, truncate_at_rational_offset=false, mtheta_vacuum=64, vac_flag=true), Riccati())
            ffs_m = solve(MatchProblem(ffs_ric; eta=1e-7, rho=1e-7, rotation=1.0), GGJModel())
            @test_throws ArgumentError resonant_fields(perturbed_equilibrium(plasma_response(ffs_m; compute_singular_coupling=true), RMPField(pe.forcing_modes); verbose=false))
            ffs_ns0 = solve(ForceBalanceProblem(ffs.equil; nn=1, qhigh=1.98, truncate_at_rational_offset=false, mtheta_vacuum=64, vac_flag=true), Forward())
            pe_ns0 = perturbed_equilibrium(plasma_response(ffs_ns0; compute_singular_coupling=true), RMPField(pe.forcing_modes); verbose=false)
            @test isempty(resonant_fields(pe_ns0))
            ns0_h5 = joinpath(dir, "ns0.h5")
            save_to_hdf5(ns0_h5, perturbed_field(pe_ns0; singular_surfaces=true); grid)
            h5open(h5 -> (@test !haskey(h5["PerturbedFields"], "Singular")), ns0_h5)
        end

        @testset "Rows, labels and solenoidal/irrotational vacuum field" begin
            @test length(rf) == 2 && [s.label.m for s in rf] == [2, 3] && [s.label.row for s in rf] == [1, 2]
            @test [s.label.psi for s in rf] == resp.rational_psi && [s.label.current for s in rf] == pe.resonant_current
            H = harmonics(rf[1], grid)
            @test H.n_modes == [1] && all(!iszero, H.B_R) && count(==(0), H.region) > 0 && count(==(1), H.region) > 0
            @test harmonics(resonant_fields(pe; rows=[1])[1], grid).B_R ≈ H.B_R rtol = 1e-12
            L_ref = PE.calc_surface_inductance(ffs.equil, resp.rational_psi[1], ffs.control.mtheta_vacuum, ffs.mlow:ffs.mhigh, resp.rational_n[1])
            flux_ref = L_ref[:, resp.rational_m_res[1]-ffs.mlow+1] .* (-pe.resonant_current[1] / (2π * resp.rational_n[1]))
            @test PE._surface_source(rf[1]).flux[][:, 1] ≈ flux_ref rtol = 1e-12
            # Away from ψ_s each current-sheet field satisfies ∇·B = 0 and ∇×B = 0; regularized interior b stays solenoidal near q = 2
            check_div_curl(rf[1], [1.42], [0.12])
            pe_reg = perturbed_equilibrium(resp, RMPField(pe.forcing_modes); regularization_width=0.05, verbose=false)
            pts_q2 = [PE._rz(ffs.equil, resp.rational_psi[1] + 2e-3, t) for t in (0:15) ./ 16]
            check_div_curl(perturbed_field(pe_reg).total, first.(pts_q2), last.(pts_q2); curl=false, tol=2e-3)
        end

        # Current sheet on ψ_s has continuous B·n̂ and tangential [n̂ × B] = μ₀ K_s jump in m = nq alone (Park et al. 2007a Eq. 21b).
        @testset "Sheet jump conditions" begin
            μ₀ = 4π * 1e-7
            for row in 1:2
                m, n, c = resp.rational_m_res[row], resp.rational_n[row], rf[row].surface
                nR, nZ, h = surface_normals(c)
                tR, tZ = -nZ, nR
                Rs, Zs = vcat(c.x .+ 1e-7 .* nR, c.x .- 1e-7 .* nR), vcat(c.z .+ 1e-7 .* nZ, c.z .- 1e-7 .* nZ)
                H, M = harmonics(rf[row], Rs, Zs), length(c.x)
                @test all(==(1), H.region[1:M]) && all(==(0), H.region[(M+1):end])
                Bn = H.B_R[:, 1] .* vcat(nR, nR) .+ H.B_Z[:, 1] .* vcat(nZ, nZ)
                @test maximum(abs, Bn[1:M] .- Bn[(M+1):end]) / maximum(abs, Bn) < 1e-5
                # Direct tangential jump: R·[B_ϕ] = −im·n·[χ] and h·[B_t] + (dν/dθ)·R·[B_ϕ] = ∂_θ[χ]|_ζ = im·m·[χ]
                θ, ks = 2π .* (0:(M-1)) ./ M, (-M÷2+1):(M÷2-1)
                dν = real.([sum((sum(c.ν .* cis.(-k .* θ)) / M) * im * k * cis(k * t) for k in ks) for t in θ])
                Bt_jump = (H.B_R[1:M, 1] .- H.B_R[(M+1):end, 1]) .* tR .+ (H.B_Z[1:M, 1] .- H.B_Z[(M+1):end, 1]) .* tZ
                Bp_jump = (H.B_ϕ[1:M, 1] .- H.B_ϕ[(M+1):end, 1]) .* c.x
                proj_Bθ, proj_Bp = mode_proj(h .* Bt_jump .+ dν .* Bp_jump, c, ffs.mlow:ffs.mhigh, n), mode_proj(Bp_jump, c, ffs.mlow:ffs.mhigh, n)
                @test maximum(abs, proj_Bθ[(ffs.mlow:ffs.mhigh).!=m]) / abs(proj_Bθ[m-ffs.mlow+1]) < 1e-3
                @test proj_Bθ[m-ffs.mlow+1] ≈ im * m * μ₀ * pe.resonant_current[row] / (2π * n) rtol = 5e-4
                @test maximum(abs, proj_Bp[(ffs.mlow:ffs.mhigh).!=m]) / abs(proj_Bp[m-ffs.mlow+1]) < 1e-3
                @test proj_Bp[m-ffs.mlow+1] ≈ -im * μ₀ * pe.resonant_current[row] / (2π) rtol = 5e-4
            end
        end

        @testset "HDF5 output and deck replay" begin
            h5open(joinpath(dir, "gpec.h5"), "r") do h5
                @test isempty(_collect_metadata_violations(h5))
                g = h5["PerturbedFields/Singular"]
                @test read(g["rational_index"]) == [1, 2] && read(g["rational_m"]) == [2, 3] && read(g["rational_n"]) == [1, 1]
                @test read(g["rational_psi"]) == resp.rational_psi && read(g["resonant_current"]) == pe.resonant_current
                @test vec(read(g["B_Z"])[:, :, 2]) == harmonics(rf[2], grid).B_Z[:, 1]
                @test read(g["flux"])[:, 1] == PE._surface_source(rf[1]).flux[][:, 1]
            end
            check_deck_roundtrip(dir)
            replay = GPE.main([joinpath(dir, "gpec.h5"), "--output-dir", joinpath(dir, "replay")])
            @test harmonics(replay.perturbed_field.resonant[2], grid).B_R ≈ harmonics(rf[2], grid).B_R
        end

        # Exterior comparison against Fortran vsbrzphi for identical sheet currents (Fortran = conj(B_R, B_Z, −B_ϕ)).
        @testset "Fortran vsbrzphi outside the surface" begin
            ref = filter(l -> !startswith(l, "#"), readlines(joinpath(@__DIR__, "test_data", "solovev_vsbrzphi_fortran.txt")))
            a = reduce(hcat, [parse.(Float64, split(l)) for l in ref])'
            pe.resonant_current .= [-0.247309200 + 1.57097201im, 1.86964351 - 11.9511100im]
            for (row, f) in enumerate(resonant_fields(pe))
                k = a[:, 1] .== row
                H = harmonics(f, a[k, 2], a[k, 3])
                F = a[k, 4:2:9] .+ im .* a[k, 5:2:9]
                ours = hcat(conj.(H.B_R[:, 1]), conj.(H.B_Z[:, 1]), -conj.(H.B_ϕ[:, 1]))
                @test maximum(abs, ours .- F) / maximum(abs, F) < 1e-3
            end
        end
    end
end
