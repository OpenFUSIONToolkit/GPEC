using Test
using TOML
using HDF5
using LinearAlgebra
using GeneralizedPerturbedEquilibrium
const PE = GeneralizedPerturbedEquilibrium.PerturbedEquilibrium
const FT = GeneralizedPerturbedEquilibrium.ForcingTerms

# Single-mode forcing of the Fortran references: n = 1, m = 2, 1e-4 T
write_forcing(dir) = write(joinpath(dir, "forcing.dat"), "# normalization: normal_field_T\n# Format: n  m  amplitude_real  amplitude_imag\n1  2  1e-4  0.0\n")

# Solov'ev regression deck (mtheta_vacuum 64) without its wall, with a [PerturbedFields] section
function perturbed_fields_run(dir, section)
    template = joinpath(@__DIR__, "test_data", "regression_solovev_ideal_example")
    foreach(name -> cp(joinpath(template, name), joinpath(dir, name)), readdir(template))
    write_forcing(dir)
    inputs = TOML.parsefile(joinpath(dir, "gpec.toml"))
    delete!(inputs, "Wall")
    inputs["ForcingTerms"] = Dict{String,Any}("forcing_data_file" => "forcing.dat", "forcing_data_format" => "ascii")
    inputs["PerturbedEquilibrium"] = Dict{String,Any}("compute_singular_coupling" => false)
    inputs["PerturbedFields"] = section
    open(io -> TOML.print(io, inputs), joinpath(dir, "gpec.toml"), "w")
    return GeneralizedPerturbedEquilibrium.main([dir])
end

include("h5_metadata_check.jl")

@testset "Perturbed fields" begin
    mktempdir() do dir
        open(io -> println(io, "# R Z\n1.33 0.00\n1.45 0.00\n0.90 0.00"), joinpath(dir, "points.txt"), "w")
        run = perturbed_fields_run(dir, Dict{String,Any}("nR" => 24, "nZ" => 32, "points_file" => "points.txt",
            "parts" => ["plasma", "equilibrium"]))
        pe, ffs, δB = run.pe, run.ffs, run.perturbed_field
        V = GeneralizedPerturbedEquilibrium.Vacuum
        GPE = GeneralizedPerturbedEquilibrium
        ops = PE.perturbed_field_operators(pe.response)
        op = ops[1]
        grid = PE.field_grid(δB; nR=24, nZ=32)
        pts = PE.field_points([1.33, 1.45, 0.90], [0.0, 0.0, 0.0])
        vin = V.VacuumInput(ffs.equil, ffs.psilim, ffs.control.mtheta_vacuum, 1, ffs.mlow:ffs.mhigh, [1])

        @testset "Argument checks" begin
            for kw in ((; R_range=[2.0, 1.0], Z_range=[-1.0, 1.0]), (; R_range=[1.0, 2.0]), (; R_range=[-1.0, 2.0], Z_range=[-1.0, 1.0]), (; nR=1))
                @test_throws ArgumentError PE.field_grid(δB; kw...)
            end
            @test_throws ArgumentError PE.perturbed_field_operators(pe.response; mtheta=0)
            @test_throws ArgumentError PE.control_surface_flux(pe, :vbrzphi)
            @test_throws DimensionMismatch δB([1.0, 2.0], [0.0], [0.0, 0.0])
            @test_throws ArgumentError PE.save_to_hdf5(joinpath(dir, "x.h5"), δB; grid, parts=[:coil])
            @test_throws ArgumentError PE.save_to_hdf5(joinpath(dir, "x.h5"), δB; grid, parts=[:vbrzphi])
            @test_throws ArgumentError GPE.perturbed_fields_from_deck(Dict{String,Any}("PerturbedFields" => Dict{String,Any}("n_R" => 10)), dir)
            @test_throws ArgumentError GPE.perturbed_fields_from_deck(Dict{String,Any}("PerturbedFields" => Dict{String,Any}("parts" => ["vbrzphi"])), dir)
            other = PE.equilibrium_field(ffs; mtheta=ffs.control.mtheta_vacuum + 8)
            @test_throws ArgumentError δB.plasma + other
            other_surf = PE.MagneticField(δB.plasma.terms, V.PlasmaGeometry(copy(op.plasma.x) .+ 0.01, copy(op.plasma.z)),
                δB.plasma.helicity, δB.plasma.n_modes, δB.plasma.mtheta, (;))
            @test_throws ArgumentError δB.plasma + other_surf
            # singular_surfaces needs the singular coupling, off in this deck
            @test_throws ErrorException GPE.perturbed_fields_from_deck(
                Dict{String,Any}(
                    "PerturbedEquilibrium" => Dict{String,Any}("compute_singular_coupling" => false),
                    "PerturbedFields" => Dict{String,Any}("singular_surfaces" => true)), dir)
        end

        @testset "Operators cached on the response" begin
            @test PE.perturbed_field_operators(pe.response) === ops && haskey(pe.response.field_operators, ffs.control.mtheta_vacuum)
            # One operator set serves any perturbed equilibrium: the response is linear in the forcing
            pe2 = perturbed_equilibrium(pe.response, 2.0 * RMPField(joinpath(dir, "forcing.dat"); format="ascii"); verbose=false)
            @test PE.harmonics(PE.perturbed_field(pe2).plasma, grid).B_R ≈ 2 .* PE.harmonics(δB.plasma, grid).B_R rtol = 1e-10
            @test pe2.response.field_operators[ffs.control.mtheta_vacuum] === ops
        end

        H = PE.harmonics(δB.plasma, grid)
        @testset "Parts, regions and grid" begin
            @test size(H.B_R) == (24 * 32, 1) && H.n_modes == [1] && δB.coil === nothing
            @test count(==(1), H.region) > 0 && count(==(0), H.region) > 0
            @test all(iszero, H.B_R[H.region .== 0, :])
            # The default box pads the plasma: every edge point is vacuum
            region = reshape(H.region, 24, 32)
            @test all(==(1), vcat(region[[1, end], :][:], region[:, [1, end]][:]))
            # The plasma part is the vacuum field of the response minus the forcing; Fortran's surface flavors from the flux
            Φ = stack(PE.control_surface_flux(pe, w)[:, 1] for w in (:plasma, :surface_total, :surface_external))
            @test Φ[:, 1] ≈ Φ[:, 2] .- Φ[:, 3]
            f = V.vacuum_field(op, Φ, grid.R, grid.Z)
            @test f.B_R[:, 1] ≈ H.B_R[:, 1] && f.B_φ[:, 1] ≈ H.B_ϕ[:, 1] && f.region == H.region
            @test f.B_Z[:, 1] ≈ f.B_Z[:, 2] .- f.B_Z[:, 3] rtol = 1e-12
            # Inside the plasma total is b; outside it is plasma (no coils here)
            Ht = PE.harmonics(δB, grid)
            out = Ht.region .== 1
            @test Ht.B_R[out, :] == H.B_R[out, :] && !any(iszero, Ht.B_R[.!out, 1])
            @test PE.harmonics(δB.plasma, pts).region == [1, 1, 0]
        end

        # The callable is the real field at machine angles: Re[X·e^{inhφ}], B_φ = −h·B_ϕ, on points and grids alike
        @testset "Machine-angle synthesis" begin
            h = δB.plasma.helicity
            @test h == ffs.equil.params.bt_sign * ffs.equil.params.ip_sign
            φ = [0.0, 0.7, 2.1]
            Hp = PE.harmonics(δB, pts)
            B = δB(pts.R, φ, pts.Z)
            @test B.B_R ≈ real.(Hp.B_R[:, 1] .* cis.(h .* φ)) && B.B_φ ≈ -h .* real.(Hp.B_ϕ[:, 1] .* cis.(h .* φ)) && B.region == Hp.region
            G = δB(PE.field_grid(grid.axes...; φ))
            @test size(G.B_Z) == (24, 3, 32) && size(G.region) == (24, 32)
            P = δB(grid.R, fill(φ[2], length(grid.R)), grid.Z)
            @test vec(G.B_Z[:, 2, :]) ≈ P.B_Z
        end

        # T10: the plasma part's B·n̂ just outside S_p plus the forcing's, projected on the run's harmonics in the machine angle
        # (ζ = φ − ν), equals the interior reconstruction's b_n at psilim. Locks sign, phase and units (tesla) of the outputs.
        @testset "Exterior limit matches the interior b_n" begin
            c = op.plasma
            h = hypot.(c.dx_dθ, c.dz_dθ)
            nR, nZ = c.dz_dθ ./ h, -c.dx_dθ ./ h
            f = V.vacuum_field(op, PE.control_surface_flux(pe, :surface_total)[:, 1], c.x .+ 1e-7 .* nR, c.z .+ 1e-7 .* nZ)
            @test all(==(1), f.region)
            Bn = f.B_R[:, 1] .* nR .+ f.B_Z[:, 1] .* nZ
            ν = V.PlasmaGeometry(vin).ν
            M = length(c.x)
            θ = 2π .* (0:(M-1)) ./ M
            proj = [sum(Bn .* cis.(-(m .* θ) .- ν)) / M for m in ffs.mlow:ffs.mhigh]
            b_n = pe.b_n_modes[end, 1:ffs.mpert]
            @test norm(proj .- b_n) / norm(b_n) < 1e-4
        end

        # B₀ from ψ(R, Z) (Fortran eqbrzphi): inside, the flux map's field (J·B^θ = χ₁, B_ζ = F) times −ip_sign; machine B_φ is
        # bt_sign·|F|/R, and the poloidal field circulates with the current (B_Z < 0 on the outboard midplane for ip_sign > 0).
        # The Solov'ev deck has bt = ip = +1 (helicity +1).
        @testset "Equilibrium field" begin
            eq, p = ffs.equil, ffs.equil.params
            @test δB.equilibrium.n_modes == [0] && PE.equilibrium_field(ffs).n_modes == [0]
            # points of the flux map at known (ψ, θ)
            ψθ = vec([(ψ, θ) for ψ in (0.1, 0.5, 0.9), θ in (0.0, 0.25, 0.6)])
            x = map(ψθ) do q
                rf, η = sqrt(eq.rzphi_rsquared(q)), 2π * (q[2] + eq.rzphi_offset(q))
                (eq.ro + rf * cos(η), eq.zo + rf * sin(η))
            end
            H0 = PE.harmonics(δB.equilibrium, first.(x), last.(x))
            @test all(==(0), H0.region)
            χ1 = 2π * eq.psio
            ref = map(ψθ) do q
                g = GPE.Equilibrium.rzphi_primitives(eq, q...)
                (; rfac, r, jac) = GPE.Equilibrium.metric_from_primitives(eq.ro, q[2], g)
                η = 2π * (q[2] + g.deta)
                v21, v22 = g.r2_y / (2rfac), (1 + g.deta_y) * 2π * rfac
                -p.ip_sign .* ((cos(η) * v21 - sin(η) * v22) * χ1 / jac, (sin(η) * v21 + cos(η) * v22) * χ1 / jac, eq.profiles.F_spline(q[1]) / (2π * r))
            end
            Bmax = maximum(k -> hypot(ref[k]...), eachindex(ref))
            for (j, X) in enumerate((H0.B_R, H0.B_Z, H0.B_ϕ))
                @test maximum(abs, real.(X[:, 1]) .- getindex.(ref, j)) / Bmax < 1e-3
            end
            B = δB.equilibrium([eq.ro + 0.2], [0.0], [eq.zo])
            @test sign(B.B_φ[1]) == p.bt_sign && sign(B.B_Z[1]) == -p.ip_sign
            # outside, F at psilim and the vacuum ψ(R, Z)
            Hg = PE.harmonics(δB.equilibrium, grid)
            out = findall(==(1), Hg.region)
            @test real.(Hg.B_ϕ[out, 1]) .* grid.R[out] ≈ fill(-p.ip_sign * eq.profiles.F_spline(ffs.psilim) / 2π, length(out))
            @test PE.harmonics(δB.equilibrium + δB.total, pts).n_modes == [0, 1]
        end

        # Coil forcing on the same response: two n = 1 window-pane arrays outside the plasma
        panes(name, Z, I) = Dict{String,Any}("name" => name, "source" => "window_pane", "n_coils" => 6, "rz_corners" => [[1.5, Z[1]], [1.5, Z[2]]],
            "gap_fraction" => 0.15, "currents" => I)
        coils = [panes("upper", (0.05, 0.45), [1000.0, 500, -500, -1000, -500, 500]), panes("lower", (-0.45, -0.05), [1000.0, 0, -1000, -1000, 0, 1000])]
        ft = Dict{String,Any}("forcing_data_format" => "coil", "mtheta_coil" => 128, "nzeta_coil" => 32)
        rmp = RMPField(coils; mtheta_coil=128, nzeta_coil=32)
        pe_c = perturbed_equilibrium(pe.response, rmp; verbose=false)
        δC = PE.perturbed_field(pe_c)
        cfg = FT.CoilConfig(rmp.ctrl)
        coil_at(R, Z) = FT.coil_field_harmonic(pe_c.coil_sets, ffs.equil, cfg, 1, R, Z)
        Hc, Hp, Ht = (PE.harmonics(f, vcat(grid.R, pts.R), vcat(grid.Z, pts.Z)) for f in (δC.coil, δC.plasma, δC.total))

        @testset "Coil and total parts" begin
            out = Hc.region .== 1
            for k in (:B_R, :B_Z, :B_ϕ)
                @test getfield(Ht, k)[out, 1] ≈ getfield(Hp, k)[out, 1] .+ getfield(Hc, k)[out, 1] rtol = 1e-12
                @test !any(iszero, getfield(Ht, k)[.!out, 1])
            end
            # the coil part is given inside the plasma too, and is the coil field everywhere
            X = coil_at(pts.R, pts.Z)
            np = length(pts.R)
            @test Hc.B_R[(end-np+1):end, 1] ≈ X.B_R && Hc.B_ϕ[(end-np+1):end, 1] ≈ X.B_φ
            @test PE.control_surface_flux(pe_c, :surface_external)[:, 1] ≈ [m.amplitude for m in pe_c.forcing_modes] rtol = 1e-12
        end

        # Inside the plasma `total` is the response's b (Fortran brzphi): (R, Z) → (ψ, θ) inverts the equilibrium map, and B·n̂
        # just inside S_p, projected as in T10, is pe's b_n there.
        @testset "Total inside the plasma" begin
            eq = ffs.equil
            ψθ = [(ψ, θ) for ψ in (0.05, 0.4, 0.9), θ in (0.0, 0.3, 0.77)]
            x = [PE._rz(eq, p...) for p in ψθ]
            fc = PE._flux_coordinates(pe_c, vec(first.(x)), vec(last.(x)))
            @test maximum(abs, fc.psi .- vec(first.(ψθ))) < 1e-10 && maximum(abs, fc.theta .- vec(last.(ψθ))) < 1e-10
            @test maximum(fc.residual) < 1e-12

            c = op.plasma
            h = hypot.(c.dx_dθ, c.dz_dθ)
            nR, nZ = c.dz_dθ ./ h, -c.dx_dθ ./ h
            # millimetres inside S_p, where Newton steps clipped per component stalled on ρ_max (F43)
            for d in (2e-3, 2e-2)
                @test maximum(PE._flux_coordinates(pe_c, c.x .- d .* nR, c.z .- d .* nZ).residual) < 1e-12
            end
            @test_logs (:warn, r"off the equilibrium map") PE._flux_coordinates(pe_c, [c.x[1] + 0.01nR[1]], [c.z[1] + 0.01nZ[1]])
            # Magnetic axis core (ψ < psi_grid[1]): no false warning, metric clamped to psi_grid[1] so no 1/r blowup or drop
            ax_R, ax_Z = [eq.ro, eq.ro + 1e-4, PE._rz(eq, pe_c.psi_grid[1], 0.0)[1]], [eq.zo, eq.zo, PE._rz(eq, pe_c.psi_grid[1], 0.0)[2]]
            @test_logs PE._flux_coordinates(pe_c, ax_R, ax_Z)
            H_ax = PE.harmonics(δC.total, ax_R, ax_Z)
            B_ax = [sqrt(abs2(H_ax.B_R[k, 1]) + abs2(H_ax.B_Z[k, 1]) + abs2(H_ax.B_ϕ[k, 1])) for k in 1:3]
            @test all(isfinite, B_ax)
            @test B_ax[2] ≈ B_ax[3] rtol = 1e-2
            Rs, Zs = vcat(c.x .- 1e-7 .* nR, c.x .+ 1e-7 .* nR), vcat(c.z .- 1e-7 .* nZ, c.z .+ 1e-7 .* nZ)
            Hs, Hcs = PE.harmonics(δC.total, Rs, Zs), PE.harmonics(δC.coil, Rs, Zs)
            M = length(c.x)
            @test all(==(0), Hs.region[1:M]) && all(==(1), Hs.region[(M+1):end])
            ν = V.PlasmaGeometry(vin).ν
            θ = 2π .* (0:(M-1)) ./ M
            Bn(X, k) = X.B_R[k, 1] .* nR .+ X.B_Z[k, 1] .* nZ
            proj(k) = [sum(Bn(Hs, k) .* cis.(-(m .* θ) .- ν)) / M for m in ffs.mlow:ffs.mhigh]
            b_n = pe_c.b_n_modes[end, 1:ffs.mpert]
            @test norm(proj(1:M) .- b_n) / norm(b_n) < 1e-4
            # Continuity in the operators' flux harmonics Φ_m of b̃ = R|∂_θx|B·n̂ (the coil field's b̃ outside the m range is a
            # jump), up to the coil field's own harmonics against the forcing Φ_x
            Φ(X, k) = op.flux_basis \ (c.x .* h .* Bn(X, k))
            Φ_resp = PE.control_surface_flux(pe_c, :surface_total)[:, 1]
            Φ_x = PE.control_surface_flux(pe_c, :surface_external)[:, 1]
            @test norm(Φ(Hs, 1:M) .- Φ_resp) / norm(Φ_resp) < 1e-3
            @test norm((Φ(Hs, (M+1):2M) .- Φ(Hs, 1:M)) .- (Φ(Hcs, (M+1):2M) .- Φ_x)) / norm(Φ_resp) < 1e-3
        end

        # T8: the coil Φ_x continued into the plasma (interior potential) is the coil field there: locks the harmonic's
        # phase, toroidal angle and B_φ sign against Φ_x through an independent path. The deck's m range (-4:3) misses
        # most of the coil b_n, so a wide-m operator takes the coil Φ_x directly.
        @testset "Interior continuation of the coil flux equals the coil field" begin
            ms, M = -32:32, 512
            wide = FT.CoilConfig(; mtheta_coil=M, nzeta_coil=256)
            modes = FT.ForcingMode[]
            FT.compute_coil_forcing_modes!(modes, pe_c.coil_sets, ffs.equil, wide, 1, first(ms), last(ms);
                psi=ffs.psilim)
            opI = V.VacuumFieldOperator(V.VacuumInput(ffs.equil, ffs.psilim, M, 1, ms, [1]); n=1, compute_Iv=true)
            c, R0, Z0 = opI.plasma, ffs.equil.ro, ffs.equil.zo
            R_in = vec([R0 + s * (x - R0) for x in c.x[1:16:end], s in (0.3, 0.6)])
            Z_in = vec([Z0 + s * (z - Z0) for z in c.z[1:16:end], s in (0.3, 0.6)])
            f = V.vacuum_field(opI, [m.amplitude for m in modes], R_in, Z_in; interior=true)
            @test all(==(0), f.region)
            X = coil_at(R_in, Z_in)
            for (a, b) in ((f.B_R[:, 1], X.B_R), (f.B_Z[:, 1], X.B_Z), (f.B_φ[:, 1], X.B_φ))
                @test norm(a .- b) / norm(b) < 3e-3
            end
        end

        @testset "Coil part errors, leaves and defaults" begin
            pe_s = perturbed_equilibrium(pe.response, RMPField(pe_c.forcing_modes); verbose=false)
            @test PE.perturbed_field(pe_s).coil === nothing
            # A sum materializes leaf by leaf, as its forcing did
            pe_h = perturbed_equilibrium(pe.response, 0.5 * rmp + 0.5 * rmp; verbose=false)
            @test PE.harmonics(PE.perturbed_field(pe_h).coil, grid).B_R ≈ Hc.B_R[1:length(grid.R), :] rtol = 1e-12
            # The physical parts by default in the deck
            section = Dict{String,Any}("PerturbedFields" => Dict{String,Any}())
            @test GPE.perturbed_fields_from_deck(section, dir).parts == [:plasma]
            coil_deck = merge(section, Dict{String,Any}("ForcingTerms" => merge(ft, Dict{String,Any}("coil_set" => coils))))
            @test GPE.perturbed_fields_from_deck(coil_deck, dir).parts == [:plasma, :coil, :total]
        end

        @testset "Coil parts in HDF5" begin
            path = joinpath(dir, "coil_fields.h5")
            PE.save_to_hdf5(path, δC; grid, points=pts)
            h5open(path, "r") do h5
                g = h5["PerturbedFields"]
                @test isempty(_collect_metadata_violations(g))
                @test keys(g) ⊇ ["Plasma", "Coil", "Total", "Points", "Operator"] && !haskey(g, "Equilibrium")
                ng = length(grid.R)
                @test vec(read(g["Total/B_phi"])) == Ht.B_ϕ[1:ng, 1] && read(g["Points/Coil/B_R"])[:, 1] == Hc.B_R[(ng+1):end, 1]
                @test read(g["helicity"]) == δC.total.helicity
            end
        end

        @testset "HDF5 output" begin
            h5open(joinpath(dir, "gpec.h5"), "r") do h5
                g = h5["PerturbedFields"]
                @test isempty(_collect_metadata_violations(g))
                # Every group under PerturbedFields/ follows docs/development/hdf5-conventions.md CamelCase naming
                function check_camel(node)
                    for k in keys(node)
                        node[k] isa HDF5.Group || continue
                        @test occursin(r"^[A-Z][A-Za-z0-9]*$", k)
                        check_camel(node[k])
                    end
                end
                check_camel(g)
                @test keys(g) ⊇ ["Plasma", "Equilibrium", "Points", "Operator"]
                @test read(g["n"]) == [1] && read(g["R"]) == grid.axes[1] && vec(read(g["region"])) == H.region
                @test vec(read(g["Plasma/B_R"])) == H.B_R[:, 1]
                @test read(g["Equilibrium/B_phi"]) isa Matrix{Float64} && size(read(g["Equilibrium/B_Z"])) == (24, 32)
                # The plasma part rebuilt from the file alone reproduces the point-set fields
                f = PE.read_perturbed_field(h5)
                Hf = PE.harmonics(f, read(g["Points/R"]), read(g["Points/Z"]))
                @test Hf.B_R ≈ read(g["Points/Plasma/B_R"]) rtol = 1e-12
                @test Hf.region == read(g["Points/region"]) == [1, 1, 0]
            end
            # Re-saving to the same file overwrites PerturbedFields/ cleanly
            h5open(joinpath(dir, "gpec.h5"), "r+") do h5
                PE.save_to_hdf5(h5, δB; grid, points=pts, parts=[:plasma, :equilibrium])
                @test haskey(h5["PerturbedFields"], "Plasma") && haskey(h5["PerturbedFields"], "Equilibrium")
            end
        end

        # The deck records [PerturbedFields], and replaying the run's gpec.h5 reproduces its fields
        @testset "Deck record and replay" begin
            inputs = TOML.parsefile(joinpath(dir, "gpec.toml"))
            deck = GPE.parse_deck(inputs, dir)
            recorded = GPE.deck_inputs(deck, GPE.equilibrium_config(inputs, dir), GPE.analytic_config(inputs))
            @test GPE.parse_deck(TOML.parse(sprint(TOML.print, recorded)), dir).perturbed_fields == deck.perturbed_fields
            replay = GPE.main([joinpath(dir, "gpec.h5"), "--output-dir", joinpath(dir, "replay")])
            @test PE.harmonics(replay.perturbed_field.plasma, grid).B_R ≈ H.B_R
            @test PE.harmonics(replay.perturbed_field.plasma, pts).B_R ≈ PE.harmonics(δB.plasma, pts).B_R
            h5open(f -> (@test read(f["PerturbedFields/Equilibrium/B_R"]) ≈ h5read(joinpath(dir, "gpec.h5"), "PerturbedFields/Equilibrium/B_R")),
                joinpath(dir, "replay", "gpec_rerun.h5"))
        end
    end
end

# Solov'ev example matched to the Fortran vsbrzphi reference (test_data/solovev_vsbrzphi_fortran.txt), singular coupling on
@testset "Resonant fields" begin
    mktempdir() do dir
        src = joinpath(@__DIR__, "..", "examples", "Solovev_ideal_example")
        foreach(name -> cp(joinpath(src, name), joinpath(dir, name)), readdir(src))
        inputs = TOML.parsefile(joinpath(dir, "gpec.toml"))
        foreach(k -> delete!(inputs, k), ("Wall", "LocalStability", "Ballooning", "ErrorFields", "KineticForces", "PerturbedFields"))
        write_forcing(dir)
        inputs["Run"]["verbose"] = false
        inputs["Equilibrium"]["psihigh"], inputs["Equilibrium"]["mpsi"], inputs["Equilibrium"]["grid_type"] = 0.99999, 16, "core_edge_packed"
        f = inputs["ForceFreeStates"]
        f["delta_mlow"], f["delta_mhigh"], f["mtheta_vacuum"] = 0, 0, 64
        inputs["ForcingTerms"] = Dict{String,Any}("forcing_data_file" => "forcing.dat", "forcing_data_format" => "ascii")
        inputs["PerturbedEquilibrium"] = Dict{String,Any}("compute_singular_coupling" => true)
        inputs["PerturbedFields"] = Dict{String,Any}("nR" => 12, "nZ" => 14, "R_range" => [0.6, 1.4], "Z_range" => [-0.6, 0.6],
            "parts" => ["plasma"], "singular_surfaces" => true)
        open(io -> TOML.print(io, inputs), joinpath(dir, "gpec.toml"), "w")
        run = GeneralizedPerturbedEquilibrium.main([dir])
        pe, ffs, resp, rf = run.pe, run.ffs, run.pe.response, run.resonant_fields
        V = GeneralizedPerturbedEquilibrium.Vacuum
        GPE = GeneralizedPerturbedEquilibrium
        @test resp.rational_m_res == [2, 3] && resp.rational_n == [1, 1]
        grid = PE.field_grid(range(0.6, 1.4; length=12), range(-0.6, 0.6; length=14))

        @testset "Argument checks" begin
            @test_throws ArgumentError resonant_fields(pe; rows=[3])
            @test_throws ArgumentError resonant_fields(pe; rows=Int[])
            @test_throws ArgumentError resonant_fields(pe; mtheta=0)
        end

        @testset "Rows and labels" begin
            @test length(rf) == 2 && [f.label.m for f in rf] == [2, 3] && [f.label.row for f in rf] == [1, 2]
            @test [f.label.psi for f in rf] == resp.rational_psi && [f.label.current for f in rf] == pe.resonant_current
            H = PE.harmonics(rf[1], grid)
            @test H.n_modes == [1] && all(!iszero, H.B_R)
            @test PE.harmonics(resonant_fields(pe; rows=[1])[1], grid).B_R ≈ H.B_R rtol = 1e-12
            L_ref = PE.calc_surface_inductance(ffs.equil, resp.rational_psi[1], ffs.control.mtheta_vacuum, ffs.mlow:ffs.mhigh, resp.rational_n[1])
            flux_ref = L_ref[:, resp.rational_m_res[1]-ffs.mlow+1] .* (-pe.resonant_current[1] / (2π * resp.rational_n[1]))
            @test PE._surface_source(rf[1]).flux[][:, 1] ≈ flux_ref rtol = 1e-12
        end

        # T9: a current sheet on ψ_s: B·n̂ continuous across it, and the jump of χ is μ₀I/(2πn) in the resonant harmonic only
        # (projected in the machine angle as in T10); Fortran's interior 2S[b] fails both at the 1e-1 level (F22).
        @testset "Sheet jump conditions" begin
            μ₀ = 4π * 1e-7
            for row in 1:2
                m = resp.rational_m_res[row]
                c = V.PlasmaGeometry(V.VacuumInput(ffs.equil, resp.rational_psi[row], 64, 1, ffs.mlow:ffs.mhigh, [1]))
                h = hypot.(c.dx_dθ, c.dz_dθ)
                nR, nZ = c.dz_dθ ./ h, -c.dx_dθ ./ h
                Rs, Zs = vcat(c.x .+ 1e-7 .* nR, c.x .- 1e-7 .* nR), vcat(c.z .+ 1e-7 .* nZ, c.z .- 1e-7 .* nZ)
                H = PE.harmonics(rf[row], Rs, Zs)
                M = length(c.x)
                Bn = H.B_R[:, 1] .* vcat(nR, nR) .+ H.B_Z[:, 1] .* vcat(nZ, nZ)
                @test maximum(abs, Bn[1:M] .- Bn[(M+1):end]) / maximum(abs, Bn) < 1e-5
                # the sheet's own potentials (the source's operator and flux)
                src = rf[row].terms[1][1]
                out, ins = (V.vacuum_field(src.ops[][1], src.flux[], Rs, Zs; interior) for interior in (false, true))
                χ = out.χ[:, 1] .+ ins.χ[:, 1]
                jump = χ[1:M] .- χ[(M+1):end]
                θ = 2π .* (0:(M-1)) ./ M
                proj = [sum(jump .* cis.(-(k .* θ) .- c.ν)) for k in ffs.mlow:ffs.mhigh] ./ M
                @test maximum(abs, proj[(ffs.mlow:ffs.mhigh) .!= m]) / abs(proj[m-ffs.mlow+1]) < 1e-4
                @test proj[m-ffs.mlow+1] ≈ μ₀ * pe.resonant_current[row] / (2π * resp.rational_n[row]) rtol = 1e-4
            end
        end

        @testset "HDF5 output" begin
            h5open(joinpath(dir, "gpec.h5"), "r") do h5
                g = h5["PerturbedFields/Singular"]
                @test isempty(_collect_metadata_violations(g))
                @test read(g["row"]) == [1, 2] && read(g["m"]) == [2, 3] && read(g["current"]) == pe.resonant_current
                @test vec(read(g["B_Z"])[:, :, 2]) == PE.harmonics(rf[2], grid).B_Z[:, 1]
                @test read(g["flux"])[:, 1] == rf[1].terms[1][1].flux[][:, 1]
            end
        end

        # The deck records singular_surfaces, and replaying the run's gpec.h5 reproduces its fields
        @testset "Deck record and replay" begin
            deck = GPE.parse_deck(inputs, dir)
            recorded = GPE.deck_inputs(deck, GPE.equilibrium_config(inputs, dir), GPE.analytic_config(inputs))
            @test GPE.parse_deck(TOML.parse(sprint(TOML.print, recorded)), dir).perturbed_fields == deck.perturbed_fields
            replay = GPE.main([joinpath(dir, "gpec.h5"), "--output-dir", joinpath(dir, "replay")])
            @test PE.harmonics(replay.resonant_fields[2], grid).B_R ≈ PE.harmonics(rf[2], grid).B_R
        end

        # Fortran vsbrzphi outside ψ_s, driven by Fortran's own singular currents: the field step alone (at this deck's mpsi 16
        # the q = 2 current is unconverged in both codes; they agree at mpsi 128). Map: Fortran = conj(B_R, B_Z, −B_φ).
        @testset "Fortran vsbrzphi outside the surface" begin
            ref = filter(l -> !startswith(l, "#"), readlines(joinpath(@__DIR__, "test_data", "solovev_vsbrzphi_fortran.txt")))
            a = reduce(hcat, [parse.(Float64, split(l)) for l in ref])'
            pe.resonant_current .= [-0.247309200 + 1.57097201im, 1.86964351 - 11.9511100im]
            for (row, f) in enumerate(resonant_fields(pe))
                k = a[:, 1] .== row
                H = PE.harmonics(f, a[k, 2], a[k, 3])
                F = a[k, 4:2:9] .+ im .* a[k, 5:2:9]
                ours = hcat(conj.(H.B_R[:, 1]), conj.(H.B_Z[:, 1]), -conj.(H.B_ϕ[:, 1]))
                @test maximum(abs, ours .- F) / maximum(abs, F) < 1e-3
            end
        end
    end
end
