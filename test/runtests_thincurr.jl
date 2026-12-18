using Test
using HDF5
using LinearAlgebra
using GeneralizedPerturbedEquilibrium
using GeneralizedPerturbedEquilibrium.ForcingTerms

const MU0_TC = 4π * 1e-7

# Surface current K = n̂ × ∇χ of each triangle from a stream function χ on its vertices, as ThinCurr builds it: divergence
# free in each triangle, with the normal component continuous across every edge. χ may be multivalued around a hole, so
# each triangle takes its vertex values from `chi(c, k)`.
function stream_currents(V, T, chi)
    K = zeros(3, size(T, 2))
    for c in axes(T, 2)
        p = [V[:, T[k, c]] for k in 1:3]
        normal = cross(p[2] - p[1], p[3] - p[1])
        area2 = norm(normal)
        n = normal / area2
        grad = sum(chi(c, k) * cross(n, p[mod1(k + 2, 3)] - p[mod1(k + 1, 3)]) / area2 for k in 1:3)
        K[:, c] = cross(n, grad)
    end
    return K
end

# A torus of major radius R0 and minor radius a, nφ × nθ quads split into outward triangles, carrying the poloidal
# current of χ = K0·R0·φ: |K| = K0·R0/R, the surface current of a toroidal solenoid.
function poloidal_shell(R0, a, nφ, nθ, K0)
    idx(i, j) = mod(i, nφ) * nθ + mod(j, nθ) + 1
    V = zeros(3, nφ * nθ)
    for i in 0:nφ-1, j in 0:nθ-1
        φ, θ = 2π * i / nφ, 2π * j / nθ
        V[:, idx(i, j)] = [(R0 + a * cos(θ)) * cos(φ), (R0 + a * cos(θ)) * sin(φ), a * sin(θ)]
    end
    T = reduce(hcat, [[idx(i, j), idx(i + 1, j), idx(i + 1, j + 1)] for i in 0:nφ-1, j in 0:nθ-1])
    T = hcat(T, reduce(hcat, [[idx(i, j), idx(i + 1, j + 1), idx(i, j + 1)] for i in 0:nφ-1, j in 0:nθ-1]))
    # φ of each vertex, unwrapped within a triangle relative to its first vertex.
    phi(v) = atan(V[2, v], V[1, v])
    chi(c, k) = K0 * R0 * (phi(T[1, c]) + rem2pi(phi(T[k, c]) - phi(T[1, c]), RoundNearest))
    return V, T, stream_currents(V, T, chi)
end

# A flat strip of width w along the circle of radius rc about (0, 0, zc), in the plane with normal n_p, carrying the
# current I counterclockwise about n_p; and the filament along its centre line.
function current_strip(rc, zc, n_p, w, I, nseg)
    u = normalize(cross(n_p, [0.0, 1.0, 0.0]))
    v = cross(n_p, u)
    t = 2π .* (0:nseg-1) ./ nseg
    inner = reduce(hcat, [[0, 0, zc] .+ (rc - w / 2) .* (cos(s) .* u .+ sin(s) .* v) for s in t])
    outer = reduce(hcat, [[0, 0, zc] .+ (rc + w / 2) .* (cos(s) .* u .+ sin(s) .* v) for s in t])
    V = hcat(inner, outer)
    T = reduce(hcat, [[k, nseg + k, nseg + mod1(k + 1, nseg)] for k in 1:nseg])
    T = hcat(T, reduce(hcat, [[k, nseg + mod1(k + 1, nseg), mod1(k + 1, nseg)] for k in 1:nseg]))
    K = stream_currents(V, T, (c, k) -> T[k, c] > nseg ? I : 0.0)     # χ steps by I across the strip
    line = reduce(hcat, [[0, 0, zc] .+ rc .* (cos(s) .* u .+ sin(s) .* v) for s in [t; 2π]])
    filament = ForcingTerms.CoilSet("filament", 1, 1, 1.0, nseg + 1, reshape(line[1, :], 1, 1, :), reshape(line[2, :], 1, 1, :), reshape(line[3, :], 1, 1, :), [I])
    return V, T, K, filament
end

# A ThinCurr plot file in the native layout (h5py order is the transpose of these Julia arrays).
function write_plot_file(path, V, T, groups)
    h5open(path, "w") do f
        f["thincurr/smesh/R"] = Float32.(V)
        f["thincurr/smesh/LC"] = Int32.(T .- 1)
        for (group, time, tags) in groups
            for (tag, K) in tags
                f["thincurr/smesh/$group/$tag"] = Float32.(K)
                HDF5.attrs(f["thincurr/smesh/$group/$tag"])["CENTERING"] = "Cell"
                HDF5.attrs(f["thincurr/smesh/$group/$tag"])["TYPE"] = "Vector"
            end
            isnan(time) || (f["thincurr/smesh/$group/TIME"] = [time])
        end
    end
    return path
end

thincurr_field(src, R, φ, Z; sign=1.0) =
    (B = (zeros(length(R)), zeros(length(R)), zeros(length(R))); ForcingTerms.compute_thincurr_field!(B..., R, φ, Z, src, sign); B)

@testset "ThinCurr surface currents" begin
    @testset "a toroidal solenoid shell: B_φ = −μ₀K₀R₀/R inside, zero outside, converging at second order" begin
        R0, a, K0 = 2.0, 0.5, 1e4
        R = [R0 - 0.3a, R0, R0 + 0.3a, R0 - 1.6a, R0 + 1.6a, R0]
        Z = [0.0, 0.2a, 0.0, 0.0, 0.0, 1.5a]
        φ = [0.1, 1.3, 2.9, 0.4, 4.0, 5.5]
        inside = 1:3
        exact = [k in inside ? -MU0_TC * K0 * R0 / R[k] : 0.0 for k in eachindex(R)]
        misfit(n) =
            let (V, T, K) = poloidal_shell(R0, a, 2n, n, K0)
                B = thincurr_field(ThinCurrCurrents("shell", V, T, K, 1, NaN), R, φ, Z)
                maximum(abs.(B[2] .- exact)) + maximum(abs, B[1]) + maximum(abs, B[3])
            end
        coarse, fine = misfit(24), misfit(48)
        @test fine < 2e-3 * MU0_TC * K0
        @test coarse / fine > 3
    end

    @testset "a thin strip drives the field of its centre-line filament, and reverses with the plasma current" begin
        EQ = GeneralizedPerturbedEquilibrium.Equilibrium
        gfile = joinpath(@__DIR__, "..", "examples", "DIIID-like_ideal_example", "TkMkr_D3Dlike_Hmode.geqdsk")
        equil = EQ.PlasmaEquilibrium(
            EQ.EquilibriumConfig(; eq_filename=gfile, eq_type="efit", jac_type="hamada",
                grid_type="core_edge_packed", psilow=0.01, psihigh=0.995, mpsi=64, mtheta=256)
        )
        # A tilted loop outboard of the plasma drives n = 1.
        V, T, K, filament = current_strip(2.45, 0.1, normalize([sin(0.15), 0.0, cos(0.15)]), 0.01, 1e3, 720)
        cfg = ForcingTerms.CoilConfig(; mtheta_coil=128, nzeta_coil=64)
        psi = equil.rzphi_xs[end]
        src = ThinCurrCurrents("strip", V, T, K, equil.params.ip_sign, NaN)
        strip = thincurr_forcing_modes(src, 1.0, equil, cfg, 1, -10, 20; psi)
        coil = ForcingTerms.coil_forcing_modes([filament], ForcingTerms.CoilForcingGrid(equil, cfg, 1; psi), 1, -10, 20)
        a_strip, a_coil = [m.amplitude for m in strip], [m.amplitude for m in coil]
        @test maximum(abs, a_coil) > 0
        @test maximum(abs.(a_strip .- a_coil)) < 1e-3 * maximum(abs, a_coil)
        reversed = thincurr_forcing_modes(src, -1.0, equil, cfg, 1, -10, 20; psi)
        @test [m.amplitude for m in reversed] == -a_strip
        @test_throws "lies on a triangle" thincurr_field(src, [hypot(V[1, 1], V[2, 1])], [atan(V[2, 1], V[1, 1])], [V[3, 1]])
        # A zero-area triangle carries no current and is skipped.
        degenerate = ThinCurrCurrents("strip", V, hcat(T, [1, 2, 2]), hcat(K, [1e3, 0.0, 0.0]), equil.params.ip_sign, NaN)
        @test [m.amplitude for m in thincurr_forcing_modes(degenerate, 1.0, equil, cfg, 1, -10, 20; psi)] ≈ a_strip rtol = 1e-12
    end

    @testset "reading a ThinCurr plot file: static and transient groups" begin
        dir = mktempdir()
        V, T, K = poloidal_shell(2.0, 0.5, 8, 4, 1.0)
        path = write_plot_file(joinpath(dir, "oft_xdmf.0001.h5"), V, T,
            [("0000", NaN, ["static_a" => K, "static_b" => 2K]), ("0001", 0.0, ["J" => 0K]), ("0002", 0.1, ["J" => K]), ("0003", 0.2, ["J" => 3K])])
        static = read_thincurr(path; tags=["static_a", "static_b"], ip_sign=-1, name="vv")
        @test static.name == "vv" && static.ip_sign == -1 && isnan(static.time)
        @test static.triangles == T
        @test static.vertices ≈ V rtol = 1e-6
        @test static.current_density ≈ 3K rtol = 1e-6
        step = read_thincurr(path; time=0.13, ip_sign=1)
        @test step.time ≈ 0.1
        @test step.current_density ≈ K rtol = 1e-6
        @test read_thincurr(path; time=0.2, ip_sign=1).current_density ≈ 3K rtol = 1e-6
        @test_throws "no saved step" read_thincurr(path; time=0.5, ip_sign=1)
        @test_throws "saved in 3 groups" read_thincurr(path; ip_sign=1)
        @test_throws "no group" read_thincurr(path; tags=["missing"], ip_sign=1)
        @test_throws "ip_sign must be" read_thincurr(path; tags=["static_a"], ip_sign=0)
        h5open(path, "r+") do f
            f["thincurr/smesh/0000/nodal"] = Float32.(V)
            HDF5.attrs(f["thincurr/smesh/0000/nodal"])["CENTERING"] = "Node"
        end
        @test_throws "not a cell-centred vector field" read_thincurr(path; tags=["nodal"], ip_sign=1)
    end

    @testset "a ForcingField leaf, from the API and from a deck" begin
        GPEC = GeneralizedPerturbedEquilibrium
        dir = mktempdir()
        V, T, K = poloidal_shell(2.0, 0.5, 8, 4, 1.0)
        write_plot_file(joinpath(dir, "vv.h5"), V, T, [("0000", NaN, ["total" => K])])
        leaf = ForcingField(read_thincurr(joinpath(dir, "vv.h5"); tags=["total"], ip_sign=-1, name="vv"); nzeta_coil=64)
        @test leaf isa GPEC.ForcingTerms.ForcingThinCurr && leaf.nzeta == 64 && leaf.mtheta == 480 && leaf.groups == [""]
        @test (2im * leaf).scale == 2im && repr(leaf) == "ForcingField(ThinCurr currents vv)"
        block = Dict{String,Any}("name" => "vv", "h5_file" => "vv.h5", "tags" => ["total"], "ip_sign" => -1, "group" => "wall")
        ctrl = GPEC.forcing_terms_control(Dict{String,Any}("ForcingTerms" => Dict{String,Any}("mtheta_coil" => 96, "thincurr" => [block])), dir)
        field = ForcingField(ctrl)
        @test field isa GPEC.ForcingTerms.ForcingThinCurr && field.mtheta == 96 && field.groups == ["wall"]
        @test only(field.sources).current_density == leaf.sources[1].current_density && only(field.sources).ip_sign == -1
        @test GPEC._forcing_table(ctrl)["thincurr"][1]["h5_file"] == joinpath(dir, "vv.h5")
        @test_throws "needs ip_sign" ForcingField(
            GPEC.forcing_terms_control(
                Dict{String,Any}("ForcingTerms" => Dict{String,Any}("thincurr" => [Dict{String,Any}("name" => "vv", "h5_file" => "vv.h5", "tags" => ["total"])])), dir)
        )
        @test_throws "unknown keys" GPEC.ForcingTerms._parse_thincurr_config(Dict{String,Any}("name" => "x", "tag" => "J"))
    end
end
