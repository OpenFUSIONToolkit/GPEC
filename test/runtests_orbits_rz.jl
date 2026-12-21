using TOML
using Printf
using Roots
using FastInterpolations

@testset "KineticForces guiding-center orbits in (R, Z)" begin
    GPEC = GeneralizedPerturbedEquilibrium
    KF = GPEC.KineticForces
    template = joinpath(@__DIR__, "test_data", "regression_solovev_kinetic_calculated")
    function solovev(; eq=Dict())
        deck = TOML.parsefile(joinpath(template, "gpec.toml"))
        merge!(deck["Equilibrium"], eq)
        return deck, GPEC.Equilibrium.PlasmaEquilibrium(GPEC.equilibrium_config(deck, template), GPEC.analytic_config(deck))
    end
    mass, chrg = 2 * KF.mp, KF.e
    keV = 1e3 * KF.e

    @testset "matches the flux-coordinate pusher inside ψ_lim" begin
        # Fine flux grids, so the flux-coordinate tables are not the limit of the agreement.
        _, equil = solovev(; eq=Dict("mpsi" => 64, "mtheta" => 1024))
        g = KF.guiding_center_field(equil)
        c = KF.cylindrical_orbit_field(equil, g)
        for (ψ0, frac, x, σ) in ((0.3, 0.3, 1.0, 1), (0.6, 0.9, 1.0, -1), (0.6, 0.995, 10.0, 1), (0.85, 0.9, 10.0, -1))
            lam = frac * g.bo / g.B((ψ0, 0.0))
            a = KF.guiding_center_orbit(g, ψ0, lam, x * keV, σ; mass, chrg)
            b = KF.guiding_center_orbit_rz(c, g.R((ψ0, 0.0)), g.Z((ψ0, 0.0)), lam, x * keV, σ; mass, chrg)
            @test a.status == b.status
            @test b.tau ≈ a.tau rtol = 1e-5
            @test b.wphi ≈ a.wphi rtol = 1e-5
            @test b.psibar ≈ a.psibar atol = 1e-6
            @test b.energy_error < 1e-8
            @test b.pphi_error < 1e-8
        end
        # With a sheared E×B rotation R₀ω_E ~ v_t, including orbits trapped by it (θ̇ reverses, v∥ does not).
        T = 1.0 * keV
        vt = sqrt(2T / mass)
        gE = KF.guiding_center_field(equil; omegaE=ψ -> vt / g.ro * (0.5 + ψ))
        cE = KF.cylindrical_orbit_field(equil, gE)
        for (ψ0, lam, σ) in ((0.5, 0.2, -1), (0.5, 0.2, 1), (0.7, 0.9 * gE.bo / gE.B((0.7, 0.0)), 1))
            a = KF.guiding_center_orbit(gE, ψ0, lam, T, σ; mass, chrg)
            b = KF.guiding_center_orbit_rz(cE, gE.R((ψ0, 0.0)), gE.Z((ψ0, 0.0)), lam, T, σ; mass, chrg)
            @test a.status == b.status
            @test b.tau ≈ a.tau rtol = 1e-5
            @test b.wphi ≈ a.wphi rtol = 1e-5
            @test b.energy_error < 1e-8
        end
    end

    # Past ψ_N = 1 the Solov'ev ψ is the same closed-form polynomial, so the orbit is checked against that polynomial:
    # the P_φ contour by root finding, its period by ∮dϑ/ϑ̇, its banana tips by v∥ = 0, and wall strikes by the contour.
    deck, equil = solovev()
    g = KF.guiding_center_field(equil)
    c0 = KF.cylindrical_orbit_field(equil, g)
    # The same field with a sheared potential, continued linearly past the last flux surface.
    gE = KF.guiding_center_field(equil; omegaE=ψ -> 2e5 * (0.5 + ψ))
    cE = KF.cylindrical_orbit_field(equil, gE)
    C, G = Ref{Any}(c0), Ref{Any}(g)
    sv = deck["Solovev"]
    e, a, r0 = sv["elongation"], sv["a"], sv["r0"]
    psio = e * r0 * a^2 / (2 * sv["q0"] * r0)
    psifac, efac = psio / (a * r0)^2, 1 / e^2
    @test psio ≈ C[].psio rtol = 1e-12
    function exact(R, Z)
        ψ = psio - psifac * (efac * R^2 * Z^2 + (R^2 - r0^2)^2 / 4)
        ψr, ψz = -psifac * (2efac * R * Z^2 + R * (R^2 - r0^2)), -psifac * 2efac * R^2 * Z
        ψrr, ψrz, ψzz = -psifac * (2efac * Z^2 + 3R^2 - r0^2), -psifac * 4efac * R * Z, -psifac * 2efac * R^2
        s, F = C[].s, C[].F_edge
        BR, BZ, Bφ = -s * ψz / R, s * ψr / R, F / R
        BR_r, BR_z, BZ_r, Bφ_r = -s * (ψrz / R - ψz / R^2), -s * ψzz / R, s * (ψrr / R - ψr / R^2), -F / R^2
        BZ_z = s * ψrz / R
        B = sqrt(BR^2 + Bφ^2 + BZ^2)
        B_r, B_z = (BR * BR_r + Bφ * Bφ_r + BZ * BZ_r) / B, (BR * BR_z + BZ * BZ_z) / B
        cR, cφ, cZ = B_z * Bφ / B^2, (BR_z - BZ_r) / B - (B_z * BR - B_r * BZ) / B^2, (Bφ_r + Bφ / R) / B - B_r * Bφ / B^2
        return (; ψN=1 - ψ / psio, ψN_r=-ψr / psio, ψN_z=-ψz / psio, B, B_r, B_z, BR, Bφ, BZ, cR, cφ, cZ, F)
    end
    Φ(ψN) = KF._rz_phi(C[], ψN)
    vpar_of(R, Z, H0, mu, σ) = (f = exact(R, Z);
    k = 2 * (H0 - mu * f.B - chrg * Φ(f.ψN)) / mass;
    k < 0 ? NaN : σ * sqrt(k))
    Pphi(R, Z, vp) = (f = exact(R, Z); mass * vp * f.F / f.B - chrg * C[].s * psio * f.ψN)
    function thetadot(R, Z, vpar, mu)
        f = exact(R, Z)
        k = mass * vpar / chrg
        bR, bφ, bZ = f.BR / f.B, f.Bφ / f.B, f.BZ / f.B
        BsR, Bsφ, BsZ = f.BR + k * f.cR, f.Bφ + k * f.cφ, f.BZ + k * f.cZ
        Bsp = bR * BsR + bφ * Bsφ + bZ * BsZ
        dΦ = KF._rz_dphi(C[], f.ψN)
        HR, HZ = mu * f.B_r + chrg * dΦ * f.ψN_r, mu * f.B_z + chrg * dΦ * f.ψN_z
        Rd, Zd = (vpar * BsR + bφ * HZ / chrg) / Bsp, (vpar * BsZ - bφ * HR / chrg) / Bsp
        dr, dz = R - C[].ro, Z - C[].zo
        return (dr * Zd - dz * Rd) / (dr^2 + dz^2)
    end
    function launch(ψ0, frac, x, σ)
        R0, Z0 = g.R((ψ0, 0.0)), g.Z((ψ0, 0.0))
        E = x * keV
        lam = frac * C[].bo / exact(R0, Z0).B
        mu = lam * E / C[].bo
        vp = σ * sqrt(2E / mass * (1 - lam * exact(R0, Z0).B / C[].bo))
        return (; R0, Z0, E, lam, mu, H0=0.5mass * vp^2 + mu * exact(R0, Z0).B + chrg * Φ(exact(R0, Z0).ψN), P0=Pphi(R0, Z0, vp))
    end
    function contour(l, σ; N=256)
        ρ = hypot(l.R0 - C[].ro, l.Z0 - C[].zo)
        pts = NTuple{2,Float64}[]
        for ϑ in range(0, 2π; length=N + 1)[1:N]
            ρ = find_zero(r -> (Pphi(C[].ro + r * cos(ϑ), C[].zo + r * sin(ϑ), vpar_of(C[].ro + r * cos(ϑ), C[].zo + r * sin(ϑ), l.H0, l.mu, σ)) - l.P0) / (chrg * psio), ρ,
                Order1(); atol=1e-14)
            push!(pts, (C[].ro + ρ * cos(ϑ), C[].zo + ρ * sin(ϑ)))
        end
        return pts
    end
    ellipse(A) = (t = range(0, 2π; length=801); [C[].ro .+ A .* cos.(t) C[].zo .+ e * A .* sin.(t)])

    # Φ continues linearly past its last knot, so d²Φ/dψ² jumps there: the integrator loses order at that crossing and
    # the reference's periodic trapezoid converges only algebraically, hence the finer reference and looser energy bound.
    for (cf, gf, label, N, etol) in ((c0, g, "no potential", 256, 1e-8), (cE, gE, "sheared potential", 4096, 1e-7))
        C[], G[] = cf, gf
        @testset "$label" begin
            @testset "passing orbits past ψ_N = 1: period and wall strikes" begin
                for (ψ0, frac, x, σ) in ((0.85, 0.3, 10.0, 1), (0.9, 0.2, 10.0, 1))
                    l = launch(ψ0, frac, x, σ)
                    o = KF.guiding_center_orbit_rz(C[], l.R0, l.Z0, l.lam, l.E, σ; mass, chrg)
                    pts = contour(l, σ; N)
                    τref = 2π / length(pts) * sum(1 / abs(thetadot(R, Z, vpar_of(R, Z, l.H0, l.mu, σ), l.mu)) for (R, Z) in pts)
                    @test o.status == :passing
                    @test o.psi_range[2] > 1.05
                    @test o.tau ≈ τref rtol = 1e-7
                    @test o.psi_range[2] ≈ maximum(exact(R, Z).ψN for (R, Z) in pts) atol = 1e-3
                    @test o.energy_error < etol
                    @test o.pphi_error < etol
                    extent = maximum(sqrt((R - C[].ro)^2 + ((Z - C[].zo) / e)^2) for (R, Z) in pts)
                    inner = KF.cylindrical_orbit_field(equil, G[]; wall=ellipse(0.98 * extent))
                    outer = KF.cylindrical_orbit_field(equil, G[]; wall=ellipse(1.02 * extent))
                    @test KF.guiding_center_orbit_rz(inner, l.R0, l.Z0, l.lam, l.E, σ; mass, chrg).status == :wall
                    @test KF.guiding_center_orbit_rz(outer, l.R0, l.Z0, l.lam, l.E, σ; mass, chrg).status == :passing
                end
            end

            @testset "trapped orbits past ψ_N = 1: banana tips" begin
                for (ψ0, frac, x, σ) in ((0.9, 0.9, 10.0, 1), (0.85, 0.95, 20.0, 1))
                    l = launch(ψ0, frac, x, σ)
                    o = KF.guiding_center_orbit_rz(C[], l.R0, l.Z0, l.lam, l.E, σ; mass, chrg)
                    @test o.status == :trapped
                    @test o.psi_range[2] > 1.2
                    sol, ts = o.sol, o.sol.t
                    i = findfirst(k -> sign(sol.u[k][4]) != sign(sol.u[k+1][4]), 1:(length(ts)-1))
                    tip = sol(find_zero(t -> sol(t)[4], (ts[i], ts[i+1]), Bisection(); xatol=1e-14))
                    ψtip = -l.P0 / (chrg * C[].s * psio)
                    @test ψtip > 1
                    @test exact(tip[1], tip[2]).ψN ≈ ψtip atol = 1e-7
                    @test l.mu * exact(tip[1], tip[2]).B ≈ l.H0 - chrg * Φ(ψtip) rtol = 1e-7
                end
            end
        end
    end

    @testset "wall choice" begin
        C[] = c0
        @test KF.orbit_wall(equil) === nothing
        @test KF.orbit_wall(equil; fallback=ellipse(0.4)) == ellipse(0.4)
        @test KF.orbit_wall(equil; fallback=ellipse(0.4) .+ [2.0 0.0]) === nothing
    end

    @testset "leaving the ψ grid is a box loss" begin
        C[] = c0
        l = launch(0.9, 0.2, 20.0, 1)
        @test KF.guiding_center_orbit_rz(c0, l.R0, l.Z0, l.lam, l.E, 1; mass, chrg).status == :box
    end

    @testset "DIII-D-like orbits with the g-file limiter" begin
        # A cornered wall, an X-point and F(ψ) that switches to its vacuum value outside the LCFS.
        dir = joinpath(@__DIR__, "..", "examples", "DIIID-like_ideal_example")
        ddeck = TOML.parsefile(joinpath(dir, "gpec.toml"))
        dequil = GPEC.Equilibrium.PlasmaEquilibrium(GPEC.equilibrium_config(ddeck, dir), GPEC.analytic_config(ddeck))
        dg = KF.guiding_center_field(dequil)
        lim = dequil.ingest.limiter_rz
        @test KF.orbit_wall(dequil) == lim
        dc = KF.cylindrical_orbit_field(dequil, dg; wall=lim)
        wall = KF.WallPolygon(lim)
        status = Symbol[]
        for ψ0 in (0.95, 0.99), frac in (0.1, 0.9), x in (10.0, 80.0), σ in (1, -1)
            o = KF.guiding_center_orbit_rz(dc, dg.R((ψ0, 0.0)), dg.Z((ψ0, 0.0)), frac * dg.bo / dg.B((ψ0, 0.0)), x * keV, σ; mass, chrg)
            push!(status, o.status)
            @test o.energy_error < 1e-7
            @test o.pphi_error < 1e-7
            if o.status == :wall
                @test abs(wall(o.sol.u[end][1:2])) < 1e-8
            else
                @test minimum(wall(u[1:2]) for u in o.sol(range(0, o.sol.t[end]; length=2000)).u) > 0
            end
        end
        @test :wall in status && :trapped in status && :passing in status

        @testset "the machine's ions drift along sign(B_φ) ẑ" begin
            # The orbit field has F > 0; with bt_sign < 0 the machine runs its orbits backwards in time.
            @test dequil.params.bt_sign == -1 && dc.time_reversed
            ψ0 = 0.5
            R0, Z0 = dg.R((ψ0, 0.0)), dg.Z((ψ0, 0.0))
            energy = 100keV
            f0 = KF.cylindrical_field(dc, R0, Z0)
            p = KF._RZOrbitParams(dc, mass, chrg, energy / f0.B, sqrt(2energy / mass), 0.0, ψ0, 0.0, 0, 0, :unclosed, (Ref(1), Ref(1)))
            du = zeros(6)
            KF._gc_rhs_rz!(du, [R0, Z0, 0.0, 0.0, 0.0, 0.0], p, 0.0)   # at a turning point: the drift alone
            @test sign((dc.time_reversed ? -1 : 1) * du[2]) == dequil.params.bt_sign
        end

        @testset "a lost orbit strikes the wall at the end the machine's particle reaches" begin
            lost = []
            for ψ0 in (0.95, 0.99), frac in (0.1, 0.9), x in (10.0, 80.0), σ in (1, -1)
                R0, Z0, lam = dg.R((ψ0, 0.0)), dg.Z((ψ0, 0.0)), frac * dg.bo / dg.B((ψ0, 0.0))
                o = KF.guiding_center_orbit_rz(dc, R0, Z0, lam, x * keV, σ; mass, chrg)
                o.status == :wall || continue
                e = KF.machine_orbit_end(dc, R0, Z0, lam, x * keV, σ; mass, chrg)
                e[1] == :wall && push!(lost, (o, e))
            end
            @test !isempty(lost)
            for (o, (st, R, Z)) in lost
                @test abs(wall((R, Z))) < 1e-8
                @test hypot(R - o.sol.u[end][1], Z - o.sol.u[end][2]) > 1e-3   # the other end
            end
        end

        # In a forb surface table the lost orbits are followed to the wall as a diagnostic: closed segments are unchanged.
        prof = KF.ntv_profiles(KF.KineticForcesControl(), dequil)
        intr = KF.KineticForcesInternal(dequil)
        intr.mfac, intr.mpert = collect(1:4), 4
        ψg = collect(range(0.0, 1.0, 65))
        intr.dbob_m = cubic_interp(ψg, Series(ComplexF64[ψ * (1 - ψ) * (m == 2 ? 1e-3 : 2e-4) for ψ in ψg, m in 1:4]); extrap=ExtendExtrap())
        intr.divx_m = cubic_interp(ψg, Series(ComplexF64[ψ * (1 - ψ) * 1e-4 for ψ in ψg, m in 1:4]); extrap=ExtendExtrap())
        intr.orbit_field, intr.orbit_lmax, intr.orbit_nenergy, intr.orbit_nlambda = dg, 1, 6, 32
        table() = KF._torque_surface(0.97, 1, 2, false, "forb", dequil, intr, prof; n=1).orbit
        bare = table()
        intr.orbit_field_rz = dc
        walled = table()
        same(a, b) = all(getfield(a, f) == getfield(b, f) for f in fieldnames(typeof(a)))
        @test all(all(same.(a, b)) for (a, b) in zip(bare.segments, walled.segments))
        @test walled.lost_fraction == bare.lost_fraction > 0
        @test all(isnan, bare.exterior_fraction)
        @test all(>=(0), walled.exterior_fraction)
        @test sum(walled.exterior_fraction) <= walled.lost_fraction * (1 + 1e-12)
        @test sum(walled.wall_strikes[:, 3]) ≈ walled.exterior_fraction[2] rtol = 1e-12
        @test all(abs(wall(r[1:2])) < 1e-8 for r in eachrow(walled.wall_strikes))
        @test isnan(walled.exterior_psi_max) || walled.exterior_psi_max > dg.psi_max

        @testset "orbits that cross ψ_lim and return are driven" begin
            # A synthetic exterior field on an (R, Z) grid over the limiter box, and a displacement for the gauge term.
            intr.xs_m = [cubic_interp(ψg, Series(ComplexF64[ψ * (1 - ψ) * (m == 2 ? 1e-2 : 1e-3) for ψ in ψg, m in 1:4]); extrap=ExtendExtrap())]
            Rs, Zs = collect(range(extrema(lim[:, 1])...; length=80)), collect(range(extrema(lim[:, 2])...; length=120))
            comp(f) = (cubic_interp((Rs, Zs), [real(f(R, Z)) for R in Rs, Z in Zs]), cubic_interp((Rs, Zs), [imag(f(R, Z)) for R in Rs, Z in Zs]))
            BR, Bφ, BZ = comp((R, Z) -> 1e-4 * cis(Z)), comp((R, Z) -> 2e-4 * (R - 1.7) * im), comp((R, Z) -> -1e-4 * cis(R))
            xd(ψs) = KF.ExteriorDrive(1, BR, Bφ, BZ, ψs, 0)
            # With the switch past the plasma the (R, Z) action, through the (R, Z) → (ψ, θ) inversion, is the flux one.
            for (ψ0, frac, x, σ) in ((0.5, 0.9, 10.0, 1), (0.6, 0.2, 20.0, -1))
                lam, ek = frac * dg.bo / dg.B((ψ0, 0.0)), x * keV
                o = KF.guiding_center_orbit(dg, ψ0, lam, ek, σ; mass, chrg, theta0=0.0, rtol=1e-10)
                orz = KF.guiding_center_orbit_rz(dc, dg.R((ψ0, 0.0)), dg.Z((ψ0, 0.0)), lam, ek, σ; mass, chrg, rtol=1e-10)
                @test o.status == orz.status
                flip = o.status == :passing && o.dir_theta > 0
                a, b = zeros(5), zeros(5)
                buf = (dbob=zeros(ComplexF64, 4), divx=zeros(ComplexF64, 4), A=zeros(ComplexF64, 1024), u=zeros(6))
                KF._orbit_action!(a, o, dg, intr, lam, 1, 2, 1.0, flip, buf)
                KF._orbit_action_rz!(b, orz, dg, dc, xd(2.0), intr, lam, ek, mass, chrg, 1, 2, 1.0, flip, 1024)
                @test b ≈ a rtol = 1e-4
            end
            # In the surface table, the returning orbits form exterior segments; the closed segments are unchanged.
            intr.orbit_exterior = xd(dg.psi_max - KF.ORBIT_SWITCH_MARGIN)
            driven = table()
            intr.orbit_exterior = nothing
            flux = [[s for s in segs if !s.exterior] for segs in driven.segments]
            @test all(all(same.(a, b)) for (a, b) in zip(bare.segments, flux))
            ext = [s for segs in driven.segments for s in segs if s.exterior]
            @test !isempty(ext)
            @test all(s -> all(isfinite, s.dJdJ) && any(>(0), s.dJdJ), ext)
            @test any(s -> maximum(s.dpsibar) > dg.psi_max - 0.97, ext)
            @test driven.lost_fraction == bare.lost_fraction
            # Gauge blends: weights summing to one that take the end values.
            for k in (:linear, :sine), x in (0.0, 0.3, 1.0)
                @test sum(KF._taper(k, x)[1:2]) ≈ 1
            end
            for k in (:linear, :sine)
                @test KF._taper(k, 0.0)[1:2] == (1.0, 0.0)
                @test KF._taper(k, 1.0)[1:2] == (0.0, 1.0)
            end
            # Each side of the control surface is continued linearly past it, so no spline straddles the field's step.
            A = [complex(R + 2Z, R * 0 - Z) for R in 1:12, Z in 1:9]
            keep = [R + Z < 11 for R in 1:12, Z in 1:9]
            @test KF._continue_region(ifelse.(keep, A, NaN + 0im), keep) ≈ A
            @test all(iszero, KF._continue_region(A, falses(12, 9)))
            # A point off the flux-coordinate map does not invert: the action reports it and the sample is dropped.
            @test KF._flux_point_robust(dg, 20.0, 20.0, 0.5, 0.0) === nothing
        end

        @testset "profiles past ψ_N = 1" begin
            # Matched in value and slope at the edge, positive, and decaying as e^{−x/w} far out.
            y1, dy1 = 2.0, -40.0
            for wfac in (0.5, 1.0, 2.0)
                @test KF.sol_profile(y1, dy1, 0.0, wfac) == (y1, dy1)
                h = 1e-6
                @test (KF.sol_profile(y1, dy1, 2h, wfac)[1] - KF.sol_profile(y1, dy1, h, wfac)[1]) / h ≈ KF.sol_profile(y1, dy1, 1.5h, wfac)[2] rtol = 1e-6
                y, dy = KF.sol_profile(y1, dy1, 1.0, wfac)
                @test y > 0
                @test dy / y ≈ -1 / (wfac * y1 / -dy1) rtol = 1e-8
            end
            @test KF.sol_profile(y1, 3.0, 0.2, 1.0) == (y1, 0.0)
        end

        @testset "prompt loss and the torque of its return current" begin
            # A uniform source of 80 keV deuterons inside the last closed flux surface, on a coarse birth grid.
            r = KF.first_orbit_loss(dc, ψ -> 1.0; energy=80keV, mass, chrg, nR=16, nZ=24, nxi=6)
            c = r.counts
            total = c.confined + c.wall + c.box + c.unclosed
            # Every birth has one outcome, and the births add up to the plasma volume (the grid's staircase error).
            @test r.birth_rate[end] ≈ total rtol = 1e-12
            ψs = range(0.0, 1.0, 4001)
            V = sum(dequil.profiles.dVdpsi_spline.(ψs[1:end-1] .+ step(ψs) / 2)) * step(ψs)
            @test r.birth_rate[end] ≈ V rtol = 0.05
            @test 0 < c.wall < total
            @test r.loss_rate[end] ≈ c.wall rtol = 1e-12
            @test c.wall <= r.crossing <= c.wall + c.confined
            @test c.wall <= r.flr.loss <= r.crossing
            @test abs(r.flr.torque) >= abs(r.torque)
            # The net torque of the source is minus the angular momentum the lost ions carry across the LCFS.
            @test isfinite(r.net_torque) && r.net_torque != r.torque
            @test sum(r.strikes[:, 4]) ≈ c.wall rtol = 1e-12
            @test all(abs(wall(row[1:2])) < 1e-8 for row in eachrow(r.strikes))
            # The torque is the integral of its density, counter to the plasma current in the laboratory, and P_φ
            # conservation, the error of the identity, holds along every lost orbit.
            Δ = diff(r.psi)
            @test abs(sum(Δ .* r.torque_density[2:end]) - r.torque) <= Δ[1] * abs(r.torque_density[end]) * (1 + 1e-12)
            @test sign(r.torque) == -dequil.params.ip_sign
            @test r.pphi_error < 1e-6
            @test r.torque ≈ -dequil.params.ip_sign * chrg * dc.s * dc.psio * sum((1 - row[3]) * row[4] for row in eachrow(r.strikes)) rtol = 1e-12
            # A wall placed outside every orbit loses nothing.
            far = KF.cylindrical_orbit_field(dequil, dg; wall=[0.2 -3.0; 4.0 -3.0; 4.0 3.0; 0.2 3.0])
            rfar = KF.first_orbit_loss(far, ψ -> 1.0; energy=80keV, mass, chrg, nR=8, nZ=12, nxi=4)
            @test rfar.counts.wall == 0
            @test rfar.torque == 0
            @test rfar.flr.loss == 0
            # Reversing I_p alone mirrors the machine (φ → −φ): the same births strike at the same points, and every
            # toroidal torque and angular momentum reverses.
            gfile = joinpath(dir, ddeck["Equilibrium"]["eq_filename"])
            flipped = tempname() * ".geqdsk"
            lines = readlines(gfile)
            lines[4] = @sprintf("%16.9E", -parse(Float64, strip(lines[4][1:16]))) * lines[4][17:end]
            write(flipped, join(lines, "\n") * "\n")
            fdeck = deepcopy(ddeck)
            fdeck["Equilibrium"]["eq_filename"] = flipped
            nequil = GPEC.Equilibrium.PlasmaEquilibrium(GPEC.equilibrium_config(fdeck, dir), GPEC.analytic_config(fdeck))
            @test nequil.params.ip_sign == -dequil.params.ip_sign && nequil.params.bt_sign == dequil.params.bt_sign
            nc = KF.cylindrical_orbit_field(nequil, KF.guiding_center_field(nequil); wall=lim)
            rp = KF.first_orbit_loss(dc, ψ -> 1.0; energy=80keV, mass, chrg, nR=8, nZ=12, nxi=4)
            rn = KF.first_orbit_loss(nc, ψ -> 1.0; energy=80keV, mass, chrg, nR=8, nZ=12, nxi=4)
            @test rp.counts.wall > 0
            @test rn.counts == rp.counts && rn.strikes ≈ rp.strikes
            @test rn.torque ≈ -rp.torque && rn.net_torque ≈ -rp.net_torque && rn.flr.net_torque ≈ -rp.flr.net_torque
            @test rn.torque_density ≈ -rp.torque_density
            rm(flipped)
        end
    end
    @testset "switch surface keeps rational surfaces out of the Eulerian zone" begin
        ψlim = 0.9939
        @test KF.orbit_switch_surface(ψlim, [0.95, 0.98]) ≈ ψlim - KF.ORBIT_SWITCH_MARGIN
        @test KF.orbit_switch_surface(ψlim, [0.98, 0.993]) ≈ (0.993 + ψlim) / 2
        @test KF.orbit_switch_surface(ψlim, [0.9925, 0.993, 0.995]) ≈ (0.993 + ψlim) / 2
    end
end
