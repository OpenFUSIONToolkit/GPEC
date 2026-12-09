using TOML
using Roots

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
    end

    # Past ψ_N = 1 the Solov'ev ψ is the same closed-form polynomial, so the orbit is checked against that polynomial:
    # the P_φ contour by root finding, its period by ∮dϑ/ϑ̇, its banana tips by v∥ = 0, and wall strikes by the contour.
    deck, equil = solovev()
    g = KF.guiding_center_field(equil)
    c = KF.cylindrical_orbit_field(equil, g)
    sv = deck["Solovev"]
    e, a, r0 = sv["elongation"], sv["a"], sv["r0"]
    psio = e * r0 * a^2 / (2 * sv["q0"] * r0)
    psifac, efac = psio / (a * r0)^2, 1 / e^2
    @test psio ≈ c.psio rtol = 1e-12
    function exact(R, Z)
        ψ = psio - psifac * (efac * R^2 * Z^2 + (R^2 - r0^2)^2 / 4)
        ψr, ψz = -psifac * (2efac * R * Z^2 + R * (R^2 - r0^2)), -psifac * 2efac * R^2 * Z
        ψrr, ψrz, ψzz = -psifac * (2efac * Z^2 + 3R^2 - r0^2), -psifac * 4efac * R * Z, -psifac * 2efac * R^2
        s, F = c.s, c.F_edge
        BR, BZ, Bφ = -s * ψz / R, s * ψr / R, F / R
        BR_r, BR_z, BZ_r, Bφ_r = -s * (ψrz / R - ψz / R^2), -s * ψzz / R, s * (ψrr / R - ψr / R^2), -F / R^2
        BZ_z = s * ψrz / R
        B = sqrt(BR^2 + Bφ^2 + BZ^2)
        B_r, B_z = (BR * BR_r + Bφ * Bφ_r + BZ * BZ_r) / B, (BR * BR_z + BZ * BZ_z) / B
        cR, cφ, cZ = B_z * Bφ / B^2, (BR_z - BZ_r) / B - (B_z * BR - B_r * BZ) / B^2, (Bφ_r + Bφ / R) / B - B_r * Bφ / B^2
        return (; ψN=1 - ψ / psio, ψN_r=-ψr / psio, ψN_z=-ψz / psio, B, B_r, B_z, BR, Bφ, BZ, cR, cφ, cZ, F)
    end
    Φ(ψN) = KF._rz_phi(c, ψN)
    vpar_of(R, Z, H0, mu, σ) = (f = exact(R, Z); k = 2 * (H0 - mu * f.B - chrg * Φ(f.ψN)) / mass; k < 0 ? NaN : σ * sqrt(k))
    Pphi(R, Z, vp) = (f = exact(R, Z); mass * vp * f.F / f.B - chrg * c.s * psio * f.ψN)
    function thetadot(R, Z, vpar, mu)
        f = exact(R, Z)
        k = mass * vpar / chrg
        bR, bφ, bZ = f.BR / f.B, f.Bφ / f.B, f.BZ / f.B
        BsR, Bsφ, BsZ = f.BR + k * f.cR, f.Bφ + k * f.cφ, f.BZ + k * f.cZ
        Bsp = bR * BsR + bφ * Bsφ + bZ * BsZ
        dΦ = KF._rz_dphi(c, f.ψN)
        HR, HZ = mu * f.B_r + chrg * dΦ * f.ψN_r, mu * f.B_z + chrg * dΦ * f.ψN_z
        Rd, Zd = (vpar * BsR + bφ * HZ / chrg) / Bsp, (vpar * BsZ - bφ * HR / chrg) / Bsp
        dr, dz = R - c.ro, Z - c.zo
        return (dr * Zd - dz * Rd) / (dr^2 + dz^2)
    end
    function launch(ψ0, frac, x, σ)
        R0, Z0 = g.R((ψ0, 0.0)), g.Z((ψ0, 0.0))
        E = x * keV
        lam = frac * c.bo / exact(R0, Z0).B
        mu = lam * E / c.bo
        vp = σ * sqrt(2E / mass * (1 - lam * exact(R0, Z0).B / c.bo))
        return (; R0, Z0, E, lam, mu, H0=0.5mass * vp^2 + mu * exact(R0, Z0).B + chrg * Φ(exact(R0, Z0).ψN), P0=Pphi(R0, Z0, vp))
    end
    function contour(l, σ; N=256)
        ρ = hypot(l.R0 - c.ro, l.Z0 - c.zo)
        pts = NTuple{2,Float64}[]
        for ϑ in range(0, 2π; length=N + 1)[1:N]
            ρ = find_zero(r -> (Pphi(c.ro + r * cos(ϑ), c.zo + r * sin(ϑ), vpar_of(c.ro + r * cos(ϑ), c.zo + r * sin(ϑ), l.H0, l.mu, σ)) - l.P0) / (chrg * psio), ρ,
                Order1(); atol=1e-14)
            push!(pts, (c.ro + ρ * cos(ϑ), c.zo + ρ * sin(ϑ)))
        end
        return pts
    end
    ellipse(A) = (t = range(0, 2π; length=801); [c.ro .+ A .* cos.(t) c.zo .+ e * A .* sin.(t)])

    @testset "passing orbits past ψ_N = 1: period and wall strikes" begin
        for (ψ0, frac, x, σ) in ((0.85, 0.3, 10.0, 1), (0.9, 0.2, 10.0, 1))
            l = launch(ψ0, frac, x, σ)
            o = KF.guiding_center_orbit_rz(c, l.R0, l.Z0, l.lam, l.E, σ; mass, chrg)
            pts = contour(l, σ)
            τref = 2π / length(pts) * sum(1 / abs(thetadot(R, Z, vpar_of(R, Z, l.H0, l.mu, σ), l.mu)) for (R, Z) in pts)
            @test o.status == :passing
            @test o.psi_range[2] > 1.1
            @test o.tau ≈ τref rtol = 1e-7
            @test o.psi_range[2] ≈ maximum(exact(R, Z).ψN for (R, Z) in pts) atol = 1e-3
            @test o.energy_error < 1e-8
            @test o.pphi_error < 1e-8
            extent = maximum(sqrt((R - c.ro)^2 + ((Z - c.zo) / e)^2) for (R, Z) in pts)
            inner = KF.cylindrical_orbit_field(equil, g; wall=ellipse(0.98 * extent))
            outer = KF.cylindrical_orbit_field(equil, g; wall=ellipse(1.02 * extent))
            @test KF.guiding_center_orbit_rz(inner, l.R0, l.Z0, l.lam, l.E, σ; mass, chrg).status == :wall
            @test KF.guiding_center_orbit_rz(outer, l.R0, l.Z0, l.lam, l.E, σ; mass, chrg).status == :passing
        end
    end

    @testset "trapped orbits past ψ_N = 1: banana tips" begin
        for (ψ0, frac, x, σ) in ((0.9, 0.9, 10.0, 1), (0.85, 0.95, 20.0, 1))
            l = launch(ψ0, frac, x, σ)
            o = KF.guiding_center_orbit_rz(c, l.R0, l.Z0, l.lam, l.E, σ; mass, chrg)
            @test o.status == :trapped
            @test o.psi_range[2] > 1.2
            sol, ts = o.sol, o.sol.t
            i = findfirst(k -> sign(sol.u[k][4]) != sign(sol.u[k+1][4]), 1:(length(ts)-1))
            tip = sol(find_zero(t -> sol(t)[4], (ts[i], ts[i+1]), Bisection(); xatol=1e-14))
            ψtip = -l.P0 / (chrg * c.s * psio)
            @test ψtip > 1
            @test exact(tip[1], tip[2]).ψN ≈ ψtip atol = 1e-7
            @test l.mu * exact(tip[1], tip[2]).B ≈ l.H0 - chrg * Φ(ψtip) rtol = 1e-7
        end
    end

    @testset "leaving the ψ grid is a box loss" begin
        l = launch(0.9, 0.2, 20.0, 1)
        @test KF.guiding_center_orbit_rz(c, l.R0, l.Z0, l.lam, l.E, 1; mass, chrg).status == :box
    end
end
