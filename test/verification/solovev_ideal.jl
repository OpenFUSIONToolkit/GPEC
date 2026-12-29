# Run with julia --project=. test/verification/solovev_ideal.jl
module SolovevIdeal

using GeneralizedPerturbedEquilibrium
using FFTW, LinearAlgebra, Logging, Printf
const FFS = GeneralizedPerturbedEquilibrium.ForceFreeStates

# Integrate the even periodic angular weight independently of the metric quadrature.
function angle_grid!(weight, alpha)
    nodes = length(alpha)
    avg = sum(weight) / nodes
    weight ./= avg
    harmonics = fft(weight)
    harmonics[1] = 0
    harmonics[2:end] ./= im .* fftfreq(nodes, nodes)[2:end]
    correction = real.(ifft(harmonics))
    return avg, alpha .+ correction .- correction[1]
end

# Outward ψ = ρ² = a² ψ_N, R₀ = κ = 1, F = 3. Angles in radians, ζ = -φ_lab - ν.
function reference(a, psi, modes; jac_type="hamada", nodes=256)
    alpha = (2π / nodes) .* (0:(nodes-1))
    rho = a * sqrt(psi)
    R = @. sqrt(1 + 2 * rho * cos(alpha))
    Z = @. rho * sin(alpha) / R
    psi_R = @. R * (R^2 - 1 + 2 * Z^2)
    psi_Z = @. 2 * R^2 * Z
    weight = R .^ (-3)
    M3, pest = angle_grid!(weight, alpha)
    q = 1.5 * M3
    if jac_type == "hamada"
        weight = inv.(R)
        M1, theta = angle_grid!(weight, alpha)
        nu = q .* (pest .- theta)
        jac = M1 / 2
    elseif jac_type == "boozer"
        # Independent cylindrical field in the reference normalization.
        B2 = @. (2 * R * Z)^2 + (3 / R)^2 + (1 - R^2 - 2 * Z^2)^2
        weight = B2 ./ R
        mean_weight, theta = angle_grid!(weight, alpha)
        nu = q .* (pest .- theta)
        jac = mean_weight ./ (2 .* B2)
    elseif jac_type == "pest"
        theta = pest
        nu = 0.0
        jac = @. q * R^2 / 3
    else
        throw(ArgumentError("Expected hamada, pest or boozer"))
    end

    # n = 3 displacement and the independently expanded curl(ξ × B) in cylindrical components.
    L = @. R^2 * (R^2 / 2 + 4 * Z^2 - 1)
    xi_R = @. L - 27 / (2 * R^2) + 9im * Z
    xi_Z = 3im .* R
    b_R = @. -243im / (2 * R^4) - 21im * R^2 / 2 - R^2 * Z * (5 * R^2 + 8 * Z^2 - 6)
    b_Z = @. 2 * L * R - 54 / R + 36im * R * Z

    xi = @. (psi_R * xi_R + psi_Z * xi_Z) / a^2
    flux = @. jac * (psi_R * b_R + psi_Z * b_Z)
    project(f) = [sum(weight .* f .* cis.(-m .* theta .- 3 .* nu)) / nodes for m in modes]
    return (; q, xi=project(xi), flux=project(flux))
end

function run_case(a; jac_type="hamada", geometry_method="analytic", mpsi=640, width=(11, 5), singfac_min=5e-4, alg::Union{Forward,Riccati}=Forward(), psilow=1e-7, mtheta=256)
    source = Equilibrium.SolovevConfig(; elongation=1.0, q0=1.5, b0fac=3.0, a)
    eq = PlasmaEquilibrium(source; jac_type, geometry_method, grid_type="auto", psilow, mpsi, mtheta)
    low, high = width
    prob = ForceBalanceProblem(eq; nn=3, vac_flag=false, truncate_at_rational_offset=false, delta_mlow=low, delta_mhigh=high, singfac_min, crossing_fill_points=0)
    return solve(prob, alg)
end

function compare(ffs, a)
    sol = ffs.solution
    modes = ffs.mlow:ffs.mhigh
    edge = sol.u_store[:, :, 1, end]
    drive = reference(a, sol.psi_store[end], modes; jac_type=ffs.equil.config.jac_type).xi
    # Columns grow at different rates from the axis. Equilibrate before solving for their weights.
    scales = norm.(eachcol(edge))
    edge ./= transpose(scales)
    c = (edge \ drive) ./ scales
    indices = [argmin(abs.(sol.psi_store .- p)) for p in (0.25, 0.5, 0.75)]
    grid = sol.psi_store[indices]
    combine(store) = stack(k -> store[:, :, k] * c, indices; dims=1)
    displacement = combine(@view sol.u_store[:, :, 1, :])
    field = PerturbedEquilibrium.compute_perturbed_field_modes(displacement, combine(sol.du_store), combine(sol.xi_s_store), grid, ffs.equil, ffs)
    # Convert GPEC's +i(m-nq) in turns to the reference's -i(m-nq) in radians.
    radial_flux = -first(field) ./ (2π)^2
    interior = map(eachindex(grid)) do k
        psi = grid[k]
        ref = reference(a, psi, modes; jac_type=ffs.equil.config.jac_type)
        xi = displacement[k, :]
        flux = radial_flux[k, :]
        return (; psi, xi=norm(xi - ref.xi) / norm(ref.xi), flux=norm(flux - ref.flux) / norm(ref.flux))
    end
    crossing = isempty(ffs.surfaces) ? nothing : crossing_errors(ffs, a, c)
    return (; interior, crossing, condition=cond(edge))
end

function crossing_errors(ffs, a, c)
    sol = ffs.solution
    surface = only(ffs.surfaces)
    left = searchsortedlast(sol.psi_store, surface.psifac)
    only(surface.m) == 5 && only(surface.n) == 3 || error("Expected the single (5, 3) resonance")
    j = 5 - ffs.mlow + 1
    intr = FFS.ForceFreeStatesInternal(; mlow=ffs.mlow, mhigh=ffs.mhigh, mpert=ffs.mpert, nlow=3, nhigh=3, npert=1, numpert_total=ffs.mpert)
    xi5(p) = only(reference(a, p, 5:5; jac_type=ffs.equil.config.jac_type).xi)
    function side(k, sig)
        psi = sol.psi_store[k]
        target = xi5(psi)
        h = 1e-5
        slope = (xi5(psi + h) - xi5(psi - h)) / (2h)
        u = @view sol.u_store[:, :, :, k]
        xi = u[:, :, 1] * c
        momentum = u[:, :, 2] * c
        deriv = sol.du_store[:, :, k] * c
        # Reproject after column reductions, since the raw ca_l and ca_r use the local basis.
        series = FFS.compute_sing_asymptotics(surface, ffs.control, ffs.equil, ffs.mats, intr; sig)
        basis = FFS.sing_get_ua(series, abs(psi - surface.psifac))
        ca = [basis[:, :, 1]; basis[:, :, 2]] \ [xi; momentum]
        big, small = abs.(ca[series.r2])
        return (; psi, xi=abs(xi[j] / target - 1), derivative=abs(deriv[j] / slope - 1), big, small)
    end
    return (side(left, -1.0), side(left + 1, 1.0))
end

function report(a; geometry_method="analytic", kwargs...)
    ffs = with_logger(ConsoleLogger(stderr, Logging.Warn)) do
        run_case(a; geometry_method, kwargs...)
    end
    result = compare(ffs, a)
    @printf("%-6s %-9s %-8s %4.2f %3d:%2d %5d %8.1e %9.2e %9.2e %9.2e", ffs.equil.config.jac_type, ffs.equil.params.geometry_method_resolved, ffs.integrator,
        a, ffs.mlow, ffs.mhigh, ffs.equil.config.mpsi, ffs.control.singfac_min,
        result.condition, maximum(t.xi for t in result.interior), maximum(t.flux for t in result.interior))
    if result.crossing !== nothing
        for t in result.crossing
            @printf(" | %9.2e %9.2e %9.2e %9.2e", t.xi, t.derivative, t.big, t.small)
        end
    end
    println()
end

function main()
    println("Relative errors in ξ and flux, absolute Frobenius coefficients. Crossing columns are left then right.")
    println("angles metric   method      a      m  mpsi   |m-nq|  cond(U₁)        ξ      flux |        ξ₅       ξ₅′     large     small |        ξ₅       ξ₅′     large     small")
    for jac_type in ("hamada", "pest", "boozer"), alg in (Forward(), Riccati())
        report(0.1; jac_type, alg)
        report(0.2; jac_type, alg, geometry_method="numerical")
        report(0.2; jac_type, alg)
    end
    if "--scan" in ARGS
        for width in ((5, 2), (7, 3), (9, 3), (11, 4))
            report(0.2; width)
        end
        for mpsi in (384, 512, 1281)
            report(0.2; mpsi)
        end
        for singfac_min in (1e-3, 2e-4, 1e-4)
            report(0.2; singfac_min)
        end
    end
end

end

abspath(PROGRAM_FILE) == (@__FILE__) && SolovevIdeal.main()
