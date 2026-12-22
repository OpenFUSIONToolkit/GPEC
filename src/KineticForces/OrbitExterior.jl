"""
OrbitExterior.jl - the forb action of orbits that cross the control surface ψ_lim and return.

Inside ψ_lim the drive is the Lagrangian one of the flux-coordinate path. Outside, where the ideal response has no
displacement, it is the Eulerian drive in the perturbed field off the flux surfaces (PerturbedEquilibrium's `total`
field). The two differ by a total derivative along the orbit (with s, psio and ξ^ψ = ξ·∇ψ_N of the response),

    −A_L = μ b·δB − Ze v_gc·δA + Ze δΦ + e^{inϕ} d/dt[G e^{−inϕ}],   G = Ze s psio ξ^ψ/(in),   δΦ = −Φ′ ξ^ψ,

with δA = (R/(in)) ϕ̂ × δB, which has no toroidal component, so the action is unchanged when the drive switches at a
crossing provided G is continuous there. Across each outside stretch G blends the two gauges that cancel the Eulerian drive from the exit and from the entry, so
the stretch contributes its net action spread over its duration; at a resonance (Ω = 0) the blend drops out of the
action. Beyond the switch surface (`orbit_switch_surface`: inside ψ_lim, with no rational surface between them), δΦ is taken as zero: a model choice,
since the perturbed potential outside the response is not computed, and the drive there is μ b·δB − Ze v_gc·δA.
"""

# Margin in ψ_N between the edge of the flux grid and the switch to the Eulerian drive, so every Lagrangian node inverts
# inside the grid; the cylindrical ψ(R, Z) and the flux-grid map differ by ~1e-4 m at the grid edge.
const ORBIT_SWITCH_MARGIN = 2e-3

"""
    orbit_switch_surface(psi_max, rationals) → Float64

ψ_N of the switch from the Lagrangian to the Eulerian drive, for orbits lost in flux coordinates at `psi_max` (ψ_lim).
The gauge function G ∝ ξ^ψ has no single value across a rational surface, where the response regularizes ∂ξ^ψ/∂ψ
but not ξ^ψ, so each rational layer between the switch and ψ_lim would add to the action a term that does not vanish
at resonance. The switch therefore sits `ORBIT_SWITCH_MARGIN` inside ψ_lim when no rational surface of `rationals`
lies in that band, and otherwise half way between the outermost such surface and ψ_lim.
"""
function orbit_switch_surface(psi_max::Real, rationals)
    ψs = psi_max - ORBIT_SWITCH_MARGIN
    inband = [r for r in rationals if ψs <= r < psi_max]
    return isempty(inband) ? Float64(ψs) : (maximum(inband) + psi_max) / 2
end

"""
    ExteriorDrive

The perturbed field outside the control surface, tabulated for the drive of `forb` orbits that cross it: complex
amplitudes of δB ∝ e^{i(mθ − nϕ)} on ϕ = 0 (as `PerturbedEquilibrium.harmonics`), each as cubic interpolants of its real
and imaginary parts on an (R, Z) grid over the wall's box. The field steps at the control surface, where its
representation changes, so each side has its own interpolants, continued smoothly across the surface, and no spline
straddles the step.

## Fields

  - `n`: toroidal mode number
  - `BR`, `Bphi`, `BZ`: (real, imaginary) interpolants of the R, ϕ and Z amplitudes in T outside the control surface
  - `BR_in`, `Bphi_in`, `BZ_in`: the same inside it
  - `psi_switch`: ψ_N at which the drive switches from Lagrangian to Eulerian (`orbit_switch_surface`, just inside ψ_lim)
  - `psi_lim`: ψ_N of the control surface
  - `nan_nodes`: grid nodes outside the wall where the coil field is singular, set to zero
"""
struct ExteriorDrive{I}
    n::Int
    BR::NTuple{2,I}
    Bphi::NTuple{2,I}
    BZ::NTuple{2,I}
    BR_in::NTuple{2,I}
    Bphi_in::NTuple{2,I}
    BZ_in::NTuple{2,I}
    psi_switch::Float64
    psi_lim::Float64
    nan_nodes::Int
end
# One field on both sides of the control surface.
ExteriorDrive(n::Int, BR, Bphi, BZ, psi_switch::Float64, nan_nodes::Int) =
    ExteriorDrive(n, BR, Bphi, BZ, BR, Bphi, BZ, psi_switch, psi_switch, nan_nodes)

# Values of the nodes outside `keep` filled from their kept neighbours, layer by layer, so a spline of the result
# continues the kept field smoothly past the edge of its region. Each layer takes the linear continuation along grid
# lines through two kept nodes (exact for a linear field), and a neighbour's value only where no node has two.
function _continue_region(A::AbstractMatrix{T}, keep::AbstractMatrix{Bool}) where {T}
    B, have = copy(A), copy(keep)
    any(have) || return zero(B)
    nR, nZ = size(A)
    ok(i, j) = 1 <= i <= nR && 1 <= j <= nZ && have[i, j]
    dirs = ((1, 0), (-1, 0), (0, 1), (0, -1))
    while !all(have)
        newly = Tuple{Int,Int,T}[]
        for linear in (true, false)
            for j in 1:nZ, i in 1:nR
                have[i, j] && continue
                acc, k = zero(T), 0
                for (di, dj) in dirs
                    ok(i + di, j + dj) || continue
                    two = ok(i + 2di, j + 2dj)
                    linear && !two && continue
                    acc += two ? 2B[i+di, j+dj] - B[i+2di, j+2dj] : B[i+di, j+dj]
                    k += 1
                end
                k > 0 && push!(newly, (i, j, acc / k))
            end
            isempty(newly) || break
        end
        for (i, j, x) in newly
            B[i, j], have[i, j] = x, true
        end
    end
    return B
end

"""
    exterior_drive(pe, c::CylindricalOrbitField, psi_switch; psi_lim, spacing=0.01) → ExteriorDrive

Tabulate the total perturbed field of `pe` (plasma response and coils) on an (R, Z) grid of `spacing` m over the box of
the wall of `c`, padded by two cells, for orbits lost in flux coordinates at the control surface `psi_lim` and driven
Eulerian beyond `psi_switch`. Errors if a node inside the wall is not finite.
"""
function exterior_drive(pe, c::CylindricalOrbitField, psi_switch::Float64; psi_lim::Float64, spacing::Float64=0.01)
    c.wall === nothing && throw(ArgumentError("exterior_drive needs a wall in the orbit field"))
    ffs = pe.response.ffs
    ffs.npert == 1 || throw(ArgumentError("exterior_drive supports a single toroidal mode"))
    (Rlo, Rhi), (Zlo, Zhi) = extrema(c.wall.r), extrema(c.wall.z)
    pad = 2spacing
    Rs = collect(range(Rlo - pad, Rhi + pad; length=ceil(Int, (Rhi - Rlo + 2pad) / spacing) + 1))
    Zs = collect(range(Zlo - pad, Zhi + pad; length=ceil(Int, (Zhi - Zlo + 2pad) / spacing) + 1))
    Rf, Zf = vec([R for R in Rs, Z in Zs]), vec([Z for R in Rs, Z in Zs])
    H = PerturbedEquilibrium.harmonics(PerturbedEquilibrium.perturbed_field(pe).total, Rf, Zf)
    col = findfirst(==(ffs.nlow), H.n_modes)
    col === nothing && error("exterior_drive: no n = $(ffs.nlow) in the perturbed field")
    nbad = 0
    outside = reshape(H.region .== 1, length(Rs), length(Zs))
    spl(A) = (cubic_interp((Rs, Zs), real.(A)), cubic_interp((Rs, Zs), imag.(A)))
    comps = map((H.B_R, H.B_ϕ, H.B_Z)) do B
        A = reshape(B[:, col], length(Rs), length(Zs))
        for k in eachindex(A)
            isfinite(A[k]) && continue
            i, j = Tuple(CartesianIndices(A)[k])
            c.wall((Rs[i], Zs[j])) > 0 && error("exterior_drive: non-finite field inside the wall at R = $(Rs[i]), Z = $(Zs[j])")
            A[k] = 0
            nbad += 1
        end
        (spl(_continue_region(A, outside)), spl(_continue_region(A, .!outside)))
    end
    return ExteriorDrive(ffs.nlow, first.(comps)..., last.(comps)..., psi_switch, psi_lim, nbad ÷ 3)
end

_ext_field(I::NTuple{2}, R, Z) = complex(I[1]((R, Z)), I[2]((R, Z)))
# The field components (R, ϕ, Z) at (R, Z), from the interpolants of the side of the control surface the point is on.
function _ext_fields(ext::ExteriorDrive, c::CylindricalOrbitField, R, Z, ψN)
    inside = ψN < ext.psi_lim && _inside_lcfs(c, ψN, Z)
    I = inside ? (ext.BR_in, ext.Bphi_in, ext.BZ_in) : (ext.BR, ext.Bphi, ext.BZ)
    return _ext_field(I[1], R, Z), _ext_field(I[2], R, Z), _ext_field(I[3], R, Z)
end

# (ψ_N, θ) of the point (R, Z) on the flux-coordinate map of `g`, by Newton from (ψ, θ); θ in turns.
function _flux_point(g::GuidingCenterField, R::Float64, Z::Float64, ψ::Float64, θ::Float64)
    ψmax = last(g.B.grids[1])
    for _ in 1:40
        p = (ψ, θ)
        dR, dZ = g.R(p) - R, g.Z(p) - Z
        abs(dR) + abs(dZ) < 1e-11 && break
        Rψ, Rθ = g.R(p; deriv=DerivOp(1, 0)), g.R(p; deriv=DerivOp(0, 1))
        Zψ, Zθ = g.Z(p; deriv=DerivOp(1, 0)), g.Z(p; deriv=DerivOp(0, 1))
        det = Rψ * Zθ - Rθ * Zψ
        dψ, dθ = (dR * Zθ - dZ * Rθ) / det, (dZ * Rψ - dR * Zψ) / det
        λ = min(1.0, 0.05 / max(abs(dψ), abs(dθ)))
        ψ, θ = clamp(ψ - λ * dψ, g.psi_min, ψmax), θ - λ * dθ
    end
    return ψ, mod(θ, 1.0), hypot(g.R((ψ, θ)) - R, g.Z((ψ, θ)) - Z)
end

# The same, retried from the nearest of 64 seeds on the surface ψ when Newton from θ does not converge; `nothing` if
# that fails too.
function _flux_point_robust(g::GuidingCenterField, R::Float64, Z::Float64, ψ::Float64, θ::Float64)
    r = _flux_point(g, R, Z, ψ, θ)
    r[3] < 1e-8 && return r
    θs = (0:63) ./ 64
    θ1 = θs[argmin([hypot(g.R((ψ, t)) - R, g.Z((ψ, t)) - Z) for t in θs])]
    r = _flux_point(g, R, Z, ψ, θ1)
    return r[3] < 1e-8 ? r : nothing
end

# Inside the response domain: closed flux surfaces below the switch surface.
_inside_response(c::CylindricalOrbitField, ext::ExteriorDrive, ψN, Z) = _inside_lcfs(c, ψN, Z) && ψN < ext.psi_switch

# Blend across one outside stretch, s ∈ [0, 1]: weights a, b = 1 − a of the gauges from the exit and the entry, and their
# s-derivatives. `:linear` spreads the stretch's net action uniformly in time, `:sine` as a half sine (the gauge check).
function _taper(kind::Symbol, s::Float64)
    kind === :linear && return (1 - s, s, -1.0, 1.0)
    kind === :sine || throw(ArgumentError("unknown taper $kind"))
    return (cospi(s / 2)^2, sinpi(s / 2)^2, -π / 2 * sinpi(s), π / 2 * sinpi(s))
end

"""
    _orbit_action_rz!(out, o, g, c, ext, intr, lam, energy, mass, chrg, n, lmax, divxfac, flip, nsample; taper=:linear)

|δJ_ℓ|² of a closed (R, Z) orbit `o` that crosses ψ_lim, in the normalization of `_orbit_action!`. The orbit is sampled
at `nsample` uniform times plus every crossing of ψ_lim, each crossing found to 1e-12 of the period on the dense
solution, and the action is the trapezoid sum over these nodes: Lagrangian inside, Eulerian plus the gauge term outside
(file header), so the integrand is smooth within each piece. Returns `false`, and the sample is dropped, if a point
inside does not invert to flux coordinates.
"""
function _orbit_action_rz!(out, o::GuidingCenterOrbit, g::GuidingCenterField, c::CylindricalOrbitField, ext::ExteriorDrive,
    intr, lam::Float64, energy::Float64, mass::Float64, chrg::Float64, n::Int, lmax::Int, divxfac::Float64, flip::Bool,
    nsample::Int; taper::Symbol=:linear)
    sol = o.sol
    τn = sol.t[end]
    v = sqrt(2 * energy / mass)
    mu = lam * energy / g.bo
    p = _RZOrbitParams(c, mass, chrg, mu, v, 0.0, 0.0, 0.0, 0, 0, :unclosed, (Ref(1), Ref(1)))
    du, ub = zeros(6), zeros(6)
    inside(τ) = (u = sol(ub, τ); f = cylindrical_field(c, u[1], u[2]); _inside_response(c, ext, f.ψN, u[2]))
    # Nodes: uniform samples, the period end and each crossing (bisection on the dense solution).
    τs = collect(range(0.0, τn, nsample + 1))
    ins = inside.(τs)
    ins[end] = ins[1]                     # the orbit is periodic: the period end takes the start's side
    nodes = Tuple{Float64,Int}[]          # (τ, side): side 1 inside, 0 outside, 2 a crossing (both sides evaluated)
    for k in 1:nsample
        push!(nodes, (τs[k], ins[k] ? 1 : 0))
        ins[k] == ins[k+1] && continue
        a, b = τs[k], τs[k+1]
        while b - a > 1e-12 * τn
            m = (a + b) / 2
            inside(m) == ins[k] ? (a = m) : (b = m)
        end
        push!(nodes, ((a + b) / 2, 2))
    end
    push!(nodes, (τn, ins[end] ? 1 : 0))
    m1 = first(intr.mfac)
    dbob, divx, xs = zeros(ComplexF64, intr.mpert), zeros(ComplexF64, intr.mpert), zeros(ComplexF64, intr.mpert)
    θprev = Ref(atan(sol.u[1][2] - c.zo, sol.u[1][1] - c.ro) / twopi)
    failed = Ref(false)
    # Inside: the Lagrangian amplitude A e^{inν} and G = Ze s psio ξ^ψ e^{inν}/(in), at (R, Z) via (ψ, θ).
    function lagrangian(u, ψN)
        fp = _flux_point_robust(g, u[1], u[2], ψN, θprev[])
        if fp === nothing
            failed[] = true
            return zero(ComplexF64), zero(ComplexF64), ψN
        end
        ψ, θ, _ = fp
        θprev[] = θ
        w = u[4]
        if ψ < intr.psilow
            fill!(dbob, 0)
            fill!(divx, 0)
            fill!(xs, 0)
        else
            intr.dbob_m(dbob, ψ)
            intr.divx_m(divx, ψ)
            intr.xs_m[1](xs, ψ)
        end
        e1, em = cis(twopi * θ), cis(twopi * m1 * θ)
        sb = sd = sx = zero(ComplexF64)
        @inbounds for j in eachindex(dbob)
            sb += dbob[j] * em
            sd += divx[j] * em
            sx += xs[j] * em
            em *= e1
        end
        eν = cis(n * g.nu((ψ, θ)))
        A = (w^2 * divxfac * sd + (w^2 - 0.5 * lam * g.B((ψ, θ)) / g.bo) * sb) * eν
        return A, chrg * c.s * c.psio * sx * eν / (im * n), ψ
    end
    # Eulerian drive −(μ b·δB − Ze v_gc·δA)/(2E) on ϕ = 0, without the gauge term. It is evaluated only outside the
    # switch surface, where δΦ is taken as zero (file header).
    function eulerian(u)
        R, Z = u[1], u[2]
        f = cylindrical_field(c, R, Z)
        _gc_rhs_rz!(du, u, p, 0.0)
        sc = v / c.ro
        VR, VZ = du[1] * sc, du[2] * sc
        XR, Xφ, XZ = _ext_fields(ext, c, R, Z, f.ψN)
        AP = mu * (f.BR * XR + f.Bφ * Xφ + f.BZ * XZ) / f.B + chrg * R / (im * n) * (VZ * XR - VR * XZ)
        return -AP / (2 * energy)
    end
    # Values on the nodes: (τ, integrand without the gauge term, G at the node), one per side at a crossing.
    vals = Tuple{Float64,ComplexF64,ComplexF64,Bool}[]
    for (τ, side) in nodes
        u = sol(ub, τ)
        ψN = cylindrical_field(c, u[1], u[2]).ψN
        if side == 1
            A, G = lagrangian(u, ψN)
            push!(vals, (τ, A, G, true))
        elseif side == 0
            push!(vals, (τ, eulerian(u), zero(ComplexF64), false))
        else
            A, G = lagrangian(u, min(ψN, ext.psi_switch))
            P = eulerian(u)
            # order the two sides along the orbit
            wasin = isempty(vals) ? true : vals[end][4]
            wasin ? (push!(vals, (τ, A, G, true)); push!(vals, (τ, P, G, false))) : (push!(vals, (τ, P, G, false)); push!(vals, (τ, A, G, true)))
        end
    end
    failed[] && return false
    # Phase: e^{−inϕ} along the orbit, with the mean advance taken out as in `_orbit_action!`.
    u0, uend = sol.u[1], sol.u[end]
    Δφ = uend[3] - u0[3]
    phase(τ) = cis(-n * (sol(ub, τ)[3] - u0[3] - Δφ * τ / τn))
    # Gauge on each outside stretch. With K = (v/R₀)G e^{−inϕ}/(2E), the outside integrand in the rotating frame is h − dK/dτ,
    # h the Eulerian drive times e^{−inϕ}. K = a K₊ + b K₋ blends the two gauges that cancel h from either end (K₊ from the
    # exit value, K₋ from the entry value); with a + b = 1 the integrand becomes −(da/dτ)C, C = K(exit) − K(entry) + ∫h dτ
    # the net action of the stretch, and K is continuous at both crossings. A stretch through the start of the period is
    # one stretch, its head taken one period later (τ + τn, ϕ + Δϕ).
    gauge = zeros(ComplexF64, length(vals))
    stretches = Vector{Int}[]
    for k in eachindex(vals)
        vals[k][4] && continue
        if k > 1 && !vals[k-1][4]
            push!(stretches[end], k)
        else
            push!(stretches, [k])
        end
    end
    if length(stretches) > 1 && stretches[1][1] == 1 && stretches[end][end] == length(vals)
        append!(stretches[end], popfirst!(stretches))
    end
    nin = count(x -> x[4], vals)
    for idx in stretches
        nin == 0 && break
        # unwrapped time and toroidal angle along the stretch
        wrap = [i > 1 && idx[i] < idx[i-1] for i in eachindex(idx)]
        wrap = cumsum(wrap) .> 0
        τu = [vals[j][1] + (w ? τn : 0.0) for (j, w) in zip(idx, wrap)]
        rotu = [cis(-n * (sol(ub, vals[j][1])[3] + (w ? Δφ : 0.0))) for (j, w) in zip(idx, wrap)]
        τa, τb = τu[1], τu[end]
        τb > τa || continue
        K(i) = vals[idx[i]][3] * rotu[i] * (v / c.ro) / (2 * energy)
        h(i) = vals[idx[i]][2] * rotu[i]
        C = K(1) - K(length(idx)) + sum((h(i) + h(i + 1)) * (τu[i+1] - τu[i]) / 2 for i in 1:length(idx)-1; init=zero(ComplexF64))
        for (i, j) in enumerate(idx)
            _, _, da, _ = _taper(taper, (τu[i] - τa) / (τb - τa))
            gauge[j] = -da / (τb - τa) * C / rotu[i] - vals[j][2]
        end
    end
    wbbar = twopi / τn
    for (i, l) in enumerate(-lmax:lmax)
        lo = flip ? -l : l
        I = zero(ComplexF64)
        for j in 1:length(vals)-1
            τ1, τ2 = vals[j][1], vals[j+1][1]
            τ2 > τ1 || continue
            f1 = (vals[j][2] + gauge[j]) * phase(τ1) * cis(-lo * twopi * τ1 / τn)
            f2 = (vals[j+1][2] + gauge[j+1]) * phase(τ2) * cis(-lo * twopi * τ2 / τn)
            I += (f1 + f2) * (τ2 - τ1) / 2
        end
        out[i] = wbbar * abs2(I * g.ro) / 2 / g.ro^2
    end
    return true
end
