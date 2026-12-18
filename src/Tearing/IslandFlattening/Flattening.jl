# Flattening.jl
#
# The pressure gradient vanishes inside each island and is unchanged outside it; the
# pressure keeps its boundary value at the last profile point and is integrated inward,
# as in the Fortran GPEC saturated-island profile. This is the belt model of Chang & Callen (1990):
# each island flattens the whole annulus ψ_s ± width_factor·w/2. Islands that overlap flatten their union once. With the flattened intervals [a_k, b_k] merged, the integral is exact:
#
#   p_mod(ψ) = p(ψ) + Σ_{k: b_k > ψ} [p(b_k) − p(max(ψ, a_k))],
#
# so every point inward of an interval drops by p(a_k) − p(b_k), and points inside it sit
# at p(b_k). The stored energy removed is ΔW = (3/2) ∫ (p − p_mod) dV, integrated over ψ_N ∈ [0, 1] as the
# equilibrium's own global parameters are; an island clipped at the inner grid end flattens the core inside it too.

"""
    FlattenedIsland

One island of the set: mode numbers `m`, `n`, rational surface `psi` (ψ_N), full width `w`
(ψ_N) and the flattened interval `psi_in ≤ ψ ≤ psi_out` (`psi ± width_factor·w/2`), clipped to the profile grid.
`clipped` is true when the island reaches past either end of the grid.
"""
struct FlattenedIsland
    m::Int
    n::Int
    psi::Float64
    w::Float64
    psi_in::Float64
    psi_out::Float64
    clipped::Bool
end

"""
    IslandFlatteningResult

Static flattening of the equilibrium pressure across `islands`.

  - `widths`: the requested full widths keyed by `"m/n"` (ψ_N); every rational surface of each
    `m/n` gets the width, so both surfaces of a reversed-shear pair get the same one
  - `width_factor`: the flattened belt's width over the island's full width
  - `islands`: one `FlattenedIsland` per rational surface found
  - `intervals`: the flattened intervals, merged where islands overlap, inward to outward
  - `delta_p`: pressure drop across each merged interval, p(a_k) − p(b_k) (Pa); for an edge
    interval it is the pedestal-top pressure change
  - `psi`, `p`, `p_mod`: the profile grid with each interval's ends and midpoint added, the equilibrium and
    flattened pressures on it (Pa)
  - `W`, `delta_W`: stored energy (3/2)∫p dV over ψ_N ∈ [0, 1] and the part the islands remove (J)
  - `delta_p0`: on-axis pressure drop, the sum of `delta_p` (Pa)
  - `jbs_B`, `jbs_B_mod`, `jbs_fraction_lost`: the given bootstrap profile on `psi`, the same
    with the flattened intervals removed, and the fraction of its volume integral on them;
    empty and NaN when no profile was given. To leading order j_bs ∝ p′, so it vanishes where
    p′ does and is unchanged elsewhere. For ⟨j_bs·B⟩ the fraction is of ∫⟨j_bs·B⟩dV; for the
    toroidal bootstrap current pass j_φ⟨1/R⟩, since dA = ⟨1/R⟩dV/2π.
"""
struct IslandFlatteningResult
    widths::Dict{String,Float64}
    width_factor::Float64
    islands::Vector{FlattenedIsland}
    intervals::Vector{Tuple{Float64,Float64}}
    delta_p::Vector{Float64}
    psi::Vector{Float64}
    p::Vector{Float64}
    p_mod::Vector{Float64}
    W::Float64
    delta_W::Float64
    delta_p0::Float64
    jbs_B::Vector{Float64}
    jbs_B_mod::Vector{Float64}
    jbs_fraction_lost::Float64
end

"""
    merged_intervals(islands) -> Vector{Tuple{Float64,Float64}}

The union of the islands' flattened intervals as disjoint intervals, inward to outward.
Intervals that touch or overlap merge.
"""
function merged_intervals(islands::AbstractVector{FlattenedIsland})
    spans = sort!([(i.psi_in, i.psi_out) for i in islands if i.psi_out > i.psi_in])
    merged = Tuple{Float64,Float64}[]
    for (a, b) in spans
        if !isempty(merged) && a <= merged[end][2]
            merged[end] = (merged[end][1], max(merged[end][2], b))
        else
            push!(merged, (a, b))
        end
    end
    return merged
end

"""
    flattened_pressure(p, intervals, psi) -> Float64

The flattened pressure at `psi` for a pressure profile `p(ψ)` and disjoint flattened
`intervals`, anchored at the boundary value outside every interval.
"""
function flattened_pressure(p, intervals, psi::Real)
    pm = p(psi)
    for (a, b) in intervals
        b > psi && (pm += p(b) - p(max(psi, a)))
    end
    return pm
end

"""
    island_flattening(equil; widths, width_factor=1.0, jbs_B=nothing) -> IslandFlatteningResult

Flatten the pressure of `equil` across a belt of width `width_factor * widths["m/n"]` (ψ_N) centred on
every rational surface q = m/n (m, n > 0). `width_factor = 1` is the belt model of Chang & Callen (1990), as in
Fortran GPEC; for an isolated helical island with w ≫ w_c (Fitzpatrick 1995) the core pressure drop matches a belt of
about 0.69 w. `jbs_B`, a function of ψ_N giving a bootstrap profile, adds the part the flattening removes. The
pressure is anchored at the last point of the equilibrium profile grid, so for an island reaching the edge the result
depends on where that grid ends.
"""
function island_flattening(equil::PlasmaEquilibrium; widths::AbstractDict, width_factor::Real=1.0, jbs_B=nothing)
    prof = equil.profiles
    lo, hi = prof.xs[1], prof.xs[end]
    p(psi) = prof.P_spline(psi) / mu0
    dV(psi) = prof.dVdpsi_spline(psi)

    (isfinite(width_factor) && width_factor > 0) || throw(ArgumentError("width_factor must be finite and positive, got $width_factor"))
    requested = Dict{String,Float64}()
    islands = FlattenedIsland[]
    for (key, w) in widths
        m, n = _mode_numbers(key)
        label = "$m/$n"
        (isfinite(w) && w >= 0) || throw(ArgumentError("island width for $label must be finite and non-negative, got $w"))
        haskey(requested, label) && throw(ArgumentError("island \"$label\" is given twice"))
        requested[label] = w
        found = [s.psifac for s in _find_rational_surfaces(equil, n, n) if s.m == m]
        isempty(found) && @warn "No q = $label surface in the equilibrium; island skipped"
        for psi in found
            a, b = psi - width_factor * w / 2, psi + width_factor * w / 2
            push!(islands, FlattenedIsland(m, n, psi, w, max(a, lo), min(b, hi), a < lo || b > hi))
        end
    end
    sort!(islands; by=i -> i.psi)
    intervals = merged_intervals(islands)
    delta_p = [p(a) - p(b) for (a, b) in intervals]

    # Each interval's midpoint too, so an island between two profile knots still has a point inside it
    grid = sort!(unique!(vcat(prof.xs, (x for (a, b) in intervals for x in (a, (a + b) / 2, b))...)))
    p_eq = p.(grid)
    p_mod = [flattened_pressure(p, intervals, x) for x in grid]

    # Exact for the piecewise-cubic integrands: nodes on every knot and interval end.
    x, wq = gausslegendre(4)
    segment(f, a, b) = (b - a) / 2 * sum(wq[j] * f((b - a) / 2 * x[j] + (a + b) / 2) for j in eachindex(x))
    integrate(f, nodes=grid) = sum(segment(f, nodes[i], nodes[i+1]) for i in 1:(length(nodes)-1))
    # Over ψ_N ∈ [0, 1] like the equilibrium's global parameters, extrapolating the profile splines past the grid
    full = unique!(vcat(min(0.0, lo), grid, max(1.0, hi)))
    # An island clipped at the inner grid end also flattens the core inside it
    core_flat = any(i -> i.psi - width_factor * i.w / 2 < lo, islands)
    pm(psi) = flattened_pressure(p, intervals, core_flat ? max(psi, lo) : psi)
    W = 1.5 * integrate(psi -> p(psi) * dV(psi), full)
    delta_W = 1.5 * integrate(psi -> (p(psi) - pm(psi)) * dV(psi), full)

    # Open intervals, closed at a grid end they were clipped to
    inside(psi) = any(a < psi < b || (psi == a == lo) || (psi == b == hi) for (a, b) in intervals)
    if jbs_B === nothing
        jbs, jbs_mod, lost = Float64[], Float64[], NaN
    else
        jbs = Float64.(jbs_B.(grid))
        jbs_mod = [inside(xi) ? 0.0 : j for (xi, j) in zip(grid, jbs)]
        total = integrate(psi -> jbs_B(psi) * dV(psi))
        lost = sum(integrate_between(psi -> jbs_B(psi) * dV(psi), grid, a, b, segment) for (a, b) in intervals; init=0.0) / total
    end
    return IslandFlatteningResult(requested, Float64(width_factor), islands, intervals, delta_p, grid, p_eq, p_mod, W, delta_W, sum(delta_p; init=0.0),
        jbs, jbs_mod, lost)
end

# Integral of f over [a, b], whose ends are nodes of `grid`.
function integrate_between(f, grid, a, b, segment)
    i0, i1 = searchsortedfirst(grid, a), searchsortedfirst(grid, b)
    return sum(segment(f, grid[i], grid[i+1]) for i in i0:(i1-1); init=0.0)
end

function _mode_numbers(label::AbstractString)
    parts = split(label, "/")
    ok = length(parts) == 2 && all(s -> tryparse(Int, strip(s)) !== nothing, parts)
    ok || throw(ArgumentError("island widths are keyed by \"m/n\", e.g. \"2/1\"; got \"$label\""))
    m, n = parse.(Int, strip.(parts))
    (m > 0 && n > 0) || throw(ArgumentError("island \"$label\" needs positive m and n"))
    return m, n
end
