# References:
#   - exact f_t:              Hirshman & Sigmar, Nucl. Fusion 21, 1079 (1981), Eq. (4.54)
#   - Lin-Liu & Miller:       Phys. Plasmas 2, 1666 (1995), Eqs. (4), (7), (18)-(19)
#   - ε-only fit:             OMFIT `f_t`

"""
    TrappedFraction

The effective trapped-particle fraction f_t of a flux surface, shared by every neoclassical closure (resistivity,
bootstrap current, the modified Rutherford bootstrap term) so that all of them see the same f_t.

[`trapped_fraction`](@ref) takes |B| sampled on one surface and the flux-surface-average weights of the samples, and
dispatches on a [`TrappedFractionMethod`](@ref):

| method             | f_t                                                                              |
|:------------------ |:-------------------------------------------------------------------------------- |
| `HirshmanSigmar()` | exact pitch-angle integral (default)                                             |
| `LinLiuMiller()`   | Lin-Liu & Miller 1995 weighted bound ¾ f_tu + ¼ f_tl, the TokaMaker / OMFIT form |

The shape fit [`trapped_fraction_eps`](@ref) needs no |B| samples; it is a fallback, not an estimate of the exact f_t.
"""
module TrappedFraction

using FastGaussQuadrature: gausslegendre

export TrappedFractionMethod, HirshmanSigmar, LinLiuMiller
export trapped_fraction, trapped_fraction_nodes, trapped_fraction_eps

"""
Abstract tag for a trapped-fraction evaluation from |B| on a flux surface; see [`trapped_fraction`](@ref).
"""
abstract type TrappedFractionMethod end

"""
    HirshmanSigmar(; n=16, ratio=8)

Exact trapped-particle fraction (Hirshman & Sigmar 1981, Eq. 4.54), the quantity the Sauter (1999) and Redl (2021)
fits are defined against. `n` and `ratio` set the pitch-angle quadrature of [`trapped_fraction_nodes`](@ref).
"""
struct HirshmanSigmar <: TrappedFractionMethod
    n::Int
    ratio::Float64
end
HirshmanSigmar(; n::Integer=16, ratio::Real=8) = HirshmanSigmar(n, ratio)

"""
    LinLiuMiller()

Lin-Liu & Miller 1995 weighted mean (Eqs. 18-19) of the upper (Eq. 4) and lower (Eq. 7) bounds, the form TokaMaker
and OMFIT `fluxSurfaces` evaluate; within about 1e-3 of [`HirshmanSigmar`](@ref).
"""
struct LinLiuMiller <: TrappedFractionMethod end

"""
    trapped_fraction(B, w, method=HirshmanSigmar()) -> Float64

Trapped-particle fraction of a flux surface from `B`, |B| at sample points on the surface, and `w`, the
flux-surface-average weights of those points (quadrature weight × Jacobian; normalized here, so ⟨1⟩ = 1). On a
periodic θ grid, leave out the repeated endpoint. With h = B/B_max:

```
HirshmanSigmar:  f_t = 1 − ¾ ⟨h²⟩ ∫₀¹ λ dλ / ⟨√(1 − λh)⟩
LinLiuMiller:    f_t = ¾ f_tu + ¼ f_tl,
                 f_tu = 1 − ⟨h²⟩/h̄² · (1 − √(1 − h̄) · (1 + h̄/2)),   h̄ = ⟨h⟩
                 f_tl = 1 − ⟨h²⟩ · ⟨(1 − √(1 − h) · (1 + h/2)) / h²⟩
```

B_max is the largest sample, so the θ grid must resolve the field maximum.
"""
function trapped_fraction(B::AbstractVector{<:Real}, w::AbstractVector{<:Real}, method::TrappedFractionMethod=HirshmanSigmar())
    length(B) == length(w) || throw(ArgumentError("trapped_fraction: B and w lengths differ"))
    !isempty(B) || throw(ArgumentError("trapped_fraction: no samples"))
    all(>(0), B) || throw(ArgumentError("trapped_fraction: |B| must be > 0"))
    all(>=(0), w) && sum(w) > 0 || throw(ArgumentError("trapped_fraction: weights must be ≥ 0 with a positive sum"))
    return _trapped_fraction(method, B, w)
end

trapped_fraction(::Real, ::Real, ::Real, ::Real) =
    throw(ArgumentError("trapped_fraction(avg_B, avg_Bsq, B_min, B_max) is removed; pass |B| samples and weights: trapped_fraction(B, w)"))

# Weighted surface average of f(Bᵢ), normalized by Σw.
_avg(f, B, w) = sum(i -> w[i] * f(B[i]), eachindex(B, w)) / sum(w)

function _trapped_fraction(m::HirshmanSigmar, B, w)
    B_max = maximum(B)
    lambda, weight = trapped_fraction_nodes(minimum(B) / B_max; n=m.n, ratio=m.ratio)
    integral = sum(k -> weight[k] / _avg(b -> sqrt(max(1.0 - lambda[k] * b / B_max, 0.0)), B, w), eachindex(lambda))
    return clamp(1.0 - 0.75 * _avg(b -> (b / B_max)^2, B, w) * integral, 0.0, 1.0)
end

function _trapped_fraction(::LinLiuMiller, B, w)
    B_max = maximum(B)
    h_bar = _avg(b -> b / B_max, B, w)
    avg_h2 = _avg(b -> (b / B_max)^2, B, w)
    f_tu = 1.0 - avg_h2 / h_bar^2 * (1.0 - sqrt(1.0 - h_bar) * (1.0 + 0.5 * h_bar))
    avg_hf = _avg(b -> (h = min(b / B_max, 1.0); (1.0 - sqrt(1.0 - h) * (1.0 + 0.5 * h)) / h^2), B, w)
    f_tl = 1.0 - avg_h2 * avg_hf
    return clamp(0.75 * f_tu + 0.25 * f_tl, 0.0, 1.0)
end

"""
    trapped_fraction_nodes(h_min; n=16, ratio=8) -> (lambda, weight)

Pitch-angle nodes of the [`HirshmanSigmar`](@ref) integral on a surface with h_min = B_min/B_max, such that
∫₀¹ λ g(λ) dλ ≈ Σₖ weight[k] g(lambda[k]). With λ = 1 − x², the integrand varies on the scale x ~ √(1 − h_min) near
x = 0, so the nodes are `n`-point Gauss-Legendre on the panels [0, s], [s, ratio·s], … , 1 with s = √(1 − h_min).
On the model surface B ∝ 1/(1 + ε cos θ) the defaults give f_t to within 1e-10 for 0 ≤ ε ≤ 0.9, with 16 to 112 nodes.
"""
function trapped_fraction_nodes(h_min::Real; n::Integer=16, ratio::Real=8)
    ratio > 1 || throw(ArgumentError("trapped_fraction_nodes: ratio must be > 1"))
    edges = [0.0]
    s = sqrt(clamp(1.0 - h_min, 0.0, 1.0))
    while 0 < s < 1
        push!(edges, s)
        s *= ratio
    end
    push!(edges, 1.0)
    xg, wg = gausslegendre(n)
    lambda = Float64[]
    weight = Float64[]
    for (a, b) in zip(edges[1:end-1], edges[2:end])
        x = @. a + 0.5 * (b - a) * (xg + 1.0)
        append!(lambda, @. 1.0 - x^2)
        append!(weight, @. 0.5 * (b - a) * wg * 2.0 * x * (1.0 - x^2))
    end
    return lambda, weight
end

"""
    trapped_fraction_eps(eps) -> Float64

ε-only shape fit (OMFIT `f_t`), the fallback when no |B| samples are available:

```
f_c ≈ (1 − ε)² / (√(1 − ε²) · (1 + 1.46·√ε + 0.2·ε))
f_t = 1 − f_c
```
"""
function trapped_fraction_eps(eps::Real)
    e = clamp(eps, 0.0, 1.0 - 1e-12)
    fc = (1.0 - e)^2 / (sqrt(1.0 - e^2) * (1.0 + 1.46 * sqrt(e) + 0.2 * e))
    return clamp(1.0 - fc, 0.0, 1.0)
end

end # module TrappedFraction
