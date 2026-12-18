# Closed-form integrals over flat triangles, shared by the field of uniformly magnetized polyhedra (a surface charge
# on each face) and of thin-conductor surface currents (a uniform current density on each cell).

# A flat triangle: its vertices, unit normal (counterclockwise vertex order), outward in-plane edge normals and edge lengths.
struct _TriangleFace
    v::NTuple{3,SVector{3,Float64}}
    n::SVector{3,Float64}
    m::NTuple{3,SVector{3,Float64}}
    len::NTuple{3,Float64}
end

function _TriangleFace(a::AbstractVector, b::AbstractVector, c::AbstractVector)
    v = (SVector{3,Float64}(a), SVector{3,Float64}(b), SVector{3,Float64}(c))
    normal = cross(v[2] - v[1], v[3] - v[1])
    n = normal / norm(normal)
    tangents = ntuple(k -> v[mod1(k + 1, 3)] - v[k], 3)
    return _TriangleFace(v, n, ntuple(k -> cross(tangents[k], n) / norm(tangents[k]), 3), ntuple(k -> norm(tangents[k]), 3))
end

# Whether a triangle has no area to round-off: its integrals vanish and its normal is undefined, so it is skipped.
function _degenerate_triangle(a::AbstractVector, b::AbstractVector, c::AbstractVector)
    ab, ac = SVector{3,Float64}(b) - SVector{3,Float64}(a), SVector{3,Float64}(c) - SVector{3,Float64}(a)
    return norm(cross(ab, ac)) <= 1e-12 * max(sum(abs2, ab), sum(abs2, ac), sum(abs2, ac - ab))
end

# Signed solid angle of the triangle with vertices r + a, r + b, r + c seen from r, positive when the triangle is
# counterclockwise seen from r's side (Eriksson, Math. Mag. 63, 184 (1990); Van Oosterom & Strackee, IEEE Trans. Biomed. Eng. 30, 125 (1983)).
@inline function _solid_angle(a, b, c, na=norm(a), nb=norm(b), nc=norm(c))
    return -2 * atan(dot(a, cross(b, c)), na * nb * nc + dot(a, b) * nc + dot(a, c) * nb + dot(b, c) * na)
end

# ∫ (r − r′)/|r − r′|³ dA′ over a flat triangle: n̂ Ω + Σ_edges m̂ₑ ln[(R₁ + R₂ + ℓ)/(R₁ + R₂ − ℓ)], with Ω the signed solid
# angle (Wilton et al., IEEE Trans. Antennas Propag. 32, 276 (1984)).
@inline function _triangle_kernel(r, f::_TriangleFace)
    a, b, c = f.v[1] - r, f.v[2] - r, f.v[3] - r
    R = (norm(a), norm(b), norm(c))
    edges = sum(f.m[k] * log((R[k] + R[mod1(k + 1, 3)] + f.len[k]) / (R[k] + R[mod1(k + 1, 3)] - f.len[k])) for k in 1:3)
    return _solid_angle(a, b, c, R...) * f.n + edges
end
