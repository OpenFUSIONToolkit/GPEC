# Writes the two synthetic sources of this example: plates.h5, three ferritic boxes outboard of the plasma, and
# loop_currents.h5, a tilted current loop in the ThinCurr plot-file layout. Run it to regenerate them.
using Pkg
Pkg.activate(joinpath(@__DIR__, "../.."))
using GeneralizedPerturbedEquilibrium, HDF5

# Three 3 × 8 × 10 cm boxes at R = 2.38 m, a quarter turn apart: a broken ring, which drives n = 1.
corners = [-1 1 1 -1 -1 1 1 -1; -1 -1 1 1 -1 -1 1 1; -1 -1 -1 -1 1 1 1 1]
faces = [1 4 3; 1 3 2; 5 6 7; 5 7 8; 1 2 6; 1 6 5; 2 3 7; 2 7 6; 3 4 8; 3 8 7; 4 1 5; 4 5 8]'
rot(φ) = [cos(φ) -sin(φ) 0; sin(φ) cos(φ) 0; 0 0 1]
boxes = [rot(φ) * ([2.38, 0.0, 0.0] .+ [0.015, 0.04, 0.05] .* corners) for φ in (0.0, π / 2, π)]
plates = GeneralizedPerturbedEquilibrium.ForcingTerms.MagneticMaterial("plates", reduce(hcat, boxes), reduce(hcat, [faces .+ 8(k - 1) for k in 1:3]),
    [0, 12, 24, 36], 1.6, 0.8)
GeneralizedPerturbedEquilibrium.ForcingTerms.write_magnetic_material_h5(joinpath(@__DIR__, "plates.h5"), [plates])

# A 5 cm wide strip along a circle of radius 2.6 m tilted by 0.1 rad about x, carrying 1 kA as a uniform surface current.
nseg, w, current = 180, 0.05, 1e3
u, v = [1.0, 0.0, 0.0], [0.0, cos(0.1), sin(0.1)]
ring(r) = reduce(hcat, [r .* (cos(t) .* u .+ sin(t) .* v) for t in 2π .* (0:nseg-1) ./ nseg])
V = hcat(ring(2.6 - w / 2), ring(2.6 + w / 2))
T = hcat(reduce(hcat, [[k, nseg + k, nseg + mod1(k + 1, nseg)] for k in 1:nseg]), reduce(hcat, [[k, nseg + mod1(k + 1, nseg), mod1(k + 1, nseg)] for k in 1:nseg]))
along(c) = (k = T[1, c] > nseg ? T[1, c] - nseg : T[1, c]; d = V[:, mod1(k + 1, nseg)] .- V[:, k]; d ./ hypot(d...))
K = reduce(hcat, [(current / w) .* along(c) for c in axes(T, 2)])
h5open(joinpath(@__DIR__, "loop_currents.h5"), "w") do f
    f["thincurr/smesh/R"] = Float32.(V)
    f["thincurr/smesh/LC"] = Int32.(T .- 1)
    f["thincurr/smesh/0000/J"] = Float32.(K)
    HDF5.attrs(f["thincurr/smesh/0000/J"])["CENTERING"] = "Cell"
    HDF5.attrs(f["thincurr/smesh/0000/J"])["TYPE"] = "Vector"
end
