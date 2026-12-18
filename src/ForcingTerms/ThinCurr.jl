"""
    ThinCurrCurrents

Surface currents on a thin conductor from one ThinCurr solution: the triangle mesh and a current density that is
uniform within each triangle, read from a ThinCurr plot file by [`read_thincurr`](@ref).

## Fields

  - `name::String` - Source identifier.
  - `vertices::Matrix{Float64}` - Vertex coordinates `[3, nvertex]` (x, y, z) in metres, in the machine Cartesian frame of the coil geometry.
  - `triangles::Matrix{Int}` - Vertex indices (1-based) of each triangle `[3, ntriangle]`.
  - `current_density::Matrix{Float64}` - Surface current density of each triangle `[3, ntriangle]` (Cartesian, A/m).
  - `ip_sign::Int` - Sign of the plasma current in the frame the currents were solved in (`-1` for ITER's TGCS); a
    source driving an equilibrium of the other sign has its currents reversed.
  - `time::Float64` - Time of the saved step in the ThinCurr run's own clock, in seconds; `NaN` for a static solution.
"""
struct ThinCurrCurrents
    name::String
    vertices::Matrix{Float64}
    triangles::Matrix{Int}
    current_density::Matrix{Float64}
    ip_sign::Int
    time::Float64
    function ThinCurrCurrents(name, vertices, triangles, current_density, ip_sign, time)
        label = "ThinCurr source \"$name\""
        size(vertices, 1) == 3 || throw(ArgumentError("$label: vertices must be 3 × nvertex, got $(size(vertices))"))
        size(triangles, 1) == 3 || throw(ArgumentError("$label: triangles must be 3 × ntriangle, got $(size(triangles))"))
        size(current_density) == size(triangles) ||
            throw(ArgumentError("$label: current_density must be 3 × $(size(triangles, 2)), one vector per triangle, got $(size(current_density))"))
        all(i -> 1 <= i <= size(vertices, 2), triangles) || throw(ArgumentError("$label: a triangle indexes a vertex outside 1:$(size(vertices, 2))"))
        all(isfinite, vertices) && all(isfinite, current_density) || throw(ArgumentError("$label: vertices and current density must be finite"))
        ip_sign in (-1, 1) || throw(ArgumentError("$label: ip_sign must be +1 or -1, the plasma current sign of the frame its currents are in"))
        return new(String(name), vertices, triangles, current_density, ip_sign, Float64(time))
    end
end

"""
    ThinCurrConfig

One `[[ForcingTerms.thincurr]]` TOML block.

## Fields

  - `name::String` - Source identifier.
  - `group::String` - Forcing-source label; sources sharing a group are reported as one source, named by it (default: the name).
  - `h5_file::String` - ThinCurr plot file (`oft_xdmf.0001.h5`).
  - `tags::Vector{String}` - Cell-centred current fields of the file to sum (default `["J"]`, the field of a transient run).
  - `time::Float64` - Time of the transient step to read, in the ThinCurr run's clock, in seconds; `NaN` (the default) for a static solution.
  - `ip_sign::Int` - Sign of the plasma current in the frame the currents were solved in (`-1` for ITER's TGCS); required.
"""
Base.@kwdef struct ThinCurrConfig
    name::String = ""
    group::String = ""
    h5_file::String = ""
    tags::Vector{String} = ["J"]
    time::Float64 = NaN
    ip_sign::Int = 0
end

function _parse_thincurr_config(d::AbstractDict)
    known = Set(String.(fieldnames(ThinCurrConfig)))
    unknown = sort([String(k) for k in keys(d) if !(String(k) in known)])
    isempty(unknown) || throw(ArgumentError("unknown keys $(unknown) in [[ForcingTerms.thincurr]]. Known: $(sort(collect(known)))."))
    return ThinCurrConfig(; (Symbol(k) => (k == "tags" ? String.(v) : v) for (k, v) in d)...)
end

"""
    load_thincurr(cfg::ThinCurrConfig) -> ThinCurrCurrents

Read the ThinCurr source of one `[[ForcingTerms.thincurr]]` block.
"""
function load_thincurr(cfg::ThinCurrConfig)
    label = "[[ForcingTerms.thincurr]] \"$(cfg.name)\""
    isempty(cfg.h5_file) && throw(ArgumentError("$label needs an h5_file"))
    cfg.ip_sign == 0 && throw(ArgumentError("$label needs ip_sign, the plasma current sign of the frame its currents are in (-1 for ITER's TGCS)"))
    return read_thincurr(cfg.h5_file; cfg.tags, time=isnan(cfg.time) ? nothing : cfg.time, cfg.ip_sign, name=isempty(cfg.name) ? "thincurr" : cfg.name)
end

# ThinCurr plot-file layout (h5py order; Julia reads each array transposed):
#   thincurr/smesh/R            (nvertex, 3)   vertex coordinates, metres
#   thincurr/smesh/LC           (ntriangle, 3) 0-based vertex indices
#   thincurr/smesh/<group>/<tag> (ntriangle, 3) cell-centred field (attributes CENTERING = "Cell", TYPE = "Vector")
# A group with a TIME dataset is one saved step of a transient run; a group without one holds static solutions.

"""
    read_thincurr(path; tags=["J"], time=nothing, ip_sign, name="thincurr") -> ThinCurrCurrents

Read the surface currents of a ThinCurr plot file (`oft_xdmf.0001.h5`, written by `save_current` and `build_XDMF`, or by
`plot_td` for a transient run): the mesh and the sum of the cell-centred current fields `tags`, in A/m. Without `time`,
the tags must be found in exactly one group of the file. With `time` (seconds, in the run's own clock), the saved step
nearest to it is read, within half the median step spacing. `ip_sign` is the sign of the plasma current in the frame
the currents were solved in.
"""
function read_thincurr(path::AbstractString; tags=["J"], time::Union{Nothing,Real}=nothing, ip_sign::Integer, name::AbstractString="thincurr")
    tags = String[String(t) for t in tags]
    isempty(tags) && throw(ArgumentError("read_thincurr: give at least one current tag"))
    isfile(path) || throw(ArgumentError("read_thincurr: no ThinCurr plot file at $path"))
    return Utilities.hdf5_open(path, "r") do f
        haskey(f, "thincurr/smesh/R") && haskey(f, "thincurr/smesh/LC") || throw(ArgumentError("read_thincurr: $path has no ThinCurr mesh (thincurr/smesh/R, LC)"))
        smesh = f["thincurr/smesh"]
        groups = [g for g in keys(smesh) if smesh[g] isa HDF5.Group]
        holding = [g for g in groups if all(t -> haskey(smesh[g], t), tags)]
        isempty(holding) && throw(ArgumentError("read_thincurr: no group of $path holds all of $(join(tags, ", "))"))
        step_time(g) = haskey(smesh[g], "TIME") ? Float64(only(read(smesh[g], "TIME"))) : NaN
        group, t = if time === nothing
            length(holding) == 1 || throw(
                ArgumentError(
                    "read_thincurr: $(join(tags, ", ")) is saved in $(length(holding)) groups of $path; give the time of the step to read " *
                    "(saved times: $(join(filter(!isnan, step_time.(holding)), ", ")))"
                )
            )
            only(holding), step_time(only(holding))
        else
            steps = [g for g in holding if !isnan(step_time(g))]
            isempty(steps) && throw(ArgumentError("read_thincurr: $path holds no saved time steps of $(join(tags, ", "))"))
            times = step_time.(steps)
            k = argmin(abs.(times .- time))
            spacing = length(times) > 1 ? median(diff(sort(times))) : 0.0
            abs(times[k] - time) <= spacing / 2 ||
                throw(ArgumentError("read_thincurr: no saved step of $path near t = $time s; the steps are at $(join(sort(times), ", ")) s"))
            steps[k], times[k]
        end
        triangles = Int.(read(smesh, "LC")) .+ 1
        K = zeros(size(triangles))
        for tag in tags
            d = smesh[group][tag]
            attr(k) = haskey(HDF5.attrs(d), k) ? (v = HDF5.attrs(d)[k]; v isa AbstractArray ? only(v) : v) : ""
            attr("CENTERING") == "Cell" && attr("TYPE") == "Vector" ||
                throw(ArgumentError("read_thincurr: $tag in $path is not a cell-centred vector field (CENTERING = \"Cell\", TYPE = \"Vector\")"))
            K .+= Float64.(read(d))
        end
        ThinCurrCurrents(name, Float64.(read(smesh, "R")), triangles, K, ip_sign, t)
    end
end

"""
    compute_thincurr_field!(B_R, B_phi, B_Z, obs_R, obs_phi, obs_Z, currents::ThinCurrCurrents, sign)

Exact field of the surface currents, `sign` times as stored, at observation points given in cylindrical coordinates (m,
rad, m), as cylindrical components in tesla; a point on a triangle is an error. A uniform current density K on a flat
triangle gives B = μ₀/4π K × ∫ (r − r′)/|r − r′|³ dA′ (see `_triangle_kernel`). Threaded over observation points; the
outputs are overwritten.
"""
function compute_thincurr_field!(
    B_R::AbstractVector{Float64},
    B_phi::AbstractVector{Float64},
    B_Z::AbstractVector{Float64},
    obs_R::AbstractVector{Float64},
    obs_phi::AbstractVector{Float64},
    obs_Z::AbstractVector{Float64},
    currents::ThinCurrCurrents,
    sign::Real
)
    nobs = length(obs_R)
    @assert length(obs_phi) == nobs && length(obs_Z) == nobs
    @assert length(B_R) == nobs && length(B_phi) == nobs && length(B_Z) == nobs
    V, T = currents.vertices, currents.triangles
    cells = [c for c in axes(T, 2) if !_degenerate_triangle(view(V, :, T[1, c]), view(V, :, T[2, c]), view(V, :, T[3, c]))]
    faces = [_TriangleFace(view(V, :, T[1, c]), view(V, :, T[2, c]), view(V, :, T[3, c])) for c in cells]
    K = [sign * SVector{3,Float64}(view(currents.current_density, :, c)) for c in cells]
    Utilities.@gpec_threads for i in 1:nobs
        sp, cp = sincos(obs_phi[i])
        r = SVector(obs_R[i] * cp, obs_R[i] * sp, obs_Z[i])
        B = zero(SVector{3,Float64})
        for c in eachindex(faces)
            _check_off_triangle(faces[c], r, currents.name)
            B += cross(K[c], _triangle_kernel(r, faces[c]))
        end
        B_R[i] = MU0_OVER_4PI * (B[1] * cp + B[2] * sp)
        B_phi[i] = MU0_OVER_4PI * (-B[1] * sp + B[2] * cp)
        B_Z[i] = MU0_OVER_4PI * B[3]
    end
    return nothing
end

# The kernel diverges on a triangle's edges and is two-valued on its face: refuse a point within a micrometre of one.
@inline function _check_off_triangle(f::_TriangleFace, r, name)
    height = dot(r - f.v[1], f.n)
    abs(height) < _ON_TRIANGLE_DISTANCE || return nothing
    inside = all(k -> dot(r - f.v[k], f.m[k]) <= _ON_TRIANGLE_DISTANCE, 1:3)
    inside && throw(ArgumentError(@sprintf("ThinCurr source \"%s\": the point (x, y, z) = (%.4f, %.4f, %.4f) m lies on a triangle", name, r...)))
    return nothing
end

const _ON_TRIANGLE_DISTANCE = 1e-6

"""
    thincurr_forcing_modes(currents, sign, equil, cfg::CoilConfig, n, m_low, m_high; psi) -> Vector{ForcingMode}

Unit-norm forcing modes (`Φ_x`) of toroidal mode `n` and poloidal modes `m_low:m_high` driven by the surface currents,
`sign` times as stored, on the control surface `psi` sampled on the boundary grid of `cfg` (`mtheta_coil`, `nzeta_coil`).
"""
function thincurr_forcing_modes(currents::ThinCurrCurrents, sign::Real, equil::Equilibrium.PlasmaEquilibrium, cfg::CoilConfig, n::Int, m_low::Int, m_high::Int;
    psi::Float64)
    forcing_grid = CoilForcingGrid(equil, cfg, n; psi)
    nobs = length(forcing_grid.obs_R)
    B_R, B_phi, B_Z = zeros(nobs), zeros(nobs), zeros(nobs)
    compute_thincurr_field!(B_R, B_phi, B_Z, forcing_grid.obs_R, forcing_grid.obs_phi, forcing_grid.obs_Z, currents, sign)
    bn = zeros(forcing_grid.grid.mtheta, forcing_grid.grid.nzeta)
    project_normal_flux!(bn, B_R, B_Z, forcing_grid.grid)
    return fourier_decompose_bn(bn, forcing_grid.grid, n, m_low, m_high)
end

export ThinCurrCurrents, ThinCurrConfig, read_thincurr, load_thincurr, thincurr_forcing_modes
