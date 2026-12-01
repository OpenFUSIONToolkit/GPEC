"""
    PerturbedFields

R–Z plots of the off-surface magnetic fields in the `PerturbedFields` group of a GPEC HDF5 file or from an in-memory
`PerturbedField`.
"""
module PerturbedFields

using HDF5

using ..Analysis: register!, _require, REASONS, _draw
import ...PerturbedEquilibrium: PerturbedField, FieldTargets, harmonics, field_grid

const Source = Union{AbstractString,PerturbedField}

const PERTURBED_FIELDS_ROOT = "PerturbedFields"
const _PARTS = (:plasma, :coil, :total, :equilibrium)
const _COMPONENTS = (:B_R, :B_Z, :B_phi, :B_abs)

"""
    read_perturbed_fields(h5path; parts=nothing)

Read the `PerturbedFields` group of a GPEC HDF5 file into a NamedTuple matching the in-memory extractor, throwing an
`ArgumentError` if absent.
"""
function read_perturbed_fields(h5path::AbstractString; parts=nothing)
    h5open(h5path, "r") do fid
        haskey(fid, PERTURBED_FIELDS_ROOT) ||
            throw(ArgumentError("read_perturbed_fields: $(REASONS[:perturbed_fields])"))
        g = fid[PERTURBED_FIELDS_ROOT]
        o = g["Operator"]
        available = [p for p in _PARTS if haskey(g, uppercasefirst(String(p)))]
        chosen = parts === nothing ? available : Symbol.(collect(parts))
        isempty(chosen) && throw(ArgumentError("parts is empty"))
        for p in chosen
            p in available || throw(ArgumentError("part :$p not in $h5path (stored: $(join(available, ", ")))"))
        end
        pairs = [p => (grp = uppercasefirst(String(p)); (; B_R=read(g["$grp/B_R"]), B_Z=read(g["$grp/B_Z"]), B_phi=read(g["$grp/B_phi"]))) for p in chosen]
        return (; R=read(g["R"]), Z=read(g["Z"]), region=read(g["region"]),
            plasma_R=read(o["plasma_R"]), plasma_Z=read(o["plasma_Z"]),
            n=read(g["n"]), helicity=read(g["helicity"]),
            parts=chosen, data=NamedTuple(pairs))
    end
end

function _perturbed_fields_data(src::PerturbedField; grid::Union{Nothing,FieldTargets}=nothing, parts=nothing)
    g = grid === nothing ? field_grid(src) : grid
    g.axes === nothing && throw(ArgumentError("grid must be a field_grid"))
    nR, nZ = length.(g.axes)
    chosen = parts === nothing ? (src.coil === nothing ? [:plasma] : [:plasma, :coil, :total]) : Symbol.(collect(parts))
    isempty(chosen) && throw(ArgumentError("parts is empty"))
    for p in chosen
        p in _PARTS || throw(ArgumentError("unknown part :$p (known: $(join(_PARTS, ", ")))"))
        p === :coil && src.coil === nothing && throw(ArgumentError("the coil part needs coil forcing"))
    end
    cache = IdDict()
    region = nothing
    pairs = map(chosen) do p
        H = harmonics(getfield(src, p), g; cache)
        region === nothing && (region = reshape(H.region, nR, nZ))
        val = if p === :equilibrium
            (; B_R=reshape(real.(H.B_R[:, 1]), nR, nZ),
                B_Z=reshape(real.(H.B_Z[:, 1]), nR, nZ),
                B_phi=reshape(real.(H.B_ϕ[:, 1]), nR, nZ))
        else
            (; B_R=reshape(H.B_R, nR, nZ, :),
                B_Z=reshape(H.B_Z, nR, nZ, :),
                B_phi=reshape(H.B_ϕ, nR, nZ, :))
        end
        p => val
    end
    surf = src.plasma.surface
    return (; R=g.axes[1], Z=g.axes[2], region,
        plasma_R=surf.x, plasma_Z=surf.z, n=src.plasma.n_modes, helicity=src.plasma.helicity,
        parts=chosen, data=NamedTuple(pairs))
end

_perturbed_fields_data(h5path::AbstractString; parts=nothing) = read_perturbed_fields(h5path; parts)

function _plot_perturbed_fields end

"""
    plot_perturbed_fields(src; component=:B_R, phi=0.0, n=nothing, parts=nothing, grid=nothing, save_path=nothing)

Poloidal R–Z heatmaps of the off-surface magnetic field parts (`plasma`, `coil`, `total`; or `equilibrium` on request) on
a shared colour scale, with the control surface outlined and `plasma` masked inside it. `src` is a `PerturbedField` or a
`gpec.h5` path.

### Keyword arguments

  - `component`: `:B_R`, `:B_Z`, `:B_phi` (along machine φ), or `:B_abs` (complex modulus for one mode, real magnitude at `phi` when summed)
  - `phi`: Machine toroidal angle in radians for the real field synthesis
  - `n`: Single toroidal mode number, or `nothing` to sum all stored modes
  - `parts`: Subset and order of parts to draw, or `nothing` for all available parts
  - `grid`: Custom `FieldTargets` grid (in-memory `PerturbedField` only)
  - `save_path`: Output path to save the figure
"""
function plot_perturbed_fields(src::Source; component::Symbol=:B_R, phi::Real=0.0, n::Union{Nothing,Integer}=nothing,
    parts=nothing, grid::Union{Nothing,FieldTargets}=nothing, save_path=nothing)
    _require(plot_perturbed_fields, src)
    component in _COMPONENTS ||
        throw(ArgumentError("component must be one of $(join(_COMPONENTS, ", ")) (got :$component)"))
    src isa AbstractString && grid !== nothing &&
        throw(ArgumentError("grid is only supported for an in-memory PerturbedField"))
    d = src isa AbstractString ? _perturbed_fields_data(src; parts) : _perturbed_fields_data(src; grid, parts)
    n === nothing || Int(n) in d.n ||
        throw(ArgumentError("n = $n not found (stored: $(join(d.n, ", ")))"))
    return _draw(_plot_perturbed_fields, d, component, Float64(phi), n === nothing ? nothing : Int(n); save_path)
end

register!(plot_perturbed_fields, (PerturbedField, AbstractString), (:perturbed_fields,),
    "Off-surface perturbed magnetic field in R–Z across the available parts")

export read_perturbed_fields, plot_perturbed_fields

end # module PerturbedFields
