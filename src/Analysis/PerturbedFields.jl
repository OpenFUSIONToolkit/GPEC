"""
    PerturbedFields

R–Z plots of the off-surface magnetic fields in the `PerturbedFields` group of a GPEC HDF5 file or from an in-memory
`PerturbedField`.
"""
module PerturbedFields

using HDF5

using ..Analysis: register!, _require, REASONS, _draw
import ...PerturbedEquilibrium: PerturbedField, FieldTargets, harmonics, field_grid, _FIELD_PARTS, _check_parts

const Source = Union{AbstractString,PerturbedField}

const PERTURBED_FIELDS_ROOT = "PerturbedFields"
const _COMPONENTS = (:B_R, :B_Z, :B_phi, :B_abs)

"""
    read_perturbed_fields(h5path; parts=nothing)

Read the `PerturbedFields` group of a GPEC HDF5 file into a NamedTuple (`R`, `Z`, `region`, `plasma_R`, `plasma_Z`, `n`,
`helicity`, `parts`, `data`, and `singular` holding `PerturbedFields/Singular` when stored or `nothing` otherwise).
"""
read_perturbed_fields(h5path::AbstractString; parts=nothing) = _read_perturbed_fields(h5path, parts, true)

function _read_perturbed_fields(h5path::AbstractString, parts, with_singular::Bool)
    isfile(h5path) || throw(ArgumentError("no such file: $h5path"))
    hdf5_open(h5path, "r") do fid
        haskey(fid, PERTURBED_FIELDS_ROOT) ||
            throw(ArgumentError("read_perturbed_fields: $(REASONS[:perturbed_fields])"))
        g, o = fid[PERTURBED_FIELDS_ROOT], fid["$PERTURBED_FIELDS_ROOT/Operator"]
        available = [p for p in _FIELD_PARTS if haskey(g, uppercasefirst(String(p)))]
        perturbed = filter(!=(:equilibrium), available)
        chosen = parts === :_plot_default ? (isempty(perturbed) ? available : perturbed) :
                 parts === nothing ? available : unique(_check_parts(parts))
        isempty(chosen) && throw(ArgumentError("no field parts stored in $h5path"))
        for p in chosen
            p in available || throw(ArgumentError("part :$p not in $h5path (stored: $(join(available, ", ")))"))
        end
        pairs = [p => (grp = g[uppercasefirst(String(p))]; (; B_R=read(grp["B_R"]), B_Z=read(grp["B_Z"]), B_phi=read(grp["B_phi"]))) for p in chosen]
        base = (; R=read(g["R"]), Z=read(g["Z"]), region=read(g["region"]),
            plasma_R=read(o["plasma_R"]), plasma_Z=read(o["plasma_Z"]),
            n=read(g["n"]), helicity=read(g["helicity"]),
            parts=chosen, data=NamedTuple(pairs))
        with_singular || return base
        singular = if haskey(g, "Singular")
            s = g["Singular"]
            (; rational_index=read(s["rational_index"]), rational_m=read(s["rational_m"]),
                rational_n=read(s["rational_n"]), rational_psi=read(s["rational_psi"]),
                resonant_current=read(s["resonant_current"]),
                B_R=read(s["B_R"]), B_Z=read(s["B_Z"]), B_phi=read(s["B_phi"]))
        end
        return (; base..., singular)
    end
end

function _perturbed_fields_data(src::PerturbedField; grid::Union{Nothing,FieldTargets}=nothing,
    nR::Union{Nothing,Integer}=nothing, nZ::Union{Nothing,Integer}=nothing, parts=nothing)
    grid !== nothing && (nR !== nothing || nZ !== nothing) &&
        throw(ArgumentError("pass either grid or nR/nZ, not both"))
    g = grid === nothing ?
        field_grid(src; (nR === nothing ? (;) : (; nR=Int(nR)))..., (nZ === nothing ? (;) : (; nZ=Int(nZ)))...) : grid
    g.axes === nothing && throw(ArgumentError("grid must be a field_grid"))
    nr, nz = length.(g.axes)
    chosen = parts === nothing ? (src.coil === nothing ? [:plasma] : [:plasma, :coil, :total]) : unique(_check_parts(parts))
    :coil in chosen && src.coil === nothing && throw(ArgumentError("the coil part needs coil forcing"))
    h = src.plasma.helicity
    to_lab_phi(X) = h == -1 ? X : -X
    cache = IdDict()
    region = nothing
    pairs = map(chosen) do p
        H = harmonics(getfield(src, p), g; cache)
        region === nothing && (region = reshape(H.region, nr, nz))
        val = if p === :equilibrium
            (; B_R=reshape(real.(H.B_R[:, 1]), nr, nz),
                B_Z=reshape(real.(H.B_Z[:, 1]), nr, nz),
                B_phi=reshape(to_lab_phi(real.(H.B_ϕ[:, 1])), nr, nz))
        else
            (; B_R=reshape(H.B_R, nr, nz, :),
                B_Z=reshape(H.B_Z, nr, nz, :),
                B_phi=reshape(to_lab_phi(H.B_ϕ), nr, nz, :))
        end
        p => val
    end
    surf = src.plasma.surface
    return (; R=g.axes[1], Z=g.axes[2], region,
        plasma_R=surf.x, plasma_Z=surf.z, n=src.plasma.n_modes, helicity=h,
        parts=chosen, data=NamedTuple(pairs))
end

_perturbed_fields_data(h5path::AbstractString; parts=nothing) =
    _read_perturbed_fields(h5path, parts === nothing ? :_plot_default : parts, false)

function _plot_perturbed_fields end

"""
    plot_perturbed_fields(src; component=:B_R, phi=0.0, n=nothing, parts=nothing, grid=nothing, nR=nothing, nZ=nothing, save_path=nothing)

Poloidal R–Z heatmaps of the off-surface magnetic field parts (`plasma`, `coil`, `total`; or `equilibrium` on request) on
a shared colour scale, with the control surface outlined and `plasma` masked inside it. `src` is a `PerturbedField` or a
`gpec.h5` path.

### Keyword arguments

  - `component`: `:B_R`, `:B_Z`, `:B_phi` (along machine φ), or `:B_abs` (φ-independent envelope `√(|B_R|² + |B_φ|² + |B_Z|²)` for a single `n`, or `|B(φ)|` at `phi` across multiple `n`)
  - `phi`: Machine toroidal angle in radians for the real field synthesis
  - `n`: Single toroidal mode number, or `nothing` to sum all stored modes
  - `parts`: Subset and order of parts to draw, or `nothing` for all available perturbed parts
  - `grid`: Custom `FieldTargets` grid (in-memory `PerturbedField` only; mutually exclusive with `nR`, `nZ`)
  - `nR`, `nZ`: Grid point counts along `R` and `Z` for the default grid (in-memory `PerturbedField` only)
  - `save_path`: Output path to save the figure
"""
function plot_perturbed_fields(src::Source; component::Symbol=:B_R, phi::Real=0.0, n::Union{Nothing,Integer}=nothing,
    parts=nothing, grid::Union{Nothing,FieldTargets}=nothing,
    nR::Union{Nothing,Integer}=nothing, nZ::Union{Nothing,Integer}=nothing, save_path=nothing)
    _require(plot_perturbed_fields, src)
    component in _COMPONENTS ||
        throw(ArgumentError("component must be one of $(join(_COMPONENTS, ", ")) (got :$component)"))
    src isa AbstractString && (grid !== nothing || nR !== nothing || nZ !== nothing) &&
        throw(ArgumentError("grid, nR, and nZ are only supported for an in-memory PerturbedField"))
    d = src isa AbstractString ? _perturbed_fields_data(src; parts) : _perturbed_fields_data(src; grid, nR, nZ, parts)
    n_mode = n === nothing ? nothing : Int(n)
    if d.parts == [:equilibrium]
        n_mode === nothing || n_mode == 0 ||
            throw(ArgumentError("equilibrium B₀ is axisymmetric (n = 0); got n = $n_mode"))
        n_mode = nothing
    else
        n_mode === nothing || n_mode in d.n ||
            throw(ArgumentError("n = $n_mode not found (stored: $(join(d.n, ", ")))"))
    end
    return _draw(_plot_perturbed_fields, d, component, Float64(phi), n_mode; save_path)
end

register!(plot_perturbed_fields, (PerturbedField, AbstractString), (:perturbed_fields,),
    "Off-surface perturbed magnetic field in R–Z across the available parts")

export read_perturbed_fields, plot_perturbed_fields

end # module PerturbedFields
