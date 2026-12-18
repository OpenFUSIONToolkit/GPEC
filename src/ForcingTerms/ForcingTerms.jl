module ForcingTerms
# Module for external field specification and forcing term calculations

using DelimitedFiles
using FFTW: fft, ifft
using HDF5
using LinearAlgebra
using Printf: @sprintf
using StaticArrays: SVector
using Statistics: median

import ..Equilibrium
import ..Utilities
import ..Utilities.FourierTransforms
import ..Utilities.FourierTransforms: compute_fourier_coefficients

"""
    ForcingTermsControl

User-facing control parameters from TOML [ForcingTerms] section. A deck run resolves its relative
file paths against the deck directory; a script's resolve against the working directory.

## Fields

Every source the section holds drives the perturbed equilibrium, and their spectra are summed.

Forcing file:

  - `forcing_data_file::String` - Path to a forcing-mode table (n, m, complex amplitude); empty for none
  - `forcing_data_format::String` - Format of the forcing-mode table: "ascii" or "hdf5"

Coils and magnetic materials (both sampled on the `mtheta_coil × nzeta_coil` boundary grid):

  - `machine::String` - Machine name prefix for .dat files (e.g. "d3d")
  - `dat_dir::String` - Directory containing .dat files; defaults to bundled `coil_geometries/`
  - `mtheta_coil::Int` - Poloidal grid resolution for boundary field evaluation (default: 480)
  - `nzeta_coil::Int` - Toroidal grid resolution; 0 = auto, 32(|n| + 1)
  - `coil_sets_raw::Vector{Dict{String,Any}}` - Parsed `[[ForcingTerms.coil_set]]` TOML blocks
  - `magnetic_materials_raw::Vector{Dict{String,Any}}` - Parsed `[[ForcingTerms.magnetic_material]]` TOML blocks; see [`MagneticMaterialConfig`](@ref)
  - `thincurr_raw::Vector{Dict{String,Any}}` - Parsed `[[ForcingTerms.thincurr]]` TOML blocks; see [`ThinCurrConfig`](@ref)
"""
@kwdef struct ForcingTermsControl
    forcing_data_file::String = ""
    forcing_data_format::String = "ascii"

    machine::String = ""
    dat_dir::String = ""
    mtheta_coil::Int = 480
    nzeta_coil::Int = 0
    coil_sets_raw::Vector{Dict{String,Any}} = Dict{String,Any}[]
    magnetic_materials_raw::Vector{Dict{String,Any}} = Dict{String,Any}[]
    thincurr_raw::Vector{Dict{String,Any}} = Dict{String,Any}[]
end

"""
    ForcingMode

Data structure for a single forcing mode.

## Fields

  - `n::Int` - Toroidal mode number

  - `m::Int` - Poloidal mode number
  - `amplitude::ComplexF64` - Complex amplitude in unit-norm convention (= Fortran Phi_x,
    T·m² per unit-norm cell) after loading. File inputs are tagged by their input convention:

      + `"normal_field_T"`: B·n̂ in Tesla (2π-angle); converted to unit-norm on load
      + `"sfl_flux_Wb"`: SFL flux in 2π-angle convention; multiplied by (2π)² on load
      + `"unit_flux"`: already unit-norm (a run's materialized forcing, recorded for replay); loaded as is
"""
Base.@kwdef mutable struct ForcingMode
    n::Int = 0
    m::Int = 0
    amplitude::ComplexF64 = 0.0 + 0.0im
end

"""
    load_forcing_data!(forcing_modes, filepath, forcing_data_format, verbose=false) -> String

Load forcing data from ASCII or HDF5 file. Returns the normalization tag read
from the file (or `"normal_field_T"` by default if no tag is present).

**Normalization tags** (set in the file, not in the TOML):

  - `"normal_field_T"` (default): Fourier modes of B·n̂ [Tesla], 2π-angle convention;
    converted to unit-norm (Phi_x) on load.
  - `"sfl_flux_Wb"`: SFL flux R×(B_R·∂Z/∂θ - B_Z·∂R/∂θ) [T·m²], 2π-angle convention.
    Multiplied by (2π)² on load to reach unit-norm (Phi_x).
  - `"unit_flux"`: already unit-norm (Phi_x), as a run records its materialized forcing for replay; loaded as is.

**ASCII format** — optional `# normalization: <tag>` header line, then data rows:

```
# normalization: normal_field_T
1  2  0.5  0.1
1  3  0.3  -0.2
```

Columns: n, m, amplitude_real, amplitude_imag

**HDF5 format** — optional root attribute `normalization` (string), plus datasets:

  - `"n"`: Integer array of toroidal mode numbers
  - `"m"`: Integer array of poloidal mode numbers
  - `"amplitude_real"`: Real parts of amplitudes
  - `"amplitude_imag"`: Imaginary parts of amplitudes
"""
function load_forcing_data!(
    forcing_modes::Vector{ForcingMode},
    filepath::String,
    forcing_data_format::String,
    verbose::Bool=false
)::String

    if verbose
        @info "Loading forcing data from $filepath"
    end

    norm_tag = if forcing_data_format == "ascii"
        load_forcing_ascii!(forcing_modes, filepath, verbose)
    elseif forcing_data_format == "hdf5"
        load_forcing_hdf5!(forcing_modes, filepath, verbose)
    else
        error("Unknown forcing data format: $(forcing_data_format). Use 'ascii' or 'hdf5'.")
    end

    if verbose
        @info "Loaded $(length(forcing_modes)) forcing modes (normalization: $norm_tag)"
    end
    return norm_tag
end

"""
    load_forcing_ascii!(forcing_modes, filepath, verbose) -> String

Load forcing data from ASCII file. Returns normalization tag (`"normal_field_T"` by default).

Optional first `# normalization: <tag>` header line sets the normalization.
Remaining `#`-prefixed lines and blank lines are ignored. Data columns: n, m, amplitude_real, amplitude_imag.
"""
function load_forcing_ascii!(
    forcing_modes::Vector{ForcingMode},
    filepath::String,
    verbose::Bool
)::String
    if !isfile(filepath)
        error("Forcing data file not found: $filepath")
    end

    norm_tag = "normal_field_T"  # default

    # Scan header lines for normalization tag before passing to readdlm
    open(filepath, "r") do io
        for line in eachline(io)
            stripped = strip(line)
            isempty(stripped) && continue
            startswith(stripped, '#') || break  # stop at first non-comment line
            m = match(r"#\s*normalization\s*:\s*(\S+)", stripped)
            if !isnothing(m)
                norm_tag = m.captures[1]
            end
        end
    end

    data = readdlm(filepath; comments=true, comment_char=('#'))
    nrows = size(data, 1)
    ncols = size(data, 2)

    if ncols < 4
        error("ASCII forcing file must have 4 columns (n, m, amplitude_real, amplitude_imag)")
    end
    bad = findfirst(i -> !all(x -> x isa Real, @view(data[i, 1:4])) || !isinteger(data[i, 1]) || !isinteger(data[i, 2]), 1:nrows)
    bad === nothing || error("ASCII forcing file row $bad is not integer n and m followed by two numbers: $(join(data[bad, :], " "))")

    empty!(forcing_modes)

    for i in 1:nrows
        n = Int(data[i, 1])
        m = Int(data[i, 2])
        real_part = Float64(data[i, 3])
        imag_part = Float64(data[i, 4])

        push!(forcing_modes, ForcingMode(;
            n=n,
            m=m,
            amplitude=complex(real_part, imag_part)
        ))
    end
    return norm_tag
end

"""
    load_forcing_hdf5!(forcing_modes, filepath, verbose) -> String

Load forcing data from HDF5 file. Returns normalization tag (`"normal_field_T"` by default).

Optional root attribute `normalization` (string) sets the normalization.
Required datasets: `n`, `m`, `amplitude_real`, `amplitude_imag`.
"""
function load_forcing_hdf5!(
    forcing_modes::Vector{ForcingMode},
    filepath::String,
    verbose::Bool
)::String
    if !isfile(filepath)
        error("Forcing data file not found: $filepath")
    end
    return Utilities.hdf5_open(file -> load_forcing_from_h5_group!(forcing_modes, file), filepath, "r")
end

# Coil-forcing helpers; these depend on ForcingTermsControl and ForcingMode defined above.
include("CoilGeometry.jl")
include("BiotSavart.jl")
include("TriangleKernel.jl")
include("MagneticMaterial.jl")
include("ThinCurr.jl")
include("CoilFourier.jl")

"""
    save_forcing_to_h5(forcing_modes::Vector{ForcingMode}, group; normalization="normal_field_T")

Write forcing modes to an open HDF5 group (or file root) in the layout `load_forcing_hdf5!`
consumes: datasets `n`, `m`, `amplitude_real`, `amplitude_imag` and the `normalization`
attribute. Used by the gpec.h5 snapshot writer so the replay path can re-read forcing data
from the output file with no reference to the original ASCII/HDF5 ingest file.
"""
function save_forcing_to_h5(forcing_modes::Vector{ForcingMode}, group; normalization::String="normal_field_T")
    group["n"] = Int[mode.n for mode in forcing_modes]
    group["m"] = Int[mode.m for mode in forcing_modes]
    group["amplitude_real"] = Float64[real(mode.amplitude) for mode in forcing_modes]
    group["amplitude_imag"] = Float64[imag(mode.amplitude) for mode in forcing_modes]
    HDF5.attrs(group)["normalization"] = normalization
    return nothing
end

"""
    load_forcing_from_h5_group!(forcing_modes::Vector{ForcingMode}, group) -> String

Populate `forcing_modes` from an already-open HDF5 group (or file root) with datasets `n`,
`m`, `amplitude_real`, `amplitude_imag`, and return its `normalization` attribute
(`"normal_field_T"` when absent). Mirror of `save_forcing_to_h5`, shared by the forcing-file
reader and the rerun path that reads `gpec.h5/Input/RawInputs/ForcingTerms/`.
"""
function load_forcing_from_h5_group!(forcing_modes::Vector{ForcingMode}, group)::String
    tag = haskey(HDF5.attrs(group), "normalization") ? HDF5.attrs(group)["normalization"] : "normal_field_T"
    n_array = read(group, "n")
    m_array = read(group, "m")
    amp_real = read(group, "amplitude_real")
    amp_imag = read(group, "amplitude_imag")

    if length(n_array) != length(m_array) || length(n_array) != length(amp_real)
        error("Inconsistent array lengths in HDF5 forcing group")
    end

    empty!(forcing_modes)
    for i in eachindex(n_array)
        push!(forcing_modes, ForcingMode(;
            n=Int(n_array[i]),
            m=Int(m_array[i]),
            amplitude=complex(amp_real[i], amp_imag[i])
        ))
    end
    return tag
end

"""
    ForcingField

Abstract supertype of every external-forcing description the scripting API accepts: a
resonant-magnetic-perturbation field, described by where it comes from and how strongly it
drives (a forcing-mode file, a coil set with currents, or a precomputed spectrum).

Construction checks the description and throws an `ArgumentError` naming the problem: a forcing file must exist and
parse as a mode table with a known normalization, and every coil set must resolve to geometry and carry currents. The
modes are materialized against an equilibrium only when the perturbed-equilibrium stage runs, so one `ForcingField` can
drive several solves.

## Construction

    ForcingField(path; format=..., scale=1.0)
    ForcingField(coil_sets; scale=1.0, kwargs...)
    ForcingField(cfg::CoilConfig; scale=1.0)
    ForcingField(ctrl::ForcingTermsControl; scale=1.0)
    ForcingField(modes::Vector{ForcingMode}; scale=1.0)
    ForcingField(materials::Vector{MagneticMaterial}; groups=nothing, mtheta_coil=480, nzeta_coil=0, scale=1.0)

The first form points at a forcing-mode file, `format` defaulting to `"hdf5"` for an `.h5`
or `.hdf5` extension and `"ascii"` otherwise. The second form takes one coil set or a vector of them, each a
NamedTuple or Dict with the `[[ForcingTerms.coil_set]]` keys:

```julia
ForcingField((name="c", currents=[1e3, 500, -500, -1e3, -500, 500]); machine="d3d")   # the DIII-D C-coil, in amperes
ForcingField([(name="iu", currents=iu), (name="il", currents=il)]; machine="d3d")
ForcingField((source="pf_hoop", radius=12.0, height=1.2, currents=[2e3]))
```

Its remaining `kwargs` are the [`ForcingTermsControl`](@ref) coil settings (`machine`, `dat_dir`, `mtheta_coil`,
`nzeta_coil`). The third form takes the same coil description already parsed, and the fourth a deck's `[ForcingTerms]`
section, the sum of every source it holds. The file forms return a [`ForcingFile`](@ref) leaf and the coil forms a [`ForcingCoils`](@ref) leaf. The last form
takes a control-surface spectrum computed elsewhere, already in the unit-norm `Φ_x` convention, and returns a
spectrum-literal leaf ([`ForcingSpectrum`](@ref)). The material form takes one [`MagneticMaterial`](@ref) set or several,
saturated along the equilibrium field, whose field is sampled on the `mtheta_coil × nzeta_coil` boundary grid, and
returns a [`ForcingMagneticMaterial`](@ref) leaf; `groups`, one label per set, merges sets into named forcing sources.

## Algebra

`+`, `-` and multiplication by a real or complex scalar (a complex factor phase-rotates the
perturbation) build lazy linear combinations. The response is linear in the forcing, so each term
is materialized on the control surface and the mode amplitudes are summed.

```julia
nominal = ForcingField("nominal_efc.dat")
weld_field = ForcingField("weld_fields.h5"; scale=0.5)
total = 2.0 * nominal + weld_field       # lazy: records terms and weights, computes nothing
pe = perturbed_equilibrium(plasma_response(ffs), total)   # materializes each term, sums, drives PE
```

Physical amplitude lives in the forcing description (per-conductor currents for coils,
`ForcingMode.amplitude` for files). `scale` is NOT a physical amplitude: it is the source's weight
in a linear combination, applied uniformly to the materialized spectrum of every toroidal mode.
A source that is not a scalar multiple of another needs its own description: a coil set with a
failed conductor is `nominal - failed_coil`, not `0.9 * nominal`.
"""
abstract type ForcingField end

"""
    ForcingFile

A forcing-mode file [`ForcingField`](@ref) leaf: a table of (n, m) amplitudes plus a complex weight.
Built by `ForcingField(path)`; scalar multiplication rescales the weight.

## Fields

  - `path::String` - Absolute path of the forcing-mode table.
  - `format::String` - `"ascii"` or `"hdf5"`; see [`load_forcing_data!`](@ref).
  - `scale::ComplexF64` - The source's weight in a linear combination, applied to the materialized control-surface spectrum (complex = phase rotation). Not a physical amplitude.
"""
struct ForcingFile <: ForcingField
    path::String
    format::String
    scale::ComplexF64
end

"""
    ForcingCoils

A coil [`ForcingField`](@ref) leaf: coil sets with their currents, whose Biot-Savart field is sampled on the control
surface, plus a complex weight. Built by `ForcingField(coil_sets)`; scalar multiplication rescales the weight.

## Fields

  - `config::CoilConfig` - The coil sets and the boundary grid their field is sampled on.
  - `scale::ComplexF64` - The source's weight in a linear combination, as for [`ForcingFile`](@ref).
"""
struct ForcingCoils <: ForcingField
    config::CoilConfig
    scale::ComplexF64
end

"""
    ForcingSpectrum

A spectrum-literal [`ForcingField`](@ref) leaf: control-surface forcing modes computed elsewhere, in the
unit-norm `Φ_x` convention the response consumes, plus a complex weight. Built by
`ForcingField(modes::Vector{ForcingMode})`; scalar multiplication rescales the weight.

## Fields

  - `name::String` - The source's name in the results (default `"spectrum"`).
  - `modes::Vector{ForcingMode}` - The control-surface spectrum, copied at construction.
  - `scale::ComplexF64` - The leaf's weight in a linear combination, as for [`ForcingFile`](@ref).
"""
struct ForcingSpectrum <: ForcingField
    name::String
    modes::Vector{ForcingMode}
    scale::ComplexF64
end

"""
    ForcingMagneticMaterial

A magnetic-material [`ForcingField`](@ref) leaf: sets of ferritic elements, each saturated along the equilibrium field at
its centroid when materialized, whose exact field is sampled on the control surface, plus a complex weight. Built by
`ForcingField(materials)`; scalar multiplication rescales the weight.

## Fields

  - `materials::Vector{MagneticMaterial}` - The material sets.
  - `groups::Vector{String}` - Forcing-source label of each set; sets sharing one are reported as one source, and `""` is the set's own name.
  - `mtheta::Int` - Poloidal points of the boundary grid.
  - `nzeta::Int` - Toroidal points of the boundary grid; 0 = auto, 32(|n| + 1).
  - `scale::ComplexF64` - The source's weight in a linear combination, as for [`ForcingFile`](@ref).
"""
struct ForcingMagneticMaterial <: ForcingField
    materials::Vector{MagneticMaterial}
    groups::Vector{String}
    mtheta::Int
    nzeta::Int
    scale::ComplexF64
end

"""
    ForcingThinCurr

A thin-conductor [`ForcingField`](@ref) leaf: surface currents from ThinCurr solutions, whose exact field is sampled on
the control surface, plus a complex weight. Built by `ForcingField(currents)`; scalar multiplication rescales the weight.

## Fields

  - `sources::Vector{ThinCurrCurrents}` - The surface currents; each is reversed when its `ip_sign` differs from the equilibrium's.
  - `groups::Vector{String}` - Forcing-source label of each; sources sharing one are reported as one source, and `""` is the source's own name.
  - `mtheta::Int` - Poloidal points of the boundary grid.
  - `nzeta::Int` - Toroidal points of the boundary grid; 0 = auto, 32(|n| + 1).
  - `scale::ComplexF64` - The source's weight in a linear combination, as for [`ForcingFile`](@ref).
"""
struct ForcingThinCurr <: ForcingField
    sources::Vector{ThinCurrCurrents}
    groups::Vector{String}
    mtheta::Int
    nzeta::Int
    scale::ComplexF64
end

# A single-source ForcingField: one forcing description plus its weight.
const ForcingLeaf = Union{ForcingFile,ForcingCoils,ForcingSpectrum,ForcingMagneticMaterial,ForcingThinCurr}

"""
    ForcingFieldSum

A lazy linear combination of [`ForcingFile`](@ref), [`ForcingCoils`](@ref), [`ForcingSpectrum`](@ref), [`ForcingMagneticMaterial`](@ref) and [`ForcingThinCurr`](@ref) leaves, built by `+`/`-`
on [`ForcingField`](@ref)s. Holds the flattened term list; scalar multiplication distributes onto
the leaves. Materialization evaluates each term against the equilibrium and sums the mode
amplitudes — valid because the perturbed-equilibrium response is linear in the forcing.

## Fields

  - `terms::Vector{ForcingLeaf}` - The flattened weighted leaves.
"""
struct ForcingFieldSum <: ForcingField
    terms::Vector{ForcingLeaf}
end

"""
    _infer_format(path) -> String

Forcing-data format implied by a file extension: `"hdf5"` for `.h5`/`.hdf5`, else `"ascii"`.
"""
_infer_format(path::AbstractString) = lowercase(splitext(path)[2]) in (".h5", ".hdf5") ? "hdf5" : "ascii"

const _NORMALIZATIONS = ("normal_field_T", "sfl_flux_Wb", "unit_flux")

# Read a forcing-mode file now, so a missing or malformed file fails when the source is built.
function _check_forcing_file(path::AbstractString, format::AbstractString)
    isfile(path) || throw(ArgumentError("ForcingField: no forcing file at $path"))
    sources = try
        load_forcing_sources(path, format)
    catch err
        throw(
            ArgumentError(
                "ForcingField: $path is not a forcing-mode table (format $format): $(sprint(showerror, err)). " *
                "A mode table holds rows of n, m, Re, Im (see `load_forcing_data!`); a coil geometry file goes in a coil set, " *
                "as in ForcingField((name=\"set\", dat_file=path, currents=[...]))."
            )
        )
    end
    for src in sources
        label = length(sources) == 1 ? path : "source \"$(src.name)\" of $path"
        isempty(src.modes) && throw(ArgumentError("ForcingField: $label holds no forcing modes"))
        src.normalization in _NORMALIZATIONS ||
            throw(ArgumentError("ForcingField: $label declares normalization \"$(src.normalization)\"; use one of $(join(_NORMALIZATIONS, ", "))"))
    end
    return nothing
end

# Resolve every coil set now, so an unknown key, a missing geometry file or a missing current fails when the source is
# built; window-pane sets placed by standoff need the plasma surface and are resolved when materialized.
function _check_coil_sets(cfg::CoilConfig)
    isempty(cfg.coil_sets) && throw(ArgumentError("ForcingField: a coil source needs at least one coil set"))
    for sc in cfg.coil_sets
        label = isempty(sc.name) ? "a coil set" : "coil set \"$(sc.name)\""
        all(iszero, sc.currents) && throw(ArgumentError("ForcingField: $label has no currents; give `currents` in amperes, one per conductor"))
        isnan(sc.standoff) || continue
        cs = try
            _build_raw_coil_set(cfg, sc)
        catch err
            hint =
                isempty(cfg.machine) && sc.source in ("", "file") && isempty(sc.dat_file) && isempty(sc.h5_file) ?
                " (a named set is read from <machine>_<name>.dat: pass machine=\"d3d\", say, or give a dat_file)" : ""
            throw(ArgumentError("ForcingField: $label: $(sprint(showerror, err))$hint"))
        end
        length(sc.currents) > cs.ncoil &&
            throw(ArgumentError("ForcingField: $label has $(length(sc.currents)) currents for its $(cs.ncoil) conductors"))
    end
    return nothing
end

function ForcingField(cfg::CoilConfig; scale::Number=1.0)
    _check_coil_sets(cfg)
    return ForcingCoils(cfg, ComplexF64(scale))
end

function ForcingField(path::AbstractString; format::String=_infer_format(path), scale::Number=1.0)
    format in ("ascii", "hdf5") || throw(ArgumentError("ForcingField: forcing_data_format \"$format\" is not \"ascii\" or \"hdf5\""))
    _check_forcing_file(abspath(path), format)
    return ForcingFile(abspath(path), format, ComplexF64(scale))
end

function ForcingField(ctrl::ForcingTermsControl; scale::Number=1.0)
    ctrl.forcing_data_format in ("ascii", "hdf5") ||
        throw(
            ArgumentError(
                "ForcingField: forcing_data_format \"$(ctrl.forcing_data_format)\" is not \"ascii\" or \"hdf5\"" *
                (ctrl.forcing_data_format == "coil" ? "; remove it, since [ForcingTerms] now sums its coil sets with every other source it holds" : "")
            )
        )
    sources = ForcingField[]
    isempty(ctrl.coil_sets_raw) || push!(sources, ForcingField(CoilConfig(ctrl)))
    isempty(ctrl.forcing_data_file) || push!(sources, ForcingField(ctrl.forcing_data_file; format=ctrl.forcing_data_format))
    isempty(ctrl.magnetic_materials_raw) ||
        let cfgs = _parse_magnetic_material_config.(ctrl.magnetic_materials_raw)
            push!(sources, ForcingField(load_magnetic_material.(cfgs); groups=[c.group for c in cfgs], ctrl.mtheta_coil, ctrl.nzeta_coil))
        end
    isempty(ctrl.thincurr_raw) ||
        let cfgs = _parse_thincurr_config.(ctrl.thincurr_raw)
            push!(sources, ForcingField(load_thincurr.(cfgs); groups=[c.group for c in cfgs], ctrl.mtheta_coil, ctrl.nzeta_coil))
        end
    isempty(sources) && throw(
        ArgumentError(
            "ForcingField: [ForcingTerms] holds no forcing source; give [[ForcingTerms.coil_set]], " *
            "[[ForcingTerms.magnetic_material]] or [[ForcingTerms.thincurr]] blocks, or a forcing_data_file"
        )
    )
    return scale * sum(sources)
end

# A coil set as the [[ForcingTerms.coil_set]] table: a Dict or NamedTuple, keys as strings or symbols.
_coil_dict(d::AbstractDict) = Dict{String,Any}(string(k) => v for (k, v) in d)
_coil_dict(nt::NamedTuple) = Dict{String,Any}(string(k) => v for (k, v) in pairs(nt))
_coil_dict(x) = throw(ArgumentError("ForcingField: a coil set is a Dict or NamedTuple of [[ForcingTerms.coil_set]] keys, not a $(typeof(x))"))

ForcingField(coil_sets::AbstractVector; scale::Number=1.0, kwargs...) =
    ForcingField(ForcingTermsControl(; coil_sets_raw=_coil_dict.(coil_sets), kwargs...); scale)
ForcingField(coil_set::Union{AbstractDict,NamedTuple}; kwargs...) = ForcingField([coil_set]; kwargs...)

function ForcingField(materials::Vector{MagneticMaterial}; groups=nothing, mtheta_coil::Int=480, nzeta_coil::Int=0, scale::Number=1.0)
    isempty(materials) && throw(ArgumentError("ForcingField: a magnetic material source needs at least one set"))
    groups = groups === nothing ? fill("", length(materials)) : String.(collect(groups))
    length(groups) == length(materials) || throw(ArgumentError("ForcingField: $(length(groups)) groups for $(length(materials)) material sets"))
    return ForcingMagneticMaterial(materials, groups, mtheta_coil, nzeta_coil, ComplexF64(scale))
end
ForcingField(material::MagneticMaterial; kwargs...) = ForcingField([material]; kwargs...)

function ForcingField(currents::Vector{ThinCurrCurrents}; groups=nothing, mtheta_coil::Int=480, nzeta_coil::Int=0, scale::Number=1.0)
    isempty(currents) && throw(ArgumentError("ForcingField: a ThinCurr source needs at least one set of surface currents"))
    groups = groups === nothing ? fill("", length(currents)) : String.(collect(groups))
    length(groups) == length(currents) || throw(ArgumentError("ForcingField: $(length(groups)) groups for $(length(currents)) ThinCurr sources"))
    return ForcingThinCurr(currents, groups, mtheta_coil, nzeta_coil, ComplexF64(scale))
end
ForcingField(currents::ThinCurrCurrents; kwargs...) = ForcingField([currents]; kwargs...)

function ForcingField(modes::Vector{ForcingMode}; name::AbstractString="spectrum", scale::Number=1.0)
    isempty(modes) && throw(ArgumentError("ForcingField: a spectrum needs at least one forcing mode"))
    all(m -> isfinite(m.amplitude), modes) || throw(ArgumentError("ForcingField: a spectrum amplitude is not finite"))
    return ForcingSpectrum(String(name), [ForcingMode(; n=mode.n, m=mode.m, amplitude=mode.amplitude) for mode in modes], ComplexF64(scale))
end

"""
Flattened weighted-leaf list of any [`ForcingField`](@ref).
"""
_field_terms(f::ForcingLeaf) = ForcingLeaf[f]
_field_terms(f::ForcingFieldSum) = f.terms

Base.:+(a::ForcingField, b::ForcingField) = ForcingFieldSum(vcat(_field_terms(a), _field_terms(b)))
Base.:-(a::ForcingField) = -1 * a
Base.:-(a::ForcingField, b::ForcingField) = a + (-1 * b)
Base.:*(c::Number, f::ForcingFile) = ForcingFile(f.path, f.format, ComplexF64(c) * f.scale)
Base.:*(c::Number, f::ForcingCoils) = ForcingCoils(f.config, ComplexF64(c) * f.scale)
Base.:*(c::Number, f::ForcingSpectrum) = ForcingSpectrum(f.name, f.modes, ComplexF64(c) * f.scale)
Base.:*(c::Number, f::ForcingMagneticMaterial) = ForcingMagneticMaterial(f.materials, f.groups, f.mtheta, f.nzeta, ComplexF64(c) * f.scale)
Base.:*(c::Number, f::ForcingThinCurr) = ForcingThinCurr(f.sources, f.groups, f.mtheta, f.nzeta, ComplexF64(c) * f.scale)
Base.:*(c::Number, f::ForcingFieldSum) = ForcingFieldSum([c * t for t in f.terms])
Base.:*(f::ForcingField, c::Number) = c * f

"""
    load_forcing_sources(path, format) -> Vector{@NamedTuple{name::String, kind::String, modes::Vector{ForcingMode}, normalization::String}}

The forcing sources of a forcing-mode file, in order: one, named after the file, for an ASCII table or for an HDF5 file
with its modes at the root; otherwise one per group of the multi-source layout written by
[`save_forcing_sources_to_h5`](@ref). `kind` is the replay kind recorded with a source, `""` when none is.
"""
function load_forcing_sources(path::AbstractString, format::AbstractString)
    if format != "hdf5"
        modes = ForcingMode[]
        normalization = load_forcing_data!(modes, String(path), String(format))
        return [(; name=basename(path), kind="", modes, normalization)]
    end
    isfile(path) || error("Forcing data file not found: $path")
    return Utilities.hdf5_open(f -> load_forcing_sources_from_h5_group(f, basename(path)), path, "r")
end

"""
    load_forcing_sources_from_h5_group(group, name) -> Vector{@NamedTuple{name::String, kind::String, modes::Vector{ForcingMode}, normalization::String}}

The forcing sources of an open HDF5 group: the single source `name` when the group holds `n`, `m`, `amplitude_real` and
`amplitude_imag`, otherwise one per entry of its `source_name` dataset, each a subgroup in that layout.
"""
function load_forcing_sources_from_h5_group(group, name::AbstractString)
    haskey(group, "n") && return [_read_forcing_source(group, name)]
    haskey(group, "source_name") || error("a forcing group holds modes (n, m, amplitude_real, amplitude_imag) or a source_name list of source groups")
    return [_read_forcing_source(group[source], source) for source in read(group, "source_name")]
end

function _read_forcing_source(group, name::AbstractString)
    modes = ForcingMode[]
    normalization = load_forcing_from_h5_group!(modes, group)
    kind = haskey(HDF5.attrs(group), "kind") ? String(HDF5.attrs(group)["kind"]) : ""
    return (; name=String(name), kind, modes, normalization)
end

"""
    save_forcing_sources_to_h5(sources, group)

Write named forcing sources to an open HDF5 group in the multi-source layout: a `source_name` dataset giving their order
and one subgroup per source holding the datasets and `normalization` attribute of [`save_forcing_to_h5`](@ref), plus a
`kind` attribute. Each source has the fields `name`, `kind`, `modes` and `normalization`.
"""
function save_forcing_sources_to_h5(sources, group)
    names = String[s.name for s in sources]
    allunique(names) || throw(ArgumentError("forcing source names must be unique, got $(join(names, ", "))"))
    for name in names
        (isempty(name) || occursin('/', name) || name in (".", "source_name")) && throw(ArgumentError("\"$name\" cannot name a forcing source group"))
    end
    group["source_name"] = names
    for s in sources
        g = create_group(group, s.name)
        save_forcing_to_h5(s.modes, g; s.normalization)
        HDF5.attrs(g)["kind"] = s.kind
    end
    return nothing
end

export ForcingTermsControl, ForcingMode, ForcingField, load_forcing_data!, save_forcing_to_h5, load_forcing_from_h5_group!
export load_forcing_sources, load_forcing_sources_from_h5_group, save_forcing_sources_to_h5

end # module ForcingTerms
