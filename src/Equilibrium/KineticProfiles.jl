"""
    KineticProfiles

Reading and processing kinetic profile data (density, temperature, rotation,
and optionally transport diffusivities) from the GPEC HDF5 kinetic format or
from legacy 6-column ASCII tables (`.gpeckf`/`.kin`). The processed output is a
`KineticProfileSplines` of independent named splines that downstream physics
modules (KineticForces NTV, etc.) read directly.
"""

using DelimitedFiles
using HDF5

# Physical constants and collisionality normalizations shared by `kinetic_profile_splines` and
# `resolve_ntv_species` (Krook collision frequency, Logan & Park 2013 Eq. 6).
const _EV_J = 1.602e-19          # eV → J
const _E_CHARGE = 1.602e-19      # elementary charge [C] (PENTRC-parity value, not CODATA)
const _NKIN = 100                # kinetic-profile resample: uniform ψ_n grid of _NKIN+1 points
const _KEV_J = 1.602e-16         # 1 keV in J (temperature normalization in the collision frequency)
const _NU_PREFAC = 3.5e17        # Krook collision-frequency prefactor
const _MP = 1.672_614e-27        # proton mass [kg]
const _ME = 9.109_1e-31          # electron mass [kg]
const _T_FLOOR_KEV = 1.0e-6      # collision-model temperature floor (1 meV), as Fortran PENTRC

# Temperature in keV for the collision model, floored so a cold edge node keeps a finite, positive ν.
_collision_tkev(T) = max(T / _KEV_J, _T_FLOOR_KEV)

# NRL-formulary Coulomb logarithm (natural log) at the floored temperature, floored at 1; n_e in m⁻³, T_e in J.
_coulomb_log(ne, Te) = max(17.3 - 0.5 * log(ne / 1.0e20) + 1.5 * log(_collision_tkev(Te)), 1.0)

# Warn once per kinetic source, as Fortran PENTRC, when a cold node engages the temperature or Coulomb-logarithm floor
# of a model rate (supplied rates in `data` use neither).
function _warn_collision_floors(source, data, ne, Te, Ti)
    data.nu_i !== nothing && data.nu_e !== nothing && return nothing
    any(T -> T / _KEV_J < _T_FLOOR_KEV, Te) | any(T -> T / _KEV_J < _T_FLOOR_KEV, Ti) &&
        @warn "$source: flooring T at 1 meV in the collision frequencies" maxlog = 1 _id = Symbol("T_floor ", source)
    data.lnLambda === nothing && any(i -> 17.3 - 0.5 * log(ne[i] / 1.0e20) + 1.5 * log(_collision_tkev(Te[i])) < 1, eachindex(ne)) &&
        @warn "$source: flooring the Coulomb logarithm at 1 in the collision frequencies" maxlog = 1 _id = Symbol("lnLambda_floor ", source)
    return nothing
end

# Names kinetic profiles in error messages by their provenance, when they carry one.
_describe(data) = isempty(data.provenance) ? "kinetic profiles" : "kinetic profiles ($(data.provenance))"

# Supplied rate on the kinetic grid: pchip in log space, as Fortran rates-v1, so it stays positive between points.
_supplied_rate(psi_in, v, psi_reg) = v === nothing ? nothing : exp.(_pchip_resample(psi_in, log.(v), psi_reg))

# Hard stop on an unphysical negative density or temperature (bad input or an extrapolation past the table).
function _assert_nonneg_profile(source, label, arr, psi_reg)
    i = findfirst(<(0), arr)
    i === nothing ||
        error("$source: negative $label = $(arr[i]) at ψ_n = $(psi_reg[i]) — unphysical")
end

# Hard stop on a non-positive electron or main-ion density, which the collision model divides by.
function _assert_positive_density(source, label, arr, psi_reg)
    i = findfirst(<=(0), arr)
    i === nothing ||
        error("$source: $label = $(arr[i]) at ψ_n = $(psi_reg[i]) — densities must be positive")
end

"""
    ResolvedNTVSpecies{P}

One fully-resolved species in the NTV sum — a main ion, the neutrality-closing impurity, or the
electrons. Fields: charge `z`, mass `m` (proton masses), `electron` flag, `label`, and `profiles`
(a `KineticProfileSplines` view carrying this species' density as `ni_spline` and its
full-composition collision frequency as `nui_spline`). Produced by `resolve_ntv_species`; both NTV
paths — the KineticForces ψ-quadrature and the self-consistent kinetic-matrix build — iterate this
and sum τ = Σ_s τ_s.
"""
struct ResolvedNTVSpecies{P}
    z::Int
    m::Int
    electron::Bool
    label::String
    profiles::P
end

const _KINETIC_H5_EXTS = (".h5", ".hdf5", ".he5")

# The optional profile datasets of the HDF5 kinetic schema and their units, one row per `KineticProfileData`
# field of the same name; the reader and writer both iterate it, so a new profile is a row here plus its field.
const _KINETIC_H5_PROFILES = ("n_i" => "m^-3", "n_e" => "m^-3", "T_i" => "eV", "T_e" => "eV", "omega_E" => "rad/s",
    "omega_tor" => "rad/s", "chi_e" => "m^2/s", "chi_i" => "m^2/s", "chi_phi" => "m^2/s", "zeff" => "dimensionless",
    "lnLambda" => "dimensionless", "nu_i" => "1/s", "nu_e" => "1/s")

"""
    read_kinetic_file(path; group="/", format="legacy") -> KineticProfileData

Read a kinetic-profile file, dispatching on extension: HDF5 (`.h5`/`.hdf5`) via
the GPEC kinetic schema, otherwise an ASCII table (`.gpeckf`/`.kin`/`.dat`) whose layout `format` names:
`"legacy"`, 6 columns `psi_n n_i n_e T_i[eV] T_e[eV] omega_E`, or `"rates-v1"`, 9 columns that append
`lnLambda nu_i[1/s] nu_e[1/s]` (the Fortran PENTRC rates-v1 table). Returns the raw columns; downstream
consumers validate the fields they require.
"""
function read_kinetic_file(path::AbstractString; group::AbstractString="/", format::AbstractString="legacy")
    isfile(path) || error("Kinetic profile file not found: $path")
    format in KINETIC_FORMATS || throw(ArgumentError("kinetic format \"$format\" must be one of $KINETIC_FORMATS"))
    ext = lowercase(splitext(path)[2])
    return ext in _KINETIC_H5_EXTS ? _read_kinetic_h5(path; group=group) : _read_kinetic_ascii(path, format)
end

"""
Read an ASCII kinetic table in the layout `format` names into a `KineticProfileData`.
"""
function _read_kinetic_ascii(path::AbstractString, format::AbstractString)
    cols = _read_kinetic_table(path)
    ncol = KINETIC_FORMAT_COLUMNS[format]
    length(cols) == ncol ||
        error("kinetic file $path has $(length(cols)) columns, but kinetic_format = \"$format\" needs $ncol " *
              "(\"legacy\": 6; \"rates-v1\": 9, appending lnLambda nu_i nu_e)")
    rates = format == "rates-v1" ? (; lnLambda=cols[7], nu_i=cols[8], nu_e=cols[9]) : (;)
    return KineticProfileData(; psi=cols[1], n_i=cols[2], n_e=cols[3], T_i=cols[4], T_e=cols[5], omega_E=cols[6], rates...,
        provenance="ASCII $(length(cols))-column: $(basename(path))")
end

"""
Read the GPEC HDF5 kinetic schema. Only `psi` is required; other standard datasets are
optional and surfaced as-is. Non-standard `n_*` datasets become named per-species densities.
"""
function _read_kinetic_h5(path::AbstractString; group::AbstractString="/")
    Utilities.hdf5_open(f -> _read_kinetic_group(group == "/" ? f : f[group], "kinetic HDF5 '$path' group '$group'"), path, "r")
end

# The kinetic profiles in the open HDF5 file or group `g`; `label` names it in errors.
function _read_kinetic_group(g, label::AbstractString)
    haskey(g, "psi") || error("$label: missing required dataset 'psi'")
    rd(name) = haskey(g, name) ? Float64.(vec(read(g[name]))) : nothing
    prov = ""
    ats = attributes(g)
    haskey(ats, "provenance") && (prov = string(read(ats["provenance"])))
    # Non-standard datasets named `n_*` (e.g. "n_D", "n_T") are named per-species density
    # profiles for explicit multi-ion input; other names are reserved for future schema fields.
    extras = Dict{String,Vector{Float64}}()
    for k in keys(g)
        (k == "psi" || any(p -> first(p) == k, _KINETIC_H5_PROFILES) || !startswith(k, "n_")) && continue
        v = read(g[k])
        v isa AbstractArray && (extras[k] = Float64.(vec(v)))
    end
    return KineticProfileData(; psi=Float64.(vec(read(g["psi"]))),
        (Symbol(name) => rd(name) for (name, _) in _KINETIC_H5_PROFILES)...,
        species_densities=(isempty(extras) ? nothing : extras), provenance=prov)
end

"""
    attach_kinetic_profiles!(equil, path; group="/", format="legacy", kwargs...) -> equil
    attach_kinetic_profiles!(equil, data::KineticProfileData) -> equil

Attach kinetic profiles to `equil` as `equil.kinetic`. Every kinetic consumer (the NTV torque, the
calculated kinetic matrices, tearing, the layer-overlap scan and the two-pass grid refinement) derives its
own view from them, so the file is read once. Equilibria built from a config with `kinetic_file` set
attach it on construction; use this for analytic or IMAS equilibria built without it, or in-memory data.
Keywords are the composition, default and closure fields of [`KineticProfileData`](@ref), e.g.
`ion_species`, `impurity_charge`, `chi_e_default`, `resistivity_model`.
"""
function attach_kinetic_profiles!(equil::PlasmaEquilibrium, data::KineticProfileData)
    equil.kinetic = data
    return equil
end

attach_kinetic_profiles!(equil::PlasmaEquilibrium, path::AbstractString; group::AbstractString="/", format::AbstractString="legacy",
    kwargs...) =
    attach_kinetic_profiles!(equil, KineticProfileData(read_kinetic_file(path; group=group, format=format); kwargs...))

# The kinetic profiles a config names with its composition applied, read once at construction; `nothing` when it names none.
configured_kinetic_profiles(config::EquilibriumConfig) =
    isempty(config.kinetic_file) ? nothing :
    KineticProfileData(read_kinetic_file(config.kinetic_file; group=config.kinetic_group, format=config.kinetic_format); kinetic_composition(config)...)

"""
    write_kinetic_h5(path, data; group="/", schema_version="1.0", provenance=data.provenance)

Write a `KineticProfileData` to the GPEC HDF5 kinetic schema. Each present field
is written as a dataset with a `units` attribute; absent (`nothing`) fields are
skipped. Named per-species densities (`species_densities`, `n_*` datasets) round-trip
with `read_kinetic_file`. The group carries `schema_version` and `provenance` attributes.
"""
function write_kinetic_h5(path::AbstractString, data::KineticProfileData;
    group::AbstractString="/", schema_version::AbstractString="1.0",
    provenance::AbstractString=data.provenance)
    Utilities.hdf5_open(f -> write_kinetic_group!(group == "/" ? f : create_group(f, group), data; schema_version, provenance), path, "w")
    return path
end

"""
    write_kinetic_group!(g, data; schema_version="1.0", provenance=data.provenance) -> g

Write the profiles of `data` into the open HDF5 file or group `g` in the GPEC kinetic schema, as
[`write_kinetic_h5`](@ref) does for a new file; the composition and closure fields are not written.
"""
function write_kinetic_group!(g, data::KineticProfileData; schema_version::AbstractString="1.0", provenance::AbstractString=data.provenance)
    function put(name, v, units)
        v === nothing && return
        g[name] = collect(Float64, v)
        attributes(g[name])["units"] = units
    end
    put("psi", data.psi, "normalized poloidal flux")
    for (name, units) in _KINETIC_H5_PROFILES
        put(name, getfield(data, Symbol(name)), units)
    end
    # Named per-species densities (multi-ion input); dataset names must be `n_*` to round-trip.
    if data.species_densities !== nothing
        for (name, v) in data.species_densities
            startswith(name, "n_") ||
                error("species density dataset `$name` must be named `n_*` to be readable as a per-species profile")
            g[name] = collect(Float64, v)
            attributes(g[name])["units"] = "m^-3"
        end
    end
    attributes(g)["schema_version"] = schema_version
    attributes(g)["provenance"] = provenance
    return g
end

"""
    multi_ion_composition(zs, ns, ne; zimp, mimp) -> (zeff, zpitch, n_main, n_imp)

Full-composition effective charge and pitch-angle enhancement at one ψ point for a plasma with an
arbitrary number of main-ion species:

  - `zs`, `ns`: main-ion charges and number densities (one entry per species)
  - `ne`: electron density
  - `zimp`, `mimp`: single trailing impurity charge / mass; its density closes quasineutrality

Composition (per point):

    n_main = Σ_s n_s                       total main-ion number density
    n_imp  = (n_e − Σ_s z_s n_s) / z_imp   impurity density from quasineutrality
    Zeff   = (Σ_s z_s² n_s + z_imp² n_imp) / n_e
    zpitch = 1 + (1+m_imp)/(2 m_imp)·z_imp·(Zeff−1)/(z_imp−Zeff)   momentum-restoring closure

Reduces exactly to the single-ion form `Zeff = z_imp − (n_i/n_e)·z_i·(z_imp−z_i)` for one main-ion species.
"""
function multi_ion_composition(zs::AbstractVector, ns::AbstractVector, ne::Real;
    zimp::Real, mimp::Real)
    n_main = sum(ns)
    # Vacuum point (ne ≤ 0): neutral composition, no impurity — avoids the zpitch pole at Zeff = zimp.
    ne > 0 || return (1.0, 1.0, n_main, 0.0)
    charge_density = sum(z * n for (z, n) in zip(zs, ns))   # Σ z_s n_s
    n_imp = (ne - charge_density) / zimp
    zeff = (sum(z^2 * n for (z, n) in zip(zs, ns)) + zimp^2 * n_imp) / ne
    zpitch = 1.0 + (1.0 + mimp) / (2.0 * mimp) * zimp * (zeff - 1.0) / (zimp - zeff)
    return (zeff, zpitch, n_main, n_imp)
end

"""
    resolve_ntv_species(data::KineticProfileData, ion_species; electron, zimp, mimp, ...) -> Vector{ResolvedNTVSpecies}

Resolve the full NTV species set for a multi-ion run: the main ions, the neutrality-closing
impurity (`zimp`, `mimp`, density from quasineutrality), and the electrons if `electron`. Both NTV
paths (the KineticForces quadrature and the self-consistent kinetic-matrix build) loop over and sum
this set. Errors on any negative density.

Each descriptor's `profiles` carries that species' density as `ni_spline` and its full-composition
Krook collision frequency (Logan & Park 2013 Eq. 6) as `nui_spline`, or, when `nu_i` is supplied, that rate
scaled by (z_s/z₁)²·√(m₁/m_s); the other profiles are shared.
A main ion's density is `fraction · n_i` (`n_i` is the total main-ion density) or the named `n_*`
dataset given by `density` (e.g. `"n_D"`). In a mixed fraction/density list the impurity content is
set by the file's n_i/n_e deficit. The `zpitch` closure is exact for z=1 main ions and approximate
otherwise. Reduces to [`kinetic_profile_splines`](@ref) for one z=1 main ion with `fraction=1`.
"""
function resolve_ntv_species(data::KineticProfileData, ion_species::AbstractVector;
    electron::Bool=false, zimp::Integer=6, mimp::Integer=12,
    density_factor::Float64=1.0, temperature_factor::Float64=1.0,
    ExB_rotation_factor::Float64=1.0, toroidal_rotation_factor::Float64=1.0)

    (density_factor == 1.0 && temperature_factor == 1.0 && ExB_rotation_factor == 1.0 &&
     toroidal_rotation_factor == 1.0) ||
        error("profile scaling factors are not yet supported together with a multi-ion ion_species list")

    source = _describe(data)
    _need(f, n) = f === nothing ? error("$source missing required '$n'") : f
    psi_in = data.psi
    ne_in = _need(data.n_e, "n_e")
    Ti_in = _need(data.T_i, "T_i")
    Te_in = _need(data.T_e, "T_e")
    omE_in = _need(data.omega_E, "omega_E")
    ni_in = data.n_i === nothing ? copy(ne_in) : data.n_i   # TOTAL main-ion density

    nkin = _NKIN
    psi_reg = collect(0:nkin) ./ nkin
    ne = _pchip_resample(psi_in, ne_in, psi_reg)
    ni_total = _pchip_resample(psi_in, ni_in, psi_reg)
    Ti = _pchip_resample(psi_in, Ti_in, psi_reg) .* _EV_J
    Te = _pchip_resample(psi_in, Te_in, psi_reg) .* _EV_J
    omegaE = _pchip_resample(psi_in, omE_in, psi_reg)
    _assert_positive_density(source, "n_e", ne, psi_reg)
    _assert_positive_density(source, "n_i (total)", ni_total, psi_reg)
    _assert_nonneg_profile(source, "T_i", Ti, psi_reg)
    _assert_nonneg_profile(source, "T_e", Te, psi_reg)
    _warn_collision_floors(source, data, ne, Te, Ti)

    # Fractions are shares of the total n_i: never above 1, and exactly 1 when every species is fraction-specified.
    fracs = [s.fraction for s in ion_species if !isnan(s.fraction)]
    if !isempty(fracs)
        fsum = sum(fracs)
        fsum <= 1.0 + 1e-6 ||
            error("ion_species fractions sum to $fsum > 1 — fractions are shares of the total main-ion density n_i")
        length(fracs) == length(ion_species) && abs(fsum - 1.0) > 1e-6 &&
            error(
                "ion_species fractions sum to $fsum ≠ 1 — with all species fraction-specified the shares must account for the full n_i " *
                "(the impurity content is set by the file's n_i/n_e deficit, not by a fraction shortfall)"
            )
    end

    # The momentum-restoring zpitch closure assumes the declared main ions are lighter/lower-z than
    # the trailing impurity; z_s ≥ z_imp can drive Zeff to the zpitch pole at Zeff = z_imp.
    all(s.z < zimp for s in ion_species) ||
        error("every ion_species charge must satisfy z < zimp = $zimp (declare heavier species as the impurity)")

    # Resolve each species' resonant density: `fraction` ⇒ share of the total n_i; `density` ⇒
    # an explicit named profile from the (HDF5) kinetic file (resampled to the working grid).
    zs = [Int(s.z) for s in ion_species]
    ns = Vector{Vector{Float64}}(undef, length(ion_species))
    for (si, s) in enumerate(ion_species)
        has_frac = !isnan(s.fraction)
        has_dens = !isempty(s.density)
        (has_frac ⊻ has_dens) || error("ion_species[$si]: specify exactly one of `fraction` or `density`")
        if has_dens
            (data.species_densities !== nothing && haskey(data.species_densities, s.density)) ||
                error(
                    "ion_species[$si]: density profile `$(s.density)` not found in the kinetic profiles " *
                    "(available: $(data.species_densities === nothing ? "none — ASCII files carry only n_i" : join(keys(data.species_densities), ", ")))"
                )
            ns[si] = _pchip_resample(psi_in, data.species_densities[s.density], psi_reg)
        else
            ns[si] = s.fraction .* ni_total
        end
        _assert_nonneg_profile(source, "ion_species[$si] density", ns[si], psi_reg)
    end

    # Shared composition + collisionality (natural-log Coulomb log), per grid point.
    npts = length(psi_reg)
    zeff = zeros(npts)
    zpitch = zeros(npts)
    loglam = zeros(npts)
    n_main = zeros(npts)
    n_imp = zeros(npts)
    nue = zeros(npts)
    lnL_sup, nui_sup, nue_sup = (_supplied_rate(psi_in, getfield(data, f), psi_reg) for f in (:lnLambda, :nu_i, :nu_e))
    for i in 1:npts
        z, zp, nm, nimp = multi_ion_composition(zs, [ns[si][i] for si in eachindex(ion_species)], ne[i]; zimp=zimp, mimp=mimp)
        zeff[i] = z
        zpitch[i] = zp
        n_main[i] = nm
        n_imp[i] = nimp
        loglam[i] = lnL_sup === nothing ? _coulomb_log(ne[i], Te[i]) : lnL_sup[i]
        nue[i] = (zp / _NU_PREFAC) * ne[i] * loglam[i] / (sqrt(_ME / _MP) * _collision_tkev(Te[i])^1.5)
    end
    nue_sup === nothing || (nue .= nue_sup)
    # A negative impurity density means the main ions over-neutralize (Σ z_s n_s > n_e) — unphysical.
    _assert_nonneg_profile(source, "impurity density (n_e < Σ z_s n_s)", n_imp, psi_reg)
    # Approaching the zpitch pole at Zeff = zimp signals a dilute main-ion mix taken up by impurity.
    maximum(zeff) > 0.9 * zimp &&
        @warn "max(Zeff) = $(maximum(zeff)) is within 10% of zimp = $zimp — zpitch closure near its pole; check ion_species densities/fractions"

    # Per-species Krook ν (Logan & Park 2013 Eq. 6) with a test-particle z_s²; `zpitch` is a main-ion closure,
    # applied approximately to the impurity/electron test species.
    # A supplied ν_i is the first main ion's rate; the others keep the model's (z_s/z₁)²·√(m₁/m_s) ratio to it.
    z1, m1 = ion_species[1].z, ion_species[1].m
    _nu(zsp, msp) =
        nui_sup === nothing ?
        [(zpitch[i] / _NU_PREFAC) * zsp^2 * n_main[i] * loglam[i] / (sqrt(Float64(msp)) * _collision_tkev(Ti[i])^1.5) for i in 1:npts] :
        nui_sup .* ((zsp / z1)^2 * sqrt(m1 / msp))
    _view(dens, nu) = KineticProfileSplines(psi_reg, dens, ne, Ti, Te, omegaE, loglam, nu, nue, zeff)

    # Full NTV species set: main ions, the neutrality-closing impurity, and (optionally) electrons.
    # Labels become HDF5 group names under KineticForces/PerSpecies/; a repeated (z, m) gets a numeric suffix.
    species = ResolvedNTVSpecies[]
    seen_labels = Dict{String,Int}()
    function _unique_label(base)
        n = get(seen_labels, base, 0) + 1
        seen_labels[base] = n
        return n == 1 ? base : "$(base)_$(n)"
    end
    for (si, s) in enumerate(ion_species)
        label = _unique_label("ion_z$(s.z)_m$(s.m)")
        push!(species, ResolvedNTVSpecies(Int(s.z), Int(s.m), false, label, _view(ns[si], _nu(s.z, s.m))))
    end
    if any(>(0), n_imp)
        push!(species, ResolvedNTVSpecies(Int(zimp), Int(mimp), false, "impurity_z$(zimp)_m$(mimp)", _view(n_imp, _nu(zimp, mimp))))
    end
    if electron
        # The electron view's `ni_spline` is unused (the electron path reads `ne_spline`); carry ne.
        push!(species, ResolvedNTVSpecies(-1, 1, true, "electron", _view(ne, nue)))
    end
    return identity.(species)   # narrow to a concrete-eltype Vector{ResolvedNTVSpecies{...}}
end

"""
    has_ntv_fields(data::KineticProfileData) -> Bool

Whether `data` carries the profiles the NTV view needs (`n_e`, `T_i`, `T_e` and `omega_E`), so that
`kinetic_profile_splines` and `resolve_ntv_species` can be built from it.
"""
has_ntv_fields(data::KineticProfileData) = all(!isnothing, (data.n_e, data.T_i, data.T_e, data.omega_E))

"""
    ntv_profiles_usable(data::KineticProfileData) -> Bool

Whether `data` has the NTV fields with positive densities and non-negative temperatures at its table points,
the inputs `kinetic_profile_splines` accepts.
"""
ntv_profiles_usable(data::KineticProfileData) =
    has_ntv_fields(data) && all(>(0), data.n_e) && (data.n_i === nothing || all(>(0), data.n_i)) &&
    all(>=(0), data.T_i) && all(>=(0), data.T_e)

"""
    kinetic_profile_splines(data::KineticProfileData;
                            zi::Int=1, zimp::Int=6, mi::Int=2, mimp::Int=12,
                            density_factor::Float64=1.0, temperature_factor::Float64=1.0,
                            ExB_rotation_factor::Float64=1.0, toroidal_rotation_factor::Float64=1.0,
                            chi1::Union{Nothing,Float64}=nothing)
        → KineticProfileSplines

The NTV view of raw kinetic profiles (e.g. `equil.kinetic`): interpolate onto a regular
101-point ψ grid, optionally apply profile scaling knobs, derive collisional / Z_eff
diagnostics, and return a `KineticProfileSplines` of named splines (pchip for lnΛ and ν, cubic otherwise).

Needs `n_e`, `T_i`, `T_e` and `omega_E`; `n_i` defaults to `n_e`. Supplied `lnLambda`, `nu_i` and `nu_e`
replace the model's values and are not rescaled by the scaling factors. See [`read_kinetic_file`](@ref)
for the file formats.

# Arguments

  - `data`: Raw kinetic profiles (`KineticProfileData`)
  - `zi`, `zimp`: Main ion and impurity charge numbers
  - `mi`, `mimp`: Main ion and impurity mass numbers (in proton masses)
  - `density_factor`: Density scaling factor (applied to ni, ne)
  - `temperature_factor`: Temperature scaling factor (applied to Ti, Te)
  - `ExB_rotation_factor`: ExB rotation scaling factor (applied to omegaE after rotation reform)
  - `toroidal_rotation_factor`: Toroidal rotation scaling factor (scales total wphi = omegaE + wdian + wdiat)
  - `chi1`: Poloidal flux normalization `2π·ψ₀` — required when `density_factor`, `temperature_factor`, or `toroidal_rotation_factor` differ from 1.0

# Scaling

When `density_factor`, `temperature_factor` or `toroidal_rotation_factor` differ from 1, the total
rotation `wphi = omegaE + wdian + wdiat` is held from the unscaled profiles, the diamagnetic frequencies
scale with `temperature_factor` (`density_factor` cancels), and `omegaE` is reformed as
`toroidal_rotation_factor * wphi - wdian - wdiat`. `ExB_rotation_factor` then multiplies `omegaE`.

Collisionality is recomputed from the scaled profiles (unlike Fortran PENTRC); use `nufac`
(in `KineticForcesControl`) to scale collisionality independently.
"""
function kinetic_profile_splines(data::KineticProfileData;
    zi::Int=1, zimp::Int=6, mi::Int=2, mimp::Int=12,
    density_factor::Float64=1.0, temperature_factor::Float64=1.0,
    ExB_rotation_factor::Float64=1.0, toroidal_rotation_factor::Float64=1.0,
    chi1::Union{Nothing,Float64}=nothing)

    density_factor > 0 && temperature_factor > 0 ||
        throw(ArgumentError("density_factor = $density_factor and temperature_factor = $temperature_factor must be positive"))
    # n_i defaults to n_e (quasineutrality); omega_tor and the diffusivities are unused here.
    _need(field, name) = field === nothing ? error("$(_describe(data)) missing required '$name'") : field
    psi_input = data.psi
    ne_input = _need(data.n_e, "n_e")
    Ti_input_eV = _need(data.T_i, "T_i")
    Te_input_eV = _need(data.T_e, "T_e")
    omegaE_input = _need(data.omega_E, "omega_E")
    ni_input = data.n_i === nothing ? copy(ne_input) : data.n_i

    nkin = _NKIN
    psi_reg = collect(0:nkin) ./ nkin

    # Monotone resample as in Fortran PENTRC; linear interpolation misplaces ω_E zero crossings and so the resonance.
    ni = _pchip_resample(psi_input, ni_input, psi_reg)
    ne = _pchip_resample(psi_input, ne_input, psi_reg)
    Ti = _pchip_resample(psi_input, Ti_input_eV, psi_reg) .* _EV_J
    Te = _pchip_resample(psi_input, Te_input_eV, psi_reg) .* _EV_J
    omegaE = _pchip_resample(psi_input, omegaE_input, psi_reg)
    _assert_positive_density(_describe(data), "n_e", ne, psi_reg)
    _assert_positive_density(_describe(data), "n_i", ni, psi_reg)
    _assert_nonneg_profile(_describe(data), "T_i", Ti, psi_reg)
    _assert_nonneg_profile(_describe(data), "T_e", Te, psi_reg)

    needs_rotation_reform = density_factor != 1.0 || temperature_factor != 1.0 || toroidal_rotation_factor != 1.0
    any_scaling = needs_rotation_reform || ExB_rotation_factor != 1.0

    if any_scaling
        @info "KineticProfiles: scaling applied — density_factor=$density_factor, temperature_factor=$temperature_factor, ExB_rotation_factor=$ExB_rotation_factor, toroidal_rotation_factor=$toroidal_rotation_factor"
    end

    if needs_rotation_reform
        (chi1 === nothing || chi1 == 0.0) && error("chi1 (= 2π·ψ₀) required when density_factor, temperature_factor, or toroidal_rotation_factor != 1.0")

        # First-pass splines for cubic derivatives (unscaled profiles)
        ni_spl = cubic_interp(collect(Float64, psi_reg), collect(Float64, ni); extrap=ExtendExtrap())
        Ti_spl = cubic_interp(collect(Float64, psi_reg), collect(Float64, Ti); extrap=ExtendExtrap())
        dni_dpsi = deriv1(ni_spl)
        dTi_dpsi = deriv1(Ti_spl)

        # Compute original wdian, wdiat, wphi and reform omegaE at each grid point
        chrg_ion = zi * _E_CHARGE
        for i in eachindex(omegaE)
            ψ = psi_reg[i]
            wdian_i = ni[i] > 0 ? -2π * Ti[i] * dni_dpsi(ψ) / (chrg_ion * chi1 * ni[i]) : 0.0
            wdiat_i = -2π * dTi_dpsi(ψ) / (chrg_ion * chi1)
            wphi_i = omegaE[i] + wdian_i + wdiat_i

            # Scaled diamagnetic: density_factor cancels in T*(dn/dψ)/n; temperature_factor enters linearly
            wdian_new = temperature_factor * wdian_i
            wdiat_new = temperature_factor * wdiat_i

            omegaE[i] = toroidal_rotation_factor * wphi_i - wdian_new - wdiat_new
        end

        ni .*= density_factor
        ne .*= density_factor
        Ti .*= temperature_factor
        Te .*= temperature_factor
    end

    if ExB_rotation_factor != 1.0
        omegaE .*= ExB_rotation_factor
    end
    # After scaling, so a small temperature_factor that engages the floor is reported.
    _warn_collision_floors(_describe(data), data, ne, Te, Ti)

    loglam = zeros(Float64, nkin + 1)
    nui = zeros(Float64, nkin + 1)
    nue = zeros(Float64, nkin + 1)
    zeff = zeros(Float64, nkin + 1)
    lnL_sup, nui_sup, nue_sup = (_supplied_rate(psi_input, getfield(data, f), psi_reg) for f in (:lnLambda, :nu_i, :nu_e))

    for i in 1:(nkin+1)
        n_i = ni[i]
        n_e = ne[i]
        T_i = Ti[i]
        T_e = Te[i]

        z = zimp - (n_i / n_e) * zi * (zimp - zi)
        zpitch = 1.0 + (1.0 + mimp) / (2.0 * mimp) * zimp * (z - 1.0) / (zimp - z)

        ll = lnL_sup === nothing ? _coulomb_log(n_e, T_e) : lnL_sup[i]
        loglam[i] = ll

        # Krook ν (Logan & Park 2013 Eq. 6) with a test-particle z²; the single-species limit of resolve_ntv_species.
        nui[i] = (zpitch / _NU_PREFAC) * zi^2 * n_i * ll / (sqrt(1.0 * mi) * _collision_tkev(T_i)^1.5)
        nue[i] = (zpitch / _NU_PREFAC) * n_e * ll / (sqrt(_ME / _MP) * _collision_tkev(T_e)^1.5)
        zeff[i] = z
    end
    # Supplied rates replace the model's, as Fortran PENTRC `rates-v1`; the profile scaling factors do not rescale them.
    nui_sup === nothing || (nui .= nui_sup)
    nue_sup === nothing || (nue .= nue_sup)

    return KineticProfileSplines(psi_reg, ni, ne, Ti, Te, omegaE, loglam, nui, nue, zeff)
end

"""
Parse a 6- or 9-column kinetic profile table, dropping `#` comments and non-numeric header rows.
Returns the columns.
"""
function _read_kinetic_table(kinetic_file::AbstractString)
    table = DelimitedFiles.readdlm(kinetic_file; comments=true)

    # readdlm pads a short row with empty strings, so a data row (numeric first entry) that is not all numeric is ragged.
    ragged = findfirst(row -> row[1] isa Number && !all(x -> isa(x, Number), row), collect(eachrow(table)))
    ragged === nothing ||
        error("kinetic file $kinetic_file: data row $ragged has fewer columns than the others; every data row needs 6 columns, or 9 with lnLambda nu_i nu_e")

    # Keep numeric rows and stack them row-wise (reshape(:, 6) is column-major and would scramble columns).
    numeric_rows = [collect(row) for row in eachrow(table) if all(x -> isa(x, Number), row)]
    if isempty(numeric_rows)
        error("No numeric data rows found in kinetic file: $kinetic_file")
    end
    ncol = length(numeric_rows[1])
    ncol in (6, 9) ||
        error("kinetic file $kinetic_file: every data row needs 6 columns, or 9 with lnLambda nu_i nu_e")
    table = reduce(vcat, (reshape(Float64.(r), 1, ncol) for r in numeric_rows))
    return [collect(table[:, j]) for j in 1:ncol]
end

"""
Monotone (pchip) fit of `y(x)` on the irregular input grid, evaluated at `x_new` with
extrapolation, as Fortran PENTRC `spline_fit_pchip`: no overshoot between table points.
"""
function _pchip_resample(x::AbstractVector, y::AbstractVector, x_new::AbstractVector)
    spl = pchip_interp(collect(Float64, x), collect(Float64, y); extrap=ExtendExtrap())
    return [spl(xv) for xv in x_new]
end

"""
    shift_exb_rotation(kp::KineticProfileSplines, Δω::Real) -> KineticProfileSplines

The same kinetic profiles with the E×B rotation rigidly shifted, `ω_E(ψ) + Δω` (rad/s), and
every other profile unchanged. A rotation change moves the E×B frequency and leaves the
diamagnetic frequencies, which the torque kernel derives from the density and temperature
gradients, where they are; this is the scan variable of a torque-versus-rotation table.
"""
function shift_exb_rotation(kp::KineticProfileSplines, Δω::Real)
    xs = kp.xs
    sample(s) = Float64[s(ψ) for ψ in xs]
    return KineticProfileSplines(xs, sample(kp.ni_spline), sample(kp.ne_spline), sample(kp.Ti_spline), sample(kp.Te_spline),
        sample(kp.omegaE_spline) .+ Float64(Δω), sample(kp.loglam_spline), sample(kp.nui_spline), sample(kp.nue_spline), sample(kp.zeff_spline))
end
