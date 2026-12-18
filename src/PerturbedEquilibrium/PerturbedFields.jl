# Off-surface magnetic fields from control-surface vacuum operators, coil harmonics, interior modes, and B₀.

# Targets

"""
    FieldTargets

Evaluation points for an off-surface magnetic field.

## Fields

  - `R`, `Z` - Cylindrical coordinates `[m]` (`R` fastest on grids).
  - `φ` - Machine toroidal angle `[rad]` (per point for [`field_points`](@ref), or the `φ` axis for [`field_grid`](@ref)).
  - `axes` - `(R_axis, Z_axis)` on a rectilinear poloidal grid, or `nothing` for scattered points.
"""
struct FieldTargets
    R::Vector{Float64}
    Z::Vector{Float64}
    φ::Vector{Float64}
    axes::Union{Nothing,NTuple{2,Vector{Float64}}}
end

"""
    field_points(R, φ, Z) -> FieldTargets
    field_points(R, Z) -> FieldTargets

Scattered target points at `(R, Z)` `[m]` (`R > 0`) and machine toroidal angles `φ` `[rad]` (`0` when omitted).
"""
function field_points(R::AbstractVector{<:Real}, φ::AbstractVector{<:Real}, Z::AbstractVector{<:Real})
    length(R) == length(φ) == length(Z) || throw(DimensionMismatch("R, φ and Z differ in length"))
    all(>(0), R) || throw(ArgumentError("targets need R > 0"))
    return FieldTargets(collect(Float64, R), collect(Float64, Z), collect(Float64, φ), nothing)
end
field_points(R::AbstractVector{<:Real}, Z::AbstractVector{<:Real}) = field_points(R, zeros(length(R)), Z)

function _check_grid_kwargs(; nR::Int=128, nZ::Int=128, R_range=nothing, Z_range=nothing, prefix::String="")
    (nR ≥ 2 && nZ ≥ 2) || throw(ArgumentError("$(prefix)nR and nZ must be ≥ 2"))
    (R_range === nothing) == (Z_range === nothing) || throw(ArgumentError("$(prefix)give both R_range and Z_range, or neither"))
    if R_range !== nothing
        for (name, r) in (("R_range", R_range), ("Z_range", Z_range))
            (length(r) == 2 && r[1] < r[2]) || throw(ArgumentError("$(prefix)$name must be [min, max] with min < max"))
        end
        R_range[1] > 0 || throw(ArgumentError("$(prefix)R_range must lie at R > 0"))
    end
end

"""
    field_grid(R, Z; φ=[0.0]) -> FieldTargets
    field_grid(field; nR=128, nZ=128, R_range=nothing, Z_range=nothing, φ=[0.0]) -> FieldTargets

An `R × φ × Z` grid on axes `R`, `Z`, or `nR × nZ` points spanning `R_range × Z_range` (default: the control-surface box
padded by 30% of the minor radius) of a [`MagneticField`](@ref) or [`PerturbedField`](@ref).
"""
function field_grid(R::AbstractVector{<:Real}, Z::AbstractVector{<:Real}; φ=[0.0])
    all(>(0), R) || throw(ArgumentError("targets need R > 0"))
    return FieldTargets(vec([Float64(r) for r in R, _ in Z]), vec([Float64(z) for _ in R, z in Z]), vec(collect(Float64, φ)), (collect(Float64, R), collect(Float64, Z)))
end

function field_grid(plasma::Vacuum.PlasmaGeometry; nR::Int=128, nZ::Int=128, R_range=nothing, Z_range=nothing, φ=[0.0])
    _check_grid_kwargs(; nR, nZ, R_range, Z_range)
    if R_range === nothing
        x, z = plasma.x, plasma.z
        pad = 0.3 * (maximum(x) - minimum(x)) / 2
        R_range, Z_range = (max(minimum(x) - pad, 0.05 * minimum(x)), maximum(x) + pad), (minimum(z) - pad, maximum(z) + pad)
    end
    return field_grid(range(R_range[1], R_range[2]; length=nR), range(Z_range[1], Z_range[2]; length=nZ); φ)
end

# Field sources: each evaluates complex harmonic amplitudes `n => (B_R, B_ϕ, B_Z)` on `ϕ = 0` (`ϕ = −helicity·φ`).
abstract type _FieldSource end

_n_modes(pe::PerturbedEquilibriumState) = collect(pe.response.ffs.nlow:pe.response.ffs.nhigh)

struct _SurfaceSource <: _FieldSource
    operators::Vector{Vacuum.VacuumFieldOperator}
    flux::Matrix{ComplexF64}
    both_sides::Bool
end

function _evaluate_source(s::_SurfaceSource, R, Z, region, targets)
    return map(enumerate(s.operators)) do (i, op)
        f = Vacuum._vacuum_field(op, @view(s.flux[:, i]), R, Z; both=s.both_sides, targets=s.both_sides ? nothing : targets)
        only(op.n_modes) => (vec(f.B_R), vec(f.B_φ), vec(f.B_Z))
    end
end

struct _CoilTerm{S<:Number}
    scale::S
    config::ForcingTerms.CoilConfig
    sets::Vector{ForcingTerms.CoilSet}
    wires::Vector{Tuple{Float64,Float64}}
end

struct _CoilSource <: _FieldSource
    equil::Equilibrium.PlasmaEquilibrium
    n_modes::Vector{Int}
    coils::Vector{_CoilTerm}
    exterior_only::Bool
    replayable::Bool
end

function _coil_terms(pe::PerturbedEquilibriumState)
    ffs = pe.response.ffs
    terms = ForcingTerms._field_terms(pe.forcing)
    # pe.coil_sets lists the coil sets leaf by leaf, as materialized.
    offsets = cumsum([0; [length(t.config.coil_sets) for t in terms]])
    return map(enumerate(terms)) do (i, t)
        sets = length(pe.coil_sets) == offsets[end] ? pe.coil_sets[offsets[i]+1:offsets[i+1]] : ForcingTerms.load_coil_sets(t.config, ffs.nlow; equil=ffs.equil)
        _CoilTerm(t.scale, t.config, sets, ForcingTerms._wire_samples(sets))
    end
end

function _coil_harmonics(coils::Vector{_CoilTerm}, equil::Equilibrium.PlasmaEquilibrium, n_modes::Vector{Int}, R, Z)
    return map(n_modes) do n
        B_R = zeros(ComplexF64, length(R))
        B_ϕ = zeros(ComplexF64, length(R))
        B_Z = zeros(ComplexF64, length(R))
        for c in coils
            iszero(c.scale) && continue
            h = ForcingTerms.coil_field_harmonic(c.sets, equil, c.config, n, R, Z; wires=c.wires)
            B_R .+= c.scale .* h.B_R
            B_ϕ .+= c.scale .* h.B_φ
            B_Z .+= c.scale .* h.B_Z
        end
        n => (B_R, B_ϕ, B_Z)
    end
end

struct _InteriorSource{S,B} <: _FieldSource
    pe::PerturbedEquilibriumState
    seeds::S
    b_spline::B
end
_InteriorSource(pe::PerturbedEquilibriumState) = _InteriorSource(pe, _flux_seeds(pe), _b_modes_spline(pe))

function _evaluate_source(s::_InteriorSource, R, Z, region, targets)
    ns = _n_modes(s.pe)
    inside = findall(==(0), region)
    if isempty(inside)
        return [n => (zeros(ComplexF64, length(R)), zeros(ComplexF64, length(R)), zeros(ComplexF64, length(R))) for n in ns]
    end
    coords = _flux_coordinates(s.pe, @view(R[inside]), @view(Z[inside]); seeds=s.seeds)
    fields = _interior_fields(s.pe, coords, ns; b_spline=s.b_spline)
    expand(x) = (v = zeros(ComplexF64, length(R)); v[inside] .= x; v)
    return [n => (expand(X.B_R), expand(X.B_φ), expand(X.B_Z)) for (n, X) in zip(ns, fields)]
end

struct _EquilibriumSource <: _FieldSource
    equil::Equilibrium.PlasmaEquilibrium
    psilim::Float64
    psi::Base.RefValue{Any}
end
_EquilibriumSource(equil::Equilibrium.PlasmaEquilibrium, psilim::Float64) =
    _EquilibriumSource(equil, psilim, Ref{Any}(missing))

# Direct-equilibrium ψ(R, Z) interpolant (ψ_axis − ψ positive inside, Wb/rad), renormalized to equil.psio at (ro, zo)
function _try_psi_rz(equil::Equilibrium.PlasmaEquilibrium)
    ing = equil.ingest
    input =
        ing isa Equilibrium.DirectIngest ? Equilibrium.build_direct_from_ingest(equil.config, ing) :
        equil.analytic !== nothing ? Base.CoreLogging.with_logger(() -> Equilibrium.run_input(equil.config, equil.analytic), Base.CoreLogging.NullLogger()) : nothing
    input isa Equilibrium.DirectRunInput || return nothing
    scaled = input.psi_in.nodal_derivs.partials[1, :, :] .* (equil.psio / input.psi_in((equil.ro, equil.zo)))
    spl = cubic_interp((input.psi_in_xs, input.psi_in_ys), scaled; extrap=ExtendExtrap())
    value_gradient(spl, (equil.ro, equil.zo))
    return spl
end

# Equilibrium field B₀ = −ip_sign·B_map so machine toroidal field is bt_sign·|F|/R (ϕ = −helicity·φ)
function _evaluate_source(s::_EquilibriumSource, R, Z, region, targets)
    psi = lock(() -> s.psi[] === missing ? (s.psi[] = _try_psi_rz(s.equil)) : s.psi[], _FIELD_OPS_LOCK)
    psi === nothing && throw(ArgumentError("the equilibrium field needs ψ(R, Z): a g-file, IMAS or direct analytic equilibrium"))
    return _eval_equilibrium_field(s.equil, s.psilim, psi, R, Z, region)
end

function _eval_equilibrium_field(equil::Equilibrium.PlasmaEquilibrium, psilim::Float64, psi, R, Z, region)
    # Hold F(ψ) at F(psilim) outside the control surface (continuous across psilim, matching Fortran eqbrzphi).
    sgn, F_lim = -equil.params.ip_sign, equil.profiles.F_spline(psilim)
    B_R, B_ϕ, B_Z = zeros(ComplexF64, length(R)), zeros(ComplexF64, length(R)), zeros(ComplexF64, length(R))
    Utilities.@gpec_threads for i in eachindex(R)
        ri = Float64(R[i])
        val, (ψ_R, ψ_Z) = value_gradient(psi, (ri, Float64(Z[i])))
        Fv = region[i] == 0 ? equil.profiles.F_spline(clamp(1.0 - val / equil.psio, 0.0, psilim)) : F_lim
        B_R[i], B_Z[i], B_ϕ[i] = sgn * ψ_Z / ri, -sgn * ψ_R / ri, (sgn * Fv) / (2π * ri)
    end
    return [0 => (B_R, B_ϕ, B_Z)]
end

_cached_harmonics(s::_FieldSource, R, Z, region, targets, cache::IdDict) =
    get!(() -> _evaluate_source(s, R, Z, region, targets), cache, s)

function _cached_harmonics(s::_CoilSource, R, Z, region, targets, cache::IdDict)
    raw = get!(() -> _coil_harmonics(s.coils, s.equil, s.n_modes, R, Z), cache, s.coils)
    s.exterior_only || return raw
    mask(v) = [region[i] == 1 ? v[i] : zero(ComplexF64) for i in eachindex(v)]
    return [n => (mask(B[1]), mask(B[2]), mask(B[3])) for (n, B) in raw]
end

# Fields

"""
    MagneticField

Off-surface magnetic field from [`perturbed_field`](@ref), [`resonant_fields`](@ref), or [`equilibrium_field`](@ref).
Fields on the same control surface add (`B₀ + δB.total`); calling `f(R, φ, Z)` or `f(targets)` returns real machine-frame
`(; B_R, B_φ, B_Z, region)` `[T]`, while [`harmonics`](@ref) returns complex amplitudes on `ϕ = −helicity·φ`.

## Fields

  - `sources` - Internal field sources summed by this field.
  - `surface` - Control surface classifying `region` (`0` inside, `1` outside).
  - `helicity` - `bt_sign * ip_sign` (`ϕ = −helicity·φ`).
  - `n_modes` - Toroidal mode numbers (`[0]` for `B₀`).
  - `mtheta` - Poloidal node count of `surface`.
  - `label` - Metadata tag (`part`, or a resonant sheet's `row`, `m`, `n`, `psi`, `current`).
"""
struct MagneticField
    sources::Vector{_FieldSource}
    surface::Vacuum.PlasmaGeometry
    helicity::Int
    n_modes::Vector{Int}
    mtheta::Int
    label::NamedTuple
end

MagneticField(source::_FieldSource, surface::Vacuum.PlasmaGeometry, helicity::Int, n_modes::Vector{Int}, mtheta::Int, label::NamedTuple=(;)) =
    MagneticField(_FieldSource[source], surface, helicity, n_modes, mtheta, label)

function Base.:+(a::MagneticField, b::MagneticField)
    a.helicity == b.helicity || throw(ArgumentError("fields of different helicity"))
    a.mtheta == b.mtheta || throw(ArgumentError("fields of different control-surface mtheta"))
    (a.surface.x == b.surface.x && a.surface.z == b.surface.z) || throw(ArgumentError("fields of different control surfaces"))
    return MagneticField(vcat(a.sources, b.sources), a.surface, a.helicity, sort!(union(a.n_modes, b.n_modes)), a.mtheta, (;))
end

field_grid(f::MagneticField; kwargs...) = field_grid(f.surface; kwargs...)

"""
    harmonics(f, R, Z; cache=IdDict()) -> (; n_modes, B_R, B_ϕ, B_Z, region)
    harmonics(f, targets::FieldTargets; cache=IdDict())

Complex amplitudes `[npoint × nn]` `[T]` carrying `exp(i(mθ − nϕ))` on `ϕ = 0` (`ϕ = −helicity·φ`), with `B_ϕ` along
internal `ϕ` (`B_φ = −helicity·B_ϕ`, synthesized at `φ` as `Re[X·cis(n·helicity·φ)]`; [`save_to_hdf5`](@ref) stores `B_phi` along laboratory `φ`).
"""
function harmonics(f::MagneticField, R::AbstractVector{<:Real}, Z::AbstractVector{<:Real}; cache::IdDict=IdDict())
    length(R) == length(Z) || throw(DimensionMismatch("R and Z differ in length"))
    all(>(0), R) || throw(ArgumentError("targets need R > 0"))
    by_rz = get!(() -> Dict{Tuple{Vector{Float64},Vector{Float64}},IdDict{Any,Any}}(), cache, :by_rz)
    key = (R isa Vector{Float64} ? R : collect(Float64, R), Z isa Vector{Float64} ? Z : collect(Float64, Z))
    sub = get(by_rz, key, nothing)
    if sub === nothing
        sub = IdDict{Any,Any}()
        by_rz[(key[1] === R ? copy(R) : key[1], key[2] === Z ? copy(Z) : key[2])] = sub
    end
    targets = get!(sub, (f.surface, :targets)) do
        t = Vector{typeof(Vacuum.closest_point(f.surface, f.surface.x[1], f.surface.z[1]))}(undef, length(R))
        Utilities.@gpec_threads for i in eachindex(R)
            t[i] = Vacuum.closest_point(f.surface, R[i], Z[i])
        end
        t
    end
    region = get!(() -> Int8[cp.d < 0 ? 0 : 1 for cp in targets], sub, f.surface)
    acc = Dict{Int,NTuple{3,Vector{ComplexF64}}}()
    for src in f.sources
        for (n, B) in _cached_harmonics(src, R, Z, region, targets, sub)
            B_acc = get!(() -> (zeros(ComplexF64, length(R)), zeros(ComplexF64, length(R)), zeros(ComplexF64, length(R))), acc, n)
            B_acc[1] .+= B[1]
            B_acc[2] .+= B[2]
            B_acc[3] .+= B[3]
        end
    end
    ns = sort!(collect(keys(acc)))
    col(k) = isempty(ns) ? zeros(ComplexF64, length(R), 0) : stack(acc[n][k] for n in ns)
    return (; n_modes=ns, B_R=col(1), B_ϕ=col(2), B_Z=col(3), region)
end
harmonics(f::MagneticField, T::FieldTargets; kwargs...) = harmonics(f, T.R, T.Z; kwargs...)

(f::MagneticField)(R, φ, Z) = f(field_points(R, φ, Z))

function (f::MagneticField)(T::FieldTargets)
    H, h = harmonics(f, T), f.helicity
    if T.axes === nothing
        ph = cis.(h .* T.φ .* H.n_modes')
        syn(X) = vec(sum(real.(X .* ph); dims=2))
        return (; B_R=syn(H.B_R), B_φ=(-h .* syn(H.B_ϕ)), B_Z=syn(H.B_Z), region=H.region)
    end
    nR, nZ = length.(T.axes)
    ph = cis.(h .* H.n_modes .* T.φ')
    syn_grid(X) = permutedims(reshape(real.(X * ph), nR, nZ, length(T.φ)), (1, 3, 2))
    return (; B_R=syn_grid(H.B_R), B_φ=(-h .* syn_grid(H.B_ϕ)), B_Z=syn_grid(H.B_Z), region=reshape(H.region, nR, nZ))
end

"""
    PerturbedField

Off-surface magnetic field decomposition of a perturbed equilibrium ([`perturbed_field`](@ref)); calling `δB(...)` evaluates `δB.total`.

## Fields

  - `plasma::MagneticField` - Exterior vacuum field of `Φ_tot − Φ_x`, zero inside `psilim`.
  - `coil::Union{Nothing,MagneticField}` - Free-space Biot–Savart coil field (`NaN` within `R/256` of a wire), or `nothing` without coils.
  - `total::MagneticField` - Perturbed `b` inside `psilim`; outside, `plasma + coil` with coils or `plasma` alone without coils (`B·n̂` jumps by `−b_{n,ext}`).
  - `equilibrium::MagneticField` - Axisymmetric equilibrium field `B₀` from `ψ(R, Z)` and `F(ψ)`.
  - `resonant::Vector{MagneticField}` - Optional resonant current-sheet fields ([`resonant_fields`](@ref)).
"""
struct PerturbedField
    plasma::MagneticField
    coil::Union{Nothing,MagneticField}
    total::MagneticField
    equilibrium::MagneticField
    resonant::Vector{MagneticField}
end

(δB::PerturbedField)(args...) = δB.total(args...)
harmonics(δB::PerturbedField, args...; kwargs...) = harmonics(δB.total, args...; kwargs...)
field_grid(δB::PerturbedField; kwargs...) = field_grid(δB.total; kwargs...)

# Constructors

const _FIELD_OPS_LOCK = ReentrantLock()

_require_no_wall(ffs) = ffs.wall_settings === nothing || throw(ArgumentError("perturbed fields require a no-wall solve (wall = nothing)"))

"""
    perturbed_field_operators(resp; mtheta=mtheta_vacuum) -> Vector{Vacuum.VacuumFieldOperator}

No-wall 2D vacuum field operators (Chance 1997) at `ψ = psilim`, one per toroidal mode, cached on `resp` by `mtheta`.
"""
function perturbed_field_operators(resp::PlasmaResponse; mtheta::Int=resp.ffs.control.mtheta_vacuum)
    mtheta > 0 || throw(ArgumentError("mtheta must be > 0"))
    ffs, ns = resp.ffs, collect(resp.ffs.nlow:resp.ffs.nhigh)
    _require_no_wall(ffs)
    return lock(
        () -> get!(() -> (vin = Vacuum.VacuumInput(ffs.equil, ffs.psilim, mtheta, 1, ffs.mlow:ffs.mhigh, ns);
            [Vacuum.VacuumFieldOperator(vin; n) for n in ns]), resp.field_operators, mtheta), _FIELD_OPS_LOCK)
end

"""
    control_surface_flux(pe, which=:plasma) -> Matrix{ComplexF64}

Control-surface normal-flux harmonics `Φ_m` `[mpert × nn]` `[Wb]` driving `:plasma` (`Φ_tot − Φ_x`),
`:surface_total` (`Φ_tot`), or `:surface_external` (`Φ_x`; Park et al. 2007a).
"""
function control_surface_flux(pe::PerturbedEquilibriumState, which::Symbol=:plasma)
    resp = pe.response
    isempty(pe.response_b_rootarea) && throw(ArgumentError("perturbed fields need the plasma response (a free-boundary solve)"))
    b =
        which === :surface_total ? pe.response_b_rootarea :
        which === :surface_external ? pe.forcing_b_rootarea :
        which === :plasma ? pe.response_b_rootarea .- pe.forcing_b_rootarea :
        throw(ArgumentError("unknown control-surface flux :$which (known: plasma, surface_total, surface_external)"))
    return reshape((resp.rootarea_to_area_weight .* resp.surface_area) * b, resp.ffs.mpert, :)
end

_helicity(ffs) = ffs.equil.params.bt_sign * ffs.equil.params.ip_sign

"""
    perturbed_field(pe; mtheta=mtheta_vacuum, singular_surfaces=false) -> PerturbedField

Build the off-surface [`PerturbedField`](@ref) of a no-wall `pe` (Chance 1997; Park et al. 2007a, 2009). Inside `psilim`,
`total` evaluates `pe.b_modes` (`m ∈ [mlow, mhigh]`) via Newton inversion of `(ψ, θ)`; outside `psilim`, `total` is
`plasma + coil` with coils (`B·n̂` continuous in `[mlow, mhigh]`) or `plasma` alone without coils (`B·n̂` jumps by `−b_{n,ext}`).
`singular_surfaces=true` populates `resonant` via [`resonant_fields`](@ref).
"""
function perturbed_field(pe::PerturbedEquilibriumState; mtheta::Int=pe.response.ffs.control.mtheta_vacuum, singular_surfaces::Bool=false)
    ffs = pe.response.ffs
    _require_no_wall(ffs)
    isempty(pe.response_b_rootarea) && throw(ArgumentError("perturbed fields need the plasma response (a free-boundary solve)"))
    ops = perturbed_field_operators(pe.response; mtheta)
    surface, h, ns = ops[1].plasma, _helicity(ffs), _n_modes(pe)

    plasma_src = _SurfaceSource(ops, control_surface_flux(pe), false)
    plasma = MagneticField(plasma_src, surface, h, ns, mtheta, (; part=:plasma))

    total_sources = _FieldSource[plasma_src, _InteriorSource(pe)]
    coil = if _has_coils(pe.forcing)
        coils = _coil_terms(pe)
        replayable = _is_replayable_coil(pe.forcing)
        push!(total_sources, _CoilSource(ffs.equil, ns, coils, true, replayable))
        MagneticField(_CoilSource(ffs.equil, ns, coils, false, replayable), surface, h, ns, mtheta, (; part=:coil))
    end
    total = MagneticField(total_sources, surface, h, ns, mtheta, (; part=:total))
    eq = MagneticField(_EquilibriumSource(ffs.equil, ffs.psilim), surface, h, [0], mtheta, (; part=:equilibrium))
    res = singular_surfaces ? resonant_fields(pe; mtheta) : MagneticField[]
    return PerturbedField(plasma, coil, total, eq, res)
end

"""
    equilibrium_field(equil; psilim=equil.rzphi_xs[end], mtheta=512) -> MagneticField
    equilibrium_field(ffs; mtheta=mtheta_vacuum) -> MagneticField

Axisymmetric equilibrium field `B₀` from direct `ψ(R, Z)` and `F(ψ)` (`F(psilim)` outside the control surface).
"""
function equilibrium_field(equil::Equilibrium.PlasmaEquilibrium; psilim::Float64=equil.rzphi_xs[end], mtheta::Int=512)
    mtheta > 0 || throw(ArgumentError("mtheta must be > 0"))
    surface = Vacuum.PlasmaGeometry(Vacuum.VacuumInput(equil, psilim, mtheta, 1, 0:0, [1]))
    h = equil.params.bt_sign * equil.params.ip_sign
    return MagneticField(_EquilibriumSource(equil, psilim), surface, h, [0], mtheta, (; part=:equilibrium))
end
equilibrium_field(ffs::ForceFreeStatesResult; mtheta::Int=ffs.control.mtheta_vacuum) =
    equilibrium_field(ffs.equil; psilim=ffs.psilim, mtheta)

"""
    resonant_fields(pe; rows=nothing, mtheta=mtheta_vacuum) -> Vector{MagneticField}

Free-space fields of the ideal shielding current sheets at each rational surface `ψ_s` (Park et al. 2007a Eq. 21b),
labelled by `(; row, m, n, psi, current)` with `Φ = −L[:, m]·I/(2πn)` and continuous `B·n̂` across `ψ_s` (`MagneticField[]` when `nsing == 0`).
"""
function resonant_fields(pe::PerturbedEquilibriumState; rows=nothing, mtheta::Int=pe.response.ffs.control.mtheta_vacuum)
    resp, ffs = pe.response, pe.response.ffs
    mtheta > 0 || throw(ArgumentError("mtheta must be > 0"))
    _require_no_wall(ffs)
    isempty(pe.response_b_rootarea) && throw(ArgumentError("resonant_fields requires a free-boundary plasma response"))
    ffs.closure === :matched && throw(ArgumentError("resonant_fields requires an unmatched ideal solve"))
    resp.compute_singular_coupling || throw(ArgumentError("resonant_fields needs singular coupling (compute_singular_coupling = true)"))
    if rows === nothing
        isempty(resp.rational_psi) && return MagneticField[]
        row_ids = collect(eachindex(pe.resonant_current))
    else
        row_ids = collect(Int, rows)
        (!isempty(row_ids) && all(in(eachindex(pe.resonant_current)), row_ids)) ||
            throw(ArgumentError("rows must be a non-empty subset of 1:$(length(pe.resonant_current))"))
    end
    return map(row_ids) do row
        ψ, m, n, I = resp.rational_psi[row], resp.rational_m_res[row], resp.rational_n[row], pe.resonant_current[row]
        vin = Vacuum.VacuumInput(ffs.equil, ψ, mtheta, 1, ffs.mlow:ffs.mhigh, [n])
        op = Vacuum.VacuumFieldOperator(vin; n, compute_Iv=true)
        # Surface inductance L = μ₀(2π)²(I^v)⁻¹ from μ₀I^v = χ^(vi) − χ^(vo) (Park et al. 2007a Eq. 21b)
        I_v = hermitianpart!(((2π)^4 / length(op.plasma.x)) * (op.flux_basis' * (op.chi_int - op.chi_ext)))
        rhs = zeros(ComplexF64, size(I_v, 1))
        rhs[m-ffs.mlow+1] = -Utilities.MU_0 * 2π * I / n
        flux = reshape(I_v \ rhs, :, 1)
        MagneticField(_SurfaceSource([op], flux, true), op.plasma, _helicity(ffs), [n], mtheta, (; row, m, n, psi=ψ, current=I))
    end
end

# Kernels

_surface_source(f::MagneticField) = only(src for src in f.sources if src isa _SurfaceSource)

# Exterior B_ext exists off-surface only when every forcing source is a coil set (other sources are evaluated only on psilim).
_has_coils(field::ForcingTerms.ForcingField) = all(t -> t isa ForcingTerms.ForcingCoils, ForcingTerms._field_terms(field))
_has_coils(::Nothing) = false

_is_replayable_coil(f) = f isa ForcingTerms.ForcingCoils && f.scale == 1
_is_replayable_coil(δB::PerturbedField) = δB.coil !== nothing && any(s -> s isa _CoilSource && s.replayable, δB.coil.sources)

@inline function _rz(equil, psi, theta, hint=(Ref(1), Ref(1)))
    pt = (psi, theta)
    rf = sqrt(max(0.0, equil.rzphi_rsquared(pt; hint)))
    s, c = sincos(2π * (theta + equil.rzphi_offset(pt; hint)))
    return equil.ro + rf * c, equil.zo + rf * s
end

# Evaluate (R, Z) and flux-map partials (∂R/∂ψ, ∂Z/∂ψ, ∂R/∂θ, ∂Z/∂θ) in two hinted 2D spline searches
@inline function _rz_map_jacobian(equil, ψ::Float64, θ::Float64, hint)
    pt = (ψ, θ)
    r2, (r2_x, r2_y) = value_gradient(equil.rzphi_rsquared, pt; hint)
    deta, (deta_x, deta_y) = value_gradient(equil.rzphi_offset, pt; hint)
    rf = sqrt(max(0.0, r2))
    s, c = sincos(2π * (θ + deta))
    inv2rf = rf > 0 ? 1.0 / (2.0 * rf) : 0.0
    v11, v12 = r2_x * inv2rf, deta_x * (2π * rf)
    v21, v22 = r2_y * inv2rf, (1.0 + deta_y) * (2π * rf)
    return (equil.ro + rf * c, equil.zo + rf * s), (c * v11 - s * v12, s * v11 + c * v12, c * v21 - s * v22, s * v21 + c * v22)
end

function _flux_seeds(pe::PerturbedEquilibriumState; nρ::Int=24, nθ::Int=48)
    equil, h2 = pe.response.ffs.equil, (Ref(1), Ref(1))
    rho_min, rho_max = max(sqrt(equil.rzphi_xs[1]), 1e-7), sqrt(pe.psi_grid[end])
    grid = [(ρ, j / nθ, _rz(equil, ρ^2, j / nθ, h2)...) for ρ in range(min(max(0.02, rho_min), rho_max), rho_max, nρ) for j in 0:(nθ-1)]
    r_scale = maximum((hypot(r - equil.ro, z - equil.zo) for (ρ, _, r, z) in grid if ρ == rho_max); init=1e-3)
    return (; grid, rho_min, rho_max, r_scale=max(r_scale, 1e-3))
end

# Invert (R, Z) -> (ψ, θ) inside the plasma via damped Newton in (√ψ, θ) from the nearest seed
function _flux_coordinates(pe::PerturbedEquilibriumState, R, Z; seeds=_flux_seeds(pe))
    equil = pe.response.ffs.equil
    (; grid, rho_min, rho_max) = seeds
    npts = length(R)
    psi, theta, residual = zeros(npts), zeros(npts), zeros(npts)
    chunks = collect(Iterators.partition(1:npts, max(1, cld(npts, Threads.nthreads()))))
    Utilities.@gpec_threads for chunk in chunks
        hint = (Ref(1), Ref(1))
        @inbounds for k in chunk
            rk, zk = Float64(R[k]), Float64(Z[k])
            best_d2, ρ, θ, cur_r, cur_z = Inf, 0.0, 0.0, 0.0, 0.0
            for (ρs, θs, rs, zs) in grid
                d2 = (rs - rk)^2 + (zs - zk)^2
                d2 < best_d2 && ((best_d2, ρ, θ, cur_r, cur_z) = (d2, ρs, θs, rs, zs))
            end
            f = sqrt(best_d2)
            for _ in 1:60
                f < 1e-13 && break
                _, (Rψ, Zψ, xθ, zθ) = _rz_map_jacobian(equil, ρ^2, θ, hint)
                xρ, zρ = 2ρ * Rψ, 2ρ * Zψ
                dx, dz = cur_r - rk, cur_z - zk
                det = xρ * zθ - xθ * zρ
                abs(det) < 1e-30 && break
                dρ, dθ = (dx * zθ - dz * xθ) / det, (dz * xρ - dx * zρ) / det
                # Project active bound constraints onto the boundary tangent so edge seeds slide along θ
                (ρ <= rho_min && dρ > 0 || ρ >= rho_max && dρ < 0) && ((dρ, dθ) = (0.0, (dx * xθ + dz * zθ) / max(xθ^2 + zθ^2, 1e-30)))
                λ = min(1.0, 0.1 / max(abs(dρ), abs(dθ), 1e-30))
                ρ - λ * dρ < rho_min && dρ > 0 && (λ = min(λ, (ρ - rho_min) / dρ))
                ρ - λ * dρ > rho_max && dρ < 0 && (λ = min(λ, (ρ - rho_max) / dρ))
                fλ, nr, nz, ρ_try = Inf, 0.0, 0.0, 0.0
                while λ > 1e-6
                    ρ_try = clamp(ρ - λ * dρ, rho_min, rho_max)
                    nr, nz = _rz(equil, ρ_try^2, mod(θ - λ * dθ, 1), hint)
                    fλ = hypot(nr - rk, nz - zk)
                    fλ < f && break
                    λ /= 2
                end
                fλ < f || break
                ρ, θ, f, cur_r, cur_z = ρ_try, θ - λ * dθ, fλ, nr, nz
            end
            psi[k], theta[k], residual[k] = ρ^2, mod(θ, 1), f
        end
    end
    # Points inside the core cutoff clamp cleanly to psi_grid[1] in _interior_fields; warn only on outer off-map misses
    tol, psi_floor = 1e-6 * seeds.r_scale, max(pe.psi_grid[1], rho_min^2) * (1 + 1e-6)
    off = [residual[k] for k in eachindex(residual) if residual[k] > tol && psi[k] > psi_floor]
    !isempty(off) && @warn "$(length(off)) plasma-region points lie off the equilibrium map by up to $(maximum(off)) m" maxlog = 1
    return (; psi, theta, residual)
end

function _b_modes_spline(pe::PerturbedEquilibriumState)
    bm, ffs, xm = pe.b_modes, pe.response.ffs, pe.xi_modes
    # Contract unregularized (bm.psi, bm.theta, bm.zeta) for b_ζ when regularization_width > 0 so ∇·δB = 0 holds across rational bands
    cova_z = iszero(pe.regularization_width) ? bm.cova_zeta :
             compute_cova_components(xm.psi_J, xm.theta, xm.zeta, bm.psi, bm.theta, bm.zeta, pe.psi_grid, ffs, ffs.metric)[6]
    spl = cubic_interp(pe.psi_grid, Series(hcat(bm.psi, bm.theta, cova_z)); bc=CubicFit(), extrap=ExtendExtrap())
    spl(pe.psi_grid[1]) # initialize LazyTransposePair serially before threaded evaluation
    return spl
end

# Reconstruct interior (B_R, B_Z, B_φ) for toroidal modes `ns` from cubic-splined unregularized (Jb^ψ, Jb^θ, b_ζ) (Park et al. 2007a Eqs. 8-10)
function _interior_fields(pe::PerturbedEquilibriumState, coords, ns; b_spline=_b_modes_spline(pe))
    ffs, psi_grid, bm = pe.response.ffs, pe.psi_grid, pe.b_modes
    (; equil, mpert, mlow) = ffs
    npts, nn, ncols = length(coords.psi), length(ns), size(bm.psi, 2)
    out = [(; B_R=zeros(ComplexF64, npts), B_Z=zeros(ComplexF64, npts), B_φ=zeros(ComplexF64, npts)) for _ in 1:nn]
    chunks = collect(Iterators.partition(1:npts, max(1, cld(npts, Threads.nthreads()))))
    Utilities.@gpec_threads for chunk in chunks
        h1, h2, buf = Ref(1), (Ref(1), Ref(1)), Vector{ComplexF64}(undef, 3 * ncols)
        @inbounds for k in chunk
            # Clamp ψ to psi_grid so the equilibrium metric stays in its spline domain and matched to b_modes
            p = (clamp(coords.psi[k], psi_grid[1], psi_grid[end]), coords.theta[k])
            b_spline(buf, p[1]; hint=h1)
            (r, _), (Rψ, Zψ, Rθ, Zθ) = _rz_map_jacobian(equil, p[1], p[2], h2)
            jac, ν = equil.rzphi_jac(p; hint=h2), equil.rzphi_nu(p; hint=h2)
            ds2, inv2πr = Rθ^2 + Zθ^2, 1.0 / (2π * r)
            inv_2πr_ds2 = ds2 > 0 ? inv2πr / ds2 : 0.0
            # Split e_ψ/J into exact normal (1/(2πR|e_θ|)) and jac-normalized tangent so spline mismatch in J never leaks into B·n̂
            proj_t = ds2 > 0 ? (Rψ * Rθ + Zψ * Zθ) / (jac * ds2) : 0.0
            cψR, cψZ = Zθ * inv_2πr_ds2 + proj_t * Rθ, -Rθ * inv_2πr_ds2 + proj_t * Zθ
            cθR, cθZ = Rθ / jac, Zθ / jac
            e0, e_step = cis(2π * mlow * p[2]), cis(2π * p[2])
            for i_n in 1:nn
                blk_off = (ns[i_n] - ffs.nlow) * mpert
                bwp = bwt = bvz = zero(ComplexF64)
                e = e0
                for j in 1:mpert
                    c = blk_off + j
                    bwp += buf[c] * e
                    bwt += buf[ncols+c] * e
                    bvz += buf[2*ncols+c] * e
                    e *= e_step
                end
                phase = cis(ns[i_n] * ν)
                out[i_n].B_R[k] = phase * (cψR * bwp + cθR * bwt)
                out[i_n].B_Z[k] = phase * (cψZ * bwp + cθZ * bwt)
                out[i_n].B_φ[k] = phase * bvz * inv2πr
            end
        end
    end
    return out
end

# HDF5

const _FIELD_PARTS = (:plasma, :coil, :total, :equilibrium)

function _check_parts(parts)
    parts = Symbol.(collect(parts))
    (!isempty(parts) && all(in(_FIELD_PARTS), parts)) ||
        throw(ArgumentError("parts must be a non-empty subset of $(join(_FIELD_PARTS, ", "))"))
    return parts
end

"""
    save_to_hdf5(target, δB::PerturbedField; grid=field_grid(δB), points=nothing, parts, resonant=δB.resonant)

Write the harmonics of `parts` on `grid` (and optional `points`) to `PerturbedFields/` (`B_phi = −helicity·B_ϕ` along
laboratory `φ_machine`), along with `Operator/` (rebuilt by [`read_perturbed_field`](@ref)) and any non-empty `resonant`
sheet fields under `PerturbedFields/Singular/`.
"""
function save_to_hdf5(parent::Union{HDF5.File,HDF5.Group}, δB::PerturbedField; grid::FieldTargets=field_grid(δB),
    points::Union{Nothing,FieldTargets}=nothing, parts=(_is_replayable_coil(δB) ? [:plasma, :coil, :total] : [:plasma]),
    resonant::Union{Nothing,AbstractVector{<:MagneticField}}=δB.resonant,
    singular_surfaces::Bool=(resonant !== nothing && !isempty(resonant)))
    parts = _check_parts(parts)
    :coil in parts && δB.coil === nothing && throw(ArgumentError("the coil part needs coil forcing"))
    grid.axes === nothing && throw(ArgumentError("grid must be a field_grid"))
    points === nothing || points.axes === nothing || throw(ArgumentError("points must be field_points, not a field_grid"))
    nR, nZ = length.(grid.axes)
    ng, np = nR * nZ, points === nothing ? 0 : length(points.R)
    R, Z = np == 0 ? (grid.R, grid.Z) : (vcat(grid.R, points.R), vcat(grid.Z, points.Z))
    surface_source = _surface_source(δB.plasma)
    h = δB.plasma.helicity
    to_lab_phi(X) = h == -1 ? X : -X

    g = replace_group!(parent, "PerturbedFields")
    g["n"], g["helicity"] = δB.plasma.n_modes, h
    g["R"], g["Z"], g["flux"] = grid.axes[1], grid.axes[2], surface_source.flux
    pts = np > 0 ? create_group(g, "Points") : nothing
    np > 0 && (pts["R"] = points.R; pts["Z"] = points.Z)
    cache = IdDict()
    for p in parts
        H = harmonics(getfield(δB, p), R, Z; cache)
        if !haskey(g, "region")
            g["region"] = reshape(H.region[1:ng], nR, nZ)
            np > 0 && (pts["region"] = H.region[(ng+1):end])
        end
        grp = uppercasefirst(String(p))
        gp, pp = create_group(g, grp), np > 0 ? create_group(pts, grp) : nothing
        for (name, X) in (("B_R", H.B_R), ("B_Z", H.B_Z), ("B_phi", to_lab_phi(H.B_ϕ)))
            X = p === :equilibrium ? real.(X[:, 1]) : X
            gp[name] = p === :equilibrium ? reshape(X[1:ng], nR, nZ) : reshape(X[1:ng, :], nR, nZ, :)
            np > 0 && (pp[name] = p === :equilibrium ? X[(ng+1):end] : X[(ng+1):end, :])
        end
    end

    o, ops = create_group(g, "Operator"), surface_source.operators
    o["n"] = [only(op.n_modes) for op in ops]
    o["plasma_R"], o["plasma_Z"] = ops[1].plasma.x, ops[1].plasma.z
    o["flux_basis"], o["chi_ext"] = stack(op.flux_basis for op in ops), stack(op.chi_ext for op in ops)

    if resonant !== nothing && !isempty(resonant)
        s = create_group(g, "Singular")
        for (k, fld) in (("rational_index", :row), ("rational_m", :m), ("rational_n", :n), ("rational_psi", :psi), ("resonant_current", :current))
            s[k] = [getfield(f.label, fld) for f in resonant]
        end
        s["flux"] = stack(_surface_source(f).flux[:, 1] for f in resonant)
        H = [harmonics(f, R, Z; cache) for f in resonant]
        sp = np > 0 ? create_group(s, "Points") : nothing
        for (name, k) in (("B_R", :B_R), ("B_Z", :B_Z), ("B_phi", :B_ϕ))
            X = stack((k === :B_ϕ ? to_lab_phi(getfield(hr, k)[:, 1]) : getfield(hr, k)[:, 1]) for hr in H)
            s[name] = reshape(X[1:ng, :], nR, nZ, :)
            np > 0 && (sp[name] = X[(ng+1):end, :])
        end
    end

    Utilities.HDF5Annotations.annotate!(parent, PERTURBED_FIELDS_H5_ANNOTATIONS)
    recorded_parts = _is_replayable_coil(δB) ? parts : filter(p -> p in (:plasma, :equilibrium), parts)
    isempty(recorded_parts) && (recorded_parts = [:plasma])
    section = Dict{String,Any}("mtheta" => δB.plasma.mtheta, "parts" => String.(recorded_parts), "nR" => nR, "nZ" => nZ,
        "R_range" => [first(grid.axes[1]), last(grid.axes[1])], "Z_range" => [first(grid.axes[2]), last(grid.axes[2])],
        "singular_surfaces" => singular_surfaces)
    raw_pts = "Input/RawInputs/PerturbedFields" # read back by Rerun.build_inputs_from_h5
    np > 0 && (section["points_file"] = raw_pts)
    Utilities.record_inputs!(parent, Dict{String,Any}("PerturbedFields" => section))
    haskey(parent, raw_pts) && HDF5.delete_object(parent, raw_pts)
    if np > 0
        rp = create_group(parent, raw_pts)
        rp["R"], rp["Z"] = points.R, points.Z
    end
    return nothing
end

"""
    read_perturbed_field(target) -> MagneticField

Rebuild the exterior `plasma` [`MagneticField`](@ref) from `PerturbedFields/` of `target` (path, open `HDF5.File`, or `HDF5.Group`)
to evaluate at arbitrary targets without rerunning.
"""
read_perturbed_field(filename::AbstractString) = Utilities.hdf5_open(read_perturbed_field, filename, "r")

function read_perturbed_field(parent::Union{HDF5.File,HDF5.Group})
    g, o = parent["PerturbedFields"], parent["PerturbedFields/Operator"]
    plasma = Vacuum.PlasmaGeometry(read(o["plasma_R"]), read(o["plasma_Z"]))
    n_modes, flux_basis, chi_ext = read(o["n"]), read(o["flux_basis"]), read(o["chi_ext"])
    ops = Vacuum.VacuumFieldOperator[Vacuum.VacuumFieldOperator([n], 1, plasma, flux_basis[:, :, i], chi_ext[:, :, i], zeros(ComplexF64, 0, 0)) for (i, n) in enumerate(n_modes)]
    source = _SurfaceSource(ops, read(g["flux"]), false)
    return MagneticField(source, plasma, read(g["helicity"]), n_modes, length(plasma.x), (; part=:plasma))
end

const _GRID = (dims=("R", "Z", "n"), attach=(1 => "PerturbedFields/R", 2 => "PerturbedFields/Z"))
const _FRAME = "∝ exp(i(mθ − nϕ)) on ϕ = 0, ϕ = −helicity·φ_machine"
const _BCS = ("B_R", "B_Z", "B_phi")
const PERTURBED_FIELDS_H5_ANNOTATIONS = vcat(
    [
        "PerturbedFields/n" => (; long_name="toroidal mode number of each field", units="1", dims=("n",)),
        "PerturbedFields/helicity" => (; long_name="helicity bt_sign·ip_sign, the internal angle ϕ = −helicity·φ_machine", units="1"),
        "PerturbedFields/R" => (; long_name="major radius R of the grid", units="m", scale="R"),
        "PerturbedFields/Z" => (; long_name="vertical coordinate Z of the grid", units="m", scale="Z"),
        "PerturbedFields/region" => (; long_name="0 inside the control surface, 1 outside", units="1", dims=("R", "Z"), _GRID.attach),
        "PerturbedFields/flux" => (; long_name="control-surface normal-flux harmonics Φ_m of the plasma part, in the basis of Operator/", units="Wb", dims=("m", "n")),
        "PerturbedFields/Points/R" => (; long_name="major radius of each point", units="m", dims=("point",)),
        "PerturbedFields/Points/Z" => (; long_name="vertical coordinate of each point", units="m", dims=("point",)),
        "PerturbedFields/Points/region" => (; long_name="0 inside the control surface, 1 outside", units="1", dims=("point",)),
        "PerturbedFields/Operator/n" => (; long_name="toroidal mode number of each operator", units="1", dims=("n",)),
        "PerturbedFields/Operator/plasma_R" => (; long_name="R of the vacuum solve's plasma-boundary nodes (uniform in θ)", units="m", dims=("theta",)),
        "PerturbedFields/Operator/plasma_Z" => (; long_name="Z of the vacuum solve's plasma-boundary nodes", units="m", dims=("theta",)),
        "PerturbedFields/Operator/flux_basis" => (; long_name="R|∂_θx|B·n̂ at the plasma nodes per unit flux harmonic Φ_m", units="1", dims=("theta", "m", "n")),
        "PerturbedFields/Operator/chi_ext" => (; long_name="surface potential χ at the plasma nodes per unit flux harmonic Φ_m", units="1/m", dims=("theta", "m", "n")),
        "PerturbedFields/Singular/rational_index" => (; long_name="singular-coupling row index of each resonant field", units="1", dims=("row",)),
        "PerturbedFields/Singular/rational_m" => (; long_name="resonant poloidal mode number of each row", units="1", dims=("row",)),
        "PerturbedFields/Singular/rational_n" => (; long_name="toroidal mode number of each row", units="1", dims=("row",)),
        "PerturbedFields/Singular/rational_psi" => (; long_name="normalized poloidal flux ψ_s of each row's rational surface", units="1", dims=("row",)),
        "PerturbedFields/Singular/resonant_current" => (; long_name="pitch-resonant shielding surface current of each row", units="A", dims=("row",)),
        "PerturbedFields/Singular/flux" => (; long_name="normal-flux harmonics Φ_m of each row's sheet on ψ_s", units="Wb", dims=("m", "row"))
    ],
    [
        "PerturbedFields/Singular/$c" =>
            (; long_name="field $c of each row's resonant current sheet (outside and inside ψ_s), $_FRAME, n of the row; B_phi along laboratory φ_machine", units="T",
                dims=("R", "Z", "row"), _GRID.attach) for
        c in _BCS
    ],
    ["PerturbedFields/Singular/Points/$c" => (; long_name="field $c of each row's resonant current sheet at each point", units="T", dims=("point", "row")) for c in _BCS],
    [
        "PerturbedFields/$(uppercasefirst(p))/$c" => (; long_name="$p field $c, $_FRAME; B_phi along laboratory φ_machine", units="T", _GRID...) for
        p in ("plasma", "coil", "total") for c in _BCS
    ],
    [
        "PerturbedFields/Points/$(uppercasefirst(p))/$c" => (; long_name="$p field $c at each point", units="T", dims=("point", "n")) for p in ("plasma", "coil", "total") for
        c in _BCS
    ],
    ["PerturbedFields/Equilibrium/$c" => (; long_name="equilibrium field $c (n = 0); B_phi along laboratory φ_machine", units="T", dims=("R", "Z"), _GRID.attach) for c in _BCS],
    ["PerturbedFields/Points/Equilibrium/$c" => (; long_name="equilibrium field $c at each point", units="T", dims=("point",)) for c in _BCS])
