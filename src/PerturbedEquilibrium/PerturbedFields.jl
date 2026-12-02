# Fields off the flux surfaces: each field is a sum of physical sources (the control-surface vacuum solution, the coil
# field, the response's b inside the plasma, the equilibrium), each kept in the vacuum, the plasma or everywhere.

# Targets

"""
    FieldTargets

Where a field is evaluated: poloidal points `(R, Z)` with one machine toroidal angle `φ` each ([`field_points`](@ref)), or
an `R × φ × Z` grid ([`field_grid`](@ref)) whose `(R, Z)` plane is stored flattened, R fastest.
"""
struct FieldTargets
    R::Vector{Float64}
    Z::Vector{Float64}
    φ::Vector{Float64}
    axes::Union{Nothing,NTuple{2,Vector{Float64}}}
end

"""
    field_points(R, φ, Z) -> FieldTargets
    field_points(R, Z)

Points at `(R, Z)` and machine angles `φ` (radians; 0 without).
"""
function field_points(R, φ, Z)
    length(R) == length(φ) == length(Z) || throw(DimensionMismatch("R, φ and Z differ in length"))
    return FieldTargets(collect(Float64, R), collect(Float64, Z), collect(Float64, φ), nothing)
end
field_points(R, Z) = field_points(R, zeros(length(R)), Z)

"""
    field_grid(R, Z; φ=[0.0]) -> FieldTargets
    field_grid(field; nR=128, nZ=128, R_range=nothing, Z_range=nothing, φ=[0.0])

An `R × φ × Z` grid on the axes `R`, `Z`, or on `nR × nZ` points spanning `R_range × Z_range` (default: the control
surface's box padded by 30% of the minor radius) of a [`MagneticField`](@ref) or [`PerturbedField`](@ref).
"""
field_grid(R::AbstractVector, Z::AbstractVector; φ=[0.0]) =
    FieldTargets(vec([r for r in R, _ in Z]), vec([z for _ in R, z in Z]), collect(Float64, φ), (collect(Float64, R), collect(Float64, Z)))

function field_grid(plasma::Vacuum.PlasmaGeometry; nR::Int=128, nZ::Int=128, R_range=nothing, Z_range=nothing, φ=[0.0])
    (nR ≥ 2 && nZ ≥ 2) || throw(ArgumentError("nR and nZ must be ≥ 2"))
    (R_range === nothing) == (Z_range === nothing) || throw(ArgumentError("give both R_range and Z_range, or neither"))
    if R_range === nothing
        x, z = plasma.x, plasma.z
        pad = 0.3 * (maximum(x) - minimum(x)) / 2
        (Rlo, Rhi), (Zlo, Zhi) = (max(minimum(x) - pad, 0.05 * minimum(x)), maximum(x) + pad), (minimum(z) - pad, maximum(z) + pad)
    else
        for (name, r) in (("R_range", R_range), ("Z_range", Z_range))
            (length(r) == 2 && r[1] < r[2]) || throw(ArgumentError("$name must be [min, max] with min < max"))
        end
        R_range[1] > 0 || throw(ArgumentError("R_range must lie at R > 0"))
        (Rlo, Rhi), (Zlo, Zhi) = R_range, Z_range
    end
    return field_grid(range(Rlo, Rhi; length=nR), range(Zlo, Zhi; length=nZ); φ)
end

# Sources
# `_harmonics(source, R, Z, region)` returns `n => (B_R, B_ϕ, B_Z)` pairs: complex amplitudes ∝ e^{i(mθ − nϕ)} on
# ϕ = 0, the internal angle ϕ = −helicity·φ; n = 0 is an axisymmetric (real) field.
abstract type _FieldSource end

# Built on first use, then kept (operators of a resonant surface, the equilibrium's ψ(R, Z), ...)
mutable struct _Lazy{T}
    build::Function
    value::Union{Nothing,T}
end
_Lazy{T}(build) where {T} = _Lazy{T}(build, nothing)
Base.getindex(l::_Lazy) = l.value === nothing ? (l.value = l.build()) : l.value

# Vacuum field of normal-flux spectra Φ [mpert × nn] on a surface: the exterior solution, or both sides of the surface
struct _SurfaceSource <: _FieldSource
    ops::_Lazy{Vector{Vacuum.VacuumFieldOperator}}
    flux::_Lazy{Matrix{ComplexF64}}
    both_sides::Bool
end

function _harmonics(s::_SurfaceSource, R, Z, region, targets=nothing)
    ops, Φ = s.ops[], s.flux[]
    return map(enumerate(ops)) do (i, op)
        f = Vacuum.vacuum_field(op, Φ[:, i], R, Z; both=s.both_sides, targets=s.both_sides ? nothing : targets)
        only(op.n_modes) => (f.B_R[:, 1], f.B_φ[:, 1], f.B_Z[:, 1])
    end
end
_harmonics(s::_FieldSource, R, Z, region, targets) = _harmonics(s, R, Z, region)

_n_modes(pe::PerturbedEquilibriumState) = collect(pe.response.ffs.nlow:pe.response.ffs.nhigh)

# Free-space field of the forcing's coils (caches loaded coil sets & wire samples per leaf and n)
struct _CoilSource <: _FieldSource
    pe::PerturbedEquilibriumState
    cache::IdDict{Any,Any}
end
_CoilSource(pe::PerturbedEquilibriumState) = _CoilSource(pe, IdDict{Any,Any}())

_harmonics(s::_CoilSource, R, Z, region) =
    map(_n_modes(s.pe)) do n
        X = _coil_field(s.pe.response.ffs, s.pe.forcing, n, collect(Float64, R), collect(Float64, Z);
            preloaded_coil_sets=s.pe.coil_sets, cache=s.cache)
        n => (X.B_R, X.B_φ, X.B_Z)
    end

# Perturbed field b of the response at the plasma-region points
struct _InteriorSource <: _FieldSource
    pe::PerturbedEquilibriumState
    seeds::_Lazy{Any}
end
_InteriorSource(pe::PerturbedEquilibriumState) = _InteriorSource(pe, _Lazy{Any}(() -> _flux_seeds(pe)))

function _harmonics(s::_InteriorSource, R, Z, region)
    ns = _n_modes(s.pe)
    inside = findall(==(0), region)
    isempty(inside) && return [n => (zeros(ComplexF64, length(R)), zeros(ComplexF64, length(R)), zeros(ComplexF64, length(R))) for n in ns]
    coords = _flux_coordinates(s.pe, R[inside], Z[inside]; seeds=s.seeds[])
    fields = _interior_fields(s.pe, coords, ns)
    full(x) = (v = zeros(ComplexF64, length(R)); v[inside] .= x; v)
    return [n => (full(X.B_R), full(X.B_φ), full(X.B_Z)) for (n, X) in zip(ns, fields)]
end

# Equilibrium field from ψ(R, Z) of a direct equilibrium (Fortran eqbrzphi)
struct _EquilibriumSource <: _FieldSource
    equil::Equilibrium.PlasmaEquilibrium
    psilim::Float64
    psi::_Lazy{Any}
end

_EquilibriumSource(equil, psilim) = _EquilibriumSource(equil, psilim, _Lazy{Any}(() -> _psi_rz(equil)))

# ψ(R, Z) interpolant (ψ_axis − ψ positive inside, zero on the boundary, Wb/rad) of a direct equilibrium
function _psi_rz(equil)
    ing = equil.ingest
    input = if ing isa Equilibrium.DirectIngest
        Equilibrium.build_direct_from_ingest(equil.config, ing)
    elseif equil.analytic !== nothing
        Base.CoreLogging.with_logger(() -> Equilibrium.run_input(equil.config, equil.analytic), Base.CoreLogging.NullLogger())
    end
    input isa Equilibrium.DirectRunInput ||
        throw(ArgumentError("the equilibrium field needs ψ(R, Z): a g-file, IMAS or direct analytic equilibrium"))
    return input.psi_in
end

# The map's field is J·B^θ = χ₁ > 0, B_ζ = F > 0; the source's own field is −ip_sign times it, so that the machine-angle
# toroidal field is bt_sign·|F|/R (ϕ = −helicity·φ).
function _harmonics(s::_EquilibriumSource, R, Z, region)
    equil, psi = s.equil, s.psi[]
    sgn = -equil.params.ip_sign
    B_R, B_ϕ, B_Z = (zeros(ComplexF64, length(R)) for _ in 1:3)
    Threads.@threads for i in eachindex(R)
        p = (R[i], Z[i])
        ψ_N = clamp(1 - psi(p) / equil.psio, 0, s.psilim)
        B_R[i] = sgn * psi(p; deriv=DerivOp(0, 1)) / R[i]
        B_Z[i] = -sgn * psi(p; deriv=DerivOp(1, 0)) / R[i]
        B_ϕ[i] = sgn * equil.profiles.F_spline(region[i] == 0 ? ψ_N : s.psilim) / (2π * R[i])
    end
    return [0 => (B_R, B_ϕ, B_Z)]
end

# Fields

"""
    MagneticField

A field off the flux surfaces, from [`perturbed_field`](@ref), [`resonant_fields`](@ref) or [`equilibrium_field`](@ref);
fields of one control surface add (`B₀ + δB.total`). Call it for the real field at machine angles, summed over n:

    f(R, φ, Z) / f(targets::FieldTargets) -> (; B_R, B_φ, B_Z, region)

`B_φ` along the machine angle φ; on a grid each component is `[nR × nφ × nZ]` and `region` `[nR × nZ]` (0 inside the
control surface, 1 outside). [`harmonics`](@ref) gives the complex amplitude of each n. `label` names the field (a
resonant row's `m`, `n`, `psi`, `current`).
"""
struct MagneticField
    terms::Vector{Tuple{_FieldSource,Symbol}}    # (source, kept in :all, :vacuum or :plasma)
    surface::Vacuum.PlasmaGeometry               # control surface: region 0 inside, 1 outside
    helicity::Int
    n_modes::Vector{Int}
    mtheta::Int
    label::NamedTuple
end

function Base.:+(a::MagneticField, b::MagneticField)
    a.helicity == b.helicity || throw(ArgumentError("fields of different helicity"))
    a.mtheta == b.mtheta || throw(ArgumentError("fields of different control-surface mtheta"))
    (a.surface.x == b.surface.x && a.surface.z == b.surface.z) || throw(ArgumentError("fields of different control surfaces"))
    return MagneticField(vcat(a.terms, b.terms), a.surface, a.helicity, sort!(union(a.n_modes, b.n_modes)), a.mtheta, (;))
end

field_grid(f::MagneticField; kwargs...) = field_grid(f.surface; kwargs...)

"""
    harmonics(f, R, Z; cache=IdDict()) / harmonics(f, targets) -> (; n_modes, B_R, B_ϕ, B_Z, region)

Complex amplitudes `[npoint × nn]` ∝ e^{i(mθ − nϕ)} on ϕ = 0, with ϕ = −helicity·φ JPEC's toroidal angle and `B_ϕ` along it
(`n = 0` for the equilibrium). A probe at machine angle φ reads `Re[X·e^{inhφ}]` (`h` the helicity), and `B_φ = −h·B_ϕ`.
Fields evaluated at the same points with one `cache` compute each shared source once.
"""
function harmonics(f::MagneticField, R::AbstractVector, Z::AbstractVector; cache::IdDict=IdDict())
    length(R) == length(Z) || throw(DimensionMismatch("R and Z differ in length"))
    targets = get!(cache, (f.surface, :targets)) do
        t = Vector{Any}(undef, length(R))
        Threads.@threads for i in eachindex(R)
            t[i] = Vacuum.closest_point(f.surface, R[i], Z[i])
        end
        identity.(t)
    end
    region = get!(cache, f.surface) do
        Int8[cp.d < 0 ? 0 : 1 for cp in targets]
    end
    acc = Dict{Int,NTuple{3,Vector{ComplexF64}}}()
    for (src, where) in f.terms
        keep = where === :all ? trues(length(R)) : region .== (where === :plasma ? 0 : 1)
        for (n, B) in get!(() -> _harmonics(src, R, Z, region, targets), cache, src)
            a = get!(() -> Tuple(zeros(ComplexF64, length(R)) for _ in 1:3), acc, n)
            for (dst, b) in zip(a, B)
                dst .+= ifelse.(keep, b, zero(ComplexF64))
            end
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
    B_R, B_ϕ, B_Z = map((H.B_R, H.B_ϕ, H.B_Z)) do X
        A = zeros(nR, length(T.φ), nZ)
        for (j, φ) in enumerate(T.φ)
            A[:, j, :] .= reshape(real.(X * cis.(h * φ .* H.n_modes)), nR, nZ)
        end
        A
    end
    return (; B_R, B_φ=(-h .* B_ϕ), B_Z, region=reshape(H.region, nR, nZ))
end

"""
    PerturbedField

The parts of a perturbed equilibrium's field ([`perturbed_field`](@ref)), each a [`MagneticField`](@ref): `plasma` (the
response minus the forcing, outside the plasma), `coil` (the free-space coil field, everywhere; `nothing` without coil
forcing), `total` (plasma + coil outside, the perturbed field b inside) and `equilibrium` (B₀). Calling it evaluates `total`.
"""
struct PerturbedField
    plasma::MagneticField
    coil::Union{Nothing,MagneticField}
    total::MagneticField
    equilibrium::MagneticField
end

(δB::PerturbedField)(args...) = δB.total(args...)
harmonics(δB::PerturbedField, args...; kwargs...) = harmonics(δB.total, args...; kwargs...)
field_grid(δB::PerturbedField; kwargs...) = field_grid(δB.total; kwargs...)

# Constructors

"""
    perturbed_field_operators(resp; mtheta=mtheta_vacuum) -> Vector{Vacuum.VacuumFieldOperator}

One no-wall vacuum solve per toroidal mode at the control surface ψ = psilim, built once per response and `mtheta`
and kept on `resp`; independent of the forcing.
"""
function perturbed_field_operators(resp::PlasmaResponse; mtheta::Int=resp.ffs.control.mtheta_vacuum)
    mtheta > 0 || throw(ArgumentError("mtheta must be > 0"))
    ffs = resp.ffs
    return get!(resp.field_operators, mtheta) do
        map(ffs.nlow:ffs.nhigh) do n
            Vacuum.VacuumFieldOperator(Vacuum.VacuumInput(ffs.equil, ffs.psilim, mtheta, 1, ffs.mlow:ffs.mhigh, [n]); n)
        end
    end
end

"""
    control_surface_flux(pe, which=:plasma) -> Matrix{ComplexF64}

Control-surface normal-flux harmonics Φ_m `[mpert × nn]` (Φ = R·b̃) driving the `plasma` part (response minus forcing), or
for comparisons with Fortran `vbrzphi`/`vvbrzphi`, the response alone (`:surface_total`) or the forcing alone
(`:surface_external`); `Vacuum.vacuum_field(perturbed_field_operators(pe.response)[i], Φ[:, i], R, Z)` evaluates them.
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
    perturbed_field(pe; mtheta=mtheta_vacuum) -> PerturbedField

The perturbed field of `pe` off the flux surfaces, its parts and the equilibrium field ([`PerturbedField`](@ref)). No
wall, as in the response. Inside the plasma `total` is `pe.b_modes` in `m ∈ [mlow, mhigh]` (Fortran `brzphi`), each point's
(ψ, θ) by Newton inversion of the equilibrium map; across the plasma surface its normal flux is continuous in those
harmonics. The coil field is NaN within R/256 of a wire.
"""
function perturbed_field(pe::PerturbedEquilibriumState; mtheta::Int=pe.response.ffs.control.mtheta_vacuum)
    ffs = pe.response.ffs
    isempty(pe.response_b_rootarea) && throw(ArgumentError("perturbed fields need the plasma response (a free-boundary solve)"))
    ops = perturbed_field_operators(pe.response; mtheta)
    field(terms, label) = MagneticField(terms, ops[1].plasma, _helicity(ffs), collect(ffs.nlow:ffs.nhigh), mtheta, label)
    plasma = _SurfaceSource(_Lazy{Vector{Vacuum.VacuumFieldOperator}}(() -> ops), _Lazy{Matrix{ComplexF64}}(() -> control_surface_flux(pe)), false)
    total = Tuple{_FieldSource,Symbol}[(plasma, :vacuum), (_InteriorSource(pe), :plasma)]
    coil = nothing
    if _has_coils(pe.forcing)
        coil_source = _CoilSource(pe)
        coil = field(Tuple{_FieldSource,Symbol}[(coil_source, :all)], (; part=:coil))
        push!(total, (coil_source, :vacuum))
    end
    equilibrium = MagneticField(Tuple{_FieldSource,Symbol}[(_EquilibriumSource(ffs.equil, ffs.psilim), :all)], ops[1].plasma, _helicity(ffs),
        [0], mtheta, (; part=:equilibrium))
    return PerturbedField(field(Tuple{_FieldSource,Symbol}[(plasma, :all)], (; part=:plasma)), coil, field(total, (; part=:total)), equilibrium)
end

"""
    equilibrium_field(ffs; mtheta=mtheta_vacuum) -> MagneticField

The equilibrium field B₀ (Fortran `eqbrzphi`) from ψ(R, Z) and F(ψ), F at psilim outside the control surface.
"""
function equilibrium_field(ffs::ForceFreeStatesResult; mtheta::Int=ffs.control.mtheta_vacuum)
    surface = Vacuum.PlasmaGeometry(Vacuum.VacuumInput(ffs.equil, ffs.psilim, mtheta, 1, ffs.mlow:ffs.mhigh, [1]))
    return MagneticField(Tuple{_FieldSource,Symbol}[(_EquilibriumSource(ffs.equil, ffs.psilim), :all)], surface, _helicity(ffs), [0], mtheta,
        (; part=:equilibrium))
end

"""
    resonant_fields(pe; rows=eachindex(pe.resonant_current), mtheta=mtheta_vacuum) -> Vector{MagneticField}

Field of the resonant current sheet of each singular-coupling row (Fortran `vsbrzphi`), labelled by `row`, `m`, `n`, `psi`
and `current`: the sheet on ψ_s carries Φ = −L[:, m]·I/(2πn) (L the surface inductance at ψ_s, I the row's current), and
the field is the exterior solution outside ψ_s and the interior one inside, so B·n̂ is continuous across it. Each row's
vacuum solve runs on its first evaluation. A decomposition diagnostic: the rows do not add up to the `plasma` part.
"""
function resonant_fields(pe::PerturbedEquilibriumState; rows=eachindex(pe.resonant_current), mtheta::Int=pe.response.ffs.control.mtheta_vacuum)
    resp, ffs = pe.response, pe.response.ffs
    isempty(pe.resonant_current) && throw(ArgumentError("resonant fields need the singular coupling and a resonant surface"))
    rows = collect(Int, rows)
    isempty(rows) && throw(ArgumentError("rows is empty"))
    all(in(eachindex(pe.resonant_current)), rows) || throw(ArgumentError("rows must lie in 1:$(length(pe.resonant_current))"))
    mtheta > 0 || throw(ArgumentError("mtheta must be > 0"))
    ms = ffs.mlow:ffs.mhigh
    surface = haskey(resp.field_operators, mtheta) ? resp.field_operators[mtheta][1].plasma :
              Vacuum.PlasmaGeometry(Vacuum.VacuumInput(ffs.equil, ffs.psilim, mtheta, 1, ms, [1]))
    μ₀ = 4π * 1e-7
    return map(rows) do row
        ψ, m, n, I = resp.rational_psi[row], resp.rational_m_res[row], resp.rational_n[row], pe.resonant_current[row]
        ops = _Lazy{Vector{Vacuum.VacuumFieldOperator}}(() -> [Vacuum.VacuumFieldOperator(Vacuum.VacuumInput(ffs.equil, ψ, mtheta, 1, ms, [n]); n, compute_Iv=true)])
        flux = _Lazy{Matrix{ComplexF64}}() do
            op = ops[][1]
            # Derive surface inductance L directly from op (avoids a duplicate 2D vacuum solve per row)
            I_v = hermitianpart!(((2π)^4 / length(op.plasma.x)) * (op.flux_basis' * (op.chi_int - op.chi_ext)))
            L = inv(I_v) .* (μ₀ * (2π)^2)
            reshape(L[:, m-ffs.mlow+1] .* (-I / (2π * n)), :, 1)
        end
        MagneticField(Tuple{_FieldSource,Symbol}[(_SurfaceSource(ops, flux, true), :all)], surface, _helicity(ffs), [n], mtheta,
            (; row, m, n, psi=ψ, current=I))
    end
end

# Kernels

_surface_source(f::MagneticField) = only(src for (src, _) in f.terms if src isa _SurfaceSource)

"""
    _coil_field(ffs, rmp, n, R, Z; preloaded_coil_sets=CoilSet[]) -> (; B_R, B_Z, B_φ)

Toroidal harmonic `n` of the free-space coil field of `rmp` at `(R, Z)`, leaf by leaf as [`materialize_forcing_modes`](@ref).
"""
function _coil_field(ffs::ForceFreeStatesResult, rmp::ForcingTerms.RMPSource, n::Int, R, Z;
    preloaded_coil_sets::Vector{CoilSet}=CoilSet[], cache::Union{Nothing,IdDict{Any,Any}}=nothing)
    format = rmp.ctrl.forcing_data_format
    format == "coil" || throw(ArgumentError("a \"$format\" forcing has no coil geometry for the coil part"))
    cfg = ForcingTerms.CoilConfig(rmp.ctrl)
    load() = begin
        sets = isempty(preloaded_coil_sets) ? ForcingTerms.load_coil_sets(cfg, n; equil=ffs.equil) : preloaded_coil_sets
        (sets, ForcingTerms._wire_samples(sets))
    end
    coil_sets, wires = cache === nothing ? load() : get!(load, cache, (rmp, n))
    return map(B -> rmp.scale .* B, ForcingTerms.coil_field_harmonic(coil_sets, ffs.equil, cfg, n, R, Z; wires))
end

_coil_field(::ForceFreeStatesResult, ::ForcingTerms.RMPSpectrum, args...; kwargs...) =
    throw(ArgumentError("a spectrum forcing has no coil geometry for the coil part"))

function _coil_field(ffs::ForceFreeStatesResult, rmp::ForcingTerms.RMPFieldSum, n::Int, R, Z;
    preloaded_coil_sets::Vector{CoilSet}=CoilSet[], cache::Union{Nothing,IdDict{Any,Any}}=nothing)
    pcs = length(rmp.terms) == 1 ? preloaded_coil_sets : CoilSet[]
    return reduce((a, b) -> map(+, a, b), (_coil_field(ffs, t, n, R, Z; preloaded_coil_sets=pcs, cache) for t in rmp.terms))
end

# Whether every source of the forcing has coil geometry, so the coil part exists
_has_coils(rmp::ForcingTerms.RMPSource) = rmp.ctrl.forcing_data_format == "coil"
_has_coils(rmp::ForcingTerms.RMPFieldSum) = all(_has_coils, rmp.terms)
_has_coils(::Union{Nothing,ForcingTerms.RMPSpectrum}) = false

# (R, Z) of the equilibrium map at (ψ, θ)
function _rz(equil, psi, theta)
    rf, η = sqrt(equil.rzphi_rsquared((psi, theta))), 2π * (theta + equil.rzphi_offset((psi, theta)))
    return equil.ro + rf * cos(η), equil.zo + rf * sin(η)
end

# x(√ψ, θ) of the equilibrium map and its Jacobian (∂R/∂ρ, ∂Z/∂ρ, ∂R/∂θ, ∂Z/∂θ), ρ = √ψ
function _rz_jacobian(equil, ρ, θ)
    p = (ρ^2, θ)
    g = Equilibrium.rzphi_primitives(equil, p...)
    rf, η = sqrt(g.r2), 2π * (θ + g.deta)
    c, s = cos(η), sin(η)
    v11 = equil.rzphi_rsquared(p; deriv=DerivOp(1, 0)) / (2rf)
    v12 = equil.rzphi_offset(p; deriv=DerivOp(1, 0)) * 2π * rf
    v21, v22 = g.r2_y / (2rf), (1 + g.deta_y) * 2π * rf
    return (equil.ro + rf * c, equil.zo + rf * s), (2ρ * (c * v11 - s * v12), 2ρ * (s * v11 + c * v12), c * v21 - s * v22, s * v21 + c * v22)
end

_flux_seeds(pe::PerturbedEquilibriumState) =
    map(((ρ, θ),) -> (ρ, θ, _rz(pe.response.ffs.equil, ρ^2, θ)...), Iterators.product(range(0.02, sqrt(pe.psi_grid[end]), 64), (0:127) ./ 128))

"""
    _flux_coordinates(pe, R, Z; seeds=_flux_seeds(pe)) -> (; psi, theta, residual)

(ψ, θ) of points `(R, Z)` inside the plasma by damped Newton in (√ψ, θ) on the equilibrium map, seeded at the nearest
node of a (√ψ, θ) table; `residual` is |x(ψ, θ) − (R, Z)| in m. A point outside the map stops on its edge.
"""
function _flux_coordinates(pe::PerturbedEquilibriumState, R, Z; seeds=_flux_seeds(pe))
    equil = pe.response.ffs.equil
    rho_max = sqrt(pe.psi_grid[end])
    psi, theta, residual = (zeros(length(R)) for _ in 1:3)
    Threads.@threads for k in eachindex(R)
        ρ, θ = argmin(s -> (s[3] - R[k])^2 + (s[4] - Z[k])^2, seeds)[1:2]
        f = hypot((_rz(equil, ρ^2, θ) .- (R[k], Z[k]))...)
        for _ in 1:60
            f < 1e-13 && break
            x, (xρ, zρ, xθ, zθ) = _rz_jacobian(equil, ρ, θ)
            dx, dz = x[1] - R[k], x[2] - Z[k]
            det = xρ * zθ - xθ * zρ
            abs(det) < 1e-30 && break
            dρ, dθ = (dx * zθ - dz * xθ) / det, (dz * xρ - dx * zρ) / det
            # one step length for both components (clipping them apart turns the step), kept in ρ ∈ [1e-7, ρ_max],
            # halved until the residual drops
            λ = min(1.0, 0.1 / max(abs(dρ), abs(dθ)))
            ρ - λ * dρ < 1e-7 && (λ = (ρ - 1e-7) / dρ)
            ρ - λ * dρ > rho_max && (λ = (ρ - rho_max) / dρ)
            fλ = Inf
            while λ > 1e-6
                fλ = hypot((_rz(equil, (ρ - λ * dρ)^2, mod(θ - λ * dθ, 1)) .- (R[k], Z[k]))...)
                fλ < f && break
                λ /= 2
            end
            fλ < f || break                     # stalled on the map's edge: a point outside it
            ρ, θ, f = ρ - λ * dρ, θ - λ * dθ, fλ
        end
        psi[k], theta[k], residual[k] = ρ^2, mod(θ, 1), f
    end
    # Newton lands within ~1e-12 m; points inside ψ < psi_grid[1] are clamped to psi_grid[1] in _interior_fields,
    # so only misses outside the core (clamped onto the outer edge S_p) are warned.
    tol = 1e-6 * maximum(s -> hypot(s[3] - equil.ro, s[4] - equil.zo), seeds[end, :])
    off = [residual[k] for k in eachindex(residual) if residual[k] > tol && psi[k] > pe.psi_grid[1]]
    !isempty(off) && @warn "$(length(off)) plasma-region points lie off the equilibrium map by up to $(maximum(off)) m" maxlog = 1
    return (; psi, theta, residual)
end

"""
    _interior_fields(pe, coords, ns) -> Vector{(; B_R, B_Z, B_φ)}

Toroidal modes `ns` of the perturbed field `pe.b_modes` at the flux coordinates `coords` of `_flux_coordinates`:
b^ψ, unregularized b^θ and b_ζ, linear in ψ between the `pe.psi_grid` nodes, mapped to (R, Z, ϕ) with e^{inν}
(ϕ = 2πζ + ν; Fortran `gpout_xbrzphi`).
"""
function _interior_fields(pe::PerturbedEquilibriumState, coords, ns)
    ffs, psi_grid, bm = pe.response.ffs, pe.psi_grid, pe.b_modes
    (; equil, mpert, mlow) = ffs
    npts, nn = length(coords.psi), length(ns)
    out = [(; B_R=zeros(ComplexF64, npts), B_Z=zeros(ComplexF64, npts), B_φ=zeros(ComplexF64, npts)) for _ in 1:nn]
    Threads.@threads for k in eachindex(coords.psi)
        # Clamp ψ to psi_grid[1] so the equilibrium metric stays in its spline domain and matched to the clamped b_modes
        p = (max(coords.psi[k], psi_grid[1]), coords.theta[k])
        i = clamp(searchsortedlast(psi_grid, p[1]), 1, length(psi_grid) - 1)
        w = clamp((p[1] - psi_grid[i]) / (psi_grid[i+1] - psi_grid[i]), 0, 1)
        w1 = 1 - w
        g = Equilibrium.rzphi_primitives(equil, p...)
        (; rfac, r, jac) = Equilibrium.metric_from_primitives(equil.ro, p[2], g)
        η = 2π * (p[2] + g.deta)
        cη, sη = cos(η), sin(η)
        v11 = equil.rzphi_rsquared(p; deriv=DerivOp(1, 0)) / (2rfac)
        v12 = equil.rzphi_offset(p; deriv=DerivOp(1, 0)) * 2π * rfac
        v21 = g.r2_y / (2rfac)
        v22 = (1 + g.deta_y) * 2π * rfac
        cψR, cψZ = (cη * v11 - sη * v12) / jac, (sη * v11 + cη * v12) / jac
        cθR, cθZ = (cη * v21 - sη * v22) / jac, (sη * v21 + cη * v22) / jac
        inv2πr = 1 / (2π * r)
        ν = equil.rzphi_nu(p)
        e0 = cis(2π * mlow * p[2])
        e_step = cis(2π * p[2])
        for i_n in 1:nn
            blk_off = (i_n - 1) * mpert
            bwp = bwt = bvz = zero(ComplexF64)
            e = e0
            @inbounds for j in 1:mpert
                c = blk_off + j
                bwp += (w1 * bm.psi[i, c] + w * bm.psi[i+1, c]) * e
                bwt += (w1 * bm.theta[i, c] + w * bm.theta[i+1, c]) * e
                bvz += (w1 * bm.cova_zeta[i, c] + w * bm.cova_zeta[i+1, c]) * e
                e *= e_step
            end
            phase = cis(ns[i_n] * ν)
            out[i_n].B_R[k] = phase * (cψR * bwp + cθR * bwt)
            out[i_n].B_Z[k] = phase * (cψZ * bwp + cθZ * bwt)
            out[i_n].B_φ[k] = phase * bvz * inv2πr
        end
    end
    return out
end

# HDF5

const _FIELD_PARTS = (:plasma, :coil, :total, :equilibrium)

"""
    save_to_hdf5(target, δB::PerturbedField; grid, points=nothing, parts, resonant=nothing)

Write the harmonics of `parts` (default `plasma`, and `coil`, `total` with coil forcing; `equilibrium` on request) on the `grid` (a [`field_grid`](@ref)) and at the
`points` ([`field_points`](@ref)) to `PerturbedFields/`, the plasma part's operators and flux to rebuild it
([`read_perturbed_field`](@ref)), and the `resonant` fields under `PerturbedFields/Singular`.
"""
function save_to_hdf5(parent::Union{HDF5.File,HDF5.Group}, δB::PerturbedField; grid::FieldTargets, points=nothing,
    parts=δB.coil === nothing ? [:plasma] : [:plasma, :coil, :total], resonant=nothing)
    parts = Symbol.(collect(parts))
    isempty(parts) && throw(ArgumentError("parts is empty"))
    for p in parts
        p in _FIELD_PARTS || throw(ArgumentError("unknown part :$p (known: $(join(_FIELD_PARTS, ", ")))"))
        p === :coil && δB.coil === nothing && throw(ArgumentError("the coil part needs coil forcing"))
    end
    grid.axes === nothing && throw(ArgumentError("grid must be a field_grid"))
    nR, nZ = length.(grid.axes)
    ng, np = nR * nZ, points === nothing ? 0 : length(points.R)
    R, Z = vcat(grid.R, points === nothing ? Float64[] : points.R), vcat(grid.Z, points === nothing ? Float64[] : points.Z)
    surface_source = _surface_source(δB.plasma)

    haskey(parent, "PerturbedFields") && HDF5.delete_object(parent, "PerturbedFields")
    g = create_group(parent, "PerturbedFields")
    g["n"], g["helicity"], g["mtheta"] = δB.plasma.n_modes, δB.plasma.helicity, δB.plasma.mtheta
    g["R"], g["Z"], g["flux"] = grid.axes[1], grid.axes[2], surface_source.flux[]
    pts = np > 0 ? create_group(g, "Points") : nothing
    if np > 0
        pts["R"], pts["Z"] = points.R, points.Z
    end
    cache = IdDict()
    for p in parts
        H = harmonics(getfield(δB, p), R, Z; cache)
        if !haskey(g, "region")
            g["region"] = reshape(H.region[1:ng], nR, nZ)
            np > 0 && (pts["region"] = H.region[(ng+1):end])
        end
        grp = uppercasefirst(String(p))
        gp, pp = create_group(g, grp), np > 0 ? create_group(pts, grp) : nothing
        for (name, X) in (("B_R", H.B_R), ("B_Z", H.B_Z), ("B_phi", H.B_ϕ))
            X = p === :equilibrium ? real.(X[:, 1]) : X
            gp[name] = p === :equilibrium ? reshape(X[1:ng], nR, nZ) : reshape(X[1:ng, :], nR, nZ, :)
            np > 0 && (pp[name] = p === :equilibrium ? X[(ng+1):end] : X[(ng+1):end, :])
        end
    end

    o = create_group(g, "Operator")
    ops = surface_source.ops[]
    o["n"] = [only(op.n_modes) for op in ops]
    o["plasma_R"], o["plasma_Z"] = ops[1].plasma.x, ops[1].plasma.z
    o["flux_basis"], o["chi_ext"] = stack(op.flux_basis for op in ops), stack(op.chi_ext for op in ops)

    if resonant !== nothing
        s = create_group(g, "Singular")
        for key in (:row, :m, :n, :psi, :current)
            s[String(key)] = [getfield(f.label, key) for f in resonant]
        end
        s["flux"] = stack(_surface_source(f).flux[][:, 1] for f in resonant)
        H = [harmonics(f, R, Z; cache) for f in resonant]
        sp = np > 0 ? create_group(s, "Points") : nothing
        for (name, k) in (("B_R", :B_R), ("B_Z", :B_Z), ("B_phi", :B_ϕ))
            X = stack(getfield(h, k)[:, 1] for h in H)
            s[name] = reshape(X[1:ng, :], nR, nZ, :)
            np > 0 && (sp[name] = X[(ng+1):end, :])
        end
    end

    Utilities.HDF5Annotations.annotate!(parent, PERTURBED_FIELDS_H5_ANNOTATIONS)
    Utilities.amend_inputs!(parent, "PerturbedFields", "mtheta" => δB.plasma.mtheta, "parts" => String.(parts), "nR" => nR, "nZ" => nZ,
        "R_range" => [first(grid.axes[1]), last(grid.axes[1])], "Z_range" => [first(grid.axes[2]), last(grid.axes[2])],
        "singular_surfaces" => resonant !== nothing)
    np > 0 && Utilities.amend_inputs!(parent, "PerturbedFields", "points_file" => "PerturbedFields/Points")
    return g
end

"""
    read_perturbed_field(target) -> MagneticField

The `plasma` part saved in `PerturbedFields/` of `target` (a file path, open file or group), rebuilt from its operators and
flux to evaluate at new points without rerunning. The coil field and the field inside the plasma need the run.
"""
read_perturbed_field(filename::AbstractString) = h5open(read_perturbed_field, filename, "r")

function read_perturbed_field(parent::Union{HDF5.File,HDF5.Group})
    g = parent["PerturbedFields"]
    o = g["Operator"]
    plasma = Vacuum.PlasmaGeometry(read(o["plasma_R"]), read(o["plasma_Z"]))
    n_modes, flux_basis, chi_ext = read(o["n"]), read(o["flux_basis"]), read(o["chi_ext"])
    ops = [Vacuum.VacuumFieldOperator([n], 1, plasma, flux_basis[:, :, i], chi_ext[:, :, i], zeros(ComplexF64, 0, 0)) for (i, n) in enumerate(n_modes)]
    flux = read(g["flux"])
    source = _SurfaceSource(_Lazy{Vector{Vacuum.VacuumFieldOperator}}(() -> ops), _Lazy{Matrix{ComplexF64}}(() -> flux), false)
    return MagneticField(Tuple{_FieldSource,Symbol}[(source, :all)], plasma, read(g["helicity"]), n_modes, read(g["mtheta"]), (; part=:plasma))
end

const _GRID = (dims=("R", "Z", "n"), attach=(1 => "PerturbedFields/R", 2 => "PerturbedFields/Z"))
const _FRAME = "∝ exp(i(mθ − nϕ)) on ϕ = 0, ϕ = −helicity·φ_machine"
const _PERTURBED_PARTS = ("plasma", "coil", "total")
const PERTURBED_FIELDS_H5_ANNOTATIONS = vcat(
    [
        "PerturbedFields/n" => (; long_name="toroidal mode number of each field", units="1", dims=("n",)),
        "PerturbedFields/helicity" => (; long_name="helicity bt_sign·ip_sign, the internal angle ϕ = −helicity·φ_machine", units="1"),
        "PerturbedFields/mtheta" => (; long_name="poloidal points of the vacuum solve behind the fields", units="1"),
        "PerturbedFields/R" => (; long_name="major radius of the grid columns", units="m", scale="R"),
        "PerturbedFields/Z" => (; long_name="height of the grid rows", units="m", scale="Z"),
        "PerturbedFields/region" => (; long_name="0 inside the control surface, 1 outside", units="1", dims=("R", "Z"),
            attach=(1 => "PerturbedFields/R", 2 => "PerturbedFields/Z")),
        "PerturbedFields/flux" => (; long_name="control-surface normal-flux harmonics Φ_m of the plasma part, in the basis of Operator/", units="Wb", dims=("m", "n")),
        "PerturbedFields/Points/R" => (; long_name="major radius of each point", units="m", dims=("point",)),
        "PerturbedFields/Points/Z" => (; long_name="height of each point", units="m", dims=("point",)),
        "PerturbedFields/Points/region" => (; long_name="0 inside the control surface, 1 outside", units="1", dims=("point",)),
        "PerturbedFields/Operator/n" => (; long_name="toroidal mode number of each operator", units="1", dims=("n",)),
        "PerturbedFields/Operator/plasma_R" => (; long_name="R of the vacuum solve's plasma-boundary nodes (uniform in θ)", units="m", dims=("theta",)),
        "PerturbedFields/Operator/plasma_Z" => (; long_name="Z of the vacuum solve's plasma-boundary nodes", units="m", dims=("theta",)),
        "PerturbedFields/Operator/flux_basis" => (; long_name="b̃ = R|∂_θx|B·n̂ at the plasma nodes per unit flux harmonic Φ_m", units="1", dims=("theta", "m", "n")),
        "PerturbedFields/Operator/chi_ext" => (; long_name="surface potential χ at the plasma nodes per unit flux harmonic Φ_m", units="1/m", dims=("theta", "m", "n")),
        "PerturbedFields/Singular/row" => (; long_name="singular-coupling row of each resonant field", units="1", dims=("row",)),
        "PerturbedFields/Singular/m" => (; long_name="resonant poloidal mode number of each row", units="1", dims=("row",)),
        "PerturbedFields/Singular/n" => (; long_name="toroidal mode number of each row", units="1", dims=("row",)),
        "PerturbedFields/Singular/psi" => (; long_name="normalized flux ψ_s of each row's surface", units="1", dims=("row",)),
        "PerturbedFields/Singular/current" => (; long_name="resonant surface current of each row", units="A", dims=("row",)),
        "PerturbedFields/Singular/flux" => (; long_name="normal-flux harmonics Φ_m of each row's sheet on ψ_s", units="Wb", dims=("m", "row"))
    ],
    [
        "PerturbedFields/Singular/$c" => (; long_name="field $c of each row's resonant current sheet (outside and inside ψ_s), $_FRAME, n of the row",
            units="T", dims=("R", "Z", "row"), _GRID.attach) for c in ("B_R", "B_Z", "B_phi")
    ],
    [
        "PerturbedFields/Singular/Points/$c" => (; long_name="field $c of each row's resonant current sheet at each point", units="T", dims=("point", "row"))
        for c in ("B_R", "B_Z", "B_phi")
    ],
    [
        "PerturbedFields/$(uppercasefirst(p))/$c" => (; long_name="$p field $c, $_FRAME; B_phi along ϕ", units="T", _GRID...) for p in _PERTURBED_PARTS
        for c in ("B_R", "B_Z", "B_phi")
    ],
    [
        "PerturbedFields/Points/$(uppercasefirst(p))/$c" => (; long_name="$p field $c at each point", units="T", dims=("point", "n")) for p in _PERTURBED_PARTS
        for c in ("B_R", "B_Z", "B_phi")
    ],
    [
        "PerturbedFields/Equilibrium/$c" => (; long_name="equilibrium field $c (n = 0); B_phi along ϕ = −helicity·φ_machine", units="T",
            dims=("R", "Z"), _GRID.attach) for c in ("B_R", "B_Z", "B_phi")
    ],
    ["PerturbedFields/Points/Equilibrium/$c" => (; long_name="equilibrium field $c at each point", units="T", dims=("point",))
     for c in ("B_R", "B_Z", "B_phi")])
