"""
    compute_coil_sensitivities(coil_sets, rc, equil, cfg, ctrl=ErrorFieldsControl(); psi, b_t0, verbose=false) -> CoilSensitivities

Linearize the control-surface spectrum of every coil set in `coil_sets` with respect to its six
placement degrees of freedom, by central differences of the Biot-Savart spectrum on the surface
`psi` (the solve's integration limit, `ffs.psilim`) sampled once per toroidal mode of `rc`.
The nominal spectrum is evaluated too. Tilt taps rotate about the pivot named by
`ctrl.rotation_center`, in degrees. The taps are rigid motions when the lowest toroidal mode n of `rc` is 1;
for n ≥ 2 a set that winds around the machine axis (a coil, or a ring of arcs), whose rigid motion drives harmonic n only at
second order, is displaced in the n-fold shapes about the axis instead (see [`CoilSensitivities`](@ref)); `b_t0` is the axis toroidal field (tesla) for the δ
normalization. Errors on a set carrying no current.

Spectra are on `rc`'s (m, n) ordering, conformed with [`rootarea_field`](@ref), so
[`coupling_overlap`](@ref) applies directly.
"""
function compute_coil_sensitivities(
    coil_sets::Vector{CoilSet},
    rc::ResonantCoupling,
    equil::Equilibrium.PlasmaEquilibrium,
    cfg::CoilConfig,
    ctrl::ErrorFieldsControl=ErrorFieldsControl();
    psi::Float64,
    b_t0::Float64,
    verbose::Bool=false
)
    isempty(coil_sets) && throw(ArgumentError("compute_coil_sensitivities: no coil sets given"))
    ctrl.rotation_center in ("conductor", "set") ||
        throw(ArgumentError("rotation_center must be \"conductor\" or \"set\" (got \"$(ctrl.rotation_center)\")"))
    (ctrl.fd_step_shift_m > 0 && ctrl.fd_step_tilt_deg > 0) ||
        throw(ArgumentError("finite-difference steps must be positive (got $(ctrl.fd_step_shift_m) m, $(ctrl.fd_step_tilt_deg) deg)"))
    b_t0 > 0 || throw(ArgumentError("b_t0 must be a positive field magnitude (got $b_t0)"))
    for cs in coil_sets
        all(iszero, cs.currents) &&
            throw(ArgumentError("coil set \"$(cs.name)\" carries no current; its spectrum and sensitivities would vanish identically"))
    end

    N = length(rc.m_modes)
    nset = length(coil_sets)
    n_low = minimum(rc.n_modes)
    harmonic = [n_low >= 2 && _winds_around_axis(cs) ? n_low : 1 for cs in coil_sets]
    grids = forcing_grids(rc, equil, cfg; psi)
    spectrum(cs::CoilSet) = applied_spectrum(cs, rc, grids)

    nominal = zeros(ComplexF64, N, nset)
    shift = zeros(ComplexF64, N, 3, nset)
    tilt = zeros(ComplexF64, N, 3, nset)
    shift_resid = zeros(3, nset)
    tilt_resid = zeros(3, nset)
    h_shift = ctrl.fd_step_shift_m
    h_tilt = ctrl.fd_step_tilt_deg

    for (j, cs) in enumerate(coil_sets)
        t_start = time()
        b0 = spectrum(cs)
        nominal[:, j] = b0
        pivot = ctrl.rotation_center == "set" ? _set_center(cs) : nothing

        first_norm = zeros(3, 2)
        second_norm = zeros(3, 2)
        for axis in 1:3, (kind, h, out) in ((:shift, h_shift, shift), (:tilt, h_tilt, tilt))
            plus = spectrum(_displaced(cs, kind, axis, h, pivot, harmonic[j]))
            minus = spectrum(_displaced(cs, kind, axis, -h, pivot, harmonic[j]))
            out[:, axis, j] = (plus .- minus) ./ (2h)
            col = kind === :shift ? 1 : 2
            first_norm[axis, col] = norm(plus .- minus)
            second_norm[axis, col] = norm(plus .+ minus .- 2 .* b0)
        end

        # Curvature relative to the set's largest linear response, so a tap vanishing by symmetry is not judged against itself.
        scale = maximum(first_norm)
        resid = scale > 0 ? second_norm ./ scale : zeros(3, 2)
        shift_resid[:, j] = resid[:, 1]
        tilt_resid[:, j] = resid[:, 2]

        worst = maximum(resid)
        worst > 1e-2 &&
            @warn "Coil set \"$(cs.name)\": finite-difference curvature $(@sprintf("%.2e", worst)) of the first difference; reduce fd_step_shift_m / fd_step_tilt_deg"
        verbose &&
            @info "  $(cs.name): |b̃| = $(@sprintf("%.3e", norm(b0))) T, " *
                  "max |∂b̃/∂x| = $(@sprintf("%.3e", maximum(norm, eachslice(shift[:, :, j]; dims=2)))) T/m, " *
                  "max |∂b̃/∂θ| = $(@sprintf("%.3e", maximum(norm, eachslice(tilt[:, :, j]; dims=2)))) T/deg, curvature $(@sprintf("%.1e", worst)) ($(@sprintf("%.2f", time() - t_start)) s)"
    end

    return CoilSensitivities(
        [cs.name for cs in coil_sets], copy(rc.m_modes), copy(rc.n_modes), b_t0,
        nominal, shift, tilt, shift_resid, tilt_resid,
        [maximum(abs, cs.currents) for cs in coil_sets], [cs.nw for cs in coil_sets],
        [ForcingTerms.nominal_major_radius(cs) for cs in coil_sets], harmonic, trues(nset)
    )
end

"""
    with_fixed_sources(sens::CoilSensitivities, sources) -> CoilSensitivities

`sens` with one fixed column appended per `name => b̃` pair of `sources`: a source that cannot be displaced (a magnetic
material, a ThinCurr or file source), whose root-area-weighted field `b̃` on `sens`'s mode ordering enters the error
field as designed, with zero sensitivities.
"""
function with_fixed_sources(sens::CoilSensitivities, sources)
    isempty(sources) && return sens
    names = String[String(first(s)) for s in sources]
    clash = intersect(names, sens.coil_names)
    isempty(clash) || throw(ArgumentError("fixed sources share names with coil sets: $(join(clash, ", "))"))
    allunique(names) || throw(ArgumentError("fixed source names must be unique, got $(join(names, ", "))"))
    N, nfix = length(sens.m_modes), length(sources)
    b = reduce(hcat, [ComplexF64.(last(s)) for s in sources])
    size(b, 1) == N || throw(DimensionMismatch("a fixed source's spectrum has $(size(b, 1)) entries; the sensitivities carry $N"))
    nan = fill(NaN, nfix)
    return CoilSensitivities([sens.coil_names; names], sens.m_modes, sens.n_modes, sens.b_t0, hcat(sens.field_as_designed, b),
        cat(sens.shift_sensitivity_per_m, zeros(ComplexF64, N, 3, nfix); dims=3), cat(sens.tilt_sensitivity_per_deg, zeros(ComplexF64, N, 3, nfix); dims=3),
        hcat(sens.shift_linearity_residual, zeros(3, nfix)), hcat(sens.tilt_linearity_residual, zeros(3, nfix)),
        [sens.peak_current; nan], [sens.winding_multiplier; nan], [sens.major_radius_m; nan], [sens.distortion_harmonic; zeros(Int, nfix)], [sens.movable; falses(nfix)])
end

"""
    compute_coil_sensitivities(ctx::ResonantDriveContext, coil_sets, ctrl=ErrorFieldsControl(); verbose=false) -> CoilSensitivities

Sweep `coil_sets` against an already-assembled [`ResonantDriveContext`](@ref), reusing its boundary grids.
Equivalent to the five-argument method and the way to apply a grid or ψ-window override.
"""
function compute_coil_sensitivities(ctx::ResonantDriveContext, coil_sets::Vector{CoilSet}, ctrl::ErrorFieldsControl=ErrorFieldsControl(); verbose::Bool=false)
    return compute_coil_sensitivities(coil_sets, ctx.rc, ctx.equil, ctx.cfg, ctrl; psi=ctx.psilim, b_t0=ctx.b_t0, verbose)
end

"""
    _displaced(cs, kind, axis, h, pivot, harmonic=1) -> CoilSet

The coil set displaced by `h` along one degree of freedom: `kind = :shift` moves every conductor by
`h` metres along `axis` (x, y, z); `kind = :tilt` rotates every conductor by `h` degrees about `axis`.
With `harmonic = 1` the motion is rigid (`apply_transforms` with `n_tilt = 0` for the shift, `n_tilt = 1`
for the tilt), about `pivot` or each conductor's own arc-length centre when `pivot === nothing`. With
`harmonic = n ≥ 2` the x and y shifts and tilts are the n-fold shapes `apply_transforms` gives for
`n_tilt = n`, centred on the machine axis (at the pivot's height, or each conductor's) so that φ is the
machine's toroidal angle; the z shift and z tilt stay rigid.
"""
function _displaced(cs::CoilSet, kind::Symbol, axis::Int, h::Real, pivot, harmonic::Int=1)
    per_conductor = fill(Float64(h), cs.ncoil)
    component(a) = a == axis ? per_conductor : Float64[]
    nom(i) = pivot === nothing ? Float64[] : fill(pivot[i], cs.ncoil)
    centre =
        harmonic == 1 ? (; rotation_center_x=nom(1), rotation_center_y=nom(2), rotation_center_z=nom(3)) :
        (; rotation_center_x=zeros(cs.ncoil), rotation_center_y=zeros(cs.ncoil), rotation_center_z=nom(3))
    if kind === :shift
        cfg =
            harmonic == 1 ? CoilSetConfig(; shiftx=component(1), shifty=component(2), shiftz=component(3)) :
            CoilSetConfig(; shiftx=component(1), shifty=component(2), shiftz=component(3), centre...)
        return apply_transforms(cs, cfg; n_tilt=harmonic == 1 ? 0 : harmonic)
    end
    cfg = CoilSetConfig(; tiltx=component(1), tilty=component(2), tiltz=component(3), centre..., tilt_in_meters=false)
    return apply_transforms(cs, cfg; n_tilt=harmonic)
end

"""
    _winds_around_axis(cs) -> Bool

Whether the conductors of `cs` together wind around the machine axis (net toroidal angle swept by the first strand of every
conductor of at least π): a hoop, a tilted hoop or a ring built of arcs, whose rigid motion drives harmonic n ≥ 2 only at
second order. Window panes and other loops beside the axis sweep none.
"""
function _winds_around_axis(cs::CoilSet)
    swept = 0.0
    for j in 1:cs.ncoil, l in 1:(cs.nsec-1)
        swept += rem2pi(atan(cs.y[j, 1, l+1], cs.x[j, 1, l+1]) - atan(cs.y[j, 1, l], cs.x[j, 1, l]), RoundNearest)
    end
    return abs(swept) >= π
end

"""
    _set_center(cs::CoilSet) -> (x0, y0, z0)

Arc-length-weighted centre of the whole coil set, over every conductor and strand: the pivot of
a rigid tilt of a multi-filament winding pack.
"""
function _set_center(cs::CoilSet)
    total = 0.0
    cx = cy = cz = 0.0
    for j in 1:cs.ncoil, k in 1:cs.s, l in 1:(cs.nsec-1)
        dl = hypot(cs.x[j, k, l+1] - cs.x[j, k, l], cs.y[j, k, l+1] - cs.y[j, k, l], cs.z[j, k, l+1] - cs.z[j, k, l])
        cx += dl * (cs.x[j, k, l] + cs.x[j, k, l+1]) / 2
        cy += dl * (cs.y[j, k, l] + cs.y[j, k, l+1]) / 2
        cz += dl * (cs.z[j, k, l] + cs.z[j, k, l+1]) / 2
        total += dl
    end
    total > 0 || return (0.0, 0.0, 0.0)
    return (cx / total, cy / total, cz / total)
end

"""
    sensitivity_table(sens::CoilSensitivities, dom::DominantCoupling; mode=1) -> SensitivityTable
    sensitivity_table(h5path; psi_low=CORE_PSI_LOW, psi_high=CORE_PSI_HIGH, mode=1) -> SensitivityTable

Project a coil linearization onto singular mode `mode` of `dom` and normalize by the axis
toroidal field: `δ = dot(V[:, mode], b̃) / B_T0` for the nominal spectrum and each derivative,
the dimensionless overlap and its sensitivities per coil set. The window and mode are analysis
choices, so re-evaluate freely on the same `sens`; the file form rebuilds the coupling from
`gpec.h5`, windows it to `psi_low ≤ ψ_N ≤ psi_high`, and reads the stored linearization.
"""
function sensitivity_table(sens::CoilSensitivities, dom::DominantCoupling; mode::Int=1)
    1 <= mode <= length(dom.singular_values) ||
        throw(ArgumentError("mode $mode is outside the $(length(dom.singular_values)) singular modes of the decomposition"))
    size(dom.right_singular_vectors, 1) == length(sens.m_modes) ||
        throw(DimensionMismatch("the decomposition acts on $(size(dom.right_singular_vectors, 1)) modes but the sensitivities carry $(length(sens.m_modes))"))
    PerturbedEquilibrium.check_mode_basis(dom, sens.m_modes, sens.n_modes, "sensitivity_table")
    v = dom.right_singular_vectors[:, mode]
    project(b̃) = dot(v, b̃) / sens.b_t0
    nset = length(sens.coil_names)

    delta_as_designed = [project(view(sens.field_as_designed, :, j)) for j in 1:nset]
    shift = [project(view(sens.shift_sensitivity_per_m, :, a, j)) for a in 1:3, j in 1:nset]
    tilt = [project(view(sens.tilt_sensitivity_per_deg, :, a, j)) for a in 1:3, j in 1:nset]
    inplane_rms(S) = [sqrt((abs2(S[1, j]) + abs2(S[2, j])) / 2) for j in 1:nset]
    cancelling(S) = [cancelling_offset(delta_as_designed[j], S[1, j], S[2, j])[i] for i in 1:2, j in 1:nset]

    per_deg = inplane_rms(tilt)
    # A tilt of one degree sweeps the rim through r·π/180 metres, the form mechanical tolerances take.
    mm_per_deg = [sens.major_radius_m[j] * pi / 180 * 1000 for j in 1:nset]
    per_mm_rim = [mm_per_deg[j] > 0 ? per_deg[j] / mm_per_deg[j] : 0.0 for j in 1:nset]

    return SensitivityTable(copy(sens.coil_names), mode, delta_as_designed, shift, tilt,
        1e-3 .* inplane_rms(shift), per_deg, per_mm_rim, cancelling(shift), cancelling(tilt), copy(sens.distortion_harmonic))
end

function sensitivity_table(h5path::AbstractString; psi_low::Real=PerturbedEquilibrium.CORE_PSI_LOW, psi_high::Real=PerturbedEquilibrium.CORE_PSI_HIGH, mode::Int=1)
    rc = ResonantCoupling(h5path)
    dom = dominant_coupling(rc; psi_low, psi_high)
    return sensitivity_table(CoilSensitivities(h5path), dom; mode)
end

"""
    without_coils(table::SensitivityTable, names) -> SensitivityTable

The table with the named coil sets (e.g. correction arrays) dropped, leaving the error-field
sources the Monte Carlo, worst case and scans use. Every name must be in the table.
"""
function without_coils(table::SensitivityTable, names)
    names = String[String(n) for n in names]
    unknown = setdiff(names, table.coil_names)
    isempty(unknown) || throw(ArgumentError("coil sets to exclude not among the run's coil sets ($(join(table.coil_names, ", "))): $(join(unknown, ", "))"))
    keep = [i for (i, n) in enumerate(table.coil_names) if !(n in names)]
    return SensitivityTable(table.coil_names[keep], table.mode, table.delta_as_designed[keep], table.shift_sensitivity_per_m[:, keep], table.tilt_sensitivity_per_deg[:, keep],
        table.abs_delta_shift_per_mm[keep], table.abs_delta_tilt_per_deg[keep], table.abs_delta_rim_per_mm[keep], table.cancelling_shift_m[:, keep],
        table.cancelling_tilt_deg[:, keep], table.distortion_harmonic[keep])
end

"""
    excluded_coil_names(ef_raw::AbstractDict) -> Vector{String}
    excluded_coil_names(h5path::AbstractString) -> Vector{String}

The coil sets a run leaves out of its error field: `[ErrorFields] exclude_coils` together with
the correction arrays in `[ErrorFields.NTV] efc_coils`, read from the parsed `[ErrorFields]`
section of a deck or from the deck recorded in a run file (none when the file carries no deck).
"""
function excluded_coil_names(ef_raw::AbstractDict)
    listed = vcat(get(ef_raw, "exclude_coils", String[]), get(get(ef_raw, "NTV", Dict{String,Any}()), "efc_coils", String[]))
    return unique(String[String(n) for n in listed])
end
function excluded_coil_names(h5path::AbstractString)
    return Utilities.hdf5_open(h5path, "r") do f
        haskey(f, "Input/gpec_toml_raw") || return String[]
        excluded_coil_names(get(TOML.parse(read(f["Input/gpec_toml_raw"])), "ErrorFields", Dict{String,Any}()))
    end
end

"""
    cancelling_offset(δ_as_designed, S_x, S_y) -> (Δx, Δy)

The real in-plane displacement that cancels a coil set's nominal overlap to linear order,
`S_x·Δx + S_y·Δy = −δ_as_designed`, as the least-squares solution of the 2×2 real system on the
real and imaginary parts. For an axisymmetric hoop (`S_y = −i·S_x`) the solution is
`conj(−δ_as_designed / S_x)`; dropping the conjugate mirrors the offset about the x axis. A degenerate
pair returns the minimum-norm solution.
"""
function cancelling_offset(δ_as_designed::Number, S_x::Number, S_y::Number)
    A = [real(S_x) real(S_y); imag(S_x) imag(S_y)]
    Δ = pinv(A) * [-real(δ_as_designed), -imag(δ_as_designed)]
    return (Δ[1], Δ[2])
end
