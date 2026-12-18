"""
    read_imas(config::EquilibriumConfig, dd) -> InverseRunInput or DirectRunInput

Load an equilibrium from the active time slice `dd.equilibrium.time_slice[]` of an IMAS data dictionary.

  - With an inverse flux-surface grid (the `profiles_2d` entry with `grid_type.index == 23`,
    `inverse_rhopolnorm_polar`, as TokaMaker writes the content of its i-file) and `config.imas_use_inverse`,
    the equilibrium is formed from those surfaces by the inverse solver. A rectangular flux map
    (`grid_type.index == 1`) present as well is kept with it, in a [`CombinedIngest`](@ref), for the field
    outside the plasma (the equilibrium's `flux_map`).
  - Otherwise the equilibrium is formed from the rectangular flux map by the direct solver.

Poloidal flux is converted from the IMAS COCOS convention (set by `config.imas_cocos`) to the internal COCOS 2
convention:

  - `imas_cocos = 11` (default, IMAS standard): divide ψ by 2π
  - `imas_cocos = 2` (GPEC internal): no conversion

## Arguments

  - `config`: `EquilibriumConfig` with `eq_type = "imas"`, `imas_cocos` and `imas_use_inverse` set.

  - `dd`: populated `IMASdd.dd` whose active time slice holds:

      + `global_quantities.psi_axis` and `global_quantities.ip`; `global_quantities.psi_boundary` for a rectangular
        map alone; `global_quantities.magnetic_axis` for an inverse grid
      + `profiles_1d.psi`, `profiles_1d.f`, `profiles_1d.pressure`, `profiles_1d.q`; with an inverse grid, on its
        surfaces and with `profiles_1d.psi_norm`
      + an inverse `profiles_2d` entry: `grid.dim1` = √ψ_N, `grid.dim2` the polar angle θ (clockwise in the
        poloidal plane, as the Data Dictionary orients it), and `r`, `z` of each surface point
      + and/or a rectangular `profiles_2d` entry: `grid.dim1` (R), `grid.dim2` (Z) and `psi`

With an inverse grid, ψ_N is `profiles_1d.psi_norm`, normalized to the LCFS as the Data Dictionary defines it (the
separatrix when diverted), so a boundary written inside the LCFS (TokaMaker's `lcfs_pad`) sits below ψ_N = 1 and
`psihigh` is clamped to it, as for an i-file with its ψ bounds; the rectangular map kept with it is normalized to
the same flux. `boundary.psi_norm` is not used: it is normalized to the separatrix, which is not the LCFS when
limited. A rectangular map alone is normalized to `psi_boundary`, as a g-file to its boundary flux.
"""
function read_imas(config::EquilibriumConfig, dd)
    @info "Processing IMAS equilibrium at global_time = $(dd.global_time) s"
    eqt = dd.equilibrium.time_slice[]
    inverse = _imas_profiles_2d(eqt, 23)
    rectangular = _imas_profiles_2d(eqt, 1)
    if inverse !== nothing && config.imas_use_inverse
        input = _read_imas_inverse(config, eqt, inverse)
        if rectangular !== nothing
            _, psi_lcfs = _imas_lcfs_flux(config, eqt)
            input.ingest = CombinedIngest(input.ingest, _imas_direct_ingest(config, eqt, rectangular, psi_lcfs))
        end
        return input
    end
    rectangular === nothing && error(
        "read_imas: no rectangular profiles_2d (grid_type.index = 1)" *
        (inverse === nothing ? " or inverse profiles_2d (grid_type.index = 23) found." : " found, and imas_use_inverse = false.")
    )
    psi_boundary = eqt.global_quantities.psi_boundary * _imas_cocos_factor(config)
    return build_direct_from_ingest(config, _imas_direct_ingest(config, eqt, rectangular, psi_boundary))
end

"""
    _imas_direct_ingest(config, eqt, prof2d, psi_edge) -> DirectIngest

The rectangular flux map `prof2d` and the 1D profiles of the time slice `eqt`, with ψ_N normalized to the flux
`psi_edge` (internal convention): `psi_boundary` for a map alone, the LCFS flux when kept with an inverse grid.
"""
function _imas_direct_ingest(config::EquilibriumConfig, eqt, prof2d, psi_edge)
    cocos_factor = _imas_cocos_factor(config)
    psi_axis = eqt.global_quantities.psi_axis * cocos_factor
    psio = _imas_psio("read_imas", psi_axis, psi_edge)
    bt_sign, ip_sign = _imas_signs(eqt)

    psi_norm_grid = (eqt.profiles_1d.psi .* cocos_factor .- psi_axis) ./ (psi_edge - psi_axis)
    @assert all(diff(psi_norm_grid) .> 0) "read_imas: profiles_1d.psi must increase strictly from psi_axis to psi_boundary"
    @assert 0 <= psi_norm_grid[1] && psi_norm_grid[end] <= 1 + 1e-12 "read_imas: profiles_1d.psi must lie between psi_axis and psi_boundary"
    # GPEC uses |F| = R·|Bt|; the sign is kept in bt_sign
    sq_fs = hcat(abs.(eqt.profiles_1d.f), max.(eqt.profiles_1d.pressure .* mu0, 0.0), eqt.profiles_1d.q, sqrt.(psi_norm_grid))

    # 2D ψ(R,Z) map, shifted so it is 0 at psi_edge and psio at the axis
    r_grid, z_grid = collect(prof2d.grid.dim1), collect(prof2d.grid.dim2)
    psi_proc = (psi_edge .- prof2d.psi .* cocos_factor) .* sign(psi_edge - psi_axis)
    rmin, rmax = extrema(r_grid)
    zmin, zmax = extrema(z_grid)

    @info "IMAS rectangular flux map read:" *
          "\n    psio = $(round(psio; sigdigits=5)) Wb" *
          "\n    1D profile points: $(length(psi_norm_grid))" *
          "\n    2D grid: nR = $(length(r_grid)), nZ = $(length(z_grid))" *
          "\n    R ∈ [$(round(rmin; sigdigits=4)), $(round(rmax; sigdigits=4))] m" *
          "\n    Z ∈ [$(round(zmin; sigdigits=4)), $(round(zmax; sigdigits=4))] m"
    return DirectIngest(collect(psi_norm_grid), sq_fs, r_grid, z_grid, Matrix(psi_proc), rmin, rmax, zmin, zmax, psio, bt_sign, ip_sign)
end

"""
    _read_imas_inverse(config, eqt, prof2d) -> InverseRunInput

The inverse equilibrium of the time slice `eqt` from its inverse `profiles_2d` entry `prof2d` (see [`read_imas`](@ref)):
the angle is reversed to the counter-clockwise order of an i-file and the periodic point appended.
"""
function _read_imas_inverse(config::EquilibriumConfig, eqt, prof2d)
    cocos_factor = _imas_cocos_factor(config)
    psi_axis, psi_lcfs = _imas_lcfs_flux(config, eqt)
    psio = _imas_psio("read_imas", psi_axis, psi_lcfs)
    psi_1d = eqt.profiles_1d.psi .* cocos_factor
    psi_norm_1d = eqt.profiles_1d.psi_norm

    xs = prof2d.grid.dim1 .^ 2
    theta = prof2d.grid.dim2
    R_in, Z_in = prof2d.r, prof2d.z
    size(R_in) == size(Z_in) == (length(xs), length(theta)) ||
        error("read_imas: inverse profiles_2d r and z must have the shape (length(dim1), length(dim2)) of the grid")
    # The 1D profiles must be on the same surfaces, with psi_norm consistent with psi
    (length(psi_norm_1d) == length(xs) && maximum(abs.(psi_norm_1d .- xs)) < 1e-8 &&
     maximum(abs.((psi_1d .- psi_axis) ./ (psi_lcfs - psi_axis) .- psi_norm_1d)) < 1e-8) ||
        error("read_imas: profiles_1d psi and psi_norm must be on the inverse-grid surfaces (grid.dim1 = √ψ_N)")
    @assert all(diff(xs) .> 0) && 0 <= xs[1] && xs[end] <= 1 "read_imas: inverse grid.dim1 must increase within [0, 1]"

    bt_sign, ip_sign = _imas_signs(eqt)
    sq_fs = hcat(abs.(eqt.profiles_1d.f), max.(eqt.profiles_1d.pressure .* mu0, 0.0), eqt.profiles_1d.q, sqrt.(xs))
    sq_in = cubic_interp(xs, Series(sq_fs); extrap=ExtendExtrap())

    # Counter-clockwise angle in turns from +R, ascending, with the periodic point appended
    ys = mod.(-theta ./ (2π), 1.0)
    order = sortperm(ys)
    rz_in_ys = vcat(ys[order], ys[order[1]] + 1.0)
    R_data = hcat(R_in[:, order], R_in[:, order[1]])
    Z_data = hcat(Z_in[:, order], Z_in[:, order[1]])
    ro = eqt.global_quantities.magnetic_axis.r
    zo = eqt.global_quantities.magnetic_axis.z

    opts2d = (bc=(CubicFit(), PeriodicBC()), extrap=(ExtendExtrap(), WrapExtrap()))
    rz_in_R = cubic_interp((xs, rz_in_ys), R_data; opts2d...)
    rz_in_Z = cubic_interp((xs, rz_in_ys), Z_data; opts2d...)

    @info "IMAS inverse flux-surface grid read:" *
          "\n    psio = $(round(psio; sigdigits=5)) Wb" *
          "\n    surfaces: $(length(xs)), ψ_N ∈ [$(round(xs[1]; sigdigits=4)), $(round(xs[end]; sigdigits=6))]" *
          "\n    poloidal points: $(length(theta))"

    ingest = InverseIngest(xs, sq_fs, xs, rz_in_ys, R_data, Z_data, ro, zo, psio, bt_sign, ip_sign)
    return InverseRunInput(config, sq_in, xs, rz_in_ys, rz_in_R, rz_in_Z, ro, zo, psio, bt_sign, ip_sign, ingest)
end

# Axis and LCFS flux (internal convention), the LCFS from the outermost profiles_1d surface and its psi_norm
function _imas_lcfs_flux(config::EquilibriumConfig, eqt)
    cocos_factor = _imas_cocos_factor(config)
    psi_axis = eqt.global_quantities.psi_axis * cocos_factor
    psi_1d = eqt.profiles_1d.psi .* cocos_factor
    psi_norm_1d = eqt.profiles_1d.psi_norm
    length(psi_norm_1d) == length(psi_1d) && !isempty(psi_1d) && psi_norm_1d[end] > 0 ||
        error("read_imas: profiles_1d.psi_norm (normalized to the LCFS) must be given on the profiles_1d.psi surfaces")
    return psi_axis, psi_axis + (psi_1d[end] - psi_axis) / psi_norm_1d[end]
end

# The profiles_2d entry of the time slice with grid_type.index `index`, or nothing
function _imas_profiles_2d(eqt, index::Int)
    i = findfirst(p -> getproperty(p.grid_type, :index, 0) == index, eqt.profiles_2d)
    return i === nothing ? nothing : eqt.profiles_2d[i]
end

# ψ_IMAS = 2π × ψ_internal for COCOS 11 (the IMAS standard); COCOS 2 is the internal convention
function _imas_cocos_factor(config::EquilibriumConfig)
    config.imas_cocos == 11 && return 1.0 / (2π)
    config.imas_cocos == 2 && return 1.0
    return error("read_imas: unsupported imas_cocos = $(config.imas_cocos). Use 2 or 11.")
end

function _imas_psio(caller, psi_axis, psi_edge)
    psio = abs(psi_edge - psi_axis)
    psio < 1e-10 && error("$caller: |psi_axis - psi_boundary| = $psio is too small. Check that dd.equilibrium is properly populated.")
    return psio
end

# Toroidal-field sign from the boundary F and plasma-current sign (missing or zero → +1); getproperty with a
# default because reading an absent ip throws
function _imas_signs(eqt)
    f_1d = eqt.profiles_1d.f
    bt_sign = isempty(f_1d) ? 1 : Int(sign(f_1d[end]))
    ip_imas = getproperty(eqt.global_quantities, :ip, 0.0)
    return (bt_sign == 0 ? 1 : bt_sign), (ip_imas == 0 ? 1 : Int(sign(ip_imas)))
end

"""
    read_imas_kinetic(config::EquilibriumConfig, dd, helicity::Int) -> Union{KineticProfileData,Nothing}

The kinetic profiles of the active `dd.core_profiles.profiles_1d[]`, on the ψ_N of the equilibrium [`read_imas`](@ref)
forms from the same `dd`, or `nothing` when the dd has none. The deck's composition keys (`ion_species`,
`impurity_charge`, ...) override what the dd gives.

  - Densities are thermal: `density_thermal`, else `density - density_fast`, else `density`.
  - The main ions are the hydrogenic `ion`s (`element[1].z_n == 1`): `n_i` is their density, `T_i` their
    density-weighted temperature (else `t_i_average`), `omega_tor` the first one's `rotation_frequency_tor`. Several
    main ions are given as named densities `n_<label>`.
  - The impurity is the densest other `ion`, with charge `z_ion` (else `element[1].z_n`) and mass `element[1].a`.
  - `omega_E` is the E × B rotation `rotation_frequency_tor_sonic`, taken as rad/s along the machine φ (no 2π,
    as JETTO writes it) and turned to the direction of ζ (× -`helicity`), as `omega_tor`. JETTO stores the
    mechanical rotation there, which omits the diamagnetic and poloidal-flow parts of ω_E.
"""
function read_imas_kinetic(config::EquilibriumConfig, dd, helicity::Int)
    isempty(dd.core_profiles.profiles_1d) && return nothing
    p1 = dd.core_profiles.profiles_1d[]
    psi_n = _imas_kinetic_psi_n(config, dd, p1)
    psi_n === nothing && return nothing
    field(x, name) = (v = getproperty(x, name, Float64[]); isempty(v) ? nothing : collect(Float64, v))

    ions = collect(p1.ion)
    is_main(ion) = isempty(ion.element) ? false : round(Int, getproperty(ion.element[1], :z_n, 0.0)) == 1
    main = filter(ion -> is_main(ion) && _imas_thermal_density(ion) !== nothing, ions)
    n_main = [_imas_thermal_density(ion) for ion in main]
    n_i = isempty(main) ? nothing : sum(n_main)
    T_main = [field(ion, :temperature) for ion in main]
    T_i = !isempty(main) && all(!isnothing, T_main) ? sum(n .* T for (n, T) in zip(n_main, T_main)) ./ n_i : field(p1, :t_i_average)
    omega_tor = isempty(main) ? nothing : field(main[1], :rotation_frequency_tor)

    # Rotation: per radian of ψ, along ζ (positive ζ is the machine φ times -helicity)
    omega_E = field(p1, :rotation_frequency_tor_sonic)
    omega_E === nothing &&
        @warn "IMAS core_profiles has no rotation_frequency_tor_sonic, so omega_E is not set (e_field.radial is not used); " *
              "supply omega_E through a kinetic_file where it is needed"
    omega_E = omega_E === nothing ? nothing : -helicity .* omega_E
    omega_tor = omega_tor === nothing ? nothing : -helicity .* omega_tor

    composition = _imas_composition(ions, main, n_main)
    data = KineticProfileData(; psi=psi_n, n_e=_imas_thermal_density(p1.electrons), T_e=field(p1.electrons, :temperature),
        n_i, T_i, omega_E, omega_tor, zeff=field(p1, :zeff), composition...,
        provenance="IMAS core_profiles at t = $(dd.global_time) s")
    return KineticProfileData(data; kinetic_composition(config)...)
end

# Thermal density of an electron or ion population (nothing when the dd has none)
function _imas_thermal_density(species)
    thermal = getproperty(species, :density_thermal, Float64[])
    isempty(thermal) || return collect(Float64, thermal)
    total = getproperty(species, :density, Float64[])
    isempty(total) && return nothing
    fast = getproperty(species, :density_fast, Float64[])
    return isempty(fast) ? collect(Float64, total) : collect(Float64, total .- fast)
end

# ψ_N of the core_profiles grid, normalized as read_imas normalizes the equilibrium of the same dd
function _imas_kinetic_psi_n(config::EquilibriumConfig, dd, p1)
    eqt = dd.equilibrium.time_slice[]
    psi_axis, psi_edge = if _imas_profiles_2d(eqt, 23) !== nothing && config.imas_use_inverse
        _imas_lcfs_flux(config, eqt)
    else
        cocos_factor = _imas_cocos_factor(config)
        eqt.global_quantities.psi_axis * cocos_factor, eqt.global_quantities.psi_boundary * cocos_factor
    end
    psi = getproperty(p1.grid, :psi, Float64[])
    if isempty(psi)
        # Map rho_tor_norm to ψ through the equilibrium's profiles
        rho = getproperty(p1.grid, :rho_tor_norm, Float64[])
        rho_eq = getproperty(eqt.profiles_1d, :rho_tor_norm, Float64[])
        (isempty(rho) || isempty(rho_eq)) && return nothing
        psi = cubic_interp(collect(Float64, rho_eq), collect(Float64, eqt.profiles_1d.psi); extrap=ExtendExtrap()).(rho)
    end
    return (psi .* _imas_cocos_factor(config) .- psi_axis) ./ (psi_edge - psi_axis)
end

# Main-ion species and impurity of the dd, as KineticProfileData keywords (the defaults where the dd gives none)
function _imas_composition(ions, main, n_main)
    function mass(ion)
        a = getproperty(ion.element[1], :a, 2.0)
        m = round(Int, a)
        abs(a - m) > 0.1 && @warn "IMAS ion $(getproperty(ion, :label, "")) has non-integer mass a = $a (e.g. lumped DT); " *
              "rounding to m = $m. Override via `ion_species` if needed."
        return m
    end
    label(ion, k) = (l = getproperty(ion, :label, ""); isempty(l) ? "ion$k" : l)
    composition = if length(main) == 1
        (; ion_species=[IonSpecies(; z=1, m=mass(main[1]), fraction=1.0)])
    elseif length(main) > 1
        names = ["n_" * label(ion, k) for (k, ion) in enumerate(main)]
        (; ion_species=[IonSpecies(; z=1, m=mass(ion), density=name) for (ion, name) in zip(main, names)],
            species_densities=Dict(zip(names, n_main)))
    else
        (;)
    end
    others = filter(ion -> !isempty(ion.element) && ion ∉ main && _imas_thermal_density(ion) !== nothing, ions)
    isempty(others) && return composition
    impurity = others[argmax([sum(_imas_thermal_density(ion)) for ion in others])]
    z = getproperty(impurity, :z_ion, 0.0)
    z = z > 1 ? z : getproperty(impurity.element[1], :z_n, 0.0)
    return merge(composition, (; impurity_charge=round(Int, z), impurity_mass=mass(impurity)))
end
