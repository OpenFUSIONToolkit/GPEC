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
