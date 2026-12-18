import ..Utilities: save_to_hdf5
import ..Utilities.HDF5Annotations: ensure_group, replace_group!, write_fields!

"""
    Output

HDF5 output for KineticForces results.
All results accumulate in KineticForcesState during computation,
then write to gpec.h5 in a single pass.
"""

"""
    save_to_hdf5(h5file::Union{HDF5.File,HDF5.Group}, state::KineticForcesState; dVdpsi_spline=nothing,
                   species_label=nothing)

Write KineticForces results to the "KineticForces" group in gpec.h5.

# Arguments

  - `h5file::Union{HDF5.File,HDF5.Group}`: Open HDF5 file handle
  - `state::KineticForcesState`: Accumulated computation results
  - `dVdpsi_spline`: Optional dV/dψ_N profile interpolant; when given, dV/dψ_N is
    written at the quadrature points so the torque density dT/dV = (dT/dψ)/(dV/dψ)
    is directly available
  - `species_label`: `nothing` writes the run total to `KineticForces/<method>/`; a label
    (e.g. `"ion_z1_m2"`, `"electron"`) writes one species' contribution to
    `KineticForces/PerSpecies/<label>/<method>/`. A multi-species run calls this once per
    species and once for the summed total, so the group is opened-or-created each time.
"""
function save_to_hdf5(h5file::Union{HDF5.File,HDF5.Group}, state::KineticForcesState; dVdpsi_spline=nothing,
    species_label::Union{Nothing,AbstractString}=nothing)
    root = ensure_group(h5file, "KineticForces")
    g = root
    if species_label !== nothing
        per = if haskey(root, "PerSpecies")
            root["PerSpecies"]
        else
            p = create_group(root, "PerSpecies")
            attributes(p)["long_name"] = "per-species NTV contributions; their sum is the KineticForces total"
            p
        end
        g = replace_group!(per, species_label)
    end

    # Method groups actually written here, so the metadata pass annotates the method level
    # and never mistakes the PerSpecies container for a method token.
    method_names = String[]

    for (method_name, result) in state.method_results
        mg = replace_group!(g, method_name)
        push!(method_names, method_name)
        mg["n"] = result.nn
        # Torque and kinetic energy are the two real physical quantities packed into the
        # complex T (Re = T_φ, Im = 2n·δW_k); total_energy stores δW_k = Im(T)/(2n).
        mg["total_torque"] = real(result.total_torque)
        mg["total_energy"] = result.total_energy
        mg["psi_nsteps"] = result.psi_nsteps

        # ψ-quadrature panel boundaries and located kinetic-resonance surfaces (first n)
        if !isempty(result.panel_psis)
            mg["panel_psi"] = result.panel_psis
        end
        if !isempty(result.resonance_psis)
            mg["resonance_psi"] = result.resonance_psis
        end

        # Per-ψ complex torque profiles from quadrature evaluation points:
        # dT/dψ integrand values and cumulative T(ψ) via trapezoidal integration.
        if !isempty(result.psi_grid)
            mg["psi"] = result.psi_grid
            mg["dTdpsi"] = result.dtdpsi
            mg["T"] = result.t_cumulative
            if !isempty(result.dtdpsi_ell)
                mg["ell"] = result.ell
                mg["dTdpsi_ell"] = result.dtdpsi_ell
            end
            if dVdpsi_spline !== nothing
                mg["dVdpsi"] = [dVdpsi_spline(p) for p in result.psi_grid]
            end
            isempty(result.lost_fraction) || (mg["lost_fraction"] = result.lost_fraction)
            isempty(result.core_fraction) || (mg["core_fraction"] = result.core_fraction)
            if !isempty(result.exterior_psi_max)
                mg["exterior_fraction"] = result.exterior_fraction
                mg["exterior_psi_max"] = result.exterior_psi_max
                mg["wall_strikes"] = result.wall_strikes
            end
        end
    end

    # Write the six drift-kinetic coefficient matrices if present
    for (method_name, mat) in state.kinetic_matrices
        method_g = if haskey(g, method_name)
            g[method_name]
        else
            push!(method_names, method_name)
            create_group(g, method_name)
        end
        mat_g = create_group(method_g, "KineticMatrices")
        for (letter, k) in _KINETIC_MATRIX_LETTERS
            mat_g[letter] = mat[:, :, k]
        end
    end

    # Metadata pass: method tokens are data-driven, so annotate each method group.
    for method_name in method_names
        Utilities.HDF5Annotations.annotate!(g[method_name], KF_METHOD_H5_ANNOTATIONS)
    end
end

# Storage slice → Logan 2015 matrix letter (Eqs 7.30-7.35); see BounceAveraging.jl
# for the Hermitian/full packing details.
const _KINETIC_MATRIX_LETTERS = (("A", 1), ("B", 2), ("C", 3), ("D", 4), ("E", 5), ("H", 6))

# Metadata table per KineticForces/<method>/ group (paths relative to the method group).
# The NTV torque and kinetic energy follow Logan et al. (2013); the six drift-kinetic
# coefficient matrices are Logan 2015 Eqs 7.30-7.35, stored in the energy (δW)
# normalization (torque integrand divided by 2in).
const KF_METHOD_H5_ANNOTATIONS = [
    "n" => (; long_name="toroidal mode number n of this torque calculation"),
    "total_torque" => (; long_name="total NTV toroidal torque T_φ", units="N*m"),
    "total_energy" => (; long_name="total perturbed kinetic energy δW_k = Im(T)/(2n)", units="J"),
    "psi_nsteps" => (; long_name="number of ψ_N quadrature evaluations"),
    "panel_psi" => (; long_name="ψ_N panel boundaries of the radial quadrature"),
    "resonance_psi" => (; long_name="ψ_N of located kinetic-resonance surfaces"),
    "psi" => (; long_name="normalized poloidal flux ψ_N at quadrature evaluation points", scale="psi"),
    "dTdpsi" => (; long_name="complex torque density dT/dψ_N = dT_φ/dψ_N + 2i·n·dδW_k/dψ_N; divide by dVdpsi for dT/dV", units="N*m", dims=("psi",), attach=(1 => "psi",)),
    "T" => (; long_name="cumulative complex torque T(ψ_N) = T_φ + 2i·n·δW_k (trapezoidal)", units="N*m", dims=("psi",), attach=(1 => "psi",)),
    "ell" => (; long_name="bounce harmonic ℓ ∈ -nl:nl of the per-harmonic torque density", scale="ell"),
    "dTdpsi_ell" => (;
        long_name="complex torque density dT/dψ_N resolved by bounce harmonic ℓ; summing over ℓ reproduces dTdpsi",
        units="N*m",
        dims=("psi", "ell"),
        attach=(1 => "psi", 2 => "ell")
    ),
    "lost_fraction" => (; long_name="share of the launch phase space on lost orbits (forb only)", dims=("psi",), attach=(1 => "psi",)),
    "core_fraction" => (;
        long_name="share of the launch phase space on closed orbits entering psi below the response's first surface, where the perturbation is extended as r^|m| (forb only)",
        dims=("psi",),
        attach=(1 => "psi",)
    ),
    "exterior_fraction" => (;
        long_name="shares of the launch phase space whose lost orbits, followed in (R, Z) past the control surface, return to close, strike the wall, or leave the psi grid (columns in that order; forb with a wall only; the returning orbits are driven when the run has a free-boundary response)",
        dims=("psi", "outcome"),
        attach=(1 => "psi",)
    ),
    "exterior_psi_max" => (; long_name="largest ψ_N reached by a returning exterior orbit (forb with a wall only)", dims=("psi",), attach=(1 => "psi",)),
    "wall_strikes" => (;
        long_name="sampled wall strikes: ψ_N of launch, R, Z of the strike, and its share of that surface's launch phase space (forb with a wall only)",
        dims=("strike", "column")
    ),
    "dVdpsi" => (; long_name="flux-surface volume derivative dV/dψ_N at quadrature points", units="m^3", dims=("psi",), attach=(1 => "psi",)),
    "KineticMatrices/A" => (; long_name="Logan 2015 drift-kinetic coefficient matrix A = W_Z†W_Z (energy normalization)", dims=("mode_row", "mode_col")),
    "KineticMatrices/B" => (; long_name="Logan 2015 drift-kinetic coefficient matrix B = W_Z†W_X (energy normalization)", dims=("mode_row", "mode_col")),
    "KineticMatrices/C" => (; long_name="Logan 2015 drift-kinetic coefficient matrix C = W_Z†W_Y (energy normalization)", dims=("mode_row", "mode_col")),
    "KineticMatrices/D" => (; long_name="Logan 2015 drift-kinetic coefficient matrix D = W_X†W_X (energy normalization)", dims=("mode_row", "mode_col")),
    "KineticMatrices/E" => (; long_name="Logan 2015 drift-kinetic coefficient matrix E = W_X†W_Y (energy normalization)", dims=("mode_row", "mode_col")),
    "KineticMatrices/H" => (; long_name="Logan 2015 drift-kinetic coefficient matrix H = W_Y†W_Y (energy normalization)", dims=("mode_row", "mode_col"))
]

"""
    save_to_hdf5(target, kf::KineticForcesResult)

Write the kinetic torque under `KineticForces/`: the total by method, each species' contribution under
`PerSpecies/<label>/`, and the `Validity` diagnostics.
"""
function save_to_hdf5(h5file::Union{HDF5.File,HDF5.Group}, kf::KineticForcesResult)
    ffs = kf.pe.response.ffs
    dVdpsi_spline = ffs.equil.profiles.dVdpsi_spline
    for (label, state) in kf.species
        save_to_hdf5(h5file, state; dVdpsi_spline, species_label=label)
    end
    save_to_hdf5(h5file, kf.total; dVdpsi_spline)
    ForceFreeStates.write_kinetic_validity!(h5file, kf.control, ffs)
    Utilities.record_inputs!(h5file, kf)
    return nothing
end

# A force-balance run whose kinetic source is the KineticForces model records that model's validity diagnostics.
function ForceFreeStates.write_kinetic_validity!(h5file::Union{HDF5.File,HDF5.Group}, ctrl::KineticForcesControl,
    ffs::ForceFreeStates.ForceFreeStatesResult)
    equil = ffs.equil
    profiles = ntv_profiles(ctrl, equil)
    write_validity!(h5file, ctrl, ntv_species(ctrl, equil), profiles, equil, Float64[sng.psifac for sng in ffs.surfaces])
    ctrl.orbit_diagnostic && write_orbits!(h5file, ctrl, profiles, equil)
    return nothing
end

"""
    write_validity!(h5file, kf_ctrl, species, kinetic_profiles, equil, rationals=Float64[])

Write `KineticForces/Validity`: the drift-kinetic validity diagnostics (orbit-width scales, local
geometry, profile gradient lengths, the near-axis boundary and its applied envelope, and the
`is_valid` flag). Diagnostic only — nothing outside the near-axis envelope is suppressed, so the
far edge and steep-gradient regions are flagged rather than zeroed.
"""
function write_validity!(h5file::Union{HDF5.File,HDF5.Group}, kf_ctrl::KineticForcesControl, species,
    kinetic_profiles, equil, rationals::Vector{Float64}=Float64[])
    kinetic_profiles === nothing && return nothing
    # One species sets all three of psi_c, envelope and is_valid: the widest-orbit species when a
    # resolved set is available, else the equilibrium's main ion.
    vp =
        species === nothing ?
        kinetic_validity_profiles(kinetic_profiles, equil; zi=main_ion(equil)[1], mi=main_ion(equil)[2], electron=kf_ctrl.electron) :
        kinetic_validity_profiles(species, equil)
    psi_c = axis_validity_boundary(kf_ctrl, species, kinetic_profiles, equil, rationals)
    root = ensure_group(h5file, "KineticForces")
    haskey(root, "Validity") && return nothing
    g = create_group(root, "Validity")
    g["psi"] = vp.psi
    g["rho_i"] = vp.rho_i
    g["rho_banana"] = vp.rho_banana
    g["rho_theta"] = vp.rho_theta
    g["w_potato"] = vp.w_potato
    g["r_minor"] = vp.r_minor
    g["L_p"] = vp.L_p
    g["L_q"] = vp.L_q
    g["d_separatrix"] = vp.d_separatrix
    g["psi_c"] = psi_c
    g["envelope"] = psi_c > 0 ? kinetic_axis_validity_envelope.(vp.psi, psi_c) : ones(length(vp.psi))
    g["is_valid"] = Int8.(vp.is_valid)
    Utilities.HDF5Annotations.annotate!(g, KF_VALIDITY_H5_ANNOTATIONS)
    return nothing
end

# Metadata table for KineticForces/Validity/ (paths relative to the group). It lives here, not in
# HDF5Schema, because this group is written after the main writer's annotation pass has run.
const KF_VALIDITY_H5_ANNOTATIONS = [
    "psi" => (; long_name="normalized poloidal flux ψ_N of the kinetic validity profiles", scale="psi"),
    "rho_i" => (; long_name="thermal ion gyroradius √(2mT)/(Z·e·B₀)", units="m", dims=("psi",), attach=(1 => "psi",)),
    "rho_banana" => (; long_name="thermal banana orbit width q·ρ_i/√ε", units="m", dims=("psi",), attach=(1 => "psi",)),
    "rho_theta" => (; long_name="thermal poloidal gyroradius q·ρ_i/ε", units="m", dims=("psi",), attach=(1 => "psi",)),
    "w_potato" => (; long_name="potato orbit width (q²ρ_i²R₀)^(1/3)", units="m", dims=("psi",), attach=(1 => "psi",)),
    "r_minor" => (; long_name="surface-average minor radius ⟨r⟩", units="m", dims=("psi",), attach=(1 => "psi",)),
    "L_p" => (; long_name="pressure gradient scale length |p|/|dp/dr|", units="m", dims=("psi",), attach=(1 => "psi",)),
    "L_q" => (; long_name="safety-factor gradient scale length |q|/|dq/dr|", units="m", dims=("psi",), attach=(1 => "psi",)),
    "d_separatrix" => (; long_name="distance to the separatrix ⟨r⟩(1) − ⟨r⟩(ψ)", units="m", dims=("psi",), attach=(1 => "psi",)),
    "psi_c" => (; long_name="near-axis kinetic validity boundary: outermost ψ_N where a thermal orbit width reaches ⟨r⟩", units="1"),
    "envelope" =>
        (; long_name="near-axis suppression envelope applied to the calculated kinetic terms (1 = unsuppressed)", units="1", dims=("psi",), attach=(1 => "psi",)),
    "is_valid" => (;
        long_name="1 where every zero-orbit-width ordering holds: max orbit width < ⟨r⟩, ρ_banana < L_p and L_q, max orbit width < d_separatrix",
        units="1",
        dims=("psi",),
        attach=(1 => "psi",)
    )
]
