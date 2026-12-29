# Metadata tables for the datasets written by save_to_hdf5 (the main gpec.h5
# writer), applied post-write by HDF5Annotations.annotate!. Sub-writers
# (Galerkin, PerturbedEquilibrium, KineticForces, Tearing) keep their tables next to
# their own writers. Paths absent from a given run are skipped automatically.
#
# Conventions (docs/development/hdf5-conventions.md): units are SI strings, "1" for
# dimensionless; ψ always means the normalized poloidal flux ψ_N ∈ [0, 1]; stability
# energies are power-normalized (per unit surface-averaged |ξ|², not joules); `dims`
# lists axis names in Julia (column-major) order, axis 1 first.

# HDF5 names for the EquilibriumParameters fields, and fields not written (duplicates or control flags).
const EQUIL_H5_NAMES = Dict(
    :ro => "R_axis",
    :zo => "Z_axis",
    :b0 => "B_axis",
    :bt0 => "B_T_axis",
    :bwall => "B_T_wall",
    :rmean => "R_mean",
    :amean => "a_mean",
    :aratio => "aspect_ratio",
    :delta1 => "delta_upper",
    :delta2 => "delta_lower",
    :crnt => "I_p",
    :rsep => "R_midplane",
    :rext => "R_extremum",
    :zext => "Z_extremum",
    :q0 => "q_axis",
    :qmin => "q_min",
    :qmax => "q_max",
    :qa => "q_edge",
    :q95 => "q_95",
    :qextrema_psi => "q_extrema_psi",
    :qextrema_q => "q_extrema_q",
    :mextrema => "q_extrema_count",
    :betat => "beta_t",
    :betan => "beta_N",
    :betap1 => "beta_p_1",
    :betap2 => "beta_p_2",
    :betap3 => "beta_p_3",
    :betaj => "beta_j",
    :li1 => "l_i_1",
    :li2 => "l_i_2",
    :li3 => "l_i_3",
    :bt_sign => "B_T_sign",
    :ip_sign => "I_p_sign",
    :psio => "psi_total"
)
const EQUIL_H5_SKIP = Set([:psi0, :psi_axis, :zsep, :verbose, :diagnose_src, :diagnose_maxima])

const MAIN_H5_ANNOTATIONS = [
    # --- Info/ ---
    "Info/git_version" => (; long_name="GPEC git version that produced this file"),
    "Info/mpert" => (; long_name="number of poloidal harmonics per toroidal mode"),
    "Info/mlow" => (; long_name="lowest poloidal mode number m"),
    "Info/mhigh" => (; long_name="highest poloidal mode number m"),
    "Info/npert" => (; long_name="number of toroidal mode numbers"),
    "Info/nlow" => (; long_name="lowest toroidal mode number n"),
    "Info/nhigh" => (; long_name="highest toroidal mode number n"),
    "Info/mn_index" => (; long_name="(m, n) mode numbers for each perturbation index", dims=("mode", "m_or_n")),
    "Info/psilim" => (; long_name="normalized poloidal flux at the integration boundary"),
    "Info/qlim" => (; long_name="safety factor q at the integration boundary"),
    "Info/dqdpsi_lim" => (; long_name="dq/dψ_N at the integration boundary"),
    # --- Equilibrium/ scalars (written per-field when set; superset listed) ---
    "Equilibrium/R_axis" => (; long_name="R-coordinate of the magnetic axis", units="m"),
    "Equilibrium/Z_axis" => (; long_name="Z-coordinate of the magnetic axis", units="m"),
    "Equilibrium/psi_total" => (; long_name="total poloidal flux difference |ψ_axis − ψ_boundary|", units="Wb/rad"),
    "Equilibrium/psihigh_resolved" => (; long_name="normalized poloidal flux at the outermost formed flux surface (requested psihigh clamped to the outermost closed surface)"),
    "Equilibrium/R_midplane" => (; long_name="R of the boundary at the inboard and outboard midplane crossings", units="m"),
    "Equilibrium/R_extremum" => (; long_name="R of the boundary at its upper and lower Z extrema", units="m"),
    "Equilibrium/Z_extremum" => (; long_name="Z of the boundary at its upper and lower Z extrema", units="m"),
    "Equilibrium/B_axis" => (; long_name="total magnetic field strength at the axis", units="T"),
    "Equilibrium/q_axis" => (; long_name="safety factor at the magnetic axis"),
    "Equilibrium/q_min" => (; long_name="minimum safety factor in the plasma"),
    "Equilibrium/q_max" => (; long_name="maximum safety factor in the plasma"),
    "Equilibrium/q_edge" => (; long_name="safety factor at the plasma edge"),
    "Equilibrium/q_95" => (; long_name="safety factor at the 95% flux surface"),
    "Equilibrium/q_extrema_psi" => (; long_name="normalized poloidal flux at q-profile extrema"),
    "Equilibrium/q_extrema_q" => (; long_name="safety factor at q-profile extrema"),
    "Equilibrium/q_extrema_count" => (; long_name="number of extrema in the q-profile"),
    "Equilibrium/R_mean" => (; long_name="mean major radius of the plasma", units="m"),
    "Equilibrium/a_mean" => (; long_name="mean minor radius of the plasma", units="m"),
    "Equilibrium/aspect_ratio" => (; long_name="aspect ratio R0/a"),
    "Equilibrium/kappa" => (; long_name="plasma elongation"),
    "Equilibrium/delta_upper" => (; long_name="upper triangularity"),
    "Equilibrium/delta_lower" => (; long_name="lower triangularity"),
    "Equilibrium/B_T_axis" => (; long_name="vacuum toroidal field F_edge/R_mean at the mean major radius", units="T"),
    "Equilibrium/I_p" => (; long_name="plasma current", units="MA"),
    "Equilibrium/B_T_wall" => (; long_name="poloidal field scale μ₀I_p/(2πa) at the mean minor radius", units="T"),
    "Equilibrium/beta_t" => (; long_name="toroidal beta"),
    "Equilibrium/beta_N" => (; long_name="normalized beta β_N"),
    "Equilibrium/beta_p_1" => (; long_name="poloidal beta (definition 1)"),
    "Equilibrium/beta_p_2" => (; long_name="poloidal beta (definition 2)"),
    "Equilibrium/beta_p_3" => (; long_name="poloidal beta (definition 3)"),
    "Equilibrium/beta_j" => (; long_name="current-weighted beta"),
    "Equilibrium/l_i_1" => (; long_name="internal inductance (definition 1)"),
    "Equilibrium/l_i_2" => (; long_name="internal inductance (definition 2)"),
    "Equilibrium/l_i_3" => (; long_name="internal inductance (definition 3)"),
    "Equilibrium/volume" => (; long_name="plasma volume", units="m^3"),
    "Equilibrium/B_T_sign" => (; long_name="sign of the toroidal field"),
    "Equilibrium/I_p_sign" => (; long_name="sign of the plasma current as stated by the equilibrium file"),
    "Equilibrium/psi_norm" => (; long_name="normalized poloidal flux at the magnetic axis (0 by definition of ψ_N)"),
    "Equilibrium/psi_boundary" => (; long_name="poloidal flux at the plasma boundary in the internal normalized convention (1 by construction, not a Wb/rad datum)"),
    "Equilibrium/psi_boundary_norm" => (; long_name="normalized poloidal flux at the plasma boundary (1 by definition of ψ_N)"),
    "Equilibrium/psi_axis_offset" => (; long_name="offset applied to the axis poloidal flux", units="Wb/rad"),
    "Equilibrium/psi_boundary_offset" => (; long_name="offset applied to the boundary poloidal flux", units="Wb/rad"),
    "Equilibrium/psi_axis_sign" => (; long_name="sign of the axis poloidal flux"),
    "Equilibrium/psi_boundary_sign" => (; long_name="sign of the boundary poloidal flux"),
    "Equilibrium/psi_boundary_zero" => (; long_name="flag: boundary poloidal flux is zero"),
    # --- Equilibrium/Profiles/ (1-D profiles on the ψ_N grid) ---
    "Equilibrium/Profiles/psi" => (; long_name="normalized poloidal flux ψ_N profile grid", scale="psi"),
    "Equilibrium/Profiles/2piF" => (; long_name="2π F with F = R B_φ the toroidal field function", units="T*m", dims=("psi",), attach=(1 => "Equilibrium/Profiles/psi",)),
    "Equilibrium/Profiles/mu0p" => (; long_name="μ0 × plasma pressure", units="T^2", dims=("psi",), attach=(1 => "Equilibrium/Profiles/psi",)),
    "Equilibrium/Profiles/dVdpsi" => (; long_name="flux-surface volume derivative dV/dψ_N", units="m^3", dims=("psi",), attach=(1 => "Equilibrium/Profiles/psi",)),
    "Equilibrium/Profiles/q" => (; long_name="safety factor profile", dims=("psi",), attach=(1 => "Equilibrium/Profiles/psi",)),
    # --- Equilibrium/Geometry/ (2-D flux-coordinate maps on (ψ_N, θ/2π)) ---
    "Equilibrium/Geometry/psi" => (; long_name="normalized poloidal flux ψ_N geometry grid", scale="psi"),
    "Equilibrium/Geometry/theta" => (; long_name="normalized poloidal angle θ/2π geometry grid", scale="theta"),
    "Equilibrium/Geometry/rcoords" =>
        (; long_name="squared minor-radius coordinate r² of the working coordinate map", units="m^2", dims=("psi", "theta"),
            attach=(1 => "Equilibrium/Geometry/psi", 2 => "Equilibrium/Geometry/theta")),
    "Equilibrium/Geometry/offset" =>
        (; long_name="poloidal-angle offset of the working coordinate map (fraction of 2π)", dims=("psi", "theta"),
            attach=(1 => "Equilibrium/Geometry/psi", 2 => "Equilibrium/Geometry/theta")),
    "Equilibrium/Geometry/nu" =>
        (; long_name="toroidal-angle offset ν = φ − 2πζ of the working coordinate map", units="rad", dims=("psi", "theta"),
            attach=(1 => "Equilibrium/Geometry/psi", 2 => "Equilibrium/Geometry/theta")),
    "Equilibrium/Geometry/jac" =>
        (; long_name="Jacobian of the (ψ_N, θ, ζ) working coordinates", units="m^3", dims=("psi", "theta"),
            attach=(1 => "Equilibrium/Geometry/psi", 2 => "Equilibrium/Geometry/theta")),
    # --- LocalStability/ ---
    "LocalStability/psi" => (; long_name="normalized poloidal flux ψ_N of the local-stability profiles", scale="psi"),
    "LocalStability/D_I" => (; long_name="Mercier ideal interchange criterion D_I", dims=("psi",), attach=(1 => "LocalStability/psi",)),
    "LocalStability/D_R" =>
        (; long_name="Glasser-Greene-Johnson resistive interchange criterion D_R", dims=("psi",), attach=(1 => "LocalStability/psi",)),
    "LocalStability/ballooning_Delta_prime" =>
        (; long_name="high-n ballooning Δ' (distinct from the tearing Δ')", dims=("psi",), attach=(1 => "LocalStability/psi",)),
    # Resistive-layer overlap scan (Fitzpatrick, Nucl. Fusion 2025, Sect. 5.9). Its own surface
    # axis: the list includes surfaces extrapolated beyond the integration domain, so it does not
    # align with the SingularSurfaces/ axis.
    "ForceFreeStates/LayerOverlap/psi" =>
        (; long_name="rational-surface location scanned for resistive-layer overlap", scale="surface_overlap"),
    "ForceFreeStates/LayerOverlap/m" =>
        (; long_name="poloidal mode number of each scanned surface", dims=("surface_overlap",), attach=(1 => "ForceFreeStates/LayerOverlap/psi",)),
    "ForceFreeStates/LayerOverlap/n" =>
        (; long_name="toroidal mode number of each scanned surface", dims=("surface_overlap",), attach=(1 => "ForceFreeStates/LayerOverlap/psi",)),
    "ForceFreeStates/LayerOverlap/r_s" =>
        (; long_name="minor radius of each scanned surface in the Fitzpatrick flux label", units="m", dims=("surface_overlap",), attach=(1 => "ForceFreeStates/LayerOverlap/psi",)),
    "ForceFreeStates/LayerOverlap/delta_s_abs" =>
        (; long_name="Riccati resistive layer thickness |δ_s|", units="m", dims=("surface_overlap",), attach=(1 => "ForceFreeStates/LayerOverlap/psi",)),
    "ForceFreeStates/LayerOverlap/width_delta_s" =>
        (; long_name="|δ_s| expressed as a normalized-flux width", dims=("surface_overlap",), attach=(1 => "ForceFreeStates/LayerOverlap/psi",)),
    "ForceFreeStates/LayerOverlap/width_visco" =>
        (; long_name="visco-resistive comparison scale as a normalized-flux width", dims=("surface_overlap",), attach=(1 => "ForceFreeStates/LayerOverlap/psi",)),
    "ForceFreeStates/LayerOverlap/width_dr" =>
        (;
            long_name="diffusive-resistive layer width (Fitzpatrick 2025 Eq. 100) as a normalized-flux width; the channel the criterion uses",
            dims=("surface_overlap",),
            attach=(1 => "ForceFreeStates/LayerOverlap/psi",)
        ),
    "ForceFreeStates/LayerOverlap/extrapolated" =>
        (;
            long_name="1 where the surface was located beyond the equilibrium grid via the separatrix edge q-law",
            dims=("surface_overlap",),
            attach=(1 => "ForceFreeStates/LayerOverlap/psi",)
        ),
    "ForceFreeStates/LayerOverlap/psilim_overlap" =>
        (; long_name="domain limit implied by the first layer overlap, at the last surface with a well-separated inner region (NaN when no overlap was found in range)"),
    "ForceFreeStates/LayerOverlap/first_overlap_index" =>
        (; long_name="index into this group's surface axis of the first surface overlapping its inner neighbour (-1 when none do)"),
    "ForceFreeStates/LayerOverlap/applied" =>
        (; long_name="1 when the overlap bound was handed to sing_lim! as an active cap on qlim (rational_offset_fraction/qhigh may still truncate deeper); 0 when recorded only"),
    "LocalStability/ballooning_psi" =>
        (; long_name="normalized poloidal flux ψ_N of the ballooning α boundary scan", scale="psi_ballooning"),
    "LocalStability/alpha" =>
        (; long_name="experimental normalized pressure gradient α", dims=("psi_ballooning",), attach=(1 => "LocalStability/ballooning_psi",)),
    "LocalStability/alpha_critical" =>
        (; long_name="critical normalized pressure gradient α for first ballooning stability", dims=("psi_ballooning",),
            attach=(1 => "LocalStability/ballooning_psi",)),
    # --- ForceFreeStates/Solutions/ForwardIntegration/ ---
    "ForceFreeStates/Solutions/ForwardIntegration/nstep" => (; long_name="number of saved solution snapshots"),
    "ForceFreeStates/Solutions/ForwardIntegration/nstep_total" => (; long_name="total ODE solver steps taken"),
    "ForceFreeStates/Solutions/ForwardIntegration/psi" => (; long_name="normalized poloidal flux ψ_N at saved solution snapshots", scale="psi"),
    "ForceFreeStates/Solutions/ForwardIntegration/q" =>
        (; long_name="safety factor at saved solution snapshots", dims=("psi",), attach=(1 => "ForceFreeStates/Solutions/ForwardIntegration/psi",)),
    "ForceFreeStates/Solutions/ForwardIntegration/xi_psi" =>
        (;
            long_name="ideal or kinetic solutions ξ^ψ, one per edge mode with unit displacement at the edge; times W_freeboundary_eigenmodes gives the free-boundary eigenmodes",
            dims=("mode", "solution", "psi"),
            attach=(3 => "ForceFreeStates/Solutions/ForwardIntegration/psi",)
        ),
    "ForceFreeStates/Solutions/ForwardIntegration/u2" =>
        (; long_name="conjugate momenta of the unit-edge-displacement solutions ξ^ψ", dims=("mode", "solution", "psi")),
    "ForceFreeStates/Solutions/ForwardIntegration/dxi_psidpsi" =>
        (; long_name="ψ_N derivative of the unit-edge-displacement solutions ξ^ψ", dims=("mode", "solution", "psi")),
    "ForceFreeStates/Solutions/ForwardIntegration/xi_s" =>
        (; long_name="Clebsch surface displacement Ξ_s of the unit-edge-displacement solutions", dims=("mode", "solution", "psi"),
            attach=(3 => "ForceFreeStates/Solutions/ForwardIntegration/psi",)),
    "ForceFreeStates/Solutions/ForwardIntegration/crit" =>
        (; long_name="DCON zero-crossing criterion at saved snapshots", dims=("psi",), attach=(1 => "ForceFreeStates/Solutions/ForwardIntegration/psi",)),
    # --- ForceFreeStates/Solutions/GalerkinIntegration/ (the ideal solution of a Galerkin solve, on its own grid) ---
    "ForceFreeStates/Solutions/GalerkinIntegration/psi" => (; long_name="normalized poloidal flux ψ_N grid of the closed Galerkin solution", scale="psi_gal"),
    "ForceFreeStates/Solutions/GalerkinIntegration/q" =>
        (; long_name="safety factor q on the Galerkin solution grid", dims=("psi",), attach=(1 => "ForceFreeStates/Solutions/GalerkinIntegration/psi",)),
    "ForceFreeStates/Solutions/GalerkinIntegration/xi_psi" =>
        (; long_name="closed axis-to-edge ξ^ψ profiles (ideal closure; identity-at-edge basis)", dims=("mode", "solution", "psi"),
            attach=(3 => "ForceFreeStates/Solutions/GalerkinIntegration/psi",)),
    "ForceFreeStates/Solutions/GalerkinIntegration/u2" =>
        (; long_name="conjugate momenta of the closed ξ^ψ profiles", dims=("mode", "solution", "psi"),
            attach=(3 => "ForceFreeStates/Solutions/GalerkinIntegration/psi",)),
    "ForceFreeStates/Solutions/GalerkinIntegration/dxi_psidpsi" =>
        (; long_name="ψ_N derivative of the closed ξ^ψ profiles", dims=("mode", "solution", "psi"), attach=(3 => "ForceFreeStates/Solutions/GalerkinIntegration/psi",)),
    "ForceFreeStates/Solutions/GalerkinIntegration/xi_s" =>
        (; long_name="surface displacement ξ_s from the outer ideal-MHD relation", dims=("mode", "solution", "psi"),
            attach=(3 => "ForceFreeStates/Solutions/GalerkinIntegration/psi",)),
    # --- ForceFreeStates/Solutions/Match/ (the solution a MatchProblem closes, on the grid of its outer basis) ---
    "ForceFreeStates/Solutions/Match/psi" => (; long_name="normalized poloidal flux ψ_N grid of the matched solution", scale="psi_match"),
    "ForceFreeStates/Solutions/Match/q" =>
        (; long_name="safety factor q on the matched-solution grid", dims=("psi",), attach=(1 => "ForceFreeStates/Solutions/Match/psi",)),
    "ForceFreeStates/Solutions/Match/xi_psi" =>
        (; long_name="closed axis-to-edge ξ^ψ profiles (inner-layer closure; identity-at-edge basis)", dims=("mode", "solution", "psi"),
            attach=(3 => "ForceFreeStates/Solutions/Match/psi",)),
    "ForceFreeStates/Solutions/Match/u2" =>
        (; long_name="conjugate momenta of the closed ξ^ψ profiles", dims=("mode", "solution", "psi"),
            attach=(3 => "ForceFreeStates/Solutions/Match/psi",)),
    "ForceFreeStates/Solutions/Match/dxi_psidpsi" =>
        (; long_name="ψ_N derivative of the closed ξ^ψ profiles", dims=("mode", "solution", "psi"), attach=(3 => "ForceFreeStates/Solutions/Match/psi",)),
    "ForceFreeStates/Solutions/Match/xi_s" =>
        (; long_name="surface displacement ξ_s from the outer ideal-MHD relation", dims=("mode", "solution", "psi"),
            attach=(3 => "ForceFreeStates/Solutions/Match/psi",)),
    # --- ForceFreeStates/EdgeScan/ (power-normalized (W, N) pencil energies) ---
    "ForceFreeStates/EdgeScan/psi" => (; long_name="normalized poloidal flux ψ_N of the edge truncation scan", scale="psi"),
    "ForceFreeStates/EdgeScan/q" => (; long_name="safety factor at scan points", dims=("psi",), attach=(1 => "ForceFreeStates/EdgeScan/psi",)),
    "ForceFreeStates/EdgeScan/total_energy" =>
        (; long_name="power-normalized total energy of the least-stable free-boundary mode (per unit ⟨|ξ|²⟩)", dims=("psi",), attach=(1 => "ForceFreeStates/EdgeScan/psi",)),
    "ForceFreeStates/EdgeScan/plasma_energy" =>
        (; long_name="power-normalized plasma energy of the least-stable mode (per unit ⟨|ξ|²⟩)", dims=("psi",), attach=(1 => "ForceFreeStates/EdgeScan/psi",)),
    "ForceFreeStates/EdgeScan/vacuum_energy" =>
        (; long_name="power-normalized vacuum energy of the least-stable mode (per unit ⟨|ξ|²⟩)", dims=("psi",), attach=(1 => "ForceFreeStates/EdgeScan/psi",)),
    "ForceFreeStates/EdgeScan/vacuum_eigenvalue" =>
        (; long_name="least vacuum eigenvalue of the (W, N) pencil at scan points", dims=("psi",), attach=(1 => "ForceFreeStates/EdgeScan/psi",)),
    # --- SingularSurfaces/ ---
    "SingularSurfaces/rational_count" => (; long_name="number of rational (singular) surfaces in the domain"),
    "SingularSurfaces/rational_psi" => (; long_name="normalized poloidal flux ψ_N of each rational surface", scale="psi_rational"),
    "SingularSurfaces/rational_q" =>
        (; long_name="safety factor q = m/n at each rational surface", dims=("surface",), scale="q_rational", attach=(1 => "SingularSurfaces/rational_psi",)),
    "SingularSurfaces/dqdpsi" =>
        (; long_name="dq/dψ_N at each rational surface", dims=("surface",), attach=(1 => "SingularSurfaces/rational_psi", 1 => "SingularSurfaces/rational_q")),
    "SingularSurfaces/rational_m" => (; long_name="resonant poloidal mode numbers per surface (0-padded)", dims=("surface", "mode")),
    "SingularSurfaces/rational_n" => (; long_name="resonant toroidal mode numbers per surface (0-padded)", dims=("surface", "mode")),
    "SingularSurfaces/D_I" =>
        (; long_name="Mercier D_I evaluated at each rational surface", dims=("surface",), attach=(1 => "SingularSurfaces/rational_psi", 1 => "SingularSurfaces/rational_q")),
    "SingularSurfaces/alpha" =>
        (;
            long_name="Mercier exponent α = √(−D_I) the solve's asymptotic series used at each rational surface (ν = α − 1/2); converges to SingularSurfaces/D_I with the poloidal harmonics retained",
            dims=("surface",), attach=(1 => "SingularSurfaces/rational_psi", 1 => "SingularSurfaces/rational_q")),
    "SingularSurfaces/ca_left" =>
        (;
            long_name="asymptotic large/small-solution coefficients of the solutions ξ^ψ (unit edge displacement) just left of each surface (zero-extent when not computed — ideal crossings only)",
            dims=("mode", "solution", "large_small", "surface")),
    "SingularSurfaces/ca_right" =>
        (;
            long_name="asymptotic large/small-solution coefficients of the solutions ξ^ψ (unit edge displacement) just right of each surface (zero-extent when not computed — ideal crossings only)",
            dims=("mode", "solution", "large_small", "surface")),
    "SingularSurfaces/E" =>
        (; long_name="Glasser-Greene-Johnson coefficient E per surface", dims=("surface",), attach=(1 => "SingularSurfaces/rational_psi", 1 => "SingularSurfaces/rational_q")),
    "SingularSurfaces/F" =>
        (; long_name="Glasser-Greene-Johnson coefficient F per surface", dims=("surface",), attach=(1 => "SingularSurfaces/rational_psi", 1 => "SingularSurfaces/rational_q")),
    "SingularSurfaces/G" =>
        (; long_name="Glasser-Greene-Johnson coefficient G per surface", dims=("surface",), attach=(1 => "SingularSurfaces/rational_psi", 1 => "SingularSurfaces/rational_q")),
    "SingularSurfaces/H" =>
        (; long_name="Glasser-Greene-Johnson coefficient H per surface", dims=("surface",), attach=(1 => "SingularSurfaces/rational_psi", 1 => "SingularSurfaces/rational_q")),
    "SingularSurfaces/K" =>
        (; long_name="Glasser-Greene-Johnson coefficient K per surface", dims=("surface",), attach=(1 => "SingularSurfaces/rational_psi", 1 => "SingularSurfaces/rational_q")),
    "SingularSurfaces/M" =>
        (; long_name="Glasser-Greene-Johnson coefficient M per surface", dims=("surface",), attach=(1 => "SingularSurfaces/rational_psi", 1 => "SingularSurfaces/rational_q")),
    "SingularSurfaces/avg_bsq_over_dpsisq" =>
        (; long_name="flux-surface average ⟨B²/|∇ψ_N|²⟩ per surface", units="T^2*m^2", dims=("surface",),
            attach=(1 => "SingularSurfaces/rational_psi", 1 => "SingularSurfaces/rational_q")),
    "SingularSurfaces/avg_bsq" =>
        (; long_name="flux-surface average ⟨B²⟩ per surface", units="T^2", dims=("surface",), attach=(1 => "SingularSurfaces/rational_psi", 1 => "SingularSurfaces/rational_q")),
    "SingularSurfaces/mu0p" =>
        (; long_name="μ0 × local pressure at each surface", units="T^2", dims=("surface",), attach=(1 => "SingularSurfaces/rational_psi", 1 => "SingularSurfaces/rational_q")),
    "SingularSurfaces/dmu0pdpsi" =>
        (; long_name="μ0 × dp/dψ_N at each surface", units="T^2", dims=("surface",), attach=(1 => "SingularSurfaces/rational_psi", 1 => "SingularSurfaces/rational_q")),
    "SingularSurfaces/dVdpsi" =>
        (; long_name="dV/dψ_N at each surface", units="m^3", dims=("surface",), attach=(1 => "SingularSurfaces/rational_psi", 1 => "SingularSurfaces/rational_q")),
    "SingularSurfaces/Delta_prime_raw_freeboundary" =>
        (; long_name="raw outer-region D' with the vacuum edge, side-major [L_s1, R_s1, ...]", dims=("surface_side_row", "surface_side_col")),
    "SingularSurfaces/Delta_prime_raw_fixedboundary" =>
        (; long_name="raw outer-region D' with a fixed edge (conformal wall on the plasma), side-major [L_s1, R_s1, ...]",
            dims=("surface_side_row", "surface_side_col")),
    "SingularSurfaces/Delta_EF" =>
        (; long_name="error-field response Δ_EF: small-solution coefficient per unit edge displacement (edge mode × surface-side)", dims=("mode", "surface_side")),
    "SingularSurfaces/edge_response" =>
        (; long_name="edge momentum Fξ′+Kξ of the fixed-edge solution with a unit big-solution coefficient on each surface side (edge mode × surface-side)",
            dims=("mode", "surface_side")),
    "SingularSurfaces/Delta_prime_matrix" => (; long_name="free-boundary Δ' matrix (PEST-3 tearing↔tearing block)", dims=("surface_row", "surface_col")),
    "SingularSurfaces/pest3_A" => (; long_name="free-boundary PEST-3 block A' (interchange↔interchange)", dims=("surface_row", "surface_col")),
    "SingularSurfaces/pest3_B" => (; long_name="free-boundary PEST-3 block B' (interchange↔tearing)", dims=("surface_row", "surface_col")),
    "SingularSurfaces/pest3_Gamma" => (; long_name="free-boundary PEST-3 block Γ' (tearing↔interchange)", dims=("surface_row", "surface_col")),
    "SingularSurfaces/Delta_prime_matrix_fixedboundary" =>
        (; long_name="fixed-boundary Δ' matrix (PEST-3 tearing↔tearing block)", dims=("surface_row", "surface_col")),
    "SingularSurfaces/pest3_A_fixedboundary" => (; long_name="fixed-boundary PEST-3 block A' (interchange↔interchange)", dims=("surface_row", "surface_col")),
    "SingularSurfaces/pest3_B_fixedboundary" => (; long_name="fixed-boundary PEST-3 block B' (interchange↔tearing)", dims=("surface_row", "surface_col")),
    "SingularSurfaces/pest3_Gamma_fixedboundary" => (; long_name="fixed-boundary PEST-3 block Γ' (tearing↔interchange)", dims=("surface_row", "surface_col")),
    # --- SingularSurfaces/Kinetic/ ---
    "SingularSurfaces/Kinetic/rational_count" => (; long_name="number of kinetic singular surfaces (det(F̄) near-zeros)"),
    "SingularSurfaces/Kinetic/rational_psi" => (; long_name="normalized poloidal flux ψ_N of kinetic singular surfaces", scale="psi_kinetic_rational"),
    "SingularSurfaces/Kinetic/rational_q" =>
        (; long_name="safety factor at kinetic singular surfaces", dims=("surface",), attach=(1 => "SingularSurfaces/Kinetic/rational_psi",)),
    "SingularSurfaces/Kinetic/dqdpsi" =>
        (; long_name="dq/dψ_N at kinetic singular surfaces", dims=("surface",), attach=(1 => "SingularSurfaces/Kinetic/rational_psi",)),
    "SingularSurfaces/Kinetic/scan_psi" => (; long_name="ψ_N grid of the cond(F̄) scan", scale="psi_scan"),
    "SingularSurfaces/Kinetic/scan_cond" =>
        (; long_name="condition number of F̄ along the scan", dims=("psi_scan",), attach=(1 => "SingularSurfaces/Kinetic/scan_psi",)),
    "SingularSurfaces/Kinetic/scan_threshold" => (; long_name="cond(F̄) threshold used to flag kinetic singular surfaces"),
    # --- ForceFreeStates/FreeBoundaryStability/ (power-normalized (W, N) pencil) ---
    "ForceFreeStates/FreeBoundaryStability/W_freeboundary" => (; long_name="power-normalized free-boundary energy matrix W (per unit ⟨|ξ|²⟩)", dims=("mode_row", "mode_col")),
    "ForceFreeStates/FreeBoundaryStability/W_plasma" => (; long_name="power-normalized plasma energy matrix (per unit ⟨|ξ|²⟩)", dims=("mode_row", "mode_col")),
    "ForceFreeStates/FreeBoundaryStability/W_vacuum" => (; long_name="power-normalized vacuum energy matrix (per unit ⟨|ξ|²⟩)", dims=("mode_row", "mode_col")),
    "ForceFreeStates/FreeBoundaryStability/W_freeboundary_eigenmodes" =>
        (; long_name="generalized eigenvectors of the (W, N) pencil, columns sorted most-unstable first, unit power norm", dims=("mode", "eigenmode")),
    "ForceFreeStates/FreeBoundaryStability/eigenmode_energies" =>
        (; long_name="generalized eigenvalues of the (W, N) pencil: total energy per unit ⟨|ξ|²⟩, coordinate-invariant", dims=("eigenmode",)),
    "ForceFreeStates/FreeBoundaryStability/eigenmode_plasma_energies" => (; long_name="plasma contribution to the power-normalized eigenmode energies", dims=("eigenmode",)),
    "ForceFreeStates/FreeBoundaryStability/eigenmode_vacuum_energies" => (; long_name="vacuum contribution to the power-normalized eigenmode energies", dims=("eigenmode",)),
    "ForceFreeStates/FreeBoundaryStability/vacuum_eigenvalue" => (; long_name="least eigenvalue of the vacuum energy matrix"),
    # --- SurfaceGeometries/ ---
    "SurfaceGeometries/Plasma/x" => (; long_name="Cartesian x of plasma-surface point cloud", units="m"),
    "SurfaceGeometries/Plasma/y" => (; long_name="Cartesian y of plasma-surface point cloud", units="m"),
    "SurfaceGeometries/Plasma/z" => (; long_name="Cartesian z of plasma-surface point cloud", units="m"),
    "SurfaceGeometries/Wall/x" => (; long_name="Cartesian x of wall point cloud", units="m"),
    "SurfaceGeometries/Wall/y" => (; long_name="Cartesian y of wall point cloud", units="m"),
    "SurfaceGeometries/Wall/z" => (; long_name="Cartesian z of wall point cloud", units="m")
]

# Per-stage wall-clock records written by `_write_runtimes!` after every stage has run.
# Stages that did not run leave their path absent and are skipped by `annotate!`.
const RUNTIME_H5_ANNOTATIONS = [
    "Info/Runtimes/equilibrium" => (; long_name="wall-clock time of the Equilibrium construction stage", units="s"),
    "Info/Runtimes/local_stability" => (; long_name="wall-clock time of the LocalStability stage (Mercier, resistive interchange and ballooning scans)", units="s"),
    "Info/Runtimes/force_free_states" => (; long_name="wall-clock time of the ForceFreeStates stability stage", units="s"),
    "Info/Runtimes/match" => (; long_name="wall-clock time of the [Match] inner-layer matching stage", units="s"),
    "Info/Runtimes/tearing" => (; long_name="wall-clock time of the Tearing stage (SLAYER inner-layer solve)", units="s"),
    "Info/Runtimes/perturbed_equilibrium" => (; long_name="wall-clock time of the PerturbedEquilibrium stage", units="s"),
    "Info/Runtimes/perturbed_fields" => (; long_name="wall-clock time of the PerturbedFields stage", units="s"),
    "Info/Runtimes/kinetic_forces" => (; long_name="wall-clock time of the KineticForces (NTV) stage", units="s"),
    "Info/Runtimes/error_fields" => (; long_name="wall-clock time of the ErrorFields stage (coil sensitivities, Monte Carlo, locking risk)", units="s"),
    "Info/Runtimes/total" => (; long_name="wall-clock time of the full GPEC run, including the work between stages", units="s")
]

# Euler-Lagrange operator matrices: same wording per letter, Ideal/ and Kinetic/ variants.
const _ELM_IDEAL_LETTERS = [
    ("A", "Euler-Lagrange primitive coefficient matrix A"),
    ("B", "Euler-Lagrange primitive coefficient matrix B"),
    ("C", "Euler-Lagrange primitive coefficient matrix C"),
    ("D", "Euler-Lagrange primitive coefficient matrix D"),
    ("E", "Euler-Lagrange primitive coefficient matrix E"),
    ("H", "Euler-Lagrange primitive coefficient matrix H"),
    ("F", "Euler-Lagrange derived coefficient matrix F"),
    ("K", "Euler-Lagrange derived coefficient matrix K"),
    ("G", "Euler-Lagrange derived coefficient matrix G")
]
# The kinetic branch overwrites only A, B, C, K, G and adds f0; D, E, H, F are shared
# unchanged from the ideal set and are not re-emitted.
const _ELM_KINETIC_LETTERS = [
    ("A", "Euler-Lagrange primitive coefficient matrix A"),
    ("B", "Euler-Lagrange primitive coefficient matrix B"),
    ("C", "Euler-Lagrange primitive coefficient matrix C"),
    ("K", "Euler-Lagrange derived coefficient matrix K"),
    ("G", "Euler-Lagrange derived coefficient matrix G"),
    ("f0", "raw kinetic component matrix f0")
]
const ELM_H5_ANNOTATIONS = vcat(
    ["ForceFreeStates/EulerLagrangeMatrices/psi" => (; long_name="normalized poloidal flux ψ_N grid of the operator matrices", scale="psi")],
    [
        "ForceFreeStates/EulerLagrangeMatrices/Ideal/$l" =>
            (; long_name="ideal " * d, dims=("psi", "mode_row", "mode_col"), attach=(1 => "ForceFreeStates/EulerLagrangeMatrices/psi",)) for (l, d) in _ELM_IDEAL_LETTERS
    ],
    [
        "ForceFreeStates/EulerLagrangeMatrices/Kinetic/$l" =>
            (; long_name="kinetic-modified " * d, dims=("psi", "mode_row", "mode_col"), attach=(1 => "ForceFreeStates/EulerLagrangeMatrices/psi",)) for
        (l, d) in _ELM_KINETIC_LETTERS
    ]
)

"""
    apply_main_h5_metadata!(out_h5)

Apply the self-describing metadata contract to the datasets written by
`save_to_hdf5`: `long_name`/`units`/`dims` attributes plus HDF5 Dimension
Scales for the shared coordinate datasets (ψ_N grids, rational-surface ψ).
"""
function apply_main_h5_metadata!(out_h5)
    # Scales and attachments are declared in-table via the scale/attach entry fields.
    HDF5Annotations.annotate!(out_h5, MAIN_H5_ANNOTATIONS)
    HDF5Annotations.annotate!(out_h5, ELM_H5_ANNOTATIONS)
    return out_h5
end
