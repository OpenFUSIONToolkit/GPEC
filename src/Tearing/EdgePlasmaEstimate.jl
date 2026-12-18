# EdgePlasmaEstimate.jl
#
# Separatrix temperature, density and cross-field diffusivity estimated from an equilibrium alone, for the
# resistive-layer overlap scan of a run without kinetic profiles.

using ..Utilities.PhysicalConstants: MU_0, E_CHG
import ..Equilibrium

# Fractions of the scrape-off-layer power reaching the outer target, conducted, and carried by electrons
# (Silvagni et al., Nucl. Mater. Energy 42, 101867 (2025), Sect. 2).
const EDGE_POWER_FRACTION_OUTER = 0.65
const EDGE_POWER_FRACTION_CONDUCTED = 0.8
const EDGE_POWER_FRACTION_ELECTRON = 0.8
# Effective charge at the separatrix: a choice, between the 1.5 of Silvagni et al. and more impure edges.
const EDGE_ZEFF_SEPARATRIX = 2.0
# Line-averaged density as a fraction of the Greenwald density, and separatrix over line-averaged density.
const EDGE_GREENWALD_FRACTION = 0.5
const EDGE_SEPARATRIX_DENSITY_RATIO = 1 / 3

"""
    separatrix_plasma_estimate(; rmajor, aminor, kappa, bt, ip_ma, bp_omp=nothing, p_sol=nothing) -> NamedTuple

Separatrix electron temperature in eV, electron density in m⁻³ and cross-field diffusivity in m²/s of a tokamak
plasma from its size, field and current (MA), with the intermediate quantities.

  - `p_sol`, the power into the scrape-off layer in W, defaults to the H-mode threshold power of Martin et al.,
    J. Phys.: Conf. Ser. 123, 012033 (2008), `0.0488 n20^0.717 B_t^0.803 S^0.941` MW, at a line-averaged density of
    `EDGE_GREENWALD_FRACTION` times the Greenwald density. Tokamaks run within a small factor of it.
  - `T_e` is the conduction-limited two-point value, Eq. (4) of Silvagni et al., Nucl. Mater. Energy 42, 101867 (2025),
    with the connection length `π R q_cyl` of its Sect. 3 and the heat-flux width `λ_q = 0.63 B_p,omp^-1.19` mm of
    Eich et al., Nucl. Fusion 53, 093031 (2013), regression 14.
  - `n_e` is `EDGE_SEPARATRIX_DENSITY_RATIO` of that line-averaged density. With the power and the density taken from
    the same Greenwald fraction `f`, `chi ∝ P / (n T)` varies only as `f^-0.49`.
  - `chi` carries `p_sol` across the boundary surface `S` down the conduction-limited temperature width `7/2 λ_q`
    of the outboard midplane, applied over the whole surface,
    `p_sol (7/2) λ_q / (2 n_e T_e S)`, capped at the Bohm value `T_e / (16 B)` at the outboard field.

`bp_omp` is the poloidal field at the outboard midplane in T; without it the surface average over 0.75 is used.
These are order-of-magnitude closures: the temperature depends on the power only to the 2/7 power.
"""
function separatrix_plasma_estimate(; rmajor::Real, aminor::Real, kappa::Real, bt::Real, ip_ma::Real,
    bp_omp::Union{Nothing,Real}=nothing, p_sol::Union{Nothing,Real}=nothing)
    kappa_hat = sqrt((1 + kappa^2) / 2)
    bp_avg = MU_0 * ip_ma * 1e6 / (2π * aminor * kappa_hat)
    bp_out = bp_omp === nothing ? bp_avg / 0.75 : Float64(bp_omp)
    q_cyl = bt / bp_avg * kappa_hat * aminor / rmajor
    n_bar = EDGE_GREENWALD_FRACTION * ip_ma / (π * aminor^2) * 1e20

    surface_area = 4π^2 * rmajor * aminor * kappa_hat
    if p_sol === nothing
        p_sol = 1e6 * 0.0488 * (n_bar / 1e20)^0.717 * bt^0.803 * surface_area^0.941
    end

    lambda_q = 0.63e-3 * bp_out^-1.19
    r_omp = rmajor + aminor
    bt_omp = bt * rmajor / r_omp
    connection_length = π * rmajor * q_cyl
    kappa0 = 2600 / (0.672 + 0.076 * sqrt(EDGE_ZEFF_SEPARATRIX) + 0.252 * EDGE_ZEFF_SEPARATRIX)
    conducted = EDGE_POWER_FRACTION_OUTER * EDGE_POWER_FRACTION_CONDUCTED * EDGE_POWER_FRACTION_ELECTRON * p_sol
    T_e = (7 * conducted * bt_omp * connection_length / (4π * r_omp * kappa0 * lambda_q * bp_out))^(2 / 7)

    n_e = EDGE_SEPARATRIX_DENSITY_RATIO * n_bar

    # Diffusivity that carries p_sol across the boundary down a temperature width of 7/2 λ_q, no larger than Bohm's.
    chi_power_balance = p_sol * 3.5 * lambda_q / (2 * n_e * E_CHG * T_e * surface_area)
    chi = min(chi_power_balance, T_e / (16 * hypot(bt_omp, bp_out)))

    return (; T_e, n_e, chi, p_sol, lambda_q, q_cyl, bp_omp=bp_out, connection_length)
end

"""
    separatrix_plasma_estimate(equil) -> NamedTuple

[`separatrix_plasma_estimate`](@ref) from an equilibrium's own size, field, current and outboard poloidal field.
"""
function separatrix_plasma_estimate(equil)
    params = equil.params
    return separatrix_plasma_estimate(; rmajor=params.rmean, aminor=params.amean, kappa=params.kappa, bt=abs(params.bt0), ip_ma=abs(params.crnt),
        bp_omp=Equilibrium.outboard_poloidal_field(equil))
end
