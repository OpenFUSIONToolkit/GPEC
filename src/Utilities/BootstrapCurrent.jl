"""
    BootstrapCurrent

The Redl et al. 2021 closure for the flux-surface-averaged bootstrap current ⟨j_bs·B⟩, as OpenFUSIONToolkit TokaMaker
evaluates it: exact Redl coefficients with L34 = L31, Koh ion collisionality, NRL electron and ion Coulomb logarithms
floored at 10. Every function here takes local values; `Equilibrium.bootstrap_current` and
`Equilibrium.bootstrap_current_surface` supply them from an equilibrium's surfaces and its kinetic profiles.

Conventions: ψ is the poloidal flux per radian [Wb/rad] increasing from the axis to the edge, and the gradients passed to
[`jdotB_bootstrap`](@ref) are d/dψ of profiles that fall outward. I(ψ) = R B_φ is signed and
⟨j_bs·B⟩ = −I p_e [L31 p′/p_e + L32 T_e′/T_e + L34 α (1 − R_pe)/R_pe T_i′/T_i] is co-directed with the equilibrium
⟨j·B⟩ = −(F p′ + F′⟨B²⟩/μ₀) of the same convention. Temperatures are in eV, densities in m⁻³, lengths in m.

References: Redl et al., Phys. Plasmas 28, 022502 (2021).
"""
module BootstrapCurrent

using ..NeoclassicalResistivity: coulomb_log_e

export redl_coefficients, coulomb_log_i, nu_star_i_koh, nu_star_e_floored, jdotB_bootstrap

# Elementary charge as used by TokaMaker (CODATA 2018)
const E_CHARGE = 1.602176634e-19

"""
    redl_coefficients(f_t, Z_eff, nu_e_star, nu_i_star) -> (; L31, L32, L34, alpha)

Redl 2021 Eqs. 10-21 with L34 = L31, as in TokaMaker `redl_bootstrap`.
"""
function redl_coefficients(f_t::Real, Z_eff::Real, nu_e_star::Real, nu_i_star::Real)
    fT, Z, nue, nui = f_t, Z_eff, nu_e_star, nu_i_star
    sZ1 = sqrt(max(Z - 1, 0.0))
    # L31 (Eqs. 10-11)
    d1 = 0.67 * (1 - 0.7fT) * sqrt(nue) / (0.56 + 0.44Z)
    d2 = (0.52 + 0.086 * sqrt(nue)) * (1 + 0.87fT) * nue / (1 + 1.13sZ1)
    X31 = fT / (1 + d1 + d2)
    dZ = Z^1.2 - 0.71
    L31 = (1 + 0.15 / dZ) * X31 - (0.22 / dZ) * X31^2 + (0.01 / dZ) * X31^3 + (0.06 / dZ) * X31^4
    # L32 (Eqs. 12-16)
    dee2 = 0.23 * (1 - 0.96fT) * sqrt(nue) / sqrt(Z)
    dee3 = 0.13 * (1 - 0.38fT) * nue / Z^2 * (sqrt(1 + 2sZ1) + fT^2 * sqrt((0.075 + 0.25 * (Z - 1)^2) * nue))
    Xee = fT / (1 + dee2 + dee3)
    Fee = (0.1 + 0.6Z) / (Z * (0.77 + 0.63 * (1 + max(Z - 1, 0.0)^1.1))) * (Xee - Xee^4) +
          0.7 / (1 + 0.2Z) * (Xee^2 - Xee^4 - 1.2 * (Xee^3 - Xee^4)) + 1.3 / (1 + 0.5Z) * Xee^4
    dei2 = 0.87 * (1 + 0.39fT) * sqrt(nue) / (1 + 2.95 * (Z - 1)^2)
    dei3 = 1.53 * (1 - 0.37fT) * nue * (2 + 0.375 * (Z - 1))
    Xei = fT / (1 + dei2 + dei3)
    Fei = -(0.4 + 1.93Z) / (Z * (0.8 + 0.6Z)) * (Xei - Xei^4) + 5.5 / (1.5 + 2Z) * (Xei^2 - Xei^4 - 0.8 * (Xei^3 - Xei^4)) - 1.3 / (1 + 0.5Z) * Xei^4
    L32 = Fee + Fei
    # α (Eqs. 20-21)
    alpha0 = -(0.62 + 0.055 * (Z - 1)) / (0.53 + 0.17 * (Z - 1)) * (1 - fT) / (1 - (0.31 - 0.065 * (Z - 1)) * fT - 0.25fT^2)
    alpha = ((alpha0 + 0.7Z * sqrt(fT) * sqrt(nui)) / (1 + 0.18 * sqrt(nui)) - 0.002 * nui^2 * fT^6) / (1 + 0.004 * nui^2 * fT^6)
    return (; L31, L32, L34=L31, alpha)
end

"""
    coulomb_log_i(n_e, n_i, T_i) -> Float64

Ion-ion Coulomb logarithm `30 − ln(Z_avg³ √n_i / T_i^1.5)` with `Z_avg = max(n_e/n_i, 1)`, floored at 10 (TokaMaker form).
`n` in m⁻³, `T_i` in eV.
"""
function coulomb_log_i(n_e::Real, n_i::Real, T_i::Real)
    Z_avg = max(n_e / n_i, 1.0)
    return max(30.0 - log(Z_avg^3 * sqrt(n_i) / T_i^1.5), 10.0)
end

"""
    nu_star_e_floored(n_e, T_e, R_geo, eps, q, Z_eff) -> Float64

Electron collisionality of `nu_star_e` with the NRL Coulomb logarithm floored at 10, as TokaMaker.
"""
function nu_star_e_floored(n_e::Real, T_e::Real, R_geo::Real, eps::Real, q::Real, Z_eff::Real)
    lnL = max(coulomb_log_e(n_e, T_e), 10.0)
    return 6.921e-18 * abs(q) * R_geo * n_e * Z_eff * lnL / (T_e^2 * eps^1.5)
end

"""
    nu_star_i_koh(n_e, n_i, T_i, R_geo, eps, q, Z_eff; Z_dom=1) -> Float64

Ion collisionality, Koh form: `4.90e-18 |q| R n_i Z_ion⁴ lnΛ_ii / (T_i² ε^1.5)` with
`Z_ion = (Z_dom² Z_avg Z_eff)^(1/4)` and `Z_avg = n_e/n_i`.
"""
function nu_star_i_koh(n_e::Real, n_i::Real, T_i::Real, R_geo::Real, eps::Real, q::Real, Z_eff::Real; Z_dom::Real=1)
    Z_ion4 = Z_dom^2 * (n_e / n_i) * Z_eff
    return 4.90e-18 * abs(q) * R_geo * n_i * Z_ion4 * coulomb_log_i(n_e, n_i, T_i) / (T_i^2 * eps^1.5)
end

"""
    jdotB_bootstrap(; T_e, T_i, n_e, n_i, Z_eff, f_t, nu_e_star, nu_i_star, I_psi, dT_e, dT_i, dn_e, dn_i) -> NamedTuple

TokaMaker `jboot1` assembly of ⟨j_bs·B⟩ [T A/m²]. Temperatures in eV, densities in m⁻³, `I_psi = R B_φ` [T m], and the four
gradients are d/dψ with ψ in Wb/rad increasing outward. Returns `(; jdotB, L31, L32, L34, alpha)`.
"""
function jdotB_bootstrap(; T_e, T_i, n_e, n_i, Z_eff, f_t, nu_e_star, nu_i_star, I_psi, dT_e, dT_i, dn_e, dn_i)
    c = redl_coefficients(f_t, Z_eff, nu_e_star, nu_i_star)
    p_e = E_CHARGE * n_e * T_e
    p_i = E_CHARGE * n_i * T_i
    R_pe = p_e / (p_e + p_i)
    dp = (n_e * dT_e + T_e * dn_e + n_i * dT_i + T_i * dn_i) * E_CHARGE
    bra = c.L31 * dp / p_e + c.L32 * dT_e / T_e + c.L34 * c.alpha * (1 - R_pe) / R_pe * dT_i / T_i
    return (; jdotB=-I_psi * p_e * bra, c.L31, c.L32, c.L34, c.alpha)
end

end # module BootstrapCurrent
