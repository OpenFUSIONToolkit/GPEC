"""
    SolovevConfig(...)

A struct holding parameters for the Solov'ev (SOL) plasma equilibrium model.

## Fields:

  - `mr`: number of radial grid zones
  - `mz`: number of axial grid zones
  - `ma`: number of flux grid zones
  - `elongation`: elongation
  - `a`: minor radius
  - `r0`: major radius
  - `q0`: safety factor at the o-point
  - `p0fac`: scale on-axis pressure (P-> P+P0*p0fac. beta changes. Phi,q constant)
  - `b0fac`: scale toroidal field at constant beta (s*Phi,s*f,s^2*P. bt changes. Shape,beta constant)
  - `f0fac`: scale toroidal field at constant pressure (s*f. beta,q changes. Phi,p,bp constant)
"""
@kwdef struct SolovevConfig <: AnalyticEquilibriumConfig
    mr::Int = 128      # number of radial grid zones
    mz::Int = 128      # number of axial grid zones
    ma::Int = 128      # number of flux grid zones
    elongation::Float64 = 1.6 # elongation
    a::Float64 = 0.33      # minor radius
    r0::Float64 = 1.0      # major radius
    q0::Float64 = 1.9      # safety factor at the o-point
    p0fac::Float64 = 1       # scale on-axis pressure (P-> P+P0*p0fac. beta changes. Phi,q constant)
    b0fac::Float64 = 1       # scale toroidal field at constant beta (s*Phi,s*f,s^2*P. bt changes. Shape,beta constant)
    f0fac::Float64 = 1       # scale toroidal field at constant pressure (s*f. beta,q changes. Phi,p,bp constant)
end

"""
    SolovevPsiMap

Exact analytic Solov'ev flux map `ψ(R, Z) = psio - psifac * (efac * R²Z² + (R² - r0²)² / 4)`
implementing the callable `psi_in((r, z); deriv=DerivOp(0, 0))` protocol for `DirectRunInput`.

## Fields

  - `psio::Float64` — flux at magnetic axis, in Wb/rad
  - `psifac::Float64` — flux scale `psio / (a·r0)²`
  - `efac::Float64` — inverse squared elongation `1 / e²`
  - `r0::Float64` — magnetic axis major radius, in m
  - `grids::Tuple{Vector{Float64},Vector{Float64}}` — reference `(R, Z)` grid for contour/bbox queries
"""
struct SolovevPsiMap
    psio::Float64
    psifac::Float64
    efac::Float64
    r0::Float64
    grids::Tuple{Vector{Float64},Vector{Float64}}
end

@inline function (m::SolovevPsiMap)(pt::Tuple{Real,Real}; deriv=DerivOp(0, 0), hint=nothing)
    r = Float64(pt[1])
    z = Float64(pt[2])
    r2 = r * r
    z2 = z * z
    dr2 = r2 - m.r0 * m.r0
    if deriv == DerivOp(0, 0)
        return m.psio - m.psifac * (m.efac * r2 * z2 + 0.25 * dr2 * dr2)
    elseif deriv == DerivOp(1, 0)
        return -m.psifac * (2.0 * m.efac * r * z2 + r * dr2)
    elseif deriv == DerivOp(0, 1)
        return -m.psifac * (2.0 * m.efac * r2 * z)
    elseif deriv == DerivOp(2, 0)
        return -m.psifac * (2.0 * m.efac * z2 + 3.0 * r2 - m.r0 * m.r0)
    elseif deriv == DerivOp(1, 1)
        return -m.psifac * (4.0 * m.efac * r * z)
    elseif deriv == DerivOp(0, 2)
        return -m.psifac * (2.0 * m.efac * r2)
    else
        error("SolovevPsiMap: unsupported derivative operator $deriv")
    end
end

"""
    sol_run(equil_inputs, sol_inputs) -> DirectRunInput

Build the Solov'ev analytic ψ(R, Z) and 1D profiles from `sol_inputs` as direct-solver input.
Port of Fortran `sol.f`.
"""
function sol_run(equil_inputs::EquilibriumConfig, sol_inputs::SolovevConfig)

    mr = sol_inputs.mr
    mz = sol_inputs.mz
    ma = sol_inputs.ma
    e = sol_inputs.elongation
    a = sol_inputs.a
    r0 = sol_inputs.r0
    q0 = sol_inputs.q0
    p0fac = sol_inputs.p0fac
    b0fac = sol_inputs.b0fac
    f0fac = sol_inputs.f0fac

    # Validate inputs
    if p0fac < 1.0
        @warn "Forcing p0fac ≥ 1 (no negative pressure)"
        p0fac = 1.0
    end

    # Compute scalar data
    f0 = r0 * b0fac
    psio = e * f0 * a * a / (2 * q0 * r0)
    psifac = psio / (a * r0)^2
    efac = 1 / (e * e)
    pfac = 2 * psio^2 * (e * e + 1) / (a * r0 * e)^2
    rmin = r0 - 1.5 * a
    rmax = r0 + 1.5 * a
    zmax = 1.5 * e * a
    zmin = -zmax

    # zeros, not undef: only columns 1-3 are filled, so column 4 must stay a deterministic 0.
    sqfs = zeros(ma + 1, 4)
    psis = [(ia / (ma + 1))^2 for ia in 1:(ma+1)]
    sqfs[:, 1] .= f0 .* f0fac
    sqfs[:, 2] .= pfac .* (1 .* p0fac .- psis)
    sqfs[:, 3] .= 0.0
    sq_in = cubic_interp(psis, Series(sqfs); extrap=ExtendExtrap())

    # Exact degree-4 analytic flux map; (r, z) reference grid is retained for contour/bbox helpers
    psi_in_xs = [rmin + i * (rmax - rmin) / mr for i in 0:mr]
    psi_in_ys = [zmin + j * (zmax - zmin) / mz for j in 0:mz]
    psi_in = SolovevPsiMap(psio, psifac, efac, r0, (psi_in_xs, psi_in_ys))

    # Print out equilibrium info
    @info "Generating Solovev equilibrium: mr=$mr, mz=$mz, ma=$ma, e=$(@sprintf("%.3f", e)), a=$(@sprintf("%.3f", a)), r0=$(@sprintf("%.3f", r0)), q0=$(@sprintf("%.3f", q0))"

    # 1 is bt_sign=+1: Solovev has positive Bt by construction (f0 = r0 * b0fac > 0).
    # Analytic equilibria carry positive field and current; ingest=nothing — replay regenerates from the [Solovev] deck section.
    return DirectRunInput(equil_inputs, sq_in, psi_in, psi_in_xs, psi_in_ys, rmin, rmax, zmin, zmax, psio, 1, 1, nothing)
end
