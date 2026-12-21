"""
FirstOrbitLoss.jl - prompt (first-orbit) loss of a fast-ion source to the wall and the torque it puts on the plasma.

Ions born on orbits that strike the wall leave before they slow down. Each carries the canonical momentum
P_φ = m v∥ F/B − Z e s psio ψ_N, which is conserved along the guiding-centre orbit, so its mechanical angular momentum
changes by Z e s psio (ψ_N,strike − ψ_N,birth) on the way out. The plasma takes the opposite: the radial return current
that keeps it neutral crosses every closed flux surface between the birth surface and the last closed flux surface once,
and its j×B torque density is dT/dψ_N = −Z e s psio Γ(ψ_N), with Γ(ψ_N) the rate of lost ions born inside ψ_N. Only the
current inside the last closed flux surface acts on the plasma (Helander, Akers and Eriksson, Phys. Plasmas 12 (2005)
112503), so the torque is summed out to ψ_N = 1. That return-current torque is Σ m(R v_φ,birth − R v_φ,LCFS) over the lost
ions. An isotropic source injects no net angular momentum, but the lost ions are selected by pitch, so the net torque of
the source on the plasma, minus the angular momentum the lost ions carry across the LCFS, differs from it by the birth
angular momentum of the lost ions; both are reported.

These relations hold in the orbit field, whose poloidal field is the machine's times ip_sign·s (see
[`CylindricalOrbitField`](@ref)). The torques and angular momenta are reported in the laboratory, along +φ counter-clockwise
viewed from above, so each is multiplied by ip_sign·s: the poloidal field enters the return-current torque, and the
angular momentum m v∥ R B_φ/B takes bt_sign from B_φ and bt_sign·ip_sign·s from the pitch sign. The return-current
torque is then −Z e ip_sign psio Γ per unit ψ_N, counter to the plasma current.
"""

"""
    FirstOrbitLossResult

Prompt loss of a source of ions born isotropically at one energy, and its torque on the plasma.

## Fields

  - `psi`: ψ_N nodes of the profiles
  - `birth_rate`: births per second inside each node, cumulative from the axis
  - `loss_rate`: births per second inside each node on orbits that strike the wall, cumulative (Γ above)
  - `torque_density`: dT/dψ_N in N·m along the laboratory +φ (counter-clockwise viewed from above)
  - `torque`: total return-current torque in N·m on the plasma, along the laboratory +φ
  - `net_torque`: `torque` minus the birth angular momentum per second of the lost ions, the torque of the whole source
  - `counts`: births per second by orbit outcome, `(; confined, wall, box, unclosed)`; `box` leaves the ψ grid and
    `unclosed` neither closes nor strikes within the time limit, so both are counted and carry no torque
  - `crossing`: births per second on orbits that cross the last closed flux surface, the wall strikes included; the
    loss counted by orbit codes that stop at the LCFS. Taken from the integrator's steps, so a graze between steps is missed
  - `flr`: the same loss counted when the guiding centre passes within one gyroradius √(2mμ/B)/|Ze| of the wall,
    `(; loss, torque, net_torque)`; an upper bracket on the finite-Larmor-radius loss, from the integrator's steps
  - `strikes`: one row (R, Z, ψ_N at birth, births per second) per lost sample, at the guiding centre's wall crossing
  - `pphi_error`: largest relative change of P_φ along a lost orbit, which is the error of the torque identity
"""
struct FirstOrbitLossResult
    psi::Vector{Float64}
    birth_rate::Vector{Float64}
    loss_rate::Vector{Float64}
    torque_density::Vector{Float64}
    torque::Float64
    net_torque::Float64
    counts::NamedTuple{(:confined, :wall, :box, :unclosed),NTuple{4,Float64}}
    crossing::Float64
    flr::NamedTuple{(:loss, :torque, :net_torque),NTuple{3,Float64}}
    strikes::Matrix{Float64}
    pphi_error::Float64
end

"""
    first_orbit_loss(c, source; energy, mass, chrg, nR=64, nZ=96, nxi=16, npsi=201, tau_max=2e4, rtol=1e-8)
        → FirstOrbitLossResult

Prompt loss of ions born at kinetic `energy` (J) with the isotropic rate density `source(ψ_N)` (m⁻³ s⁻¹) inside the
last closed flux surface, in the (R, Z) field `c`, which must carry a wall. Births sit at the centres of an `nR × nZ` grid
over the box of the last closed flux surface, each with the volume 2πR dR dZ, and at `nxi` Gauss–Legendre nodes of
v∥/v ∈ [−1, 1]. Each birth is followed with [`guiding_center_orbit_rz`](@ref) until it closes (confined) or strikes the
wall (lost). The torque is the j×B torque of the return current of the lost ions (see the file header), reported along
+φ.
"""
function first_orbit_loss(c::CylindricalOrbitField, source; energy::Real, mass::Real, chrg::Real,
    nR::Int=64, nZ::Int=96, nxi::Int=16, npsi::Int=201, tau_max::Real=2e4, rtol::Real=1e-8)
    c.wall === nothing && throw(ArgumentError("first_orbit_loss needs a wall in the orbit field"))
    (Rlo, Rhi), (Zlo, Zhi) = _lcfs_box(c)
    dR, dZ = (Rhi - Rlo) / nR, (Zhi - Zlo) / nZ
    births = Tuple{Float64,Float64,Float64,Float64}[]
    for i in 1:nR, j in 1:nZ
        R, Z = Rlo + (i - 0.5) * dR, Zlo + (j - 0.5) * dZ
        ψN = 1 - c.psi((R, Z)) / c.psio
        _inside_lcfs(c, ψN, Z) || continue
        w = source(ψN) * twopi * R * dR * dZ
        w > 0 && push!(births, (R, Z, ψN, w))
    end
    ξs, wξ = gauss(nxi)
    jobs = [(b, k) for b in eachindex(births) for k in 1:nxi]
    outcome = Vector{Symbol}(undef, length(jobs))
    strike = fill((NaN, NaN), length(jobs))
    perr = zeros(length(jobs))
    crosses = falses(length(jobs))
    grazes = falses(length(jobs))
    Lbirth = zeros(length(jobs))
    v = sqrt(2 * energy / mass)
    Utilities.@gpec_threads for jj in eachindex(jobs)
        (b, k) = jobs[jj]
        R, Z, _, _ = births[b]
        f = cylindrical_field(c, R, Z)
        ξ = ξs[k]
        lam = (1 - ξ^2) * c.bo / f.B
        Lbirth[jj] = c.ip_sign * c.s * mass * v * ξ * f.F / f.B
        o = guiding_center_orbit_rz(c, R, Z, lam, energy, sign(ξ); mass, chrg, rtol, tau_max)
        if o === nothing
            outcome[jj] = :unclosed
            continue
        end
        # A birth that is not confined goes where the machine's particle goes: the other end of the orbit when bt_sign < 0.
        status, Rend, Zend =
            o.status in (:trapped, :passing) || !c.time_reversed ? (o.status, o.sol.u[end][1], o.sol.u[end][2]) :
            machine_orbit_end(c, R, Z, lam, energy, sign(ξ); mass, chrg, rtol, tau_max)
        outcome[jj] = status in (:trapped, :passing) ? :confined : status
        crosses[jj] = status == :wall || o.status == :wall || o.psi_range[2] > 1
        mu = lam * energy / c.bo
        grazes[jj] = status == :wall ||
                     any(u -> c.wall((u[1], u[2])) < sqrt(2 * mass * mu / cylindrical_field(c, u[1], u[2]).B) / abs(chrg), o.sol.u)
        if status == :wall
            strike[jj] = (Rend, Zend)
            perr[jj] = o.pphi_error
        end
    end
    psi = collect(range(0.0, 1.0, npsi))
    birth_rate, loss_rate = zeros(npsi), zeros(npsi)
    counts = Dict(:confined => 0.0, :wall => 0.0, :box => 0.0, :unclosed => 0.0)
    rows = NTuple{4,Float64}[]
    crossing, lost_L = 0.0, 0.0
    qs = -c.ip_sign * chrg * c.psio   # −Z e s psio in the orbit field, times ip_sign·s
    flr_loss, flr_torque, flr_L = 0.0, 0.0, 0.0
    for (jj, (b, k)) in enumerate(jobs)
        _, _, ψb, wb = births[b]
        w = wb * wξ[k] / 2
        counts[outcome[jj]] = get(counts, outcome[jj], 0.0) + w
        crosses[jj] && (crossing += w)
        above = searchsortedfirst(psi, ψb)
        birth_rate[above:end] .+= w
        if grazes[jj]
            flr_loss += w
            flr_torque += qs * (1 - ψb) * w
            flr_L += Lbirth[jj] * w
        end
        if outcome[jj] == :wall
            lost_L += Lbirth[jj] * w
            loss_rate[above:end] .+= w
            push!(rows, (strike[jj]..., ψb, w))
        end
    end
    torque_density = qs .* loss_rate
    # Γ is piecewise constant between births, so the torque is the sum of each lost birth's flux distance to ψ_N = 1.
    torque = qs * sum((1 - r[3]) * r[4] for r in rows; init=0.0)
    return FirstOrbitLossResult(psi, birth_rate, loss_rate, torque_density, torque, torque - lost_L,
        (; confined=counts[:confined], wall=counts[:wall], box=counts[:box], unclosed=counts[:unclosed]), crossing,
        (; loss=flr_loss, torque=flr_torque, net_torque=flr_torque - flr_L),
        isempty(rows) ? zeros(0, 4) : [r[m] for r in rows, m in 1:4], maximum(perr; init=0.0))
end

# R and Z extent of the last closed flux surface: the boundary contour of a direct equilibrium, else the ψ grid's box.
function _lcfs_box(c::CylindricalOrbitField)
    isfinite(c.zlcfs[1]) || return (c.box[1], c.box[2]), (c.box[3], c.box[4])
    xs, ys = c.psi.grids
    Rin = [R for R in xs, Z in ys if c.zlcfs[1] <= Z <= c.zlcfs[2] && 1 - c.psi((R, Z)) / c.psio <= 1]
    return (minimum(Rin), maximum(Rin)), c.zlcfs
end
