"""
    CoilFourier

Converts coil Biot-Savart fields on the plasma boundary into Fourier mode amplitudes
suitable for the perturbed equilibrium pipeline.

## Pipeline
- `sample_boundary_grid` — evaluate (R, Z) and unit-norm metric on the plasma boundary
- `CoilForcingGrid` — the boundary grid with its observation points laid out, shared by every coil evaluation
- `compute_biot_savart_boundary!` (BiotSavart.jl) — compute B at all grid points
- `project_normal_flux!` — compute flux Φ_x = 2π×R×(B_R ∂Z/∂θ − B_Z ∂R/∂θ)
- `fourier_decompose_bn` — 2D Fourier decompose to get bmn amplitudes
- `coil_forcing_modes` — Biot-Savart → projection → decomposition for any coil set(s) on a `CoilForcingGrid`
- `coil_field_harmonic` — toroidal harmonic of the coil field at arbitrary (R, Z) points
- `compute_coil_forcing_modes!` — top-level entry point combining all steps for a whole assembly
"""

using FastInterpolations: cubic_interp, PeriodicBC, DerivOp

# Toroidal points per period of n; the default grid is this × (|n| + 1), the extra period resolving the source's own toroidal structure.
const NZETA_POINTS_PER_PERIOD = 32

"""
    BoundaryGrid

Pre-computed plasma boundary grid for evaluating coil fields.

## Fields

  - `mtheta`, `nzeta`: grid dimensions
  - `R`, `Z`: cylindrical coordinates `[mtheta]` (same for all ζ, axisymmetric)
  - `phi_grid`: base toroidal angle grid `[nzeta]` in radians = `-helicity × 2π × j/nzeta`
  - `phi_offset`: per-θ toroidal angle correction `[mtheta]` from SFL coordinates:
    `ν(ψ, θ)` scaled by `-helicity`, so the physical toroidal angle at `(i, j)` is
    `phi_grid[j] + phi_offset[i]`, as Fortran's `phi = -helicity*(2π*ζ + dphi(ψ,θ))`
  - `dR_dtheta`, `dZ_dtheta`: poloidal derivatives w.r.t. unit-norm angle θ_norm ∈ [0,1]
    `dR_dtheta[i] = dR/dθ_norm = 2π × dR/dθ_phys`
"""
struct BoundaryGrid
    mtheta::Int
    nzeta::Int
    R::Vector{Float64}
    Z::Vector{Float64}
    phi_grid::Vector{Float64}
    phi_offset::Vector{Float64}
    dR_dtheta::Vector{Float64}
    dZ_dtheta::Vector{Float64}
end

"""
    sample_boundary_grid(equil, mtheta, nzeta; psi=equil.rzphi_xs[end]) -> BoundaryGrid

Evaluate the plasma geometry on a uniform `mtheta × nzeta` grid on the flux surface `psi`, from the
`equil.rzphi_rsquared`, `rzphi_offset` and `rzphi_nu` splines. dR/dθ_norm and dZ/dθ_norm (θ_norm ∈ [0,1])
come from periodic cubic splines of R and Z.

The default `psi` is the outermost computed surface `psihigh`, the last knot of the geometry splines;
ψ_N = 1 would extrapolate them and can drive `rzphi_rsquared` negative. The physical control surface is
`psilim` (Fortran evaluates the coil field there, `field_bs_psi`), which lies inside `psihigh` when edge
truncation fires: pass `psi = psilim` whenever a ForceFreeStates solve is at hand, as the production paths do.

Toroidal grid direction (Fortran GPEC convention): `phi_j = -helicity × 2π × j/nzeta`, with
`helicity = sign(Bt) × sign(Ip)` from `equil.params.bt_sign` and `equil.params.ip_sign`.
"""
function sample_boundary_grid(equil::Equilibrium.PlasmaEquilibrium, mtheta::Int, nzeta::Int;
    psi::Float64=equil.rzphi_xs[end])
    # Build uniform theta grid (same convention as equil.rzphi_ys, but potentially finer)
    theta_grid = range(0; length=mtheta, step=1.0 / mtheta)

    R_arr = zeros(mtheta)
    Z_arr = zeros(mtheta)
    hint2d = (Ref(1), Ref(1))

    for (i, θ_sfl) in enumerate(theta_grid)
        r_minor = sqrt(equil.rzphi_rsquared((psi, θ_sfl); hint=hint2d))
        θ_cyl = 2π * (θ_sfl + equil.rzphi_offset((psi, θ_sfl); hint=hint2d))
        R_arr[i] = equil.ro + r_minor * cos(θ_cyl)
        Z_arr[i] = equil.zo + r_minor * sin(θ_cyl)
    end

    # Compute dR/dθ_norm and dZ/dθ_norm via periodic cubic splines on the boundary contour.
    # Use unit-norm θ_norm ∈ [0,1] as the spline x-axis (matches equilibrium convention).
    spline_R = cubic_interp(theta_grid, R_arr; bc=PeriodicBC(; endpoint=:exclusive, period=1.0))
    spline_Z = cubic_interp(theta_grid, Z_arr; bc=PeriodicBC(; endpoint=:exclusive, period=1.0))

    dR_dθ = zeros(mtheta)
    dZ_dθ = zeros(mtheta)
    hint_R = Ref(1)
    hint_Z = Ref(1)
    for i in 1:mtheta
        dR_dθ[i] = spline_R(theta_grid[i]; deriv=DerivOp(1), hint=hint_R)   # dR/dθ_norm
        dZ_dθ[i] = spline_Z(theta_grid[i]; deriv=DerivOp(1), hint=hint_Z)   # dZ/dθ_norm
    end

    # Toroidal grid direction: phi_j = -helicity × 2π × j/nzeta (Fortran convention)
    helicity = equil.params.bt_sign * equil.params.ip_sign
    phi_grid = collect(range(0; length=nzeta, step=(-helicity * 2π / nzeta)))

    # SFL toroidal offset: φ_phys = -helicity*(2π*ζ_SFL + ν(ψ,θ_SFL)), as Fortran's phi = -helicity*(twopi*czeta + crzphi_f(3))
    phi_offset = zeros(mtheta)
    hint_nu = (Ref(1), Ref(1))
    for (i, θ_sfl) in enumerate(theta_grid)
        phi_offset[i] = -helicity * equil.rzphi_nu((psi, θ_sfl); hint=hint_nu)
    end

    return BoundaryGrid(mtheta, nzeta, R_arr, Z_arr, phi_grid, phi_offset, dR_dθ, dZ_dθ)
end

"""
    project_normal_flux!(bn, B_R, B_Z, grid)

Project the cylindrical magnetic field (B_R, B_Z) onto the plasma boundary normal
direction ∇ψ and store in `bn[mtheta, nzeta]`.

Computes the unit-norm flux element Phi_x per (θ_norm, ζ_norm) cell [T·m²]:
bn(θ_norm, ζ_norm) = 2π × R(θ_norm) × (B_R × ∂Z/∂θ_norm - B_Z × ∂R/∂θ_norm)

The `2π` factor comes from the toroidal Jacobian ∂r/∂ζ_norm = 2π·R·ê_φ in the
cross-product ∂r/∂θ_norm × ∂r/∂ζ_norm. The derivatives dR/dθ_norm and dZ/dθ_norm
are stored in `grid.dR_dtheta` and `grid.dZ_dtheta` (unit-norm convention from
`sample_boundary_grid`).

The output matches Fortran GPEC's `Phi_x` convention directly (no extra factor needed).

## Arguments

  - `bn`: output array `[mtheta, nzeta]`; overwritten in-place
  - `B_R`, `B_Z`: cylindrical field components, length `mtheta × nzeta` (flat, θ-major)
  - `grid`: pre-computed boundary geometry from `sample_boundary_grid`
"""
function project_normal_flux!(
    bn::Matrix{Float64},
    B_R::AbstractVector{Float64},
    B_Z::AbstractVector{Float64},
    grid::BoundaryGrid
)
    mtheta = grid.mtheta
    nzeta = grid.nzeta
    @assert size(bn) == (mtheta, nzeta)
    @assert length(B_R) == mtheta * nzeta
    @assert length(B_Z) == mtheta * nzeta

    @inbounds for j in 1:nzeta
        for i in 1:mtheta
            idx = i + (j - 1) * mtheta
            bn[i, j] = 2π * grid.R[i] * (B_R[idx] * grid.dZ_dtheta[i] - B_Z[idx] * grid.dR_dtheta[i])
        end
    end
end

"""
    fourier_decompose_bn(bn, grid, n, m_low, m_high) -> Vector{ForcingMode}

2D Fourier decompose `bn[mtheta, nzeta]` to extract mode amplitudes for toroidal
mode number `n` and poloidal range `m_low:m_high`.

Coefficients are computed as:
bmn = (2 / (mtheta × nzeta)) × Σ_{i,j} bn[i,j] × exp(-i(m×θᵢ - n×ζⱼ))

The factor 2 matches the GPEC/DCON convention for real signals where positive
and negative m modes are related by conjugation.

When called after `project_normal_flux!`, the returned amplitudes are in unit-norm
convention equal to Fortran `Phi_x` (T·m² per unit-norm cell).
"""
function fourier_decompose_bn(
    bn::Matrix{Float64},
    grid::BoundaryGrid,
    n::Int,
    m_low::Int,
    m_high::Int
)
    mtheta = grid.mtheta
    nzeta = grid.nzeta

    # Build Fourier basis: exp(-i*(m*θ - n*ζ))
    # Using 3D call with npert=1, nlow=n gives shape (mpert, mtheta*nzeta)
    basis = compute_fourier_coefficients(mtheta, m_low:m_high, nzeta, [n])

    bn_flat = vec(bn)  # column-major: bn_flat[i + (j-1)*mtheta] = bn[i,j]
    scale = 2.0 / (mtheta * nzeta)

    bmn = scale .* (basis * bn_flat)

    modes = ForcingMode[]
    for (idx, m) in enumerate(m_low:m_high)
        push!(modes, ForcingMode(; n=n, m=m, amplitude=bmn[idx]))
    end
    return modes
end

"""
    reconstruct_bn(amplitudes, m_modes, n_modes; ntheta=256, nzeta=180, theta_range=(-pi, pi)) -> (; theta, zeta, bn)
    reconstruct_bn(modes::AbstractVector{ForcingMode}; kwargs...) -> (; theta, zeta, bn)

Evaluate the real normal-flux pattern `bn(θ, ζ)` of a spectrum on an arbitrary angular grid,
inverting the basis of [`fourier_decompose_bn`](@ref):

    bn(θ, ζ) = Re Σ_k amplitudes[k] × exp(+i(m_k×θ - n_k×ζ))

The real part rather than a sum over ±m is what the decomposition's factor of 2 already accounts
for: each retained `(m, n)` stands for itself and its conjugate partner `(-m, -n)`.

`theta_range` defaults to `(-π, π)` so the outboard midplane falls in the middle of a map rather
than being cut in half at its edges. The grid is independent of the one the spectrum was measured
on, so a coarse decomposition can still be drawn smoothly.
"""
function reconstruct_bn(
    amplitudes::AbstractVector{<:Number},
    m_modes::AbstractVector{<:Integer},
    n_modes::AbstractVector{<:Integer};
    ntheta::Int=256,
    nzeta::Int=180,
    theta_range::Tuple{Real,Real}=(-pi, pi)
)
    length(amplitudes) == length(m_modes) == length(n_modes) ||
        throw(DimensionMismatch("reconstruct_bn: amplitudes, m_modes and n_modes must have equal length"))
    (ntheta > 0 && nzeta > 0) || throw(ArgumentError("reconstruct_bn: ntheta and nzeta must be positive"))

    theta = collect(range(theta_range[1], theta_range[2]; length=ntheta))
    zeta = collect(range(0, 2pi; length=nzeta))
    bn = zeros(ntheta, nzeta)
    for k in eachindex(amplitudes), (j, z) in enumerate(zeta)
        @. bn[:, j] += real(amplitudes[k] * cis(m_modes[k] * theta - n_modes[k] * z))
    end
    return (; theta, zeta, bn)
end

function reconstruct_bn(modes::AbstractVector{ForcingMode}; kwargs...)
    return reconstruct_bn([m.amplitude for m in modes], [m.m for m in modes], [m.n for m in modes]; kwargs...)
end

"""
    CoilForcingGrid

The plasma-boundary sampling that every coil-field evaluation for one equilibrium and
toroidal mode number shares: the `BoundaryGrid` at the control surface and its observation
points laid out in cylindrical `(R, φ, Z)`. Build it once and evaluate any number of coil
sets against it with [`coil_forcing_modes`](@ref).

## Fields

  - `grid::BoundaryGrid` - boundary geometry and unit-norm metric
  - `obs_R`, `obs_phi`, `obs_Z` - observation points `[mtheta × nzeta]`, θ-major, with the
    SFL toroidal offset applied
"""
struct CoilForcingGrid
    grid::BoundaryGrid
    obs_R::Vector{Float64}
    obs_phi::Vector{Float64}
    obs_Z::Vector{Float64}
end

"""
    CoilForcingGrid(equil, cfg, n; psi=equil.rzphi_xs[end])

Sample the control surface `psi` at `cfg.mtheta_coil × nzeta` points, with `nzeta` taken
from `cfg.nzeta_coil` or `NZETA_POINTS_PER_PERIOD × (|n| + 1)`. Pass
`psi = psilim` whenever a solve is at hand (see `sample_boundary_grid`).
"""
function CoilForcingGrid(equil::Equilibrium.PlasmaEquilibrium, cfg::CoilConfig, n::Int; psi::Float64=equil.rzphi_xs[end])
    nzeta = cfg.nzeta_coil > 0 ? cfg.nzeta_coil : NZETA_POINTS_PER_PERIOD * (abs(n) + 1)
    grid = sample_boundary_grid(equil, cfg.mtheta_coil, nzeta; psi)

    # Lay out observation points: (theta_i, zeta_j) → cylindrical (R, phi, Z)
    nobs = grid.mtheta * grid.nzeta
    obs_R = zeros(nobs)
    obs_phi = zeros(nobs)
    obs_Z = zeros(nobs)
    for j in 1:grid.nzeta
        for i in 1:grid.mtheta
            idx = i + (j - 1) * grid.mtheta
            obs_R[idx] = grid.R[i]
            obs_phi[idx] = grid.phi_grid[j] + grid.phi_offset[i]
            obs_Z[idx] = grid.Z[i]
        end
    end
    return CoilForcingGrid(grid, obs_R, obs_phi, obs_Z)
end

function _coil_bn(coil_sets::Vector{CoilSet}, forcing_grid::CoilForcingGrid; verbose::Bool=false)
    nobs = length(forcing_grid.obs_R)
    B_R, B_phi, B_Z = zeros(nobs), zeros(nobs), zeros(nobs)
    compute_biot_savart_boundary!(B_R, B_phi, B_Z, forcing_grid.obs_R, forcing_grid.obs_phi, forcing_grid.obs_Z, coil_sets)
    verbose && @info "  Max |B_R| = $(maximum(abs, B_R)) T, Max |B_Z| = $(maximum(abs, B_Z)) T"
    bn = zeros(forcing_grid.grid.mtheta, forcing_grid.grid.nzeta)
    project_normal_flux!(bn, B_R, B_Z, forcing_grid.grid)
    verbose && @info "  Max |bn| = $(maximum(abs, bn)) T·m²"
    return bn
end

"""
    coil_forcing_modes(coil_sets, forcing_grid::CoilForcingGrid, n, m_low, m_high; verbose=false) -> Vector{ForcingMode}

Fourier mode amplitudes, in the unit-norm `Φ_x` convention, of the normal flux that
`coil_sets` — a `Vector{CoilSet}` or a single `CoilSet` — drive on the boundary sampled by
`forcing_grid`: threaded Biot-Savart at every observation point, projection onto the boundary
normal, then the 2D decomposition for toroidal mode `n` and `m_low:m_high`. The field is
linear in the coils, so evaluating sets one at a time on the same grid gives each set's own
spectrum, and the sum of those is the spectrum of the assembly.
"""
coil_forcing_modes(coil_sets::Vector{CoilSet}, forcing_grid::CoilForcingGrid, n::Int, m_low::Int, m_high::Int; verbose::Bool=false) =
    fourier_decompose_bn(_coil_bn(coil_sets, forcing_grid; verbose), forcing_grid.grid, n, m_low, m_high)

coil_forcing_modes(coil_set::CoilSet, forcing_grid::CoilForcingGrid, args...; kwargs...) = coil_forcing_modes([coil_set], forcing_grid, args...; kwargs...)

"""
    coil_field_harmonic(coil_sets, equil, cfg, n, R, Z; wires=_wire_samples(coil_sets)) -> (; B_R, B_Z, B_φ)

Toroidal harmonic `n ≥ 1` of the free-space coil field at `(R, Z)`: `B = Re[X e^{−inϕ}]` on internal angle
`ϕ = −helicity·φ` with `B_φ` along `ϕ` and the `2/nzeta` convention of [`fourier_decompose_bn`](@ref). Raises toroidal
sampling to `16R/d` (up to `4096`) near wires of distance `d`, returning `NaN` inside `d < R/256`.
"""
function coil_field_harmonic(coil_sets::Vector{CoilSet}, equil::Equilibrium.PlasmaEquilibrium, cfg::CoilConfig, n::Int,
    R::AbstractVector{<:Real}, Z::AbstractVector{<:Real}; wires=_wire_samples(coil_sets))
    length(R) == length(Z) || throw(DimensionMismatch("R and Z differ in length"))
    n >= 1 || throw(ArgumentError("coil_field_harmonic requires n ≥ 1, got n = $n"))
    all(>(0), R) || throw(ArgumentError("all evaluation points must have R > 0"))
    h = equil.params.bt_sign * equil.params.ip_sign
    nzeta_min = max(NZETA_POINTS_PER_PERIOD * n, cfg.nzeta_coil)
    segs = PrecomputedSegments[precompute_segments(cs, j, k, cs.currents[j] * cs.nw)
                               for cs in coil_sets for j in 1:cs.ncoil if !iszero(cs.currents[j] * cs.nw) for k in 1:cs.s]
    tables = Dict(N => [(cos(-h * φ), sin(-h * φ), (2.0 / N) * cis(n * φ)) for φ in 2π .* (0:(N-1)) ./ N]
                  for N in unique!(Int[nzeta_min; [2^k for k in 0:12 if 2^k >= nzeta_min]]))
    B_R, B_Z, B_φ = (Vector{ComplexF64}(undef, length(R)) for _ in 1:3)
    Threads.@threads for i in eachindex(R)
        @inbounds begin
            r, z = Float64(R[i]), Float64(Z[i])
            qi = 0.0
            for (rw, zw) in wires
                qi = max(qi, max(r, rw) / hypot(rw - r, zw - z))
            end
            if !(qi <= 256.0) # within R/256 of a wire (or on NaN) the filament field is unphysical
                B_R[i] = B_Z[i] = B_φ[i] = complex(NaN, NaN)
            else
                acc_R = acc_Z = acc_φ = zero(ComplexF64)
                for (cp, sp, wm) in tables[max(nzeta_min, Int(nextpow(2, clamp(16.0 * qi, 1.0, 4096.0))))]
                    bx = by = bz = 0.0
                    for seg in segs
                        dbx, dby, dbz = _accumulate_precomputed(r * cp, r * sp, z, seg)
                        bx += dbx
                        by += dby
                        bz += dbz
                    end
                    acc_R += (bx * cp + by * sp) * wm
                    acc_φ += (-bx * sp + by * cp) * wm
                    acc_Z += bz * wm
                end
                B_R[i], B_Z[i], B_φ[i] = acc_R, acc_Z, -h * acc_φ
            end
        end
    end
    return (; B_R, B_Z, B_φ)
end

# Deduplicated (R, Z) wire samples spaced ≤ R/256 along each active filament segment
function _wire_samples(coil_sets::Vector{CoilSet})
    wires = Tuple{Float64,Float64}[]
    for cs in coil_sets, j in 1:cs.ncoil, k in 1:cs.s, i in 1:(cs.nsec-1)
        iszero(cs.currents[j] * cs.nw) && continue
        a, b = (cs.x[j, k, i], cs.y[j, k, i], cs.z[j, k, i]), (cs.x[j, k, i+1], cs.y[j, k, i+1], cs.z[j, k, i+1])
        ns = max(1, ceil(Int, 256 * hypot((b .- a)...) / max(min(hypot(a[1], a[2]), hypot(b[1], b[2])), 1e-6)))
        append!(wires, (p = a .+ (s / ns) .* (b .- a); (hypot(p[1], p[2]), p[3])) for s in 0:ns)
    end
    return unique!(rz -> round.(rz; digits=6), wires)
end

# Warn when > 5% (L2) of a non-noise (share > 1e-3) toroidal-n coil B·n̂ falls outside m_low:m_high
function _warn_coil_truncation(bn::Matrix{Float64}, grid::BoundaryGrid, n::Int, m_low::Int, m_high::Int)
    M, N = grid.mtheta, grid.nzeta
    area = [2π * grid.R[i] * hypot(grid.dR_dtheta[i], grid.dZ_dtheta[i]) for i in 1:M]
    bn_n = bn * (cis.(n .* (2π .* (0:(N-1)) ./ N)) .* (2 / N))
    total = norm(bn_n ./ area)
    (iszero(total) || total * sqrt(N / 2) / norm(bn ./ area) <= 1e-3) && return nothing
    spec = fft(bn_n)
    part(keep) = norm(ifft([keep(k <= M ÷ 2 ? k : k - M) ? spec[k+1] : zero(ComplexF64) for k in 0:(M-1)]) ./ area) / total
    out = part(m -> !(m_low <= m <= m_high))
    out > 0.05 || return nothing
    side, knob = part(<(m_low)) >= part(>(m_high)) ? ("below m = $m_low", "delta_mlow") : ("above m = $m_high", "delta_mhigh")
    @warn "Truncating n = $n coil forcing to m = $m_low:$m_high leaves a $(round(100out; digits=1))% B·n̂ residual on the boundary " *
          "(mostly $side); raise $knob in [ForceFreeStates]."
end

"""
    compute_coil_forcing_modes!(forcing_modes, coil_sets, equil, cfg, n, m_low, m_high; psi, verbose)

Top-level entry point: compute Fourier mode amplitudes of the normal magnetic flux from all
coil sets on the plasma boundary — a [`CoilForcingGrid`](@ref) at `psi` followed by
[`coil_forcing_modes`](@ref) over the whole assembly in one Biot-Savart pass.

Output amplitudes are in unit-norm convention (= Fortran `Phi_x`) and drive a plasma response
directly. `forcing_modes` is overwritten with the result; warns when > 5% of `B·n̂` lies outside `m_low:m_high`.
"""
function compute_coil_forcing_modes!(
    forcing_modes::Vector{ForcingMode},
    coil_sets::Vector{CoilSet},
    equil::Equilibrium.PlasmaEquilibrium,
    cfg::CoilConfig,
    n::Int,
    m_low::Int,
    m_high::Int;
    psi::Float64=equil.rzphi_xs[end],   # outermost computed surface (psihigh), not ψ_N=1 — see sample_boundary_grid
    verbose::Bool=false
)
    forcing_grid = CoilForcingGrid(equil, cfg, n; psi)
    verbose && @info "Computing coil forcing modes: mtheta=$(forcing_grid.grid.mtheta), nzeta=$(forcing_grid.grid.nzeta), n=$n, m=$m_low:$m_high, psi=$psi"

    bn = _coil_bn(coil_sets, forcing_grid; verbose)
    modes = fourier_decompose_bn(bn, forcing_grid.grid, n, m_low, m_high)
    _warn_coil_truncation(bn, forcing_grid.grid, n, m_low, m_high)

    empty!(forcing_modes)
    append!(forcing_modes, modes)

    verbose && @info "  Computed $(length(modes)) forcing modes for n=$n"
end

"""
    convert_forcing_normalization(modes, from_tag, equil, n, m_out; psi, mtheta) -> Vector{ForcingMode}

Convert `ForcingMode` amplitudes from `from_tag` normalization to the internal
unit-norm convention (= Fortran `Phi_x`) that `perturbed_equilibrium` applies the plasma response to.

If `from_tag == "sfl_flux_Wb"`, the user has provided amplitudes in the 2π-angle
SFL-flux convention. These are scaled by (2π)² to reach unit-norm, keeping their harmonics.

If `from_tag == "normal_field_T"`, the amplitudes represent Fourier modes of B·n̂
in Tesla (2π-angle convention). Conversion to unit-norm Phi_x:

  - Inverse-Fourier reconstruct B·n̂(θ) from every harmonic in the file
  - Multiply pointwise by the area weight J|∇ψ| (`Equilibrium.compute_jac_delpsi`)
  - Fourier transform onto every harmonic in `m_out`

This conversion is a mode-mixing operation because J|∇ψ| varies poloidally, so the flux has
sidebands beyond the file's own harmonics; `m_out` should be the run's full range. Each output
harmonic is an exact projection of the full product, so a file wider than `m_out` loses nothing.
The θ grid is widened past `mtheta` when the harmonics would otherwise alias.

The file's spectrum is itself a truncation of the true field, and the missing harmonics would
mix into `m_out` too. Following the last-coefficient rule of thumb for spectral series (Boyd,
*Chebyshev and Fourier Spectral Methods*), the first missing harmonic is taken to be comparable to
the last one kept, so the flux each edge harmonic drives estimates what the truncation loses.
A warning is issued when that exceeds `truncation_tol` of the total flux. Files with fewer than
three harmonics have no edge to judge and are not checked.

## Arguments

  - `modes`: `Vector{ForcingMode}` of one toroidal mode `n` (not modified)
  - `from_tag`: source normalization — `"normal_field_T"`, `"sfl_flux_Wb"`, or `"unit_flux"` for modes already in the
    unit-norm Φ_x convention the response consumes (a run's materialized forcing, recorded for replay)
  - `equil`: `PlasmaEquilibrium` providing boundary geometry
  - `n`: toroidal mode number
  - `m_out`: poloidal harmonics of the converted flux
  - `psi`: flux surface for boundary geometry (default `equil.rzphi_xs[end]`)
  - `mtheta`: minimum θ grid resolution for the conversion (default 256)
  - `truncation_tol`: relative flux change from one edge harmonic that triggers the warning
"""
function convert_forcing_normalization(
    modes::Vector{ForcingMode},
    from_tag::String,
    equil::Equilibrium.PlasmaEquilibrium,
    n::Int,
    m_out::UnitRange{Int};
    psi::Float64=equil.rzphi_xs[end],   # outermost computed surface (psihigh), not ψ_N=1 — see sample_boundary_grid
    mtheta::Int=256,
    truncation_tol::Float64=0.1
)
    from_tag == "unit_flux" && return [ForcingMode(; n=mode.n, m=mode.m, amplitude=mode.amplitude) for mode in modes]
    if from_tag == "sfl_flux_Wb"
        # User provided 2π-angle SFL flux; scale by (2π)² to reach unit-norm (= Phi_x)
        return [ForcingMode(; n=mode.n, m=mode.m, amplitude=(2π)^2 * mode.amplitude) for mode in modes]
    end

    if from_tag != "normal_field_T"
        error("Unknown forcing normalization: \"$from_tag\". Supported: \"normal_field_T\", \"sfl_flux_Wb\", \"unit_flux\".")
    end

    m_in = minimum(mode.m for mode in modes):maximum(mode.m for mode in modes)
    amp = zeros(ComplexF64, length(m_in))
    for mode in modes
        amp[mode.m-first(m_in)+1] = mode.amplitude
    end
    @info "Converting forcing file B·n̂ (normal_field_T) to flux: n=$n, file m=$m_in → run m=$m_out"

    # Keep the product's harmonics, up to |m_in| + |m_out|, well inside the grid's Nyquist limit.
    mtheta = max(mtheta, 4 * maximum(abs, (first(m_in), last(m_in), first(m_out), last(m_out))))
    ft_in = FourierTransforms.FourierTransform(mtheta, length(m_in), first(m_in))
    ft_out = FourierTransforms.FourierTransform(mtheta, length(m_out), first(m_out))
    weight = Equilibrium.compute_jac_delpsi(equil, psi, mtheta)
    to_flux(a) = ft_out(weight .* FourierTransforms.inverse(ft_in, a))
    flux = to_flux(amp)

    if length(modes) >= 3 && norm(flux) > 0
        for idx in (1, length(amp))
            edge = zeros(ComplexF64, length(amp))
            edge[idx] = amp[idx]
            change = norm(to_flux(edge)) / norm(flux)
            change > truncation_tol &&
                @warn "Forcing file n=$n may be truncated: its edge harmonic m=$(m_in[idx]) carries " *
                      "$(round(100change; digits=1))% of the converted flux on m=$m_out, so the harmonics " *
                      "beyond it are likely not negligible. Extend the file's m range."
        end
    end

    return [ForcingMode(; n=n, m=m, amplitude=flux[i]) for (i, m) in enumerate(m_out)]
end

export BoundaryGrid, sample_boundary_grid
export project_normal_flux!, fourier_decompose_bn
export CoilForcingGrid, coil_forcing_modes, coil_field_harmonic
export compute_coil_forcing_modes!
export convert_forcing_normalization
