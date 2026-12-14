# ResonantMatch.jl
#
# Matching result and the 4·msing outer↔inner system (rmatch match_rpec; Wang et al., Phys. Plasmas 27, 122503 (2020), Eq. 11).

"""
    MatchResult

Matching coefficients and matched profiles, found in `result.match`. The profile
fields are empty when the solve kept no Galerkin basis.

## Fields

  - `cout`, `cin`: `(2msing, nef)` outer and inner coefficients.
  - `deltar`: `(msing, 2)` inner-layer Δ per surface, columns (Δ₊, Δ₋) = (interchange, tearing).
  - `forced_eigenvalue`: forced eigenvalue γ = 2πi·n·f per surface.
  - `residual`: relative residual of the linear solve.
  - `penetrated_area_weighted_field`: `(msing, nef)` penetrated 𝒥b^ψ at each layer center over the surface area, in T.
  - `small_coefficients`: `(2msing, nef)` outer small-solution coefficient left and right of each surface, `Δ_EF + Δ_outᵀ·cout`.
  - `xi`, `xi_deriv`: `(mpert, ngrid, nef)` matched outer ξ and ξ′, one column per EF column.
  - `inner_psi`, `inner_xi`, `inner_b`: per surface, the inner ψ grid and the composite ξ_ψ and b^ψ on it; empty unless the
    inner model returns real-ψ profiles (`GGJModel(; solver=:galerkin)` or `GGJModel(; real_profiles=true)`).
  - `inner_params`: per-surface layer parameters used (`GGJParameters`, `CCCParameters`).
  - `model`: the inner-layer model solved, with its backend options.
  - `problem`: the [`MatchProblem`](@ref) solved, with its per-surface η, ρ and rotation.
"""
struct MatchResult{P}
    cout::Matrix{ComplexF64}
    cin::Matrix{ComplexF64}
    deltar::Matrix{ComplexF64}
    forced_eigenvalue::Vector{ComplexF64}
    residual::Float64
    penetrated_area_weighted_field::Matrix{ComplexF64}
    small_coefficients::Matrix{ComplexF64}
    xi::Array{ComplexF64,3}
    xi_deriv::Array{ComplexF64,3}
    inner_psi::Vector{Vector{Float64}}
    inner_xi::Vector{Matrix{ComplexF64}}
    inner_b::Vector{Matrix{ComplexF64}}
    inner_params::Vector{<:InnerLayer.ToroidalLayerParameters}
    model::InnerLayer.InnerLayerModel
    problem::P
end

# Solve the 4·msing system mat·[cout; cin] = rmat (rmatch match_rpec).
function _match_system(dp_raw::AbstractMatrix, dp_ef::AbstractMatrix, deltar::AbstractMatrix)
    msing = size(dp_raw, 1) ÷ 2
    nef = size(dp_ef, 2)
    mat = zeros(ComplexF64, 4msing, 4msing)
    rmat = zeros(ComplexF64, 4msing, nef)
    @views mat[(2msing+1):4msing, 1:2msing] .= transpose(dp_raw)   # Δ_out
    @views rmat[(2msing+1):4msing, :] .= .-dp_ef                 # −Δ_EF
    for ising in 1:msing
        idx1 = 2ising - 1
        idx2 = 2ising
        idx3 = idx1 + 2msing
        idx4 = idx2 + 2msing
        delta1 = deltar[ising, 1]   # Δ₊; unknowns idx3, idx4 (cin rows 2i−1, 2i) are d₊, d₋ (GWP2016 Eqs. 36–37)
        delta2 = deltar[ising, 2]   # Δ₋
        mat[idx1, idx1] = 1
        mat[idx2, idx2] = 1
        mat[idx1, idx3] = -1
        mat[idx1, idx4] = 1
        mat[idx2, idx3] = -1
        mat[idx2, idx4] = -1
        # inner-layer Δ block (match.f signs)
        mat[idx3, idx3] = -delta1
        mat[idx3, idx4] = delta2
        mat[idx4, idx3] = -delta1
        mat[idx4, idx4] = -delta2
    end

    cof = mat \ rmat
    residual = norm(mat * cof - rmat) / max(norm(rmat), 1e-300)
    return cof[1:2msing, :], cof[(2msing+1):4msing, :], residual
end

# Write `m` under SingularSurfaces/Match/, annotated per the metadata contract.
function save_to_hdf5(out_h5::Union{HDF5.File,HDF5.Group}, m::MatchResult)
    return Utilities.with_hdf5_lock() do
        _save_to_hdf5(out_h5, m)
    end
end

function _save_to_hdf5(out_h5::Union{HDF5.File,HDF5.Group}, m::MatchResult)
    g = "SingularSurfaces/Match"
    out_h5["$g/cout"] = m.cout
    out_h5["$g/cin"] = m.cin
    out_h5["$g/Delta_r"] = m.deltar
    out_h5["$g/penetrated_area_weighted_field"] = m.penetrated_area_weighted_field
    out_h5["$g/small_coefficients"] = m.small_coefficients
    out_h5["$g/forced_eigenvalue"] = m.forced_eigenvalue
    # Per-surface inner-layer ξ_ψ(ψ) (match.f intotsol); ragged grids → one dataset pair per surface.
    for i in eachindex(m.inner_psi)
        out_h5["$g/Inner/psi_$i"] = m.inner_psi[i]
        out_h5["$g/Inner/xi_$i"] = m.inner_xi[i]
        out_h5["$g/Inner/b_$i"] = m.inner_b[i]
    end
    out_h5["$g/residual"] = m.residual
    # The layer model's per-surface parameters, the same columns as the Tearing PerSurface group.
    columns = isempty(m.inner_params) ? [] : InnerLayer.layer_parameter_columns(m.inner_params)
    for (name, column) in columns
        out_h5["$g/InnerParams/$name"] = column.values
    end
    a = attrs(out_h5[g])
    a["inner_model"] = InnerLayer.model_name(m.model)
    m.model isa InnerLayer.ToroidalLayerModel && (a["inner_model_options"] = string(m.model.options))
    inner = ["$g/Inner/$(v)_$i" => meta for i in eachindex(m.inner_psi) for (v, meta) in _MATCH_INNER_H5_ANNOTATIONS]
    params = ["$g/InnerParams/$name" => (; column.long_name, column.units, _MATCH_SURF...) for (name, column) in columns]
    Utilities.HDF5Annotations.annotate!(out_h5, vcat(MATCH_H5_ANNOTATIONS, inner, params))
    return nothing
end

# Matching quantities are per unit EF column (the Δ′ EF block's normalization).
const _MATCH_SURF = (; dims=("surface",))
const MATCH_H5_ANNOTATIONS = [
    "SingularSurfaces/Match/cout" =>
        (; long_name="outer-region matching coefficients per surface parity, per unit EF column", dims=("surface_parity", "ef")),
    "SingularSurfaces/Match/cin" =>
        (; long_name="inner-region matching coefficients per surface parity, per unit EF column", dims=("surface_parity", "ef")),
    "SingularSurfaces/Match/Delta_r" =>
        (; long_name="inner-layer Δ per surface and parity, (Δ₊ interchange, Δ₋ tearing)", dims=("surface", "parity")),
    "SingularSurfaces/Match/penetrated_area_weighted_field" =>
        (; long_name="penetrated area-weighted field 𝒥b^ψ/A at each layer center, per unit EF column", units="T", dims=("surface", "ef")),
    "SingularSurfaces/Match/small_coefficients" =>
        (; long_name="matched small-solution coefficient Δ_EF + Δ_outᵀ·cout per surface side, per unit EF column", dims=("surface_parity", "ef")),
    "SingularSurfaces/Match/forced_eigenvalue" => (; long_name="forced eigenvalue γ = 2πi·n·f at each surface", units="rad/s", _MATCH_SURF...),
    "SingularSurfaces/Match/residual" => (; long_name="relative residual of the matching linear solve")
]
const _MATCH_INNER_H5_ANNOTATIONS = [
    "psi" => (; long_name="normalized poloidal flux ψ_N grid across the inner layer of this surface", dims=("inner_psi",)),
    "xi" => (; long_name="composite inner-layer ξ^ψ per unit EF column", dims=("inner_psi", "ef")),
    "b" => (; long_name="composite inner-layer b^ψ per unit EF column", dims=("inner_psi", "ef"))
]
