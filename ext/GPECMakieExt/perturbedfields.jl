# Poloidal R–Z heatmaps of the off-surface magnetic field parts (plasma, coil, total, equilibrium).

const PF = A.PerturbedFields

const _FIELD_COMPONENT_GLYPHS = Dict(
    :B_R => rich("B", subscript("R")),
    :B_Z => rich("B", subscript("Z")),
    :B_phi => rich("B", subscript("φ")),
    :B_abs => "|B|"
)

const _PART_LABELS = Dict(
    :plasma => "Plasma response (exterior)",
    :coil => "Coil (free-space)",
    :total => "Total perturbed",
    :equilibrium => "Equilibrium B₀"
)

# Real physical component [nR × nZ] for one part at machine angle φ, masked inside the control surface for :plasma.
function _field_panel_values(d, part::Symbol, component::Symbol, phi::Float64, n::Union{Nothing,Int})
    X = d.data[part]
    if part === :equilibrium
        if component === :B_abs
            return hypot.(X.B_R, X.B_Z, X.B_phi)
        elseif component === :B_phi
            return -d.helicity .* X.B_phi
        end
        return getproperty(X, component)
    end
    js = n === nothing ? (1:length(d.n)) : [findfirst(==(n), d.n)]
    F = if component === :B_abs
        if length(js) == 1
            j = js[1]
            sqrt.(abs2.(view(X.B_R, :, :, j)) .+ abs2.(view(X.B_Z, :, :, j)) .+ abs2.(view(X.B_phi, :, :, j)))
        else
            BR = sum(j -> real.(view(X.B_R, :, :, j) .* cis(d.n[j] * d.helicity * phi)), js)
            BZ = sum(j -> real.(view(X.B_Z, :, :, j) .* cis(d.n[j] * d.helicity * phi)), js)
            Bp = sum(j -> real.(view(X.B_phi, :, :, j) .* cis(d.n[j] * d.helicity * phi)), js)
            hypot.(BR, BZ, Bp)
        end
    else
        vals = sum(j -> real.(view(getproperty(X, component), :, :, j) .* cis(d.n[j] * d.helicity * phi)), js)
        component === :B_phi ? -d.helicity .* vals : vals
    end
    return part === :plasma ? ifelse.(d.region .== 1, F, NaN) : F
end

# Robust shared colour limit: full peak unless a wire singularity spikes far above the 98th percentile.
function _shared_field_limit(panels)
    mags = Float64[]
    for F in panels, v in F
        isfinite(v) && push!(mags, abs(v))
    end
    isempty(mags) && return 1.0, false
    sort!(mags)
    peak = mags[end]
    q98 = mags[clamp(ceil(Int, 0.98 * length(mags)), 1, length(mags))]
    if q98 > 0 && peak > 5 * q98
        return mags[clamp(ceil(Int, 0.99 * length(mags)), 1, length(mags))], true
    end
    return max(peak, floatmin()), false
end

function PF._plot_perturbed_fields(d, component::Symbol, phi::Float64, n::Union{Nothing,Int})
    return themed() do
        parts = d.parts
        panels = [_field_panel_values(d, p, component, phi, n) for p in parts]
        lim, clipped = _shared_field_limit(panels)
        factor, scale = _power([lim])
        scaled_lim = lim / factor
        glyph = _FIELD_COMPONENT_GLYPHS[component]
        cmap = component === :B_abs ? :viridis : DIVERGING
        colorrange = component === :B_abs ? (0.0, scaled_lim) : (-scaled_lim, scaled_lim)
        cmap_vec = Makie.to_colormap(cmap)
        lowclip = clipped && component !== :B_abs ? cmap_vec[1] : nothing
        highclip = clipped ? cmap_vec[end] : nothing

        np = length(parts)
        R_span = maximum(d.R) - minimum(d.R)
        Z_span = maximum(d.Z) - minimum(d.Z)
        panel_w = clamp(round(Int, 330 * R_span / max(Z_span, 0.2) * 1.3), 260, 420)
        fig = _figure((max(panel_w * np + 130, 440), 460))

        only_eq = parts == [:equilibrium]
        mode_str = only_eq ? "n = 0" : (n === nothing ? (length(d.n) == 1 ? "n = $(d.n[1])" : "n = $(join(d.n, ","))") : "n = $n")
        phase_str = only_eq || (component === :B_abs && (n !== nothing || length(d.n) == 1)) ? "" : ", φ = $(_num(rad2deg(phi)))°"
        R_closed = vcat(d.plasma_R, d.plasma_R[1])
        Z_closed = vcat(d.plasma_Z, d.plasma_Z[1])

        hm_ref = nothing
        for (j, (part, F)) in enumerate(zip(parts, panels))
            title = np == 1 ? rich(_PART_LABELS[part], ": ", glyph, " (", mode_str, phase_str, ")") : _PART_LABELS[part]
            ax = Axis(fig[1, j]; title, aspect=DataAspect(), xlabel="R (m)", ylabel="Z (m)",
                ylabelvisible=j == 1, yticklabelsvisible=j == 1,
                limits=(extrema(d.R), extrema(d.Z)))
            hm = heatmap!(ax, d.R, d.Z, F ./ factor; colormap=cmap, colorrange, lowclip, highclip, nan_color=:transparent)
            lines!(ax, R_closed, Z_closed; color=:black, linewidth=1.5)
            j == 1 && (hm_ref = hm)
        end
        Colorbar(fig[1, np+1], hm_ref; label=rich(glyph, _unit(scale, "T")))
        if np > 1
            Label(fig[0, 1:np], rich("Off-surface ", glyph, " (", mode_str, phase_str, ")"); fontsize=16)
            colgap!(fig.layout, 12)
        end
        fig
    end
end
