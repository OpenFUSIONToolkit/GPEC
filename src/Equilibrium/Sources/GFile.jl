"""
    _read_1d_gfile_format(lines_block, num_values) -> Vector{Float64}

Parse `num_values` reals from Fortran fixed-width (16-character) fields in `lines_block`, warning on
unparsable fields or a short read.
"""
function _read_1d_gfile_format(lines_block::Vector{String}, num_values::Int)
    data_str = join(lines_block)
    field_width = 16
    parsed_values = Float64[]
    num_read = 0

    # Only whole fields
    safe_len = (length(data_str) ÷ field_width) * field_width
    for i in 1:field_width:safe_len
        num_read >= num_values && break
        val_str = strip(@view(data_str[i:(i+field_width-1)]))
        if !isempty(val_str)
            try
                push!(parsed_values, parse(Float64, val_str))
                num_read += 1
            catch e
                @warn "Parsing error for substring: '$val_str'. Error: $e. Skipping."
            end
        end
    end

    if num_read < num_values
        @warn "Expected $num_values values, but only read $num_read."
    end
    return parsed_values
end

"""
    gfile_fpol_single_precision(filename) -> Bool

Whether the g-file's FPOL column was written in single precision: every value lies within 1e-8
(relative) of its Float32 rounding. Double-precision values printed to the format's ten digits
sit about 1.5e-8 from it on average, so a whole column below 1e-8 is single precision.
"""
function gfile_fpol_single_precision(filename::AbstractString)
    lines = readlines(filename)
    nw = parse(Int, split(lines[1])[end-1])
    fpol = _read_1d_gfile_format(lines[6:(5+cld(nw, 5))], nw)
    return all(f -> abs(Float64(Float32(f)) - f) <= 1e-8 * abs(f), fpol)
end

"""
    read_efit(config::EquilibriumConfig) -> DirectRunInput

Parse the EFIT g-file `config.eq_filename` into the 1D profile spline and 2D ψ(R, Z) interpolant
for the direct solver.
"""
function read_efit(config::EquilibriumConfig)
    @info "Processing EFIT g-file: $(config.eq_filename)"
    lines = readlines(config.eq_filename)

    # --- Parse Header ---
    header1_parts = split(lines[1])
    nw = parse(Int, header1_parts[end-1])
    nh = parse(Int, header1_parts[end])
    @info "Parsed from header: nw=$nw, nh=$nh"

    header_vals = _read_1d_gfile_format(lines[2:5], 20)
    rdim, zdim, rcentr, rleft, zmid = header_vals[1:5]
    rmaxis, zmaxis, simag, sibry = header_vals[6:9]
    ip_sign = Int(sign(header_vals[11]))  # the g-file's plasma current; its sign sets the helicity
    ip_sign == 0 && (ip_sign = 1)

    # --- Parse Data Blocks ---
    current_line_idx = 6
    function parse_block(num_pts)
        num_lines = ceil(Int, num_pts / 5)
        block = lines[current_line_idx:(current_line_idx+num_lines-1)]
        data = _read_1d_gfile_format(block, num_pts)
        current_line_idx += num_lines
        return data
    end

    fpol_data = parse_block(nw)
    fpol_sign = Int(sign(fpol_data[end]))  # sign of toroidal field (before abs is applied below)
    pres_data = parse_block(nw)
    ffprime_data = parse_block(nw)
    pprime_data = parse_block(nw)
    psi_flat_vec = parse_block(nw * nh)
    qprof_data = parse_block(nw)

    psi_rz = reshape(psi_flat_vec, nw, nh)

    # The boundary and limiter contours follow as `nbbbs limitr` and interleaved (R, Z) pairs; older files may stop before them.
    boundary_rz, limiter_rz = zeros(0, 2), zeros(0, 2)
    counts = current_line_idx <= length(lines) ? tryparse.(Int, split(lines[current_line_idx])) : Int[]
    if length(counts) == 2 && !any(isnothing, counts)
        nbbbs, limitr = counts
        # Read 16-character fields line by line, so a limiter that does not start on a new line is read correctly too.
        tail = Float64[]
        for line in lines[(current_line_idx+1):end]
            isascii(line) || break
            for i in 1:16:(length(line)-15)
                v = tryparse(Float64, strip(line[i:(i+15)]))
                v === nothing || push!(tail, v)
            end
            length(tail) >= 2 * (nbbbs + limitr) && break
        end
        if length(tail) >= 2 * (nbbbs + limitr)
            nbbbs > 0 && (boundary_rz = permutedims(reshape(tail[1:(2nbbbs)], 2, nbbbs)))
            limitr > 0 && (limiter_rz = permutedims(reshape(tail[(2nbbbs+1):(2nbbbs+2limitr)], 2, limitr)))
        else
            @warn "g-file ends after $(length(tail)) of $(2 * (nbbbs + limitr)) boundary and limiter values; contours not read."
        end
    end

    # --- Create 1D Profile Spline (sq_in) ---
    psi_norm_grid = range(0.0, 1.0; length=nw)
    sq_fs_nodes = hcat(
        abs.(fpol_data),
        max.(pres_data .* mu0, 0.0),
        qprof_data,
        sqrt.(psi_norm_grid)
    )
    sq_xs = collect(psi_norm_grid)
    sq_in = cubic_interp(sq_xs, Series(sq_fs_nodes); extrap=ExtendExtrap())

    # --- Process and Normalize 2D Psi Data ---
    psio_signed = sibry - simag
    psi_proc = (sibry .- psi_rz)
    psio = abs(psio_signed)
    # Ensure psi at the magnetic axis is positive relative to the boundary
    if psio_signed < 0.0
        psi_proc .*= -1.0
    end

    # --- Create 2D Psi interpolant (psi_in) ---
    r_grid = range(rleft, rleft + rdim; length=nw)
    z_grid = range(zmid - zdim / 2, zmid + zdim / 2; length=nh)
    rmin, rmax = extrema(r_grid)
    zmin, zmax = extrema(z_grid)

    psi_in_xs = collect(r_grid)
    psi_in_ys = collect(z_grid)
    psi_in = cubic_interp((psi_in_xs, psi_in_ys), psi_proc; extrap=ExtendExtrap())

    # Raw arrays that rebuild sq_in and psi_in, so a rerun from gpec.h5 skips the g-file parse
    ingest = DirectIngest(sq_xs, sq_fs_nodes, psi_in_xs, psi_in_ys, psi_proc, rmin, rmax, zmin, zmax, psio, fpol_sign, ip_sign, boundary_rz, limiter_rz)

    return DirectRunInput(config, sq_in, psi_in, psi_in_xs, psi_in_ys, rmin, rmax, zmin, zmax, psio, fpol_sign, ip_sign, ingest)
end
