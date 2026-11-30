# ===========================================================================
# batch_generate.jl - Batch Paired Data Generation for End-to-End QSM Training
# ===========================================================================
# Generates paired datasets: (phi_fitted, mag_fitted, r2s_fitted) -> chi_gt
# using the QSMPhantom toolbox. Designed for realistic abdominal acquisitions,
# including water+fat signal contamination.
#
# Usage:
#   julia --project=. batch_generate.jl
#
# Output per sample:
#   phi_fitted.nii   - total field map from phase fitting  (ppm)     [INPUT 1]
#   mag_fitted.nii   - apparent magnitude from magnitude fitting (a.u.) [INPUT 2]
#   r2s_fitted.nii   - R2* from magnitude fitting            (s^-1)    [INPUT 3]
#   chi_gt.nii       - local susceptibility ground truth     (ppm)    [LABEL]
#   phi_local.nii    - local field map (for physics loss)    (ppm)    [AUX]
#   roi_mask.nii     - ROI binary mask                                [AUX]
#   stats.json       - per-channel normalisation statistics           [META]
#
# Last edited: 2026-05-12
# ===========================================================================

push!(LOAD_PATH, joinpath(@__DIR__, "src"))
using QSMPhantom
using Random, Distributions, CSV, DataFrames, JLD2, Statistics, FFTW, ImageFiltering, JSON, Printf, Dates, CodecZlib

# ====================== User Parameters ======================
const N_SAMPLES          = 3000          # Total number of samples to generate
const OUTPUT_ROOT         = joinpath(@__DIR__, "dataset")
const OUTPUT_DATA         = joinpath(OUTPUT_ROOT, "data")
const SEED                = 42           # Random seed for reproducibility
const SAVE_RAW_SIGNAL     = false        # Set true to save raw multi-echo .nii (large)
const SAVE_PDFF           = false        # Set true to save synthetic PDFF maps for QC/debug
const STATS_SUBSET        = 500          # First N samples used for normalisation stats
const OUTPUT_SIZE         = (240, 240, 40)  # Match real mag/ph.nii matrix size
const VOXEL_SIZE_MM       = (1.4583334, 1.4583334, 2.5)  # Match real scan resolution

# Acquisition defaults
const B0                  = 3.0          # Field strength (T)
const GYRO                = 2*pi * 42.58   # Gyromagnetic ratio (2*pi * MHz/T)
const GAMMA_B0            = GYRO * B0      # 2*pi * 127.74 rad/(s*ppm)

# Randomisation ranges
const CHI_STD_FRAC        = 0.30         # +/-30% multiplicative noise on chi values
const R2S_STD_FRAC        = 0.30         # +/-30% multiplicative noise on R2* values
const SIGMA_PV_RANGE      = (0.3, 0.9)   # Partial volume Gaussian sigma (voxels)
const RBW_RANGE           = (100.0, 600.0)  # Receiver bandwidth range (Hz/px)
const AIR_CHI_RANGE       = (8.0, 10.0)  # External air susceptibility range (ppm)

# Case mixing: 70% normal and 30% abnormal/pathological examples.
const CASE_WEIGHTS        = [0.70, 0.20, 0.10]
const CASE_NAMES          = ["healthy_subject", "iron_overload", "pathological_lobe"]

# Acquisition mixing: mostly realistic water+fat, with a small number of
# fat-suppressed and extreme high-fat/low-SNR cases for robustness.
const SIGNAL_MODE_WEIGHTS = [0.80, 0.10, 0.10]
const SIGNAL_MODE_NAMES   = ["water_fat", "fat_suppressed", "high_fat"]


# ====================== Phase Unwrapping ======================
function unwrap_1d(phs::Vector{Float64})::Vector{Float64}
    n = length(phs)
    result = copy(phs)
    cum = 0.0
    for i in 2:n
        diff = phs[i] - phs[i-1]
        cum += round((diff - cum) / (2*pi)) * 2*pi
        result[i] = phs[i] - cum
    end
    return result
end


# ====================== Signal Fitting ======================
function fit_signal_from_noisy(
    signal_complex::Array{ComplexF64,4},
    tes_ms::Vector{Float64},
    mask::Array{Float64,3}
)::Tuple{Array{Float64,3}, Array{Float64,3}, Array{Float64,3}}
    Nx, Ny, Nz, Nte = size(signal_complex)
    te_s = tes_ms ./ 1000.0

    phi_fitted = zeros(Float64, Nx, Ny, Nz)
    mag_fitted = zeros(Float64, Nx, Ny, Nz)
    r2s_fitted = zeros(Float64, Nx, Ny, Nz)

    X = hcat(ones(Nte), te_s)
    XtX_inv = inv(X' * X)

    mask_idx = findall(mask .> 0)

    for idx in mask_idx
        ix, iy, iz = idx[1], idx[2], idx[3]
        s = signal_complex[ix, iy, iz, :]
        mags = abs.(s)
        maximum(mags) < 1e-8 && continue

        # Phase fitting
        phs = angle.(s)
        phs_unwrapped = unwrap_1d(phs)
        beta_phase = XtX_inv * (X' * phs_unwrapped)
        phi_fitted[ix, iy, iz] = beta_phase[2] / GAMMA_B0

        # Magnitude fitting (weighted LS, fallback to unweighted)
        weights = mags .^ 2
        weights ./= sum(weights)
        log_mags = log.(max.(mags, 1e-10))
        XtWX = X' * (weights .* X)
        try
            XtWX_inv_w = inv(XtWX + 1e-6 * I)
            beta_mag = XtWX_inv_w * (X' * (weights .* log_mags))
            mag_fitted[ix, iy, iz] = exp(beta_mag[1])
            r2s_fitted[ix, iy, iz] = max(0.0, -beta_mag[2])
        catch
            beta_mag = XtX_inv * (X' * log_mags)
            mag_fitted[ix, iy, iz] = exp(beta_mag[1])
            r2s_fitted[ix, iy, iz] = max(0.0, -beta_mag[2])
        end
    end

    r2s_fitted .= clamp.(r2s_fitted, 0.0, 2000.0)
    phi_fitted .= clamp.(phi_fitted, -20.0, 20.0)
    return phi_fitted, mag_fitted, r2s_fitted
end


# ====================== Water+Fat Signal Simulation ======================
function random_signal_recipe(rng::AbstractRNG)
    mode_idx = rand(rng, Categorical(SIGNAL_MODE_WEIGHTS))
    mode = SIGNAL_MODE_NAMES[mode_idx]

    if mode == "fat_suppressed"
        fat_scale = rand(rng, Uniform(0.00, 0.08))
        snr_scale = rand(rng, Uniform(0.95, 1.20))
    elseif mode == "high_fat"
        fat_scale = rand(rng, Uniform(0.75, 1.25))
        snr_scale = rand(rng, Uniform(0.55, 0.90))
    else
        fat_scale = rand(rng, Uniform(0.20, 0.55))
        snr_scale = rand(rng, Uniform(0.85, 1.15))
    end

    return (
        mode = mode,
        water_scale = rand(rng, Uniform(0.90, 1.10)),
        fat_scale = fat_scale,
        snr_scale = snr_scale,
        n_peaks = rand(rng, [6, 7, 9]),
    )
end


function simulate_water_fat_signal(
    phi::Array{Float64,3},
    r2star::Array{Float64,3},
    tes_ms::Vector{Float64},
    mask::Array{Float64,3},
    rng::AbstractRNG,
    rBW::Float64,
    recipe
)::Tuple{Array{ComplexF64,4}, Array{Float64,3}}
    wtr_file  = joinpath(@__DIR__, "src", "models", "common", "wtrexp.jld2")
    fat_file  = joinpath(@__DIR__, "src", "models", "common", "fatexp.jld2")
    phs0_file = joinpath(@__DIR__, "src", "models", "common", "phszero.jld2")
    water_mag_base = jldopen(wtr_file, "r") do f; f["wtrexp"]; end
    fat_mag_base   = jldopen(fat_file, "r") do f; f["fatexp"]; end
    phs_zero       = jldopen(phs0_file, "r") do f; f["phszero"]; end

    out_dims = size(phi)
    water_mag_base = match_phantom_template(abs.(water_mag_base), out_dims)
    fat_mag_base   = match_phantom_template(abs.(fat_mag_base), out_dims)
    phs_zero       = match_phantom_template(real.(phs_zero), out_dims)

    water_mag_base = recipe.water_scale .* abs.(water_mag_base) .* mask
    fat_mag_base   = recipe.fat_scale   .* abs.(fat_mag_base)   .* mask
    phs_zero       = phs_zero .* mask
    phi = phi .* mask
    r2star = r2star .* mask

    Nx, Ny, Nz = size(phi)
    Nte = length(tes_ms)
    te_s = tes_ms ./ 1000.0
    fat_amps, fat_freqs = fat_peaks(recipe.n_peaks)

    signal = Array{ComplexF64,4}(undef, Nx, Ny, Nz, Nte)
    pdff = fat_mag_base ./ max.(water_mag_base .+ fat_mag_base, eps(Float64))
    pdff .= clamp.(pdff, 0.0, 1.0)

    base_snr = 1000.0
    base_rbw = 50.0
    snr = base_snr * sqrt(base_rbw / rBW) * recipe.snr_scale

    for (ie, te) in enumerate(te_s)
        decay = exp.(-r2star .* te)
        base_phase = GAMMA_B0 .* phi .* te .+ phs_zero
        water_clean = water_mag_base .* decay .* exp.(1im .* base_phase)

        fat_component = zeros(ComplexF64, Nx, Ny, Nz)
        for (amp, freq_ppm) in zip(fat_amps, fat_freqs)
            fat_phase = GAMMA_B0 * freq_ppm * te
            fat_component .+= amp .* exp.(1im .* (base_phase .+ fat_phase))
        end
        fat_clean = fat_mag_base .* decay .* fat_component

        sig_clean = water_clean .+ fat_clean
        noise_std = maximum(abs.(sig_clean)) / snr
        noise = noise_std .* (randn(rng, ComplexF64, Nx, Ny, Nz))
        signal[:, :, :, ie] = sig_clean .+ noise
    end
    return signal, pdff
end


# ====================== Perturbations & Randomisation ======================
function perturb_csv_model!(model::Matrix{Float64}, std_frac::Float64, rng::AbstractRNG)
    nrows, ncols = size(model)
    for c in 1:ncols, r in 1:nrows
        base = model[r, c]
        if abs(base) > 1e-10
            model[r, c] = base * (1.0 + std_frac * randn(rng))
        end
    end
    return model
end


function random_exclusions(rng::AbstractRNG)::Vector{Int64}
    # Always exclude external air. Internal gas pockets are kept uncommon so
    # most training samples look like normal acquisitions rather than masks
    # full of bowel/stomach signal voids.
    base = [23]
    candidates = [(12, 0.10), (9, 0.08), (8, 0.03), (21, 0.02)]
    extra = [tissue for (tissue, p) in candidates if rand(rng) < p]
    return Int64.(vcat(base, extra))
end


function random_tes(rng::AbstractRNG)::Vector{Float64}
    tes_sets = [
        [5.20, 8.20, 11.20, 14.20],
        [2.30, 4.60, 6.90, 9.20, 11.50],
        [2.34, 4.57, 6.77, 9.14, 11.59],
        [1.8,  3.36, 4.92, 6.48, 8.04, 9.6],
    ]
    return tes_sets[rand(rng, 1:length(tes_sets))]
end


# ====================== Orientation ======================
function orient_like_real_scan(A::Array{T,3}) where {T}
    # The saved NIfTI files do not carry scanner orientation metadata. In the
    # viewer/training convention used with the real scans, dim 1 is displayed
    # left-right and dim 2 is displayed top-bottom. The phantom's native labels
    # use the opposite in-plane axis convention, so swap x/y before saving.
    #
    # Result in axial view: liver left, spleen right, spine bottom.
    return permutedims(A, (2, 1, 3))
end

function orient_like_real_scan(A::Array{T,4}) where {T}
    return permutedims(A, (2, 1, 3, 4))
end


function resample_3d_linear(
    volume::AbstractArray{<:Real,3},
    out_dims::Tuple{Int,Int,Int},
)
    in_dims = size(volume)
    in_dims == out_dims && return Float64.(volume)

    Nx, Ny, Nz = in_dims
    Ox, Oy, Oz = out_dims
    result = zeros(Float64, Ox, Oy, Oz)

    x_scale = Ox == 1 ? 0.0 : (Nx - 1) / (Ox - 1)
    y_scale = Oy == 1 ? 0.0 : (Ny - 1) / (Oy - 1)
    z_scale = Oz == 1 ? 0.0 : (Nz - 1) / (Oz - 1)

    for iz in 1:Oz, iy in 1:Oy, ix in 1:Ox
        sx_f = 1.0 + (ix - 1) * x_scale
        sy_f = 1.0 + (iy - 1) * y_scale
        sz_f = 1.0 + (iz - 1) * z_scale

        x0 = floor(Int, sx_f); x1 = min(x0 + 1, Nx)
        y0 = floor(Int, sy_f); y1 = min(y0 + 1, Ny)
        z0 = floor(Int, sz_f); z1 = min(z0 + 1, Nz)

        wx = sx_f - x0; wy = sy_f - y0; wz = sz_f - z0

        result[ix, iy, iz] = (
            (1 - wx) * (1 - wy) * (1 - wz) * volume[x0, y0, z0] +
            wx       * (1 - wy) * (1 - wz) * volume[x1, y0, z0] +
            (1 - wx) * wy       * (1 - wz) * volume[x0, y1, z0] +
            wx       * wy       * (1 - wz) * volume[x1, y1, z0] +
            (1 - wx) * (1 - wy) * wz       * volume[x0, y0, z1] +
            wx       * (1 - wy) * wz       * volume[x1, y0, z1] +
            (1 - wx) * wy       * wz       * volume[x0, y1, z1] +
            wx       * wy       * wz       * volume[x1, y1, z1]
        )
    end
    return result
end


function orient_and_resample(A::Array{T,3}; mask::Bool=false) where {T}
    B = orient_like_real_scan(A)
    C = resample_3d_linear(B, OUTPUT_SIZE)
    return mask ? Float64.(C .> 0.5) : C
end


function match_phantom_template(A::AbstractArray{<:Real,3}, out_dims::Tuple{Int,Int,Int})
    B = orient_like_real_scan(Float64.(A))
    return size(B) == out_dims ? B : resample_3d_linear(B, out_dims)
end


# ====================== Elastic Deformation ======================
# Uses Gaussian-smoothed random noise to create smooth, realistic anatomical
# variation between samples.  Two components:
#   1. Global affine (scale + translate) -> different body sizes
#   2. Local elastic deformation -> organ shape variation


function generate_deformation_field(
    dims::Tuple{Int,Int,Int},
    rng::AbstractRNG;
    scale_range::Tuple{Float64,Float64}=(0.85, 1.18),
    max_elastic::Float64=6.0,
    smooth_sigma::Float64=14.0,
)
    """
    Generate a smooth 3D deformation field.

    Combines global scaling (simulating different patient sizes / body habitus)
    with local elastic deformation (simulating individual anatomical variation).

    Returns (dx, dy, dz) fields of same shape as input dims.
    Positive dx means a voxel at (x,y,z) samples from (x+dx, y+dy, z+dz) in the
    source volume.
    """
    Nx, Ny, Nz = dims

    # --- 1. Global scaling / body habitus variation ---
    sx = rand(rng, Uniform(scale_range...))  # x-scaling
    sy = rand(rng, Uniform(scale_range...))  # y-scaling
    sz = rand(rng, Uniform(0.92, 1.06))     # z-scaling (less variation)

    # Random translation (up to +/-6 voxels in-plane, +/-3 through-plane)
    tx = rand(rng, -6:6)
    ty = rand(rng, -6:6)
    tz = rand(rng, -3:3)

    # === Index grids ===
    xx = Float64.(1:Nx)
    yy = Float64.(1:Ny)
    zz = Float64.(1:Nz)
    cx, cy, cz = Nx / 2, Ny / 2, Nz / 2

    # Affine displacement: map output coord -> source coord
    # out_coord = scale * (src_coord - center) + center + translation
    # -> src_coord = (out_coord - center - translation) / scale + center
    # -> displacement = src_coord - out_coord
    dx_affine = ((xx' .- cx .- tx) ./ sx .+ cx) .- xx'  # (Nx, 1)
    dy_affine = ((yy  .- cy .- ty) ./ sy .+ cy) .- yy   # (1, Ny)
    dz_affine = ((zz  .- cz .- tz) ./ sz .+ cz) .- zz   # (Nz,)

    dx = repeat(reshape(dx_affine, Nx, 1, 1), 1, Ny, Nz)
    dy = repeat(reshape(dy_affine, 1, Ny, 1), Nx, 1, Nz)
    dz = repeat(reshape(dz_affine, 1, 1, Nz), Nx, Ny, 1)

    # --- 2. Local elastic deformation ---
    # Generate random noise, smooth with Gaussian, scale to max_elastic
    elastic_x = randn(rng, Float64, Nx, Ny, Nz)
    elastic_y = randn(rng, Float64, Nx, Ny, Nz)
    elastic_z = randn(rng, Float64, Nx, Ny, Nz)

    kern_sigma = (smooth_sigma, smooth_sigma, smooth_sigma)
    kern_L = ntuple(_ -> 2 * ceil(Int, 2 * smooth_sigma) + 1, 3)

    elastic_x .= imfilter(elastic_x, KernelFactors.gaussian(kern_sigma, kern_L), "replicate")
    elastic_y .= imfilter(elastic_y, KernelFactors.gaussian(kern_sigma, kern_L), "replicate")
    elastic_z .= imfilter(elastic_z, KernelFactors.gaussian(kern_sigma, kern_L), "replicate")

    # Normalize elastic component to max_elastic
    max_abs_el = max(maximum(abs.(elastic_x)), maximum(abs.(elastic_y)), maximum(abs.(elastic_z)))
    if max_abs_el > 1e-10
        elastic_x .*= max_elastic / max_abs_el
        elastic_y .*= max_elastic / max_abs_el
        elastic_z .*= max_elastic / max_abs_el
    end

    dx .+= elastic_x
    dy .+= elastic_y
    dz .+= elastic_z

    return dx, dy, dz
end


function warp_3d_linear(
    volume::AbstractArray{<:Real,3},
    dx::Array{Float64,3},
    dy::Array{Float64,3},
    dz::Array{Float64,3},
)
    """
    Warp a 3D volume by a displacement field using trilinear interpolation.
    For each output voxel at (x,y,z), samples volume at (x+dx, y+dy, z+dz).
    Boundaries are clamped.
    """
    Nx, Ny, Nz = size(volume)
    result = similar(volume)

    for iz in 1:Nz, iy in 1:Ny, ix in 1:Nx
        # Source coordinate
        sx_f = ix + dx[ix, iy, iz]
        sy_f = iy + dy[ix, iy, iz]
        sz_f = iz + dz[ix, iy, iz]

        # Clamp to [1, size]
        sx_f = clamp(sx_f, 1.0, Float64(Nx) - 1e-10)
        sy_f = clamp(sy_f, 1.0, Float64(Ny) - 1e-10)
        sz_f = clamp(sz_f, 1.0, Float64(Nz) - 1e-10)

        # Integer indices
        x0 = floor(Int, sx_f); x1 = min(x0 + 1, Nx)
        y0 = floor(Int, sy_f); y1 = min(y0 + 1, Ny)
        z0 = floor(Int, sz_f); z1 = min(z0 + 1, Nz)

        # Fractional weights
        wx = sx_f - x0; wy = sy_f - y0; wz = sz_f - z0

        # Trilinear interpolation
        result[ix, iy, iz] = (
            (1 - wx) * (1 - wy) * (1 - wz) * volume[x0, y0, z0] +
            wx       * (1 - wy) * (1 - wz) * volume[x1, y0, z0] +
            (1 - wx) * wy       * (1 - wz) * volume[x0, y1, z0] +
            wx       * wy       * (1 - wz) * volume[x1, y1, z0] +
            (1 - wx) * (1 - wy) * wz       * volume[x0, y0, z1] +
            wx       * (1 - wy) * wz       * volume[x1, y0, z1] +
            (1 - wx) * wy       * wz       * volume[x0, y1, z1] +
            wx       * wy       * wz       * volume[x1, y1, z1]
        )
    end
    return result
end


function apply_deformation_all!(
    chi_local::Array{Float64,3},
    chi_total::Array{Float64,3},
    chi_mask::Array{Float64,3},
    signal_mask::Array{Float64,3},
    r2star::Array{Float64,3},
    rng::AbstractRNG,
)
    """
    Apply the same random elastic deformation to all anatomical arrays.
    Mutates all inputs in-place.

    This ensures every anatomical map (chi, mask, R2*) shares the same
    anatomical warping, keeping the physics relationship intact at every voxel.
    """
    dims = size(chi_local)
    dx, dy, dz = generate_deformation_field(dims, rng)

    chi_local  .= warp_3d_linear(chi_local,  dx, dy, dz)
    chi_total  .= warp_3d_linear(chi_total,  dx, dy, dz)
    chi_mask   .= warp_3d_linear(chi_mask,   dx, dy, dz)
    signal_mask .= warp_3d_linear(signal_mask, dx, dy, dz)
    r2star     .= warp_3d_linear(r2star,     dx, dy, dz)

    # Binarize mask after warping (interpolation makes it float)
    chi_mask .= Float64.(chi_mask .> 0.5)
    signal_mask .= Float64.(signal_mask .> 0.5)
    return nothing
end


# ====================== Main ======================
function main()
    Random.seed!(SEED)
    rng = MersenneTwister(SEED)
    mkpath(OUTPUT_DATA)

    # Load base models
    cases_path = joinpath(@__DIR__, "src", "models")
    base_chi_models = Dict{String, Matrix{Float64}}()
    base_r2s_models = Dict{String, Matrix{Float64}}()
    for case in CASE_NAMES
        base_chi_models[case] = read_csv_model(
            joinpath(cases_path, case, "chi_model.csv"))
        base_r2s_models[case] = read_csv_model(
            joinpath(cases_path, case, "r2s_model.csv"))
    end

    # Accumulators for normalisation statistics
    phi_accum = Float64[]
    mag_accum = Float64[]
    r2s_accum = Float64[]
    chi_accum = Float64[]

    # Index dataframe
    index_df = DataFrame(
        sample_id    = String[],
        case         = String[],
        case_group   = String[],
        n_tes        = Int[],
        tes_min_ms   = Float64[],
        tes_max_ms   = Float64[],
        rBW          = Float64[],
        signal_model = String[],
        n_fat_peaks  = Int[],
        fat_scale    = Float64[],
        pdff_mean    = Float64[],
        pdff_p95     = Float64[],
        chi_mean_ppm = Float64[],
        chi_std_ppm  = Float64[],
    )

    println("Starting: $N_SAMPLES samples -> $OUTPUT_DATA")
    t_start = time()

    for i in 1:N_SAMPLES
        sample_id = @sprintf("sample_%06d", i)

        # --- Randomise case & models ---
        case_idx  = rand(rng, Categorical(CASE_WEIGHTS))
        case_name = CASE_NAMES[case_idx]
        chi_model = deepcopy(base_chi_models[case_name])
        r2s_model = deepcopy(base_r2s_models[case_name])
        perturb_csv_model!(chi_model, CHI_STD_FRAC, rng)
        perturb_csv_model!(r2s_model, R2S_STD_FRAC, rng)

        # --- Randomise acquisition ---
        exclusions  = random_exclusions(rng)
        sigma_pv    = rand(rng, Uniform(SIGMA_PV_RANGE...))
        rBW         = rand(rng, Uniform(RBW_RANGE...))
        air_chi_ppm = rand(rng, Uniform(AIR_CHI_RANGE...))
        tes_ms      = random_tes(rng)
        signal_recipe = random_signal_recipe(rng)

        # =================== Forward Simulation ===================

        # 1. Local susceptibility
        chi_synth, chi_mask = local_susceptibility_per_tissue(chi_model)
        body_mask = copy(chi_mask)
        chi_synth, chi_mask = local_susceptibility_exclude(chi_synth, chi_mask, exclusions)
        signal_mask = signal_recipe.mode == "high_fat" ? copy(chi_mask) : copy(body_mask)

        # 2. Background
        chi_background = background_susceptibility(chi_model, air_chi_ppm, exclusions)

        # 3. Lobe (pathological case only)
        if case_idx == 3
            chi_synth, chi_labels = include_lobe(chi_synth, 0.2, 0.5)
            chi_synth_pv = partial_volume_effect(chi_synth, sigma_pv,
                exclusions=exclusions, tissue_masks=chi_labels)
        else
            chi_synth_pv = partial_volume_effect(chi_synth, sigma_pv,
                exclusions=exclusions)
        end

        # 4. Demean & total chi
        chi_local = demean(chi_synth_pv, chi_mask)
        chi_total = chi_local .+ chi_background

        # 5. R2* map
        r2star_synth, r2star_labels = r2star_per_tissue(r2s_model)
        if case_idx == 3
            r2star_synth, r2star_labels = include_lobe(r2star_synth, 150.0, 850.0,
                tissue_masks=r2star_labels)
        end
        r2star_synth = partial_volume_effect(r2star_synth, 0.8,
            tissue_masks=r2star_labels)

        # 6. Elastic deformation - random anatomy variation
        apply_deformation_all!(
            chi_local, chi_total, chi_mask, signal_mask, r2star_synth, rng)

        # 7. Orient and resample anatomy to the real scan grid.
        # Output grid: 240x240x40, 1.458x1.458x2.5 mm.
        chi_local    = orient_and_resample(chi_local)
        chi_total    = orient_and_resample(chi_total)
        chi_mask     = orient_and_resample(chi_mask, mask=true)
        signal_mask  = orient_and_resample(signal_mask, mask=true)
        r2star_synth = orient_and_resample(r2star_synth)
        roi_mask     = signal_mask

        # 8. Field maps via dipole convolution on the final voxel grid.
        chi_local_padded = anatomical_padding(chi_local)
        chi_total_padded = anatomical_padding(chi_total)
        phi_local = dipole_convolution(chi_local_padded, VOXEL_SIZE_MM)
        phi_total = dipole_convolution(chi_total_padded, VOXEL_SIZE_MM)
        phi_local = anatomical_unpadding(phi_local)
        phi_total = anatomical_unpadding(phi_total)

        # 9. Simulate noisy multi-echo water+fat signal on the final grid.
        signal_complex, pdff = simulate_water_fat_signal(
            phi_total, r2star_synth, tes_ms, roi_mask, rng, rBW, signal_recipe)

        # 10. FIT features from noisy signal (same as inference pipeline)
        phi_fitted, mag_fitted, r2s_fitted = fit_signal_from_noisy(
            signal_complex, tes_ms, roi_mask)

        # =================== Save outputs (.nii.gz) ===================
        sample_dir = joinpath(OUTPUT_DATA, sample_id)
        mkpath(sample_dir)

        # Save all files as .nii, then compress to .nii.gz, delete .nii
        _save_all = [
            (phi_fitted, "phi_fitted"),
            (mag_fitted, "mag_fitted"),
            (r2s_fitted, "r2s_fitted"),
            (chi_local,  "chi_gt"),
            (phi_local,  "phi_local"),
            (roi_mask,   "roi_mask"),
        ]
        if SAVE_PDFF
            push!(_save_all, (pdff, "pdff"))
        end
        for (arr, name) in _save_all
            nii_path = joinpath(sample_dir, name * ".nii")
            gz_path  = joinpath(sample_dir, name * ".nii.gz")
            save_nii(arr, sample_dir, name * ".nii", VOXEL_SIZE_MM)
            open(gz_path, "w") do io
                gz_io = GzipCompressorStream(io)
                write(gz_io, read(nii_path))
                close(gz_io)
            end
            rm(nii_path)
        end

        if SAVE_RAW_SIGNAL
            for (arr, name) in [(abs.(signal_complex), "signal_mag_raw"),
                                (angle.(signal_complex), "signal_phs_raw")]
                nii_path = joinpath(sample_dir, name * ".nii")
                gz_path  = joinpath(sample_dir, name * ".nii.gz")
                save_nii(arr, sample_dir, name * ".nii", VOXEL_SIZE_MM)
                open(gz_path, "w") do io
                    gz_io = GzipCompressorStream(io)
                    write(gz_io, read(nii_path))
                    close(gz_io)
                end
                rm(nii_path)
            end
        end

        # Accumulate stats
        if i <= STATS_SUBSET
            m = roi_mask .> 0
            append!(phi_accum, phi_fitted[m])
            append!(mag_accum, mag_fitted[m])
            append!(r2s_accum, r2s_fitted[m])
            append!(chi_accum, chi_local[m])
        end

        # Track metadata
        push!(index_df, (
            sample_id, case_name, case_idx == 1 ? "normal" : "abnormal",
            length(tes_ms),
            round(minimum(tes_ms), digits=2),
            round(maximum(tes_ms), digits=2),
            round(rBW, digits=1),
            signal_recipe.mode,
            signal_recipe.n_peaks,
            round(signal_recipe.fat_scale, digits=3),
            round(mean(pdff[roi_mask .> 0]), digits=4),
            round(quantile(pdff[roi_mask .> 0], 0.95), digits=4),
            round(mean(chi_local[roi_mask .> 0]), digits=6),
            round(std(chi_local[roi_mask .> 0]), digits=6),
        ))

        # Progress
        if i % 50 == 0 || i == N_SAMPLES
            elapsed = time() - t_start
            rate = i / elapsed
            eta = (N_SAMPLES - i) / rate
            @printf("[%s] %d/%d (%.1f%%)  %.1f samp/s  ETA: %.0fs\n",
                    Dates.format(now(), "HH:MM:SS"),
                    i, N_SAMPLES, 100*i/N_SAMPLES, rate, eta)
        end
    end

    # =================== Compute & save stats ===================
    stats = Dict{String, Any}(
        "phi_mean"   => mean(phi_accum),
        "phi_std"    => std(phi_accum),
        "mag_mean"   => mean(mag_accum),
        "mag_std"    => std(mag_accum),
        "r2s_mean"   => mean(r2s_accum),
        "r2s_std"    => std(r2s_accum),
        "chi_mean"   => mean(chi_accum),
        "chi_std"    => std(chi_accum),
        "gamma_b0"   => GAMMA_B0,
        "b0_tesla"   => B0,
        "output_size" => OUTPUT_SIZE,
        "voxel_size_mm" => VOXEL_SIZE_MM,
        "case_names"  => CASE_NAMES,
        "case_weights" => CASE_WEIGHTS,
        "signal_mode_names" => SIGNAL_MODE_NAMES,
        "signal_mode_weights" => SIGNAL_MODE_WEIGHTS,
    )

    stats_path = joinpath(OUTPUT_ROOT, "stats.json")
    open(stats_path, "w") do f
        JSON.print(f, stats, 2)
    end

    CSV.write(joinpath(OUTPUT_ROOT, "index.csv"), index_df)

    elapsed_total = time() - t_start
    println("\n" * "="^60)
    println("Done! $N_SAMPLES samples in $(round(elapsed_total, digits=1))s")
    println("Stats -> $stats_path")
    println("  phi_fitted:  mean=$(round(stats["phi_mean"], digits=4)), std=$(round(stats["phi_std"], digits=4))")
    println("  mag_fitted: mean=$(round(stats["mag_mean"], digits=4)), std=$(round(stats["mag_std"], digits=4))")
    println("  r2s_fitted: mean=$(round(stats["r2s_mean"], digits=1)),  std=$(round(stats["r2s_std"], digits=1))")
    println("  chi_gt:       mean=$(round(stats["chi_mean"], digits=4)), std=$(round(stats["chi_std"], digits=4))")
    println("="^60)
end

main()
