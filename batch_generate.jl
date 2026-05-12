# ===========================================================================
# batch_generate.jl — Batch Paired Data Generation for End-to-End QSM Training
# ===========================================================================
# Generates paired datasets: (φ_fitted, W_fitted, R2*_fitted) → χ_gt
# using the QSMPhantom toolbox. Designed for fat-suppressed acquisitions.
#
# Usage:
#   julia --project=. batch_generate.jl
#
# Output per sample:
#   phi_fitted.nii   — total field map from phase fitting  (ppm)     [INPUT 1]
#   mag_fitted.nii   — water magnitude from magnitude fitting (a.u.)  [INPUT 2]
#   r2s_fitted.nii   — R2* from magnitude fitting            (s⁻¹)    [INPUT 3]
#   chi_gt.nii       — local susceptibility ground truth     (ppm)    [LABEL]
#   phi_local.nii    — local field map (for physics loss)    (ppm)    [AUX]
#   roi_mask.nii     — ROI binary mask                                [AUX]
#   stats.json       — per-channel normalisation statistics           [META]
#
# Last edited: 2026-05-12
# ===========================================================================

using Pkg
Pkg.activate(joinpath(@__DIR__))
push!(LOAD_PATH, joinpath(@__DIR__, "src"))
using QSMPhantom
using Random, Distributions, CSV, DataFrames, JLD2, Statistics, FFTW, JSON, Printf, Dates

# ====================== User Parameters ======================
const N_SAMPLES          = 5000          # Total number of samples to generate
const OUTPUT_ROOT         = joinpath(@__DIR__, "dataset")
const OUTPUT_DATA         = joinpath(OUTPUT_ROOT, "data")
const SEED                = 42           # Random seed for reproducibility
const SAVE_RAW_SIGNAL     = false        # Set true to save raw multi-echo .nii (large)
const STATS_SUBSET        = 500          # First N samples used for normalisation stats

# Acquisition defaults
const B0                  = 3.0          # Field strength (T)
const GYRO                = 2π * 42.58   # Gyromagnetic ratio (2π * MHz/T)
const GAMMA_B0            = GYRO * B0    # 2π * 127.74 rad/(s·ppm)

# Randomisation ranges
const CHI_STD_FRAC        = 0.30         # ±30% multiplicative noise on χ values
const R2S_STD_FRAC        = 0.30         # ±30% multiplicative noise on R2* values
const SIGMA_PV_RANGE      = (0.3, 0.9)   # Partial volume Gaussian sigma (voxels)
const RBW_RANGE           = (100.0, 600.0)  # Receiver bandwidth range (Hz/px)
const AIR_CHI_RANGE       = (8.0, 10.0)  # External air susceptibility range (ppm)

# Case mixing: healthy=0.6, iron_overload=0.25, pathological_lobe=0.15
const CASE_WEIGHTS        = [0.6, 0.25, 0.15]
const CASE_NAMES          = ["healthy_subject", "iron_overload", "pathological_lobe"]


# ====================== Phase Unwrapping ======================
function unwrap_1d(phs::Vector{Float64})::Vector{Float64}
    n = length(phs)
    result = copy(phs)
    cum = 0.0
    for i in 2:n
        diff = phs[i] - phs[i-1]
        cum += round((diff - cum) / (2π)) * 2π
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


# ====================== Water Signal Simulation ======================
function simulate_water_signal(
    phi::Array{Float64,3},
    r2star::Array{Float64,3},
    tes_ms::Vector{Float64},
    mask::Array{Float64,3},
    rng::AbstractRNG,
    rBW::Float64=400.0
)::Array{ComplexF64,4}
    wtr_file  = joinpath(@__DIR__, "src", "models", "common", "wtrexp.jld2")
    phs0_file = joinpath(@__DIR__, "src", "models", "common", "phszero.jld2")
    water_mag_base = jldopen(wtr_file, "r") do f; f["wtrexp"]; end
    phs_zero = jldopen(phs0_file, "r") do f; f["phszero"]; end

    water_mag_base = water_mag_base .* mask
    phs_zero = phs_zero .* mask
    phi = phi .* mask
    r2star = r2star .* mask

    Nx, Ny, Nz = size(phi)
    Nte = length(tes_ms)
    te_s = tes_ms ./ 1000.0

    signal = Array{ComplexF64,4}(undef, Nx, Ny, Nz, Nte)

    base_snr = 1000.0
    base_rbw = 50.0
    snr = base_snr * sqrt(base_rbw / rBW)

    for (ie, te) in enumerate(te_s)
        decay = exp.(-r2star .* te)
        phase_b0 = GAMMA_B0 .* phi .* te
        total_phase = phase_b0 .+ phs_zero
        sig_clean = water_mag_base .* decay .* exp.(1im .* total_phase)
        noise_std = maximum(abs.(sig_clean)) / snr
        noise = noise_std .* (randn(rng, ComplexF64, Nx, Ny, Nz))
        signal[:, :, :, ie] = sig_clean .+ noise
    end
    return signal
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
    base = [12, 23]
    candidates = [21, 9, 8]
    extra = filter(_ -> rand(rng) < 0.5, candidates)
    return Int64.(vcat(base, extra))
end


function random_tes(rng::AbstractRNG)::Vector{Float64}
    tes_sets = [
        [2.30, 4.60, 6.90, 9.20, 11.50],
        [2.34, 4.57, 6.77, 9.14, 11.59],
        [1.8,  3.36, 4.92, 6.48, 8.04, 9.6],
    ]
    return tes_sets[rand(rng, 1:3)]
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
        n_tes        = Int[],
        tes_min_ms   = Float64[],
        tes_max_ms   = Float64[],
        rBW          = Float64[],
        chi_mean_ppm = Float64[],
        chi_std_ppm  = Float64[],
    )

    println("Starting: $N_SAMPLES samples → $OUTPUT_DATA")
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

        # =================== Forward Simulation ===================

        # 1. Local susceptibility
        chi_synth, chi_mask = local_susceptibility_per_tissue(chi_model)
        chi_synth, chi_mask = local_susceptibility_exclude(chi_synth, chi_mask, exclusions)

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

        # 4. Demean & total χ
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

        # 6. Field maps via dipole convolution
        chi_local_padded = anatomical_padding(chi_local)
        chi_total_padded = anatomical_padding(chi_total)
        phi_local = dipole_convolution(chi_local_padded)
        phi_total = dipole_convolution(chi_total_padded)
        phi_local = anatomical_unpadding(phi_local)
        phi_total = anatomical_unpadding(phi_total)

        # 7. Simulate noisy multi-echo water signal
        signal_complex = simulate_water_signal(
            phi_total, r2star_synth, tes_ms, chi_mask, rng, rBW)

        # 8. FIT features from noisy signal (same as inference pipeline)
        phi_fitted, mag_fitted, r2s_fitted = fit_signal_from_noisy(
            signal_complex, tes_ms, chi_mask)

        # =================== Save outputs ===================
        sample_dir = joinpath(OUTPUT_DATA, sample_id)
        mkpath(sample_dir)

        save_nii(phi_fitted, sample_dir, "phi_fitted.nii")
        save_nii(mag_fitted, sample_dir, "mag_fitted.nii")
        save_nii(r2s_fitted, sample_dir, "r2s_fitted.nii")
        save_nii(chi_local,  sample_dir, "chi_gt.nii")
        save_nii(phi_local,  sample_dir, "phi_local.nii")
        save_nii(chi_mask,   sample_dir, "roi_mask.nii")

        if SAVE_RAW_SIGNAL
            save_nii(abs.(signal_complex),  sample_dir, "water_mag_raw.nii")
            save_nii(angle.(signal_complex), sample_dir, "water_phs_raw.nii")
        end

        # Accumulate stats
        if i <= STATS_SUBSET
            m = chi_mask .> 0
            append!(phi_accum, phi_fitted[m])
            append!(mag_accum, mag_fitted[m])
            append!(r2s_accum, r2s_fitted[m])
            append!(chi_accum, chi_local[m])
        end

        # Track metadata
        push!(index_df, (
            sample_id, case_name,
            length(tes_ms),
            round(minimum(tes_ms), digits=2),
            round(maximum(tes_ms), digits=2),
            round(rBW, digits=1),
            round(mean(chi_local[chi_mask .> 0]), digits=6),
            round(std(chi_local[chi_mask .> 0]), digits=6),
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
    )

    stats_path = joinpath(OUTPUT_ROOT, "stats.json")
    open(stats_path, "w") do f
        JSON.print(f, stats, 2)
    end

    CSV.write(joinpath(OUTPUT_ROOT, "index.csv"), index_df)

    elapsed_total = time() - t_start
    println("\n" + "="^60)
    println("Done! $N_SAMPLES samples in $(round(elapsed_total, digits=1))s")
    println("Stats → $stats_path")
    println("  φ_fitted:  mean=$(round(stats["phi_mean"], digits=4)), std=$(round(stats["phi_std"], digits=4))")
    println("  mag_fitted: mean=$(round(stats["mag_mean"], digits=4)), std=$(round(stats["mag_std"], digits=4))")
    println("  r2s_fitted: mean=$(round(stats["r2s_mean"], digits=1)),  std=$(round(stats["r2s_std"], digits=1))")
    println("  χ_gt:       mean=$(round(stats["chi_mean"], digits=4)), std=$(round(stats["chi_std"], digits=4))")
    println("="^60)
end

main()
