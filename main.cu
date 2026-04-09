#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <cufft.h>
#include <cublas_v2.h>
#include <cuda_runtime.h>

#define NFFT         1024
#define HOP          256       // smaller hop = smoother real-time output
#define SAMPLE_RATE  16000
#define MAX_FRAMES   4096

// ─────────────────────────────────────────────────────────────────────────────
// FUSED KERNEL: Kernel 1 (noise suppression) + Kernel 4 (frequency boost)
// Both run in one pass over the spectrum — no extra memory round-trip.
//
// noise_floor : per-bin noise estimate from quiet frames
// voice_gain  : amplification for speech frequencies
// suppress    : gain for confirmed noise bins
// profile     : hearing loss profile (per-bin gain from audiogram)
//               0=flat, use ones array if no hearing loss data
// ─────────────────────────────────────────────────────────────────────────────
__global__ void fused_noise_suppress_and_boost(
    cufftComplex* __restrict__ spectrum,
    const float*  __restrict__ noise_floor,
    const float*  __restrict__ hearing_profile,
    int           n_bins,
    float         sample_rate,
    float         voice_gain,
    float         suppress,
    float         over_sub)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_bins) return;

    float freq = (float)i * sample_rate / (float)(2 * n_bins);
    float real = spectrum[i].x;
    float imag = spectrum[i].y;
    float mag  = sqrtf(real * real + imag * imag) + 1e-9f;
    float phase_r = real  / mag;
    float phase_i = imag  / mag;

    // ── KERNEL 1: Wiener-style noise suppression ──────────────────────────
    float floor_val  = noise_floor[i];
    float snr_est    = fmaxf(mag / (floor_val + 1e-9f) - 1.0f, 0.0f);
    float wiener     = snr_est / (snr_est + 1.0f);           // 0-1 Wiener gain
    // Spectral subtraction floor: never let gain drop below 0.07
    float sub_mag    = fmaxf(mag - over_sub * floor_val, 0.07f * mag);
    // Blend Wiener + subtraction (Wiener is smoother, less musical noise)
    float clean_mag  = 0.6f * wiener * mag + 0.4f * sub_mag;

    // ── KERNEL 1+4 COMBINED: voice amplification by frequency band ────────
    // Each band has a base gain. Hearing profile multiplies on top.
    float band_gain = 0.0f;
    if      (freq <   60.0f)                      band_gain = 0.0f;
    else if (freq <  200.0f)                       band_gain = 0.15f;
    else if (freq <  400.0f)                       band_gain = voice_gain * 1.0f;
    else if (freq <  900.0f)                       band_gain = voice_gain * 1.6f;
    else if (freq < 2000.0f)                       band_gain = voice_gain * 2.0f;
    else if (freq < 3000.0f)                       band_gain = voice_gain * 1.7f;
    else if (freq < 4000.0f)                       band_gain = voice_gain * 1.3f;
    else if (freq < 5500.0f)                       band_gain = 0.35f;
    else                                           band_gain = 0.0f;

    // ── KERNEL 4: Hearing loss compensation ──────────────────────────────
    // hearing_profile[i] = extra gain needed at this frequency
    // from patient audiogram (1.0 = no loss, 2.0 = needs 6dB boost)
    float hearing_gain = hearing_profile[i];

    // ── Final gain: clean magnitude × band gain × hearing profile ─────────
    float final_mag  = clean_mag * band_gain * hearing_gain;

    // Restore phase
    spectrum[i].x = final_mag * phase_r;
    spectrum[i].y = final_mag * phase_i;
}

// ─────────────────────────────────────────────────────────────────────────────
// Noise floor estimator kernel
// Runs once at startup on the first N_NOISE_FRAMES frames of audio
// to build the per-bin noise profile
// ─────────────────────────────────────────────────────────────────────────────
__global__ void estimate_noise_floor_kernel(
    const cufftComplex* __restrict__ spectrum,
    float*              __restrict__ noise_floor,
    int                 n_bins,
    float               alpha)          // smoothing: 0.05-0.1
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_bins) return;

    float r   = spectrum[i].x;
    float im  = spectrum[i].y;
    float mag = sqrtf(r*r + im*im);

    // Exponential moving average of noise magnitude
    noise_floor[i] = alpha * mag + (1.0f - alpha) * noise_floor[i];
}

#define CUDA_CHECK(call) do {                                           \
    cudaError_t _e = (call);                                           \
    if (_e != cudaSuccess) {                                           \
        fprintf(stderr, "CUDA %s:%d — %s\n",                          \
                __FILE__, __LINE__, cudaGetErrorString(_e));           \
        exit(EXIT_FAILURE);                                            \
    }                                                                  \
} while(0)

// ─────────────────────────────────────────────────────────────────────────────
// MAIN ENTRY POINT called from Python
// input_audio    : raw microphone float32 samples
// output_audio   : enhanced float32 samples
// hearing_profile: per-bin gain array from audiogram (length = NFFT/2+1)
// N              : number of samples
// voice_gain     : speech band amplification (try 3.0-5.0)
// suppress       : noise bin residual gain  (try 0.03-0.06)
// over_sub       : spectral subtraction strength (try 1.0-1.3)
// noise_adapt    : 1 = keep updating noise floor, 0 = fixed from first chunk
// ─────────────────────────────────────────────────────────────────────────────
extern "C" void process_realtime_audio(
    const float* input_audio,
    float*       output_audio,
    const float* hearing_profile_h,
    int          N,
    float        voice_gain,
    float        suppress,
    float        over_sub,
    int          noise_adapt)
{
    int    n_bins       = NFFT / 2 + 1;
    size_t complex_size = sizeof(cufftComplex) * n_bins;
    size_t frame_size   = sizeof(float) * NFFT;
    size_t profile_size = sizeof(float) * n_bins;

    // Device buffers
    float*        d_input          = NULL;
    float*        d_output         = NULL;
    cufftComplex* d_freq           = NULL;
    float*        d_noise_floor    = NULL;
    float*        d_hearing_profile= NULL;

    CUDA_CHECK(cudaMalloc(&d_input,           frame_size));
    CUDA_CHECK(cudaMalloc(&d_output,          frame_size));
    CUDA_CHECK(cudaMalloc(&d_freq,            complex_size));
    CUDA_CHECK(cudaMalloc(&d_noise_floor,     profile_size));
    CUDA_CHECK(cudaMalloc(&d_hearing_profile, profile_size));

    // Upload hearing profile
    CUDA_CHECK(cudaMemcpy(d_hearing_profile, hearing_profile_h,
                          profile_size, cudaMemcpyHostToDevice));

    // Initialise noise floor to small value
    CUDA_CHECK(cudaMemset(d_noise_floor, 0, profile_size));

    // cuFFT plans
    cufftHandle plan_fwd, plan_inv;
    cufftPlan1d(&plan_fwd, NFFT, CUFFT_R2C, 1);
    cufftPlan1d(&plan_inv, NFFT, CUFFT_C2R, 1);

    // cuBLAS
    cublasHandle_t blas;
    cublasCreate(&blas);

    // CUDA events for timing
    cudaEvent_t ev_start, ev_stop;
    cudaEventCreate(&ev_start);
    cudaEventCreate(&ev_stop);

    // Hann window (computed once on host)
    float hann[NFFT];
    for (int i = 0; i < NFFT; i++)
        hann[i] = 0.5f * (1.0f - cosf(2.0f * 3.14159265f * i / (NFFT - 1)));

    // Overlap-add output buffer
    float* ola  = (float*)calloc(N + NFFT, sizeof(float));
    float* wsum = (float*)calloc(N + NFFT, sizeof(float));

    int n_frames      = (N - NFFT) / HOP + 1;
    int threads       = 256;
    int blocks        = (n_bins + threads - 1) / threads;
    int noise_frames  = 10;    // first 10 frames used to build noise model

    cudaEventRecord(ev_start);

    for (int f = 0; f < n_frames; f++) {
        int offset = f * HOP;

        // Apply Hann window
        float windowed[NFFT];
        for (int i = 0; i < NFFT; i++)
            windowed[i] = input_audio[offset + i] * hann[i];

        CUDA_CHECK(cudaMemcpy(d_input, windowed,
                              frame_size, cudaMemcpyHostToDevice));

        // ── cuFFT forward ─────────────────────────────────────────────────
        cufftExecR2C(plan_fwd, d_input, d_freq);

        // ── Noise floor update (first frames or adaptive mode) ────────────
        if (f < noise_frames || noise_adapt) {
            float alpha = (f < noise_frames) ? 0.15f : 0.02f;
            estimate_noise_floor_kernel<<<blocks, threads>>>(
                d_freq, d_noise_floor, n_bins, alpha);
            cudaDeviceSynchronize();
        }

        // ── FUSED KERNEL: suppress noise + boost voice + hearing aid ──────
        fused_noise_suppress_and_boost<<<blocks, threads>>>(
            d_freq, d_noise_floor, d_hearing_profile,
            n_bins, (float)SAMPLE_RATE,
            voice_gain, suppress, over_sub);
        cudaDeviceSynchronize();

        // ── cuBLAS: normalize after IFFT ──────────────────────────────────
        float alpha_blas = 1.0f / (float)NFFT;
        cublasSscal(blas, n_bins * 2, &alpha_blas, (float*)d_freq, 1);

        // ── cuFFT inverse ─────────────────────────────────────────────────
        cufftExecC2R(plan_inv, d_freq, d_output);

        // ── D2H + overlap-add ─────────────────────────────────────────────
        float h_frame[NFFT];
        CUDA_CHECK(cudaMemcpy(h_frame, d_output,
                              frame_size, cudaMemcpyDeviceToHost));

        for (int i = 0; i < NFFT; i++) {
            ola[offset + i]  += h_frame[i] * hann[i];
            wsum[offset + i] += hann[i] * hann[i];
        }
    }

    cudaEventRecord(ev_stop);
    cudaEventSynchronize(ev_stop);
    float ms = 0;
    cudaEventElapsedTime(&ms, ev_start, ev_stop);
    printf("[CUDA] %.2f ms total | %d frames | %.3f ms/frame\n",
           ms, n_frames, ms / n_frames);

    // OLA normalise
    for (int i = 0; i < N; i++)
        output_audio[i] = (wsum[i] > 1e-8f) ? ola[i] / wsum[i] : 0.0f;

    // Cleanup
    free(ola);
    free(wsum);
    cufftDestroy(plan_fwd);
    cufftDestroy(plan_inv);
    cublasDestroy(blas);
    cudaFree(d_input);
    cudaFree(d_output);
    cudaFree(d_freq);
    cudaFree(d_noise_floor);
    cudaFree(d_hearing_profile);
    cudaEventDestroy(ev_start);
    cudaEventDestroy(ev_stop);
}
