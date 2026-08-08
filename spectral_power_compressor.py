#!/usr/bin/env python3
"""
Spectral Power Normalization Compressor
========================================

Takes an audio file, computes per-frame spectral power via STFT,
then applies a single scalar gain to each time window so that all
frames converge toward the same spectral power level.

The spectral shape within each frame is preserved — only the overall
amplitude envelope changes. Equivalent to a windowed RMS compressor
with a spectral-domain energy detector.

Usage:
    python spectral_power_compressor.py input.wav output.wav [options]

    --alpha         Compression amount: 0.0 = bypass, 1.0 = full normalization (default: 1.0)
    --window-ms     Analysis window size in milliseconds (default: 50)
    --hop-ratio     Hop length as fraction of window (default: 0.25)
    --max-gain-db   Maximum gain boost in dB (default: 20)
    --min-gain-db   Minimum gain cut in dB (default: -20)
    --attack-ms     Gain smoothing attack time in ms (default: 5)
    --release-ms    Gain smoothing release time in ms (default: 50)
    --target        Target power: 'mean', 'median', or a float in dB (default: 'mean')
    --makeup-db     Makeup gain in dB applied after compression (default: 0)
"""

import numpy as np
import librosa
import soundfile as sf
import argparse
import os
import sys
from scipy.signal import lfilter


def db_to_linear(db):
    return 10.0 ** (db / 20.0)


def linear_to_db(linear):
    return 20.0 * np.log10(np.maximum(linear, 1e-10))


def compute_frame_powers(y, sr, n_fft, hop_length, win_length):
    """Compute total spectral power for each STFT frame."""
    D = librosa.stft(y, n_fft=n_fft, hop_length=hop_length,
                     win_length=win_length, window='hann', center=False)
    # Power per frame: sum of |X(k)|^2 across frequency bins
    powers = np.sum(np.abs(D) ** 2, axis=0)
    return powers, D


def compute_target_power(powers, mode='mean'):
    """Determine the target spectral power level."""
    # Ignore silent frames for target calculation
    active = powers[powers > 1e-10]
    if len(active) == 0:
        return 1e-10

    if mode == 'mean':
        return np.mean(active)
    elif mode == 'median':
        return np.median(active)
    else:
        # Interpret as absolute dB value
        try:
            target_db = float(mode)
            return 10.0 ** (target_db / 10.0)
        except ValueError:
            print(f"Unknown target mode '{mode}', defaulting to mean")
            return np.mean(active)


def compute_gains(powers, target_power, alpha, max_gain_db, min_gain_db, epsilon=1e-10):
    """
    Compute per-frame gain factors.

    g_m = (P_target / (P_m + eps)) ^ (alpha / 2)

    alpha = 0: no compression (g = 1)
    alpha = 1: full normalization
    """
    # Raw gain: sqrt(target / current) raised to alpha
    ratios = target_power / (powers + epsilon)
    gains = ratios ** (alpha / 2.0)

    # Clamp gains
    max_gain = db_to_linear(max_gain_db)
    min_gain = db_to_linear(min_gain_db)
    gains = np.clip(gains, min_gain, max_gain)

    return gains


def smooth_gains(gains, sr, hop_length, attack_ms, release_ms):
    """
    Apply asymmetric attack/release smoothing to the gain curve.

    When gain decreases (loud signal, compressing): use attack time.
    When gain increases (quiet signal, boosting): use release time.

    If both attack_ms and release_ms are <= 0, bypass smoothing entirely
    (pure per-frame normalization).
    """
    # Bypass: no smoothing — raw per-frame gains pass through unchanged
    if attack_ms <= 0 and release_ms <= 0:
        return gains

    frame_rate = sr / hop_length

    # Convert time constants to per-frame coefficients
    attack_coeff = np.exp(-1.0 / (max(attack_ms, 0.01) * 0.001 * frame_rate))
    release_coeff = np.exp(-1.0 / (max(release_ms, 0.01) * 0.001 * frame_rate))

    smoothed = np.zeros_like(gains)
    smoothed[0] = gains[0]

    for i in range(1, len(gains)):
        if gains[i] < smoothed[i - 1]:
            # Gain is decreasing (attack / compression)
            coeff = attack_coeff
        else:
            # Gain is increasing (release)
            coeff = release_coeff
        smoothed[i] = coeff * smoothed[i - 1] + (1.0 - coeff) * gains[i]

    return smoothed


def apply_frame_gains(y, gains, hop_length, win_length):
    """
    Apply per-frame gains to the waveform using overlap-add with windowing
    to avoid discontinuities at frame boundaries.

    Uses win_length (not n_fft) so the gain application window matches
    the STFT analysis window exactly.
    """
    n_samples = len(y)
    n_frames = len(gains)
    output = np.zeros(n_samples, dtype=np.float64)
    window = np.hanning(win_length)
    norm = np.zeros(n_samples, dtype=np.float64)

    for m in range(n_frames):
        start = m * hop_length
        end = min(start + win_length, n_samples)
        frame_len = end - start

        # Window the gain application
        w = window[:frame_len]
        output[start:end] += gains[m] * w * y[start:end]
        norm[start:end] += w

    # Normalize by overlap-add window sum
    norm = np.maximum(norm, 1e-10)
    output /= norm

    return output


def spectral_power_compress(input_path, output_path, alpha=1.0, window_ms=50,
                            hop_ratio=0.25, max_gain_db=20, min_gain_db=-20,
                            attack_ms=5, release_ms=50, target_mode='mean',
                            makeup_db=0.0):
    """
    Main compression pipeline.
    """
    print(f"=" * 60)
    print(f"  SPECTRAL POWER NORMALIZATION COMPRESSOR")
    print(f"=" * 60)
    print(f"  Input:       {os.path.basename(input_path)}")
    print(f"  Alpha:       {alpha:.2f}  (0=bypass, 1=full normalization)")
    print(f"  Window:      {window_ms} ms")
    print(f"  Hop ratio:   {hop_ratio}")
    print(f"  Gain range:  [{min_gain_db:+.1f} dB, {max_gain_db:+.1f} dB]")
    print(f"  Attack:      {attack_ms} ms")
    print(f"  Release:     {release_ms} ms")
    print(f"  Target:      {target_mode}")
    print(f"  Makeup:      {makeup_db:+.1f} dB")
    print(f"-" * 60)

    # Load audio — use librosa (handles broken FLAC metadata gracefully)
    # First detect channel count
    info = sf.info(input_path)
    n_channels = info.channels
    original_sr = info.samplerate

    # Load with librosa — mono=False preserves all channels, sr=None keeps original rate
    data, sr = librosa.load(input_path, sr=None, mono=False)

    if data.ndim == 1:
        data = data[:, np.newaxis].T  # librosa returns (samples,) for mono

    # librosa returns (channels, samples), we want (samples, channels)
    if data.ndim == 2 and data.shape[0] <= 8:  # channels are first dim
        data = data.T

    data = data.astype(np.float64)
    n_samples, n_channels = data.shape
    duration = n_samples / sr

    print(f"  Sample rate: {sr} Hz")
    print(f"  Channels:    {n_channels}")
    print(f"  Duration:    {duration:.1f} s")

    # Compute STFT parameters from window size
    # Use exact requested window length — do not round to power of 2
    win_length = max(2, round(sr * window_ms / 1000.0))
    # n_fft >= win_length, rounded up to power of 2 for FFT efficiency
    # (zero-pads the window, does not change the analysis duration)
    n_fft = int(2 ** np.ceil(np.log2(win_length)))
    hop_length = max(1, int(win_length * hop_ratio))

    print(f"  Window:      {win_length} samples ({win_length / sr * 1000:.1f} ms)")
    print(f"  FFT size:    {n_fft} samples (zero-padded)")
    print(f"  Hop length:  {hop_length} samples ({hop_length / sr * 1000:.1f} ms)")
    print(f"-" * 60)

    # Compute spectral power across all channels summed
    # (so the gain is coherent across channels — preserves stereo image)
    print("  Computing spectral power (all channels summed)...")
    total_power = None

    for ch in range(n_channels):
        powers, _ = compute_frame_powers(data[:, ch], sr, n_fft, hop_length, win_length)
        if total_power is None:
            total_power = powers.copy()
        else:
            total_power += powers

    n_frames = len(total_power)
    print(f"  Frames:      {n_frames}")

    # Compute target
    target_power = compute_target_power(total_power, target_mode)
    target_db = 10.0 * np.log10(max(target_power, 1e-10))
    print(f"  Target power: {target_db:.1f} dB")

    # Power stats
    active = total_power[total_power > 1e-10]
    if len(active) > 0:
        power_db = 10.0 * np.log10(active)
        print(f"  Power range: [{power_db.min():.1f}, {power_db.max():.1f}] dB")
        print(f"  Dynamic range: {power_db.max() - power_db.min():.1f} dB")

    # Compute gains
    print("  Computing gain curve...")
    gains = compute_gains(total_power, target_power, alpha, max_gain_db, min_gain_db)

    # Smooth gains (or bypass if attack/release both <= 0)
    if attack_ms <= 0 and release_ms <= 0:
        print("  Smoothing:   BYPASSED (pure per-frame normalization)")
    else:
        print(f"  Smoothing gains (attack={attack_ms}ms, release={release_ms}ms)...")
    gains = smooth_gains(gains, sr, hop_length, attack_ms, release_ms)

    # Report gain stats
    gain_db = linear_to_db(gains)
    print(f"  Gain range:  [{gain_db.min():+.1f}, {gain_db.max():+.1f}] dB")
    print(f"  Gain std:    {gain_db.std():.2f} dB")

    # Apply makeup gain
    makeup_linear = db_to_linear(makeup_db)

    # Apply gains to each channel using overlap-add
    print("  Applying gains to waveform...")
    output = np.zeros_like(data)

    for ch in range(n_channels):
        print(f"    Channel {ch + 1}/{n_channels}...")
        output[:, ch] = apply_frame_gains(data[:, ch], gains, hop_length, win_length)
        output[:, ch] *= makeup_linear

    # Peak normalize if clipping
    peak = np.max(np.abs(output))
    if peak > 1.0:
        print(f"  Peak {linear_to_db(peak):+.1f} dB — normalizing to avoid clipping")
        output /= peak

    # Remove channel axis if mono
    if n_channels == 1:
        output = output[:, 0]

    # Write output — choose subtype based on output format
    out_ext = os.path.splitext(output_path)[1].lower()
    if out_ext == '.wav':
        subtype = 'PCM_24'
    elif out_ext == '.flac':
        subtype = 'PCM_24'
    else:
        subtype = info.subtype or 'PCM_24'

    sf.write(output_path, output, sr, subtype=subtype)
    print(f"-" * 60)
    print(f"  Output: {output_path}")
    print(f"  Done!")
    print(f"=" * 60)

    return gains, total_power


def main():
    parser = argparse.ArgumentParser(
        description='Spectral Power Normalization Compressor',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Full normalization, 50ms window
  python spectral_power_compressor.py song.wav song_compressed.wav

  # Gentle compression (halfway)
  python spectral_power_compressor.py song.wav out.wav --alpha 0.5

  # Long window (like AGC), more dynamics preserved
  python spectral_power_compressor.py song.wav out.wav --window-ms 200 --alpha 0.8

  # Short window (transient suppression territory)
  python spectral_power_compressor.py song.wav out.wav --window-ms 10 --alpha 1.0

  # Brick-wall compression with tight attack
  python spectral_power_compressor.py song.wav out.wav --alpha 1.0 --attack-ms 1 --release-ms 10 --max-gain-db 12
        """
    )
    parser.add_argument('input', help='Input audio file')
    parser.add_argument('output', help='Output audio file')
    parser.add_argument('--alpha', type=float, default=1.0,
                        help='Compression amount: 0=bypass, 1=full normalization (default: 1.0)')
    parser.add_argument('--window-ms', type=float, default=50,
                        help='Analysis window size in ms (default: 50)')
    parser.add_argument('--hop-ratio', type=float, default=0.25,
                        help='Hop length as fraction of window (default: 0.25)')
    parser.add_argument('--max-gain-db', type=float, default=20,
                        help='Maximum gain boost in dB (default: 20)')
    parser.add_argument('--min-gain-db', type=float, default=-20,
                        help='Maximum gain cut in dB (default: -20)')
    parser.add_argument('--attack-ms', type=float, default=5,
                        help='Attack time in ms (default: 5)')
    parser.add_argument('--release-ms', type=float, default=50,
                        help='Release time in ms (default: 50)')
    parser.add_argument('--target', type=str, default='mean',
                        help="Target power: 'mean', 'median', or dB value (default: 'mean')")
    parser.add_argument('--makeup-db', type=float, default=0.0,
                        help='Makeup gain in dB (default: 0)')

    args = parser.parse_args()

    if not os.path.exists(args.input):
        print(f"Error: input file '{args.input}' not found")
        sys.exit(1)

    spectral_power_compress(
        input_path=args.input,
        output_path=args.output,
        alpha=args.alpha,
        window_ms=args.window_ms,
        hop_ratio=args.hop_ratio,
        max_gain_db=args.max_gain_db,
        min_gain_db=args.min_gain_db,
        attack_ms=args.attack_ms,
        release_ms=args.release_ms,
        target_mode=args.target,
        makeup_db=args.makeup_db,
    )


if __name__ == '__main__':
    main()
