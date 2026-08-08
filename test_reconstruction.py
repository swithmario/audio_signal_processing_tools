import argparse
import librosa
import soundfile as sf
import os
import sys
from pathlib import Path

sys.path.append(os.path.dirname(__file__))

from nmf_purification import purify_via_nmf
from rpca_purification import purify_via_rpca

def create_clip(input_path, output_path, offset, duration):
    print(f"Loading {duration}s from {input_path} at offset {offset}s...")
    y, sr = librosa.load(input_path, sr=44100, mono=False, offset=offset, duration=duration)
    # librosa loads as (channels, samples). soundfile expects (samples, channels)
    if y.ndim > 1:
        y = y.T
    sf.write(output_path, y, sr)
    return output_path

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare NMF and RPCA reconstruction.")
    parser.add_argument("--isolate", required=True, help="Path to the multichannel isolate")
    parser.add_argument("--reference", required=True, help="Path to the reference music track")
    parser.add_argument("--output-dir", required=True, help="Directory for generated audio")
    parser.add_argument("--offset", type=float, default=170)
    parser.add_argument("--duration", type=float, default=40)
    args = parser.parse_args()

    isolate = args.isolate
    ost = args.reference
    offset = args.offset
    duration = args.duration
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    clip_path = str(output_dir / "isolate_clip.wav")
    
    # Always recreate clip for new offset
    create_clip(isolate, clip_path, offset, duration)
    
    nmf_out = str(output_dir / "purified_nmf.wav")
    rpca_out = str(output_dir / "purified_rpca.wav")
    
    # Run NMF
    print("\n--- Starting NMF Process ---")
    purify_via_nmf(clip_path, ost, nmf_out, n_components=48)
    
    # Run RPCA
    print("\n--- Starting RPCA Process ---")
    purify_via_rpca(clip_path, rpca_out, offset=0, duration=None)
    
    print("\nAll processing complete!")
