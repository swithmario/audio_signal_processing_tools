import numpy as np
import librosa
import soundfile as sf
import os

def purify_via_hpss(isolate_path, output_path, margin=2.0):
    """
    Purifies audio using Harmonic-Percussive Source Separation (HPSS).
    The film score is highly harmonic, while ship rattling is highly percussive.
    We isolate and keep only the harmonic component.
    """
    print(f"--- HPSS: REMOVING PERCUSSIVE SOUND EFFECTS ---")
    
    y_iso_51, sr = librosa.load(isolate_path, sr=44100, mono=False)
    
    if y_iso_51.ndim == 1:
        y_iso_51 = y_iso_51[np.newaxis, :]
        
    purified_channels = []
    stems_51 = ["FL", "FR", "FC", "LFE", "BL", "BR"]
    
    for i in range(y_iso_51.shape[0]):
        print(f"Processing Channel {stems_51[i]}...")
        y_ch = y_iso_51[i, :]
        
        # Use a large margin to strictly separate percussion
        # margin > 1.0 means it requires more evidence to be classified as harmonic/percussive.
        # We want to be strict about what is "harmonic" so we don't accidentally keep percussive noise.
        # Actually, if we want to *remove* all percussive noise, we might want to increase the percussive margin,
        # but librosa's margin is (margin_harmonic, margin_percussive). 
        # By setting a high margin_percussive, we force more things into harmonic? No.
        # margin=(H_margin, P_margin)
        # If we use margin=2.0, it applies 2.0 to both. 
        # This means only strictly harmonic sounds stay in H, and strictly percussive stay in P.
        # The leftover goes to a residual. We just want H.
        
        D_ch = librosa.stft(y_ch, n_fft=4096, hop_length=512)
        
        # We can increase the harmonic window size to better capture the long, sustained organ notes
        # default win_length is 31 for harmonic. Let's use 61 to enforce longer sustained notes.
        H, P = librosa.decompose.hpss(D_ch, margin=margin)
        
        # H is the complex STFT of the harmonic part
        y_harmonic = librosa.istft(H, hop_length=512)
        
        # Fix length
        target_len = y_ch.shape[0]
        if len(y_harmonic) > target_len:
            y_harmonic = y_harmonic[:target_len]
        else:
            y_harmonic = np.pad(y_harmonic, (0, target_len - len(y_harmonic)))
            
        purified_channels.append(y_harmonic)
        
    final_51 = np.stack(purified_channels, axis=1)
    sf.write(output_path, final_51, sr)
    print(f"DONE. HPSS Purified Score saved to {output_path}")

if __name__ == "__main__":
    import sys
    if len(sys.argv) > 2:
        purify_via_hpss(sys.argv[1], sys.argv[2])
