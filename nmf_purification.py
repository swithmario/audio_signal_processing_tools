
import numpy as np
import librosa
import soundfile as sf
from sklearn.decomposition import NMF
import argparse

def purify_via_nmf(isolate_path, ost_path, output_path, n_components=32):
    print(f"--- SUPERVISED NMF: PURIFYING SCORE ---")
    
    # 1. Load the reference audio used for basis learning.
    print("Loading Reference Audio (Basis Learning)...")
    y_ost, sr = librosa.load(ost_path, sr=44100, mono=True)
    
    # STFT Parameters
    n_fft = 4096
    hop_length = 512
    
    # 2. Compute Magnitude Spectrogram of OST
    S_ost = np.abs(librosa.stft(y_ost, n_fft=n_fft, hop_length=hop_length))
    
    # 3. Learn the Basis Vectors (W) from OST
    print(f"Learning Musical Basis Vectors (N={n_components})...")
    model = NMF(n_components=n_components, init='nndsvd', random_state=42, max_iter=200)
    W_music = model.fit_transform(S_ost.T).T # Shape: (n_components, n_freqs) -> Transpose to match
    # Actually sklearn NMF expects (n_samples, n_features). 
    # Here samples are time frames, features are freq bins.
    # W (n_samples, n_components) -> Activations H in standard notation
    # H (n_components, n_features) -> Basis W in standard notation
    # Let's stick to sklearn notation: V ~ W * H
    # V: (n_time, n_freq)
    # W: (n_time, n_components) -> Activations
    # H: (n_components, n_freq) -> Basis Vectors (Freq Profiles)
    
    # We fit on V_ost (Time x Freq)
    V_ost = S_ost.T
    W_ost_activations = model.fit_transform(V_ost)
    H_music_basis = model.components_ # This is the "Dictionary" we want to keep
    
    print("Basis Learned. Reconstructing Target Isolate...")
    
    # 4. Process the 5.1 Isolate
    # We will project each channel onto H_music_basis
    
    y_iso_51, _ = sf.read(isolate_path) # (Samples, 6)
    # Ensure standard length if needed, but we process spectrograms
    if len(y_iso_51) > 0:
        y_iso_51 = y_iso_51[:len(y_ost)] if len(y_iso_51) > len(y_ost) else y_iso_51
    
    purified_channels = []
    stems_51 = ["FL", "FR", "FC", "LFE", "BL", "BR"]
    
    # Create fixed model with pretrained components
    fixed_model = NMF(n_components=n_components, init='custom', random_state=42, max_iter=200)
    # In sklearn, we can't easily "freeze" H and fit W without a bit of a hack or using transform
    # But transform() computes W given H.
    
    for i in range(6):
        print(f"Projecting channel {stems_51[i]} onto Reference Basis...")
        y_ch = y_iso_51[:, i]
        
        # STFT
        D_ch = librosa.stft(y_ch, n_fft=n_fft, hop_length=hop_length)
        S_ch = np.abs(D_ch) # (n_freq, n_time)
        V_ch = S_ch.T # (n_time, n_freq)
        
        # Ensure V_ch is same dtype as model components (usually float32 for audio libs)
        V_ch = V_ch.astype(np.float32)
        
        # Find new activations (W) for the fixed Basis (H)
        # transform() does exactly this: finds W such that V ~ WH, keeping H fixed from fit()
        # PROBLEM: 'model' was fitted on OST. We need to use that model instance.
        W_ch_activations = model.transform(V_ch)
        
        # Reconstruct: V_clean = W_new * H_fixed
        V_clean = np.dot(W_ch_activations, H_music_basis)
        
        # Transpose back to (n_freq, n_time)
        S_clean = V_clean.T
        
        # Use Phase from original Isolate (or we could use Griffin-Lim, but orig phase usually sounds better provided artifacts aren't phase-based)
        # SFX like rattles often lack phase coherence, but reusing D_ch phase is standard for NMF
        D_clean = S_clean * np.exp(1j * np.angle(D_ch))
        
        # Inverse STFT
        y_clean = librosa.istft(D_clean, hop_length=hop_length)
        
        # Match length
        if len(y_clean) > len(y_ch):
             y_clean = y_clean[:len(y_ch)]
        elif len(y_clean) < len(y_ch):
             y_clean = np.pad(y_clean, (0, len(y_ch) - len(y_clean)))
             
        purified_channels.append(y_clean)
        
    # Combine
    final_51 = np.stack(purified_channels, axis=1)
    
    sf.write(output_path, final_51, sr)
    print(f"DONE. Reconstructed Score saved to {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Reconstruct a multichannel isolate from a reference-audio NMF basis.")
    parser.add_argument("--isolate", required=True, help="Path to the multichannel isolate")
    parser.add_argument("--reference", required=True, help="Path to the reference music track")
    parser.add_argument("--output", required=True, help="Path for the reconstructed audio")
    parser.add_argument("--components", type=int, default=48, help="Number of NMF components")
    args = parser.parse_args()

    purify_via_nmf(args.isolate, args.reference, args.output, n_components=args.components)
