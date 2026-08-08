import numpy as np
import librosa
import soundfile as sf
from sklearn.decomposition import NMF
import argparse

def hallucinate_nmf(target_path, basis_path, output_path, n_components=256):
    print(f"--- NMF HALLUCINATION: Mosaicing {basis_path} into {target_path} ---")
    
    # Load the basis audio (e.g. the song)
    print("Loading Basis Audio (The Song)...")
    y_basis, sr = librosa.load(basis_path, sr=44100, mono=True)
    
    n_fft = 4096
    hop_length = 512
    
    print("Computing Magnitude Spectrogram of Basis...")
    S_basis = np.abs(librosa.stft(y_basis, n_fft=n_fft, hop_length=hop_length))
    
    print(f"Learning Spectral Signatures from Song (N={n_components})...")
    # Using l1_ratio=1.0 and alpha_W>0 enforces sparsity so we don't just get a mush of all sounds
    model = NMF(n_components=n_components, init='nndsvd', random_state=42, max_iter=200, alpha_W=0.1, l1_ratio=1.0)
    V_basis = S_basis.T
    model.fit(V_basis)
    H_signatures = model.components_
    
    print("Signatures Learned. Processing the Target Audio (Boat Noise)...")
    y_target, target_sr = librosa.load(target_path, sr=sr, mono=False)
    
    if y_target.ndim == 1:
        y_target = y_target.reshape(1, -1)
        
    num_channels = y_target.shape[0]
    hallucinated_channels = []
    
    for i in range(num_channels):
        print(f"Hallucinating channel {i}...")
        y_ch = y_target[i]
        
        D_ch = librosa.stft(y_ch, n_fft=n_fft, hop_length=hop_length)
        S_ch = np.abs(D_ch)
        V_ch = S_ch.T
        V_ch = V_ch.astype(np.float32)
        
        # Transform finds the sparse activations of the song's signatures that best match the boat noise
        W_activations = model.transform(V_ch)
        
        # Reconstruct: V_hallucinated = W_activations * H_signatures
        V_hallucinated = np.dot(W_activations, H_signatures)
        S_hallucinated = V_hallucinated.T
        
        # Use the phase of the target audio (boat noise)
        D_hallucinated = S_hallucinated * np.exp(1j * np.angle(D_ch))
        y_hallucinated = librosa.istft(D_hallucinated, hop_length=hop_length)
        
        if len(y_hallucinated) > len(y_ch):
             y_hallucinated = y_hallucinated[:len(y_ch)]
        elif len(y_hallucinated) < len(y_ch):
             y_hallucinated = np.pad(y_hallucinated, (0, len(y_ch) - len(y_hallucinated)))
             
        hallucinated_channels.append(y_hallucinated)
        
    if num_channels == 1:
        final_mix = hallucinated_channels[0]
    else:
        final_mix = np.stack(hallucinated_channels, axis=1)
    
    sf.write(output_path, final_mix, sr)
    print(f"DONE. Hallucinated Audio saved to {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Hallucinate one sound's basis inside another sound.")
    parser.add_argument("--target", type=str, required=True, help="Path to the target audio to process (e.g. boat noise)")
    parser.add_argument("--basis", type=str, required=True, help="Path to the audio to extract signatures from (e.g. the song)")
    parser.add_argument("--output", type=str, required=True, help="Path to save hallucinated output")
    parser.add_argument("--components", type=int, default=256, help="Number of signatures to learn")
    args = parser.parse_args()
    
    hallucinate_nmf(args.target, args.basis, args.output, n_components=args.components)
