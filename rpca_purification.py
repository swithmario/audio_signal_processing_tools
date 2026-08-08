import numpy as np
import librosa
import soundfile as sf
import argparse
from sklearn.utils.extmath import randomized_svd

def inexact_augmented_lagrange_multiplier(X, lmbda=None, tol=1e-7, max_iter=200):
    """
    Robust Principal Component Analysis (RPCA) via Inexact ALM.
    Solves min ||L||_* + lambda ||S||_1 subject to L + S = X
    
    Optimized with Randomized SVD for speed.
    """
    Y = X
    norm_two = np.linalg.norm(Y, 2)
    norm_inf = np.linalg.norm(Y, np.inf) / lmbda if lmbda else np.linalg.norm(Y, np.inf) / (1 / np.sqrt(max(Y.shape)))
    dual_norm = max(norm_two, norm_inf)
    Y = Y / dual_norm
    
    A_hat = np.zeros_like(X)
    E_hat = np.zeros_like(X)
    mu = 1.25 / norm_two
    mu_bar = mu * 1e7
    rho = 1.5
    d_norm = np.linalg.norm(X, 'fro')
    
    if lmbda is None:
        lmbda = 1 / np.sqrt(max(X.shape))
    
    iter = 0
    converged = False
    
    # Approx rank for randomized SVD (Music + Background is usually low rank)
    # We start with a guess and can increase if needed, but 100 is usually plenty for spectrograms
    svd_rank = 100 
    
    while not converged:
        iter += 1
        
        temp_T = X - A_hat + (1/mu)*Y
        E_hat = np.maximum(temp_T - lmbda/mu, 0) + np.minimum(temp_T + lmbda/mu, 0)
        
        # Randomized SVD for speed
        U, S, Vt = randomized_svd(X - E_hat + (1/mu)*Y, n_components=svd_rank, random_state=42)
        
        # Soft Thresholding on Singular Values
        svp = (S > 1/mu).sum()
        if svp < 1:
            svp = 1
            
        A_hat = np.dot(np.dot(U[:, :svp], np.diag(S[:svp] - 1/mu)), Vt[:svp, :])
        
        Z = X - A_hat - E_hat
        Y = Y + mu*Z
        mu = min(mu*rho, mu_bar)
        
        error = np.linalg.norm(Z, 'fro') / d_norm
        if iter % 10 == 0:
            print(f"  Iter {iter}: Error {error:.6f}, Rank {svp}")
            
        if error < tol:
            converged = True
            print(f"RPCA Converged at iteration {iter}")
            
        if iter >= max_iter:
            print(f"RPCA Reached max iterations {iter}")
            converged = True
            
    return A_hat, E_hat

def purify_via_rpca(isolate_path, output_path, offset=0, duration=None):
    print(f"--- ROBUST PCA: UNMIXING SCORE FROM SFX ---")
    if duration:
        print(f"Processing Segment: {offset}s to {offset+duration}s")
    
    # Load audio
    y_iso_51, sr = librosa.load(isolate_path, sr=44100, mono=False, offset=offset, duration=duration)
    # librosa loads as (n_channels, n_samples)
    
    # Check if mono/stereo/surround
    if y_iso_51.ndim == 1:
        y_iso_51 = y_iso_51[np.newaxis, :]
        
    purified_channels = []
    stems_51 = ["FL", "FR", "FC", "LFE", "BL", "BR"]
    
    # STFT Params
    n_fft = 4096
    hop_length = 512
    
    for i in range(y_iso_51.shape[0]):
        print(f"Processing Channel {stems_51[i]}...")
        y_ch = y_iso_51[i, :]
        
        # STFT
        D_ch = librosa.stft(y_ch, n_fft=n_fft, hop_length=hop_length)
        S_ch = np.abs(D_ch)
        P_ch = np.angle(D_ch)
        
        # Run RPCA on Magnitude Spectrogram
        # L = Low Rank (Music), S = Sparse (SFX)
        L, S = inexact_augmented_lagrange_multiplier(S_ch)
        
        # Reconstruction
        L = np.maximum(L, 0)
        
        # Reconstruct Audio
        D_clean = L * np.exp(1j * P_ch)
        y_clean = librosa.istft(D_clean, hop_length=hop_length)
        
        # Fix length
        target_len = y_ch.shape[0]
        if len(y_clean) > target_len:
            y_clean = y_clean[:target_len]
        else:
            y_clean = np.pad(y_clean, (0, target_len - len(y_clean)))
            
        purified_channels.append(y_clean)
        
    final_51 = np.stack(purified_channels, axis=1) # (samples, channels) for soundfile write
    sf.write(output_path, final_51, sr)
    print(f"DONE. RPCA Purified Score saved to {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Separate low-rank audio structure from sparse components with RPCA.")
    parser.add_argument("--isolate", required=True, help="Path to the mono or multichannel isolate")
    parser.add_argument("--output", required=True, help="Path for the reconstructed low-rank audio")
    parser.add_argument("--offset", type=float, default=0, help="Start time in seconds")
    parser.add_argument("--duration", type=float, help="Optional segment duration in seconds")
    args = parser.parse_args()

    purify_via_rpca(args.isolate, args.output, offset=args.offset, duration=args.duration)
