"""Spectrogram (for the CNN) and hand-made features (for the baseline)."""
import numpy as np
from .signals import FS

NFFT, HOP = 128, 64


def spectrogram(r):
    """Standardised log-magnitude STFT, shape (freq=128, time=63)."""
    frames = np.lib.stride_tricks.sliding_window_view(r, NFFT)[::HOP]
    S = np.fft.fftshift(np.fft.fft(frames * np.hanning(NFFT), axis=1), axes=1)
    S = np.log10(np.abs(S) ** 2 + 1e-12).T
    return ((S - S.mean()) / (S.std() + 1e-9)).astype(np.float32)


def handcrafted(r):
    r = r / np.sqrt(np.mean(np.abs(r) ** 2))
    psd = np.abs(np.fft.fftshift(np.fft.fft(r))) ** 2 / len(r)
    f = np.fft.fftshift(np.fft.fftfreq(len(r), 1 / FS))
    p = psd / psd.sum()
    env = np.abs(r) ** 2
    flatness = np.exp(np.mean(np.log(psd + 1e-12))) / psd.mean()
    order = np.sort(p)[::-1]
    n90 = np.searchsorted(np.cumsum(order), 0.9) / len(p)
    peaks = np.sum(psd > 20 * np.median(psd)) / len(p)
    block = env[: len(env) // 64 * 64].reshape(-1, 64).mean(axis=1)
    frames = np.lib.stride_tricks.sliding_window_view(r, NFFT)[::HOP]
    track = np.argmax(np.abs(np.fft.fft(frames, axis=1)), axis=1)
    track = np.fft.fftfreq(NFFT)[track]
    return np.array([
        flatness,
        np.log10(psd.max() / psd.mean()),       # spectral peak-to-average
        peaks,                                  # fraction of strong bins
        n90,                                    # bins holding 90 % power
        p[np.abs(f) > 100e3].sum(),             # out-of-band power
        np.mean(env ** 2),                      # envelope kurtosis
        np.log10(env.max()),                    # PAPR
        block.std(),                            # burstiness
        track.std(),                            # peak frequency movement
        np.mean(np.abs(np.diff(track))),
    ], dtype=np.float32)
