"""Anti-jamming by FFT excision, scored with bit error rate.
Run:  python -m src.mitigate
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .signals import N, SPS, jammer, qpsk, rrc_taps, _noise


def excise(r, k=8.0):
    """Zero FFT bins far above the median power (narrowband jammers)."""
    R = np.fft.fft(r)
    power = np.abs(R) ** 2
    # median of the occupied signal band, so the threshold follows the signal
    band = np.abs(np.fft.fftfreq(len(r))) < 1 / (2 * SPS)
    R[power > k * np.median(power[band])] = 0
    return np.fft.ifft(R)


def bit_errors(r, sym):
    y = np.convolve(r, rrc_taps())[len(rrc_taps()) // 2:][:N:SPS][: len(sym)]
    y, s = y[8:-8], sym[8:-8]     # drop filter edges
    errs = np.sum((y.real > 0) != (s.real > 0)) + np.sum((y.imag > 0) != (s.imag > 0))
    return errs, 2 * len(s)


def ber(jsr_db, use_filter, kind="tone", snr_db=8, trials=200, seed=7):
    rng = np.random.default_rng(seed)
    ps = 10 ** (snr_db / 10)
    errs = bits = 0
    for _ in range(trials):
        s, sym = qpsk(rng)
        r = (np.sqrt(ps) * s
             + np.sqrt(ps * 10 ** (jsr_db / 10)) * jammer(kind, rng)
             + _noise(rng, N))
        if use_filter:
            r = excise(r)
        e, b = bit_errors(r, sym)
        errs += e
        bits += b
    return errs / bits


def main():
    jsrs = np.arange(-5, 26, 5)
    Path("results").mkdir(exist_ok=True)
    for label, flag in [("no mitigation", False), ("FFT excision", True)]:
        v = [ber(j, flag) for j in jsrs]
        print(label, {int(j): round(float(x), 5) for j, x in zip(jsrs, v)})
        plt.semilogy(jsrs, np.maximum(v, 1e-6), marker="o", label=label)
    plt.xlabel("JSR (dB)")
    plt.ylabel("BER")
    plt.title("Single-tone jammer, SNR 8 dB")
    plt.grid(True, which="both")
    plt.legend()
    plt.savefig("results/ber_mitigation.png", dpi=150)


if __name__ == "__main__":
    main()
