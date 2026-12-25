"""Baseband simulation: QPSK link + AWGN + jammers."""
import numpy as np

FS = 1_000_000          # sample rate, Hz
N = 4096                # samples per example
SPS = 8                 # samples per symbol -> 125 ksym/s
BETA = 0.35             # RRC roll-off
CLASSES = ["none", "tone", "multitone", "sweep", "pulse", "barrage"]


def rrc_taps(beta=BETA, sps=SPS, span=8):
    """Root-raised-cosine filter, unit energy."""
    t = np.arange(-span * sps // 2, span * sps // 2 + 1) / sps
    h = np.empty_like(t)
    for i, x in enumerate(t):
        if abs(x) < 1e-12:
            h[i] = 1 - beta + 4 * beta / np.pi
        elif abs(abs(x) - 1 / (4 * beta)) < 1e-9:
            a = np.pi / (4 * beta)
            h[i] = beta / np.sqrt(2) * ((1 + 2 / np.pi) * np.sin(a)
                                        + (1 - 2 / np.pi) * np.cos(a))
        else:
            h[i] = (np.sin(np.pi * x * (1 - beta))
                    + 4 * beta * x * np.cos(np.pi * x * (1 + beta))) / (
                        np.pi * x * (1 - (4 * beta * x) ** 2))
    return h / np.linalg.norm(h)


def qpsk(rng, n=N):
    """Return (unit-power QPSK waveform, symbols). Symbol k peaks at k*SPS."""
    h = rrc_taps()
    nsym = n // SPS + 16
    bits = rng.integers(0, 2, (2, nsym)) * 2 - 1
    sym = (bits[0] + 1j * bits[1]) / np.sqrt(2)
    up = np.zeros(nsym * SPS, complex)
    up[::SPS] = sym
    x = np.convolve(up, h)[len(h) // 2:][:n]
    return x * np.sqrt(SPS), sym[: n // SPS]


def _unit(x):
    return x / np.sqrt(np.mean(np.abs(x) ** 2))


def _noise(rng, n):
    return (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / np.sqrt(2)


def jammer(kind, rng, n=N):
    """Unit average power jammer of the requested class."""
    t = np.arange(n) / FS
    phase = lambda: rng.uniform(0, 2 * np.pi)
    if kind == "none":
        return np.zeros(n, complex)
    if kind == "tone":
        f = rng.uniform(-80e3, 80e3)
        return np.exp(1j * (2 * np.pi * f * t + phase()))
    if kind == "multitone":
        k = rng.integers(3, 7)
        freqs = rng.choice(np.arange(-200e3, 200e3, 15e3), k, replace=False)
        return _unit(sum(np.exp(1j * (2 * np.pi * f * t + phase())) for f in freqs))
    if kind == "sweep":
        f0, f1 = -rng.uniform(150e3, 350e3), rng.uniform(150e3, 350e3)
        period = int(rng.uniform(0.5e-3, 2e-3) * FS)
        frac = ((np.arange(n) + rng.integers(period)) % period) / period
        inst_f = f0 + (f1 - f0) * frac
        return np.exp(1j * (2 * np.pi * np.cumsum(inst_f) / FS + phase()))
    if kind == "pulse":
        period = rng.integers(300, 1200)
        duty = rng.uniform(0.1, 0.4)
        gate = ((np.arange(n) + rng.integers(period)) % period) < duty * period
        return _unit(_noise(rng, n) * gate)
    if kind == "barrage":
        bw = rng.uniform(300e3, 700e3)
        spec = np.fft.fft(_noise(rng, n))
        spec[np.abs(np.fft.fftfreq(n, 1 / FS)) > bw / 2] = 0
        return _unit(np.fft.ifft(spec))
    raise ValueError(kind)


def make_example(kind, rng, snr_db=None, jsr_db=None):
    """Received r = signal + jammer + noise (noise power is 1 before gain)."""
    snr_db = rng.uniform(0, 20) if snr_db is None else snr_db
    jsr_db = rng.uniform(0, 20) if jsr_db is None else jsr_db
    ps = 10 ** (snr_db / 10)
    s, _ = qpsk(rng)
    r = (np.sqrt(ps) * s
         + np.sqrt(ps * 10 ** (jsr_db / 10)) * jammer(kind, rng)
         + _noise(rng, N))
    return r.astype(np.complex64)


def make_dataset(n_per_class, seed, **kw):
    rng = np.random.default_rng(seed)
    X = np.array([make_example(k, rng, **kw) for k in CLASSES for _ in range(n_per_class)])
    y = np.repeat(np.arange(len(CLASSES)), n_per_class)
    return X, y
