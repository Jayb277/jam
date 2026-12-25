"""Classify a fresh signal.  Run:  python -m src.demo --jammer sweep --jsr 10"""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from .features import spectrogram
from .mitigate import excise
from .models import JammerCNN
from .signals import CLASSES, FS, make_example


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jammer", choices=CLASSES, default="tone")
    ap.add_argument("--jsr", type=float, default=10)
    ap.add_argument("--snr", type=float, default=10)
    ap.add_argument("--seed", type=int, default=None)
    a = ap.parse_args()

    r = make_example(a.jammer, np.random.default_rng(a.seed), a.snr, a.jsr)
    model = JammerCNN()
    model.load_state_dict(torch.load("results/cnn.pt", weights_only=True))
    model.eval()
    S = spectrogram(r)
    with torch.no_grad():
        prob = torch.softmax(model(torch.from_numpy(S)[None, None]), 1)[0]
    k = int(prob.argmax())
    action = {"none": "no action", "tone": "notch / FFT excision",
              "multitone": "FFT excision", "sweep": "adaptive filtering",
              "pulse": "interleaving + error-correcting code",
              "barrage": "spread spectrum / change channel"}[CLASSES[k]]
    print(f"true: {a.jammer}  predicted: {CLASSES[k]} ({prob[k]:.1%})  suggested: {action}")
    if CLASSES[k] in ("tone", "multitone"):
        kept = np.mean(np.abs(excise(r)) ** 2) / np.mean(np.abs(r) ** 2)
        print(f"excision removed {1 - kept:.1%} of received power")
    Path("results").mkdir(exist_ok=True)
    plt.imshow(S, aspect="auto", origin="lower",
               extent=[0, len(r) / FS * 1e3, -FS / 2e3, FS / 2e3])
    plt.xlabel("Time (ms)")
    plt.ylabel("Frequency (kHz)")
    plt.title(f"Predicted: {CLASSES[k]}")
    plt.savefig("results/demo_spectrogram.png", dpi=150)


if __name__ == "__main__":
    main()
