"""Train and evaluate: energy detector, random forest, CNN.
Run:  python -m src.train
"""
import json
from pathlib import Path
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import ConfusionMatrixDisplay, classification_report

from .features import handcrafted, spectrogram
from .models import JammerCNN
from .signals import CLASSES, make_dataset

OUT = Path("results")


def specs(X):
    return torch.from_numpy(np.stack([spectrogram(r) for r in X])[:, None])


def feats(X):
    return np.stack([handcrafted(r) for r in X])


def predict(model, S):
    model.eval()
    with torch.no_grad():
        return torch.cat([model(b) for b in S.split(256)]).argmax(1).numpy()


def energy(X):
    return np.mean(np.abs(X) ** 2, axis=1)


def main(epochs=6):
    torch.manual_seed(0)
    OUT.mkdir(exist_ok=True)
    Xtr, ytr = make_dataset(800, seed=1)
    Xva, yva = make_dataset(200, seed=2)
    Xte, yte = make_dataset(400, seed=3)

    # 1. Energy detector: threshold set for 5 % false alarms on clean signals
    thr = np.quantile(energy(Xtr[ytr == 0]), 0.95)
    alarm = energy(Xte) > thr
    ed = {"Pd": float(alarm[yte != 0].mean()), "Pfa": float(alarm[yte == 0].mean())}

    # 2. Random forest on hand-made features
    rf = RandomForestClassifier(200, random_state=0, n_jobs=-1).fit(feats(Xtr), ytr)
    rf_pred = rf.predict(feats(Xte))
    joblib.dump(rf, OUT / "rf.joblib", compress=3)

    # 3. CNN on spectrograms; keep the best validation epoch
    Str, Sva, Ste = specs(Xtr), specs(Xva), specs(Xte)
    model = JammerCNN()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    lossf = torch.nn.CrossEntropyLoss()
    y = torch.from_numpy(ytr)
    best = 0.0
    for ep in range(epochs):
        model.train()
        total = 0.0
        for idx in torch.randperm(len(y)).split(64):
            opt.zero_grad()
            loss = lossf(model(Str[idx]), y[idx])
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        sch.step()
        acc = (predict(model, Sva) == yva).mean()
        print(f"epoch {ep + 1:2d}  loss {total / len(y):.3f}  val_acc {acc:.3f}", flush=True)
        if acc > best:
            best = acc
            torch.save(model.state_dict(), OUT / "cnn.pt")
    model.load_state_dict(torch.load(OUT / "cnn.pt", weights_only=True))
    cnn_pred = predict(model, Ste)

    report = {"energy_detector": ed}
    for name, pred in [("random_forest", rf_pred), ("cnn", cnn_pred)]:
        report[name] = {
            "accuracy": float((pred == yte).mean()),
            "Pd": float((pred[yte != 0] != 0).mean()),
            "Pfa": float((pred[yte == 0] != 0).mean()),
        }
        print(f"\n== {name} ==")
        print(classification_report(yte, pred, target_names=CLASSES, digits=3))
        ConfusionMatrixDisplay.from_predictions(
            yte, pred, display_labels=CLASSES, xticks_rotation=45, cmap="Blues")
        plt.title(name)
        plt.tight_layout()
        plt.savefig(OUT / f"confusion_{name}.png", dpi=150)
        plt.close()

    # Accuracy against jammer strength
    jsrs = [-10, -5, 0, 5, 10, 15, 20]
    curves = {"random_forest": [], "cnn": []}
    for j in jsrs:
        X, t = make_dataset(100, seed=100 + j, jsr_db=j)
        curves["random_forest"].append(float((rf.predict(feats(X)) == t).mean()))
        curves["cnn"].append(float((predict(model, specs(X)) == t).mean()))
    for name, v in curves.items():
        plt.plot(jsrs, v, marker="o", label=name)
    plt.xlabel("JSR (dB)")
    plt.ylabel("Accuracy")
    plt.grid(True)
    plt.legend()
    plt.savefig(OUT / "accuracy_vs_jsr.png", dpi=150)
    plt.close()
    report["accuracy_vs_jsr"] = {"jsr_db": jsrs, **curves}
    (OUT / "metrics.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
