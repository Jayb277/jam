# AI Jamming Detection and Classification

Simulates a QPSK radio link under attack, detects and classifies the jammer
(none, tone, multitone, sweep, pulse, barrage) and suppresses narrowband jammers.
Software only: Python, NumPy, scikit-learn, PyTorch.

## Run
```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest -q
python -m src.train                # a few minutes on a CPU
python -m src.demo --jammer sweep --jsr 10
python -m src.mitigate
```

## Results (simulated test set, SNR 0-20 dB, JSR 0-20 dB, 400 per class)
| Method | Accuracy | Detection probability | False alarm |
|---|---|---|---|
| Energy detector | - | 57.6 % | 5.8 % |
| Random forest, 10 features | 99.96 % | 100 % | 0 % |
| CNN on spectrogram | 99.88 % | 100 % | 0 % |

At JSR -5 dB accuracy falls to 34 % (random forest) and 77 % (CNN).

![Accuracy vs JSR](results/accuracy_vs_jsr.png)
![BER with mitigation](results/ber_mitigation.png)

## Limitations
Data is synthetic: no multipath, frequency offset or hardware effects.
The scores are not evidence of over-the-air performance.
