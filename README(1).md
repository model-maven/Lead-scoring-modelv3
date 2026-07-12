# Lead Scoring Model

A model that scores an inbound lead **0–100** — the calibrated probability that it
will qualify — from IP, phone, domain-age, and address-match signals.

**Algorithm:** logistic regression + gradient boosting, both isotonic-calibrated
**Trained on:** 12,000 labeled leads, 2024-07-01 → 2025-06-30
**Performance:** ROC-AUC 0.908 · 89% accuracy

| Score bucket | Leads | Actually qualified |
|---|---|---|
| HOT (≥ 70) | 3,516 | 91.7% |
| WARM (40–69) | 863 | 56.1% |
| COLD (< 40) | 7,621 | 10.3% |

> The dataset here is **synthetic demo data**. Replace it with your own labeled
> leads and retrain before relying on the scores in production.

## Signals and learned weights

The model learns each weight from the historical data — none are hand-set.

| Signal | Weight |
|---|---|
| Domain age over 1 year | +0.885 |
| Phone state = billing state | +0.554 |
| IP state = lead state | +0.544 |
| Business phone line | +0.411 |
| IP type: business | +0.393 |
| Email domain matches website | +0.377 |
| Shipping = billing address | +0.323 |
| IP type: datacenter | −0.274 |
| IP type: VPN / proxy | −0.240 |

Domain age is derived from the real WHOIS registration date, never assigned directly.

## Files

| File | Purpose |
|---|---|
| `historical_leads_2025.csv` | 12,000 labeled leads (qualified / not qualified) |
| `train_lead_model_2025.py` | Trains the model, writes `model_params.json` |
| `model_params.json` | Trained model — weights, means, scales, intercept |
| `scored_leads_2025.csv` | Every lead scored, sorted high → low |
| `generate_dataset_2025.py` | Rebuilds the demo dataset |

## Train

```bash
pip install -r requirements.txt
python train_lead_model_2025.py
```

Prints ROC-AUC, a classification report, the learned weights, and the bucket
breakdown; writes `model_params.json` and `scored_leads_2025.csv`.

## Score a lead from the saved model

```python
import json, math

M = json.load(open("model_params.json"))

def score(lead: dict) -> float:
    z = M["intercept"]
    for i, f in enumerate(M["features"]):
        z += M["coef"][i] * ((lead[f] - M["mean"][i]) / M["scale"][i])
    return round(1 / (1 + math.exp(-z)) * 100, 1)
```

Pass a dict with the keys listed in `model_params.json["features"]`, each 0 or 1.
Returns a score from 0 to 100. Route: ≥70 hot, 40–69 warm, <40 cold.

## Retrain on your own data

Replace `historical_leads_2025.csv` with your leads — same columns, plus a
`qualified` column (1/0) — and run the training script again. The weights will
re-learn from your data.

## Data protection

Real lead data contains PII (emails, addresses, IPs). `.gitignore` excludes
`data/` and `*.real.csv`. Keep production leads out of this repo.

## Author

**Amir Emami**

## License

MIT © 2026 Amir Emami — see [LICENSE](LICENSE).
