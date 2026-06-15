# Intelligent Phishing URL Classifier

A production-style security utility that classifies **URLs**, **email content**, and **free-form text** as phishing or legitimate. The project combines structural URL feature engineering, NLP heuristics, scikit-learn classification, and a FastAPI deployment with a CLI.

[![Python](https://img.shields.io/badge/Python-3.12%2B-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688.svg)](https://fastapi.tiangolo.com/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5%2B-F7931E.svg)](https://scikit-learn.org/)

---

## Project Overview

Phishing attacks use deceptive URLs, urgent language, and fake login pages. This classifier:

- Extracts **structural URL features** (length, dots, IP hosts, subdomain depth, TLD trust)
- Parses **email HTML** with BeautifulSoup and applies **NLP keyword heuristics**
- Trains **Random Forest** or **Logistic Regression** models with scikit-learn
- Optimizes the decision threshold to **minimize false negatives** (missed phishing)
- Serves predictions via **REST API** and **CLI** with risk scores (0–100)

---

## Architecture

```mermaid
flowchart TB
    subgraph Input
        U[URL]
        T[Text / Email HTML]
    end

    subgraph FeatureLayer
        FE[feature_extractor.py]
        TA[text_analyzer.py + BeautifulSoup]
    end

    subgraph ML
        TR[train.py]
        EV[evaluate.py]
        M[(phishing_model.pkl)]
    end

    subgraph Serving
        API[FastAPI /predict]
        CLI[app/cli.py]
    end

    U --> FE
    T --> TA --> FE
    FE --> M
    TR --> M
    EV --> M
    M --> API
    M --> CLI
```

---

## Folder Structure

```
phishing-url-classifier/
├── app/
│   ├── main.py                 # FastAPI routes
│   ├── cli.py                  # CLI for URL / text / email
│   ├── schemas.py              # Pydantic models
│   ├── predictor.py            # Inference + text/email analysis
│   ├── feature_extractor.py    # URL features + TLD trust
│   ├── text_analyzer.py        # BeautifulSoup + NLP features
│   └── model_artifact.py       # Model + threshold persistence
├── ml/
│   ├── train.py                # Training + FN-oriented threshold tuning
│   ├── evaluate.py             # Metrics + confusion matrix plot
│   ├── dataset_loader.py       # CSV validation, metadata, PhishTank import
│   └── prepare_dataset.py      # Build dataset from PhishTank + UNB benign URLs
├── model/
│   └── phishing_model.pkl
├── data/
│   ├── phishing_urls.csv       # Training dataset (url, label)
│   ├── phishtank_online_valid.csv   # Raw PhishTank export (generated, gitignored)
│   └── unb_benign_urls.csv          # Raw UNB benign list (generated, gitignored)
├── tests/
│   ├── conftest.py
│   └── test_api.py
├── requirements.txt
└── README.md
```

---

## Installation

```bash
git clone <repository-url>
cd phishing-url-classifier

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## Dataset

### Training file

| File | Description |
|------|-------------|
| `data/phishing_urls.csv` | Merged training dataset (`url`, `label`) |

### Record count and class distribution

| Metric | Value |
|--------|-------|
| **Total records** | **5,000** |
| Legitimate (`label=0`) | 2,500 |
| Phishing (`label=1`) | 2,500 |

The committed dataset is a **balanced random sample** (seed `42`) drawn from the public sources below.

### Sources and attribution

| Class | Source | URL |
|-------|--------|-----|
| Phishing (`1`) | **PhishTank** — community-verified online phishing URLs | https://www.phishtank.com/ |
| Legitimate (`0`) | **UNB CIC URL-2016** benign URL list | https://www.unb.ca/cic/datasets/url-2016.html |

**Attribution**

- PhishTank is operated by OpenDNS/Cisco Talos. Data is available under the PhishTank terms of use: https://www.phishtank.com/developer_info.php
- Benign URLs are from the University of New Brunswick Canadian Institute for Cybersecurity (CIC) URL dataset (2016), mirrored for academic use in the [Phishing-Website-Detection](https://github.com/shreyagopal/Phishing-Website-Detection-by-Machine-Learning-Techniques) repository.

### Preprocessing steps

Applied by `ml/dataset_loader.py` and `ml/prepare_dataset.py`:

1. Download PhishTank `online-valid.csv` and UNB benign URL list
2. Label PhishTank URLs as `1` (phishing) and benign URLs as `0` (legitimate)
3. Randomly sample up to 2,500 URLs per class (configurable)
4. Strip whitespace from URL strings
5. Drop rows with missing `url` values
6. Remove duplicate URLs (first occurrence kept)
7. Validate labels are binary integers `{0, 1}`
8. Write merged output to `data/phishing_urls.csv`

### Regenerate the dataset

```bash
python -m ml.prepare_dataset
```

Options:

```bash
python -m ml.prepare_dataset --max-per-class 2500 --random-state 42
python -m ml.prepare_dataset --no-download   # reuse raw files already in data/
```

Raw exports are saved locally as `data/phishtank_online_valid.csv` and `data/unb_benign_urls.csv` (gitignored due to size).

### CSV format

| Column  | Type   | Description                      |
|---------|--------|----------------------------------|
| `url`   | string | URL to classify                  |
| `label` | int    | `0` = legitimate, `1` = phishing |

---

## Model Training

```bash
python -m ml.train
```

**Options**

```bash
python -m ml.train --classifier logistic_regression
python -m ml.train --classifier random_forest --min-precision 0.5
```

Training pipeline:

1. Load and clean labeled CSV
2. Extract 13 URL features (including **TLD trust score**)
3. Stratified train/test split
4. Train classifier with elevated phishing class weight (reduces false negatives)
5. **Tune decision threshold** for maximum recall
6. Report accuracy, precision, recall, F1, **false negatives**
7. Save model artifact to `model/phishing_model.pkl`

### Evaluate

```bash
python -m ml.evaluate
python -m ml.evaluate --plot-confusion-matrix
```

---

## Running the API

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

| Endpoint           | Method | Description                    |
|--------------------|--------|--------------------------------|
| `/health`          | GET    | Service health check           |
| `/predict`         | POST   | Classify a single URL          |
| `/predict/text`    | POST   | Classify text (extracts URLs)  |
| `/predict/email`   | POST   | Classify HTML/plain email      |

Docs: http://127.0.0.1:8000/docs

---

## API Examples

### Classify a URL

```bash
curl -s -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"url": "https://example.com"}'
```

```json
{
  "url": "https://example.com",
  "prediction": "legitimate",
  "risk_score": 7,
  "probability": 0.07
}
```

### Classify text

```bash
curl -s -X POST http://127.0.0.1:8000/predict/text \
  -H "Content-Type: application/json" \
  -d '{"text": "URGENT: Verify your account at http://secure-bank.example/login"}'
```

### Classify email (HTML)

```bash
curl -s -X POST http://127.0.0.1:8000/predict/email \
  -H "Content-Type: application/json" \
  -d '{"text": "<html><a href=\"http://evil.com/login\">Verify now</a></html>"}'
```

---

## CLI Tool

```bash
# Classify a URL
python -m app.cli url https://example.com

# Classify suspicious text
python -m app.cli text "Click here to verify: http://evil.com/login"

# Classify an email file
python -m app.cli email --file suspicious_email.html
```

---

## Testing

```bash
pytest -v
```

| Test | Coverage |
|------|----------|
| Health endpoint | `GET /health` |
| Valid URL prediction | `POST /predict` |
| Invalid URL format | Non-string `url` → 422 |
| Empty URL | `""` → 422 |
| Missing URL field | `{}` → 422 |
| Text prediction | `POST /predict/text` |
| Email prediction | `POST /predict/email` |

---

## Feature Engineering

### URL features (13)

| Feature | Description |
|---------|-------------|
| `url_length` | Total URL length |
| `domain_length` | Registrable domain length |
| `num_dots` / `num_hyphens` / `num_digits` / `num_slashes` | Character counts |
| `num_query_params` | Query parameter count |
| `has_at_symbol` | `@` present in URL |
| `has_ip_address` | Hostname is IPv4 |
| `uses_https` | HTTPS scheme |
| `subdomain_depth` | Subdomain label count |
| `tld_length` | TLD length via `tldextract` |
| `tld_trust_score` | `1` if TLD is in suspicious blocklist |

### Text / email NLP features

- Phishing keyword counts (`urgent`, `verify`, `password`, …)
- Exclamation marks, uppercase ratio
- URL and HTML link counts (BeautifulSoup)

---

## Future Improvements

- Larger PhishTank/Kaggle datasets and periodic retraining
- Character-level deep learning models for URL sequences
- SHAP-based feature explanations in API responses
- Docker + GitHub Actions CI/CD
- WHOIS domain age and blocklist integration
- Multi-language phishing keyword dictionaries

---

## License

MIT
