# Loan Prediction — Eligibility & Risk Desk

A full-stack Machine Learning web application that predicts retail loan approval status and visualizes applicant solvency, debt-service burden, and repayment schedules in real time.

**Live Demo:** https://loanprediction-blush.vercel.app

---

## Architecture

```mermaid
flowchart LR
    A["Browser Dashboard<br/>(index.html · SVG Charts)"] -->|"POST /predict (JSON)"| B["FastAPI Service<br/>(main.py)"]
    B -->|"DataFrame (11 features)"| C["Scikit-learn Pipeline<br/>(model.pkl)"]
    C -->|"Prediction + Confidence"| B
    B -->|"JSON Response"| A
```

### Layers
1. **Presentation Layer (`index.html`)** — Single-file dashboard with live KPI calculations (`₹` / `en-IN`), custom SVG visualizations (Debt-Service Burden radial gauge, interactive Principal Amortization curve, and Profile Benchmarks), sample applicant presets, and a `localStorage`-backed Evaluation Ledger.
2. **API Layer (`main.py`)** — FastAPI service serving the dashboard on `GET /` and running inference on `POST /predict` with Pydantic request validation (`LoanInput`).
3. **Inference Layer (`model.pkl`)** — Serialized `scikit-learn` (`1.6.1`) preprocessing and classification pipeline that handles encoding and prediction directly from raw input features.
4. **Deployment (`vercel.json`)** — Serverless Python deployment on Vercel routing all traffic to `main.py` via `@vercel/python`.

---

## Dataset & Input Features

Trained on 614 historical loan applications with 11 input features and 1 binary target (`Loan_Status`):

| Feature | Type | Description |
| :--- | :--- | :--- |
| `Gender` | Categorical | `Male` / `Female` |
| `Married` | Categorical | `Yes` / `No` |
| `Dependents` | Categorical | `0`, `1`, `2`, `3+` |
| `Education` | Categorical | `Graduate` / `Not Graduate` |
| `Self_Employed` | Categorical | `Yes` / `No` |
| `ApplicantIncome` | Numeric | Monthly applicant income (`₹`) |
| `CoapplicantIncome` | Numeric | Monthly co-applicant income (`₹`) |
| `LoanAmount` | Numeric | Requested loan amount (`₹` in thousands) |
| `Loan_Amount_Term` | Numeric | Repayment term in months (e.g. `360`) |
| `Credit_History` | Numeric | `1.0` (Good) / `0.0` (Adverse) |
| `Property_Area` | Categorical | `Urban` / `Semiurban` / `Rural` |

---

## Tech Stack

- **Backend:** FastAPI, Uvicorn, Pydantic
- **ML & Data:** Scikit-learn (`1.6.1`), Pandas
- **Frontend:** Vanilla HTML5, CSS3, JavaScript, Custom SVG Charts
- **Hosting:** Vercel (`@vercel/python`)

---

## API Reference

### `POST /predict`

**Request Body:**
```json
{
  "Gender": "Male",
  "Married": "Yes",
  "Dependents": "1",
  "Education": "Graduate",
  "Self_Employed": "No",
  "ApplicantIncome": 7200,
  "CoapplicantIncome": 2400,
  "LoanAmount": 145,
  "Loan_Amount_Term": 360,
  "Credit_History": 1,
  "Property_Area": "Semiurban"
}
```

**Response:**
```json
{
  "prediction": "Loan Approved ✅",
  "approved": true,
  "confidence": 85.0
}
```

---

## Local Setup

1. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```
2. **Start the server**
   ```bash
   uvicorn main:app --host 127.0.0.1 --port 8000 --reload
   ```
3. Open `http://127.0.0.1:8000` in your browser.

---

## Project Structure

```text
Loan_Prediction/
├── index.html          # Editorial Finance dashboard & custom SVG charts
├── main.py             # FastAPI app, Pydantic schema, and /predict endpoint
├── model.pkl           # Serialized scikit-learn (1.6.1) pipeline
├── requirements.txt    # Pinned Python dependencies
├── vercel.json         # Vercel @vercel/python routing configuration
├── .gitignore          # Ignored local/build artifacts
└── README.md           # Project architecture and documentation
```
