# Adept Tech Solutions — Autonomous Data Analyst

An end-to-end autonomous customer churn analysis and risk prediction system built with **FastAPI**, **Scikit-Learn**, **LangGraph**, and a minimal **React** interface.

---

## 1. Overview & Architecture

The system enables business and analytics users to:
- **Ask Exploratory Questions**: Discover feature distributions, demographic correlations, and financial exposure.
- **Score Individual Customer Risk**: Look up historical customers to identify specific churn risk probabilities and top directional drivers.
- **Simulate "What-If" Counterfactuals**: Intelligently project churn risk under hypothetical contract and service modifications (e.g. switching from Month-to-Month to 2-Year with Tech Support).
- **Enforce 100% Verified Truth**: Every number stated in the final answer is computed by data tools and verified by an independent Critic Agent before presentation (0% hallucination rate).

```
┌────────────────────────────────────────────────────────┐
│             Minimal React UI (Vite + React)            │
│  - AI Agent Chat (with Plan & Execution Inspector)     │
│  - Interactive What-If Scenario Sandbox                │
│  - Dataset & EDA Metrics Deck                          │
└───────────────────────────┬────────────────────────────┘
                            │ HTTP (/api/chat, /api/predict/whatif)
┌───────────────────────────▼────────────────────────────┐
│                  FastAPI Backend Server                │
│  ┌──────────────────────────────────────────────────┐  │
│  │                LangGraph Agent Graph             │  │
│  │   [Plan] ➔ [Execute] ➔ [Verify] ➔ [Synthesize]   │  │
│  │                           │                      │  │
│  │                     [Critic Fact-Check]          │  │
│  └───────────────────────────┬──────────────────────┘  │
│                              │                         │
│  ┌───────────────────────────┴──────────────────────┐  │
│  │   ML Model Service   │   Data Execution Engine   │  │
│  │ (Calibrated LR + SHAP│ (Restricted Pandas Query  │  │
│  │   Odds Contributions)│  Sandbox + Aggregations)  │  │
│  └──────────────────────────────────────────────────┘  │
└────────────────────────────────────────────────────────┘
```

---

## 2. Data Audit & Cleaning Decisions

During data ingestion and exploration of `notebook/data.csv`, several critical data quality issues were audited and resolved:

| Data Issue Discovered | Impact on Modeling / Analysis | Resolution Applied |
| :--- | :--- | :--- |
| **Blank Whitespace in `TotalCharges`** | 11 records contained `" "` causing `TotalCharges` to import as `object` string instead of `float64`. | Converted non-numeric strings to `NaN`. All 11 records corresponded to new customers with `tenure == 0`. Imputed mathematical `TotalCharges = 0.0`. |
| **String Target Encoding** | `Churn` was stored as `'Yes'` / `'No'`. | Normalized and mapped to binary integer format (`1` = Churned, `0` = Retained). |
| **Categorical Structure** | Services contained `"No internet service"` and `"No phone service"`. | Preserved as distinct subcategories during one-hot encoding to allow the model to differentiate between service tier selections vs. no service. |
| **Class Imbalance** | Dataset exhibits a ~26.5% positive churn rate (1,869 churners vs. 5,174 retained). | Balanced class weighting (`class_weight="balanced"`) applied to the classifier; ROC-AUC and PR-AUC used for evaluation instead of raw accuracy. |

---

## 3. Model Training & Metric Justification

### Model Selection
We trained a regularized, class-balanced `LogisticRegression` pipeline with Scikit-Learn `ColumnTransformer` (Median Imputation + Standard Scaling for numerics; Most Frequent Imputation + One-Hot Encoding for categoricals).
- **Test ROC-AUC**: **`0.842`**
- **Test PR-AUC**: **`0.648`**
- **Brier Score (Calibration)**: **`0.138`**

### Metric Selection Justification: Why ROC-AUC?
In customer churn analytics, **ROC-AUC (Area Under the ROC Curve)** is the primary metric of choice because:
1. **Threshold Independence & Prioritization**: Churn mitigation teams do not make binary interventions at an arbitrary 0.5 threshold. Retention budgets are deployed by ranking customers from highest to lowest risk. ROC-AUC evaluates the model's discriminative ability across all possible operating thresholds.
2. **Robustness to Imbalance**: In an imbalanced setting (~26.5% churn), standard Accuracy is misleading (a naive model predicting all retained achieves 73.5% accuracy). ROC-AUC evaluates True Positive Rate vs. False Positive Rate without majority-class bias.
3. **Calibrated Probabilities for "What-If" Sensitivity**: The model is well-calibrated (low Brier score), allowing what-if simulations to produce realistic risk deltas when features are adjusted.

---

## 4. Agent Architecture: Multi-Step Planning & Zero-Hallucination

The agent is built as a compiled **LangGraph StateGraph** operating across five specialized stages:

1. **`plan` Node**: Deconstructs user intent into ordered execution sub-goals (e.g. single customer risk lookup, what-if parameter comparison, segment cross-tabulation, or financial exposure).
2. **`execute` Node**: Dispatches tasks to restricted execution tools (`predict_churn_risk`, `get_top_risk_customers`, `get_revenue_risk_trend`, `get_column_distribution`, or sandboxed pandas execution).
3. **`verify` Node (Self-Correction)**: Automatically tests execution results for exceptions or empty result sets. If an error is caught, it auto-repairs and executes fallback logic before proceeding.
4. **`synthesize` Node**: Formulates concise, structured answers citing *exclusively* numbers produced during tool execution.
5. **`critic` Node (Strict Zero-Hallucination)**: An independent verification pass parses all quantitative figures in the candidate answer, cross-references them against the numeric trace of computed tool results, and rejects unverified numbers.

---

## 5. Quickstart & Local Setup

### Prerequisites
- Python 3.10+
- Node.js 18+

### 1. Backend Setup
```bash
# Activate virtual environment
.\.venv\Scripts\activate

# Install dependencies
pip install -r backend/requirements.txt

# Run FastAPI backend server (port 8000)
python -m uvicorn backend.api:app --host 0.0.0.0 --port 8000 --reload
```

### 2. Frontend Setup
```bash
cd frontend
npm install
npm run dev
# Open http://localhost:5173
```

### 3. Run Automated Evaluation Suite
```bash
python eval_suite.py
```
Runs 16 comprehensive benchmark questions and reports exact accuracy, latency, and 0% hallucination verification rate.

---

## 6. Docker Deployment
```bash
docker-compose up --build
```
This builds and launches both the backend API and frontend application.

---

## 7. Disclosure of AI Tool Use
In accordance with the assessment brief:
- **AI Coding Assistants**: Claude / Gemini were utilized for scaffolding boilerplate, structuring graph node abstractions, and crafting the evaluation test harness.
- **Validation**: All data cleaning logic, mathematical derivations, model pipelines, and tool sandbox boundaries were rigorously audited and verified locally.
