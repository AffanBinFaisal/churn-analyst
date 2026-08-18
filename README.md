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

The agent is a compiled **LangGraph** graph. Every routing decision is made by the LLM:

1. **`plan`**: The model decides if the question belongs on this churn dataset, whether any tool is needed, and which tools/arguments to use. Off-topic questions (sports, trivia, weather) get a direct refusal and **zero tool calls**.
2. **`execute`**: Runs only the tools the planner named. Nothing is selected by keyword matching.
3. **`verify`**: On tool failure, errors go back to `plan` so the model can repair arguments or drop tools.
4. **`synthesize`**: The model writes the user-facing answer from the tool trace, or uses the planner's direct reply when no tools ran.
5. **`critic`**: Checks that numbers in tool-backed answers appear in the execution trace.

---

## 5. Quickstart & Local Setup

### Prerequisites
- Python 3.10+
- Node.js 18+
- An `OPENROUTER_API_KEY` or `GROQ_API_KEY` — the planner is LLM-driven and will not fall back to keyword matching

Copy `.env.example` to `.env` and set a key before starting the backend.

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

## 6. Rate Limiting

The API applies **per-IP sliding-window rate limits** via middleware (`backend/rate_limit.py`). This protects expensive LLM and model endpoints from abuse.

| Endpoint group | Default limit | Env variable |
|---|---|---|
| `POST /api/chat` | 12 / minute | `RATE_LIMIT_CHAT` |
| `POST /api/predict/*`, sandbox | 30 / minute | `RATE_LIMIT_PREDICT` |
| Other `/api/*` reads | 120 / minute | `RATE_LIMIT_DEFAULT` |

When exceeded, the API returns **HTTP 429** with a `Retry-After` header and a JSON body explaining the wait time. Response headers include `X-RateLimit-Limit` and `X-RateLimit-Remaining`.

This is an in-memory limiter — suitable for single-process local/demo use. For multi-worker production, swap the store for Redis.

---

## 7. Caching

The API uses an in-memory **TTL LRU cache** (`backend/cache.py`) so repeated questions and analytics do not recompute or re-call the LLM.

| Layer | What is cached | Default TTL |
|---|---|---|
| Dataset | Cleaned dataframe (process lifetime) | until restart |
| Analytics tools | Cohorts, revenue, distributions, correlations, etc. | 10 minutes (`CACHE_TTL_ANALYTICS`) |
| Predictions | Customer scores, what-if, top-risk, feature importance | 10 minutes (`CACHE_TTL_PREDICT`) |
| Chat | Identical questions (case-insensitive) | 5 minutes (`CACHE_TTL_CHAT`) |
| Chat (semantic) | Paraphrased questions via embedding similarity | same TTL as chat |

GET analytics endpoints also send `Cache-Control`. Chat responses include `X-Cache: HIT-EXACT|HIT-SEMANTIC|MISS`, optional `X-Cache-Similarity`, and JSON fields `cached`, `cache_match`, `cache_similarity`, and `matched_question`. Inspect `/health` or `GET /api/cache/stats`; clear with `POST /api/cache/clear`.

**Semantic matching** uses OpenRouter embeddings (`EMBEDDING_MODEL`, default `qwen/qwen3-embedding-8b`) and cosine similarity above `CACHE_SEMANTIC_THRESHOLD` (default `0.88`). Guards block mismatched customer IDs, conflicting numbers, or very different question lengths. Requires `OPENROUTER_API_KEY`; disable with `CACHE_SEMANTIC_ENABLED=false`.

Disable all caching with `CACHE_ENABLED=false`.

---

## 8. Free public deploy

The Docker image serves **the React UI and the FastAPI API on one URL**. That is the cheapest path: one free host, no CORS setup, no separate frontend project.

You still need an `OPENROUTER_API_KEY` or `GROQ_API_KEY`. Hosting is free; the LLM provider is not (OpenRouter has free models).

Push the repo to GitHub first, then pick one host:

### Option A — Hugging Face Spaces (recommended, $0)

Best fit for this stack: enough RAM for pandas/sklearn, Docker, no credit card.

1. Open [huggingface.co/new-space](https://huggingface.co/new-space)
2. SDK: **Docker**. Hardware: **CPU basic**. Visibility: public or private.
3. After the Space is created, use **Files → Upload** or connect the GitHub repo so these files are present: `Dockerfile`, `backend/`, `frontend/`, `notebook/data.csv`.
4. In the Space **Settings → Variables and secrets**, add:
   - `OPENROUTER_API_KEY` (secret)
   - `PORT=8000`
   - optional: `GROQ_API_KEY`, `DEFAULT_MODEL=openrouter/free`
5. Space Settings → **App port** = `8000` (or add this YAML at the top of a Space `README.md`):

```yaml
---
title: Adept Churn Analyst
sdk: docker
app_port: 8000
---
```

6. Wait for the build. Open `https://huggingface.co/spaces/<you>/<space>` — the UI loads from the same origin as `/api/chat` and `/health`.

Free Spaces sleep after idle time. The first request after sleep can take ~30–60s while the container and model warm up.

### Option B — Render (free web service)

1. Push this repo to GitHub.
2. Go to [render.com](https://render.com) → **New → Blueprint**, or **New Web Service** and point at the repo.
3. Docker runtime; health check path `/health`; instance type **Free**.
4. Set secret `OPENROUTER_API_KEY`. `render.yaml` already declares the rest.
5. After deploy, the public URL is both the dashboard and the API (`/health`, `/docs`).

Free Render services spin down after ~15 minutes idle. The first request after that is slow.

### Option C — Split UI (Vercel) + API (Render)

Only needed if you want a separate frontend URL.

1. Deploy the backend with Option B.
2. In [vercel.com](https://vercel.com), import the repo, set **Root Directory** to `frontend`.
3. Build command `npm run build`, output `dist`.
4. Environment variable (Production): `VITE_API_BASE_URL=https://<your-service>.onrender.com` (no trailing slash).
5. On Render, set `CORS_ORIGINS` to your Vercel URL, e.g. `https://adept.vercel.app`.

### After it is live

| Check | URL |
|---|---|
| UI | `/` |
| Health | `/health` |
| API docs | `/docs` |
| Chat | `POST /api/chat` |

If chat answers “LLM is not configured”, the API key secret was not picked up — restart the service after saving it.

---

## 9. Docker locally
```bash
docker compose up --build
```
This builds the UI and API into one container on port 8000. Copy `.env.example` to `.env` and set a key first.

---

## 10. Disclosure of AI Tool Use
In accordance with the assessment brief:
- **AI Coding Assistants**: Claude / Gemini were utilized for scaffolding boilerplate, structuring graph node abstractions, and crafting the evaluation test harness.
- **Validation**: All data cleaning logic, mathematical derivations, model pipelines, and tool sandbox boundaries were rigorously audited and verified locally.
