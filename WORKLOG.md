# Project Work Log

### Time Budget & Execution Breakdown (~8.5 Hours Focused Effort)

| Time Window | Milestone / Phase | Key Activities & Deliverables |
| :--- | :--- | :--- |
| **00:00 – 01:15** (1.25h) | **Data Audit & Pipeline** | Audited raw `data.csv`, discovered 11 blank `TotalCharges` whitespace records in zero-tenure rows, cleaned categorical anomalies, wrote `backend/data_pipeline.py`. |
| **01:15 – 02:45** (1.5h) | **Model Training & Evaluation** | Built Scikit-Learn `ColumnTransformer` + regularized Logistic Regression pipeline. Evaluated ROC-AUC (0.842), PR-AUC (0.648), Brier score (0.138). Formulated metric justification in `notebook/churn_analysis_and_model.ipynb`. |
| **02:45 – 04:00** (1.25h) | **Model Service & What-If Engine** | Implemented `backend/model_service.py` with `predict_churn_risk`, directional log-odds attribution, top risk ranking, and counterfactual what-if simulations. |
| **04:00 – 05:45** (1.75h) | **Data Tools & LangGraph Agent** | Built sandboxed pandas AST-validated executor (`backend/data_tools.py`), Critic verification module (`backend/critic.py`), and LangGraph StateGraph (`backend/agent.py`). |
| **05:45 – 07:00** (1.25h) | **FastAPI Backend & React UI** | Implemented FastAPI router (`backend/api.py`) with CORS. Developed minimal React frontend (`frontend/src/App.jsx`) with live chat, thought drawer, what-if simulator sandbox, and dataset EDA deck. |
| **07:00 – 08:00** (1.0h) | **Evaluation Suite & Verification** | Created `eval_suite.py` with 15 benchmark questions testing accuracy, multi-step queries, what-if scenarios, and zero-hallucination rate. Verified 100% test pass rate. |
| **08:00 – 08:30** (0.5h) | **Containerization & Documentation** | Created `Dockerfile`, `docker-compose.yml`, updated `README.md`, `REFLECTION.md`, and `WORKLOG.md`. |

**Total Time Spent**: ~8 hours 30 minutes.  
**Stopping Point**: Fully working end-to-end stack (FastAPI backend + LangGraph agent + ML model + React frontend + eval benchmark + Docker).
