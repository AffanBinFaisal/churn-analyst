# Project Plan

## Objective
Deliver a working churn-risk AI project under a tight deadline using a separated architecture:
- React frontend for the user experience
- Python backend for model and agent functionality
- notebook for analysis and model training

## Time budget
Target: 8-10 focused hours.

## Development principles
- Keep the solution modular and easy to reason about
- Build working functionality before polish
- Separate concerns cleanly: frontend, backend, analysis, docs
- Make every result traceable to actual computed data
- Ensure the agent validates before answering

## Detailed execution plan

### Phase 1 — Data audit and cleaning (1 to 1.5 hours)
Focus:
- inspect the schema and confirm column names
- identify nulls, empty strings, inconsistent values, and type issues
- convert fields to the correct types
- document every cleaning step in the notebook and summary docs

Expected data problems:
- missing values in `TotalCharges`
- numeric fields stored as strings
- blank or whitespace values
- potential categorical inconsistencies
- class imbalance in the churn target

Deliverable:
- cleaned dataset ready for training
- concise notes explaining what was wrong and how it was fixed

### Phase 2 — Baseline model and metric design (1.5 to 2 hours)
Focus:
- create a train/validation split
- train a baseline model
- evaluate using a metric appropriate to churn prediction
- reason about model quality and business value

Recommended choice:
- `roc_auc` as the primary metric
- `precision`, `recall`, and `F1` as secondary checks

Reasoning:
- churn is usually imbalanced
- ranking likely churners is more useful than raw overall accuracy
- the business need is to identify risk, not just score a label correctly by chance

Deliverable:
- trained, tested model
- documented metric justification

### Phase 3 — Reusable prediction service (1 hour)
Focus:
- expose churn prediction as a callable backend function
- return structured outputs such as:
  - risk_score
  - predicted_label
  - top_factors
  - customer summary

Deliverable:
- backend function usable by both the UI and the agent

### Phase 4 — Python backend API (1.5 to 2 hours)
Focus:
- create a simple backend service around the model and data functions
- expose endpoints for:
  - single-customer churn prediction
  - segment-level aggregate risk
  - dataset/feature insights
  - agent operations

Recommended endpoints:
- `POST /predict`
- `POST /predict-batch`
- `POST /insights`
- `POST /agent/query`

Deliverable:
- API that the frontend can call live

### Phase 5 — React frontend (1.5 to 2 hours)
Focus:
- build a minimal but real chat UI
- connect to backend endpoints
- show errors gracefully
- avoid hardcoded results

User flows:
- ask a churn question
- check a customer profile
- evaluate a hypothetical customer
- request segment-level churn statistics

Deliverable:
- working React app that calls backend services

### Phase 6 — Agent loop and verification (2 to 3 hours)
Focus:
- give the agent tools for real computation
- require tool-based reasoning rather than freeform guesses
- make the agent plan multi-step questions
- verify empty results, invalid inputs, and suspicious outputs before finalizing

Required agent behavior:
- plan the task before answering
- call the model tool when needed
- query the dataset for actual numbers
- check results for reasonableness
- refuse to invent figures

Deliverable:
- multi-step analytical agent with verification loop

### Phase 7 — Documentation and validation (1 hour)
Focus:
- finalize README
- document data issues and model decisions
- write reflection
- run validation checks
- ensure the app and backend can start locally

Deliverable:
- complete README and honest time reflection

## Architecture summary
- `frontend/` — React chat app
- `backend/` — FastAPI + model + agent + utilities
- `notebook/` — data exploration and pipeline derivation
- `problem/` — source data and brief
- `docs/` — long-form project notes

## Code standards
- keep each area in separate modules
- make functions callable and reusable
- prefer clear names over clever abstractions
- keep error handling simple and human-readable
- avoid hidden side effects

## Definition of done
- cleaned dataset with recorded decisions
- working churn model with a justified metric
- reusable prediction function
- separate frontend and backend
- working real-time chat interaction
- agent that plans and verifies before answering
- complete docs and reflection

## If time gets tight
Priority order:
1. cleaned data + working model
2. backend API + inference
3. frontend chat app
4. agent verification loop
5. final docs and Docker

## Stretch goals
Only if time remains:
- second critic agent
- charts in responses
- eval set for accuracy and hallucination rate
- deployment via Streamlit or Ngrok
- Docker Compose enhancement
