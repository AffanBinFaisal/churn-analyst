# Backend

## Purpose
The backend hosts the churn model, data tools, and agent logic that power the application.

## Main modules
- `data_pipeline.py` — dataset loading and cleaning
- `model_service.py` — model training and inference
- `agent.py` — lightweight question answering logic
- `api.py` — FastAPI endpoints

## Run
```bash
cd backend
pip install -r requirements.txt
python api.py
```

The API runs on port 8000.
