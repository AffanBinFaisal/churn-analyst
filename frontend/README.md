# Frontend

Enterprise light-theme React dashboard for the Adept Churn Intelligence platform.

## Features
- **Analyst Chat** — model-driven Q&A with execution trace and chart output
- **Risk Simulator** — what-if for existing customers, or score new prospects without an ID
- **Dataset Overview** — live baseline metrics and segment churn rates

## Run
```bash
cd frontend
npm install
npm run dev
```

Open http://localhost:5173. Copy `.env.example` to `.env` if the backend is not on `http://localhost:8000`.

Production builds (`npm run build`) use `.env.production`, which leaves `VITE_API_BASE_URL` empty so the UI calls the same origin. That is required when FastAPI serves `frontend/dist` on Render or Hugging Face.

## Theme
Single professional light theme — white surfaces, slate text, navy accent. No dark mode toggle.
