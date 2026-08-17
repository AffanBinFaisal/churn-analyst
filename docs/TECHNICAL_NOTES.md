# Technical Notes

## Project architecture decisions
The project uses a two-layer setup to keep responsibilities distinct:

### Frontend
- React app
- handles conversation UI
- sends requests to backend
- receives structured answers

### Backend
- Python service
- loads prepared dataset
- runs model inference
- exposes safe data tools
- coordinates agent workflow

## Why separate frontend and backend
This separation is useful because it mirrors the way real AI products are built. It also makes the project easier to test and easier to explain during review.

## Data handling notes
The project should not blindly trust the raw CSV. The dataset may contain:
- missing values
- type coercion problems
- feature values that look numeric but are stored as text
- target imbalance

These issues need to be explicitly handled in a structured way.

## Model notes
A lightweight classifier is sufficient. The project should prioritize a stable pipeline over a highly complex architecture. Prediction quality is more important than model novelty.

## Agent notes
The agent should use structured steps and tool calls rather than acting like a chatbot that just prints raw LLM text. The real value is in the computation and validation loop.

## Risk management
The team should avoid:
- hardcoded outputs
- fabricated numbers
- overpromising model confidence
- poor error handling

The system should be explicit about what was actually computed and what is inferred.
