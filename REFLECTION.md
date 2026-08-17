# Project Reflection

### 1. The Hardest Part
The most challenging architectural problem was **guaranteeing strict zero-hallucination** while maintaining fluid conversational responses. Standard LLM chains often introduce subtly fabricated numbers or misinterpret statistical scales (e.g. confusing 0.427 with 4.27% or projecting arbitrary probabilities). Designing an independent **Critic Verification pass** that programmatically parses every numeric claim, tokenizes surrounding context, and asserts an exact trace against sandboxed pandas execution results proved to be the key engineering solution to make the agent truly trustworthy.

### 2. What Was Learned & Built
- **LangGraph StateGraph Patterns**: Structuring agent execution as a stateful graph (`plan` ➔ `execute` ➔ `verify` ➔ `synthesize` ➔ `critic`) made the workflow deterministic, debuggable, and transparent to the end user.
- **Counterfactual "What-If" Modeling**: Transforming a static classification pipeline into an interactive counterfactual tool required computing calibrated probabilities and decomposing directional feature contributions so users can test actionable retention interventions.
- **Sandboxed Execution Security**: Building AST-level validation for code execution ensured that arbitrary user queries could execute pandas aggregations without risking insecure imports or unsafe system calls.

### 3. What I Would Do Differently With More Time
- **Dynamic Chart Serialization**: Implement server-side Vega-Lite / Plotly JSON rendering to generate interactive multi-layered charts directly within the streaming chat interface.
- **SHAP TreeExplainer**: Integrate TreeSHAP with an XGBoost / LightGBM ensemble to provide exact game-theoretic Shapley values for non-linear feature interaction explanations.
- **Persistent Multi-Turn Session Memory**: Implement Redis/SQLite checkpointing for LangGraph to maintain conversation context across long multi-turn analytical sessions.
