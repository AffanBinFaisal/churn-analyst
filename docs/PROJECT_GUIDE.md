# Detailed Project Guide

## 1. Overview
This project is a churn-risk analytics system built around a telecom customer dataset. The goal is to combine data cleaning, model training, a backend inference service, and a frontend chat interface into a single, modular solution that shows real reasoning and engineering quality.

The project is designed around a clear split:
- backend: business logic, data processing, model inference, and agent orchestration
- frontend: user-facing chat interface
- notebook: experimentation and documentation of model/train decisions

## 2. Business problem
The dataset contains customer-level telecom information and a churn label. The challenge is to enable an end user to ask questions such as:
- which customers are likely to churn?
- how does churn vary by region or contract type?
- what is the current churn risk for a customer?
- how would risk change under different hypothetical conditions?

The system should provide both aggregate analytics and individual customer-level risk assessment.

## 3. Technical goals
The assessment expects the following outcomes:
1. data cleaning and documented findings
2. model training and evaluation
3. model exposed as callable logic
4. backend API for model queries
5. React chat frontend
6. agent that uses tools and validates answers
7. clear repository documentation

## 4. Data understanding
The dataset includes both categorical and numerical customer fields, including service use, billing, and contract data. The target feature is `Churn`, which is the label to predict.

## 5. Data issues expected
The project should explicitly look for and document problems such as:
- missing numeric values
- empty strings in fields that should be numeric
- inconsistent categorical labels
- incorrect type interpretation in columns like `TotalCharges`
- churn imbalance

These are not only cleaning issues—they affect feature engineering and model quality.

## 6. Model strategy
A straightforward supervised classification pipeline is appropriate here.

Recommended approach:
- preprocess categorical features
- handle missing values
- train a logistic regression, random forest, or gradient-boosted model
- evaluate the model using a metric suited to churn risk ranking

A simple but robust pipeline is preferable to a more complex model when time is limited.

## 7. Metric choice and justification
The best metric is likely ROC-AUC because:
- churn is often imbalanced
- the business priority is identifying likely churners early
- the model is being used to rank risk rather than to maximize raw accuracy alone

Secondary metrics can include:
- precision and recall
- F1 score
- confusion matrix

The metric should be justified in writing, not chosen only because it looks good numerically.

## 8. Backend design
The backend should be organized into clear modules, for example:
- `data_cleaning.py`
- `model_pipeline.py`
- `predictor.py`
- `agent.py`
- `api.py`
- `tools.py`

These modules should be responsible for:
- loading and cleaning the dataset
- training the model
- serving predictions
- answering user queries through an agent
- exposing data operations as safe, controlled tools

## 9. Frontend design
The frontend should be a React app with a simple layout:
- chat panel
- message history
- input box
- optional metric summary card
- optional quick suggestions for user prompts

The frontend should not contain hardcoded answers; it must call backend endpoints live.

## 10. Agent design
The agent should operate as a planning and verification loop, not as a one-shot prompt. It should:
1. interpret the user question
2. decide which tool or model to call
3. run the real computation
4. inspect the result for errors or emptiness
5. either answer from computed data or retry
6. cite only values actually computed

This is essential because the assessment explicitly tests whether the agent can avoid hallucinated numbers.

## 11. Tooling approach
The backend should provide safe tools such as:
- model prediction tool
- dataset summary tool
- row filter tool
- aggregate risk tool
- segment comparison tool

These tools should be restricted and controlled so the agent can only run reasonable data operations.

## 12. Security and reliability expectations
The agent should handle:
- empty result sets
- invalid customer IDs
- poor prompts
- malformed JSON or tool calls
- missing data during inference

It should never crash the app with a raw stack trace. A concise error message is preferred.

## 13. What a successful implementation looks like
A strong submission should include:
- notebook with data cleaning and model evaluation
- model logic exposed as a callable module or API
- backend serving real predictions
- frontend user interface connected to real backend calls
- agent that uses tools and validates outputs
- documentation that explains business trade-offs and reasoning

## 14. Recommended execution order
To stay fast and avoid wrong turns, use this order:
1. clean the dataset
2. train a baseline model
3. package prediction functions
4. build backend API
5. build React frontend
6. add agent logic
7. verify with a few sample questions
8. write final docs and reflections

## 15. Time management guidance
The project is meant to be completed in a focused effort window. The best strategy is to avoid the trap of polishing early. Spend time on:
- correct data handling
- meaningful model evaluation
- stable backend structure
- real UI wiring

Everything else is secondary.

## 16. Final submission note
The final repository should be coherent, honest, and understandable. The goal is not to impress with complexity; it is to demonstrate systematic engineering under tight constraints.
