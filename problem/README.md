# Problem Folder

## Purpose
This folder stores the assessment brief and the dataset for the churn prediction task.

## Files
- `ATS_AI_Engineer_Assessment_Brief.pdf` — assessment brief
- `data.csv` — telecom customer dataset used for churn analysis

## Dataset notes
The dataset is a telecom customer churn dataset with customer attributes, service usage, billing data, and a `Churn` target variable.

## Initial data concerns to check
- missing values in numeric fields
- empty strings or whitespace values
- type coercion issues (`TotalCharges` is often parsed as string)
- categorical fields that need encoding
- class imbalance in churn target

## Scope
The work here is to:
- clean the data
- build a churn model
- explain findings in the notebook and README
- support the agent and app with real computations
