# Data dictionary

Source: UCI AI4I 2020 Predictive Maintenance Dataset, DOI 10.24432/C5HS5C (CC BY 4.0). The recorded CSV contains 10,000 rows and 14 columns; no missing values or duplicate rows were reported. Only the six rows marked **Feature** below enter the XGBoost model, in the exact order shown.

## Source CSV
| Source column | Type | Unit / values | Meaning | Role / client field |
|---|---|---|---|---|
| Type | Categorical string | L, M, H | Product quality grade | Feature 1: `type`; L=0, M=1, H=2 |
| Air temperature [K] | Float | Kelvin | Ambient air temperature | Feature 2: `air_temp_k` |
| Process temperature [K] | Float | Kelvin | Process temperature | Feature 3: `process_temp_k` |
| Rotational speed [rpm] | Integer | Revolutions/min | Rotational speed of machine | Feature 4: `speed_rpm` |
| Torque [Nm] | Float | Newton-metres | Rotational force | Feature 5: `torque_nm` |
| Tool wear [min] | Integer | Minutes | Accumulated tool wear | Feature 6: `tool_wear_min` |
| Machine failure | Integer | 0, 1 | Overall machine-failure label | Target, never an inference input |
| UDI | Integer | Identifier | Unique record identifier in source | Excluded identifier |
| Product ID | String | Identifier | Product identifier | Excluded identifier |
| TWF | Integer | 0, 1 | Tool wear failure flag | Excluded outcome flag |
| HDF | Integer | 0, 1 | Heat dissipation failure flag | Excluded outcome flag |
| PWF | Integer | 0, 1 | Power failure flag | Excluded outcome flag |
| OSF | Integer | 0, 1 | Overstrain failure flag | Excluded outcome flag |
| RNF | Integer | 0, 1 | Random failure flag | Excluded outcome flag |

Failure-mode flags are excluded to avoid outcome leakage. Identifiers are excluded. Fixed ordinal encoding is applied consistently by `features.py`; all model features are sent as floats. Single-reading input requires all six fields, with Type one of L/M/H and numeric fields finite numbers (not strings, booleans, infinity or NaN). No physical min/max limits are enforced.

## Inference response
| Field | Type | Meaning |
|---|---|---|
| `predicted_class` | Integer | 0 = no failure, 1 = failure; score >= 0.5 gives 1 |
| `score` | Float | Raw XGBoost output rounded to six decimals for single readings; not calibrated |
| `model_version` | String | Model identifier, recorded as ai4i-xgb-1.0.0 |

## Generated files
| File | Field(s) | Meaning |
|---|---|---|
| outputs/test_inputs.csv | record_id + six original feature names | Held-out sensor readings; record_id is the original dataframe row index, not UDI or a model feature |
| outputs/test_labels.csv | record_id, Machine failure | Held-out true labels, stored separately from endpoint inputs |
| outputs/endpoint_predictions.csv | record_id, score, predicted | Full test-set scores and thresholded classes |
| outputs/test_cases.csv | case, expected, actual, score, version, match | Six valid and four invalid example outcomes; blank score/version for rejected requests |
| example_inputs.json | six client fields | Sample input payloads drawn from held-out test records |
| outputs/results.json | test, confusion, consistency, latency_ms, test_set_seconds, endpoint_instance, training_seconds, model_bytes | Recorded evaluation and runtime measurements |
| model_package/model_card.json | model_version, selected_run, threshold, positive_class, features, type_encoding, hyperparameters, container, versions, dataset_sha256, split, model_sha256, model_bytes, training_instance, training_seconds, validation | Model provenance, reproducibility and validation metadata |

Training and validation CSVs uploaded to S3 are headerless, with target first followed by the six encoded features. Inference payloads contain six encoded features only, without headers, labels or record identifiers.
