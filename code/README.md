# AI4I machine-failure detection on AWS SageMaker

A binary classification demonstration using the AI4I 2020 predictive maintenance dataset and AWS SageMaker XGBoost. The practical implementation and recorded AWS execution were completed with Claude AI in the AWS sandbox. The accompanying report explains the recorded implementation and results.

## Dataset and model
- Source: UCI AI4I 2020 Predictive Maintenance Dataset, DOI: [10.24432/C5HS5C](https://doi.org/10.24432/C5HS5C), CC BY 4.0.
- 10,000 synthetic records; 339 machine failures (3.39%).
- Six features in fixed order; target: `Machine failure` (0 = no failure, 1 = failure).
- Stratified 70/15/15 split, seed 214; selected weighted XGBoost model `ai4i-xgb-1.0.0`.
- Threshold: 0.5. The score is a raw model output, not a calibrated probability.

## Repository layout
| File | Purpose |
|---|---|
| `1_prepare_and_train.ipynb` | Fetch/check dataset, encode features, split, upload training data, train two models, select by validation F1, save package. |
| `2_deploy_and_test.ipynb` | Deploy saved model to SageMaker, test valid/invalid inputs, run client unit tests, evaluate held-out test set and timing. |
| `3_recreate_and_cleanup.ipynb` | Recreate endpoint using the saved artifact without retraining, compare predictions and clean up. |
| `features.py` | Shared six-field schema, type encoding, input validation and CSV formatting. |
| `failure_client.py` | SageMaker runtime wrapper that returns score, class and model version. |
| `test_failure_client.py` | Nine offline tests using a fake runtime. |
| `example_inputs.json` | Six held-out readings used in the deployment and recreation tests. |
| `requirements.txt` | Pinned Python dependencies. |
| `DATA_DICTIONARY.md` | Source fields, client fields, labels and output files. |
| `model_package/` | Selected trained model archive and model card with checksum and configuration. |
| `outputs/` | Test data/labels, predictions, examples, plots and evaluation summary. |

## Reproduce in an authorized AWS sandbox
1. Start a permitted AWS lab and open the code directory in a SageMaker notebook environment (recorded Python version: 3.10.20). Use an execution role with permissions for S3, training, model creation, endpoint creation/invocation and cleanup. The original region was `us-east-1`.
2. Verify the permitted S3 bucket exists. Each notebook derives the default name `sagemaker-{REGION}-{ACCOUNT}`; change `BUCKET` consistently if the lab uses another bucket. Never hardcode or publish credentials.
3. Run notebook 1 from top to bottom. It installs the pinned requirements (restart the kernel if necessary), generates the files, and trains two jobs. Use a permitted instance type; the recorded run used `ml.m4.xlarge`.
4. Run notebook 2 from top to bottom. It creates an endpoint and writes `outputs/endpoint_name.txt`, which notebook 3 requires. Run `python -m pytest -q test_failure_client.py` for offline client tests after installing dependencies.
5. Run notebook 3 after notebook 2. It removes the initial endpoint if present, verifies the saved model SHA-256, uploads the same artifact, creates a second endpoint, checks six scores, then removes the second endpoint and its configuration.
6. Check the SageMaker endpoint list and delete any remaining active endpoints or configurations you own, subject to lab permissions. The recorded run could not delete two model entries (AccessDeniedException); S3 artifacts were intentionally retained. End the lab only after exporting all evidence and files. Re-running AWS notebooks can incur charges and requires available permissions.

## Input/output example
Use the example readings from `example_inputs.json`:
```python
import json
from failure_client import FailureClient

with open("model_package/model_card.json") as f:
    card = json.load(f)
with open("example_inputs.json") as f:
    reading = json.load(f)[1]
client = FailureClient("YOUR_ACTIVE_ENDPOINT_NAME", card)
print(client.predict(reading))
```
The recorded second example returned class 1, score 0.999878, model version ai4i-xgb-1.0.0. Calling this snippet requires a live authorized endpoint.

## Recorded results
| Model (validation) | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Majority baseline | 96.60% | 0% | 0% | 0% |
| Original | 98.13% | 78.05% | 62.75% | 69.57% |
| Weighted (selected) | 98.00% | 71.43% | 68.63% | 70.00% |

The weighted model achieved 98.80% accuracy, 85.11% precision, 78.43% recall and 81.63% F1 on 1,500 held-out test records. Confusion matrix: TN 1442, FP 7, FN 11, TP 40. Five of six example predictions matched the labels, all four invalid examples were rejected, and the recorded nine offline tests passed. All 1,500 endpoint classes matched the saved model, with zero maximum score difference. The recreated endpoint matched the six original example scores within 1e-5. Median observed single-request latency: 10.8 ms (30 requests; maximum 16.2 ms).

## Limitations and privacy
This is a synthetic-data demonstration, not a production maintenance system. Some failures are missed; raw scores are uncalibrated, input validation does not enforce physical operating ranges, and the encoded batch path assumes prepared numeric data. Timing reflects one sandbox run. No screenshots, student IDs, credentials or live endpoint name file should be committed. Notebook outputs use account placeholders. Keep screenshots private and submit only through the authorized course channel.
