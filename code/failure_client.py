"""Client for the deployed machine-failure model. All input checks run here, before AWS is called."""
import re

import boto3

from features import encode_reading, to_csv


class FailureClient:
    def __init__(self, endpoint, card, runtime=None):
        self.endpoint = endpoint
        self.threshold = card["threshold"]
        self.version = card["model_version"]
        self.runtime = runtime or boto3.client("sagemaker-runtime")

    def score_rows(self, rows):
        """Send encoded rows (no labels) to the endpoint and return one score per row."""
        reply = self.runtime.invoke_endpoint(
            EndpointName=self.endpoint, ContentType="text/csv", Body=to_csv(rows))
        text = reply["Body"].read().decode()
        scores = [float(x) for x in re.split(r"[,\s]+", text.strip())]
        if len(scores) != len(rows):
            raise RuntimeError(f"sent {len(rows)} rows, got {len(scores)} scores")
        return scores

    def predict(self, reading):
        """score is the raw model output, not a calibrated probability."""
        score = self.score_rows([encode_reading(reading)])[0]
        return {"predicted_class": int(score >= self.threshold),
                "score": round(score, 6), "model_version": self.version}
