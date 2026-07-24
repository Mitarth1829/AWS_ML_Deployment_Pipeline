"""
test_endpoint.py
-----------------
Sends a real test prediction request to the live SageMaker endpoint
and prints the result. Run this right after deploying, then delete
the endpoint immediately afterward to avoid ongoing charges.
"""

import boto3
import json

ENDPOINT_NAME = "ml-pipeline-endpoint"
REGION = "us-east-1"

runtime = boto3.client("sagemaker-runtime", region_name=REGION)

# Sample input matching the feature columns used in training:
# feature1, feature2, feature3
payload = {
    "instances": [
        {"feature1": 8.5, "feature2": 9.0, "feature3": 7.2},
        {"feature1": 1.0, "feature2": 0.5, "feature3": 2.1},
    ]
}

response = runtime.invoke_endpoint(
    EndpointName=ENDPOINT_NAME,
    ContentType="application/json",
    Body=json.dumps(payload),
)

result = json.loads(response["Body"].read().decode("utf-8"))
print("=== PREDICTION RESULT ===")
print(json.dumps(result, indent=2))
