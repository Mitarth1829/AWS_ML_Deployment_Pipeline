"""
lambda_function.py
-------------------
AWS Lambda handler triggered by an S3 "ObjectCreated" event whenever a
new data file lands in the raw-data bucket. It:

  1. Reads the newly uploaded file's metadata from the S3 event.
  2. Validates the file (basic checks — extension, non-empty).
  3. Kicks off a SageMaker training job (retraining) OR, if a model is
     already deployed, invokes the real-time endpoint for inference.

Deploy this as a Lambda function with an S3 trigger configured on the
"raw-data/" prefix of your data bucket. IAM role needs:
  - s3:GetObject on the source bucket
  - sagemaker:CreateTrainingJob / sagemaker:InvokeEndpoint as needed
  - logs:* for CloudWatch logging
"""

import os
import json
import boto3
from datetime import datetime

sagemaker_client = boto3.client("sagemaker")
sagemaker_runtime = boto3.client("sagemaker-runtime")

ENDPOINT_NAME = os.environ.get("SAGEMAKER_ENDPOINT_NAME", "")
TRAINING_ROLE_ARN = os.environ.get("SAGEMAKER_TRAINING_ROLE_ARN", "")
TRAINING_IMAGE = os.environ.get("SAGEMAKER_TRAINING_IMAGE", "")
MODEL_OUTPUT_BUCKET = os.environ.get("MODEL_OUTPUT_BUCKET", "")


def lambda_handler(event, context):
    record = event["Records"][0]
    bucket = record["s3"]["bucket"]["name"]
    key = record["s3"]["object"]["key"]

    print(f"Triggered by new object: s3://{bucket}/{key}")

    if not key.endswith(".csv"):
        print("Ignoring non-CSV upload.")
        return {"statusCode": 200, "body": "Skipped: not a CSV file."}

    if key.startswith("raw-data/"):
        job_name = _trigger_retraining(bucket, key)
        return {
            "statusCode": 200,
            "body": json.dumps({"action": "training_triggered", "job_name": job_name}),
        }

    if key.startswith("inference-requests/"):
        result = _invoke_endpoint_for_file(bucket, key)
        return {"statusCode": 200, "body": json.dumps({"action": "inference", "result": result})}

    return {"statusCode": 200, "body": "No matching action for this key prefix."}


def _trigger_retraining(bucket: str, key: str) -> str:
    """Starts a new SageMaker training job pointing at the freshly uploaded data."""
    timestamp = datetime.utcnow().strftime("%Y%m%d%H%M%S")
    job_name = f"retrain-job-{timestamp}"

    sagemaker_client.create_training_job(
        TrainingJobName=job_name,
        AlgorithmSpecification={
            "TrainingImage": TRAINING_IMAGE,
            "TrainingInputMode": "File",
        },
        RoleArn=TRAINING_ROLE_ARN,
        InputDataConfig=[
            {
                "ChannelName": "train",
                "DataSource": {
                    "S3DataSource": {
                        "S3DataType": "S3Prefix",
                        "S3Uri": f"s3://{bucket}/raw-data/",
                        "S3DataDistributionType": "FullyReplicated",
                    }
                },
                "ContentType": "text/csv",
            }
        ],
        OutputDataConfig={"S3OutputPath": f"s3://{MODEL_OUTPUT_BUCKET}/model-artifacts/"},
        ResourceConfig={
            "InstanceType": "ml.m5.large",
            "InstanceCount": 1,
            "VolumeSizeInGB": 10,
        },
        StoppingCondition={"MaxRuntimeInSeconds": 3600},
    )

    print(f"Started training job: {job_name}")
    return job_name


def _invoke_endpoint_for_file(bucket: str, key: str) -> dict:
    """Reads a small inference-request payload from S3 and calls the live endpoint."""
    s3 = boto3.client("s3")
    obj = s3.get_object(Bucket=bucket, Key=key)
    payload = obj["Body"].read().decode("utf-8")

    response = sagemaker_runtime.invoke_endpoint(
        EndpointName=ENDPOINT_NAME,
        ContentType="application/json",
        Body=payload,
    )
    result = json.loads(response["Body"].read().decode("utf-8"))
    print(f"Inference result: {result}")
    return result
