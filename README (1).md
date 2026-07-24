# AWS Cloud-Based ML Deployment Pipeline

An event-driven machine learning pipeline built on AWS: new data lands in
S3, a Lambda function triggers a SageMaker training job, and the trained
model is served in real time behind a SageMaker inference endpoint.

## Architecture

```
                ┌─────────────────────┐
   New data --> │   S3 (raw-data/)     │
                └──────────┬──────────┘
                           │  ObjectCreated event
                           ▼
                ┌─────────────────────┐
                │   AWS Lambda         │  <- lambda_function.py
                │ (event trigger)      │
                └──────────┬──────────┘
                           │  CreateTrainingJob
                           ▼
                ┌─────────────────────┐
                │  SageMaker Training  │  <- train.py
                │       Job            │
                └──────────┬──────────┘
                           │  model.tar.gz
                           ▼
                ┌─────────────────────┐
                │  S3 (model-artifacts/)│
                └──────────┬──────────┘
                           │  deploy.py
                           ▼
                ┌─────────────────────┐
                │ SageMaker Endpoint   │  <- inference.py
                │  (real-time hosting) │
                └──────────┬──────────┘
                           │  invoke_endpoint
                           ▼
                    Client applications
```

## Components

| File | Purpose |
|---|---|
| `train.py` | SageMaker training entry point (loads data from S3 channel, trains a RandomForest, saves artifact) |
| `inference.py` | `model_fn` / `input_fn` / `predict_fn` / `output_fn` handlers for the SageMaker serving container |
| `launch_training.py` | Local launcher script — uses the SageMaker Python SDK to kick off a real training job from your machine |
| `lambda_function.py` | Lambda handler triggered by S3 uploads — kicks off retraining or routes inference requests (event-driven variant, see note below) |
| `deploy.py` | Local script to deploy a trained model artifact to a live SageMaker endpoint |
| `s3_utils.py` | Helper functions for uploading/downloading data and artifacts |

## Setup

Requires **Python 3.12** and the **SageMaker Python SDK v2** (v3 dropped Windows support and renamed several core classes, so this project is pinned to v2):

```bash
pip install "sagemaker<3" boto3 scikit-learn pandas joblib
```

You'll also need:
- An AWS account with SageMaker + S3 permissions (an IAM user, not root)
- The AWS CLI installed and configured (`aws configure`)
- An IAM role for SageMaker to assume, with `AmazonSageMakerFullAccess` and `AmazonS3FullAccess` attached
- An S3 bucket with `raw-data/` and `model-artifacts/` prefixes

## How this was actually deployed

This project was deployed end-to-end on a real AWS account rather than left as untested code. Steps taken:

1. **Created an S3 bucket** for the pipeline:
   ```bash
   aws s3 mb s3://mitarth-ml-pipeline-2026 --region us-east-1
   aws s3api put-object --bucket mitarth-ml-pipeline-2026 --key raw-data/
   aws s3api put-object --bucket mitarth-ml-pipeline-2026 --key model-artifacts/
   ```

2. **Created a dedicated IAM execution role** for SageMaker (rather than using account root or personal credentials for the training job itself):
   ```bash
   aws iam create-role --role-name SageMakerMLPipelineRole --assume-role-policy-document file://trust-policy.json
   aws iam attach-role-policy --role-name SageMakerMLPipelineRole --policy-arn arn:aws:iam::aws:policy/AmazonSageMakerFullAccess
   aws iam attach-role-policy --role-name SageMakerMLPipelineRole --policy-arn arn:aws:iam::aws:policy/AmazonS3FullAccess
   ```

3. **Uploaded sample training data** to the `raw-data/` prefix:
   ```bash
   aws s3 cp sample_training_data.csv s3://mitarth-ml-pipeline-2026/raw-data/sample_training_data.csv
   ```

4. **Launched a real SageMaker training job** using the SDK (`launch_training.py`), which packages `train.py`, spins up an `ml.m5.large` training instance, trains a RandomForest classifier, and writes the model artifact back to `model-artifacts/`:
   ```bash
   python launch_training.py
   ```

5. **Deployed the trained model** to a live real-time inference endpoint:
   ```bash
   python deploy.py \
     --model_data s3://mitarth-ml-pipeline-2026/model-artifacts/<job-name>/output/model.tar.gz \
     --role arn:aws:iam::<account-id>:role/SageMakerMLPipelineRole \
     --endpoint_name ml-pipeline-endpoint
   ```

6. **Tested the endpoint** with a live prediction request, then **deleted the endpoint** immediately afterward to avoid ongoing hourly charges — a live endpoint bills continuously until deleted, unlike a training job which stops on its own.

## Note on the Lambda / event-driven variant

`lambda_function.py` shows the fully event-driven version of this pipeline — where uploading data to S3 automatically triggers retraining via a Lambda `ObjectCreated` trigger, instead of manually running `launch_training.py`. This is the more production-realistic pattern and is included as the "next step" architecture; the local `launch_training.py` path was used for the live demo since it's simpler to trigger, watch, and tear down for a portfolio walkthrough.

## Notes on cost

SageMaker training jobs and hosted endpoints incur charges while running,
billed per second. This project uses `ml.m5.large`, one of the smaller
general-purpose instance types. A training job on a small dataset like
`sample_training_data.csv` finishes in a few minutes and costs a small
fraction of a dollar (or nothing, if within AWS Free Tier limits).

**The real cost risk is a live endpoint left running** — training jobs
stop automatically, but an inference endpoint bills continuously per
hour until manually deleted. Always delete the endpoint right after
testing:
```bash
aws sagemaker delete-endpoint --endpoint-name ml-pipeline-endpoint
aws sagemaker delete-endpoint-config --endpoint-config-name ml-pipeline-endpoint
aws sagemaker delete-model --model-name <model-name-from-deploy-output>
```

## Possible extensions

- Add a Step Functions state machine to orchestrate training →
  evaluation → conditional deployment.
- Add CloudWatch alarms on endpoint latency/error rate.
- Swap the RandomForest for a PyTorch or XGBoost model via SageMaker's
  built-in framework containers.
