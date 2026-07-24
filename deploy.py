"""
deploy.py
---------
Deploys a trained model artifact to a real-time SageMaker inference
endpoint using the SageMaker Python SDK. Run this locally (with AWS
credentials configured) after a training job has completed.

Usage:
    python deploy.py \
        --model_data s3://my-bucket/model-artifacts/model.tar.gz \
        --role arn:aws:iam::123456789012:role/SageMakerExecutionRole \
        --endpoint_name ml-pipeline-endpoint
"""

import argparse
from sagemaker.sklearn.model import SKLearnModel


def deploy(model_data: str, role: str, endpoint_name: str, instance_type: str = "ml.m5.large"):
    model = SKLearnModel(
        model_data=model_data,
        role=role,
        entry_point="inference.py",
        framework_version="1.2-1",
    )

    predictor = model.deploy(
        initial_instance_count=1,
        instance_type=instance_type,
        endpoint_name=endpoint_name,
    )

    print(f"Model deployed. Endpoint name: {predictor.endpoint_name}")
    return predictor


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_data", required=True, help="S3 URI of the trained model.tar.gz")
    parser.add_argument("--role", required=True, help="SageMaker execution role ARN")
    parser.add_argument("--endpoint_name", required=True, help="Name for the live endpoint")
    parser.add_argument("--instance_type", default="ml.m5.large")
    args = parser.parse_args()

    deploy(args.model_data, args.role, args.endpoint_name, args.instance_type)


if __name__ == "__main__":
    main()
