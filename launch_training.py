"""
launch_training.py
-------------------
Run this LOCALLY (on your own machine, with AWS credentials configured)
to kick off a real SageMaker training job using train.py as the entry
point script. This uses the SageMaker Python SDK v2 SKLearn Estimator,
which handles packaging train.py and running it inside a managed
scikit-learn training container.

Before running:
  - Replace ROLE_ARN below with your SageMaker execution role ARN
  - Replace BUCKET below with your actual S3 bucket name
"""

from sagemaker.sklearn.estimator import SKLearn
from sagemaker.inputs import TrainingInput

ROLE_ARN = "arn:aws:iam::708380010378:role/SageMakerMLPipelineRole"
BUCKET = "mitarth-ml-pipeline-2026"
REGION = "us-east-1"

sklearn_estimator = SKLearn(
    entry_point="train.py",
    role=ROLE_ARN,
    instance_type="ml.m5.large",
    instance_count=1,
    framework_version="1.2-1",
    py_version="py3",
    hyperparameters={
        "n_estimators": 100,
        "max_depth": 10,
        "target_column": "label",
    },
    output_path=f"s3://{BUCKET}/model-artifacts/",
)

train_input = TrainingInput(
    s3_data=f"s3://{BUCKET}/raw-data/",
    content_type="text/csv",
)

if __name__ == "__main__":
    print("Starting SageMaker training job... this will take a few minutes.")
    sklearn_estimator.fit({"train": train_input}, wait=True)
    print("Training complete!")
    print(f"Model artifact location: {sklearn_estimator.model_data}")
