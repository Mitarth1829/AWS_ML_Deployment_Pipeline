"""
s3_utils.py
-----------
Small helper utilities for uploading/downloading data and model
artifacts to/from S3, used by local scripts and tests.
"""

import boto3
from botocore.exceptions import ClientError


def upload_file(local_path: str, bucket: str, s3_key: str) -> bool:
    s3 = boto3.client("s3")
    try:
        s3.upload_file(local_path, bucket, s3_key)
        print(f"Uploaded {local_path} -> s3://{bucket}/{s3_key}")
        return True
    except ClientError as e:
        print(f"Upload failed: {e}")
        return False


def download_file(bucket: str, s3_key: str, local_path: str) -> bool:
    s3 = boto3.client("s3")
    try:
        s3.download_file(bucket, s3_key, local_path)
        print(f"Downloaded s3://{bucket}/{s3_key} -> {local_path}")
        return True
    except ClientError as e:
        print(f"Download failed: {e}")
        return False


def list_objects(bucket: str, prefix: str = "") -> list:
    s3 = boto3.client("s3")
    response = s3.list_objects_v2(Bucket=bucket, Prefix=prefix)
    return [obj["Key"] for obj in response.get("Contents", [])]
