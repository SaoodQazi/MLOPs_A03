"""Run inside a SageMaker Studio / notebook instance (ml.t3.medium) from the aws/ folder:
    python sagemaker_launch.py          (or paste into notebook cells)
Trains a managed job, then deploys a Serverless Inference endpoint."""
import time

import numpy as np
import pandas as pd
import sagemaker
from sagemaker.serverless import ServerlessInferenceConfig
from sagemaker.sklearn.estimator import SKLearn
from sklearn.datasets import fetch_california_housing

ENDPOINT = "propval-serverless"
session = sagemaker.Session()
role = sagemaker.get_execution_role()
bucket = session.default_bucket()
print("Bucket:", bucket)

# same deterministic shuffle as load_data.py; first 80% = baseline + new batch
df = fetch_california_housing(as_frame=True).frame
df = df.iloc[np.random.default_rng(42).permutation(len(df))].reset_index(drop=True)
df.iloc[: int(len(df) * 0.8)].to_csv("train.csv", index=False)
train_s3 = session.upload_data("train.csv", bucket=bucket, key_prefix="propval/train")

est = SKLearn(entry_point="sagemaker_train.py", source_dir=".", role=role,
              instance_type="ml.m5.xlarge", instance_count=1,
              framework_version="1.2-1", py_version="py3", sagemaker_session=session)
est.fit({"train": train_s3})
print("model.tar.gz:", est.model_data)

predictor = est.deploy(
    serverless_inference_config=ServerlessInferenceConfig(memory_size_in_mb=2048, max_concurrency=2),
    endpoint_name=ENDPOINT)
print("Endpoint:", ENDPOINT, "deployed")
