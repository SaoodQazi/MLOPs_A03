"""Invoke the SageMaker endpoint with boto3. Usage: python aws/invoke_endpoint.py [endpoint] [region]"""
import json
import sys
import time

import boto3

endpoint = sys.argv[1] if len(sys.argv) > 1 else "propval-serverless"
region = sys.argv[2] if len(sys.argv) > 2 else "us-east-1"
row = "8.3252,41.0,6.984127,1.02381,322.0,2.555556,37.88,-122.23"
rt = boto3.client("sagemaker-runtime", region_name=region)
for label in ("first (cold)", "second (warm)"):
    t0 = time.perf_counter()
    r = rt.invoke_endpoint(EndpointName=endpoint, ContentType="text/csv", Accept="application/json", Body=row)
    ms = (time.perf_counter() - t0) * 1000
    print(f"{label}: {json.loads(r['Body'].read())}  round-trip={ms:.0f} ms")
