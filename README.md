# PropVal Analytics - MLOps Assignment 03

Airflow (Astro) + FastAPI + Streamlit + AWS (SageMaker, EC2, Lambda).
Seed `random_state=42` everywhere. **Never commit `.env`, `.pem`, CSVs, or `*.joblib`.**

## 0. Setup & starter kit (prerequisite)
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
cp .env.example .env
python include/ml/load_data.py --output-dir data --seed 42
python include/ml/train.py --data-path data/baseline_train.csv --model-name ridge --output-path artifacts/champion/model.joblib
python include/ml/evaluate.py --model-path artifacts/champion/model.joblib --eval-path data/eval_holdout.csv \
  --metrics-path artifacts/champion/metrics.json --model-version 1.0.0 --model-family Ridge
```

## 1. Airflow (Astro)
```bash
astro dev start            # UI: http://localhost:8080
```
Trigger `retrain_and_promote_pipeline` and `batch_scoring_pipeline` from the UI.
Airflow reads `requirements.txt` (ML deps only). The API/frontend deps live in `requirements-api.txt` / `requirements-dev.txt`
to avoid clashing with Airflow's own FastAPI/Pydantic.

## 2. FastAPI + frontend (local)
```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000          # Swagger: http://127.0.0.1:8000/docs
streamlit run frontend/app.py --server.port 8501          # second terminal
python client/test_client.py                              # third terminal
```

## 3. Docker
```bash
docker build --target api -t propval-api:1.0 .
docker run -d --name propval -p 8000:8000 propval-api:1.0
curl http://127.0.0.1:8000/health
```

## 4. AWS
1. SageMaker Studio/notebook (ml.t3.medium): upload `aws/`, then `cd aws && python sagemaker_launch.py`.
2. `python aws/invoke_endpoint.py propval-serverless <region>`
3. EC2 (Ubuntu 24.04 t3.micro, SG: 22 from my IP, 8000 open; IAM role with `sagemaker:InvokeEndpoint`):
   ```bash
   scp -i key.pem -r artifacts/champion ubuntu@<IP>:~/champion
   ssh -i key.pem ubuntu@<IP>
   sudo apt update && sudo apt install -y docker.io git && sudo usermod -aG docker ubuntu   # re-login
   git clone <repo> && cd <repo> && docker build --target api -t propval-api:1.0 .
   docker run -d --name propval -p 8000:8000 -v ~/champion:/srv/artifacts/champion:ro \
     -e INFERENCE_MODE=sagemaker -e SAGEMAKER_ENDPOINT_NAME=propval-serverless -e AWS_REGION=<region> propval-api:1.0
   ```
   Local test: `python client/test_client.py --base-url http://<IP>:8000`
4. Lambda: Python 3.12, paste `aws/lambda_function.py`, env `EC2_API_URL=http://<IP>:8000`, timeout 30s, enable Function URL (auth NONE).
5. Teardown:
   ```bash
   aws sagemaker delete-endpoint --endpoint-name propval-serverless
   aws sagemaker delete-endpoint-config --endpoint-config-name propval-serverless
   aws lambda delete-function-url-config --function-name <fn>
   aws ec2 terminate-instances --instance-ids <id>
   ```
