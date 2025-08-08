# Customer Churn Prediction on AWS SageMaker

A **production-grade** repository for training, evaluating, registering, and deploying an XGBoost churn model using **AWS SageMaker Pipelines** and the **Model Registry**.

---

## 🏗️ Architecture (Pipeline)

```
S3 (input CSV)
   │
   ├── Processing (src/preprocess.py) → Train/Val/Test + Batch samples
   │
   ├── Training (src/train.py, XGBoost Script Mode)
   │
   ├── Evaluation (src/evaluate.py) → evaluation.json (AUC) for Registry
   │
   ├── Register Model (Model Package Group: ChurnModelPackageGroup)
   │
   └── Batch Transform (sample scoring)
```

---

## 📦 Repo Layout

```
customer-churn-sagemaker/
├── src/
│   ├── preprocess.py            # Processing: CSV → impute/encode → split + batch sample
│   ├── train.py                 # XGBoost Script Mode trainer (reads SM channels)
│   ├── evaluate.py              # Processing: writes evaluation.json (AUC + report)
│   ├── sagemaker_pipeline.py    # Pipeline: Processing → Training → Eval → Register → Batch
│   └── inference.py             # Client to invoke a deployed real-time endpoint
├── notebooks/
│   ├── customer_churn_modeling.ipynb
│   └── supplementary_churn_pipeline.ipynb
├── data/
│   └── storedata_total.csv      # sample local dataset (for testing)
├── scripts/
│   ├── run_pipeline.sh          # Upsert + start pipeline, wait for completion
│   └── deploy_model.sh          # Deploy an approved Model Package to endpoint
├── config/
│   └── params.json              # base params (edit as needed)
├── requirements.txt
├── .gitignore
└── README.md
```

---

## ✅ Prerequisites

- AWS account with SageMaker permissions (Studio or local workstation with IAM creds).
- Python 3.9+ and pip.
- AWS credentials configured (e.g., `aws configure`).
- Python deps:
  ```bash
  pip install -r requirements.txt
  ```

> 💡 If running from SageMaker Studio, the pipeline scripts will use the Studio execution role automatically.

---

## ⚙️ Configure Inputs

1. **Upload dataset to S3** (or keep the default). Example:
   ```bash
   aws s3 cp data/storedata_total.csv s3://<YOUR-BUCKET>/input/storedata_total.csv
   ```

2. (Optional) **Tune instance types/counts** in `config/params.json` or update the pipeline code.

---

## 🚀 Run the Pipeline

### Option A: One-liner (shell)
```bash
bash scripts/run_pipeline.sh
```
This will:
- Upsert the pipeline
- Start it with defaults
- Wait for completion

### Option B: Parameterized (Python)
If you want to override the S3 input path or instance type:

```python
from src.sagemaker_pipeline import get_pipeline
import sagemaker

sess = sagemaker.Session()
bucket = sess.default_bucket()

p = get_pipeline()
p.upsert()

execution = p.start(parameters={
    "InputDataS3Uri": f"s3://{bucket}/input/storedata_total.csv",
    "TrainingInstanceType": "ml.m5.xlarge",
    "TrainingInstanceCount": 1,
})
print("Started:", execution.arn)
execution.wait()
print(execution.describe()["PipelineExecutionStatus"])
```
In Studio: run this in a Python cell.

---

## 🧾 Model Registration & Approval

When the pipeline completes, a **Model Package** is created in the **Model Registry** with metrics from `evaluation.json` (AUC).

1. Open **SageMaker Console → Model Registry**.
2. Find the latest package under **ChurnModelPackageGroup**.
3. **Approve** it (or do this via CI/CLI).

---

## 🌐 Deploy to Real-Time Endpoint

After approval, deploy with:
```bash
export MODEL_PACKAGE_ARN=arn:aws:sagemaker:<REGION>:<ACCOUNT>:model-package/<id>
bash scripts/deploy_model.sh
```
- The script deploys to an endpoint named `churn-endpoint` by default.
- Set `ENDPOINT_NAME` to override:
  ```bash
  ENDPOINT_NAME=my-churn-v1 bash scripts/deploy_model.sh
  ```

**Invoke the endpoint**:
```bash
python -m src.inference --endpoint churn-endpoint --csv data/storedata_total.csv
```

The client sends CSV (no header) and prints the predictions returned by the endpoint.

---

## 📦 Batch Scoring (Batch Transform)

The pipeline already runs a Transform step on a sample. To run your own batch job later:

```python
import sagemaker
from sagemaker import ModelPackage

sess = sagemaker.Session()
model = ModelPackage(
    role=sagemaker.get_execution_role(),
    model_package_arn="<APPROVED_MODEL_PACKAGE_ARN>",
    sagemaker_session=sess
)

transformer = model.transformer(
    instance_count=1,
    instance_type="ml.m5.large",
    output_path=f"s3://{sess.default_bucket()}/churn-batch-output/"
)
transformer.transform("s3://<YOUR-BUCKET>/batch/batch.csv", content_type="text/csv")
transformer.wait()
```

---

## 🧪 Local Smoke Test (no AWS)

You can sanity-check the scripts locally with the provided sample CSV:
```bash
python -m src.preprocess --input-data data/storedata_total.csv --label-col Churn
# This writes split CSVs to /opt/ml/processing/... (change code if you want a local path)
```

> For end-to-end ML on SageMaker, run the **pipeline** as shown above.

---

## 🛠️ Troubleshooting

- **403/AccessDenied**: verify your IAM role has SageMaker, S3 permissions.
- **Region mismatch**: make sure your bucket, Studio, and pipeline region align.
- **Container versions**: XGBoost `1.7-1` and SKLearn `1.2-1` are referenced; adjust if your region differs.
- **Endpoint cost**: endpoints are billed while running—delete when done:
  ```bash
  aws sagemaker delete-endpoint --endpoint-name churn-endpoint
  ```

---

## 💸 Cost & Cleanup

- Pipelines (Processing/Training/Transform) and Endpoints incur charges.
- Clean up:
  ```bash
  aws sagemaker delete-endpoint --endpoint-name churn-endpoint
  # Optionally delete ModelPackage/Group, artifacts in S3, and Pipeline
  ```

---

## 🔁 Next Steps (optional)

- Add **Clarify bias/SHAP** steps.
- Add **Data/Model monitors** for drift detection.
- Wire **GitHub Actions** to run the pipeline on PRs.
- Add **mlflow** or **SageMaker Experiments** tracking.

---


