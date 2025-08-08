#!/usr/bin/env bash
set -euo pipefail
python - <<'PY'
import os, sagemaker
from sagemaker import ModelPackage
sess = sagemaker.Session()
role = sagemaker.get_execution_role()
mpg = os.environ.get("MODEL_PACKAGE_ARN")
if not mpg:
    raise SystemExit("Set MODEL_PACKAGE_ARN")
model = ModelPackage(role=role, model_package_arn=mpg, sagemaker_session=sess)
predictor = model.deploy(initial_instance_count=1, instance_type="ml.m5.large", endpoint_name=os.environ.get("ENDPOINT_NAME","churn-endpoint"))
print("Deployed:", predictor.endpoint_name)
PY