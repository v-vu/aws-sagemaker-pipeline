#!/usr/bin/env bash
set -euo pipefail
python - <<'PY'
from src.sagemaker_pipeline import get_pipeline
p = get_pipeline()
print("Creating/updating pipeline:", p.name)
p.upsert()
exe = p.start()
print("Started:", exe.arn)
exe.wait()
print("Done:", exe.describe().get('PipelineExecutionStatus'))
PY