import json, os, pathlib, tarfile
import pandas as pd
import xgboost as xgb
from sklearn.metrics import roc_auc_score, classification_report

if __name__ == "__main__":
    # Unpack model
    model_path = "/opt/ml/processing/model/model.tar.gz"
    with tarfile.open(model_path) as tar:
        tar.extractall(path=".")
    booster = xgb.Booster()
    booster.load_model("xgboost-model")

    # Load test
    test_path = "/opt/ml/processing/test/test.csv"
    df = pd.read_csv(test_path, header=None)
    y_test = df.iloc[:, 0].to_numpy()
    X_test = xgb.DMatrix(df.iloc[:, 1:].values)

    # Predict & score
    preds = booster.predict(X_test)
    auc = roc_auc_score(y_test, preds)
    report = classification_report(y_test, (preds>=0.5).astype(int), output_dict=True)

    report_dict = {
        "binary_classification_metrics": {
            "auc": {"value": float(auc), "standard_deviation": "0"}
        },
        "sklearn_classification_report": report
    }

    outdir = "/opt/ml/processing/evaluation"
    pathlib.Path(outdir).mkdir(parents=True, exist_ok=True)
    with open(os.path.join(outdir, "evaluation.json"), "w") as f:
        json.dump(report_dict, f)