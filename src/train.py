import argparse
import os
import xgboost as xgb
import pandas as pd

def read_channel(channel_dir, filename):
    path = os.path.join(channel_dir, filename)
    return pd.read_csv(path, header=None)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-depth", type=int, default=6)
    parser.add_argument("--eta", type=float, default=0.2)
    parser.add_argument("--num-round", type=int, default=300)
    parser.add_argument("--subsample", type=float, default=0.8)
    parser.add_argument("--colsample-bytree", type=float, default=0.8)
    parser.add_argument("--objective", type=str, default="binary:logistic")
    parser.add_argument("--eval-metric", type=str, default="auc")
    parser.add_argument("--model-dir", type=str, default=os.environ.get("SM_MODEL_DIR", "/opt/ml/model"))
    parser.add_argument("--train", type=str, default=os.environ.get("SM_CHANNEL_TRAIN", "/opt/ml/input/data/train"))
    parser.add_argument("--validation", type=str, default=os.environ.get("SM_CHANNEL_VALIDATION", "/opt/ml/input/data/validation"))
    args = parser.parse_args()

    # Load data
    train_df = read_channel(args.train, "train.csv")
    y_train = train_df.iloc[:, 0]
    X_train = train_df.iloc[:, 1:]
    dtrain = xgb.DMatrix(X_train.values, label=y_train.values)

    val_df = read_channel(args.validation, "validation.csv")
    y_val = val_df.iloc[:, 0]
    X_val = val_df.iloc[:, 1:]
    dval = xgb.DMatrix(X_val.values, label=y_val.values)

    params = {
        "max_depth": args.max_depth,
        "eta": args.eta,
        "subsample": args.subsample,
        "colsample_bytree": args.colsample_bytree,
        "objective": args.objective,
        "eval_metric": args.eval_metric,
    }
    booster = xgb.train(params, dtrain, num_boost_round=args.num_round, evals=[(dtrain, "train"), (dval, "validation")])
    os.makedirs(args.model_dir, exist_ok=True)
    booster.save_model(os.path.join(args.model_dir, "xgboost-model"))