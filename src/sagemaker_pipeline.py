import sagemaker, boto3
from sagemaker.workflow.pipeline_context import PipelineSession
from sagemaker.workflow.pipeline import Pipeline
from sagemaker.workflow.parameters import ParameterString, ParameterInteger
from sagemaker.processing import ScriptProcessor, ProcessingInput, ProcessingOutput
from sagemaker.workflow.steps import ProcessingStep, TrainingStep, TransformStep, CacheConfig
from sagemaker.xgboost.estimator import XGBoost
from sagemaker.inputs import TrainingInput
from sagemaker.model_metrics import MetricsSource, ModelMetrics
from sagemaker.workflow.step_collections import RegisterModel
from sagemaker.transformer import Transformer

def get_pipeline(region=None, role=None, default_bucket=None, pipeline_name="churn-pipeline"):
    sess = sagemaker.Session()
    p_sess = PipelineSession()
    region = region or sess.boto_region_name
    role = role or sagemaker.get_execution_role()
    default_bucket = default_bucket or sess.default_bucket()

    cache = CacheConfig(enable_caching=True, expire_after="30d")

    input_s3 = ParameterString("InputDataS3Uri", default_value=f"s3://{default_bucket}/input/storedata_total.csv")
    instance_type = ParameterString("TrainingInstanceType", default_value="ml.m5.xlarge")
    instance_count = ParameterInteger("TrainingInstanceCount", default_value=1)

    sklearn_image = sagemaker.image_uris.retrieve(framework="sklearn", region=region, version="1.2-1")
    processor = ScriptProcessor(
        image_uri=sklearn_image, command=["python3"], role=role,
        instance_type="ml.m5.large", instance_count=1, sagemaker_session=p_sess
    )
    step_process = ProcessingStep(
        name="PreprocessChurn",
        processor=processor,
        inputs=[ProcessingInput(source=input_s3, destination="/opt/ml/processing/input/data.csv")],
        outputs=[
            ProcessingOutput(source="/opt/ml/processing/train", output_name="train"),
            ProcessingOutput(source="/opt/ml/processing/validation", output_name="validation"),
            ProcessingOutput(source="/opt/ml/processing/test", output_name="test"),
            ProcessingOutput(source="/opt/ml/processing/batch", output_name="batch"),
        ],
        code="src/preprocess.py",
        cache_config=cache,
    )

    xgb_image = sagemaker.image_uris.retrieve("xgboost", region=region, version="1.7-1")
    xgb = XGBoost(
        entry_point="train.py", source_dir="src", image_uri=xgb_image, role=role,
        framework_version="1.7-1", py_version="py3",
        instance_type=instance_type, instance_count=instance_count,
        sagemaker_session=p_sess,
        hyperparameters={"max_depth": 6, "eta": 0.2, "num_round": 300, "objective": "binary:logistic", "eval_metric": "auc"}
    )
    step_train = TrainingStep(
        name="TrainChurnModel",
        estimator=xgb,
        inputs={
            "train": TrainingInput(step_process.properties.ProcessingOutputConfig.Outputs["train"].S3Output.S3Uri, content_type="text/csv"),
            "validation": TrainingInput(step_process.properties.ProcessingOutputConfig.Outputs["validation"].S3Output.S3Uri, content_type="text/csv"),
        },
        cache_config=cache,
    )

    sklearn_image = sagemaker.image_uris.retrieve(framework="sklearn", region=region, version="1.2-1")
    eval_proc = ScriptProcessor(
        image_uri=sklearn_image, command=["python3"], role=role,
        instance_type="ml.m5.large", instance_count=1, sagemaker_session=p_sess
    )
    step_eval = ProcessingStep(
        name="EvaluateChurnModel",
        processor=eval_proc,
        inputs=[
            ProcessingInput(source=step_train.properties.ModelArtifacts.S3ModelArtifacts, destination="/opt/ml/processing/model"),
            ProcessingInput(source=step_process.properties.ProcessingOutputConfig.Outputs["test"].S3Output.S3Uri, destination="/opt/ml/processing/test"),
        ],
        outputs=[ProcessingOutput(source="/opt/ml/processing/evaluation", output_name="evaluation")],
        code="src/evaluate.py",
        cache_config=cache,
    )

    metrics = ModelMetrics(model_statistics=MetricsSource(
        s3_uri=step_eval.properties.ProcessingOutputConfig.Outputs["evaluation"].S3Output.S3Uri + "/evaluation.json",
        content_type="application/json",
    ))
    step_register = RegisterModel(
        name="RegisterChurnModel",
        estimator=xgb,
        model_data=step_train.properties.ModelArtifacts.S3ModelArtifacts,
        content_types=["text/csv"],
        response_types=["text/csv"],
        inference_instances=["ml.m5.large", "ml.m5.xlarge"],
        transform_instances=["ml.m5.large"],
        model_metrics=metrics,
        description="Customer Churn XGBoost",
        model_package_group_name="ChurnModelPackageGroup",
    )

    transformer = Transformer(
        model_name=step_register.properties.ModelPackageArn,
        instance_type="ml.m5.large",
        instance_count=1,
        strategy="SingleRecord",
        assemble_with="Line",
        output_path=f"s3://{default_bucket}/churn-batch-output/",
        sagemaker_session=p_sess,
    )
    step_transform = TransformStep(
        name="BatchTransformChurn",
        transformer=transformer,
        inputs=step_process.properties.ProcessingOutputConfig.Outputs["batch"].S3Output.S3Uri,
    )

    return Pipeline(
        name=pipeline_name,
        parameters=[input_s3, instance_type, instance_count],
        steps=[step_process, step_train, step_eval, step_register, step_transform],
        sagemaker_session=p_sess,
    )