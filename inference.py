"""
inference.py
------------
Inference handlers used by the SageMaker scikit-learn serving container
when the model is hosted behind a real-time endpoint. SageMaker calls
these functions in order: model_fn -> input_fn -> predict_fn -> output_fn.
"""

import os
import json
import joblib
import pandas as pd


def model_fn(model_dir):
    """Loads the trained model artifact from the model directory."""
    model_path = os.path.join(model_dir, "model.joblib")
    model = joblib.load(model_path)
    return model


def input_fn(request_body, request_content_type):
    """Deserializes the incoming request payload into a DataFrame."""
    if request_content_type == "application/json":
        data = json.loads(request_body)
        return pd.DataFrame(data["instances"])
    raise ValueError(f"Unsupported content type: {request_content_type}")


def predict_fn(input_data, model):
    """Runs inference on the deserialized input."""
    predictions = model.predict(input_data)
    probabilities = model.predict_proba(input_data).tolist()
    return {"predictions": predictions.tolist(), "probabilities": probabilities}


def output_fn(prediction, response_content_type):
    """Serializes the prediction result back to the client."""
    if response_content_type == "application/json":
        return json.dumps(prediction)
    raise ValueError(f"Unsupported content type: {response_content_type}")
