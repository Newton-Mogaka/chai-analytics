#!/usr/bin/env python3
"""
Export XGBoost model to ONNX format for lightweight inference in API service.

Run this script in the ML engine container after training:
    python scripts/export_onnx.py

The ONNX model will be uploaded to MongoDB GridFS as 'xgb_yield.onnx'
and used by the API service via onnxruntime (no xgboost dependency needed).
"""

import os
import sys
import io
import joblib
import gridfs
import numpy as np
import pandas as pd
from pymongo import MongoClient

# Add scripts to path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    import xgboost as xgb
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType
except ImportError as e:
    print(f"Missing dependencies: {e}")
    print("Install with: pip install xgboost scikit-learn skl2onnx onnx")
    sys.exit(1)


def main():
    # Connect to MongoDB
    mongodb_uri = os.getenv("MONGODB_URI", "mongodb://localhost:27017/chaimterics")
    client = MongoClient(mongodb_uri, serverSelectionTimeoutMS=5000)
    db = client.get_default_database()
    fs = gridfs.GridFS(db, collection="model_files")

    print("Loading XGBoost model from GridFS...")
    grid_out = fs.find_one({"filename": "xgb_yield.pkl"})
    if grid_out is None:
        print("ERROR: xgb_yield.pkl not found in GridFS")
        print("Run scripts/train_xgboost.py first to train and upload the model")
        sys.exit(1)

    xgb_model = joblib.load(io.BytesIO(grid_out.read()))
    print(f"Loaded model type: {type(xgb_model)}")

    # Load preprocessor to get feature count
    grid_out = fs.find_one({"filename": "preprocessor.pkl"})
    if grid_out is None:
        print("ERROR: preprocessor.pkl not found in GridFS")
        sys.exit(1)
    preprocessor = joblib.load(io.BytesIO(grid_out.read()))

    # Get feature count from preprocessor
    # Try to infer from feature names or transform a dummy sample
    if hasattr(preprocessor, 'feature_names_in_'):
        n_features = len(preprocessor.feature_names_in_)
    elif hasattr(preprocessor, 'n_features_in_'):
        n_features = preprocessor.n_features_in_
    else:
        # Fallback: load feature matrix
        grid_out = fs.find_one({"filename": "X_features.parquet"})
        if grid_out:
            X = pd.read_parquet(io.BytesIO(grid_out.read()))
            n_features = X.shape[1]
        else:
            print("ERROR: Cannot determine number of features")
            sys.exit(1)

    print(f"Model expects {n_features} features")

    # Convert XGBoost to ONNX
    # XGBoost models need to be wrapped for skl2onnx
    initial_types = [('float_input', FloatTensorType([None, n_features]))]

    print("Converting to ONNX...")
    onnx_model = convert_sklearn(
        xgb_model,
        initial_types=initial_types,
        target_opset=12,
    )

    # Save ONNX model to bytes
    onnx_bytes = onnx_model.SerializeToString()
    print(f"ONNX model size: {len(onnx_bytes) / 1024 / 1024:.2f} MB")

    # Upload to GridFS
    print("Uploading to MongoDB GridFS...")
    fs.put(
        io.BytesIO(onnx_bytes),
        filename="xgb_yield.onnx",
        content_type="application/octet-stream",
        metadata={"format": "onnx", "framework": "xgboost"}
    )
    print("SUCCESS: ONNX model uploaded as 'xgb_yield.onnx'")

    # Verify it works with onnxruntime
    print("Verifying with onnxruntime...")
    try:
        import onnxruntime as ort
        session = ort.InferenceSession(onnx_bytes, providers=['CPUExecutionProvider'])
        input_name = session.get_inputs()[0].name
        output_name = session.get_outputs()[0].name

        # Test with dummy data
        dummy_input = np.random.randn(1, n_features).astype(np.float32)
        result = session.run([output_name], {input_name: dummy_input})
        print(f"ONNX Runtime verification passed. Output shape: {result[0].shape}")
    except Exception as e:
        print(f"WARNING: ONNX Runtime verification failed: {e}")


if __name__ == "__main__":
    main()