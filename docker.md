 # 1. Build the shared base first (one-time)
  docker build -f docker/base.Dockerfile -t chaimterics-base .

  # 2. Build ML engine (includes training deps)
  docker build -f Dockerfile.ml -t chaimterics-ml .

  # 3. Train models in ML container
  docker run --rm -it -v $(pwd)/scripts:/app/scripts -v $(pwd)/models:/app/models \
    chaimterics-ml python scripts/train_xgboost.py

  # 4. Export to ONNX (run inside ML container)
  docker run --rm -it -v $(pwd)/scripts:/app/scripts -v $(pwd)/models:/app/models \
    -e MONGODB_URI="your_uri" \
    chaimterics-ml python scripts/export_onnx.py

  # 5. Build API (lightweight, onnxruntime only)
  docker build -f api/Dockerfile -t chaimterics-api ./api
