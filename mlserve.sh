#!/bin/bash

source .env
uv run mlflow server --port 5000 --backend-store-uri $MLFLOW_DB --default-artifact-root ./mlruns_artifact
