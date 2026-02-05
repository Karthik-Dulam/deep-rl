#!/bin/bash

source .env
mlflow server --port 5000 --backend-store-uri $MLFLOW_DB --default-artifact-root ./mlruns_artifact
