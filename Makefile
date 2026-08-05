# Variables
DB_PATH ?= $(CURDIR)/db/mlflow.db
PORT = 5000

.PHONY: mlflow-ui

# Command to launch MLflow UI pointing to the SQLite database
mlflow-ui:
	mlflow ui --backend-store-uri sqlite:///$(DB_PATH) --port $(PORT)
