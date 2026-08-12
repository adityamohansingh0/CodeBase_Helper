"""
Azure ML Studio submit sketch for the PyTorch reranker.

Usage (with Azure ML workspace configured):
  python training/reranker/azure_ml_submit.py

This registers a local training script as a command job, then you can
register the output model in Studio after the job completes.
"""

from __future__ import annotations

import json
from pathlib import Path


def build_job_spec() -> dict:
    return {
        "type": "command",
        "name": "codebase-helper-reranker",
        "code": "./training/reranker",
        "command": "python train_local.py --data data/pairs.jsonl --out outputs/model",
        "environment": "azureml://registries/azureml/environments/sklearn-1.5/versions/1",
        "compute": "azureml:cpu-cluster",
        "outputs": {"model": {"type": "uri_folder"}},
    }


def main() -> None:
    """Print job JSON; optionally submit if azure-ai-ml is installed + configured."""
    spec = build_job_spec()
    Path("artifacts").mkdir(exist_ok=True)
    Path("artifacts/azure_ml_job_spec.json").write_text(json.dumps(spec, indent=2), encoding="utf-8")
    print("Wrote artifacts/azure_ml_job_spec.json")

    try:
        from azure.ai.ml import MLClient, command
        from azure.identity import DefaultAzureCredential
        from codebase_helper.config import get_settings

        s = get_settings()
        if not (s.azure_ml_subscription_id and s.azure_ml_resource_group and s.azure_ml_workspace):
            print("Azure ML env vars not set; skipping submit.")
            return
        ml = MLClient(
            DefaultAzureCredential(),
            s.azure_ml_subscription_id,
            s.azure_ml_resource_group,
            s.azure_ml_workspace,
        )
        job = command(
            code="./training/reranker",
            command="python train_local.py",
            environment="azureml://registries/azureml/environments/sklearn-1.5/versions/1",
            compute="cpu-cluster",
            display_name="codebase-helper-reranker",
        )
        returned = ml.jobs.create_or_update(job)
        print(f"Submitted: {returned.name}")
    except Exception as exc:
        print(f"Submit skipped/failed (expected without Azure ML): {exc}")


if __name__ == "__main__":
    main()
