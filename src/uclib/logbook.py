import json
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch import nn

import mlflow

logger = logging.getLogger("mlflow")
logger.setLevel(logging.ERROR)

class UCLogBook:
    def __init__(self, model: nn.Module, experiment_name: str) -> None:
        self.model: nn.Module = model
        self.experiment_name: str = experiment_name

        mlflow_dir = Path("../../mlflow")
        mlflow_dir.mkdir(parents=True, exist_ok=True)
        
        artifact_path = mlflow_dir / "mlruns"
        artifact_path.mkdir(parents=True, exist_ok=True)

        db_path = mlflow_dir / "mlflow.db"
        mlflow.set_tracking_uri(f"sqlite:///{db_path.resolve()}")
        mlflow.set_registry_uri(f"sqlite:///{db_path.resolve()}")

        self.state_path = mlflow_dir / 'state.json'
        if not self.state_path.exists():
            self.state: dict = {}
        else:
            self.state: dict = json.loads(self.state_path.read_text())

        if self.state.get(self.experiment_name) is None:
            self.state[self.experiment_name] = {'run_id': 0}

        if mlflow.get_experiment_by_name(self.experiment_name) is None:
            mlflow.create_experiment(
                name=self.experiment_name,
                artifact_location=artifact_path.resolve().as_uri(),
            )

        mlflow.set_experiment(self.experiment_name)

        self.models_to_export: set[str] = set()
        self.last_run_name: str | None = None

    def start(self, suffix: str | None = 'train', continue_previous: bool = False) -> None:
        if not continue_previous:
            self.state[self.experiment_name]['run_id'] += 1
            
        run_id: int = self.state[self.experiment_name]['run_id']
        if suffix is not None:
            self.last_run_name = f"{self.experiment_name}-{run_id}-{suffix}"
        else:
            self.last_run_name = f"{self.experiment_name}-{run_id}"

        mlflow.start_run(run_name=self.last_run_name)

    def stop(self, checkpoint: str | None = None) -> None:
        self.model.eval()
        for name in self.models_to_export:
            self.model.load_state_dict(torch.load(f"{name}.pth"))
            mlflow.pytorch.log_model(pytorch_model=self.model, name=name, serialization_format="pickle")

        if checkpoint is not None:
            self.model.load_state_dict(torch.load(f"{checkpoint}.pth"))

        for name in self.models_to_export:
            Path(f"{name}.pth").unlink()
        self.models_to_export.clear()

        self.state_path.write_text(json.dumps(self.state))
        mlflow.end_run()

    def save_metrics(self, metrics: dict, epoch: int) -> None:
        mlflow.log_metrics(metrics=metrics, step=epoch + 1)

    def save_plot(self, figure, name: str) -> None:
        p = Path(f"{name}.png")

        figure.savefig(p, dpi=150, bbox_inches="tight")
        mlflow.log_artifact(str(p), artifact_path="plots")

        plt.close(figure)
        p.unlink()

    def save_checkpoint(self, name: str) -> None:
        torch.save(self.model.state_dict(), f"{name}.pth")

        self.models_to_export.add(name)
