"""Weights & Biases logging (optional).

Each evaluation is one W&B run in the job type "eval". The run config holds
the model and data fingerprints, so every number in W&B traces back to an
exact model and DVC data version. Set WANDB_MODE=offline to log without a
network connection and sync later.
"""

from __future__ import annotations


class Tracker:
    def __init__(self, enabled: bool, project: str, name: str, config: dict,
                 tags: list[str] | None = None, entity: str | None = None,
                 job_type: str = "eval"):
        self.run = None
        if not enabled:
            return
        try:
            import wandb
        except ImportError as e:
            raise SystemExit("W&B logging needs the tracking extra: uv sync --extra tracking") from e
        self.wandb = wandb
        self.run = wandb.init(project=project, entity=entity, name=name, job_type=job_type,
                              config=config, tags=tags or [], reinit=True)

    def summary(self, values: dict) -> None:
        if self.run:
            self.run.summary.update(values)
            self.run.log(values)

    def table(self, key: str, columns: list[str], rows: list[list]) -> None:
        if self.run:
            self.run.log({key: self.wandb.Table(columns=columns, data=rows)})

    def finish(self) -> None:
        if self.run:
            self.run.finish()

    @property
    def url(self) -> str | None:
        return getattr(self.run, "url", None) if self.run else None
