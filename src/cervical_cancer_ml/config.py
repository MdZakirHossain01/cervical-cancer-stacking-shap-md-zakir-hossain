"""Configuration loading."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class Config:
    project: dict
    models: dict
    root: Path

    @property
    def seed(self) -> int:
        return int(self.project["evaluation"]["random_seed"])

    @property
    def data_path(self) -> Path:
        return self.root / self.project["dataset"]["path"]

    def dir(self, name: str) -> Path:
        path = self.root / name
        path.mkdir(parents=True, exist_ok=True)
        return path


def _read_yaml(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    content = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(content, dict):
        raise ValueError(f"Configuration file is not a mapping: {path}")
    return content


def load_config(root: Path | str = ".", models_file: str = "configs/models.yaml") -> Config:
    root = Path(root).resolve()
    project = _read_yaml(root / "configs" / "project.yaml")
    models = _read_yaml(root / models_file)
    test_size = project["evaluation"]["test_size"]
    if not 0 < test_size < 1:
        raise ValueError(f"evaluation.test_size must be in (0, 1), got {test_size}")
    if project["encoding"]["mode"] not in ("label", "onehot"):
        raise ValueError("encoding.mode must be 'label' or 'onehot'")
    return Config(project=project, models=models, root=root)
