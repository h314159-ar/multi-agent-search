"""Dataset contract and adapter for the analysis pipeline.

The analysis code consumes canonical interaction and item tables. Dataset-specific
column names, files, and optional capabilities stay in a JSON specification.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import os
import re
from pathlib import Path
from typing import Any

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
CONFIG_ROOT = ROOT / "configs" / "datasets"


@dataclass(frozen=True)
class DatasetSpec:
    id: str
    name: str
    version: str
    root: Path
    interactions_file: str
    items_file: str
    columns: dict[str, str]
    capabilities: dict[str, bool] = None
    rating_min: float | None = None
    rating_max: float | None = None
    event_time_unit: str | None = None

    def __post_init__(self):
        if self.capabilities is None:
            object.__setattr__(self, "capabilities", {})

    @classmethod
    def from_file(cls, path: Path) -> "DatasetSpec":
        raw = json.loads(path.read_text(encoding="utf-8"))
        root = Path(raw["root"])
        if not root.is_absolute():
            root = ROOT / root
        return cls(
            id=raw["id"], name=raw["name"], version=str(raw["version"]),
            root=root, interactions_file=raw["files"]["interactions"],
            items_file=raw["files"]["items"], columns=raw["columns"],
            capabilities=raw.get("capabilities", {}),
            rating_min=raw.get("rating", {}).get("min"),
            rating_max=raw.get("rating", {}).get("max"),
            event_time_unit=raw.get("time", {}).get("unit"),
        )

    @property
    def interactions_path(self) -> Path:
        return self.root / self.interactions_file

    @property
    def items_path(self) -> Path:
        return self.root / self.items_file


class DatasetAdapter:
    """Load a configured dataset into canonical tables.

    Canonical interaction columns are user_id, item_id, rating, event_time and
    event_year. Canonical item columns are item_id, title and tags.
    """

    def __init__(self, spec: DatasetSpec):
        self.spec = spec

    def validate(self) -> list[str]:
        errors: list[str] = []
        if not self.spec.interactions_path.exists():
            errors.append(f"interactions file not found: {self.spec.interactions_path}")
        if not self.spec.items_path.exists():
            errors.append(f"items file not found: {self.spec.items_path}")
        if errors:
            return errors
        interactions = pd.read_csv(self.spec.interactions_path, nrows=0)
        items = pd.read_csv(self.spec.items_path, nrows=0)
        for key in ("user_id", "item_id", "rating"):
            source = self.spec.columns.get(key)
            if not source or source not in interactions.columns:
                errors.append(f"interactions missing column for {key}: {source}")
        if self.spec.capabilities.get("tag_rules") and not self.spec.columns.get("tags"):
            errors.append("tag_rules capability requires a tags column mapping")
        if self.spec.capabilities.get("rating_query") and (
                self.spec.rating_min is None or self.spec.rating_max is None):
            errors.append("rating_query capability requires rating min and max")
        for key in ("item_id", "title"):
            source = self.spec.columns.get(key)
            if not source or source not in items.columns:
                errors.append(f"items missing column for {key}: {source}")
        for key, columns in (("tags", items.columns), ("event_time", interactions.columns)):
            source = self.spec.columns.get(key)
            if source and source not in columns:
                errors.append(f"missing mapped {key} column: {source}")
        return errors

    def load_interactions(self) -> pd.DataFrame:
        self._raise_if_invalid()
        raw = pd.read_csv(self.spec.interactions_path)
        mapping = {source: canonical for canonical, source in self.spec.columns.items()
                   if canonical in {"user_id", "item_id", "rating", "event_time"}}
        frame = raw.rename(columns=mapping)
        required = ["user_id", "item_id", "rating"]
        missing = [column for column in required if column not in frame.columns]
        if missing:
            raise ValueError(f"canonical interaction columns missing: {missing}")
        if "event_time" in frame.columns:
            if self.spec.event_time_unit:
                frame["event_time"] = pd.to_datetime(
                    frame["event_time"], unit=self.spec.event_time_unit, errors="coerce")
            else:
                frame["event_time"] = pd.to_datetime(frame["event_time"], errors="coerce")
            frame["event_year"] = frame["event_time"].dt.year.astype("Int64")
        if frame["user_id"].isna().any() or frame["item_id"].isna().any():
            raise ValueError("canonical interaction IDs cannot be empty")
        if frame["rating"].isna().any():
            raise ValueError("canonical ratings cannot be empty")
        if self.spec.rating_min is not None and (frame["rating"] < self.spec.rating_min).any():
            raise ValueError("rating is below configured minimum")
        if self.spec.rating_max is not None and (frame["rating"] > self.spec.rating_max).any():
            raise ValueError("rating is above configured maximum")
        return frame

    def load_items(self) -> pd.DataFrame:
        self._raise_if_invalid()
        raw = pd.read_csv(self.spec.items_path)
        mapping = {source: canonical for canonical, source in self.spec.columns.items()
                   if canonical in {"item_id", "title", "tags"}}
        frame = raw.rename(columns=mapping)
        required = ["item_id", "title"]
        missing = [column for column in required if column not in frame.columns]
        if missing:
            raise ValueError(f"canonical item columns missing: {missing}")
        if "tags" not in frame.columns:
            frame["tags"] = ""
        if frame[["item_id", "title"]].isna().any().any():
            raise ValueError("item IDs and titles are required")
        if frame["item_id"].duplicated().any():
            raise ValueError("item IDs must be unique")
        return frame

    def load_items_with_tags(self) -> pd.DataFrame:
        """Return canonical items with one-hot tag columns where tags exist."""
        items = self.load_items()
        tags = items["tags"].fillna("").astype(str).str.get_dummies(sep="|")
        if set(tags.columns) & {"title", "item_id"}:
            raise ValueError("tag name conflicts with an item column")
        return pd.concat([items[["item_id", "title"]], tags], axis=1)

    def _raise_if_invalid(self) -> None:
        errors = self.validate()
        if errors:
            raise ValueError("dataset validation failed: " + "; ".join(errors))


def load_dataset(dataset_id: str | None = None) -> DatasetAdapter:
    selected = dataset_id or os.getenv("DATASET_ID", "movielens")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", selected):
        raise ValueError("invalid dataset identifier")
    path = CONFIG_ROOT / f"{selected}.json"
    if not path.exists():
        raise FileNotFoundError(f"unknown dataset '{selected}', expected {path}")
    spec = DatasetSpec.from_file(path)
    if spec.id != selected:
        raise ValueError("dataset ID must match its configuration filename")
    return DatasetAdapter(spec)
