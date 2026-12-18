r"""Build a DuckDB database from a configured dataset adapter.

Usage: dsp\Scripts\python build_dataset.py [dataset_id]
"""
from __future__ import annotations

import sys
import json
import hashlib
from pathlib import Path

import duckdb
import pandas as pd

ROOT = Path(__file__).resolve().parent
from src.dataset_contract import load_dataset, CONFIG_ROOT


def build(dataset_id: str = "movielens") -> Path:
    adapter = load_dataset(dataset_id)
    config = json.loads((CONFIG_ROOT / f"{dataset_id}.json").read_text(encoding="utf-8"))
    for filename, expected in config.get("sha256", {}).items():
        with (adapter.spec.root / filename).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"{filename} 与登记版本不匹配，请核对数据来源")
    interactions = adapter.load_interactions()
    items = adapter.load_items_with_tags()
    if "event_time" not in interactions:
        interactions["event_time"] = pd.NaT
    interactions["event_year"] = interactions["event_time"].dt.year.astype("Int64")

    output = ROOT / "data" / f"{dataset_id}.duckdb"
    output.parent.mkdir(parents=True, exist_ok=True)
    if not interactions["item_id"].isin(items["item_id"]).all():
        raise ValueError("interaction refers to an unknown item")
    con = duckdb.connect(str(output))
    try:
        con.register("interactions_frame", interactions)
        con.register("items_frame", items)
        con.execute("BEGIN TRANSACTION")
        con.execute("CREATE OR REPLACE TABLE interactions AS SELECT * FROM interactions_frame")
        con.execute("CREATE OR REPLACE TABLE items AS SELECT * FROM items_frame")
        # Compatibility views keep the existing SQL Agent working while new code
        # can use the dataset-independent canonical names.
        for name in ("ratings", "movies"):
            existing = con.execute(
                "SELECT table_type FROM information_schema.tables WHERE table_name = ?",
                [name]).fetchone()
            if existing and existing[0] == "VIEW":
                con.execute(f"DROP VIEW {name}")
            elif existing:
                con.execute(f"DROP TABLE {name}")
        if dataset_id == "movielens":
            con.execute("CREATE VIEW ratings AS SELECT user_id AS userId, item_id AS movieId, rating, epoch(event_time)::BIGINT AS timestamp, event_time AS rated_at, event_year AS rated_year FROM interactions")
            con.execute("CREATE VIEW movies AS SELECT item_id AS movieId, * EXCLUDE(item_id) FROM items")
        con.execute("CREATE OR REPLACE TABLE dataset_metadata AS SELECT ? AS dataset_id, ? AS version", [dataset_id, adapter.spec.version])
        con.execute("COMMIT")
    finally:
        con.close()
    return output


if __name__ == "__main__":
    selected = sys.argv[1] if len(sys.argv) > 1 else "movielens"
    print(build(selected))
