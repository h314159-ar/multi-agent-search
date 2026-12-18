import unittest
import sys
from pathlib import Path
import tempfile
import json
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dataset_contract import DatasetAdapter, DatasetSpec, load_dataset


class DatasetContractTests(unittest.TestCase):
    def test_movielens_adapter_validates_and_normalizes(self):
        adapter = load_dataset("movielens")
        self.assertEqual(adapter.validate(), [])
        interactions = adapter.load_interactions()
        items = adapter.load_items()
        self.assertEqual({"user_id", "item_id", "rating"}.issubset(interactions.columns), True)
        self.assertEqual({"item_id", "title", "tags"}.issubset(items.columns), True)
        self.assertEqual(len(interactions), 100836)
        self.assertEqual(len(items), 9742)
        self.assertTrue(str(interactions["event_time"].min()).startswith("1996-03-29"))

    def test_no_time_or_tags_can_build_and_query(self):
        import build_dataset
        import src.dataset_contract as contract
        import src.workbench as bench
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/"events.csv").write_text("u,i,r\n1,2,4\n", encoding="utf-8")
            (root/"items.csv").write_text("i,t\n2,Sample\n", encoding="utf-8")
            cfg = dict(id="minimal", name="示例", version="1", root=str(root),
                       files={"interactions":"events.csv", "items":"items.csv"},
                       columns={"user_id":"u","item_id":"i","rating":"r","title":"t"},
                       capabilities={"rating_query":True}, rating={"min":1,"max":5})
            config = root/"minimal.json"
            config.write_text(json.dumps(cfg), encoding="utf-8")
            with patch.object(contract, "CONFIG_ROOT", root), patch.object(bench, "CONFIG_ROOT", root), patch.object(bench, "ROOT", root), patch.object(build_dataset, "CONFIG_ROOT", root), patch.object(build_dataset, "ROOT", root):
                build_dataset.build("minimal")
                self.assertEqual(bench.analyze("minimal","overview").iloc[0]["评分数"], 1)
                self.assertEqual(bench.analyze("minimal","ranking").iloc[0]["名称"], "Sample")
                with self.assertRaisesRegex(ValueError, "未启用"):
                    bench.analyze("minimal","rules")
                cfg["version"] = "2"
                config.write_text(json.dumps(cfg), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "版本"):
                    bench.analyze("minimal","overview")

    def test_unknown_dataset_is_explicit(self):
        with self.assertRaises(FileNotFoundError):
            load_dataset("does-not-exist")

    def test_second_rating_dataset_uses_same_contract(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pd.DataFrame({
                "viewer": [1, 1, 2], "book": [10, 11, 10],
                "score": [5, 4, 3], "when": ["2024-01-01"] * 3,
            }).to_csv(root / "events.csv", index=False)
            pd.DataFrame({
                "book": [10, 11], "name": ["A", "B"],
                "labels": ["fiction|classic", "history"],
            }).to_csv(root / "books.csv", index=False)
            spec = DatasetSpec(
                id="books", name="Books", version="1", root=root,
                interactions_file="events.csv", items_file="books.csv",
                columns={"user_id": "viewer", "item_id": "book", "rating": "score",
                         "event_time": "when", "title": "name", "tags": "labels"},
            )
            adapter = DatasetAdapter(spec)
            self.assertEqual(adapter.validate(), [])
            interactions = adapter.load_interactions()
            items = adapter.load_items_with_tags()
            self.assertEqual(list(interactions["user_id"]), [1, 1, 2])
            self.assertIn("fiction", items.columns)
            self.assertIn("classic", items.columns)


if __name__ == "__main__":
    unittest.main()
