"""Version-checked analysis of the selected canonical DuckDB tables."""
from pathlib import Path
import functools

import duckdb
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from src.dataset_contract import CONFIG_ROOT, load_dataset
from src.mining.mine_rules import mine_rules, format_rules

ROOT = Path(__file__).resolve().parents[1]


def registry():
    return {p.stem: load_dataset(p.stem).spec for p in sorted(CONFIG_ROOT.glob("*.json"))}


def analyze(dataset, task):
    spec = registry()[dataset]
    path = ROOT / "data" / f"{dataset}.duckdb"
    if not path.is_file():
        raise ValueError(f"请先运行 python build_dataset.py {dataset}")
    return _analyze(dataset, spec.version, path.stat().st_mtime_ns, task)


@functools.lru_cache(maxsize=48)
def _analyze(dataset, version, revision, task):
    spec = load_dataset(dataset).spec
    path = ROOT / "data" / f"{dataset}.duckdb"
    with duckdb.connect(str(path), read_only=True, config={
            "enable_external_access": "false", "memory_limit": "256MB", "threads": "2"}) as con:
        if con.execute("SELECT dataset_id, version FROM dataset_metadata").fetchone() != (dataset, version):
            raise ValueError("配置版本与数据库不符，请重新建库")
        if task == "overview":
            return con.execute("""SELECT count(*) AS 评分数, count(DISTINCT user_id) AS 用户数,
                (SELECT count(*) FROM items) AS 条目数, min(rating) AS 最低分,
                max(rating) AS 最高分 FROM interactions""").df()
        if task == "distribution":
            return con.execute("""SELECT rating AS 评分, count(*) AS 数量
                FROM interactions GROUP BY rating ORDER BY rating""").df()
        if task == "ranking" and spec.capabilities.get("rating_query"):
            return con.execute("""SELECT title AS 名称, round(avg(rating),3) AS 平均分,
                count(DISTINCT user_id) AS 评价人数 FROM interactions JOIN items USING(item_id)
                GROUP BY item_id,title ORDER BY avg(rating) DESC, 评价人数 DESC,item_id LIMIT 15""").df()
        if task == "clusters" and spec.capabilities.get("user_clustering"):
            users = con.execute("""SELECT user_id,count(*) AS 评价数,avg(rating) AS 均分
                FROM interactions GROUP BY user_id ORDER BY user_id""").df()
            features = users[["评价数","均分"]]
            if len(features.drop_duplicates()) < 2:
                raise ValueError("需要至少两种不同行为画像才能分成两组")
            users["分组"] = KMeans(n_clusters=2,n_init=10,random_state=42).fit_predict(StandardScaler().fit_transform(features))
            return users.groupby("分组").agg(用户数=("user_id","size"),人均评价数=("评价数","mean"),平均评分=("均分","mean")).round(2).reset_index()
        if task == "rules" and spec.capabilities.get("tag_rules"):
            items = con.table("items").df()
            tags = items.drop(columns=["item_id","title","(no genres listed)"],errors="ignore")
            labels = tags.apply(lambda row: list(tags.columns[row.astype(bool)]),axis=1)
            threshold = spec.rating_min + .75*(spec.rating_max-spec.rating_min)
            events = con.execute("SELECT user_id,item_id FROM interactions WHERE rating >= ?",[threshold]).df()
            events = events.merge(pd.DataFrame({"item_id":items.item_id,"tag":labels}),on="item_id").explode("tag").dropna()
            counts = events.groupby(["user_id","tag"]).size().rename("n").reset_index().sort_values(["user_id","n","tag"],ascending=[True,False,True])
            baskets = counts.groupby("user_id").head(3).groupby("user_id").tag.agg(list)
            rules = mine_rules(baskets)
            if rules.empty:
                return pd.DataFrame(columns=["前项","后项","支持度","置信度","提升度"])
            frame = format_rules(rules.head(15))[["antecedents","consequents","support","confidence","lift"]].round(3)
            frame.columns = ["前项","后项","支持度","置信度","提升度"]
            return frame
    raise ValueError("此数据集未启用这项分析")
