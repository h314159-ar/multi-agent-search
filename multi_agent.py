r"""W6 · 多智能体协作搜索系统：物理并行 + Critic 硬校验

架构保持 W5 六角色不变：
  START → Planner（LLM 路由）
        → fan-out: sql_agent / mining_agent / rag_agent
        → Synthesizer → Critic → END

W6 改造：
1. 专家节点与 LLM 调用改为 async，LangGraph ainvoke 在同一 super-step
   并发执行多个专家，实现物理并行；阻塞的工具调用放入线程。
2. Critic 在 LLM 审查前增加确定性数字硬校验：草稿中的每个数字必须
   能在专家证据中找到（忽略千分位差异）。未通过则 REVISE；最多修订
   1 次，仍未通过则 FAIL，不再默认放行。
3. 运行结果与并行耗时对比写入 outputs/w6/。
4. W7 起额外保留原始工具证据，供外部实验直接审计，不改变内部回答流程。

运行：dsp\Scripts\python multi_agent.py   （key 从 DEEPSEEK_API_KEY 环境变量读取）
"""
from contextvars import ContextVar
from functools import lru_cache
from threading import Timer
import asyncio
import json
import operator
import os
import re
import sys
import time
from pathlib import Path
from typing import Annotated, TypedDict

import duckdb
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "mining"))
sys.path.insert(0, str(ROOT / "src" / "rag"))

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.graph import StateGraph, START, END

from knowledge_base import KnowledgeBase, DOCUMENTS
from mining_tools import (get_cluster_profiles, get_association_rules,
                          get_decision_tree_summary)
from trust_layer import (ToolResult, assign_fact_ids, audit_answer, fact_catalog_text,
                         hard_validate_numbers, render_fact_references, source_status,
                         invoked_routes, successful_routes)
from dataset_contract import load_dataset

DATASET = load_dataset()
DATABASE_PATH = ROOT / "data" / f"{DATASET.spec.id}.duckdb"

OUT = ROOT / "outputs" / "w6"
OUT.mkdir(parents=True, exist_ok=True)

selected_dataset = ContextVar("selected_dataset", default=DATASET.spec.id)


def current_spec():
    return load_dataset(selected_dataset.get()).spec


class ModelClient:
    @lru_cache(maxsize=1)
    def client(self):
        return ChatOpenAI(model="deepseek-chat", base_url="https://api.deepseek.com/v1",
                          api_key=os.environ["DEEPSEEK_API_KEY"], temperature=0,
                          timeout=45, max_retries=1)

    def __getattr__(self, name):
        return getattr(self.client(), name)


@lru_cache(maxsize=16)
def knowledge_for(dataset, version):
    spec = load_dataset(dataset).spec
    if (dataset, version) == ("movielens", "ml-latest-small"):
        return KnowledgeBase()
    docs = [doc for doc in DOCUMENTS if doc[0] == "architecture"]
    docs.extend([
        ("dataset", "当前数据来源", f"{spec.name}，版本 {version}。字段映射 {spec.columns}。"),
        ("clusters", "工作台行为分组", "评价数与平均评分经标准化后执行两组 K-Means。"),
        ("rules", "标签关联", "取高分行为中每人最常出现的三个标签。提升度衡量相对于后项基准概率的变化。"),
    ])
    return KnowledgeBase(documents=docs)


class ActiveKnowledge:
    def __getattr__(self, name):
        spec = current_spec()
        return getattr(knowledge_for(spec.id, spec.version), name)


llm = ModelClient()
kb = ActiveKnowledge()


# ───────────────────────────── State ─────────────────────────────
def merge_dict(a: dict, b: dict) -> dict:
    return {**a, **b}


class State(TypedDict):
    question: str
    direct_sql: bool
    routes: list[str]
    evidences: Annotated[dict, merge_dict]
    tool_evidences: Annotated[dict, merge_dict]           # 成功/空结果原始证据，不含错误文本
    tool_records: Annotated[list[dict], operator.add]     # 结构化工具状态与 Fact
    draft: str                                            # 内部草稿，FAIL 时不向用户展示
    rendered_draft: str                                   # Fact ID 经程序渲染后的草稿
    verdict: str                                          # PASS / REVISE / FAIL
    critique: str
    hard_check: str                                     # 程序级证据核验结果
    revision_count: int
    final: str                                            # 唯一用户可见输出
    block_reason: str
    elapsed_seconds: float
    timings: Annotated[list[dict], operator.add]
    trace: Annotated[list[str], operator.add]


# ───────────────────────────── 工具与结构化证据 ─────────────────────────────
SQL_METRICS = {
    "n": "rating_count", "count": "row_count", "rating_count": "rating_count",
    "n_ratings": "rating_count", "user_count": "user_count", "avg_rating": "avg_rating",
    "mean_rating": "avg_rating", "rating": "avg_rating", "support": "support",
    "confidence": "confidence", "lift": "lift",
}


def _plain_value(value):
    """把 numpy/pandas 标量转换为可 JSON 序列化的 Python 标量。"""
    return value.item() if hasattr(value, "item") else value


def _sql_facts(df, sql: str) -> list[dict]:
    facts = []
    if df.empty:
        return facts
    facts.append({"subject": "查询结果", "metric": "row_count", "value": len(df),
                  "display": str(len(df)), "unit": "rows", "aliases": [],
                  "source_location": "result"})
    for row_index, (_, row) in enumerate(df.head(15).iterrows(), start=1):
        title = str(row["title"]) if "title" in df.columns else (f"结果第{row_index}行" if len(df) > 1 else "查询结果")
        aliases = [] if title == "查询结果" else [title]
        if "title" in df.columns:
            without_year = re.sub(r"\s*\(\d{4}\)\s*$", "", title)
            if without_year != title:
                aliases.append(without_year)
        for column in df.columns:
            if column in {"movieId", "userId", "timestamp", "rated_year", "title"}:
                continue
            value = _plain_value(row[column])
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                continue
            metric = SQL_METRICS.get(column.lower(), column)
            # 与工具文本中的 pandas 展示精度一致，避免 Fact 默认渲染出超长浮点尾数。
            display = (format(float(value), ".6f").rstrip("0").rstrip(".")
                       if isinstance(value, float) else str(value))
            unit = "score" if metric == "avg_rating" else "count"
            if re.search(r"(?:^|_)(pct|percent|percentage)(?:_|$)", column, re.I):
                unit = "percent"
                display += "%"
            elif re.search(r"(?:^|_)(ratio|proportion)(?:_|$)", column, re.I) or metric in {"support", "confidence"}:
                unit = "ratio"
            facts.append({"subject": title, "metric": metric, "value": value,
                          "display": display, "unit": unit,
                          "aliases": aliases, "source_location": f"row {row_index}, column {column}"})
    return facts


def run_sql_result(sql: str) -> ToolResult:
    con = None
    timer = None
    try:
        spec = current_spec()
        path = ROOT / "data" / f"{spec.id}.duckdb"
        con = duckdb.connect(str(path), read_only=True, config={
            "enable_external_access": "false", "memory_limit": "256MB", "threads": "2"})
        if con.execute("SELECT dataset_id, version FROM dataset_metadata").fetchone() != (spec.id, spec.version):
            raise ValueError("数据库版本不匹配，请重新建库")
        statements = con.extract_statements(sql)
        if len(statements) != 1 or statements[0].type != duckdb.StatementType.SELECT:
            raise ValueError("仅接受一条 SELECT 查询")
        timer = Timer(10, con.interrupt)
        timer.start()
        result = con.sql(statements[0].query).limit(10001)
        df = result.df()
        if len(df) > 10000:
            raise ValueError("结果超过一万行，请先汇总或缩小查询范围")
        order = re.search(r"\bORDER\s+BY\s+(.+?)(?:\bLIMIT\b|$)", sql, re.I | re.S)
        sort_by = " ".join(order.group(1).strip().split()) if order else "未指定 ORDER BY"
        header = (f"完整查询结果共 {len(df)} 行；当前展示 {min(len(df), 15)} 行；"
                  f"排序依据：{sort_by}")
        if df.empty:
            return ToolResult("run_sql", "empty", header + "\n查询结果为空",
                              {"sql": sql}, row_count=0, display_count=0, sort_by=sort_by)
        if len(df) > 15:
            header += "；展示行数不等于总数"
        return ToolResult("run_sql", "success", header + "\n" + df.head(15).to_string(index=False),
                          {"sql": sql}, facts=_sql_facts(df, sql), row_count=len(df),
                          display_count=min(len(df), 15), sort_by=sort_by)
    except Exception as exc:
        return ToolResult("run_sql", "error", f"SQL 执行失败：{exc}", {"sql": sql},
                          error=f"{type(exc).__name__}: {exc}")
    finally:
        if timer:
            timer.cancel()
            timer.join()
        if con:
            con.close()


@tool
def run_sql(sql: str) -> str:
    """在 MovieLens DuckDB 数据库上执行只读 SQL 查询，返回结果。"""
    return run_sql_result(sql).text


def course_artifacts():
    spec = current_spec()
    return (spec.id, spec.version) == ("movielens", "ml-latest-small")


def workbench_result(task, name, limit=15):
    from src.workbench import analyze
    frame = analyze(selected_dataset.get(), task).head(max(1, min(limit, 15)))
    return ToolResult(name, "empty" if frame.empty else "success", frame.to_string(index=False))


def cluster_profiles_result() -> ToolResult:
    try:
        if not course_artifacts():
            return workbench_result("clusters", "cluster_profiles")
        import pandas as pd
        profile = pd.read_csv(ROOT / "outputs" / "w3" / "cluster_profiles.csv")
        metrics = pd.read_csv(ROOT / "outputs" / "w3" / "k_metrics.csv")
        best_row = metrics.loc[metrics["silhouette"].idxmax()]
        facts = [
            {"subject": "K-Means", "metric": "best_k", "value": int(best_row["k"]),
             "display": str(int(best_row["k"])), "unit": "clusters", "aliases": ["K-Means", "聚类"],
             "source_location": "k_metrics.csv:best_k"},
            {"subject": "K-Means", "metric": "silhouette", "value": float(best_row["silhouette"]),
             "display": f"{float(best_row['silhouette']):.4f}", "unit": "score",
             "aliases": ["K-Means", "聚类"], "source_location": "k_metrics.csv:silhouette"},
        ]
        for _, row in profile.iterrows():
            subject = str(row["cluster_name"])
            aliases = [subject, subject.replace("用户", ""), "light_users" if "轻" in subject else "heavy_users"]
            for metric, unit in (("user_count", "users"), ("user_ratio", "ratio"),
                                 ("avg_ratings", "ratings"), ("avg_active_years", "years"),
                                 ("avg_rating", "score")):
                value = _plain_value(row[metric])
                display = str(int(value)) if metric == "user_count" else f"{float(value):.3f}"
                facts.append({"subject": subject, "metric": metric, "value": value,
                              "display": display, "unit": unit, "aliases": aliases,
                              "source_location": f"cluster_profiles.csv:{subject}:{metric}"})
        return ToolResult("cluster_profiles", "success", get_cluster_profiles(), facts=facts)
    except Exception as exc:
        return ToolResult("cluster_profiles", "error", f"分群结果读取失败：{exc}",
                          error=f"{type(exc).__name__}: {exc}")


@tool
def cluster_profiles() -> str:
    """查询 K-Means 用户分群结果（轻度/重度用户画像）。"""
    return cluster_profiles_result().text


def association_rules_result(group: str = "all", top_n: int = 5) -> ToolResult:
    try:
        if not course_artifacts():
            if group != "all":
                raise ValueError("当前数据集仅有全体用户规则")
            return workbench_result("rules", "association_rules", top_n)
        if group not in {"all", "heavy", "light"}:
            raise ValueError("未知规则分组")
        text = get_association_rules(top_n=top_n, group=group)
        return ToolResult("association_rules", "success", text,
                          {"group": group, "top_n": top_n})
    except Exception as exc:
        return ToolResult("association_rules", "error", f"关联规则读取失败：{exc}",
                          {"group": group, "top_n": top_n}, error=f"{type(exc).__name__}: {exc}")


@tool
def association_rules(group: str = "all", top_n: int = 5) -> str:
    """查询 Apriori 关联规则。group: all/heavy/light，top_n 条数。"""
    return association_rules_result(group, top_n).text


def decision_tree_result() -> ToolResult:
    try:
        if not course_artifacts():
            raise ValueError("当前数据集无匹配版本的分类实验")
        return ToolResult("decision_tree_summary", "success", get_decision_tree_summary())
    except Exception as exc:
        return ToolResult("decision_tree_summary", "error", f"决策树结果读取失败：{exc}",
                          error=f"{type(exc).__name__}: {exc}")


@tool
def decision_tree_summary() -> str:
    """查询决策树分类结果（宽容/严格型评分者预测）。"""
    return decision_tree_result().text


STRUCTURED_EXECUTORS = {
    "run_sql": run_sql_result,
    "cluster_profiles": cluster_profiles_result,
    "association_rules": association_rules_result,
    "decision_tree_summary": decision_tree_result,
}


def execute_tool(name: str, args: dict, tool_map: dict | None = None) -> ToolResult:
    """统一执行入口：已知工具返回结构；外部知识库工具兼容为成功/空结果。"""
    if name in STRUCTURED_EXECUTORS:
        return STRUCTURED_EXECUTORS[name](**args)
    try:
        result = str(tool_map[name].invoke(args))
        status = "empty" if "没有召回" in result or not result.strip() else "success"
        return ToolResult(name, status, result, args)
    except Exception as exc:
        return ToolResult(name, "error", f"{name} 执行失败：{exc}", args,
                          error=f"{type(exc).__name__}: {exc}")


def usable_raw_evidences(records: list[dict]) -> list[str]:
    """错误结果仅进入 tool_records 诊断，不得混入原始事实证据。"""
    return [f"【{r['tool_name']}】\n{r['text']}" for r in records
            if r.get("status") in ("success", "empty")]


GENRE_CATALOG_SQL = """SELECT count(*) AS genre_count,
       array_to_string(list_sort(list(column_name)), '、') AS genre_names
FROM information_schema.columns
WHERE table_schema = 'main' AND table_name = 'movies'
  AND column_name NOT IN ('movieId', 'title', '(no genres listed)')"""


def data_dictionary():
    spec = current_spec()
    return f"""你是数据检索 Agent，调用 run_sql 工具查当前数据集回答。
当前数据集：{spec.name}，版本：{spec.version}。
标准表 interactions(user_id,item_id,rating,event_time,event_year) 和 items(item_id,title,各标签独热列)，可查询 information_schema.columns 获取实际列名。
必须使用这两个标准表和标准字段，不要假设 MovieLens 专属表名或字段名。
规则：必须调用工具查真数据，联合评分与条目信息时 JOIN items USING(item_id)。
工具若注明「仅展示部分」，展示行数不等于结果总数，需要总数时必须用 COUNT 查询。"""


async def tool_loop(messages: list, tools: list, max_rounds: int = 4) -> tuple[str, list[str], list[dict]]:
    """异步 LLM + 工具循环；原始事实与错误诊断分离。"""
    bound = llm.bind_tools(tools)
    tool_map = {t.name: t for t in tools}
    log = []
    records = []
    for _ in range(max_rounds):
        resp = await bound.ainvoke(messages)
        messages.append(resp)
        if not resp.tool_calls:
            return resp.content, log, records
        for call in resp.tool_calls:
            args_str = json.dumps(call["args"], ensure_ascii=False)
            result = await asyncio.to_thread(execute_tool, call["name"], call["args"], tool_map)
            record = result.to_record()
            records.append(record)
            log.append(f"{call['name']}({args_str[:150]}) -> {result.status}")
            messages.append(ToolMessage(content=result.text, tool_call_id=call["id"]))
    return "（工具轮次用尽）" + messages[-1].content, log, records


# ───────────────────────────── 节点 ─────────────────────────────
async def planner(state: State) -> dict:
    spec = current_spec()
    prompt = f"""你是多智能体系统的 Planner。判断用户问题需要哪些专家协作，只输出 JSON。
当前数据集：{spec.name}（{spec.version}）。可用能力：{spec.capabilities}。
可选专家：
- "sql"：需要查询当前数据集的评分、数量、条目等事实
- "mining"：需要数据挖掘结论（用户分群、关联规则/偏好模式、评分者分类）
- "rag"：需要方法论/概念解释（为什么选某参数、某指标含义、某算法原理、字段定义）
可多选（1~3 个）。输出格式：{{"routes": ["sql"], "reason": "一句话理由"}}

用户问题：{state['question']}"""
    resp = await llm.ainvoke([HumanMessage(content=prompt)])
    try:
        plan = json.loads(re.search(r"\{.*\}", resp.content, re.S).group())
        routes = [r for r in plan.get("routes", []) if r in ("sql", "mining", "rag")]
        reason = plan.get("reason", "")
    except Exception:
        routes, reason = ["rag"], "（路由解析失败，默认 RAG）"
    if not routes:
        routes = ["rag"]
    return {"routes": routes, "revision_count": 0,
            "trace": [f"[Planner] 路由={routes} | {reason}"]}


def route_selector(state: State) -> list[str]:
    mapping = {"sql": "sql_agent", "mining": "mining_agent", "rag": "rag_agent"}
    return [mapping[r] for r in state["routes"]]


async def sql_agent(state: State) -> dict:
    msgs = [SystemMessage(content=data_dictionary()),
            HumanMessage(content=state["question"])]
    answer, log, records = await tool_loop(msgs, [run_sql])
    return {"evidences": {"sql": answer},
            "tool_evidences": {"sql": "\n\n".join(usable_raw_evidences(records))},
            "tool_records": records,
            "trace": [f"[检索Agent] 工具调用: {'; '.join(log) or '无'}",
                      f"[检索Agent] 证据: {answer[:200]}..."]}


async def mining_agent(state: State) -> dict:
    msgs = [SystemMessage(content=(
        "你是数据挖掘 Agent。根据用户问题选择合适的工具获取挖掘结论，"
        "可多次调用不同工具，最后用中文总结证据（保留关键数字）。")),
        HumanMessage(content=state["question"])]
    caps = current_spec().capabilities
    tools = [tool for enabled, tool in [
        (caps.get("user_clustering"), cluster_profiles),
        (caps.get("tag_rules"), association_rules),
        (caps.get("behavior_classifier") and course_artifacts(), decision_tree_summary),
    ] if enabled]
    answer, log, records = await tool_loop(msgs, tools) if tools else ("此数据集未启用挖掘。", [], [])
    return {"evidences": {"mining": answer},
            "tool_evidences": {"mining": "\n\n".join(usable_raw_evidences(records))},
            "tool_records": records,
            "trace": [f"[挖掘Agent] 工具调用: {'; '.join(log) or '无'}",
                      f"[挖掘Agent] 证据: {answer[:200]}..."]}


async def rag_agent(state: State) -> dict:
    # 查询重写 + 多查询分解：长问题拆成多个主题分别召回，再按 doc_id 合并。
    rewrite = await llm.ainvoke([HumanMessage(content=(
        "把下面问题拆成 1~3 个用于知识库检索的短查询，每个聚焦一个主题，"
        "每行一个（<=20 字，保留核心算法名/指标名/概念，去掉品牌名和客套话）。\n"
        f"问题：{state['question']}"))])
    queries = [q.strip() for q in rewrite.content.strip().splitlines() if q.strip()][:3]
    if not queries:
        queries = [state["question"]]
    merged = {}
    for q in queries:
        hits = await asyncio.to_thread(kb.retrieve, q, 2)
        for _, r in hits.iterrows():
            if r["doc_id"] not in merged or r["score"] > merged[r["doc_id"]]["score"]:
                merged[r["doc_id"]] = r
    import pandas as pd
    hits = (pd.DataFrame(merged.values()).sort_values("score", ascending=False).head(3)
            if merged else pd.DataFrame(columns=["doc_id", "topic", "text", "score"]))
    context = "\n\n".join(f"【文档 {r['doc_id']} · {r['topic']}】\n{r['text']}"
                          for _, r in hits.iterrows())
    cited = ", ".join(hits["doc_id"]) if not hits.empty else "无"
    resp = await llm.ainvoke([SystemMessage(content=(
        "你是 RAG Agent。只根据给定文档回答，保留关键数字，"
        "结尾标注引用的 doc_id。文档没有的内容明确说不知道，禁止编造。")),
        HumanMessage(content=f"问题：{state['question']}\n\n{context or '（未召回文档）'}")])
    record = ToolResult("retrieve_knowledge", "success" if context else "empty",
                        context or "知识库没有召回到相关文档",
                        {"queries": queries}).to_record()
    return {"evidences": {"rag": resp.content},
            "tool_evidences": {"rag": context},
            "tool_records": [record],
            "trace": [f"[RAG Agent] 子查询: {' | '.join(queries)}",
                      f"[RAG Agent] 检索后端: {kb.mode} | 召回文档: {cited}（得分 "
                      f"{'/'.join(str(s) for s in hits['score'])}）",
                      f"[RAG Agent] 证据: {resp.content[:200]}..."]}


async def synthesizer(state: State) -> dict:
    # 综合器只读原始工具证据，专家摘要保持诊断用途，避免摘要“洗数字”。
    evidence_text = "\n\n".join(f"【{k} 原始工具证据】\n{v}"
                                for k, v in state["tool_evidences"].items() if v)
    catalog = fact_catalog_text(state["tool_records"])
    critique = state.get("critique", "")
    revise_note = (f"\n\n上一版草稿：\n{state.get('draft', '')}\n审查意见：\n{critique}"
                   "\n只改有问题的陈述。审查意见不提供事实证据；若建议的数字没有原始出处，删除对应陈述。"
                   if critique and state.get("verdict") == "REVISE" else "")
    resp = await llm.ainvoke([SystemMessage(content=(
        "你是 Synthesizer，负责把原始工具证据综合成中文回答。"
        "要求：1) 只使用原始证据，禁止新增或自行计算数字；"
        "2) Fact 目录中的数字优先写 Fact 引用，如轻度用户 [F003] 人；"
        "保留两位小数用 [F003:round:2]，转成百分比用 [F003:percent:1]"
        "（仅限 0~1 的小数比例；若证据已写成百分数如 87.2%，直接写 [F003] 或原文）；"
        "引用处不要再写同一数值（程序会自动渲染），如禁止「[F003] 532 人」；"
        "不得把 Fact 配给错误对象或指标；3) 先结论后细节，200 字以内；"
        "4) SQL 有总数与展示数时必须分别说明，不得把 Top-N 当作全部。")),
        HumanMessage(content=f"用户问题：{state['question']}\n\n"
                             f"{evidence_text or '（无可用证据）'}\n\n"
                             f"Fact 目录：\n{catalog}{revise_note}")])
    return {"draft": resp.content,
            "trace": [f"[Synthesizer] 草稿: {resp.content[:150]}..."]}


# ───────────────────────────── Critic：证据状态 + Fact + 语义审查 ─────────────────────────────
async def critic(state: State) -> dict:
    records = state["tool_records"]
    n = state.get("revision_count", 0)
    unavailable = [(route, source_status(records, route)) for route in state["routes"]
                   if source_status(records, route) in ("error", "not_called")]
    if unavailable:
        detail = "；".join(f"{route}={status}" for route, status in unavailable)
        comments = f"所需证据未成功取得（{detail}），无法确认回答。"
        return {"verdict": "FAIL", "critique": comments, "hard_check": "FAIL: " + detail,
                "block_reason": comments,
                "final": "【证据不足，答案已阻断】\n原因：" + comments,
                "trace": ["[Critic·证据状态] FAIL | " + detail,
                          "[Critic] FAIL | 未调用或执行失败，阻断输出"]}

    evidence_text = "\n".join(f"【{k}】{v}" for k, v in state["tool_evidences"].items() if v)
    audit = audit_answer(state["draft"], evidence_text, records, state["question"])
    rendered = audit["rendered_answer"]
    hard_ok = audit["ok"]
    missing = audit["missing_numbers"]
    relation_errors = audit["errors"]
    number_count = audit["checked_numbers"]
    problem_text = "；".join(
        (["无证据数字: " + ", ".join(missing)] if missing else []) + relation_errors)
    hard_trace = (f"[Critic·硬校验] PASS | {number_count} 个数字通过出处/关系/格式检查，"
                  f"Fact={audit['fact_count']}" if hard_ok else
                  f"[Critic·硬校验] FAIL | {problem_text}")

    if not hard_ok:
        comments = ("程序硬校验未通过：" + problem_text +
                    "。请按原始证据修正；舍入或百分比必须使用 Fact 声明式引用。")
        first_numeric_failure_after_review = (
            n == 1 and state.get("verdict") == "REVISE" and state.get("hard_check") == "PASS"
        )
        if n < 1 or first_numeric_failure_after_review:
            return {"verdict": "REVISE", "critique": comments,
                    "hard_check": "FAIL: " + problem_text,
                    "rendered_draft": rendered, "revision_count": n + 1,
                    "trace": [hard_trace, "[Critic] REVISE | 硬校验未通过，回流修订"]}
        return {"verdict": "FAIL", "critique": comments,
                "hard_check": "FAIL: " + problem_text, "rendered_draft": rendered,
                "block_reason": comments,
                "final": "【程序硬校验未通过，答案已阻断】\n原因：回答中的数字未通过原始证据核验。",
                "trace": [hard_trace, "[Critic] FAIL | 已达修订上限，草稿仅留诊断记录"]}

    resp = await llm.ainvoke([SystemMessage(content=(
        "你是 Critic，审查 Synthesizer 的回答质量。程序已检查数字出处、对象关系和格式声明，"
        "你继续检查：1) 结论是否与原始证据一致；2) 是否直接回答了问题；"
        "3) 有无夸大或遗漏关键限制。输出 JSON：{\"verdict\": \"PASS\" 或 \"REVISE\", "
        "\"comments\": \"具体理由（REVISE 时给出可执行建议）\"}。")),
        HumanMessage(content=f"问题：{state['question']}\n\n"
                             f"原始证据：\n{evidence_text}\n\n待审回答：\n{rendered}")])
    try:
        result = json.loads(re.search(r"\{.*\}", resp.content, re.S).group())
        verdict = result.get("verdict", "REVISE").upper()
        if verdict not in ("PASS", "REVISE"):
            verdict = "REVISE"
        comments = result.get("comments", "")
    except Exception:
        verdict, comments = "REVISE", "（审查 JSON 解析失败，按未通过处理）"

    trace = [hard_trace, f"[Critic] {verdict} | {comments}"]
    if verdict == "REVISE" and n < 1:
        return {"verdict": verdict, "critique": comments, "hard_check": "PASS",
                "rendered_draft": rendered, "revision_count": n + 1, "trace": trace}
    if verdict == "REVISE":
        return {"verdict": "FAIL", "critique": comments, "hard_check": "PASS",
                "rendered_draft": rendered, "block_reason": comments,
                "final": "【审查未通过，答案已阻断】\n原因：回答未通过结论一致性审查。",
                "trace": trace + ["[Critic] FAIL | 已达修订上限，草稿仅留诊断记录"]}
    return {"verdict": "PASS", "critique": comments, "hard_check": "PASS",
            "rendered_draft": rendered, "block_reason": "",
            "final": rendered, "trace": trace + ["[Critic] 审查通过，输出最终答案"]}


def after_critic(state: State) -> str:
    return "synthesizer" if state["verdict"] == "REVISE" else END


# ───────────────────────────── 构图 ─────────────────────────────
graph = StateGraph(State)
def timed_node(node):
    async def measured(state):
        start = time.perf_counter()
        result = await node(state)
        result["timings"] = [{"stage": node.__name__, "start": start,
                              "seconds": time.perf_counter() - start}]
        return result
    return measured


for node in (planner, sql_agent, mining_agent, rag_agent, synthesizer, critic):
    graph.add_node(node.__name__, timed_node(node))


def basic_query(question: str):
    """只接管完整匹配的基础查询，带类型、时间等额外条件的问题继续交给 Planner。"""
    q = re.sub(r"\s+", "", question).strip("？?。！!")
    q = re.sub(r"^(?:请问|请告诉我|告诉我|请列出|列出)", "", q)
    q = re.sub(r"^(?:MovieLens中|MovieLens里|数据集中|数据集里)", "", q, flags=re.I)
    if re.fullmatch(r"(?:图书|书籍|条目|电影)?(?:的)?(?:有哪些标签|标签有哪些|类型有哪些|类型有多少种)", q) and selected_dataset.get() != "movielens":
        return """SELECT column_name AS 标签 FROM information_schema.columns
                  WHERE table_schema='main' AND table_name='items'
                  AND column_name NOT IN ('item_id','title') ORDER BY column_name""", "条目标签"
    if selected_dataset.get() != "movielens":
        if re.fullmatch(r"(?:介绍一下|介绍|请介绍)?(?:当前)?数据集(?:的)?(?:规模|概况|概览|基本特征)(?:是什么|有哪些)?", q):
            return """SELECT count(*) AS 评分数, count(DISTINCT user_id) AS 用户数,
                      (SELECT count(*) FROM items) AS 条目数,
                      min(rating) AS 最低分, max(rating) AS 最高分 FROM interactions""", "数据概况"
        if re.fullmatch(r"(?:平均)?评分最高的(?:图书|书籍|书|条目)(?:有哪些|是什么|是哪本)?", q):
            return """WITH stats AS (SELECT item_id,title,avg(rating) AS score,
                      count(DISTINCT user_id) AS users FROM interactions JOIN items USING(item_id)
                      GROUP BY item_id,title) SELECT title,score,users FROM stats
                      WHERE score=(SELECT max(score) FROM stats) ORDER BY users DESC,item_id""", "平均分并列最高的条目"
        return None
    if re.fullmatch(r"(?:电影|影片)(?:有哪些类型|类型有哪些|有多少种类型)", q):
        return GENRE_CATALOG_SQL, "电影类型标签"
    if re.fullmatch(r"(?:介绍一下|介绍|请介绍)?(?:MovieLens)?数据集(?:的)?(?:规模|概况|基本特征)(?:是什么|有哪些)?", q, re.I):
        return """SELECT count(*) AS 评分条数, count(DISTINCT userId) AS 评分用户数,
                  (SELECT count(*) FROM movies) AS 收录电影数,
                  count(DISTINCT movieId) AS 有评分的电影数,
                  min(rating) AS 最低评分, max(rating) AS 最高评分 FROM ratings""", "评分数据概况"
    rank = re.fullmatch(
        r"(?:(?:评价人数|评分人数)(?:至少|不少于)(\d{1,7})人?[，,的]?)?"
        r"(?:哪部电影(?:的)?|哪些电影(?:的)?)?(平均评分最高|评分最高|评价人数最多|评分人数最多)"
        r"(?:的)?(?:前?(\d{1,2})部)?(?:电影|影片)?(?:是哪些|有哪些|是哪部|是什么)?", q)
    if not rank:
        return None
    minimum, criterion, top = rank.groups()
    if top is not None and not 1 <= int(top) <= 15:
        return None
    metric = "均分" if "最高" in criterion else "评价人数"
    threshold = int(minimum or 1)
    ranked = f"""WITH stats AS (
        SELECT m.movieId, m.title AS 电影, avg(r.rating) AS 均分,
               count(DISTINCT r.userId) AS 评价人数
        FROM movies m JOIN ratings r USING (movieId)
        GROUP BY m.movieId, m.title HAVING count(DISTINCT r.userId) >= {threshold}
    ) SELECT 电影, round(均分, 3) AS 平均评分, 评价人数 FROM stats"""
    if top is None:
        ranked += f" WHERE {metric} = (SELECT max({metric}) FROM stats)"
    ranked += f" ORDER BY {metric} DESC, 评价人数 DESC, movieId"
    if top is not None:
        ranked += f" LIMIT {int(top)}"
    scope = f"至少 {threshold} 人评价" if minimum else "全部有评分的电影"
    return ranked, f"{scope}中{criterion}的电影"


async def direct_answer(state: State) -> dict:
    sql, heading = basic_query(state["question"])
    result = await asyncio.to_thread(run_sql_result, sql)
    evidence = result.text if result.status in {"success", "empty"} else ""
    if result.status == "success":
        table = result.text.partition("\n")[2]
        answer = f"{heading}（共 {result.row_count} 条，展示 {result.display_count} 条）\n\n{table}"
    elif result.status == "empty":
        answer = "没有符合这些条件的记录。"
    else:
        answer = "数据库查询未完成，暂时无法确认结果。"
    return {"routes": ["sql"], "direct_sql": True, "tool_records": [result.to_record()],
            "tool_evidences": {"sql": evidence}, "verdict": "PASS" if evidence else "FAIL",
            "hard_check": "PASS" if evidence else "FAIL", "final": answer,
            "trace": ["[数据库直查] " + heading]}


graph.add_node("direct_answer", timed_node(direct_answer))
graph.add_conditional_edges(START, lambda state: "direct_answer" if basic_query(state["question"])
                            else "planner", ["direct_answer", "planner"])
graph.add_edge("direct_answer", END)
graph.add_conditional_edges("planner", route_selector,
                            ["sql_agent", "mining_agent", "rag_agent"])
for node in ("sql_agent", "mining_agent", "rag_agent"):
    graph.add_edge(node, "synthesizer")
graph.add_edge("synthesizer", "critic")
graph.add_conditional_edges("critic", after_critic, ["synthesizer", END])
app = graph.compile()


def initial_state(question: str) -> dict:
    return {"question": question, "routes": [], "evidences": {}, "tool_evidences": {},
            "tool_records": [], "draft": "", "rendered_draft": "", "verdict": "",
            "critique": "", "hard_check": "", "revision_count": 0, "final": "",
            "block_reason": "", "elapsed_seconds": 0.0, "trace": []}


async def arun(question: str) -> State:
    print(f"\n{'=' * 66}\n问：{question}\n{'=' * 66}")
    from src.workbench import analyze
    await asyncio.to_thread(analyze, selected_dataset.get(), "overview")
    start = time.perf_counter()
    final_state = await app.ainvoke(initial_state(question))
    final_state["elapsed_seconds"] = time.perf_counter() - start
    for line in final_state["trace"]:
        print("  " + line)
    print(f"\n最终回答（{final_state['verdict']}，{final_state['elapsed_seconds']:.2f}s）："
          f"\n{final_state['final']}")
    return final_state


def run(question: str, dataset: str | None = None) -> State:
    """同步入口，保留 PyCharm 直接运行的使用方式。"""
    token = selected_dataset.set(dataset or DATASET.spec.id)
    try:
        return asyncio.run(arun(question))
    finally:
        selected_dataset.reset(token)


async def benchmark_parallel() -> dict:
    """同一 mining+rag 扇出分别串行/并行执行，测量专家取证阶段墙钟时间。"""
    state = initial_state("给我一份用户偏好模式简报，并说明挖掘方法。")
    start = time.perf_counter()
    await mining_agent(state)
    await rag_agent(state)
    sequential = time.perf_counter() - start

    start = time.perf_counter()
    await asyncio.gather(mining_agent(state), rag_agent(state))
    parallel = time.perf_counter() - start
    result = {
        "branches": ["mining", "rag"],
        "sequential_seconds": round(sequential, 3),
        "parallel_seconds": round(parallel, 3),
        "speedup": round(sequential / parallel, 3) if parallel else None,
        "time_reduction_pct": round((sequential - parallel) / sequential * 100, 1)
        if sequential else None,
    }
    print("\n=== 物理并行对照（mining + rag 专家取证）===")
    print(f"串行 {sequential:.2f}s → 并行 {parallel:.2f}s | "
          f"加速比 {result['speedup']:.2f}x | 耗时下降 {result['time_reduction_pct']:.1f}%")
    with (OUT / "parallel_benchmark.json").open("w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    return result


async def main():
    print(app.get_graph().draw_ascii())
    print(f"RAG 检索后端：{kb.mode} | 知识文档：{len(kb.ids)} 条")
    await benchmark_parallel()
    questions = [
        "评分超过 4.0 且至少有 100 人评价的电影有哪些？",
        "用户分群的结果怎么样？喜欢科幻片的人还喜欢什么类型？",
        "为什么 K-Means 选 K=2？PCA 为什么不参与聚类训练？",
        "给我一份关于 MovieLens 用户偏好模式的简报，并说明挖掘方法。",
    ]
    states = [await arun(q) for q in questions]
    log_path = OUT / "run_log.txt"
    with log_path.open("w", encoding="utf-8") as f:
        for s in states:
            f.write(f"问：{s['question']}\n")
            f.write("\n".join(s["trace"]) + f"\n最终回答（{s['verdict']}）：\n{s['final']}\n"
                    + (f"内部草稿（仅诊断）：\n{s['draft']}\n" if s["verdict"] == "FAIL" else "")
                    + f"耗时：{s['elapsed_seconds']:.3f}s | 硬校验：{s['hard_check']}\n\n")
    print(f"\n运行日志已保存：{log_path}")


if __name__ == "__main__":
    asyncio.run(main())
