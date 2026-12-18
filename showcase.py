"""本机多数据集分析工作台。用项目 Python 运行本文件，再访问控制台地址。"""
import csv
import re
import traceback
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit
from src.workbench_ui import workspace, registry, TASKS, table

ROOT = Path(__file__).resolve().parent
HOST = "127.0.0.1"
PORT = 8765
MODES = {"single": "单智能体", "multi_serial": "多智能体串行", "multi_parallel": "多智能体并行"}


def h(value):
    return escape(str(value), quote=True)


def replay(index, suite="r06", outcome="all", dataset="movielens"):
    suites = {"r06":"w7_repeat_r06/repeat_results.csv", "repeat":"w7_repeat/repeat_results.csv", "full":"w7/experiment_results.csv"}
    with (ROOT / "outputs" / suites[suite]).open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if outcome not in {"all", "pass", "fail"}:
        raise ValueError("未知实验筛选条件")
    import pandas as pd
    frame = pd.DataFrame(rows).assign(通过=lambda x: x.overall_pass.eq("True"),
                                      秒=lambda x: x.elapsed_seconds.astype(float))
    summary = frame.groupby("mode").agg(运行数=("通过","size"), 通过率=("通过","mean"),
                                      耗时中位秒=("秒","median")).rename(index=MODES)
    summary["通过率"] = summary["通过率"].map(lambda n: f"{n:.1%}")
    selector = '<p class="cap">历史基准 · MovieLens ml-latest-small</p><nav class="tasks">' + "".join(
        f'<a href="/experiments?dataset={h(dataset)}&amp;suite={key}">{name}</a>'
        for key,name in [("full","全量对照"),("repeat","重复实验"),("r06","R06 专项")]) + "</nav>"
    selector += table(summary.round(2).rename_axis("模式").reset_index())
    visible = [i for i,r in enumerate(rows) if outcome=="all" or (r["overall_pass"]=="True")==(outcome=="pass")]
    if index is None:
        index = visible[0] if visible else None
    filters = "".join(f'<a href="/experiments?dataset={h(dataset)}&amp;suite={suite}&amp;outcome={key}">{label}</a>'
                      for key,label in [("all","所有记录"),("pass","通过"),("fail","未通过")])
    selector += f'<nav class="tasks">{filters}</nav>'
    if index is None:
        return selector + "<p>该条件下没有实验记录。</p>"
    if index not in visible:
        raise ValueError("未知回放记录")
    row = rows[index]
    options = "".join(f'<option value="{i}" {"selected" if i==index else ""}>{h(rows[i]["case_id"])} · {h(MODES[rows[i]["mode"]])} · 第 {h(rows[i].get("repeat",1))} 轮</option>' for i in visible)
    selector += f'<form action="/experiments"><input type="hidden" name="dataset" value="{h(dataset)}"><input type="hidden" name="suite" value="{suite}"><input type="hidden" name="outcome" value="{outcome}"><label for="record">实验记录</label><select name="record" id="record">{options}</select> <button>查看记录</button></form>'
    passed = row["overall_pass"] == "True"
    body = f'<h2>{h(row["question"])}</h2>' + status(row["hard_check"], row["judge_verdict"], row["elapsed_seconds"])
    body += f'<h3>历史回答</h3><pre>{h(row["answer"]) if passed else "本轮未通过，已隐藏候选回答。"}</pre>'
    body += f'<details><summary>查看评审依据</summary><p>成功调用的专家　{h(row["successful_routes"])}</p><p>{h(row["judge_comments"])}</p><small>来源　{h(suites[suite])}</small></details>'
    return selector + body


def status(hard, verdict, seconds):
    return (f'<dl><div><dt>数字核验</dt><dd>{h(hard)}</dd></div><div><dt>审查结果</dt><dd>{h(verdict)}</dd></div>'
            f'<div><dt>执行耗时</dt><dd>{float(seconds):.2f} s</dd></div></dl>')


def live(question, dataset):
    from src.workbench import analyze
    local_tasks = {
        "数据概览":"overview", "评分排行":"ranking", "用户分组":"clusters",
        "行为分组":"clusters", "标签关联":"rules",
    }
    task = local_tasks.get(question.strip("？?。 "))
    if task:
        return f'<h2>{h(question)}</h2><p>本地分析 · {h(registry()[dataset].name)}</p>' + table(analyze(dataset, task))
    from multi_agent import run
    try:
        state = run(question, dataset)
    except Exception as error:
        import openai
        if isinstance(error, KeyError) and error.args == ("DEEPSEEK_API_KEY",):
            message = "模型密钥未配置。请设置 DEEPSEEK_API_KEY 后重新启动工作台。"
        elif isinstance(error, openai.APIError):
            message = f"模型服务请求失败（{type(error).__name__}）。"
        else:
            traceback.print_exc()
            message = f"分析执行失败（{type(error).__name__}）。"
        alternatives = "".join(f'<a href="/?dataset={h(dataset)}&amp;task={key}">{name}</a>' for key,name in TASKS.items() if key == "overview" or registry()[dataset].capabilities.get({"ranking":"rating_query","rules":"tag_rules","clusters":"user_clustering"}.get(key)))
        return f'<h2>{h(question)}</h2><p role="alert">{message}</p><nav class="tasks" aria-label="可用本地分析">{alternatives}</nav>'
    hard = "PASS" if state["hard_check"] == "PASS" else "FAIL"
    review = state["verdict"]
    if state.get("direct_sql") and review == "PASS":
        hard, review = "原始数据", "数据库直查"
    body = f'<h2>{h(question)}</h2>' + status(hard, review, state["elapsed_seconds"])
    body += f'<h3>最终回答</h3><pre>{h(state["final"])}</pre>'
    if state["verdict"] == "FAIL" and state["hard_check"].startswith("FAIL:"):
        reason = state.get("block_reason", "")
        if "无证据数字" in reason:
            body += "<p>核验详情：草稿包含原始查询或文档未提供的数值。</p>"
        elif "错配" in reason:
            body += "<p>核验详情：有数值与对应对象或指标不一致。</p>"
    body += "<h3>工具取证记录</h3>"
    body += '<p>执行路径　' + h(" → ".join(["数据路由", " / ".join(state["routes"]), review])) + '</p>'
    stages = {"direct_answer":"数据库直查", "planner":"路由", "sql_agent":"SQL 取证",
              "mining_agent":"数据挖掘", "rag_agent":"知识检索", "synthesizer":"综合回答", "critic":"审查"}
    timings = sorted(state["timings"], key=lambda item: item["start"])
    body += '<ol class="timeline">' + "".join(
        f'<li>{stages[t["stage"]]} · {t["seconds"]:.2f} s</li>' for t in timings) + '</ol>'
    body += f'<p>修订次数　{h(state["revision_count"])} · 核验　{h(hard)}</p>'
    for record in state["tool_records"]:
        evidence = record["text"] if record["status"] in {"success", "empty"} else "未取得有效证据"
        label = {"success": "取证成功", "empty": "查询完成，结果为空", "error": "取证失败"}
        sql = record.get("args",{}).get("sql","")
        facts = "\n".join(f"{f['subject']} · {f['metric']} = {f['display']}" for f in record.get("facts", []))
        body += f'<details><summary>{h(record["tool_name"])} · {h(label.get(record["status"], record["status"]))}</summary><pre>{h(sql)}</pre><pre>{h(evidence)}</pre><pre>{h(facts)}</pre></details>'
    return body


def page(content, path, dataset):
    layout = (ROOT / "showcase.html").read_text(encoding="utf-8")
    titles = {"/":"数据分析工作台", "/ask":"数据问答", "/experiments":"实验对比"}
    nav = "".join(f'<a href="{url}?dataset={h(dataset)}" ' +
                  ('aria-current="page"' if path==url else '') + f'>{label}</a>'
                  for url,label in titles.items())
    return (layout.replace("{{nav}}", nav).replace("{{title}}", titles.get(path, "数据研究室"))
            .replace("{{content}}", content)).encode("utf-8")


FORM = """<form method="post" action="/ask" onsubmit="this.querySelector('button').disabled=true;this.querySelector('button').textContent='分析中…'">
<label for="question">向当前数据集提问</label><textarea id="question" name="question" required maxlength="1200" placeholder="例如：数据集的基本特征"></textarea>
<button>提交分析 ↗</button><small> 使用项目配置的模型服务</small></form>"""


class Handler(BaseHTTPRequestHandler):
    def show(self, content, online=False, code=200):
        data = page(content, urlsplit(self.path).path, getattr(self, "dataset", "movielens"))
        self.send_response(code)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        url = urlsplit(self.path)
        if url.path == "/health":
            body = b"multi-agent-search/workbench-v2"
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if url.path not in {"/","/ask","/experiments"}:
            return self.send_error(404)
        try:
            args = parse_qs(url.query)
            dataset = args.get("dataset",["movielens"])[0]
            if dataset not in registry():
                raise ValueError("未知数据集")
            self.dataset = dataset
            if url.path == "/ask":
                return self.show(question_form(dataset), True)
            if url.path == "/experiments" or "record" in args:
                return self.show(replay(int(args["record"][0]) if "record" in args else None, args.get("suite",["r06"])[0], args.get("outcome",["all"])[0], dataset))
            self.show(workspace(dataset,args.get("task",["overview"])[0]))
        except (ValueError, KeyError, OSError) as error:
            self.show(f"<p>无法读取所选内容：{h(error)}</p>", code=400)

    def do_POST(self):
        if self.path != "/ask":
            return self.send_error(404)
        origin = self.headers.get("Origin", "")
        if origin not in {f"http://{HOST}:{self.server.server_port}", f"http://localhost:{self.server.server_port}"}:
            return self.send_error(403)
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 20000:
                return self.send_error(400)
            fields = parse_qs(self.rfile.read(length).decode())
            dataset = fields.get("dataset",["movielens"])[0]
            if dataset not in registry():
                return self.show("<p>未知数据集</p>", code=400)
            self.dataset = dataset
            form = question_form(dataset)
            question = fields.get("question", [""])[0].strip()
            if not 0 < len(question) <= 1200:
                return self.show(form + "<p>请输入 1 至 1200 个字符。</p>", True, 400)
            self.show(form + '<section id="answer">' + live(question, dataset) + '</section><button id="export">导出本次回答</button>', True)
        except Exception:
            traceback.print_exc()
            self.show("<p role='alert'>工作台处理请求失败，请查看服务日志。</p>", True, 503)


def question_form(dataset):
    spec = registry()[dataset]
    history = '<details><summary>本次会话提问历史</summary><ul id="history"></ul></details>'
    return history + FORM.replace('<label for="question">向当前数据集提问', f'<input type="hidden" name="dataset" value="{h(dataset)}"><label for="question">向 {h(spec.name)} 提问')


if __name__ == "__main__":
    print(f"http://{HOST}:{PORT}", flush=True)
    ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()
