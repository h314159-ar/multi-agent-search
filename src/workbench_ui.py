"""HTML views shared by local requests. Escape all dataset and query values."""
from html import escape
from urllib.parse import urlencode

from src.workbench import analyze, registry

TASKS = {"overview":"数据概览","ranking":"评分排行","clusters":"行为分组","rules":"标签关联"}


def table(frame):
    if frame.empty:
        return "<p>当前数据和阈值下没有匹配结果。</p>"
    return '<div class="scroll">' + frame.to_html(index=False,border=0,escape=True) + '</div>'


def workspace(dataset, task):
    spec = registry()[dataset]
    capabilities = {"clusters": "user_clustering", "rules": "tag_rules", "ranking": "rating_query"}
    available = [k for k in TASKS if k == "overview" or spec.capabilities.get(capabilities[k])]
    options = "".join(f'<option value="{escape(key)}" {"selected" if key==dataset else ""}>{escape(s.name)}</option>'
                      for key,s in registry().items())
    selector = f'<form method="get"><label for="dataset">当前数据集</label><select name="dataset" id="dataset">{options}</select> <button>切换数据集</button></form>'
    links = "".join(f'<a class="task" href="/?{urlencode(dict(dataset=dataset,task=k))}" aria-current="{str(k==task).lower()}">{v}</a>'
                    for k,v in TASKS.items() if k in available)
    if task not in available:
        raise ValueError("当前数据集未启用这项分析")
    frame = analyze(dataset,task)
    meta = f'<small>来源　{escape(spec.name)}　/　版本 {escape(spec.version)}</small>'
    meta += "<p class=cap>可用分析　" + " · ".join(TASKS[k] for k in available) + "</p>"
    if task == "overview":
        result = '<div class="metrics">' + "".join(f'<section><small>{escape(k)}</small><strong>{v:,.12g}</strong></section>' for k,v in frame.iloc[0].items()) + '</div>'
        distribution = analyze(dataset, "distribution")
        if not distribution.empty:
            peak = distribution["数量"].max()
            result += '<h3>评分分布</h3><div class="distribution">' + "".join(
                f'<div><span>{rating:g} 分</span><meter aria-label="{rating:g} 分的评分数" '
                f'min="0" max="{peak}" value="{count}"></meter><b>{count:,}</b></div>'
                for rating, count in distribution.itertuples(index=False, name=None)) + '</div>'
    else:
        result = table(frame)
    notes = {"ranking":"按原始平均分排序，同分优先显示评价人数多的条目，最多展示 15 条。",
             "clusters":"工作台按用户评价数和平均分标准化，固定分成两组，用于行为对照。",
             "rules":"使用评分量程上四分之一的记录，取每位用户最常出现的三个标签。规则按提升度排序。"}
    if task=="clusters":
        largest=max(frame["用户数"])
        result += "".join(f'<p>分组 {int(r["分组"])}　<meter min="0" max="{largest}" value="{r["用户数"]}"></meter>　{int(r["用户数"])} 人</p>' for _,r in frame.iterrows())
    if task == "rules" and not frame.empty:
        maximum = max(float(frame["提升度"].max()), 1.0)
        result += "<div class=\"bars\">" + "".join(
            f'<div><span>{escape(str(row["前项"]))} → {escape(str(row["后项"]))}</span>'
            f'<meter min="0" max="{maximum}" value="{float(row["提升度"])}"></meter>'
            f'<b>{float(row["提升度"]):.2f}</b></div>'
            for _, row in frame.head(8).iterrows()) + "</div>"
    return selector + f'<nav class="tasks">{links}</nav><h2>{TASKS[task]}</h2>'+meta+result+f'<p>{notes.get(task,"")}</p>'+f'<a href="/ask?dataset={escape(dataset)}">向这个数据集提问 →</a>'
