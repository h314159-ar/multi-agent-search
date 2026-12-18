# multi-agent-search
结合deep search pro实战开源项目与本学期课程大数据挖掘自己动手搭建的一个多智能体协同

## 数据集契约

系统现在通过 `configs/datasets/*.json` 注册可分析数据集。适配器要求一张行为表和一张项目表，至少映射用户、项目、评分和项目名称字段，标签关联规则需要额外映射标签字段。

```powershell
.\dsp\Scripts\python.exe build_dataset.py movielens
.\dsp\Scripts\python.exe build_dataset.py books
```

`examples/books/` 是第二套最小验证数据。它验证同一套数据概览、评分排行、用户行为分组和标签关联规则可以跨数据集运行。生产数据放在 `data/`，不提交原始数据和密钥。

## 本地工作台

```powershell
.\dsp\Scripts\python.exe showcase.py
```

打开 `http://127.0.0.1:8765/`，首页可切换数据集、概览、评分排行、行为分组和标签关联规则，问答页显示当前数据集和原始结果。

## 环境自检

```powershell
.\dsp\Scripts\python.exe check_environment.py
.\dsp\Scripts\python.exe -m unittest discover -s tests
```

自检只读取配置、依赖和数据文件，不打印 API 密钥。

## Windows 首次运行与演示

在项目目录用 Python 3.13 执行 `py -3.13 setup_demo.py`。脚本创建或复用 dsp 环境，安装固定版本的直接依赖，缺少 MovieLens 源文件时从 GroupLens 下载并核验两个 CSV 的 SHA-256，然后建库并运行离线验收。已有源文件同样会在建库时校验。之后双击仓库中的 `start_workbench.cmd`。可复制脚本到桌面，默认查找用户 PyCharm 项目目录。

实时综合问答从启动进程的 `DEEPSEEK_API_KEY` 环境变量读取密钥。数据库基础问题、分析工作台和历史实验可离线使用。首次使用语义检索可能需要下载 BGE 权重，加载失败时回到 TF-IDF。

## 数据口径与实验边界

- MovieLens 来自 GroupLens ml-latest-small。图书数据为仓库内合成的 12 名用户、6 本书、42 条评分，仅用于验证数据迁移。
- 替换数据时添加 JSON 配置并建库，数据内容变更应更新版本。当前契约面向带评分的用户行为数据。分类器和 W3/W4 历史挖掘结果只适用于登记版本的 MovieLens。
- 工作台聚类统一使用评价数和均分，固定两组。课程版 MovieLens 聚类使用四个特征并扫描 K。展示时应说明使用的入口和口径。
- 实验页按模式展示已保存的通过率及耗时中位数，筛选失败记录可查看评审意见。它反映对应 CSV 采集时的结果。重新测量需配置模型并单独运行实验脚本。
- 问答页的工具记录与节点计时来自本次请求。数据库直查可保留并列最高的条目，较长结果显示总数和预览数。会话历史保存在当前浏览器标签页中。
