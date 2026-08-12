# Related Works Agent

Related Works Agent 是一个可复现的文献调研命令行工具。它把一次 related works 调研拆成稳定的 workflow：搜索候选论文、合并去重、补充元数据、重试补全、用大模型判断相关性、导出写作材料，最后生成 QA 报告。

当前 1.0 workflow：

```text
Step 1  init       创建独立 project 工作区
Step 2  search     从 Semantic Scholar、OpenAlex、Crossref、arXiv 搜索候选论文
Step 2b manual-search 从 Chrome/Netscape 书签导入手动搜索补充结果
Step 3  merge      合并 raw CSV 并做多级去重
Step 4  enrich     补充摘要、PDF URL、DOI、作者、年份等元数据
Step 5  re-enrich  对不完整论文再次补全
Step 6  rank       用 LLM 判断论文和研究主题的相关性
Step 7  export     导出 Markdown、BibTeX、literature matrix
Step 8  qa         生成项目质量检查和可追溯性报告
```

其中 Step 1-5、Step 7、Step 8 都是普通程序执行。Step 6 会调用 OpenAI-compatible LLM 接口。Step 4/5 也支持 LLM 网页抽取兜底，但默认关闭。

## 项目结构

```text
related_works_agent/
├── README.md
├── pyproject.toml
├── requirements.txt
├── .gitignore
├── projects/
│   └── README.md
├── src/
│   └── related_works_agent/
│       ├── cli.py
│       ├── init_project.py
│       ├── project.py
│       ├── queries.py
│       ├── search.py
│       ├── search_providers.py
│       ├── merge.py
│       ├── identifiers.py
│       ├── enrich_papers.py
│       ├── structured_sources.py
│       ├── cache.py
│       ├── re_enrich.py
│       ├── ranking.py
│       ├── export.py
│       ├── qa.py
│       └── records.py
└── tests/
```

统一入口是 `rw` CLI。根目录旧脚本 wrapper 已经删除，避免混用两套入口。

## 安装

要求 Python 3.10 或更高版本。

如果使用已有 conda 环境：

```bash
conda activate related_works_agent
pip install -e .
```

如果从新环境开始：

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

只有显式使用 `rw enrich --use-llm` 或 `rw re-enrich --use-llm` 时，才需要安装 Playwright 浏览器：

```bash
playwright install
```

## 环境依赖

运行依赖写在 `requirements.txt` 和 `pyproject.toml` 中：

```text
crawl4ai
tqdm
pydantic
pyyaml
```

说明：

- `pyyaml` 用于读取 `queries.yaml` 和可选的 `project.yaml` 默认配置。
- `tqdm` 用于 Step 4/5 的进度显示。
- `pydantic` 和 `crawl4ai` 只用于 Step 4/5 的可选 LLM 网页抽取兜底。
- SQLite、CSV、JSON、Step 6 的 OpenAI-compatible HTTP 请求都使用 Python 标准库。

## API Key 与环境变量

可选的 Semantic Scholar API key：

```bash
export SEMANTIC_SCHOLAR_API_KEY=...
```

Step 6 LLM ranking 默认读取：

```bash
export OPENAI_API_KEY=...
```

使用其他 OpenAI-compatible provider，例如 DeepSeek：

```bash
export DEEPSEEK_API_KEY=...
rw rank --project "market regime switch" \
  --question "market regime switch" \
  --llm-provider deepseek \
  --llm-model deepseek-chat \
  --llm-base-url https://api.deepseek.com/v1 \
  --llm-api-key-env DEEPSEEK_API_KEY
```

不要把 API key 写进 `project.yaml` 或 `queries.yaml`。

## Project 工作区

每个研究主题对应一个独立 project：

```text
projects/<topic-slug>/
├── project.yaml
├── queries.yaml
├── raw/
├── merged/
├── enriched/
├── exports/
└── metadata_cache.sqlite
```

`project.yaml` 保存 topic 级元数据：

```yaml
topic: "market regime switch"
slug: "market-regime-switch"
description: ""
owner: ""
created_at: "2026-07-22T00:00:00+00:00"
```

也可以保存 Step 6 的 LLM 默认配置，但不保存 API key 值：

```yaml
llm:
  provider: openai-compatible
  model: gpt-4.1-mini
  base_url: https://api.openai.com/v1
  api_key_env: OPENAI_API_KEY
```

`queries.yaml` 是每个 project 自己的搜索配置：

```yaml
defaults:
  max_results: 200
  providers:
    - semantic_scholar
    - openalex
    - crossref
    - arxiv

queries:
  - id: market-regime-switch
    query: "market regime switch"

  - id: market-regime-switch-finance
    query: "\"market regime switching\" financial markets"
    max_results: 200

  - id: disabled-example
    query: "old exploratory query"
    enabled: false
```

一次 `rw search --project "<topic>"` 会执行该 project 中所有 `enabled` 的 query。

## Complete Workflow Example

```bash
# Step 1: 创建 topic 工作区
rw init "market regime switch"

# Step 2: 编辑 projects/market-regime-switch/queries.yaml 后执行搜索
rw search --project "market regime switch"

# Step 2b: 可选，从 Chrome/Netscape 书签导入手动搜索补充结果
rw manual-search --project "market regime switch" \
  --bookmarks bookmarks.html \
  --folder "manual search folder"

# Step 3: 合并并去重 raw 搜索结果
rw merge --project "market regime switch"

# Step 4: 从结构化来源补充元数据
rw enrich --project "market regime switch" --contact_email you@example.com

# Step 5: 对不完整记录再次补全
rw re-enrich --project "market regime switch" --contact_email you@example.com

# Step 6: 用 LLM 判断相关性
export OPENAI_API_KEY=...
rw rank --project "market regime switch" \
  --question "papers about market regime switching models for financial-market state detection" \
  --update-enriched

# Step 7: 导出写作材料
rw export --project "market regime switch"

# Step 8: 生成 QA 报告
rw qa --project "market regime switch"
```

典型输出：

```text
projects/market-regime-switch/raw/<query-id>-<search_time>.csv
projects/market-regime-switch/raw/search_run_<search_time>.json
projects/market-regime-switch/merged/related_works_candidates.csv
projects/market-regime-switch/merged/merge_run_<merge_time>.json
projects/market-regime-switch/enriched/related_works_enriched.csv
projects/market-regime-switch/enriched/enrich_run_<enrich_time>.json
projects/market-regime-switch/enriched/re_enrich_run_<re_enrich_time>.json
projects/market-regime-switch/exports/relevance_ranking.csv
projects/market-regime-switch/exports/llm_rank_run_<rank_time>.jsonl
projects/market-regime-switch/exports/rank_run_<rank_time>.json
projects/market-regime-switch/exports/related_works.md
projects/market-regime-switch/exports/references.bib
projects/market-regime-switch/exports/literature_matrix.csv
projects/market-regime-switch/exports/project_report.md
```

## Step 1: 初始化 Project

创建标准目录结构和默认配置文件。

```bash
rw init "market regime switch"
rw init /absolute/path/to/custom-project
```

参数：

- `project`：topic 名称、slug，或者显式路径。

生成：

- `project.yaml`
- `queries.yaml`
- `raw/`
- `merged/`
- `enriched/`
- `exports/`

重复执行 `rw init` 会补齐缺失目录，但不会覆盖已有配置文件。

## Step 2: 搜索论文

从结构化学术来源搜索候选论文，并保存 raw evidence CSV。

```bash
rw search --project "market regime switch"
rw search --project "market regime switch" --dry-run
rw search --project "market regime switch" --keyword "market regime switch" --query-id market-regime-switch
rw search --project "market regime switch" --keyword "market regime switch" --query-id market-regime-switch --max-results 200
rw search --project "market regime switch" --providers semantic_scholar,openalex
rw search --project "market regime switch" --allow-partial
```

参数：

- `--project`：project 名称或路径，输出到 `raw/`。
- `--queries-file`：显式指定 YAML query 文件，默认使用 project 的 `queries.yaml`。
- `--keyword`：一次性搜索 query。
- `--query-id`：一次性 query 的文件安全 id，默认 `one-off-query`。
- `--max-results`：一次性 query 的目标数量，默认 `200`。
- `--providers`：逗号分隔 provider 列表，支持 `semantic_scholar`、`openalex`、`crossref`、`arxiv`。
- `--semantic-scholar-api-key`：可选 Semantic Scholar key，默认读取 `SEMANTIC_SCHOLAR_API_KEY`。
- `--contact-email`：可选联系邮箱，用于 OpenAlex/Crossref 请求。
- `--timeout`：provider 请求超时时间，默认 `20` 秒。
- `--output_dir`：不使用 `--project` 时的输出目录。
- `--dry-run`：只打印执行计划，不请求外部 provider，不写 CSV。
- `--allow-partial`：即使少于 `max_results`，也写标准 raw CSV。

输出：

- `raw/<query-id>-<search_time>.csv`
- `raw/search_run_<search_time>.json`

raw CSV 会保留搜索证据字段，例如 `query_id`、`query`、`provider`、`provider_rank`、`provider_id`、各类 identifier、`title`、`link`、`publisher`、`snippet`、`cited_by_count`、`searched_at`。

默认情况下，`max_results` 是硬目标。如果所有 provider 也无法返回足够唯一结果，Step 2 会写 `.partial.csv` 并在 manifest 中记录 shortfall。

## Step 2b: 手动搜索补充

从 Chrome/Netscape bookmarks HTML 中导入某个书签文件夹的链接，作为 Step 2 raw evidence 的补充。该步骤不请求外部 provider，只把手动收集到的论文链接转换成和 `rw search` 相同 schema 的 raw CSV，后续由 `rw merge`、`rw enrich` 等步骤继续处理。

```bash
rw manual-search --project "market regime switch" \
  --bookmarks bookmarks.html \
  --folder "manual search folder"

rw manual-search --project "market regime switch" \
  --bookmarks bookmarks.html \
  --folder "Bookmarks Bar/gnn+stock" \
  --query-id manual-gnn-stock
```

参数：

- `--project`：project 名称或路径，输出到 `raw/`。
- `--bookmarks`：Chrome/Netscape bookmarks HTML 导出文件。
- `--folder`：要导入的书签文件夹名；也支持 slash path，例如 `Bookmarks Bar/gnn+stock`。
- `--query-id`：可选 raw search query id，默认 `manual-<folder-slug>`。
- `--query`：可选 query 标签，默认 `manual bookmark folder: <folder>`。
- `--provider`：可选 provider 标签，默认 `manual_google_scholar`。
- `--result-source`：可选来源标签，默认 `manual_bookmark`。
- `--output-dir`：不使用 `--project` 时的输出目录。

输出：

- `raw/<query-id>-<search_time>.csv`
- `raw/manual_search_run_<search_time>.json`

导入时会跳过 Google 搜索页、Google Scholar 搜索页、verification/captcha 页面和重复 URL。保留下来的链接会写入 `title`、`link`、`provider`、`position`、`searched_at` 等 raw 字段，DOI、arXiv ID、作者、年份、摘要等字段留给 Step 4 补充。

## Step 3: 合并与去重

合并 Step 2 和可选 Step 2b 的 raw CSV，并去掉重复论文。

```bash
rw merge --project "market regime switch"
rw merge --directory projects/market-regime-switch/raw --output /tmp/related_works_candidates.csv
```

参数：

- `--project`：读取 project `raw/`，写入 `merged/related_works_candidates.csv`。
- `--directory`：raw CSV 目录，不使用 `--project` 时必填。
- `--output`：自定义输出 CSV 路径。
- `--manifest-output`：自定义 merge manifest 路径。

输出：

- `merged/related_works_candidates.csv`
- `merged/merge_run_<merge_time>.json`

去重依据包括 DOI、arXiv ID、Semantic Scholar ID、OpenAlex ID、normalized title、URL hash。Step 3 也会记录 source query、source provider、source position、raw file 和 duplicate count。

## Step 4: 补充论文元数据

从 arXiv、Crossref、OpenAlex、Semantic Scholar 补充摘要、PDF URL、identifier、作者和年份。默认不需要 LLM API key。

```bash
rw enrich --project "market regime switch" --contact_email you@example.com
rw enrich --project "market regime switch" --limit 20 --contact_email you@example.com
rw enrich --project "market regime switch" --refresh-cache --contact_email you@example.com
rw enrich --project "market regime switch" --no-cache --contact_email you@example.com
```

可选 LLM 网页抽取兜底：

```bash
rw enrich --project "market regime switch" \
  --use-llm \
  --llm_provider_model "deepseek/deepseek-chat" \
  --llm_api_key "$DEEPSEEK_API_KEY" \
  --llm_base_url "https://api.deepseek.com"
```

参数：

- `--project`：读取 `merged/related_works_candidates.csv`，写入 `enriched/related_works_enriched.csv`。
- `--input`：不使用 `--project` 时的输入 CSV。
- `--output`：不使用 `--project` 时的输出 CSV。
- `--limit`：只处理前 N 行，`0` 表示全部。
- `--no_structured_sources`：禁用 arXiv、Crossref、OpenAlex、Semantic Scholar lookup。
- `--use-llm`：启用可选 LLM 网页抽取兜底。
- `--no_llm`：保持 LLM 兜底关闭。
- `--llm_provider_model`：crawl4ai 兜底使用的 provider/model。
- `--llm_api_key`：LLM 兜底使用的 API key。
- `--llm_base_url`：LLM 兜底使用的 base URL。
- `--contact_email`：结构化 provider 请求的可选邮箱。
- `--semantic-scholar-api-key`：可选 Semantic Scholar key，默认读取 `SEMANTIC_SCHOLAR_API_KEY`。
- `--structured_timeout`：结构化来源请求超时时间，默认 `20` 秒。
- `--cache-db`：SQLite cache 路径，默认 project `metadata_cache.sqlite`。
- `--no-cache`：禁用 SQLite cache。
- `--refresh-cache`：忽略 cache，重新请求外部来源。
- `--manifest-output`：自定义 enrichment manifest 路径。

输出：

- `enriched/related_works_enriched.csv`
- `enriched/enrich_run_<enrich_time>.json`
- `metadata_cache.sqlite`

核心字段包括 `abstract`、`pdf_url`、`doi`、`arxiv_id`、`semantic_scholar_id`、`openalex_id`、`authors`、`year`、`metadata_source`、`enrichment_status`。

## Step 5: 再次补全不完整记录

选择 `enrichment_status` 为 `partial` 或 `failed`，或者 `abstract` / `pdf_url` 缺失的记录，再跑一次补全。

```bash
rw re-enrich --project "market regime switch" --dry-run
rw re-enrich --project "market regime switch" --contact_email you@example.com
rw re-enrich --project "market regime switch" --limit 20 --contact_email you@example.com
rw re-enrich --project "market regime switch" --refresh-cache --contact_email you@example.com
```

参数：

- `--project`：更新 project 的 `enriched/related_works_enriched.csv`。
- `--input`：不使用 `--project` 时的输入 CSV。
- `--limit`：只处理前 N 条不完整记录，`0` 表示全部。
- `--dry-run`：只打印将处理哪些记录，不请求外部来源，不写文件。
- `--no_structured_sources`、`--use-llm`、`--no_llm`、`--llm_provider_model`、`--llm_api_key`、`--llm_base_url`：含义同 Step 4。
- `--contact_email`、`--semantic-scholar-api-key`、`--structured_timeout`：结构化来源选项。
- `--cache-db`、`--no-cache`、`--refresh-cache`：cache 控制。
- `--manifest-output`：自定义 re-enrichment manifest 路径。

输出：

- 更新后的 `enriched/related_works_enriched.csv`
- `enriched/re_enrich_run_<re_enrich_time>.json`

## Step 6: LLM 相关性判断与排序

用大模型逐篇判断论文和你的研究主题是否相关。该步骤使用 OpenAI-compatible Chat Completions 接口。

```bash
export OPENAI_API_KEY=...

rw rank --project "market regime switch" \
  --question "market regime switching models for financial-market state detection" \
  --update-enriched

rw rank --project "market regime switch" --question-file research_question.txt --update-enriched
rw rank --project "market regime switch" --abstract-file target_abstract.txt --update-enriched
rw rank --project "market regime switch" --question "market regime switch" --limit 5
rw rank --project "market regime switch" --question "market regime switch" --dry-run
```

配置优先级：

```text
CLI 参数 > 环境变量 > project.yaml 的 llm 配置 > 内置默认值
```

默认值：

- provider: `openai-compatible`
- model: `gpt-4.1-mini`
- base URL: `https://api.openai.com/v1`
- API key env: `OPENAI_API_KEY`
- temperature: `0`
- max tokens per paper: `800`

参数：

- `--project`：读取 project enriched CSV，输出到 `exports/`。
- `--input`：显式 enriched CSV 路径。
- `--question`：研究问题或 topic 描述。
- `--question-file`：包含研究问题的文件。
- `--abstract-file`：目标论文摘要或 proposal 文件。
- `--output`：ranked CSV 路径。
- `--jsonl-output`：LLM audit JSONL 路径。
- `--manifest-output`：rank manifest 路径。
- `--top`：`relevance_ranking.csv` 只保留前 N 条。
- `--limit`：只 rank 前 N 条，适合 smoke test。
- `--update-enriched`：把 relevance 字段写回 enriched CSV。
- `--dry-run`：只打印计划，不调用 LLM，不写文件。
- `--llm-provider`：provider 标签。
- `--llm-model`：模型名。
- `--llm-base-url`：OpenAI-compatible base URL。
- `--llm-api-key`：API key，日常建议使用环境变量。
- `--llm-api-key-env`：保存 API key 的环境变量名。
- `--temperature`：LLM temperature。
- `--max-tokens`：每篇论文最大输出 token。
- `--timeout`：HTTP 超时时间。

输出：

- `exports/relevance_ranking.csv`
- `exports/llm_rank_run_<rank_time>.jsonl`
- `exports/rank_run_<rank_time>.json`

ranking 字段包括 `relevance_rank`、`relevance_score`、`relevance_label`、`decision`、`confidence`、`relevance_reason`、`matched_aspects`、`missing_information`、`ranking_query`、`ranking_model`。

进度显示：Step 6 会逐篇串行调用 LLM。当在交互式终端运行真实排序时，会在 `stderr` 上显示单行进度条，包含已完成数量、百分比、失败数、速率和预估剩余时间，例如：

```text
Ranking [############------------] 180/371 ( 48.5%) failed=0 0.14 paper/s ETA 22m37s
```

进度条写入 `stderr`，因此重定向 `stdout` 或在测试/管道中运行时不会干扰输出；`--dry-run` 以及被重定向（非 TTY）的场景会自动静默。


## Step 7: 导出写作材料

把 enriched/ranked 数据导出成写作友好的文件。

```bash
rw export --project "market regime switch"
rw export --project "market regime switch" --format markdown
rw export --project "market regime switch" --format bibtex
rw export --project "market regime switch" --format matrix
rw export --input related_works_enriched.csv --format markdown --output related_works.md
```

参数：

- `--project`：读取 project enriched CSV，写入 `exports/`。
- `--input`：显式 enriched CSV 路径。
- `--format`：`all`、`markdown`、`bibtex`、`matrix`，默认 `all`。
- `--output`：单一格式的输出文件，或 `--format all` 时的输出目录。
- `--abstract-chars`：Markdown 表格中摘要最大字符数，默认 `240`。

输出：

- `exports/related_works.md`：Markdown 总表。如果有 Step 6 字段，会显示 rank、decision、score、confidence、relevance reason。
- `exports/references.bib`：纯 BibTeX 引用，不混入相关性判断。
- `exports/literature_matrix.csv`：文献矩阵，包含 ranking 字段和写作整理列：`research_problem`、`method`、`dataset_or_benchmark`、`key_result`、`notes`。

如果存在 relevance 字段，导出时按 `relevance_rank` 排序。

## Step 8: 项目 QA 报告

检查一次 project run 是否完整、可追溯、可用于写作。

```bash
rw qa --project "market regime switch"
rw qa --project "market regime switch" --target-count 200
rw qa --project "market regime switch" --output /tmp/project_report.md
```

参数：

- `--project`：project 名称或路径。
- `--target-count`：目标论文数量，默认 `200`。
- `--output`：自定义报告路径。

输出：

- `exports/project_report.md`

QA 报告检查：

- 必要文件和 manifest 是否存在
- raw、merged、enriched、ranked、matrix 行数是否达标
- abstract、PDF URL、DOI、arXiv ID、Semantic Scholar ID、OpenAlex ID、authors、year 覆盖率
- Step 6 的 decision 和 relevance label 分布
- 平均 confidence、LLM ranking failures、missing_information 非空行数
- Step 2 到 Step 6 的最新 manifest 追踪信息

报告状态为 `PASS`、`PASS WITH WARNINGS` 或 `FAIL`。

## CSV 字段

raw search CSV 主要字段：

```text
query_id, query, provider, provider_rank, provider_id, semantic_scholar_id,
openalex_id, doi, arxiv_id, year, authors, pdf_url, position, title, link,
publisher, snippet, cited_by_count, cited_by_link, result_source, searched_at
```

merged CSV 增加去重和来源追踪字段：

```text
title_normalized, url_hash, dedup_key, dedup_basis, source_query_ids,
source_providers, source_positions, source_raw_files, duplicate_count
```

enriched/ranked CSV 增加：

```text
abstract, pdf_url, metadata_source, enrichment_status,
relevance_rank, relevance_score, relevance_label, decision, confidence,
relevance_reason, matched_aspects, missing_information, ranking_query,
ranking_model
```

缺失值会按场景写为 `N/A` 或空字符串。

## 中间产物与 Git

`.gitignore` 已排除 workflow 生成物：

- `projects/*/raw/`
- `projects/*/merged/`
- `projects/*/enriched/`
- `projects/*/exports/`
- `projects/*/metadata_cache.sqlite`
- 根目录生成的 CSV、Markdown、BibTeX、report 文件
- run manifest、JSONL audit、partial CSV、SQLite cache、Python cache、系统和编辑器文件

这样代码、测试、README、包配置、手工编辑的 project 配置可以进版本管理，而生成的研究产物不会污染仓库。

## 测试

运行完整测试：

```bash
PYTHONPATH=src python -m unittest discover -s tests
```

运行编译检查：

```bash
PYTHONPATH=src python -m compileall src tests
```

测试包含一个完整的离线 Step 1-8 集成测试，使用 200 条 mock 论文，不会真实请求网络，也不会真实调用 LLM。

## 常见问题

- 如果找不到 `rw` 命令，确认已经在当前环境执行 `pip install -e .`。
- 如果 Step 2 结果少于 200 条，建议拆分成多个更聚焦的 query，或启用更多 provider。
- 如果 Step 4/5 慢或遇到 rate limit，保持 cache 开启，然后用 Step 5 继续补全。
- 如果 Step 4/5 的 LLM 兜底提示缺少浏览器，执行 `playwright install`。
- 如果 Step 6 失败，检查 `--llm-base-url`、`--llm-model` 和 `--llm-api-key-env` 对应的环境变量。
- 运行成本较高的步骤前，可以先用 `rw search --dry-run`、`rw re-enrich --dry-run`、`rw rank --dry-run` 检查执行计划。

## 外部服务

不同步骤可能会访问：

- Semantic Scholar
- OpenAlex
- Crossref
- arXiv
- Step 6 使用的 OpenAI-compatible LLM provider
- Step 4/5 在显式 `--use-llm` 时使用的 crawl4ai LLM 网页抽取

请在学术研究和个人工作流场景中使用本项目，并遵守各外部服务的服务条款和速率限制。
