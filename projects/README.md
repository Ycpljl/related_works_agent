# Research Projects

这个目录用于存放按 topic 隔离的 related-work project。

创建 project：

```bash
rw init "<topic>"
```

标准结构：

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

`project.yaml` 和 `queries.yaml` 是需要人工维护的项目配置文件。`raw/`、`merged/`、`enriched/`、`exports/` 和 `metadata_cache.sqlite` 是 workflow 生成物，已经被根目录 `.gitignore` 排除。

`project.yaml` 可以保存 Step 6 的 LLM 默认配置，但 API key 值应放在环境变量中：

```yaml
llm:
  provider: openai-compatible
  model: gpt-4.1-mini
  base_url: https://api.openai.com/v1
  api_key_env: OPENAI_API_KEY
```

示例 `queries.yaml`：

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
```

典型 workflow：

```bash
rw search --project "<topic>"
rw merge --project "<topic>"
rw enrich --project "<topic>" --contact_email you@example.com
rw re-enrich --project "<topic>" --contact_email you@example.com
rw rank --project "<topic>" --question "your research question" --update-enriched
rw export --project "<topic>"
rw qa --project "<topic>"
```
