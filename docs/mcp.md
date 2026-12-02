# MCP 使用指南

`haoliang-mcp` 通过 stdio 提供术语召回、审稿和账本维护工具。Codex 的连接配置和提示词模板见 [README](../README.md#连接-codex)。

## 启动与权限

```bash
uv pip install -e ".[mcp]"
haoliang-mcp --store var/reader
```

`--store` 指定术语账本目录，`--glossary-root` 指定项目词表目录，默认是 `var/glossary`。可用 `--config` 加载独立的 `config/reader.json`。MCP 默认以只读模式运行。在启动参数中加 `--allow-write` 可以维护账本。客户端配置了 `enabled_tools` 时，还需放行对应工具。

| 用途 | 工具 |
| --- | --- |
| 查询本题或一个领域 | `haoliang_brief`、`haoliang_domain_profile` |
| 检查草稿、补充释义 | `haoliang_annotate`、`haoliang_revise` |
| 保存观察、创建候选 | `haoliang_observe`、`haoliang_propose` |
| 查看或处理待确认项 | `haoliang_pending_list`、`haoliang_pending_resolve` |
| 管理项目词表 | `haoliang_glossary_list`、`haoliang_glossary_add` |

`observe` 记录领域词的用户证据，`propose` 创建没有证据的候选卡。已在项目词表里的词应在词表中维护。`pending_resolve` 写入 `known` 或 `unknown` 时要求用户明确自评，并传入 `confirmed_by="user"`。`archive` 将卡片归档。确认正式卡片使用 CLI `haoliang confirm`。

## 查询及记录证据

传给 `haoliang_brief` 的 `query` 宜包含原问题里的术语、对象和操作，领域已知时一并传入。同名词按领域消歧，查询没有匹配时，根据本轮对话判断从哪里讲起。

每张返回的卡包含全部 `evidence`，顺序与本地账本一致。每条证据带 `kind`、`weight`、`time` 和已有的 `quote`、`source`、`context`。`max_terms` 限制返回的卡片数。没有证据的卡返回空数组。CLI `haoliang slice` 也展示查询命中卡的证据。

`context` 是可选的场景补充。原话里的「这一组」等指代需要还原时，记录当时可从对话核对的任务、对象或操作。例如，某次发布先向少量请求开放，用户纠正了全量上线的顺序。可以用下列合成示例试写。

```bash
haoliang observe 灰度发布 --kind corrected --domain deployment \
  --quote '先让这一组请求走新版。' --source demo:rollout \
  --context '发布计划先让 5% 的请求走新版，再逐步扩大范围。' \
  --store var/reader-demo
```

MCP 对应 `haoliang_observe` 的 `context` 参数。带场景时，`quote` 和 `source` 必须非空。同卡中行为类型、来源和引文完全相同的观察只计一次，再提交可以为已有证据补上缺失的场景，原权重和观察时间照旧。

## 审稿和改稿

`haoliang_annotate` 默认将账本证据支持的解释缺口列为 `undefined`。缺卡或卡上没有观察证据的候选列为 `undecided`，每项包含 `term`、所在的 `sentence` 和 `defined_later`。`defined_later=true` 表示释义只在后文出现。默认的候选检查在本地运行。

当前助手结合本轮问题和草稿，从 `undecided` 里选出需要解释的词，用同一份草稿、同样的 `domain` 和 `project` 调用 `haoliang_revise`。例如，草稿同时提到 C1 和 C2，而这次只需要说明 C1，可以传 `selected_terms=["C1"]`。

`selected_terms` 用列表顺序表示优先级。改稿预算先分配给账本支持的缺口，余量再用于已选候选。传入空数组 `[]` 时只处理账本支持的缺口。改稿时会重新核对候选，若草稿或账本更新导致选择失效，重新审阅后提交。选择用于当次改稿。

```bash
haoliang annotate --file draft.md --domain jvm --defer-unseen --json
haoliang revise --file draft.md --domain jvm --selected-terms C1
```

### 现有脚本的兼容性

- MCP 的 `haoliang_annotate(defer_unseen=false)` 返回原来的本地解释清单。CLI 的常规 `haoliang annotate` 沿用原策略，通过 `--defer-unseen` 启用候选单列。
- MCP 的 `haoliang_revise` 省略 `selected_terms` 时沿用原来的独立改稿策略。CLI 省略 `--selected-terms` 的效果相同。参数出现但没有词时相当于传入空列表。
- `judge=true` 启用外部术语判定。写模式中，此时 `record_reviews` 和 `record_local_terms` 默认开启，只读外部判定请显式传两个 `false`。显式请求记录且省略 `defer_unseen` 的调用也沿用原路径。候选单列和显式选择模式要求关闭外部判定及写回。
- 旧卡可以继续读取。敏感卡默认从工具的读写范围排除。领域画像的 `max_terms` 也限制建议引用的词数，`counts` 保留该领域的总数。

## 外部模型与兼容性

外部术语判定和实际改稿需要安装 `haoliang[openai]`，两者会将草稿发往配置的端点。默认配置使用 DeepSeek 官方接口，启动进程需要从环境获得 `DEEPSEEK_API_KEY`。端点、模型和凭据环境变量名可分别在 `config/reader.json` 的 `jargon` 与 `revision` 中指定。

在 Codex 的 `[mcp_servers.haoliang]` 配置中加入 `env_vars = ["DEEPSEEK_API_KEY"]`，即可把启动环境中已有的密钥传给改稿工具。若使用了 `enabled_tools` 白名单，试用选词改稿时需同时列出 `haoliang_annotate` 和 `haoliang_revise`。

使用 `api.deepseek.com` 时，默认的 `deepseek-flash` 显式关闭思考。旧配置中的 `deepseek-chat` 和 `deepseek-reasoner` 会转用 `deepseek-flash`，分别保留关闭和开启思考的行为。自定义端点继续使用配置中的模型名。[DeepSeek 思考模式](https://api-docs.deepseek.com/guides/thinking_mode/)

外部术语判定失败时，`annotate` 保留本地结果并在 `judge.error` 中给出错误。`revise` 的 `judge_error` 会反映同一种回退。

## 调用日志

`--store` 目录中的 `mcp-activity.jsonl` 记录服务启动、调用工具、耗时、结果和数量。术语判定失败后成功退回本地检查会记录 `judge_fallback=true`。日志保留诊断字段，查询、草稿与证据原文留在原有数据路径。
