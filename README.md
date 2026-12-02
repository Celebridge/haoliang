# 濠梁 · Haoliang

**让 AI 从你已经懂的地方讲起。**

AI 解释技术问题时总在堆术语，让人觉得它「不说人话」？濠梁记录你对技术术语的掌握程度，让助手在回答前知道哪些概念可以直接用，哪些需要先解释。它开源、本地优先，可以通过模型上下文协议（MCP）接入 Codex。

Haoliang is an open-source, local-first MCP server for personalized technical explanations. It gives AI assistants a knowledge profile across chats, so they can start from what you know and flag undefined jargon.

[看个例子](#濠梁能解决什么问题) · [试一下](#安装与体验) · [接入 Codex](#连接-codex)

当前版本 v0.3.0。完整的证据格式、审稿流程和兼容说明见 [MCP 使用指南](docs/mcp.md)。

## 濠梁能解决什么问题

假设你熟悉垃圾回收（GC），但没学过安全点。你问「为什么 GC 停顿要等线程到达 safepoint？」

- **直接回答示例**　“GC 暂停应用线程前，要等线程到达 safepoint。”
- **参考读者画像的回答示例**　“safepoint（安全点）是线程可以被安全暂停的位置。垃圾回收要暂停线程时，还在运行的线程得先走到这样的位置，所以会有一段等待。”

这个例子里，GC 可以当作已知前提，safepoint 需要先解释。濠梁也能在草稿写完后标出漏讲的术语，供助手按需补一句。掌握度保存在本地账本，开新对话也可以继续用。

## 工作方式

- 每张术语卡保存证据、所属领域和衰减参数，熟悉度在读取时按配置计算。观察证据可附上用户原话和当时的场景。
- 回答前，`haoliang_brief` 返回本题匹配的词条及每张卡的全部证据。领域用于优先匹配同名词的不同含义。
- `annotate` 检查术语在首次正文出现时是否给出解释。MCP 默认另列证据不足的候选，供当前助手根据本次草稿选词。可选的 `revise` 在原文插入术语释义。
- CLI 与 MCP 使用同一个本地 JSONL 账本。MCP 默认开启只读模式。

## 安装与体验

需要 Python 3.10 或更高版本和 `uv`。下面用一个独立的演示账本复现上面的 GC 例子，无需模型 API 密钥。

```bash
git clone https://github.com/Celebridge/haoliang.git
cd haoliang
uv venv
uv pip install -e ".[mcp]"
source .venv/bin/activate

haoliang observe GC --kind explained --domain jvm --store var/reader-demo
haoliang propose safepoint --domain jvm --store var/reader-demo
haoliang slice "为什么 GC 停顿要等线程到达 safepoint？" --domain jvm --store var/reader-demo
```

首次运行，最后一条命令会给出这条建议：

```text
先定义：safepoint；可以直接用：GC
```

演示把 GC 设为「会用」，给 safepoint 建一张还没积累证据的卡。想建立自己的画像，可以用 [Java 后端示例问卷](docs/onboarding/README.md) 起步。卡片格式与默认熟悉度层级见 `schema/term.schema.json` 和 `config/reader.json`。

## 连接 Codex

在 Codex 的 `~/.codex/config.toml` 加入下面的配置，把示例路径替换成克隆目录的绝对路径。重启 Codex，在新对话中输入 `/mcp`，确认 `haoliang` 已连接。 [Codex MCP 配置文档](https://developers.openai.com/codex/mcp)

```toml
[mcp_servers.haoliang]
command = "/path/to/haoliang/.venv/bin/haoliang-mcp"
args = ["--store", "/path/to/haoliang/var/reader-demo"]
enabled_tools = ["haoliang_brief", "haoliang_domain_profile"]
```

在新对话中用下面这句话试一次。看到 `haoliang_brief` 被调用，就可以检查它是否将 GC 和 safepoint 分别归入已知和需解释的词。

> 先用 haoliang_brief 看我对本题术语的掌握程度，再解释为什么 GC 停顿要等线程到达 safepoint。

### Codex 提示词模板

全局使用时，把下面这段复制到 `~/.codex/AGENTS.md`。只在某个项目使用时，复制到该项目根目录的 `AGENTS.md`。它适用于上面的两个读取工具。

```markdown
## 濠梁读者画像

- 我要求查本题的术语熟悉度，或相关术语的熟悉程度会影响解释深度且当前对话没有交代时，答复前用 `haoliang_brief` 查一次，传入当前问题和已知领域。问题里影响词义或解释深度的对象、操作和限制条件也要带上。职业或技术栈本身不足以判断我对具体术语的熟悉程度。查整个领域时用 `haoliang_domain_profile`。
- 按本题和返回证据的适用场景调整解释。即使术语已经熟悉，用户追问的原因或机制仍要讲清。没有匹配项时，依据当前对话作答。未明确要求查画像时，普通改字、翻译或当前信息已足以确定解释深度的任务可以直接处理。
```

**可选的证据写入**

在濠梁 MCP 的 `args` 末尾加入 `"--allow-write"`。如果配置了 `enabled_tools`，保留原有读取工具，并加入 `haoliang_observe`。需要管理候选卡和待确认项时，也在该列表中放行 `haoliang_propose`、`haoliang_pending_list` 和 `haoliang_pending_resolve`。重新连接 MCP 后，将下面几行追加到同一段指令。

```markdown
- 我只要求查画像或明确要求只读时，跳过写入。
- `haoliang_observe` 可用时，如果我在本轮明确询问通用术语的含义，或用自己的话准确使用、解释、应用或纠正它，记录一次新证据。选择相应的 `kind`，带上最短原话 `quote` 和来源 `source`。能取得会话 ID 时用 `codex:<会话ID>`，否则用 `codex:conversation`。跳过单纯提词、他人引文、助手生成的内容、内部术语、敏感内容和重复证据。
- 原话缺少理解必需的背景时，用 `context` 补充当时的任务、对象或操作。每项事实都应能从对话核对。原话自足时省略。
- 相关工具可用时，只有我明确要求创建无证据候选卡才用 `haoliang_propose`。只有我明确说自己懂或不懂某个术语时，才用 `haoliang_pending_resolve` 处理对应待确认项，并传 `confirmed_by="user"`。
```

**可选的审稿和改稿**

在 `enabled_tools` 中加入 `haoliang_annotate` 和 `haoliang_revise`。需要审稿时，先看 `undefined` 中有账本证据支持的缺口，再结合本题判断 `undecided` 中哪些词值得解释。需要改稿时，用同一份草稿和同样的领域、项目，传入 `selected_terms`。传 `[]` 时只处理账本支持的缺口。显式选择只用于当前草稿。[参数和 CLI 示例](docs/mcp.md#审稿和改稿)

## 数据与模型调用

本地账本默认放在 `var/`，Git 忽略该目录。切片和不带外部判定的术语检查在本地运行。启用外部判定或请求模型补释义时，草稿会发给所配置的模型端点。这两种能力需要安装 `haoliang[openai]` 并配置对应的服务。默认的 DeepSeek 官方接口使用 `deepseek-flash` 并关闭思考。[旧模型名和自定义端点的兼容说明](docs/mcp.md#外部模型与兼容性)

MCP 在 `--store` 目录下的 `mcp-activity.jsonl` 追加启动和调用记录。日志包含工具名、耗时、结果及命中或写入数量。查询、草稿和证据原文留在原有数据路径。

## 开发验证

```bash
uv pip install -e ".[dev,mcp]"
python -m pytest -q
python -m ruff check src tests eval
```

测试使用合成数据和模拟模型响应。仓库采用 [MIT 许可证](LICENSE)。
