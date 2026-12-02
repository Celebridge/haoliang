# 宿主模型盲审评测

`host_jargon_eval.py` 用自备的标注草稿对比本地审稿和宿主参与的审稿。准备至少两篇带标注的草稿，每篇有独立 ID。稿件和标注始终使用同一组 ID。

- 草稿用 JSONL，每行含 `id`、`text`，可选 `domain`。
- 标注用 TSV，列名为 `draft_id`、`term`、`label`。词在该稿中需要解释时填 `define`，可以略过时填 `skip`，留白表示暂未标注。
- 每折留出一篇，使用其余草稿的标注创建临时账本。导出的任务含草稿、可选领域和未决候选。待解释与可略过的标注按草稿保留在本地。

```bash
PYTHONPATH=src python eval/host_jargon_eval.py export --drafts var/eval/drafts.jsonl --labels var/eval/labels.tsv --out var/eval/host-input.json
PYTHONPATH=src python eval/host_jargon_eval.py score --drafts var/eval/drafts.jsonl --labels var/eval/labels.tsv --input var/eval/host-input.json --decisions var/eval/host-decisions.json
```

宿主为每篇草稿返回一条 `{"id":"draft-id","decisions":[{"term":"原文候选词","action":"define"}]}`，合并放进顶层 `{"version":1,"drafts":[…]}`。词必须沿用导出的写法，动作可以为 `define`、`skip` 或 `undecided`。遗漏项计为未决并单独统计。

得分只使用已有标注的词。编辑预算视图先放账本建议的词，再按宿主选择的顺序放入其余词，最后按每篇的预算截断。未标注词占用预算，另列计数。`score --max-terms N` 可以测试不同预算。
