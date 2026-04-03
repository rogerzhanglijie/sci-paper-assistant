# Paper Introduction Agent

基于 Python + LangGraph 的学术引言生成 Agent，目标是“可验证引用、低幻觉、高准确度文章引言撰写”。

## 当前代码能力

- 默认检索源为 **PubMed**（公开可访问）
- 引用写作前会做真实性校验（PubMed/Crossref）
- 仅 `VERIFIED` 且字段完整的文献可进入写作
- 支持按用户指定文献数量生成（`max_citations`）
- 当某篇未被正文引用时会自动补位/补齐，避免流程失败
- 支持 **11-Agent 全文管线**（含 Nature Medicine / Nature Communications 投稿模板）
- 输出支持：
  - 正文+References (`.txt`)
  - Word 文档（`manuscript.docx`，包含自动生成结果图表）
  - 原始引文数据 (`.json`)
  - EndNote (`.enw`)
  - 图表展示逻辑与图表计划（`results_display_logic.md` / `figure_plan.md` / `table_plan.md`）
  - 真实图片资产清单（`figure_assets.md`，可选自动下载到 `figures/`）
- 结构化指标自动生成图表（`generated_result_charts.md` + `figures/generated/*.png`）
  - 自动包含指标标签、坐标轴说明、图例与期刊风格图注
  - 投稿包（`cover_letter.txt` / `highlights.txt` / `checklist.txt`）

## 安装

```bash
pip install -e ".[dev]"
```

## 环境变量

最低必需：

- `OPENAI_API_KEY`

可选：

- `OPENAI_MODEL`（默认 `gpt-4o-mini`）
- `OPENAI_BASE_URL`
- `HTTP_PROXY` / `HTTPS_PROXY`
- `PUBMED_RATE_LIMIT`（默认 `3`）

说明：

- 当前主流程默认不依赖 `SEMANTIC_SCHOLAR_API_KEY`
- 若设置了 `ANTHROPIC_AUTH_TOKEN + ANTHROPIC_BASE_URL`，会走 Anthropic 通道

## 快速使用

```python
import asyncio
from paper_agent.agent import PaperIntroductionAgent

async def main():
    agent = PaperIntroductionAgent()

    result = await agent.generate_sci_format(
        topic="foundation models for clinical decision support",
        max_citations=10,  # 目标引用数
        save_citations_path="output/demo_citations.json",
        save_output_path="output/demo.txt",
        save_endnote_path="output/demo.enw",  # 不传也会按 save_output_path 自动生成同名 .enw
    )

    print("valid:", result.is_valid)
    print("citations in text:", result.citation_count)

asyncio.run(main())
```

## 11-Agent（Nature Medicine）示例

```python
import asyncio
from paper_agent import Manuscript11AgentPipeline, StudySpec

async def main():
    pipeline = Manuscript11AgentPipeline()  # 默认使用真实 PubMed 证据检索 + 引言写作
    spec = StudySpec(
        topic="foundation models for clinical decision support",
        journal="Nature Medicine",
        max_citations=10,
        objective="To evaluate clinical utility, safety and deployment readiness.",
        key_results=[
            "Primary endpoint improved versus baseline workflow.",
            "Sensitivity analyses remained directionally consistent.",
        ],
    )

    package = await pipeline.build(spec)
    paths = package.save("output/nature_medicine_demo")
    print(paths)

asyncio.run(main())
```

也可以直接运行 CLI Demo：

```bash
python scripts/run_nature_medicine_demo.py --output-dir output/nature_medicine_demo_complete
```

## Nature Communications + AIDD 示例（35篇引用目标）

```bash
python scripts/run_nature_communications_aidd_demo.py \
  --output-dir output/nature_communications_aidd_demo
```

该命令会输出：
- `manuscript.txt` + `manuscript.docx`
- `references.enw`
- `results_display_logic.md` / `figure_plan.md` / `table_plan.md` / `figure_assets.md`
- `generated_result_charts.md`（并生成 `figures/generated/*.png`，嵌入到 `manuscript.docx`）
- `submission/cover_letter.txt` / `submission/highlights.txt` / `submission/checklist.txt`
- 并默认下载真实图片到 `figures/source_assets/`

## 关键行为说明

1. `max_citations` 表示目标引用数。  
2. 若模型漏引某些文献，系统会自动重试/替换，并将缺失引用以内容相关语句补入正文（不是机械 `[5][6]...` 堆砌）。  
3. 若可用 `VERIFIED` 文献少于目标数，系统会尽量使用可用文献继续生成，不直接失败。  
4. 最终仍会执行引用一致性校验，阻止未知引用进入结果。
5. `StudySpec.result_metrics` 会被自动渲染成结果图表，并写入 `figures/generated` 与 `manuscript.docx`。

## 主要目录

```
article_introduction/
├── src/paper_agent/
│   ├── agent.py
│   ├── manuscript/pipeline.py
│   ├── models/citations.py
│   ├── workflow/nodes.py
│   ├── tools/pubmed.py
│   ├── tools/citation_validator.py
│   └── formatters/sci_formatter.py
├── tests/
│   ├── test_core_flow.py
│   ├── test_endnote_export.py
│   └── test_manuscript_pipeline.py
└── output/
```

## 测试

```bash
pytest
```

当前最小测试集覆盖：

- 核心引用数量策略（含自动补位）
- EndNote 导出
- 11-Agent 管线（Nature Medicine/Nature Communications 模板）端到端与落盘
- `manuscript.docx` 结构有效性（zip/xml）与图像嵌入

## 许可证

MIT
