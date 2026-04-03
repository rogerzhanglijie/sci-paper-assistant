# Paper Introduction Agent - 详细使用指南

## 目录
1. [快速开始](#快速开始)
2. [环境配置](#环境配置)
3. [基本使用](#基本使用)
4. [高级用法](#高级用法)
5. [输出格式](#输出格式)
6. [故障排除](#故障排除)

---

## 快速开始

### 1. 安装

```bash
# 克隆或进入项目目录
cd article_introduction

# 安装依赖
pip install -e ".[dev]"
```

### 2. 配置环境变量

```bash
cp .env.example .env
```

编辑 `.env` 文件：
```env
# 必需
OPENAI_API_KEY=sk-your-openai-api-key

# 可选但推荐
SEMANTIC_SCHOLAR_API_KEY=your-semantic-scholar-key

# 如果需要代理
HTTP_PROXY=http://proxy.example.com:8080
```

### 3. 运行示例

```python
import asyncio
from paper_agent.agent import PaperIntroductionAgent

async def main():
    agent = PaperIntroductionAgent()
    result = await agent.generate("machine learning in drug discovery")
    print(result.introduction)

asyncio.run(main())
```

---

## 环境配置

### 必需环境变量

| 变量名 | 说明 | 获取方式 |
|--------|------|----------|
| `OPENAI_API_KEY` | OpenAI API 密钥 | https://platform.openai.com/api-keys |

### 可选环境变量

| 变量名 | 说明 | 默认值 |
|--------|------|--------|
| `SEMANTIC_SCHOLAR_API_KEY` | Semantic Scholar API 密钥（提高限流） | 无（10 req/s） |
| `OPENAI_MODEL` | 使用的 OpenAI 模型 | gpt-4o-mini |
| `OPENAI_BASE_URL` | 自定义 OpenAI API 地址 | https://api.openai.com/v1 |
| `HTTP_PROXY` / `HTTPS_PROXY` | 代理配置 | 无 |

### 代理配置示例

**HTTP 代理：**
```env
HTTP_PROXY=http://proxy.company.com:8080
HTTPS_PROXY=http://proxy.company.com:8080
```

**SOCKS5 代理：**
```env
HTTP_PROXY=socks5://127.0.0.1:1080
```

**带认证的代理：**
```env
HTTP_PROXY=http://username:password@proxy.company.com:8080
```

---

## 基本使用

### 方式一：异步 API（推荐）

```python
import asyncio
from paper_agent.agent import PaperIntroductionAgent, AgentResult

async def generate_introduction():
    agent = PaperIntroductionAgent()

    # 基本用法
    result: AgentResult = await agent.generate(
        topic="CRISPR gene therapy applications"
    )

    # 检查结果
    print(f"生成成功: {result.is_valid}")
    print(f"引文数量: {result.citation_count}")
    print("\n=== 生成的引言 ===\n")
    print(result.introduction)

    # 查看大纲
    print("\n=== 大纲 ===")
    for i, point in enumerate(result.outline, 1):
        print(f"{i}. {point}")

    # 查看验证报告
    print("\n=== 验证报告 ===")
    report = result.validation_report
    print(f"覆盖率: {report.get('coverage_score', 0):.1%}")
    print(f"文中引文: {report.get('total_citations_in_text', 0)}")
    print(f"有效引文: {report.get('known_citations', 0)}")

# 运行
asyncio.run(generate_introduction())
```

### 方式二：同步 API

```python
from paper_agent.agent import run_agent

# 简单同步调用
result = run_agent("protein structure prediction")
print(result.introduction)
```

### 方式三：保存引文到文件

```python
import asyncio
from paper_agent.agent import PaperIntroductionAgent

async def generate_with_save():
    agent = PaperIntroductionAgent()

    result = await agent.generate(
        topic="RNA sequencing analysis methods",
        save_citations_path="output/rna_seq_citations.json"
    )

    print(f"引文已保存到: output/rna_seq_citations.json")
    print(f"生成结果有效: {result.is_valid}")

asyncio.run(generate_with_save())
```

---

## 高级用法

### 1. 直接控制工作流节点

如果你想单独使用某个步骤：

```python
import asyncio
from paper_agent.workflow.state import AgentState
from paper_agent.workflow.nodes import (
    plan_outline,
    retrieve_citations,
    extract_key_contributions,
    write_introduction,
    validate_citations,
)

async def custom_workflow():
    # 初始化状态
    state = AgentState(topic="single cell RNA sequencing")

    # Step 1: 规划大纲
    result = await plan_outline(state)
    state.outline = result.get("outline", [])
    print(f"大纲: {state.outline}")

    # Step 2: 检索引文
    result = await retrieve_citations(state)
    state.citations = result.get("citations")
    print(f"检索到 {len(state.citations)} 篇文献")

    # Step 3: 提取核心贡献
    result = await extract_key_contributions(state)
    state.citations = result.get("citations")

    # Step 4: 撰写
    result = await write_introduction(state)
    state.draft = result.get("draft", "")

    # Step 5: 验证
    result = await validate_citations(state)
    state.validation_report = result.get("validation_report", {})

    print(f"\n验证结果: {state.validation_report}")
    return state

asyncio.run(custom_workflow())
```

### 2. 使用 Semantic Scholar 工具直接检索

```python
import asyncio
from paper_agent.tools.semantic_scholar import SemanticScholarConfig, SemanticScholarTool

async def search_papers():
    config = SemanticScholarConfig.from_env()

    async with SemanticScholarTool(config) as tool:
        # 基本搜索
        results = await tool.search_papers(
            query="machine learning drug discovery",
            limit=10,
            sort="relevance"
        )

        print(f"找到 {results.total_results} 篇相关文献")

        for paper in results.citations[:3]:
            print(f"\n标题: {paper.title}")
            print(f"作者: {', '.join(paper.authors[:3])}")
            print(f"年份: {paper.year}")
            print(f"引用数: {paper.citation_count}")
            print(f"TLDR: {paper.tldr[:100] if paper.tldr else 'N/A'}...")

        # 按年份过滤
        recent = await tool.search_papers(
            query="deep learning",
            year_start=2023,
            limit=5,
            sort="citationCount:desc"  # 按引用数排序
        )

        # 获取特定论文
        paper = await tool.get_paper_by_id("CorpusId:12345")
        if paper:
            print(f"\n论文详情: {paper.title}")

asyncio.run(search_papers())
```

### 3. 处理引文集合

```python
from paper_agent.models.citations import CitationCollection

# 加载保存的引文
collection = CitationCollection.from_json_file("citations.json")

# 过滤
collection = collection.filter_by_year(min_year=2020, max_year=2024)
collection = collection.sort_by_citations(descending=True)

# 验证完整性
validation = collection.validate_completeness()
print(f"有效引文: {validation['valid_count']}/{validation['total']}")

# 查找特定引文
paper = collection.get_by_id("CorpusId:12345")
paper = collection.get_by_doi("10.1038/s41586-021-03819-2")

# 导出
for paper in collection.citations:
    print(paper.to_citation_string(style="apa"))
```

### 4. 监控工作流进度

```python
import asyncio
from paper_agent.agent import PaperIntroductionAgent

async def monitor_progress():
    agent = PaperIntroductionAgent()

    print("开始生成...")
    async for state in agent.generate_stream("cancer immunotherapy"):
        metadata = state.get("metadata", {})
        if metadata:
            for key, value in metadata.items():
                print(f"  ✓ {key}: {value}")

    print("\n生成完成!")

asyncio.run(monitor_progress())
```

---

## 输出格式

### AgentResult 结构

```python
@dataclass
class AgentResult:
    topic: str                    # 原始主题
    introduction: str            # 生成的引言
    citations: CitationCollection # 引文集合
    validation_report: dict      # 验证报告
    outline: list[str]           # 生成的大纲
    metadata: dict               # 执行元数据

# 属性
result.is_valid          # bool: 所有引文是否有效
result.citation_count    # int: 文中引文数量
```

### 验证报告结构

```python
{
    "valid": True,                    # 是否全部有效
    "total_citations_in_text": 5,     # 文中引文总数
    "known_citations": 5,             # 已知（有效）引文数
    "unknown_citations": [],          # 未知（幻觉）引文列表
    "available_citations": [...],     # 可用引文ID列表
    "coverage_score": 1.0             # 覆盖率 (0.0-1.0)
}
```

### 引文 JSON 格式

```json
{
  "query": "machine learning drug discovery",
  "retrieved_at": "2024-01-15T10:30:00",
  "total_results": 10,
  "citations": [
    {
      "paper_id": "CorpusId:12345",
      "external_ids": {"DOI": "10.1234/example"},
      "title": "Machine Learning in Drug Discovery",
      "authors": ["Smith, J.", "Doe, A."],
      "year": 2023,
      "venue": "Nature",
      "abstract": "...",
      "tldr": "...",
      "citation_count": 150,
      "key_contribution": "...",
      "relevance_score": 0.95
    }
  ]
}
```

---

## 故障排除

### 常见问题

#### 1. API 密钥错误
```
Error: OpenAI API key not found
```
**解决:** 检查 `.env` 文件或设置环境变量 `OPENAI_API_KEY`

#### 2. 网络/代理问题
```
aiohttp.ClientError: Cannot connect to host
```
**解决:**
```env
HTTP_PROXY=http://your-proxy:port
HTTPS_PROXY=http://your-proxy:port
```

#### 3. 速率限制
```
HTTP 429: Too Many Requests
```
**解决:**
- 获取 Semantic Scholar API Key 提高限流到 100 req/s
- 或降低请求频率

#### 4. 验证失败
```
Validation failed: Unknown citations found
```
**解决:** 检查生成的引言中是否有 `[CorpusId:XXX]` 格式的引用不在引文集合中。这是正常的安全机制。

### 调试模式

```python
import logging
logging.basicConfig(level=logging.DEBUG)

# 然后运行你的代码
```

### 检查引文完整性

```python
from paper_agent.models.citations import CitationCollection

collection = CitationCollection.from_json_file("citations.json")
validation = collection.validate_completeness()

if not validation["valid"]:
    for issue in validation["issues"]:
        print(f"引文 {issue['paper_id']}: {issue['issues']}")
```

---

## 完整示例脚本

```python
#!/usr/bin/env python3
"""完整使用示例：生成学术论文引言"""

import asyncio
import os
import sys
from pathlib import Path

# 加载环境变量
from dotenv import load_dotenv
load_dotenv()

from paper_agent.agent import PaperIntroductionAgent


async def main():
    # 检查 API 密钥
    if not os.getenv("OPENAI_API_KEY"):
        print("错误: 请设置 OPENAI_API_KEY 环境变量")
        print("在 .env 文件中添加: OPENAI_API_KEY=sk-your-key")
        sys.exit(1)

    # 创建输出目录
    output_dir = Path("output")
    output_dir.mkdir(exist_ok=True)

    # 主题
    topic = "single cell RNA sequencing analysis methods"
    print(f"主题: {topic}")
    print("=" * 60)

    # 初始化 Agent
    agent = PaperIntroductionAgent()

    # 生成引言
    print("\n[1/5] 规划大纲...")
    print("[2/5] 检索文献...")
    print("[3/5] 提取核心贡献...")
    print("[4/5] 撰写引言...")
    print("[5/5] 验证引文...")

    result = await agent.generate(
        topic=topic,
        save_citations_path=output_dir / "citations.json"
    )

    # 显示结果
    print("\n" + "=" * 60)
    print("生成结果")
    print("=" * 60)

    print(f"\n✓ 验证状态: {'通过' if result.is_valid else '失败'}")
    print(f"✓ 引文数量: {result.citation_count}")
    print(f"✓ 覆盖率: {result.validation_report.get('coverage_score', 0):.1%}")

    print("\n--- 大纲 ---")
    for i, point in enumerate(result.outline, 1):
        print(f"{i}. {point}")

    print("\n--- 引言 ---\n")
    print(result.introduction)

    # 保存引言到文件
    output_file = output_dir / "introduction.txt"
    with open(output_file, "w", encoding="utf-8") as f:
        f.write(f"主题: {topic}\n\n")
        f.write(f"大纲:\n")
        for i, point in enumerate(result.outline, 1):
            f.write(f"{i}. {point}\n")
        f.write(f"\n引言:\n\n")
        f.write(result.introduction)

    print(f"\n✓ 引言已保存到: {output_file}")
    print(f"✓ 引文已保存到: {output_dir / 'citations.json'}")


if __name__ == "__main__":
    asyncio.run(main())
```

保存为 `generate_paper.py` 并运行:
```bash
python generate_paper.py
```

---

## 最佳实践

1. **始终保存引文**: 使用 `save_citations_path` 保存引文以便审核
2. **检查验证报告**: 确保 `result.is_valid` 为 True
3. **使用代理**: 如果在公司网络，配置 `HTTP_PROXY`
4. **获取 API Key**: 注册 Semantic Scholar API Key 提高限流
5. **审核生成内容**: AI 生成的引言需要人工审核后再使用
