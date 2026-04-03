# 快速参考卡片

## 安装

```bash
pip install -e ".[dev]"
cp .env.example .env
# 编辑 .env 添加 OPENAI_API_KEY
```

## 最简示例

```python
import asyncio
from paper_agent.agent import PaperIntroductionAgent

async def main():
    agent = PaperIntroductionAgent()
    result = await agent.generate("你的研究主题")
    print(result.introduction)

asyncio.run(main())
```

## 常用 API

### 生成引言

```python
result = await agent.generate(
    topic="machine learning in drug discovery",
    save_citations_path="citations.json"  # 保存引文
)

result.introduction      # 生成的引言
result.is_valid          # 引文是否全部有效
result.citation_count    # 引文数量
result.outline           # 大纲列表
result.validation_report # 验证报告
```

### 同步调用

```python
from paper_agent.agent import run_agent

result = run_agent("你的研究主题")
```

### 直接搜索文献

```python
from paper_agent.tools.semantic_scholar import SemanticScholarTool

async with SemanticScholarTool() as tool:
    results = await tool.search_papers(
        query="machine learning",
        year_start=2023,
        limit=10
    )
    for paper in results.citations:
        print(paper.title)
```

### 管理引文

```python
from paper_agent.models.citations import CitationCollection

# 加载
collection = CitationCollection.from_json_file("citations.json")

# 过滤
collection = collection.filter_by_year(min_year=2020)
collection = collection.sort_by_citations(descending=True)

# 验证
validation = collection.validate_completeness()

# 保存
collection.to_json_file("output.json")
```

## 环境变量

```bash
# 必需
OPENAI_API_KEY=sk-...

# 可选
SEMANTIC_SCHOLAR_API_KEY=...  # 提高限流到 100 req/s
HTTP_PROXY=http://proxy:8080  # 代理配置
```

## 运行测试

```bash
pytest tests/test_citations.py -v
pytest tests/test_workflow_integration.py -v
```

## 运行示例

```bash
python examples/complete_example.py
```

## 项目结构

```
src/paper_agent/
├── models/citations.py      # 引文数据结构
├── tools/semantic_scholar.py # API 工具
├── workflow/nodes.py        # 工作流节点
└── agent.py                 # 主入口
```
