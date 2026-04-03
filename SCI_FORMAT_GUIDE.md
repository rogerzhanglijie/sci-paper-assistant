# SCI 论文格式使用指南

## 功能介绍

`generate_sci_format` 方法生成符合 SCI 期刊标准的论文引言，包含：

1. **大纲** - 自动生成或用户指定
2. **引言** - 带数字编号引用的正文 [1], [2], [3]
3. **参考文献** - 按引用顺序排列的文献列表

## 基本用法

### 1. 自动生成大纲

```python
import asyncio
from paper_agent.agent import PaperIntroductionAgent

async def main():
    agent = PaperIntroductionAgent()

    result = await agent.generate_sci_format(
        topic="machine learning in drug discovery",
        save_output_path="output/paper.txt"
    )

    # 查看完整输出
    print(result.get_full_text())

asyncio.run(main())
```

### 2. 用户指定大纲

```python
# 自定义大纲
custom_outline = [
    "Background and significance",
    "Recent advances",
    "Current challenges",
    "Future directions"
]

result = await agent.generate_sci_format(
    topic="your research topic",
    custom_outline=custom_outline,  # 使用自定义大纲
    save_output_path="output/paper.txt"
)
```

## 输出格式

### 完整输出示例

```
Outline
==================================================
1. Background and significance of machine learning in drug discovery
2. Recent advances in deep learning for molecular property prediction
3. Challenges and limitations of current approaches
4. Future directions and emerging trends

Introduction
==================================================

Machine learning (ML) has emerged as a transformative technology
in drug discovery, with applications spanning target identification,
compound screening, and clinical trial optimization [1]. The field
has witnessed remarkable advances in recent years...

One of the most significant breakthroughs has been the application
of deep generative models for de novo drug design [2]. These models
can generate novel molecular structures with desired properties...

References
==================================================

[1] Vamathevan, J., Clark, D., Czodrowski, P.. Machine learning in
drug discovery: a comprehensive review. Nature Reviews Drug
Discovery, 2019.

[2] Zhavoronkov, A., Ivanenkov, Y.A., Aliper, A.. Deep learning
enables rapid identification of potent DDR1 kinase inhibitors.
Nature Biotechnology, 2019.
```

## 访问各部分

```python
# 引言（带数字引用）
print(result.introduction_with_citations)

# 仅引言（无引用编号，保留原始ID）
print(result.introduction_raw)

# 参考文献
print(result.references)

# 大纲
for point in result.outline:
    print(point)

# 引用映射关系
for paper_id, number in result.citation_map.items():
    print(f"[{number}] -> {paper_id}")

# 引文数量
print(f"共 {result.citation_count} 篇参考文献")

# 验证状态
print(f"验证通过: {result.is_valid}")
```

## 保存选项

```python
result = await agent.generate_sci_format(
    topic="your topic",
    custom_outline=[...],           # 可选：自定义大纲
    save_citations_path="citations.json",  # 保存引文数据
    save_output_path="paper.txt"    # 保存完整输出
)
```

## 完整示例

```python
import asyncio
from paper_agent.agent import PaperIntroductionAgent

async def main():
    agent = PaperIntroductionAgent()

    # 用户指定大纲
    outline = [
        "Introduction to CRISPR-Cas9 technology",
        "Therapeutic applications in genetic diseases",
        "Delivery challenges and off-target effects",
        "Future perspectives in clinical translation"
    ]

    # 生成 SCI 格式引言
    result = await agent.generate_sci_format(
        topic="CRISPR gene therapy applications",
        custom_outline=outline,
        save_output_path="output/crispr_paper.txt"
    )

    # 输出各部分
    print("=== 大纲 ===")
    print(result.outline)

    print("\n=== 引言 ===")
    print(result.introduction_with_citations)

    print("\n=== 参考文献 ===")
    print(result.references)

    # 保存完整文本
    result.save_to_file("output/complete_paper.txt")

asyncio.run(main())
```

## 数字引用说明

引用编号规则：
- 按照在文中**首次出现**的顺序编号
- 同一文献多次引用使用相同编号
- 编号使用方括号格式：`[1]`, `[2]`, `[3]`

## 参考文献格式

采用标准学术格式：
```
[编号] 作者. 论文标题. 期刊名, 年份.
```

例如：
```
[1] Smith, J., Doe, A.. Machine learning in drug discovery.
Nature Reviews, 2023.
```
