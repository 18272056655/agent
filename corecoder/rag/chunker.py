"""Markdown 切片器（M2）。

按 `##` 二级标题切分：每个 chunk = 一个标题 + 其下的全部内容。
保证每个 chunk 语义完整（一个政策条款 = 一个 chunk），
比按固定字数硬切更适合中文知识库检索。
"""


def chunk_markdown(text: str) -> list[dict]:
    """把 markdown 文本切成 chunks。

    返回：[{"title": "七天无理由退货", "content": "自签收次日…"}, ...]
    文件开头一级标题（#）与导语不构成 chunk。
    """
    chunks: list[dict] = []
    current_title: str | None = None
    current_lines: list[str] = []

    for line in text.splitlines():
        if line.startswith("## "):
            # 上一个 chunk 收尾
            if current_title is not None:
                chunks.append(
                    {
                        "title": current_title,
                        "content": "\n".join(current_lines).strip(),
                    }
                )
            current_title = line[3:].strip()
            current_lines = []
        elif line.startswith("# "):
            # 一级标题：跳过，不产生 chunk
            continue
        else:
            if current_title is None:
                # 第一个 ## 之前的导语：不属于任何 chunk，丢弃
                continue
            current_lines.append(line)

    if current_title is not None:
        chunks.append(
            {"title": current_title, "content": "\n".join(current_lines).strip()}
        )

    return chunks
