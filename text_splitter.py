from typing import List


def split_long_paragraph(paragraph: str, chunk_size: int, overlap: int) -> List[str]:
    chunks = []
    start = 0

    while start < len(paragraph):
        end = start + chunk_size
        chunk = paragraph[start:end].strip()

        if chunk:
            chunks.append(chunk)

        start += chunk_size - overlap

    return chunks


def split_text(text: str, chunk_size: int = 800, overlap: int = 120) -> List[str]:
    """
    优先按段落切分，避免把单词、句子硬切断。
    如果段落太长，再按 chunk_size 切分。
    """
    text = text.replace("\r\n", "\n").replace("\r", "\n").strip()

    if not text:
        return []

    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks = []

    for paragraph in paragraphs:
        if len(paragraph) <= chunk_size:
            chunks.append(paragraph)
        else:
            chunks.extend(
                split_long_paragraph(
                    paragraph=paragraph,
                    chunk_size=chunk_size,
                    overlap=overlap,
                )
            )

    return chunks