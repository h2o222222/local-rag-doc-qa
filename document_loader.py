from typing import Dict, List, Tuple

from pypdf import PdfReader


def read_txt_file(uploaded_file) -> List[Dict]:
    text = uploaded_file.read().decode("utf-8", errors="ignore")

    return [
        {
            "source": uploaded_file.name,
            "page": "N/A",
            "text": text,
        }
    ]


def read_pdf_file(uploaded_file) -> List[Dict]:
    """
    读取 PDF，每一页作为一个 document item。
    适合可复制文字的 PDF，不适合扫描图片版 PDF。
    """
    reader = PdfReader(uploaded_file)
    pages = []

    for page_index, page in enumerate(reader.pages):
        text = page.extract_text() or ""

        if text.strip():
            pages.append(
                {
                    "source": uploaded_file.name,
                    "page": page_index + 1,
                    "text": text,
                }
            )

    return pages


def read_uploaded_file(uploaded_file) -> List[Dict]:
    filename = uploaded_file.name.lower()

    if filename.endswith(".txt"):
        return read_txt_file(uploaded_file)

    if filename.endswith(".pdf"):
        return read_pdf_file(uploaded_file)

    return []


def read_uploaded_files(uploaded_files) -> Tuple[List[Dict], List[str]]:
    """
    读取多个上传文件。

    返回：
    document_items：所有可索引的文档单元
    failed_files：读取失败或无文本的文件名
    """
    document_items = []
    failed_files = []

    for uploaded_file in uploaded_files:
        try:
            items = read_uploaded_file(uploaded_file)

            if items:
                document_items.extend(items)
            else:
                failed_files.append(uploaded_file.name)

        except Exception:
            failed_files.append(uploaded_file.name)

    return document_items, failed_files