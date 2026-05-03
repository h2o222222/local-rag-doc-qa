import os
import re
from typing import Dict, List

from config import DB_ROOT_DIR


def sanitize_kb_name(name: str) -> str:
    """
    清理知识库名称，避免非法路径字符。
    """
    name = name.strip()
    name = name.replace(" ", "_")
    name = re.sub(r"[^a-zA-Z0-9_\-\u4e00-\u9fff]", "", name)

    if not name:
        return "default"

    return name


def get_kb_dir(kb_name: str) -> str:
    """
    根据知识库名称得到对应的 Chroma 存储目录。
    """
    safe_name = sanitize_kb_name(kb_name)
    return os.path.join(DB_ROOT_DIR, safe_name)


def list_knowledge_bases() -> List[str]:
    """
    列出所有已有知识库。
    """
    os.makedirs(DB_ROOT_DIR, exist_ok=True)

    default_path = os.path.join(DB_ROOT_DIR, "default")
    os.makedirs(default_path, exist_ok=True)

    names = []

    for name in os.listdir(DB_ROOT_DIR):
        path = os.path.join(DB_ROOT_DIR, name)

        if os.path.isdir(path):
            names.append(name)

    return sorted(names)


def create_knowledge_base(kb_name: str) -> str:
    """
    创建一个新的知识库目录。
    """
    safe_name = sanitize_kb_name(kb_name)
    kb_dir = get_kb_dir(safe_name)

    os.makedirs(kb_dir, exist_ok=True)

    return safe_name


def format_reference_title(index: int, metadata: Dict) -> str:
    """
    格式化引用标题。
    """
    source = metadata.get("source", "未知文件")
    page = metadata.get("page", "N/A")

    if page == "N/A":
        return f"引用 {index + 1} | 文件：{source}"

    return f"引用 {index + 1} | 文件：{source} | 页码：第 {page} 页"