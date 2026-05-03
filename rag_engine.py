import re
from typing import Dict, List, Tuple

import requests
import streamlit as st

from llm_client import call_ollama
from utils import format_reference_title
from vector_store import get_knowledge_base_stats, search


def filter_docs_for_answer(
    docs: List[str],
    distances: List[float],
    metadatas: List[Dict],
    distance_threshold: float = 1.5,
) -> Tuple[List[str], List[Dict], List[int]]:
    if not docs:
        return [], [], []

    selected_docs = []
    selected_metadatas = []
    selected_indices = []

    for index, doc in enumerate(docs):
        if index < len(distances):
            distance = distances[index]

            if distance <= distance_threshold:
                selected_docs.append(doc)
                selected_metadatas.append(metadatas[index] if index < len(metadatas) else {})
                selected_indices.append(index)

    if not selected_docs:
        selected_docs = [docs[0]]
        selected_metadatas = [metadatas[0] if metadatas else {}]
        selected_indices = [0]

    return selected_docs, selected_metadatas, selected_indices


def normalize_text_for_dedup(text: str) -> str:
    text = text.lower()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[^a-z0-9\u4e00-\u9fff ]", "", text)
    return text.strip()


def token_jaccard_similarity(text_a: str, text_b: str) -> float:
    tokens_a = set(normalize_text_for_dedup(text_a).split())
    tokens_b = set(normalize_text_for_dedup(text_b).split())

    if not tokens_a or not tokens_b:
        return 0.0

    intersection = tokens_a.intersection(tokens_b)
    union = tokens_a.union(tokens_b)

    return len(intersection) / len(union)


def is_duplicate_doc(new_doc: str, existing_doc: str, similarity_threshold: float = 0.75) -> bool:
    new_norm = normalize_text_for_dedup(new_doc)
    existing_norm = normalize_text_for_dedup(existing_doc)

    if not new_norm or not existing_norm:
        return False

    shorter = min(len(new_norm), len(existing_norm))

    if shorter >= 120:
        if new_norm in existing_norm or existing_norm in new_norm:
            return True

    similarity = token_jaccard_similarity(new_doc, existing_doc)

    return similarity >= similarity_threshold


def remove_duplicate_docs(
    docs: List[str],
    metadatas: List[Dict],
    selected_indices: List[int],
    similarity_threshold: float = 0.75,
) -> Tuple[List[str], List[Dict], List[int]]:
    unique_docs = []
    unique_metadatas = []
    unique_indices = []

    for doc, metadata, original_index in zip(docs, metadatas, selected_indices):
        duplicate_found = False

        for existing_doc in unique_docs:
            if is_duplicate_doc(
                new_doc=doc,
                existing_doc=existing_doc,
                similarity_threshold=similarity_threshold,
            ):
                duplicate_found = True
                break

        if not duplicate_found:
            unique_docs.append(doc)
            unique_metadatas.append(metadata)
            unique_indices.append(original_index)

    return unique_docs, unique_metadatas, unique_indices


def format_chat_history(messages: List[Dict], max_turns: int = 4) -> str:
    if not messages:
        return "无"

    recent_messages = messages[-max_turns * 2:]
    lines = []

    for message in recent_messages:
        role = message.get("role", "")
        content = message.get("content", "")

        if role == "user":
            lines.append(f"用户：{content}")
        elif role == "assistant":
            lines.append(f"助手：{content}")

    return "\n".join(lines) if lines else "无"


def build_search_query_from_history(user_query: str, messages: List[Dict]) -> str:
    recent_user_questions = []

    for message in messages[-6:]:
        if message.get("role") == "user":
            recent_user_questions.append(message.get("content", ""))

    if recent_user_questions:
        history_text = " ".join(recent_user_questions)
        return f"{history_text} {user_query}"

    return user_query


def build_context_preview(docs: List[str], metadatas: List[Dict]) -> str:
    blocks = []

    for i, doc in enumerate(docs):
        metadata = metadatas[i] if i < len(metadatas) else {}
        ref_title = format_reference_title(i, metadata)
        blocks.append(f"[{ref_title}]\n{doc}")

    return "\n\n".join(blocks)


def build_rag_prompt(
    query: str,
    docs: List[str],
    metadatas: List[Dict],
    chat_history: str,
) -> str:
    context_blocks = []

    for i, doc in enumerate(docs):
        metadata = metadatas[i] if i < len(metadatas) else {}
        ref_title = format_reference_title(i, metadata)

        context_blocks.append(
            f"[{ref_title}]\n{doc}"
        )

    context = "\n\n".join(context_blocks)

    prompt = f"""
你是一个严格的多轮文档问答助手。你的任务是：结合【最近对话】理解当前问题，但只能根据【文档内容】回答。

必须遵守：

1. 可以用【最近对话】理解代词或追问，例如 “it”“它”“这个” 指的是什么。
2. 但最终答案只能使用【文档内容】中明确出现的信息。
3. 不允许使用外部知识。
4. 不允许补充文档中没有出现的例子、应用场景、背景知识或推测。
5. 如果文档内容不足以回答问题，只回答：“根据当前文档无法确定。”
6. 回答最多 2 句话。
7. 回答必须尽量贴近文档原文。
8. 回答后必须写出依据，例如：“依据：引用 1，文件 xxx，第 x 页。”
9. 如果引用页码是 N/A，就写文件名即可。
10. 不要引用与问题无关的内容。

请严格按照下面格式输出：

答案：根据文档，...
依据：...

【最近对话】
{chat_history}

【文档内容】
{context}

【当前用户问题】
{query}
"""
    return prompt


def generate_simple_answer(query: str, docs: List[str], metadatas: List[Dict]) -> str:
    if not docs:
        return "没有找到相关内容，无法回答。"

    blocks = []

    for i, doc in enumerate(docs):
        metadata = metadatas[i] if i < len(metadatas) else {}
        ref_title = format_reference_title(i, metadata)

        blocks.append(
            f"{ref_title}\n{doc}"
        )

    context = "\n\n".join(blocks)

    return f"""
根据当前文档，和问题「{query}」最相关的内容如下：

{context}

以上内容就是当前系统找到的回答依据。
"""


def build_reference_text(
    docs: List[str],
    distances: List[float],
    metadatas: List[Dict],
    selected_indices: List[int],
) -> str:
    lines = []
    lines.append("---")
    lines.append("引用依据：")

    for i, doc in enumerate(docs):
        metadata = metadatas[i] if i < len(metadatas) else {}
        distance = distances[i] if i < len(distances) else None

        used_for_answer = i in selected_indices
        ref_title = format_reference_title(i, metadata)

        status = "已用于生成答案" if used_for_answer else "未用于生成答案"

        if distance is not None:
            lines.append(f"- {ref_title} | distance={distance:.4f} | {status}")
        else:
            lines.append(f"- {ref_title} | {status}")

    return "\n".join(lines)


def run_rag_answer(
    user_query: str,
    messages: List[Dict],
    answer_mode: str,
    top_k: int,
    distance_threshold: float,
    dedup_threshold: float,
    kb_name: str,
) -> Dict:
    """
    运行一次完整 RAG 问答流程。

    返回：
    {
        "answer": str,
        "full_answer": str,
        "debug": dict,
        "error": str | None
    }
    """
    current_stats = get_knowledge_base_stats(kb_name)

    if current_stats["count"] == 0:
        return {
            "answer": "",
            "full_answer": "",
            "debug": {},
            "error": "当前知识库为空。请先上传文档并建立索引。",
        }

    search_query = build_search_query_from_history(
        user_query=user_query,
        messages=messages,
    )

    results = search(search_query, top_k=top_k, kb_name=kb_name)

    docs = results.get("documents", [[]])[0]
    distances = results.get("distances", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]

    if not docs:
        return {
            "answer": "",
            "full_answer": "",
            "debug": {},
            "error": "没有检索到结果。",
        }

    filtered_docs, filtered_metadatas, filtered_indices = filter_docs_for_answer(
        docs=docs,
        distances=distances,
        metadatas=metadatas,
        distance_threshold=distance_threshold,
    )

    docs_for_answer, metadatas_for_answer, selected_indices = remove_duplicate_docs(
        docs=filtered_docs,
        metadatas=filtered_metadatas,
        selected_indices=filtered_indices,
        similarity_threshold=dedup_threshold,
    )

    chat_history = format_chat_history(messages, max_turns=4)

    context_preview = build_context_preview(
        docs=docs_for_answer,
        metadatas=metadatas_for_answer,
    )

    prompt = build_rag_prompt(
        query=user_query,
        docs=docs_for_answer,
        metadatas=metadatas_for_answer,
        chat_history=chat_history,
    )

    if answer_mode == "简易回答":
        answer = generate_simple_answer(
            query=user_query,
            docs=docs_for_answer,
            metadatas=metadatas_for_answer,
        )
    else:
        try:
            answer = call_ollama(prompt)
        except requests.exceptions.ConnectionError:
            answer = (
                "无法连接 Ollama。请确认 Ollama 已经运行，"
                "并且你已经下载模型：ollama pull qwen2.5:0.5b"
            )
        except requests.exceptions.Timeout:
            answer = "Ollama 生成超时。可以稍后重试，或者换更小/更快的模型。"
        except Exception as exc:
            answer = f"Ollama 调用失败：{exc}"

    reference_text = build_reference_text(
        docs=docs,
        distances=distances,
        metadatas=metadatas,
        selected_indices=selected_indices,
    )

    full_answer = answer + "\n\n" + reference_text

    debug = {
        "kb_name": kb_name,
        "search_query": search_query,
        "docs_count": len(docs),
        "filtered_docs_count": len(filtered_docs),
        "docs_for_answer_count": len(docs_for_answer),
        "context_preview": context_preview,
        "prompt": prompt,
    }

    return {
        "answer": answer,
        "full_answer": full_answer,
        "debug": debug,
        "error": None,
    }