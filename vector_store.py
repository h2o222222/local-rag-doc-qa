import hashlib
import os
from typing import Dict, List

import chromadb
import streamlit as st
from sentence_transformers import SentenceTransformer

from config import COLLECTION_NAME, EMBEDDING_MODEL_NAME
from text_splitter import split_text
from utils import get_kb_dir


def make_id(source: str, page, text: str, index: int) -> str:
    raw = f"{source}-{page}-{index}-{text}"
    digest = hashlib.md5(raw.encode("utf-8")).hexdigest()
    return f"chunk-{digest}"


@st.cache_resource
def load_embedding_model():
    return SentenceTransformer(EMBEDDING_MODEL_NAME)


@st.cache_resource
def get_chroma_collection(kb_name: str):
    """
    根据当前知识库名称，获取对应的 Chroma collection。
    """
    db_dir = get_kb_dir(kb_name)
    os.makedirs(db_dir, exist_ok=True)

    client = chromadb.PersistentClient(path=db_dir)
    collection = client.get_or_create_collection(name=COLLECTION_NAME)

    return collection


def clear_vector_db(kb_name: str) -> int:
    """
    清空当前知识库。
    """
    collection = get_chroma_collection(kb_name)
    all_items = collection.get()

    ids = all_items.get("ids", [])

    if ids:
        collection.delete(ids=ids)
        return len(ids)

    return 0


def get_knowledge_base_stats(kb_name: str) -> Dict:
    """
    获取当前知识库状态。
    """
    collection = get_chroma_collection(kb_name)
    count = collection.count()

    if count == 0:
        return {
            "count": 0,
            "sources": [],
            "source_count": 0,
        }

    items = collection.get()
    metadatas = items.get("metadatas", [])

    sources = []

    for metadata in metadatas:
        if metadata:
            source = metadata.get("source", "未知文件")
            sources.append(source)

    unique_sources = sorted(set(sources))

    return {
        "count": count,
        "sources": unique_sources,
        "source_count": len(unique_sources),
    }


def add_document_items_to_vector_db(document_items: List[Dict], kb_name: str) -> int:
    """
    把上传文档写入当前知识库。
    """
    model = load_embedding_model()
    collection = get_chroma_collection(kb_name)

    all_chunks = []
    all_ids = []
    all_metadatas = []

    global_chunk_index = 0

    for item in document_items:
        source = item["source"]
        page = item["page"]
        text = item["text"]

        chunks = split_text(text)

        for local_chunk_index, chunk in enumerate(chunks):
            chunk_id = make_id(
                source=source,
                page=page,
                text=chunk,
                index=local_chunk_index,
            )

            metadata = {
                "source": str(source),
                "page": str(page),
                "chunk_index": int(global_chunk_index),
                "local_chunk_index": int(local_chunk_index),
                "length": int(len(chunk)),
            }

            all_chunks.append(chunk)
            all_ids.append(chunk_id)
            all_metadatas.append(metadata)

            global_chunk_index += 1

    if not all_chunks:
        return 0

    embeddings = model.encode(all_chunks).tolist()

    collection.upsert(
        ids=all_ids,
        documents=all_chunks,
        embeddings=embeddings,
        metadatas=all_metadatas,
    )

    return len(all_chunks)


def search(query: str, top_k: int, kb_name: str):
    """
    在当前知识库中检索。
    """
    model = load_embedding_model()
    collection = get_chroma_collection(kb_name)

    query_embedding = model.encode([query]).tolist()[0]

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
    )

    return results