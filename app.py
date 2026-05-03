import streamlit as st

from document_loader import read_uploaded_files
from rag_engine import run_rag_answer
from utils import create_knowledge_base, get_kb_dir, list_knowledge_bases
from vector_store import (
    add_document_items_to_vector_db,
    clear_vector_db,
    get_knowledge_base_stats,
)


def main():
    st.set_page_config(
        page_title="RAG 文档问答 Demo",
        page_icon="📚",
        layout="wide",
    )

    if "messages" not in st.session_state:
        st.session_state.messages = []

    if "current_kb" not in st.session_state:
        st.session_state.current_kb = "default"

    st.title("RAG 文档问答 Demo")

    st.write("""
    这是一个本地 RAG 工程。

    当前版本是 **RAG v9**：

    项目工程化拆分 → 多知识库管理 → 多文档上传 → 向量检索 → 去重 → Ollama 生成答案 → 多轮对话
    """)

    st.divider()

    # =========================
    # 0. 知识库选择
    # =========================

    st.subheader("0. 知识库选择")

    knowledge_bases = list_knowledge_bases()

    if st.session_state.current_kb not in knowledge_bases:
        st.session_state.current_kb = "default"

    previous_kb = st.session_state.current_kb

    selected_kb = st.selectbox(
        "选择当前知识库",
        knowledge_bases,
        index=knowledge_bases.index(st.session_state.current_kb),
    )

    if selected_kb != previous_kb:
        st.session_state.current_kb = selected_kb
        st.session_state.messages = []
        st.info("已切换知识库，当前对话已清空。")
        st.rerun()

    current_kb = st.session_state.current_kb

    col_kb_1, col_kb_2 = st.columns([2, 1])

    with col_kb_1:
        new_kb_name = st.text_input(
            "新建知识库名称",
            placeholder="例如 robot_arm / papers / competition",
        )

    with col_kb_2:
        if st.button("创建并切换知识库"):
            if not new_kb_name.strip():
                st.warning("请输入知识库名称。")
            else:
                created_name = create_knowledge_base(new_kb_name)
                st.session_state.current_kb = created_name
                st.session_state.messages = []
                st.success(f"已创建并切换到知识库：{created_name}")
                st.rerun()

    st.info(f"当前使用的知识库：{current_kb}")

    st.divider()

    # =========================
    # 侧边栏：参数设置
    # =========================

    with st.sidebar:
        st.header("参数设置")

        st.write(f"当前知识库：**{current_kb}**")

        answer_mode = st.radio(
            "回答模式",
            ["简易回答", "Ollama 生成回答"],
            index=1,
        )

        top_k = st.slider(
            "返回相关片段数量",
            min_value=1,
            max_value=8,
            value=3,
        )

        distance_threshold = st.slider(
            "相关性过滤阈值 distance",
            min_value=0.5,
            max_value=3.0,
            value=1.5,
            step=0.1,
        )

        dedup_threshold = st.slider(
            "去重相似度阈值",
            min_value=0.5,
            max_value=0.95,
            value=0.75,
            step=0.05,
        )

        show_debug = st.checkbox(
            "显示 Prompt 调试信息",
            value=False,
        )

        if st.button("清空当前对话"):
            st.session_state.messages = []
            st.rerun()

    # =========================
    # 1. 当前知识库状态
    # =========================

    st.subheader("1. 当前知识库状态")

    stats = get_knowledge_base_stats(current_kb)

    col_status_1, col_status_2 = st.columns([1, 1])

    with col_status_1:
        st.metric("当前知识库片段数量", stats["count"])

    with col_status_2:
        st.metric("当前知识库文件数量", stats["source_count"])

    if stats["sources"]:
        with st.expander("查看当前知识库文件列表", expanded=False):
            for source in stats["sources"]:
                st.write(f"- {source}")
    else:
        st.info("当前知识库为空。你可以上传 txt / PDF 文档并建立索引。")

    st.caption(f"当前知识库路径：{get_kb_dir(current_kb)}")

    st.divider()

    # =========================
    # 2. 上传新文档
    # =========================

    st.subheader("2. 上传新文档或追加到当前知识库")

    uploaded_files = st.file_uploader(
        "上传一个或多个 txt / PDF 文档",
        type=["txt", "pdf"],
        accept_multiple_files=True,
    )

    document_items = []

    if uploaded_files:
        with st.spinner("正在读取上传文件..."):
            document_items, failed_files = read_uploaded_files(uploaded_files)

        if document_items:
            sources = sorted(set(item["source"] for item in document_items))

            st.success(
                f"文件读取成功：共读取 {len(sources)} 个文件，"
                f"{len(document_items)} 个文档单元。"
            )

            with st.expander("查看本次上传文件列表和内容预览"):
                for source in sources:
                    source_items = [item for item in document_items if item["source"] == source]
                    preview_text = "\n\n".join(
                        item["text"][:500]
                        for item in source_items[:2]
                    )

                    st.markdown(f"### {source}")
                    st.write(preview_text)

        if failed_files:
            st.warning(
                "以下文件读取失败或没有可提取文本："
                + ", ".join(failed_files)
            )

    else:
        st.info(
            "没有上传新文档。你仍然可以直接在下面聊天，系统会基于当前知识库检索。"
        )

    col_index_1, col_index_2, col_index_3 = st.columns([1, 1, 1])

    with col_index_1:
        index_mode = st.radio(
            "索引模式",
            ["重建当前知识库", "追加到当前知识库"],
            horizontal=False,
        )

    with col_index_2:
        if st.button("建立 / 更新文档索引"):
            if not document_items:
                st.warning("没有上传可索引的新文档。")
            else:
                with st.spinner("正在切分文档并建立向量索引..."):
                    if index_mode == "重建当前知识库":
                        deleted_count = clear_vector_db(current_kb)
                        if deleted_count > 0:
                            st.info(f"已先清空当前知识库，删除 {deleted_count} 个片段。")

                    count = add_document_items_to_vector_db(document_items, current_kb)

                st.success(f"索引更新完成，本次写入 {count} 个文本片段。")
                st.info("如果页面上的知识库状态没有立即刷新，请刷新页面。")

    with col_index_3:
        if st.button("清空当前知识库"):
            deleted_count = clear_vector_db(current_kb)

            if deleted_count > 0:
                st.success(f"当前知识库已清空，共删除 {deleted_count} 个文本片段。")
                st.session_state.messages = []
                st.info("当前对话也已清空。如果状态没有立即刷新，请刷新页面。")
            else:
                st.info("当前知识库已经是空的。")

    st.divider()

    # =========================
    # 3. 多轮对话
    # =========================

    st.subheader("3. 当前知识库文档问答聊天")

    if not st.session_state.messages:
        st.info(
            "你可以先问：What is RAG? "
            "然后继续追问：What does it combine?"
        )

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.write(message["content"])

    user_query = st.chat_input("请输入你的问题，例如：What is RAG?")

    if user_query:
        history_before = st.session_state.messages.copy()

        st.session_state.messages.append(
            {
                "role": "user",
                "content": user_query,
            }
        )

        with st.chat_message("user"):
            st.write(user_query)

        with st.chat_message("assistant"):
            with st.spinner("正在生成回答..."):
                result = run_rag_answer(
                    user_query=user_query,
                    messages=history_before,
                    answer_mode=answer_mode,
                    top_k=top_k,
                    distance_threshold=distance_threshold,
                    dedup_threshold=dedup_threshold,
                    kb_name=current_kb,
                )

            if result["error"]:
                answer = result["error"]
                st.warning(answer)
            else:
                answer = result["full_answer"]

                if show_debug:
                    debug = result["debug"]

                    with st.expander("调试信息：检索与 Prompt", expanded=False):
                        st.write(f"当前知识库：{debug['kb_name']}")
                        st.write(
                            f"检索到 {debug['docs_count']} 个片段，"
                            f"其中 {debug['filtered_docs_count']} 个片段通过相关性过滤，"
                            f"去重后 {debug['docs_for_answer_count']} 个片段用于生成答案。"
                        )

                        st.markdown("#### 实际用于检索的 query")
                        st.code(debug["search_query"], language="text")

                        st.markdown("#### 最终传给 Ollama 的文档上下文")
                        st.code(debug["context_preview"], language="text")

                        st.markdown("#### 最终传给 Ollama 的完整 Prompt")
                        st.code(debug["prompt"], language="text")

                st.write(answer)

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": answer,
            }
        )

    st.divider()

    st.info("""
    RAG v9 流程：

    页面层 app.py → 文档读取 document_loader.py → 文本切分 text_splitter.py → 向量库 vector_store.py → RAG 主流程 rag_engine.py → Ollama 调用 llm_client.py。

    测试建议：
    1. 先确认知识库列表能正常显示。
    2. 上传 Machine.txt 到 default 知识库。
    3. 建立索引后问：What is RAG?
    4. 再追问：What does it combine?
    """)


if __name__ == "__main__":
    main()