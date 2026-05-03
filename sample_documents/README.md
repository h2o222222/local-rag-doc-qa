# Local RAG Document QA Demo

这是一个本地 RAG 文档问答项目，支持 TXT/PDF 上传、多知识库管理、Chroma 向量检索、Ollama 本地模型回答和多轮追问。

## 1. 项目结构

```text
rag-doc-qa-demo/
├── app.py
├── config.py
├── utils.py
├── document_loader.py
├── text_splitter.py
├── vector_store.py
├── llm_client.py
├── rag_engine.py
├── requirements.txt
├── README.md
├── .gitignore
└── knowledge_bases/
```

各文件作用：

```text
app.py              Streamlit 页面层
document_loader.py  读取 txt / PDF
text_splitter.py    文本切分
vector_store.py     Chroma 向量库和 embedding
rag_engine.py       RAG 检索、去重、Prompt 和问答主流程
llm_client.py       调用 Ollama
utils.py            知识库路径、名称清理、引用格式化
config.py           模型名、数据库路径等配置
```

## 2. 安装依赖

建议使用 Python 3.11 虚拟环境。

```cmd
cd /d E:\ml-projects\rag-doc-qa-demo
py -3.11 -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

如果你之前已经创建过 `.venv`，只需要：

```cmd
.\.venv\Scripts\activate
pip install -r requirements.txt
```

## 3. 准备 Ollama 模型

先确认 Ollama 已安装，然后下载一个小模型：

```cmd
ollama pull qwen2.5:0.5b
```

测试：

```cmd
ollama run qwen2.5:0.5b
```

退出：

```text
/bye
```

## 4. 运行项目

```cmd
cd /d E:\ml-projects\rag-doc-qa-demo
.\.venv\Scripts\activate
set STREAMLIT_SERVER_FILE_WATCHER_TYPE=none
python -m streamlit run app.py --server.port 8502
```

浏览器打开：

```text
http://localhost:8502
```

## 5. 推荐测试流程

### 测试 default 知识库

1. 选择 `default` 知识库。
2. 上传 `machine_learning_rag.txt` 和 `machine_learning_rag.pdf`。
3. 选择 `重建当前知识库`。
4. 点击 `建立 / 更新文档索引`。
5. 问：`What is RAG?`
6. 追问：`What does it combine?`
7. 追问：`What does it retrieve first?`

### 测试 robot_arm 知识库

1. 创建并切换到 `robot_arm` 知识库。
2. 上传 `robot_arm_control.txt` 和 `robot_arm_control.pdf`。
3. 选择 `重建当前知识库`。
4. 点击 `建立 / 更新文档索引`。
5. 问：`What is homing in the robot arm project?`
6. 追问：`Why is it important?`
7. 追问：`What controller is used for joint control?`

## 6. 注意事项

- 当前 PDF 读取方式适合“可复制文字”的 PDF。
- 扫描图片版 PDF 暂时无法读取，需要后续加入 OCR。
- 如果切换知识库，当前聊天记录会自动清空。
- 如果只是增加新资料，选择“追加到当前知识库”。
- 如果换了一批完全不同的资料，选择“重建当前知识库”。

## 7. Git 初始化

第一次提交：

```cmd
git init
git add .
git commit -m "Initial local RAG document QA project"
```

查看状态：

```cmd
git status
```
