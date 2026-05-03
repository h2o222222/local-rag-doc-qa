@echo off
cd /d E:\ml-projects\rag-doc-qa-demo
call .\.venv\Scripts\activate
set STREAMLIT_SERVER_FILE_WATCHER_TYPE=none
python -m streamlit run app.py --server.port 8502
pause