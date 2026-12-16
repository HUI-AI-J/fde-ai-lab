import os

# 必须放在最前面：强制离线，避免启动时去连 HuggingFace
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import chromadb
import fitz
from langchain_text_splitters import RecursiveCharacterTextSplitter
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from dotenv import load_dotenv
from openai import OpenAI

import sqlite3
import datetime

load_dotenv()

# 1. 连上大模型
client_llm = OpenAI(
    base_url=os.getenv("LLM_BASE_URL"),
    api_key=os.getenv("LLM_API_KEY"),
)

app = FastAPI(title="星辰科技 RAG 智能客服 - 企业版")

# 2. 允许前端跨域访问
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ================= 3. SQLite 数据库（存问答历史） =================
def init_db():
    conn = sqlite3.connect("qa_history.db")
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            time TEXT,
            question TEXT,
            answer TEXT
        )
    """)
    conn.commit()
    conn.close()

init_db()

# ================= 4. 初始化 RAG 知识库 =================
print("⏳ 正在初始化系统，请稍候...")

chroma_client = chromadb.PersistentClient(path="./chroma_db")

embedding_func = SentenceTransformerEmbeddingFunction(
    model_name="BAAI/bge-small-zh-v1.5",
    local_files_only=True
)

collection = chroma_client.get_or_create_collection(
    name="company_policy",
    embedding_function=embedding_func
)

if collection.count() == 0:
    print("📂 数据库为空，开始读取 PDF 并建立知识库...")

    document_text = ""
    doc = fitz.open("data/DTCT德塔森特样本册2025.10.pdf")
    for page in doc:
        document_text += page.get_text() + "\n"
    doc.close()

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=150,
        chunk_overlap=30,
        separators=["\n\n", "\n", "。", "！", "？", " ", ""]
    )
    chunks = text_splitter.split_text(document_text)

    collection.add(
        documents=chunks,
        ids=[str(i) for i in range(len(chunks))]
    )
    print(f"✅ 解析并入库完成！共存入 {len(chunks)} 个文本块。")
else:
    print(f"✅ 发现历史数据库！已加载 {collection.count()} 个文本块，无需重新解析。")

# ================= 5. 接口定义 =================
class QuestionRequest(BaseModel):
    question: str


@app.post("/ask")
def ask_rag(request: QuestionRequest):
    # 5.1 检索
    results = collection.query(
        query_texts=[request.question],
        n_results=10
    )
    context = "\n".join(results["documents"][0])

    # 5.2 增强 Prompt
    prompt = f"""
    你是企业知识库助手。请严格根据以下【参考资料】回答问题。
    要求：
    1. 尽量使用参考资料中的具体产品、数字、行业、资质等信息；
    2. 用 1、2、3 分点回答，条理清晰；
    3. 如果参考资料只能回答一部分，请说明哪些部分资料未提及；
    4. 不要编造参考资料中没有的内容；
    5. 如果完全没有相关信息，直接回答“资料中未提及”。

    【参考资料】：
    {context}

    【客户问题】：
    {request.question}
    """

    # 5.3 调用大模型
    response = client_llm.chat.completions.create(
        model=str(os.getenv("LLM_MODEL", "deepseek-chat")),
        messages=[{"role": "user", "content": prompt}],
        timeout=30
    )
    answer = response.choices[0].message.content

    # 5.4 写入历史数据库
    conn = sqlite3.connect("qa_history.db")
    cursor = conn.cursor()
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cursor.execute(
        "INSERT INTO history (time, question, answer) VALUES (?, ?, ?)",
        (now, request.question, answer)
    )
    conn.commit()
    conn.close()

    return {"answer": answer, "context": context}


@app.get("/documents")
def get_documents():
    return {
        "documents": [
            {
                "name": "DTCT德塔森特样本册2025.10.pdf",
                "chunks": collection.count(),
                "status": "已解析"
            }
        ]
    }


@app.get("/history")
def get_history():
    conn = sqlite3.connect("qa_history.db")
    cursor = conn.cursor()
    cursor.execute(
        "SELECT time, question, answer FROM history ORDER BY id DESC LIMIT 10"
    )
    rows = cursor.fetchall()
    conn.close()

    history_list = []
    for row in rows:
        history_list.append({
            "time": row[0],
            "question": row[1],
            "answer": row[2]
        })

    return {"history": history_list}