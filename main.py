import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import chromadb
import pymupdf as fitz
from langchain_text_splitters import RecursiveCharacterTextSplitter
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from dotenv import load_dotenv
from openai import OpenAI
import sqlite3
import datetime
import tiktoken

enc = tiktoken.get_encoding("cl100k_base")

def token_len(text: str) -> int:
    return len(enc.encode(text))

load_dotenv()

client_llm = OpenAI(
    base_url=os.getenv("LLM_BASE_URL"),
    api_key=os.getenv("LLM_API_KEY"),
)

app = FastAPI(title="星辰科技 RAG 智能客服 - 企业版")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ================= 初始化 SQLite 数据库 =================
def init_db():
    conn = sqlite3.connect("qa_history.db")
    cursor = conn.cursor()

    cursor.execute('''
        CREATE TABLE IF NOT EXISTS history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            time TEXT,
            question TEXT,
            answer TEXT,
            prompt_tokens INTEGER DEFAULT 0,
            completion_tokens INTEGER DEFAULT 0,
            total_tokens INTEGER DEFAULT 0
        )
    ''')

    # 兼容你之前已经建过的旧表：缺列就自动补上
    for col in ["prompt_tokens", "completion_tokens", "total_tokens"]:
        try:
            cursor.execute(f"ALTER TABLE history ADD COLUMN {col} INTEGER DEFAULT 0")
        except sqlite3.OperationalError:
            pass

    conn.commit()
    conn.close()


init_db()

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
        chunk_size=250,
        chunk_overlap=50,
        length_function=token_len,
        separators=["\n\n", "\n", "。", "！", "？", " ", ""]
    )
    chunks = text_splitter.split_text(document_text)
    collection.add(documents=chunks, ids=[str(i) for i in range(len(chunks))])
    print(f"✅ 解析并入库完成！共存入 {len(chunks)} 个文本块。")
else:
    print(f"✅ 发现历史数据库！已加载 {collection.count()} 个文本块。")


# ================= 定义接口 =================
class QuestionRequest(BaseModel):
    question: str


@app.post("/ask")
def ask_rag(request: QuestionRequest):
    results = collection.query(query_texts=[request.question], n_results=3)
    context = "\n".join(results['documents'][0])  # type: ignore

    prompt = f"""
    你是一个严谨的助手。请严格根据以下【参考资料】回答问题。
    如果资料里没有，直接回答“资料中未提及”，绝对不许编造。
    
    【参考资料】：
    {context}
    
    【客户问题】：
    {request.question}
    """

    response = client_llm.chat.completions.create(
        model=str(os.getenv("LLM_MODEL", "deepseek-chat")),
        messages=[{"role": "user", "content": prompt}],
        timeout=30
    )

    answer = response.choices[0].message.content

    # 👇 这 4 行就加在这里：拿到 response 之后，写数据库之前 👇
    usage = response.usage
    prompt_tokens = usage.prompt_tokens if usage else 0
    completion_tokens = usage.completion_tokens if usage else 0
    total_tokens = usage.total_tokens if usage else 0
    # 👆 ================================================ 👆

    conn = sqlite3.connect("qa_history.db")
    cursor = conn.cursor()
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cursor.execute(
        "INSERT INTO history (time, question, answer, prompt_tokens, completion_tokens, total_tokens) VALUES (?, ?, ?, ?, ?, ?)",
        (now, request.question, answer, prompt_tokens, completion_tokens, total_tokens)
    )
    conn.commit()
    conn.close()

    return {
        "answer": answer,
        "context": context,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens
    }


@app.get("/documents")
def get_documents():
    return {
        "documents": [
            {"name": "DTCT德塔森特样本册2025.10.pdf", "chunks": collection.count(), "status": "已解析"}
        ]
    }


@app.get("/history")
def get_history():
    conn = sqlite3.connect("qa_history.db")
    cursor = conn.cursor()
    cursor.execute(
        "SELECT time, question, answer, prompt_tokens, completion_tokens, total_tokens FROM history ORDER BY id DESC LIMIT 10"
    )
    rows = cursor.fetchall()
    conn.close()

    history_list = []
    for row in rows:
        history_list.append({
            "time": row[0],
            "question": row[1],
            "answer": row[2],
            "prompt_tokens": row[3],
            "completion_tokens": row[4],
            "total_tokens": row[5],
        })
    return {"history": history_list}