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
import re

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

    # 兼容旧表：缺列自动补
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

    # 注意：这里必须是 150 字符切分，不要传 length_function
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=150,
        chunk_overlap=30,
        separators=["\n\n", "\n", "。", "！", "？", " ", ""]
    )
    chunks = text_splitter.split_text(document_text)
    collection.add(documents=chunks, ids=[str(i) for i in range(len(chunks))])
    print(f"✅ 解析并入库完成！共存入 {len(chunks)} 个文本块。")
else:
    print(f"✅ 发现历史数据库！已加载 {collection.count()} 个文本块。")


# ================= 混合检索：向量 + 关键词兜底 =================
def retrieve_context(question: str, n_results: int = 4) -> str:
    # 1. 纯向量检索
    results = collection.query(query_texts=[question], n_results=n_results)
    chunks = list(results["documents"][0]) if results and results.get("documents") else []

    # 2. 从问题中抽取数字/英文/中文2-gram，做关键词兜底
    clean_q = re.sub(r"[^\u4e00-\u9fa5A-Za-z0-9%]+", " ", question)
    stop_grams = {
        "公司", "什么", "哪些", "多少", "怎么", "如何", "是否", "包括",
        "方面", "取得", "成果", "累计", "获得", "产品", "服务", "覆盖",
        "德塔", "塔森", "森特"
    }

    terms = set()
    for word in clean_q.split():
        if re.fullmatch(r"[A-Za-z0-9%]+", word):
            if len(word) >= 2:
                terms.add(word)
        else:
            if len(word) <= 2:
                if word not in stop_grams:
                    terms.add(word)
            else:
                for i in range(len(word) - 1):
                    g = word[i:i + 2]
                    if g not in stop_grams:
                        terms.add(g)

    all_data = collection.get()
    all_docs = all_data.get("documents", []) if isinstance(all_data, dict) else []

    seen = set(chunks)
    scored = []
    for doc in all_docs:
        if not doc or doc in seen:
            continue
        score = sum(1 for t in terms if t in doc)
        if score > 0:
            scored.append((score, doc))

    scored.sort(key=lambda x: x[0], reverse=True)
    # 最多补 2 个关键词命中的块
    for _, doc in scored[:2]:
        chunks.append(doc)

    return "\n".join(chunks)


# ================= 定义接口 =================
class QuestionRequest(BaseModel):
    question: str


@app.post("/ask")
def ask_rag(request: QuestionRequest):
    context = retrieve_context(request.question, n_results=4)

    prompt = f"""
    你是严谨的企业助手。请优先且严格根据【参考资料】回答问题。
    如果参考资料中已有相关信息，即使信息不完整，也请基于已有资料归纳回答，未涵盖部分可注明“资料未完整说明”。
    只有当参考资料与问题完全无关时，才回答“资料中未提及”。
    禁止编造参考资料之外的结论。
    
    【参考资料】：
    {context}
    
    【客户问题】：
    {request.question}
    """


    response = client_llm.chat.completions.create(
        model=str(os.getenv("LLM_MODEL", "deepseek-chat")),
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,   # 知识库问答要稳定、忠实资料
        max_tokens=800,    # 给输出留预算，防止超长/浪费
        timeout=30
    )

    answer = response.choices[0].message.content

    usage = response.usage
    prompt_tokens = usage.prompt_tokens if usage else 0
    completion_tokens = usage.completion_tokens if usage else 0
    total_tokens = usage.total_tokens if usage else 0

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