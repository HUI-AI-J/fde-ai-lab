import os
# 这两行必须在最前面，强制断网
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

load_dotenv()

# 1. 连上大模型
client_llm = OpenAI(
    base_url=os.getenv("LLM_BASE_URL"),
    api_key=os.getenv("LLM_API_KEY"),
)

app = FastAPI(title="星辰科技 RAG 智能客服 - 企业版")

# 2. 解决前端跨域问题
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ================= 核心初始化 =================
print("⏳ 正在初始化系统，请稍候...")

# 持久化存储
chroma_client = chromadb.PersistentClient(path="./chroma_db")

# 👇 【关键修复】这里是你漏掉的模型初始化，并且加了强制本地加载参数 👇
embedding_func = SentenceTransformerEmbeddingFunction(
    model_name="BAAI/bge-small-zh-v1.5",
    local_files_only=True 
)
# 👆 ======================================================== 👆

# 获取或创建集合
collection = chroma_client.get_or_create_collection(
    name="company_policy", 
    embedding_function=embedding_func
)

# 检查数据库是不是空的
if collection.count() == 0:
    print("📂 数据库为空，开始读取 PDF 并建立知识库...")
    
    document_text = ""
    doc = fitz.open("data/DTCT德塔森特样本册2025.10.pdf")
    
    for page in doc:
        document_text += page.get_text() + "\n"
        
    doc.close()
    
    print("----- 提取出的前300字 -----")
    print(document_text[:300])
    print("---------------------------")

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=150, chunk_overlap=30, separators=["\n\n", "\n", "。", "！", "？", " ", ""]
    )
    chunks = text_splitter.split_text(document_text)
    
    collection.add(documents=chunks, ids=[str(i) for i in range(len(chunks))])
    print(f"✅ 解析并入库完成！共存入 {len(chunks)} 个文本块。")
else:
    print(f"✅ 发现历史数据库！已加载 {collection.count()} 个文本块，无需重新解析。")

# ================= 定义接口 =================
class QuestionRequest(BaseModel):
    question: str

@app.post("/ask")
def ask_rag(request: QuestionRequest):
    results = collection.query(query_texts=[request.question], n_results=2)
    context = "\n".join(results['documents'][0])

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
        messages=[{"role": "user", "content": prompt}]
    )
    
    return {"answer": response.choices[0].message.content}