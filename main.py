from fastapi import FastAPI
from pydantic import BaseModel
import os
import chromadb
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

# 2. 启动 FastAPI 服务
app = FastAPI(title="星辰科技 RAG 智能客服")

# ================= 核心初始化（只执行一次） =================
print("⏳ 正在初始化系统，请稍候...")
# 读取并切分文档
with open("data/company_policy.txt", "r", encoding="utf-8") as f:
    document_text = f.read()

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=100, chunk_overlap=20, separators=["\n\n", "\n", "。", "！", "？", " ", ""]
)
chunks = text_splitter.split_text(document_text)

# 启动 Chroma 并绑定中文向量模型
chroma_client = chromadb.Client()
embedding_func = SentenceTransformerEmbeddingFunction(model_name="BAAI/bge-small-zh-v1.5")
collection: chromadb.Collection = chroma_client.create_collection(name="company_policy", embedding_function=embedding_func) # type: ignore
collection.add(documents=chunks, ids=[str(i) for i in range(len(chunks))])
print("✅ 知识库加载完毕，服务已就绪！")

# ================= 定义接口 =================
class QuestionRequest(BaseModel):
    question: str

@app.post("/ask")
def ask_rag(request: QuestionRequest):
    # 第一步：检索（去数据库找资料）
    results = collection.query(query_texts=[request.question], n_results=2)
    context: str = "\n".join(results['documents'][0]) # type: ignore

    # 第二步：增强（拼装 Prompt）
    prompt = f"""
    你是一个严谨的行政助手。请严格根据以下【参考资料】回答问题。
    如果资料里没有，直接回答“公司规定中未提及”，绝对不许编造。
    
    【参考资料】：
    {context}
    
    【客户问题】：
    {request.question}
    """

    # 第三步：生成（让大模型回答）
    response = client_llm.chat.completions.create(
        model=str(os.getenv("LLM_MODEL", "deepseek-chat")),
        messages=[{"role": "user", "content": prompt}]
    )
    
    # 返回结果给网页
    return {"answer": response.choices[0].message.content}