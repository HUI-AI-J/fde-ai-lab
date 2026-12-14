import os
import chromadb
from langchain_text_splitters import RecursiveCharacterTextSplitter
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

# 连上大模型
client_llm = OpenAI(
    base_url=os.getenv("LLM_BASE_URL"),
    api_key=os.getenv("LLM_API_KEY"),
)

# ================= 第一步：读取与切分（Chunking） =================
print("1. 正在读取文档并切分...")
with open("data/company_policy.txt", "r", encoding="utf-8") as f:
    document_text = f.read()

# 企业里的 PDF 通常很长，必须切碎。这里我们按 100 字一段切，允许 20 字重叠（防止上下文断开）
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=100, 
    chunk_overlap=20,
    separators=["\n\n", "\n", "。", "！", "？", " ", ""]
)
chunks = text_splitter.split_text(document_text)
print(f"   -> 成功切分为 {len(chunks)} 个文本块！")

# ================= 第二步：存入向量数据库 =================
print("2. 正在把文本变成向量并存入数据库...")
# 启动 Chroma 数据库（在内存里运行）
# 启动 Chroma 数据库
chroma_client = chromadb.Client()

# 【核心修改】用国内镜像下载更强大的中文开源向量模型（BAAI/bge-small-zh）
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
# 这里会自动去你刚才设置的 hf-mirror.com 镜像下载，速度起飞！
embedding_func = SentenceTransformerEmbeddingFunction(model_name="BAAI/bge-small-zh-v1.5")

# 把模型绑定到我们的集合上
collection = chroma_client.create_collection(
    name="company_policy",
    embedding_function=embedding_func # 告诉数据库：用这个中文模型 # type: ignore
)

# 把切好的文本塞进去。注意：Chroma 会自动在后台调用本地模型，把文字变成向量
collection.add(
    documents=chunks,
    ids=[str(i) for i in range(len(chunks))] # 给每个碎块发个身份证号
)
print("   -> 入库成功！\n")

# ================= 第三步：检索与生成 =================
def ask_rag(question):
    print(f"【客户提问】：{question}")
    
    # 1. 检索：去数据库里找最像的 2 个碎块（哪怕词不一样也能找到）
    results = collection.query(
        query_texts=[question],
        n_results=2 
    )
    
    # 把找到的 2 个碎块拼起来，作为参考资料
    context = "\n".join(results['documents'][0]) # type: ignore
    print(f"  👉 数据库检索到的参考资料：\n{context}")

    # 2. 增强与生成：丢给大模型
    prompt = f"""
    你是一个严谨的行政助手。请严格根据以下【参考资料】回答问题。
    如果资料里没有，直接回答“公司规定中未提及”，绝对不许编造。
    
    【参考资料】：
    {context}
    
    【客户问题】：
    {question}
    """
    
    response = client_llm.chat.completions.create(
        model=os.getenv("LLM_MODEL", "deepseek-chat"),
        messages=[{"role": "user", "content": prompt}]
    )
    
    print(f"  🤖 AI 回答：{response.choices[0].message.content}")
    print("-" * 60)

if __name__ == "__main__":
    # 测试 1：用词和文档里一模一样
    ask_rag("我下周去上海出差，酒店最多能报多少钱？")
    
    # 测试 2：用词和文档【完全不一样】，看看向量检索的威力！
    # 文档里写的是“出租车或网约车”，我们问“打的和滴滴”
    ask_rag("如果在外面打的和坐滴滴，一天能报销多少？") 
    
    # 测试 3：问一个没有的问题
    ask_rag("公司配 Mac 电脑吗？")