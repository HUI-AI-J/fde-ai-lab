import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(
    base_url=os.getenv("LLM_BASE_URL"),
    api_key=os.getenv("LLM_API_KEY"),
)

def get_answer_from_rag(question):
    print(f"客户提问：{question}")
    
    # 1. 检索（Retrieval）：去本地读公司文档
    file_path = os.path.join("data", "company_policy.txt")
    with open(file_path, "r", encoding="utf-8") as f:
        document_text = f.read()
        
    # 我们稍微“作弊”一下，用最简单的关键词匹配（真实企业会用向量检索）
    # 如果问题里有“交通”，我们就只把交通那条拿出来，模拟“精准检索”
    context = ""
    if "住宿" in question or "酒店" in question:
        context = "第一条：出差住宿标准：一线城市（北上广深）每晚不超过 600 元；二线城市每晚不超过 400 元。"
    elif "交通" in question or "打车" in question:
        context = "第二条：市内交通费：员工出差期间，乘坐出租车或网约车，每天限额 100 元，需提供电子发票。"
    elif "补贴" in question or "餐费" in question:
        context = "第三条：差旅补贴：出差期间每人每天补贴 150 元餐费，无需发票。"
    else:
        context = document_text # 如果没匹配到，就把整本书给它

    print(f"【检索到的参考资料】：\n{context}\n")

    # 2. 增强（Augmentation）：把查到的资料和问题拼在一起
    prompt = f"""
    你是一个严谨的企业行政助手。
    请严格根据我提供的【参考资料】来回答问题。
    如果资料里没有答案，请直接说“公司规定中未提及”，绝对不允许自己编造。
    
    【参考资料】：
    {context}
    
    【客户问题】：
    {question}
    """

    # 3. 生成（Generation）：交给大模型
    response = client.chat.completions.create(
        model=str(os.getenv("LLM_MODEL", "deepseek-chat")),
        messages=[{"role": "user", "content": prompt}]
    )
    
    answer = response.choices[0].message.content
    print(f"AI 回答：{answer}")
    print("-" * 50)

if __name__ == "__main__":
    # 测试一下
    get_answer_from_rag("我下周去上海出差，酒店最多能报多少钱？")
    get_answer_from_rag("我在深圳打车一天能报销多少？")
    get_answer_from_rag("公司有没有给员工配电脑？") # 这个问题资料里没有，测试它会不会瞎编