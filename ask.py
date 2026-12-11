import os
from dotenv import load_dotenv
from openai import OpenAI

# 1. 读取保险柜里的密码
load_dotenv()

# 2. 连上大模型公司
client = OpenAI(
    base_url=os.getenv("LLM_BASE_URL"),
    api_key=os.getenv("LLM_API_KEY"),
)

# 3. 写个函数，把问题递给大模型，并拿回答案
def ask_ai(question):
    print(f"你问：{question}")
    
    response = client.chat.completions.create(
        model=str(os.getenv("LLM_MODEL", "deepseek-chat")),
        messages=[
            {"role": "user", "content": question}
        ]
    )
    
    # 提取大模型返回的文字
    answer = response.choices[0].message.content
    print(f"AI回答：{answer}")

# 4. 真正开始运行测试
if __name__ == "__main__":
    ask_ai("用一句话给一个完全没有技术背景的老板解释，什么是FDE")