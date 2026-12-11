from fastapi import FastAPI
from pydantic import BaseModel
import os
from dotenv import load_dotenv
from openai import OpenAI

# 1. 读密码（和昨天一样）
load_dotenv()

# 2. 启动 FastAPI 这个“服务员”
app = FastAPI(title="我的第一个AI服务")

# 3. 连上大模型
client = OpenAI(
    base_url=os.getenv("LLM_BASE_URL"),
    api_key=os.getenv("LLM_API_KEY"),
)

# 4. 规定客户传过来的“点菜单”格式：必须包含一个叫 question 的文本
class QuestionRequest(BaseModel):
    question: str

# 5. 设定一个接口路径（客人只要访问 /ask 这个网址，服务员就接待）
@app.post("/ask")
def ask_ai(request: QuestionRequest):
    # 把客户的问题发给大模型
    response = client.chat.completions.create(
        model=os.getenv("LLM_MODEL"),
        messages=[{"role": "user", "content": request.question}]
    )
    # 把大模型的回答打包成 JSON 格式，退回给客户
    return {"answer": response.choices[0].message.content}