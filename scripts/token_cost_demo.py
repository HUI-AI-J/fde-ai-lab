import os
import pymupdf as fitz
import tiktoken
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(
    base_url=os.getenv("LLM_BASE_URL"),
    api_key=os.getenv("LLM_API_KEY"),
)

PDF_PATH = "data/DTCT德塔森特样本册2025.10.pdf"

# 1. 解析 PDF
doc = fitz.open(PDF_PATH)
text = ""
for page in doc:
    text += page.get_text() + "\n"
doc.close()

char_count = len(text)
print(f"PDF 解析字符数：{char_count}")

# 2. 用 tiktoken 估算 Token
# 你刚才已经跑通过 gpt-4，用 cl100k_base 最稳
enc = tiktoken.get_encoding("cl100k_base")
estimated_tokens = len(enc.encode(text))
print(f"tiktoken 估算 Token：{estimated_tokens}")
print(f"平均每字符约：{estimated_tokens / max(char_count, 1):.2f} token")

# 3. 真实调用一次 DeepSeek，打印 response.usage
print("\n正在调用 DeepSeek 获取真实 usage...")
response = client.chat.completions.create(
    model=str(os.getenv("LLM_MODEL", "deepseek-chat")),
    messages=[
        {"role": "user", "content": "用一句话解释什么是RAG。"}
    ],
    timeout=30,
)

print("真实回答：")
print(response.choices[0].message.content)

usage = response.usage
print("\n真实 usage：")
print(f"prompt_tokens：{usage.prompt_tokens}")
print(f"completion_tokens：{usage.completion_tokens}")
print(f"total_tokens：{usage.total_tokens}")

# 4. 假设把整本 PDF 全塞进去，估算成本
# 注意：价格只是示例，以你 DeepSeek 控制台实际价格为准
PRICE_INPUT_PER_1M = 2.0    # 元 / 百万输入 token，示例值
PRICE_OUTPUT_PER_1M = 8.0   # 元 / 百万输出 token，示例值

estimated_input_cost = estimated_tokens / 1_000_000 * PRICE_INPUT_PER_1M
# 假设模型回答 500 token
estimated_output_cost = 500 / 1_000_000 * PRICE_OUTPUT_PER_1M
estimated_total_cost = estimated_input_cost + estimated_output_cost

print("\n全量塞 PDF 成本估算：")
print(f"输入 token 约：{estimated_tokens}")
print(f"输入成本约：{estimated_input_cost:.6f} 元")
print(f"输出成本约：{estimated_output_cost:.6f} 元")
print(f"单次总成本约：{estimated_total_cost:.6f} 元")

# 5. 检查上下文风险
# 常见模型上下文 32K / 64K / 128K，这里按 64K 举例
CONTEXT_LIMIT = 64000
if estimated_tokens > CONTEXT_LIMIT:
    print(f"\n⚠️ 警告：估算 Token {estimated_tokens} 超过示例上下文 {CONTEXT_LIMIT}，全塞会报错。")
else:
    print(f"\n✅ 估算 Token {estimated_tokens} 未超过示例上下文 {CONTEXT_LIMIT}。")