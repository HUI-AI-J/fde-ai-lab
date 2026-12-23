import logging
from openai import OpenAI
from .config import LLM_BASE_URL, LLM_API_KEY, LLM_MODEL

logger = logging.getLogger("llm")

client_llm = OpenAI(
    base_url=LLM_BASE_URL,
    api_key=LLM_API_KEY,
)


def call_llm(prompt: str):
    response = client_llm.chat.completions.create(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
        max_tokens=800,
        timeout=30
    )
    answer = response.choices[0].message.content
    usage = response.usage
    prompt_tokens = usage.prompt_tokens if usage else 0
    completion_tokens = usage.completion_tokens if usage else 0
    total_tokens = usage.total_tokens if usage else 0
    return answer, prompt_tokens, completion_tokens, total_tokens