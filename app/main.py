import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from .config import SOURCE_NAME
from .schemas import QuestionRequest
from .db import init_db, save_history, get_recent_history
from .rag import rag_service
from .llm import call_llm

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s"
)
logger = logging.getLogger("api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("服务启动，初始化数据库与知识库...")
    init_db()
    rag_service.init()
    logger.info("初始化完成")
    yield
    logger.info("服务关闭")


app = FastAPI(
    title="星辰科技 RAG 智能客服 - 企业版",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.post("/ask")
def ask_rag(request: QuestionRequest):
    try:
        context = rag_service.retrieve_context(request.question, n_results=4)

        prompt = f"""
        你是严谨的企业助手。请优先且严格根据【参考资料】回答问题。
        如果参考资料中已有相关信息，即使信息不完整，也请基于已有资料归纳回答，未涵盖部分可注明“资料未完整说明”。
        回答关键结论时，请标注依据来源，格式例如：（来源：{SOURCE_NAME}）。
        只有当参考资料与问题完全无关时，才回答“资料中未提及”。
        禁止编造参考资料之外的结论。
        
        【参考资料】：
        {context}
        
        【客户问题】：
        {request.question}
        """

        answer, prompt_tokens, completion_tokens, total_tokens = call_llm(prompt)
    except Exception as e:
        logger.exception("问答处理失败：%s", e)
        raise HTTPException(
            status_code=502,
            detail="模型服务暂时不可用，请稍后重试"
        )

    save_history(
        request.question,
        answer,
        prompt_tokens,
        completion_tokens,
        total_tokens
    )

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
            {
                "name": SOURCE_NAME,
                "chunks": rag_service.get_chunk_count(),
                "status": "已解析"
            }
        ]
    }


@app.get("/history")
def get_history():
    return {"history": get_recent_history(limit=10)}