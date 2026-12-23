import re
import logging
import chromadb
import pymupdf as fitz
from langchain_text_splitters import RecursiveCharacterTextSplitter
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

from .config import CHROMA_DIR, PDF_PATH, SOURCE_NAME

logger = logging.getLogger("rag")


class RagService:
    def __init__(self):
        self.collection = None

    def init(self):
        logger.info("初始化 Chroma 与向量模型...")
        chroma_client = chromadb.PersistentClient(path=CHROMA_DIR)
        embedding_func = SentenceTransformerEmbeddingFunction(
            model_name="BAAI/bge-small-zh-v1.5",
            local_files_only=True
        )
        self.collection = chroma_client.get_or_create_collection(
            name="company_policy",
            embedding_function=embedding_func
        )

        if self.collection.count() == 0:
            logger.info("数据库为空，开始读取 PDF 并建立知识库...")
            document_text = ""
            doc = fitz.open(str(PDF_PATH))
            for page in doc:
                document_text += page.get_text() + "\n"
            doc.close()

            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=150,
                chunk_overlap=30,
                separators=["\n\n", "\n", "。", "！", "？", " ", ""]
            )
            chunks = text_splitter.split_text(document_text)
            self.collection.add(
                documents=chunks,
                ids=[str(i) for i in range(len(chunks))]
            )
            logger.info("解析入库完成，共存入 %d 个文本块", len(chunks))
        else:
            logger.info("发现历史数据库，已加载 %d 个文本块", self.collection.count())

    def get_chunk_count(self):
        return self.collection.count() if self.collection else 0

    def retrieve_context(self, question: str, n_results: int = 4) -> str:
        results = self.collection.query(query_texts=[question], n_results=n_results)
        chunks = list(results["documents"][0]) if results and results.get("documents") else []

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

        all_data = self.collection.get()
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
        for _, doc in scored[:2]:
            chunks.append(doc)

        labeled_chunks = [f"[来源: {SOURCE_NAME}]\n{c}" for c in chunks]
        return "\n\n".join(labeled_chunks)


rag_service = RagService()