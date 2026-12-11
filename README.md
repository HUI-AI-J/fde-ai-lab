# 星辰科技 AI 智能客服 (FDE 学习项目)

这是一个基于 FastAPI 和 RAG（检索增强生成）技术的企业级 AI 知识库问答系统。

## 🛠️ 技术栈

- 后端框架：FastAPI
- 大模型：DeepSeek API
- 向量数据库：Chroma
- 中文向量模型：BAAI/bge-small-zh-v1.5

## 🚀 核心功能

1. 自动读取并切分公司规章制度文档。
2. 具备中文语义检索能力（例如问“打滴滴”能精准匹配“出租车”规定）。
3. 严格的防幻觉约束（资料里没有的，绝不瞎编）。
4. 跨段落逻辑推理（自动计算节假日住宿费上浮 20%）。

## 💻 如何运行

1. 安装依赖：`pip install -r requirements.txt`（你可以顺手敲一下 `pip freeze > requirements.txt` 把依赖导出）
2. 配置 `.env` 文件（写入 API Key）。
3. 启动服务：`uvicorn main:app --reload`。
