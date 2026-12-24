# 星辰科技 RAG 智能客服（FDE 实战项目）

基于 FastAPI + Chroma + 中文向量模型 + DeepSeek 的企业级知识库问答系统，支持真实 PDF 解析、混合检索、防幻觉约束、来源标注、Token 成本统计、22 题自动化评估，以及 Vue 后台看板。

## 技术栈

- 后端：Python 3.12 / FastAPI / Uvicorn / Pydantic
- 大模型：OpenAI 兼容接口（DeepSeek）
- RAG：Chroma 持久化向量库 / BAAI/bge-small-zh-v1.5 / PyMuPDF / RecursiveCharacterTextSplitter
- 存储：SQLite（问答历史与 Token 消耗）
- 前端：Vue + Element UI（基于 vue-element-admin 扩展 RagDashboard）
- 工程化：venv / requirements.txt / logging / 异常兜底 / pytest / Git

## 核心能力

1. **真实 PDF 解析与持久化**：使用 PyMuPDF 提取商业样本册文本，按 150 字符切分（overlap 30），存入 Chroma 持久化目录，重启不重复解析。
2. **混合检索**：向量 Top4 + 关键词/数字 2-gram 兜底，解决专利数、奖项资质等专有名词/数字召回弱的问题。
3. **防幻觉与拒答**：Prompt 约束仅依据参考资料回答；资料无关时明确“未提及”；资料不完整时归纳并注明未完整说明。
4. **来源可溯源**：检索上下文带 `[来源: 文件名]`，回答标注来源；评估集中来源引用率 100%。
5. **生成参数控制**：知识库问答固定 `temperature=0.0`、`max_tokens=800`，兼顾稳定与输出预算。
6. **Token 与成本统计**：读取 `response.usage` 记录每次 `prompt_tokens / completion_tokens / total_tokens`，写入 SQLite 并在看板展示。
7. **自动化评估与迭代**：22 题自建评估集（含无答案拒答题），支持 pass / retrieval_fail / generation_fail / answer_incorrect / hallucination 归因，记录了从 68.18% 到 100% 的五轮优化过程。

## 评估结果（当前基线）

- 测试集：22 题（14 道有答案 + 8 道无答案）
- 准确率：**100.0%**（22/22）
- 召回失败：0
- 生成失败：0
- 回答未命中：0
- 幻觉风险：0
- 来源引用率：**100.0%**（14/14）
- faithfulness 风险：0
- 平均每次消耗：约 675.8 tokens
- 平均单次成本：约 0.001896 元

> 优化轨迹：150字符+n2 68.18% → n4 72.73% → 250token切分 68.18%（成本高不划算，回退）→ 校准评估 77.27% → 混合检索+Prompt放宽 100% → 来源标注与参数锁定后保持 100%。

## 项目结构

```text
fde-ai-lab/
  app/               # 分层后的后端代码
    config.py        # 路径、模型、密钥配置
    schemas.py       # Pydantic 请求校验
    db.py            # SQLite 历史与 Token 记录
    rag.py           # Chroma、切分、混合检索、来源标签
    llm.py           # 大模型调用与 usage 解析
    main.py          # FastAPI 路由与 lifespan
  eval/              # 评估脚本、题库与报告
  tests/             # pytest 单元测试
  scripts/           # Token 成本演示、PDF 关键词检查
  data/              # 文档目录（不提交 Git）
  main.py            # 薄入口：from app.main import app
  .env.example       # 环境变量模板
  requirements.txt   # 依赖清单
```

Vue RagDashboard / Swagger /docs
        │  POST /ask {"question": "..."}
        ▼
FastAPI (/ask)
        │
        ├─ RagService: 向量检索 Top4 + 关键词兜底 → 带 [来源] 的 context
        │
        ├─ Prompt: 严格依据参考资料 + 标注来源 + 防幻觉拒答
        │
        ├─ LLM: DeepSeek (temperature=0.0, max_tokens=800) → answer + usage
        │
        └─ SQLite: 保存 time / question / answer / prompt_tokens / completion_tokens / total_tokens
        ▼
返回 JSON: answer / context / tokens

## 架构流程

```text
Vue RagDashboard / Swagger /docs
        │  POST /ask {"question": "..."}
        ▼
FastAPI (/ask)
        │
        ├─ RagService: 向量检索 Top4 + 关键词兜底 → 带 [来源] 的 context
        │
        ├─ Prompt: 严格依据参考资料 + 标注来源 + 防幻觉拒答
        │
        ├─ LLM: DeepSeek (temperature=0.0, max_tokens=800) → answer + usage
        │
        └─ SQLite: 保存 time / question / answer / prompt_tokens / completion_tokens / total_tokens
        ▼
返回 JSON: answer / context / tokens
```

![1798080618021](image/README/1798080618021.png)
