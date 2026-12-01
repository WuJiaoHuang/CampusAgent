from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

import jwt
from fastapi import FastAPI, Header, HTTPException, Query
from pydantic import BaseModel, Field, create_model

from campus_agent.agent import AgentService
from campus_agent.agent.mcp_bridge import McpBridge
from campus_agent.config import Settings
from campus_agent.rag.documents import load_markdown_chunks
from campus_agent.rag.embeddings import BgeEmbedding
from campus_agent.rag.store import KnowledgeStore

settings = Settings()


class RetrieverAdapter:
    def __init__(self, store):
        self.store = store

    async def search(self, query: str, top_k: int = 3):
        if not 1 <= top_k <= 10:
            raise ValueError("top_k must be between 1 and 10")
        import asyncio

        if any(word in query for word in ("推荐", "搜索")) and not any(
            word in query for word in ("规则", "条件", "限制")
        ):
            return []
        if not any(word in query for word in (
            "如何", "怎么", "怎样", "条件", "规则", "限制", "要求", "多久", "截止",
            "为什么", "?", "？", "能否", "可以吗", "是否可以",
        )):
            return []
        if "取消" in query and "报名" in query:
            sources = {"cancellation_rules.md"}
        elif any(word in query for word in ("学习进度", "完成度", "图文", "视频", "完成课时")):
            sources = {"learning_rules.md", "faq.md"}
        elif "报名" in query:
            sources = {"enrollment_rules.md"}
        elif any(word in query for word in ("目录", "章节", "课时", "培训详情")):
            sources = {"faq.md"}
        else:
            return []
        results = await asyncio.to_thread(self.store.search, query, min(self.store.count(), 16))
        results = [
            item for item in results
            if item.source_path in sources and item.source_refs and item.distance <= 0.5
        ][:top_k]
        return [
            {
                "text": item.text,
                "distance": item.distance,
                "source_path": item.source_path,
                "heading_path": item.heading_path,
                "source_refs": list(item.source_refs),
            }
            for item in results
        ]


def _mcp_args_model(name: str, schema: dict):
    type_map = {"integer": int, "number": float, "string": str, "boolean": bool}
    required = set(schema.get("required", []))
    fields = {}
    for field_name, spec in schema.get("properties", {}).items():
        variants = spec.get("anyOf", [])
        non_null = [item for item in variants if item.get("type") != "null"]
        effective = non_null[0] if len(non_null) == 1 else spec
        python_type = type_map.get(effective.get("type"), object)
        if variants and len(non_null) != len(variants):
            python_type = python_type | None
        default = ... if field_name in required else spec.get("default", None)
        fields[field_name] = (
            python_type,
            Field(default=default, description=spec.get("description")),
        )
    return create_model(f"{name.title().replace('_', '')}Args", **fields)


def decode_jwt(token: str):
    if not settings.jwt_secret.get_secret_value():
        return None
    try:
        return jwt.decode(
            token, settings.jwt_secret.get_secret_value(), algorithms=[settings.jwt_algorithm]
        )
    except jwt.PyJWTError:
        return None


llm = None
if settings.llm_api_key.get_secret_value() and settings.llm_model:
    from langchain_openai import ChatOpenAI

    llm = ChatOpenAI(
        api_key=settings.llm_api_key.get_secret_value(),
        base_url=str(settings.llm_base_url),
        model=settings.llm_model,
        timeout=settings.http_timeout_seconds,
        max_retries=2,
        extra_body=(
            {"thinking": {"type": "disabled"}}
            if settings.llm_disable_thinking
            else None
        ),
    )
service = AgentService(settings, llm=llm, jwt_decoder=decode_jwt)


@asynccontextmanager
async def lifespan(_app):
    await service.start()
    try:
        if not settings.knowledge_dir.exists():
            raise RuntimeError(f"知识库目录不存在: {settings.knowledge_dir}")
        embedder = BgeEmbedding(
            settings.embedding_model, settings.model_cache_dir, settings.embedding_batch_size
        )
        store = KnowledgeStore(settings.vector_db_path, embedder)
        chunks = load_markdown_chunks(settings.knowledge_dir)
        if not chunks:
            raise RuntimeError("知识库为空，请检查知识目录")
        store.sync(chunks, settings.embedding_batch_size)

        adapter = RetrieverAdapter(store)

        async def search_knowledge(query: str, top_k: int = 3):
            return await adapter.search(query, top_k)

        service.rag = adapter
        bridge = McpBridge(
            Path.cwd(), settings.jwt_token.get_secret_value(), str(settings.gateway_url)
        )
        service.mcp_bridge = bridge
        names = await bridge.discover()
        from langchain_core.tools import StructuredTool

        service.tools["search_knowledge"] = StructuredTool.from_function(
            coroutine=search_knowledge,
            name="search_knowledge",
            description="检索 CampusAgent 课程规则知识库并返回来源引用",
        )

        for name in names:
            async def invoke(_name=name, **kwargs):
                return await bridge.call(_name, kwargs, "")

            definition = bridge.schemas[name]
            service.tools[name] = StructuredTool.from_function(
                coroutine=invoke,
                name=name,
                description=definition["description"],
                args_schema=_mcp_args_model(name, definition["input_schema"]),
            )
        yield
    finally:
        await service.close()


app = FastAPI(title="CampusAgent", version="0.1.0", lifespan=lifespan)

###继承 BaseModel 可以让一个普通的 Python 类具备数据校验、类型转换、序列化等
class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    session_id: str = Field(min_length=1, max_length=128)


class ConfirmationRequest(BaseModel):
    session_id: str = Field(min_length=1, max_length=128)
    operation_id: str = Field(min_length=1, max_length=64)
    approved: bool


@app.post("/agent/chat")
async def chat(request: ChatRequest, authorization: str | None = Header(default=None)):
    jwt = _bearer_jwt(authorization)
    try:
        return await service.chat(request.message, request.session_id, jwt)
    except ValueError as exc:
        raise HTTPException(status_code=401, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail="Agent 调用失败") from exc


@app.post("/agent/confirm")
async def confirm(request: ConfirmationRequest, authorization: str | None = Header(default=None)):
    jwt = _bearer_jwt(authorization)
    try:
        return await service.confirm(
            request.session_id, jwt, request.operation_id, request.approved
        )
    except ValueError as exc:
        raise HTTPException(status_code=401, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail="确认操作失败") from exc


@app.get("/agent/operation")
async def operation(
    session_id: str = Query(min_length=1, max_length=128),
    operation_id: str | None = Query(default=None, min_length=1, max_length=64),
    authorization: str | None = Header(default=None),
):
    token = _bearer_jwt(authorization)
    try:
        return await service.operation_status(session_id, token, operation_id)
    except ValueError as exc:
        raise HTTPException(status_code=401, detail=str(exc)) from exc


def _bearer_jwt(authorization: str | None) -> str:
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(status_code=401, detail="缺少 Bearer JWT")
    jwt = authorization[7:].strip()
    if not jwt:
        raise HTTPException(status_code=401, detail="缺少 Bearer JWT")
    return jwt
