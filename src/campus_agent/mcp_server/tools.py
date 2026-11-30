"""MCP tool registration for CampusTrain."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timedelta, timezone
from typing import Any

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from campus_agent.campus_client.client import CampusTrainClient
from campus_agent.campus_client.exceptions import CampusClientError


def _positive_id(value: int, name: str) -> int:
    if isinstance(value, bool) or value <= 0:
        raise ToolError(f"{name} 必须是正整数")
    return value


def _page(value: int, name: str, maximum: int) -> int:
    if isinstance(value, bool) or value < 1 or value > maximum:
        raise ToolError(f"{name} 必须在 1 到 {maximum} 之间")
    return value


def _success(data: Mapping[str, Any]) -> dict[str, Any]:
    return {"ok": True, "data": dict(data)}


def _failure(error: CampusClientError) -> dict[str, Any]:
    status_code = getattr(error, "status_code", None)
    trace_id = getattr(error, "trace_id", None)
    code = getattr(error, "code", None)
    return {
        "ok": False,
        "error": {
            "type": type(error).__name__,
            "message": str(error),
            **({"status_code": status_code} if status_code is not None else {}),
            **({"business_code": code} if code is not None else {}),
            **({"trace_id": trace_id} if trace_id else {}),
        },
    }


def _available_training(record: object, now: datetime) -> bool:
    if not isinstance(record, Mapping) or record.get("status") != 1:
        return False
    capacity, count = record.get("capacity"), record.get("enrolledCount")
    if type(capacity) is not int or type(count) is not int or not 0 <= count < capacity:
        return False
    for field, is_start in (("enrollStartTime", True), ("enrollEndTime", False)):
        if (value := record.get(field)) is not None:
            try:
                bound = datetime.fromisoformat(value)
            except (TypeError, ValueError):
                return False
            if bound.tzinfo is None:
                bound = bound.replace(tzinfo=now.tzinfo)
            if (is_start and now < bound) or (not is_start and now > bound):
                return False
    return True


def register_tools(server: MCPServer, client: CampusTrainClient) -> MCPServer:
    """Register read-only lookup and confirmation-gated write tools."""

    @server.tool(
        description="查询培训详情。需要当前用户 JWT；training_id 必须是正整数。只读操作。",
        structured_output=True,
    )
    async def get_training_detail(training_id: int) -> dict[str, Any]:
        """Return the CampusTrain training detail."""
        return await _validated_call(
            client.get_training_detail, _positive_id(training_id, "training_id")
        )

    @server.tool(
        description=(
            "查询培训课程、章节和课时目录。需要当前用户 JWT；training_id 必须是正整数。只读操作。"
        ),
        structured_output=True,
    )
    async def get_training_catalog(training_id: int) -> dict[str, Any]:
        """Return the hierarchical training catalog."""
        return await _validated_call(
            client.get_training_catalog, _positive_id(training_id, "training_id")
        )

    @server.tool(
        description=(
            "按标题分页查询培训。records 是原始列表，enrollmentCandidates 是通过状态、"
            "时间和容量初筛的候选；relatedKeyword 表示替代关键词，仅作为相关课程。"
            "title 可省略，page 从 1 开始，size 为 1 到 100。只读操作。"
        ),
        structured_output=True,
    )
    async def search_trainings(
        title: str | None = None, page: int = 1, size: int = 20, status: int | None = 1
    ) -> dict[str, Any]:
        """Return training candidates for title-based slot resolution."""
        _page(page, "page", 2_147_483_647)
        _page(size, "size", 100)
        if status not in (None, 0, 1):
            raise ToolError("status 只能是 0、1 或省略")
        if title is not None and not title.strip():
            raise ToolError("title 不能为空字符串")
        primary = await _validated_call(
            client.search_trainings, title=title, page=page, size=size, status=status
        )
        if not primary["ok"]:
            return primary
        data = primary["data"]
        now = datetime.now(timezone(timedelta(hours=8)))
        candidates = [r for r in data.get("records", []) if _available_training(r, now)]
        data["enrollmentCandidates"] = candidates
        if candidates or page != 1 or status != 1 or not title or "java" not in title.lower():
            return primary
        for keyword in ("Spring", "后端", "微服务"):
            related = await _validated_call(
                client.search_trainings, title=keyword, page=1, size=size, status=1
            )
            if not related["ok"]:
                break
            candidates = [
                record for record in related["data"].get("records", [])
                if _available_training(record, now)
            ]
            if candidates:
                data.update(enrollmentCandidates=candidates, relatedKeyword=keyword)
                break
        return primary

    @server.tool(
        description=(
            "查询当前用户报名记录。需要 JWT；page 从 1 开始，size 为 1 到 100，"
            "status 只能是 0、1 或省略。只读操作。"
        ),
        structured_output=True,
    )
    async def get_my_enrollments(
        page: int = 1, size: int = 10, status: int | None = None
    ) -> dict[str, Any]:
        """Return the current user's enrollment page."""
        _page(page, "page", 2_147_483_647)
        _page(size, "size", 100)
        if status not in (None, 0, 1):
            raise ToolError("status 只能是 0、1 或省略")
        return await _validated_call(
            client.get_my_enrollments, page=page, size=size, status=status
        )

    @server.tool(
        description=(
            "查询培训整体学习进度。需要有效学生 JWT 和该培训的有效报名；"
            "training_id 必须是正整数。只读操作。"
        ),
        structured_output=True,
    )
    async def get_training_progress(training_id: int) -> dict[str, Any]:
        """Return training completion progress."""
        return await _validated_call(
            client.get_training_progress, _positive_id(training_id, "training_id")
        )

    @server.tool(
        description=(
            "查询课时学习进度。需要有效学生 JWT 和有效报名；"
            "lesson_id 必须是正整数。只读操作。"
        ),
        structured_output=True,
    )
    async def get_lesson_progress(lesson_id: int) -> dict[str, Any]:
        """Return lesson progress."""
        return await _validated_call(
            client.get_lesson_progress, _positive_id(lesson_id, "lesson_id")
        )

    @server.tool(
        description=(
            "查询章节学习进度。需要有效学生 JWT 和该章节所属培训的有效报名；"
            "chapter_id 必须是正整数。只读操作。"
        ),
        structured_output=True,
    )
    async def get_chapter_progress(chapter_id: int) -> dict[str, Any]:
        """Return chapter progress."""
        return await _validated_call(
            client.get_chapter_progress, _positive_id(chapter_id, "chapter_id")
        )

    @server.tool(
        description=(
            "提议报名或重新报名：用户意图明确且目标唯一时立即提出此工具调用，"
            "服务端会生成确认卡片，当前阶段不写入，也不要求用户输入确认口令；"
            "training_id 必须是正整数。"
        ),
        structured_output=True,
    )
    async def create_enrollment(training_id: int) -> dict[str, Any]:
        """Create an enrollment after the Agent's confirmation workflow approves it."""
        try:
            enrollment_id = await client.create_enrollment(_positive_id(training_id, "training_id"))
            return {"ok": True, "data": {"enrollment_id": enrollment_id}}
        except CampusClientError as error:
            return _failure(error)

    @server.tool(
        description=(
            "提议取消自己的有效报名：意图明确且目标唯一时立即提出此工具调用，"
            "服务端会生成确认卡片，当前阶段不写入，也不要求用户输入确认口令；"
            "enrollment_id 必须是正整数。"
        ),
        structured_output=True,
    )
    async def cancel_enrollment(enrollment_id: int) -> dict[str, Any]:
        """Cancel an enrollment after the Agent's confirmation workflow approves it."""
        try:
            await client.cancel_enrollment(_positive_id(enrollment_id, "enrollment_id"))
            return {"ok": True, "data": {"enrollment_id": enrollment_id}}
        except CampusClientError as error:
            return _failure(error)

    return server


async def _validated_call(operation, *args: Any, **kwargs: Any) -> dict[str, Any]:
    try:
        return _success(await operation(*args, **kwargs))
    except CampusClientError as error:
        return _failure(error)
