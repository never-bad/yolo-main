# -*- coding: utf-8 -*-
"""分类数据集大模型审核路由（批次4a 重建，2026-12-10）。

接口风格对齐 sam.py / annotations.py：模块级单例服务 + APIRouter。
教训⑤：错误统一归一为中文 detail——
- ValueError → 400（服务层主动抛的业务错误，本身中文）；
- KeyError → 404（batch_id 不存在，中文文案）；
- 其余 Exception / **BaseException（SystemExit/CancelledError 等）** → 500，
  中文 detail，原始异常只记服务端日志，绝不回显原文（缺陷C：界面曾直显 "SystemExit: 1"）。
"""
import logging

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import Response
from pydantic import BaseModel
from typing import List, Optional

from src.services.classify_pre_service import PreclassifyService

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/classify-audit", tags=["classify-audit"])
# 批次4b：本地预分类是 4a 骨架的第二个建议来源。PreclassifyService 继承
# ClassifyAuditService，source 缺省 qwen 时全部回落到 4a 原实现，4a 行为逐字不变。
service = PreclassifyService()


class StartRequest(BaseModel):
    task_id: str
    dataset_id: str
    classes: Optional[List[str]] = None      # 缺省=全选（按数据集目录）
    splits: Optional[List[str]] = None       # 缺省=["train"]
    concurrency: Optional[int] = 16
    only_advice: Optional[bool] = False      # 高级：仅生成建议，不允许确认应用
    # 批次4b 新增（全可选，缺省 qwen = 4a 原行为）：
    source: Optional[str] = "qwen"           # qwen | local_classify
    model_id: Optional[str] = ""             # local_classify 必填，须在 classify-models 列表内
    top1_threshold: Optional[float] = 0.5    # top1 置信度门限，低于此值标「待人工」
    with_top5: Optional[bool] = True         # top5 候选开关（复核备选下拉）


class ConfirmChange(BaseModel):
    image_id: str
    to_class: str
    human_edited: Optional[bool] = True


class ConfirmRequest(BaseModel):
    # 缺省=None → 采用默认改动清单（复核通过且置信度达标的项）。
    # 传 [] → 明确不应用任何改动。人工改判/排除在此一次性提交。
    changes: Optional[List[ConfirmChange]] = None


class RollbackRequest(BaseModel):
    image_id: Optional[str] = None           # 缺省=撤回本批次全部


def _bad(e: BaseException):
    """教训⑤：错误归一。内部异常（含 BaseException）记日志、回中文 detail，不暴露原文。"""
    if isinstance(e, KeyError):
        key = e.args[0] if e.args else ""
        return HTTPException(404, f"批次不存在：{key}")
    if isinstance(e, ValueError):
        return HTTPException(400, str(e))
    logger.exception("classify-audit 路由内部异常（原文仅记日志）：%s", type(e).__name__)
    if isinstance(e, SystemExit):
        return HTTPException(500, "运行环境拦截了批量文件操作，请求已中止（数据未损坏）；请稍后重试或联系管理员查看服务端日志")
    return HTTPException(500, "服务内部异常，请稍后重试；若持续出现请联系管理员查看服务端日志")


@router.get("/classify-models")
async def classify_models():
    """批次4b：分类版本下拉。只列 task=classify 且 weights/best.pt 存在的版本（不改 /sam/trained-versions）。"""
    try:
        return service.list_classify_models()
    except BaseException as e:  # noqa: BLE001
        raise _bad(e)


@router.get("/datasets/{dataset_id}/scope")
async def get_scope(dataset_id: str):
    """开局范围信息：类别目录、各 split 张数、封板状态、val 警告、类别别名解析。"""
    try:
        return await service.scope(dataset_id)
    except BaseException as e:  # noqa: BLE001 - 教训⑤：显式兜 BaseException（except Exception 接不住 SystemExit）
        raise _bad(e)


@router.post("/batches")
async def start_batch(request: StartRequest):
    """启动审核批次（AI 归类 → AI 复核）。此接口只读数据集，不移动任何文件。"""
    try:
        return await service.start(
            request.task_id, request.dataset_id, request.classes,
            request.splits or ["train"], request.concurrency, bool(request.only_advice),
            request.source or "qwen", request.model_id or "",
            request.top1_threshold if request.top1_threshold is not None else 0.5,
            request.with_top5 if request.with_top5 is not None else True,
        )
    except BaseException as e:  # noqa: BLE001
        raise _bad(e)


@router.get("/batches/{batch_id}")
async def batch_status(batch_id: str):
    """轻量进度与汇总（可按此轮询决定是否进入清单屏）。"""
    try:
        return service.status(batch_id)
    except BaseException as e:  # noqa: BLE001
        raise _bad(e)


@router.get("/batches/{batch_id}/suggestions")
async def batch_suggestions(
    batch_id: str,
    limit: int = Query(0, ge=0, le=20000, description="0=不分页"),
    offset: int = Query(0, ge=0),
):
    """建议改动清单：一列「建议类别」，含排除/改判所需的全部字段。"""
    try:
        return service.suggestions(batch_id, limit, offset)
    except BaseException as e:  # noqa: BLE001
        raise _bad(e)


@router.post("/batches/{batch_id}/stop")
async def stop_batch(batch_id: str):
    """停止批次（只置标志，当前切片完成后生效；已完成结果保留）。"""
    try:
        return service.stop(batch_id)
    except BaseException as e:  # noqa: BLE001
        raise _bad(e)


@router.post("/batches/{batch_id}/resume")
async def resume_batch(batch_id: str):
    """断点续跑：只重跑尚未产出结果的图片，batch_id 不变；本轮失败计数重新起算（教训④）。"""
    try:
        return await service.resume(batch_id)
    except BaseException as e:  # noqa: BLE001
        raise _bad(e)


@router.post("/batches/{batch_id}/confirm")
async def confirm_batch(batch_id: str, request: ConfirmRequest):
    """唯一写盘动作：先备份，再按确认清单逐张移动文件，最后自动生成改动报告。

    立即返回 applying + apply_total，前端轮询 GET /batches/{id} 看 applied 进度。
    """
    try:
        job = service._get_job(batch_id)
        if (job.get("scope") or {}).get("only_advice"):
            raise ValueError("本批次为「仅生成建议」模式，不允许确认应用")
        changes = [c.model_dump() for c in (request.changes or [])] if request.changes is not None else None
        return await service.confirm(batch_id, changes)
    except BaseException as e:  # noqa: BLE001
        raise _bad(e)


@router.get("/batches/{batch_id}/report")
async def get_report(batch_id: str):
    """改动报告（确认后自动生成；默认 180 天保留）。"""
    try:
        return service.report(batch_id)
    except BaseException as e:  # noqa: BLE001
        raise _bad(e)


@router.get("/batches/{batch_id}/report.csv")
async def export_report_csv(
    batch_id: str,
    all: int = Query(0, ge=0, le=1, description="1=导出全部扫描行（含 skipped，排查用）；默认只导实际改动行"),
):
    """导出改动报告 CSV（只含清单，不导出原图）。默认只导改动行；?all=1 导全量。

    7 列（契约 §2.7）：图片、原类别、新类别、置信度、是否人工改判、结果、说明。
    """
    try:
        content = service.report_csv(batch_id, include_all=bool(all))
    except BaseException as e:  # noqa: BLE001
        raise _bad(e)
    return Response(content=content, media_type="text/csv; charset=utf-8",
                    headers={"Content-Disposition": f'attachment; filename="{batch_id}_report.csv"'})


@router.post("/batches/{batch_id}/rollback")
async def rollback_batch(batch_id: str, request: RollbackRequest):
    """撤回本批次 / 单张；目标存在不同文件时标记冲突，绝不覆盖。"""
    try:
        return await service.rollback(batch_id, request.image_id)
    except BaseException as e:  # noqa: BLE001
        raise _bad(e)
