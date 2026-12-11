# -*- coding: utf-8 -*-
"""批次4b：分类模型预分类（本地权重推理）。

设计要点：这是 4a「建议 → 复核 → 确认应用」骨架的**第二个建议来源**，不是新骨架。
本类继承 ClassifyAuditService，未覆盖的 scope/confirm/_apply_batch/rollback/report_csv/stop/resume
全部原样复用；source 缺省 qwen 时所有被覆盖的方法都回落到 super()，4a 行为逐字不变。
检测链路零改动：不改 sam_service.py 任何一行，只借用其 _lock / _sam_in_use / device 解析。
"""
from __future__ import annotations

import asyncio
import logging
import uuid
from datetime import datetime
from pathlib import Path
from typing import List, Optional

from src.core.settings import settings
from src.services.classify_audit_service import (
    ClassifyAuditService, MOCK_NOTE, _friendly_error, _level, _safe_rel, _size_tier,
)
from src.utils.json_io import load_json

logger = logging.getLogger(__name__)

SOURCE_LOCAL = "local_classify"
VERIFY_MODE_LOCAL = "local_classify_top1_only"

E_SOURCE = "source 仅支持 qwen / local_classify"
E_NO_MODEL = "本地预分类必须选择分类模型版本（model_id）"
E_BAD_MODEL = "分类模型版本不在可选列表：{mid}（task 必须是 classify 且 best.pt 存在）"
E_ONLY_ADVICE = ("本地预分类的「仅建议」指不自动应用，人工复核后仍可确认；"
                 "请勿使用 only_advice（该参数只用于大模型审核的纯建议批次）")
E_THRESHOLD = "top1_threshold 必须是 0~1 的数字"
E_SEALED = "已封板的数据集只读：不能启动模型预分类，也不会移动任何文件"


class PreclassifyService(ClassifyAuditService):
    """本地分类权重预分类；与 qwen 审核共用同一批端点、清单与确认/撤回语义。"""

    def __init__(self):
        super().__init__()
        self._local_model = None
        self._local_model_id = None

    # ---------------- 版本下拉（只认 task=classify + weights/best.pt） ----------------

    def list_classify_models(self) -> dict:
        registry = settings.REGISTRY_DIR
        versions = []
        if registry.exists():
            for d in sorted(registry.iterdir()):
                if not d.is_dir() or not (d / "model.json").is_file():
                    continue
                try:
                    meta = load_json(d / "model.json")
                except Exception:
                    continue
                if str(meta.get("task") or "") != "classify" or meta.get("empty"):
                    continue
                weights = d / "weights" / "best.pt"
                if not weights.is_file():
                    continue  # 严格只认约定路径的 best.pt，不回退 weights_path
                try:
                    size_mb = round(weights.stat().st_size / 1e6, 2)
                except OSError:
                    continue
                versions.append({
                    "model_id": d.name,
                    "display_name": str(meta.get("display_name") or "").strip(),
                    "version": str(meta.get("version") or ""),
                    "task": "classify",
                    "classes": meta.get("classes") or [],
                    "status": str(meta.get("status") or ""),
                    "base_model": str(meta.get("base_model") or ""),
                    "weights_name": "best.pt",
                    "size_mb": size_mb,
                    "created_at": str(meta.get("created_at") or ""),
                })
        versions.sort(key=lambda x: x.get("created_at") or "", reverse=True)
        note = "仅列出已落盘 best.pt 的分类模型；未启用自动应用，所有建议均需人工确认"
        if not versions:
            note += "。尚无分类权重，请先完成分类训练或导入分类模型"
        return {"versions": versions, "total": len(versions), "note": note}

    def _load_local_model(self, model_id: str):
        """单例缓存分类权重；换版本重载。只由 to_thread 工作线程调用。"""
        from ultralytics import YOLO
        if self._local_model is not None and self._local_model_id == model_id:
            return self._local_model
        weights = settings.REGISTRY_DIR / model_id / "weights" / "best.pt"
        self._local_model = YOLO(str(weights))
        self._local_model_id = model_id
        return self._local_model

    # ---------------- start（qwen 回落 super，local 独立校验） ----------------

    async def start(self, task_id: str, dataset_id: str, classes: Optional[List[str]],
                    splits: List[str], concurrency: Optional[int] = 16,
                    only_advice: bool = False, source: str = "qwen", model_id: str = "",
                    top1_threshold: float = 0.5, with_top5: bool = True) -> dict:
        source = str(source or "qwen")
        if source == "qwen":
            res = await super().start(task_id, dataset_id, classes, splits, concurrency, only_advice)
            # 只增一个来源标记字段，4a 既有字段与行为逐字不变
            job = self._get_job(res["job_id"])
            job["source"] = "qwen"
            self._save_job(job)
            res["source"] = "qwen"
            return res
        if source != SOURCE_LOCAL:
            raise ValueError(E_SOURCE)
        if only_advice:
            raise ValueError(E_ONLY_ADVICE)
        if not str(model_id or "").strip():
            raise ValueError(E_NO_MODEL)
        allowed = {v["model_id"] for v in self.list_classify_models()["versions"]}
        if model_id not in allowed:
            raise ValueError(E_BAD_MODEL.format(mid=model_id))
        try:
            threshold = float(top1_threshold)
        except (TypeError, ValueError):
            raise ValueError(E_THRESHOLD)
        if not 0.0 <= threshold <= 1.0 or threshold != threshold:
            raise ValueError(E_THRESHOLD)

        cfg = self._cfg()
        self._purge_expired(cfg)
        info = await self.scope(dataset_id)
        if info["sealed"]:
            raise ValueError(E_SEALED)
        task_file = settings.ANNOTATIONS_DIR / str(task_id) / "task.json"
        if not task_file.exists():
            raise ValueError(f"标注任务不存在：{task_id}")
        task_meta = await asyncio.to_thread(load_json, task_file)
        if str(task_meta.get("dataset_id") or "") != dataset_id:
            raise ValueError("task_id 与 dataset_id 不匹配")
        splits = [str(s) for s in (splits or ["train"])]
        for s in splits:
            if s not in ("train", "val"):
                raise ValueError("splits 仅支持 train / val")
        wanted = set(classes or info["classes"])
        unknown = sorted(c for c in wanted if c not in info["classes"])
        if unknown:
            raise ValueError("所选类别不存在于数据集目录：" + "、".join(unknown))

        ds_dir = settings.DATASETS_DIR / dataset_id
        items = []
        for idx, it in enumerate(task_meta.get("items") or []):
            image_id = str(it.get("image_id") or "")
            if not _safe_rel(image_id):
                continue
            parts = image_id.split("/")
            split = parts[0]
            cls = parts[1] if len(parts) >= 3 else str(it.get("class_name") or "")
            # 磁盘目录是类别真值（与 4a start 同一口径）
            if len(parts) >= 3 and parts[1] in info["classes"]:
                cls = parts[1]
            if split not in splits or cls not in wanted:
                continue
            if not (ds_dir / Path(*parts)).is_file():
                continue
            items.append({"index": idx, "image_id": image_id, "filename": parts[-1],
                          "split": split, "from_class": cls})
        if not items:
            raise ValueError("所选类别与划分下没有可预分类的图片")

        # job_id 同时是目录名：Windows 不接受 ISO 时间里的冒号，沿用 4a 的紧凑时间戳
        job_id = f"clsaudit_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        job = {
            "job_id": job_id, "task_id": task_id, "dataset_id": dataset_id,
            "status": "running", "created_at": datetime_now(), "updated_at": datetime_now(),
            "scope": {
                "classes": sorted(wanted), "splits": splits, "total": len(items),
                "only_advice": False, "size_tier": _size_tier(len(items)),
            },
            "candidates": info["candidates"], "items": items, "results": {},
            "done": 0, "failed": 0, "attention": 0, "round": 1,
            "pause_reason": None, "error": None,
            "applied": [], "backup": None, "report": None,
            "confidence_threshold": threshold,
            "warnings": info["warnings"], "verify_mode": VERIFY_MODE_LOCAL,
            "source": SOURCE_LOCAL, "model_id": model_id,
            "with_top5": bool(with_top5), "model": model_id, "mock": False,
        }
        self._save_job(job)
        asyncio.create_task(self._run_batch(job_id, items, 1))
        return {
            "batch_id": job_id, "job_id": job_id, "status": "running",
            "total": len(items), "reused": False,
            "candidate_classes": info["candidates"]["classes"],
            "scope": job["scope"], "warnings": info["warnings"],
            "verify_mode": VERIFY_MODE_LOCAL, "size_tier": job["scope"]["size_tier"],
            "source": SOURCE_LOCAL, "model_id": model_id,
            "top1_threshold": threshold, "with_top5": bool(with_top5),
            "mock": False, "mock_note": "",
        }

    # ---------------- 跑批（qwen 回落 super；local 共享检测 _lock 串行） ----------------

    async def _run_batch(self, job_id: str, items: list, concurrency: int) -> None:
        job = self._get_job(job_id)
        if job.get("source") != SOURCE_LOCAL:
            return await super()._run_batch(job_id, items, concurrency)
        try:
            for item in items:
                cur = self._get_job(job_id)
                if cur["status"] in ("cancelled", "paused", "error"):
                    break
                # _lock 与检测预标注共享：期间检测请求排队等待（行为不变，K10:122 定案）
                async with self.sam._lock:
                    with self.sam._sam_in_use():
                        result = await asyncio.to_thread(
                            self._classify_local_item, job_id, item)
                cur = self._get_job(job_id)
                cur["results"][item["image_id"]] = result
                cur["done"] += 1
                if result["status"] == "failed":
                    cur["failed"] += 1
                if result.get("needs_attention"):
                    cur["attention"] += 1
                self._save_job(cur)
            cur = self._get_job(job_id)
            if cur["status"] == "running":
                cur["status"] = "done"
                self._save_job(cur)
        except BaseException as e:  # noqa: BLE001 - SystemExit/CancelledError 也落终态
            logger.exception("classify_pre: 批次 %s 预分类异常", job_id)
            cur = self._get_job(job_id)
            cur["status"] = "error"
            cur["error"] = _friendly_error(e)
            self._save_job(cur)

    def _classify_local_item(self, job_id: str, item: dict) -> dict:
        """在 to_thread 工作线程内执行：YOLO(best.pt).predict → probs.top1/top5/top1conf。"""
        job = self._get_job(job_id)
        image_id = item["image_id"]
        split = item["split"]
        ds_dir = settings.DATASETS_DIR / job["dataset_id"]
        img_abs = ds_dir / Path(*image_id.split("/"))
        base = {
            "image_id": image_id, "split": split, "from_class": item["from_class"],
            "verify_mode": VERIFY_MODE_LOCAL, "model": job.get("model_id"),
            "source": SOURCE_LOCAL, "audited_at": datetime_now(),
            "first_class": None, "first_confidence": 0.0,
            "verify_class": None, "verify_confidence": None, "agree": None,
            "suggested_class": None, "confidence": 0.0, "top5_candidates": [],
            "reason": "", "note": "", "error": None,
            "class_resolution": None, "needs_attention": True,
            "candidates_tried": job["candidates"]["classes"],
        }

        def failed(msg: str) -> dict:
            return dict(base, status="failed", error=_friendly_error(ValueError(msg))[:300],
                        note=msg[:300])

        if not img_abs.is_file():
            return failed(f"图片不存在：{image_id}")
        try:
            model = self._load_local_model(str(job.get("model_id") or ""))
        except BaseException as e:
            return failed(f"分类模型加载失败：" + _friendly_error(e)[:200])
        if model is None:
            return failed("分类模型加载失败：权重不可用")
        try:
            # 不显式传 imgsz：ultralytics 从 best.pt 元数据取训练 imgsz（本模型 160），
            # 与训练预处理一致；强制 224 会偏离推理基线（实测 top1conf 0.5541→0.4679）。
            results = model.predict(str(img_abs), verbose=False, save=False,
                                    device=self.sam._resolve_device(self._cfg()))
        except BaseException as e:
            return failed("本地推理失败：" + _friendly_error(e)[:200])
        if not results:
            return failed("本地推理无返回结果")
        r = results[0]
        probs = getattr(r, "probs", None)
        if probs is None:
            return failed("分类结果不含 probs（权重不是 classify 任务）")
        names = getattr(r, "names", None) or getattr(model, "names", None) or {}
        try:
            top1 = int(probs.top1)
            conf = float(probs.top1conf)
            cls = str(names[top1])
        except (IndexError, KeyError, TypeError, ValueError):
            return failed("probs.top1/top1conf 解析失败")
        top5 = []
        if job.get("with_top5", True):
            try:
                for idx, cf in zip(probs.top5, probs.top5conf):
                    top5.append({"class": str(names[int(idx)]),
                                 "confidence": round(float(cf), 6)})
            except (IndexError, KeyError, TypeError, ValueError):
                top5 = []
        result = dict(base, status="ok", first_class=cls, first_confidence=conf,
                      suggested_class=cls, confidence=conf, top5_candidates=top5,
                      reason="本地分类模型 top1 建议（无第二轮复核）",
                      needs_attention=False, error=None)
        if cls not in job["candidates"]["by_split"].get(split, []):
            return dict(result, status="failed", suggested_class=None, needs_attention=True,
                        note=f"类别越界：{cls} 不在 {split}/ 目录内，未猜类")
        threshold = float(job.get("confidence_threshold") or 0.5)
        if conf < threshold:
            return dict(result, status="needs_attention", needs_attention=True,
                        note=f"top1 置信度低于门槛 {threshold}，默认不进改动清单，请人工确认")
        return result

    # ---------------- 查询/报告：只在 local 批次补字段，qwen 回落 super ----------------

    def _in_change_list(self, job: dict, item: dict, r: dict) -> bool:
        if job.get("source") != SOURCE_LOCAL:
            return super()._in_change_list(job, item, r)
        if r.get("status") != "ok" or r.get("needs_attention"):
            return False
        to = r.get("suggested_class")
        if not to or to == item["from_class"]:
            return False
        try:
            return float(r.get("confidence") or 0) >= float(job.get("confidence_threshold") or 0.5)
        except (TypeError, ValueError):
            return False

    def status(self, job_id: str) -> dict:
        out = super().status(job_id)
        job = self._get_job(job_id)
        out["source"] = job.get("source") or "qwen"
        if job.get("source") == SOURCE_LOCAL:
            out["verify_mode"] = VERIFY_MODE_LOCAL
        return out

    def suggestions(self, job_id: str, limit: int = 0, offset: int = 0) -> dict:
        out = super().suggestions(job_id, limit, offset)
        job = self._get_job(job_id)
        out["source"] = job.get("source") or "qwen"
        for row in out["suggestions"]:
            row["source"] = job.get("source") or "qwen"
        if job.get("source") != SOURCE_LOCAL:
            return out
        out.update({
            "source": SOURCE_LOCAL, "model_id": job.get("model_id"),
            "verify_mode": VERIFY_MODE_LOCAL,
            "top1_threshold": job.get("confidence_threshold"),
            "with_top5": bool(job.get("with_top5", True)),
        })
        for row in out["suggestions"]:
            r = job["results"].get(row["image_id"]) or {}
            row.update({
                "top5_candidates": r.get("top5_candidates") or [],
                "source": SOURCE_LOCAL, "model_id": job.get("model_id"),
                "verify_mode": VERIFY_MODE_LOCAL,
                "first_confidence": r.get("first_confidence"),
                "verify_confidence": None,
            })
        return out

    @staticmethod
    def _decorate_report(job: dict, rep: dict) -> None:
        rep["source"] = job.get("source") or "qwen"
        for it in rep.get("items") or []:
            it["source"] = job.get("source") or "qwen"
        if job.get("source") != SOURCE_LOCAL:
            return
        rep["verify_mode"] = VERIFY_MODE_LOCAL
        rep["model"] = {
            "model": job.get("model_id"), "verify_mode": VERIFY_MODE_LOCAL,
            "confidence_threshold": job.get("confidence_threshold"), "mock": False,
        }
        for it in rep.get("items") or []:
            r = (job.get("results") or {}).get(it.get("image_id")) or {}
            it["top5_candidates"] = r.get("top5_candidates") or []

    def report(self, job_id: str) -> dict:
        rep = super().report(job_id)
        job = self._get_job(job_id)
        self._decorate_report(job, rep)
        self._save_job(job)  # _save_job 会同步刷新 report.json
        return rep

    async def confirm(self, job_id: str, changes: Optional[List[dict]]) -> dict:
        res = await super().confirm(job_id, changes)
        job = self._get_job(job_id)
        if res.get("report"):
            self._decorate_report(job, res["report"])
            self._save_job(job)
        return res

    async def rollback(self, job_id: str, image_id: Optional[str] = None) -> dict:
        res = await super().rollback(job_id, image_id)
        job = self._get_job(job_id)
        if res.get("report"):
            self._decorate_report(job, res["report"])
            self._save_job(job)
        return res


def datetime_now() -> str:
    from datetime import datetime
    return datetime.now().isoformat()
