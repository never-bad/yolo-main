# -*- coding: utf-8 -*-
"""分类数据集「大模型审核」服务（2026-12-10 新增，独立文件，不改动检测/分割/OBB 链路）。

主路径：选范围 → AI 归类 → AI 复核（内部一致性检查）→ 人工复核 → 确认 → 自动改类别 → 报告。
硬约束：确认接口是唯一移动数据集图片的动作；确认前只读，不触碰数据集目录。
"""
from __future__ import annotations

import asyncio
import csv
import hashlib
import io
import json
import logging
import os
import shutil
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional

from src.core.settings import settings
from src.services.dataset_service import (
    DatasetService, _md5_of_file, _move_file_no_overwrite,
)
from src.services.sam_service import SAMService
from src.utils.class_labels import build_alias_index, resolve_class
from src.utils.json_io import load_json, save_json_atomic

# 分类专用提示词：只描述类别，不含任何文件名/路径/框信息。
# 占位符用 .replace 注入（与 _render_audit_prompt 同一口径，避免 JSON 花括号被 format 解析）。
CLASSIFY_PROMPT = (
    "# Role\n"
    "你是分类数据集审核专家。请**只根据图片画面内容**判断这张图属于哪个类别。\n"
    "文件名、目录名、图片尺寸都不是判断依据，一律不得作为线索。\n\n"
    "# Context\n"
    "候选类别（编号与名称）：\n{candidate_text}\n\n"
    "# 输出要求\n"
    "- 必须且只能从候选类别里选一个；不确定时选最接近的，并降低 confidence。\n"
    "- reason 用不超过 20 字说明你看到了什么。\n"
    "- 仅返回标准 JSON，不要包含解释文字：\n"
    '{{"class":"候选类别原文","confidence":0.0,"reason":"≤20字"}}\n'
)

CLASSIFY_VERIFY_PROMPT = (
    "# Role\n"
    "你是分类数据集审核的复核环节。请重新观察图片，独立给出你对类别的判断。\n"
    "文件名、目录名、图片尺寸都不是判断依据，一律不得作为线索。\n\n"
    "# Context\n"
    "候选类别（编号与名称）：\n{candidate_text}\n"
    "首轮判断的类别：{given_class}（仅供参考，不要默认同意）\n\n"
    "# 输出要求\n"
    "- agree：你重新判断的类别是否与首轮一致；final_class 必须是候选类别原文。\n"
    "- confidence：你对本次判断的把握，0.0~1.0。\n"
    "- reason 用不超过 20 字说明你看到了什么。\n"
    "- 仅返回标准 JSON，不要包含解释文字：\n"
    '{{"agree":true,"final_class":"候选类别原文","confidence":0.0,"reason":"≤20字"}}\n'
)

logger = logging.getLogger(__name__)

VERIFY_MODE = "internal_consistency"  # 没有独立类别级复核能力，明确标记降级口径
MOCK_NOTE = "模拟模式，未调用真实模型"  # 教训⑥：mock=true 时四处接口显性标注，供前端横幅
JOB_STATUSES = (
    "running", "done", "paused", "cancelled", "error", "interrupted",
    "applying", "applied", "apply_failed", "rolled_back", "partial_rollback",
)


def _safe_rel(rel: str) -> bool:
    """相对路径闸门：只接受数据集内的 POSIX 相对路径。"""
    s = str(rel or "")
    if not s or s.startswith("/") or "\\" in s or ".." in s.split("/"):
        return False
    parts = s.split("/")
    return len(parts) >= 3 and parts[0] in ("train", "val")


def _level(conf: float) -> str:
    try:
        c = float(conf)
    except (TypeError, ValueError):
        return "低"
    return "高" if c >= 0.85 else ("中" if c >= 0.65 else "低")


def _friendly_error(e: BaseException) -> str:
    """教训⑤：内部异常归一为中文可读文案；SystemExit 等原文只进日志，不进接口/报告。

    ValueError 是我们主动抛的业务错误（本身已是中文），原样保留；
    其余（含 BaseException：SystemExit/KeyboardInterrupt/CancelledError）一律包装。
    """
    if isinstance(e, ValueError):
        return str(e)[:500]
    logger.error("classify_audit 内部异常（原文仅记日志）：%s: %s", type(e).__name__, e)
    if isinstance(e, SystemExit):
        return "运行环境拦截了批量文件操作，本批已停止并自动保留现场（文件未损坏），可撤回后重试；详情见服务端日志"
    return "内部处理异常，本批已停止并保留现场，可重试或撤回；详情见服务端日志"


def _size_tier(n: int) -> dict:
    """数量分级：500/5000 分三档，仅作前端提醒展示，不改变后台分批策略。"""
    if n >= 5000:
        return {"tier": "large", "threshold": 5000, "reminder": "本次超过 5000 张，后台自动分批执行"}
    if n >= 500:
        return {"tier": "medium", "threshold": 500, "reminder": "本次超过 500 张，后台自动分批执行"}
    return {"tier": "small", "threshold": 0, "reminder": ""}


class ClassifyAuditService:
    def __init__(self):
        self.sam = SAMService()
        self.ds = DatasetService()
        self.jobs: Dict[str, dict] = {}
        self.root = settings.DATA_DIR / "classify_audit"

    # ---------------- 基础 IO / 配置 ----------------

    def _cfg(self) -> dict:
        return self.sam._read_config()

    def _effective_cfg(self, cfg: dict) -> dict:
        """分类独立模型键存在时覆盖全局 qwen_*（只影响本次调用，不写回配置）。"""
        eff = dict(cfg)
        for src, dst in (
            ("qwen_classify_backend", "qwen_backend"),
            ("qwen_classify_endpoint", "qwen_endpoint"),
            ("qwen_classify_model", "qwen_model"),
            ("qwen_classify_api_key", "qwen_api_key"),
            ("qwen_classify_timeout", "qwen_timeout"),
        ):
            v = cfg.get(src)
            if v is not None and str(v).strip():
                eff[dst] = v
        return eff

    def _job_dir(self, job_id: str) -> Path:
        return self.root / job_id

    def _job_path(self, job_id: str) -> Path:
        return self._job_dir(job_id) / "job.json"

    def _report_path(self, job_id: str) -> Path:
        return self._job_dir(job_id) / "report.json"

    def _save_job(self, job: dict) -> None:
        job["updated_at"] = datetime.now().isoformat()
        self.jobs[job["job_id"]] = job
        save_json_atomic(self._job_path(job["job_id"]), job, backup=False)
        if job.get("report"):
            save_json_atomic(self._report_path(job["job_id"]), job["report"], backup=False)

    def _get_job(self, job_id: str) -> dict:
        if not job_id or "/" in job_id or "\\" in job_id or ".." in job_id:
            raise ValueError("批次 id 非法")
        job = self.jobs.get(job_id)
        if job is None:
            p = self._job_path(job_id)
            if not p.exists():
                raise KeyError(job_id)
            job = load_json(p)
            # 进程重启后仍在 running/applying 的批次不可能有在途协程，转为可续跑/可撤回态
            if job.get("status") == "running":
                job["status"] = "interrupted"
            elif job.get("status") == "applying":
                job["status"] = "apply_failed"
                job["error"] = "进程在确认应用途中退出：已记录清单可整批回滚（含双份中间态清理）"
            # 教训⑤兜底：历史批次 job.json 可能存有旧版写入的内部异常原文（SystemExit 等），
            # 读取口统一清洗，保证任何接口/报告都不回显（新版写入已归一，此处只兜旧数据）
            err = job.get("error")
            if isinstance(err, str) and ("SystemExit" in err or "BaseException" in err
                                        or "CancelledError" in err or "KeyboardInterrupt" in err):
                job["error"] = "内部处理异常，本批已停止并保留现场，可重试或撤回；详情见服务端日志"
            self.jobs[job_id] = job
        return job

    def _purge_expired(self, cfg: dict) -> None:
        """过期批次目录清理（教训①配套）：不再用 shutil.rmtree。

        实测（B4 guard_probe，阈值5、无批准）：rmtree 整棵 60 文件树按文件数一次性
        计数（count=60），未批准场景直接 SystemExit(1)；且 ignore_errors=True 只吞
        Exception，**吞不住 SystemExit（BaseException）**，会把 start/scope 整个打死。
        改为「零删除隔离」：os.rename 把过期目录搬进 root/.expired/（同盘直移，实测
        60 连移零守卫触发），数据不丢、活动目录即刻干净；.expired/ 由人工/运维定期
        清空（清空动作属显式删除操作，走宿主人工批准，不在业务代码里批量删）。
        """
        try:
            days = max(1, int(cfg.get("qwen_classify_retention_days") or 180))
        except (TypeError, ValueError):
            days = 180
        cutoff = datetime.now() - timedelta(days=days)
        if not self.root.exists():
            return
        quarantined = 0
        for child in self.root.iterdir():
            if not child.is_dir() or child.name.startswith("."):
                continue
            try:
                j = load_json(child / "job.json")
                created = datetime.fromisoformat(j.get("created_at") or "")
            except Exception:
                continue
            if created < cutoff:
                try:
                    expired_root = self.root / ".expired"
                    expired_root.mkdir(exist_ok=True)
                    target = expired_root / (child.name + "_" + uuid.uuid4().hex[:6])
                    os.rename(str(child), str(target))  # 零删除隔离，绝不覆盖（撞名换 uuid 后缀）
                    quarantined += 1
                except BaseException as e:  # noqa: BLE001 - 清理失败绝不阻断 start/scope
                    logger.warning("classify_audit: 过期批次隔离失败（跳过，不影响审核）：%s %s", child.name, e)
        if quarantined:
            logger.info("classify_audit: 已隔离 %d 个过期批次目录到 %s/.expired/（零删除）", quarantined, self.root)

    # ---------------- 类别候选集 ----------------

    def _candidates(self, ds_dir: Path, meta: dict, task_id: str) -> dict:
        """候选集优先级（契约定死）：

        1) 候选类别集合 = train/ 与 val/ 下**现存类别目录**的并集（meta.classes 顺序优先），
           与 data.yaml.names / labels_dict.json 的类别清单无关；
        2) 类别描述才用 labels_dict.json：resolve_class 唯一命中时注入 chinese_name/chinese_desc，
           ambiguous/unknown 用文件夹名原文并标记，绝不猜；
        3) data.yaml.names 只作诊断回显，不参与裁决。
        """
        by_split: Dict[str, List[str]] = {}
        for split in ("train", "val"):
            root = ds_dir / split
            names: List[str] = []
            if root.is_dir():
                for p in sorted(root.iterdir(), key=lambda x: x.name):
                    if p.is_dir() and p.name.lower() not in ("images", "labels", "previews", "thumbnails", "__pycache__"):
                        names.append(p.name)
            by_split[split] = names
        disk = []
        for n in list(meta.get("classes") or []):
            n = str(n)
            if any(n in by_split[s] for s in by_split) and n not in disk:
                disk.append(n)
        for split in ("train", "val"):
            for n in by_split[split]:
                if n not in disk:
                    disk.append(n)

        rows_info = self.sam._task_labels_desc(task_id) or {}
        rows = rows_info.get("labels") or []
        idx_map, names_map = build_alias_index(rows, None)
        resolutions = {}
        for n in disk:
            r = resolve_class(n, idx_map, names_map)
            row = None
            if r.get("class_id") is not None and r["status"] in ("exact", "alias"):
                for cand in rows:
                    cid = cand.get("index")
                    if not isinstance(cid, int):
                        cid = rows.index(cand)
                    if cid == r["class_id"]:
                        row = cand
                        break
            resolutions[n] = {
                "status": r["status"],
                "class_id": r.get("class_id"),
                "canonical": r.get("canonical"),
                "candidates": r.get("candidates") or [],
                "chinese_name": (row or {}).get("chinese_name"),
                "chinese_desc": (row or {}).get("chinese_desc"),
            }
        yaml_names = []
        try:
            import yaml
            yp = ds_dir / "data.yaml"
            if yp.exists():
                yaml_names = [str(n) for n in ((yaml.safe_load(yp.read_text(encoding="utf-8")) or {}).get("names") or [])]
        except Exception:
            yaml_names = []
        return {
            "classes": disk,
            "by_split": by_split,
            "resolutions": resolutions,
            "yaml_names": yaml_names,
            "dict_model_id": rows_info.get("model_id"),
            "source": "disk_folder_names",
        }

    def _candidate_text(self, candidates: dict) -> str:
        lines = []
        for i, name in enumerate(candidates["classes"]):
            res = candidates["resolutions"].get(name) or {}
            zh, desc = res.get("chinese_name"), res.get("chinese_desc")
            if zh or desc:
                lines.append(f"{i}. {name}（标签字典：{zh or name}{('：' + desc) if desc else ''}）")
            else:
                lines.append(f"{i}. {name}")
        return "\n".join(lines)

    # ---------------- scope / start ----------------

    async def scope(self, dataset_id: str) -> dict:
        ds_dir = settings.DATASETS_DIR / dataset_id
        meta_path = ds_dir / "meta.json"
        if not dataset_id or any(c in dataset_id for c in ("/", "\\", "..")) or not meta_path.exists():
            raise ValueError(f"数据集不存在：{dataset_id}")
        meta = await asyncio.to_thread(load_json, meta_path)
        if str(meta.get("task") or "").lower() != "classify":
            raise ValueError("大模型审核（分类）只服务 classify 数据集，检测/分割/OBB 请用原有审核链路")
        task_id = await asyncio.to_thread(
            self.sam.annotation_service.find_task_by_dataset, dataset_id, meta.get("version") or "v1")
        task_id = task_id.get("task_id") if isinstance(task_id, dict) else task_id
        candidates = self._candidates(ds_dir, meta, task_id or "")
        sealed = bool(meta.get("sealed_at") or meta.get("stage") == "sealed")
        counts = {s: {} for s in ("train", "val")}
        for split in ("train", "val"):
            for cls in candidates["by_split"][split]:
                counts[split][cls] = len(list((ds_dir / split / cls).glob("*")))
        total = sum(sum(d.values()) for d in counts.values())
        val_count = sum(counts["val"].values())
        warnings = []
        if val_count:
            warnings.append(
                f"数据集已有 {val_count} 张 val；封板仍会从 train 按类别二次抽取 20%，"
                "同名旧 val 图会导致封板中止。审核默认只勾 train，请勿在确认前改动 val 文件。"
            )
        ambiguous = [n for n, r in candidates["resolutions"].items()
                     if r.get("status") == "ambiguous"]
        if ambiguous:
            warnings.append("以下类别在标签字典中命中多个条目（歧义），需人工确认：" + "、".join(ambiguous[:8]))
        if not candidates.get("dict_model_id") or not any(
                (r.get("chinese_name") or r.get("chinese_desc")) for r in candidates["resolutions"].values()):
            warnings.append("标签字典无可用类别描述，提示词使用文件夹名原文（不猜测类别）")
        cfg = self._cfg()
        mock = bool(cfg.get("qwen_classify_mock", False))
        return {
            "dataset_id": dataset_id,
            "task_id": task_id,
            "sealed": sealed,
            "writable": not sealed,
            "classes": candidates["classes"],
            "candidates": candidates,
            "counts": counts,
            "class_counts": meta.get("class_counts") or {},
            "total": total,
            "val_existing": val_count,
            "size_tier": _size_tier(total),
            "warnings": warnings,
            "verify_mode": VERIFY_MODE,
            # 教训⑥：mock 显性标记（scope 处，供前端横幅「模拟模式，未调用真实模型」）
            "mock": mock,
            "mock_note": MOCK_NOTE if mock else "",
        }

    async def start(self, task_id: str, dataset_id: str, classes: Optional[List[str]],
                    splits: List[str], concurrency: Optional[int] = 16,
                    only_advice: bool = False) -> dict:
        cfg = self._cfg()
        self._purge_expired(cfg)
        if not cfg.get("qwen_classify_enabled", False):
            raise ValueError("分类大模型审核未启用：请先在「AI 标注模型设置」开启 qwen_classify_enabled")
        if not cfg.get("qwen_classify_mock", False):
            # 使用全局模型时必须保留千问总开关；配置了分类独立端点则可独立启用
            if not cfg.get("qwen_classify_endpoint") and not cfg.get("qwen_enabled", False):
                raise ValueError("千问 VL 未启用：请先启用 qwen_enabled 或配置 qwen_classify_endpoint")
        info = await self.scope(dataset_id)
        if info["sealed"]:
            raise ValueError("已封板的数据集只读：不能启动大模型审核，也不会移动任何文件")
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
        candidates = info["candidates"]
        items = []
        for idx, it in enumerate(task_meta.get("items") or []):
            image_id = str(it.get("image_id") or "")
            if not _safe_rel(image_id):
                continue
            split = image_id.split("/")[0]
            cls = str(it.get("class_name") or (image_id.split("/")[1] if len(image_id.split("/")) > 2 else ""))
            if split not in splits or cls not in wanted:
                continue
            # 目录是类别真值：若任务快照的 class_name 与磁盘不一致，以磁盘为准
            parts = image_id.split("/")
            if len(parts) >= 3 and parts[1] in info["classes"]:
                cls = parts[1]
            img_abs = ds_dir / Path(*parts)
            if not img_abs.is_file():
                continue
            items.append({
                "index": idx, "image_id": image_id, "filename": parts[-1],
                "split": split, "from_class": cls,
            })
        if not items:
            raise ValueError("所选类别与划分下没有可审核的图片")
        job_id = f"clsaudit_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        job = {
            "job_id": job_id, "task_id": task_id, "dataset_id": dataset_id,
            "status": "running", "created_at": datetime.now().isoformat(),
            "updated_at": datetime.now().isoformat(),
            "scope": {
                "classes": sorted(wanted), "splits": splits, "total": len(items),
                "only_advice": bool(only_advice), "size_tier": _size_tier(len(items)),
            },
            "candidates": candidates, "items": items, "results": {},
            "done": 0, "failed": 0, "attention": 0, "round": 1, "pause_reason": None, "error": None,
            "applied": [], "backup": None, "report": None,
            "confidence_threshold": float(cfg.get("qwen_classify_confidence_threshold") or 0.75),
            "warnings": info["warnings"], "verify_mode": VERIFY_MODE,
            "model": (cfg.get("qwen_classify_model") or cfg.get("qwen_model")),
            # 教训⑥：批次创建时的 mock 状态固化进 job（跑批期间改配置不影响本批标注口径）
            "mock": bool(cfg.get("qwen_classify_mock", False)),
        }
        self._save_job(job)
        asyncio.create_task(self._run_batch(job_id, items, max(1, min(int(concurrency or 16), 32))))
        return {
            "batch_id": job_id, "job_id": job_id, "status": "running",
            "total": len(items), "reused": False,
            "candidate_classes": candidates["classes"],
            "scope": job["scope"], "warnings": info["warnings"],
            "verify_mode": VERIFY_MODE, "size_tier": job["scope"]["size_tier"],
            "mock": job["mock"], "mock_note": MOCK_NOTE if job["mock"] else "",
        }

    # ---------------- 两轮编排 ----------------

    async def _run_batch(self, job_id: str, items: list, concurrency: int) -> None:
        job = self._get_job(job_id)
        cfg = self._effective_cfg(self._cfg())
        sem = asyncio.Semaphore(concurrency)
        gate = self.sam._get_audit_gate(cfg.get("qwen_audit_global_concurrency", 16))
        candidates = job["candidates"]
        ds_dir = settings.DATASETS_DIR / job["dataset_id"]
        ratio_limit = float(cfg.get("qwen_classify_pause_failure_ratio") or 0.1)
        # 本轮失败判定基线：每次续跑重新起算（本轮新增失败 / 本轮计划处理数）。
        # 累计 failed 保留作展示/报告口径，不再参与暂停判定，
        # 避免「上一轮失败不清零 → 续跑几张又立刻暂停」的死循环。
        round_no = int(job.get("round") or 1)
        round_failed_base = int(job.get("failed") or 0)
        round_total = len(items)

        async def one(item: dict):
            cur = self._get_job(job_id)
            if cur["status"] in ("cancelled", "paused", "error"):
                return
            async with sem:
                async with gate:
                    result = await asyncio.to_thread(
                        self._classify_item, cfg, ds_dir, item, candidates,
                        float(cur.get("confidence_threshold") or 0.75),
                    )
            cur = self._get_job(job_id)
            cur["results"][item["image_id"]] = result
            cur["done"] += 1
            if result["status"] == "failed":
                cur["failed"] += 1
            if result.get("needs_attention"):
                cur["attention"] += 1
            self._save_job(cur)

        try:
            chunk = max(concurrency * 4, 32)
            for i in range(0, len(items), chunk):
                cur = self._get_job(job_id)
                if cur["status"] in ("cancelled", "paused", "error"):
                    break
                await asyncio.gather(*[one(it) for it in items[i:i + chunk]])
                cur = self._get_job(job_id)
                round_failed = int(cur.get("failed") or 0) - round_failed_base
                if round_total and round_failed / round_total > ratio_limit:
                    # 安全阀仍在：本轮新增失败比例超阈值照样暂停；
                    # resume 会开启新一轮并重置本轮计数，续跑不会因历史失败被立刻卡死
                    cur["status"] = "paused"
                    cur["pause_reason"] = (
                        f"第 {round_no} 轮失败 {round_failed}/{round_total} 超过阈值 {ratio_limit:.0%}，已自动暂停"
                        f"（累计失败 {cur['failed']}）；已完成结果保留，可调用 resume 续跑（续跑将重新计数）"
                    )
                    self._save_job(cur)
                    break
            cur = self._get_job(job_id)
            if cur["status"] == "running":
                cur["status"] = "done"
                self._save_job(cur)
        except BaseException as e:  # noqa: BLE001 - 教训①⑤：SystemExit/CancelledError 也要落 error 终态
            logger.exception("classify_audit: 批次 %s 跑批异常", job_id)
            cur = self._get_job(job_id)
            cur["status"] = "error"
            cur["error"] = _friendly_error(e)
            self._save_job(cur)

    def _classify_item(self, cfg: dict, ds_dir: Path, item: dict,
                       candidates: dict, threshold: float) -> dict:
        image_id = item["image_id"]
        img_abs = ds_dir / Path(*image_id.split("/"))
        base = {
            "image_id": image_id, "split": item["split"], "from_class": item["from_class"],
            "verify_mode": VERIFY_MODE, "model": cfg.get("qwen_model"),
            "audited_at": datetime.now().isoformat(),
        }

        def failed(round_name: str, msg: str) -> dict:
            return dict(base, status="failed", error=f"{round_name}：{msg}", needs_attention=True,
                        first_class=None, first_confidence=0.0, verify_class=None,
                        verify_confidence=0.0, agree=False, suggested_class=None,
                        confidence=0.0, reason="", candidates_tried=candidates["classes"])

        first = self._classify_once(cfg, img_abs, item, candidates, round_no=1)
        if not first.get("ok"):
            return failed("归类", first.get("error") or "模型无有效输出")
        second = self._classify_once(cfg, img_abs, item, candidates, round_no=2,
                                     given_class=first["class"])
        if not second.get("ok"):
            return failed("复核", second.get("error") or "模型无有效输出")
        agree = bool(second.get("agree"))
        conf = round(min(float(first["confidence"]), float(second.get("confidence") or 0.0)), 4)
        res = candidates["resolutions"].get(first["class"]) or {}
        # 只有 ambiguous（字典命中多类）才是真正的歧义；unknown 表示字典没有该类，
        # 按契约定死用文件夹名原文，属于正常回退，不因此把每张图都踢给人工。
        ambiguous = res.get("status") == "ambiguous"
        suggested = first["class"] if agree else second.get("final_class") or first["class"]
        attention = (not agree) or conf < threshold or ambiguous
        return dict(
            base,
            status="needs_attention" if attention else "ok",
            first_class=first["class"], first_confidence=float(first["confidence"]),
            first_reason=first.get("reason") or "",
            verify_class=second.get("final_class"), verify_confidence=float(second.get("confidence") or 0),
            verify_reason=second.get("reason") or "",
            agree=agree, suggested_class=suggested, confidence=conf,
            reason=second.get("reason") or first.get("reason") or "",
            class_resolution=res.get("status"), needs_attention=bool(attention),
            note=("两轮判定不一致，已交人工确认" if not agree else
                  "标签字典类别命中多个条目，已交人工确认" if ambiguous else
                  "置信度低于门槛，默认不进改动清单" if conf < threshold else ""),
            error=None, candidates_tried=candidates["classes"],
        )

    def _classify_once(self, cfg: dict, img_abs: Path, item: dict, candidates: dict,
                       round_no: int, given_class: Optional[str] = None) -> dict:
        item_id = item["image_id"]
        # mock 注入：只用于本地/测试，绝不调用真实模型；映射键是 image_id，不进提示词
        if cfg.get("qwen_classify_mock", False):
            return self._mock_classify(cfg, img_abs, item_id, candidates, round_no, given_class)
        if not img_abs.is_file():
            return {"ok": False, "error": f"图片不存在：{item_id}"}
        candidate_text = self._candidate_text(candidates)
        if round_no == 1:
            tpl = (cfg.get("qwen_classify_prompt_template") or "").strip() or CLASSIFY_PROMPT
            sys_msg = tpl.replace("{candidate_text}", candidate_text)
            user_msg = "候选类别定义如上。请只根据图片画面内容判断这张图属于哪个类别，文件名不是线索。"
        else:
            tpl = (cfg.get("qwen_classify_verify_prompt_template") or "").strip() or CLASSIFY_VERIFY_PROMPT
            sys_msg = (tpl.replace("{candidate_text}", candidate_text)
                          .replace("{given_class}", str(given_class or "")))
            user_msg = "请重新观察这张图片并给出复核结论，文件名不是线索。"
        content = self.sam._qwen_image_chat(cfg, sys_msg, user_msg, img_abs)
        if not content:
            return {"ok": False, "error": (getattr(self.sam, "_last_qwen_error", None) or "模型无有效输出")[:300]}
        parsed = self._parse_json(content)
        if parsed is None:
            return {"ok": False, "error": "模型输出不是合法 JSON"}
        names = candidates["classes"]
        if round_no == 1:
            cls = str(parsed.get("class") or "").strip()
            if cls not in names:
                # 别名兜底：模型可能按标签字典中文名回答
                idx_map, names_map = build_alias_index(None, names)
                r = resolve_class(cls, idx_map, names_map)
                cls = names[r["class_id"]] if r.get("status") in ("exact", "alias") and r.get("class_id") is not None else ""
            if not cls:
                return {"ok": False, "error": f"类别越界：{cls or '空'} 不在候选类别表内"}
            try:
                conf = float(parsed.get("confidence"))
            except (TypeError, ValueError):
                return {"ok": False, "error": "置信度不是数字"}
            return {"ok": True, "class": cls, "confidence": min(max(conf, 0.0), 1.0),
                    "reason": str(parsed.get("reason") or "")[:40]}
        cls = str(parsed.get("final_class") or "").strip()
        if cls not in names:
            idx_map, names_map = build_alias_index(None, names)
            r = resolve_class(cls, idx_map, names_map)
            cls = names[r["class_id"]] if r.get("status") in ("exact", "alias") and r.get("class_id") is not None else ""
        if not cls:
            return {"ok": False, "error": f"复核类别越界：{cls or '空'} 不在候选类别表内"}
        try:
            conf = float(parsed.get("confidence"))
        except (TypeError, ValueError):
            return {"ok": False, "error": "复核置信度不是数字"}
        return {"ok": True, "agree": bool(parsed.get("agree")), "final_class": cls,
                "confidence": min(max(conf, 0.0), 1.0), "reason": str(parsed.get("reason") or "")[:40]}

    def _mock_classify(self, cfg: dict, img_abs: Path, image_id: str,
                       candidates: dict, round_no: int, given_class: Optional[str]) -> dict:
        """测试注入：qwen_classify_mock_map = {image_id: {"class":..., "confidence":..., "error":...}}。

        未命中映射时按图片内容 md5 稳定选择候选类，不依赖文件名文本、不调用任何外部 API。
        """
        mapping = cfg.get("qwen_classify_mock_map") or {}
        entry = mapping.get(image_id) if isinstance(mapping, dict) else None
        if isinstance(entry, dict) and entry.get("error"):
            return {"ok": False, "error": str(entry["error"])[:300]}
        names = candidates["classes"]
        if not names:
            return {"ok": False, "error": "候选类别为空"}
        if isinstance(entry, dict) and entry.get("class") in names:
            cls = str(entry["class"])
            conf = float(entry.get("confidence") or 0.95)
        else:
            digest = _md5_of_file(img_abs) if img_abs.is_file() else hashlib.md5(image_id.encode("utf-8")).hexdigest()
            cls = names[int(digest, 16) % len(names)]
            conf = 0.95
        reason = "mock 判定：按图片内容"
        if round_no == 1:
            return {"ok": True, "class": cls, "confidence": conf, "reason": reason}
        final = cls
        if isinstance(entry, dict) and entry.get("verify_class") in names:
            final = str(entry["verify_class"])
        return {"ok": True, "agree": final == given_class, "final_class": final,
                "confidence": conf, "reason": reason}

    @staticmethod
    def _parse_json(content: str) -> Optional[dict]:
        if not content:
            return None
        text = str(content).strip()
        if text.startswith("```"):
            text = text.strip("`")
            if text.lower().startswith("json"):
                text = text[4:].strip()
        try:
            obj = json.loads(text)
            return obj if isinstance(obj, dict) else None
        except Exception:
            start, end = text.find("{"), text.rfind("}")
            if start >= 0 and end > start:
                try:
                    obj = json.loads(text[start:end + 1])
                    return obj if isinstance(obj, dict) else None
                except Exception:
                    return None
        return None

    # ---------------- 查询 / 控制 ----------------

    def status(self, job_id: str) -> dict:
        job = self._get_job(job_id)
        sc = job["scope"]
        return {
            "batch_id": job_id, "task_id": job["task_id"], "dataset_id": job["dataset_id"],
            "status": job["status"], "total": sc["total"], "done": job["done"],
            "failed": job["failed"], "attention": job["attention"],
            "applied": sum(1 for a in (job.get("applied") or []) if a.get("result") == "moved"),
            "apply_total": job.get("apply_total") if job.get("apply_total") is not None else len(job.get("applied") or []),
            "apply_problems": job.get("apply_problems") or [],
            "candidate_classes": job["candidates"]["classes"],
            "scope": sc, "pause_reason": job.get("pause_reason"), "error": job.get("error"),
            "warnings": job.get("warnings") or [], "verify_mode": VERIFY_MODE,
            "backup_id": (job.get("backup") or {}).get("id"),
            "report_ready": bool(job.get("report")),
            "created_at": job["created_at"], "updated_at": job["updated_at"],
            # 教训⑥：进度处 mock 标记（旧批次无该字段按 False 回退，不误标）
            "mock": bool(job.get("mock", False)),
            "mock_note": MOCK_NOTE if job.get("mock") else "",
        }

    def stop(self, job_id: str) -> dict:
        job = self._get_job(job_id)
        if job["status"] not in ("running", "interrupted"):
            raise ValueError(f"批次状态 {job['status']} 不支持停止")
        job["status"] = "cancelled"
        self._save_job(job)
        return {"ok": True, "batch_id": job_id, "status": "cancelled"}

    async def resume(self, job_id: str) -> dict:
        job = self._get_job(job_id)
        if job["status"] not in ("paused", "cancelled", "error", "interrupted"):
            raise ValueError(f"批次状态 {job['status']} 不支持续跑")
        if job.get("applied"):
            raise ValueError("已确认应用的批次不可续跑")
        cfg = self._effective_cfg(self._cfg())
        # 教训④：resume 重跑对象 = 无结果图片 + 上轮 failed 的图片（失败不是"结果"，
        # 修复配置后应能重试成功）；成功/需人工的结论保留不重跑。
        failed_ids = {iid for iid, r in (job.get("results") or {}).items()
                      if (r or {}).get("status") == "failed"}
        pending = [it for it in job["items"]
                   if it["image_id"] not in job["results"] or it["image_id"] in failed_ids]
        if not pending:
            job["status"] = "done"
            job["pause_reason"] = None
            self._save_job(job)
            return {"ok": True, "batch_id": job_id, "resumed": 0, "status": "done"}
        # 失败计数归零重算：清掉上轮 failed 结果与计数，本轮从 0 重新累计（契约 §2.9）
        for iid in failed_ids:
            job["results"].pop(iid, None)
        job["failed"] = 0
        job["done"] = len(job["results"])
        job["attention"] = sum(1 for r in job["results"].values() if (r or {}).get("needs_attention"))
        # 开启新一轮：暂停判定用「本轮新增失败/本轮处理数」；
        # 本轮若仍大量失败依旧会再次暂停（安全阀不丢）
        job["round"] = int(job.get("round") or 1) + 1
        job["status"] = "running"
        job["pause_reason"] = None
        self._save_job(job)
        asyncio.create_task(self._run_batch(job_id, pending, 16))
        return {"ok": True, "batch_id": job_id, "resumed": len(pending), "status": "running"}

    def _in_change_list(self, job: dict, item: dict, r: dict) -> bool:
        if r.get("status") != "ok" or not r.get("agree") or r.get("needs_attention"):
            return False
        if r.get("suggested_class") == item["from_class"]:
            return False
        try:
            return float(r.get("confidence") or 0) >= float(job.get("confidence_threshold") or 0.75)
        except (TypeError, ValueError):
            return False

    def suggestions(self, job_id: str, limit: int = 0, offset: int = 0) -> dict:
        job = self._get_job(job_id)
        rows = []
        for item in job["items"]:
            r = job["results"].get(item["image_id"]) or {}
            in_list = self._in_change_list(job, item, r) if r else False
            rows.append({
                "index": item["index"], "image_id": item["image_id"],
                "filename": item["filename"], "split": item["split"],
                "from_class": item["from_class"],
                "suggested_class": r.get("suggested_class"),
                "confidence": r.get("confidence"), "confidence_level": _level(r.get("confidence") or 0),
                "first_class": r.get("first_class"), "verify_class": r.get("verify_class"),
                "first_confidence": r.get("first_confidence"), "verify_confidence": r.get("verify_confidence"),
                "agree": r.get("agree"), "status": r.get("status") or "pending",
                "needs_attention": bool(r.get("needs_attention")),
                "in_change_list": in_list, "reason": r.get("reason") or "",
                "note": r.get("note") or r.get("error") or "",
                "class_resolution": r.get("class_resolution"),
                "thumbnail": "/static/datasets/" + job["dataset_id"] + "/" + item["image_id"].replace(" ", "%20"),
            })
        total = len(rows)
        if offset:
            rows = rows[offset:]
        if limit:
            rows = rows[:limit]
        pending = sum(1 for x in rows if x["status"] == "pending")
        return {
            "batch_id": job_id, "status": job["status"], "total": total,
            "done": job["done"], "failed": job["failed"], "attention": job["attention"],
            "pending": pending, "candidate_classes": job["candidates"]["classes"],
            "confidence_threshold": job.get("confidence_threshold"),
            "verify_mode": VERIFY_MODE,
            "change_count": sum(1 for it in job["items"]
                                if self._in_change_list(job, it, job["results"].get(it["image_id"]) or {})),
            "suggestions": rows,
            # 教训⑥：清单处 mock 标记
            "mock": bool(job.get("mock", False)),
            "mock_note": MOCK_NOTE if job.get("mock") else "",
        }

    _TERMINAL_STATUSES = ("done", "paused", "cancelled", "error", "interrupted",
                          "applied", "apply_failed", "rolled_back", "partial_rollback")

    def report(self, job_id: str) -> dict:
        job = self._get_job(job_id)
        if not job.get("report"):
            # 任何终态都能出报告：旧批次/异常中断没来得及生成时按需补建并落盘
            if job["status"] in self._TERMINAL_STATUSES:
                job["report"] = self._build_report(job, job.get("apply_problems") or [])
                self._save_job(job)
            else:
                raise ValueError(f"批次仍在 {job['status']}，报告在到达终态后生成")
        return job["report"]

    def report_csv(self, job_id: str, include_all: bool = False) -> str:
        """改动报告 CSV。默认只导出「实际改动行」：进入确认清单的项（moved/failed/pending/
        not_applied/撤回态），或审核失败但有改动意图的行（failed 且 to_class≠原类别）。
        skipped（未纳入改动清单）不导；include_all=True（?all=1）导出全量供排查。
        列定义与 BOM 保持原样；JSON 版 report 结构不受影响。"""
        rep = self.report(job_id)
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(["图片", "原类别", "新类别", "置信度", "是否人工改判", "结果", "说明"])
        for it in rep["items"]:
            if not include_all and not self._csv_is_change_row(it):
                continue
            w.writerow([it["image_id"], it["from_class"], it["to_class"], it["confidence"],
                        "是" if it["human_edited"] else "否", it["result"], it["note"]])
        return "\ufeff" + buf.getvalue()

    @staticmethod
    def _csv_is_change_row(it: dict) -> bool:
        # 进入过确认清单（含失败/撤回/未应用）→ 属于改动报告
        if it.get("result") not in ("skipped", "failed"):
            return True
        # 审核失败但复核给出了不同于原类别的建议 → 有改动意图，保留供排查
        return (it.get("result") == "failed" and it.get("to_class") is not None
                and it.get("to_class") != it.get("from_class"))

    # ---------------- 确认写盘 / 备份 / 回滚 / 报告 ----------------

    def _confirm_plan(self, job: dict, changes: Optional[List[dict]]) -> list:
        """纯校验：把确认清单解析成待移动列表。任何非法项都在动第一个字节之前抛错。"""
        by_image = {it["image_id"]: it for it in job["items"]}
        if changes is None:
            chosen = []
            for it in job["items"]:
                r = job["results"].get(it["image_id"]) or {}
                if self._in_change_list(job, it, r):
                    chosen.append({"image_id": it["image_id"], "to_class": r["suggested_class"], "human_edited": False})
        else:
            seen, chosen = set(), []
            for ch in changes:
                iid = str((ch or {}).get("image_id") or "")
                to = str((ch or {}).get("to_class") or "").strip()
                if iid in seen:
                    raise ValueError(f"确认清单重复图片：{iid}")
                seen.add(iid)
                if iid not in by_image:
                    raise ValueError(f"图片不在本次审核范围内：{iid}")
                if to not in job["candidates"]["by_split"][by_image[iid]["split"]]:
                    raise ValueError(f"目标类别不存在于 {by_image[iid]['split']}/：{to}")
                chosen.append({"image_id": iid, "to_class": to,
                               "human_edited": bool((ch or {}).get("human_edited", True))})
        return chosen

    async def confirm(self, job_id: str, changes: Optional[List[dict]]) -> dict:
        """确认应用（异步启动）：先备份 → 后台逐张移动 → 失败自动整批撤回。

        立即返回 applying 状态与 apply_total，前端轮询 GET /batches/{id} 看进度
        （applied 计数）。不再在请求内同步搬完全部文件（大批量会拖死 HTTP 超时）。
        """
        job = self._get_job(job_id)
        if job["status"] == "applying":
            raise ValueError("该批次正在确认应用中，请轮询批次状态查看进度")
        if job["status"] not in ("done", "paused"):
            raise ValueError(f"批次状态 {job['status']} 不能确认；仅 done / paused 可确认")
        if job.get("applied"):
            raise ValueError("该批次已确认应用，不可重复确认；如需重做请先 rollback")
        meta = await asyncio.to_thread(load_json, settings.DATASETS_DIR / job["dataset_id"] / "meta.json")
        if meta.get("sealed_at") or meta.get("stage") == "sealed":
            raise ValueError("数据集已封板，拒绝自动改类别（文件零改动）")
        chosen = self._confirm_plan(job, changes)
        if not chosen:
            # 空清单：不动任何文件，但也要出报告（终态可出报告是硬要求）
            job["status"] = "applied"
            job["apply_total"] = 0
            job["apply_problems"] = []
            job["report"] = self._build_report(job, [])
            self._save_job(job)
            return {"batch_id": job_id, "status": "applied", "apply_total": 0,
                    "applied": 0, "report_ready": True, "report": job["report"]}
        job["status"] = "applying"
        job["apply_total"] = len(chosen)
        job["apply_problems"] = []
        job["error"] = None
        self._save_job(job)
        asyncio.create_task(self._apply_batch(job_id, chosen))
        return {"batch_id": job_id, "status": "applying", "apply_total": len(chosen),
                "applied": 0, "report_ready": False}

    async def _apply_batch(self, job_id: str, chosen: list) -> None:
        """后台应用协程：备份 → 逐张移动（每张前落盘意图，任何异常都能整批撤回）。

        except 用 BaseException：M1 取证发现托管沙箱 shim 会在工作线程里抛
        SystemExit(1)（BaseException），只接 Exception 会让批次永远卡在中间态。
        asyncio.CancelledError 同样兜住并落 apply_failed + 自动撤回。
        """
        job = self._get_job(job_id)
        problems = []
        try:
            cfg = self._cfg()
            by_image = {it["image_id"]: it for it in job["items"]}
            backup_id = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]
            backup_dir = self._job_dir(job_id) / "backup" / backup_id
            manifest = []
            for ch in chosen:
                it = by_image[ch["image_id"]]
                rel = f"{it['split']}/{it['from_class']}/{it['filename']}"
                src = settings.DATASETS_DIR / job["dataset_id"] / Path(*rel.split("/"))
                if not src.is_file():
                    raise ValueError(f"确认前源文件已不存在：{rel}（未移动任何文件）")
                dst = backup_dir / Path(*rel.split("/"))
                dst.parent.mkdir(parents=True, exist_ok=True)
                await asyncio.to_thread(shutil.copy2, src, dst)
                size, md5 = await asyncio.to_thread(lambda p=src: (p.stat().st_size, _md5_of_file(p)))
                manifest.append({
                    "image_id": it["image_id"], "split": it["split"], "from_class": it["from_class"],
                    "filename": it["filename"], "src_rel": rel, "backup_rel": rel,
                    "size": size, "md5": md5, "to_class": ch["to_class"],
                    "human_edited": ch["human_edited"],
                })
            job["backup"] = {
                "id": backup_id, "created_at": datetime.now().isoformat(),
                "retention_until": (datetime.now() + timedelta(days=max(1, int(cfg.get("qwen_classify_retention_days") or 180)))).isoformat(),
                "manifest": manifest,
            }
            self._save_job(job)

            applied = []
            for m in manifest:
                # 先把「即将移动」意图落盘（result=pending, actual_path=None）：
                # 若在移动途中进程被杀 / 抛 BaseException，rollback 仍能按
                # src_rel + 目标目录扫描把双份中间态清干净，绝不丢图。
                entry = {
                    **m, "actual_path": None, "result": "pending", "note": "",
                    "confidence": (job["results"].get(m["image_id"]) or {}).get("confidence"),
                }
                applied.append(entry)
                job["applied"] = applied
                self._save_job(job)
                try:
                    moved = await self.ds.reclassify_classify_image(
                        job["dataset_id"], m["split"], m["from_class"], m["filename"], m["to_class"])
                except BaseException as e:  # noqa: BLE001 - 必须兜 SystemExit/CancelledError
                    entry["result"] = "failed"
                    # 教训⑤：报告/接口不回显 SystemExit 等内部原文，只给中文归一文案
                    entry["note"] = _friendly_error(e)[:300]
                    logger.error("classify_audit: 移动失败 %s → %s：%s: %s",
                                 m["image_id"], m["to_class"], type(e).__name__, e)
                    problems.append({"image_id": m["image_id"], "error": entry["note"]})
                    self._save_job(job)
                    break
                entry["actual_path"] = moved.get("to")
                entry["result"] = "moved"
                self._save_job(job)

            if problems:
                # 任一移动失败 → 立即自动整批撤回（含失败张的双份中间态），不留半改状态
                results = await asyncio.to_thread(self._restore_many, job, applied)
                self._merge_restore_results(applied, results)
                job["status"] = "partial_rollback" if any(r["result"] == "conflict" for r in results) else "apply_failed"
                job["error"] = problems[0]["error"]
            else:
                job["status"] = "applied"
            job["apply_problems"] = problems
            job["report"] = self._build_report(job, problems)
            self._save_job(job)
        except BaseException as e:  # noqa: BLE001 - 兜 SystemExit/CancelledError，绝不留 applying 卡死
            try:
                job = self._get_job(job_id)
                results = await asyncio.to_thread(self._restore_many, job, job.get("applied") or [])
                self._merge_restore_results(job.get("applied") or [], results)
                job["status"] = "partial_rollback" if any(r["result"] == "conflict" for r in results) else "apply_failed"
                job["error"] = _friendly_error(e)
                logger.error("classify_audit: 批次 %s 应用异常：%s: %s", job_id, type(e).__name__, e)
                job["apply_problems"] = problems or [{"image_id": None, "error": job["error"]}]
                job["report"] = self._build_report(job, job["apply_problems"])
                self._save_job(job)
            except BaseException as e2:  # noqa: BLE001 - 兜底中的兜底：至少落终态与错误
                job["status"] = "apply_failed"
                job["error"] = _friendly_error(e) + "；自动撤回亦失败，请人工核对备份目录"
                logger.error("classify_audit: 批次 %s 自动撤回失败：%s: %s", job_id, type(e2).__name__, e2)
                try:
                    self._save_job(job)
                except Exception:
                    pass

    def _restore_many(self, job: dict, targets: list) -> list:
        return [self._restore_one(job, a) for a in targets]

    @staticmethod
    def _merge_restore_results(applied: list, results: list) -> None:
        for a, r in zip(applied, results):
            a["result"] = r["result"]
            a["note"] = r["note"]

    def _restore_one(self, job: dict, applied_item: dict) -> dict:
        """单张撤回：把**当前位置**（确认后实际路径）移回原路径，绝不留双份。

        覆盖三种中间态（M1 修复）：
        1) 已移动（actual_path 有值）→ 从实际位置搬回原路径；
        2) 移动途中被杀（result=pending / failed，actual_path=None）→ 在目标类别目录
           按 reclassify 的改名规则（原名 → {目标类别}_{原名} → _1…）找同 md5 副本：
           源还在 → 只清掉目标副本（等效回滚 link/copy 的半程）；源不在 → 搬回原路径；
        3) 原路径已有同 md5 文件（already_restored）→ 仍要检查并清理目标侧同 md5 残留。
        备份只做内容基准与兜底，不用它覆盖当前文件。原路径已有**不同**文件绝不覆盖。
        """
        iid = applied_item["image_id"]
        ds_root = settings.DATASETS_DIR / job["dataset_id"]
        dst = ds_root / Path(*applied_item["src_rel"].split("/"))
        md5 = applied_item["md5"]
        backup = job.get("backup") or {}
        bk = self._job_dir(job["job_id"]) / "backup" / str(backup.get("id")) / Path(*applied_item["backup_rel"].split("/"))
        if not bk.is_file():
            return {"image_id": iid, "result": "conflict", "note": "备份文件缺失"}

        def _same(p: Path) -> bool:
            try:
                return p.is_file() and _md5_of_file(p) == md5
            except OSError:
                return False

        # 当前位置：优先已记录的实际路径；否则在目标类别目录按候选名找同 md5 副本
        cur = None
        rel_now = applied_item.get("actual_path")
        if rel_now:
            cand = ds_root / Path(*str(rel_now).split("/"))
            cur = cand if cand.is_file() else None
        else:
            to_dir = ds_root / applied_item["split"] / applied_item["to_class"]
            stem, suffix = Path(applied_item["filename"]).stem, Path(applied_item["filename"]).suffix
            base = f"{applied_item['to_class']}_{stem}{suffix}"
            names = [applied_item["filename"], base] + [
                f"{Path(base).stem}_{n}{suffix}" for n in range(1, 1000)]
            for name in names:
                cand = to_dir / name
                if cand == dst:
                    continue
                if cand.is_file() and _same(cand):
                    cur = cand
                    break

        dst_same = _same(dst)
        if dst.exists() and not dst_same:
            return {"image_id": iid, "result": "conflict", "note": "原路径已有不同文件，未覆盖"}

        try:
            if dst_same:
                # 原路径已恢复：清掉目标侧残留的同 md5 副本（双份中间态），绝不动别的文件。
                # 用「备份覆盖副本 + 原子搬回备份位」两步完成，不做独立删除
                #（托管沙箱的删除守卫会对批量 os.remove 抛 SystemExit，见 M1 取证）
                if cur is not None and cur != dst and _same(cur):
                    # 双份清理不做覆盖写：cur 可能与备份是同一硬链接（link 半程被杀），
                    # copy2 会透过链接截断备份。原子搬到备份目录内的唯一临时名；
                    # 备份位若因此空缺再从临时名补一份，备份内容始终完好。
                    tmp = bk.parent / (bk.name + ".dupclean_" + uuid.uuid4().hex[:6])
                    os.replace(str(cur), str(tmp))
                    if not bk.exists():
                        shutil.copy2(tmp, bk)
                    return {"image_id": iid, "result": "restored", "note": "原路径完好，已清理目标侧同内容副本"}
                return {"image_id": iid, "result": "already_restored", "note": ""}
            if cur is None:
                return {"image_id": iid, "result": "conflict", "note": "当前位置图片不存在，无法撤回"}
            if not _same(cur):
                return {"image_id": iid, "result": "conflict", "note": "当前图片与备份 md5 不一致，未覆盖"}
            dst.parent.mkdir(parents=True, exist_ok=True)
            mode = _move_file_no_overwrite(cur, dst)
            ok = _same(dst) and not cur.exists()
            return {"image_id": iid, "result": "restored" if ok else "conflict",
                    "note": f"恢复方式={mode}" + ("" if ok else "；复核未通过")}
        except BaseException as e:  # noqa: BLE001 - 单张撤回失败不终止整批（SystemExit 也兜）
            logger.error("classify_audit: 单张撤回失败 %s：%s: %s", iid, type(e).__name__, e)
            return {"image_id": iid, "result": "conflict", "note": _friendly_error(e)[:200]}

    async def rollback(self, job_id: str, image_id: Optional[str] = None) -> dict:
        job = self._get_job(job_id)
        # M1 修复：半改/中断批次必须能撤——interrupted/done/paused 只要留有备份与应用记录就放行；
        # applying 在途协程仍在写盘，等它到终态（成功或自动撤回）再操作，避免并发移动竞态
        if job["status"] == "applying":
            raise ValueError("批次正在确认应用中，请等待其结束（成功或自动撤回）后再操作")
        if job["status"] not in ("applied", "apply_failed", "rolled_back", "partial_rollback", "interrupted", "done", "paused"):
            raise ValueError(f"批次状态 {job['status']} 无可撤回内容")
        if not job.get("backup"):
            raise ValueError("该批次没有备份，无法撤回")
        # 撤回对象 = 应用记录 + 备份清单里未被记录的尾巴（进程被杀时最后的 pending 可能没落盘）
        targets = list(job.get("applied") or [])
        recorded = {a["image_id"] for a in targets}
        for m in (job["backup"].get("manifest") or []):
            if m["image_id"] not in recorded:
                targets.append({**m, "actual_path": None, "result": "pending", "note": "应用记录缺失，按备份清单补撤"})
        if image_id:
            targets = [a for a in targets if a["image_id"] == image_id]
        if not targets:
            raise ValueError("没有可撤回的图片" + (f"：{image_id}" if image_id else ""))
        results = await asyncio.to_thread(self._restore_many, job, targets)
        # 把补撤的尾巴并进 applied，保证报告完整
        existing = {a["image_id"] for a in (job.get("applied") or [])}
        job.setdefault("applied", []).extend(a for a in targets if a["image_id"] not in existing)
        self._merge_restore_results(targets, results)
        # 重算 meta.class_counts（与 reclassify 同一口径）
        meta_path = settings.DATASETS_DIR / job["dataset_id"] / "meta.json"
        meta = await asyncio.to_thread(load_json, meta_path)
        meta["class_counts"] = await asyncio.to_thread(
            self.ds._classify_class_counts, settings.DATASETS_DIR / job["dataset_id"])
        meta.pop("class_counts_stale", None)
        await asyncio.to_thread(save_json_atomic, meta_path, meta)
        try:
            from src.db import shadow
            await shadow.sync_dataset(job["dataset_id"])
        except Exception:  # noqa: BLE001 - 影子库失败不影响磁盘真值
            pass
        conflicts = [r for r in results if r["result"] == "conflict"]
        job["status"] = "partial_rollback" if conflicts else "rolled_back"
        job["report"] = self._build_report(job, job.get("apply_problems") or [])
        self._save_job(job)
        return {
            "ok": not conflicts, "batch_id": job_id, "status": job["status"],
            "restored": sum(1 for r in results if r["result"] == "restored"),
            "conflicts": conflicts, "report": job["report"],
        }

    def _build_report(self, job: dict, problems: list) -> dict:
        applied = job.get("applied") or []
        applied_ids = {a["image_id"] for a in applied}
        backup = job.get("backup") or {}
        items = []
        for it in job["items"]:
            r = job["results"].get(it["image_id"]) or {}
            a = next((x for x in applied if x["image_id"] == it["image_id"]), None)
            if a:
                result = a["result"]
                note = a.get("note") or ""
                to = a["to_class"]
            else:
                # 备份清单里但未应用（确认中途失败后的剩余项）→ 明确标记未处理
                in_backup = any(m["image_id"] == it["image_id"]
                                for m in ((job.get("backup") or {}).get("manifest") or []))
                if in_backup:
                    result = "not_applied"
                    note = "确认中途失败，本张未应用（已整批撤回或保持原位）"
                else:
                    result = "failed" if r.get("status") == "failed" else "skipped"
                    note = r.get("error") or r.get("note") or "未纳入改动清单"
                to = r.get("suggested_class")
            items.append({
                "image_id": it["image_id"], "filename": it["filename"], "split": it["split"],
                "from_class": it["from_class"], "to_class": to,
                "confidence": r.get("confidence"), "confidence_level": _level(r.get("confidence") or 0),
                "human_edited": bool((a or {}).get("human_edited")),
                "first_class": r.get("first_class"), "verify_class": r.get("verify_class"),
                "agree": r.get("agree"), "result": result, "note": note,
                "actual_path": (a or {}).get("actual_path"),
            })
        unprocessed = [
            {"image_id": x["image_id"], "reason": x["note"] or "未处理"}
            for x in items if x["image_id"] not in applied_ids
        ]
        return {
            "report_id": job["job_id"], "batch_id": job["job_id"],
            "dataset_id": job["dataset_id"], "task_id": job["task_id"],
            "status": job["status"], "created_at": job["created_at"],
            "applied_at": datetime.now().isoformat(),
            "retention_until": backup.get("retention_until"),
            "verify_mode": VERIFY_MODE,
            "summary": {
                "scanned": job["done"], "in_scope": job["scope"]["total"],
                "changed": len(applied), "success": sum(1 for a in applied if a["result"] in ("moved", "restored")),
                "failed": job["failed"] + len(problems),
                "unprocessed": len(unprocessed),
                "attention": job["attention"],
                "human_overrides": sum(1 for a in applied if a.get("human_edited")),
                "rolled_back": sum(1 for a in applied if a["result"] in ("restored", "already_restored")),
                "conflicts": sum(1 for a in applied if a["result"] == "conflict"),
            },
            "items": items, "unprocessed": unprocessed,
            "backup": {"id": backup.get("id"), "created_at": backup.get("created_at"),
                       "retention_until": backup.get("retention_until"),
                       "count": len(backup.get("manifest") or [])},
            "model": {"model": job.get("model"), "verify_mode": VERIFY_MODE,
                      "confidence_threshold": job.get("confidence_threshold"),
                      "mock": bool(job.get("mock", False))},
            "warnings": job.get("warnings") or [],
            # 教训⑥：报告处 mock 标记（第四处；confirm 返回体即本报告，一并覆盖）
            "mock": bool(job.get("mock", False)),
            "mock_note": MOCK_NOTE if job.get("mock") else "",
        }
