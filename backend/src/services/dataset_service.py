import json
import zipfile
import tarfile
import shutil
import math
import asyncio
import time
import threading
import concurrent.futures
import hashlib
import yaml
import os
import re
import logging
import tempfile
import random
from pathlib import Path
from datetime import datetime
from typing import Optional
from PIL import Image
from fastapi import UploadFile, HTTPException
from src.core.lifecycle import record_error, record_heartbeat
from src.core.settings import settings, seal_threshold_for
from src.utils.fs_tree import build_tree
from src.utils.class_labels import model_class_names, merge_classes_with_model, resolve_library_root_id
from src.utils.class_labels import (
    is_placeholder_classes as _is_placeholder_names,
    class_alignment, resolve_class, build_alias_index, read_label_rows, norm_class_name,
)
from src.utils import zip_guard
from src.utils.json_io import load_json, save_json_atomic
from src.services.annotation_importers import import_external_annotations
from src.services.annotation_service import (
    decode_yolo_line, yolo_label_line, clean_polygon, polygon_to_bbox, strip_ann_bbox, boxes_with_bbox,
    clean_obb, rect_to_obb, dataset_task,
)

logger = logging.getLogger(__name__)


class DatasetValidationError(ValueError):
    """「准备数据集」阶段可预期的业务校验失败：用户上传的包不符合要求。

    与系统异常（IO/解压/编码等意外错误）区分开：路由层只捕获本类，转
    HTTP 400 + 中文原因（而不是原先的 500），并把失败态（status=failed /
    prepare_error / prepare_failed_at）写回 meta，让前端能直接提示错在哪。

    继承 ValueError 是为了兼容历史上按 ValueError 处理的调用方。
    """


class AlignmentConfirmRequired(Exception):
    """改算法库归属时，数据集类别对新库标签字典为 needs_confirm，需人工确认后才放行。

    .report 即 class_alignment 报告（含 pairs / canonical_names / summary），
    供路由转 409 让前端弹出逐类确认框；此时归属尚未切换。

    注意：report 必须由构造函数落成实例属性 —— 直接 raise 一个裸 Exception 子类时
    `e.report` 不存在，路由 `JSONResponse(content=e.report)` 会抛 AttributeError → 500，
    而此时 meta 里已写入「待确认」标记，用户拿到 500 后既没法弹确认框也没法回退。
    """

    def __init__(self, report: dict):
        super().__init__("类别对齐需要人工确认")
        self.report = report


# ===== 分类（classify）数据集结构闸门 =====
# 分类数据集的标签就是「文件夹名」（train/猫/001.jpg → 类=猫），磁盘上没有 labels/、
# 没有 annotations/。任何「拍平目录 / 重组文件 / 按 labels 校验 / 按标注重新划分」的动作
# 都会让类别信息永久丢失（目录一改名或一并平，类别真值就没了），因此这些写操作必须在
# **碰任何文件之前**拒绝，而不是按检测的逻辑跑一遍留下半成品。
#
# 判断原则：
#   - 会改目录结构 / 移动删除图片 / 依赖 labels|annotations 的 → 拦（400 + 中文原因）
#   - 只写 meta 字段、整删数据集、只读统计预览的 → 放行（不进本闸门）
_CLASSIFY_BLOCK_REASONS = {
    # 注意：这里**没有** "seal" —— 分类封板已实现（按类别分层硬链接出 val），
    # 走 seal_dataset 里的独立分支 `_seal_classify_dataset`，不进本闸门。
    "seal_backfill": (
        "分类数据集暂不支持封板产物补生成：补生成仍是按标注重新划分并逐图生成 YOLO txt，"
        "分类数据集没有标注文件、类别只在文件夹名里，重跑会把已划好的 train/val 覆盖掉。"
        "分类封板本身已是确定性划分（硬链接，可复现），不存在需要自愈的半成品状态。"
    ),
    "set_as_test_set": (
        "分类数据集暂不支持划分测试集：设为测试集要把图片移入 images/test 并重写 labels/test，"
        "分类数据集没有 labels/ 且类别只在文件夹名里，移动后会丢失类别。该能力正在开发中。"
    ),
    "reseal_test_set": (
        "分类数据集暂不支持测试集重封板：重封板会重建 images/test 与 labels/test，"
        "分类数据集没有标注文件、类别只在文件夹名里。该能力正在开发中。"
    ),
    "validate": (
        "分类数据集没有标注文件，完整性校验（labels/*.txt 的 YOLO 行格式校验）不适用。"
        "分类数据集的类别由文件夹名决定，无需也无法做这项校验。"
    ),
    "export_original": (
        "分类数据集暂不支持导出原始图片包：该导出只打包 images/ 目录，"
        "分类数据集的图片在 train/<类别>/ 下，导出的压缩包会是空的（只有 data.yaml）。"
        "按类别文件夹导出原图的能力正在开发中。"
    ),
    # 标注/预标注三处入口（annotation_service.save_annotation / export_to_yolo、
    # sam_service 预标注）共用：分类数据集没有标注这个概念，命中的后果不是"少个文件"，
    # 而是在类别目录旁边凭空造出 annotations/ 或 labels/，让数据集结构半检测半分类。
    "annotate": (
        "分类数据集不支持标注：分类的标签就是图片所在的类别文件夹名，"
        "没有框可画、也没有 labels/ 与 annotations/。保存标注会在数据集目录里新建 "
        "annotations/ 并产出无人读取的标注文件。要修正图片类别请用「改类别」接口。"
    ),
    "export_labels": (
        "分类数据集不支持导出 YOLO 标签：分类没有标注文件，导出只会在数据集目录里"
        "凭空新建 labels/ 并写入标签，破坏 train/<类别>/ 结构。要训练请直接按类别文件夹导出。"
    ),
    "prelabel": (
        "分类数据集不支持 AI 预标注：预标注会按检测/分割出框并写回标注文件，"
        "分类数据集既没有框也没有标注文件，类别只由文件夹名决定。该能力正在开发中。"
    ),
    "merge": (
        "分类数据集暂不支持合并：合并要求 images/ + labels/ + data.yaml 的 YOLO 结构，"
        "并按统一类别序号重写每个标注文件；分类数据集的类别就是文件夹名，"
        "合并会把它们拍平成一套序号类别，原类别信息将永久丢失。该能力正在开发中。"
    ),
    "bind": (
        "分类数据集暂不支持更换归属算法库：换库会按新库标签字典重写类别序号和标注文件，"
        "分类数据集没有标注文件、类别是文件夹名，换库会把 meta.classes 改成库字典序号而"
        "与磁盘上的类别文件夹对不上。该能力正在开发中；如需改归属请重新上传并选择目标库。"
    ),
    "approve": (
        "分类数据集没有标注文件，无需「审核通过」：该操作是检测/分割/OBB 数据集标注审核"
        "通过后进入灌桶/封板的前置标记，分类数据集的类别由文件夹名决定，不参与标注审核。"
    ),
}


def _dataset_is_classify(dataset_dir, meta: dict | None = None) -> bool:
    """该数据集是否为分类（classify）数据集。

    meta 已加载时优先用它（省一次磁盘读取）；meta 里没有 task 字段（存量检测数据集）
    则回退到 dataset_task()：meta.json 优先、根 data.yaml 兜底、缺省 detect。
    """
    if meta:
        t = str(meta.get("task") or "").strip().lower()
        if t:
            return t == "classify"
    return dataset_task(dataset_dir) == "classify"


def require_not_classify(dataset_dir, action: str, meta: dict | None = None) -> None:
    """分类数据集结构闸门：命中 classify 时抛 HTTPException(400, 中文原因)，否则什么都不做。

    统一入口，避免在每个写操作里各写一遍 `if task == "classify"`（漏一处就又是一次事故）。
    调用点必须在**任何文件系统操作之前**（读 meta 除外），保证 classify 时一个字节都不动。
    action 取值见 _CLASSIFY_BLOCK_REASONS。
    """
    if not _dataset_is_classify(dataset_dir, meta):
        return
    detail = _CLASSIFY_BLOCK_REASONS.get(
        action, "分类数据集暂不支持该操作：该能力正在开发中。"
    )
    raise HTTPException(status_code=400, detail=detail)


# 桶灌流程互斥：防止并发请求重复灌桶/封板（模块级：多个服务实例共享同一把锁）
_BUCKET_LOCK = threading.Lock()

# 支持的图片后缀
IMG_SUFFIX = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
# 支持的上传压缩包格式
ARCHIVE_SUFFIXES = (".zip", ".tar", ".tar.gz", ".tgz")
# 排除可视化预览图（如 *_result.jpg）
EXCLUDE_KEYWORDS = ("_result", "_predict", "_detect")

# list_datasets 签名缓存：磁盘（数据集 meta/类别文件、标签字典、桶账本）无变化时
# 直接复用上次结果，把列表页从 ~200-1800ms（冷）降到 ~1ms（热）。
# 签名 = 各关键文件 (路径, mtime_ns, size) 的聚合哈希，任一文件变化即失效，
# 保证 #6「库改标签实时可见」等语义不被缓存破坏。
_LIST_CACHE_LOCK = threading.Lock()
_LIST_CACHE = {"sig": None, "result": None, "ts": 0.0}

# advance_buckets 节流：灌桶是幂等操作，前端每次进数据集页都会调用，
# 但几十秒内重复执行没有意义 —— 它要扫全部包、改 meta、同步影子库，
# 而且会把 meta/buckets 的 mtime 刷新掉，反过来让上面 _LIST_CACHE 的签名失效
# （表现为「缓存做了却永远命中不了，每次切回数据集页都全量重扫」）。
_ADVANCE_LOCK = threading.Lock()
_ADVANCE_STATE = {"ts": 0.0, "result": None}
_ADVANCE_MIN_INTERVAL = 30.0   # 秒；此窗口内重复调用直接返回上次结果

# ===== 上传在途注册表（「取消上传」用，杜绝半成品文件遗留）=====
# 前端每次上传生成 upload_id 随请求带入；服务端在生成 dataset_id 后立刻登记产物路径。
# 取消接口按 upload_id 就能精确删除「数据集目录 + 原始压缩包 + PG 影子库记录」，
# 即使上传请求已断开、响应拿不到 dataset_id 也能清干净。
# 在途的 upload_dataset 会在各检查点读取 cancelled 标记自行终止，避免竞态残留。
_UPLOAD_LOCK = threading.Lock()
_UPLOAD_REGISTRY: dict = {}   # upload_id -> {dataset_id, dataset_dir, archive_path, cancelled, done, ts}
_UPLOAD_PRE_CANCEL: dict = {} # upload_id -> ts；取消请求早于上传请求到达时的预取消名单
_UPLOAD_TTL = 3600.0          # 陈旧条目回收阈值（秒）


def _upload_register(upload_id: str, dataset_id: str, dataset_dir: Path, archive_path: Path):
    now = time.time()
    with _UPLOAD_LOCK:
        for k in [k for k, v in _UPLOAD_REGISTRY.items() if now - v["ts"] > _UPLOAD_TTL]:
            _UPLOAD_REGISTRY.pop(k, None)
        for k in [k for k, v in _UPLOAD_PRE_CANCEL.items() if now - v > _UPLOAD_TTL]:
            _UPLOAD_PRE_CANCEL.pop(k, None)
        # 取消请求可能比上传请求更早到达服务端：命中预取消名单就直接标记已取消，
        # upload_dataset 的检查点 1 会立即终止，不产生任何文件
        pre_cancelled = upload_id in _UPLOAD_PRE_CANCEL
        if pre_cancelled:
            _UPLOAD_PRE_CANCEL.pop(upload_id, None)
        _UPLOAD_REGISTRY[upload_id] = {
            "dataset_id": dataset_id,
            "dataset_dir": dataset_dir,
            "archive_path": archive_path,
            "cancelled": pre_cancelled,
            "done": False,
            "ts": now,
        }


def _upload_pre_cancel(upload_id: Optional[str]):
    """登记「预取消」：上传请求尚未到达服务端，等它到达时自检并立即终止。"""
    if upload_id:
        with _UPLOAD_LOCK:
            _UPLOAD_PRE_CANCEL[upload_id] = time.time()


def _upload_is_cancelled(upload_id: Optional[str]) -> bool:
    if not upload_id:
        return False
    with _UPLOAD_LOCK:
        rec = _UPLOAD_REGISTRY.get(upload_id)
        return bool(rec and rec["cancelled"])


def _upload_mark_done(upload_id: Optional[str]):
    if upload_id:
        with _UPLOAD_LOCK:
            if upload_id in _UPLOAD_REGISTRY:
                _UPLOAD_REGISTRY[upload_id]["done"] = True


def _upload_mark_cancelled(upload_id: str) -> Optional[dict]:
    with _UPLOAD_LOCK:
        rec = _UPLOAD_REGISTRY.get(upload_id)
        if rec:
            rec["cancelled"] = True
            return dict(rec)
        return None


def _upload_drop(upload_id: Optional[str]):
    if upload_id:
        with _UPLOAD_LOCK:
            _UPLOAD_REGISTRY.pop(upload_id, None)


def _purge_upload_artifacts(dataset_dir: Path, archive_path: Optional[Path]):
    """删除一次上传产生的全部磁盘文件（幂等）；在线程池里调用，避免阻塞事件循环。"""
    if dataset_dir and dataset_dir.exists():
        shutil.rmtree(dataset_dir, ignore_errors=True)
    if archive_path and archive_path.exists():
        try:
            archive_path.unlink()
        except OSError:
            pass

# ===== 数据集生命周期状态机（MLOps 改造 1.1）=====
# stage：主状态（对齐设计文档 1.2 状态机）
STAGE_COLLECTING = "collecting"    # 采集/接收中（数据持续写入）
STAGE_ANNOTATING = "annotating"    # 标注中（边采边标：AI粗标 + 人工修正）
STAGE_SEALED = "sealed"            # 封板（不可变，等待进入训练）
STAGE_TRAINING = "training"        # 训练中（已在全局训练队列）
STAGE_COMPLETED = "completed"      # 已完成训练（守门员合格）
STAGE_FAILED = "failed"            # 训练失败/模型不合格（保持未完成，参与下一轮雪球）
ALL_STAGES = (
    STAGE_COLLECTING, STAGE_ANNOTATING, STAGE_SEALED,
    STAGE_TRAINING, STAGE_COMPLETED, STAGE_FAILED,
)
# 可进入训练队列的 stage
TRAINABLE_STAGES = (STAGE_SEALED, STAGE_FAILED)

# training_status：训练完成标记（决定是否参与下一轮聚合训练）
TRAIN_STATUS_INCOMPLETE = "incomplete"   # 未完成训练（可参与聚合/回收雪球）
TRAIN_STATUS_COMPLETED = "completed"     # 已完成训练（不再送训）

def _ensure_stage_fields(meta: dict) -> dict:
    """为数据集 meta 补全状态机字段（兼容旧数据回填：uploaded/prepared → 标注中）"""
    meta.setdefault("role", "train")  # B-44：数据集角色，默认训练集；设为测试集后改 test
    meta.setdefault("stage", STAGE_ANNOTATING)
    meta.setdefault("training_status", TRAIN_STATUS_INCOMPLETE)
    meta.setdefault("sealed_at", None)
    meta.setdefault("trained_at", None)
    meta.setdefault("last_trained_round", 0)
    # stage 合法性兜底：旧数据只有 status，新代码里 stage 非法时回退到标注中
    if meta["stage"] not in ALL_STAGES:
        meta["stage"] = STAGE_ANNOTATING
    return meta

def _load_yaml(path: Path):
    """同步加载 YAML 文件"""
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def _save_yaml(path: Path, data: dict):
    """同步保存 YAML 文件"""
    with open(path, "w", encoding="utf-8") as f:
        yaml.dump(data, f, allow_unicode=True)


def _norm_class_name(name) -> str:
    """类别名归一化（小写 + 去空白），用于跨数据集/算法库字典匹配"""
    return re.sub(r"\s+", "", str(name or "")).strip().lower()


def _names_list(names) -> list:
    """将 data.yaml 的 names（list / dict）归一化为按类 ID 排序的类别名列表"""
    if isinstance(names, dict):
        return [str(names[k]) for k in sorted(names)]
    if isinstance(names, list):
        return [str(n) for n in names]
    return []


def _link_or_copy(src: Path, dst: Path):
    """优先硬链接（零拷贝，同卷），失败（跨卷/无权限）回退普通复制"""
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _count_images(path: Path) -> int:
    """统计目录下图片数量（jpg/jpeg/png/bmp/webp，含子目录）"""
    if not path.exists():
        return 0
    return sum(1 for f in path.rglob("*") if f.is_file() and f.suffix.lower() in IMG_SUFFIX)


def _dir_size(path: Path) -> int:
    """递归计算目录内所有文件的逻辑大小之和（字节）；目录不存在返回 0"""
    if not path.exists():
        return 0
    total = 0
    for f in path.rglob("*"):
        if f.is_file():
            try:
                total += f.stat().st_size
            except OSError:
                pass
    return total

def _write_bytes(path: Path, content: bytes):
    """同步写入二进制文件"""
    with open(path, "wb") as f:
        f.write(content)


class _UploadCancelled(Exception):
    """流式写盘过程中检测到取消，立即中断（写盘不完整，由调用方清理）。"""
    pass


def _stream_write_archive(src_file, dst_path: Path, cancel_check, chunk_size: int = 1024 * 1024) -> int:
    """流式分块写盘：1MB 一块边从上传流读、边写文件，内存恒定几十 MB。

    替代原先 ``content = await file.read()`` 整包读入 RAM 的写法，避免大包（如 10G）
    上传时容器内存峰值撑爆导致 OOM Kill（平台全接口 404）。
    cancel_check 返回 True 时立即中断并抛 _UploadCancelled，使取消能及时生效、
    避免写半截大文件。返回写入字节数。"""
    written = 0
    with open(dst_path, "wb") as f:
        while True:
            if cancel_check():
                raise _UploadCancelled()
            data = src_file.read(chunk_size)
            if not data:
                break
            f.write(data)
            written += len(data)
    return written

def _ensure_long_path(path_str: str) -> str:
    """确保路径支持 Windows 长路径（超过 260 字符）
    
    在 Windows 上，如果路径超过 260 字符，需要使用 \\?\ 前缀
    """
    if os.name == 'nt' and len(path_str) > 260:
        if not path_str.startswith('\\\\?\\'):
            # 统一路径格式并转换为绝对路径
            normalized_path = os.path.abspath(os.path.normpath(path_str))
            # 如果是 UNC 路径 (\\server\share)，需要使用 \\?\UNC\ 前缀
            if normalized_path.startswith('\\\\'):
                if not normalized_path.startswith('\\\\?\\'):
                    path_str = '\\\\?\\UNC\\' + normalized_path[2:]
            else:
                path_str = '\\\\?\\' + normalized_path
    return path_str

def _extract_zip(zip_path: Path, extract_to: Path):
    """同步解压 ZIP 文件
    
    修复 Windows 长路径问题：手动创建目录并提取文件
    """
    # 确保目标目录存在
    extract_to_str = _ensure_long_path(str(extract_to.absolute()))
    os.makedirs(extract_to_str, exist_ok=True)
    
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        # 获取所有文件列表
        file_list = zip_ref.namelist()
        logger.info(f"Extracting {len(file_list)} files from {zip_path.name}")
        
        extracted_count = 0
        error_count = 0
        
        for member in file_list:
            try:
                # Windows 压缩包常用反斜杠作分隔符（如 images\a.jpg），
                # 归一化到正斜杠后再用于路径构建与安全判定；
                # zip_ref.getinfo/open 仍用原始 member（zipfile 以原 arcname 为键）。
                norm = zip_guard.normalize_member(member)
                # 安全地处理路径（防止路径遍历攻击）——收口到 utils.zip_guard（S-01/S-02）
                member_path = Path(norm)
                if not zip_guard.is_safe_member(norm):
                    logger.warning(f"Skipping unsafe path: {member}")
                    continue
                
                # 构建目标路径
                target_path = extract_to / member_path
                target_str = str(target_path.absolute())
                
                # 确保使用长路径格式
                target_str = _ensure_long_path(target_str)
                
                # 获取文件信息（用原始成员名，zipfile 以原 arcname 索引）
                info = zip_ref.getinfo(member)
                
                # 如果是目录
                if info.is_dir():
                    os.makedirs(target_str, exist_ok=True)
                else:
                    # 确保父目录存在（也需要使用长路径）
                    parent_str = _ensure_long_path(str(target_path.parent.absolute()))
                    os.makedirs(parent_str, exist_ok=True)
                    
                    # 提取文件内容
                    with zip_ref.open(member) as source:
                        with open(target_str, 'wb') as target:
                            shutil.copyfileobj(source, target)
                    
                    extracted_count += 1
                    if extracted_count % 100 == 0:
                        logger.debug(f"Extracted {extracted_count} files...")
            
            except Exception as e:
                error_count += 1
                logger.error(f"Error extracting {member}: {e}")
                # 继续处理其他文件，不中断整个解压过程
                continue
        
        logger.info(f"Extraction completed: {extracted_count} files extracted, {error_count} errors")

def _extract_tar(archive_path: Path, extract_to: Path, mode: str):
    """同步解压 tar / tar.gz / tgz 文件（处理 Windows 长路径与路径安全）"""
    extract_to_str = _ensure_long_path(str(extract_to.absolute()))
    os.makedirs(extract_to_str, exist_ok=True)

    with tarfile.open(archive_path, mode) as tf:
        members = tf.getmembers()
        logger.info(f"Extracting {len(members)} files from {archive_path.name}")

        extracted_count = 0
        error_count = 0

        for member in members:
            try:
                member_path = Path(member.name)
                # 跳过绝对路径或包含 .. 的路径（防止路径遍历攻击）
                if member_path.is_absolute() or '..' in str(member_path):
                    logger.warning(f"Skipping unsafe path: {member.name}")
                    continue

                target_path = extract_to / member_path
                target_str = _ensure_long_path(str(target_path.absolute()))

                if member.isdir():
                    os.makedirs(target_str, exist_ok=True)
                elif member.isfile():
                    parent_str = _ensure_long_path(str(target_path.parent.absolute()))
                    os.makedirs(parent_str, exist_ok=True)
                    src = tf.extractfile(member)
                    if src is None:
                        continue
                    with src as source, open(target_str, 'wb') as target:
                        shutil.copyfileobj(source, target)
                    extracted_count += 1
                    if extracted_count % 100 == 0:
                        logger.debug(f"Extracted {extracted_count} files...")
                else:
                    # 跳过符号链接等特殊条目（Windows 上无意义且易出错）
                    logger.debug(f"Skipping special entry: {member.name}")

            except Exception as e:
                error_count += 1
                logger.error(f"Error extracting {member.name}: {e}")
                continue

        logger.info(f"Extraction completed: {extracted_count} files extracted, {error_count} errors")

def _extract_archive(archive_path: Path, extract_to: Path):
    """按扩展名分发解压数据集压缩包（zip / tar / tar.gz / tgz）"""
    name = archive_path.name.lower()
    if name.endswith(".zip"):
        _extract_zip(archive_path, extract_to)
    elif name.endswith(".tar.gz") or name.endswith(".tgz"):
        _extract_tar(archive_path, extract_to, "r:gz")
    elif name.endswith(".tar"):
        _extract_tar(archive_path, extract_to, "r:")
    else:
        raise ValueError(f"Unsupported archive format: {archive_path.name}")

# P-03：抽样试解只认这三类后缀（与 IMG_SUFFIX 的交集，PIL 解码代价最低、覆盖最广）
_VALIDATE_IMG_SUFFIXES = (".jpg", ".jpeg", ".png")

def _validate_archive(archive_path: Path) -> tuple[bool, str]:
    """压缩包完整性与可解码抽样校验（P-03）。

    返回 (ok, reason)，通过返回 (True, "")。同步函数，调用方用 asyncio.to_thread 包裹。

    步骤：
      (1) 文件存在、非 0 字节；
      (2) zipfile / tarfile 可正常打开（打不开即完整性失败）；
      (3) 成员非空，且全成员路径安全（复用 zip_guard.is_safe_member，与解压入口同一判据）；
      (4) 包体 >= settings.MIN_ARCHIVE_SIZE_BYTES；
      (5) 抽 settings.ARCHIVE_SAMPLE_DECODE_COUNT 个 .jpg/.jpeg/.png 成员，
          用 PIL.Image.open + verify 试解，全失败则拒绝。

    两处调用（双重校验）：
      - upload_dataset 写盘后、meta 落盘前：拦住坏包入库；
      - prepare_dataset 解压前、clear_dir 之前：拦住历史遗留坏包在数据子目录
        已被清空之后才炸掉，把原本可用的数据一并毁掉。

    注：大小门槛 (4) 排在成员数检查 (3) 之后，否则空 zip 只有 22 字节，
    会先命中「包体过小」而给不出「压缩包为空」这个更准确的 reason。

    settings.ARCHIVE_VALIDATE_TIMEOUT_S 为预留的兜底超时 hook：本函数只做
    「抽样解码」而非全量解压/全量 CRC，代价与包内文件总数基本无关，
    故当前不实现真实超时逻辑（与 zip_guard.check_zip_bomb 的体积预检同理）。
    """
    if not archive_path.exists():
        return False, "压缩包不存在"

    size = archive_path.stat().st_size
    if size <= 0:
        return False, "压缩包为空（0 字节）"

    name = archive_path.name.lower()
    if not name.endswith(ARCHIVE_SUFFIXES):
        return False, f"不支持的压缩包格式：{archive_path.name}"

    min_bytes = settings.MIN_ARCHIVE_SIZE_BYTES
    sample_n = max(1, settings.ARCHIVE_SAMPLE_DECODE_COUNT)
    is_zip = name.endswith(".zip")

    if is_zip:
        try:
            with zipfile.ZipFile(archive_path) as zf:
                members = zf.namelist()
                if not members:
                    return False, "压缩包为空（无任何成员）"
                if size < min_bytes:
                    return False, f"包体过小（{size} 字节 < {min_bytes} 字节下限）"
                unsafe = [m for m in members if not zip_guard.is_safe_member(m)]
                if unsafe:
                    return False, (
                        f"含 {len(unsafe)} 个不安全路径成员（绝对路径/含 ..），示例：{unsafe[:3]}"
                    )
                candidates = [m for m in members if m.lower().endswith(_VALIDATE_IMG_SUFFIXES)]
                if not candidates:
                    return False, "无有效图片（未找到 .jpg/.jpeg/.png 成员）"
                picked = candidates[:sample_n]
                decoded = 0
                for m in picked:
                    try:
                        with zf.open(m) as fp:
                            Image.open(fp).verify()
                        decoded += 1
                    except zipfile.BadZipFile as e:
                        return False, f"zip 完整性校验失败（成员 {m} 数据损坏：{e}）"
                    except Exception:  # noqa: BLE001 - 单张解不开不算包坏，继续抽下一张
                        continue
                if decoded == 0:
                    return False, f"无有效图片（抽样 {len(picked)} 张均无法解码）"
        except zipfile.BadZipFile as e:
            return False, f"zip 完整性校验失败（无法打开：{e}）"
        return True, ""

    mode = "r:gz" if (name.endswith(".tar.gz") or name.endswith(".tgz")) else "r:"
    try:
        with tarfile.open(archive_path, mode) as tf:
            members = tf.getmembers()
            files = [m for m in members if m.isfile()]
            if not files:
                return False, "压缩包为空（无任何文件成员）"
            if size < min_bytes:
                return False, f"包体过小（{size} 字节 < {min_bytes} 字节下限）"
            unsafe = [m.name for m in members if not zip_guard.is_safe_member(m.name)]
            if unsafe:
                return False, (
                    f"含 {len(unsafe)} 个不安全路径成员（绝对路径/含 ..），示例：{unsafe[:3]}"
                )
            candidates = [m for m in files if m.name.lower().endswith(_VALIDATE_IMG_SUFFIXES)]
            if not candidates:
                return False, "无有效图片（未找到 .jpg/.jpeg/.png 成员）"
            picked = candidates[:sample_n]
            decoded = 0
            for m in picked:
                try:
                    src = tf.extractfile(m)
                    if src is None:
                        continue
                    with src:
                        Image.open(src).verify()
                    decoded += 1
                except tarfile.TarError as e:
                    return False, f"tar 完整性校验失败（成员 {m.name} 数据损坏：{e}）"
                except Exception:  # noqa: BLE001 - 单张解不开不算包坏，继续抽下一张
                    continue
            if decoded == 0:
                return False, f"无有效图片（抽样 {len(picked)} 张均无法解码）"
    except tarfile.TarError as e:
        return False, f"tar 完整性校验失败（无法打开：{e}）"
    return True, ""

# ===== 数据结构判定（上传前预校验 与 prepare 阶段 共用同一套规则）=====
# 为什么必须是同一个纯函数：两处各自实现会出现「上传放过、准备拒绝」（用户建了记录还要
# 手删）或「上传拒绝、准备其实能过」（把能用的包挡在门外），这类不一致极难排查。
# 故「从文件清单识别类别文件夹 / 识别散图」只在这里写一次：
#   - upload_dataset：把 zip 中央目录的 namelist() 喂进来，写入任何持久化产物前先判一次；
#   - _prepare_classify_dataset：把解压后的 rglob 相对路径喂进来，作为类别/散图的判定。
# 纯函数：只吃字符串路径，不碰磁盘，毫秒级（大包也只遍历字符串列表）。

# 分类数据集「根下散图」的统一提示语（上传预校验与 prepare 校验必须一字不差）
CLASSIFY_LOOSE_TIP = (
    "分类数据集必须按类别文件夹上传：应形如 猫/001.jpg、狗/002.jpg"
    "（文件夹名即类别名，不含标注文件）"
)

# B84：分类集最终只有 1 个类别时的非阻断警告（prepare / 封板返回体 warning 字段）。
# 单类分类训练学不到判别能力，指标恒 100%；用户可能故意单类（分批补图），故只提示不拒绝。
CLASSIFY_SINGLE_CLASS_WARNING = (
    "该数据集只有 1 个类别，分类训练无法学到判别能力，指标恒 100%，请检查包结构"
)

# 分类数据集在「非 split 模式」下不算类别文件夹的保留目录名（与旧 _prepare_classify_dataset 一致）
_CLASSIFY_RESERVED_DIRS = {"images", "labels", "previews", "thumbnails", "__pycache__"}

# 「改图片类别」时同名改名的最大尝试次数（原名 1 次 + "{类别}_{原名}" 1 次 + _1…_N）
_RECLASSIFY_MAX_RENAME_TRIES = 999


def _md5_of_file(path: Path, chunk: int = 1 << 20) -> str:
    """流式算 md5（大图不整块读进内存）。用于移动后的内容一致性复核。"""
    h = hashlib.md5()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _move_file_no_overwrite(src: Path, dst: Path) -> str:
    """把 src 搬到 dst，**任何路径都不覆盖已存在的 dst**；返回实际用的方式。

    不靠"先 exists() 再 move"（那是 TOCTOU：检查与移动之间目标可能被创建）。
    用操作系统的原子语义保证唯一性：

      0) B2/Q9 首选：os.rename(src, dst) 同盘直移。**Windows 上目标已存在
         （文件或目录）一律抛 FileExistsError（errno 17 / winerror 183），
         天然不覆盖且零 os.remove 步骤**（B2-P0 三态×3轮 + 80 连移实测），
         批量移动不再触发沙箱删除守卫（阈值 50，B1 实测）。返回 "rename"。
         ⚠ 该防覆盖语义依赖 Windows rename；POSIX 上 os.rename 目标存在会
         静默覆盖 —— 平台当前仅部署 Windows，跨平台部署前必须另行改造。
      1) rename 不可用（跨盘 EXDEV，实测 errno 18 / 其它 OSError）→ 降级
         os.link(src, dst)：dst 已存在时抛 FileExistsError，绝不覆盖；成功后
         os.remove(src) —— 同盘不复制数据，只多一个目录项。
         ⚠ 降级路径仍含 os.remove（每移动 1 张计 1 次删除）：在带删除守卫的
         进程里批量 >50 张有 SystemExit 风险（B1 实测）。平台数据同盘
         （datasets 与目标同卷，B2 实测确认），正常不会走到降级。
      2) link 也不可用（文件系统不支持硬链接 / 无权限）→ 用
         open(dst, "xb") 独占创建（O_EXCL）占位，成功才往里写；dst 已存在同样抛
         FileExistsError。写失败就删掉这个半成品，源文件原封不动。
         ⚠ 同降级路径：含 os.remove，批量场景有守卫风险。

    FileExistsError 一律原样抛给调用方（由调用方换下一个候选名），其他 OSError 也抛。
    返回 "rename"（同盘直移，零删除）/ "link" / "copy"（降级，含删除步骤）。
    """
    try:
        os.rename(str(src), str(dst))
        return "rename"
    except FileExistsError:
        raise
    except OSError as e:
        logger.info(f"move: os.rename 不可用（{e}），降级硬链接/独占复制 {src} -> {dst}")
    try:
        os.link(str(src), str(dst))
    except FileExistsError:
        raise
    except OSError as e:
        logger.info(f"reclassify: 硬链接不可用（{e}），改用独占创建复制 {src} -> {dst}")
    else:
        try:
            os.remove(str(src))
        except OSError:
            # 源删不掉（被占用等）：把刚建的链接删掉回滚，否则同一张图会同时挂在两个类别下
            try:
                os.remove(str(dst))
            except OSError:
                pass
            raise
        return "link"

    if os.path.isdir(str(dst)):
        # 同名的是个目录：Windows 上 open(...,'xb') 会报 PermissionError（看着像权限问题），
        # 统一成 FileExistsError，让调用方按"名字已被占用"换下一个候选名。
        # 只是把错误类型归一，唯一性仍由下面的 O_EXCL 保证。
        raise FileExistsError(f"目标位置已是目录：{dst}")
    try:
        with open(str(dst), "xb") as fdst:   # 'x' = O_EXCL：目标存在直接 FileExistsError
            with open(str(src), "rb") as fsrc:
                shutil.copyfileobj(fsrc, fdst, 1 << 20)
        shutil.copystat(str(src), str(dst))
    except BaseException:
        # 写到一半失败：删掉自己刚独占创建的半成品（不可能伤到别人的文件）
        try:
            os.remove(str(dst))
        except OSError:
            pass
        raise
    try:
        os.remove(str(src))
    except OSError:
        # 同上：源删不掉就回滚，绝不留下"两个类别各一份"
        try:
            os.remove(str(dst))
        except OSError:
            pass
        raise
    return "copy"


def _layout_parts(rel: str):
    """把一条相对路径拆成部件；返回 None 表示该条目不参与判定。

    兼容 zip 里常见的 `./猫/001.jpg`、Windows 打包的 `train\\猫\\001.jpg`，
    并过滤隐藏文件 / macOS 打包垃圾（与 unpack 后的 rglob 过滤规则一致）。
    """
    if not rel:
        return None
    s = rel.replace("\\", "/").strip()
    if s.endswith("/"):  # 目录条目：只用于判断顶层目录存在，不参与图片统计
        s = s.rstrip("/")
    parts = [p for p in s.split("/") if p not in ("", ".")]
    if not parts:
        return None
    low = [p.lower() for p in parts]
    if any(p.startswith(".") for p in low) or "__macosx" in low:
        return None
    return parts


def _is_layout_image(parts: list) -> bool:
    """是否为计数的图片成员（后缀白名单 + 排除可视化预览图，与 _classify_images_in 一致）"""
    if not parts:
        return False
    name = parts[-1]
    suffix = os.path.splitext(name)[1].lower()
    if suffix not in IMG_SUFFIX:
        return False
    stem = os.path.splitext(name)[0].lower()
    return not any(stem.endswith(k) for k in EXCLUDE_KEYWORDS)


def analyze_dataset_layout(rel_paths, has_split: Optional[bool] = None) -> dict:
    """从「文件/目录相对路径清单」判定数据集结构（纯函数，不碰磁盘）。

    类别文件夹的识别规则（与 _prepare_classify_dataset 完全一致，改动请同步两处）：
      - 有 train/ 或 val/（由路径推断）：类别 = 该划分下的直接子目录名（train/猫/001.jpg → 猫）；
        划分根下的散图（train/001.jpg）记为 loose_splits
      - 否则：类别 = 根下「含图片的直接子目录」名，跳过保留目录名（images/labels/...）；
        根下散图（001.jpg）记为 loose_images
      - 多包一层根目录：本函数不特判（保持纯判定）；B84 起由调用方先剥壳——
        prepare 侧 _strip_classify_shell_dir（磁盘）、上传预校验侧
        _strip_classify_shell_members（路径清单），剥壳后仍走本函数既有规则

    has_split：传 True/False 可强制指定（prepare 以解压后的真实目录为准，能识别「空 train/
    目录」这类只有目录没有文件的情况）；不传则按路径清单推断（上传预校验只能看到文件名）。

    返回：
      {
        "image_count":  int,    # 计入统计的图片总数（过滤隐藏/__MACOSX/预览图后）
        "has_split":    bool,   # 顶层是否存在 train/ 或 val/
        "classes":      [str],  # 识别到的类别文件夹名（去重，train 优先，再按出现顺序）
        "loose_images": int,    # 非 split：根下散图数；split：划分根下散图数
        "loose_splits": [str],  # split 模式下哪些划分有散图（如 ["train"]）
        "is_flat":      bool,   # 有图片但一个类别文件夹都没识别到
      }
    """
    files = []   # [parts]
    top_dirs = []  # 顶层目录名（含空目录条目，用于 has_split 判定）
    for rel in rel_paths or ():
        parts = _layout_parts(rel)
        if not parts:
            continue
        if len(parts) >= 2:
            top_dirs.append(parts[0].lower())
        if str(rel).replace("\\", "/").strip().endswith("/"):
            continue  # 目录条目
        if not _is_layout_image(parts):
            continue
        files.append(parts)

    has_split = (
        any(d in ("train", "val") for d in top_dirs)
        if has_split is None else bool(has_split)
    )

    classes, loose_images, loose_splits = [], 0, []
    if has_split:
        # 类别 = train|val 下第一层子目录；划分根下散图 → loose_splits
        for split in ("train", "val"):
            for parts in files:
                if parts[0].lower() != split or len(parts) < 2:
                    continue
                if len(parts) == 2:
                    if split not in loose_splits:
                        loose_splits.append(split)
                    loose_images += 1
                    continue
                cls = parts[1]
                if cls not in classes:
                    classes.append(cls)
    else:
        for parts in files:
            if len(parts) == 1:
                loose_images += 1
                continue
            cls = parts[0]
            if cls.lower() in _CLASSIFY_RESERVED_DIRS:
                continue
            if cls not in classes:
                classes.append(cls)

    return {
        "image_count": len(files),
        "has_split": has_split,
        "classes": classes,
        "loose_images": loose_images,
        "loose_splits": loose_splits,
        "is_flat": bool(files) and not classes,
    }


# ===== B84：分类上传「外层壳目录」剥离（仅 classify，检测/分割/OBB 零改动）=====
# 实证缺陷：用户包 yolov8_cls/train/<类>/… + val/… 顶层唯一目录被当唯一类别，
# 内部递归拍扁 → 全部图归入单类 yolov8_cls，练出恒 100% 废模型。
# 规则（最小而稳）：顶层恰好 1 个目录、无散文件，且该目录内满足任一：
#   ① 含 train/ 或 val/ 子目录；
#   ② 含 ≥2 个子目录且这些子目录内直接是图片（多类平铺）
# → 剥掉外壳降一层再走既有判定；最多递归 2 层（防套娃）。其余结构行为零改动。
_CLASSIFY_SHELL_MAX_DEPTH = 2


# 剥壳判定忽略的平台自有文件（prepare 清目录时刻意保留 meta.json，写回时会产生 .bak）
_CLASSIFY_SHELL_IGNORE_FILES = {"meta.json", "meta.json.bak", "data.yaml"}


def _classify_visible_entries(d: Path):
    """列出目录直接子项（跳过隐藏 / __MACOSX / .staging，与既有过滤规则一致）。"""
    dirs, files = [], []
    try:
        with os.scandir(d) as it:
            for e in it:
                if e.name.startswith(".") or e.name.lower() == "__macosx":
                    continue
                try:
                    if e.is_dir(follow_symlinks=False):
                        dirs.append(Path(e.path))
                    elif e.is_file(follow_symlinks=False):
                        files.append(Path(e.path))
                except OSError:
                    continue
    except OSError:
        pass
    return dirs, files


def _classify_dir_has_direct_images(d: Path) -> bool:
    """目录内是否「直接是图」（只看直接子文件，与 _is_layout_image 同白名单/排除规则）。"""
    _dirs, files = _classify_visible_entries(d)
    for f in files:
        if f.suffix.lower() not in IMG_SUFFIX:
            continue
        if any(f.stem.lower().endswith(k) for k in EXCLUDE_KEYWORDS):
            continue
        return True
    return False


def _classify_shell_content_ok(d: Path) -> bool:
    """壳目录内容是否满足剥壳条件：① 含 train/val 子目录；② ≥2 个子目录且子目录内直接是图。"""
    subs, _files = _classify_visible_entries(d)
    if {s.name.lower() for s in subs} & {"train", "val"}:
        return True  # ① 壳内 train/val（用户实证结构 yolov8_cls/train|val/<类>/）
    return len(subs) >= 2 and all(_classify_dir_has_direct_images(s) for s in subs)  # ② 多类平铺


def _classify_shell_child(root: Path):
    """B84 剥壳判定：root 顶层恰好 1 个目录、无任何散文件，且沿「唯一目录链」向下
    至多 _CLASSIFY_SHELL_MAX_DEPTH 层内找到满足条件的内容 → 返回该顶层目录；否则 None。
    （链式下探让双层套娃 outer/inner/train|val 一次判定通过；每次只上移一层，
    外层 strip 循环最多 2 次 → 总层数仍封顶 2，三层套娃只剥 2 层。）
    顶层多目录 / 根散图 / 壳内单类（真单类包）等其它结构一律返回 None，行为不变。
    """
    dirs, files = _classify_visible_entries(root)
    # 根上的平台自有文件（meta.json/.bak/data.yaml）不算「散文件」，不影响剥壳判定
    files = [f for f in files if f.name.lower() not in _CLASSIFY_SHELL_IGNORE_FILES]
    if len(dirs) != 1 or files:
        return None
    shell = dirs[0]
    node = shell
    for _ in range(_CLASSIFY_SHELL_MAX_DEPTH):
        if _classify_shell_content_ok(node):
            return shell
        subs, inner_files = _classify_visible_entries(node)
        if len(subs) != 1 or inner_files:
            return None  # 链断了：既不是合格壳内容，也不是可继续下探的唯一目录
        node = subs[0]
    return None


def _strip_classify_shell_dir(root: Path) -> int:
    """B84：解包后就地剥掉分类包外层壳目录（内容上移一层），最多 2 层，返回剥壳层数。

    只移动、不删除任何图片：内容逐项 shutil.move 到上一层（prepare 已清空数据目录，
    同名冲突时跳过移动并告警，绝不覆盖），最后 rmdir 只删已空的壳目录（非空则保留）。
    zip 与 tar 解包产物同路径生效；仅 classify 分支调用，其它任务零改动。
    """
    peeled = 0
    for _ in range(_CLASSIFY_SHELL_MAX_DEPTH):
        shell = _classify_shell_child(root)
        if shell is None:
            break
        for child in list(shell.iterdir()):
            dst = root / child.name
            if dst.exists():
                logger.warning(f"classify shell-strip: 目标已存在，跳过移动 {child} -> {dst}")
                continue
            shutil.move(str(child), str(dst))
        try:
            shell.rmdir()  # 只删空目录；有残留（冲突跳过项）则原样保留
        except OSError:
            logger.warning(f"classify shell-strip: 壳目录非空未删除：{shell}")
            break
        peeled += 1
        logger.info(f"classify shell-strip: 剥掉外层壳目录「{shell.name}」（第 {peeled} 层）")
    return peeled


def _strip_classify_shell_members(rel_paths) -> list:
    """B84 剥壳的纯路径版（上传预校验用，规则与 _classify_shell_child 完全一致）。

    输入相对路径清单（zip namelist），返回剥壳后的清单；不满足剥壳条件原样返回。
    """
    entries = []
    for rel in rel_paths or ():
        parts = _layout_parts(rel)
        if parts:
            entries.append(parts)

    def _children(prefix):
        dirs, files = set(), set()
        for parts in entries:
            if len(parts) <= len(prefix) or [p.lower() for p in parts[:len(prefix)]] != [p.lower() for p in prefix]:
                continue
            if len(parts) == len(prefix) + 1:
                files.add(parts[-1])
            else:
                dirs.add(parts[len(prefix)])
        return dirs, files

    def _content_ok(prefix):
        subs, _f = _children(prefix)
        if {s.lower() for s in subs} & {"train", "val"}:
            return True  # ① 壳内 train/val
        # ② 壳内多类平铺：≥2 个子目录且每个子目录内直接是图
        return len(subs) >= 2 and all(
            any(_is_layout_image([s, f]) for f in _children(prefix + [s])[1])
            for s in subs
        )

    depth = 0
    while depth < _CLASSIFY_SHELL_MAX_DEPTH:
        dirs, files = _children([])
        if len(dirs) != 1 or files:
            break
        shell = next(iter(dirs))
        # 沿唯一目录链下探至多 2 层找合格内容（与 _classify_shell_child 同规则，双层套娃）
        prefix, found = [shell], False
        for _ in range(_CLASSIFY_SHELL_MAX_DEPTH):
            if _content_ok(prefix):
                found = True
                break
            subs, inner_files = _children(prefix)
            if len(subs) != 1 or inner_files:
                break
            prefix = prefix + [next(iter(subs))]
        if not found:
            break
        entries = [p[1:] for p in entries if len(p) > 1 and p[0].lower() == shell.lower()]
        depth += 1
    if depth == 0:
        return list(rel_paths or ())
    return ["/".join(p) for p in entries]


def _zip_member_names(archive_path: Path):
    """只读 zip 中央目录拿成员名（不解压、不读图片，几千张图也是毫秒级）。

    非 zip（tar/tar.gz/tgz）返回 None：tar 无中央目录，取成员名需顺序解压全包，
    为不拖慢大包上传，这两类沿用 _validate_archive（已有「无有效图片」400）兜底。
    """
    try:
        with zipfile.ZipFile(archive_path) as zf:
            return zf.namelist()
    except Exception as e:  # noqa: BLE001 - 读不出来说明包已坏，交给 _validate_archive 报错
        logger.debug(f"precheck: cannot read zip namelist ({e})")
        return None


def precheck_dataset_structure(archive_path: Path, task: Optional[str]):
    """上传前结构预校验：返回拒绝原因（中文）；通过返回 None。

    只拦「结构根本不存在」，不拦「数量少」（分类 1 个类别文件夹即放行，方便分批补图）：
      - 分类（task=classify）：识别不到任何类别文件夹（全是散图）→ 拒绝，原因与 prepare 一致
      - 检测/分割/OBB/未声明：一张图片都没有 → 拒绝
    """
    names = _zip_member_names(archive_path)
    if names is None:
        return None  # 非 zip：见 _zip_member_names 说明
    if task == "classify":
        # B84：与 prepare 同一套剥壳规则（壳内 train/val 或壳内多类平铺），
        # 保证「上传预校验」与「准备」判定一致；其它任务零改动
        names = _strip_classify_shell_members(names)
    layout = analyze_dataset_layout(names)
    if layout["image_count"] == 0:
        # 检测/分割/OBB/分类都一样：没有任何图片的包无法准备（_validate_archive 只认
        # jpg/jpeg/png，bmp/webp 图片包可能走到这里，故仍保留一道明确的中文原因）
        return "压缩包中没有找到图片文件（支持 jpg/jpeg/png/bmp/webp）"
    if task == "classify":
        if not layout["classes"]:
            return CLASSIFY_LOOSE_TIP
    return None

# ===== 后台删除队列（MLOps 优化：删除接口秒回，磁盘清理不阻塞请求）=====
# 专用单线程工作线程：删除任务逐个排队执行，
# 不占 asyncio.to_thread 的公共线程池，也不阻塞事件循环 / API 请求
_DELETE_EXECUTOR = concurrent.futures.ThreadPoolExecutor(
    max_workers=1, thread_name_prefix="dataset-deleter"
)
_del_swept = False

def _rmtree_retry(path: Path, attempts: int = 3):
    """删除目录；Windows 上被占用 / Defender 实时扫描导致失败时重试"""
    for i in range(attempts):
        try:
            shutil.rmtree(path)
            return
        except OSError:
            if i == attempts - 1:
                raise
            time.sleep(0.5)

def _delete_file_retry(path: Path, attempts: int = 3):
    """删除文件；失败重试（跳过不存在的文件）"""
    for i in range(attempts):
        try:
            if path.exists():
                path.unlink()
            return
        except OSError:
            if i == attempts - 1:
                raise
            time.sleep(0.3)

def _rename_dir(src: Path, dst: Path) -> bool:
    """同卷改名（元数据操作，瞬时完成）；失败（文件被锁）返回 False"""
    try:
        src.rename(dst)
        return True
    except OSError:
        return False

def _sweep_stale_deletions(datasets_dir: Path):
    """清理上次进程崩溃遗留的「标记删除」目录（__deleting 后缀）"""
    if not datasets_dir.exists():
        return
    for p in datasets_dir.iterdir():
        if p.is_dir() and "__deleting" in p.name:
            try:
                _rmtree_retry(p)
            except Exception:
                pass

def _enqueue_deletion(paths: list):
    """把待删路径提交给专用后台删除线程，接口侧不做任何等待"""
    global _del_swept
    if not _del_swept:
        _del_swept = True
        try:
            _sweep_stale_deletions(settings.DATASETS_DIR)
        except Exception:
            pass

    def _job():
        for p in paths:
            try:
                if p.is_dir():
                    _rmtree_retry(p)
                else:
                    _delete_file_retry(p)
            except Exception:
                logger.warning(f"后台删除失败（将残留，可手动清理）: {p}")

    _DELETE_EXECUTOR.submit(_job)

class DatasetService:
    def __init__(self):
        self.datasets_dir = settings.DATASETS_DIR
        self.uploads_dir = settings.UPLOADS_DIR
        self._bucket_state = None  # advance 期间持有的桶账本（跨 _seal_receiving_bucket 使用）

    async def upload_dataset(self, file: UploadFile, model_id: str = None, library_root_id: str = None,
                             upload_id: str = None, role: str = None, task: str = None):
        """上传数据集压缩包（zip / tar / tar.gz / tgz）

        model_id: 归属模型（1.7 模型仓库：数据挂到对应模型下）；为空则由后续采集/绑定流程归属
        library_root_id: 归属算法库的根记录 id；训练产出未显式指定库时以此为准。
                         为空时由调用方按 model_id 反查（模型自身即库根时取自身）
        upload_id: 前端生成的本次上传标识；用于「取消上传」精确清理在途产物。
                   不传时行为与旧版一致（仍保证异常不残留）。
        """
        ts = datetime.now().strftime('%Y%m%d_%H%M%S')
        dataset_id = f"ds_{ts}"
        dataset_dir = self.datasets_dir / dataset_id
        # P1-4：同秒二次上传会碰撞同一目录（原 exist_ok 静默复用 → 后传覆盖先传的 meta）。
        # 目录已存在时 ID 自增后缀 _2、_3…（与封板快照路径的 while-exists 自愈同思路，
        # 保持 ds_YYYYMMDD_HHMMSS 前缀格式，meta/PG 按目录名自动同步）
        n = 1
        while dataset_dir.exists():
            n += 1
            dataset_id = f"ds_{ts}_{n}"
            dataset_dir = self.datasets_dir / dataset_id

        # 保存上传的压缩包，保留原始后缀便于 prepare 时按格式解压
        raw_name = (file.filename or "").lower()
        suffix = next((s for s in ARCHIVE_SUFFIXES if raw_name.endswith(s)), ".zip")
        archive_name = f"{dataset_id}{suffix}"
        archive_path = self.uploads_dir / archive_name

        # 登记本次上传的全部产物路径：取消接口即便拿不到响应，也能按 upload_id 精确清理
        if upload_id:
            _upload_register(upload_id, dataset_id, dataset_dir, archive_path)

        try:
            # 检查点 1：传输途中用户可能已经点了取消
            if _upload_is_cancelled(upload_id):
                raise HTTPException(499, "上传已取消")

            await asyncio.to_thread(lambda: dataset_dir.mkdir(parents=True, exist_ok=True))

            # ③ 流式分块写盘：边从网络收边写盘，内存恒定几十 MB（不再整包读入 RAM）。
            #    大包（如 10G）上传不再因内存峰值 OOM 崩平台；写盘循环内每 1MB 检测一次取消，
            #    用户中途取消可立即中断、避免写半截大文件。
            written = 0
            try:
                written = await asyncio.to_thread(
                    _stream_write_archive,
                    file.file,
                    archive_path,
                    (lambda: _upload_is_cancelled(upload_id)) if upload_id else (lambda: False),
                )
            except _UploadCancelled:
                raise HTTPException(499, "上传已取消")

            # 检查点 2：大包写盘耗时，期间可能收到取消
            if _upload_is_cancelled(upload_id):
                raise HTTPException(499, "上传已取消")

            # P-03 双重校验之一：写盘后立即校验压缩包完整性与可解码抽样
            ok, reason = await asyncio.to_thread(_validate_archive, archive_path)
            if not ok:
                logger.warning(f"upload {dataset_id}: archive validation failed: {reason}")
                raise HTTPException(400, f"压缩包校验失败：{reason}")

            # 上传前结构预校验：包内结构根本不成立（分类全是散图 / 一张图都没有）时，
            # 在这里就 400 拒绝 —— 此时 meta.json/PG 影子记录都还没写，配合下方
            # except 分支的 _purge_upload_artifacts，不会留下目录、压缩包或数据集记录，
            # 用户不必再去列表里手动删一条失败记录。
            reject = await asyncio.to_thread(precheck_dataset_structure, archive_path, task)
            if reject:
                logger.warning(f"upload {dataset_id}: structure precheck rejected: {reject}")
                raise HTTPException(400, reject)

            # 检查点 3：落 meta / PG 影子库之前，最后一道取消窗口
            if _upload_is_cancelled(upload_id):
                raise HTTPException(499, "上传已取消")

            # 保存元数据（stage=collecting：上传即进入采集/接收阶段）
            meta = {
                "dataset_id": dataset_id,
                "filename": file.filename,
                "archive": archive_name,
                "size": written,
                "uploaded_at": datetime.now().isoformat(),
                "status": "uploaded",
                "stage": STAGE_COLLECTING,
                "training_status": TRAIN_STATUS_INCOMPLETE,
                "sealed_at": None,
                "trained_at": None,
                "last_trained_round": 0,
                "model_id": model_id,
                # 归属算法库（库根记录 id）：训练未显式指定库时，产出继承这个库
                "library_root_id": library_root_id,
                # B-47：直接上传测试集——创建即标记 role=test（跳过灌桶/自动封板，仅走准备抽取标注）
                "role": role if role in ("train", "test") else "train",
            }
            # 任务类型（导入界面必选，缺省 detect）：上传即声明，prepare 的 txt→json、
            # 建任务播种、封板、导出全链路据此决定标签行读法/写法（OBB 与分割同形，靠声明区分）
            if task in ("detect", "segment", "obb", "classify"):
                meta["task"] = task
            meta_path = dataset_dir / "meta.json"
            await asyncio.to_thread(save_json_atomic, meta_path, meta)

            from src.db import shadow
            await shadow.sync_dataset(dataset_id)
            if upload_id:
                _upload_mark_done(upload_id)
            return meta
        except BaseException:
            # 任何异常（取消 / 客户端断开 / 校验失败 / 写盘失败）都清掉已落盘产物，
            # 绝不留空目录、半截压缩包或 PG 影子记录。
            # 先摘登记，再逐步清理；每步独立兜底，避免清理本身出错反而留下残留
            _upload_drop(upload_id)
            try:
                await asyncio.to_thread(_purge_upload_artifacts, dataset_dir, archive_path)
            except Exception as e:
                logger.warning(f"upload {dataset_id}: cleanup dir/archive failed: {e}")
            try:
                from src.db import shadow
                await shadow.drop_dataset(dataset_id)
            except Exception:
                pass
            raise

    # ---------- 取消上传（B-38）：按 upload_id 幂等清理在途产物 ----------
    async def cancel_upload(self, upload_id: str) -> dict:
        """取消一次上传：标记取消 + 删除已落盘的目录/压缩包 + 清 PG 影子库。

        幂等：upload_id 不存在（请求还没到服务端 / 已清理过）也返回 ok。
        仍在执行的 upload_dataset 会在下一个检查点读到 cancelled 标记自行终止并再次清理，
        因此上传与取消并发时也不会留下残留。
        """
        rec = _upload_mark_cancelled(upload_id) if upload_id else None
        if not rec:
            # 上传请求可能还没到服务端（或条目已被 TTL 回收）：登记预取消，
            # 等它到达时自检并立即终止，堵住「取消先到、上传后到」的竞态残留
            _upload_pre_cancel(upload_id)
            return {"ok": True, "dataset_id": None, "reason": "no_pending_upload"}
        dataset_id = rec["dataset_id"]
        try:
            await asyncio.to_thread(_purge_upload_artifacts, rec["dataset_dir"], rec["archive_path"])
        except Exception as e:
            logger.warning(f"cancel upload {dataset_id}: cleanup dir/archive failed: {e}")
        try:
            from src.db import shadow
            await shadow.drop_dataset(dataset_id)
        except Exception as e:
            logger.warning(f"cancel upload {dataset_id}: shadow drop failed: {e}")
        # 条目保留给在途的 upload_dataset 读取 cancelled 标记（其 except 会移除）；
        # 若上传已正常结束则无需保留，直接清掉避免陈旧条目堆积
        if rec.get("done"):
            _upload_drop(upload_id)
        return {"ok": True, "dataset_id": dataset_id, "cancelled": True}


    # ---------- 多数据集合并为持久新数据集（方案 B） ----------
    def _merge_copy_source(self, s_dir: Path, s_names: list, unified_index: dict,
                           img_dir: Path, lbl_dir: Path, src_idx: int,
                           seen_md5: dict = None) -> dict:
        """逐源复制（同步）：把单个源数据集的图片硬链接 + 标签按统一类目重写到合并目录。

        - 图片：images/{split}/<src_idx>_<原名>（保留子目录结构，前缀隔离跨源重名）。
        - 标签：labels/{split}/<src_idx>_<原名>.txt 按 class 序号重映射；被统一类目剔除的行丢弃。
        - seen_md5 非 None 时启用 MD5 精确去重（跨源共享，先到先得）：
          内容完全相同的图只保留第一份，后续重复图连同其标签一起跳过；
          重复图若标注与保留份不同，记入 dedup_label_conflicts 供用户知晓。
          只按字节级 MD5 匹配，裁剪/压缩过的相似图不动（零误杀）。
        - 返回该源的统计（图数/标签数/丢弃类/丢弃行/映射/去重数）。
        源数据集只读，不改动。
        """
        mapping = {}
        dropped = []
        for old, nm in enumerate(s_names):
            key = _norm_class_name(nm)
            if key in unified_index:
                mapping[str(old)] = str(unified_index[key])
            else:
                dropped.append(nm)
        cnt_img = 0
        cnt_txt = 0
        dropped_rows = 0
        dedup_skipped = 0
        label_conflicts = []

        def _remap_txt(txt: Path) -> str:
            """标签重映射后的规范化文本（用于去重时比对两份标注是否一致）"""
            out = []
            with open(txt, "r", encoding="utf-8", errors="ignore") as fh:
                for line in fh:
                    parts = line.split()
                    if not parts:
                        continue
                    new_id = mapping.get(parts[0])
                    if new_id is None:
                        continue
                    parts[0] = new_id
                    out.append(" ".join(parts))
            return "\n".join(sorted(out))

        for split in ("train", "val", "test"):
            src_img = s_dir / "images" / split
            src_lbl = s_dir / "labels" / split
            if not src_img.exists():
                continue
            dst_img = img_dir / split
            dst_lbl = lbl_dir / split
            dst_img.mkdir(parents=True, exist_ok=True)
            dst_lbl.mkdir(parents=True, exist_ok=True)
            skipped_stems = set()  # 本源本 split 被去重跳过的图（其标签也要跳过）
            for img in sorted(src_img.rglob("*")):
                if not img.is_file() or img.suffix.lower() not in IMG_SUFFIX:
                    continue
                rel = img.relative_to(src_img)
                if seen_md5 is not None:
                    md5 = hashlib.md5(img.read_bytes()).hexdigest()
                    if md5 in seen_md5:
                        dedup_skipped += 1
                        skipped_stems.add(str(rel.with_suffix("")))
                        # 同图不同标：比对重映射后的标签文本，不同则记冲突（保留先到先得那份）
                        kept = seen_md5[md5]
                        my_txt = src_lbl / rel.with_suffix(".txt")
                        try:
                            mine = _remap_txt(my_txt) if my_txt.exists() else ""
                            theirs = kept.get("norm") or ""
                            if mine != theirs:
                                label_conflicts.append({
                                    "kept": kept.get("dst"), "skipped": f"{s_dir.name}/{split}/{rel}",
                                })
                        except Exception:
                            pass
                        continue
                    dst = dst_img / rel.parent / (f"{src_idx}_{rel.name}")
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    _link_or_copy(img, dst)
                    my_txt = src_lbl / rel.with_suffix(".txt")
                    seen_md5[md5] = {
                        "dst": f"{split}/{src_idx}_{rel.name}",
                        "txt": my_txt,
                        "norm": _remap_txt(my_txt) if my_txt.exists() else "",
                    }
                else:
                    dst = dst_img / rel.parent / (f"{src_idx}_{rel.name}")
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    _link_or_copy(img, dst)
                cnt_img += 1
            if src_lbl.exists():
                for txt in sorted(src_lbl.rglob("*.txt")):
                    rel = txt.relative_to(src_lbl)
                    if seen_md5 is not None and str(rel.with_suffix("")) in skipped_stems:
                        continue  # 图被去重跳过，标签跟着跳过，保证图/标签配对不串
                    dst = dst_lbl / rel.parent / (f"{src_idx}_{rel.name}")
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    new_lines = []
                    with open(txt, "r", encoding="utf-8", errors="ignore") as fh:
                        for line in fh:
                            parts = line.split()
                            if not parts:
                                continue
                            new_id = mapping.get(parts[0])
                            if new_id is None:
                                dropped_rows += 1
                                continue
                            parts[0] = new_id
                            new_lines.append(" ".join(parts) + "\n")
                    with open(dst, "w", encoding="utf-8") as fh:
                        fh.writelines(new_lines)
                    cnt_txt += 1
        return {
            "dataset_id": s_dir.name,
            "images": cnt_img,
            "labels": cnt_txt,
            "dropped_classes": dropped,
            "dropped_rows": dropped_rows,
            "class_mapping": mapping,
            "dedup_skipped": dedup_skipped,
            "dedup_label_conflicts": label_conflicts,
        }

    async def merge_datasets(self, dataset_ids: list, library_root_id: str = None,
                             display_name: str = None, dedup: bool = True) -> dict:
        """多数据集合并为持久新数据集（方案 B）：源数据集只读、不被破坏。

        产出 ds_merged_<ts> 出现在数据集列表，可直接训练/封板/导出/再次合并。
        - 类目统一：library_root_id 提供且库有标签字典 → 用库字典顺序（字典外类别剔除）；
          否则各源类别并集（首次出现顺序）。
        - 图片硬链接（回退复制）+ 标签按映射重写；写与封板同格式 data.yaml（无 path 键）
          + meta.json（stage=SEALED, annotated=true）。
        - dedup=True（默认）：跨源按图片字节 MD5 精确去重，先到先得；重复图连同标签
          一起跳过，避免同一张图混进 train 和 test 造成数据泄漏。裁剪/压缩过的相似图
          不受影响（零误杀）。dedup=False 恢复旧行为（仅前缀隔离重名，不去重）。
        """
        if not dataset_ids or len(dataset_ids) < 2:
            raise ValueError("合并至少需要 2 个数据集")
        dataset_ids = [str(x).strip() for x in dataset_ids if x]

        # 解析归属库：优先传入，否则取第一个源的归属库
        if not library_root_id:
            first_meta_p = self.datasets_dir / dataset_ids[0] / "meta.json"
            if await asyncio.to_thread(lambda p=first_meta_p: p.exists()):
                first_meta = await asyncio.to_thread(load_json, first_meta_p)
                library_root_id = first_meta.get("library_root_id") or first_meta.get("model_id")

        # 1. 校验每个源就绪（根 data.yaml + images/ + labels/）
        sources = []
        for ds_id in dataset_ids:
            ds_dir = self.datasets_dir / ds_id
            # 分类数据集闸门：放在 data.yaml/images 检查之前，避免报出「缺少 data.yaml」
            # 这类误导原因，也避免下游把类别文件夹拍平成序号类别
            require_not_classify(ds_dir, "merge")
            yaml_p = ds_dir / "data.yaml"
            if not await asyncio.to_thread(lambda p=yaml_p: p.exists()):
                raise ValueError(
                    f"数据集 {ds_id} 尚未生成训练产物（缺少 data.yaml），"
                    f"请先在数据集页执行「准备/封板」再合并"
                )
            try:
                cfg = await asyncio.to_thread(_load_yaml, yaml_p)
            except Exception as e:
                raise ValueError(f"数据集 {ds_id} 的 data.yaml 解析失败: {e}")
            names = _names_list(cfg.get("names", []))
            if not names:
                raise ValueError(f"数据集 {ds_id} 的 data.yaml 未解析到类别名")
            img_root = ds_dir / "images"
            lbl_root = ds_dir / "labels"
            if not (await asyncio.to_thread(lambda p=img_root: p.exists())
                    and await asyncio.to_thread(lambda p=lbl_root: p.exists())):
                raise ValueError(f"数据集 {ds_id} 缺少 images/labels 目录，无法合并")
            sources.append({"dir": ds_dir, "names": names,
                            "task": await asyncio.to_thread(dataset_task, ds_dir)})

        # 任务类型一致性：OBB 行与分割四边形行同形（9 列），混任务合并后无法区分读法，
        # 且 YOLO 不允许混任务训练 → 各源任务类型必须一致（detect 与 segment 历史上可混，
        # 维持旧行为放行；涉及 obb 的混合一律拒绝）
        _tasks = {s["task"] for s in sources}
        if "obb" in _tasks and len(_tasks) > 1:
            raise ValueError(
                "合并的数据集任务类型不一致（旋转框与检测/分割不能混并）："
                + "、".join(f"{s['dir'].name}={s['task']}" for s in sources)
            )
        merged_task = "obb" if "obb" in _tasks else ("segment" if "segment" in _tasks else "detect")

        # 2. 统一类别命名空间
        unified_names = []
        model_codes = []
        if library_root_id:
            dict_file = settings.REGISTRY_DIR / library_root_id / "labels_dict.json"
            if await asyncio.to_thread(lambda p=dict_file: p.exists()):
                try:
                    _dic = await asyncio.to_thread(load_json, dict_file)
                    _labels = sorted(_dic.get("labels") or [], key=lambda x: int(x.get("index", 0)))
                    model_codes = [(l.get("english_code") or "").strip() for l in _labels]
                except Exception:
                    model_codes = []
        model_key_set = {_norm_class_name(c) for c in model_codes if c}
        unified_index = {}
        for s in sources:
            for nm in s["names"]:
                key = _norm_class_name(nm)
                if model_key_set and key not in model_key_set:
                    continue
                if key not in unified_index:
                    unified_index[key] = len(unified_names)
                    if model_key_set:
                        display = next((c for c in model_codes if _norm_class_name(c) == key), nm)
                    else:
                        display = nm
                    unified_names.append(display)
        if not unified_names:
            raise ValueError(
                "合并后类别为空：各源类别与算法库标签字典无交集，或各源均无任何类别"
            )

        # 3. 创建新数据集目录（ds_merged_<ts> 前缀，冲突自增）
        ts = datetime.now().strftime('%Y%m%d_%H%M%S')
        base_id = f"ds_merged_{ts}"
        dataset_id = base_id
        n = 1
        ds_dir = self.datasets_dir / dataset_id
        while await asyncio.to_thread(lambda p=ds_dir: p.exists()):
            n += 1
            dataset_id = f"{base_id}_{n}"
            ds_dir = self.datasets_dir / dataset_id
        await asyncio.to_thread(lambda p=ds_dir: p.mkdir(parents=True, exist_ok=True))
        img_dir = ds_dir / "images"
        lbl_dir = ds_dir / "labels"

        # 4. 逐源复制（每个源一个同步块，避免成千上万次 to_thread）
        #    seen_md5 跨源共享：内容相同的图先到先得，后来的连同标签一起跳过
        per_ds = []
        total_images = 0
        total_labels = 0
        seen_md5 = {} if dedup else None
        for i, s in enumerate(sources):
            stat = await asyncio.to_thread(
                self._merge_copy_source, s["dir"], s["names"], unified_index, img_dir, lbl_dir, i,
                seen_md5
            )
            per_ds.append(stat)
            total_images += stat["images"]
            total_labels += stat["labels"]
        dedup_skipped = sum(int(s.get("dedup_skipped") or 0) for s in per_ds)
        dedup_conflicts = [c for s in per_ds for c in (s.get("dedup_label_conflicts") or [])]

        # 按已写目录统计各 split 图数（决定 data.yaml 是否含 test / val 回退）
        split_counts = {}
        for split in ("train", "val", "test"):
            d = img_dir / split
            split_counts[split] = await asyncio.to_thread(_count_images, d) if d.exists() else 0

        # 5. data.yaml（同封板格式，无 path 键；无独立 val 时回退 train 作验证集）
        # task 跟随源数据集（各源已校验一致）：obb 源合并后仍是 obb，标签行保持 9 列四角点
        yaml_data = {"nc": len(unified_names), "names": unified_names, "task": merged_task}
        if split_counts.get("train"):
            yaml_data["train"] = "images/train"
        if split_counts.get("val"):
            yaml_data["val"] = "images/val"
        elif split_counts.get("train"):
            yaml_data["val"] = "images/train"
        if split_counts.get("test"):
            yaml_data["test"] = "images/test"
        await asyncio.to_thread(_save_yaml, ds_dir / "data.yaml", yaml_data)

        # 6. meta.json（stage=SEALED，可直接训练；记录 merged_from 溯源）
        now = datetime.now().isoformat()
        ds_size = await asyncio.to_thread(_dir_size, ds_dir)
        meta = {
            "dataset_id": dataset_id,
            "display_name": display_name or f"merged_{ts}",
            "filename": display_name or f"merged_{ts}",
            "size": ds_size,
            "uploaded_at": now,
            "status": "prepared",
            "stage": STAGE_SEALED,
            "training_status": TRAIN_STATUS_INCOMPLETE,
            "version": "v1",
            "image_count": total_images,
            "label_count": total_labels,
            "has_labels": total_labels > 0,
            "classes": unified_names,
            "annotated": True,
            "merged_from": dataset_ids,
            "merged_at": now,
            "library_root_id": library_root_id,
            "model_id": library_root_id,
            "is_merged": True,
            "split_counts": {k: v for k, v in split_counts.items() if v},
            "merge_dedup": bool(dedup),
            "dedup_skipped": dedup_skipped,
            "task": merged_task,
        }
        await asyncio.to_thread(save_json_atomic, ds_dir / "meta.json", meta)

        # 7. 影子库收口 + 失效列表缓存
        from src.db import shadow
        await shadow.sync_dataset(dataset_id)
        with _LIST_CACHE_LOCK:
            _LIST_CACHE["sig"] = None
            _LIST_CACHE["result"] = None

        return {
            "dataset_id": dataset_id,
            "display_name": meta["display_name"],
            "unified_names": unified_names,
            "total_images": total_images,
            "total_labels": total_labels,
            "sources": per_ds,
            "library_root_id": library_root_id,
            "dedup_skipped": dedup_skipped,
            "dedup_label_conflicts": dedup_conflicts,
        }

    async def _rollback_model_binding_on_prepare_failure(self, meta_path: Path):
        """准备失败 → 解除数据集与模型的挂载（失败的不留半成品在算法库，省去手动删）。"""
        try:
            if not await asyncio.to_thread(lambda: meta_path.exists()):
                return
            meta = await asyncio.to_thread(load_json, meta_path)
            if meta.get("model_id"):
                meta["model_id"] = None
                await asyncio.to_thread(save_json_atomic, meta_path, meta)
                if settings.PG_ENABLED:
                    from src.db import meta_store
                    await meta_store.upsert_dataset(meta)
                logger.info("prepare failed: unbound dataset from model (clean rollback)")
        except Exception as e:  # noqa: BLE001
            logger.warning(f"prepare failure rollback unbind failed: {e}")

    async def prepare_dataset(self, dataset_id: str, split_ratio: dict, classes: list = None,
                              keep_splits: bool = None):
        """准备数据集

        keep_splits（B2/2a，仅 classify 分支读取，detect/segment/obb 传了也忽略）：
        - true / 不传（缺省）→ 保留包内 train/val 划分（Q6 拍板：默认保留，消除带 val 必 400 暗坑）
        - 显式 false → 拆平：val 图按类别并入 train（撞名走候选名规则），封板走现行重划
        """
        t0 = time.time()
        dataset_dir = self.datasets_dir / dataset_id
        if not await asyncio.to_thread(lambda: dataset_dir.exists()):
            raise DatasetValidationError(f"数据集不存在：{dataset_id}")
        
        # 读取元数据
        meta_path = dataset_dir / "meta.json"
        meta = await asyncio.to_thread(load_json, meta_path)

        # 按 meta 记录的文件名找到上传的压缩包（兼容旧版本固定 .zip 命名）
        # 位置刻意排在 clear_dir 之前：P-03 双重校验之二，坏包在清空数据子目录
        # 之前就被拦住，避免「先清空、再解压失败」把上一次已准备好的数据一并毁掉
        archive_name = meta.get("archive") or f"{dataset_id}.zip"
        archive_path = self.uploads_dir / archive_name
        ok, reason = await asyncio.to_thread(_validate_archive, archive_path)
        if not ok:
            logger.warning(f"prepare {dataset_id}: archive validation failed: {reason}")
            await self._rollback_model_binding_on_prepare_failure(meta_path)
            # 业务校验失败（包坏了/太小/格式不支持）→ 统一由路由转 400，同时写回失败态
            raise DatasetValidationError(f"压缩包校验失败：{reason}")

        # 解压数据集（准备语义=从 zip 重新构建，先清空数据子目录旧内容，
        # 避免重复准备时与上一次解压内容叠加，例如 zip 顶层目录残留 + 双份图片）
        # 数据集一律为 datasets/{dataset_id}（无 version 子目录）
        version = "v1"
        version_dir = dataset_dir
        if await asyncio.to_thread(lambda: version_dir.exists()):
            def clear_dir():
                for child in list(version_dir.iterdir()):
                    if child.name == ".staging":
                        continue
                    if child.name == "meta.json":
                        continue  # 元数据不清空（zip 解压产物不含 meta.json）
                    if child.is_dir():
                        shutil.rmtree(child, ignore_errors=True)
                    else:
                        try:
                            child.unlink()
                        except OSError:
                            pass
            await asyncio.to_thread(clear_dir)
        else:
            await asyncio.to_thread(lambda: version_dir.mkdir(exist_ok=True))
        
        try:
            await asyncio.to_thread(_extract_archive, archive_path, version_dir)
        except Exception:
            await self._rollback_model_binding_on_prepare_failure(meta_path)
            raise
        t_extract = time.time()
        logger.info(f"prepare {dataset_id}: extract took {t_extract - t0:.1f}s")

        # 任务类型落地：meta.task（上传时导入界面声明）优先；未声明时读包内 data.yaml 的 task
        # 自动识别（平台导出的包一律带 task）。两者都没有 → detect（存量默认）。
        # 写回 meta 后，下方 txt→json / 建任务 / 封板 / 导出全链路按此读法走。
        _declared_task = str(meta.get("task") or "").strip().lower()
        if _declared_task not in ("detect", "segment", "obb", "classify"):
            _declared_task = ""
            try:
                for _yp in version_dir.rglob("data.yaml"):
                    _yc = yaml.safe_load(_yp.read_text(encoding="utf-8")) or {}
                    _yt = str(_yc.get("task") or "").strip().lower()
                    if _yt in ("detect", "segment", "obb", "classify"):
                        _declared_task = _yt
                        break
            except Exception:
                pass
        meta["task"] = _declared_task or "detect"
        await asyncio.to_thread(save_json_atomic, meta_path, meta)
        
        # 「准备」= 把数据集改造成平台可用格式：
        # 0) 外部分类格式（COCO / LabelMe / VOC）→ 直接产出 YOLO 扁平格式（数据链路阶段B），
        #    产物 images/（平铺）+ labels/{image_id}.txt + data.yaml，跳过重组与 txt→json
        detected_classes = classes or []
        # 分类（classify）数据集：走独立整理分支——类别=文件夹名，保留 train/<类别>/ 结构，
        # 绝不拍平（拍平等于丢掉标签信息），也不做 COCO/LabelMe/VOC 外部格式导入。
        is_classify = _declared_task == "classify"
        classify_result = None
        external_format = None
        model_id_ds = str(meta.get("model_id", "") or "")
        # 归属算法库兜底：老数据只写了 model_id，这里按库根补齐 library_root_id，
        # 使「从训练页发起的训练」也能识别产出应归入哪个库
        if model_id_ds and not meta.get("library_root_id"):
            meta["library_root_id"] = self._library_root_id_of(model_id_ds)
        # 目标模型标签空间（模型标签字典英文码），用于 txt 类名重映射 / 冗余类过滤
        model_labels = self._labels_from_model(model_id_ds) if model_id_ds else []
        # 类别是否来自包内（用户显式传 / 包内类别文件 / 标签推断）：
        # 只有包内来源才是可信的"源类名列表"，可与模型标签做交集过滤；模型回填不算
        classes_from_package = bool(classes)
        # 解压内容导入/重组统一兜底：任一步失败 → 解除模型挂载（准备失败不留半成品挂载）
        has_labels = None
        try:
            if is_classify:
                # 分类数据集：独立整理函数（类别=文件夹名，同名冲突自动改名，写 task=classify 的 data.yaml）
                classify_result = await asyncio.to_thread(
                    self._prepare_classify_dataset, version_dir, keep_splits
                )
                detected_classes = list(classify_result["classes"])
                classes_from_package = True
                has_labels = False  # 分类数据集无框标注，灌桶/封板前不能算"已标注"
                logger.info(
                    f"prepare {dataset_id}: classify dataset classes={detected_classes} "
                    f"images={classify_result['image_count']} renamed={len(classify_result['renamed'])}"
                )
            else:
                import_result = await asyncio.to_thread(
                    import_external_annotations, version_dir, dataset_id, version, model_id_ds
                )
                external_format = import_result["format"]
                if external_format:
                    has_labels = import_result["annotated"] > 0
                    logger.info(
                        f"prepare {dataset_id}: external format '{external_format}' imported "
                        f"annotated={import_result['annotated']}/{import_result['images']}"
                    )
                    if import_result["errors"]:
                        logger.warning(f"prepare {dataset_id}: import errors={len(import_result['errors'])}")
                    # 外部格式已直接产出 YOLO 扁平格式（images/+labels/+data.yaml），
                    # 包内类别即真实类别名 → 作为 detected_classes 与类别真值来源
                    detected_classes = list(import_result["classes"]) or detected_classes
                    classes_from_package = True
                else:
                    # 1) 已符合 images/{train,val,test}(+labels) 标准结构 → 保持原样
                    # 2) 其他任意目录（图片与标注同目录 / labels 子目录 / 原始无标注数据集等）
                    #    → 自动重组为 images/{train,val,test} + labels/{train,val,test} 标准结构
                    is_standard = await asyncio.to_thread(self._is_standard_structure, version_dir)
                    if not is_standard:
                        # 重组前先从解压内容中读取类别（zip 自带的 data.yaml / coco.names），
                        # 供重组阶段写 data.yaml 使用（重组会清理原目录）
                        if not detected_classes:
                            detected_classes = await asyncio.to_thread(self._load_classes_from_files, version_dir) or []
                            classes_from_package = True
                        has_labels = await asyncio.to_thread(self._reorganize_dataset, version_dir, split_ratio, detected_classes)
                        logger.info(f"reorganized dataset {dataset_id}: standard structure, has_labels={has_labels}")
                    else:
                        has_labels = None  # 标准结构：标注情况由下方 label_count 决定
        except Exception:
            await self._rollback_model_binding_on_prepare_failure(meta_path)
            raise
        t_reorganize = time.time()
        logger.info(f"prepare {dataset_id}: reorganize/scan took {t_reorganize - t_extract:.1f}s")
        
        # 检查目录结构（在线程中执行）
        images_dir = await asyncio.to_thread(self._find_images_dir, version_dir)
        labels_dir = await asyncio.to_thread(self._find_labels_dir, version_dir)

        if is_classify:
            # 分类结构没有 images/ 目录（<root>/train/<类别>/），不能按 YOLO 结构报错：
            # 以 train/ 作为统计根，图片数来自整理函数（单遍扫描结果）
            images_dir = version_dir / "train"
            labels_dir = None
        elif not images_dir:
            await self._rollback_model_binding_on_prepare_failure(meta_path)
            raise DatasetValidationError(
                "未找到 images 目录：请按 YOLO 标准结构上传（images/{train,val,test} + labels/），"
                "或直接把图片与 txt 标注一起打包"
            )
        
        # 统计图片和标签（在线程中执行；单遍遍历，避免三次 rglob 全盘扫描）
        def count_files():
            image_count = 0
            label_count = 0
            if labels_dir:
                label_files = set(labels_dir.rglob("*.txt"))
                label_count = len(label_files)
            for p in images_dir.rglob("*"):
                if not p.is_file():
                    continue
                if p.suffix.lower() in (".jpg", ".png", ".jpeg"):
                    image_count += 1
            return image_count, label_count
        
        if is_classify and classify_result:
            # 分类分支：图片数直接取整理函数的单遍统计结果（再扫一遍 train/ 无意义），无框标注
            image_count, label_count = int(classify_result["image_count"]), 0
        else:
            image_count, label_count = await asyncio.to_thread(count_files)
        
        # 检测类别：优先从解压后的 data.yaml 中读取，否则从标签文件检测
        if not detected_classes:
            detected_classes = await asyncio.to_thread(self._load_classes_from_files, version_dir) or []
            if detected_classes:
                classes_from_package = True
            
            # 如果从 YAML 中没有读取到类别，且存在标签目录，则从标签文件检测
            if not detected_classes and labels_dir:
                detected_classes = await asyncio.to_thread(self._detect_classes, labels_dir)
                if detected_classes:
                    classes_from_package = True
                logger.info(f"Detected classes from labels: {detected_classes}")
        
        # 确保有类别列表（如果检测不到，使用空列表）
        if not detected_classes:
            # 纯图片包（无类别文件/无标签）：从所属模型标签字典自动补类别
            detected_classes = self._labels_from_model(model_id_ds) or []
            classes_from_package = False
            if detected_classes:
                logger.info(f"prepare {dataset_id}: classes backfilled from model {model_id_ds}: {detected_classes}")

        # 包内只有类别号、没有类名（平台编的占位名 class_N）时，用归属模型的标签字典补真名。
        # 不补的后果是连锁的：占位名被当成"包内可信类名"去和模型标签做名称匹配，
        # 而 "class_0" 永远撞不上字典里的 "fall" → class_map 为 None → 不重映射、
        # 类别空间也不收敛，于是数据集明明归在跌倒库下、classes 却还是 ["class_0"]。
        # 只有类数对得上才按位置对齐（_detect_classes 会把空洞补成 0..max，位置即类号）；
        # 对不齐就宁可留占位名等人工改名，绝不猜——猜错等于把整批标注挂到别的标签上。
        if self._is_placeholder_classes(detected_classes) and model_labels:
            if len(detected_classes) == len(model_labels):
                logger.info(
                    f"prepare {dataset_id}: placeholder classes {detected_classes} "
                    f"replaced by model {model_id_ds} labels {model_labels}"
                )
                detected_classes = list(model_labels)
            else:
                logger.warning(
                    f"prepare {dataset_id}: 包内无类名（{len(detected_classes)} 个占位类），"
                    f"与模型 {model_id_ds} 的 {len(model_labels)} 个标签数量对不上，"
                    f"保留占位名等待人工改名"
                )

        # B-64：记录「包内源类名」快照。后面一旦按库字典重映射成功，
        # detected_classes 会被收敛成库标签，届时就没有原始名字可供对齐报告展示了。
        raw_src_classes = [str(c) for c in detected_classes]

        # 外部格式已直接产出 YOLO 扁平格式：若数据集已绑定模型且包内类别可信，
        # 按模型标签空间重映射 labels/*.txt 的类别号（避免封板类别错位），并收敛 detected_classes
        if external_format and classes_from_package and model_labels:
            cmap = self._build_class_map(detected_classes, model_labels, model_id_ds)
            if cmap:
                await asyncio.to_thread(self._remap_yolo_labels, version_dir / "labels", cmap)
                detected_classes = list(model_labels)
                await asyncio.to_thread(
                    _save_yaml, version_dir / "data.yaml",
                    {"nc": len(detected_classes), "names": list(detected_classes)},
                )
                logger.info(f"prepare {dataset_id}: external import class-remapped to model {model_id_ds}")

        # 多模型上传自动匹配（#3）：未归属 + 包内类别可信（txt/yaml/data.yaml 来源）→
        # 按类名匹配已有模型（先分配后过滤：后续 class_map 只保留本模型标签空间）；
        # 匹配不到 → 保持未归属进入「未归属数据集」列表（兜底，可在模型详情页手动绑定）
        auto_match = None
        # 分类数据集不参与自动匹配：类名来自文件夹，若恰好撞上某检测模型的标签就会
        # 被自动挂载并改写该模型的标签字典（越界到模型侧），本阶段明确不做。
        if not is_classify and not model_id_ds and classes_from_package and detected_classes:
            matched_id = self._auto_match_model(detected_classes)
            if matched_id:
                try:
                    mcfg = load_json(settings.REGISTRY_DIR / matched_id / "model.json")
                except Exception:
                    mcfg = {}
                meta["model_id"] = matched_id
                model_id_ds = matched_id
                from src.services.model_service import ModelService
                meta["library_root_id"] = ModelService().resolve_library_root_id(matched_id)
                model_labels = self._labels_from_model(matched_id) or []
                auto_match = {
                    "model_id": matched_id,
                    "model_code": mcfg.get("model_code") or matched_id,
                    "display_name": mcfg.get("display_name") or mcfg.get("name") or "",
                }
                logger.info(
                    f"prepare {dataset_id}: auto-matched model {matched_id} "
                    f"by package classes {detected_classes}"
                )
        
        # 数据链路改造（阶段C）：prepare 不再生成 data.yaml（封板时才生成），
        # 不再划分数据集（划分也在封板时进行）；类别真值由 data.yaml（导入时写）+ meta.classes 承载
        
        # 标注情况：标准结构直接用 label_count，重组/外部导入后使用其返回结果
        final_has_labels = (label_count > 0) if has_labels is None else has_labels
        
        # 标注格式校验（2.1 第一级：格式规则校验），结果写入 meta 供封板/前端展示
        label_validation = None
        if labels_dir and label_count > 0:
            label_validation = self._validate_labels(labels_dir, len(detected_classes))
            logger.info(
                f"validate {dataset_id}: status={label_validation['status']} "
                f"files={label_validation['checked_files']} lines={label_validation['lines_checked']}"
            )
        
        # 外部格式（COCO/LabelMe/VOC）导入时已直接产出 YOLO 扁平格式（images/+labels/+data.yaml），
        # 不再在「txt→json」阶段转每图 JSON（那会把 YOLO 再转回 JSON，违背“只留 YOLO”）；
        # 但为了让导入后的数据集能在平台编辑器里改框 / 抽查 / 导出，下方 else 分支会从 labels
        # 反填每图 JSON 作为编辑器权威源（训练/封板仍以 data.yaml+labels 为准）。类别号重映射已在上方完成。
        # B-64：class_filter 会被写进 meta，但此前只在下面非外部分支赋值，
        # 外部格式导入（COCO/LabelMe/VOC）走到 meta.update 会 NameError。先统一初始化。
        class_filter = None
        if not external_format:
            # YOLO labels/*.txt → 每图 JSON（统一权威标注源；标注页可直接读原标注）
            # 重映射：txt class_id（源包类空间）→ 模型标签索引；只保留本模型需要的类（剔除冗余标签）
            # 源 labels 目录保留（原始标注供追溯），每图 JSON 为平台权威源
            # B-72 D1：class_map 键改为三态标记——None=未重映射 / False=尝试过但对齐失败
            # / True=JSON 已迁到库序。confirm 据此区分存量 JSON 的类号语义，杜绝二次映射。
            txt_to_json = {"converted": 0, "labels_removed": False, "class_map": None, "dropped_boxes": 0}
            class_filter = None
            if labels_dir and labels_dir.is_dir() and final_has_labels and label_count > 0:
                class_map = None
                if classes_from_package and model_labels:
                    class_map = self._build_class_map(detected_classes, model_labels, model_id_ds)
                    if class_map:
                        dropped = [
                            str(c) for i, c in enumerate(detected_classes) if i not in class_map
                        ]
                        class_filter = {
                            "src_classes": [str(c) for c in detected_classes],
                            "model_labels": list(model_labels),
                            "kept": [str(c) for i, c in enumerate(detected_classes) if i in class_map],
                            "dropped": dropped,
                        }
                        logger.info(
                            f"prepare {dataset_id}: class filter to model {model_id_ds}: "
                            f"kept={class_filter['kept']} dropped={class_filter['dropped']}"
                        )
                try:
                    txt_to_json = await asyncio.to_thread(self._import_labels_txt_to_json, version_dir, class_map)
                    txt_to_json["class_map"] = bool(class_map)
                    if txt_to_json.get("converted", 0) > 0:
                        # 保留源 labels（不再删除）：txt 为原始标注供追溯，每图 JSON 为权威源
                        # 有效标注以每图 JSON 为准（类过滤后可能整批无本模型有效框）
                        json_annotated = self._count_json_annotations(version_dir)
                        if json_annotated == 0 and txt_to_json.get("dropped_boxes", 0) > 0:
                            logger.info(f"prepare {dataset_id}: all txt boxes dropped by class filter (model={model_id_ds})")
                        final_has_labels = json_annotated > 0
                        logger.info(f"prepare {dataset_id}: txt->json converted={txt_to_json['converted']}, labels kept")
                    # class_map 有效 → 数据集类别空间收敛为模型标签字典（与框索引对齐）
                    if class_map and model_labels:
                        detected_classes = list(model_labels)
                        # B-72 D1：JSON 已迁库序，labels/*.txt 与 data.yaml 必须同步重写，
                        # 三者类号语义始终一致。此前只迁 JSON、txt/yaml 仍源序，
                        # adopt/confirm 按「文件仍源序」假设再映射一次 → 丢框/串号
                        #（B-68 实测 A 丢 10 框 / B 丢 6 框；B-70 取证 4 个假集受损）。
                        if txt_to_json.get("converted", 0) > 0:
                            await asyncio.to_thread(self._remap_yolo_labels, labels_dir, class_map)
                            await asyncio.to_thread(
                                _save_yaml, version_dir / "data.yaml",
                                {"nc": len(detected_classes), "names": list(detected_classes)},
                            )
                            logger.info(
                                f"prepare {dataset_id}: labels/data.yaml synced to model "
                                f"{model_id_ds} class order (B-72)"
                            )
                except Exception:
                    logger.exception(f"prepare {dataset_id}: txt->json import failed, labels kept")
        else:
            txt_to_json = {"converted": 0, "labels_removed": False, "class_map": None, "dropped_boxes": 0}
            # 外部格式已直接产出 YOLO 扁平格式（labels/*.txt + data.yaml）。
            # 但标注编辑器 / 导出 / 抽查都依赖每图 JSON 权威源，这里从 labels 反填每图 JSON，
            # 让导入后的数据集也能在平台内改框 / 抽查 / 导出。不传 class_map：
            # 模型绑定的类号重映射已在上方 _remap_yolo_labels 完成；未绑定的保持导入时索引。
            if labels_dir and labels_dir.is_dir() and final_has_labels and label_count > 0:
                try:
                    conv = await asyncio.to_thread(self._import_labels_txt_to_json, version_dir, None)
                    logger.info(
                        f"prepare {dataset_id}: external labels->json backfill "
                        f"converted={conv.get('converted')} dropped={conv.get('dropped_boxes')}"
                    )
                except Exception:
                    logger.exception(f"prepare {dataset_id}: external labels->json backfill failed")

        # 标签字典自动生成：prepare 解析出真实类名后，归属模型的标签字典若为空
        # （动态建模型的空字典），自动用包内类名初始化；有人工维护的字典不覆盖
        # 分类数据集跳过：类别是文件夹名，不是"这个模型的检测标签空间"，
        # 写进库字典会改到模型侧数据（本阶段不碰模型）。
        if model_id_ds and detected_classes and not is_classify:
            try:
                from src.services.model_service import ModelService
                wrote = await asyncio.to_thread(
                    ModelService().init_labels_from_classes, model_id_ds, detected_classes
                )
                if wrote:
                    # 影子库收口：init_labels_from_classes 同时改写 model.json 与 labels_dict.json
                    from src.db import shadow
                    await shadow.sync_model(model_id_ds)
                    logger.info(
                        f"prepare {dataset_id}: model {model_id_ds} labels dict "
                        f"auto-generated: {detected_classes}"
                    )
            except Exception as e:
                logger.warning(f"prepare {dataset_id}: auto-init model labels failed: {e}")

        # B-64 类别契约：用「包内原始类名」对库标签字典出一份对齐报告并落盘。
        # needs_confirm 时绝不静默跳过：meta.classes 保留原类名（不再被展示层覆盖成库名），
        # 封板会在 label_guard 处明确拒绝，前端在数据集详情里提供确认入口。
        # 分类数据集不出对齐报告：类号映射是检测/分割/OBB 的概念，分类的类别真值就是
        # 文件夹名。硬算出来多半是 needs_confirm，详情页会显示一张误导性的逐类映射卡片。
        alignment = None
        if not is_classify:
            try:
                alignment = class_alignment(
                    raw_src_classes, model_id=model_id_ds,
                    canonical_names=model_labels or None,
                )
            except Exception:
                logger.exception(f"prepare {dataset_id}: class alignment report failed")
                alignment = {"status": "no_model", "source_classes": raw_src_classes,
                             "canonical_names": [], "pairs": [], "class_map": {},
                             "unresolved": [], "summary": "类别对齐报告生成失败，请检查标签字典。"}
            if alignment.get("status") == "needs_confirm":
                logger.warning(f"prepare {dataset_id}: {alignment.get('summary')}")

        # 更新元数据（prepare 完成 → 进入标注阶段：边采边标）
        meta.update({
            "status": "prepared",
            "stage": STAGE_ANNOTATING,
            "version": version,
            "image_count": image_count,
            "label_count": label_count,
            "has_labels": final_has_labels,
            "split_ratio": split_ratio,  # 封板划分时复用（封板请求未指定时）
            "classes": detected_classes,
            "class_filter": class_filter,  # 按模型剔除的冗余类记录（None=未过滤）
            "class_alignment": alignment,  # B-64 类别契约报告（aligned / needs_confirm / no_model；分类为 None）
            "class_map": (alignment or {}).get("class_map") if (alignment or {}).get("status") == "aligned" else None,
            "label_validation": label_validation,
            "txt_to_json": txt_to_json,
            "model_auto_match": auto_match,  # 多模型上传自动匹配记录（None=未匹配）
            # 重试成功后清掉上一次的失败态（status=failed / prepare_error 只代表「上一次」）
            "prepare_error": None,
            "prepare_failed_at": None,
            "prepared_at": datetime.now().isoformat()
        })
        if is_classify and classify_result:
            # 分类数据集专属统计（前端列表/详情展示「猫 12 / 狗 8」）
            meta["class_counts"] = dict(classify_result["class_counts"])
            meta["class_renamed"] = list(classify_result["renamed"])
            meta["class_splits"] = list(classify_result["splits"])
            # B2/2a 划分保留记账：缺省（不传 keep_splits）= 保留（Q6）；显式 false = 拆平。
            # train_only 布局记 null（无从保留，封板仍走现行重划，行为与 HEAD 一致）。
            meta["split_layout"] = classify_result["split_layout"]
            meta["split_counts"] = dict(classify_result["split_counts"])
            if classify_result["split_layout"] == "train_val":
                meta["user_keep_splits"] = (keep_splits is not False)
            else:
                meta["user_keep_splits"] = None
            meta["user_keep_splits_at"] = datetime.now().isoformat()

        # 雪球闭环（1.8）：图片数达到阈值自动创建标注任务，标注页可直接进入，无需手动建任务
        # 去重：若该数据集（同版本）已存在标注任务则复用，不重复创建
        # 分类数据集不自动建标注任务（暂不支持标注，建了也进不去）
        auto_task = None
        if (not is_classify) and settings.AUTO_TASK_MIN_IMAGES > 0 and image_count >= settings.AUTO_TASK_MIN_IMAGES:
            try:
                from src.services.annotation_service import AnnotationService
                ann_svc = AnnotationService()
                existing = await asyncio.to_thread(ann_svc.find_task_by_dataset, dataset_id, version)
                if existing:
                    auto_task = existing
                    logger.info(f"prepare {dataset_id}: reuse annotation task {existing['task_id']}")
                else:
                    auto_task = await ann_svc.create_task(dataset_id, version, list(detected_classes))
                    logger.info(f"prepare {dataset_id}: auto-created annotation task {auto_task['task_id']} ({auto_task['total_images']} imgs)")
            except Exception as e:
                logger.warning(f"prepare {dataset_id}: auto-create annotation task failed: {e}")
                auto_task = None
        meta["annotation_task_id"] = (auto_task or {}).get("task_id")

        await asyncio.to_thread(save_json_atomic, meta_path, meta)
        from src.db import shadow
        await shadow.sync_dataset(dataset_id)

        logger.info(f"prepare {dataset_id} done: total {time.time() - t0:.1f}s, images={image_count}, labels={label_count}")

        result = {
            "dataset_id": dataset_id,
            "version": version,
            "image_count": image_count,
            "label_count": label_count,
            "has_labels": final_has_labels,
            "classes": detected_classes,
            "model_id": model_id_ds or None,
            "model_auto_match": auto_match,  # 自动匹配的模型（None=未匹配/已手动指定）
            "annotation_task_id": (auto_task or {}).get("task_id")
        }
        if is_classify and classify_result:
            # B2/2a：仅分类返回划分字段；检测/分割/OBB 响应保持与 HEAD 逐字段一致
            result["split_layout"] = classify_result["split_layout"]
            result["split_counts"] = dict(classify_result["split_counts"])
            result["user_keep_splits"] = meta.get("user_keep_splits")
            # B84：最终只有 1 个类别 → 非阻断警告（用户可能故意单类，只提示不拒绝）
            if len(classify_result["classes"]) == 1:
                result["warning"] = CLASSIFY_SINGLE_CLASS_WARNING
        return result
    
    async def mark_prepare_failed(self, dataset_id: str, reason: str) -> None:
        """把「准备失败」写回 meta，并清掉本次失败留下的半成品目录。

        由路由层在捕获 DatasetValidationError 后调用（400 返回之前）：
        - meta：status=failed / prepare_error=<中文原因> / prepare_failed_at=<本地 ISO 时间>，
          其余字段原样保留（含 classes / task / model_id，重试时还要用）。
        - 注意：不动 stage —— stage=failed 在训练状态机里表示「训练失败、可参与下一轮」，
          写它会把这个数据集误当成可送训的对象。
        - 清理：只删 .staging 与空的 train/val/images/labels（本次整理的中转产物），
          包内解压出来的原始文件保留（原始压缩包还在 uploads，重试会重新解压覆盖）。

        本方法自身失败绝不向上抛：否则会把该返回的 400 变成 500。
        """
        def _sync():
            dataset_dir = self.datasets_dir / dataset_id
            meta_path = dataset_dir / "meta.json"
            if not meta_path.exists():
                return
            meta = load_json(meta_path)
            meta["status"] = "failed"
            meta["prepare_error"] = str(reason)
            meta["prepare_failed_at"] = datetime.now().isoformat()
            save_json_atomic(meta_path, meta)
            # 半成品目录（本次失败的中转产物）—— 与 prepare 内部清理同一套写法
            staging = dataset_dir / ".staging"
            if staging.is_dir():
                shutil.rmtree(staging, ignore_errors=True)
            for name in ("train", "val", "images", "labels"):
                d = dataset_dir / name
                if not d.is_dir():
                    continue
                try:
                    next(d.iterdir())  # 非空 = 用户包内容或已整理数据，保留
                except StopIteration:
                    try:
                        d.rmdir()
                    except OSError:
                        pass
                except OSError:
                    pass

        try:
            await asyncio.to_thread(_sync)
            logger.warning(f"prepare {dataset_id}: business validation failed -> status=failed: {reason}")
        except Exception:
            logger.exception(f"prepare {dataset_id}: 写回失败态（status=failed）时出错，已忽略以免覆盖原始 400")

        try:
            from src.db import shadow
            await shadow.sync_dataset(dataset_id)
        except Exception:
            logger.exception(f"prepare {dataset_id}: 失败态同步影子库出错（不影响 400 返回）")

    @staticmethod
    def _iter_classify_subdirs(parent: Path):
        """列出分类数据集里的"类别候选目录"：非隐藏、非 __MACOSX 的直接子目录。

        不用 sorted：保持目录列举顺序（zip 解压后的写入顺序），这样同名列冲突时
        "先到先得"的判定与用户在压缩包里的直觉一致（谁先出现谁保原名）。
        """
        out = []
        try:
            with os.scandir(parent) as it:
                for e in it:
                    try:
                        if not e.is_dir(follow_symlinks=False):
                            continue
                    except OSError:
                        continue
                    if e.name.startswith(".") or e.name.lower() == "__macosx":
                        continue
                    out.append(Path(e.path))
        except OSError:
            return []
        return out

    @staticmethod
    def _classify_images_in(d: Path, root_dir: Path) -> list:
        """递归收集某目录下的图片（跳过隐藏文件 / __MACOSX / 预览图）。"""
        out = []
        for p in d.rglob("*"):
            try:
                if not p.is_file():
                    continue
            except OSError:
                continue
            parts = [x.lower() for x in p.relative_to(root_dir).parts]
            if any(x.startswith(".") for x in parts) or "__macosx" in parts:
                continue
            if p.suffix.lower() not in IMG_SUFFIX:
                continue
            if any(p.stem.lower().endswith(k) for k in EXCLUDE_KEYWORDS):
                continue
            out.append(p)
        return sorted(out)

    def _prepare_classify_dataset(self, root_dir: Path, keep_splits: bool = None) -> dict:
        """整理分类（classify）数据集：类别 = 文件夹名，保留 train/<类别>/ 结构。

        keep_splits=False（B2/2a 显式拆平）：val 的图按类别并入 train/<类别>/，
        撞名走既有候选名决策（保名方→{类别}_{原名}→_1/_2…），最终只有 train/。
        keep_splits=True/None（缺省=保留，Q6）：train/val 原样整理，行为与 HEAD 一致。

        与 _reorganize_dataset（检测/分割/OBB 用）刻意分开，不共用、不改动：
        拍平会把"这张图是什么类"这个唯一标签丢掉，分类数据集必须保留类别目录。

        识别规则：
        - 包内有 train/（或 val/）：类别 = train/（val/）下的直接子目录名
        - 否则：类别 = 根目录下"含图片的直接子目录"名
        - 根目录/划分目录下散落的图片 → 报错（分类数据集必须按类别文件夹上传）

        输出：<root>/train/<类别>/xxx.jpg；包内自带 val/ 则保留 <root>/val/<类别>/
        改名：只处理同名冲突（平台 image_id = 文件名主干，重名会让两张图互相覆盖）：
              类别名字典序靠后者保原名，其余改为 {类别名}_{原文件名}，仍冲突追加 _2、_3…
        清理：删掉旧目录与 .staging，但不动 meta.json（也不动刚生成的 train//val/）

        返回 {"classes", "class_counts", "image_count", "renamed", "splits"}
        """
        loose_tip = CLASSIFY_LOOSE_TIP

        # 0) B84 剥壳：顶层唯一目录且内含 train/val 或 ≥2 个多类平铺子目录 → 上移一层，
        #    最多 2 层（防套娃）；其余结构零改动。zip/tar 解包产物同路径生效。
        _strip_classify_shell_dir(root_dir)

        # 1) 结构判定交给共享纯函数 analyze_dataset_layout（upload_dataset 的上传前预校验
        #    调的是同一个函数）：「散图 / 一张图都没有」这两种拒绝理由只维护一份，
        #    否则会出现「上传放过、准备拒绝」（用户建了记录还得手删）。
        has_split = (root_dir / "train").is_dir() or (root_dir / "val").is_dir()
        rel_paths = []
        for p in root_dir.rglob("*"):
            try:
                if p.is_file():
                    rel_paths.append(p.relative_to(root_dir).as_posix())
            except OSError:
                continue
        layout = analyze_dataset_layout(rel_paths, has_split=has_split)
        if layout["loose_splits"]:
            split = layout["loose_splits"][0]
            raise DatasetValidationError(
                f"分类数据集必须按类别文件夹上传：{split}/ 下应直接是类别文件夹"
                f"（如 {split}/猫/001.jpg），不能把图片散放在 {split}/ 根上"
            )
        if layout["loose_images"]:
            raise DatasetValidationError(loose_tip)
        if layout["image_count"] == 0:
            raise DatasetValidationError(
                "压缩包内未找到图片（jpg/png/jpeg），请检查上传内容（分类数据集需按类别文件夹上传）"
            )

        # 2) 识别类别目录来源（散图已在上一步按共享规则拦掉，这里只收集真实路径，
        #    保持原有的目录列举顺序，避免类别顺序 / 改名结果发生无谓变化）
        sources = []  # [(split, 类别名, [图片路径])]
        if has_split:
            if not (root_dir / "train").is_dir():
                raise DatasetValidationError("分类数据集缺少 train/ 目录：请按 train/<类别名>/xxx.jpg 上传")
            for split in ("train", "val"):
                sd = root_dir / split
                if not sd.is_dir():
                    continue
                for sub in self._iter_classify_subdirs(sd):
                    files = self._classify_images_in(sub, root_dir)
                    if files:
                        sources.append((split, sub.name, files))
        else:
            for sub in self._iter_classify_subdirs(root_dir):
                if sub.name.lower() in ("images", "labels", "previews", "thumbnails", "__pycache__"):
                    continue
                files = self._classify_images_in(sub, root_dir)
                if files:
                    sources.append(("train", sub.name, files))

        if not sources:
            raise DatasetValidationError(
                "压缩包内未找到图片（jpg/png/jpeg），请检查上传内容（分类数据集需按类别文件夹上传）"
            )

        # B2/2a 拆平：显式 keep_splits=False 时，val 源改挂 train（按类别并入）。
        # 排在同名冲突决策之前 → 拆平撞名复用既有候选名规则（保名方 train 优先，
        # 其余 {类别}_{原名} → _1/_2…），绝不覆盖、绝不丢图。
        if keep_splits is False:
            sources = [("train", cls, files) for _split, cls, files in sources]

        classes = []
        for _split, cls, _files in sources:
            if cls not in classes:
                classes.append(cls)

        # 2) 同名冲突决策（先定名，再搬文件）
        # 平台 image_id = 文件名主干，同名会让两张图互相覆盖，所以文件名必须在数据集内唯一。
        # 同一文件名出现在多个类别 / 多个划分时，保留哪一份是任意的：这里取"类别名字典序靠后者
        # 保原名"（并列时 train 优先），好处是结果完全确定、不随文件系统列举顺序漂移；
        # 其余改为 "{类别名}_{原文件名}"，仍冲突再追加 _2、_3。
        owners = {}  # 小写文件名 -> [(split, 类别名)]
        for _split, _cls, _files in sources:
            for _f in _files:
                owners.setdefault(_f.name.lower(), []).append((_split, _cls))
        keep_owner = {}
        for _name, _pairs in owners.items():
            if len(_pairs) > 1:
                keep_owner[_name] = max(_pairs, key=lambda p: (p[1], p[0] == "train"))

        # 3) 移到暂存目录（move = 同盘 rename，瞬时且不占双份空间）
        staging = root_dir / ".staging"
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
        staging.mkdir(parents=True, exist_ok=True)

        used_names = set()
        renamed = []
        class_counts = {}
        image_count = 0

        for split, cls, files in sources:
            dst_dir = staging / split / cls
            dst_dir.mkdir(parents=True, exist_ok=True)
            class_counts[cls] = class_counts.get(cls, 0) + len(files)
            for src in files:
                stem, suf = src.stem, src.suffix
                # 非"保名"方先加类别前缀，再用 _2/_3 兜底去重
                _keep = keep_owner.get(src.name.lower())
                base = src.name
                if _keep is not None and _keep != (split, cls):
                    base = f"{cls}_{stem}{suf}"
                candidate = base
                n = 1
                while candidate.lower() in used_names:
                    candidate = f"{Path(base).stem}_{n}{Path(base).suffix}"
                    n += 1
                used_names.add(candidate.lower())
                dst = dst_dir / candidate
                if dst.exists():  # 兜底：同名同目标（极端情况）也不覆盖，直接跳过重复文件
                    continue
                shutil.move(str(src), str(dst))
                image_count += 1
                if candidate != src.name:
                    old_rel = f"{split}/{cls}/{src.name}"
                    new_rel = f"{split}/{cls}/{candidate}"
                    renamed.append([old_rel, new_rel])
                    logger.info(f"classify prepare: rename {old_rel} -> {new_rel}")

        # 3) 清空旧目录（保留 meta.json 与暂存目录），再把整理结果移回根目录
        for child in list(root_dir.iterdir()):
            if child.name in ("meta.json", ".staging"):
                continue
            if child.is_dir():
                shutil.rmtree(child, ignore_errors=True)
            else:
                try:
                    child.unlink()
                except OSError:
                    pass
        for child in list(staging.iterdir()):
            shutil.move(str(child), str(root_dir / child.name))
        try:
            staging.rmdir()
        except OSError:
            pass

        # 4) data.yaml（根目录）：分类不需要 labels，无 val 目录时写 null，不假装有验证集；
        #    真实划分留到封板阶段按 split_ratio 切
        splits = [s for s in ("train", "val") if (root_dir / s).is_dir()]
        _save_yaml(root_dir / "data.yaml", {
            "path": ".",
            "train": "train",
            "val": "val" if "val" in splits else None,
            "nc": len(classes),
            "names": list(classes),
            "task": "classify",
        })

        if renamed:
            logger.warning(
                f"classify prepare: {len(renamed)} 个同名图片已改名（数据集内文件名必须唯一），"
                f"示例 {renamed[:3]}"
            )
        # B2/2a：整理后真实布局与逐 split 逐类张数（前端询问框/确认框直接用）
        split_counts = {}
        for _split in splits:
            _cc = {}
            _sd = root_dir / _split
            for _sub in self._iter_classify_subdirs(_sd):
                _n = len(self._classify_images_in(_sub, root_dir))
                if _n:
                    _cc[_sub.name] = _n
            split_counts[_split] = _cc
        split_layout = (
            "train_val"
            if split_counts.get("train") and split_counts.get("val")
            else "train_only"
        )
        logger.info(
            f"classify prepare done: classes={classes} splits={splits} "
            f"images={image_count} counts={class_counts} "
            f"layout={split_layout} keep_splits={keep_splits}"
        )
        return {
            "classes": classes,
            "class_counts": class_counts,
            "image_count": image_count,
            "renamed": renamed,
            "splits": splits,
            "split_layout": split_layout,
            "split_counts": split_counts,
        }

    def _classify_class_counts(self, dataset_dir: Path) -> dict:
        """按目录实时统计分类数据集的类别分布（meta 里没有 class_counts 时的兜底）。

        只数文件、不读图片内容：scandir 计数在数千文件下仍是毫秒级。
        """
        counts = {}
        for split in ("train", "val"):
            sd = dataset_dir / split
            if not sd.is_dir():
                continue
            for sub in self._iter_classify_subdirs(sd):
                n = 0
                for p in self._classify_images_in(sub, dataset_dir):
                    n += 1
                if n:
                    name = sub.name
                    # train/val 同名类别合并计数
                    counts[name] = counts.get(name, 0) + n
        return counts

    # ---- 分类数据集：改图片类别（本质是把图片移动到另一个类别文件夹）----

    async def reclassify_classify_image(self, dataset_id: str, split: str, from_class: str,
                                        filename: str, to_class: str) -> dict:
        """把分类数据集里一张图从 from_class 类别改到 to_class 类别（= 移动文件）。

        分类数据集的类别就是文件夹名，因此"改类别"没有元数据可写，唯一正确的做法是
        把图片从 train/<旧类>/ 移到 train/<新类>/。所有校验都在移动之前完成（一个字节不动）。

        拒绝已封板数据集：val/ 是按 train 类别分层抽出来的，train 里改类别后
        train/val 的类别分布就对不上了（训练集与验证集的划分失效）。
        """
        if not dataset_id or any(c in dataset_id for c in ("/", "\\", "..")):
            raise ValueError("数据集 id 非法")
        dataset_dir = self.datasets_dir / dataset_id
        meta_path = dataset_dir / "meta.json"
        if not await asyncio.to_thread(lambda: meta_path.exists()):
            raise ValueError(f"数据集不存在：{dataset_id}")
        meta = await asyncio.to_thread(load_json, meta_path)
        _ensure_stage_fields(meta)

        if not _dataset_is_classify(dataset_dir, meta):
            raise ValueError(
                "该接口只服务分类（classify）数据集：分类的类别就是文件夹名，"
                "改类别=移动类别文件夹里的图片。检测/分割/OBB 的类别在标注文件里，"
                "不适用本接口。"
            )
        if meta.get("sealed_at") or meta.get("stage") == STAGE_SEALED:
            raise ValueError(
                "已封板的数据集不可修改类别，否则训练集与验证集的划分会失效"
                "（val/ 是按 train 的类别分层抽出来的，train 里改类别后两边分布就对不上了）"
            )

        result = await asyncio.to_thread(
            self._reclassify_classify_image_sync,
            dataset_dir, meta_path, meta, split, from_class, filename, to_class,
        )
        try:
            from src.db import shadow
            await shadow.sync_dataset(dataset_id)
        except Exception as e:  # noqa: BLE001
            # 影子库同步失败不影响磁盘真值（meta.json 已落盘）
            logger.warning(f"reclassify {dataset_id}: 影子库同步失败（不影响结果）：{e}")
        return result

    def _reclassify_classify_image_sync(self, dataset_dir: Path, meta_path: Path, meta: dict,
                                        split: str, from_class: str, filename: str,
                                        to_class: str) -> dict:
        """reclassify 的同步实现：校验 → 移动 → 重算 class_counts → 落 meta。

        移动用 os.link + 删源（同盘不复制数据）；硬链接不可用（跨盘 EXDEV / 文件系统
        不支持）时降级为「open(dst,'xb') 独占创建 + 写 + 删源」。**任何路径都不覆盖
        已存在的文件**：目标存在由 link / O_EXCL 原子抛出 FileExistsError，此时改名为
        "{目标类别}_{原文件名}"，仍冲突追加 _1/_2…（上限 _RECLASSIFY_MAX_RENAME_TRIES）
        ——规则与 _prepare_classify_dataset 的同名处理完全一致（那套规则已经让
        image_id 唯一，这里自创另一套会让同一个数据集出现两种命名口径）。
        移动后按 大小 + md5 复核内容，不一致即抛错（防"覆盖了却当成功"）。
        """
        split = str(split or "").strip()
        if split not in ("train", "val"):
            raise ValueError("split 仅支持 train 或 val")
        from_class = str(from_class or "").strip()
        to_class = str(to_class or "").strip()
        filename = str(filename or "").strip()

        def _bad_name(s: str) -> bool:
            # 类别名/文件名必须是单层名字：不允许路径分隔符或 ..（否则可以跳出数据集目录）
            return (not s or "/" in s or "\\" in s or s in (".", "..")
                    or s.startswith(".") or s.lower() == "__macosx")

        if _bad_name(from_class) or _bad_name(to_class):
            raise ValueError("类别名非法（不能为空、不能含路径分隔符或以 . 开头）")
        if _bad_name(filename):
            raise ValueError("文件名非法（只能是单层文件名，不能含路径分隔符或以 . 开头）")
        for side, name in (("源类别", from_class), ("目标类别", to_class)):
            if name.lower() in _CLASSIFY_RESERVED_DIRS:
                raise ValueError(f"{side}不是类别目录：{name} 是数据集的保留目录名")

        if from_class == to_class:
            # 不静默成功：源=目标时"目标已有同名文件"必然成立，会把自己的文件改名成
            # "{类别}_{原名}"（image_id 就变了），这比报错更糟。直接 400 让前端别点。
            raise ValueError("源类别与目标类别相同，无需修改")

        src_dir = dataset_dir / split / from_class
        dst_dir = dataset_dir / split / to_class
        src = src_dir / filename
        if not src_dir.is_dir():
            raise ValueError(f"源类别目录不存在：{split}/{from_class}")
        if not src.is_file():
            raise ValueError(f"源文件不存在：{split}/{from_class}/{filename}")
        if not dst_dir.is_dir():
            # 不允许在这里新建类别目录：会造出"猫"和"猫 "这类分裂类别，训练时被当成两个类
            existing = [p.name for p in self._iter_classify_subdirs(dataset_dir / split)]
            raise ValueError(
                f"目标类别不存在：{split}/{to_class}（不允许通过改类别接口新建类别，"
                f"否则会出现「猫」「猫 」这类分裂类别）。{split}/ 下现有类别："
                + ("、".join(existing) if existing else "（无）")
            )

        # 目标同名冲突 → 改名为 "{目标类别}_{原文件名}"，再冲突追加 _1/_2…
        # 注意：taken 只是「已知占用」的快照，仅用于跳过明显撞车的名字以省 syscall；
        # 它**不是**安全依据（快照可能过期），唯一性最终由 _move_file_no_overwrite 的
        # 原子创建（link / O_EXCL）保证 —— 所以扫描失败也不能当成空目录继续跑。
        taken = None
        last_scan_err = None
        for attempt in range(3):
            try:
                with os.scandir(dst_dir) as it:
                    # name.lower() -> (大小, mtime_ns, inode)；顺便当"原有文件指纹"，
                    # 移动后复查它们一个都没变 —— 覆盖了已有文件必然改掉这三项之一
                    taken = {}
                    for e in it:
                        try:
                            st = e.stat()
                            taken[e.name.lower()] = (st.st_size, st.st_mtime_ns, st.st_ino)
                        except OSError:
                            taken[e.name.lower()] = None
                break
            except OSError as e:
                last_scan_err = e
                logger.warning(
                    f"reclassify: 扫描目标目录 {split}/{to_class} 失败（第 {attempt + 1} 次）：{e}"
                )
                time.sleep(0.05)
        if taken is None:
            raise ValueError(
                f"无法读取目标类别目录 {split}/{to_class}（{last_scan_err}），"
                f"为避免覆盖已有文件已中止，未移动任何文件"
            )

        stem, suffix = Path(filename).stem, Path(filename).suffix
        base = f"{to_class}_{stem}{suffix}"
        base_stem, base_suffix = Path(base).stem, Path(base).suffix

        def _candidates():
            """候选名序列：原名 → {类别}_{原名} → {类别}_{原名}_1 … _N。"""
            yield filename
            yield base
            for n in range(1, _RECLASSIFY_MAX_RENAME_TRIES + 1):
                yield f"{base_stem}_{n}{base_suffix}"

        # 移动前先记下原文件的大小与 md5，移动后逐项比对（只看"文件在不在"会放过覆盖）
        try:
            src_size = src.stat().st_size
            src_md5 = _md5_of_file(src)
        except OSError as e:
            raise ValueError(f"读取源文件失败：{split}/{from_class}/{filename}（{e}）") from e

        candidate, dst, link_mode = None, None, None
        for cand in _candidates():
            if cand.lower() in taken:
                continue      # 快照已标记占用，换下一个（省一次系统调用）
            target = dst_dir / cand
            try:
                mode = _move_file_no_overwrite(src, target)
            except FileExistsError:
                # 快照过期 / 竞态：目标确实存在。补进 taken，换下一个候选名，绝不覆盖
                taken[cand.lower()] = None
                logger.info(f"reclassify: {split}/{to_class}/{cand} 已存在，改用下一个候选名")
                continue
            candidate, dst, link_mode = cand, target, mode
            break
        if candidate is None:
            raise ValueError(
                f"目标目录 {split}/{to_class} 同名文件过多，"
                f"已尝试 {_RECLASSIFY_MAX_RENAME_TRIES + 2} 个候选名仍冲突，无法自动改名"
            )

        # 复核：源没了、目标在、**内容一致**（大小 + md5）——只看前两条会把"覆盖了"当成功
        problems = []
        if not dst.is_file():
            problems.append("目标文件不存在")
        if src.exists():
            problems.append("源文件仍然存在")
        if not problems:
            try:
                dst_size, dst_md5 = dst.stat().st_size, _md5_of_file(dst)
            except OSError as e:
                dst_size, dst_md5 = -1, f"<读取失败: {e}>"
            if dst_size != src_size:
                problems.append(f"大小不一致（原 {src_size} B，现 {dst_size} B）")
            if dst_md5 != src_md5:
                problems.append(f"md5 不一致（原 {src_md5}，现 {dst_md5}）")
        if not problems:
            # 再查一层：目标目录里**移动前就有**的文件必须一个都没变。
            # 只比对"目标 vs 源"抓不到一种覆盖 —— 覆盖进去的恰好就是源文件本身
            # （内容天然一致），丢的是被覆盖的那张原图。指纹（大小+mtime+inode）能抓到。
            try:
                with os.scandir(dst_dir) as it:
                    now = {}
                    for e in it:
                        try:
                            st = e.stat()
                            now[e.name.lower()] = (st.st_size, st.st_mtime_ns, st.st_ino)
                        except OSError:
                            now[e.name.lower()] = None
            except OSError as e:
                problems.append(f"移动后无法复查目标目录（{e}）")
            else:
                changed = [
                    name for name, fp in taken.items()
                    if fp is not None and name != candidate.lower() and now.get(name) != fp
                ]
                if changed:
                    problems.append(
                        "目标目录里原有的文件被改动/覆盖：" + "、".join(sorted(changed)[:5])
                    )
        if problems:
            raise ValueError(
                f"移动后校验失败：{split}/{from_class}/{filename} → "
                f"{split}/{to_class}/{candidate}（{'；'.join(problems)}）"
            )
        logger.info(
            f"reclassify: 移动方式={link_mode}，已校验大小 {src_size} B / md5 {src_md5}"
        )

        # class_counts 一律按目录实时重算（不手写 ±1 累加：手抄的账迟早和磁盘对不上）
        counts = self._classify_class_counts(dataset_dir)
        meta["class_counts"] = counts
        meta.pop("class_counts_stale", None)
        save_json_atomic(meta_path, meta)

        src_rel = f"{split}/{from_class}/{filename}"
        dst_rel = f"{split}/{to_class}/{candidate}"
        logger.info(f"classify reclassify {dataset_dir.name}: {src_rel} -> {dst_rel}")
        return {"ok": True, "from": src_rel, "to": dst_rel, "class_counts": counts}

    # ---- 分类数据集：删除单张图片（按完整相对路径精确定位，批次1 / K10 §3.A-4）----

    async def delete_classify_image(self, dataset_id: str, image_path: str) -> dict:
        """删除分类数据集里的一张图片（分类专属新增接口，检测删图链一字不动）。

        与检测 delete_image 刻意分开、不共用：
        - 分类的 image_id 是完整相对路径（split/类别/文件名，如 train/三角/x.jpg），
          按三要素精确定位，不按 stem 探测（跨类别同名图不会误删）；
        - split 支持 train/val/test，跟实际目录结构走，不硬编码只扫 train；
        - 删后按目录实时重算 class_counts（_classify_class_counts，reclassify 同款），
          image_count 同步减一；所有关联标注任务的 items 移除该 image_id；影子库收口。
        闸门与检测删图同口径：未 prepare / 已封板 / 已入桶（含部分入桶）一律拒绝。
        找不到文件抛 FileNotFoundError（路由层转 404），其余业务错误 ValueError（400 中文）。
        """
        if not dataset_id or any(c in dataset_id for c in ("/", "\\", "..")):
            raise ValueError("数据集 id 非法")
        dataset_dir = self.datasets_dir / dataset_id
        meta_path = dataset_dir / "meta.json"
        if not await asyncio.to_thread(lambda: meta_path.exists()):
            raise ValueError(f"数据集不存在：{dataset_id}")
        meta = await asyncio.to_thread(load_json, meta_path)
        _ensure_stage_fields(meta)

        if not _dataset_is_classify(dataset_dir, meta):
            raise ValueError(
                "该接口只服务分类（classify）数据集：分类图片按 split/类别/文件名 定位删除。"
                "检测/分割/OBB 请使用原有删除接口。"
            )
        if meta.get("status") != "prepared":
            raise ValueError("数据集尚未准备（prepare），无法删除图片")
        if meta.get("sealed_at") or meta.get("stage") == STAGE_SEALED:
            raise ValueError("数据集已封板（只读），无法删除图片")
        if meta.get("bucket_archived"):
            raise ValueError("数据集已归档入桶，无法删除图片")
        if int(meta.get("bucket_pending") or 0) + int(meta.get("bucket_sealed") or 0) > 0:
            raise ValueError("数据集已部分入桶，无法删除图片（需先解除归档）")

        # 路径解析：统一分隔符后按「split/类别/文件名」三要素校验，任何一段都不得穿越
        rel = str(image_path or "").strip().replace("\\", "/")
        parts = rel.split("/") if rel else []
        if len(parts) != 3:
            raise ValueError(
                "image_path 必须是完整相对路径：split/类别/文件名（如 train/三角/x.jpg）"
            )
        split, cls, filename = parts

        def _bad_seg(s: str) -> bool:
            return (not s or s in (".", "..") or s.startswith(".")
                    or s.lower() == "__macosx")

        if any(_bad_seg(p) for p in parts) or any(".." in p for p in parts):
            raise ValueError("image_path 非法：不允许路径穿越（..）或隐藏目录/文件")
        if split not in ("train", "val", "test"):
            raise ValueError("split 仅支持 train、val 或 test")
        if cls.lower() in _CLASSIFY_RESERVED_DIRS:
            raise ValueError(f"类别目录非法：{cls} 是数据集的保留目录名")
        if Path(filename).suffix.lower() not in IMG_SUFFIX:
            raise ValueError("文件名非法：必须是图片文件（jpg/jpeg/png/bmp/webp）")

        target = dataset_dir / split / cls / filename
        # 双保险：解析后的绝对路径必须仍在数据集目录内（防符号链接等穿越）
        try:
            target.resolve().relative_to(dataset_dir.resolve())
        except ValueError:
            raise ValueError("image_path 非法：解析后超出数据集目录")

        def _sync():
            if not target.is_file():
                raise FileNotFoundError(f"图片不存在：{rel}（数据集 {dataset_id}）")
            target.unlink()
            if target.exists():
                raise ValueError(f"删除失败：文件仍然存在 {rel}")
            # class_counts 一律按目录实时重算（与 reclassify 同款，不手写 ±1 的类别账）
            counts = self._classify_class_counts(dataset_dir)
            meta["class_counts"] = counts
            meta.pop("class_counts_stale", None)
            meta["image_count"] = max(0, int(meta.get("image_count") or 0) - 1)
            save_json_atomic(meta_path, meta)
            return counts

        counts = await asyncio.to_thread(_sync)
        logger.info(
            f"classify delete_image {dataset_id}: {rel} removed, "
            f"image_count={meta['image_count']} counts={counts}"
        )

        # 所有关联标注任务的 items 移除该 image_id（分类 image_id 即完整相对路径，精确匹配）
        tasks_updated, items_removed = await asyncio.to_thread(
            self._remove_image_from_dataset_tasks, dataset_id, rel
        )

        # 影子库收口（reclassify / 检测删图链尾同款）：失败不影响磁盘真值
        try:
            from src.db import shadow
            await shadow.sync_dataset(dataset_id)
            tids = set(tasks_updated)
            if meta.get("annotation_task_id"):
                tids.add(meta["annotation_task_id"])
            for tid in tids:
                await shadow.remove_task_item(tid, rel)
        except Exception as e:  # noqa: BLE001
            logger.warning(f"classify delete_image {dataset_id}: 影子库同步失败（不影响结果）：{e}")

        return {
            "deleted": True,
            "image_id": rel,
            "image_path": rel,
            "image_count": int(meta["image_count"]),
            "class_counts": counts,
            "tasks_updated": tasks_updated,
            "items_removed": items_removed,
        }

    def _remove_image_from_dataset_tasks(self, dataset_id: str, image_id: str):
        """把某数据集所有关联标注任务 task.json 里该 image_id 的 item 移除（同步，线程中调用）。

        复用 annotation_service.delete_image 的过滤口径（按 image_id 精确匹配），
        但遍历该数据集的全部任务而非单个任务。单个任务读写失败只记日志不中断
        （图片已删，任务列表残留可由后续自愈/重建任务修复，不能因此让接口报失败）。
        返回 (更新的 task_id 列表, 移除的 item 总数)。
        """
        tasks_updated, items_removed = [], 0
        root = settings.ANNOTATIONS_DIR
        if not root.is_dir():
            return tasks_updated, items_removed
        for task_dir in root.iterdir():
            task_file = task_dir / "task.json"
            if not task_dir.is_dir() or not task_file.is_file():
                continue
            try:
                tmeta = load_json(task_file)
                if (tmeta.get("dataset_id") or "") != dataset_id:
                    continue
                items = tmeta.get("items") or []
                kept = [it for it in items if it.get("image_id") != image_id]
                if len(kept) == len(items):
                    continue
                tmeta["items"] = kept
                save_json_atomic(task_file, tmeta)
                tasks_updated.append(tmeta.get("task_id") or task_dir.name)
                items_removed += len(items) - len(kept)
            except Exception as e:  # noqa: BLE001
                logger.warning(
                    f"classify delete_image: 任务 {task_dir.name} items 清理失败（不影响删除结果）：{e}"
                )
        return tasks_updated, items_removed

    def _is_standard_structure(self, root_dir: Path) -> bool:
        """判断数据集是否已是标准结构（images/{train,val,test} 至少一个划分非空）

        已符合标准 → 保持原样不重组（避免破坏标注导出等已划分数据）。
        """
        img_root = root_dir / "images"
        if not img_root.is_dir():
            return False
        for s in ("train", "val", "test"):
            d = img_root / s
            if d.is_dir() and any(d.iterdir()):
                return True
        return False

    def _load_classes_from_files(self, root_dir: Path):
        """从解压目录读取类别文件（yaml / txt / names），递归查找"""
        def read_names(path):
            if path.suffix.lower() in (".yaml", ".yml"):
                data = _load_yaml(path)
                names = data.get('names', [])
                # YOLO 支持 names: {0: 'a', 1: 'b'} 的字典形式，转为按 id 排序的列表
                if isinstance(names, dict):
                    return [str(names[k]) for k in sorted(names)]
                return names
            with open(path, "r", encoding="utf-8") as f:
                return [line.strip() for line in f if line.strip()]

        # 1) 优先查找根目录下的类别文件
        # 纯文本类别文件（classes.txt 等）是真实类别名，优先级高于 data.yaml
        # （data.yaml 可能保存的是上一次 prepare 生成的占位名 class_N，会覆盖真实名）
        candidates = [
            root_dir / "classes.txt",
            root_dir / "coco.names",
            root_dir / "names.txt",
            root_dir / "dataset.yaml",
            root_dir / "config.yaml",
            root_dir / "data.yaml",
        ]
        for path in candidates:
            if path.exists():
                try:
                    names = read_names(path)
                    if names:
                        logger.info(f"Loaded classes from {path}: {names}")
                        return names
                except Exception as e:
                    logger.warning(f"Failed to load classes from {path}: {e}")

        # 2) 递归查找（类别文件可能在 zip 的子目录中）
        for name in ["classes.txt", "coco.names", "names.txt", "dataset.yaml", "config.yaml", "data.yaml"]:
            for path in root_dir.rglob(name):
                try:
                    names = read_names(path)
                    if names:
                        logger.info(f"Loaded classes from {path}: {names}")
                        return names
                except Exception as e:
                    logger.warning(f"Failed to load classes from {path}: {e}")
        return None

    def _reorganize_dataset(self, root_dir: Path, split_ratio: dict, classes: list) -> bool:
        """把非标准目录整理为 images/（平铺）+ labels/（平铺）标准结构。

        数据链路改造（阶段C）：prepare 不再划分 train/val/test（划分移到封板阶段）、
        不再生成 data.yaml；此处仅做目录整理与 YOLO txt 标注归集：
        - 图片一律平铺进 images/（无标注图片也保留入库，供后续 AI/人工 标注）
        - 有对应 txt 标注的图片：标注平铺进 labels/（同名 .txt）
        返回是否有可用标注。
        """
        # 1) 收集图片与 txt 标注（跳过隐藏文件 / 预览图 / labels 目录内的图片）
        images, txts = [], []
        for p in root_dir.rglob("*"):
            if not p.is_file():
                continue
            low_parts = [x.lower() for x in p.relative_to(root_dir).parts]
            if any(x.startswith(".") for x in low_parts) or "__macosx" in low_parts:
                continue
            suf = p.suffix.lower()
            if suf in IMG_SUFFIX:
                # 仅排除可视化预览图（xxx_result/predict/detect.jpg）：
                # 要匹配文件名末尾的标记，而不是全名子串 —— 否则
                # "*_detection_*.jpg" 这类正常数据集图片会被误过滤
                if any(p.stem.lower().endswith(k) for k in EXCLUDE_KEYWORDS):
                    continue
                if "labels" in low_parts:
                    continue
                images.append(p)
            elif suf == ".txt":
                txts.append(p)
        images = sorted(set(images))
        txts = sorted(set(txts))

        # 空压缩包或无图片：直接报错，避免后续 staging 流程崩溃
        if not images:
            raise DatasetValidationError("压缩包内未找到图片（jpg/png/jpeg），请检查上传内容")

        img_by_stem = {}
        for im in images:
            img_by_stem.setdefault(im.stem, im)

        # 2) txt 与图片按 stem 配对（同名先到先得）
        matched = []  # [(img, txt)]
        used = set()
        for t_txt in txts:
            im = img_by_stem.get(t_txt.stem)
            if im is None:
                continue
            matched.append((im, t_txt))
            used.add(im)
        orphans = sorted(set(images) - used)  # 无对应标注的图片（保留入库，待标注）
        has_labels = bool(matched)

        # 3) 输出到暂存目录（用 move 而非 copy：staging 与源在同一文件系统，rename 瞬时完成）
        staging = root_dir / ".staging"
        tmp_images = staging / "images"
        tmp_labels = staging / "labels"

        def move_flat(p: Path, dst_dir: Path):
            dst_dir.mkdir(parents=True, exist_ok=True)
            dst = dst_dir / p.name
            if not dst.exists():
                shutil.move(str(p), str(dst))

        for im, t_txt in matched:
            move_flat(im, tmp_images)
            move_flat(t_txt, tmp_labels)
        for im in orphans:
            move_flat(im, tmp_images)

        # 重组会重写 data.yaml：原包根 data.yaml 的任务类型声明必须带过来，
        # 否则 obb/segment 包重组后 task 丢失，txt→json 反填会按 detect 读法误读
        _orig_task = ""
        _orig_yaml = root_dir / "data.yaml"
        if _orig_yaml.exists():
            try:
                _oc = yaml.safe_load(_orig_yaml.read_text(encoding="utf-8")) or {}
                _ot = str(_oc.get("task") or "").strip().lower()
                if _ot in ("detect", "segment", "obb"):
                    _orig_task = _ot
            except Exception:
                pass
        if classes:
            _ydata = {"nc": len(classes), "names": list(classes)}
            if _orig_task:
                _ydata["task"] = _orig_task
            _save_yaml(staging / "data.yaml", _ydata)

        # 4) 清空根目录并移入整理结果（zip 原始文件保留在 uploads，可随时重新准备）
        for child in list(root_dir.iterdir()):
            if child.name == ".staging":
                continue
            if child.name == "meta.json":
                continue  # 平台元数据（含任务类型声明）不是 zip 产物，重组不得删除
            if child.is_dir():
                shutil.rmtree(child, ignore_errors=True)
            else:
                try:
                    child.unlink()
                except OSError:
                    pass
        for child in staging.iterdir():
            shutil.move(str(child), str(root_dir / child.name))
        try:
            staging.rmdir()
        except OSError:
            pass

        if orphans:
            logger.warning(
                f"reorganize: {len(orphans)} images without labels kept for annotation, "
                f"e.g. {[p.name for p in orphans[:3]]}"
            )
        if not has_labels:
            logger.warning("reorganize: dataset has no labels, images kept flat. Use AI annotation before training.")
        return has_labels

    def _find_images_dir(self, root_dir: Path):
        """查找images目录（同步方法，在线程中调用）"""
        candidates = list(root_dir.rglob("images"))
        if candidates:
            return candidates[0]
        # 如果没有images子目录，检查是否根目录直接包含图片
        image_files = list(root_dir.glob("*.jpg")) + list(root_dir.glob("*.png"))
        if image_files:
            imgs_dir = root_dir / "images"
            imgs_dir.mkdir(exist_ok=True)
            for img in image_files:
                shutil.move(str(img), str(imgs_dir / img.name))
            return imgs_dir
        return None
    
    def _find_labels_dir(self, root_dir: Path):
        """查找labels目录（同步方法，在线程中调用）"""
        candidates = list(root_dir.rglob("labels"))
        return candidates[0] if candidates else None
    
    def _detect_classes(self, labels_dir: Path):
        """从标签文件检测类别（同步方法，在线程中调用）"""
        class_ids = set()
        for label_file in labels_dir.rglob("*.txt"):
            try:
                with open(label_file, "r", encoding="utf-8") as f:
                    for line in f:
                        parts = line.strip().split()
                        if parts:
                            class_ids.add(int(parts[0]))
            except:
                continue
        
        # 一个类别号都没扫到（labels 目录为空 / txt 全是空文件）时必须返回空列表：
        # 这里若兜底成 ["class_0"]，无标签的数据集就会被判定成"包内有一个可信类别
        # class_0"，从而跳过后面按归属模型补类别的分支，类别空间被假名字占死。
        if not class_ids:
            return []
        max_id = max(class_ids)
        return [f"class_{i}" for i in range(max_id + 1)]

    @staticmethod
    def _is_placeholder_classes(classes: list) -> bool:
        """类别列表全是平台编出来的占位名（class_0…）→ True，说明包内根本没带类名。"""
        return _is_placeholder_names(classes)

    def _check_yolo_line(self, parts: list, nc: int):
        """校验单行 YOLO 标注，返回 (ok, err_msg)

        - 检测行：恰好 5 列 (class cx cy w h)
        - 分割行：类别之后全是成对顶点，即 7/9/11… 列（总列数必须是奇数且 ≥7）
          平台历史导出的 "class cx cy w h + 顶点" 同样是奇数列，一并放行（读入口兼容）
        - class 为 [0, nc) 内整数；坐标均为 [0,1] 归一化浮点
        - 允许 1e-3 数值容差（第三方工具常有 -0.0001 / 1.0001 这类边界抖动）
        """
        # 恰好 10 列、且前后各 5 列都像完整检测行 → 上游把两行少写了一个换行符。
        # 必须单独报出来：通用文案只会让人以为是 OBB/分割脏行，实际源包两条框都在，
        # 拆分后 462/462 行可直接通过校验（ds_20261118_162929 实测 231 个文件）。
        if len(parts) == 10:
            def _valid_detect5(chunk):
                try:
                    cid = int(float(chunk[0]))
                    vals = [float(x) for x in chunk[1:]]
                except (ValueError, TypeError):
                    return False
                if cid < 0 or (nc and cid >= nc):
                    return False
                return all(-1e-3 <= v <= 1 + 1e-3 for v in vals)
            if _valid_detect5(parts[:5]) and _valid_detect5(parts[5:]):
                return False, "10 列非法：疑似两条 5 列检测行被拼成一行（缺换行），请拆成两行"
        if len(parts) != 5 and (len(parts) < 7 or len(parts) % 2 == 0):
            return False, f"{len(parts)} 列非法（应为 5 列检测行，或 ≥7 列的奇数列分割行）"
        try:
            cid = int(float(parts[0]))
        except ValueError:
            return False, f"类别 '{parts[0]}' 不是数字"
        if nc and (cid < 0 or cid >= nc):
            return False, f"类别 {cid} 越界(应有 {nc} 类)"
        try:
            vals = [float(p) for p in parts[1:]]
        except ValueError:
            return False, "坐标不是数字"
        for v in vals:
            if v < -1e-3 or v > 1 + 1e-3:
                return False, f"坐标 {v:.4f} 超出 [0,1]"
        return True, ""

    def _validate_labels(self, labels_dir: Path, nc: int) -> dict:
        """批量校验 YOLO 标注格式（2.1 入料校验三级防线·第一级：格式规则校验）

        逐文件逐行校验（class 范围 / 列数 / 坐标范围），结果写回 meta 的
        label_validation 字段；封板时以 status 为校验✓判定依据。
        """
        checked_files = 0
        lines_checked = 0
        invalid_files = 0
        invalid_lines = 0
        error_samples = []
        for file in sorted(labels_dir.rglob("*.txt")):
            if file.name.startswith("._"):  # macOS 元数据文件
                continue
            checked_files += 1
            file_invalid = False
            try:
                with open(file, "r", encoding="utf-8") as f:
                    for line_no, raw in enumerate(f, 1):
                        line = raw.strip()
                        if not line:
                            continue
                        lines_checked += 1
                        ok, err = self._check_yolo_line(line.split(), nc)
                        if not ok:
                            invalid_lines += 1
                            file_invalid = True
                            if len(error_samples) < 20:
                                error_samples.append(f"{file.name}:{line_no} → {err}")
            except Exception as e:
                invalid_files += 1
                if len(error_samples) < 20:
                    error_samples.append(f"{file.name} 读取失败: {e}")
                continue
            if file_invalid:
                invalid_files += 1
        return {
            "status": "ok" if invalid_lines == 0 else "failed",
            "checked_files": checked_files,
            "lines_checked": lines_checked,
            "invalid_files": invalid_files,
            "invalid_lines": invalid_lines,
            "errors": error_samples,
            "checked_at": datetime.now().isoformat(),
        }
    
    def _resolve_real_classes(self, dataset_dir: Path, meta: dict) -> list:
        """解析数据集对外展示的类别清单：算法库标签字典（实时）> 包内类别文件 > 快照。

        - 归属算法库的标签字典是实时源（#6）：库侧新增/改名标签后页面立即跟随，
          不需要重新准备数据集，也不回写存量快照（按 index 合并、绝不截断）。
        - 历史数据 prepare 时可能因未读到类别文件而生成了 class_0/class_1 等占位名，
          若目录中存在真实类别文件（classes.txt / coco.names / names.txt）则按行回填。
        - B-64：类别报告为 needs_confirm 时**不得**用库字典覆盖展示，
          否则界面会把 Fall-Detected 伪装成 fall，用户误以为已对齐（磁盘其实没改）。
        """
        align = meta.get("class_alignment") or {}
        if align.get("status") == "needs_confirm":
            return meta.get("classes") or []
        classes = meta.get("classes") or []
        live = merge_classes_with_model(classes, model_class_names(meta.get("model_id") or ""))
        if live != classes:
            return live
        if not classes:
            return classes
        # 仅当全部是占位名时才回填（避免覆盖用户自定义的真实类别名）
        if not all(re.fullmatch(r"class_\d+", str(c)) for c in classes):
            return classes
        version_dir = dataset_dir
        # 类别文件通常就在数据集根目录；rglob 会把 images/labels 下上千文件全 stat 一遍
        # （冷缓存实测单数据集 1.2s，是列表页卡顿主因）。改为限定深度扫描：
        # 根目录 + 2 层子目录内查找，命中候选即止，绝不深入 images/labels/test 等大目录。
        for name in ["classes.txt", "coco.names", "names.txt"]:
            for path in self._iter_named_files_shallow(version_dir, name):
                try:
                    with open(path, "r", encoding="utf-8") as f:
                        names = [line.strip() for line in f if line.strip()]
                    if names and len(names) == len(classes):
                        return names
                except Exception:
                    continue
        return classes

    @staticmethod
    def _iter_named_files_shallow(root: Path, filename: str, max_depth: int = 3):
        """在 root 下限定深度查找名为 filename 的文件，跳过图片/标签等大目录。

        替代 rglob(filename)：后者会 stat 目录树里每个文件（数千级），
        而类别文件几乎总在根目录或浅层标注子目录，命中即返回。
        """
        _SKIP_DIRS = {"images", "labels", "train", "val", "test", "previews", "thumbnails", "__pycache__"}
        stack = [(root, 0)]
        while stack:
            d, depth = stack.pop()
            try:
                with os.scandir(d) as it:
                    for e in it:
                        try:
                            if e.is_file(follow_symlinks=False) and e.name == filename:
                                yield Path(e.path)
                            elif e.is_dir(follow_symlinks=False) and depth < max_depth and e.name not in _SKIP_DIRS:
                                stack.append((Path(e.path), depth + 1))
                        except OSError:
                            continue
            except OSError:
                continue

    def _is_annotated_exported(self, dataset_dir: Path, version: str) -> bool:
        """标注导出会生成 labels/{train,val,test} 划分结构（含 .txt 标签），
        这是标注导出独有的标志，可用于区分仅上传/准备的数据集。
        """
        if not dataset_dir.exists():
            return False
        # 标注导出固定写入 dataset_dir/labels/{train,val,test}
        labels = dataset_dir / "labels"
        train_labels = labels / "train"
        if not train_labels.is_dir():
            return False
        try:
            return any(train_labels.iterdir())
        except Exception:
            return False

    def _collect_legacy_txt_annotations(self, dataset_dir: Path) -> list:
        """旧数据兜底：从 images/ + labels/ txt 收集标注（未走每图 JSON 的历史数据集）"""
        images_dir = dataset_dir / "images"
        labels_dir = dataset_dir / "labels"
        if not images_dir.exists():
            return []
        ds_task = dataset_task(dataset_dir)

        img_pool = []
        if images_dir.is_dir():
            for s in ("", "train", "val", "test"):
                d = images_dir if not s else images_dir / s
                if d.is_dir():
                    img_pool += list(d.iterdir())
        label_pool = []
        if labels_dir and labels_dir.is_dir():
            for s in ("", "train", "val", "test"):
                d = labels_dir if not s else labels_dir / s
                if d.is_dir():
                    label_pool += list(d.glob("*.txt"))
        by_stem = {}
        for lp in label_pool:
            by_stem.setdefault(lp.stem, lp)

        annotated = []
        for img in img_pool:
            if not (img.is_file() and img.suffix.lower() in IMG_SUFFIX):
                continue
            lp = by_stem.get(img.stem)
            if lp is None:
                continue
            try:
                from PIL import Image
                with Image.open(img) as im:
                    w, h = im.size
            except Exception:
                continue
            boxes = []
            try:
                with open(lp, "r", encoding="utf-8") as f:
                    for line in f:
                        parts = line.strip().split()
                        # decode_yolo_line 同时认"官方分割行（类别后全是顶点）/ 检测行 /
                        # 平台旧导出行"，轮廓必须带进 JSON，否则外部包会被静默截成矩形框；
                        # task=obb 时 9 列行按旋转框四角点读
                        box = decode_yolo_line(parts, w, h, task=ds_task)
                        if box:
                            boxes.append(box)
            except Exception:
                continue
            if boxes:
                annotated.append({
                    "image_id": img.stem, "img_abs": img,
                    "width": w, "height": h, "boxes": boxes,
                })
        return annotated

    def _build_class_map(self, src_classes: list, model_labels: list,
                         model_id: str = "") -> dict:
        """构建 txt class_id 重映射表：源包类名 → 目标算法库标签索引。

        B-64：判定统一交给 class_labels.class_alignment（单一类别契约），
        不再各自写一套 lower 精确匹配。别名（中文名/描述/ai_prompt_en）与
        归一化命中都算对齐；**只要有一个类别存在歧义或认不出，就返回 None**，
        绝不做「部分重映射」——那会让整批框静默挂到错误的类上。
        """
        if not src_classes or not model_labels:
            return None
        try:
            report = class_alignment(
                src_classes, model_id=model_id, canonical_names=model_labels
            )
        except Exception:
            logger.exception("class alignment failed, keep original class ids")
            return None
        if report.get("status") != "aligned":
            return None
        return {int(k): int(v) for k, v in (report.get("class_map") or {}).items()}

    def _remap_yolo_labels(self, labels_dir: Path, class_map: dict):
        """按 class_map（源类号→模型类号）重写 labels/*.txt 的类别号；源类号不在映射中的行删除。

        用于外部格式导入且数据集已绑定模型时：让 YOLO txt 的类别号与模型标签字典顺序对齐，
        避免封板 data.yaml 的 names 与 txt 数字索引错位（类别串号）。
        """
        if not labels_dir or not labels_dir.is_dir():
            return
        for p in labels_dir.rglob("*.txt"):
            try:
                out_lines = []
                with open(p, "r", encoding="utf-8") as f:
                    for line in f:
                        parts = line.strip().split()
                        if not parts:
                            continue
                        try:
                            cid = int(parts[0])
                        except ValueError:
                            continue
                        if cid in class_map:
                            parts[0] = str(class_map[cid])
                            out_lines.append(" ".join(parts))
                        # 不在映射中的行（冗余类）直接丢弃
                p.write_text("\n".join(out_lines), encoding="utf-8")
            except Exception:
                continue

    def _import_labels_txt_to_json(self, dataset_dir: Path, class_map: dict = None) -> dict:
        """把 YOLO labels/*.txt 标注转换为每图 JSON（一图一 JSON 为权威标注源）。

        复用旧数据兜底解析（归一化→像素框 + PIL 读宽高），逐图写
        datasets/{id}/annotations/{image_id}.json；
        class_map 非空时按目标模型做 class_id 重映射，非本模型类（未命中）剔除；
        返回 {"converted": n, "dropped_boxes": m}。源 labels 目录由调用方决定保留。
        """
        ann_dir = dataset_dir / "annotations"
        ann_dir.mkdir(parents=True, exist_ok=True)
        converted = 0
        dropped_boxes = 0
        for rec in self._collect_legacy_txt_annotations(dataset_dir):
            img_abs = rec["img_abs"]
            try:
                rel = str(img_abs.resolve().relative_to(settings.DATA_DIR.resolve())).replace("\\", "/")
            except ValueError:
                rel = str(img_abs).replace("\\", "/")
            boxes = []
            for b in rec["boxes"]:
                cid = b.get("class_id")
                if class_map is not None:
                    mapped = class_map.get(cid)
                    if mapped is None:
                        dropped_boxes += 1  # 非本模型需要的类 → 剔除冗余标签
                        continue
                    b = dict(b, class_id=mapped)
                boxes.append(b)
            doc = {
                "annotator": "import",
                "source": "yolo_txt",
                "image_id": rec["image_id"],
                "image_path": rel,
                "width": rec["width"],
                "height": rec["height"],
                "sample_type": "normal",
                "sample_reasons": [],
                "boxes": boxes,  # class_id 数字索引（已映射到目标模型空间）+ 像素框
            }
            save_json_atomic(ann_dir / f"{rec['image_id']}.json", strip_ann_bbox(doc))
            converted += 1
        return {"converted": converted, "dropped_boxes": dropped_boxes}

    def _count_json_annotations(self, dataset_dir: Path) -> int:
        """统计每图 JSON 标注中有框的图片数（数据链路新标注数据源）"""
        ann_dir = dataset_dir / "annotations"
        if not ann_dir.exists():
            return 0
        n = 0
        for p in ann_dir.glob("*.json"):
            try:
                data = load_json(p)
            except Exception:
                continue
            if data.get("boxes"):
                n += 1
        return n

    def _count_annotated_files(self, dataset_dir: Path) -> int:
        """统计已标注过的图片数：存在标注 JSON 即算（空框=人工确认无目标/AI 困难样本，
        同样视为已标注）。与 _count_json_annotations（有框才算）互补：
        完成度判定用本函数，避免无目标图导致"永远标注中"。"""
        ann_dir = dataset_dir / "annotations"
        if not ann_dir.exists():
            return 0
        return len(list(ann_dir.glob("*.json")))

    def _annotation_stats(self, dataset_dir: Path) -> tuple:
        """一次遍历标注目录，返回 (有框图片数, 标注文件总数)。

        封板要同时知道两件事：能不能封板（有框/有标签文件）和
        有没有可转换的标注源（存在标注文件即可，空白标注也要转成 0 字节 txt）。
        合并成一次扫描，避免 seal 路径上重复遍历。
        """
        ann_dir = dataset_dir / "annotations"
        if not ann_dir.exists():
            return 0, 0
        with_boxes = 0
        total = 0
        for p in ann_dir.glob("*.json"):
            total += 1
            try:
                data = load_json(p)
            except Exception:
                continue
            if data.get("boxes"):
                with_boxes += 1
        return with_boxes, total

    def _labels_from_model(self, model_id: str) -> list:
        """从模型标签字典（labels_dict.json）读取类别英文码列表（按 index 排序）。

        模型不存在 / 字典缺失 / 字典为空 → 返回 []。
        用于纯图片数据集按归属模型自动补类别（prepare 兜底 + bind 回填）。
        """
        if not model_id:
            return []
        try:
            dic = load_json(settings.REGISTRY_DIR / model_id / "labels_dict.json")
            labels = dic.get("labels") or []
            return [
                (lbl.get("english_code") or "").strip()
                for lbl in sorted(labels, key=lambda x: x.get("index", 0))
                if (lbl.get("english_code") or "").strip()
            ]
        except Exception as e:
            logger.warning(f"_labels_from_model {model_id} failed: {e}")
            return []

    @staticmethod
    def _library_root_id_of(model_id: str):
        """模型 id → 所属算法库根记录 id（换算规则由 ModelService 统一维护）。"""
        if not model_id:
            return None
        from src.services.model_service import ModelService
        return ModelService().resolve_library_root_id(model_id)

    @staticmethod
    def _norm_cls(name: str) -> str:
        """归一化类别名用于比对（B-64 起委托给唯一的 norm_class_name）。"""
        return norm_class_name(name)

    def _auto_match_model(self, classes: list) -> Optional[str]:
        """多模型上传自动匹配（#3）：包内类别 → 与已有算法库标签字典比对。

        B-64：覆盖率改用统一的 resolve_class（含别名与归一化），
        与 prepare 的类号映射、预标注的类别对齐同一口径；阈值 0.6 保持保守。
        """
        if not classes or not settings.REGISTRY_DIR.exists():
            return None
        base = list(dict.fromkeys(
            str(c).strip() for c in classes if str(c).strip()
        ))
        if not base:
            return None
        best, best_model_id = 0.0, None
        for model_dir in settings.REGISTRY_DIR.iterdir():
            if not model_dir.is_dir() or not (model_dir / "model.json").exists():
                continue
            try:
                labels = self._labels_from_model(model_dir.name)
            except Exception:
                continue
            if not labels:
                continue  # 无标签空间（含刚建好还没配标签的库）不参与自动匹配
            idx, names = build_alias_index(read_label_rows(model_dir.name), labels)
            if not names:
                continue
            hit = sum(
                1 for c in base
                if resolve_class(c, idx, names)["class_id"] is not None
            )
            cover = hit / len(base)
            if cover >= 1.0:
                return model_dir.name  # 完全覆盖：立即命中
            if cover > best:
                best, best_model_id = cover, model_dir.name
        if best_model_id and best >= 0.6:
            return best_model_id
        return None

    def _resolve_seal_names(self, meta: dict) -> list:
        """解析封板 data.yaml 的类别名：优先模型标签字典英文码，缺省回退 meta.classes。

        - 走 class_labels.model_class_names：按 index 定位（缺名补占位、绝不跳行），
          自身目录无字典时回退到所属算法库根，与页面展示同一口径（#6）。
        - 字典比数据集快照短时不截断，尾部沿用 meta.classes
          （截断会让已落盘的 class_id 越界）。
        - 字典全是占位名（未配真名）时不覆盖数据集里的真实类名。
        - B-64：类别报告为 needs_confirm 时**不得**用库字典按 index 覆盖，
          否则封板 data.yaml 会把未对齐的源类名伪装成库名，训练语义依旧是错的。
        """
        align = meta.get("class_alignment") or {}
        if align.get("status") == "needs_confirm":
            return meta.get("classes") or []
        names = model_class_names(meta.get("model_id") or "")
        if not names or _is_placeholder_names(names):
            return meta.get("classes") or []
        return merge_classes_with_model(meta.get("classes") or [], names)

    # ---------- 跨库挂载校验（同类别但序号不同 → 封板会静默串号） ----------
    def _label_shift_report(self, triples: list, names: list, old_classes: list) -> tuple:
        """比对「标注框已落盘的类别序号」与「目标类别顺序」，找出会串号的类别。

        原理：每图标注 JSON 里每个框同时存了 class_id（数字序号，封板时原样写进 YOLO txt）
        与 english_code（标注当时的语义）。YOLO 只认数字，数字代表哪一类完全由
        data.yaml 的 names 顺序决定 —— 所以只要换到一个「有同名类别但排在不同序号」的
        算法库，框就会被认成别的类，而且不报错。

        triples:     [(class_id, english_code, image_id), ...]  每个标注框一条
        names:       目标顺序的类别名列表（下标即 YOLO 类别号）
        old_classes: 数据集自己的 classes（数字序号当初就是按它排的），
                     框上没有 english_code 的老数据用它兜底判语义

        返回 (blocking, unknown)：
        - blocking: 可证明错位（序号越界 / 同名类别两边序号不同 / 名字类找不到位置）→ 需确认才放行
        - unknown:  框上的类别名在目标字典里根本不存在 → 训练时会被剔除，只提醒不拦
        """
        names = [str(n or "").strip() for n in (names or [])]
        old_classes = [str(n or "").strip() for n in (old_classes or [])]
        pos = {}  # 归一化类名 → 目标序号
        for i, nm in enumerate(names):
            if nm:
                pos.setdefault(self._norm_cls(nm), i)
        lower_names = {str(nm).lower() for nm in names if nm}

        # 按「YOLO 序号」聚合（一个序号一条结论），统计受影响的图片数与框数
        groups = {}
        for cid, ec, img_id in triples:
            numeric = isinstance(cid, int) or (isinstance(cid, str) and str(cid).isdigit())
            key = (numeric, int(cid) if numeric else str(cid or ""))
            g = groups.setdefault(key, {"codes": set(), "images": set(), "boxes": 0})
            if (ec or "").strip():
                g["codes"].add(str(ec).strip())
            g["images"].add(img_id)
            g["boxes"] += 1

        def _sort_key(k):
            return (0, k[1], "") if k[0] else (1, 0, k[1])

        blocking, unknown = [], []
        for (numeric, cid) in sorted(groups, key=_sort_key):
            g = groups[(numeric, cid)]
            n_images, n_boxes = len(g["images"]), g["boxes"]
            if not numeric:
                # 框上存的是类别名（历史 JSON）：按名字找位置，找不到会被写成第 0 类
                if str(cid).lower() in lower_names:
                    continue
                blocking.append({
                    "class_id": str(cid), "english_code": str(cid), "want_index": None,
                    "actual_index": 0, "images": n_images, "boxes": n_boxes,
                    "reason": f"标注里的类别「{cid}」在新库字典里找不到位置，封板会被写成第 0 类"
                              f"（即「{names[0] if names else '空'}」），影响 {n_images} 张图 / {n_boxes} 个框",
                })
                continue
            idx = cid
            srcs = sorted(g["codes"]) or (
                [old_classes[idx]] if idx < len(old_classes) and old_classes[idx] else [])
            if idx >= len(names) or not names[idx]:
                blocking.append({
                    "class_id": idx, "english_code": "、".join(srcs), "want_index": None,
                    "actual_index": idx, "images": n_images, "boxes": n_boxes,
                    "reason": f"第 {idx} 类「{'、'.join(srcs) or '未知'}」超出新库字典范围"
                              f"（新库只有 {len(names)} 类），影响 {n_images} 张图 / {n_boxes} 个框",
                })
                continue
            if not srcs:
                continue  # 老数据既没英文名也没 classes：语义无从考证，不冤枉拦
            wants = {s: pos.get(self._norm_cls(s)) for s in srcs}
            shift = [w for w in wants.values() if w is not None and w != idx]
            if shift:
                blocking.append({
                    "class_id": idx, "english_code": "、".join(srcs), "want_index": shift[0],
                    "actual_index": idx, "images": n_images, "boxes": n_boxes,
                    "reason": f"类别「{'、'.join(srcs)}」在这个数据集里是第 {idx} 类，"
                              f"新库字典里排第 {shift[0]} 类；封板会原样写 {idx}，"
                              f"训练时这 {n_images} 张图的框会被当成「{names[idx]}」",
                })
            missing = [s for s, w in wants.items() if w is None]
            if missing:
                unknown.append({
                    "class_id": idx, "english_code": "、".join(missing),
                    "images": n_images, "boxes": n_boxes,
                    "reason": f"类别「{'、'.join(missing)}」在新库字典里不存在，训练时这些框会被剔除",
                })
        return blocking, unknown

    @staticmethod
    def _conflict_summary(blocking: list, unknown: list) -> str:
        """把校验结果拼成大白话（弹窗确认文案 / 后端拒绝提示都用它）"""
        lines = []
        if blocking:
            lines.append(f"有 {len(blocking)} 个类别的序号会对不上（封板后这些框会被认成别的类）：")
            for it in blocking[:3]:
                lines.append("· " + it["reason"])
            if len(blocking) > 3:
                lines.append(f"· ……另有 {len(blocking) - 3} 个类别同样对不上")
        if unknown:
            codes = "、".join(str(it.get("english_code") or it.get("class_id")) for it in unknown[:5])
            lines.append(f"提示：{codes} 在新库字典里没有，训练时这些框会被自动剔除")
        return "\n".join(lines)

    def _collect_label_triples(self, dataset_dir: Path) -> tuple:
        """扫描每图标注 JSON → ([(class_id, english_code, image_id), ...], 有框图片数)"""
        triples, imgs = [], set()
        ann_dir = dataset_dir / "annotations"
        if ann_dir.is_dir():
            for p in ann_dir.glob("*.json"):
                try:
                    data = load_json(p)
                except Exception:
                    continue
                boxes = data.get("boxes")
                if not boxes:
                    continue
                img_id = data.get("image_id") or p.stem
                imgs.add(img_id)
                for b in boxes:
                    triples.append((b.get("class_id"), b.get("english_code") or "", img_id))
        return triples, len(imgs)

    def _derive_labels_from_annotations(self, dataset_dir: Path) -> list:
        """从标注数据反推标签字典（按 class_id 升序，含中文名/描述）。

        用于「算法库标签字典为空」时封板前自愈。只取带数字 class_id 的框
        （能定位 YOLO 序号）；按序号聚合英文名出现频次取众数，中文名/描述同理。
        无法定位序号（仅存英文名的老框）不参与，避免错位。取不到任何类名返回 []。
        """
        ann_dir = dataset_dir / "annotations"
        if not ann_dir.is_dir():
            return []
        by_idx: dict[int, dict] = {}
        for p in ann_dir.glob("*.json"):
            try:
                data = load_json(p)
            except Exception:
                continue
            for b in (data.get("boxes") or []):
                cid = b.get("class_id")
                if not (isinstance(cid, int) or (isinstance(cid, str) and str(cid).isdigit())):
                    continue  # 只有英文名、没有序号的框无法定位 index，跳过
                idx = int(cid)
                rec = by_idx.setdefault(idx, {"en": {}, "zh": {}, "desc": {}})
                ec = str(b.get("english_code") or "").strip()
                zh = str(b.get("chinese_name") or "").strip()
                dc = str(b.get("chinese_desc") or "").strip()
                if ec and not ec.isdigit():  # 过滤脏值（把 id 当 code 写的 "0"）
                    rec["en"][ec] = rec["en"].get(ec, 0) + 1
                if zh:
                    rec["zh"][zh] = rec["zh"].get(zh, 0) + 1
                if dc:
                    rec["desc"][dc] = rec["desc"].get(dc, 0) + 1
        if not by_idx:
            return []
        labels = []
        for idx in sorted(by_idx):
            rec = by_idx[idx]
            en = max(rec["en"].items(), key=lambda kv: kv[1])[0] if rec["en"] else f"class_{idx}"
            zh = max(rec["zh"].items(), key=lambda kv: kv[1])[0] if rec["zh"] else ""
            desc = max(rec["desc"].items(), key=lambda kv: kv[1])[0] if rec["desc"] else ""
            labels.append({
                "index": idx,
                "english_code": en,
                "chinese_name": zh,
                "chinese_desc": desc,
                "ai_prompt_en": en,  # GroundingDINO / YOLO-World 英文检测提示词默认同英文名
            })
        return labels

    async def _ensure_labels_backfilled(self, dataset_dir: Path, meta: dict) -> bool:
        """封板前兜底（B-22）：归属算法库标签字典为空/占位时，从本数据集标注数据回填，
        避免 label_guard 把「第 N 类超出新库字典范围」误判成封板错误。

        - 仅在字典当前为空/占位的「新库未配字典」场景触发；已有字典绝不覆盖，尊重人工维护。
        - 从 annotations/*.json 的框按 class_id 反推类别（含中文名），写回 labels_dict.json
          + 算法库 model.json classes（与 init_labels_from_classes 同口径：幂等、落 shadow）。
        返回是否执行了回填。
        """
        model_id = meta.get("model_id") or ""
        if not model_id:
            return False
        # 当前解析出的 data.yaml 类别名（与封板同口径）
        names = self._resolve_seal_names(meta)
        if names and not _is_placeholder_names(names):
            return False  # 字典已就绪，无需回填
        # 字典空/占位：尝试从标注数据反推
        labels = await asyncio.to_thread(self._derive_labels_from_annotations, dataset_dir)
        if not labels:
            return False  # 标注里也取不到类名（仅老 txt / 无框），交回原流程报错提示
        from src.services.model_service import ModelService
        from src.db import shadow
        # 写入目标 = 算法库根（与 read_label_rows 回退口径一致，确保封板能读到）
        root_id = ModelService().resolve_library_root_id(model_id) or model_id
        try:
            await ModelService().update_labels_dict(root_id, labels)
        except ValueError as e:
            # 字典可能已被人工维护（与占位判定不一致的边缘情况）→ 不强行覆盖
            logger.warning(
                f"dataset {dataset_dir.name}: 封板前标签字典回填被拒（字典可能已有人维护）: {e}"
            )
            return False
        # 同步算法库 model.json 快照（与 init_labels_from_classes 同口径），并落 shadow
        try:
            model_meta_path = settings.REGISTRY_DIR / root_id / "model.json"
            model_meta = load_json(model_meta_path)
            model_meta["classes"] = [l["english_code"] for l in labels]
            model_meta["labels_auto_init"] = True
            model_meta["labels_auto_init_at"] = datetime.now().isoformat()
            model_meta["updated_at"] = model_meta["labels_auto_init_at"]
            save_json_atomic(model_meta_path, model_meta)
        except Exception as e:
            logger.warning(
                f"dataset {dataset_dir.name}: 回填后同步 model.json 失败（不影响封板）: {e}"
            )
        await shadow.sync_model(root_id)
        # 同步数据集快照，保证 _resolve_seal_names 回退路径也读到新值（封板后会再次落盘）
        meta["classes"] = [l["english_code"] for l in labels]
        logger.info(
            f"dataset {dataset_dir.name}: 封板前自动回填算法库 {root_id} 标签字典"
            f"（{len(labels)} 类，来源=标注数据）：{[l['english_code'] for l in labels]}"
        )
        return True

    def _bind_conflict_sync(self, dataset_dir: Path, meta: dict, root_id: str) -> dict:
        """挂载冲突检查（同步实现）：把数据集已有标注对到目标库字典的序号上比一遍。"""
        names = self._resolve_seal_names({"model_id": root_id, "classes": meta.get("classes") or []})
        triples, n_imgs = self._collect_label_triples(dataset_dir)
        out = {
            "dataset_id": meta.get("dataset_id") or dataset_dir.name,
            "target_library_id": root_id,
            "target_names": names,
            "annotated_images": n_imgs,
            "verifiable": bool(names and triples),
            "blocking": [], "warnings": [], "conflict": False, "summary": "",
        }
        if not names:
            out["summary"] = "目标算法库还没有标签字典，无法比对类别序号（挂载后建议先补齐字典再标注）"
            return out
        if not triples:
            return out  # 该数据集还没有任何标注框：换库不会串号
        blocking, unknown = self._label_shift_report(triples, names, meta.get("classes") or [])
        out["blocking"], out["warnings"] = blocking, unknown
        out["conflict"] = bool(blocking)
        out["summary"] = self._conflict_summary(blocking, unknown)
        return out

    async def check_bind_target(self, dataset_id: str, model_id: str) -> dict:
        """挂载前校验：数据集换绑到 model_id（算法库根记录）后，类别序号会不会错位。"""
        dataset_dir = self.datasets_dir / dataset_id
        meta_path = dataset_dir / "meta.json"
        if not await asyncio.to_thread(lambda: meta_path.exists()):
            raise ValueError(f"Dataset {dataset_id} not found")
        meta = await asyncio.to_thread(load_json, meta_path)
        return await asyncio.to_thread(self._bind_conflict_sync, dataset_dir, meta, model_id)

    def _validate_alignment_decisions(self, alignment: dict, decisions: list) -> dict:
        """校验人工确认决策，返回 {src_index(int): target_id(int|None)}。

        复用自 confirm_class_alignment 与换库拦截（B-64b 派生），两处语义一致：
        未确认的 unresolved 类必须全部给出决定，null/-1 表示忽略该类。
        """
        source = [str(c) for c in (alignment.get("source_classes") or [])]
        canonical = [str(c) for c in (alignment.get("canonical_names") or [])]
        if not canonical:
            raise ValueError("归属算法库的标签字典为空，无法确认类别映射")
        decided = {}
        for d in decisions or []:
            if not isinstance(d, dict):
                continue
            try:
                i = int(d.get("src_index"))
            except (TypeError, ValueError):
                continue
            t = d.get("target_id")
            if t is None or t == "" or t == -1:
                decided[i] = None  # 忽略该源类
                continue
            try:
                ti = int(t)
            except (TypeError, ValueError):
                raise ValueError(f"第 {i} 类的目标序号无效: {t}")
            if not (0 <= ti < len(canonical)):
                raise ValueError(f"第 {i} 类的目标序号 {ti} 超出库标签字典范围")
            decided[i] = ti
        unresolved = [int(i) for i in (alignment.get("unresolved") or [])]
        missing = [i for i in unresolved if i not in decided]
        if missing:
            names = "、".join(
                f"{source[i] if i < len(source) else i}（第 {i} 类）" for i in missing
            )
            raise ValueError(
                f"还有类别未确认：{names}。请为每个类别选择对应标签，或明确选择「忽略该类」。"
            )
        return decided

    def _remap_alignment_files(self, ds_dir: Path, align: dict, decided: dict,
                               canonical: list) -> tuple:
        """按已确认决策重写 labels/*.txt、每图 JSON、data.yaml。

        返回 (cmap, touched, dropped)。decided: {src_index(int): target_id(int|None)}。
        canonical: 落盘用的库标签字典英文名清单（上传闸门用 align.canonical_names，
        换库拦截用新库 model_class_names）。
        """
        source = [str(c) for c in (align.get("source_classes") or [])]
        cmap = {int(k): int(v) for k, v in (align.get("class_map") or {}).items()}
        for i, t in decided.items():
            if t is None:
                cmap.pop(i, None)
            else:
                cmap[i] = t
        # B-72 D1：先判定每图 JSON 与 labels/*.txt 的当前类号语义（源序 / 已迁库序 / 无法判别）。
        # cmap 的键是「源序类号」。若文件已被 prepare/旧 confirm 迁到库序，再按 cmap
        # 映射一次就是双重映射（丢框/串号，B-68 D1）。判别绝不猜：
        #   - 恒等映射（含空 cmap）：怎么映都不改类号，无需判别；
        #   - prepare 三态标记 txt_to_json.class_map=True：修复后 JSON+txt 都已迁库序；
        #   - 无标记/False（存量老集）：JSON 用源 txt 同图几何配对做一致性判别；
        #     txt 用「JSON 判定结果 + 逐图类号一致性」判别（旧版 confirm 会重写 txt）。
        #     唯一命中才认定；无法判别 → 拒绝，绝不猜着映射。
        identity = all(k == v for k, v in cmap.items())
        try:
            meta_now = load_json(ds_dir / "meta.json")
        except Exception:
            meta_now = {}
        prep_flag = (meta_now.get("txt_to_json") or {}).get("class_map")
        # 逐图收集 txt 框与 JSON 框（一次扫描，两个判别共用）
        txt_boxes, json_boxes = {}, {}
        try:
            for rec in self._collect_legacy_txt_annotations(ds_dir):
                txt_boxes[rec["image_id"]] = rec["boxes"]
        except Exception:
            txt_boxes = {}
        ann_dir = ds_dir / "annotations"
        ann_docs = {}
        if ann_dir.is_dir():
            for p in ann_dir.glob("*.json"):
                try:
                    doc = load_json(p)
                except Exception:
                    continue
                ann_docs[p] = doc
                if doc.get("boxes"):
                    json_boxes[doc.get("image_id") or p.stem] = doc["boxes"]
        # 同图逐框几何配对（曼哈顿距离 ≤2px，与 B-70 取证同口径）：
        # pairs = [(txt类号, json类号)]，只收数字类号框
        pairs = []
        for iid, tbs in txt_boxes.items():
            jbs = json_boxes.get(iid)
            if not jbs:
                continue
            used = set()
            for tb in tbs:
                tcid = tb.get("class_id")
                if tcid is None:
                    continue
                hit = None
                for j, jb in enumerate(jbs):
                    if j in used:
                        continue
                    jcid = jb.get("class_id")
                    if not (isinstance(jcid, int) or (isinstance(jcid, str) and str(jcid).isdigit())):
                        continue
                    if all(abs(float(tb.get(k, 0)) - float(jb.get(k, 0))) <= 2.0
                           for k in ("x1", "y1", "x2", "y2")):
                        hit = (j, int(jcid))
                        break
                if hit is not None:
                    used.add(hit[0])
                    pairs.append((int(tcid), hit[1]))
        json_state = self._detect_json_class_space(cmap, identity, prep_flag, pairs)
        # json_state: "identity"=无需动 JSON / "source"=按 cmap 正常迁移 /
        #             "library"=已是库序，只补类名不重映射 / "ambiguous"=拒绝
        if json_state == "ambiguous":
            raise ValueError(
                "无法可靠判断该数据集标注 JSON 当前的类别号是源序还是库序"
                "（prepare 未留下重映射标记，且与源 txt 逐框比对不唯一）。"
                "为避免二次映射丢框/串号，本次确认已中止，标注文件未做任何改动。"
                "请重新上传源包走最新 prepare 链路，或联系管理员核对标注文件后处理。"
            )
        # 1) YOLO labels：重写类号；用户选择忽略的类，其标签行直接丢弃。
        #    txt 若已迁库序（修复后 prepare 同步重写 / 旧版 confirm 已重写过），
        #    不能再按源序 cmap 重写。
        labels_dir = ds_dir / "labels"
        txt_state = self._detect_txt_class_space(cmap, identity, prep_flag, pairs)
        if labels_dir.is_dir() and txt_state == "source":
            self._remap_yolo_labels(labels_dir, cmap)
        # 2) 每图 JSON（编辑器/抽查/导出的权威源）：同步 class_id 与 english_code
        touched = dropped = 0
        for p, doc in ann_docs.items():
            boxes = doc.get("boxes") or []
            if not boxes:
                continue
            out, changed = [], False
            for b in boxes:
                cid = b.get("class_id")
                if isinstance(cid, int) or (isinstance(cid, str) and str(cid).isdigit()):
                    key = int(cid)
                else:
                    nm = str(cid or "").strip().lower()
                    key = next((i for i, s in enumerate(source)
                                if str(s).strip().lower() == nm), None)
                if json_state in ("library", "identity"):
                    # 已是库序 / 恒等映射：key 即库标签下标。只补/正类名，绝不再映射；
                    # 越界（不在库字典内）才视为脏框丢弃（正常不会发生）。
                    if key is None or not (0 <= key < len(canonical)):
                        dropped += 1
                        changed = True
                        continue
                    target = key
                else:  # source：正常一次性权威迁移
                    if key is None or key not in cmap:
                        dropped += 1
                        changed = True
                        continue
                    target = cmap[key]
                nb = dict(b)
                nb["class_id"] = target
                nb["english_code"] = canonical[target]
                for fld in ("class_name", "label", "name"):
                    if isinstance(nb.get(fld), str):
                        nb[fld] = canonical[target]
                out.append(nb)
                if nb != b:
                    changed = True
            if changed:
                doc["boxes"] = out
                save_json_atomic(p, doc)
                touched += 1
        # 3) data.yaml 的 names 收敛到库字典（类别真值）
        if (ds_dir / "data.yaml").exists():
            _save_yaml(ds_dir / "data.yaml",
                       {"nc": len(canonical), "names": list(canonical)})
        return cmap, touched, dropped

    @staticmethod
    def _detect_json_class_space(cmap: dict, identity: bool, prep_flag, pairs: list) -> str:
        """B-72：判定每图 JSON 当前类号语义。返回 identity/source/library/ambiguous。

        判别依据（按优先级）：
        1. 恒等映射（cmap 全 k==v，含空）→ identity：重映射不改变任何类号，无需判别。
        2. prepare 三态标记 txt_to_json.class_map：True=已迁库序（library）、
           False=对齐失败未迁移（source）。修复后新集的权威依据。
        3. 无标记（存量老集）：用同图几何配对出的 (txt类号, json类号) 对检验两个假设——
           H_src：json == txt（JSON 仍源序）；H_lib：json == cmap[txt]（已迁库序）。
           恰好一个假设全量成立 → 采信；都成立（cmap 在该集实际出现的类上无位移，
           两种解释结果相同）→ identity 等价安全；都不成立 / 无可比对 → ambiguous
           （拒绝，绝不猜）。
        """
        if identity:
            return "identity"
        if prep_flag is True:
            return "library"
        if prep_flag is False:
            return "source"
        if not pairs:
            return "ambiguous"
        h_src = all(j == t for t, j in pairs)
        h_lib = all(t in cmap and j == cmap[t] for t, j in pairs)
        if h_src and not h_lib:
            return "source"
        if h_lib and not h_src:
            return "library"
        if h_src and h_lib:
            return "identity"
        return "ambiguous"

    @staticmethod
    def _detect_txt_class_space(cmap: dict, identity: bool, prep_flag, pairs: list) -> str:
        """B-72：判定 labels/*.txt 当前类号语义（source=仍源序需重写 / 其它=不动）。

        - 恒等映射 → identity（重写与否结果相同）。
        - prep_flag=True（修复后 prepare 已同步重写 txt）→ library，不动。
        - 无标记/False（存量）：用 (txt类号, json类号) 配对检验两个假设——
          H_src：txt 类号全在 cmap 键域，且与 json 的关系符合「txt 源序」
                 （json==txt 两者都源序，或 json==cmap[txt] txt源序+json已库序）；
          H_lib：txt 类号全在 cmap 值域，且 txt==json（两者都已库序，
                 旧版 confirm 重写 txt 后的形态）。
          恰好一个成立 → 采信；都成立 / 都不成立 / 无可比对 → 不动 txt
          （JSON 是权威源，封板由 JSON 重新生成 txt，txt 不动不污染训练产物）。
          宁可不改，绝不猜着映射。
        """
        if identity:
            return "identity"
        if prep_flag is True:
            return "library"
        if not pairs:
            return "keep"
        keys = set(cmap.keys())
        vals = set(cmap.values())
        # 假设1：txt 与 json 同为源序（未迁移）
        h_both_src = all(t in keys and j == t for t, j in pairs)
        # 假设2：txt 源序 + json 已库序（受损前态：prepare 只迁了 JSON）
        h_split = all(t in keys and j == cmap[t] for t, j in pairs) and any(j != t for t, j in pairs)
        # 假设3：txt 与 json 同为库序（旧 confirm 重写 txt / 修复后 prepare 同步重写）
        h_both_lib = all(t in vals and j == t for t, j in pairs)
        votes = [h_both_src or h_split, h_both_lib]
        if sum(votes) == 1:
            return "source" if votes[0] else "library"
        return "keep"

    @staticmethod
    def _downgrade_alignment_if_shifted(fresh: dict) -> dict:
        """B-52：adopt 重算出的 aligned 报告，若源序与 canonical 位置不一致则降级 needs_confirm。

        为什么：class_alignment 的 aligned 只表示「每个源类都能唯一解析到库标签」，
        并不校验位置。入库把新标签追加到库尾部后，源类 0 可能解析到库 index 1
        （库头已有别的类），此时标注文件的 class_id 仍是源序、从未重映射——
        若照旧判 aligned 并落盘 class_map，封板守卫放行、显示层按库序解释，
        就把「显示错位」固化成「数据损坏」（B-50 事故 ds_20261123_111902）。
        所以只要 class_map 不是恒等映射（存在 src_index != target_id），
        就必须降级 needs_confirm，让既有 confirm/_remap_alignment_files
        权威迁移路径完成重映射后才能封板。pairs/class_map（建议值）原样保留，
        confirm 的 mapping_suggestions 与决策校验不受影响。
        仅 adopt 这一侧调用，不改 class_alignment 的通用语义（其它调用方不受影响）。
        """
        if fresh.get("status") != "aligned":
            return fresh
        cmap = fresh.get("class_map") or {}
        if all(int(k) == int(v) for k, v in cmap.items()):
            return fresh
        fresh["status"] = "needs_confirm"
        fresh["summary"] = (
            "类别已全部入库，但源类别顺序与库标签字典位置不一致，标注文件的类别号尚未重映射："
            "请先在类别对齐弹窗逐类确认映射（confirm 会重写标注文件），确认前禁止封板/训练。"
        )
        return fresh

    async def adopt_new_labels_for_alignment(self, dataset_id: str,
                                             items: Optional[list] = None) -> dict:
        """B-30 标签一键入库：对齐弹窗里把未匹配源类批量追加进归属算法库字典，
        随后刷新 canonical 快照并重算对齐，使「先入库 → 再 confirm」链路走通。

        items: [{"src_name": str, "chinese_name": str?, "chinese_desc": str?,
                 "ai_prompt_en": str?}]；不传默认全部 unresolved 源类。
        缺省约定：english_code = 源类名本身；chinese_name 缺省 = 源类名
        （源类多为中文可读名，留空反而丢信息；可被 items 显式覆盖）。

        复用 ModelService.adopt_suggested_labels（只追加、按小写去重、绝不动在用类别）；
        本方法不重写 labels/*.txt 与每图 JSON——文件重映射仍由 confirm 完成，
        职责边界与 confirm 保持一致（本方法只改库字典 + meta 对齐报告快照）。
        """
        ds_dir = self.datasets_dir / dataset_id
        mp = ds_dir / "meta.json"
        if not await asyncio.to_thread(lambda: mp.exists()):
            raise ValueError(f"数据集不存在: {dataset_id}")
        meta = await asyncio.to_thread(load_json, mp)
        align = meta.get("class_alignment") or {}
        source = [str(c) for c in (align.get("source_classes") or [])]
        unresolved = [int(i) for i in (align.get("unresolved") or [])]
        if align.get("status") == "confirmed":
            return {"ok": True, "dataset_id": dataset_id, "status": "confirmed",
                    "added": [], "skipped": [], "mapping_suggestions": [],
                    "unresolved_after": [],
                    "message": "类别映射已人工确认，无需再入库"}

        # 归属算法库解析：与 prepare/bind 同口径（meta.model_id → ModelService 换算库根）；
        # 未绑定或库记录不存在时明确报错，绝不猜一个库。
        from src.services.model_service import ModelService
        model_id = meta.get("model_id") or align.get("model_id")
        root_id = self._library_root_id_of(model_id) if model_id else None
        if not root_id:
            raise ValueError("该数据集尚未绑定算法库，请先在数据集详情绑定算法库后再一键入库")

        # 待入库清单：items 按源类名（小写）匹配 source_classes 全集——
        # 含「此前已入库、本次重算后已解析」的类，让 adopt 的 skipped 分支如实回报（幂等）。
        # 不传 items 默认全部 unresolved。
        by_name = {}
        for it in items or []:
            nm = str((it or {}).get("src_name") or "").strip()
            if nm:
                by_name.setdefault(nm.lower(), it)
        if items:
            targets = [i for i, nm in enumerate(source)
                       if nm.strip().lower() in by_name]
            if not targets:
                raise ValueError("没有可入库的源类（请检查 src_name 是否属于本数据集的源类清单）")
            # 注：items 命中的源类即使已解析（此前已入库/别名命中）也照送 adopt，
            # 由其 skipped 分支如实回报（幂等重提不静默）。
        else:
            targets = list(unresolved)
        if not targets:
            # 幂等兜底：unresolved 已空（此前已入库/已对齐）→ 不写库，只重算并返回现状
            rows = read_label_rows(root_id)
            fresh = class_alignment(source, model_id=root_id, rows=rows,
                                    canonical_names=model_class_names(root_id))
            fresh = self._downgrade_alignment_if_shifted(fresh)
            # B-57 F1：幂等分支也必须落盘降级结果，否则响应说 needs_confirm 而磁盘仍 aligned，
            # confirm 会被「无需重复确认」挡住，恢复链路死锁（B-56 F1）。
            # 与主路径同口径补 refreshed_at（不加 adopt_new_labels：本分支未入库，加了会误导）；
            # 只落 meta 对齐状态，绝不写 labels_dict.json（幂等承诺「未改动标签字典」）；
            # 不碰 meta["classes"]：源序快照是数据真值，只有 confirm 才收敛。
            fresh["refreshed_at"] = datetime.now().isoformat()
            meta["class_alignment"] = fresh
            # 仅 aligned（恒等映射）时落 class_map；needs_confirm 置 None，封板照旧被拦（与主路径一致）
            meta["class_map"] = fresh.get("class_map") if fresh.get("status") == "aligned" else None
            await asyncio.to_thread(save_json_atomic, mp, meta)
            from src.db import shadow
            await shadow.sync_dataset(dataset_id)
            return {"ok": True, "dataset_id": dataset_id, "library_root_id": root_id,
                    "added": [], "skipped": [], "status": fresh.get("status"),
                    "canonical_names": fresh.get("canonical_names") or [],
                    "mapping_suggestions": [
                        {"src_index": p["src_index"], "target_id": p["class_id"]}
                        for p in (fresh.get("pairs") or []) if p.get("class_id") is not None],
                    "unresolved_after": fresh.get("unresolved") or [],
                    "summary": fresh.get("summary"),
                    "message": "没有待入库的未匹配源类（可能已入库），未改动标签字典"}

        suggestions = []
        seen_req = set()
        for i in targets:
            nm = source[i].strip()
            key = nm.lower()
            if not nm or key in seen_req:
                continue
            seen_req.add(key)
            it = by_name.get(key) or {}
            suggestions.append({
                "english_code": nm,
                "chinese_name": str(it.get("chinese_name") or "").strip() or nm,
                "chinese_desc": str(it.get("chinese_desc") or "").strip(),
                "ai_prompt_en": str(it.get("ai_prompt_en") or "").strip(),
            })
        adopt = await ModelService().adopt_suggested_labels(root_id, suggestions)
        if adopt is None:
            raise ValueError(f"归属算法库记录不存在: {root_id}")

        # 关键：刷新 canonical 快照并重算对齐（否则 confirm 仍拿导入时旧快照 → 越界报错）。
        # rows/canonical 都取库根实时字典，与封板 _resolve_seal_names 的回退口径一致。
        rows = read_label_rows(root_id)
        canonical = model_class_names(root_id)
        fresh = class_alignment(source, model_id=root_id, rows=rows,
                                canonical_names=canonical)
        # B-52：源序与库序位置不一致（需重映射）时降级 needs_confirm，
        # 防止「已入库但未重映射」被误判 aligned 而放行封板/错位显示。
        fresh = self._downgrade_alignment_if_shifted(fresh)
        fresh["refreshed_at"] = datetime.now().isoformat()
        fresh["adopt_new_labels"] = {"added": adopt.get("added") or [],
                                     "skipped": adopt.get("skipped") or []}
        # 可直接用于 confirm 的映射建议：全部已唯一解析的源类（含原本已对齐的），
        # 前端可整表提交 confirm；仍 ambiguous/unknown 的不在其中，需人工决策。
        suggestions_map = [
            {"src_index": p["src_index"], "target_id": p["class_id"]}
            for p in (fresh.get("pairs") or []) if p.get("class_id") is not None
        ]
        meta["class_alignment"] = fresh
        # meta.class_map 维持原口径：仅 aligned 时落盘（needs_confirm 仍为 None，封板照旧被拦）
        meta["class_map"] = fresh.get("class_map") if fresh.get("status") == "aligned" else None
        await asyncio.to_thread(save_json_atomic, mp, meta)
        from src.db import shadow
        await shadow.sync_dataset(dataset_id)
        return {
            "ok": True, "dataset_id": dataset_id, "library_root_id": root_id,
            "added": adopt.get("added") or [], "skipped": adopt.get("skipped") or [],
            "status": fresh.get("status"),
            "canonical_names": fresh.get("canonical_names") or [],
            "mapping_suggestions": suggestions_map,
            "unresolved_after": fresh.get("unresolved") or [],
            "summary": fresh.get("summary"),
        }

    def confirm_class_alignment(self, dataset_id: str, decisions: list) -> dict:
        """人工确认导入类别映射（B-64 导入闸门）。

        decisions: [{"src_index": int, "target_id": int | null}, ...]
          target_id = 库标签字典下标；null / -1 表示忽略该源类（相关框会被丢弃）。
        所有 unresolved 的源类都必须给出决定，否则拒绝，绝不替用户猜。
        确认后同步重写 labels/*.txt、每图 JSON、data.yaml 与 meta，
        并把报告置为 confirmed —— 之后封板/训练/展示只消费这张落盘的映射表。
        """
        ds_dir = self.datasets_dir / dataset_id
        mp = ds_dir / "meta.json"
        if not mp.exists():
            raise ValueError(f"数据集不存在: {dataset_id}")
        meta = load_json(mp)
        align = meta.get("class_alignment") or {}
        status = align.get("status")
        if status in ("aligned", "confirmed"):
            return {"ok": True, "dataset_id": dataset_id, "status": status,
                    "message": "类别已对齐，无需重复确认"}
        if status == "no_model" or not align:
            raise ValueError("该数据集没有可确认的类别对齐报告（尚未准备，或归属库字典为空）")

        decided = self._validate_alignment_decisions(align, decisions)
        canonical = [str(c) for c in (align.get("canonical_names") or [])]
        cmap, touched, dropped = self._remap_alignment_files(ds_dir, align, decided, canonical)
        # B-72：确认完成后 JSON/txt/yaml 已统一为库序，落权威标记，
        # 后续换库等路径再进 _remap_alignment_files 时据此跳过二次映射。
        meta.setdefault("txt_to_json", {})["class_map"] = True

        # 4) 报告与 meta 落盘
        for pair in align.get("pairs") or []:
            i = pair.get("src_index")
            if i in decided:
                t = decided[i]
                pair["class_id"] = t
                pair["canonical"] = canonical[t] if t is not None else None
                pair["status"] = "confirmed_ignored" if t is None else "confirmed"
                pair["candidates"] = [t] if t is not None else []
        align.update({
            "status": "confirmed",
            "class_map": {str(k): v for k, v in cmap.items()},
            "unresolved": [],
            "confirmed_at": datetime.now().isoformat(),
            "decisions": {str(k): v for k, v in decided.items()},
            "summary": f"类别映射已人工确认：{len(cmap)} 个类别对齐到本库标签字典"
                       + (f"，{dropped} 个框按「忽略该类」丢弃" if dropped else ""),
        })
        meta["class_alignment"] = align
        meta["class_map"] = align["class_map"]
        meta["classes"] = list(canonical)
        save_json_atomic(mp, meta)
        return {
            "ok": True, "dataset_id": dataset_id, "status": "confirmed",
            "class_map": align["class_map"], "canonical_names": canonical,
            "json_files_updated": touched, "boxes_dropped": dropped,
            "summary": align["summary"],
        }

    async def heal_seal_after_alignment(self, dataset_id: str) -> dict:
        """确认类别映射后自愈封板产物。

        场景：数据集曾被 force 封板，但封板那一刻类别还是 needs_confirm，
        label_guard 拒绝生成产物 → 只打了 sealed 标、写了 seal_skipped_reason。
        用户随后到上传页确认映射，此前 confirm_class_alignment 只重写标签文件，
        不会回头补 train/val/test，于是永久卡在「封板中止，需先处理」，且普通封板
        因 stage=sealed 幂等直接返回，无法补救。

        本方法在映射确认成功后调用：若数据集处于 sealed 且产物缺失（或仍带中止标记），
        复用 _backfill_seal_artifacts 补生成划分/txt/data.yaml 并清掉中止标记。
        产物已齐全且无中止标记时不动，保证幂等。
        """
        ds_dir = self.datasets_dir / dataset_id
        mp = ds_dir / "meta.json"
        if not await asyncio.to_thread(lambda: mp.exists()):
            return {"healed": False, "reason": "dataset_not_found"}
        meta = await asyncio.to_thread(load_json, mp)
        # 分类数据集闸门：自愈通道会重新生成 train/val/test 划分与 YOLO txt，classify 不能走。
        # 判断依据：分类封板本身是确定性硬链接划分（一次性、可复现），没有"产物生成到一半"
        # 这种需要自愈的中间态；而 _backfill_seal_artifacts 只认 annotations/*.json 与
        # labels/*.txt（分类两者皆无，必然 ValueError），并在成功时重建 images/{split}
        # 与 labels/{split} —— 对分类只会把已划好的 train/val 冲掉。故继续拦，属兜底机制不扩到分类。
        require_not_classify(ds_dir, "seal_backfill", meta)
        if meta.get("stage") != STAGE_SEALED:
            return {"healed": False, "reason": "not_sealed"}

        has_artifacts = ((ds_dir / "data.yaml").exists()
                         and (ds_dir / "labels" / "train").is_dir()
                         and (ds_dir / "images" / "train").is_dir())
        has_skip = bool(meta.get("seal_skipped_reason"))
        if has_artifacts and not has_skip:
            return {"healed": False, "reason": "artifacts_complete"}

        if has_artifacts and has_skip:
            # 产物已齐全（曾手动补过/后续流程补过），只清残留中止标记，不重建：
            # 大几千张图重建划分很贵，且 SealDataset 幂等分支也是只清标记。
            meta.pop("seal_skipped_reason", None)
            try:
                split = meta.get("sealed_split") or {}
                nm = split.get("names") or []
                if nm:
                    meta["classes"] = list(nm)
                boxes = int(sum(((split.get("class_stats") or {}).get("boxes_by_class") or {}).values()) or 0)
                if boxes:
                    meta["label_count"] = boxes
                    meta["has_labels"] = True
            except Exception:
                pass
            await asyncio.to_thread(save_json_atomic, mp, meta)
            from src.db import shadow
            await shadow.sync_dataset(dataset_id)
            return {"healed": True, "reason": "flag_cleared"}

        _ensure_stage_fields(meta)
        meta = await self._backfill_seal_artifacts(ds_dir, mp, meta)
        err = meta.get("seal_artifacts_error")
        if err:
            return {"healed": False, "reason": "backfill_failed", "error": err}
        return {"healed": True, "reason": "artifacts_backfilled",
                "split_counts": meta.get("split_counts")}

    def _build_training_artifacts(self, dataset_dir: Path, meta: dict, split_ratio: dict,
                                  out_dir: Path = None, label_guard: bool = False) -> dict:
        """封板一次性产出：划分 train/val/test + 每图 JSON → YOLO txt + 生成 data.yaml（数据链路阶段E）

        标注数据源：dataset_dir/annotations/{image_id}.json（像素坐标框）
        图片源：dataset_dir/images/ 平铺目录
        out_dir：产物输出目录（缺省 = dataset_dir 原地）。数据血缘方案 A 下每个封板
        版本输出到数据集下 sealed/v{N}/ 只读快照，旧版本不被覆盖、版本号逐次递增。
        label_guard：True 时封板前校验「标注序号 vs 目标字典序号」，对不上直接拒绝
        （只在手动封板链路开启；自动灌桶封板是后台定时流程，拦住会静默中断灌桶，故不启用）。
        data.yaml 类别名：模型标签字典英文码（缺省回退 meta.classes）
        返回 {total, counts, ratios, nc, names}；无已标注图片时抛 ValueError。
        """
        out_dir = out_dir or dataset_dir
        ann_dir = dataset_dir / "annotations"
        src_images_dir = dataset_dir / "images"
        images_dir = out_dir / "images"
        labels_dir = out_dir / "labels"

        # 1) 收集已标注图片（每图 JSON 中有框），并统计样本类型分布
        annotated = []
        sample_stats = {"normal": 0, "hard": 0, "background": 0}
        # 图片索引（标准结构 nested train/val/test 或平铺均可）
        img_index = {}
        if src_images_dir.exists():
            for s in ("train", "val", "test"):
                d = src_images_dir / s
                if d.is_dir():
                    for f in d.iterdir():
                        if f.is_file() and f.suffix.lower() in IMG_SUFFIX:
                            img_index.setdefault(f.stem, f)
            if src_images_dir.is_dir():
                for f in src_images_dir.iterdir():
                    if f.is_file() and f.suffix.lower() in IMG_SUFFIX:
                        img_index.setdefault(f.stem, f)
        if ann_dir.exists():
            for p in ann_dir.glob("*.json"):
                try:
                    data = load_json(p)
                except Exception:
                    continue
                # 读取兜底：分割框只存轮廓点，需要矩形的下游由外接框现算
                boxes = boxes_with_bbox(data.get("boxes"))
                img_id = data.get("image_id", p.stem)
                img_abs = img_index.get(img_id)
                if img_abs is None:
                    continue
                if not boxes:
                    # 空白标注（无框）也收集，作为独立分层参与划分
                    annotated.append({
                        "image_id": img_id,
                        "img_abs": img_abs,
                        "width": data.get("width") or 1,
                        "height": data.get("height") or 1,
                        "boxes": [],
                    })
                    continue
                s_type = data.get("sample_type")
                if s_type in sample_stats:
                    sample_stats[s_type] += 1
                annotated.append({
                    "image_id": img_id,
                    "img_abs": img_abs,
                    "width": data.get("width") or 1,
                    "height": data.get("height") or 1,
                    "boxes": boxes,
                })
        # 每图 JSON 为空时，回退到旧数据 images/ + labels/ txt 流程
        if not annotated:
            annotated = self._collect_legacy_txt_annotations(dataset_dir)
        if not annotated:
            raise ValueError("没有已标注的图片可封板（annotations/*.json 与 labels/*.txt 均为空）")

        # 未标注图片（images/ 中存在、但没有任何标注文件）→ 作为背景负样本一并纳入封板。
        # 仅当已存在至少一张已标注图时才纳入，避免「整批完全没标」被误当成可封板的纯负样本集；
        # 它们会被写进 images/{split} 并配 0 字节标签文件，训练时充当负样本（降低误检）。
        _ann_paths = {str(r.get("img_abs")) for r in annotated}
        _added_neg = 0
        for _stem, _f in img_index.items():
            if str(_f) in _ann_paths:
                continue
            annotated.append({
                "image_id": _stem,
                "img_abs": _f,
                "width": 1,
                "height": 1,
                "boxes": [],
            })
            _added_neg += 1
        if _added_neg:
            logger.info(
                f"dataset {dataset_dir.name} 纳入 {_added_neg} 张未标注图作为背景负样本"
            )
        if not any(rec.get("boxes") for rec in annotated):
            # 全是空白标注（人工确认无目标 / AI 困难样本）：照样产出划分与 0 字节 txt，
            # 这类背景负样本集有训练价值，封板不该因为"一个框都没有"而空转（#3）。
            logger.warning(
                f"dataset {dataset_dir.name} 标注全部无框：封板产物只含背景样本（0 字节标签文件）"
            )

        # data.yaml 类别名（英文码）提前确定：分层统计与 txt 的 class 索引都依赖它
        names = self._resolve_seal_names(meta)
        _cls_idx = {str(nm).lower(): i for i, nm in enumerate(names)}

        # 封板兜底校验：txt 里的类别号直接沿用标注 JSON 的 class_id（标注当时的顺序写死的），
        # 若该数据集被换挂到「有同名类别但序号不同」的算法库，这里不拦就会静默串号。
        if label_guard:
            # B-64 导入闸门：类别没确认就封板，等于把「系统替你猜」写进训练数据。
            # 这里明确拒绝，并把待确认的类名和库内可选标签一并返回，方便前端引导。
            _align = meta.get("class_alignment") or {}
            if _align.get("status") == "needs_confirm":
                _todo = [
                    f"{p.get('src_name')}（第 {p.get('src_index')} 类）"
                    for p in (_align.get("pairs") or [])
                    if p.get("class_id") is None
                ]
                raise ValueError(
                    "封板中止：数据集类别尚未与归属算法库的标签字典对齐，"
                    "直接封板会把框标成错误的类。\n"
                    f"待确认：{'、'.join(_todo[:8]) or '见类别对齐报告'}"
                    f"{'…' if len(_todo) > 8 else ''}\n"
                    f"库内标签：{_align.get('canonical_names') or []}\n"
                    "请到「上传数据集」页打开该数据集详情，确认每个类别的对应关系后再封板。"
                )
            _triples = [
                (b.get("class_id"), b.get("english_code") or "", rec["image_id"])
                for rec in annotated for b in (rec.get("boxes") or [])
            ]
            _blocking, _unknown = self._label_shift_report(_triples, names, meta.get("classes") or [])
            if _blocking:
                raise ValueError(
                    "封板中止：下列类别的序号与归属算法库的标签字典对不上，"
                    "直接封板会把框标成别的类。\n"
                    + self._conflict_summary(_blocking, _unknown)
                    + "\n请先到该算法库里把类别顺序调成和上面一致（或改挂到顺序一致的算法库）再重试。"
                )

        def _norm_cid(cid):
            """框 class_id → 标准类别名（数字索引按 names 解析，英文名回退索引）"""
            if isinstance(cid, int) or (isinstance(cid, str) and cid.isdigit()):
                i = int(cid)
                return names[i] if 0 <= i < len(names) else str(i)
            s = str(cid).lower()
            return names[_cls_idx[s]] if s in _cls_idx else str(cid)

        # 2) 划分（确定性打乱，保证可复现）：先统计每类框数与空白图数，
        #    再按"类别组合"分层，每层各自按 ratio（默认 7:1.5:1.5）切分，
        #    保证 train/val/test 中各类别占比接近。样本 ≤2 的稀缺层全进 train。
        tr = float(split_ratio.get("train", 0.7))
        vr = float(split_ratio.get("val", 0.15))
        te = float(split_ratio.get("test", 0.15))
        total = tr + vr + te
        if total <= 0:
            tr, vr, te = 0.7, 0.15, 0.15
        else:
            tr, vr, te = tr / total, vr / total, te / total
        random.Random(42).shuffle(annotated)
        n = len(annotated)
        class_box_stats = {}
        blank_images = 0
        strata = {}
        for rec in annotated:
            names_in_img = sorted({_norm_cid(b["class_id"]) for b in rec["boxes"]})
            for nm in names_in_img:
                cnt = sum(1 for b in rec["boxes"] if _norm_cid(b["class_id"]) == nm)
                class_box_stats[nm] = class_box_stats.get(nm, 0) + cnt
            key = "+".join(names_in_img) if names_in_img else "__blank__"
            if not names_in_img:
                blank_images += 1
            strata.setdefault(key, []).append(rec)
        splits = {"train": [], "val": [], "test": []}
        for key in sorted(strata):
            recs = strata[key]
            m = len(recs)
            if m <= 2:
                splits["train"].extend(recs)
                continue
            a = int(round(m * tr))
            b = int(round(m * vr))
            if a + b > m:
                a = m - b
            splits["train"].extend(recs[:a])
            splits["val"].extend(recs[a:a + b])
            splits["test"].extend(recs[a + b:])

        # 3) 清空旧划分产物并重建 images/{split} + labels/{split}（输出到 out_dir）
        #    注意：标准结构下 images/train 等目录就是源图，重建会误删 → 先复制源图到 staging 过场
        staging = out_dir / ".seal_staging"
        shutil.rmtree(staging, ignore_errors=True)
        staging.mkdir(parents=True, exist_ok=True)
        for rec in annotated:
            shutil.copy2(rec["img_abs"], staging / f"{rec['image_id']}{rec['img_abs'].suffix.lower() or '.jpg'}")
        for d in ["train", "val", "test"]:
            for base in (images_dir, labels_dir):
                dd = base / d
                if dd.exists():
                    shutil.rmtree(dd, ignore_errors=True)
                dd.mkdir(parents=True, exist_ok=True)

        counts = {}
        # 数据集声明的任务类型：obb 时所有行统一写 9 列四角点（水平框=0° 特例）
        ds_task = dataset_task(dataset_dir)
        # 分割/检测行数统计：用于判断本次封板产物是不是分割数据集
        seg_lines = 0
        rect_lines = 0
        obb_lines = 0
        split_class_stats = {s: {"images": 0, "boxes": {}} for s in ("train", "val", "test")}
        for split, recs in splits.items():
            counts[split] = 0
            for rec in recs:
                ext = rec["img_abs"].suffix.lower() or ".jpg"
                shutil.copy2(staging / f"{rec['image_id']}{ext}", images_dir / split / f"{rec['image_id']}{ext}")
                w = rec["width"] or 1
                h = rec["height"] or 1
                lines = []
                # 有轮廓的框写分割行（只写顶点，不带框前缀），无轮廓的写检测行；
                # 同一文件混有分割行时，无轮廓的框退化成 4 角点分割行
                box_polys = [clean_polygon(b.get("polygon")) for b in rec["boxes"]]
                any_poly = any(box_polys)
                for b, poly in zip(rec["boxes"], box_polys):
                    if poly:
                        x1, y1, x2, y2 = polygon_to_bbox(poly)
                    else:
                        x1, y1, x2, y2 = float(b["x1"]), float(b["y1"]), float(b["x2"]), float(b["y2"])
                    cid = b["class_id"]
                    if isinstance(cid, int) or (isinstance(cid, str) and cid.isdigit()):
                        cls_id = int(cid)  # 旧数据数字索引直接使用
                    else:
                        cls_id = _cls_idx.get(str(cid).lower(), 0)  # JSON 英文名 → YOLO 索引
                    lines.append(yolo_label_line(cls_id, (x1, y1, x2, y2), poly, w, h,
                                                 rect_as_poly=any_poly,
                                                 obb=b.get("obb"), task=ds_task))
                    if ds_task == "obb":
                        obb_lines += 1
                    elif poly:
                        seg_lines += 1
                    else:
                        rect_lines += 1
                (labels_dir / split / f"{rec['image_id']}.txt").write_text(
                    "\n".join(lines), encoding="utf-8"
                )
                counts[split] += 1
                scs = split_class_stats[split]
                scs["images"] += 1
                for b in rec["boxes"]:
                    nm = _norm_cid(b["class_id"])
                    scs["boxes"][nm] = scs["boxes"].get(nm, 0) + 1

        # 4) 生成 data.yaml（names 用模型标签字典英文码，缺省回退 meta.classes；已在导出前确定）
        # B-09 治本：不写 path 键。ultralytics 缺 path 时自动回退到 yaml 所在目录
        # （check_det_dataset: Path(data["yaml_file"]).parent），train/val 保持相对路径，
        # 数据集改名/迁移/换机器后训练不再因 stale 绝对路径报 images not found。
        # （写 "." 不行——相对路径按训练进程 cwd 解析，不是按 yaml 所在目录）
        yaml_data = {
            "train": "images/train",
            "val": "images/val",
            "nc": len(names),
            "names": names,
        }
        # 任务类型：数据集声明 obb → obb（行已全部写成 9 列四角点）；
        # 否则只要有一条分割轮廓就标 segment（ultralytics 按行内列数自适应，纯检测行仍当检测框学）
        yaml_data["task"] = "obb" if ds_task == "obb" else ("segment" if seg_lines > 0 else "detect")
        if counts["test"] > 0:
            yaml_data["test"] = "images/test"
        _save_yaml(out_dir / "data.yaml", yaml_data)

        # 5) 校验最终 txt 产物（2.1 第一级），结果并入封板结果
        try:
            label_validation = self._validate_labels(labels_dir, len(names))
        except Exception:
            label_validation = None

        # 清掉源图过场目录（图片已复制到划分产物）
        shutil.rmtree(staging, ignore_errors=True)

        logger.info(
            f"seal artifacts: total={n} splits={counts} nc={len(names)} "
            f"class_boxes={class_box_stats} blank={blank_images} "
            f"task={yaml_data['task']} seg_lines={seg_lines} rect_lines={rect_lines} obb_lines={obb_lines}"
        )
        return {
            "total": n,
            "counts": counts,
            "class_stats": {"boxes_by_class": class_box_stats, "blank_images": blank_images},
            "split_class_stats": split_class_stats,
            "ratios": {"train": round(tr, 3), "val": round(vr, 3), "test": round(te, 3)},
            "nc": len(names),
            "names": names,
            "label_validation": label_validation,
            "sample_type_stats": sample_stats,
            # 分割标注情况：has_segment=本批产物里是否有轮廓；mixed=分割与纯框共存
            "task": yaml_data["task"],
            "has_segment": seg_lines > 0,
            "segment_boxes": seg_lines,
            "rect_boxes": rect_lines,
            "obb_boxes": obb_lines,
            "mixed": seg_lines > 0 and rect_lines > 0,
        }

    def _list_cache_signature(self) -> tuple:
        """聚合磁盘关键文件的 (路径, mtime_ns, size) 作为缓存签名。

        覆盖：各数据集 meta.json / 根目录 data.yaml、各模型 labels_dict.json、
        桶账本。任一文件增删改 → 签名变化 → 缓存失效。
        不覆盖：训练子进程绕过 meta 的极端情况——由下方 TTL 兜底（最多陈旧 2s）。
        """
        import hashlib

        def _fp(p: Path):
            try:
                st = p.stat()
                return f"{p.name}|{st.st_mtime_ns}|{st.st_size}"
            except OSError:
                return "-"

        parts = []
        try:
            for d in sorted(self.datasets_dir.iterdir()):
                if not d.is_dir() or d.name.startswith("_") or "__deleting" in d.name:
                    continue
                parts.append(d.name)
                parts.append(_fp(d / "meta.json"))
                parts.append(_fp(d / "data.yaml"))
                # 标注目录指纹（文件数 + 最新 mtime）：annotated_count 由这里数出来，
                # 但旧签名只看 meta/data.yaml，加/删标注 JSON 不会失效 → 计数陈旧。
                # 用 scandir 单遍取 entry.stat（Windows 下目录项自带元数据，近乎免费），
                # 不逐文件 rglob，避免把上千标注文件 stat 一遍拖慢热路径。
                ann = d / "annotations"
                try:
                    n, mx = 0, 0
                    with os.scandir(ann) as it:
                        for e in it:
                            if e.name.endswith(".json"):
                                n += 1
                                st = e.stat()
                                if st.st_mtime_ns > mx:
                                    mx = st.st_mtime_ns
                    parts.append(f"ann|{n}|{mx}")
                except OSError:
                    parts.append("ann|-")
        except OSError:
            pass
        try:
            if settings.REGISTRY_DIR.exists():
                for m in sorted(settings.REGISTRY_DIR.iterdir()):
                    if m.is_dir():
                        parts.append(_fp(m / "labels_dict.json"))
        except OSError:
            pass
        parts.append(_fp(Path(settings.DATA_DIR) / "buckets.json"))
        return hashlib.sha1("|".join(parts).encode("utf-8")).hexdigest()

    # ---------- B-44 测试集（held-out，不参与灌桶/训练/封板兜底） ----------
    async def set_as_test_set(self, dataset_id: str, force: bool = False) -> dict:
        """把一个已标注完成的数据集封板为「该算法库的独立测试集」。

        - 校验：归属算法库 / 已标注 / 标签字典一致（label_guard）/ 与同库训练图无 md5 泄漏
        - 封板产物：images/test + labels/test + data.yaml（仅 test 键）
        - 写 meta.role=test + 库根指针 test_dataset_id
        """
        def _seal_sync():
            ds_dir = self.datasets_dir / dataset_id
            meta_path = ds_dir / "meta.json"
            if not meta_path.exists():
                raise ValueError(f"数据集不存在: {dataset_id}")
            meta = load_json(meta_path)
            # 分类数据集闸门：泄漏检查（会读全库图片算 md5）、划分产物、删 train/val
            # 目录、改 data.yaml 之前就拦下，classify 目录一个字节都不动。
            require_not_classify(ds_dir, "set_as_test_set", meta)
            library_root_id = meta.get("library_root_id") or meta.get("model_id")
            if not library_root_id:
                raise ValueError("数据集未归属任何算法库，无法设为测试集")
            # 泄漏检查：与同库训练集图片 md5 交集
            leak = self._test_set_leak_check(dataset_id, library_root_id)
            # 注意键名是 overlap_md5（B-49 曾误写 leak["overlap"] → KeyError → 500 'overlap'，泄漏检查从未生效）
            if leak["overlap_md5"] and not force:
                raise ValueError(
                    f"泄漏风险：测试集与同库训练集存在 {leak['overlap_md5']} 张相同图片（md5 一致）。"
                    "测试集必须在训练/选权重全程未见过，请更换数据集或 force 强制放行（写审计）。"
                )
            # 封板为 test split（复用既有封板产物，train/val 比例置 0 → 全部归入 test）
            result = self._build_training_artifacts(
                ds_dir, meta, split_ratio={"train": 0.0, "val": 0.0, "test": 1.0},
                label_guard=True,
            )
            # 清理空 train/val 目录，data.yaml 只保留 test 键
            for _d in ("train", "val"):
                for _base in (ds_dir / "images", ds_dir / "labels"):
                    _dd = _base / _d
                    if _dd.exists():
                        shutil.rmtree(_dd, ignore_errors=True)
            self._write_test_data_yaml(ds_dir, result["names"], result.get("task", "detect"))
            meta["role"] = "test"
            meta["test_sealed_version"] = (meta.get("test_sealed_version") or 0) + 1
            meta["test_sealed_at"] = time.time()
            meta["test_image_count"] = result["counts"].get("test", 0)
            meta["test_names"] = result["names"]
            meta["leakage_check"] = leak
            save_json_atomic(meta_path, meta)
            self._set_library_test_set(library_root_id, dataset_id)
            return {
                "dataset_id": dataset_id,
                "sealed_version": meta["test_sealed_version"],
                "names": result["names"],
                "image_count": meta["test_image_count"],
                "leakage": leak,
            }
        return await asyncio.to_thread(_seal_sync)

    async def reseal_test_set(self, dataset_id: str) -> dict:
        """测试集动态增删图片后，重新封板（版本号 +1，旧模型指标标 stale）。"""
        def _r():
            ds_dir = self.datasets_dir / dataset_id
            meta_path = ds_dir / "meta.json"
            meta = load_json(meta_path)
            # 分类数据集闸门：重封板同样要重建 images/test + labels/test
            require_not_classify(ds_dir, "reseal_test_set", meta)
            if meta.get("role") != "test":
                raise ValueError("该数据集不是测试集，无法重新封板")
            library_root_id = meta.get("library_root_id") or meta.get("model_id")
            result = self._build_training_artifacts(
                ds_dir, meta, split_ratio={"train": 0.0, "val": 0.0, "test": 1.0},
                label_guard=True,
            )
            for _d in ("train", "val"):
                for _base in (ds_dir / "images", ds_dir / "labels"):
                    _dd = _base / _d
                    if _dd.exists():
                        shutil.rmtree(_dd, ignore_errors=True)
            self._write_test_data_yaml(ds_dir, result["names"], result.get("task", "detect"))
            meta["test_sealed_version"] = (meta.get("test_sealed_version") or 0) + 1
            meta["test_sealed_at"] = time.time()
            meta["test_image_count"] = result["counts"].get("test", 0)
            meta["test_names"] = result["names"]
            save_json_atomic(meta_path, meta)
            self._stale_library_test_evals(library_root_id, meta["test_sealed_version"])
            return {"dataset_id": dataset_id, "sealed_version": meta["test_sealed_version"]}
        return await asyncio.to_thread(_r)

    def _write_test_data_yaml(self, dataset_dir: Path, names: list, task: str):
        yaml_data = {"test": "images/test", "nc": len(names), "names": names,
                     "task": task or "detect"}
        _save_yaml(dataset_dir / "data.yaml", yaml_data)

    def _file_md5(self, p: Path) -> str:
        h = hashlib.md5()
        with open(p, "rb") as f:
            for _chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(_chunk)
        return h.hexdigest()

    def _test_set_leak_check(self, dataset_id: str, library_root_id: str) -> dict:
        """测试集与同库训练集图片 md5 交集（泄漏检查）。返回 overlap 数量。"""
        test_md5 = set()
        test_dir = self.datasets_dir / dataset_id / "images"
        for f in test_dir.rglob("*"):
            if f.is_file() and f.suffix.lower() in IMG_SUFFIX:
                test_md5.add(self._file_md5(f))
        train_md5 = set()
        if self.datasets_dir.exists():
            for ds in self.datasets_dir.iterdir():
                if not ds.is_dir() or ds.name == dataset_id:
                    continue
                mp = ds / "meta.json"
                if not mp.exists():
                    continue
                try:
                    m = load_json(mp)
                except Exception:
                    continue
                if m.get("role") == "test":
                    continue
                if (m.get("library_root_id") or m.get("model_id")) != library_root_id:
                    continue
                for f in (ds / "images").rglob("*"):
                    if f.is_file() and f.suffix.lower() in IMG_SUFFIX:
                        train_md5.add(self._file_md5(f))
        overlap = len(test_md5 & train_md5)
        return {"checked_at": time.time(), "overlap_md5": overlap,
                "verdict": "clean" if overlap == 0 else "overlap",
                "test_images": len(test_md5)}

    def _set_library_test_set(self, library_root_id: str, dataset_id: str):
        root_path = settings.REGISTRY_DIR / library_root_id / "model.json"
        if not root_path.exists():
            return
        root = load_json(root_path)
        history = root.get("test_dataset_history") or []
        old = root.get("test_dataset_id")
        if old and old != dataset_id and old not in history:
            history.append(old)
        root["test_dataset_id"] = dataset_id
        root["test_dataset_history"] = history
        save_json_atomic(root_path, root)

    def _stale_library_test_evals(self, library_root_id: str, new_version: int):
        """测试集换版后，把同库已评测模型的 test_eval 标 stale（不自动重跑）。"""
        if not settings.REGISTRY_DIR.exists():
            return
        for d in settings.REGISTRY_DIR.iterdir():
            if not d.is_dir():
                continue
            mf = d / "model.json"
            if not mf.exists():
                continue
            try:
                meta = load_json(mf)
            except Exception:
                continue
            te = meta.get("test_eval") or {}
            if te.get("status") in ("done", "failed") and te.get("dataset_id"):
                rid = resolve_library_root_id(d.name) or d.name
                if rid == library_root_id:
                    te["status"] = "stale"
                    te["stale_reason"] = "test_set_version_changed"
                    te["current_sealed_version"] = new_version
                    save_json_atomic(mf, meta)

    async def list_datasets(self):
        """列出所有数据集（带签名缓存：磁盘无变化时直接返回上次结果，秒出）"""
        # 缓存命中：签名（关键文件 mtime/size 聚合）未变且未过 TTL → 直接返回，
        # 跳过全量扫描/rglob/shadow 自愈（这些合计 100~1800ms）。
        # TTL 从 2s 拉长到 60s：正确性主要靠签名（任一关键文件增删改即失效），
        # TTL 只是「训练子进程绕过 meta」等极端情况的兜底上限。旧 2s 让用户正常
        # 打开间隔（>2s）每次都过期重扫，是「每次打开都转圈」的另一半主因。
        _TTL = 60.0
        sig = await asyncio.to_thread(self._list_cache_signature)
        now = time.time()
        with _LIST_CACHE_LOCK:
            if (_LIST_CACHE["sig"] == sig and _LIST_CACHE["result"] is not None
                    and now - _LIST_CACHE["ts"] < _TTL):
                return _LIST_CACHE["result"]

        def _list_datasets_sync():
            datasets = []
            if not self.datasets_dir.exists():
                return datasets
            for dataset_dir in self.datasets_dir.iterdir():
                # 跳过「内部/备份」目录（_ 前缀，如 _archived_*）与「标记删除」的目录
                if (
                    dataset_dir.is_dir()
                    and not dataset_dir.name.startswith("_")
                    and "__deleting" not in dataset_dir.name
                ):
                    meta_path = dataset_dir / "meta.json"
                    if meta_path.exists():
                        try:
                            meta = load_json(meta_path)
                            # B-44：测试集不出现在常规数据集网格（独立 Tab 展示）
                            if meta.get("role") == "test":
                                continue
                            # 占位类别名回填为真实名（修复历史遗留的 class_N 占位）
                            # 分类数据集跳过：类别真值就是文件夹名（meta.classes），
                            # 库字典合并会往尾部追加检测标签，把类别列表显示错
                            _is_classify_row = (
                                str(meta.get("task") or "").strip().lower() == "classify"
                            )
                            if not _is_classify_row:
                                real_classes = self._resolve_real_classes(dataset_dir, meta)
                                if real_classes != meta.get("classes"):
                                    meta["classes"] = real_classes
                            # 状态机字段回填（兼容旧数据）
                            _ensure_stage_fields(meta)
                            # 标记是否为标注导出的数据集（是否有可用的训练标签）
                            meta["annotated"] = (
                                meta.get("stage") == STAGE_SEALED
                                or self._is_annotated_exported(
                                    dataset_dir, meta.get("version", "v1")
                                )
                            )
                            # P2-2：暴露实际标注文件数（与 approve_review 判据同源），供前端审核按钮校验
                            meta["annotated_count"] = self._count_annotated_files(
                                dataset_dir
                            )
                            # 任务类型统一暴露（存量 meta 无 task 时按 data.yaml 兜底，缺省 detect）：
                            # 标注页工具条显隐、训练页提示都按这个字段走
                            if str(meta.get("task") or "").strip().lower() not in ("detect", "segment", "obb", "classify"):
                                meta["task"] = dataset_task(dataset_dir)
                            datasets.append(meta)
                        except Exception:
                            continue
                    else:
                        # 标准 YOLO 结构数据集：根目录 data.yaml + images/{train,val,test} + labels（无平台 meta.json），
                        # 直接识别为可训练的封板数据集
                        root_yaml = dataset_dir / "data.yaml"
                        if root_yaml.exists():
                            try:
                                cfg = yaml.safe_load(
                                    root_yaml.read_text(encoding="utf-8")
                                ) or {}
                            except Exception:
                                cfg = {}
                            names = cfg.get("names") or []
                            if isinstance(names, dict):
                                names = [
                                    names[k]
                                    for k in sorted(names, key=lambda x: int(x))
                                ]
                            counts = {}
                            for split in ("train", "val", "test"):
                                p = dataset_dir / "images" / split
                                if not p.is_dir():
                                    counts[split] = 0
                                    continue
                                # 用 scandir 计数而非 listdir+is_file：
                                # Windows 下含数千文件的目录逐文件 stat 极慢（实测 ~140 倍差距）
                                counts[split] = sum(1 for e in os.scandir(p) if e.is_file())
                            stats = {k: v for k, v in counts.items() if v}
                            meta = {
                                "dataset_id": dataset_dir.name,
                                "display_name": dataset_dir.name,
                                "filename": dataset_dir.name,
                                "size": _dir_size(dataset_dir),
                                "uploaded_at": "",
                                "status": "prepared",
                                "stage": STAGE_SEALED,
                                "training_status": "incomplete",
                                "version": "v1",
                                "image_count": sum(counts.values()),
                                "label_count": sum(counts.values()),
                                "has_labels": True,
                                "classes": names,
                                "annotated": True,
                                "standard_yolo": True,
                                "split_counts": stats,
                                "task": str(cfg.get("task") or "detect").strip().lower()
                                        if str(cfg.get("task") or "").strip().lower() in ("detect", "segment", "obb", "classify") else "detect",
                            }
                            datasets.append(meta)
            return datasets
        
        datasets = await asyncio.to_thread(_list_datasets_sync)
        # 影子库收口（读侧自愈）：训练子进程 train_script.py 会绕过本进程直接改 meta.json
        # （trained_at / last_trained_round / stage），列表页按 mtime 水位补齐差集。
        from src.db import shadow
        await shadow.refresh_datasets(d.get("dataset_id") for d in datasets)
        # N-3：display_name 撞名消歧。封板兜底命名 `ds_v{n}` 跨数据集不唯一，会让标注/训练页
        # 下拉出现多条完全同名的条目而无法区分（dataset_id 本身唯一，不是重复数据，不能去重删条目）。
        # 这里只在列表返回值上给撞名项追加 dataset_id 时间尾缀，如 `ds_v1 (20260817-163421)`：
        # 不落盘、不删数据、不按名字去重，条目总数保持不变。
        _by_name: dict = {}
        for _m in datasets:
            _n = (_m.get("display_name") or "").strip()
            if _n:
                _by_name.setdefault(_n, []).append(_m)
        for _group in _by_name.values():
            if len(_group) < 2:
                continue
            for _m in _group:
                _did = str(_m.get("dataset_id") or "")
                _p = _did.split("_")
                _tail = f"{_p[1]}-{_p[2]}" if len(_p) >= 3 and _p[1].isdigit() and _p[2].isdigit() else _did
                if _tail and _did != _m.get("display_name"):
                    _m["display_name"] = f"{_m['display_name']} ({_tail})"
        # 桶灌进度（B 系列）：每个模型当前接收桶累计量 + 已封板版本，供前端展示
        def _bucket_summary():
            out = []
            try:
                state = self._load_bucket_state()
            except Exception:
                return out
            for mid, mst in (state.get("models") or {}).items():
                # N-1 ghost bucket：算法库已删除但账本残留 → 不再对外展示，
                # 否则前端桶进度条会挂着一个点不进去的库（历史残留由删库时的 purge 兜住）
                if not (settings.REGISTRY_DIR / mid).exists():
                    continue
                out.append({
                    "model_id": mid,
                    "receiving": mst.get("receiving"),
                    "sealed": mst.get("sealed") or [],
                    # 该库生效门槛（按库覆盖优先，否则全局默认）
                    "threshold": seal_threshold_for(mid),
                })
            out.sort(key=lambda x: x["model_id"])
            return out
        result = {
            "datasets": sorted(datasets, key=lambda x: x.get("uploaded_at", ""), reverse=True),
            # 封板数量门槛（#6）：前端列表展示「待封板 X / 门槛 N 张」进度
            "seal_min_images": settings.SEAL_MIN_IMAGES,
            # B 系列：按模型滚动灌桶进度（接收桶累计量 / 已封板版本列表）
            "buckets": _bucket_summary(),
        }
        with _LIST_CACHE_LOCK:
            _LIST_CACHE["sig"] = sig
            _LIST_CACHE["result"] = result
            _LIST_CACHE["ts"] = time.time()
        return result

    async def bind_model(self, dataset_id: str, model_id: str, library_root_id: str = None,
                         force: bool = False, alignment_decisions: list = None):
        """绑定数据集到模型（1.7 模型仓库：数据归属模型，合并/采集复用）

        library_root_id: 归属算法库根记录 id（解绑时传 None 一并清空）；
                         由调用方按 model_id 反查，保证「库详情—挂载数据集」与训练继承一致。
        force: 换库时已知「类别序号对不上」仍坚持挂载（默认 False：有冲突直接拒绝）。
        alignment_decisions: 换库触发类别对齐 needs_confirm 时，人工确认决策
            [{"src_index": int, "target_id": int | null}, ...]；传了则按新库重写文件并落盘、
            再继续正常换库；不传且 needs_confirm → 抛 AlignmentConfirmRequired（拦截，不换库）。

        换库前按「新库标签字典」重算别名对齐：needs_confirm 必须人工确认才放行（拦截式，
        不静默兜底），aligned/no_model 则更新报告后直接换库。对齐结论依赖归属库，故换库是
        陈旧「已对齐」结论失效的唯一时机，必须在此重新核对。
        """
        dataset_dir = self.datasets_dir / dataset_id
        meta_path = dataset_dir / "meta.json"
        if not await asyncio.to_thread(lambda: meta_path.exists()):
            raise ValueError(f"Dataset {dataset_id} not found")

        # 分类数据集闸门：换库要按新库字典重排类别序号并重写标注文件，分类数据集没有标注
        # 文件、类别是文件夹名 —— 换库会把 meta.classes 写成库字典序号，与磁盘类别文件夹对不上，
        # 还会写「待确认」脏状态。故在任何写 meta / 写文件之前拒绝。
        _meta_bind = await asyncio.to_thread(load_json, meta_path)
        require_not_classify(dataset_dir, "bind", _meta_bind)

        # 换库校验：目标库与当前归属不同才比对（解绑、原地重绑不打扰）
        if model_id:
            meta_now = _meta_bind
            if (meta_now.get("model_id") or "") != model_id:
                report = await asyncio.to_thread(
                    self._bind_conflict_sync, dataset_dir, meta_now, model_id
                )
                if report.get("conflict") and not force:
                    raise ValueError(
                        "挂载已阻止：该数据集已标注的类别序号与目标算法库不一致。\n"
                        + (report.get("summary") or "")
                        + "\n确认后请勾选强制挂载，或先到目标算法库把标签顺序调整一致。"
                    )
                # B-64b 派生：换库时按「新库」重算别名对齐；needs_confirm 则拦截，
                # 必须先人工确认（拦截式，不静默兜底）。
                new_root = library_root_id or model_id
                try:
                    alignment = class_alignment(meta_now.get("classes") or [],
                                                 model_id=new_root)
                except Exception:
                    alignment = {"status": "no_model",
                                 "source_classes": meta_now.get("classes") or [],
                                 "canonical_names": [], "pairs": [], "class_map": {},
                                 "unresolved": [],
                                 "summary": "类别对齐报告生成失败，请检查新库标签字典。"}
                if alignment.get("status") == "needs_confirm":
                    if not alignment_decisions:
                        # 拦截：存待确认报告 + 标记，抛异常让前端弹确认框；不动归属
                        meta_now["class_alignment"] = alignment
                        meta_now["class_map"] = None
                        meta_now["_pending_library_change"] = {
                            "model_id": model_id,
                            "library_root_id": library_root_id,
                        }
                        save_json_atomic(meta_path, meta_now)
                        raise AlignmentConfirmRequired(alignment)
                    # 带 decisions：按新库重写文件 + 落盘后，继续走下面的正常换库流程
                    decided = self._validate_alignment_decisions(
                        alignment, alignment_decisions)
                    canonical = model_class_names(new_root)
                    cmap, touched, dropped = self._remap_alignment_files(
                        dataset_dir, alignment, decided, canonical)
                    for pair in alignment.get("pairs") or []:
                        i = pair.get("src_index")
                        if i in decided:
                            t = decided[i]
                            pair["class_id"] = t
                            pair["canonical"] = canonical[t] if t is not None else None
                            pair["status"] = "confirmed_ignored" if t is None else "confirmed"
                            pair["candidates"] = [t] if t is not None else []
                    alignment.update({
                        "status": "confirmed",
                        "class_map": {str(k): v for k, v in cmap.items()},
                        "unresolved": [],
                        "confirmed_at": datetime.now().isoformat(),
                        "decisions": {str(k): v for k, v in decided.items()},
                        "summary": f"换库类别映射已人工确认：{len(cmap)} 个类别对齐到新库标签字典"
                                   + (f"，{dropped} 个框按「忽略该类」丢弃" if dropped else ""),
                    })
                    meta_now["class_alignment"] = alignment
                    meta_now["class_map"] = alignment["class_map"]
                    meta_now["classes"] = list(canonical)
                    meta_now.pop("_pending_library_change", None)
                    save_json_atomic(meta_path, meta_now)
                    logger.info(
                        f"bind {dataset_id}->{model_id}: alignment confirmed on library "
                        f"change (touched={touched}, dropped={dropped})")
                elif alignment.get("status") == "aligned":
                    meta_now["class_alignment"] = alignment
                    meta_now["class_map"] = alignment.get("class_map")
                else:  # no_model
                    meta_now["class_alignment"] = alignment
                    meta_now["class_map"] = None

        def _bind_sync():
            meta = load_json(meta_path)
            meta["model_id"] = model_id
            meta["library_root_id"] = library_root_id
            meta.pop("_pending_library_change", None)
            
            # 读取模型标签字典（包含中文别名和描述）；解绑时 model_id 为空，跳过
            labels_dict = None
            if model_id:
                labels_file = settings.REGISTRY_DIR / model_id / "labels_dict.json"
                if labels_file.exists():
                    try:
                        labels_dict = load_json(labels_file)
                    except Exception:
                        pass
            
            # ✅ 新增：同步中文标签信息到 meta.json，供 AI 标注参考
            if labels_dict and labels_dict.get("labels"):
                # 提取每个类别的中文别名和描述
                chinese_labels = []
                codes = []
                for label in labels_dict.get("labels"):
                    ec = label.get("english_code", "")
                    cn = label.get("chinese_name", "")
                    desc = label.get("chinese_desc", "")
                    chinese_labels.append({
                        "english_code": ec,
                        "chinese_name": cn,
                        "chinese_desc": desc,
                    })
                    if ec:
                        codes.append(ec)
                meta["chinese_labels"] = chinese_labels
                
                # 绑定后补类别：数据集 classes 为空、或只有平台编的占位名（class_0…）时，
                # 从模型标签字典回填真名。只判"空"会漏掉占位名这条路径——数据集通常是
                # 先导入（包内没类名，被填成 class_0）后绑库，绑定时 classes 已非空，
                # 于是库里明明是 fall，数据集还挂着 class_0，导出/训练的标签名全错。
                existing = meta.get("classes") or []
                if codes and (not existing or self._is_placeholder_classes(existing)):
                    meta["classes"] = codes
                
                logger.info(f"bind {dataset_id}->{model_id}: synced {len(chinese_labels)} chinese labels")
            
            save_json_atomic(meta_path, meta)
            return meta

        meta = await asyncio.to_thread(_bind_sync)
        from src.db import shadow
        await shadow.sync_dataset(dataset_id)

        # 阶段D：数据流入模型消息队列（阈值/定时自动打包进入标注页）；解绑不入队
        try:
            if not model_id:
                return meta
            from src.services.queue_service import ModelQueueService
            await ModelQueueService().enqueue_dataset(
                model_id, dataset_id, meta.get("version", "v1")
            )
        except Exception as e:
            logger.warning(f"bind_model {dataset_id}->{model_id}: enqueue failed: {e}")

        return meta
    
    async def get_dataset(self, dataset_id: str):
        """获取数据集详情"""
        dataset_dir = self.datasets_dir / dataset_id
        meta_path = dataset_dir / "meta.json"
        
        if not await asyncio.to_thread(lambda: meta_path.exists()):
            return None
        
        meta = await asyncio.to_thread(load_json, meta_path)
        # 状态机字段回填（兼容旧数据）
        _ensure_stage_fields(meta)
        
        # 占位类别名回填为真实名（与 list_datasets 保持一致）
        # 分类数据集的类别真值 = 文件夹名，不做库字典合并（否则会追加检测标签）
        ds_task = str(meta.get("task") or "").strip().lower()
        if ds_task != "classify":
            real_classes = self._resolve_real_classes(dataset_dir, meta)
            if real_classes != meta.get("classes"):
                meta["classes"] = real_classes

        # 任务类型统一暴露（与 list_datasets 同款兜底）：标注页工具条显隐按此字段
        if str(meta.get("task") or "").strip().lower() not in ("detect", "segment", "obb", "classify"):
            meta["task"] = dataset_task(dataset_dir)

        # 分类数据集：带上类别分布（meta 里有就直接用；老数据没有则按目录实时统计）
        if str(meta.get("task") or "").strip().lower() == "classify":
            if not meta.get("class_counts"):
                meta["class_counts"] = await asyncio.to_thread(
                    self._classify_class_counts, dataset_dir
                )

        # 添加图片列表（在线程中执行）
        _classify_preview = str(meta.get("task") or "").strip().lower() == "classify"

        def _get_images():
            # 数据集一律为 datasets/{dataset_id}（无 version 子目录）
            if _classify_preview:
                # 分类结构没有 images/：直接从 train/<类别>/ 取预览（_find_images_dir 会走
                # "根目录散图"兜底逻辑并新建 images/，对分类结构是错误副作用，故跳过）
                images_dir = dataset_dir / "train" if (dataset_dir / "train").is_dir() else None
            else:
                images_dir = self._find_images_dir(dataset_dir)
            
            images = []
            if images_dir:
                # 相对 DATA_DIR 的路径，前端用 /static/{path} 即可访问
                image_files = (
                    list(images_dir.rglob("*.jpg")) +
                    list(images_dir.rglob("*.jpeg")) +
                    list(images_dir.rglob("*.png"))
                )
                for img in sorted(image_files)[:6]:  # 预览图片不宜过多，最多 6 张避免杂乱
                    try:
                        rel = img.relative_to(settings.DATA_DIR)
                        images.append(str(rel).replace("\\", "/"))
                    except ValueError:
                        continue
            return images
        
        meta["images"] = await asyncio.to_thread(_get_images)
        return meta
    
    async def get_dataset_tree(self, dataset_id: str):
        """获取数据集目录树（用于前端展示文件夹结构）"""
        dataset_dir = self.datasets_dir / dataset_id
        if not await asyncio.to_thread(lambda: dataset_dir.exists()):
            return None
        tree = await asyncio.to_thread(
            build_tree, dataset_dir, settings.DATA_DIR, 6, 300, True
        )
        return {"tree": tree, "dataset_id": dataset_id}
    
    async def update_dataset(self, dataset_id: str, request):
        """更新数据集信息（封板后只读，禁止修改）"""
        dataset_dir = self.datasets_dir / dataset_id
        meta_path = dataset_dir / "meta.json"
        
        if not await asyncio.to_thread(lambda: meta_path.exists()):
            return None
        
        meta = await asyncio.to_thread(load_json, meta_path)
        _ensure_stage_fields(meta)
        if meta["stage"] == STAGE_SEALED:
            raise ValueError("数据集已封板（只读），不可再修改；如需修改请删除后重建")
        
        # 更新字段
        if request.description is not None:
            meta["description"] = request.description
        if request.tags is not None:
            meta["tags"] = request.tags
        
        meta["updated_at"] = datetime.now().isoformat()
        
        await asyncio.to_thread(save_json_atomic, meta_path, meta)
        from src.db import shadow
        await shadow.sync_dataset(dataset_id)
        
        return meta
    
    @staticmethod
    def _seal_due(prepared_at: str) -> bool:
        """P1 封板时间窗口兜底：prepared_at 起超过 SEAL_MAX_DAYS 天即视为到期（数量+时间先达者）。"""
        max_days = settings.SEAL_MAX_DAYS
        if max_days <= 0 or not prepared_at:
            return False
        try:
            from datetime import timedelta
            prepared_dt = datetime.fromisoformat(prepared_at)
            return datetime.now() - prepared_dt >= timedelta(days=max_days)
        except Exception:
            return False

    # ---------- 分类（classify）数据集封板 ----------
    # 分类数据集的标签就是「类别=文件夹名」（train/猫/001.jpg → 猫），没有 labels/、annotations/，
    # 所以封板不能走检测那条「按标注分层 + 每图生成 YOLO txt」的路子，而是：
    #   train/<类别>/ 里按文件名排序后**等距抽取**若干张 → 移动到 val/<类别>/ 同名文件
    # 三条硬约束：
    #   1) 移动语义（train/val 必须互斥）：选中 val 的图先 os.link(src, dst) 建硬链接，
    #      成功后立即 os.remove(src) 删掉 train 里的原名 —— 最终只有 val 下这一个名字，
    #      但 inode 复用、磁盘上仍只有一份数据。link 失败（跨盘/文件系统不支持）降级
    #      shutil.move（同样是移动，不是复制）。**绝不允许 copy2**：既占双份空间，
    #      又让同一 inode 同时出现在 train/ 与 val/ —— ultralytics 分类训练会把两边当
    #      独立数据集扫描，val 变成 train 的子集，验证集彻底失效（数据泄漏）。
    #   2) 确定性：等距抽取而非随机，同一数据集重复封板（含恢复备份后重跑）结果完全一致，
    #      出问题可复现、可对账；随机划分在"同一批数据两种划分"时无法解释指标差异；
    #   3) 一次性：已封板再请求直接 400，不做 v2/v3 —— 在已抽过 val 的 train 上再抽一次
    #      会把 train 继续掏空，且旧的 val 副本还在，二次分层的类别分布不可解释。
    CLASSIFY_DEFAULT_VAL_RATIO = 0.2

    async def _seal_classify_dataset(self, dataset_id: str, dataset_dir: Path, meta_path: Path,
                                     meta: dict, split_ratio: dict | None) -> dict:
        """分类数据集封板：按类别分层把图移动到 val/ + 重写 data.yaml + 更名（名=id）。"""
        # 1) 只允许封板一次（先于任何文件操作判定，保证 400 时一个字节都没动）
        if (meta.get("sealed_at")
                or meta.get("stage") == STAGE_SEALED
                or re.search(r"_v\d+$", str(dataset_id or ""))):
            raise ValueError("该分类数据集已封板，不支持重复封板")
        if meta.get("status") != "prepared":
            raise ValueError("数据集尚未准备（需先执行准备操作），无法封板")

        # 2) 验证集比例：显式传入优先，缺省 0.2。不沿用 meta.split_ratio 的 7/1.5/1.5 ——
        #    那是检测的三分划分口径，分类只切 train/val 两段，套过来只有 0.15 且语义不同。
        val_ratio = self.CLASSIFY_DEFAULT_VAL_RATIO
        if isinstance(split_ratio, dict) and split_ratio.get("val") is not None:
            try:
                val_ratio = float(split_ratio["val"])
            except (TypeError, ValueError):
                val_ratio = self.CLASSIFY_DEFAULT_VAL_RATIO
        val_ratio = min(max(val_ratio, 0.01), 0.9)

        # B2/2b 分流：user_keep_splits=true → 保留路径（不动用户 train/val，仅对 val=0
        # 的类别补抽）；false/null（旧数据无该字段）→ 现行重划路径，行为与 HEAD 逐字节一致。
        keep_path = meta.get("user_keep_splits") is True
        if keep_path:
            payload = await asyncio.to_thread(
                self._seal_classify_keep_split, dataset_dir, meta, val_ratio
            )
        else:
            payload = await asyncio.to_thread(self._seal_classify_split, dataset_dir, meta, val_ratio)

        # 3) 落 meta（stage/status 沿用检测封板同一套字段，不自造状态名）
        model_code = meta.get("model_id") or ""
        if model_code:
            try:
                mcfg = load_json(settings.REGISTRY_DIR / model_code / "model.json")
                model_code = mcfg.get("model_code") or model_code
            except Exception:  # noqa: BLE001
                pass
        seal_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        meta["sealed_at"] = datetime.now().isoformat()
        meta["sealed_version_count"] = 1
        meta["sealed_version"] = "v1"
        meta["sealed_out"] = str(dataset_dir.relative_to(settings.DATA_DIR))
        meta["display_name"] = f"{model_code}_{seal_ts}_v1" if model_code else f"ds_v1"
        # split_ratio 记「实际用的比例」（原先的 7/1.5/1.5 是检测口径，分类只用 train/val）
        if keep_path:
            # 保留路径：记封板后实际 train/val 比例（用户划分+补抽的真实结果）
            _tt = int(payload["counts"]["train"]) + int(payload["counts"]["val"])
            _vr = (int(payload["counts"]["val"]) / _tt) if _tt else 0.0
            meta["split_ratio"] = {"train": round(1 - _vr, 3), "val": round(_vr, 3)}
            meta["seal_kept_user_splits"] = True
        else:
            meta["split_ratio"] = {"train": round(1 - val_ratio, 3), "val": round(val_ratio, 3)}
        meta["class_splits"] = payload["class_splits"]
        meta["class_counts"] = payload["class_counts"]
        meta["image_count"] = payload["total"]
        meta["sealed_split"] = payload  # 与检测同键，前端/训练读同一处
        meta["stage"] = STAGE_SEALED
        meta.pop("seal_skipped_reason", None)
        await asyncio.to_thread(save_json_atomic, meta_path, meta)

        # 4) 封板即更名（名=id）：archive / parent_dataset_id 的同步在更名函数里统一修
        new_id = meta.get("display_name")
        if new_id and new_id != dataset_id:
            meta = await self._rename_dataset_identity(dataset_id, new_id)
            logger.info(f"classify dataset {dataset_id} sealed + renamed -> {new_id}")
        else:
            from src.db import shadow
            await shadow.sync_dataset(dataset_id)
        # 响应专用字段（改名后 meta 已落盘，这里只影响返回体）：前端据此提示「新数据集：xxx」，
        # 否则封板后旧 id 失效，页面拿着一行死 id 什么都点不动。
        meta["new_id"] = meta.get("dataset_id") or new_id
        if keep_path:
            # B2/2b 响应专用三列真实数字（保留 train X / 保留 val Y / 补抽 Z），
            # 与 sealed_split 内同名字段同值，前端确认框直接读顶层即可
            meta["kept_train"] = payload["kept_train"]
            meta["kept_val"] = payload["kept_val"]
            meta["supplemented"] = payload["supplemented"]
        logger.info(
            f"classify dataset {dataset_id} sealed: "
            f"class_splits={payload['class_splits']} mode={payload['link_mode']}"
        )
        # B84：封板后最终只有 1 个类别 → 返回体加非阻断警告（不影响封板结果与训练链）
        if len(payload.get("class_counts") or {}) == 1:
            meta["warning"] = CLASSIFY_SINGLE_CLASS_WARNING
        return meta

    def _seal_classify_keep_split(self, dataset_dir: Path, meta: dict, val_ratio: float) -> dict:
        """B2/2b 保留路径封板：不动用户 train/val，仅对 val=0 的类别补抽（Q10 拍板）。

        与 _seal_classify_split（现行重划路径）刻意分开，重划路径一行不改：
        - plan 扫 train+val，val 计入统计（meta.image_count 含全部）；旧 val 不当残留
        - 仅 val=0 的类别补抽：ceil(n×val_ratio)、n≤1 抽 0、train 保底 1、等距确定性；
          不足 20% 的已有 val 不补差；独苗类别警告放行（Q10）
        - 同名预检/张数复核只针对补抽新图；张数守恒断言（封前=封后）
        - 补抽移动用零删除原语 _move_file_no_overwrite（同盘 os.rename 直移，Q9/B2-P0
          实测），批量 >50 张不触发删除守卫；跨盘降级路径仍含删除（函数 docstring 已标注）
        """
        train_dir = dataset_dir / "train"
        val_root = dataset_dir / "val"
        if not train_dir.is_dir():
            raise ValueError("分类数据集缺少 train/ 目录：分类数据集应为 train/<类别>/<图片> 结构")
        yaml_path = dataset_dir / "data.yaml"
        base_cfg = {}
        if yaml_path.exists():
            try:
                base_cfg = _load_yaml(yaml_path) or {}
            except Exception:  # noqa: BLE001
                base_cfg = {}
        if not isinstance(base_cfg, dict):
            base_cfg = {}

        def _class_files(root: Path) -> dict:
            out = {}
            if not root.is_dir():
                return out
            for cd in sorted(self._iter_classify_subdirs(root), key=lambda p: p.name):
                if cd.name.lower() in _CLASSIFY_RESERVED_DIRS:
                    continue
                files = self._classify_images_in(cd, dataset_dir)  # 已按文件名排序
                if files:
                    out[cd.name] = files
            return out

        # 1) 只读统计：train+val 全量（val 计入，不再当残留）
        train_map = _class_files(train_dir)
        val_map = _class_files(val_root)
        if not train_map:
            raise ValueError("分类数据集的 train/ 下没有类别文件夹（或类别目录里没有图片），无法封板")
        classes = sorted(set(train_map) | set(val_map))
        before_train = {c: len(train_map.get(c, [])) for c in classes}
        before_val = {c: len(val_map.get(c, [])) for c in classes}
        total_before = sum(before_train.values()) + sum(before_val.values())

        # 2) 仅对 val=0 的类别规划补抽（Q10：不足 20% 不补差；独苗警告放行）
        plan = []   # [(类别, n_train, n_pick, picks)]
        warnings = []
        for c in classes:
            files = train_map.get(c, [])
            n = len(files)
            if before_val.get(c, 0) > 0:
                continue  # 用户已有 val，原样保留，一张不动
            if n <= 1:
                if n == 1:
                    warnings.append(
                        f"类别「{c}」只有 1 张图且无验证集图，无法补抽（全留训练集），已放行"
                    )
                continue
            n_pick = int(math.ceil(n * val_ratio))
            if n - n_pick < 1:
                n_pick = n - 1  # train 保底 1
            if n_pick <= 0:
                continue
            stride = max(n // n_pick, 1)  # 等距确定性抽取（与重划路径同规则）
            picks = [files[min(i * stride, n - 1)] for i in range(n_pick)]
            plan.append((c, n, n_pick, picks))

        # 3) 同名预检：只针对补抽新图（旧 val 是用户划分，不参与预检）
        conflicts = [
            f"{c}/{src.name}"
            for c, _n, _np, picks in plan
            for src in picks
            if (val_root / c / src.name).exists()
        ]
        if conflicts:
            raise ValueError(
                "封板中止：val/ 下已存在同名文件（补抽冲突，继续会形成 train/val 重叠）："
                + ", ".join(conflicts[:5])
            )

        # 4) 补抽移动：零删除原语（同盘 os.rename 直移）；失败回滚
        moved = []          # [(src, dst)] 回滚用
        created_dirs = []
        rename_ok, link_ok, copy_ok = 0, 0, 0

        def _rollback() -> None:
            for src, dst in reversed(moved):
                try:
                    if src.exists() or not dst.exists():
                        continue
                    os.rename(str(dst), str(src))  # 同盘回滚也是零删除
                except OSError as re_err:  # noqa: BLE001
                    logger.error(f"classify keep-seal rollback failed {dst} -> {src}: {re_err}")
            for d in reversed(created_dirs):
                try:
                    d.rmdir()
                except OSError:
                    pass

        try:
            for c, _n, _np, picks in plan:
                if not picks:
                    continue
                out_dir = val_root / c
                if not out_dir.is_dir():
                    if not val_root.exists():
                        created_dirs.append(val_root)
                    out_dir.mkdir(parents=True, exist_ok=True)
                    created_dirs.append(out_dir)
                for src in picks:
                    dst = out_dir / src.name
                    mode = _move_file_no_overwrite(src, dst)
                    moved.append((src, dst))
                    if mode == "rename":
                        rename_ok += 1
                    elif mode == "link":
                        link_ok += 1
                    else:
                        copy_ok += 1
        except Exception:
            _rollback()
            raise

        # 5) 复核（防泄漏硬断言，闸门保留）：补抽类别 train 减 n_pick / val 得 n_pick；
        #    非补抽类别一张不动；train/val 文件名交集空；总张数守恒（封前=封后）。
        after_train_map = _class_files(train_dir)
        after_val_map = _class_files(val_root)
        picked = {c: np for c, _n, np, _p in plan}
        problem = None
        train_after = {c: len(after_train_map.get(c, [])) for c in classes}
        val_after = {c: len(after_val_map.get(c, [])) for c in classes}
        for c in classes:
            exp_t = before_train[c] - picked.get(c, 0)
            exp_v = before_val[c] + picked.get(c, 0)
            if train_after[c] != exp_t:
                problem = f"train/{c} 封板后 {train_after[c]} 张，应为 {exp_t} 张（封板前 {before_train[c]}）"
                break
            if val_after[c] != exp_v:
                problem = f"val/{c} 封板后 {val_after[c]} 张，应为 {exp_v} 张（保留 {before_val[c]} + 补抽 {picked.get(c, 0)}）"
                break
            t_names = [p.name for p in after_train_map.get(c, [])]
            v_names = [p.name for p in after_val_map.get(c, [])]
            overlap = sorted(set(t_names) & set(v_names))
            if overlap:
                problem = f"{c} 的 train/val 存在同名文件（数据泄漏）：{overlap[:5]}"
                break
        if problem is None:
            counts_train = sum(train_after.values())
            counts_val = sum(val_after.values())
            if counts_train + counts_val != total_before:
                problem = (
                    f"图片总数不守恒：train {counts_train} + val {counts_val} "
                    f"!= 封板前 {total_before}（有图丢失）"
                )
        if problem:
            _rollback()
            raise ValueError(f"封板中止并已回滚：{problem}")

        # 6) 重写 data.yaml（与重划路径同产物形态）
        names = base_cfg.get("names") or meta.get("classes") or classes
        nc = base_cfg.get("nc") if base_cfg.get("nc") is not None else len(names)
        new_cfg = {}
        if "path" in base_cfg:
            new_cfg["path"] = base_cfg["path"]
        new_cfg["train"] = "train"
        new_cfg["val"] = "val"
        new_cfg["nc"] = nc
        new_cfg["names"] = list(names)
        new_cfg["task"] = base_cfg.get("task") or "classify"
        _save_yaml(yaml_path, new_cfg)

        kept_train = sum(before_train.values())
        kept_val = sum(before_val.values())
        supplemented = sum(picked.values())
        class_splits = {c: {"train": train_after[c], "val": val_after[c]} for c in classes}
        class_counts = {c: train_after[c] + val_after[c] for c in classes}
        mode = "kept" if not moved else (
            "rename" if (link_ok == 0 and copy_ok == 0)
            else ("hardlink" if (rename_ok == 0 and copy_ok == 0)
                  else ("move" if (rename_ok == 0 and link_ok == 0) else "mixed"))
        )
        if warnings:
            logger.warning(f"classify keep-seal {dataset_dir.name}: {warnings}")
        return {
            "total": total_before,
            "counts": {"train": sum(train_after.values()), "val": sum(val_after.values()), "test": 0},
            "class_splits": class_splits,
            "class_counts": class_counts,
            "names": list(names),
            "nc": nc,
            "task": "classify",
            "ratios": {"train": round(1 - val_ratio, 3), "val": round(val_ratio, 3)},
            "link_mode": mode,
            "link_count": link_ok,
            "move_count": rename_ok,
            "copy_count": copy_ok,
            "copy_classes": [],
            "val_skipped_existing": [],
            "yaml": new_cfg,
            # B2/2b 保留路径专属字段（前端确认框三列真实数字）
            "kept_user_splits": True,
            "kept_train": kept_train,
            "kept_val": kept_val,
            "supplemented": supplemented,
            "supplemented_classes": {c: np for c, _n, np, _p in plan},
            "warnings": warnings,
        }

    def _seal_classify_split(self, dataset_dir: Path, meta: dict, val_ratio: float) -> dict:
        """按类别分层把验证集**移动**到 val/（train/val 互斥）+ 重写 data.yaml。纯同步，交给线程跑。

        移动实现：os.link(src, dst) 成功 → os.remove(src)，inode 复用、只占一份磁盘；
        link 失败降级 shutil.move(src, dst)。绝不用 copy2（会占双份且 train/val 重叠）。

        返回可落 meta 的封板结果；任何"无法划分"的情形在**写文件之前**抛 ValueError；
        移动中途失败 / 复核断言失败都会回滚到移动前状态再抛错。
        """
        train_dir = dataset_dir / "train"
        if not train_dir.is_dir():
            raise ValueError("分类数据集缺少 train/ 目录：分类数据集应为 train/<类别>/<图片> 结构")
        yaml_path = dataset_dir / "data.yaml"
        base_cfg = {}
        if yaml_path.exists():
            try:
                base_cfg = _load_yaml(yaml_path) or {}
            except Exception:  # noqa: BLE001
                base_cfg = {}
        if not isinstance(base_cfg, dict):
            base_cfg = {}

        # 1) 逐类别统计 + 规划要抽几张（只读，不落盘）
        plan = []          # [(类别名, [图片 path 有序], n_val, 计划抽中的 path 列表)]
        class_counts = {}
        total_images = 0
        for cd in sorted(self._iter_classify_subdirs(train_dir), key=lambda p: p.name):
            if cd.name.lower() in _CLASSIFY_RESERVED_DIRS:
                continue
            files = self._classify_images_in(cd, dataset_dir)  # 已按文件名排序
            n = len(files)
            if n == 0:
                continue
            class_counts[cd.name] = n
            total_images += n
            # n == 1 时 n_val 必须为 0（全靠这一张训练，抽走就 train 为空）
            n_val = 0 if n <= 1 else int(math.ceil(n * val_ratio))
            if n - n_val < 1:
                n_val = n - 1
            if n_val > 0:
                # 等距抽取：stride = n // n_val，第 i 个取 files[i*stride]
                stride = max(n // n_val, 1)
                picks = [files[min(i * stride, n - 1)] for i in range(n_val)]
            else:
                picks = []
            plan.append((cd.name, files, n_val, picks))
        if not plan:
            raise ValueError("分类数据集的 train/ 下没有类别文件夹（或类别目录里没有图片），无法封板")

        # 2) 全部类别都分不出验证集 → 拒绝封板，且不改动任何文件
        if sum(p[2] for p in plan) == 0:
            raise ValueError("每个类别都只有 1 张图，无法划分验证集。请每类至少补到 2 张")

        # 3) 建 val/<类别>/，把选中的图**移动**过去：
        #    os.link(src, dst) 成功后立刻 os.remove(src) —— 磁盘仍只占一份（inode 复用），
        #    但 train 里不再有这个文件名，train/val 互斥；link 失败降级 shutil.move。
        #    先做冲突预检（val 下已有同名残留 = 潜在泄漏），一个字节都不动就拒绝。
        val_root = dataset_dir / "val"
        conflicts = [
            f"{cname}/{src.name}"
            for cname, _files, _nv, picks in plan
            for src in picks
            if (val_root / cname / src.name).exists()
        ]
        if conflicts:
            raise ValueError(
                "封板中止：val/ 下已存在同名文件（历史残留，继续会形成 train/val 重叠）："
                + ", ".join(conflicts[:5])
            )

        rename_ok, link_ok, move_ok = 0, 0, 0
        moved = []        # [(src, dst, "rename"|"link"|"move")] —— 回滚用
        created_dirs = []  # 本次新建的目录，回滚时只删空目录

        def _rollback() -> None:
            """把已移动的文件搬回 train（同盘 os.rename 零删除），再做空目录清理。"""
            for src, dst, kind in reversed(moved):
                try:
                    if src.exists() or not dst.exists():
                        continue
                    try:
                        os.rename(str(dst), str(src))  # B2/Q9：同盘回滚零删除
                    except OSError:
                        if kind == "link":
                            os.link(str(dst), str(src))
                            os.remove(str(dst))
                        else:
                            shutil.move(str(dst), str(src))
                except OSError as re_err:  # noqa: BLE001
                    logger.error(f"classify seal rollback failed {dst} -> {src}: {re_err}")
            for d in reversed(created_dirs):
                try:
                    d.rmdir()   # 只在空目录时成功，非空保留
                except OSError:
                    pass

        try:
            for cname, _files, _n_val, picks in plan:
                if not picks:
                    continue
                out_dir = val_root / cname
                if not out_dir.is_dir():
                    if not val_root.exists():
                        created_dirs.append(val_root)
                    out_dir.mkdir(parents=True, exist_ok=True)
                    created_dirs.append(out_dir)
                for src in picks:
                    dst = out_dir / src.name
                    # B2/Q9：换零删除原语（同盘 os.rename 直移，Windows 目标存在即
                    # FileExistsError 天然不覆盖，零 os.remove）。冲突预检已保证 dst
                    # 不存在；FileExistsError（竞态）走异常回滚，绝不覆盖。
                    # 跨盘降级（link/copy）仍含删除步骤，批量 >50 有守卫风险——
                    # 平台数据同盘（B2 实测确认），正常不会走到降级。
                    mode_i = _move_file_no_overwrite(src, dst)
                    if mode_i == "rename":
                        rename_ok += 1
                        moved.append((src, dst, "rename"))
                    elif mode_i == "link":
                        link_ok += 1
                        moved.append((src, dst, "link"))
                    else:
                        move_ok += 1
                        moved.append((src, dst, "move"))
        except Exception:
            _rollback()
            raise

        mode = (
            "rename" if (link_ok == 0 and move_ok == 0)
            else ("hardlink" if (rename_ok == 0 and move_ok == 0)
                  else ("move" if (rename_ok == 0 and link_ok == 0) else "mixed"))
        )

        # 4) 复核（防泄漏硬断言）：train 减 n_val、val 得 n_val、两侧文件名/inode 交集为空、
        #    总数守恒。任一不满足 → 回滚到移动前状态再抛错，绝不落一个重叠的 val。
        train_after, val_after = {}, {}
        problem = None
        for cname, _files, n_val, _p in plan:
            c_train = train_dir / cname
            c_val = val_root / cname
            t_names = [p.name for p in self._classify_images_in(c_train, dataset_dir)]
            v_names = (
                [p.name for p in self._classify_images_in(c_val, dataset_dir)]
                if c_val.is_dir() else []
            )
            train_after[cname] = len(t_names)
            val_after[cname] = len(v_names)
            if val_after[cname] != n_val:
                problem = f"val/{cname} 实际 {val_after[cname]} 张，应为 {n_val} 张"
                break
            if train_after[cname] != class_counts[cname] - n_val:
                problem = (
                    f"train/{cname} 移动后 {train_after[cname]} 张，"
                    f"应为 {class_counts[cname] - n_val} 张（封板前 {class_counts[cname]}）"
                )
                break
            overlap = sorted(set(t_names) & set(v_names))
            if overlap:
                problem = f"{cname} 的 train/val 仍存在同名文件（数据泄漏）：{overlap[:5]}"
                break

        if problem is None:
            counts_train = sum(train_after.values())
            counts_val = sum(val_after.values())
            if counts_train + counts_val != total_images:
                problem = (
                    f"图片总数不守恒：train {counts_train} + val {counts_val} "
                    f"!= 封板前 {total_images}（有图丢失）"
                )
        if problem is None:
            def _inodes(root: Path) -> dict:
                out = {}
                if not root.is_dir():
                    return out
                for p in self._classify_images_in(root, dataset_dir):
                    try:
                        st = p.stat()
                    except OSError:
                        continue
                    out[(st.st_dev, st.st_ino)] = str(p.relative_to(dataset_dir))
                return out

            t_in, v_in = _inodes(train_dir), _inodes(val_root)
            shared = set(t_in) & set(v_in)
            if shared:
                sample = [f"{t_in[k]} <-> {v_in[k]}" for k in list(shared)[:3]]
                problem = f"train 与 val 存在相同 inode（同一文件被两个 split 引用）：{sample}"
        if problem:
            _rollback()
            raise ValueError(f"封板中止并已回滚：{problem}")

        # 5) 重写 data.yaml：nc / names / task / path 原样保留，train/val 指向类别目录
        names = base_cfg.get("names") or meta.get("classes") or list(class_counts.keys())
        nc = base_cfg.get("nc") if base_cfg.get("nc") is not None else len(names)
        new_cfg = {}
        if "path" in base_cfg:
            new_cfg["path"] = base_cfg["path"]      # 现有 data.yaml 是 path: .，原样保留
        new_cfg["train"] = "train"
        new_cfg["val"] = "val"
        new_cfg["nc"] = nc
        new_cfg["names"] = list(names)
        new_cfg["task"] = base_cfg.get("task") or "classify"
        _save_yaml(yaml_path, new_cfg)

        # class_splits 记「移动后的真实张数」：train = 复核得到的实际剩余数，val = 实际落盘数，
        # 不用 class_counts - n_val 推算（跳过/冲突时推算值会和磁盘对不上）。
        class_splits = {
            cname: {"train": train_after[cname], "val": val_after[cname]}
            for cname, _files, _nv, _p in plan
        }
        train_total = sum(train_after.values())
        val_total = sum(val_after.values())
        return {
            "total": total_images,
            "counts": {"train": train_total, "val": val_total, "test": 0},
            "class_splits": class_splits,
            "class_counts": class_counts,
            "names": list(names),
            "nc": nc,
            "task": "classify",
            "ratios": {"train": round(1 - val_ratio, 3), "val": round(val_ratio, 3)},
            "link_mode": mode,
            "link_count": link_ok,
            "move_count": rename_ok + move_ok,  # 移动总数（同盘 rename + 跨盘降级 move）
            "copy_count": 0,
            "copy_classes": [],
            "val_skipped_existing": [],
            "yaml": new_cfg,
        }

    async def seal_dataset(self, dataset_id: str, force: bool = False, split_ratio: dict = None) -> dict:
        """封板：先标注后封板，封板 = 数量✓ + 标注✓ + 校验✓（数据链路阶段E）
        
        - 标注✓ 判定：每图 JSON 标注（annotations/*.json）有框，或旧数据 labels/*.txt 存在；
          未标注时默认拒绝封板，force=True 提供时间窗口兜底（强制封板）
        - 只要有标注文件就生成产物：空白标注（无框）转成 0 字节 txt 作为背景负样本参与划分
        - P1 时间窗口兜底：数量未达门槛但 prepared 超过 SEAL_MAX_DAYS 天也可自动封板
        - 封板瞬间完成三件事：train/val/test 划分 + 每图 JSON→YOLO txt + 生成 data.yaml（names=标签字典英文码）
        - 封板后只读：stage=sealed，sealed_at 落库；版本号沿用当前版本（v1 只读快照）
        """
        dataset_dir = self.datasets_dir / dataset_id
        meta_path = dataset_dir / "meta.json"
        if not await asyncio.to_thread(lambda: meta_path.exists()):
            raise ValueError(f"Dataset {dataset_id} not found")

        meta = await asyncio.to_thread(load_json, meta_path)
        _ensure_stage_fields(meta)

        # 分类数据集放行封板，但走**独立**通道：按类别分层硬链接出 val（不动原图、不生成 txt），
        # 不走下面检测那条「标注✓ + 按标注分层 + 每图 txt + label_guard」的流程。
        # 其余结构闸门（set-as-test-set/validate/export-original/merge/bind/approve/seal_backfill）
        # 对 classify 继续拦，判据不变。
        if _dataset_is_classify(dataset_dir, meta):
            return await self._seal_classify_dataset(dataset_id, dataset_dir, meta_path, meta, split_ratio)

        if meta["stage"] == STAGE_SEALED:
            # B-21：产物齐全但历史标记残留（曾因字典冲突/force 终止过封板，
            # 后来通过补生成或手工修好了产物）→ 直接自愈状态即可，
            # 不重建产物（1051 张图级别的重建很贵，也没有意义）。
            if (dataset_dir / "data.yaml").exists() and (dataset_dir / "labels" / "train").is_dir():
                if meta.get("seal_skipped_reason"):
                    meta.pop("seal_skipped_reason", None)
                    try:
                        split = meta.get("sealed_split") or {}
                        nm = split.get("names") or []
                        if nm:
                            meta["classes"] = list(nm)
                        boxes = int(sum(((split.get("class_stats") or {}).get("boxes_by_class") or {}).values()) or 0)
                        if boxes:
                            meta["label_count"] = boxes
                            meta["has_labels"] = True
                    except Exception:
                        pass
                    await asyncio.to_thread(save_json_atomic, meta_path, meta)
                    from src.db import shadow
                    await shadow.sync_dataset(dataset_id)
                    logger.info(f"dataset {dataset_id} 清理残留的封板中止标记（产物已齐全）")
                return meta
            # 幂等：已封板直接返回。例外——force 且产物缺失（历史数据只打了 sealed 标、
            # 没生成 data.yaml/划分目录）时补生成一次，否则"再点一次封板"永远无效。
            if not force:
                return meta
            return await self._backfill_seal_artifacts(dataset_dir, meta_path, meta)

        if meta.get("status") != "prepared":
            raise ValueError("数据集尚未准备（需先执行准备操作），无法封板")

        # 标注✓判定：优先每图 JSON 标注（数据集一律为 datasets/{dataset_id}，无 version 子目录）
        # 两个独立概念（#3 的病灶就是把它们混成一个布尔量）：
        #   annotated           —— 有没有"带框"的标注，决定能不能封板（force 兜底）
        #   ann_files           —— 有多少标注文件，空白标注也要转成 0 字节 txt 参与产物生成
        boxes_annotated, ann_files = await asyncio.to_thread(self._annotation_stats, dataset_dir)
        annotated = (
            boxes_annotated > 0
            or meta.get("has_labels", False)
            or bool(meta.get("label_count"))
            or await asyncio.to_thread(self._is_annotated_exported, dataset_dir, meta.get("version", "v1"))
        )
        has_artifact_source = annotated or ann_files > 0
        if not annotated and not force:
            raise ValueError(
                "标注不完整：该数据集暂无可用标注（需先完成人工/AI标注，"
                "或使用强制封板作为时间窗口兜底）"
            )

        # 校验✓（2.1）：标注格式校验不通过时拒绝封板（force 兜底）
        label_validation = meta.get("label_validation")
        if label_validation is None and annotated:
            # 旧数据无校验记录：封板时实时补跑一次，判定并入封板结果
            labels_dir = self._find_labels_dir(dataset_dir)
            if labels_dir:
                label_validation = self._validate_labels(labels_dir, len(meta.get("classes") or []))
                meta["label_validation"] = label_validation
        if label_validation and label_validation.get("status") != "ok" and not force:
            first_err = (label_validation.get("errors") or ["未知错误"])[0]
            raise ValueError(
                f"标注格式校验未通过（{label_validation.get('invalid_lines', 0)} 行异常 / "
                f"{label_validation.get('invalid_files', 0)} 个文件）：{first_err}；"
                "请修复标注或使用强制封板兜底"
            )

        # 数量✓：封板最低图片数门槛（按库覆盖优先，force 放行；旧数据无 image_count 不拦截）
        min_imgs = seal_threshold_for(meta.get("model_id"))
        img_n = int(meta.get("image_count") or 0)
        # P1 时间窗口兜底：prepared_at 起超过 SEAL_MAX_DAYS 天即视为达标（数量与时间先达者生效）
        prepared_at = meta.get("prepared_at") or ""
        seal_deadline_due = bool(settings.SEAL_MAX_DAYS) and bool(prepared_at) and self._seal_due(prepared_at)
        if min_imgs > 0 and img_n > 0 and img_n < min_imgs and not force and not seal_deadline_due:
            raise ValueError(
                f"数量不足：当前 {img_n} 张，封板最低 {min_imgs} 张"
                f"（差 {min_imgs - img_n} 张，或使用强制封板/等待时间窗口 {settings.SEAL_MAX_DAYS} 天兜底）"
            )

        # 封板瞬间：划分 + 转 YOLO txt + 生成 data.yaml（无标注的 force 兜底仅打标，跳过产物生成）
        # 封板产物直接输出到 dataset_dir，符合标准 YOLO 数据集格式：
        #   {dataset_dir}/data.yaml
        #   {dataset_dir}/images/{train,val,test}/
        #   {dataset_dir}/labels/{train,val,test}/
        model_code = meta.get("model_id") or ""
        if model_code:
            try:
                mcfg = load_json(settings.REGISTRY_DIR / model_code / "model.json")
                model_code = mcfg.get("model_code") or model_code
            except Exception:
                pass
        seal_payload = None
        if has_artifact_source:
            # 封板前兜底（B-22）：归属算法库标签字典空/占位时，先用标注数据反推回填，
            # 避免 label_guard 把"第 N 类超出新库字典范围"误判成封板错误。
            if meta.get("model_id"):
                try:
                    await self._ensure_labels_backfilled(dataset_dir, meta)
                except Exception as e:
                    logger.warning(f"dataset {dataset_id} 封板前标签字典回填异常（交回原流程）: {e}")
            ratio = split_ratio or meta.get("split_ratio") or {"train": 0.7, "val": 0.15, "test": 0.15}
            sv = int(meta.get("sealed_version_count") or 0) + 1
            # 封板产物直接输出到 dataset_dir（标准 YOLO 格式）
            try:
                seal_payload = await asyncio.to_thread(
                    self._build_training_artifacts, dataset_dir, meta, ratio, dataset_dir, True
                )
            except ValueError as e:
                if not force:
                    raise
                # force 是"时间窗口兜底"语义：产物生成失败时不阻断封板打标
                logger.warning(f"dataset {dataset_id} 封板产物生成失败（force 放行）: {e}")
                meta["seal_skipped_reason"] = str(e)
            if seal_payload is not None:
                meta.pop("seal_skipped_reason", None)
                meta["sealed_version_count"] = sv
                meta["sealed_version"] = f"v{sv}"
                meta["sealed_out"] = str(dataset_dir.relative_to(settings.DATA_DIR))
                meta["parent_dataset_id"] = meta.get("parent_dataset_id") or dataset_id
                seal_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                meta["display_name"] = f"{model_code}_{seal_ts}_v{sv}" if model_code else f"ds_v{sv}"
                meta["sealed_split"] = seal_payload
                meta["label_validation"] = seal_payload.get("label_validation")
                if seal_payload.get("counts"):
                    meta["split_counts"] = seal_payload["counts"]
                if seal_payload.get("sample_type_stats"):
                    meta["sample_type_stats"] = seal_payload["sample_type_stats"]

        meta["stage"] = STAGE_SEALED
        meta["sealed_at"] = datetime.now().isoformat()
        meta["sealed_version"] = meta.get("sealed_version", meta.get("version", "v1"))
        # 名=id：未生成显示名（force 无产物分支）也按命名规则补齐
        if not meta.get("display_name"):
            seal_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            meta["display_name"] = (
                f"{model_code}_{seal_ts}_v{int(meta.get('sealed_version_count') or 1)}"
                if model_code
                else f"ds_v{int(meta.get('sealed_version_count') or 1)}"
            )
        await asyncio.to_thread(save_json_atomic, meta_path, meta)

        # 封板即更名：dataset_id（目录/任务绑定/PG/桶账本）整体迁到 display_name（名=id）
        new_id = meta.get("display_name")
        if new_id and new_id != dataset_id:
            meta = await self._rename_dataset_identity(dataset_id, new_id)
            logger.info(f"dataset {dataset_id} renamed -> {new_id} on seal")
        else:
            from src.db import shadow
            await shadow.sync_dataset(dataset_id)

        logger.info(f"dataset {dataset_id} sealed: has_labels={annotated} ann_files={ann_files} force={force} split={seal_payload and seal_payload.get('counts')}")
        return meta

    async def _backfill_seal_artifacts(self, dataset_dir: Path, meta_path: Path, meta: dict) -> dict:
        """补生成封板产物（#3 自愈通道）。

        历史数据里有一批"已标记 sealed 但目录内没有 data.yaml/划分"的数据集
        （早期 force 封板、或封板时产物生成被跳过）。这里只做产物补齐：
        不改 stage、不改 display_name、不递增 sealed_version_count，
        避免触发封板更名（名=id）把目录/PG 记录/桶账本整体改名。
        """
        dataset_id = meta.get("dataset_id") or dataset_dir.name
        ratio = meta.get("split_ratio") or {"train": 0.7, "val": 0.15, "test": 0.15}
        # 封板前兜底（B-22）：已封板但产物缺失的历史数据，若归属库标签字典为空同样先回填，
        # 保证补生成的 data.yaml 类别名正确（label_guard=False 不会拦，但名字要对）。
        if meta.get("model_id"):
            try:
                await self._ensure_labels_backfilled(dataset_dir, meta)
            except Exception as e:
                logger.warning(f"dataset {dataset_id} 补生成前标签字典回填异常（继续）: {e}")
        try:
            # label_guard=False：走到这里说明是 force 补救，序号冲突不重复拦
            payload = await asyncio.to_thread(
                self._build_training_artifacts, dataset_dir, meta, ratio, dataset_dir, False
            )
        except Exception as e:
            logger.warning(f"dataset {dataset_id} 补生成封板产物失败: {e}")
            meta["seal_artifacts_error"] = str(e)
            await asyncio.to_thread(save_json_atomic, meta_path, meta)
            from src.db import shadow
            await shadow.sync_dataset(dataset_id)
            return meta
        meta.pop("seal_artifacts_error", None)
        # 产物补齐成功 → 清掉历史"封板中止"标记，并同步训练可用性统计（B-21）。
        # 不清的话：列表/训练页仍按旧标记显示"未标注 / 封板中止"，
        # 而 data.yaml 其实已生成、可以训练，用户会看到自相矛盾的状态。
        meta.pop("seal_skipped_reason", None)
        names = payload.get("names") or []
        if names:
            meta["classes"] = list(names)
        try:
            boxes = int(sum(((payload.get("class_stats") or {}).get("boxes_by_class") or {}).values()) or 0)
        except Exception:
            boxes = 0
        if boxes:
            meta["label_count"] = boxes
            meta["has_labels"] = True
        meta["sealed_out"] = str(dataset_dir.relative_to(settings.DATA_DIR))
        meta["sealed_split"] = payload
        meta["label_validation"] = payload.get("label_validation")
        if payload.get("counts"):
            meta["split_counts"] = payload["counts"]
        if payload.get("sample_type_stats"):
            meta["sample_type_stats"] = payload["sample_type_stats"]
        await asyncio.to_thread(save_json_atomic, meta_path, meta)
        from src.db import shadow
        await shadow.sync_dataset(dataset_id)
        logger.info(f"dataset {dataset_id} seal artifacts backfilled: split={payload.get('counts')}")
        return meta

    async def _rename_dataset_identity(self, old_id: str, new_id: str) -> dict:
        """封板更名（名=id）：把数据集唯一标识从 ds_xxx 整体迁移到 {code}_{时间戳}_v{N}。
        同步迁移：磁盘目录、meta.dataset_id、标注任务绑定、上传包、桶账本、PG 影子库。
        返回更名后的 meta。
        """
        new_meta = await asyncio.to_thread(self._rename_dataset_identity_sync, old_id, new_id)
        # 影子库收口：更名 = 删旧行 + 写新行（只 upsert 新行会留下旧 id 的孤儿记录），
        # 且任务绑定的 dataset_id、桶账本引用都在同步侧改过，这里按真值文件重灌。
        from src.db import shadow
        await shadow.drop_dataset(old_id)
        await shadow.sync_dataset(new_id)
        await shadow.sync_buckets()
        for tid in await asyncio.to_thread(self._tasks_bound_to, new_id):
            await shadow.sync_task(tid)
        return new_meta

    @staticmethod
    def _tasks_bound_to(dataset_id: str) -> list:
        """扫描标注任务真值文件，返回绑定到该数据集的 task_id 列表。"""
        out = []
        try:
            root = settings.ANNOTATIONS_DIR
            if not root.exists():
                return out
            for tdir in root.iterdir():
                tf = tdir / "task.json"
                if not tf.is_file():
                    continue
                try:
                    m = load_json(tf)
                except Exception:  # noqa: BLE001
                    continue
                if m.get("dataset_id") == dataset_id:
                    out.append(m.get("task_id") or tdir.name)
        except Exception as e:  # noqa: BLE001
            logger.warning(f"scan tasks bound to {dataset_id} failed: {e}")
        return out

    def _rename_dataset_identity_sync(self, old_id: str, new_id: str) -> dict:
        old_dir = self.datasets_dir / old_id
        new_dir = self.datasets_dir / new_id
        if not old_dir.exists():
            raise ValueError(f"数据集 {old_id} 不存在")
        if new_id == old_id:
            return load_json(old_dir / "meta.json")
        if new_dir.exists():
            raise ValueError(f"目标数据集 {new_id} 已存在，无法更名")

        os.rename(str(old_dir), str(new_dir))

        # 1) meta.dataset_id 更新（新目录下的 meta.json）
        mp = new_dir / "meta.json"
        meta = load_json(mp) if mp.exists() else {}
        meta["dataset_id"] = new_id
        save_json_atomic(mp, meta)

        # 2) 同源上传包跟随（{old}.zip → {new}.zip）
        old_zip = settings.UPLOADS_DIR / f"{old_id}.zip"
        new_zip = settings.UPLOADS_DIR / f"{new_id}.zip"
        if old_zip.exists() and not new_zip.exists():
            os.rename(str(old_zip), str(new_zip))
        elif not old_zip.exists() and not new_zip.exists():
            logger.warning(
                f"rename {old_id} -> {new_id}: 原始上传包 {old_zip.name} 已不在 uploads，"
                "archive 将只改指针（文件本就不存在，去掉名后指回旧名更糟）"
            )

        # 2.5) 备份指针跟随（老 bug 修复，对所有任务类型生效）：
        #   - meta["archive"] 原先只改了磁盘上的 zip 文件名，字段还写着 {old}.zip →
        #     更名后 archive 指向一个不存在的文件；「导出原始包 / 回退备份」直接 404。
        #     真实事故：head_shoulder_..._v1 的 archive=ds_20260918_104516.zip，uploads 里已无此文件。
        #   - parent_dataset_id 原先只在上层封板分支里 setdefault，更名后没跟着落；
        #     它是「血缘起点」，必须等于改名前的 dataset_id。
        if meta.get("archive"):
            meta["archive"] = f"{new_id}.zip"
        if not meta.get("parent_dataset_id"):
            meta["parent_dataset_id"] = old_id
        save_json_atomic(mp, meta)

        # 3) 标注任务绑定跟随（task.json 里的 dataset_id）
        if settings.ANNOTATIONS_DIR.exists():
            for tdir in settings.ANNOTATIONS_DIR.iterdir():
                tf = tdir / "task.json"
                if tf.exists() and not tdir.name.startswith("."):
                    try:
                        m = load_json(tf)
                        if m.get("dataset_id") == old_id:
                            m["dataset_id"] = new_id
                            save_json_atomic(tf, m)
                    except Exception:  # noqa: BLE001
                        pass

        # 4) 桶账本引用跟随（receiving.members / sealed 快照对 dataset_id 的引用）
        try:
            bf = settings.DATA_DIR / "buckets.json"
            if bf.exists():
                b = load_json(bf)
                changed = False
                for mm in (b.get("models") or {}).values():
                    recv = mm.get("receiving") or {}
                    for member in recv.get("members") or []:
                        if member.get("dataset_id") == old_id:
                            member["dataset_id"] = new_id
                            changed = True
                    for snap in mm.get("sealed") or []:
                        if isinstance(snap, dict) and snap.get("dataset_id") == old_id:
                            snap["dataset_id"] = new_id
                            changed = True
                if changed:
                    save_json_atomic(bf, b)
        except Exception as e:  # noqa: BLE001
            logger.warning(f"rename {old_id}: bucket ledger update failed: {e}")

        # 5) 路径引用跟随：更名后新目录内 data.yaml 若仍带指向旧目录的 path 键，删除之
        #    （B-09：新封板产物已不写 path，ultralytics 自动按 yaml 所在目录解析；
        #     此处兜底处理更名前生成的旧 yaml，train/val 是相对路径，删掉 path 即可自愈）。
        #    meta 中记录的旧绝对路径字段（sealed_out 等）一并替换。
        old_prefix = str(old_dir.relative_to(settings.DATA_DIR))
        new_prefix = str(new_dir.relative_to(settings.DATA_DIR))
        try:
            for yf in new_dir.rglob("data.yaml"):
                try:
                    yd = _load_yaml(yf)
                    if yd and "path" in yd and old_prefix in str(yd.get("path", "")):
                        yd.pop("path")
                        _save_yaml(yf, yd)
                except Exception:  # noqa: BLE001
                    continue

            def _fix_path_refs(obj):
                """把指向旧数据集目录的相对路径改成新目录，返回是否发生修改。

                加 '/' 边界，避免误伤同前缀的其它数据集（如 ds_x 与 ds_x2）。
                """
                changed = False
                if isinstance(obj, dict):
                    for k, v in obj.items():
                        if isinstance(v, str) and (v == old_prefix or v.startswith(old_prefix + "/")):
                            obj[k] = new_prefix + v[len(old_prefix):]
                            changed = True
                        elif isinstance(v, (dict, list)):
                            if _fix_path_refs(v):
                                changed = True
                elif isinstance(obj, list):
                    for it in obj:
                        if _fix_path_refs(it):
                            changed = True
                return changed

            if _fix_path_refs(meta):
                save_json_atomic(mp, meta)

            # 6) 每图标注 JSON 与标注任务 items 的 image_path 跟随。
            #    前端按 /prod-api/static/{image_path} 取图；漏迁移会让封板更名后的
            #    数据集全部图片 404（表现为「数据集打不开图片」）。
            ann_dir = new_dir / "annotations"
            if ann_dir.exists():
                for af in ann_dir.glob("*.json"):
                    try:
                        doc = load_json(af)
                        if _fix_path_refs(doc):
                            save_json_atomic(af, doc)
                    except Exception:  # noqa: BLE001
                        continue
            if settings.ANNOTATIONS_DIR.exists():
                for tdir in settings.ANNOTATIONS_DIR.iterdir():
                    tf = tdir / "task.json"
                    if tdir.name.startswith(".") or not tf.is_file():
                        continue
                    try:
                        tm = load_json(tf)
                        if _fix_path_refs(tm):
                            save_json_atomic(tf, tm)
                    except Exception:  # noqa: BLE001
                        continue
        except Exception as e:  # noqa: BLE001
            logger.warning(f"rename {old_id}: path refs update failed: {e}")

        logger.info(f"dataset identity renamed: {old_id} -> {new_id}")
        return meta
    
    async def validate_dataset(self, dataset_id: str) -> dict:
        """重新执行标注格式校验（2.1），结果写入 meta 并返回（前端手动触发）"""
        dataset_dir = self.datasets_dir / dataset_id
        meta_path = dataset_dir / "meta.json"
        if not await asyncio.to_thread(lambda: meta_path.exists()):
            raise ValueError(f"Dataset {dataset_id} not found")

        # 分类数据集闸门：没有 labels/*.txt 可校验，且这里会把 label_validation 写回 meta
        # 造成「校验不适用」被当成结论，故直接拒绝（读 meta 不改文件）
        require_not_classify(dataset_dir, "validate")  # 只读判断（meta/data.yaml），不写盘

        def _run():
            meta = load_json(meta_path)
            # 数据集一律为 datasets/{dataset_id}（无 version 子目录）
            labels_dir = self._find_labels_dir(dataset_dir)
            if not labels_dir:
                # txt 已转换删除（一图一 JSON 为准），无 txt 可校验 → 视为通过
                validation = {
                    "status": "ok", "checked_files": 0, "lines_checked": 0,
                    "invalid_files": 0, "invalid_lines": 0, "errors": [],
                    "note": "labels 已并入每图 JSON（txt_to_json），无 txt 需校验",
                }
                meta["label_validation"] = validation
                save_json_atomic(meta_path, meta)
                return validation
            validation = self._validate_labels(labels_dir, len(meta.get("classes") or []))
            meta["label_validation"] = validation
            save_json_atomic(meta_path, meta)
            return validation

        validation = await asyncio.to_thread(_run)
        from src.db import shadow
        await shadow.sync_dataset(dataset_id)
        return validation

    async def delete_dataset(self, dataset_id: str):
        """删除数据集：目录改名标记 + 专用后台线程删磁盘，接口立即返回。
        同步清理桶账本（buckets.json）中该数据集的灌桶进度，防止只增不减。
        """
        dataset_dir = self.datasets_dir / dataset_id

        if not await asyncio.to_thread(lambda: dataset_dir.exists()):
            return None

        # 读 meta 拿到上传压缩包名 + 桶灌信息（先读，改名后目录名已变）
        meta_path = dataset_dir / "meta.json"
        archive_name = None
        model_id = None
        bucket_pending = 0
        bucket_sealed = 0
        if await asyncio.to_thread(lambda: meta_path.exists()):
            try:
                meta = await asyncio.to_thread(lambda: load_json(meta_path))
                archive_name = meta.get("archive")
                model_id = meta.get("model_id") or ""
                bucket_pending = int(meta.get("bucket_pending") or 0)
                bucket_sealed = int(meta.get("bucket_sealed") or 0)
            except Exception:
                pass

        # 清理桶账本：从 receiving.members 移除该数据集，减少 poured 计数
        if model_id and (bucket_pending > 0 or bucket_sealed > 0):
            try:
                bf = settings.DATA_DIR / "buckets.json"
                if bf.exists():
                    state = load_json(bf) or {"models": {}}
                    models = state.get("models") or {}
                    mst = models.get(model_id)
                    if mst:
                        recv = mst.get("receiving") or {}
                        # 从 members 中移除该数据集
                        members = recv.get("members") or []
                        removed_count = 0
                        new_members = []
                        for m in members:
                            if isinstance(m, dict) and m.get("dataset_id") == dataset_id:
                                removed_count += int(m.get("count") or 0)
                            else:
                                new_members.append(m)
                        recv["members"] = new_members
                        # 减少 poured 计数
                        if removed_count > 0:
                            recv["poured"] = max(0, int(recv.get("poured") or 0) - removed_count)
                        # 清理 sealed 快照中的引用
                        for snap in mst.get("sealed") or []:
                            if isinstance(snap, dict):
                                snap_members = snap.get("members") or []
                                snap["members"] = [
                                    m for m in snap_members
                                    if not (isinstance(m, dict) and m.get("dataset_id") == dataset_id)
                                ]
                    save_json_atomic(bf, state)
                    logger.info(
                        f"delete {dataset_id}: bucket cleanup model={model_id} "
                        f"removed={removed_count} poured={recv.get('poured', 0) if mst else 0}"
                    )
            except Exception as e:
                logger.warning(f"delete {dataset_id}: bucket cleanup failed: {e}")

        # 1) 同一卷内改名（瞬时元数据操作）→ 前端列表立刻看不到该数据集
        renamed = dataset_dir.with_name(f"{dataset_id}__deleting")
        renamed_ok = await asyncio.to_thread(_rename_dir, dataset_dir, renamed)

        # 2) 待删路径交给专用后台删除线程逐个处理，不等待
        targets = [renamed if renamed_ok else dataset_dir]
        if archive_name:
            targets.append(self.uploads_dir / archive_name)
        targets.append(self.uploads_dir / f"{dataset_id}.zip")
        _enqueue_deletion(targets)

        # 影子库收口：数据集行删除 + 桶账本按真值文件重灌（上方 members/poured 已就地改过）
        from src.db import shadow
        await shadow.drop_dataset(dataset_id)
        await shadow.sync_buckets()

        return {"ok": True, "message": f"Dataset {dataset_id} deleted"}

    async def delete_image(self, dataset_id: str, image_id: str):
        """删除数据集中的一张图片，同步清理其标注与同名标签文件。

        删除范围（同名字段全部清理，防止数据残留）：
        1. 图片文件（支持平铺 / train/val/test 划分，任意常见扩展名）；
        2. 每图 JSON 标注（annotations/{stem}.json）；
        3. 同名标签文件（labels 目录任意层级中的 {stem}.txt）；
        4. 预览缩略图（previews 下同名文件，best effort）。
        同时更新 meta 的 image_count。仅允许标注阶段且未灌桶/封板的数据集删除。
        """
        dataset_dir = self.datasets_dir / dataset_id
        meta_path = dataset_dir / "meta.json"

        def _sync():
            if not dataset_dir.exists():
                raise ValueError(f"数据集 {dataset_id} 不存在")
            meta = load_json(meta_path) if meta_path.exists() else {}
            if meta.get("status") != "prepared":
                raise ValueError("数据集尚未准备（prepare），无法删除图片")
            if meta.get("stage") == STAGE_SEALED:
                raise ValueError("数据集已封板（只读），无法删除图片")
            if meta.get("bucket_archived"):
                raise ValueError("数据集已归档入桶，无法删除图片")
            if int(meta.get("bucket_pending") or 0) + int(meta.get("bucket_sealed") or 0) > 0:
                raise ValueError("数据集已部分入桶，无法删除图片（需先解除归档）")

            # 数据集一律为 datasets/{dataset_id}（无 version 子目录）
            stem = Path(image_id).stem
            image_suffixes = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

            # 1) 图片文件（含划分子目录 train/val/test）
            #    只按候选名探测，避免 rglob 全目录遍历（千张图片时可差百倍耗时）
            removed = 0
            images_dir = self._find_images_dir(dataset_dir)
            for p in self._iter_same_stem(images_dir, stem, image_suffixes):
                try:
                    p.unlink()
                    removed += 1
                except OSError:
                    pass

            # 2) 每图 JSON 标注
            ann = dataset_dir / "annotations" / f"{stem}.json"
            if ann.exists():
                try:
                    ann.unlink()
                except OSError:
                    pass

            # 3) 同名标签文件（labels 目录平铺/划分结构）
            labels_dir = self._find_labels_dir(dataset_dir)
            for p in self._iter_same_stem(labels_dir, stem, {".txt"}):
                try:
                    p.unlink()
                except OSError:
                    pass

            # 4) 预览缩略图（best effort）
            for p in self._iter_same_stem(
                dataset_dir / "previews", stem, image_suffixes | {".txt", ".json"}
            ):
                try:
                    p.unlink()
                except OSError:
                    pass

            if removed == 0:
                raise ValueError(f"图片 {image_id} 不存在于数据集 {dataset_id}")

            meta["image_count"] = max(0, int(meta.get("image_count") or 0) - 1)
            save_json_atomic(meta_path, meta)
            logger.info(f"delete_image {dataset_id}: {stem} removed, image_count={meta['image_count']}")
            return {
                "deleted": True,
                "image_id": stem,
                "image_count": int(meta["image_count"]),
                # 供影子库收口使用（对外响应前会剔除）
                "annotation_task_id": meta.get("annotation_task_id"),
            }

        result = await asyncio.to_thread(_sync)
        # 影子库收口：image_count 变化 + 关联标注任务里该图行移除
        from src.db import shadow
        await shadow.sync_dataset(dataset_id)
        tid = result.pop("annotation_task_id", None)
        if tid:
            await shadow.remove_task_item(tid, result.get("image_id") or image_id)
        return result

    @staticmethod
    def _iter_same_stem(scan_dir, stem, suffixes):
        """按候选名探测与 stem 同名的文件（支持平铺 + 一层划分子目录），避免 rglob 全目录遍历。

        目录不存在返回空；顶层未命中时才枚举子目录（train/val/test 等划分结构）。
        glob 的 "." 是任意字符通配，必须用 p.stem 精确过滤（如 stem=xxx 时
        glob("xxx.*") 会命中 "xxx_aug1.jpg"，需排除）。
        """
        if not scan_dir or not scan_dir.is_dir():
            return []
        matched = [
            p
            for p in scan_dir.glob(f"{stem}.*")
            if p.is_file() and p.stem == stem and p.suffix.lower() in suffixes
        ]
        if not matched:
            for sub in scan_dir.iterdir():
                if sub.is_dir():
                    matched += [
                        p
                        for p in sub.glob(f"{stem}.*")
                        if p.is_file() and p.stem == stem and p.suffix.lower() in suffixes
                    ]
        return matched

    async def export_annotated_dataset(self, dataset_id: str, version: str = "v1"):
        """导出标注后的数据集"""
        # 获取数据集目录（数据集一律为 datasets/{dataset_id}，无 version 子目录）
        dataset_dir = self.datasets_dir / dataset_id
        # 导出标注后的数据集
        if not await asyncio.to_thread(lambda: dataset_dir.exists()):
            return None
        
        # 创建临时ZIP文件
        def _create_zip():
            temp_zip = tempfile.NamedTemporaryFile(delete=False, suffix='.zip')
            temp_zip_path = temp_zip.name
            temp_zip.close()
            
            with zipfile.ZipFile(temp_zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
                # 分类数据集：没有 images//labels/，按"类别文件夹"原样打包（train/<类别>/…），
                # 否则下方通用分支会导出一个只有 data.yaml 的空包（导出按钮点了像坏了）
                if dataset_task(dataset_dir) == "classify":
                    for _split in ("train", "val"):
                        _sd = dataset_dir / _split
                        if not _sd.is_dir():
                            continue
                        for _f in sorted(_sd.rglob("*")):
                            if _f.is_file():
                                zipf.write(_f, f"{_split}/{_f.relative_to(_sd).as_posix()}")
                    _y = dataset_dir / "data.yaml"
                    if _y.exists():
                        zipf.write(_y, "data.yaml")
                    return temp_zip_path
                images_dir = self._find_images_dir(dataset_dir)
                labels_dir = self._find_labels_dir(dataset_dir)

                # 判断是否已有 train/val/test 划分结构
                split_dirs = ["train", "val", "test"] if images_dir else []
                has_split = images_dir is not None and any(
                    (images_dir / s).exists() for s in split_dirs
                )

                if has_split:
                    # 已划分：打包为 {split}/images 与 {split}/labels 结构
                    for split in split_dirs:
                        split_img = images_dir / split
                        if split_img.exists():
                            for f in sorted(split_img.rglob("*")):
                                if f.is_file():
                                    zipf.write(f, f"{split}/images/{f.name}")
                        split_lbl = labels_dir / split if labels_dir else None
                        if split_lbl is not None and split_lbl.exists():
                            for f in sorted(split_lbl.rglob("*")):
                                if f.is_file():
                                    zipf.write(f, f"{split}/labels/{f.name}")
                    # 生成匹配 zip 结构的 data.yaml（train/val/test 下都有 images 和 labels）
                    zip_yaml = {"path": ""}
                    for split in split_dirs:
                        if (images_dir / split).exists():
                            zip_yaml[split] = f"{split}/images"
                    src_yaml = dataset_dir / "data.yaml"
                    if src_yaml.exists():
                        try:
                            with open(src_yaml, "r", encoding="utf-8") as _f:
                                src = yaml.safe_load(_f) or {}
                            zip_yaml["nc"] = src.get("nc", 0)
                            zip_yaml["names"] = src.get("names", [])
                        except Exception:
                            pass
                    # task 一律带上（所有类型，封没封板都一样）：导出包再导入时靠它
                    # 声明任务类型。OBB 与分割四边形行同形（9 列），丢了 task 会被误读成分割。
                    # dataset_task 内部 meta.json 优先、data.yaml 兜底、缺省 detect。
                    zip_yaml["task"] = dataset_task(dataset_dir)
                    zipf.writestr("data.yaml", yaml.dump(zip_yaml, allow_unicode=True))
                else:
                    # 未划分：平铺打包 images/ 与 labels/
                    if images_dir:
                        for img_file in images_dir.rglob("*"):
                            if img_file.is_file():
                                arcname = img_file.relative_to(dataset_dir)
                                zipf.write(img_file, arcname)
                    if labels_dir:
                        for label_file in labels_dir.rglob("*"):
                            if label_file.is_file():
                                arcname = label_file.relative_to(dataset_dir)
                                zipf.write(label_file, arcname)
                    # 未划分：data.yaml 原样打包，但 task 一律补上（所有类型）——
                    # 存量数据集的 yaml 可能没有 task 字段，导出包再导入时不能丢任务声明
                    data_yaml = dataset_dir / "data.yaml"
                    if data_yaml.exists():
                        try:
                            _src = yaml.safe_load(data_yaml.read_text(encoding="utf-8")) or {}
                            if str(_src.get("task") or "").strip().lower() not in ("detect", "segment", "obb"):
                                _src["task"] = dataset_task(dataset_dir)
                                zipf.writestr("data.yaml", yaml.dump(_src, allow_unicode=True))
                            else:
                                zipf.write(data_yaml, "data.yaml")
                        except Exception:
                            zipf.write(data_yaml, "data.yaml")
                    else:
                        # 连 data.yaml 都没有（纯图包）：补一份最小声明，导入侧可据此预选任务类型
                        zipf.writestr("data.yaml", yaml.dump({"task": dataset_task(dataset_dir)}, allow_unicode=True))
            
            return temp_zip_path
        
        zip_path = await asyncio.to_thread(_create_zip)
        return zip_path

    # ================= 桶灌（B 系列）：按模型滚动灌桶，满 SEAL_MIN_IMAGES 自动封板 =================
    # 业务规则（与用户确认）：
    #   - A 包（标注前原料）与 B 桶（成品数据集）分离：A 包在 datasets/ds_xxx 标注，
    #     封板产物生成**独立成品数据集** datasets/ds_auto_{ts}（stage=sealed，命名 {模型code}_v{N}）
    #   - 一个 A 包全部标注完成（每图 JSON 有框）后，数据按 FIFO 灌入所属模型最小编号未满桶
    #   - 桶累计 >= settings.SEAL_MIN_IMAGES 自动封板并产出 v{N} 快照；
    #     超出部分（最后一个包的剩余图）自动滚入下一桶 B{N+1}——即「A2 拆开补 B1，剩的进下一桶」
    #   - 只增不减：已灌入桶的数据不重排、不调出

    def _load_bucket_state(self) -> dict:
        path = settings.DATA_DIR / "buckets.json"
        if not path.exists():
            return {"models": {}}  # 首次：正常
        try:
            data = load_json(path)
        except json.JSONDecodeError as e:
            logger.error(f"buckets.json JSON 损坏，拒绝加载以防覆盖: {e}")
            raise
        except Exception as e:
            logger.warning(f"buckets.json 加载失败: {type(e).__name__}: {e}")
            raise
        if not isinstance(data, dict):
            return {"models": {}}
        data.setdefault("models", {})
        return data

    def _save_bucket_state(self, state: dict):
        path = settings.DATA_DIR / "buckets.json"
        # 写前备份：原文件存在则保留最后已知良好状态
        if path.exists():
            try:
                shutil.copy2(path, path.with_suffix(".json.bak"))
            except Exception as e:
                logger.warning(f"buckets.json 备份失败（继续写）: {type(e).__name__}: {e}")
        # 原子写：先 .tmp 再 os.replace
        tmp_fd, tmp_path = tempfile.mkstemp(suffix=".json", dir=str(path.parent), prefix=".buckets_")
        try:
            with os.fdopen(tmp_fd, "w", encoding="utf-8") as f:
                json.dump(state, f, indent=2, ensure_ascii=False)
            os.replace(tmp_path, path)
        except Exception:
            try:
                os.unlink(tmp_path)
            except Exception:
                pass
            raise

    def _model_code_of(self, model_id: str) -> str:
        try:
            mcfg = load_json(settings.REGISTRY_DIR / model_id / "model.json")
            return mcfg.get("model_code") or model_id
        except Exception:
            return model_id

    def _pick_images_for_seal(self, dataset_dir: Path, pkg_meta: dict, take: int) -> list:
        """从源包选择 take 张「已有框标注」且未封存过的图（文件名升序，FIFO 确定性）。
        返回记录列表：{image_id, img_abs, width, height, boxes, sample_type}
        """
        sealed_stems = set(pkg_meta.get("sealed_stems") or [])
        img_index = {}
        images_dir = dataset_dir / "images"
        if images_dir.exists():
            for s in ("train", "val", "test"):
                d = images_dir / s
                if d.is_dir():
                    for f in d.iterdir():
                        if f.is_file() and f.suffix.lower() in IMG_SUFFIX:
                            img_index.setdefault(f.stem, f)
            for f in images_dir.iterdir():
                if f.is_file() and f.suffix.lower() in IMG_SUFFIX:
                    img_index.setdefault(f.stem, f)
        records = []
        ann_dir = dataset_dir / "annotations"
        if not ann_dir.exists():
            return []
        for p in sorted(ann_dir.glob("*.json")):
            if len(records) >= take:
                break
            if p.stem in sealed_stems:
                continue
            try:
                data = load_json(p)
            except Exception:
                continue
            boxes = data.get("boxes")
            if not boxes:
                continue
            img_abs = img_index.get(p.stem) or img_index.get(str(data.get("image_id", "")))
            if img_abs is None:
                continue
            records.append({
                "image_id": p.stem,
                "img_abs": img_abs,
                "width": data.get("width") or 1,
                "height": data.get("height") or 1,
                "boxes": boxes,
                "sample_type": data.get("sample_type"),
            })
        return records[:take]

    def _copy_records_flat(self, work: Path, picks: list):
        """把选中的多包图片/标注平铺到暂存目录（跨包文件重名 → 统一加序号前缀）"""
        wimg = work / "images"
        wann = work / "annotations"
        wimg.mkdir(parents=True, exist_ok=True)
        wann.mkdir(parents=True, exist_ok=True)
        idx = 0
        for dataset_id, records in picks:
            for rec in records:
                uniq = f"p{idx:04d}_{rec['image_id']}"
                ext = rec["img_abs"].suffix.lower() or ".jpg"
                shutil.copy2(rec["img_abs"], wimg / f"{uniq}{ext}")
                save_json_atomic(wann / f"{uniq}.json", {
                    "image_id": uniq,
                    "width": rec["width"],
                    "height": rec["height"],
                    "boxes": rec["boxes"],
                    "sample_type": rec.get("sample_type"),
                    "ai_annotated": True,
                    "from_bucket": dataset_id,
                })
                idx += 1

    def _create_bucket_snapshot(self, model_id: str, mst: dict, picks: list,
                                fallback_classes: list) -> dict:
        """封板产物：独立成品数据集 datasets/ds_auto_{ts}（无 v1 层，直接
        images/{train,val,test} + labels/{train,val,test} + data.yaml + meta.json）。
        复用 _build_training_artifacts 生成划分与 YOLO txt。
        picks: [(dataset_id, [records])]，records 已按 FIFO 排好。
        """
        sv = int(mst.get("bucket_version_count") or 0) + 1
        # 名=id：桶封板快照目录直接以 {code}_{封板时间戳}_v{N} 命名（与手动封板同规则）
        code = self._model_code_of(model_id)
        seal_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        base = f"{code}_{seal_ts}_v{sv}" if code else f"ds_v{sv}"
        ds_id = base
        n = 0
        while (self.datasets_dir / ds_id).exists():
            n += 1
            ds_id = f"{base}_{n}"
        ds_dir = self.datasets_dir / ds_id
        ds_dir.mkdir(parents=True, exist_ok=True)

        ratio = {"train": 0.7, "val": 0.15, "test": 0.15}
        names = self._resolve_seal_names({"model_id": model_id, "classes": fallback_classes}) or fallback_classes
        if not names:
            names = ["class_0"]

        work = Path(tempfile.mkdtemp(prefix="_bucket_", dir=str(settings.DATA_DIR)))
        try:
            self._copy_records_flat(work, picks)
            payload = self._build_training_artifacts(
                work, {"model_id": model_id, "classes": names}, ratio, ds_dir
            )
        finally:
            shutil.rmtree(work, ignore_errors=True)

        code = self._model_code_of(model_id)  # noqa: F841（上面已取用）
        now = datetime.now().isoformat()
        seal_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        meta = {
            "dataset_id": ds_id,
            "filename": f"v{sv}",
            "archive": None,
            "size": _dir_size(ds_dir),
            "uploaded_at": now,
            "status": "prepared",
            "stage": STAGE_SEALED,
            "training_status": TRAIN_STATUS_INCOMPLETE,
            "sealed_at": now,
            "trained_at": None,
            "last_trained_round": 0,
            "model_id": model_id,
            # 快照继承来源模型的算法库归属，保证训练产出仍能定位到库
            "library_root_id": self._library_root_id_of(model_id),
            "image_count": payload.get("total", 0),
            "label_count": payload.get("total", 0),
            "has_labels": True,
            "version": "",
            "classes": names,
            "split_ratio": ratio,
            "split_counts": payload.get("counts"),
            "label_validation": payload.get("label_validation"),
            "sample_type_stats": payload.get("sample_type_stats"),
            "sealed_version": f"v{sv}",
            "sealed_version_count": 1,
            "sealed_out": str(ds_dir.relative_to(settings.DATA_DIR)),
            "display_name": f"{code}_{seal_ts}_v{sv}",
            "is_bucket_snapshot": True,
            "bucket_index": sv,
        }
        # 桶封板快照输出到独立 ds_dir，_build_training_artifacts 只写
        # images/{train,val,test} + labels/{train,val,test} + data.yaml；每图 JSON
        # 只存在于临时 work 目录（finally 里已删）。缺 annotations/*.json 时标注页、
        # 抽查、导出都读不到框，表现为「有 labels 标注文件却只有图片」。
        # 仅在目标目录确实没有每图 JSON 时反填，绝不覆盖人工微调过的框。
        ann_out = ds_dir / "annotations"
        if not ann_out.exists() or not any(ann_out.glob("*.json")):
            try:
                conv = self._import_labels_txt_to_json(ds_dir, None)
                logger.info(f"bucket seal {ds_id}: txt->json {conv}")
            except Exception as e:  # noqa: BLE001
                logger.warning(f"bucket seal {ds_id}: txt->json failed: {e}")

        save_json_atomic(ds_dir / "meta.json", meta)
        logger.info(
            f"bucket seal {model_id}: v{sv} -> {ds_id} images={meta['image_count']} "
            f"counts={payload.get('counts')} names={names}"
        )
        return {"version": f"v{sv}", "dataset_id": ds_id, "images": meta["image_count"], "sealed_at": now}

    def _seal_receiving_bucket(self, model_id: str, mst: dict) -> dict | None:
        """对当前接收桶执行一次封板：FIFO 取满 SEAL_MIN_IMAGES 张，最后一个包截断，
        未取完的剩余量滚入下一接收桶。返回封板快照信息；无图可封时重置桶返回 None。
        """
        recv = mst["receiving"]
        need = seal_threshold_for(model_id)
        if need <= 0 or recv["poured"] < need:
            return None
        picks = []          # [(dataset_id, [records])]
        leftover = []       # 剩余 → 下一桶
        remaining_need = need
        fallback_classes = []
        for m in recv["members"]:
            if remaining_need <= 0:
                leftover.append(m)
                continue
            ds_dir = self.datasets_dir / m["dataset_id"]
            meta_path = ds_dir / "meta.json"
            pkg_meta = load_json(meta_path) if meta_path.exists() else {}
            # 数据集一律为 datasets/{dataset_id}（无 version 子目录）
            take = min(m["count"], remaining_need)
            records = self._pick_images_for_seal(ds_dir, pkg_meta, take)
            consumed = len(records)
            if consumed > 0:
                if not fallback_classes:
                    fallback_classes = list(pkg_meta.get("classes") or [])
                picks.append((m["dataset_id"], records))
            # 更新源包封存账本（只增不减：已封存的图不再回流出）
            pkg_meta["bucket_sealed"] = int(pkg_meta.get("bucket_sealed") or 0) + consumed
            pkg_meta["bucket_pending"] = max(0, int(pkg_meta.get("bucket_pending") or 0) - consumed)
            pkg_stems = list(pkg_meta.get("sealed_stems") or [])
            pkg_stems.extend(r["image_id"] for r in records)
            pkg_meta["sealed_stems"] = pkg_stems[-2000:]
            pkg_meta["bucket_index"] = int(recv["index"])
            if meta_path.exists():
                save_json_atomic(meta_path, pkg_meta)
            remaining_need -= consumed
            m_remain = m["count"] - consumed
            if m_remain > 0:
                leftover.append({"dataset_id": m["dataset_id"], "count": m_remain})
        if not picks:
            # 异常兜底：账本有量但取不到图 → 重置当前桶，避免死循环
            logger.warning(f"bucket seal {model_id}: no images picked, reset bucket")
            mst["receiving"] = {"index": int(recv["index"]) + 1, "poured": 0, "members": []}
            return None
        snap = self._create_bucket_snapshot(model_id, mst, picks, fallback_classes)
        mst["bucket_version_count"] = int(mst.get("bucket_version_count") or 0) + 1
        mst.setdefault("sealed", []).append(snap)
        # 下一接收桶：剩余图滚动 + 桶号递增
        leftover_poured = sum(x["count"] for x in leftover)
        mst["receiving"] = {
            "index": int(recv["index"]) + 1,
            "poured": leftover_poured,
            "members": leftover,
        }
        self._save_bucket_state(self._bucket_state)
        return snap

    def _advance_buckets_sync(self) -> dict:
        """灌桶同步核心：扫描标完未归档源包 → FIFO 灌桶 → 满 settings.SEAL_MIN_IMAGES 连环自动封板。
        幂等：重复调用不重复灌/封。返回本次变更摘要。
        """
        if settings.SEAL_MIN_IMAGES <= 0 and not any(
                v > 0 for v in settings.SEAL_THRESHOLDS_PER_MODEL.values()):
            return {"poured": [], "sealed": [], "skipped": 0, "note": "SEAL_MIN_IMAGES=0 关闭"}
        state = self._load_bucket_state()
        self._bucket_state = state
        models_state = state.setdefault("models", {})
        poured_events, sealed_events = [], []
        pending_review = []  # 标完但未按「审核通过」的包：不灌桶，前端据此展示待审核
        skipped = 0
        state_dirty = False  # 本轮是否真改了桶账本（灌桶/封板/归档/新建接收桶）
        try:
            # 1) 候选源包：已准备、标注阶段、归属模型、未归档
            groups = {}
            for dataset_dir in self.datasets_dir.iterdir():
                if not dataset_dir.is_dir() or "__deleting" in dataset_dir.name:
                    continue
                meta_path = dataset_dir / "meta.json"
                if not meta_path.exists():
                    continue
                try:
                    meta = load_json(meta_path)
                except Exception:
                    continue
                if meta.get("role") == "test":  # B-44：测试集不参与灌桶
                    continue
                # 分类数据集不灌桶：灌桶只累加计数，真正取图在封板时按 annotations/*.json
                # 抽取（_pick_images_for_seal），classify 没有标注文件 → 灌进去只会把
                # bucket_pending/archived 写脏、占掉桶容量却永远封不出成品。
                # 这里静默跳过而不是 400：advance_buckets 是扫全部数据集的批量接口，
                # 为一个分类数据集整体报错会连带同库其他检测数据集灌不了桶。
                if str(meta.get("task") or "").strip().lower() == "classify":
                    continue
                model_id = str(meta.get("model_id") or "")
                if not model_id:
                    continue
                if meta.get("status") != "prepared":
                    continue
                if meta.get("stage") not in (STAGE_ANNOTATING, STAGE_COLLECTING):
                    continue
                if meta.get("bucket_archived"):
                    continue
                total = int(meta.get("image_count") or 0)
                if total <= 0:
                    continue
                groups.setdefault(model_id, []).append(
                    (dataset_dir.name, meta, dataset_dir, total, meta_path)
                )
            # 2) 按模型处理（组内按上传时间 FIFO）
            for model_id, pkgs in groups.items():
                pkgs.sort(key=lambda x: str(x[1].get("uploaded_at", "")))
                if model_id not in models_state:
                    models_state[model_id] = {"bucket_version_count": 0, "receiving": None, "sealed": []}
                    state_dirty = True
                mst = models_state[model_id]
                if not mst.get("receiving"):
                    mst["receiving"] = {"index": 1, "poured": 0, "members": []}
                    state_dirty = True
                for dataset_id, meta, version_dir, total, meta_path in pkgs:
                    annotated = self._count_annotated_files(version_dir)
                    if annotated < total:
                        skipped += 1
                        continue  # 未全部标注完成（存在标注 JSON 的图不足），等下一轮
                    if not meta.get("review_approved"):
                        # 人工审核门槛：标注完成但未点「审核通过」→ 暂不灌桶，保持可编辑
                        pending_review.append(dataset_id)
                        skipped += 1
                        continue
                    sealed_n = int(meta.get("bucket_sealed") or 0)
                    pending_n = int(meta.get("bucket_pending") or 0)
                    if sealed_n + pending_n >= total:
                        # 已全部入池：标记归档（只读展示），不再参与后续灌桶
                        if not meta.get("bucket_archived"):
                            meta["bucket_archived"] = True
                            meta["bucket_archived_at"] = datetime.now().isoformat()
                            meta["bucket_index"] = meta.get("bucket_index") or mst["receiving"]["index"]
                            save_json_atomic(meta_path, meta)
                            state_dirty = True
                            logger.info(f"bucket: {dataset_id} fully poured -> archived B{meta['bucket_index']}")
                        continue
                    pour_n = total - sealed_n - pending_n
                    recv = mst["receiving"]
                    recv["poured"] += pour_n
                    if recv["members"] and recv["members"][-1]["dataset_id"] == dataset_id:
                        recv["members"][-1]["count"] += pour_n
                    else:
                        recv["members"].append({"dataset_id": dataset_id, "count": pour_n})
                    meta["bucket_pending"] = pending_n + pour_n
                    meta["bucket_index"] = int(recv["index"])
                    meta["bucket_poured_at"] = datetime.now().isoformat()
                    save_json_atomic(meta_path, meta)
                    state_dirty = True
                    poured_events.append({
                        "model_id": model_id, "dataset_id": dataset_id,
                        "bucket_index": int(recv["index"]), "count": pour_n,
                    })
                    logger.info(
                        f"bucket: pour {dataset_id} +{pour_n} -> B{recv['index']} "
                        f"(total {recv['poured']}/{seal_threshold_for(model_id)})"
                    )
                    # 3) 满则连环封板（剩余超过该库门槛时可能连续产出多个版本）
                    while mst["receiving"]["poured"] >= seal_threshold_for(model_id):
                        snap = self._seal_receiving_bucket(model_id, mst)
                        if not snap:
                            break
                        sealed_events.append({"model_id": model_id, **snap})
                        state_dirty = True
        finally:
            # 只在真有变更时落盘：空转轮（无灌/无封/无归档）若也重写 buckets.json，
            # 会刷新其 mtime → 打掉 list_datasets 的签名缓存。后台 bucket_poll_loop
            # 每 60s 强制灌桶一次，正是「列表缓存永远命中不了、每次打开都全量重扫」的主因。
            if state_dirty:
                self._save_bucket_state(state)
            self._bucket_state = None
        return {"poured": poured_events, "sealed": sealed_events, "skipped": skipped,
                "pending_review": pending_review}

    async def advance_buckets(self, force: bool = False) -> dict:
        """按模型滚动灌桶（幂等）：A 包「标完 + 审核通过」后灌桶，满 settings.SEAL_MIN_IMAGES 自动封板出成品数据集。
        供前端在数据集页加载 / 标注完成返回时调用。

        节流：_ADVANCE_MIN_INTERVAL 秒内的重复调用直接返回上次结果（force=True 跳过）。
        灌桶本身幂等，短时间内重跑既没用，又会把 meta.json / buckets.json 的 mtime
        刷新掉、令 list_datasets 的签名缓存失效 —— 那才是「切回数据集页要转圈」的主因。
        真正需要立刻生效的场景（审核通过、封板、撤回）走各自的接口，不受此节流影响。
        """
        now = time.time()
        with _ADVANCE_LOCK:
            if (not force and _ADVANCE_STATE["result"] is not None
                    and now - _ADVANCE_STATE["ts"] < _ADVANCE_MIN_INTERVAL):
                logger.info("advance_buckets: throttled (%.0fs since last run)", now - _ADVANCE_STATE["ts"])
                return _ADVANCE_STATE["result"]

        def _locked():
            with _BUCKET_LOCK:
                return self._advance_buckets_sync()
        events = await asyncio.to_thread(_locked)
        # 影子库收口：灌桶/封板会改桶账本 + 源包 meta + 新建快照数据集，
        # 同步侧拿不到受影响 id，用 mtime 水位扫一遍（未变动的文件不写库）
        from src.db import shadow
        await shadow.sync_buckets()
        await shadow.refresh_all_datasets()
        with _ADVANCE_LOCK:
            _ADVANCE_STATE["ts"] = time.time()
            _ADVANCE_STATE["result"] = events
        return events

    def _purge_library_buckets_sync(self, root_id: str) -> int:
        """删库时清理桶账本（N-1 ghost bucket）：库根 + 库内版本模型的桶记录一并移除。

        必须在模型目录删除**之前**调用：删后 registry 里已查不到版本记录，
        就无法把库内版本模型的 id 反查回库根，账本会留下永远清不掉的死键。
        返回实际清掉的桶记录条数。
        """
        state = self._load_bucket_state()
        models = state.get("models") or {}
        doomed = set()
        for mid in models:
            if mid == root_id or self._library_root_id_of(mid) == root_id:
                doomed.add(mid)
        for mid in doomed:
            models.pop(mid, None)
        if doomed:
            self._save_bucket_state(state)
            logger.info(f"purge buckets: library={root_id} removed={sorted(doomed)}")
        return len(doomed)

    async def purge_library_buckets(self, root_id: str) -> int:
        """删库联动：清掉该库在桶账本（buckets.json）里的灌桶/封板记录。

        数据集本身不动（去向由删库守卫的 unbind / transfer 决定），只清库级桶进度，
        避免 GET /datasets 的 buckets 里出现已删除库的 ghost 进度条。
        """
        def _locked():
            with _BUCKET_LOCK:
                return self._purge_library_buckets_sync(root_id)
        removed = await asyncio.to_thread(_locked)
        if removed:
            from src.db import shadow
            await shadow.sync_buckets()
        return removed

    async def approve_review(self, dataset_id: str) -> dict:
        """审核通过：人工确认标注无误后标记，之后才允许自动灌桶/封板。
        标注完成的包在未确认前保持可编辑（不被灌桶归档）。
        """
        def _approve_sync():
            ds_dir = self.datasets_dir / dataset_id
            meta_path = ds_dir / "meta.json"
            if not meta_path.exists():
                raise ValueError(f"数据集 {dataset_id} 不存在")
            meta = load_json(meta_path)
            _ensure_stage_fields(meta)
            # 分类数据集闸门：没有标注文件可审核，这里会把 review_approved 写成已通过，
            # 让 classify 数据集看起来「标注审核完成」，误导后续灌桶/封板判断。
            require_not_classify(ds_dir, "approve", meta)
            if meta.get("bucket_archived"):
                raise ValueError("该数据集已灌桶归档，无需审核确认；如需修改请使用「撤回」")
            if meta.get("review_approved"):
                return meta
            total = int(meta.get("image_count") or 0)
            annotated = self._count_annotated_files(ds_dir)
            if total and annotated < total:
                raise ValueError(f"标注未完成（{annotated}/{total}），请全部标注后再确认审核")
            meta["review_approved"] = True
            meta["review_approved_at"] = datetime.now().isoformat()
            save_json_atomic(meta_path, meta)
            logger.info(f"review: {dataset_id} approved -> eligible for bucket pour")
            return meta
        result = await asyncio.to_thread(_approve_sync)
        from src.db import shadow
        await shadow.sync_dataset(dataset_id)
        return result

    async def unpour_bucket(self, dataset_id: str) -> dict:
        """撤回（解封 A 包）：把「已灌入接收桶但尚未封板」的图片从桶账本退回，
        数据集恢复可编辑状态。已有图片封入快照（bucket_sealed>0）的包不可撤回。
        """
        def _unpour_sync():
            ds_dir = self.datasets_dir / dataset_id
            meta_path = ds_dir / "meta.json"
            if not meta_path.exists():
                raise ValueError(f"数据集 {dataset_id} 不存在")
            meta = load_json(meta_path)
            sealed_n = int(meta.get("bucket_sealed") or 0)
            if sealed_n > 0:
                raise ValueError(
                    f"该数据集已有 {sealed_n} 张图封入快照（不可变），无法撤回；"
                    f"仅未封板的灌桶量可退回编辑"
                )
            model_id = str(meta.get("model_id") or "")
            with _BUCKET_LOCK:
                state = self._load_bucket_state()
                mst = (state.get("models") or {}).get(model_id) if model_id else None
                if mst:
                    recv = mst.get("receiving") or {}
                    members = recv.get("members") or []
                    keep = [m for m in members if m.get("dataset_id") != dataset_id]
                    removed = (
                        sum(int(m.get("count") or 0) for m in members)
                        - sum(int(m.get("count") or 0) for m in keep)
                    )
                    if removed > 0:
                        recv["members"] = keep
                        recv["poured"] = max(0, int(recv.get("poured") or 0) - removed)
                        mst["receiving"] = recv
                        logger.info(f"unpour: {dataset_id} 退回 {removed} 张（B{recv.get('index')}）")
                self._save_bucket_state(state)
            meta["bucket_pending"] = 0
            meta["bucket_archived"] = False
            meta.pop("bucket_archived_at", None)
            meta["review_approved"] = False
            meta.pop("review_approved_at", None)
            save_json_atomic(meta_path, meta)
            return meta
        result = await asyncio.to_thread(_unpour_sync)
        # 影子库收口：撤回同时改了桶账本与数据集 meta
        from src.db import shadow
        await shadow.sync_buckets()
        await shadow.sync_dataset(dataset_id)
        return result

    async def bucket_poll_loop(self, poll_seconds: int | None = None) -> None:
        """后台自动调整（B 系列）轮询：定时扫描标完未归档的 A 包 → 自动灌桶/封板。
        与前端手动触发共用同一把线程锁（_BUCKET_LOCK），并发重复调用天然幂等。
        """
        interval = settings.BUCKET_POLL_SECONDS if poll_seconds is None else poll_seconds
        if interval <= 0:
            logger.info("bucket poll disabled (BUCKET_POLL_SECONDS=0)")
            return
        logger.info(f"bucket poll started, interval={interval}s")
        while True:
            record_heartbeat("bucket_poll")
            try:
                # force=True：后台定时任务按自己的节奏跑，不被前端的节流窗口挡掉
                # （否则用户刚好在页面上刷新时，这一轮轮询会被判定为 throttled 而跳过）
                res = await self.advance_buckets(force=True)
                if res.get("poured") or res.get("sealed"):
                    logger.info(
                        f"bucket poll: poured={len(res['poured'])} "
                        f"sealed={[(s['version'], s['images']) for s in res['sealed']]}"
                    )
            except asyncio.CancelledError:
                raise
            except Exception as e:
                logger.warning(f"bucket poll: advance_buckets failed: {e}")
                record_error("bucket_poll", e)
            await asyncio.sleep(interval)

    async def seal_poll_loop(self, poll_seconds: int | None = None) -> None:
        """P1 封板时间窗口兜底轮询：定时扫描"已准备但超期未封板"的数据集自动封板。
        数量门槛与时间窗口先达者生效；仅对已标注数据执行，避免空数据封板。
        """
        interval = settings.SEAL_POLL_SECONDS if poll_seconds is None else poll_seconds
        if interval <= 0 or settings.SEAL_MAX_DAYS <= 0:
            logger.info("seal poll disabled (SEAL_POLL_SECONDS=0 or SEAL_MAX_DAYS=0)")
            return
        logger.info(f"seal poll started (time-window={settings.SEAL_MAX_DAYS}天), interval={interval}s")
        while True:
            record_heartbeat("seal_poll")
            try:
                due = await self._collect_due_seal_datasets()
                if due:
                    logger.info(f"seal poll: {len(due)} 数据集超期，自动封板: {due}")
                    for dataset_id in due:
                        try:
                            await self.seal_dataset(dataset_id, force=True)
                            logger.info(f"seal poll: dataset {dataset_id} auto-sealed (time-window)")
                        except Exception as e:  # noqa: BLE001
                            logger.warning(f"seal poll: dataset {dataset_id} auto-seal failed: {e}")
            except asyncio.CancelledError:
                raise
            except Exception as e:
                logger.warning(f"seal poll: scan failed: {e}")
                record_error("seal_poll", e)
            await asyncio.sleep(interval)

    async def _collect_due_seal_datasets(self) -> list:
        """扫描未封板数据集：status=prepared（已准备）且 prepared_at 超期 → 待自动封板。
        仅统计有标注的数据集（has_labels/label_count/JSON 标注任一存在），避免空数据误封。
        """
        ds_dir = self.datasets_dir
        if not await asyncio.to_thread(lambda: ds_dir.exists()):
            return []
        due_ids = []
        for d in sorted(await asyncio.to_thread(lambda: list(ds_dir.iterdir()))):
            if not d.is_dir():
                continue
            meta_path = d / "meta.json"
            if not await asyncio.to_thread(lambda: meta_path.exists()):
                continue
            meta = await asyncio.to_thread(load_json, meta_path)
            _ensure_stage_fields(meta)
            # 分类数据集不参与自动封板：分类封板是**一次性**语义（封完即改名、且不支持 v2/v3），
            # 由用户在看得到 train/val 结果时手动触发；自动封板走 seal_dataset(force=True)
            # 会在后台悄悄把目录改名，用户再点封板只会拿到"已封板"400。
            # 且分类数据集 has_labels/label_count 恒为 False，本就不满足下方 has_anno 门槛。
            if str(meta.get("task") or "").strip().lower() == "classify":
                continue
            if meta.get("role") == "test":  # B-44：测试集不走时间窗自动封板
                continue
            if meta.get("stage") == STAGE_SEALED or meta.get("sealed_at"):
                continue
            if meta.get("status") != "prepared":
                continue
            if not meta.get("review_approved"):
                # 人工审核门槛：未点「审核通过」的数据集不因超期被自动封板
                continue
            prepared_at = meta.get("prepared_at") or ""
            if not self._seal_due(prepared_at):
                continue
            has_anno = (
                bool(meta.get("has_labels"))
                or bool(meta.get("label_count"))
                or await asyncio.to_thread(self._count_json_annotations, d) > 0
            )
            if has_anno:
                due_ids.append(d.name)
        return due_ids
    
    async def export_original_dataset(self, dataset_id: str, version: str = "v1"):
        """导出标注前的数据集（仅图片）"""
        # 数据集一律为 datasets/{dataset_id}（无 version 子目录）
        dataset_dir = self.datasets_dir / dataset_id
        if not await asyncio.to_thread(lambda: dataset_dir.exists()):
            return None

        # 分类数据集闸门：只打包 images/ 目录，分类图片在 train/<类别>/ 下 → 导出包会是空的。
        # 拦在 zip 生成之前（只读判断，不动任何文件）。
        await asyncio.to_thread(require_not_classify, dataset_dir, "export_original")

        # 创建临时ZIP文件
        def _create_zip():
            temp_zip = tempfile.NamedTemporaryFile(delete=False, suffix='.zip')
            temp_zip_path = temp_zip.name
            temp_zip.close()
            
            with zipfile.ZipFile(temp_zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
                # 仅添加images目录
                images_dir = self._find_images_dir(dataset_dir)
                if images_dir:
                    for img_file in images_dir.rglob("*"):
                        if img_file.is_file():
                            arcname = img_file.relative_to(dataset_dir)
                            zipf.write(img_file, arcname)
                
                # 可选：添加data.yaml（如果存在）
                data_yaml = dataset_dir / "data.yaml"
                if data_yaml.exists():
                    zipf.write(data_yaml, "data.yaml")
            
            return temp_zip_path
        
        zip_path = await asyncio.to_thread(_create_zip)
        return zip_path
