import asyncio
import logging
from fastapi import APIRouter, UploadFile, File, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel
from typing import Optional, Dict, List
from src.services.dataset_service import (
    DatasetService, AlignmentConfirmRequired, DatasetValidationError,
)
from src.services.model_service import ModelService
from src.core.settings import settings

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/datasets", tags=["datasets"])
dataset_service = DatasetService()
model_service = ModelService()

class PrepareRequest(BaseModel):
    split_ratio: Optional[Dict[str, float]] = {"train": 0.7, "val": 0.15, "test": 0.15}
    classes: Optional[list[str]] = None
    # B2/2a（仅 classify 生效，detect/segment/obb 传了也忽略）：
    # true/不传=保留包内 train/val 划分（缺省=保留，Q6）；显式 false=拆平 val 并入 train
    keep_splits: Optional[bool] = None

class UpdateDatasetRequest(BaseModel):
    description: Optional[str] = None
    tags: Optional[list[str]] = None

class SealRequest(BaseModel):
    force: bool = False  # 时间窗口兜底：未标注完成时强制封板
    split_ratio: Optional[Dict[str, float]] = None  # 封板划分比例（缺省用 prepare 时配置）

class BindModelRequest(BaseModel):
    model_id: Optional[str] = None  # 归属模型；None 表示解除归属
    force: bool = False             # 类别序号对不上时仍强制挂载（前端确认弹窗后才传 True）
    alignment_decisions: Optional[List[dict]] = None  # 换库触发类别对齐 needs_confirm 时的人工确认决策

class MergeRequest(BaseModel):
    dataset_ids: list[str]          # 至少 2 个待合并的数据集 id
    library_root_id: Optional[str] = None  # 归属算法库（缺省取第一个源的归属库）
    display_name: Optional[str] = None    # 合并后数据集命名（缺省 merged_<时间>）
    dedup: bool = True              # 跨源按图片 MD5 精确去重（默认开，防同图混进 train/test 泄漏）

class ClassAlignmentRequest(BaseModel):
    # [{"src_index": 0, "target_id": 1}]；target_id=null/-1 表示忽略该源类
    decisions: list[dict]

@router.post("/{dataset_id}/confirm-class-alignment")
async def confirm_class_alignment(dataset_id: str, request: ClassAlignmentRequest):
    """B-64 导入闸门：人工确认「包内类名 → 本库标签字典」的对应关系。

    确认后同步重写 labels/*.txt、每图 JSON、data.yaml 与 meta.class_map，
    把报告置为 confirmed；未确认的数据集会在封板时被 label_guard 明确拒绝。
    """
    try:
        result = await asyncio.to_thread(
            dataset_service.confirm_class_alignment, dataset_id, request.decisions
        )
        # 已封板但类别未对齐被中止的数据集：确认映射后自动补齐封板产物，
        # 清掉「封板中止，需先处理」标记（否则 stage=sealed 幂等返回，永远补不上）。
        heal = await dataset_service.heal_seal_after_alignment(dataset_id)
        result["seal_heal"] = heal
        return result
    except ValueError as e:
        raise HTTPException(400, str(e))

class AdoptNewLabelsRequest(BaseModel):
    # 可选：要入库的未匹配源类清单；不传默认全部 unresolved。
    # [{"src_name": "未戴安全帽", "chinese_name": "...", "chinese_desc": "...", "ai_prompt_en": "..."}]
    items: Optional[List[dict]] = None

@router.post("/{dataset_id}/class-alignment/adopt-new-labels")
async def adopt_new_labels_for_alignment(dataset_id: str, request: AdoptNewLabelsRequest):
    """B-30 标签一键入库：把对齐报告里未匹配的源类批量追加进归属算法库标签字典
    （只追加、跳过已存在、不动在用类别），随后刷新 canonical 快照重算对齐，
    返回可直接用于 confirm-class-alignment 的映射建议（mapping_suggestions）。
    """
    try:
        return await dataset_service.adopt_new_labels_for_alignment(dataset_id, request.items)
    except ValueError as e:
        raise HTTPException(400, str(e))

@router.get("/{dataset_id}/bind-check")
async def check_dataset_bind(dataset_id: str, model_id: str = Query(...)):
    """挂载前校验：该数据集换绑到 model_id 后，已标注类别的序号会不会错位

    返回 {conflict, blocking[], warnings[], summary}；summary 是可直接展示的大白话。
    """
    root_id = model_service.resolve_library_root_id(model_id)
    if not root_id:
        raise HTTPException(400, f"归属的算法库不存在：{model_id}")
    try:
        return await dataset_service.check_bind_target(dataset_id, root_id)
    except ValueError as e:
        raise HTTPException(400, str(e))

@router.put("/{dataset_id}/model")
async def bind_dataset_model(dataset_id: str, request: BindModelRequest):
    """绑定/解绑数据集到算法库（1.7 模型仓库归属管理）

    传入库内任一版本的模型 id 也会换算成该库的根记录 id 后写入。
    换库时若已标注类别的序号与目标库字典对不上，默认拒绝（400），需 force=True 放行。
    """
    root_id = model_service.resolve_library_root_id(request.model_id) if request.model_id else None
    if request.model_id and not root_id:
        raise HTTPException(400, f"归属的算法库不存在：{request.model_id}")
    try:
        result = await dataset_service.bind_model(
            dataset_id, root_id, root_id, request.force, request.alignment_decisions
        )
    except AlignmentConfirmRequired as e:
        # 换库触发类别对齐 needs_confirm：409 返回报告，前端弹确认框后重发带 decisions 的请求。
        # 报告本体（status / pairs / canonical_names / summary）原样透出，只补一条中文 detail，
        # 因为 e.report 以前并不存在（异常类没定义该属性）→ AttributeError → 500，
        # 而那时 meta 里已写入「待确认」标记，用户既没拿到确认框也走不下去。
        body = dict(e.report or {})
        body.setdefault(
            "detail",
            "当前类别和算法库的类别对不上，需要先确认类别映射，才能更换归属算法库。",
        )
        return JSONResponse(status_code=409, content=body)
    except ValueError as e:
        raise HTTPException(400, str(e))
    return {"dataset_id": dataset_id, "model_id": result.get("model_id")}

class CancelUploadRequest(BaseModel):
    upload_id: str


@router.post("/upload")
async def upload_dataset(
    file: UploadFile = File(...),
    model_id: Optional[str] = None,
    upload_id: Optional[str] = None,
    role: Optional[str] = None,
    task: Optional[str] = None,
):
    """上传数据集压缩包（zip / tar / tar.gz / tgz）

    数据集必须有归属的算法库（导入页强制选择，没有库就先在弹窗里新建）：
    model_id: 归属的算法库/库内任一版本记录 id —— 一律换算成它所属「库根记录」后写入，
              使库详情的挂载数据集列表、准备阶段的类别过滤、训练产出的库归属都按库生效
    upload_id: 前端生成的本次上传标识；登记在途产物后，取消接口可据此精确清理，
               避免「上传中断 / 请求断开」在服务端留下目录、压缩包或影子库记录。
    role: 数据集角色。缺省 "train"（进入灌桶→封板训练流程）；"test" 表示「直接上传测试集」，
          创建即标记 role=test，跳过灌桶/时间窗自动封板（仍走准备阶段抽取标注），
          由前端在准备完成后调 set-as-test-set 封板为算法库的 held-out 测试集。
    """
    allowed = (".zip", ".tar", ".tar.gz", ".tgz")
    if not (file.filename or "").lower().endswith(allowed):
        raise HTTPException(400, "Only zip / tar / tar.gz / tgz files are allowed")

    if role not in (None, "train", "test"):
        raise HTTPException(400, "role 仅支持 train / test")

    if task not in (None, "detect", "segment", "obb", "classify"):
        raise HTTPException(400, "task 仅支持 detect / segment / obb / classify")

    if not model_id:
        raise HTTPException(400, "请先选择该数据集归属的算法库（没有合适的库请先新建算法库）")
    library_root_id = model_service.resolve_library_root_id(model_id)
    if not library_root_id:
        raise HTTPException(400, f"归属的算法库不存在：{model_id}")

    return await dataset_service.upload_dataset(file, library_root_id, library_root_id, upload_id, role, task)


@router.post("/upload/cancel")
async def cancel_upload(request: CancelUploadRequest):
    """取消上传：按 upload_id 清理服务端在途产物（数据集目录 / 原始压缩包 / PG 影子库）。

    幂等且可与上传并发：即使上传请求已断开、前端拿不到 dataset_id，也能清干净；
    尚未到达服务端的上传返回 no_pending_upload，本身不产生文件，无需清理。
    """
    return await dataset_service.cancel_upload(request.upload_id)

@router.post("/{dataset_id}/prepare")
async def prepare_dataset(dataset_id: str, request: PrepareRequest):
    """准备数据集：解压、校验、生成配置

    失败分两类（不再一律 500）：
    - 业务校验失败（用户上传的包不符合要求，如分类数据集没按类别文件夹上传）→ 400 + 原始中文原因，
      同时把 status=failed / prepare_error / prepare_failed_at 写回 meta，前端可直接展示错因；
    - 意料之外的异常 → 仍为 500，但这里 logger.exception 记下完整堆栈便于排查。
    """
    try:
        result = await dataset_service.prepare_dataset(
            dataset_id,
            request.split_ratio,
            request.classes,
            keep_splits=request.keep_splits,
        )
    except DatasetValidationError as e:
        # 先写回失败态（内部已 try/except，不会覆盖下面的 400），再返回可读原因
        await dataset_service.mark_prepare_failed(dataset_id, str(e))
        raise HTTPException(status_code=400, detail=str(e))
    except Exception:
        logger.exception(f"prepare {dataset_id}: unexpected error")
        raise
    return result

class ReclassifyImageRequest(BaseModel):
    """分类数据集改图片类别请求。

    字段全 Optional：缺字段/传空值时由服务层统一给中文 400（而不是 pydantic 的 422 英文校验错误），
    与同文件其它业务错误口径一致。
    """
    split: Optional[str] = None       # train | val
    from_class: Optional[str] = None  # 源类别（当前所在的类别文件夹名）
    filename: Optional[str] = None    # 图片文件名（含扩展名，单层名字）
    to_class: Optional[str] = None    # 目标类别（必须是已存在的类别文件夹）

@router.post("/{dataset_id}/classify/reclassify")
async def reclassify_classify_image(dataset_id: str, request: ReclassifyImageRequest):
    """改图片类别（分类数据集）：把一张图从 from_class 类别移动到 to_class 类别。

    分类的类别就是文件夹名，所以本接口本质是「移动文件」，不写任何标注/meta 类别字段；
    成功后按目录实时重算 meta.class_counts 并返回，最终落盘路径见响应 to。
    - 已封板数据集拒绝（train/val 划分会失效）
    - 目标类别必须已存在（不允许借此新建类别，防止「猫」「猫 」类别分裂）
    - 目标已有同名文件时自动改名为「{目标类别}_{原文件名}」（与 prepare 同名规则一致）
    """
    try:
        return await dataset_service.reclassify_classify_image(
            dataset_id,
            request.split,
            request.from_class,
            request.filename,
            request.to_class,
        )
    except (DatasetValidationError, ValueError) as e:
        raise HTTPException(status_code=400, detail=str(e))
    except HTTPException:
        raise

class DeleteClassifyImageRequest(BaseModel):
    """分类数据集删除单张图片请求（批次1 / K10 §3.A-4）。

    image_id 是含斜杠的完整相对路径（train/三角/x.jpg），走路径参数会被 FastAPI
    的斜杠匹配打散成 404，所以照 reclassify 的风格用 body 传参。
    字段 Optional：缺字段/空值由服务层统一给中文 400（不用 pydantic 的 422 英文）。
    """
    image_path: Optional[str] = None  # 完整相对路径：split/类别/文件名（train|val|test）

@router.post("/{dataset_id}/classify/delete-image")
async def delete_classify_image(dataset_id: str, request: DeleteClassifyImageRequest):
    """删除分类数据集里的一张图片（分类专属；检测 DELETE /annotations/... 路由不动）。

    按完整相对路径精确定位（split+类别+文件名三要素），跨类别同名图不误删；
    train/val/test 跟实际目录结构走。删后实时重算 class_counts 与 image_count，
    所有关联标注任务 items 移除该图，影子库同步。
    - 未 prepare / 已封板 / 已入桶：400 中文
    - 非分类数据集 / 路径穿越（..）/ 路径格式非法：400 中文
    - 文件不存在：404 中文
    """
    try:
        return await dataset_service.delete_classify_image(dataset_id, request.image_path)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except (DatasetValidationError, ValueError) as e:
        raise HTTPException(status_code=400, detail=str(e))
    except HTTPException:
        raise

@router.get("")
async def list_datasets():
    """列出所有数据集"""
    return await dataset_service.list_datasets()

@router.post("/advance-buckets")
async def advance_buckets():
    """按模型滚动灌桶（幂等）：A 包标注完成自动灌桶，桶满 SEAL_MIN_IMAGES 自动封板出成品数据集"""
    return await dataset_service.advance_buckets()

@router.post("/merge")
async def merge_datasets_endpoint(request: MergeRequest):
    """多数据集合并为持久新数据集（方案 B）：源数据集只读，产出新数据集可直接训练/封板/导出。

    类目统一：提供 library_root_id 且库有标签字典 → 用库字典顺序（字典外类别剔除）；
    否则各源类别取并集（首次出现顺序）。任一源未生成训练产物（缺 data.yaml / images / labels）则 400。
    """
    try:
        return await dataset_service.merge_datasets(
            request.dataset_ids, request.library_root_id, request.display_name,
            request.dedup
        )
    except ValueError as e:
        raise HTTPException(400, str(e))


class SealThresholdRequest(BaseModel):
    seal_min_images: int
    model_id: str | None = None   # 传库 id = 单独覆盖该库；不传 = 改全局默认


@router.get("/config/seal-threshold")
async def get_seal_threshold():
    """封板/桶灌数量门槛（全局默认 + 按库覆盖表），供前端桶进度条展示与编辑"""
    from src.core.settings import Settings
    return {
        "seal_min_images": settings.SEAL_MIN_IMAGES,
        "default": Settings.model_fields["SEAL_MIN_IMAGES"].default,
        "seal_max_days": settings.SEAL_MAX_DAYS,
        "per_model": dict(settings.SEAL_THRESHOLDS_PER_MODEL),
    }


@router.put("/config/seal-threshold")
async def set_seal_threshold(request: SealThresholdRequest):
    """在线修改封板/桶灌数量门槛（持久化到 data/seal_threshold.json，重启后仍生效）。
    model_id 为空 = 改全局默认；非空 = 单独覆盖该库（seal_min_images 传 null 语义用 -1 表示恢复跟随全局）。
    0 = 关闭数量门槛（标注完审核通过即可封板/灌桶即满即封）。"""
    import json
    v = request.seal_min_images
    if not isinstance(v, int) or v < -1 or v > 1_000_000:
        raise HTTPException(400, "门槛需为 0 ~ 1000000 的整数（0 关闭数量门槛，-1 恢复跟随全局默认）")
    mid = (request.model_id or "").strip()
    if mid:
        # 按库覆盖：-1 = 删除覆盖，恢复跟随全局
        if v == -1:
            settings.SEAL_THRESHOLDS_PER_MODEL.pop(mid, None)
        else:
            settings.SEAL_THRESHOLDS_PER_MODEL[mid] = v
    else:
        if v == -1:
            raise HTTPException(400, "全局默认不支持 -1")
        settings.SEAL_MIN_IMAGES = v
    # 列表接口结果含门槛/桶进度，变了要作废签名缓存
    import src.services.dataset_service as _ds
    with _ds._LIST_CACHE_LOCK:
        _ds._LIST_CACHE["sig"] = None
        _ds._LIST_CACHE["result"] = None
    try:
        settings.SEAL_THRESHOLD_FILE.parent.mkdir(parents=True, exist_ok=True)
        # 读旧文件合并写回，避免覆盖丢失另一份配置
        data = {}
        if settings.SEAL_THRESHOLD_FILE.exists():
            try:
                data = json.loads(settings.SEAL_THRESHOLD_FILE.read_text(encoding="utf-8"))
            except Exception:
                data = {}
        data["SEAL_MIN_IMAGES"] = settings.SEAL_MIN_IMAGES
        data["per_model"] = dict(settings.SEAL_THRESHOLDS_PER_MODEL)
        settings.SEAL_THRESHOLD_FILE.write_text(
            json.dumps(data, ensure_ascii=False), encoding="utf-8"
        )
    except Exception as e:
        raise HTTPException(500, f"门槛已生效（本次运行），但持久化失败：{e}")
    return {
        "seal_min_images": settings.SEAL_MIN_IMAGES,
        "model_id": mid or None,
        "per_model": dict(settings.SEAL_THRESHOLDS_PER_MODEL),
        "persisted": True,
    }

@router.get("/{dataset_id}")
async def get_dataset(dataset_id: str):
    """获取数据集详情"""
    result = await dataset_service.get_dataset(dataset_id)
    if not result:
        raise HTTPException(404, "Dataset not found")
    return result

@router.get("/{dataset_id}/tree")
async def get_dataset_tree(dataset_id: str):
    """获取数据集目录树（文件夹结构）"""
    result = await dataset_service.get_dataset_tree(dataset_id)
    if not result or not result.get("tree"):
        raise HTTPException(404, "Dataset directory not found")
    return result

@router.post("/{dataset_id}/seal")
async def seal_dataset(dataset_id: str, request: SealRequest):
    """封板：数量✓ + 标注✓ + 校验✓ 三条件（先标注后封板，封板时统一划分+转 txt+生成 data.yaml）"""
    try:
        result = await dataset_service.seal_dataset(dataset_id, request.force, request.split_ratio)
    except ValueError as e:
        raise HTTPException(400, str(e))
    return result

class SetAsTestSetRequest(BaseModel):
    force: bool = False  # 存在泄漏（测试集与同库训练图 md5 重合）时强制放行（写审计）

@router.post("/{dataset_id}/set-as-test-set")
async def set_dataset_as_test_set(dataset_id: str, request: SetAsTestSetRequest):
    """将该数据集封板为所属算法库的独立测试集（held-out）。

    - 校验归属库 / 已标注 / 标签字典一致 / 与同库训练图无 md5 泄漏
    - 封板产物仅 test split（images/test + labels/test + data.yaml 只含 test 键）
    - 写 meta.role=test + 库根指针 test_dataset_id
    - 未通过泄漏检查需 force=True 放行
    """
    try:
        return await dataset_service.set_as_test_set(dataset_id, request.force)
    except ValueError as e:
        raise HTTPException(400, str(e))
    except HTTPException:
        # 分类数据集等结构闸门抛的 400 必须原样透出：不能被下面的兜底 Exception
        # 转成 500（原先 `except Exception → 500` 会吞掉业务拒绝原因）
        raise
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(500, str(e))

@router.post("/{dataset_id}/reseal-test-set")
async def reseal_dataset_as_test_set(dataset_id: str):
    """测试集动态增删图片后重新封板（版本号 +1，同库旧指标标 stale）。"""
    try:
        return await dataset_service.reseal_test_set(dataset_id)
    except ValueError as e:
        raise HTTPException(400, str(e))
    except HTTPException:
        # 同上：结构闸门的 400 原样透出
        raise
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(500, str(e))

@router.post("/{dataset_id}/approve")
async def approve_review(dataset_id: str):
    """审核通过：人工确认标注无误后标记，之后才允许自动灌桶/封板"""
    try:
        return await dataset_service.approve_review(dataset_id)
    except ValueError as e:
        raise HTTPException(400, str(e))

@router.post("/{dataset_id}/unpour")
async def unpour_bucket(dataset_id: str):
    """撤回：把已灌入接收桶但未封板的图片退回，恢复可编辑"""
    try:
        return await dataset_service.unpour_bucket(dataset_id)
    except ValueError as e:
        raise HTTPException(400, str(e))

@router.post("/{dataset_id}/validate")
async def validate_dataset(dataset_id: str):
    """重新执行标注格式校验（2.1 第一级），结果写入 meta 并返回"""
    try:
        return await dataset_service.validate_dataset(dataset_id)
    except ValueError as e:
        raise HTTPException(400, str(e))

@router.put("/{dataset_id}")
async def update_dataset(dataset_id: str, request: UpdateDatasetRequest):
    """更新数据集信息（封板后只读）"""
    try:
        result = await dataset_service.update_dataset(dataset_id, request)
    except ValueError as e:
        raise HTTPException(400, str(e))
    if not result:
        raise HTTPException(404, "Dataset not found")
    return result

@router.delete("/{dataset_id}")
async def delete_dataset(dataset_id: str):
    """删除数据集"""
    result = await dataset_service.delete_dataset(dataset_id)
    if not result:
        raise HTTPException(404, "Dataset not found")
    return result

@router.get("/{dataset_id}/export/annotated")
async def export_annotated_dataset(
    dataset_id: str,
    version: str = Query("v1", description="数据集版本")
):
    """导出标注后的数据集（包含图片和标签）"""
    zip_path = await dataset_service.export_annotated_dataset(dataset_id, version)
    if not zip_path:
        raise HTTPException(404, "Dataset not found")
    
    return FileResponse(
        zip_path,
        media_type="application/zip",
        filename=f"{dataset_id}_annotated.zip",
        headers={"Content-Disposition": f"attachment; filename={dataset_id}_annotated.zip"}
    )

@router.get("/{dataset_id}/export/original")
async def export_original_dataset(
    dataset_id: str,
    version: str = Query("v1", description="数据集版本")
):
    """导出标注前的数据集（仅包含图片）"""
    zip_path = await dataset_service.export_original_dataset(dataset_id, version)
    if not zip_path:
        raise HTTPException(404, "Dataset not found")
    
    return FileResponse(
        zip_path,
        media_type="application/zip",
        filename=f"{dataset_id}_original.zip",
        headers={"Content-Disposition": f"attachment; filename={dataset_id}_original.zip"}
    )
