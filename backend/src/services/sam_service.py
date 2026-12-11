"""SAM 大模型智能预标注服务

基于 ultralytics 内置 SAM 与 YOLO-World 实现文本驱动的自动预标注：
  1. YOLO-World 按类别名检测 → 得到候选框
  2. SAM 对每个框做分割 → 计算最小外接矩形（精修）
  3. 返回与现有标注体系完全兼容的 BBox

参考设计文档 4.2 节，独立从零实现（不复制 AGPL 项目代码）。
"""
import json
import asyncio
import math
import uuid
import os
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional

import numpy as np

from src.core.settings import settings
from src.services.device_manager import get_best_device
from src.services.annotation_service import (
    AnnotationService, dataset_task, ensure_box_ids, guard_not_classify,
)
from src.utils.json_io import load_json, save_json_atomic


DEFAULT_CONFIG = {
    "detector": "yolo_world",        # yolo_world | grounding_dino | none
    "detector_weights": "yolov8s-world.pt",
    "grounding_dino_model": "IDEA-Research/grounding-dino-tiny",  # Transformers 集成的 GD 模型名
    "detectors": [],             # 多引擎同时检测：["grounding_dino","yolo_world","qwen_vl"]，空=沿用下方单 engine
    # 「本库已训模型」预标注引擎：用当前算法库自己训出来的 best.pt 出框。
    # 零样本引擎（GroundingDINO / YOLO-World）靠英文提示词猜，分不清"积水/水渍反光"；
    # 本库模型是按人工标注学出来的，画得准，所以留了这条口子形成
    # "人标一小批 → 训第一版 → 模型预标其余 → 人只删错补漏"的闭环。
    "trained_model_id": "",      # registry 里的模型版本 id，空=未选（勾选引擎但没选版本会直接报错提示）
    "grounding_dino_size": 640,      # GroundingDINO 推理分辨率（越小越快，默认 800）
    "grounding_dino_min_conf": 0.25, # GD 置信度下限（GD 分数尺度与 YOLO 不同，过低会大量误检）
    "sam_enabled": True,             # 是否启用 SAM 分割精修（单图 AI 标注）
    "batch_sam_enabled": False,      # 批量预标注是否启用 SAM 精修（默认关：速度快一倍以上，框贴合略降；可改 true 恢复）
    "sam_weights": "sam_b.pt",
    "imgsz": 640,                    # 检测器输入尺寸
    "sam_imgsz": 1024,               # SAM 输入尺寸
    # 分割轮廓（多边形）输出：SAM 精修时除了收紧矩形，还把物体轮廓抽成顶点序列一起返回，
    # 供"分割标注"使用；关掉则退回纯矩形行为（老流程零影响）
    "sam_return_polygon": True,      # 是否输出 polygon 顶点（false=只给矩形框）
    # 轮廓简化容差（RDP），单位＝**原图像素**，与轮廓长短无关：多边形的任一条边离掩码
    # 边界都不超过该像素数。实测（1316×712 积水图，多边形 vs 掩码逐像素比对）：
    #   4.0px → 20 顶点、漏围 0.8%   1.0px → 87 顶点、漏围 0.2%
    #   0.5px → 147 顶点、漏围 0%、IoU 0.9997   0.25px 与 0.5px 完全相同（已到像素极限）
    # 所以默认 0.5：描出来的多边形和平台外 plot() 贴的掩码重叠，再小只是白增顶点。
    # 想要顶点少、可接受削角时调大（如 2.0）。
    "sam_polygon_eps_px": 0.5,       # 轮廓与掩码边界的最大允许偏差（原图像素）
    "sam_polygon_max_points": 3000,  # 单个多边形最多保留多少个顶点（防止 JSON 过大）
    "conf": 0.10,                    # 默认置信度阈值（调低以提升召回）
    "iou": 0.40,                     # NMS IoU 阈值（调低以合并遮挡/重叠产生的重复框）
    # 检出框合并（#4 重叠/紧邻框保留最紧框）：
    # 同类合并：互相紧邻/重叠的同类框并为一个（person 中心点过近会误并，调低 ioU/dist 可规避）
    "merge_iou": 0.45,               # 同类合并 IoU 阈值（两个同类框交并比 ≥ 该值视为重复）
    "merge_dist": 0.35,              # 同类合并中心距阈值（≤ 该值×对角距离 视为同一物体分裂）
    # 高度重合保留最紧框：IoU 很高 + 面积接近 + 中心错位小 → 保留最小（最紧）框
    "merge_tight_iou": 0.7,          # 最紧框判据：IoU 下限（高度重合）
    "merge_tight_center": 0.15,      # 最紧框判据：中心距上限（×对角）
    "merge_tight_area_ratio": 1.6,   # 最紧框判据：面积比上限（两框大小接近）
    "half": False,                   # 半精度，省显存
    "device": "auto",                # auto | cpu | GPU 索引字符串
    # ------------------------------------------------------------------
    # 千问 VL 大模型预标注（本地预留接口：qwen_enabled=False 时不启用，
    # 部署到服务器/接入百炼 API 后改为 True 并填写 endpoint/key 即可启用）
    # ------------------------------------------------------------------
    "qwen_enabled": False,           # 是否启用千问 VL 作为检测引擎（yolo_world | grounding_dino | qwen_vl | none）
    "qwen_backend": "ollama",        # ollama（本地大模型）| dashscope（阿里云百炼 OpenAI 兼容接口）
    "qwen_endpoint": "http://localhost:11434",  # ollama: http://localhost:11434；dashscope: https://dashscope.aliyuncs.com/compatible-mode/v1
    "qwen_model": "qwen3-vl:4b-instruct",  # ollama 模型名 或 百炼模型名（qwen-vl-max 等）；服务器部署用环境变量 OLLAMA_QWEN_MODEL 覆盖
    "qwen_api_key": "",              # dashscope 需要 API Key；ollama 不需要
    "qwen_timeout": 90,              # 单图推理超时（秒），VLM 速度慢需给足余量
    "qwen_mock": False,              # 本地联调：True 时返回模拟框，不真实调用大模型（仅用于验证链路）
    # Qwen3-VL 服务器部署配套（仅 ollama 后端生效，随每次请求传递）：
    "qwen_keep_alive": "5m",         # Ollama keep_alive：模型驻留内存时长（"5m"/"30m"/"-1"=常驻），避免频繁换载
    "qwen_num_parallel": 1,          # OLLAMA_NUM_PARALLEL：同一模型并行处理请求数（GPU 显存充裕可调大）
    "qwen_image_max_side": 1024,     # 送大模型前把图压到最长边 ≤ 该值（实测 768 并不比 1024 快，别盲目调小）
    "qwen_coord_mode": "auto",       # 模型输出坐标约定：auto（qwen3 系列=0~1000 归一化）| norm1000 | pixel
    # ---- 耗时开关（实测 qwen3-vl:4b 单图：检测 ≈0.45s、L2 审核 ≈1.35s）----
    # 单图预标注是否自动附 L2 审核。关掉单图 2.2s → 0.5s（约 4.5 倍），
    # 需要审核时用标注页「⋯更多 → AI 审核当前图」手动跑一张即可。
    "qwen_audit_enabled": True,
    # 批量预标注是否也做 L2 审核。批量里审核结论只进统计、不改变落盘框，
    # 却要多吃一半多的时间，所以默认关；想统计问题分布再打开。
    "qwen_audit_batch": False,
    # 框级二次校验（反幻觉）：整图检测出的每个候选框外扩裁剪成小图，让模型对着
    # 小图回答「图里是不是X」，回答否就丢弃。真机实测 4b 会把红安全帽/人头误标成
    # 自救器——整图检测的固有幻觉，提示词压不干净，裁剪复问最有效（小图 token 少，
    # 单框约 0.3~0.6s）。关闭后误检只能靠人工删除。
    "qwen_verify_enabled": True,
    "qwen_verify_margin": 0.35,      # 裁剪时四周外扩比例（相对框宽高），给足上下文又不引入干扰
    # L2 审核前把待审框画到「发送给模型的那份图」上（带 #编号），原图文件不动。
    # 旧版只发无框原图，框仅以 JSON 坐标数字给出 → 模型要凭 0~1000 归一化坐标心算
    # 「第 2 个框圈的是哪块像素」，小模型（qwen3-vl:4b）极易串框：整图判断对（画面里
    # 确实有摔倒的人），但框级对应错（框住摔倒者却写「框内为骑行人员，非摔倒」）。
    # 画上图后模型直接「看图对框」，不再做空间心算。关掉可回退旧行为做 A/B 对比。
    "qwen_audit_draw_boxes": True,
    # 千问 L2 审核系统提示词模板（留空用内置默认）。占位符：
    # {labels_text}=类别定义(含chinese_desc) {dets_text}=预标注框JSON {bbox_hint}=坐标说明
    "qwen_audit_prompt_template": "",
    # 批量 L2 审核「全局」并发上限：所有用户/设备/任务的审核批次共享这一个闸门。
    # 旧版每批各建 Semaphore(16)，多人同开时 16×N 路叠加压向同一张 GPU，
    # vLLM 排队延迟超过 qwen_timeout(90s) 就成批超时失败。全局闸门让后开的批次
    # 排队而不是叠加：总吞吐不变，单图延迟可控。A10 24G + 30B-A3B AWQ 建议 16。
    "qwen_audit_global_concurrency": 16,
    # ---- 分类数据集大模型审核（批次4a 重建；与框级审核完全独立的键，契约 §3）----
    # 分类提示词不能复用 qwen_audit_prompt_template（那是检测框口径：{dets_text}/box_id）。
    "qwen_classify_enabled": False,          # 分类审核独立开关（用全局模型时仍受 qwen_enabled 约束，配独立端点可独立启用）
    "qwen_classify_prompt_template": "",     # 第一轮归类模板，占位符 {candidate_text}
    "qwen_classify_verify_prompt_template": "",  # 第二轮复核模板，占位符 {candidate_text} {given_class}
    "qwen_classify_confidence_threshold": 0.75,  # 自动进改动清单的置信度门槛（两轮取较小值）
    "qwen_classify_pause_failure_ratio": 0.1,    # 本轮失败比例超此值自动暂停
    "qwen_classify_retention_days": 180,         # 报告/备份保留天数
    # 独立模型/端点：留空则复用全局 qwen_backend/qwen_endpoint/qwen_model/qwen_api_key/qwen_timeout
    "qwen_classify_backend": "",
    "qwen_classify_endpoint": "",
    "qwen_classify_model": "",
    "qwen_classify_api_key": "",
    "qwen_classify_timeout": None,
    # 测试注入（本地联调用，绝不调用真实模型）：{image_id: {"class":..,"confidence":..,"verify_class":..,"error":..}}
    "qwen_classify_mock": False,
    "qwen_classify_mock_map": {},
}
class BatchTask:
    """内存中的批量预标注任务状态"""

    def __init__(self, batch_id: str, task_id: str, classes: List[str], conf: float):
        self.batch_id = batch_id
        self.task_id = task_id
        self.classes = classes
        self.prompts: Optional[List[str]] = None
        self.conf = conf
        self.total = 0
        self.done = 0
        self.boxes_written = 0
        self.current_image: Optional[str] = None
        self.annotated_images: List[str] = []  # 本次批量预标注实际写入过框的图片ID
        self.retried = 0                       # 检空后通过降阈/换引擎成功补标上的图片数
        self.skipped_candidates: List[str] = []  # 两次兜底仍未检出的图片ID（真正需要人工复核的候选）
        self.cancelled = False
        self.status = "running"  # running | done | cancelled | error
        self.error: Optional[str] = None
        self.result_summary: Optional[dict] = None
        # L2 千问审核汇总（只统计不落盘，前端批量进度展示）
        self.audit_checked = 0    # 已自动审核的图片数
        self.audit_boxes = 0      # 已审核的 AI 新增框数
        self.audit_errors = 0     # 审核失败/无输出次数
        self.audit_skipped_no_box = 0  # 无框可审而跳过的图片数（与「失败」区分开）
        self.audit_last_error: Optional[str] = None  # 最近一次审核失败原因（模型名错/端点不通等）
        # 耗时累计（毫秒）：批量结束后算均值，用于判断瓶颈在检测还是审核
        self.time_detect_ms = 0.0
        self.time_audit_ms = 0.0
        # 引擎预加载告警（如 grounding_dino 加载失败但千问可用）：不阻断批量，
        # 但要能看见，否则用户会以为「配了多个引擎其实都在跑」
        self.preload_warnings: List[str] = []
        # 单图处理异常计数（坏图、显存波动等）：本批一张都没标成时据此判定为失败，
        # 而不是报「完成 0 张」让用户以为任务正常结束
        self.failed_images = 0
        self.last_error: Optional[str] = None
        self.audit_summary = {"keep": 0, "modify": 0, "reject": 0, "split": 0, "missed": 0}
        # B-40：本批实际调用过 sam.predict 的图数（按图去重；兜底重试同一张图多次只计 1）。
        # 与「有检出框图数/写入图数」刻意区分：SAM 可能加载失败降级或 predict 抛错，
        # 只有真实调用过才算，批量结束日志据此消除「SAM 跑没跑全靠猜」的取证盲区。
        self.sam_refined_images: set = set()


# 千问 L2 审核内置默认系统提示词（用户未在「AI 标注模型设置」配置模板时使用）。
# 占位符 {labels_text}{dets_text}{bbox_hint} 由 _render_audit_prompt 运行时注入；
# 不使用 .format 而用 .replace，避免下方 JSON 示例里的花括号被误解析。
DEFAULT_AUDIT_PROMPT = (
    "# Role\n"
    "你是资深的工业视觉数据审核专家，对当前图片及已标注框做**保守、克制**的二次审核。\n"
    "核心原则：**只报告有充分把握的问题；不确定就判 keep。宁可漏报，不可错报。**\n\n"
    "# Context\n"
    "- 目标类别定义（含审核标准）：\n{labels_text}\n"
    "- 已有标注框：{dets_text}\n"
    "（JSON 格式：box_id 唯一标识每个框，{bbox_hint}，class_id 对应上面的类别序号）\n\n"
    "# 审核范围（两件事都要做，缺一不可）\n"
    "A. 查准：**每个已有框**框住的东西对不对、框贴不贴合 → 见规则 1~4、6~8。\n"
    "B. 查全：**画面上没有被任何框覆盖的地方，还有没有符合类别定义的目标** → 见规则 5。\n"
    "   只做 A 不做 B 是失职：框里那个判对了，不等于这张图就没问题。\n\n"
    "# 判定规则（严格遵守）\n"
    "1. keep：框内物体与类别定义一致且框贴合 → action=keep。\n"
    "2. modify：框过大/过小/未贴合边缘，但框内**确实是目标类别** → action=modify。\n"
    "   **框质量问题一律用 modify，禁止用 reject。**\n"
    "3. reject：**仅限**框内物体完全不是目标类别（框内是设备、动物、车辆、空白背景等无关内容）。\n"
    "   reason 必须写明「框内实际是什么」；理由说「符合定义/确实是该目标」时禁止判 reject。\n"
    "4. 标签错误 label_errors：**仅当类别清单有 2 个及以上类别、且能给出确实不同的 suggested_class 时**才输出。\n"
    "   类别清单只有一个类别时，label_errors 必须是空数组（不存在改成别的类的可能）。\n"
    "5. 漏标 missed_targets（查全，必须按下面三步做，不要跳过清点直接下结论）：\n"
    "   第1步 清点：**扫视整张画面**（含边角、远景、被遮挡处），在心里列出所有\n"
    "     **符合类别定义**的目标实例及其位置。只数符合定义的：凡类别定义中\n"
    "     明确排除的姿态/形态/物体，**不属于该类别，不参与清点，也不得报为漏标**。\n"
    "   第2步 对照：把清点结果逐个与已有框比对，判断该目标是否**已被某个框覆盖**\n"
    "     （被覆盖的标准：该目标主体落在框内，或框已框住它的绝大部分）。\n"
    "   第3步 输出：只把**清点到了、但没有任何框覆盖**的目标写进 missed_targets，\n"
    "     给出可靠 bbox 与理由。清点结果全部被覆盖时，missed_targets 才是空数组。\n"
    "   仍然禁止：把已有框的一部分、遮挡残影、背景纹理、模糊到人畜难辨的影子、\n"
    "     同一目标的重复部位、以及「按常理推断应该有」的目标当作漏标。\n"
    "   清晰可辨、完整可见、能给出可靠 bbox 的才报；每张图最多报 4 个。\n"
    "   **注意：本条与规则 1 相互独立。所有已有框都判 keep，也可能存在漏标。**\n"
    "6. 粘连 merged_boxes：仅在**一个框内确实包含两个及以上完整独立目标**时输出。\n"
    "   若你能看清各目标的边界，**必须给出 sub_bboxes**（每个独立目标一个框）。\n"
    "7. 业务合规 #compliance_issue：**仅当类别定义里明确要求检查合规/违规行为时**才添加。\n"
    "   类别定义只是描述目标的外观、状态或姿态时，**一律不要输出该标签**。\n"
    "8. 建议框 suggested_bbox：**仅对 action=modify 的框**，且你**有把握看清目标真实边界**时，\n"
    "   给出修正后的贴合框 [x1, y1, x2, y2]（与送审框同一坐标空间）。看不清/没把握就不要给。\n"
    "   每张图最多给 3 个建议框；reject/keep 的框一律不给 suggested_bbox。\n\n"
    "# 输出要求\n"
    "- reason 必须写明判定依据（你看到了什么），并标注把握程度：高 / 中 / 低。\n"
    "  reason 与 action 必须逻辑一致，不得自相矛盾。\n"
    "- scan_summary 必填：写清你清点到的**符合类别定义**的目标总数、其中已被框覆盖几个、\n"
    "  未覆盖几个（例：「符合定义目标2个，已覆盖1个，未覆盖1个」）。\n"
    "  它必须与 missed_targets 的条数自洽：未覆盖 N 个就应有 N 条漏标（把握不足可不报，\n"
    "  但要在 scan_summary 里说明「另N个模糊不清未报」）。画面无符合定义目标时写「符合定义目标0个」。\n"
    "- 仅返回标准 JSON，不要包含任何解释文字：\n"
    "{\n"
    "  \"scan_summary\": \"符合定义目标N个，已覆盖N个，未覆盖N个\",\n"
    "  \"missed_targets\": [\n"
    "    {\"class_id\": 序号, \"bbox\": [x1, y1, x2, y2], \"reason\": \"依据+把握（限30字）\"}\n"
    "  ],\n"
    "  \"merged_boxes\": [\n"
    "    {\"box_id\": 1, \"action\": \"split | reject\", \"reason\": \"依据+把握（限30字）\",\n"
    "     \"sub_bboxes\": [[x1, y1, x2, y2], [x1, y1, x2, y2]]}\n"
    "  ],\n"
    "  \"label_errors\": [\n"
    "    {\"box_id\": 3, \"suggested_class\": 正确类别序号, \"reason\": \"依据+把握（限30字）\"}\n"
    "  ],\n"
    "  \"box_reviews\": [\n"
    "    {\"box_id\": 2, \"action\": \"keep | modify | reject\", \"reason\": \"依据+把握（限30字）\",\n"
    "     \"tags\": [\"#occluded\", \"#blur\"], \"suggested_bbox\": [x1, y1, x2, y2]}\n"
    "  ]\n"
    "}\n"
    "（sub_bboxes 与 suggested_bbox 都是可选字段：看不清就不输出，不要编造坐标）\n"
)


# B-71：obb（旋转框）数据集专用审核系统提示词，与 DEFAULT_AUDIT_PROMPT 并存、按数据集
# task 选择（qwen_audit_detections 入口按 task 注入 cfg["qwen_audit_task"]）。
# 设计依据（B-69 实测，40 图/140 框真值对照）：
# - 「判断」与「给几何」必须解耦：B2 组「凡 modify 必须给几何」把 modify 率从 23.6%
#   推到 77.1%，108 个建议里 46 个与真值 IoU>=0.95（无修正价值）。故本模板措辞是
#   「框明显不贴合才判 modify；给得出可靠几何就给 suggested_obb，给不出就只写 reason」。
# - 保留反照抄约束：B2 有 33/108 逐点照抄输入坐标，必须要求观察真实边缘重新估计。
# - 输入侧每框带 obb 四角点（与 bbox 同一坐标空间），图上画的是旋转四边形。
# 占位符与主模板相同：{labels_text}{dets_text}{bbox_hint}，.replace 注入。
OBB_AUDIT_PROMPT = (
    "# Role\n"
    "你是资深的工业视觉数据审核专家，对当前图片及已标注的**旋转框（obb）**做**保守、克制**的二次审核。\n"
    "核心原则：**只报告有充分把握的问题；不确定就判 keep。宁可漏报，不可错报。**\n\n"
    "# Context\n"
    "- 目标类别定义（含审核标准）：\n{labels_text}\n"
    "- 已有标注框：{dets_text}\n"
    "（JSON 格式：box_id 唯一标识每个框，{bbox_hint}，class_id 对应上面的类别序号。\n"
    "  obb 是该框的旋转四角点 [[x1,y1],[x2,y2],[x3,y3],[x4,y4]]，按沿边框顺序排列；\n"
    "  bbox 只是它的外接正矩形，仅供定位参考，**判断贴合度一律以 obb 四条边为准**。）\n\n"
    "# 审核范围（两件事都要做，缺一不可）\n"
    "A. 查准：**每个已有框**框住的东西对不对、旋转四边形的四条边贴不贴合目标边缘。\n"
    "B. 查全：**画面上没有被任何框覆盖的地方，还有没有符合类别定义的目标**。\n"
    "   只做 A 不做 B 是失职：框里那个判对了，不等于这张图就没问题。\n\n"
    "# 判定规则（严格遵守）\n"
    "1. keep：框内物体与类别定义一致，且旋转四边形的边基本贴住目标边缘 → action=keep。\n"
    "   轻微的不贴合（差几个像素、角度略偏但主体已框住）一律 keep，不要苛求完美。\n"
    "2. modify：框内**确实是目标类别**，但旋转框**明显不贴合**（角度明显歪了、边明显\n"
    "   离开目标边缘、框明显过大/过小）→ action=modify。**框质量问题一律用 modify，禁止用 reject。**\n"
    "   **判断与给几何是两件独立的事**：先按上面的标准判 action；判了 modify 之后，\n"
    "   只有当你**能看清目标真实边缘、有把握给出更贴合的四角点**时，才附加 suggested_obb；\n"
    "   给不出可靠几何就只写 reason，不给 suggested_obb——这同样是合法且常见的结论。\n"
    "3. reject：**仅限**框内物体完全不是目标类别（框内是设备、动物、车辆、空白背景等无关内容）。\n"
    "   reason 必须写明「框内实际是什么」；理由说「符合定义/确实是该目标」时禁止判 reject。\n"
    "   特别注意：钻杆/管道常由工人手持、架设在地面或金属横梁旁——**手持的、地上的、\n"
    "   架在横梁边的钻杆仍然是钻杆**，只要框住的是杆件本体就判 keep/modify，禁止因\n"
    "   「工人手持」「地面管道」「金属横梁」等背景把框判成 reject。\n"
    "4. 标签错误 label_errors：**仅当类别清单有 2 个及以上类别、且能给出确实不同的 suggested_class 时**才输出。\n"
    "   类别清单只有一个类别时，label_errors 必须是空数组。\n"
    "5. 漏标 missed_targets（查全，必须按下面三步做，不要跳过清点直接下结论）：\n"
    "   第1步 清点：**扫视整张画面**（含边角、远景、被遮挡处），在心里列出所有\n"
    "     **符合类别定义**的目标实例及其位置。类别定义中明确排除的形态不参与清点。\n"
    "   第2步 对照：把清点结果逐个与已有旋转框比对，判断该目标是否**已被某个框覆盖**\n"
    "     （被覆盖的标准：该目标主体落在旋转四边形内，或框已框住它的绝大部分）。\n"
    "   第3步 输出：只把**清点到了、但没有任何框覆盖**的目标写进 missed_targets，\n"
    "     给出可靠 bbox（外接正矩形 [x1,y1,x2,y2]）与理由。全部被覆盖时才是空数组。\n"
    "   禁止：把已有框的一部分、遮挡残影、背景纹理、模糊难辨的影子、同一目标的重复部位、\n"
    "     「按常理推断应该有」的目标当作漏标。清晰可辨、完整可见的才报；每张图最多报 4 个。\n"
    "   **注意：本条与规则 1 相互独立。所有已有框都判 keep，也可能存在漏标。**\n"
    "6. 粘连 merged_boxes：仅在**一个框内确实包含两个及以上完整独立目标**时输出，\n"
    "   能看清各目标边界时给出 sub_bboxes（每个独立目标一个外接正矩形）。\n"
    "7. 业务合规 #compliance_issue：**仅当类别定义里明确要求检查合规/违规行为时**才添加。\n"
    "8. 建议几何 suggested_obb：**仅对 action=modify 的框**、且你有把握看清目标真实边界时，\n"
    "   给出修正后的旋转四角点 [[x1,y1],[x2,y2],[x3,y3],[x4,y4]]（与输入 obb 同一坐标空间，\n"
    "   沿边框顺序一圈）。**四角点必须是你观察图中目标真实边缘后重新估计的结果，\n"
    "   禁止照抄输入 obb 的数值**——输入框本身可能不准，照抄没有修正价值。\n"
    "   看不清/没把握就不要给。每张图最多给 3 个；reject/keep 的框一律不给 suggested_obb。\n"
    "   **每个框的建议只能描述该编号框住的那个目标，禁止把相邻框的角度/位置安到本框上。**\n\n"
    "# 输出要求\n"
    "- reason 必须写明判定依据（你看到了什么），并标注把握程度：高 / 中 / 低。\n"
    "  reason 与 action 必须逻辑一致，不得自相矛盾。\n"
    "- scan_summary 必填：写清你清点到的**符合类别定义**的目标总数、其中已被框覆盖几个、\n"
    "  未覆盖几个（例：「符合定义目标2个，已覆盖1个，未覆盖1个」）。\n"
    "  它必须与 missed_targets 的条数自洽。画面无符合定义目标时写「符合定义目标0个」。\n"
    "- 仅返回标准 JSON，不要包含任何解释文字：\n"
    "{\n"
    "  \"scan_summary\": \"符合定义目标N个，已覆盖N个，未覆盖N个\",\n"
    "  \"missed_targets\": [\n"
    "    {\"class_id\": 序号, \"bbox\": [x1, y1, x2, y2], \"reason\": \"依据+把握（限30字）\"}\n"
    "  ],\n"
    "  \"merged_boxes\": [\n"
    "    {\"box_id\": 1, \"action\": \"split | reject\", \"reason\": \"依据+把握（限30字）\",\n"
    "     \"sub_bboxes\": [[x1, y1, x2, y2], [x1, y1, x2, y2]]}\n"
    "  ],\n"
    "  \"label_errors\": [\n"
    "    {\"box_id\": 3, \"suggested_class\": 正确类别序号, \"reason\": \"依据+把握（限30字）\"}\n"
    "  ],\n"
    "  \"box_reviews\": [\n"
    "    {\"box_id\": 2, \"action\": \"keep | modify | reject\", \"reason\": \"依据+把握（限30字）\",\n"
    "     \"tags\": [\"#occluded\", \"#blur\"],\n"
    "     \"suggested_obb\": [[x1, y1], [x2, y2], [x3, y3], [x4, y4]]}\n"
    "  ]\n"
    "}\n"
    "（sub_bboxes 与 suggested_obb 都是可选字段：看不清就不输出，不要编造坐标）\n"
)


# ---- B-71：纯 python 凸多边形几何工具（obb 审核闸门/漏检去重用，禁止引入 shapely 等新依赖）----
# 实现与 B-69 实验脚本 probe_b69_obb_audit_capability.py 的 poly_iou 完全一致
# （Sutherland–Hodgman 裁剪 + 鞋带面积），该实现已在 40 图/140 框实测中验证。

def _poly_area(p) -> float:
    s = 0.0
    for i in range(len(p)):
        x1, y1 = p[i]
        x2, y2 = p[(i + 1) % len(p)]
        s += x1 * y2 - x2 * y1
    return abs(s) / 2.0


def _poly_ccw(p):
    s = 0.0
    for i in range(len(p)):
        x1, y1 = p[i]
        x2, y2 = p[(i + 1) % len(p)]
        s += x1 * y2 - x2 * y1
    return p if s >= 0 else p[::-1]


def _clip_poly(subject, clipper):
    """subject 被凸 clipper 裁剪，返回交集多边形顶点列表。"""
    out = _poly_ccw(list(subject))
    cp = _poly_ccw(list(clipper))
    for i in range(len(cp)):
        if not out:
            return []
        ax, ay = cp[i]
        bx, by = cp[(i + 1) % len(cp)]

        def inside(px, py):
            return (bx - ax) * (py - ay) - (by - ay) * (px - ax) >= -1e-9

        def inter(p1, p2):
            x1, y1 = p1
            x2, y2 = p2
            dx, dy = x2 - x1, y2 - y1
            ex, ey = bx - ax, by - ay
            den = dx * ey - dy * ex
            if abs(den) < 1e-12:
                return p2
            t = ((ax - x1) * ey - (ay - y1) * ex) / den
            return (x1 + t * dx, y1 + t * dy)

        inp, out = out, []
        for j in range(len(inp)):
            cur, prev = inp[j], inp[j - 1]
            ci, pi = inside(*cur), inside(*prev)
            if ci:
                if not pi:
                    out.append(inter(prev, cur))
                out.append(cur)
            elif pi:
                out.append(inter(prev, cur))
    return out


def _poly_iou(a, b) -> float:
    aa, ab = _poly_area(a), _poly_area(b)
    if aa <= 0 or ab <= 0:
        return 0.0
    inter = _poly_area(_clip_poly(a, b))
    u = aa + ab - inter
    return inter / u if u > 0 else 0.0


def _quad_from_raw(raw):
    """模型输出四角点（扁平 8 数或 4×2）→ [(x,y)*4]；非法返回 None。"""
    if not isinstance(raw, (list, tuple)):
        return None
    if len(raw) == 8 and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in raw):
        return [(float(raw[i]), float(raw[i + 1])) for i in range(0, 8, 2)]
    if len(raw) == 4 and all(isinstance(p, (list, tuple)) and len(p) == 2 for p in raw):
        try:
            return [(float(p[0]), float(p[1])) for p in raw]
        except (TypeError, ValueError):
            return None
    return None


# 无框图专用「纯查全」提示词。
# 为什么单独一份：DEFAULT_AUDIT_PROMPT 的主线是「逐框查准 + 顺带查全」，
# 对一张一个框都没有的图，模型会被「已有标注框：[]」和逐框规则带偏，
# 要么直接回「无框可审」，要么编出不存在的 box_id。无框图唯一要回答的问题是
# 「画面里有没有符合定义、却完全没被标注的目标」，所以把查全三步法提为主线。
# 与主模板一样：只写方法论，通篇不含任何具体类别名，类别差异由 {labels_text} 注入。
RECALL_ONLY_PROMPT = (
    "# Role\n"
    "你是资深的工业视觉数据审核专家。这张图片**当前没有任何标注框**。\n"
    "你的唯一任务：判断画面里是否存在**符合类别定义、却完全没有被标注**的目标（漏检）。\n"
    "核心原则：**只报告有充分把握的目标；不确定就不报。宁可漏报，不可错报。**\n\n"
    "# Context\n"
    "- 目标类别定义（含审核标准）：\n{labels_text}\n"
    "- 已有标注框：无（本图一个框都没有，不存在「已被覆盖」的目标）\n\n"
    "# 判定步骤（必须按顺序做，不要跳过清点直接下结论）\n"
    "第1步 清点：**扫视整张画面**（含边角、远景、被遮挡处），在心里列出所有\n"
    "  **符合类别定义**的目标实例及其位置。只数符合定义的：凡类别定义中\n"
    "  明确排除的姿态/形态/物体，**不属于该类别，不参与清点，也不得报为漏标**。\n"
    "第2步 定位：为每个清点到的目标给出可靠 bbox（{bbox_hint}）。\n"
    "第3步 输出：把**清晰可辨、完整可见、能给出可靠 bbox** 的目标写进 missed_targets。\n"
    "  画面确实没有符合定义的目标时，missed_targets 为空数组，\n"
    "  scan_summary 写「符合定义目标0个」——这是正常结论，不要为了凑数编目标。\n"
    "禁止：把背景纹理、模糊到人畜难辨的影子、同一目标的重复部位、\n"
    "  以及「按常理推断应该有」的目标当作漏标。每张图最多报 4 个。\n\n"
    "# 输出要求\n"
    "- reason 必须写明判定依据（你看到了什么），并标注把握程度：高 / 中 / 低。\n"
    "- scan_summary 必填：写清你清点到的**符合类别定义**的目标总数、未覆盖几个\n"
    "  （本图无框，已覆盖恒为 0；例：「符合定义目标2个，已覆盖0个，未覆盖2个」）。\n"
    "  它必须与 missed_targets 条数自洽（把握不足可不报，但要说明「另N个模糊不清未报」）。\n"
    "- box_reviews 必须是空数组：本图没有框可审，不要编造 box_id。\n"
    "- 仅返回标准 JSON，不要包含任何解释文字：\n"
    "{\n"
    "  \"scan_summary\": \"符合定义目标N个，已覆盖0个，未覆盖N个\",\n"
    "  \"missed_targets\": [\n"
    "    {\"class_id\": 序号, \"bbox\": [x1, y1, x2, y2], \"reason\": \"依据+把握（限30字）\"}\n"
    "  ],\n"
    "  \"box_reviews\": []\n"
    "}\n"
)


class SAMService:
    # ---- 批量 L2 审核全局并发闸门（类级共享：跨实例、跨用户、跨任务生效）----
    # 为什么放类级：路由层 sam_service 是模块级单例，但测试/其他服务可能新建实例；
    # 全局闸门的语义是「整台后端对同一张 GPU 的总在途审核数」，必须与实例无关。
    # asyncio.Semaphore 在 Python 3.10+ 首次 acquire 时才绑定事件循环，
    # 类级预创建安全；生产进程只有一个事件循环。
    _audit_gate: Optional[asyncio.Semaphore] = None
    _audit_gate_cap: int = 0
    _audit_inflight: int = 0        # 当前真实在途的审核请求数（测试断言用）
    _audit_peak_inflight: int = 0   # 历史峰值（只增不减，供验证闸门上限）

    @classmethod
    def _get_audit_gate(cls, cap: int) -> asyncio.Semaphore:
        """取（或按新上限重建）全局审核闸门。cap 来自配置，变更即重建。"""
        cap = max(1, min(int(cap or 16), 64))
        if cls._audit_gate is None or cls._audit_gate_cap != cap:
            cls._audit_gate = asyncio.Semaphore(cap)
            cls._audit_gate_cap = cap
        return cls._audit_gate

    def __init__(self):
        self._detector = None
        self._detector_name = None
        self._sam = None
        self._sam_name = None
        # 点选抠图的交互式预测器缓存：同一张图只做一次图像编码（占 90% 耗时），
        # 后续补点/点掉只走提示解码（实测 CPU：首次 4-6s → 微调 0.15-0.25s）
        self._sam_pred = None
        self._sam_pred_img = None      # 预测器当前已编码的图（路径）
        self._sam_pred_key = None      # 权重|imgsz|device 指纹，配置变了就重建
        # B-40：SAM 单例是跨请求共享的（批量精修/单图 AI 标注/点选抠图都在用），
        # 批量收尾要卸载还显存，但不能把正在跑的单图推理打断 → 用占用计数保护：
        # 每条推理路径登记占用，批量 finally 只在计数归零时才真正置 None。
        # threading.Lock 而非 asyncio.Lock：登记发生在 to_thread 的工作线程里。
        self._sam_users = 0
        self._sam_users_lock = threading.Lock()
        # GroundingDINO（Transformers 集成）缓存
        self._gd_processor = None
        self._gd_model = None
        self._gd_name = None
        # 缓存最后一次传给 YOLO-World 的提示词列表，避免多类别时每张图重复重新编码
        self._detector_prompts: Optional[List[str]] = None
        # 「本库已训模型」引擎：按 registry 里的 best.pt 缓存一份 YOLO 实例
        self._trained = None                 # ultralytics.YOLO 实例
        self._trained_id = None              # 当前缓存对应的模型版本 id（换版本时自动重载）
        self._trained_map_key = None         # 类别映射缓存的指纹（类别集合变了就重算）
        self._trained_map: Optional[dict] = None
        # 送大模型前的图片编码缓存：同一张图「检测」「L2 审核」会各自调用一次千问，
        # 旧版每次都在 Python 里重做一遍 PIL 缩放+JPEG 编码（1920 图 50~180ms/次）。
        # 以 (路径, mtime, 大小, 最长边, 质量) 为键，只留最近 4 张，防内存堆积。
        from collections import OrderedDict
        self._qwen_img_cache: "OrderedDict[tuple, str]" = OrderedDict()
        self._lock = asyncio.Lock()
        self.batch_tasks: Dict[str, BatchTask] = {}
        self.annotation_service = AnnotationService()
        # 最近一次千问 HTTP 失败的真实原因（含响应体）。批量审核据此把
        # 「模型名不存在」这类配置错误显示到界面，而不是只报「无输出」。
        self._last_qwen_error: Optional[str] = None
        # B80-FIX：最近一次千问响应的 finish_reason（"length"=输出截断证据），失败取证落盘用。
        self._last_qwen_finish_reason: Optional[str] = None

    # ------------------------------------------------------------------
    # 配置读写
    # ------------------------------------------------------------------
    def _config_path(self) -> Path:
        return settings.SAM_CONFIG_FILE

    def _read_config(self) -> dict:
        cfg = dict(DEFAULT_CONFIG)
        overrides = {}
        p = self._config_path()
        if p.exists():
            try:
                saved = load_json(p)
                cfg.update(saved)
                overrides = saved
            except Exception:
                pass
        # Docker 部署（Ollama）：backend 容器内通过服务名访问 ollama 服务；
        # 仅当用户未在 UI 显式配置过 endpoint 时注入，本地联调默认值不受影响
        env_endpoint = os.environ.get("OLLAMA_HOST", "").strip()
        if env_endpoint and "qwen_endpoint" not in overrides:
            cfg["qwen_endpoint"] = env_endpoint.rstrip("/")
        # Qwen3-VL 部署配套：OLLAMA_QWEN_MODEL 环境变量覆盖模型名（未在 UI 显式配置时）
        env_qwen_model = os.environ.get("OLLAMA_QWEN_MODEL", "").strip()
        if env_qwen_model and "qwen_model" not in overrides:
            cfg["qwen_model"] = env_qwen_model
        return cfg

    def _save_config(self, cfg: dict) -> None:
        p = self._config_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2, ensure_ascii=False)

    def get_config(self) -> dict:
        return self._read_config()

    def _task_labels_desc(self, task_id: str) -> Optional[dict]:
        """回溯 标注任务→数据集→归属模型 的 labels_dict.json，
        取出标签字典（index/english_code/chinese_name/chinese_desc/ai_prompt_en）：
        - chinese_name + chinese_desc → 千问 VL 提示词，提升大模型对业务类别的识别精度；
        - ai_prompt_en → GroundingDINO / YOLO-World 的英文检测提示词（见 _prompts_with_dict）。
        任一层缺失均返回 None（不阻断标注，回退到纯类别名提示词）。
        """
        try:
            task_file = settings.ANNOTATIONS_DIR / task_id / "task.json"
            if not task_file.exists():
                print(f"qwen: [DEBUG] task.json 不存在: {task_file}")
                return None
            task_meta = load_json(task_file)
            dataset_id = task_meta.get("dataset_id")
            if not dataset_id:
                print(f"qwen: [DEBUG] task.json 没有 dataset_id: {task_meta}")
                return None
            # 数据集一律为 datasets/{dataset_id}/meta.json（无 version 子目录）
            ds_meta_file = settings.DATASETS_DIR / dataset_id / "meta.json"
            if not ds_meta_file.exists():
                print(f"qwen: [DEBUG] meta.json 不存在: {ds_meta_file}")
                return None
            ds_meta = load_json(ds_meta_file)
            model_id = ds_meta.get("model_id")
            if not model_id:
                print(f"qwen: [DEBUG] meta.json 没有 model_id: {ds_meta}")
                return None
            dict_file = settings.REGISTRY_DIR / model_id / "labels_dict.json"
            if not dict_file.exists():
                print(f"qwen: [DEBUG] labels_dict.json 不存在: {dict_file}")
                return None
            full_dict = load_json(dict_file)
            labels = (full_dict or {}).get("labels") or []
            print(f"qwen: [DEBUG] task={task_id} → dataset={dataset_id} → model={model_id} → labels_count={len(labels)} → chinese_names={[l.get('chinese_name') for l in labels]}")
            return {"model_id": model_id, "labels": labels}
        except Exception as e:
            print(f"qwen: 读取标签字典失败(不影响标注): {e}")
            import traceback; traceback.print_exc()
            return None

    def update_config(self, request) -> dict:
        cfg = self._read_config()
        updates = request.model_dump(exclude_unset=True) if hasattr(request, "model_dump") else {}
        for k, v in updates.items():
            if v is not None:
                cfg[k] = v
        self._save_config(cfg)
        # 清空检测器单例缓存：修改引擎/权重后无需重启，下次推理自动按新配置重新加载
        self._detector = None
        self._detector_name = None
        self._detector_prompts = None
        self._gd_model = None
        self._gd_processor = None
        self._gd_name = None
        self._trained = None
        self._trained_id = None
        self._trained_map = None
        self._trained_map_key = None
        # B-40：此前独漏 SAM——改 sam_weights/imgsz 后旧模型仍常驻显存且被继续复用。
        # 与检测器同一语义：丢引用让下次推理按新配置重载；_sam_pred 连同 img/key
        # 一起清，否则旧预测器（内部持有权重）还在缓存里，等于没卸。
        self._sam = None
        self._sam_name = None
        self._sam_pred = None
        self._sam_pred_img = None
        self._sam_pred_key = None
        # 只丢 Python 引用不会把显存还给 OS：CUDA 缓存分配器仍持有历史块，必须显式归还
        self._release_cuda_cache()
        return cfg

    # ------------------------------------------------------------------
    # 多引擎解析
    # ------------------------------------------------------------------
    def _active_detectors(self, cfg: dict) -> list:
        """返回本次要运行的检测引擎列表（支持多引擎同时检测，结果合并、自动去重保序）。
        detectors 列表非空时优先；否则回退到旧的单引擎字段 detector。
        """
        multi = cfg.get("detectors") or []
        if multi:
            dets = []
            for d in multi:
                if d not in dets:
                    dets.append(d)
            return dets
        det = cfg.get("detector", "yolo_world")
        return [det] if det and det != "none" else []

    # ------------------------------------------------------------------
    # 检测模型管理
    # ------------------------------------------------------------------
    def _model_locations(self) -> List[Path]:
        """检测模型可能存放的位置：统一目录 + 用户上传的自定义模型目录 + 项目 backend 根目录（兼容旧文件）"""
        return [settings.SAM_MODELS_DIR, settings.CUSTOM_MODELS_DIR, settings.BASE_DIR]

    def _find_model_file(self, weights: str) -> str:
        """将配置里的权重名解析为实际文件路径；找不到则原样返回交给 ultralytics 处理"""
        p = Path(weights)
        if p.is_absolute() and p.exists():
            return str(p)
        for d in self._model_locations():
            cand = d / weights
            if cand.exists():
                return str(cand)
        return weights

    def list_models(self) -> List[dict]:
        """列出可用的检测模型（.pt 文件）"""
        found = {}
        for d in self._model_locations():
            if not d.exists():
                continue
            for f in d.glob("*.pt"):
                # 悬空符号链接（目标 .pt 随镜像/卷变更消失）glob 仍能匹配到，
                # 但 stat() 会抛 FileNotFoundError；旧实现让整个 /sam/models 直接 500
                # （标注页点「模型」按钮时并发三个 GET 之一，弹窗因此打不开）。
                # 单个坏文件跳过即可，不能拖挂整个模型列表。
                try:
                    size_mb = round(f.stat().st_size / 1e6, 1)
                except OSError:
                    continue
                found.setdefault(f.name, {
                    "name": f.name,
                    "size_mb": size_mb,
                    "path": str(f),
                })
        return sorted(found.values(), key=lambda x: x["name"])

    def save_model(self, filename: str, data: bytes) -> Path:
        """保存上传的检测模型到统一目录"""
        settings.SAM_MODELS_DIR.mkdir(parents=True, exist_ok=True)
        dest = settings.SAM_MODELS_DIR / filename
        dest.write_bytes(data)
        return dest

    # ------------------------------------------------------------------
    # 设备解析
    # ------------------------------------------------------------------
    @staticmethod
    def _normalize_device(device) -> str:
        """把各种设备写法统一成 torch 认识的字符串。

        裸数字 "0" 直接交给 torch 会抛 Invalid device string: '0'（真机踩过：
        GroundingDINO 每张图都推理失败、日志里刷 "Invalid device string: '0'"）。
        所以 auto 分支的结果也要过这里——device_manager 早先返回的正是裸索引 "0"。
        """
        device = str(device if device is not None else "").strip()
        if device in ("", "none", "cpu"):
            return "cpu"
        if device.isdigit():
            return f"cuda:{device}"
        if device.lower() in ("gpu", "cuda"):
            return "cuda:0"
        return device

    def _resolve_device(self, cfg: dict) -> str:
        device = cfg.get("device", "auto")
        if device == "auto":
            # 兼容各种写法：数字索引 "0"/1 → cuda:N；"gpu"/"cuda" → cuda:0。
            return self._normalize_device(get_best_device())
        return self._normalize_device(device)

    # ------------------------------------------------------------------
    # 模型加载（单例缓存）
    # ------------------------------------------------------------------
    def _load_detector(self, cfg: dict, det_type: str = None):
        det_type = det_type or cfg.get("detector", "yolo_world")
        if det_type == "none":
            return None
        if det_type == "qwen_vl":
            # 千问 VL 为远程/本地大模型服务，无需加载本地检测权重；返回就绪标记
            return True
        if det_type == "grounding_dino":
            # GroundingDINO 走 Transformers 集成，加载后返回占位标记表示已就绪
            self._load_grounding_dino(cfg)
            return True
        if det_type == "trained_model":
            # 本库已训模型：权重在 registry/{model_id}/weights/best.pt，不是模型目录里的通用权重
            return self._load_trained(cfg)
        # 默认 yolo_world
        if self._detector is not None:
            return self._detector
        weights = cfg.get("detector_weights", "yolov8s-world.pt")
        from ultralytics import YOLO
        self._detector = YOLO(self._find_model_file(weights))
        self._detector_name = weights
        return self._detector

    def _load_engine(self, det: str, cfg: dict):
        """按引擎名加载对应检测模型（多引擎预加载/可用性检查用）；单例缓存，unused 引擎不加载"""
        if det == "grounding_dino":
            self._load_grounding_dino(cfg)
            return True
        if det == "qwen_vl":
            # 千问 VL 为远程/本地大模型服务，无需加载本地权重
            return True
        if det == "trained_model":
            return self._load_trained(cfg)
        return self._load_detector(cfg, det_type=det if det != "yolo_world" else None)

    # ------------------------------------------------------------------
    # 「本库已训模型」引擎
    # ------------------------------------------------------------------
    def _trained_dir(self, model_id: str) -> Path:
        return settings.REGISTRY_DIR / (model_id or "")

    def _trained_weights(self, model_id: str) -> Optional[Path]:
        """定位某个模型版本落盘的权重：优先约定路径 registry/{id}/weights/best.pt，
        其次回退 model.json 里记录的 weights_path（历史记录存放位置可能不同）。"""
        if not model_id:
            return None
        d = self._trained_dir(model_id)
        cand = d / "weights" / "best.pt"
        if cand.exists():
            return cand
        try:
            meta = load_json(d / "model.json")
        except Exception:
            return None
        p = str(meta.get("weights_path") or "").strip()
        if p and Path(p).exists():
            return Path(p)
        return None

    def _trained_meta(self, model_id: str) -> dict:
        try:
            return load_json(self._trained_dir(model_id) / "model.json")
        except Exception:
            return {}

    def _load_trained(self, cfg: dict):
        """加载本库已训模型的权重（单例缓存，换版本自动重载）。未选版本/权重缺失返回 None。"""
        model_id = str(cfg.get("trained_model_id") or "").strip()
        if not model_id:
            print("trained_model: 尚未选择本库已训模型版本，预标注跳过")
            return None
        weights = self._trained_weights(model_id)
        if weights is None:
            print(f"trained_model: 模型版本 {model_id} 找不到权重文件（best.pt），预标注跳过")
            return None
        if self._trained is not None and self._trained_id == model_id:
            return self._trained
        from ultralytics import YOLO
        self._trained = YOLO(str(weights))
        self._trained_id = model_id
        self._trained_map = None
        self._trained_map_key = None
        print(f"trained_model: 已加载 {model_id} → {weights.name}")
        return self._trained

    def _trained_names(self, model) -> List[str]:
        """模型自带的类别名列表（按下标顺序，与推理结果 cls 对齐）。"""
        names = getattr(model, "names", None) or {}
        if isinstance(names, dict):
            try:
                return [str(names[i]) for i in sorted(names)]
            except Exception:
                return [str(v) for v in names.values()]
        return [str(n) for n in names]

    def _trained_class_map(self, model, classes: List[str], cfg: dict) -> dict:
        """模型类别下标 → 本任务类别下标 的映射。

        训练产出的类别名与标注任务的英文标签不一定逐字相同（大小写、中文名的情况都有），
        所以这里用「英文标签码 → 中文名 → 中文描述 → ai_prompt_en」四条别名依次兜底；
        对不上的类别直接丢弃，避免把"安全帽"这类无关模型的框硬塞进"积水"任务里。
        """
        key = (self._trained_id, tuple(classes or ()))
        if self._trained_map is not None and self._trained_map_key == key:
            return self._trained_map
        # B-64：类别判定统一走 class_labels 的单一契约，与 prepare 的类号映射、
        # 自动归属使用同一套别名 + 归一化规则（此前这里另写了一套 by_code/by_alias）。
        from src.utils.class_labels import build_alias_index, resolve_class
        canonical = [str(c).strip() for c in (classes or [])]
        rows = []
        for lab in self._dict_labels(cfg) or []:
            i = lab.get("index")
            if not isinstance(i, int) or i < 0 or i >= len(canonical):
                continue
            rows.append({
                "index": i,
                "english_code": canonical[i],  # 任务类别名即规范名，下标即 YOLO 类号
                "chinese_name": lab.get("chinese_name"),
                "chinese_desc": lab.get("chinese_desc"),
                "ai_prompt_en": lab.get("ai_prompt_en"),
                # 库字典里的英文码也当别名：库改名后旧权重仍能对齐
                "aliases": [lab.get("english_code")],
            })
        idx_map, names_map = build_alias_index(rows, canonical)
        mapping = {}
        for mid, name in enumerate(self._trained_names(model)):
            r = resolve_class(name, idx_map, names_map)
            cid = r["class_id"]
            if cid is None:
                # 名字里带序号前缀（如 "0 helmet"）时再试一次去前缀匹配
                tail = str(name).split(" ", 1)[-1].strip() if " " in str(name) else ""
                if tail:
                    cid = resolve_class(tail, idx_map, names_map)["class_id"]
            if cid is not None:
                mapping[mid] = cid
        self._trained_map = mapping
        self._trained_map_key = key
        print(
            f"trained_model: 类别对齐 {self._trained_names(model)} → {classes}；"
            f"可用映射 {mapping or '无（本次不会产出预标注框，请检查标签英文名）'}"
        )
        return mapping

    def _library_root_of(self, model_id: str) -> str:
        """任意模型版本 id → 所属算法库根 id（历史记录没写该字段时认为它自己就是库根）。"""
        if not model_id:
            return ""
        meta = self._trained_meta(model_id)
        return str(meta.get("library_root_id") or model_id)

    def _apply_task_type_gate(self, task_id: str, cfg: dict) -> dict:
        """B-21a 任务类型闸门：detect/obb 数据集的预标注一律不产 polygon，只出矩形。

        预标注的全部轮廓产出（零样本+SAM 精修 :3261、本库已训分割模型 :1721）都只看
        cfg["sam_return_polygon"]，所以在能拿到 task_id 的入口统一把它关掉即可，
        各引擎/精修函数零改动。sam_enabled / batch_sam_enabled 语义不动：
        detect 下 SAM 仍照常跑，只收紧外接矩形、不输出轮廓。
        segment（含缺省兜底以外的显式声明）完全不受影响。
        任务→数据集解析失败时不加闸（保持旧行为，不因排障信息缺失改变产出）。
        """
        # 分类数据集：预标注整体不适用 → 400（不是"关掉轮廓"）。必须在下面 try 之外调用：
        # 那里 `except Exception` 会把闸门抛的 400 吞掉、当成"解析失败不加闸"继续跑，
        # 于是分类数据集照样按 segment 出轮廓并写回标注 —— 正是要防的那种污染。
        self._reject_classify_task(task_id)
        try:
            ds_id, _ = self._task_dataset_model(task_id)
            if not ds_id:
                return cfg
            task_type = dataset_task(settings.DATASETS_DIR / ds_id)
            if task_type in ("detect", "obb"):
                cfg = dict(cfg)
                cfg["sam_return_polygon"] = False
                print(f"task_gate: task={task_id} dataset={ds_id} 任务类型={task_type}，预标注只出矩形框")
        except Exception as e:
            print(f"task_gate: 解析数据集任务类型失败(不加闸): {e}")
        return cfg

    def _reject_classify_task(self, task_id: str) -> None:
        """任务所属数据集是分类（classify）时抛 HTTPException(400, 中文原因)。

        分类数据集没有框也没有标注文件，AI 预标注（含批量/交互式）对它只会产出
        "看不出类别"的错误框并污染标注目录。任务→数据集解析不到时静默放行，
        与 _apply_task_type_gate 的旧口径一致（不因排障信息缺失改变行为）。
        """
        try:
            ds_id, _ = self._task_dataset_model(task_id)
        except Exception as e:  # noqa: BLE001
            print(f"classify_gate: 解析任务数据集失败(不拦): {e}")
            return
        if not ds_id:
            return
        guard_not_classify(settings.DATASETS_DIR / ds_id, "prelabel")

    def _task_dataset_model(self, task_id: str) -> tuple:
        """标注任务 → (数据集 id, 数据集归属的模型/算法库 id)。"""
        try:
            task_file = settings.ANNOTATIONS_DIR / task_id / "task.json"
            if not task_file.exists():
                return "", ""
            dataset_id = load_json(task_file).get("dataset_id") or ""
            ds_file = settings.DATASETS_DIR / dataset_id / "meta.json"
            if not dataset_id or not ds_file.exists():
                return dataset_id, ""
            return dataset_id, load_json(ds_file).get("model_id") or ""
        except Exception as e:
            print(f"trained_model: 解析任务归属失败: {e}")
            return "", ""

    def list_trained_versions(self, task_id: str = "") -> dict:
        """可用来预标注的已训模型版本清单（只列本算法库自己训练、且有 best.pt 的版本）。

        B-60：只返回本库版本。跨库模型的类别字典与当前标注任务不一致，
        _trained_class_map 会映射为空 → _detect_trained 直接返回 []（静默 0 个框），
        列在下拉里只会让用户以为模型坏了。other_library_count 仅供排障统计。
        """
        _, owner_model = self._task_dataset_model(task_id) if task_id else ("", "")
        root = self._library_root_of(owner_model) if owner_model else ""
        mine = []
        other_count = 0
        registry = settings.REGISTRY_DIR
        # 库根 id → 库名，缓存避免每个版本都重读一次 model.json
        lib_names: dict = {}

        def _lib_name(rid: str) -> str:
            if not rid:
                return ""
            if rid not in lib_names:
                lib_names[rid] = str(self._trained_meta(rid).get("display_name") or "").strip()
            return lib_names[rid]

        if registry.exists():
            for d in sorted(registry.iterdir()):
                if not d.is_dir() or not (d / "model.json").exists():
                    continue
                mid = d.name
                weights = self._trained_weights(mid)
                if weights is None:
                    continue  # 没有权重的版本（如刚新建的算法库根）不能用来预标注
                meta = self._trained_meta(mid)
                if meta.get("empty"):
                    continue
                lroot = self._library_root_of(mid)
                if not (bool(root) and lroot == root):
                    other_count += 1
                    continue  # 跨库版本不进下拉（类别对不上，选了也一个框都不出）
                try:
                    size_mb = round(weights.stat().st_size / 1e6, 1)
                except OSError:
                    continue  # 权重在扫描期间被删/悬空，跳过，别拖挂整个下拉
                mine.append({
                    "model_id": mid,
                    # 模型管理页的重命名必须出现在这里：用户在管理页起的名字
                    # （如「积水分割v1（139张精修·服务器训练）」）是唯一可读的标识，
                    # 只给 version/model_id 会让人在预标注下拉里挑不出该用哪个权重。
                    "display_name": str(meta.get("display_name") or "").strip(),
                    "library_name": _lib_name(lroot),
                    "version": meta.get("version") or "",
                    "task": meta.get("task") or "",
                    "classes": meta.get("classes") or [],
                    "status": meta.get("status") or "",
                    "base_model": meta.get("base_model") or "",
                    "created_at": meta.get("created_at") or "",
                    "imgsz": meta.get("imgsz"),
                    "weights_name": weights.name,
                    "size_mb": size_mb,
                    "same_library": True,
                })
        mine.sort(key=lambda x: x.get("created_at") or "", reverse=True)
        return {
            "library_root_id": root,
            "versions": mine,
            "same_library_count": len(mine),
            "other_library_count": other_count,
        }

    def _resolve_gd_model_name(self, model_name: str) -> str:
        """本地优先解析 GroundingDINO 模型：若已下载到 SAM_MODELS_DIR/<名称> 则用本地路径，避免联网"""
        tail = model_name.rstrip("/").rsplit("/", 1)[-1]
        local_dir = settings.SAM_MODELS_DIR / tail
        if local_dir.exists() and (local_dir / "config.json").exists():
            return str(local_dir)
        return model_name

    def _load_grounding_dino(self, cfg: dict):
        """加载 Transformers 集成的 GroundingDINO（模型 + 处理器）"""
        if self._gd_model is not None:
            return self._gd_processor, self._gd_model
        model_name = self._resolve_gd_model_name(cfg.get("grounding_dino_model", "IDEA-Research/grounding-dino-tiny"))
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        self._gd_processor = AutoProcessor.from_pretrained(model_name)
        self._gd_model = AutoModelForZeroShotObjectDetection.from_pretrained(model_name)
        self._gd_name = model_name
        try:
            self._gd_model.to(self._resolve_device(cfg))
        except Exception:
            # 关键：搬设备失败不能把半初始化的模型留在缓存里。否则 self._gd_model 非 None，
            # 后续每张图都直接复用这个还躺在 CPU 上的模型 / 或继续抛同样的错，
            # 看起来"模型已加载成功"实则永远不工作（真机 '0' 事故就是这样被掩盖的）。
            self._gd_model = None
            self._gd_processor = None
            self._gd_name = None
            raise
        self._gd_model.eval()
        return self._gd_processor, self._gd_model

    def _load_sam(self, cfg: dict, force: bool = False):
        """加载 SAM。force=True 供「点选抠图」使用：

        sam_enabled 那个开关管的是"AI 预标注要不要顺带描轮廓"，
        抠图是用户主动点击才触发的，和它无关，关掉开关也该能用。
        """
        if self._sam is not None:
            return self._sam
        if not force and not cfg.get("sam_enabled", True):
            return None
        weights = cfg.get("sam_weights", "sam_b.pt")
        from ultralytics import SAM
        # 优先从本地模型目录（sam/、custom/、backend 根目录）解析权重，找不到再由 ultralytics 自动联网下载
        self._sam = SAM(self._find_model_file(weights))
        self._sam_name = weights
        return self._sam

    # ------------------------------------------------------------------
    # B-40：SAM 显存回收（占用计数 + 安全 empty_cache）
    # ------------------------------------------------------------------
    class _SamUseGuard:
        """同一个对象既能 `with`（工作线程/同步段）又能 `async with`（协程段）。
        为什么不用 @contextmanager：批量主循环要在 async with self._lock 后继续
        登记占用，同步上下文管理器没有 __aenter__，分开写两套又容易漏配对。"""

        def __init__(self, svc):
            self._svc = svc

        def __enter__(self):
            with self._svc._sam_users_lock:
                self._svc._sam_users += 1
            return self

        def __exit__(self, *exc):
            with self._svc._sam_users_lock:
                self._svc._sam_users -= 1
            return False

        async def __aenter__(self):
            return self.__enter__()

        async def __aexit__(self, *exc):
            return self.__exit__(*exc)

    def _sam_in_use(self):
        """登记一次 SAM 占用（批量/单图/点选/交互式推理都走这里）。
        批量收尾卸载前看计数：>0 说明还有别的请求正拿着模型跑，不能置 None。"""
        return self._SamUseGuard(self)

    def _release_cuda_cache(self) -> None:
        """把 PyTorch 缓存分配器持有的空闲显存块还给 OS（置 None 只丢引用，不触发归还）。
        torch 未安装 / CPU 部署 / CUDA 不可用时静默跳过——参照 train_script.py:620-626
        的既有写法，任何环境都不允许因为这行清理而抛错。"""
        try:
            import gc
            import torch
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def _release_sam_after_batch(self) -> None:
        """批量收尾（正常/异常/取消共用）：没有其他使用者时卸载 SAM 并归还显存。
        仍有占用就什么都不动：宁可本批显存延后回收（下一个批量收尾或改配置时再卸），
        也不能打断正在进行的单图/点选请求（能力边界见 B-40 文档）。
        GroundingDINO 刻意不动：检测主引擎下一批还要用，卸载只会拖慢。"""
        with self._sam_users_lock:
            busy = self._sam_users > 0
        if busy:
            return
        self._sam = None
        self._sam_name = None
        self._sam_pred = None
        self._sam_pred_img = None
        self._sam_pred_key = None
        self._release_cuda_cache()

    # ------------------------------------------------------------------
    # 可用性 / 校验
    # ------------------------------------------------------------------
    async def is_available(self) -> dict:
        cfg = self._read_config()

        def _check() -> dict:
            try:
                det_ok = True
                for det in self._active_detectors(cfg):
                    try:
                        if self._load_engine(det, cfg) is None:
                            det_ok = False
                    except Exception:
                        det_ok = False
                sam_ok = True
                if cfg.get("sam_enabled", True):
                    sam = self._load_sam(cfg)
                    sam_ok = sam is not None
                return {
                    "available": det_ok and sam_ok,
                    "detector_ok": det_ok,
                    "sam_ok": sam_ok,
                    "device": self._resolve_device(cfg),
                }
            except Exception as e:
                return {"available": False, "error": str(e)}

        return await asyncio.to_thread(_check)

    async def validate_model(self) -> dict:
        cfg = self._read_config()

        def _validate() -> dict:
            try:
                checks = {}
                for det in self._active_detectors(cfg):
                    try:
                        if det == "grounding_dino":
                            self._load_grounding_dino(cfg)
                        elif det == "qwen_vl":
                            # 千问是远程/本地大模型服务，没有权重可加载，这里只做登记
                            pass
                        elif det == "trained_model":
                            # 本库已训模型不能 set_classes（会把训练学到的类别覆盖掉），
                            # 只做"权重能否加载 + 能否跑一次推理"的最小验证
                            m = self._load_trained(cfg)
                            if m is None:
                                raise RuntimeError("未选择已训模型版本，或该版本没有 best.pt 权重文件")
                            m.predict(
                                np.zeros((64, 64, 3), dtype=np.uint8),
                                conf=0.5,
                                verbose=False,
                                imgsz=64,
                                device=self._resolve_device(cfg),
                            )
                        else:
                            model = self._load_engine(det, cfg)
                            if model is not None:
                                model.set_classes(["test"])
                                model.predict(
                                    np.zeros((64, 64, 3), dtype=np.uint8),
                                    conf=0.5,
                                    verbose=False,
                                    imgsz=64,
                                    device=self._resolve_device(cfg),
                                )
                    except Exception:
                        checks[f"detector:{det}"] = "fail"
                    else:
                        checks[f"detector:{det}"] = "ok"
                if cfg.get("sam_enabled", True):
                    self._load_sam(cfg)
                    checks["sam"] = "ok"
                return {"ok": True, "checks": checks}
            except Exception as e:
                return {"ok": False, "error": str(e)}

        return await asyncio.to_thread(_validate)

    # ------------------------------------------------------------------
    # 单图预标注
    # ------------------------------------------------------------------
    async def auto_label(self, task_id: str, image_id: str,
                         classes: List[str], conf: Optional[float] = None,
                         prompts: Optional[List[str]] = None) -> dict:
        cfg = self._read_config()
        conf = conf if conf is not None else cfg.get("conf", 0.25)

        item = await self._get_item(task_id, image_id)
        if not item:
            raise ValueError("Image not found in task")

        img_abs = settings.DATA_DIR / item["image_path"]
        if not img_abs.exists():
            raise ValueError(f"Image file not found: {img_abs}")

        # B-21a：detect/obb 数据集不产轮廓（叠加在 sam_return_polygon 全局开关之上）
        cfg = self._apply_task_type_gate(task_id, cfg)

        # 标签字典（中文名/中文描述/英文检测提示词）：千问靠中文描述理解业务类别，
        # GroundingDINO / YOLO-World 靠 ai_prompt_en 才认得"积水"这类英文不存在的词，
        # 因此不论哪个引擎在用都要解析一次（失败返回 None，不阻断标注）
        ld = self._task_labels_desc(task_id)
        if ld:
            cfg = dict(cfg)
            cfg["qwen_labels_desc"] = ld

        # 模型推理非线程安全，加锁串行化，避免并发访问导致模型状态损坏
        t_det = time.perf_counter()
        async with self._lock:
            # B-40：登记占用，防止批量收尾把本请求正在用的 SAM 单例卸掉
            with self._sam_in_use():
                boxes = await asyncio.to_thread(self._run_auto_label_sync, img_abs, classes, conf, cfg, prompts)
        det_ms = (time.perf_counter() - t_det) * 1000
        # L2 千问审核（设计文档 §6.2/§6.3）：qwen 启用时对预标注结果自动二次审核。
        # box_id = 返回列表下标，前端按此映射审核结论到对应框。
        # 实测（qwen3-vl:4b）审核比检测还贵：检测 ≈450ms、审核 ≈1350ms，
        # 所以给了 qwen_audit_enabled 开关；关掉后需要审核再点「AI 审核当前图」。
        audit, audit_msg = None, None
        audit_ms = 0.0
        if boxes and cfg.get("qwen_enabled", False) and cfg.get("qwen_audit_enabled", True):
            for i, b in enumerate(boxes):
                b["box_id"] = i
            t_audit = time.perf_counter()
            # B-71：按数据集 task 分流审核链路（obb 走旋转框专用一套）
            cfg_audit = dict(cfg)
            cfg_audit["qwen_audit_task"] = self._audit_task_type(task_id)
            audit, audit_msg = await asyncio.to_thread(
                self.qwen_audit_detections, img_abs, boxes,
                cfg.get("qwen_labels_desc"), cfg_audit, classes
            )
            audit_ms = (time.perf_counter() - t_audit) * 1000
        elif boxes and cfg.get("qwen_enabled", False):
            audit_msg = "已关闭自动 L2 审核（AI 标注模型设置里可开），需要时点「AI 审核当前图」"
        print(f"qwen: 单图耗时 检测={det_ms:.0f}ms 审核={audit_ms:.0f}ms "
              f"合计={det_ms + audit_ms:.0f}ms 框数={len(boxes)} 图={image_id}")
        return {
            "image_id": image_id,
            "width": item["width"],
            "height": item["height"],
            "boxes": boxes,
            "audit": audit,
            "audit_message": audit_msg,
        }

    # ------------------------------------------------------------------
    # 点选抠图（智能抠图）：点一下目标 → SAM 描出轮廓 → 直接落一个分割标注
    # ------------------------------------------------------------------
    async def point_label(self, task_id: str, image_id: str, class_id,
                          points: List[dict]) -> dict:
        """按"点提示"做分割，也就是修图软件里智能抠图的那套交互。

        和 interactive_label 的本质区别：那条要先让检测器猜出方框，猜不出来
        （碎水洼、连成一大片的浅水面）就没辙；这条完全由用户点的位置决定，
        点哪儿抠哪儿，拐角不用人一个一个描。
        points: [{"x": 原图像素x, "y": 原图像素y, "label": 1|0}, ...]
                 label=1 点在物体上（要这块），0 点在不要的地方（抠掉这块）
        """
        pts = [p for p in (points or [])
               if isinstance(p, dict) and p.get("x") is not None and p.get("y") is not None]
        if not pts:
            raise ValueError("需要一个以上的点")
        if not any(int(p.get("label", 1)) == 1 for p in pts):
            raise ValueError("至少要有一个前景点：先点一下水块里面")

        cfg = self._read_config()
        item = await self._get_item(task_id, image_id)
        if not item:
            raise ValueError("Image not found in task")
        img_abs = settings.DATA_DIR / item["image_path"]
        if not img_abs.exists():
            raise ValueError(f"Image file not found: {img_abs}")

        # 模型推理非线程安全，与预标注共用同一把锁串行化
        async with self._lock:
            # B-40：点选抠图同样持有 _sam/_sam_pred，登记占用防批量收尾误卸
            with self._sam_in_use():
                boxes = await asyncio.to_thread(
                    self._run_point_label_sync, img_abs, class_id, pts, cfg
                )
        return {
            "image_id": image_id,
            "width": item["width"],
            "height": item["height"],
            "boxes": boxes,
        }

    def _get_point_predictor(self, img_abs: Path, cfg: dict):
        """点选抠图专用：缓存交互式 SAMPredictor，同一张图只编码一次。

        ultralytics 的 sam.predict(points=...) 每次调用都重跑图像编码器（ViT-B@1024，
        CPU 上 4-6 秒，占单次耗时 90%）。抠图交互是"同一张图反复补点/点掉"，
        改用 Predictor.set_image() + 直接调用：首次编码后，后续每次只走提示解码（~0.2s）。
        图变了 / 权重或 imgsz 变了才重新 set_image。
        """
        from ultralytics.models.sam import Predictor as SAMPredictor
        weights = cfg.get("sam_weights", "sam_b.pt")
        imgsz = cfg.get("sam_imgsz", 1024)
        device = self._resolve_device(cfg)
        key = f"{weights}|{imgsz}|{device}"
        if self._sam_pred is None or self._sam_pred_key != key:
            self._sam_pred = SAMPredictor(overrides=dict(
                task="segment", mode="predict", model=self._find_model_file(weights),
                imgsz=imgsz, device=device, verbose=False, save=False, conf=0.25,
            ))
            self._sam_pred_key = key
            self._sam_pred_img = None
        if self._sam_pred_img != str(img_abs):
            self._sam_pred.set_image(str(img_abs))
            self._sam_pred_img = str(img_abs)
        return self._sam_pred

    def _run_point_label_sync(self, img_abs: Path, class_id, points: List[dict], cfg: dict) -> list:
        """同步执行：SAM 按点提示出掩码 → 抽轮廓 + 外接矩形 → 返回兼容标注体系的框。

        点提示口径（ultralytics models/sam/predict.py::_prepare_prompts）：
          points 形状 (N 个物体, 每个物体的点数, 2)，labels 形状 (N, 点数)
        传一个 [[x,y],[x,y]] 就是"同一个物体上的两个点"，只回一个掩码；
        传成平铺的 [x,y],[x,y] 会被读成"两个物体各一个点"，回两个掩码 —— 别写错。

        连通性判断（离散点击点 → 闭合区域）：实测发现把"相距很远的两个点"当成
        同一物体送进 SAM，它会回一个占半张图的 everything 掩码（两个点都被盖住，
        但 200+ 碎块）；而"同一水洼内的两个点"回的是贴合目标的小掩码。
        所以"盖住点数"多不能当判据，真正可靠的是"逐点掩码互相包含"：
        点 j 落在点 i 的单点掩码里 → 两点在同一块连通区域。
        流程：① 每个前景点单独出掩码；② 按"掩码互相包含"做并查集分组
        （i 的掩码盖住 j 且 j 的掩码盖住 i 才连边，避免传递误合并）；
        ③ 每组一次合并提示出最终掩码（组内点全部被盖住才算这组的区域）。
        远距点自动拆成多个框，近距点自动合并成一个闭合区域。

        走 _get_point_predictor 的交互式缓存：同一张图第二次点击起不再重跑图像编码。
        """
        sam = self._load_sam(cfg, force=True)
        if sam is None:
            raise ValueError("SAM 模型不可用，请在标注模型设置里检查 sam_weights（如 sam_b.pt）")

        xy = [[float(p["x"]), float(p["y"])] for p in points]
        lb = [int(p.get("label", 1)) for p in points]

        def _call(pts_xy, pts_lb):
            try:
                pred = self._get_point_predictor(img_abs, cfg)
                return pred(points=[pts_xy], labels=[pts_lb])
            except Exception:
                # 交互式路径异常时回退到一次性 predict，保证功能可用
                try:
                    self._sam_pred = None
                    self._sam_pred_img = None
                    return sam.predict(
                        img_abs, points=[pts_xy], labels=[pts_lb], verbose=False,
                        imgsz=cfg.get("sam_imgsz", 1024), device=self._resolve_device(cfg),
                    )
                except Exception as e2:
                    raise ValueError(f"SAM 点选分割失败：{e2}")

        fg_idx = [i for i, l in enumerate(lb) if l == 1]
        neg_pts = [[xy[i], 0] for i in range(len(xy)) if lb[i] == 0]

        # 单点（最常见路径）：直接一次提示出掩码，行为与旧版一致
        if len(fg_idx) <= 1:
            want = xy[fg_idx[0]] if fg_idx else xy[0]
            results = _call(xy, lb)
            mask, orig_shape = self._pick_point_mask(results, want)
            if mask is None:
                return []
            item = self._mask_to_box(mask, orig_shape, class_id, cfg)
            if item:
                item["coverage"] = 1.0
                item["point_indices"] = list(fg_idx)
            return [item] if item else []

        # 多前景点：逐点掩码 → 互含并查集分组 → 每组一次合并提示
        per: list = []
        for i in fg_idx:
            r = _call([xy[i]], [1])
            m, shape = self._pick_point_mask(r, xy[i])
            per.append({"idx": i, "mask": m, "shape": shape})

        # 并查集：i、j 的掩码互相包含对方点位置才连边
        parent = list(range(len(per)))

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        def union(a, b):
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra

        for a in range(len(per)):
            for b in range(a + 1, len(per)):
                if per[a]["mask"] is None or per[b]["mask"] is None:
                    continue
                if self._mask_contains_point(per[a]["mask"], per[a]["shape"], xy[per[b]["idx"]]) \
                        and self._mask_contains_point(per[b]["mask"], per[b]["shape"], xy[per[a]["idx"]]):
                    union(a, b)

        groups: dict = {}
        for k in range(len(per)):
            groups.setdefault(find(k), []).append(per[k]["idx"])

        # 最后一个前景点所在的组优先排前面：前端约定 boxes[0] 并入"当前目标"，
        # 用户最新点击的那块才应该是当前目标，其余组作为新目标另起框
        last_group = max(groups.values(), key=lambda g: max(g))
        ordered = [last_group] + [g for g in groups.values() if g is not last_group]

        items = []
        for g in ordered:
            gxy = [xy[i] for i in g]
            results = _call(gxy + [p[0] for p in neg_pts],
                            [1] * len(gxy) + [0] * len(neg_pts))
            # 以组内最后一个点挑掩码：多点合并提示下它最接近"用户最新意图"
            mask, shape = self._pick_point_mask(results, gxy[-1])
            if mask is None:
                continue
            covered = [i for i in g if self._mask_contains_point(mask, shape, xy[i])]
            item = self._mask_to_box(mask, shape, class_id, cfg)
            if not item:
                continue
            item["coverage"] = round(len(covered) / len(g), 4) if g else 1.0
            item["point_indices"] = g
            items.append(item)
        return items

    @staticmethod
    def _mask_contains_point(mask, orig_shape, pt) -> bool:
        """判断原图坐标点 pt 是否落在掩码内（掩码尺寸可能小于原图，按比例换算）。"""
        if mask is None:
            return False
        mh, mw = int(mask.shape[0]), int(mask.shape[1])
        if mh < 2 or mw < 2:
            return False
        oh = float(orig_shape[0]) if orig_shape and len(orig_shape) >= 1 and orig_shape[0] else float(mh)
        ow = float(orig_shape[1]) if orig_shape and len(orig_shape) >= 2 and orig_shape[1] else float(mw)
        px, py = int(round(pt[0] * mw / ow)), int(round(pt[1] * mh / oh))
        return 0 <= py < mh and 0 <= px < mw and mask[py, px] > 0

    @staticmethod
    def _pick_point_mask(results, want_pt) -> tuple:
        """从 SAM 返回的候选掩码里挑一个，返回 (掩码, 原图尺寸)。

        点提示有歧义时 SAM 可能回多份，必须挑"确实盖住用户点的位置"的那份，
        否则会出现"点的是左边水块、轮廓却描了右边一小条"。都盖不住时退回面积最小的
        （everything 大掩码在盖不住任何点时比碎块掩码面积大得多，取小者更可能是目标局部）。
        """
        best, best_shape, best_score = None, None, (-1, -1.0)
        for r in results or []:
            ms = getattr(r, "masks", None)
            if ms is None or getattr(ms, "data", None) is None or len(ms.data) == 0:
                continue
            shape = getattr(r, "orig_shape", None)
            for i in range(len(ms.data)):
                m = ms.data[i].cpu().numpy()
                mh, mw = int(m.shape[0]), int(m.shape[1])
                if mh < 2 or mw < 2:
                    continue
                contains = 1
                oh = float(shape[0]) if shape and len(shape) >= 1 and shape[0] else float(mh)
                ow = float(shape[1]) if shape and len(shape) >= 2 and shape[1] else float(mw)
                px, py = int(round(want_pt[0] * mw / ow)), int(round(want_pt[1] * mh / oh))
                if not (0 <= py < mh and 0 <= px < mw) or m[py, px] <= 0:
                    contains = 0
                area = float((m > 0).sum())
                score = (contains, -area if contains else area)
                if score > best_score:
                    best, best_shape, best_score = m, shape, score
        return best, best_shape

    def _mask_to_box(self, mask, orig_shape, class_id, cfg: dict) -> dict:
        """单物体掩码 → {class_id, 外接矩形, polygon}，坐标一律换算回原图像素。

        掩码可能因 sam_imgsz 比原图小，所以按两者比例缩放（与 _refine_with_sam 同一口径）。
        抽不出轮廓（无 cv2、掩码退化）时只给矩形框，不让用户白点一次。
        """
        mh, mw = int(mask.shape[0]), int(mask.shape[1])
        oh = float(orig_shape[0]) if orig_shape and len(orig_shape) >= 1 and orig_shape[0] else float(mh)
        ow = float(orig_shape[1]) if orig_shape and len(orig_shape) >= 2 and orig_shape[1] else float(mw)
        sx = ow / mw if mw > 0 else 1.0
        sy = oh / mh if mh > 0 else 1.0
        ys, xs = np.where(mask > 0)
        if len(xs) == 0:
            return {}
        item = {
            "class_id": class_id,
            "x1": round(min(float(xs.min()) * sx, ow), 2),
            "y1": round(min(float(ys.min()) * sy, oh), 2),
            "x2": round(min(float(xs.max()) * sx, ow), 2),
            "y2": round(min(float(ys.max()) * sy, oh), 2),
            "score": 1.0,
        }
        if cfg.get("sam_return_polygon", True):
            # 与 _refine_with_sam 同口径走 v1.1 管线（升到原图尺寸 → 高斯抹台阶 → 等弧长重采样）。
            # 之前这里走旧 DP 抽稀（eps=0.5px、上限 3000 点），抠图轮廓顶点 200+ 密到拖不动，
            # 和批量预标注的 70-100 点完全两个手感 —— 两条路径必须共用一套后处理。
            poly = self._mask_to_polygon_v11(mask, ow, oh, cfg)
            if not poly:
                poly = self._mask_to_polygon(
                    mask, sx, sy, ow, oh,
                    float(cfg.get("sam_polygon_eps_px", 0.5) or 0.5),
                    int(cfg.get("sam_polygon_max_points", 3000) or 3000),
                )
            if poly:
                item["polygon"] = poly
        return item

    def _mask_to_polygon_v11(self, mask, img_w: float, img_h: float, cfg: dict) -> list:
        """v1.1 抽稀管线：掩码 → 原图尺寸 → 高斯抹台阶 → 等弧长重采样多边形。

        与 _refine_with_sam 的 override_seg 分支完全同一套参数（sam_mask_blur_px、
        polygon_refine_enabled），失败/退化时返回 []，调用方退回旧 DP 路径。
        """
        if not cfg.get("polygon_refine_enabled", True):
            return []
        try:
            import cv2 as _cv2
            from src.utils.polygon_postprocess import mask_to_polygon as _mpp
            ow, oh = int(img_w), int(img_h)
            if ow < 4 or oh < 4:
                return []
            m_full = (mask > 0).astype(np.uint8)
            if m_full.shape[0] != oh or m_full.shape[1] != ow:
                m_full = _cv2.resize(m_full, (ow, oh), interpolation=_cv2.INTER_NEAREST)
            blur_px = float(cfg.get("sam_mask_blur_px", 2.0) or 0)
            if blur_px > 0:
                m_full = (_cv2.GaussianBlur(m_full.astype(np.float32), (0, 0), blur_px)
                          > 0.5).astype(np.uint8)
            pts = _mpp(m_full)
            if pts is None or len(pts) < 3:
                return []
            return [[round(float(px), 2), round(float(py), 2)] for px, py in pts]
        except Exception as e:
            print(f"point-label: v1.1 抽稀失败，退回旧轮廓: {e}")
            return []

    def erase_polygon(self, polygon: List[list], erase_rects: List[dict],
                      img_w: float, img_h: float, class_id, cfg: dict) -> list:
        """区域擦除：把一个分割轮廓按矩形"挖掉"，返回剩下的（可能多块）轮廓。

        纯几何、零 SAM 推理（毫秒级）：栅格化 polygon → 矩形内置 0 → 拆连通块 →
        每块走 v1.1 抽稀。用于"抠大了，拖一个框把多余那块（文字水印/相邻水面）切掉"，
        比右键一下一下点负点快得多。返回 [{class_id, x1,y1,x2,y2, polygon}]；
        全挖空时返回 []（前端据此删掉该框）。
        """
        try:
            import cv2
        except Exception:
            return []
        W, H = int(max(img_w, 4)), int(max(img_h, 4))
        m = np.zeros((H, W), dtype=np.uint8)
        pts = np.array([[float(x), float(y)] for x, y in polygon], dtype=np.int32)
        if len(pts) < 3:
            return []
        cv2.fillPoly(m, [pts], 1)
        for r in erase_rects or []:
            try:
                x1 = int(max(0, min(float(r["x1"]), float(r["x2"]))))
                x2 = int(min(W, max(float(r["x1"]), float(r["x2"]))))
                y1 = int(max(0, min(float(r["y1"]), float(r["y2"]))))
                y2 = int(min(H, max(float(r["y1"]), float(r["y2"]))))
            except Exception:
                continue
            if x2 > x1 and y2 > y1:
                m[y1:y2, x1:x2] = 0
        if int(m.sum()) == 0:
            return []
        comps = self._mask_components(
            m, (H, W),
            float(cfg.get("sam_polygon_eps_px", 0.5) or 0.5),
            int(cfg.get("sam_polygon_max_points", 3000) or 3000),
            refine=bool(cfg.get("polygon_refine_enabled", True)))
        out = []
        min_area = float(cfg.get("sam_erase_min_area_px", 400) or 0)
        for c in comps:
            bx, by, bw, bh = c["bbox"]
            if bw * bh < min_area:
                continue
            out.append({"class_id": class_id, "x1": bx, "y1": by,
                        "x2": round(bx + bw, 2), "y2": round(by + bh, 2),
                        "score": 1.0, "polygon": c["polygon"]})
        return out

    async def interactive_label(self, task_id: str, image_id: str,
                                classes: List[str], conf: Optional[float] = None,
                                prompts: Optional[List[str]] = None,
                                region: Optional[dict] = None) -> dict:
        """交互式标注：只在用户框选的局部区域（region，图像坐标）内做检测。

        相比全图盲扫，局部检测既减少误标，又能针对感兴趣区域精细标注，
        配合"点击/框选提示区域 + 文本提示"的交互方式，正中"误标过多"痛点。
        region 格式：{"x1":..,"y1":..,"x2":..,"y2":..}；缺省则全图检测。
        """
        cfg = self._read_config()
        conf = conf if conf is not None else cfg.get("conf", 0.25)

        item = await self._get_item(task_id, image_id)
        if not item:
            raise ValueError("Image not found in task")

        img_abs = settings.DATA_DIR / item["image_path"]
        if not img_abs.exists():
            raise ValueError(f"Image file not found: {img_abs}")

        # B-21a：detect/obb 数据集不产轮廓（叠加在 sam_return_polygon 全局开关之上）
        cfg = self._apply_task_type_gate(task_id, cfg)

        # 标签字典（同单图预标注）：英文提示词给 GD/YOLO-World，中文描述给千问
        ld = self._task_labels_desc(task_id)
        if ld:
            cfg = dict(cfg)
            cfg["qwen_labels_desc"] = ld

        # 模型推理非线程安全，加锁串行化
        async with self._lock:
            # B-40：交互式标注也会走 SAM 精修，登记占用防批量收尾误卸
            with self._sam_in_use():
                boxes = await asyncio.to_thread(
                    self._run_interactive_label_sync, img_abs, classes, conf, cfg, prompts, region
                )
        return {
            "image_id": image_id,
            "width": item["width"],
            "height": item["height"],
            "boxes": boxes,
        }

    def _run_interactive_label_sync(self, img_abs: Path, classes: List[str], conf: float,
                                    cfg: dict, prompts=None, region: Optional[dict] = None) -> list:
        """交互式标注同步执行：裁剪到区域 → 区域检测 → 坐标映射回原图 → 合并 → (可选)SAM 精修"""
        import os
        from tempfile import NamedTemporaryFile
        from PIL import Image

        if region:
            image = Image.open(img_abs).convert("RGB")
            w, h = image.size
            x1 = max(0, int(round(region.get("x1", 0))))
            y1 = max(0, int(round(region.get("y1", 0))))
            x2 = min(w, int(round(region.get("x2", w))))
            y2 = min(h, int(round(region.get("y2", h))))
            if x2 - x1 < 5 or y2 - y1 < 5:
                raise ValueError("Region too small")
            crop = image.crop((x1, y1, x2, y2))
            tmp = NamedTemporaryFile(suffix=".jpg", delete=False)
            tmp.close()
            tmp_path = Path(tmp.name)
            try:
                crop.save(tmp_path)
                det_boxes = self._detect(tmp_path, classes, conf, cfg, prompts)
                # 把裁剪图坐标映射回原图坐标
                for b in det_boxes:
                    b["x1"] += x1
                    b["y1"] += y1
                    b["x2"] += x1
                    b["y2"] += y1
            finally:
                if tmp_path.exists():
                    os.unlink(tmp_path)
        else:
            det_boxes = self._detect(img_abs, classes, conf, cfg, prompts)

        det_boxes = self._merge_same_class_boxes(
            det_boxes, cfg.get("merge_iou", 0.45), cfg.get("merge_dist", 0.35),
            tight=self._merge_tight_cfg(cfg))
        det_boxes = self._merge_cross_class_boxes(det_boxes)
        if cfg.get("sam_enabled", True):
            # SAM 在原图上按映射回原图的框做分割精修
            return self._refine_with_sam(img_abs, det_boxes, cfg)
        return det_boxes

    def _merge_tight_cfg(self, cfg: dict) -> dict:
        """读取"高度重合保留最紧框"判据（配置项 merge_tight_*）"""
        return {
            "iou": float(cfg.get("merge_tight_iou", 0.7)),
            "center": float(cfg.get("merge_tight_center", 0.15)),
            "area_ratio": float(cfg.get("merge_tight_area_ratio", 1.6)),
        }

    def _run_auto_label_sync(self, img_abs: Path, classes: List[str], conf: float, cfg: dict, prompts=None) -> list:
        """同步执行：检测 → 合并被遮挡分裂的同类框 → (可选) SAM 精修 → 返回 BBox 列表"""
        det_boxes = self._detect(img_abs, classes, conf, cfg, prompts)
        # 合并被遮挡物（如电线杆）分裂成多个的同类框，避免同一物体被识别成两个
        det_boxes = self._merge_same_class_boxes(
            det_boxes, cfg.get("merge_iou", 0.45), cfg.get("merge_dist", 0.35),
            tight=self._merge_tight_cfg(cfg))
        # 跨类别高度重合合并（GD 常把同一目标误标成不同类别，导致高度重合框残留）
        det_boxes = self._merge_cross_class_boxes(det_boxes)
        if cfg.get("sam_enabled", True):
            return self._refine_with_sam(img_abs, det_boxes, cfg)
        return det_boxes

    def _merge_same_class_boxes(self, boxes: list, iou_thr: float = 0.45, dist_thr: float = 0.35,
                                tight: dict = None) -> list:
        """合并同类且高度重叠/紧邻的框，解决遮挡导致的同一物体被识别成多个框的问题。

        同一物体被遮挡物（如电线杆）隔开时，YOLO-World 常输出多个相邻/重叠的同类框。
        合并规则（关键：既要吞掉"遮挡分裂的碎框"，又不能把"两个近距离独立目标"并成一框）：
        - tight 模式（高度重合判据，默认配置 merge_tight_iou=0.7 等）：IoU 很高 + 面积接近
          （面积比 ≤ merge_tight_area_ratio）且中心错位小（≤ merge_tight_center×对角）
          → 判定为同一目标的双框，保留面积更小（更紧贴目标）的框；
        - 否则仅 IoU 高于 iou_thr 或中心距离很近才取并集合并（默认 0.45 / 0.35×对角）；
        - 都不满足（如背人的大小悬殊框、中心错开的两框）→ 视为不同目标，两个都保留。
        tight 参数示例：{"iou": 0.7, "center": 0.15, "area_ratio": 1.6}
        """
        if not boxes:
            return boxes
        # 已带分割轮廓的框不参与重合合并：合并会改写矩形，轮廓就和框对不上了
        # （零样本引擎走到这一步还没有轮廓，所以这条只影响本库分割模型直接给出的轮廓）
        poly_boxes = [b for b in boxes if b.get("polygon")]
        if poly_boxes:
            boxes = [b for b in boxes if not b.get("polygon")]
            if not boxes:
                return poly_boxes

        def _iou(a, b):
            ix1, iy1 = max(a["x1"], b["x1"]), max(a["y1"], b["y1"])
            ix2, iy2 = min(a["x2"], b["x2"]), min(a["y2"], b["y2"])
            iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
            inter = iw * ih
            if inter <= 0:
                return 0.0
            a_area = (a["x2"] - a["x1"]) * (a["y2"] - a["y1"])
            b_area = (b["x2"] - b["x1"]) * (b["y2"] - b["y1"])
            return inter / (a_area + b_area - inter)

        def _center_dist(a, b):
            ca = ((a["x1"] + a["x2"]) / 2, (a["y1"] + a["y2"]) / 2)
            cb = ((b["x1"] + b["x2"]) / 2, (b["y1"] + b["y2"]) / 2)
            return ((ca[0] - cb[0]) ** 2 + (ca[1] - cb[1]) ** 2) ** 0.5

        tight_iou = float((tight or {}).get("iou", 0.0))
        tight_center = float((tight or {}).get("center", 1.0))
        tight_area_ratio = float((tight or {}).get("area_ratio", 1.0))

        # 按类别分组，逐组合并
        by_class: Dict[int, list] = {}
        for b in boxes:
            by_class.setdefault(b["class_id"], []).append(b)

        merged: list = []
        for cid, group in by_class.items():
            group = sorted(group, key=lambda b: b.get("score", 0.0), reverse=True)
            used = [False] * len(group)
            for i in range(len(group)):
                if used[i]:
                    continue
                # 以当前框为基准，合并所有与之重叠/紧邻的同类框
                base = dict(group[i])
                base_diag = ((base["x2"] - base["x1"]) ** 2 + (base["y2"] - base["y1"]) ** 2) ** 0.5 or 1.0
                for j in range(i + 1, len(group)):
                    if used[j]:
                        continue
                    other = group[j]
                    # tight 判据：高度重合的同一目标 → 保留更紧（面积更小）的框
                    if tight_iou > 0 and _iou(base, other) >= tight_iou:
                        o_w = other["x2"] - other["x1"]
                        o_h = other["y2"] - other["y1"]
                        b_w = base["x2"] - base["x1"]
                        b_h = base["y2"] - base["y1"]
                        ratio = max(o_w * o_h, b_w * b_h) / (min(o_w * o_h, b_w * b_h) or 1.0)
                        is_tight = ratio <= tight_area_ratio and \
                            _center_dist(base, other) <= tight_center * base_diag
                        if is_tight:
                            # 保留面积更小的框（更紧贴目标），score 取更高者
                            if o_w * o_h < b_w * b_h:
                                base["x1"], base["y1"] = other["x1"], other["y1"]
                                base["x2"], base["y2"] = other["x2"], other["y2"]
                            base["score"] = max(base.get("score", 0.0), other.get("score", 0.0))
                            used[j] = True
                            continue
                    if _iou(base, other) >= iou_thr:
                        # 合并取外接矩形，保留更高 score
                        base["x1"] = min(base["x1"], other["x1"])
                        base["y1"] = min(base["y1"], other["y1"])
                        base["x2"] = max(base["x2"], other["x2"])
                        base["y2"] = max(base["y2"], other["y2"])
                        base["score"] = max(base.get("score", 0.0), other.get("score", 0.0))
                        used[j] = True
                    elif _center_dist(base, other) <= dist_thr * base_diag:
                        # 中心距离很近的同类框（遮挡分裂但几乎不重叠）也合并
                        base["x1"] = min(base["x1"], other["x1"])
                        base["y1"] = min(base["y1"], other["y1"])
                        base["x2"] = max(base["x2"], other["x2"])
                        base["y2"] = max(base["y2"], other["y2"])
                        base["score"] = max(base.get("score", 0.0), other.get("score", 0.0))
                        used[j] = True
                merged.append(base)
        return merged + poly_boxes

    def _merge_cross_class_boxes(self, boxes: list, iou_thr: float = 0.5) -> list:
        """合并不同类别但高度重合的框（GD 常把同一目标误标成不同类别）。

        不同类别两个框 IoU ≥ 0.5 时几乎可判定为同一目标的重复检测，只保留 score 更高者。
        """
        if not boxes:
            return boxes
        # 带轮廓的框不参与跨类别取舍：这里会整框丢弃，误删一个就是丢一份分割标注
        poly_boxes = [b for b in boxes if b.get("polygon")]
        if poly_boxes:
            boxes = [b for b in boxes if not b.get("polygon")]
            if not boxes:
                return poly_boxes

        def _iou(a, b):
            ix1, iy1 = max(a["x1"], b["x1"]), max(a["y1"], b["y1"])
            ix2, iy2 = min(a["x2"], b["x2"]), min(a["y2"], b["y2"])
            iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
            inter = iw * ih
            if inter <= 0:
                return 0.0
            aa = (a["x2"] - a["x1"]) * (a["y2"] - a["y1"])
            bb = (b["x2"] - b["x1"]) * (b["y2"] - b["y1"])
            return inter / (aa + bb - inter)

        # 按 score 降序，保留高置信度框，丢弃与已保留框高度重合的任意类别框
        boxes = sorted(boxes, key=lambda b: b.get("score", 0.0), reverse=True)
        out = []
        for b in boxes:
            if any(_iou(kept, b) >= iou_thr for kept in out):
                continue
            out.append(b)
        return out + poly_boxes

    async def clean_task_annotations(self, task_id: str) -> dict:
        """清洗一个标注任务中所有图片的高度重合标注框（跨类别 IoU≥0.5、同类高度重叠/紧邻）。

        复用与检测时完全相同的合并逻辑（_merge_same_class_boxes + _merge_cross_class_boxes），
        一次性根治历史遗留的重叠标注——无论之前用的是哪个检测模型，都统一清理，无需按模型分别处理。
        标注读取优先每图 JSON（一图一文件），兼容历史任务集中式 annotations.json。
        """
        task_dir = settings.ANNOTATIONS_DIR / task_id
        task_file = task_dir / "task.json"
        if not task_file.exists():
            return {"ok": False, "error": "Task not found"}
        try:
            task_meta = load_json(task_file)
        except Exception:
            return {"ok": False, "error": "读取任务元数据失败"}
        dataset_id = task_meta.get("dataset_id", "")
        version = task_meta.get("version", "v1")
        return await asyncio.to_thread(self._clean_task_annotations_sync, dataset_id, version, task_dir)

    def _clean_task_annotations_sync(self, dataset_id: str, version: str, task_dir: Path) -> dict:
        images_cleaned = 0
        boxes_removed = 0

        def _clean_one(ann: dict) -> bool:
            """合并一张图的重复框；有变化则更新并返回 True"""
            nonlocal images_cleaned, boxes_removed
            boxes = ann.get("boxes") or []
            if not boxes:
                return False
            # 带分割轮廓的框不参与重合合并：合并会改写矩形，轮廓与框就对不上了
            seg_boxes = [b for b in boxes if b.get("polygon")]
            rect_boxes = [b for b in boxes if not b.get("polygon")]
            if not rect_boxes:
                return False
            orig_len = len(rect_boxes)
            merged = self._merge_same_class_boxes(
                rect_boxes, tight=self._merge_tight_cfg(self._read_config()))
            merged = self._merge_cross_class_boxes(merged)
            if len(merged) < orig_len:
                ann["boxes"] = merged + seg_boxes
                ann["updated_at"] = datetime.now().isoformat()
                images_cleaned += 1
                boxes_removed += orig_len - len(merged)
                return True
            return False

        # 每图 JSON（新存储，数据集一律为 datasets/{dataset_id}，无 version 子目录）
        ann_dir = settings.DATASETS_DIR / dataset_id / "annotations"
        if ann_dir.exists():
            for p in ann_dir.glob("*.json"):
                try:
                    ann = load_json(p)
                except Exception:
                    continue
                if _clean_one(ann):
                    save_json_atomic(p, ann)

        # 旧版本任务集中式标注文件（兼容清洗）
        legacy_file = task_dir / "annotations.json"
        if legacy_file.exists():
            try:
                legacy = load_json(legacy_file)
            except Exception as e:
                return {"ok": False, "error": f"读取标注文件失败: {e}"}
            dirty = False
            for ann in legacy.values():
                if _clean_one(ann):
                    dirty = True
            if dirty:
                save_json_atomic(legacy_file, legacy)

        return {
            "ok": True,
            "images_cleaned": images_cleaned,
            "boxes_removed": boxes_removed,
        }

    def _dict_labels(self, cfg: dict) -> list:
        """当前任务所属算法库的标签字典行列表（未归属/解析失败时为空）。

        键名沿用 qwen_labels_desc：该字段最初为千问引入，现在英文检测提示词也从同一份字典取。
        """
        info = cfg.get("qwen_labels_desc") or {}
        return info.get("labels") or []

    @staticmethod
    def _code_to_phrase(code: str) -> str:
        """把下划线/驼峰/连字符形式的类别 code 兜底成自然英文空格分词。

        只做格式规范化，不猜语义：play_phone → play phone、callPhone → call phone、
        fire-extinguisher → fire extinguisher；纯拼音/单词（zijiuqi/hat）原样返回。
        零样本文本编码器（GroundingDINO/YOLO-World）在自然英文上训练，下划线 code
        是 OOV 无效输入（实测 jishui→整图一个框、积水→0 框）。有 ai_prompt_en 时
        本函数不会被调用——用户/AI 补描述写的完整描述永远是第一选择。
        """
        import re  # 局部导入，避免改动模块顶层依赖
        s = str(code or "").strip()
        if not s:
            return s
        # 驼峰拆分：callPhone → call Phone（连续大写缩写 URL/API 不当专有词处理，保持简单）
        s = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", s)
        # 下划线、连字符一律视为分词符；连续分隔符折叠成一个，去首尾空格
        s = re.sub(r"[_\-]+", " ", s)
        s = re.sub(r"\s+", " ", s).strip()
        # 兜底短语统一小写：零样本文本编码器对大小写不敏感，但规范化输出更可预期
        return s.lower()

    def _prompts_with_dict(self, classes, prompts, cfg) -> list:
        """英文检测提示词优先级：标签字典 ai_prompt_en > 规范化 code > 前端传入 prompts > 原类别名。

        GroundingDINO / YOLO-World 只认英文，业务类别名（如 jishui）或中文（积水）原样发过去
        等于无效输入（实测：jishui → 整张图一个框；积水 → 0 个框）。在字典里为类别填一句
        英文描述（如 standing water or puddle on the road）即可让零样本引擎"看得懂"业务类别。

        线上实测 14 个类别里 13 个 ai_prompt_en 为空，且多为下划线 code（play_phone/
        coal_pile/zijiuqi）。这类空值以前原样送出等于无效输入；现在有标签字典命中但提示词
        为空时，把 code 规范化成自然英文空格分词兜底（play_phone → play phone），不猜语义、不
        改列表长度与顺序，class_id 位置映射不受影响。无标签字典时保持原逻辑（前端 prompts
        或 classes 原样），不改变历史行为。
        """
        base = [str(p) for p in (prompts if prompts else (classes or []))]
        labels = self._dict_labels(cfg)
        if not base or not labels:
            return base
        # 按 english_code 建索引（大小写不敏感），避免依赖字典行顺序与 classes 顺序一致
        by_code = {}
        for l in labels:
            code = str(l.get("english_code") or "").strip().lower()
            if code:
                by_code[code] = str(l.get("ai_prompt_en") or "").strip()
        out = []
        for i, p in enumerate(base):
            code = str(classes[i]).strip().lower() if classes and i < len(classes) else p.strip().lower()
            # 只有在该类确实存在于标签字典中、但 ai_prompt_en 为空时，才做兜底；
            # 用哨兵区分「字典无此类」与「字典有此类但提示词为空」两种状态。
            if code in by_code:
                dict_prompt = by_code[code]
                if dict_prompt:
                    out.append(dict_prompt)
                else:
                    # 字典命中但提示词空 → 用规范化后的 code 兜底
                    raw = str(classes[i]) if classes and i < len(classes) else p
                    out.append(self._code_to_phrase(raw))
            else:
                # 字典无此类 → 保持原优先级（前端 prompts / 原类别名）
                out.append(p)
        return out

    def _detect(self, img_abs, classes, conf, cfg, prompts=None) -> list:
        """按配置运行一个或多个检测引擎，多引擎时结果合并（统一交给后续同类/跨类别合并去重）"""
        out = []
        for det in self._active_detectors(cfg):
            try:
                if det == "grounding_dino":
                    boxes = self._detect_grounding_dino(img_abs, classes, conf, cfg, prompts)
                elif det == "qwen_vl":
                    boxes = self._detect_qwen(img_abs, classes, conf, cfg, prompts)
                elif det == "yolo_world":
                    boxes = self._detect_yolo(img_abs, classes, conf, cfg, prompts)
                elif det == "trained_model":
                    boxes = self._detect_trained(img_abs, classes, conf, cfg, prompts)
                else:
                    continue
            except Exception as e:
                print(f"multi-detect: 引擎 {det} 推理失败: {e}")
                boxes = []
            out.extend(boxes)
        return out

    def _detect_yolo(self, img_abs, classes, conf, cfg, prompts=None) -> list:
        det = self._load_detector(cfg)
        if det is None:
            return []
        # 用英文提示词做文本驱动检测，中文/拼音类别名靠标签字典的 ai_prompt_en 兜住。
        # 结果与 classes 一一对应，因此检测出的 class_id 仍对应 classes 索引。
        text_prompts = self._prompts_with_dict(classes, prompts, cfg)
        # 类别提示词未变化时复用已编码的检测头，避免多类别时每张图重复 set_classes（耗时且易超时）
        if self._detector_prompts != text_prompts:
            try:
                det.set_classes(text_prompts)
                self._detector_prompts = list(text_prompts)
            except Exception as e:
                print(f"Warning: set_classes failed: {e}")
        results = det.predict(
            img_abs,
            conf=conf,
            iou=cfg.get("iou", 0.40),
            imgsz=cfg.get("imgsz", 640),
            verbose=False,
            device=self._resolve_device(cfg),
        )
        out = []
        for r in results:
            boxes = r.boxes
            if boxes is None:
                continue
            for i in range(len(boxes)):
                x1, y1, x2, y2 = boxes.xyxy[i].tolist()
                out.append({
                    "class_id": int(boxes.cls[i]),
                    "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                    "score": float(boxes.conf[i]),
                })
        return out

    def _detect_trained(self, img_abs, classes, conf, cfg, prompts=None) -> list:
        """用本库已训模型的 best.pt 出框（分割模型会顺带把轮廓一起给出）。

        与零样本引擎的区别：不再依赖英文提示词猜，模型是按人工标注学出来的，
        所以"积水 vs 地面反光"这类零样本分不清的边界，只要用户标够样本就能画准。
        """
        model = self._load_trained(cfg)
        if model is None:
            return []
        mapping = self._trained_class_map(model, classes, cfg)
        if not mapping:
            return []
        results = model.predict(
            img_abs,
            conf=conf,
            iou=cfg.get("iou", 0.40),
            imgsz=cfg.get("imgsz", 640),
            verbose=False,
            device=self._resolve_device(cfg),
        )
        want_polygon = bool(cfg.get("sam_return_polygon", True))
        max_points = int(cfg.get("sam_polygon_max_points", 3000) or 3000)
        out = []
        for r in results:
            boxes = getattr(r, "boxes", None)
            if boxes is None or len(boxes) == 0:
                continue
            masks = getattr(r, "masks", None)
            for i in range(len(boxes)):
                cls_id = mapping.get(int(boxes.cls[i]))
                if cls_id is None:
                    continue  # 模型里有、任务里没有的类别直接丢掉
                x1, y1, x2, y2 = boxes.xyxy[i].tolist()
                item = {
                    "class_id": cls_id,
                    "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                    "score": float(boxes.conf[i]),
                }
                # 分割模型：逐连通域抽轮廓，一块不连通区域 = 一条独立标注
                comps = []
                if want_polygon and masks is not None and len(masks) > i and masks.data is not None:
                    try:
                        mi = masks.data[i]
                        m = mi.cpu().numpy() if hasattr(mi, "cpu") else np.asarray(mi)
                        # 原图尺寸缺失时按掩码尺寸处理（等价于不再缩放）
                        orig = tuple(int(v) for v in (r.orig_shape if getattr(r, "orig_shape", None)
                                                      else m.shape[:2]))
                        comps = self._mask_components(
                            m, orig,
                            float(cfg.get("sam_polygon_eps_px", 0.5) or 0.5), max_points,
                            refine=bool(cfg.get("polygon_refine_enabled", False)))
                    except Exception as e:
                        print(f"trained_model: 取分割轮廓失败（保留矩形框）: {e}")
                if not comps:
                    out.append(item)
                    continue
                # 最大块沿用当前实例的条目（rect 换成该块自己的紧贴框），其余块另起新条目
                bx, by, bw, bh = comps[0]["bbox"]
                item.update({"x1": bx, "y1": by, "x2": bx + bw, "y2": by + bh,
                             "polygon": comps[0]["polygon"]})
                out.append(item)
                for c in comps[1:]:
                    cx, cy, cw, ch = c["bbox"]
                    out.append({
                        "class_id": cls_id,
                        "x1": cx, "y1": cy, "x2": cx + cw, "y2": cy + ch,
                        "score": float(boxes.conf[i]),
                        "polygon": c["polygon"],
                    })
        return out

    # 单个实例的 mask 碎成多块时，前景面积小于该占比（相对本实例前景总面积）的碎块丢弃
    _COMPONENT_MIN_AREA_RATIO = 0.02

    @staticmethod
    def _mask_components(mask, orig_shape, eps_px: float, max_points: int,
                         refine: bool = False, prob=None) -> list:
        """把分割模型输出的单个 mask 按连通块拆成多份轮廓 + 外接矩形。

        为什么不用 ultralytics 现成的 ``masks.xy``：它走的是
        ``ops.masks2segments(masks, strategy="all")``，当某个实例的 mask 含多块
        互不相连的区域时，该函数会用 ``np.concatenate`` 把各块轮廓**首尾拼成一条点序列**
        返回 —— blob1 的末点被直连到 blob2 的首点。这条连线面积为零，填充时看不见，
        描边时就成了横跨画面的一根细线（且 predict 没有任何参数能绕开）。
        这里改成每块各自成一条独立轮廓，细线从根上消失，顺带把模型糊成一个实例的
        多片积水还原成多条可单独接受/删除的标注。

        参数：
          mask      : 单个实例的二值掩码 (H, W)，>0 为前景；可以是 letterbox 后的低
                      分辨率掩码，也可以已经与原图同尺寸（后者内部跳过重采样）
          orig_shape: 原图尺寸 (H, W)
          eps_px    : RDP 容差，单位＝**原图像素**（轮廓上任一点到简化前的偏差不超过它）
          max_points: 单块轮廓的顶点数上限
        返回 [{"bbox": (x, y, w, h), "polygon": [[x, y], ...]}]，坐标为原图像素，
        按面积从大到小排序；抽不出来（无 cv2、掩码过小）时返回 []，调用方退化成只给矩形框。
        """
        try:
            import cv2
        except Exception:
            return []
        try:
            m = (np.asarray(mask) > 0).astype(np.uint8)
            if m.shape[0] < 4 or m.shape[1] < 4:
                return []
            oh, ow = int(orig_shape[0]), int(orig_shape[1])
            # 掩码空间 → 原图空间：与 ultralytics scale_coords 同一套 letterbox 反算，
            # 保证与 boxes.xyxy 的坐标系严格一致
            gain = min(m.shape[0] / float(oh), m.shape[1] / float(ow))
            pad_x = (m.shape[1] - ow * gain) / 2.0
            pad_y = (m.shape[0] - oh * gain) / 2.0
            # 先升到原图分辨率再抽轮廓：masks.data 停在 letterbox 后的输入尺寸（如 640×352
            # 对应 1316×712 的原图，一格 ≈2 原图像素），在它上面取边界只会得到一格一格的
            # 台阶；双线性升到原图后取 0.5 等值线（与 ultralytics 画掩码时
            # scale_masks(...)>0.5 同源）才是"平台外推理"里看到的那条线
            if (m.shape[0], m.shape[1]) != (oh, ow) and oh >= 4 and ow >= 4:
                px, py = int(round(pad_x)), int(round(pad_y))
                sub = m[py:m.shape[0] - py, px:m.shape[1] - px]
                if sub.shape[0] >= 2 and sub.shape[1] >= 2:
                    prob_up = cv2.resize(sub.astype(np.float32), (ow, oh),
                                         interpolation=cv2.INTER_LINEAR)
                    m = (prob_up > 0.5).astype(np.uint8)
                    if prob is None:
                        prob = prob_up  # 连续概率面留给后处理找真实边缘
                    gain, pad_x, pad_y = 1.0, 0.0, 0.0
            total = float(m.sum())
            if total <= 0:
                return []
            # APPROX_NONE：保留逐像素边界点，简化统一交给下面的 approxPolyDP
            # （APPROX_SIMPLE 会把共线段压成两端点，斜向边界先丢细节再简化更糙）
            found = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            contours = [c for c in (found[0] if len(found) == 2 else found[1])
                        if c is not None and len(c) >= 3]
            if not contours:
                return []

            def _to_orig(cnt):
                p = cnt.reshape(-1, 2).astype(float)
                p[:, 0] = np.clip((p[:, 0] - pad_x) / gain, 0.0, float(orig_shape[1]))
                p[:, 1] = np.clip((p[:, 1] - pad_y) / gain, 0.0, float(orig_shape[0]))
                return p

            comps = []
            for cnt in contours:
                area = float(cv2.contourArea(cnt))
                if area <= 0 or area / total < SAMService._COMPONENT_MIN_AREA_RATIO:
                    continue
                # 容差取**绝对像素**而不是周长比例：按比例算时大目标的容差会被放大到好几个
                # 像素，曲率大的地方整段被削平（"围不住目标"就是这么来的）。
                # 掩码没升到原图分辨率的那条分支里，按 gain 把原图像素折算回掩码尺度。
                approx = cv2.approxPolyDP(cnt, max(float(eps_px), 0.5) * gain, True)
                pts = _to_orig(approx)
                # 单块轮廓是连续闭合环，等距抽稀不会再拉出跨块直线
                if max_points and len(pts) > max_points >= 3:
                    step = len(pts) / float(max_points)
                    pts = pts[[int(i * step) for i in range(max_points)]]
                if len(pts) < 3:
                    continue
                # 后处理管线：IoU 门控的自适应简化 + 长边细分（修直边伪影）+ 平滑 + 回投影。
                # 只在掩码已升到原图分辨率（gain==1）时做，坐标空间才与 comp_mask 一致；
                # 逐块单独处理，避免多块积水互相污染 IoU 兜底判定。
                # 用 mask_to_polygon 而非 refine_polygon：后者只补点不简化，顶点数降不下来。
                if refine and gain == 1.0:
                    try:
                        from src.utils.polygon_postprocess import mask_to_polygon
                        comp_mask = np.zeros(m.shape, dtype=np.uint8)
                        cv2.drawContours(comp_mask, [cnt], -1, 1, cv2.FILLED)
                        pts = mask_to_polygon(comp_mask, prob=prob)
                        if len(pts) < 3:
                            continue
                    except Exception as e:
                        print(f"trained_model: polygon 后处理失败（保留原轮廓）: {e}")
                x_min, y_min = pts.min(axis=0)
                x_max, y_max = pts.max(axis=0)
                comps.append({
                    "bbox": (round(float(x_min), 2), round(float(y_min), 2),
                             round(float(x_max - x_min), 2), round(float(y_max - y_min), 2)),
                    "polygon": [[round(float(px), 2), round(float(py), 2)] for px, py in pts],
                })
            comps.sort(key=lambda c: c["bbox"][2] * c["bbox"][3], reverse=True)
            return comps
        except Exception as e:
            print(f"trained_model: mask 连通域拆分失败（退化为一块轮廓/矩形框）: {e}")
            return []

    @staticmethod
    def _qwen_to_orig_scale(img_abs, cfg: dict = None) -> float:
        """千问链路会把图片缩到最长边 qwen_image_max_side（默认 1024）后再发给模型，
        模型返回的坐标属于「缩放空间」。本方法返回把坐标还原回原图所需的倍率。

        - 未发生缩放 / 读不到图片尺寸 → 1.0（保持历史行为，不改变既有结果）
        - 例：1920x1080 → max_side=1024 时返回 1920/1024 = 1.875

        检测（_detect_qwen）与审核（_parse_qwen_audit 的 missed_targets）两条链路共用。
        """
        try:
            from PIL import Image as PILImage
            w, h = PILImage.open(img_abs).size
        except Exception:
            return 1.0
        max_side = int((cfg or {}).get("qwen_image_max_side") or 1024)
        longest = max(w, h)
        if longest <= max_side or longest <= 0:
            return 1.0
        return longest / max_side

    @staticmethod
    def _qwen_coord_mode(cfg: dict) -> str:
        """千问返回框坐标的约定：'norm1000'（0~1000 归一化）或 'pixel'（缩放图绝对像素）。

        实测：qwen3-vl 系列输出的是 **0~1000 归一化**坐标——1920x1080 的图缩到 1024x576 后，
        模型仍会返回 y=584 这类超出 576 的值，且按归一化解释后框正好落在人物腰部（原按像素
        解释会整体下移到地板）。故对 qwen3 系列默认 norm1000；其他 VLM 后端保持历史行为 pixel。

        配置项 qwen_coord_mode：auto（默认）| norm1000 | pixel
        """
        mode = str(cfg.get("qwen_coord_mode") or "auto").strip().lower()
        if mode in ("norm1000", "norm", "normalized", "norm_1000"):
            return "norm1000"
        if mode in ("pixel", "abs", "absolute"):
            return "pixel"
        model = str(cfg.get("qwen_model") or "").lower()
        return "norm1000" if "qwen3" in model else "pixel"

    @staticmethod
    def _qwen_img_size(img_abs):
        try:
            from PIL import Image as PILImage
            return PILImage.open(img_abs).size
        except Exception:
            return (0, 0)

    def _qwen_model_to_orig(self, bbox, img_abs, cfg: dict) -> list:
        """模型空间坐标 → 原图像素坐标（检测框、漏标补框共用）"""
        x1, y1, x2, y2 = (float(v) for v in bbox)
        if self._qwen_coord_mode(cfg) == "norm1000":
            w, h = self._qwen_img_size(img_abs)
            if w and h:
                return [x1 / 1000.0 * w, y1 / 1000.0 * h, x2 / 1000.0 * w, y2 / 1000.0 * h]
            return [x1, y1, x2, y2]
        scale = self._qwen_to_orig_scale(img_abs, cfg)
        if scale == 1.0:
            return [x1, y1, x2, y2]
        return [x1 * scale, y1 * scale, x2 * scale, y2 * scale]

    def _qwen_orig_to_model(self, bbox, img_abs, cfg: dict) -> list:
        """原图像素坐标 → 模型空间坐标（送审框用，与 _qwen_model_to_orig 互逆）"""
        x1, y1, x2, y2 = (float(v) for v in bbox)
        if self._qwen_coord_mode(cfg) == "norm1000":
            w, h = self._qwen_img_size(img_abs)
            if w and h:
                return [x1 / w * 1000.0, y1 / h * 1000.0, x2 / w * 1000.0, y2 / h * 1000.0]
            return [x1, y1, x2, y2]
        scale = self._qwen_to_orig_scale(img_abs, cfg)
        if scale in (0.0, 1.0):
            return [x1, y1, x2, y2]
        down = 1.0 / scale
        return [x1 * down, y1 * down, x2 * down, y2 * down]

    def _detect_qwen(self, img_abs, classes, conf, cfg, prompts=None) -> list:
        """千问 VL 大模型预标注（本地预留接口）。

        - qwen_enabled=False（本地默认）：不启用，返回空并提示。
        - qwen_mock=True：返回模拟框，仅用于本地验证链路（不真实调用大模型）。
        - 真实调用：把图片+类别清单发给千问 VL，要求对每个类别输出 像素坐标 bbox，
          解析 <box>x1,y1,x2,y2</box> 格式的结果映射回 classes 索引。
        """
        if not cfg.get("qwen_enabled", False):
            return []
        if cfg.get("qwen_mock", False):
            return self._mock_qwen_boxes(img_abs, classes)
        # 类别清单：若当前任务所属模型的标签字典可用，则附加中文名+中文描述，
        # 帮助大模型理解业务类别（千问输出仅按序号 class_id 对齐 classes，不依赖名称匹配）
        desc_info = cfg.get("qwen_labels_desc") or {}
        labels_desc = desc_info.get("labels") or []
        if labels_desc and len(labels_desc) >= len(classes):
            label_text = ", ".join(
                f"{i}:{lab.get('chinese_name') or classes[i]}"
                + (f"（{lab.get('chinese_desc')}）" if lab.get("chinese_desc") else "")
                for i, lab in enumerate(labels_desc[:len(classes)])
            )
        else:
            label_text = ", ".join([f"{i}:{c}" for i, c in enumerate(classes)])
        if self._qwen_coord_mode(cfg) == "norm1000":
            coord_hint = ("其中 x1,y1,x2,y2 是该目标的归一化坐标边界框，取值 0~1000"
                          "（相对图片宽高的千分比，左上角与右下角，整数即可），\n")
        else:
            coord_hint = "其中 x1,y1,x2,y2 是该目标在图片中的像素坐标边界框（左上角与右下角，整数即可），\n"
        sys_msg = (
            "你是一个精细的视觉目标检测助手。对给定的图片和类别清单，找出图中出现的每一个目标实例。\n"
            "对所有找到的实例，输出格式为每行一个：\n"
            "<box>x1,y1,x2,y2</box> <class>i</class>\n"
            + coord_hint +
            "i 是类别清单中的序号（0 起）。必须逐行输出，每行只能有一个实例，不要输出任何其他文字或解释。\n"
            "如果某个类别没有目标，不要输出它的行。\n"
            "严格判据：只框「目标本体」，宁缺毋滥——先把整张图看一遍确认目标确实存在再定位；\n"
            "人、头部、安全帽、矿灯、衣物、随身设备等相似或相关的物体都不是目标，绝不能框；\n"
            "看不清、只露一角、无法确认是什么的，一律不输出。\n"
        )
        user_msg = f"类别清单：\n{label_text}\n请检测这张图片中的所有目标实例。"
        content = self._qwen_image_chat(cfg, sys_msg, user_msg, img_abs)
        if not content:
            return []
        boxes = self._parse_qwen_boxes(content, classes)
        # 模型返回的坐标属于「模型空间」：qwen3-vl 为 0~1000 归一化（实测），其余按缩放图像素。
        # 缺失这一步时：1920x1080 的图会整体纵向偏低约 1.74 倍（框落到地面）且横向略偏。
        if boxes:
            for b in boxes:
                b["x1"], b["y1"], b["x2"], b["y2"] = self._qwen_model_to_orig(
                    (b["x1"], b["y1"], b["x2"], b["y2"]), img_abs, cfg)
            # 框级二次校验（反幻觉）：VLM 整图检测会"脑补"出目标（真机：画面里没有
            # 自救器，却把红安全帽/人头框成自救器）。把每个候选框外扩裁剪成小图复问
            # 一次「图里是不是X」，否就丢弃——比整图提示词可靠得多。
            if cfg.get("qwen_verify_enabled", True):
                kept, dropped = self._qwen_verify_boxes(img_abs, boxes, classes, cfg)
                if dropped:
                    print(f"qwen verify: 拦截 {dropped} 个疑似幻觉框（裁剪复问为否） 剩余={len(kept)}")
                boxes = kept
        return boxes

    def _parse_qwen_boxes(self, content: str, classes) -> list:
        """解析千问输出：<box>x1,y1,x2,y2</box> <class>i</class> → 标准 boxes"""
        import re
        boxes = []
        for m in re.finditer(r"<box>\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*</box>", content, re.IGNORECASE):
            try:
                x1, y1, x2, y2 = (float(m.group(i)) for i in range(1, 5))
            except Exception:
                continue
            cm = re.search(r"<class>\s*(\d+)\s*</class>", content[m.end():])
            if cm is None:
                continue
            cls = int(cm.group(1))
            if not (0 <= cls < len(classes)):
                continue
            boxes.append({
                "class_id": cls,
                "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                "score": 0.9,  # 千问不返回置信度，固定高值表示"已确认检出"；由标注页与 SAM 精修协同
            })
        return boxes

    def _mock_qwen_boxes(self, img_abs, classes) -> list:
        """本地联调用模拟框：不调用大模型，产生每个类别一个位于图中心的框，便于验证前端链路"""
        from PIL import Image as PILImage
        try:
            w, h = PILImage.open(img_abs).size
        except Exception:
            w, h = 640, 640
        cx, cy, bw, bh = w / 2, h / 2, w * 0.5, h * 0.5
        out = []
        for i, _cls in enumerate(classes):
            ox = i * 0.08 * w
            out.append({
                "class_id": i,
                "x1": cx - bw / 2 + ox, "y1": cy - bh / 2,
                "x2": cx + bw / 2 + ox, "y2": cy + bh / 2,
                "score": 0.9,
            })
        print(f"qwen IN-MOCK: {len(classes)} boxes for {img_abs}（本地联调模式，未调用真实模型）")
        return out

    def _qwen_encode_b64(self, cfg: dict, img_abs: Path) -> str:
        """图片 → base64(JPEG)，带缓存。

        检测与 L2 审核是两次独立的千问调用，但看的是同一张图；旧版各自
        PIL 缩放 + JPEG 编码一次，纯粹是重复劳动（1920 图实测 47~180ms/次）。
        """
        import base64, io
        from PIL import Image as PILImage
        max_side = int(cfg.get("qwen_image_max_side") or 1024)
        quality = int(cfg.get("qwen_jpeg_quality") or 88)
        try:
            st = Path(img_abs).stat()
            key = (str(img_abs), st.st_mtime_ns, st.st_size, max_side, quality)
        except Exception:
            key = None
        if key is not None:
            hit = self._qwen_img_cache.get(key)
            if hit is not None:
                self._qwen_img_cache.move_to_end(key)
                return hit
        image = PILImage.open(img_abs).convert("RGB")
        w, h = image.size
        if max(w, h) > max_side:
            scale = max_side / max(w, h)
            image = image.resize((max(1, int(w * scale)), max(1, int(h * scale))))
        buf = io.BytesIO()
        image.save(buf, format="JPEG", quality=quality)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        if key is not None:
            self._qwen_img_cache[key] = b64
            while len(self._qwen_img_cache) > 4:
                self._qwen_img_cache.popitem(last=False)
        return b64

    def _qwen_image_chat(self, cfg: dict, sys_msg: str, user_msg: str, img_abs: Path) -> str:
        """统一调千问 VL（ollama / OpenAI 兼容接口），返回模型文本输出；失败返回 ''。

        - 自动压缩图片（最长边 ≤1024，VLM 输入过大既慢又易超 MaxInputError）
        - 同时兼容 Ollama /api/chat 与 OpenAI 兼容 /v1/chat/completions
        检测（_detect_qwen）与审核（qwen_audit_detections）共用；图片编码走缓存。
        """
        try:
            b64 = self._qwen_encode_b64(cfg, img_abs)
        except Exception as e:
            print(f"qwen: 图片编码失败 {img_abs}: {e}")
            return ""
        return self._qwen_chat_raw(cfg, sys_msg, user_msg, b64, img_abs)

    # 画框配色（按 class_id 取模）：高饱和、彼此可辨，避免与常见目标颜色混淆
    _AUDIT_DRAW_COLORS = [
        (255, 45, 45), (0, 176, 255), (255, 214, 0), (0, 220, 120),
        (255, 0, 200), (255, 128, 0), (140, 90, 255), (0, 230, 230),
    ]

    def _qwen_audit_render_b64(self, cfg: dict, img_abs: Path, audit_dets: list) -> str:
        """把待审框画到「发送给模型的图片副本」上（带 #box_id 编号）→ base64 JPEG。

        为什么要画：旧版审核只发无框原图，框仅以 JSON 坐标数字给出，模型必须凭
        归一化坐标心算「第 N 个框对应画面哪一块」。小模型在这一步经常串框——整图
        语义判断是对的，但把结论安到了错误的框上。画上图后模型直接看图对框。

        实现要点：
        - 缩放规则与 _qwen_encode_b64 完全一致（同一 max_side），保证「模型看到的图」
          与「我方换算坐标用的尺寸」一致；不进整图缓存（每张图的框不同，命中率≈0）。
        - 坐标换算复用已验证的 _qwen_model_to_orig（模型空间→原图像素），再乘缩放比
          落到副本像素上；不另写一套坐标逻辑，避免 norm1000/pixel 两种约定各错一次。
        - 原图文件绝不改动，只在内存副本上绘制。
        - 任何异常都向上抛，由调用方回退到无框原图（fail-open，不因画框失败丢审核）。
        """
        import base64, io
        from PIL import Image as PILImage, ImageDraw
        max_side = int(cfg.get("qwen_image_max_side") or 1024)
        quality = int(cfg.get("qwen_jpeg_quality") or 88)
        image = PILImage.open(img_abs).convert("RGB")
        ow, oh = image.size
        if max(ow, oh) > max_side and max(ow, oh) > 0:
            down = max_side / max(ow, oh)
            image = image.resize((max(1, int(ow * down)), max(1, int(oh * down))))
        else:
            down = 1.0
        w, h = image.size
        draw = ImageDraw.Draw(image)
        # 线宽/字号随图尺寸自适应：小图别糊成一团，大图别细得看不见
        lw = max(2, int(round(min(w, h) / 320)))
        fs = max(11, int(round(min(w, h) / 42)))
        try:
            from PIL import ImageFont
            font = ImageFont.load_default(size=fs)   # Pillow ≥10.1 支持指定字号
        except Exception:
            font = None
        for d in (audit_dets or []):
            bb = d.get("bbox")
            if not bb or len(bb) != 4:
                continue
            try:
                ob = self._qwen_model_to_orig(bb, img_abs, cfg)
            except Exception:
                continue
            x1 = max(0, min(w - 1, int(round(float(ob[0]) * down))))
            y1 = max(0, min(h - 1, int(round(float(ob[1]) * down))))
            x2 = max(x1 + 1, min(w, int(round(float(ob[2]) * down))))
            y2 = max(y1 + 1, min(h, int(round(float(ob[3]) * down))))
            try:
                ci = int(d.get("class_id") or 0)
            except Exception:
                ci = 0
            color = self._AUDIT_DRAW_COLORS[ci % len(self._AUDIT_DRAW_COLORS)]
            # B-71：框带 obb 四角点（仅 obb 数据集链路会附带）→ 画旋转四边形闭合连线，
            # 让模型看见目标真实朝向（B-69 C 组实测：仅换画法误拒 6→1）。
            # 无 obb 的框（detect/segment 及 obb 集里的水平框）走原 draw.rectangle，逐字节不变。
            pts = None
            obb_m = d.get("obb")
            if isinstance(obb_m, (list, tuple)) and len(obb_m) == 4:
                try:
                    pts = []
                    for (mx, my) in obb_m:
                        ox, oy = self._qwen_model_to_orig(
                            [float(mx), float(my), float(mx) + 1, float(my) + 1], img_abs, cfg)[:2]
                        pts.append((max(0, min(w - 1, ox * down)), max(0, min(h - 1, oy * down))))
                except (TypeError, ValueError):
                    pts = None
            if pts:
                draw.polygon(pts, outline=color, width=lw)
                # 编号标签沿用原逻辑，用 obb 最小 x/y 定位（与 B-69 已验证复刻同口径：
                # 浮点最小值直接参与标签定位，不取整——取整会把标签挪 1px 造成字节差）
                x1 = min(p[0] for p in pts)
                y1 = min(p[1] for p in pts)
            else:
                draw.rectangle([x1, y1, x2, y2], outline=color, width=lw)
            label = f"#{d.get('box_id')}"
            if font is not None:
                tb = draw.textbbox((0, 0), label, font=font)
                tw, th = tb[2] - tb[0], tb[3] - tb[1]
            else:
                tw, th = len(label) * 6, 11
            pad = 2
            # 编号标签默认贴在框左上角外侧；顶部空间不够就贴到框内，避免被裁掉
            ly = y1 - th - pad * 2
            if ly < 0:
                ly = y1
            lx = min(max(0, x1), max(0, w - tw - pad * 2))
            draw.rectangle([lx, ly, lx + tw + pad * 2, ly + th + pad * 2], fill=color)
            draw.text((lx + pad, ly + pad), label, fill=(0, 0, 0), font=font)
        buf = io.BytesIO()
        image.save(buf, format="JPEG", quality=quality)
        return base64.b64encode(buf.getvalue()).decode("ascii")

    def _qwen_chat_raw(self, cfg: dict, sys_msg: str, user_msg: str, b64: str,
                       img_abs=None) -> str:
        """真正发 HTTP 的一层：_qwen_image_chat（整图）与框级校验（裁剪小图）共用。"""
        import json as _json
        import urllib.request
        endpoint = (cfg.get("qwen_endpoint") or "http://localhost:11434").rstrip("/")
        api_key = cfg.get("qwen_api_key") or ""
        headers = {"Content-Type": "application/json"}
        data_url = f"data:image/jpeg;base64,{b64}"
        if "ollama" in (cfg.get("qwen_backend") or "").lower() or endpoint.startswith("http://localhost:1143"):
            url = endpoint + "/api/chat"
            payload = {
                "model": cfg.get("qwen_model", "qwen3-vl:4b-instruct"),
                "stream": False,
                "keep_alive": cfg.get("qwen_keep_alive", "5m"),          # 模型驻留内存时长；"-1"=常驻
                "num_parallel": cfg.get("qwen_num_parallel", 1),          # 并行处理请求数（OLLAMA_NUM_PARALLEL）
                "messages": [
                    {"role": "system", "content": sys_msg},
                    {"role": "user", "content": user_msg, "images": [b64]},
                ],
            }
        else:
            url = endpoint + "/v1/chat/completions"
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"
            payload = {
                "model": cfg.get("qwen_model", "qwen-vl-max"),
                "temperature": 0.0,
                "messages": [
                    {"role": "system", "content": sys_msg},
                    {"role": "user", "content": [
                        {"type": "image_url", "image_url": {"url": data_url}},
                        {"type": "text", "text": user_msg},
                    ]},
                ],
            }
        try:
            # B80-FIX：清掉上一次的陈旧失败原因/finish_reason，避免串到本次成功请求。
            self._last_qwen_error = None
            self._last_qwen_finish_reason = None
            req = urllib.request.Request(url, data=_json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=cfg.get("qwen_timeout", 90)) as resp:
                body = _json.loads(resp.read().decode("utf-8"))
            # B80-FIX：记录 finish_reason（"length"=输出被上下文预算截断的直接证据），
            # 供失败取证落盘；不改请求体（仍不设 max_tokens），返回内容逐字节不变。
            try:
                self._last_qwen_finish_reason = (body.get("choices") or [{}])[0].get("finish_reason")
            except Exception:
                self._last_qwen_finish_reason = None
            return ((body.get("message") or {}).get("content")
                    or (body.get("choices") or [{}])[0].get("message", {}).get("content")
                    or "")
        except Exception as e:
            # HTTPError 要把响应体读出来：vLLM 的「模型名不存在」等关键原因在 body 里，
            # 只打印 e 只能看到 "HTTP Error 404: Not Found"，运维据此无法定位。
            detail = ""
            try:
                if hasattr(e, "read"):
                    detail = (e.read() or b"").decode("utf-8", "ignore")[:300]
            except Exception:
                detail = ""
            msg = f"{e}" + (f" | {detail}" if detail else "")
            print(f"qwen: 推理失败 {img_abs or ''}: {msg}")
            # 暂存最近一次真实失败原因，供上层（批量审核进度）透出到界面。
            # 只留最新一条，避免上万张图累积内存。
            self._last_qwen_error = msg[:300]
            return ""

    # ------------------------------------------------------------------
    # 框级二次校验（反幻觉）：把整图检测出的候选框裁剪成小图复问一次
    # ------------------------------------------------------------------
    def _qwen_crop_b64(self, image, box: tuple, margin: float) -> str:
        """按原图坐标裁剪候选框（四周外扩 margin 比例，clamp 到图内）→ base64 JPEG。

        小图直接按裁剪尺寸编码（不放大、不进缓存——每个框都不同，缓存命中率≈0）。
        """
        import base64, io
        W, H = image.size
        x1, y1, x2, y2 = box
        mx = (x2 - x1) * margin
        my = (y2 - y1) * margin
        cx1 = max(0, int(x1 - mx)); cy1 = max(0, int(y1 - my))
        cx2 = min(W, int(x2 + mx) + 1); cy2 = min(H, int(y2 + my) + 1)
        if cx2 - cx1 < 8 or cy2 - cy1 < 8:
            cx1, cy1 = max(0, int(x1)), max(0, int(y1))
            cx2, cy2 = min(W, max(int(x2), cx1 + 8)), min(H, max(int(y2), cy1 + 8))
        crop = image.crop((cx1, cy1, cx2, cy2))
        buf = io.BytesIO()
        crop.save(buf, format="JPEG", quality=88)
        return base64.b64encode(buf.getvalue()).decode("ascii")

    def _qwen_verify_boxes(self, img_abs, boxes: list, classes: list, cfg: dict) -> tuple:
        """对每个候选框裁剪外扩小图，让模型回答「图里是不是X」，否→丢弃。

        返回 (保留的 boxes, 拦截数)。任一框的校验调用失败/无输出时**保留**该框
        （fail-open：网络抖动不该把真目标丢掉），只有模型明确回答「否」才拦截。
        """
        from PIL import Image as PILImage
        try:
            image = PILImage.open(img_abs).convert("RGB")
        except Exception as e:
            print(f"qwen verify: 打不开图 {img_abs}，跳过校验: {e}")
            return boxes, 0
        desc_info = cfg.get("qwen_labels_desc") or {}
        labels_desc = desc_info.get("labels") or []
        margin = float(cfg.get("qwen_verify_margin") or 0.35)

        def target_name(cid: int) -> str:
            if 0 <= cid < len(labels_desc) and (labels_desc[cid].get("chinese_name") or "").strip():
                return labels_desc[cid]["chinese_name"].strip()
            return str(classes[cid]) if 0 <= cid < len(classes) else str(cid)

        sys_msg = (
            "你是严格的图片质检员。判断图片里是否出现了指定的目标物体。\n"
            "判据：必须是目标本体清晰可见；相似但不同的物体、人体部位、佩戴的其他装备都不算。\n"
            "只回答一个字：是 或 否。不要任何解释。"
        )
        keep, dropped = [], 0
        for b in boxes:
            name = target_name(b["class_id"])
            user_msg = (f"请判断：这张图片里是否出现了至少一个完整的「{name}」？\n"
                        "注意：相似但不同的物体（安全帽、头盔、矿灯、人体、衣物等）不算。\n"
                        "只回答 是 或 否。")
            try:
                b64 = self._qwen_crop_b64(
                    image, (b["x1"], b["y1"], b["x2"], b["y2"]), margin)
                ans = (self._qwen_chat_raw(cfg, sys_msg, user_msg, b64, img_abs) or "").strip()
            except Exception as e:
                print(f"qwen verify: 框校验失败，保留原框: {e}")
                keep.append(b)
                continue
            if ans[:1] == "否" or ans[:2].lower() == "no":
                dropped += 1
                continue
            keep.append(b)
        return keep, dropped

    # ------------------------------------------------------------------
    # L2 千问审核（设计文档 §6.2.2）：对 AI 预标注结果做中文语义二次审核
    # 输入：图片 + 预标注框（含 box_id）+ 标签字典（zh+desc 作为"审核法典"）
    # 输出：结构化 JSON —— box_reviews（keep/modify/reject/split + tags）
    #       + missed_targets（漏标补框）+ stats 统计；前端据此渲染绿/黄/红/蓝色虚线框
    # ------------------------------------------------------------------
    def qwen_audit_detections(self, img_abs: Path, dets: list,
                              labels_desc: Optional[dict], cfg: dict,
                              classes: list) -> tuple:
        """对一张图的已有检测框做千问 L2 审核。

        返回 (audit_dict | None, message)：
        - qwen_enabled=False → (None, 提示文案)
        - qwen_mock=True → 返回模拟审核结果（便于本地验证前端渲染链路）
        - 真实调用：按 §6.2.2 System Prompt 模板注入 zh+desc 审核法典与预标注框 JSON
        audit_dict: {"ok", "box_reviews":[{box_id, action, reason, tags, kind, suggested_class_id}],
                     "missed_targets":[{class_id, x1,y1,x2,y2, reason}], "stats", "box_count"}
        """
        if not cfg.get("qwen_enabled", False):
            return None, "千问 VL 未启用（AI 标注模型设置 → 启用千问）。启用后，AI 预标注会自动附加 L2 审核。"
        # 无框图不再直接拒审：一个框都没有，恰恰是「有没有漏检」最该回答的场景。
        # 走纯查全分支（发无框原图 + 查全专用提示词），只产出 missed_targets/scan_summary。
        if not dets:
            return self._qwen_recall_only(img_abs, labels_desc, cfg, classes)

        # B-71：数据集任务类型（调用方按 task 注入；缺省 detect=原行为）。
        # obb 数据集走独立链路：画旋转四边形 + OBB 专用提示词 + 四角点解析/闸门 + 多边形 IoU 去重。
        task_type = str(cfg.get("qwen_audit_task") or "detect").strip().lower()
        is_obb = task_type == "obb"

        # 统一给每个框分配 box_id（调用方已赋值则沿用），作为审核结果回写的索引
        audit_dets = []
        for i, b in enumerate(dets):
            bid = b.get("box_id")
            if bid is None:
                bid = i
                b["box_id"] = i
            ad = {
                "box_id": bid,
                "class_id": b.get("class_id"),
                "bbox": [round(float(b["x1"]), 1), round(float(b["y1"]), 1),
                         round(float(b["x2"]), 1), round(float(b["y2"]), 1)],
                "score": round(float(b.get("score") or b.get("confidence") or 0.9), 3),
            }
            # B-71：obb 框附带四角点（上游标注里的 obb 字段，原图像素）。
            # 仅 obb 数据集附带——detect/segment 的 audit_dets 结构逐字节维持原样。
            if is_obb:
                obb = b.get("obb")
                if isinstance(obb, (list, tuple)) and len(obb) == 4:
                    try:
                        ad["obb"] = [[round(float(p[0]), 1), round(float(p[1]), 1)] for p in obb]
                    except (TypeError, ValueError, IndexError):
                        pass
            audit_dets.append(ad)

        # 模型看到的坐标空间与我方原图不同（qwen3-vl 用 0~1000 归一化；其他后端用缩放图像素）。
        # 送审的框必须先换算到「模型空间」，否则模型会认为框在画面之外；
        # 模型回传的 missed_targets 再由 _parse_qwen_audit 按同一约定还原回原图。
        for d in audit_dets:
            d["bbox"] = [round(v, 1) for v in self._qwen_orig_to_model(d["bbox"], img_abs, cfg)]
            if "obb" in d:
                # 四角点逐点换算（复用 _qwen_orig_to_model：借 1px 宽高的退化矩形带一个点过桥）
                d["obb"] = [[round(v, 1) for v in self._qwen_orig_to_model(
                    [p[0], p[1], p[0] + 1, p[1] + 1], img_abs, cfg)[:2]] for p in d["obb"]]

        if cfg.get("qwen_mock", False):
            print(f"qwen audit IN-MOCK: {len(audit_dets)} boxes for {img_abs}（本地联调模式，未调用真实模型）")
            return self._mock_qwen_audit(audit_dets, classes), ""

        labels = (labels_desc or {}).get("labels") or []
        defs = []
        for i, c in enumerate(classes):
            lab = labels[i] if i < len(labels) else None
            zh = (lab or {}).get("chinese_name") or c
            desc = (lab or {}).get("chinese_desc") or ""
            defs.append(f"{i}. {zh}{('：' + desc) if desc else ''}")
        labels_text = "\n".join(defs)
        if self._qwen_coord_mode(cfg) == "norm1000":
            bbox_hint = "bbox 为 0~1000 归一化坐标 [x1,y1,x2,y2]（相对图片宽高的千分比）"
        else:
            bbox_hint = "bbox 为图片像素坐标 [x1,y1,x2,y2]"
        if is_obb:
            # obb 集：坐标说明补充四角点约定（detect/segment 的 bbox_hint 逐字节不变）
            bbox_hint += ("；obb 为旋转框四角点 [[x1,y1],[x2,y2],[x3,y3],[x4,y4]]"
                          "（沿边框顺序，与 bbox 同一坐标空间）")

        # B-71 上下文超限防护（obb）：线上 vLLM max_model_len=4096，多框图
        # prompt 会撞限（B-69 实测 13 框图 prompt 4022 token，20.7% 框无声丢失）。
        # 方案：按框数分批送审（默认每批 <=8 框，配置 qwen_audit_max_boxes_per_request），
        # 每批独立画框/提示词/解析，结论按 box_id 合并；任一批失败 → 整图显式失败并
        # 带上真实原因（含上下文超限字样），绝不静默丢框。
        # obb 一律走分批器（哪怕只有 1 框）：4096 预算下「输入撞限 400」与「输出截断
        # 致 JSON 不完整」都可能发生在任意框数（B-71 实测 4 框图 prompt 3755 + 输出即撞限），
        # 分批器内含「失败对半拆分递归」兜底，单框仍失败才显式报错。
        # B80-FIX：detect 高框数图复用同一分批器（8192 预算下整图单次调用 ≥50 框
        # 必撞限，B80 取证 37 张全挂）。detect 仅框数 > max_per 才分批——≤max_per
        # 单批直发下方原路径（与改前逐字节一致）；segment 仍不分批（原行为）。
        max_per = int(cfg.get("qwen_audit_max_boxes_per_request") or 8)
        if max_per > 0 and (is_obb or (task_type == "detect" and len(audit_dets) > max_per)):
            return self._qwen_audit_batched(img_abs, audit_dets, labels, classes,
                                            labels_text, bbox_hint, cfg, max_per, is_obb)

        dets_text = json.dumps(audit_dets, ensure_ascii=False)
        # 审核系统提示词：用户自定义模板优先（占位符 {labels_text}/{dets_text}/{bbox_hint}），未配置回退内置默认
        prompt_notes: List[str] = []
        sys_msg = self._render_audit_prompt(cfg, labels_text, dets_text, bbox_hint, notes=prompt_notes)
        # 默认把待审框画到发送副本上（带 #编号），让模型「看图对框」而不是靠坐标心算。
        # 画框失败（坏图/PIL 异常）一律回退无框原图，绝不因为画框而丢掉整次审核。
        drawn = False
        if cfg.get("qwen_audit_draw_boxes", True):
            try:
                b64 = self._qwen_audit_render_b64(cfg, img_abs, audit_dets)
                drawn = bool(b64)
            except Exception as e:
                print(f"qwen audit: 画框副本生成失败，回退无框原图 {img_abs}: {e}")
            if drawn:
                sys_msg += self._audit_draw_note(obb=is_obb)
                if is_obb:
                    user_msg = (f"类别定义：\n{labels_text}\n\n预标注旋转框（编号与图上 #标签对应）：\n{dets_text}\n"
                                f"请逐个查看图上 #编号 旋转框内的实际内容，审核这张图片。")
                else:
                    user_msg = (f"类别定义：\n{labels_text}\n\n预标注框（编号与图上 #标签对应）：\n{dets_text}\n"
                                f"请逐个查看图上 #编号 框内的实际内容，审核这张图片。")
                content = self._qwen_chat_raw(cfg, sys_msg, user_msg, b64, img_abs)
        else:
            user_msg = f"类别定义：\n{labels_text}\n\n预标注框：\n{dets_text}\n请审核这张图片。"
            content = self._qwen_image_chat(cfg, sys_msg, user_msg, img_abs)
        if not content:
            # 带上底层真实原因（模型名不存在/端点不通/超时），否则界面只显示
            # 「无输出」，无法区分是配置错还是模型真的没返回。
            why = getattr(self, "_last_qwen_error", None)
            return None, ("千问审核推理失败：" + why) if why else "千问审核推理失败（无输出）"
        audit = self._parse_qwen_audit(content, audit_dets, labels, classes,
                                       img_abs=img_abs, cfg=cfg)
        if prompt_notes and audit and audit.get("ok"):
            audit["prompt_notes"] = prompt_notes
        return audit, ""

    @staticmethod
    def _audit_draw_note(obb: bool = False) -> str:
        """画框副本的「图片说明」附言。obb=False 时与历史文案逐字节一致。"""
        note = ("\n\n# 图片说明（重要）\n"
                "发送给你的这张图上**已经画出了全部待审框**，每个框左上角有形如 #0、#1 的编号标签，"
                "与上面 JSON 里的 box_id 一一对应，框线颜色按类别区分。\n"
                "请**直接看编号框圈住的画面内容**来判定该框，不要凭坐标推算位置，"
                "也不要把某个框的结论写到另一个编号上。\n"
                "这些框线与编号是我方叠加的辅助标记，**不是画面里的真实物体**："
                "不要把它们当作目标、遮挡物或漏标目标；漏标只报框线之外真实存在的目标。")
        if obb:
            note += ("\n图上画出的框是**旋转四边形**（沿目标真实朝向的四条边），不是正矩形，"
                     "不要把斜框当成画歪了的正框。JSON 里每个框的 obb 字段是它的四个角点，"
                     "与图上画出的四边形一一对应；判断框贴不贴合时，以旋转四边形的四条边"
                     "是否贴住目标边缘为准。")
        return note

    def _qwen_audit_batched(self, img_abs, audit_dets, labels, classes,
                            labels_text, bbox_hint, cfg, max_per, is_obb=True):
        """B-71：obb 多框图按框数分批送审（防 4096 上下文撞限静默丢框）。

        每批独立画框/渲染提示词/解析，box_reviews 按 box_id 合并（各批 box_id 不相交），
        missed_targets 合并后按多边形 IoU 去重（跨批可能报同一漏标）。
        任一批推理失败 → 整图返回 (None, 原因)，原因里带批号与底层错误（含上下文超限），
        由调用方计入失败——绝不把「没审到的框」静默当成 keep。

        B80-FIX 泛化：is_obb=False 时供 detect 高框数图复用同一套分批/对半重审机制，
        仅画框附言与 user_msg 措辞按 task 切换（与 detect 单批原路径逐字节一致）；
        obb 调用缺省 is_obb=True，行为与改前完全一致。
        """
        import logging
        _logger = logging.getLogger(__name__)
        batches = [audit_dets[i:i + max_per] for i in range(0, len(audit_dets), max_per)]
        merged_reviews, raw_missed, notes = [], [], []
        scans = []
        n_ctx_split = 0   # 因上下文超限触发的对半拆分次数（供返回透出）

        def _run_chunk(chunk, depth):
            """审一个批次；撞 4096 上下文或输出截断且框数>1 → 对半拆分递归重审。

            返回 (part, err)：part 为合并后的解析结果（含 missed/reviews/scans），
            err 非空表示该批（含递归子批）最终失败。单框仍失败 → 显式失败，绝不静默。
            """
            nonlocal n_ctx_split
            dets_text = json.dumps(chunk, ensure_ascii=False)
            pn: List[str] = []
            sys_msg = self._render_audit_prompt(cfg, labels_text, dets_text, bbox_hint, notes=pn)
            for n in pn:
                if n not in notes:
                    notes.append(n)
            drawn = False
            if cfg.get("qwen_audit_draw_boxes", True):
                try:
                    b64 = self._qwen_audit_render_b64(cfg, img_abs, chunk)
                    drawn = bool(b64)
                except Exception as e:
                    print(f"qwen audit: 画框副本生成失败，回退无框原图 {img_abs}: {e}")
            # B80-FIX：每次请求前清掉陈旧错误，防止上一批的失败原因串到本批。
            self._last_qwen_error = None
            if drawn:
                sys_msg += self._audit_draw_note(obb=is_obb)
                if is_obb:
                    user_msg = (f"类别定义：\n{labels_text}\n\n预标注旋转框（编号与图上 #标签对应）：\n{dets_text}\n"
                                f"请逐个查看图上 #编号 旋转框内的实际内容，审核这张图片。")
                else:
                    user_msg = (f"类别定义：\n{labels_text}\n\n预标注框（编号与图上 #标签对应）：\n{dets_text}\n"
                                f"请逐个查看图上 #编号 框内的实际内容，审核这张图片。")
                content = self._qwen_chat_raw(cfg, sys_msg, user_msg, b64, img_abs)
            else:
                user_msg = f"类别定义：\n{labels_text}\n\n预标注框：\n{dets_text}\n请审核这张图片。"
                content = self._qwen_image_chat(cfg, sys_msg, user_msg, img_abs)
            why = getattr(self, "_last_qwen_error", None) or ""
            ctx_hit = (not content) and ("context length" in why or "max_model_len" in why
                                         or "Input length" in why)
            part = self._parse_qwen_audit(content, chunk, labels, classes,
                                          img_abs=img_abs, cfg=cfg) if content else None
            parse_bad = bool(content) and (not part or not part.get("ok"))
            # B80-FIX 可观测性：推理失败/解析失败把 raw + finish_reason + 请求框数
            # 落盘（datasets/{ds}/audit_failures/），并打 warning 日志，不再静默。
            if ctx_hit or parse_bad or not content:
                try:
                    self._dump_audit_failure(img_abs, cfg, chunk, content, part, why, depth)
                except Exception as dump_e:
                    print(f"qwen audit: 失败取证落盘失败 {img_abs}: {dump_e}")
            if (ctx_hit or parse_bad) and len(chunk) > 1 and depth < 6:
                # 输入撞限（400）或输出被 4096 预算截断（JSON 不完整）→ 框数减半重试。
                # 每半的 dets_text/输出都约减半，递归到单框为止；单框仍失败才显式报错。
                n_ctx_split += 1
                mid = len(chunk) // 2
                p1, e1 = _run_chunk(chunk[:mid], depth + 1)
                if e1:
                    return None, e1
                p2, e2 = _run_chunk(chunk[mid:], depth + 1)
                if e2:
                    return None, e2
                merged = {"ok": True,
                          "box_reviews": (p1.get("box_reviews") or []) + (p2.get("box_reviews") or []),
                          "missed_targets": (p1.get("missed_targets") or []) + (p2.get("missed_targets") or []),
                          "scan_summary": "；".join(s for s in (p1.get("scan_summary"), p2.get("scan_summary")) if s)}
                return merged, ""
            if not content:
                return None, (f"千问审核推理失败（框{chunk[0]['box_id']}~{chunk[-1]['box_id']}未审）："
                              + (why or "无输出"))
            if parse_bad:
                return None, (f"千问审核输出不可解析（框{chunk[0]['box_id']}~{chunk[-1]['box_id']}未审，"
                              f"疑似上下文超限截断）：" + str((part or {}).get("error") or ""))
            return part, ""

        for bi, chunk in enumerate(batches):
            part, err = _run_chunk(chunk, 0)
            if err:
                # B80-FIX：批量失败不再静默——warning 日志带图/批号/真实原因。
                _logger.warning("qwen audit: 分批审核失败 %s 第%d/%d批 框%d~%d: %s",
                                img_abs, bi + 1, len(batches),
                                chunk[0].get("box_id"), chunk[-1].get("box_id"), err)
                # HTTP 400「Input length exceeds」等撞限/截断错误已走对半拆分仍失败：
                # 中文文案保留并注明「已自动拆分重试」（仅 detect 新链路加注；
                # obb 失败文案逐字节维持 B-71 原样，零改动）。
                note = "（已自动拆分重试）" if (n_ctx_split and not is_obb) else ""
                return None, f"第{bi + 1}/{len(batches)}批{note} {err}"
            merged_reviews.extend(part.get("box_reviews") or [])
            raw_missed.extend(part.get("missed_targets") or [])
            if part.get("scan_summary"):
                scans.append(f"批{bi + 1}:{part['scan_summary']}")
        # 跨批查全对照：每批只画/只给本批的框，模型可能把「其他批已审的框」当漏标
        # 报出来（假漏标）。合并后对全部输入框补一次去重闸门（与单图口径一致：
        # 候选外接矩形 vs 已有旋转四边形多边形 IoU>=0.5 → 同一目标，丢弃）。
        merged_missed = []
        for mt in raw_missed:
            try:
                cand = [float(mt["x1"]), float(mt["y1"]), float(mt["x2"]), float(mt["y2"])]
            except (TypeError, ValueError, KeyError):
                continue
            cq = [(cand[0], cand[1]), (cand[2], cand[1]), (cand[2], cand[3]), (cand[0], cand[3])]
            covered = False
            for d in audit_dets:
                om = d.get("obb")
                if isinstance(om, (list, tuple)) and len(om) == 4:
                    try:
                        if _poly_iou(cq, [(float(p[0]), float(p[1])) for p in om]) >= 0.5:
                            covered = True
                            break
                        continue
                    except (TypeError, ValueError, IndexError):
                        pass
                eb = d.get("bbox")
                if isinstance(eb, (list, tuple)) and len(eb) == 4:
                    try:
                        eb = [float(v) for v in eb]
                    except (TypeError, ValueError):
                        continue
                    ix1, iy1 = max(cand[0], eb[0]), max(cand[1], eb[1])
                    ix2, iy2 = min(cand[2], eb[2]), min(cand[3], eb[3])
                    if ix2 > ix1 and iy2 > iy1:
                        inter = (ix2 - ix1) * (iy2 - iy1)
                        union = ((cand[2] - cand[0]) * (cand[3] - cand[1])
                                 + (eb[2] - eb[0]) * (eb[3] - eb[1]) - inter)
                        if union > 0 and inter / union >= 0.5:
                            covered = True
                            break
            if not covered:
                merged_missed.append(mt)
        # 跨批漏标去重：同一目标可能被两批各报一次（外接矩形 IoU>=0.5 视为同一目标）
        dedup = []
        for mt in merged_missed:
            bb = [mt["x1"], mt["y1"], mt["x2"], mt["y2"]]
            dup = False
            for kept in dedup:
                kb = [kept["x1"], kept["y1"], kept["x2"], kept["y2"]]
                ix1, iy1 = max(bb[0], kb[0]), max(bb[1], kb[1])
                ix2, iy2 = min(bb[2], kb[2]), min(bb[3], kb[3])
                if ix2 > ix1 and iy2 > iy1:
                    inter = (ix2 - ix1) * (iy2 - iy1)
                    union = ((bb[2] - bb[0]) * (bb[3] - bb[1])
                             + (kb[2] - kb[0]) * (kb[3] - kb[1]) - inter)
                    if union > 0 and inter / union >= 0.5:
                        dup = True
                        break
            if not dup:
                dedup.append(mt)
        stats = {"keep": 0, "modify": 0, "reject": 0, "split": 0, "missed": len(dedup),
                 "suggested": sum(1 for b in merged_reviews
                                  if b.get("suggested_bbox") or b.get("suggested_obb"))}
        for b in merged_reviews:
            stats[b["action"]] = stats.get(b["action"], 0) + 1
        audit = {"ok": True, "box_reviews": merged_reviews, "missed_targets": dedup,
                 "stats": stats, "box_count": len(audit_dets),
                 "scan_summary": "；".join(scans)[:120] or None,
                 "audit_batches": len(batches), "audit_ctx_splits": n_ctx_split}
        if notes:
            audit["prompt_notes"] = notes
        return audit, ""

    def _dump_audit_failure(self, img_abs, cfg, chunk, content, part, why, depth):
        """B80-FIX：审核失败取证落盘 + warning 日志（不再静默）。

        目录跟随现有 audit 产物约定（audit_recall/ 同级）：
        datasets/{ds}/audit_failures/{image_id}/{时间戳}_d{深度}_n{框数}.json，
        内容含 raw 全文 / finish_reason / 请求框数与 box_id / 底层错误 / task / model。
        数据集定位失败时回退 DATA_DIR/audit_failures/_unknown/，绝不因落盘失败丢审核。
        """
        import logging
        logger = logging.getLogger(__name__)
        finish = getattr(self, "_last_qwen_finish_reason", None)
        ids = [d.get("box_id") for d in chunk]
        logger.warning(
            "qwen audit: 失败取证 %s 请求%d框(depth=%d) finish_reason=%s error=%s raw_len=%d",
            img_abs, len(chunk), depth, finish, why or (part or {}).get("error") or "",
            len(content or ""))
        ds_dir = None
        try:
            p = Path(img_abs).resolve()
            for parent in p.parents:
                if parent.parent == settings.DATASETS_DIR.resolve():
                    ds_dir = parent
                    break
        except Exception:
            ds_dir = None
        image_id = Path(img_abs).stem
        base = ((ds_dir / "audit_failures") if ds_dir
                else (settings.DATA_DIR / "audit_failures" / "_unknown")) / image_id
        base.mkdir(parents=True, exist_ok=True)
        fname = f"{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}_d{depth}_n{len(chunk)}.json"
        save_json_atomic(base / fname, {
            "image": str(img_abs),
            "image_id": image_id,
            "task": str((cfg or {}).get("qwen_audit_task") or "detect"),
            "model": (cfg or {}).get("qwen_model"),
            "box_count": len(chunk),
            "box_ids": ids,
            "depth": depth,
            "finish_reason": finish,
            "error": why or (part or {}).get("error") or "",
            "raw": content or "",
            "at": datetime.now().isoformat(),
            "schema": 1,
        }, backup=False)

    def _qwen_recall_only(self, img_abs: Path, labels_desc: Optional[dict],
                          cfg: dict, classes: list) -> tuple:
        """无框图的「纯查全」审核：只问「画面里有没有符合定义却没被标注的目标」。

        与有框审核共用解析器 _parse_qwen_audit（audit_dets=[]）：
        - 已有框为空 → IoU 闸门天然不丢弃任何漏标（无框可重叠）；
        - box_reviews/label_errors/merged_boxes 的 box_id 都不在空集合里 → 全部被过滤，
          模型即便编造框号也落不了盘；
        - missed_targets 的坐标还原、否定词闸门、数量上限与有框路径完全一致。

        不画框（没有框可画），发无框原图；提示词用 RECALL_ONLY_PROMPT，
        避免主模板里「逐框查准」的规则把模型带偏。
        """
        if cfg.get("qwen_mock", False):
            print(f"qwen recall IN-MOCK: 无框图查全 {img_abs}（本地联调模式，未调用真实模型）")
            mock_audit = self._mock_qwen_audit([], classes)
            # 与真实分支保持一致：mock 也要标记 recall_only，
            # 否则本地联调时旁路不落盘、二审分类拿不到无框图（表现为「联调看着没效果」）。
            if mock_audit and mock_audit.get("ok"):
                mock_audit["recall_only"] = True
            return mock_audit, ""

        labels = (labels_desc or {}).get("labels") or []
        defs = []
        for i, c in enumerate(classes):
            lab = labels[i] if i < len(labels) else None
            zh = (lab or {}).get("chinese_name") or c
            desc = (lab or {}).get("chinese_desc") or ""
            defs.append(f"{i}. {zh}{('：' + desc) if desc else ''}")
        labels_text = "\n".join(defs)
        if self._qwen_coord_mode(cfg) == "norm1000":
            bbox_hint = "bbox 为 0~1000 归一化坐标 [x1,y1,x2,y2]（相对图片宽高的千分比）"
        else:
            bbox_hint = "bbox 为图片像素坐标 [x1,y1,x2,y2]"
        sys_msg = (RECALL_ONLY_PROMPT
                   .replace("{labels_text}", labels_text or "")
                   .replace("{bbox_hint}", bbox_hint or ""))
        user_msg = (f"类别定义：\n{labels_text}\n\n这张图目前没有任何标注框。\n"
                    f"请清点整张画面，判断是否存在符合类别定义、却完全没有被标注的目标。")
        content = self._qwen_image_chat(cfg, sys_msg, user_msg, img_abs)
        if not content:
            why = getattr(self, "_last_qwen_error", None)
            return None, ("千问审核推理失败：" + why) if why else "千问审核推理失败（无输出）"
        audit = self._parse_qwen_audit(content, [], labels, classes,
                                       img_abs=img_abs, cfg=cfg)
        if audit and audit.get("ok"):
            # 标记本图走的是「无框查全」，供落盘与二审区分（不是「没审」也不是「审失败」）
            audit["recall_only"] = True
        return audit, ""

    def _render_audit_prompt(self, cfg, labels_text, dets_text, bbox_hint, notes=None):
        """渲染千问 L2 审核系统提示词。
        优先用「AI 标注模型设置」里用户自定义的模板（占位符 {labels_text}/{dets_text}/{bbox_hint}），
        未配置或渲染异常时回退内置 DEFAULT_AUDIT_PROMPT。

        B-71 obb 分流（cfg["qwen_audit_task"]=="obb" 时）：
        - 无自定义模板 → 内置 OBB_AUDIT_PROMPT（与 detect 模板并存，按 task 选择）。
        - 自定义模板**含 obb 关键字**（suggested_obb / obb / 旋转）→ 视为用户已适配旋转框，
          尊重「自定义模板优先」既有约定，原样使用。
        - 自定义模板**不含 obb 关键字** → 该模板按正矩形口径写就，用在旋转框上会重演
          B-69 B 组「33 个 modify 判定 0 个给坐标（格式合规率 0%）」的失效。此时回退内置
          OBB 模板，并把原因写进 notes（调用方透出到审核返回 prompt_notes），**不静默用错模板**。
        detect/segment 路径完全不受影响（notes 缺省 None 时行为与旧版逐字节一致）。
        """
        cfg = cfg or {}
        is_obb = str(cfg.get("qwen_audit_task") or "detect").strip().lower() == "obb"
        tpl = (cfg.get("qwen_audit_prompt_template") or "").strip()
        if is_obb:
            if tpl and not any(k in tpl.lower() for k in ("suggested_obb", "obb", "旋转")):
                msg = ("obb 数据集：自定义审核模板未包含旋转框(obb)指令，已改用内置 obb 专用模板；"
                       "如需自定义，请在模板中加入 obb 四角点与 suggested_obb 约定")
                print(f"qwen: {msg}")
                if notes is not None:
                    notes.append(msg)
                tpl = ""
            if not tpl:
                tpl = OBB_AUDIT_PROMPT
        if not tpl:
            tpl = DEFAULT_AUDIT_PROMPT
        try:
            return (tpl
                    .replace("{labels_text}", labels_text or "")
                    .replace("{dets_text}", dets_text or "")
                    .replace("{bbox_hint}", bbox_hint or ""))
        except Exception as e:
            print(f"qwen: 审核提示词模板渲染失败，回退内置默认模板: {e}")
            return ((OBB_AUDIT_PROMPT if is_obb else DEFAULT_AUDIT_PROMPT)
                    .replace("{labels_text}", labels_text or "")
                    .replace("{dets_text}", dets_text or "")
                    .replace("{bbox_hint}", bbox_hint or ""))

    def _parse_qwen_audit(self, content: str, audit_dets: list, labels: list, classes: list,
                          img_abs=None, cfg: dict = None) -> dict:
        """解析千问审核输出 JSON → 归一化 audit 结构（容错：模型可能加 ```json 包裹或解释文字）"""
        import re
        m = re.search(r"\{[\s\S]*\}", content)
        if not m:
            return {"ok": False, "error": "千问审核输出不是标准 JSON", "raw": content[:500]}
        try:
            data = json.loads(m.group(0))
        except Exception:
            return {"ok": False, "error": "千问审核输出 JSON 解析失败", "raw": m.group(0)[:500]}
        if not isinstance(data, dict):
            return {"ok": False, "error": "千问审核输出格式异常", "raw": content[:300]}

        # B-71：obb 数据集走四角点解析/闸门/多边形 IoU 去重；detect/segment 原路径不变。
        is_obb_parse = str((cfg or {}).get("qwen_audit_task") or "detect").strip().lower() == "obb"

        def cls_to_id(val) -> Optional[int]:
            """类别名（中文名/英文 code/序号）→ class_id；无法映射返回 None"""
            if val is None:
                return None
            if isinstance(val, bool):
                return None
            if isinstance(val, int):
                return val if 0 <= val < len(classes) else None
            s = str(val).strip()
            if s.lstrip("-").isdigit():
                i = int(s)
                return i if 0 <= i < len(classes) else None
            for i, c in enumerate(classes):
                lab = labels[i] if i < len(labels) else {}
                zh = str(lab.get("chinese_name") or "").strip()
                if zh and zh == s:
                    return i
                if str(c).strip().lower() == s.lower():
                    return i
            return None

        ids = {d["box_id"] for d in audit_dets}
        # 合规标签硬闸门：只有类别法典明确写了合规/违规判定要求时才允许
        # #compliance_issue。像「人员摔倒」这种纯外观/姿态描述，模型无权
        # 把「有人摔倒」当成违规贴标签（实测曾产生 21.7% 的噪音桶）。
        desc_all = " ".join(
            f"{l.get('chinese_name') or ''} {l.get('chinese_desc') or ''}"
            for l in (labels or []) if isinstance(l, dict)
        )
        compliance_required = any(
            k in desc_all for k in ("合规", "违规", "违章", "未戴", "未穿", "安全帽", "反光衣")
        )
        # 原框的真实类别，用于校验「建议类别」是否真的构成标签错误
        orig_cls = {d["box_id"]: d.get("class_id") for d in audit_dets}
        # 单类别数据集（如只有 fall）不存在「改成别的类」的可能，
        # 此时模型输出的 label_errors 全是噪音（实测 41 张里大量理由为
        # 「人员摔倒，符合定义」却被判 reject），整段跳过。
        single_class = len(classes) <= 1
        box_reviews: List[dict] = []
        # ① box_reviews：逐框审核
        for r in (data.get("box_reviews") or []):
            try:
                bid = int(r.get("box_id"))
            except (TypeError, ValueError):
                continue
            if bid not in ids:
                continue
            tags = [str(t) for t in (r.get("tags") or []) if str(t).strip()]
            if not compliance_required:
                tags = [t for t in tags if not t.lower().startswith("#compliance")]
            br = {
                "box_id": bid,
                "action": (str(r.get("action") or "keep").lower() if str(r.get("action") or "").strip() else "keep"),
                "kind": "review",
                "reason": (str(r.get("reason") or ""))[:50],
                "tags": tags,
                "suggested_class_id": None,
                "suggested_bbox": r.get("suggested_bbox"),
            }
            # B-71：obb 模板的建议几何字段。仅 obb 链路添加——detect/segment 的
            # 解析输出结构（含键集合与 JSON 序列化）必须与改前逐字节一致。
            if is_obb_parse:
                br["suggested_obb"] = r.get("suggested_obb")
            box_reviews.append(br)
        # ② label_errors：仅在「多类别 且 建议类别确实不同于原类别」时成立。
        # 旧版无条件把该框改成 reject/label_error 且沿用 box_reviews 的 reason，
        # 导致「理由：人员摔倒，符合定义 / 动作：删除」这种自相矛盾结论。
        for r in (data.get("label_errors") or []):
            if single_class:
                break
            try:
                bid = int(r.get("box_id"))
            except (TypeError, ValueError):
                continue
            if bid not in ids:
                continue
            sug = cls_to_id(r.get("suggested_class"))
            cur = orig_cls.get(bid)
            # 建议类别无效、或与当前类别相同 → 不构成标签错误，丢弃该条
            if sug is None or (cur is not None and sug == cur):
                continue
            reason = (str(r.get("reason") or ""))[:50]
            found = next((b for b in box_reviews if b["box_id"] == bid), None)
            if found is None:
                box_reviews.append({
                    "box_id": bid, "action": "reject", "kind": "label_error",
                    "reason": reason, "tags": [], "suggested_class_id": sug,
                })
            else:
                found["kind"] = "label_error"
                found["action"] = "reject"
                found["suggested_class_id"] = sug
                # 用 label_errors 自己的 reason 覆盖，避免与 reject 动作的语义冲突
                found["reason"] = reason or found["reason"]
        # ③ merged_boxes：粘连框 → 补录/更新 split/reject
        for r in (data.get("merged_boxes") or []):
            try:
                bid = int(r.get("box_id"))
            except (TypeError, ValueError):
                continue
            if bid not in ids:
                continue
            act = str(r.get("action") or "split").lower()
            found = next((b for b in box_reviews if b["box_id"] == bid), None)
            if found is None:
                box_reviews.append({
                    "box_id": bid, "action": act if act in ("split", "reject") else "split",
                    "kind": "merged", "reason": (str(r.get("reason") or ""))[:50], "tags": [],
                    "suggested_class_id": None,
                    "sub_bboxes": r.get("sub_bboxes"),
                })
            else:
                found["kind"] = "merged"
                if act in ("split", "reject"):
                    found["action"] = act
                if r.get("sub_bboxes"):
                    found["sub_bboxes"] = r.get("sub_bboxes")
        # ④ missed_targets：漏标补框
        # 实测发现模型经常把「已经框好的目标」再当成漏标报一遍：40 条抽样里
        # 50% 与已有框 IoU=1.00，理由还写着「框内人员躺地，符合摔倒定义」。
        # 两道闸门：与已有框高度重叠 → 丢弃；理由自相矛盾/在描述已框内容 → 丢弃。
        def _iou(a, b):
            ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
            ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
            if ix2 <= ix1 or iy2 <= iy1:
                return 0.0
            inter = (ix2 - ix1) * (iy2 - iy1)
            union = ((a[2] - a[0]) * (a[3] - a[1])
                     + (b[2] - b[0]) * (b[3] - b[1]) - inter)
            return inter / union if union > 0 else 0.0

        # B-71：obb 数据集的漏检去重改用多边形 IoU（纯 python，无新依赖）。
        # 病因（B-69 实测）：30° 与 60° 两根平行杆件的外接矩形 IoU=0.5972，
        # 矩形口径会把「另一根杆」误判成「已框住的同一目标」而吞掉真漏标。
        existing_bboxes = []
        existing_polys = []       # 仅 obb：四角点（模型空间）列表
        existing_poly_idx = {}    # existing_bboxes 下标 → existing_polys 下标（无 obb 的框不在内）
        for d in audit_dets:
            e = d.get("bbox")
            if isinstance(e, (list, tuple)) and len(e) == 4:
                try:
                    eb = [float(v) for v in e]
                except (TypeError, ValueError):
                    continue
                if is_obb_parse:
                    om = d.get("obb")
                    if isinstance(om, (list, tuple)) and len(om) == 4:
                        try:
                            existing_poly_idx[len(existing_bboxes)] = len(existing_polys)
                            existing_polys.append([(float(p[0]), float(p[1])) for p in om])
                        except (TypeError, ValueError, IndexError):
                            existing_poly_idx.pop(len(existing_bboxes), None)
                existing_bboxes.append(eb)
        # 这些措辞说明模型在描述「不是目标」或「框内已框住的内容」，不是漏标
        MISSED_NEG = ("非摔倒", "未摔倒", "不是摔倒", "并非摔倒", "与类别不符",
                      "站立", "弯腰", "坐姿", "坐着", "无目标")
        missed = []
        for mt in (data.get("missed_targets") or []):
            cid = cls_to_id(mt.get("class_id") if "class_id" in mt else mt.get("class"))
            bb = mt.get("bbox") or []
            if cid is None or not isinstance(bb, (list, tuple)) or len(bb) != 4:
                continue
            try:
                x1, y1, x2, y2 = (float(v) for v in bb)
            except (TypeError, ValueError):
                continue
            reason_m = (str(mt.get("reason") or ""))[:50]
            # 闸门1：与任一已有框 IoU>=0.5 → 就是同一个目标，不算漏标。
            # obb 集：候选外接矩形 vs 已有旋转四边形的多边形 IoU（无 obb 的水平框退回矩形口径）。
            cand = [x1, y1, x2, y2]
            if is_obb_parse:
                cand_quad = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
                dup = False
                for j, eb in enumerate(existing_bboxes):
                    if j in existing_poly_idx:
                        if _poly_iou(cand_quad, existing_polys[existing_poly_idx[j]]) >= 0.5:
                            dup = True
                            break
                    elif _iou(cand, eb) >= 0.5:
                        dup = True
                        break
                if dup:
                    continue
            elif any(_iou(cand, e) >= 0.5 for e in existing_bboxes):
                continue
            # 闸门2：理由自相矛盾，或在描述已有框里的内容
            if (any(n in reason_m for n in MISSED_NEG)
                    or reason_m.lstrip().startswith("框内")):
                continue
            # 模型空间坐标 → 原图像素（与送审框的换算互逆；含 0~1000 归一化 / 缩放像素两种约定）
            if img_abs is not None:
                x1, y1, x2, y2 = self._qwen_model_to_orig((x1, y1, x2, y2), img_abs, cfg or {})
            missed.append({
                "class_id": cid, "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                "reason": reason_m,
            })
        # ⑤ 一致性兜底：理由明确表示「符合/正确」却判 reject 的自相矛盾结论，
        # 降级为 keep 并打 #needs_review，避免模型一句话把正确的框判成删除。
        # 只在肯定表述且不含否定词时触发（「非摔倒」「未摔倒」等合理 reject 不受影响）。
        POSITIVE = ("符合定义", "符合", "确实", "正确", "无误", "属于该类别")
        NEGATIVE = ("非", "不是", "未", "无", "不", "并非", "错误", "误标", "无关")
        for b in box_reviews:
            if b["action"] != "reject":
                continue
            reason = b.get("reason") or ""
            if any(p in reason for p in POSITIVE) and not any(n in reason for n in NEGATIVE):
                b["action"] = "keep"
                b["kind"] = "review"
                b["suggested_class_id"] = None
                b["tags"] = list(dict.fromkeys((b.get("tags") or []) + ["#needs_review"]))
        # ⑥ 建议框归一化：模型对 modify 框给的修正框 / 对 split 框给的子目标框。
        # 与漏标同样的教训：模型会编坐标，必须过闸门才落盘——
        # 只认 modify/split、坐标合法、面积合理、与原框有关联；还原原图坐标并 clamp 到图内。
        img_w, img_h = (self._qwen_img_size(img_abs) if img_abs is not None else (0, 0))
        # 原框也还原到原图像素空间：audit_dets 的 bbox 是模型空间（norm1000/缩放像素），
        # 建议框经 _norm_suggest 已是原图像素，两者必须在同一空间比 IoU/面积，
        # 否则非正方形图上闸门会整体错位（实测 1000x800 时 IoU 被算成 0.94 而非 0.98）。
        orig_bbox = {}
        orig_obb = {}   # B-71：原框旋转四角点（原图像素），仅 obb 链路有值
        for d in audit_dets:
            ob = d["bbox"]
            if img_abs is not None:
                ob = self._qwen_model_to_orig(ob, img_abs, cfg or {})
            orig_bbox[d["box_id"]] = ob
            if is_obb_parse:
                om = d.get("obb")
                if isinstance(om, (list, tuple)) and len(om) == 4:
                    try:
                        pts = [(float(p[0]), float(p[1])) for p in om]
                        if img_abs is not None:
                            pts = [tuple(self._qwen_model_to_orig(
                                [x, y, x + 1, y + 1], img_abs, cfg or {})[:2]) for x, y in pts]
                        orig_obb[d["box_id"]] = pts
                    except (TypeError, ValueError, IndexError):
                        pass

        def _norm_suggest_obb(raw, bid):
            """B-71 obb 分支：模型空间建议四角点（8 数/4×2）→ 原图像素四角点；不合格返回 None。

            闸门（B-69 实测教训逐条对治）：
            - 非退化：鞋带面积 >= 1px²；
            - 面积闸门：沿用 detect 的 [0.05, 5] 倍口径（对旋转框用真实多边形面积）；
            - 反照抄：与输入 obb 逐点最大距离 < 2px 判无效（B2 实测 33/108 逐点照抄、
              8 个近照抄；2px 容差覆盖 norm1000 一位小数的舍入抖动 ~1.3px@1280，
              真实修正哪怕只挪 3px 也能过闸）；
            - 串框：建议框与同图其他框的多边形 IoU 高于与本框 → 丢弃
              （治 20495 把邻框角度安到本框、17275 两框输出同坐标两类灾难）；
            - 无修正价值：与本框多边形 IoU >= 0.95 → 不给（与 detect 的 0.95 口径一致）。
            """
            pts = _quad_from_raw(raw)
            if not pts:
                return None
            if img_abs is not None:
                pts = [tuple(self._qwen_model_to_orig(
                    [x, y, x + 1, y + 1], img_abs, cfg or {})[:2]) for x, y in pts]
            if img_w and img_h:
                pts = [(max(0.0, min(x, float(img_w))), max(0.0, min(y, float(img_h))))
                       for x, y in pts]
            na = _poly_area(pts)
            if na < 1.0:
                return None
            ob_pts = orig_obb.get(bid)
            if ob_pts:
                oa = _poly_area(ob_pts)
                if oa > 0 and not (0.05 * oa <= na <= 5.0 * oa):
                    return None
                # 反照抄闸门：逐点距离（按输入角点顺序对齐）
                dmax = max(math.hypot(p[0] - q[0], p[1] - q[1]) for p, q in zip(pts, ob_pts))
                if dmax < 2.0:
                    return None
                iou_self = _poly_iou(pts, ob_pts)
                # 串框闸门：更像同图别的框 → 丢弃
                for oid, opts in orig_obb.items():
                    if oid != bid and _poly_iou(pts, opts) > iou_self:
                        return None
                if iou_self >= 0.95:
                    return None
            return [[round(x, 1), round(y, 1)] for x, y in pts]

        def _norm_suggest(raw, bid):
            """模型空间建议框 → 原图像素 {x1,y1,x2,y2}；不合格返回 None。"""
            if not isinstance(raw, (list, tuple)) or len(raw) != 4:
                return None
            try:
                x1, y1, x2, y2 = (float(v) for v in raw)
            except (TypeError, ValueError):
                return None
            if not (x2 > x1 and y2 > y1):
                return None
            if img_abs is not None:
                x1, y1, x2, y2 = self._qwen_model_to_orig((x1, y1, x2, y2), img_abs, cfg or {})
            if img_w and img_h:
                x1, x2 = max(0.0, min(x1, float(img_w))), max(0.0, min(x2, float(img_w)))
                y1, y2 = max(0.0, min(y1, float(img_h))), max(0.0, min(y2, float(img_h)))
            if not (x2 > x1 and y2 > y1):
                return None
            # 面积闸门：建议框面积必须在原框的 [0.05, 5] 倍之间。
            # 治两类幻觉：给个指甲盖大的框（0.05 倍以下）、给个铺满全图的框（5 倍以上）。
            ob = orig_bbox.get(bid)
            if ob:
                oa = max(0.0, ob[2] - ob[0]) * max(0.0, ob[3] - ob[1])
                na = (x2 - x1) * (y2 - y1)
                if oa > 0 and not (0.05 * oa <= na <= 5.0 * oa):
                    return None
            return {"x1": round(x1, 1), "y1": round(y1, 1),
                    "x2": round(x2, 1), "y2": round(y2, 1)}

        suggested_count = 0
        for b in box_reviews:
            raw = b.get("suggested_bbox")
            raw_obb = b.get("suggested_obb")
            subs_raw = b.get("sub_bboxes")
            b["suggested_bbox"] = None
            b["sub_bboxes"] = None
            if is_obb_parse:
                # B-71 obb 分支：只认四角点建议（闸门在 _norm_suggest_obb 内）；
                # detect 的 suggested_bbox 路径对 obb 集不生效（模板口径不同，避免混用）。
                b["suggested_obb"] = None
                if b["action"] == "modify" and raw_obb is not None and suggested_count < 3:
                    nq = _norm_suggest_obb(raw_obb, b["box_id"])
                    if nq:
                        b["suggested_obb"] = nq
                        suggested_count += 1
                elif b["action"] == "split" and isinstance(subs_raw, (list, tuple)) and len(subs_raw) >= 2:
                    subs = [nb for nb in (_norm_suggest(s, b["box_id"]) for s in subs_raw[:6]) if nb]
                    if len(subs) >= 2:
                        b["sub_bboxes"] = subs
            elif b["action"] == "modify" and raw is not None and suggested_count < 3:
                nb = _norm_suggest(raw, b["box_id"])
                if nb:
                    # 建议框与原框几乎一样（IoU≥0.95）→ 没有修正价值，不给
                    ob = orig_bbox.get(b["box_id"])
                    if not ob or _iou([nb["x1"], nb["y1"], nb["x2"], nb["y2"]], ob) < 0.95:
                        b["suggested_bbox"] = nb
                        suggested_count += 1
            elif b["action"] == "split" and isinstance(subs_raw, (list, tuple)) and len(subs_raw) >= 2:
                subs = [nb for nb in (_norm_suggest(s, b["box_id"]) for s in subs_raw[:6]) if nb]
                if len(subs) >= 2:
                    b["sub_bboxes"] = subs
        stats = {"keep": 0, "modify": 0, "reject": 0, "split": 0, "missed": len(missed),
                 "suggested": suggested_count}
        for b in box_reviews:
            stats[b["action"]] = stats.get(b["action"], 0) + 1
        # 清点自检（查全）：模型自述「符合定义目标N个/已覆盖N个/未覆盖N个」。
        # 只作为人工二审的参考证据，不参与任何自动判定；模型没输出时为 None，
        # 老数据与旧模板同样兼容（不因为缺这个字段而判审核失败）。
        scan_summary = data.get("scan_summary")
        if not isinstance(scan_summary, str):
            scan_summary = None
        else:
            scan_summary = scan_summary.strip()[:120] or None
        return {
            "ok": True,
            "box_reviews": box_reviews,
            "missed_targets": missed,
            "stats": stats,
            "box_count": len(audit_dets),
            "scan_summary": scan_summary,
        }

    def _mock_qwen_audit(self, audit_dets: list, classes: list) -> dict:
        """本地联调用模拟审核：便于验证前端渲染链路（不真实调用大模型）"""
        box_reviews = []
        for i, d in enumerate(audit_dets):
            bid = d["box_id"]
            if i == 0:
                box_reviews.append({"box_id": bid, "action": "keep", "kind": "review",
                                    "tags": [], "reason": "模拟：框贴合度良好", "suggested_class_id": None})
            elif i == 1:
                box_reviews.append({"box_id": bid, "action": "reject", "kind": "label_error",
                                    "suggested_class_id": (0 % len(classes)) if classes else None,
                                    "tags": [], "reason": "模拟：框中非目标物"})
            elif i == 2:
                bb = d.get("bbox") or [100, 100, 200, 200]
                box_reviews.append({"box_id": bid, "action": "modify", "kind": "review",
                                    "tags": ["#occluded"], "reason": "模拟：存在遮挡",
                                    "suggested_class_id": None,
                                    "suggested_bbox": {"x1": bb[0] + 5, "y1": bb[1] + 5,
                                                       "x2": bb[2] - 5, "y2": bb[3] - 5}})
            else:
                box_reviews.append({"box_id": bid, "action": "keep", "kind": "review",
                                    "tags": [], "reason": "", "suggested_class_id": None})
        missed = []
        # 无框图（纯查全）也要能模拟出漏标，否则本地联调看不到无框链路的效果。
        # 有框时仍保持「多类别才给一条」的原行为，不改动既有联调结果。
        if classes and (not audit_dets or len(classes) > 1):
            missed.append({"class_id": (1 % len(classes)) if len(classes) > 1 else 0,
                           "x1": 20, "y1": 20, "x2": 90, "y2": 110,
                           "reason": "模拟：漏标一个目标"})
        stats = {"keep": 0, "modify": 0, "reject": 0, "split": 0, "missed": len(missed),
                 "suggested": sum(1 for b in box_reviews if b.get("suggested_bbox"))}
        for b in box_reviews:
            stats[b["action"]] = stats.get(b["action"], 0) + 1
        return {
            "ok": True, "box_reviews": box_reviews, "missed_targets": missed,
            "stats": stats, "box_count": len(audit_dets),
            "scan_summary": f"模拟：符合定义目标{len(audit_dets) + len(missed)}个，"
                            f"已覆盖{len(audit_dets)}个，未覆盖{len(missed)}个",
        }

    def _audit_task_type(self, task_id: str) -> str:
        """B-71：标注任务 → 数据集声明的任务类型（detect/segment/obb）。
        解析失败一律 detect（=历史行为，不因排障信息缺失改变审核链路）。"""
        try:
            ds_id, _ = self._task_dataset_model(task_id)
            if not ds_id:
                return "detect"
            return dataset_task(settings.DATASETS_DIR / ds_id) or "detect"
        except Exception as e:
            print(f"qwen audit: 解析数据集任务类型失败(按 detect): {e}")
            return "detect"

    def _task_classes(self, task_id: str) -> list:
        """读取标注任务注册的类别清单（英文 code，与 labels_dict/labels 序号对齐）"""
        try:
            meta = load_json(settings.ANNOTATIONS_DIR / task_id / "task.json")
            return list(meta.get("classes") or [])
        except Exception:
            return []

    async def audit_image(self, task_id: str, image_id: str,
                          boxes: Optional[list] = None) -> dict:
        """对单张图当前标注框做千问 L2 审核（设计文档 §6.2.2 / §6.3 前端渲染）。

        boxes 由前端传入当前画布上的框（未保存也可审）；缺省时读取已保存标注。
        返回 {"image_id", "width", "height", "audit", "message"}。
        """
        cfg = self._read_config()
        item = await self._get_item(task_id, image_id)
        if not item:
            raise ValueError("Image not found in task")
        img_abs = settings.DATA_DIR / item["image_path"]
        if not img_abs.exists():
            raise ValueError(f"Image file not found: {img_abs}")
        if boxes is None:
            existing = await self.annotation_service.get_image_annotation(task_id, image_id)
            boxes = (existing or {}).get("boxes") or []
        else:
            # 分割目标可以只带轮廓点（矩形由轮廓现算），不能按"有没有矩形"筛掉
            boxes = [b for b in boxes if b.get("x1") is not None or b.get("polygon")]
        classes = self._task_classes(task_id)
        labels_desc = self._task_labels_desc(task_id)
        if cfg.get("qwen_enabled", False):
            if labels_desc is None:
                labels_desc = {"labels": []}
        # B-71：按数据集 task 分流审核链路（obb 走旋转框专用一套）
        cfg_audit = dict(cfg)
        cfg_audit["qwen_audit_task"] = self._audit_task_type(task_id)
        audit, message = await asyncio.to_thread(
            self.qwen_audit_detections, img_abs, boxes, labels_desc, cfg_audit, classes
        )
        if not boxes:
            # 无框图走纯查全分支（qwen_audit_detections 内部已转 _qwen_recall_only）：
            # 结论写旁路 audit_recall/，绝不写 annotations/，避免把未标注算成已标注
            # 而绕过「全标完→人工通过→灌桶封板」的门槛。
            if audit and audit.get("ok") and cfg.get("qwen_enabled", False):
                tm = await self._load_task_meta(task_id) or {}
                ds_id, _ver = self.annotation_service._task_to_ds(tm)
                self.annotation_service.save_recall_meta(
                    ds_id, image_id, {
                        "missed_targets": audit.get("missed_targets") or [],
                        "scan_summary": audit.get("scan_summary"),
                        "stats": audit.get("stats") or {},
                        "audited_at": datetime.now().isoformat(),
                        "model": cfg.get("qwen_model"),
                        "schema": 1,
                        "recall_only": True,
                    })
        return {
            "image_id": image_id, "width": item["width"], "height": item["height"],
            "audit": audit, "message": message,
        }

    async def list_audit_issues(self, task_id: str) -> dict:
        """扫描任务全部图片的已保存标注，返回带审核异议（reject/modify/split）的图片列表。

        配合"审核落盘"：标注员不必逐张翻图，即可定位需要人工复核的图片。
        未标注/无异议的图片不计入。
        """
        task_meta = await self._load_task_meta(task_id)
        if not task_meta:
            raise ValueError("Task not found")
        dataset_id = task_meta.get("dataset_id", "")
        version = task_meta.get("version", "v1")

        def _scan():
            issues = []
            for item in task_meta.get("items", []):
                image_id = item["image_id"]
                ann = self.annotation_service._load_image_ann(dataset_id, version, image_id)
                cnt = {"reject": 0, "modify": 0, "split": 0}
                for b in (ann.get("boxes") or []):
                    act = (b.get("audit") or {}).get("action")
                    if act in cnt:
                        cnt[act] += 1
                total = cnt["reject"] + cnt["modify"] + cnt["split"]
                if total:
                    issues.append({
                        "image_id": image_id,
                        "image_path": item["image_path"],
                        "width": item.get("width"),
                        "height": item.get("height"),
                        "issue_count": total,
                        "actions": cnt,
                    })
            issues.sort(key=lambda x: x["issue_count"], reverse=True)
            return issues

        issues = await asyncio.to_thread(_scan)
        return {"task_id": task_id, "total": len(issues), "issues": issues}

    # ------------------------------------------------------------------
    # 标签建议：AI 识别图片中「已知标签之外」的新类别（辅助不懂标签的用户）
    # ------------------------------------------------------------------
    def qwen_suggest_labels(self, image_paths: list, known_codes: list, cfg: dict = None) -> tuple:
        """用千问 VL 识别图片中已知类别之外的新目标，给出标签候选（四字段）。

        返回 (candidates, message)：
        - qwen_enabled=False：返回 (None, 提示文案)，不调用真实模型（本地默认）
        - qwen_mock=True：返回预设模拟候选，便于本地验证链路
        - 真实调用：多张图聚合，按 english_code 去重并统计命中图数
        candidates: [{"english_code","chinese_name","chinese_desc","images":[路径]}]
        对已 known 类别的大小写不敏感过滤，空 english_code 丢弃。
        """
        cfg = cfg or self._read_config()
        if not cfg.get("qwen_enabled", False):
            return None, (
                "千问 VL 未启用（SAM 预标注设置 → 检测引擎里勾选「千问 VL」）。"
                "启用后即可自动识别图片中的新标签候选。"
            )
        known = {str(c).strip().lower() for c in (known_codes or []) if str(c).strip()}

        if cfg.get("qwen_mock", False):
            mock = [
                {"english_code": "helmet", "chinese_name": "安全帽", "chinese_desc": "人员头部佩戴的安全帽",
                 "ai_prompt_en": "safety helmet on worker head",
                 "images": list(image_paths[:2])},
                {"english_code": "traffic_light", "chinese_name": "交通信号灯", "chinese_desc": "路口红绿灯灯杆上的信号灯",
                 "ai_prompt_en": "traffic light on pole",
                 "images": list(image_paths[:1])},
            ]
            print("qwen suggest IN-MOCK：返回模拟新类别候选（未调用真实模型）")
            return [m for m in mock if m["english_code"].lower() not in known], ""

        import base64, io, re, json as _json
        from PIL import Image as PILImage
        import urllib.request
        sys_msg = (
            "你是一个视觉数据标注助手。给定图片与已知类别清单（含中文名及描述），找出图片中出现的、"
            "**不属于已知类别清单** 的物体类别，为每个新类别给出规范化的标签建议。\n"
            "输出严格为 JSON 数组（不要任何解释文字）：\n"
            '[{"english_code": "唯一英文标识(小写字母数字下划线)", "chinese_name": "中文名", '
            '"chinese_desc": "一句中文描述", "ai_prompt_en": "用于零样本检测的英文提示词，'
            '描述该物体在画面里的外观，如 wet reflective puddle on the ground"}]'
            "\n如果没有任何已知类别之外的新目标，输出 []。"
        )
        endpoint = (cfg.get("qwen_endpoint") or "http://localhost:11434").rstrip("/")
        api_key = cfg.get("qwen_api_key") or ""
        
        # ✅ 增强：将已知类别加入中文名+描述，帮助模型更好理解哪些类别已存在
        known_texts = []
        for c in (known_codes or []):
            cn = str(c).strip()
            if cn:
                known_texts.append(cn)
        known_text = "; ".join(known_texts) if known_texts else "（无已知类别）"
        user_msg = f"已知类别清单：{known_text}\n请识别这张图片中已知类别之外的新目标类别。"
        agg = {}  # code -> {meta, images}
        for img_abs in image_paths:
            try:
                b64 = self._qwen_encode_b64(cfg, img_abs)
            except Exception as e:
                print(f"qwen suggest: 图片编码失败 {img_abs}: {e}")
                continue
            data_url = f"data:image/jpeg;base64,{b64}"
            url, payload, headers = None, None, {"Content-Type": "application/json"}
            if "ollama" in (cfg.get("qwen_backend") or "").lower() or endpoint.startswith("http://localhost:1143"):
                url = endpoint + "/api/chat"
                payload = {
                    "model": cfg.get("qwen_model", "qwen3-vl:4b-instruct"),
                    "stream": False,
                    "keep_alive": cfg.get("qwen_keep_alive", "5m"),          # 模型驻留内存时长；"-1"=常驻
                    "num_parallel": cfg.get("qwen_num_parallel", 1),          # 并行处理请求数（OLLAMA_NUM_PARALLEL）
                    "messages": [
                        {"role": "system", "content": sys_msg},
                        {"role": "user", "content": user_msg, "images": [b64]},
                    ],
                }
            else:
                url = endpoint + "/v1/chat/completions"
                if api_key:
                    headers["Authorization"] = f"Bearer {api_key}"
                payload = {
                    "model": cfg.get("qwen_model", "qwen-vl-max"),
                    "temperature": 0.0,
                    "messages": [
                        {"role": "system", "content": sys_msg},
                        {"role": "user", "content": [
                            {"type": "image_url", "image_url": {"url": data_url}},
                            {"type": "text", "text": user_msg},
                        ]},
                    ],
                }
            try:
                req = urllib.request.Request(url, data=_json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
                with urllib.request.urlopen(req, timeout=cfg.get("qwen_timeout", 90)) as resp:
                    body = _json.loads(resp.read().decode("utf-8"))
                content = ((body.get("message") or {}).get("content")
                           or (body.get("choices") or [{}])[0].get("message", {}).get("content")
                           or "")
            except Exception as e:
                print(f"qwen suggest: 推理失败 {img_abs}: {e}")
                continue
            # 提取首个 JSON 数组
            m = re.search(r"\[[\s\S]*\]", content)
            if not m:
                continue
            try:
                items = _json.loads(m.group(0))
            except Exception:
                continue
            for it in items:
                if not isinstance(it, dict):
                    continue
                code = (it.get("english_code") or "").strip().lower()
                if not code or code in known:
                    continue
                cand = agg.setdefault(code, {
                    "english_code": it.get("english_code", "").strip(),
                    "chinese_name": (it.get("chinese_name") or "").strip(),
                    "chinese_desc": (it.get("chinese_desc") or "").strip(),
                    # 顺手带上英文检测提示词，采纳进字典后 GroundingDINO / YOLO-World 直接可用
                    "ai_prompt_en": (it.get("ai_prompt_en") or "").strip(),
                    "images": [],
                })
                if img_abs not in cand["images"]:
                    cand["images"].append(img_abs)
        return list(agg.values()), ""

    # ------------------------------------------------------------------
    # AI 补描述：已有类别缺 chinese_desc 时，看真实样本图让千问写审核口径
    # ------------------------------------------------------------------
    def qwen_describe_labels(self, labels: list, samples: dict, cfg: dict = None) -> tuple:
        """为「描述为空」的已有类别生成中文描述 + 英文检测提示词（只返回建议，不落盘）。

        labels:  待补描述的类别行 [{english_code, chinese_name}]（调用方已过滤空描述行）
        samples: {english_code: [图片绝对路径, ...]}，每类 1~3 张含该类的真实标注图
        返回 (suggestions, message)：
        - qwen_enabled=False → (None, 启用指引)，不调真实模型
        - qwen_mock=True → 预设模拟建议（本地联调）
        - 真实调用：每类发一张样本图，模型只回 JSON；解析失败/无输出的类别跳过并汇总提示
        suggestions: [{english_code, chinese_desc, ai_prompt_en, image}]
        """
        cfg = cfg or self._read_config()
        if not cfg.get("qwen_enabled", False):
            return None, (
                "千问 VL 未启用（SAM 预标注设置 → 检测引擎里勾选「千问 VL」）。"
                "启用后即可让 AI 看样本图补写类别描述。"
            )
        import re, json as _json
        from pathlib import Path as _Path

        def _mock_desc(lab):
            zh = (lab.get("chinese_name") or "").strip() or lab.get("english_code")
            return {"english_code": lab.get("english_code"),
                    "chinese_desc": f"画面中可见的{zh}目标（模拟描述，需人工确认）",
                    "ai_prompt_en": str(lab.get("english_code") or "").replace("_", " "),
                    "image": ""}

        if cfg.get("qwen_mock", False):
            print(f"qwen describe IN-MOCK：为 {len(labels)} 个类别返回模拟描述（未调用真实模型）")
            return [_mock_desc(l) for l in labels], ""

        sys_msg = (
            "你是目标检测标注助手。给定一张真实样本图和图中某个目标类别的名称，"
            "请观察该类别目标在画面里的实际外观，写出审核口径：\n"
            "1. chinese_desc：一句中文描述，说清这个类别指什么物体、典型外观与出现场景，"
            "供视觉大模型审核标注时判断「框里的东西算不算这个类别」；\n"
            "2. ai_prompt_en：一句英文检测提示词，描述该物体外观，供零样本检测模型使用。\n"
            "输出严格为 JSON 对象（不要任何解释文字）："
            '{"chinese_desc": "...", "ai_prompt_en": "..."}'
        )
        out, failed = [], []
        for lab in labels:
            code = str(lab.get("english_code") or "").strip()
            paths = samples.get(code) or []
            img_abs = next((p for p in paths if _Path(p).exists()), None)
            if img_abs is None:
                failed.append(f"{code}（无样本图）")
                continue
            zh = (lab.get("chinese_name") or "").strip()
            user_msg = (f"目标类别：{zh + '（' + code + '）' if zh else code}\n"
                        f"这张样本图里含有该类别的目标，请观察后给出描述。")
            content = self._qwen_image_chat(cfg, sys_msg, user_msg, _Path(img_abs))
            if not content:
                why = getattr(self, "_last_qwen_error", None)
                failed.append(f"{code}（推理失败{'：' + why if why else ''}）")
                continue
            m = re.search(r"\{[\s\S]*\}", content)
            try:
                obj = _json.loads(m.group(0)) if m else {}
            except Exception:
                obj = {}
            desc = str(obj.get("chinese_desc") or "").strip()
            prompt_en = str(obj.get("ai_prompt_en") or "").strip()
            if not desc:
                failed.append(f"{code}（模型未给出描述）")
                continue
            out.append({"english_code": code, "chinese_desc": desc,
                        "ai_prompt_en": prompt_en,
                        "image": _Path(img_abs).name})
        msg = ""
        if failed:
            msg = f"{len(failed)} 个类别未能生成描述：" + "、".join(failed)
        return out, msg

    def _detect_grounding_dino(self, img_abs, classes, conf, cfg, prompts=None) -> list:
        """GroundingDINO（Transformers 集成）文本驱动检测。

        caption 用英文提示词（标签字典 ai_prompt_en 优先），与 classes 一一对应；
        通过 phrases -> prompt 文本匹配映射回 classes 索引得到 class_id。
        """
        processor, model = self._load_grounding_dino(cfg)
        # caption 用英文提示词：优先标签字典的 ai_prompt_en，其次前端 prompts，最后原类别名
        text_prompts = self._prompts_with_dict(classes, prompts, cfg)
        if not text_prompts:
            return []
        # GD 的 post_process_grounded_object_detection 要求短语以 "." 分隔且以句点结尾，
        # 否则结果解析为空（单类别时 join 无句点会返回 0 个目标）
        caption = " . ".join(text_prompts) + " ."
        device = self._resolve_device(cfg)
        try:
            import torch
            from PIL import Image
            image = Image.open(img_abs).convert("RGB")
            gd_size = int(cfg.get("grounding_dino_size", 640) or 640)
            # GD processor 的 size 需同时给定长短边（int 会被解析成仅含 shortest_edge 的非法字典）
            inputs = processor(
                images=image, text=caption,
                size={"shortest_edge": gd_size, "longest_edge": gd_size},
                return_tensors="pt",
            ).to(device)
            with torch.no_grad():
                outputs = model(**inputs)
            # GD 分数尺度与 YOLO 不同：过低阈值会产生大量误检框，加上限下限保护
            gd_conf = max(float(conf), float(cfg.get("grounding_dino_min_conf", 0.25)))
            results = processor.post_process_grounded_object_detection(
                outputs,
                inputs.input_ids,
                box_threshold=gd_conf,
                text_threshold=gd_conf,
                target_sizes=[(image.height, image.width)],
            )[0]
        except Exception as e:
            # 不静默吞掉：模型未下载/加载失败时若返回空数组，用户会误以为"类别设置错误/图里没目标"
            raise RuntimeError(
                f"GroundingDINO 检测器不可用：{e}\n"
                "请先在右上角检测模型下拉切到 YOLO-World（如 yolov8s-world.pt，本地已就绪），"
                "或确认已下载 IDEA-Research/grounding-dino-tiny 模型。"
            ) from e

        out = []
        boxes = results.get("boxes")
        scores = results.get("scores")
        labels = results.get("labels")
        if boxes is None or scores is None or labels is None:
            return out
        for box, score, label in zip(boxes, scores, labels):
            class_id = self._match_phrase(text_prompts, label)
            if class_id is None:
                continue
            x1, y1, x2, y2 = box.tolist()
            out.append({
                "class_id": class_id,
                "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                "score": float(score),
            })
        return out

    def _match_phrase(self, prompts: List[str], label: str) -> Optional[int]:
        """将 GroundingDINO 返回的短语标签匹配回 prompts 索引（class_id）"""
        if label is None:
            return None
        norm_label = label.strip().lower().replace(".", "").strip()
        for i, p in enumerate(prompts):
            norm_p = str(p).strip().lower().replace(".", "").strip()
            if norm_p and (norm_p == norm_label or norm_label == norm_p):
                return i
        # 兜底：标签包含某个 prompt 的完整词
        for i, p in enumerate(prompts):
            norm_p = str(p).strip().lower().replace(".", "").strip()
            if norm_p and (norm_p in norm_label or norm_label in norm_p):
                return i
        return None

    @staticmethod
    def _mask_to_polygon(mask, sx: float, sy: float, img_w: float, img_h: float,
                         eps_px: float, max_points: int) -> list:
        """把 SAM 的二值掩码抽成一个多边形轮廓（原图像素坐标）。

        参数：
          mask      : 单物体掩码（True/1 表示前景），尺寸可能小于原图
          sx / sy   : 掩码坐标 → 原图坐标的缩放系数
          eps_px    : RDP 容差，单位＝**原图像素**（内部按 sx/sy 折算回掩码尺度）
          max_points: 顶点数上限
        返回 [[x, y], ...]；抽不出来（无 cv2、掩码太小、轮廓退化）时返回 []，
        调用方据此只保留矩形框，不影响原有检测标注行为。
        """
        try:
            import cv2
        except Exception:
            return []
        try:
            m = (mask > 0).astype(np.uint8)
            if m.shape[0] < 4 or m.shape[1] < 4:
                return []
            # 只取最外层轮廓；掩码被分割成多块时取最大那一块（其余通常是噪点）
            found = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            contours = found[0] if len(found) == 2 else found[1]
            contours = [c for c in contours if c is not None and len(c) >= 3]
            if not contours:
                return []
            contours.sort(key=lambda c: cv2.contourArea(c), reverse=True)
            cnt = contours[0]
            area = float(cv2.contourArea(cnt))
            total = float(m.sum())
            # 最大块占比过低 → 轮廓不可信，宁可不给多边形（避免导出时把物体切没）
            if area <= 0 or total <= 0 or area / total < 0.6:
                return []
            # 容差按绝对像素给，再折算到掩码尺度（掩码可能比原图小，sx>1）
            approx = cv2.approxPolyDP(cnt, max(float(eps_px), 0.5) / max(min(sx, sy), 1e-6), True)
            pts = [p[0] for p in approx]
            # 简化后仍超上限：按步长等距抽稀
            if max_points and len(pts) > max_points >= 3:
                step = len(pts) / float(max_points)
                pts = [pts[int(i * step)] for i in range(max_points)]
            out = []
            for p in pts:
                x = min(max(float(p[0]) * sx, 0.0), img_w)
                y = min(max(float(p[1]) * sy, 0.0), img_h)
                out.append([round(x, 2), round(y, 2)])
            return out if len(out) >= 3 else []
        except Exception as e:
            print(f"Warning: mask to polygon failed: {e}")
            return []

    def _refine_with_sam(self, img_abs, det_boxes, cfg) -> list:
        """用 SAM 对候选框做分割精修：收紧外接矩形，并（默认）额外输出轮廓多边形。"""
        if not det_boxes:
            return det_boxes
        # sam_override_weak_seg=true：分割模型的自带轮廓（边界糙）也降级送 SAM 重描，
        # 模型只负责"锁定区域"，边界全部由 SAM 接管（积水 v1.1 管线验证有效的链路）
        override_seg = bool(cfg.get("sam_override_weak_seg", False))
        if override_seg:
            pending = list(range(len(det_boxes)))
        else:
            # 已经自带轮廓的框（本库分割模型学出来的边界）不再送进 SAM 重描：
            # 模型输出就是训练目标，让 SAM 再猜一次反而会把轮廓带偏，还白花时间。
            pending = [i for i, b in enumerate(det_boxes) if not b.get("polygon")]
        if not pending:
            return det_boxes
        sam = self._load_sam(cfg)
        if sam is None:
            return det_boxes

        boxes_np = np.array(
            [[det_boxes[i]["x1"], det_boxes[i]["y1"], det_boxes[i]["x2"], det_boxes[i]["y2"]]
             for i in pending],
            dtype=float,
        )
        try:
            results = sam.predict(
                img_abs,
                bboxes=boxes_np,
                verbose=False,
                imgsz=cfg.get("sam_imgsz", 1024),
                device=self._resolve_device(cfg),
            )
        except Exception as e:
            print(f"Warning: SAM refine failed, fallback to detect boxes: {e}")
            return det_boxes

        # B-40：predict 真实调用成功才计数（失败降级/未启用不计）。按图去重：
        # 兜底重试同一张图可能进来多次，set 保证「图数」口径。单图路径 cfg 无此键，零影响。
        _bt = cfg.get("_batch_task_ref")
        if _bt is not None:
            _bt.sam_refined_images.add(str(img_abs))

        want_polygon = bool(cfg.get("sam_return_polygon", True))
        eps_px = float(cfg.get("sam_polygon_eps_px", 0.5) or 0.5)
        max_points = int(cfg.get("sam_polygon_max_points", 3000) or 3000)
        # SAM 重描去重：多个候选框落在同一片水面时，SAM 会把整片水重复描回每个框，
        # 产生一堆一模一样的多边形。按降采样 mask 重叠率（>0.7）判重，后到的丢弃。
        dedupe = override_seg and bool(cfg.get("sam_dedupe_overlap", 0.7))
        taken_small = []

        def _small(mask):
            import cv2
            m = (mask > 0).astype(np.uint8)
            return cv2.resize(m, (64, 64), interpolation=cv2.INTER_NEAREST) if m.shape != (64, 64) else m

        refined = list(det_boxes)
        dropped = set()
        for pos, idx in enumerate(pending):
            b = det_boxes[idx]
            mask = None
            orig_shape = None
            for r in results:
                if getattr(r, "masks", None) is not None and len(r.masks) > pos:
                    mask = r.masks.data[pos].cpu().numpy()
                    orig_shape = getattr(r, "orig_shape", None)
                    break
            if mask is not None:
                ys, xs = np.where(mask > 0)
                if len(xs) > 0:
                    if dedupe:
                        sm = _small(mask)
                        dup = False
                        for tsm in taken_small:
                            inter = np.logical_and(sm, tsm).sum()
                            if inter / max(1, min(sm.sum(), tsm.sum())) > float(cfg.get("sam_dedupe_overlap", 0.7)):
                                dup = True
                                break
                        if dup:
                            dropped.add(idx)
                            continue
                        taken_small.append(sm)
                    mh, mw = int(mask.shape[0]), int(mask.shape[1])
                    # 掩码一般是原图尺寸；若因 sam_imgsz 缩放导致不一致，按比例换算回原图
                    oh = float(orig_shape[0]) if orig_shape and len(orig_shape) >= 1 and orig_shape[0] else float(mh)
                    ow = float(orig_shape[1]) if orig_shape and len(orig_shape) >= 2 and orig_shape[1] else float(mw)
                    sx = ow / mw if mw > 0 else 1.0
                    sy = oh / mh if mh > 0 else 1.0
                    # 框内硬裁剪：SAM 的 box 提示是软提示，会沿视觉连贯性把框外的
                    # 相连湿地面/暗区一并描回（面积膨胀的主因）。这里把 mask 与检测框
                    # 求交，框外像素清零，保证精修结果不越过 jishui_v0 锁定的区域。
                    if bool(cfg.get("sam_clip_to_box", True)):
                        m2 = (mask > 0).astype(np.uint8)
                        bx1 = max(0, int(min(b["x1"], b["x2"]) / sx))
                        bx2 = min(mw, int(max(b["x1"], b["x2"]) / sx) + 1)
                        by1 = max(0, int(min(b["y1"], b["y2"]) / sy))
                        by2 = min(mh, int(max(b["y1"], b["y2"]) / sy) + 1)
                        keep = np.zeros_like(m2)
                        keep[by1:by2, bx1:bx2] = 1
                        mask = m2 * keep
                    item = {
                        "class_id": b["class_id"],
                        "x1": min(float(xs.min()) * sx, ow),
                        "y1": min(float(ys.min()) * sy, oh),
                        "x2": min(float(xs.max()) * sx, ow),
                        "y2": min(float(ys.max()) * sy, oh),
                        "score": b.get("score", 0.0),
                    }
                    if want_polygon:
                        if override_seg:
                            # v1.1 管线：等弧长重采样+共线抽稀（无长直边、顶点可拖拽），
                            # 需要把 mask 升到原图尺寸后交给 polygon_postprocess
                            try:
                                import cv2 as _cv2
                                from src.utils.polygon_postprocess import mask_to_polygon as _mpp
                                m_full = _cv2.resize((mask > 0).astype(np.uint8), (int(ow), int(oh)),
                                                     interpolation=_cv2.INTER_NEAREST)
                                # 预平滑：SAM 低分辨率 mask 放大后是台阶状锯齿，
                                # 抽稀守卫（偏离>1.2px）删不掉这些抖动点 → 顶点飙到 390+。
                                # 高斯模糊+二值化抹平台阶，顶点降到 70-100 且 IoU 达标。
                                blur_px = float(cfg.get("sam_mask_blur_px", 2.0) or 0)
                                if blur_px > 0:
                                    m_full = (_cv2.GaussianBlur(m_full.astype(np.float32), (0, 0), blur_px)
                                              > 0.5).astype(np.uint8)
                                # 边界腐蚀收敛：SAM 倾向把水边 5~10px 的过渡带（湿痕/亮斑边缘）
                                # 一并描进前景，整圈向内收 erode_px 像素，面积收敛到 ~85%。
                                erode_px = float(cfg.get("sam_mask_erode_px", 6.0) or 0)
                                if erode_px > 0:
                                    ker = _cv2.getStructuringElement(
                                        _cv2.MORPH_ELLIPSE,
                                        (int(2 * erode_px + 1), int(2 * erode_px + 1)))
                                    m_full = _cv2.erode(m_full, ker)
                                pts = _mpp(m_full)
                                if len(pts) >= 3:
                                    item["polygon"] = [[round(float(px), 2), round(float(py), 2)] for px, py in pts]
                            except Exception as e:
                                print(f"SAM refine: v1.1 抽稀失败，退回旧轮廓: {e}")
                                poly = self._mask_to_polygon(mask, sx, sy, ow, oh, eps_px, max_points)
                                if poly:
                                    item["polygon"] = poly
                        else:
                            poly = self._mask_to_polygon(mask, sx, sy, ow, oh, eps_px, max_points)
                            if poly:
                                item["polygon"] = poly
                    refined[idx] = item
                    continue
            refined[idx] = b
        if dropped:
            refined = [b for i, b in enumerate(refined) if i not in dropped]
        return refined

    # ------------------------------------------------------------------
    # 批量预标注（异步后台）
    # ------------------------------------------------------------------
    async def batch_auto_label(self, task_id: str, classes: List[str],
                               conf: Optional[float] = None,
                               prompts: Optional[List[str]] = None) -> dict:
        cfg = self._read_config()
        conf = conf if conf is not None else cfg.get("conf", 0.25)

        meta = await self._load_task_meta(task_id)
        if not meta:
            raise ValueError("Task not found")
        # 分类数据集：批量预标注在**启动时**就拒绝（400），而不是等后台任务跑到 _run_batch
        # 才抛 —— 那时路由已经返回了 batch_id，用户只能看到一个 status=error 的批次。
        self._reject_classify_task(task_id)
        # 按 image_id 去重，与图片列表一致（历史任务可能因平铺图+划分目录重复收集同一张图）
        seen = set()
        items = []
        for it in meta.get("items", []):
            if it.get("image_id") in seen:
                continue
            seen.add(it.get("image_id"))
            items.append(it)
        if not items:
            raise ValueError("Task has no images")

        batch_id = f"batch_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        bt = BatchTask(batch_id, task_id, classes, conf)
        bt.prompts = prompts
        bt.total = len(items)
        self.batch_tasks[batch_id] = bt

        asyncio.create_task(self._run_batch(batch_id, items))
        return {"batch_id": batch_id, "total": bt.total}

    async def _run_batch(self, batch_id: str, items: list) -> None:
        bt = self.batch_tasks[batch_id]
        cfg = self._read_config()
        # 批量加速：默认关闭 SAM 精修（CPU 上 SAM 是每图最贵的一步，关掉速度翻倍以上；
        # 框贴合度略降，单图 AI 标注不受影响；sam_config.json 中 batch_sam_enabled 可开回）
        cfg["sam_enabled"] = cfg.get("batch_sam_enabled", False)
        # B-21a：detect/obb 数据集不产轮廓（叠加在 sam_return_polygon 全局开关之上；
        # 放在 batch_sam_enabled 覆写之后，降阈/换引擎/千问兜底用的 dict(cfg) 均继承闸门）
        cfg = self._apply_task_type_gate(bt.task_id, cfg)
        # 标签字典：整批只解析一次复用（英文提示词给 GD/YOLO-World，中文描述给千问）
        ld = self._task_labels_desc(bt.task_id)
        if ld:
            cfg = dict(cfg)
            cfg["qwen_labels_desc"] = ld
        # B-40：SAM 精修计数（口径=实际调用过 sam.predict 的图数，重试同图去重）。
        # 借 cfg 把 BatchTask 传给 _refine_with_sam（该函数被单图/交互式共用，
        # 不能改签名）；无此键的单图路径不计数，行为完全不变。
        cfg = dict(cfg)
        cfg["_batch_task_ref"] = bt
        try:
            # 预加载模型，避免逐张重复实例化（CPU 上模型加载较慢，提前检查取消）
            if bt.cancelled:
                bt.status = "cancelled"
                return
            # 单个引擎加载失败不能拖垮整批：多引擎配置下（如 qwen_vl + grounding_dino），
            # 以前任一引擎抛错就直接 status=error，用户看到「批量预标注出错: Invalid device
            # string: '0'」，其实主引擎完全可用（真机 2026-10-27 踩到：单图标注能标，
            # 批量一开就整批失败）。改为逐引擎隔离：失败的引擎从本次批量的 detectors 里
            # 剔除（避免每张图再白试一次、白打一行日志），只有「一个都没加载成功」才报错。
            active = self._active_detectors(cfg)
            usable, failed = [], []
            for det in active:
                try:
                    await asyncio.to_thread(self._load_engine, det, cfg)
                    usable.append(det)
                except Exception as e:
                    failed.append(f"{det}: {e}")
                    print(f"批量预标注：引擎 {det} 预加载失败，已跳过（其余引擎继续）: {e}")
            if active and not usable:
                raise RuntimeError(
                    "所有检测引擎均加载失败：" + "；".join(failed)
                    + f"（device={self._resolve_device(cfg)}，可在「AI 标注模型设置」把设备改成 auto 或 cpu）"
                )
            if failed:
                bt.preload_warnings = failed
                cfg = dict(cfg)
                if cfg.get("detectors"):
                    cfg["detectors"] = usable
                else:
                    cfg["detector"] = usable[0]
            print(f"qwen: 批量开始 引擎={usable} 设备={self._resolve_device(cfg)} "
                  f"已跳过={failed or '无'}")
            if cfg.get("sam_enabled", True):
                # SAM 精修只是锦上添花：权重缺失/加载失败时降级成「只出方框」，
                # 不该让整批直接失败
                try:
                    # B-40：预加载也登记占用——加载期间批量若被取消/抛错走 finally，
                    # 不能把另一个线程正在实例化的模型置 None
                    with self._sam_in_use():
                        await asyncio.to_thread(self._load_sam, cfg)
                except Exception as e:
                    cfg = dict(cfg)
                    cfg["sam_enabled"] = False
                    print(f"批量预标注：SAM 加载失败，本批改为只出方框: {e}")
            # 模型加载完成后再次检查取消，避免加载期间点停止无效
            if bt.cancelled:
                bt.status = "cancelled"
                return

            # 续标恢复：已标注图片无需重新推理。先只读扫描标注文件（不触发模型），
            # 将已覆盖全部类别的图片计入 done —— 进度条从实际已完成数起步；
            # 主循环只处理未标完的图片，中断后重新启动即从断点续跑。
            remaining = []
            for item in items:
                if bt.cancelled:
                    bt.status = "cancelled"
                    return
                image_id = item["image_id"]
                try:
                    existing = await self.annotation_service.get_image_annotation(bt.task_id, image_id)
                    existing_boxes = existing.get("boxes") or [] if existing else []
                    existing_class_ids = {
                        b.get("class_id") for b in existing_boxes if b.get("class_id") is not None
                    }
                    if existing_class_ids.issuperset(range(len(bt.classes))):
                        bt.done += 1  # 所有类别的框都已标注（含 AI/人工）→ 计为已完成
                        continue
                except Exception:
                    pass  # 读取失败按未完成处理，交给主循环重试
                remaining.append(item)
            if bt.cancelled:
                bt.status = "cancelled"
                return

            for item in remaining:
                if bt.cancelled:
                    bt.status = "cancelled"
                    return
                image_id = item["image_id"]
                bt.current_image = image_id
                img_abs = settings.DATA_DIR / item["image_path"]

                # 单张图异常（如坏图、显存波动）只跳过该图，不中断整个批次
                try:
                    # 读取该图已有标注，按“缺失类别”增量标注，避免覆盖人工标注
                    existing = await self.annotation_service.get_image_annotation(bt.task_id, image_id)
                    existing_boxes = existing.get("boxes") or [] if existing else []
                    existing_class_ids = {b.get("class_id") for b in existing_boxes if b.get("class_id") is not None}
                    # 本次要标注的全部类别中，该图尚未标注的类别索引
                    missing_indices = [i for i in range(len(bt.classes)) if i not in existing_class_ids]
                    # 所有类别都已标注过，跳过该图
                    if not missing_indices:
                        bt.done += 1
                        continue

                    boxes = []
                    t_det = time.perf_counter()
                    if img_abs.exists():
                        # 加锁串行化推理，避免与单图标注并发访问模型
                        # B-40：登记占用，覆盖首跑+全部兜底重试；finally 收尾据此判断能否卸载
                        async with self._lock, self._sam_in_use():
                            boxes = await asyncio.to_thread(
                                self._run_auto_label_sync, img_abs, bt.classes, bt.conf, cfg, bt.prompts
                            )
                            # 兜底重试（缓解「AI 标不了导致人工补标压力大」）：
                            # 1) 检空 → 降置信度重试（提升召回，conf 0.25 → ~0.1）
                            # 2) 仍空 → 切换另一检测引擎重试（YOLO-World <-> GroundingDINO 双引擎）
                            if not boxes:
                                fallback_conf = max(0.05, round(bt.conf * 0.4, 3))
                                bt.retried += 1
                                try:
                                    boxes = await asyncio.to_thread(
                                        self._run_auto_label_sync, img_abs, bt.classes, fallback_conf, cfg, bt.prompts
                                    )
                                except Exception as e:
                                    print(f"批量预标注降阈重试失败 {image_id}: {e}")
                                if not boxes:
                                    # 换引擎兜底：只在「本次批量确认可用」的引擎里换（坏引擎
                                    # 每张图都重试只会白等一次模型加载），并且必须同时改
                                    # detectors——_active_detectors 优先读 detectors，只改
                                    # detector 字段等于没换引擎（旧实现的隐藏问题）
                                    primary = (cfg.get("detectors") or [cfg.get("detector")])[0]
                                    alt = next((d for d in usable if d != primary), None)
                                    bt.skipped_candidates.append(image_id)
                                    if alt:
                                        alt_cfg = dict(cfg)
                                        alt_cfg["detectors"] = [alt]
                                        alt_cfg["detector"] = alt
                                        try:
                                            boxes = await asyncio.to_thread(
                                                self._run_auto_label_sync, img_abs, bt.classes, fallback_conf, alt_cfg, bt.prompts
                                            )
                                            if boxes:
                                                bt.retried += 1
                                        except Exception as e:
                                            print(f"批量预标注换引擎重试失败 {image_id}: {e}")
                                # 兜底重试③：本地引擎均检空且千问启用时，交给 VLM 再试（缓解"标不了"）
                                if not boxes and cfg.get("qwen_enabled", False) and "qwen_vl" in usable:
                                    qwen_cfg = dict(cfg)
                                    qwen_cfg["detectors"] = ["qwen_vl"]
                                    qwen_cfg["detector"] = "qwen_vl"
                                    try:
                                        boxes = await asyncio.to_thread(
                                            self._run_auto_label_sync, img_abs, bt.classes, fallback_conf, qwen_cfg, bt.prompts
                                        )
                                        if boxes:
                                            bt.retried += 1
                                    except Exception as e:
                                        print(f"批量预标注千问重试失败 {image_id}: {e}")
                    bt.time_detect_ms += (time.perf_counter() - t_det) * 1000
                    # 只保留缺失类别的检测框（class_id 为全局索引，与 bt.classes 对齐）
                    missing_set = set(missing_indices)
                    new_boxes = [b for b in boxes if b["class_id"] in missing_set]
                    # L2 千问审核（设计文档 §6.2/§6.3）：每张图检测后自动二次审核，
                    # 只统计汇总（keep/modify/reject/split/漏标）供批量进度展示，结论不落盘；
                    # 失败仅计数，不影响批量主流程。
                    # 默认关（qwen_audit_batch=False）：批量里审核结论只进统计，却要多花
                    # 一倍多时间（实测 0.45s → 2.2s/图），想统计问题分布再打开。
                    if new_boxes and cfg.get("qwen_enabled", False) and cfg.get("qwen_audit_batch", False):
                        for i, b in enumerate(new_boxes):
                            b["box_id"] = i
                        t_audit = time.perf_counter()
                        try:
                            # B-71：按数据集 task 分流审核链路
                            cfg_audit = dict(cfg)
                            cfg_audit["qwen_audit_task"] = self._audit_task_type(bt.task_id)
                            audit, audit_msg = await asyncio.to_thread(
                                self.qwen_audit_detections, img_abs, new_boxes,
                                cfg.get("qwen_labels_desc"), cfg_audit, bt.classes
                            )
                            bt.time_audit_ms += (time.perf_counter() - t_audit) * 1000
                            if audit and audit.get("ok"):
                                st = audit.get("stats") or {}
                                bt.audit_checked += 1
                                bt.audit_boxes += len(new_boxes)
                                for k in ("keep", "modify", "reject", "split", "missed"):
                                    bt.audit_summary[k] = bt.audit_summary.get(k, 0) + (st.get(k) or 0)
                                # 审核结论映射回本图 AI 新增框（落盘，供"问题图片检索"；box_id 不落盘）
                                rmap = {r.get("box_id"): r for r in (audit.get("box_reviews") or [])}
                                for i, b in enumerate(new_boxes):
                                    r = rmap.get(i)
                                    if r:
                                        b["audit"] = {k: r.get(k) for k in
                                                      ("action", "kind", "reason", "tags", "suggested_class_id", "suggested_bbox", "suggested_obb", "sub_bboxes")
                                                      if r.get(k) is not None}
                            else:
                                bt.audit_errors += 1
                        except Exception as e:
                            bt.audit_errors += 1
                            print(f"批量预标注 L2 审核失败 {image_id}: {e}")
                    if new_boxes:
                        clean_existing = [
                            {"class_id": b.get("class_id"),
                             "score": b.get("score") or b.get("confidence"),
                             "source": b.get("source", "manual"),
                             # B-77：已有框的 box_id 原样带回（读取口已补齐），
                             # 否则增量预标注整体覆盖保存会让存量框 id 全部漂移
                             **({"box_id": b["box_id"]} if isinstance(b.get("box_id"), int) else {}),
                             # 已有轮廓必须带上：否则 AI 再标一次会把人工画好的分割轮廓抹掉
                             **({"polygon": b["polygon"]} if b.get("polygon") else {}),
                             # 分割目标数据里没有矩形（只存轮廓点），有才带上，避免 None 落盘
                             **({k: b[k] for k in ("x1", "y1", "x2", "y2") if b.get(k) is not None})}
                            for b in existing_boxes
                            if b.get("x1") is not None or b.get("polygon")
                        ]
                        clean_new = [
                            {"class_id": b["class_id"], "x1": b["x1"], "y1": b["y1"],
                             "x2": b["x2"], "y2": b["y2"],
                             "score": b.get("score") or b.get("confidence"),
                             "source": "ai",
                             **({"polygon": b["polygon"]} if b.get("polygon") else {}),
                             **({"audit": b["audit"]} if b.get("audit") else {})}
                            for b in new_boxes
                        ]
                        await self.annotation_service.save_annotation(bt.task_id, image_id, clean_existing + clean_new, ai_annotated=True)
                        bt.boxes_written += 1
                        bt.annotated_images.append(image_id)
                    elif not any(b.get("x1") is not None or b.get("polygon") for b in existing_boxes):
                        # AI 兜底重试后仍检空且该图无任何标注：标记为困难样本（ai_miss），
                        # 供人工重点审核（空白/难例由审核者定夺），避免被静默跳过
                        try:
                            await self.annotation_service.save_annotation(
                                bt.task_id, image_id, [], ai_annotated=True,
                                sample_type=self.annotation_service.SAMPLE_HARD,
                                sample_reason="ai_miss")
                        except Exception as e:
                            print(f"批量预标注标记困难样本失败 {image_id}: {e}")
                    bt.done += 1
                except Exception as e:
                    print(f"批量预标注跳过图片 {image_id}: {e}")
                    bt.failed_images += 1
                    bt.last_error = str(e)
                    bt.done += 1
                    continue

            processed = max(1, bt.done - (bt.total - len(remaining)))
            # 一张都没标成却报「完成」会掩盖真故障（模型加载失败、显存不足、路径错等），
            # 这种情况下把最后一条错误抛给前端，用户才知道要去查配置而不是等结果
            if bt.failed_images and bt.failed_images >= processed and not bt.boxes_written:
                raise RuntimeError(
                    f"全部 {bt.failed_images} 张图片处理失败，最后一条错误：{bt.last_error}"
                )
            bt.status = "done"
            bt.result_summary = {
                "total": bt.total,
                "annotated": bt.boxes_written,
                "avg_detect_ms": round(bt.time_detect_ms / processed),
                "avg_audit_ms": round(bt.time_audit_ms / processed),
            }
            # B-40：只追加 SAM精修 字段（既有字段一字不动，线上排障脚本在 grep 它们）。
            # SAM 未启用/加载失败时恒为 0，字段不缺席，解析口径稳定。
            print(f"qwen: 批量结束 图片={bt.total} 写入={bt.boxes_written} "
                  f"检出均值={bt.result_summary['avg_detect_ms']}ms/图 "
                  f"审核均值={bt.result_summary['avg_audit_ms']}ms/图 "
                  f"SAM精修={len(bt.sam_refined_images)}张")
        except Exception as e:
            bt.status = "error"
            bt.error = str(e)
        finally:
            # B-40：正常/异常/取消（含各提前 return）三条路径都必须归还 SAM 显存。
            # 放 finally 而非 except 尾部：cancelled 的提前 return 不经过 except。
            # 状态写回（status/result_summary/日志）都在上面完成后才走到这里，顺序不变。
            self._release_sam_after_batch()

    async def get_batch_status(self, batch_id: str) -> Optional[dict]:
        bt = self.batch_tasks.get(batch_id)
        if not bt:
            return None
        return {
            "batch_id": bt.batch_id,
            "task_id": bt.task_id,
            "status": bt.status,
            "total": bt.total,
            "done": bt.done,
            "boxes_written": bt.boxes_written,
            "annotated_images": bt.annotated_images,
            "retried": bt.retried,
            "skipped_candidates": bt.skipped_candidates,
            "current_image": bt.current_image,
            "error": bt.error,
            "last_error": getattr(bt, "last_error", None),
            "preload_warnings": bt.preload_warnings,
            "failed_images": bt.failed_images,
            "summary": bt.result_summary,
            # audit 段必须「只要跑过审核就返回」，不能用 audit_checked 当开关：
            # 模型名配错/端点不通时 checked 恒为 0，旧写法会把 errors 一起吞掉，
            # 前端只显示「1389/11255」进度而无失败数，看起来像在正常跑（实际全失败）。
            "audit": {
                "checked": bt.audit_checked,
                "boxes": bt.audit_boxes,
                "stats": bt.audit_summary,
                "errors": bt.audit_errors,
                "skipped_no_box": getattr(bt, "audit_skipped_no_box", 0),
                "last_error": getattr(bt, "audit_last_error", None),
            } if (bt.audit_checked or bt.audit_errors
                  or getattr(bt, "audit_skipped_no_box", 0)) else None,
        }

    async def stop_batch(self, batch_id: str) -> Optional[dict]:
        bt = self.batch_tasks.get(batch_id)
        if not bt:
            return None
        bt.cancelled = True
        return {"ok": True, "status": bt.status}

    # ------------------------------------------------------------------
    # 批量 L2 审核（审「已有标注」，结果写回每图 JSON，供人工分批二审）
    # ------------------------------------------------------------------
    async def batch_audit(self, task_id: str, concurrency: int = 16) -> dict:
        """启动异步批量审核：对任务内全部已标注图片并发跑千问 L2 审核并把结论写回。

        与 batch_auto_label（预标注）不同：本方法不调用检测引擎、不加 _lock 串行化
        （审核接口 audit_image 本身无锁，实测 vLLM 并发 batching 有效）。

        多人多设备并发治理（两层）：
        1) 同任务去重：该任务已有 running 的审核批次 → 直接返回那个 batch_id
           （reused=True），后点的人「围观同一批」而不是另起一批互相覆盖结论；
        2) 全局并发闸门：所有批次共享 _get_audit_gate（配置
           qwen_audit_global_concurrency，默认 16），后开批次排队而非叠加，
           防 16×N 路压垮单卡 vLLM 造成成批 90s 超时。
        每批内部仍保留 Semaphore(concurrency) 作为批内上限（默认 16，上限 32）。
        """
        task_meta = await self._load_task_meta(task_id)
        if not task_meta:
            raise ValueError("Task not found")
        # 同任务去重：只认「审核」批次（预标注批次 id 前缀不同，且 kind 未设）
        for existing in self.batch_tasks.values():
            if (existing.task_id == task_id
                    and getattr(existing, "kind", "") == "audit"
                    and existing.status == "running"
                    and not existing.cancelled):
                return {"batch_id": existing.batch_id, "total": existing.total,
                        "reused": True}
        items = task_meta.get("items", [])
        batch_id = f"audit_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        bt = BatchTask(batch_id, task_id, self._task_classes(task_id), 0.0)
        bt.kind = "audit"
        bt.total = len(items)
        self.batch_tasks[batch_id] = bt
        asyncio.create_task(self._run_audit_batch(batch_id, items, max(1, min(concurrency, 32))))
        return {"batch_id": batch_id, "total": bt.total, "reused": False}

    async def _run_audit_batch(self, batch_id: str, items: list, concurrency: int) -> None:
        bt = self.batch_tasks[batch_id]
        cfg = self._read_config()
        if not cfg.get("qwen_enabled", False):
            bt.status = "error"
            bt.error = "千问未启用：请先在「AI 标注模型设置」开启并配置 vLLM 端点"
            return
        ld = self._task_labels_desc(bt.task_id)
        if ld:
            cfg = dict(cfg)
            cfg["qwen_labels_desc"] = ld
        # B-71：按数据集 task 分流审核链路（obb 走旋转框专用一套；循环内只换 image_id）
        cfg = dict(cfg)
        cfg["qwen_audit_task"] = self._audit_task_type(bt.task_id)
        classes = bt.classes
        sem = asyncio.Semaphore(concurrency)
        # 全局闸门：跨批次/跨用户共享，上限来自配置（默认 16）。
        # 批内 sem 管「本批最多几路」，全局 gate 管「整台后端最多几路」，两层都过才送审。
        gate = self._get_audit_gate(cfg.get("qwen_audit_global_concurrency", 16))
        # 任务→数据集映射（ann 路径用），循环内只换 image_id
        tm = await self._load_task_meta(bt.task_id) or {}
        ds_id, _ver = self.annotation_service._task_to_ds(tm)

        async def _gated_audit(img_abs, dets):
            """过全局闸门后送审，并维护在途计数（峰值供测试断言上限真实生效）。"""
            async with gate:
                SAMService._audit_inflight += 1
                SAMService._audit_peak_inflight = max(
                    SAMService._audit_peak_inflight, SAMService._audit_inflight)
                try:
                    return await asyncio.to_thread(
                        self.qwen_audit_detections, img_abs, dets, ld, cfg, classes)
                finally:
                    SAMService._audit_inflight -= 1

        async def _audit_one(item):
            if bt.cancelled:
                return
            image_id = item["image_id"]
            bt.current_image = image_id
            img_abs = settings.DATA_DIR / item["image_path"]
            try:
                existing = await self.annotation_service.get_image_annotation(bt.task_id, image_id)
                boxes = (existing or {}).get("boxes") or []
                # 只审有矩形框或轮廓点的框；记录其在原 boxes 中的下标，供审核结论写回对齐
                valid_idx = [i for i, b in enumerate(boxes)
                             if b.get("x1") is not None or b.get("polygon")]
                if not valid_idx:
                    # 无框图不再跳过：一个框都没有，恰恰是「有没有漏检」最该回答的场景。
                    # 走纯查全分支（发无框原图 + 查全专用提示词），只产出 missed_targets。
                    # 结论写旁路 datasets/{ds}/audit_recall/，绝不写 annotations/ ——
                    # 否则凭空造出的标注 JSON 会让「全标完→人工通过→灌桶封板」的门槛被绕过。
                    async with sem:
                        recall_audit, rmsg = await _gated_audit(img_abs, [])
                    if not recall_audit or not recall_audit.get("ok"):
                        bt.audit_errors += 1
                        reason = (recall_audit or {}).get("error") or rmsg or "模型无有效输出"
                        bt.audit_last_error = str(reason)[:300]
                    else:
                        bt.audit_checked += 1
                        # 与「有框」路径一致：把本图查全的 stats 累加到批量统计，
                        # 否则前端批量进度里 missed 恒为 0，与旁路里实际报出的漏标对不上。
                        st = recall_audit.get("stats") or {}
                        for k in ("keep", "modify", "reject", "split", "missed"):
                            bt.audit_summary[k] = bt.audit_summary.get(k, 0) + (st.get(k) or 0)
                        self.annotation_service.save_recall_meta(
                            ds_id, image_id, {
                                "missed_targets": recall_audit.get("missed_targets") or [],
                                "scan_summary": recall_audit.get("scan_summary"),
                                "stats": st,
                                "audited_at": datetime.now().isoformat(),
                                "model": cfg.get("qwen_model"),
                                "schema": 1,
                                "recall_only": True,
                            })
                    bt.done += 1
                    return
                # 关键：qwen_audit_detections 内部按 b["x1"]/["y1"]/["x2"]/["y2"] 取坐标
                # （见本文件 L2111），必须传「保留原始字段」的框字典，不能重构成
                # {"bbox": [...]}，否则每张图都会 KeyError('x1') 被计入 failed_images。
                # B-77：送审沿用读取口补好的稳定 box_id（不再覆写为 valid_idx 序号 j）。
                # 覆写会使「模型回传 id=送审号」与「写回按稳定 id 查 rmap」错位：
                # 删框后 id 不连续时结论整体写错框。qwen_audit_detections 对已带
                # box_id 的框原样沿用（见本文件"调用方已赋值则沿用"分支），语义闭环。
                dets = []
                for orig_i in valid_idx:
                    nb = dict(boxes[orig_i])
                    if not isinstance(nb.get("box_id"), int):
                        nb["box_id"] = orig_i
                    dets.append(nb)
                async with sem:
                    audit, msg = await _gated_audit(img_abs, dets)
                if not audit or not audit.get("ok"):
                    bt.audit_errors += 1
                    # 记下失败原因（模型名不存在、端点不通、超时等）。
                    # 只记第一次之外的最新一条即可，避免上万张图拼出巨型字符串。
                    reason = (audit or {}).get("error") or msg or "模型无有效输出"
                    bt.audit_last_error = str(reason)[:300]
                    bt.done += 1
                    return
                st = audit.get("stats") or {}
                bt.audit_checked += 1
                bt.audit_boxes += len(valid_idx)
                for k in ("keep", "modify", "reject", "split", "missed"):
                    bt.audit_summary[k] = bt.audit_summary.get(k, 0) + (st.get(k) or 0)
                # 审核结论只注入 audit 字段，绝不改写框坐标，也不重新规范化标注。
                # 直接对每图 JSON 做一次原子写（与单图审核 audit_image 落盘范式一致），
                # 绕开 save_annotation 的 P1-1 边界校验：历史标注里存在 x1=-0.02
                # 这类浮点级越界框，走 save_annotation 会被整图拒绝，导致审核结论
                # 写不回并计入 failed_images（审核本身其实成功了）。
                ann_path = settings.DATASETS_DIR / ds_id / "annotations" / f"{image_id}.json"
                try:
                    ann = load_json(ann_path) or {}
                except (FileNotFoundError, OSError):
                    ann = dict(existing or {})  # 兼容集中式 legacy 标注
                ann_boxes = ann.get("boxes") or []
                # B-77：写回前给磁盘框补齐 box_id（存量 JSON 没有该字段；规则与
                # 读取口 ensure_box_ids 完全一致 → 与送审序号/回读/classify 明细同源）。
                # 只新增 box_id 键，坐标/obb/polygon/class_id 一律不动。
                ann_boxes = ensure_box_ids(ann_boxes)
                # 重跑前清掉该图所有框的旧审核结论：模型可能不再对某些框输出
                # box_reviews，若不清会残留上一轮的假 label_error / 合规 tag。
                ann_boxes = [{k: v for k, v in dict(b).items() if k != "audit"}
                             for b in ann_boxes]
                # B-77：结论按「框的稳定 box_id」写回（送审时 dets 带的就是读取口
                # 补好的 id），不再按临时序号 j 对下标——磁盘与视图下标错位时也不会写错框。
                rmap = {r.get("box_id"): r for r in (audit.get("box_reviews") or [])}
                id_to_i = {b.get("box_id"): i for i, b in enumerate(ann_boxes)
                           if isinstance(b.get("box_id"), int)}
                for j, orig_i in enumerate(valid_idx):
                    r = rmap.get(boxes[orig_i].get("box_id")) if orig_i < len(boxes) else None
                    ti = id_to_i.get(boxes[orig_i].get("box_id")) if orig_i < len(boxes) else None
                    if r is not None and ti is not None:
                        nb = dict(ann_boxes[ti])
                        nb["audit"] = {k: r.get(k) for k in
                                       ("action", "kind", "reason", "tags", "suggested_class_id", "suggested_bbox", "suggested_obb", "sub_bboxes")
                                       if r.get(k) is not None}
                        ann_boxes[ti] = nb
                ann["boxes"] = ann_boxes
                ann["audit_meta"] = {
                    "missed_targets": audit.get("missed_targets") or [],
                    "stats": st,
                    "audited_at": datetime.now().isoformat(),
                    "model": cfg.get("qwen_model"),
                    "schema": 1,
                    # 清点自检：供人工二审判断「这张图到底有没有漏」，不参与自动判定
                    "scan_summary": audit.get("scan_summary"),
                }
                # 审核写回不动框坐标、可重复生成，无需 .bak（1 万张图避免成倍备份文件）
                save_json_atomic(ann_path, ann, backup=False)
                bt.done += 1
            except Exception as e:
                print(f"批量审核跳过图片 {image_id}: {e}")
                bt.failed_images += 1
                bt.last_error = str(e)
                bt.done += 1

        try:
            # 切片并发：每批 concurrency*4 起任务，避免一次性创建上万协程占用过多线程
            chunk = max(concurrency * 4, 32)
            for i in range(0, len(items), chunk):
                if bt.cancelled:
                    break
                batch = items[i:i + chunk]
                await asyncio.gather(*[_audit_one(it) for it in batch])
            if bt.cancelled:
                bt.status = "cancelled"
            elif bt.failed_images >= bt.total and bt.total > 0:
                bt.status = "error"
                bt.error = bt.last_error or "全部图片审核失败"
            else:
                bt.status = "done"
                bt.result_summary = {
                    "checked": bt.audit_checked, "boxes": bt.audit_boxes,
                    "errors": bt.audit_errors, "stats": bt.audit_summary,
                }
        except Exception as e:
            bt.status = "error"
            bt.error = str(e)

    # ------------------------------------------------------------------
    # 审核结果分类归集（双维度：问题类型 / 建议动作，每图只归最严重一类）
    # ------------------------------------------------------------------
    async def classify_audit(self, task_id: str) -> dict:
        """扫描任务全部图片的审核结论，按问题类型 / 建议动作双维度分类归集。

        复用每图 JSON 的 box.audit（action/kind/tags/suggested_class_id）与图级
        audit_meta.missed_targets / audit_meta.duplicate。每图只归入「最严重一个类型 /
        一个动作」桶（不重叠），但返回明细 details 列出该图全部问题，便于点开复核。
        严重度：标签错误/漏标(高) > 重复图片(高，整图该删) > 粘连/框不精准(中) > 合规(中) > 无问题。
        duplicate 由 dup_service（M3 重复图扫描）写入，与千问审核相互独立：
        只被查重扫过、没被 L2 审过的图也会单独归入 duplicate 桶。
        """
        task_meta = await self._load_task_meta(task_id)
        if not task_meta:
            raise ValueError("Task not found")
        dataset_id, version = self.annotation_service._task_to_ds(task_meta)
        items = task_meta.get("items", [])
        SEV_TYPE = {"label_error": 0, "missing": 1, "duplicate": 2, "merged": 3,
                    "imprecise": 4, "compliance": 5, "clean": 6}
        SEV_ACTION = {"relabel": 0, "delete": 1, "split": 2, "add": 2,
                      "adjust": 3, "review_only": 5}

        def _scan():
            buckets_by_type = {k: [] for k in SEV_TYPE}
            buckets_by_action = {k: [] for k in SEV_ACTION}
            dist_by_type = {k: 0 for k in SEV_TYPE}
            dist_by_action = {k: 0 for k in SEV_ACTION}
            audited = 0
            for it in items:
                image_id = it.get("image_id")
                ann = self.annotation_service._load_image_ann(dataset_id, version, image_id)
                # 无框图没有标注 JSON（ann 为空），查全结论存在旁路 audit_recall/。
                # 不看旁路的话，无框漏检图会被下面的 `if not ann: continue` 直接丢掉，
                # 审核分类页永远看不到「无框图查全报出的漏标」。
                if not (ann and ann.get("boxes")):
                    recall = self.annotation_service.load_recall_meta(dataset_id, image_id)
                    if recall:
                        ann = {"boxes": [], "audit_meta": recall}
                if not ann:
                    continue
                boxes = ann.get("boxes") or []
                meta = ann.get("audit_meta") or {}
                missed = meta.get("missed_targets") or []
                types_in_img, actions_in_img, details = set(), set(), []
                # 无框查全也算「审过」：即便没报漏标也归入 clean 桶，
                # 否则 audited_images 与桶内条数对不上。
                has_audit = bool(meta.get("recall_only"))
                for b in boxes:
                    au = b.get("audit") or {}
                    if not au:
                        continue
                    has_audit = True
                    action = au.get("action")
                    kind = au.get("kind")
                    tags = au.get("tags") or []
                    if kind == "label_error":
                        t = "label_error"
                    elif kind == "merged":
                        t = "merged"
                    elif action in ("modify", "reject"):
                        t = "imprecise"
                    else:
                        t = None
                    compliance = any(str(tg).startswith("#compliance") for tg in tags)
                    if compliance and t is None:
                        t = "compliance"
                    if t:
                        types_in_img.add(t)
                        # B-77：box_id 真实透传（_load_image_ann 读取口已给存量框
                        # 补齐 id，与单图 GET 回读同源同值），不再全 null。
                        details.append({
                            "box_id": b.get("box_id"), "type": t, "action": action,
                            "kind": kind, "reason": au.get("reason"), "tags": tags,
                            "suggested_class_id": au.get("suggested_class_id"),
                        })
                    if kind == "label_error":
                        actions_in_img.add("relabel")
                    elif action == "reject":
                        actions_in_img.add("delete")
                    elif action == "modify":
                        actions_in_img.add("adjust")
                    elif kind == "merged" or action == "split":
                        actions_in_img.add("split")
                    if compliance:
                        actions_in_img.add("review_only")
                if missed:
                    types_in_img.add("missing")
                    actions_in_img.add("add")
                    for m in missed:
                        details.append({
                            "type": "missing", "action": "add",
                            "class_id": m.get("class_id"),
                            "bbox": [m.get("x1"), m.get("y1"), m.get("x2"), m.get("y2")],
                            "reason": m.get("reason"),
                        })
                # M3 重复图：dup_service 写在图级 audit_meta.duplicate，与框级审核独立
                dup = meta.get("duplicate") or {}
                dup_in_img = bool(dup and (dup.get("group_size") or 0) >= 2)
                if dup_in_img:
                    types_in_img.add("duplicate")
                    actions_in_img.add("review_only")
                    for s in (dup.get("similar") or []):
                        details.append({
                            "type": "duplicate", "action": "review_only",
                            "group_id": dup.get("group_id"),
                            "similar_image_id": s.get("image_id"),
                            "distance": s.get("distance"),
                            "exact": s.get("exact"),
                            "reason": "与图片 %s 互为重复组（组内 %s 张）" % (
                                s.get("image_id"), dup.get("group_size")),
                        })
                if has_audit or missed or dup_in_img:
                    audited += 1
                if not types_in_img:
                    # 有审核标记但全 keep 无漏标无 tag → 无问题；完全没审过则跳过不计
                    if has_audit:
                        types_in_img.add("clean")
                        actions_in_img.add("review_only")
                    else:
                        continue
                primary_type = min(types_in_img, key=lambda x: SEV_TYPE[x])
                primary_action = (min(actions_in_img, key=lambda x: SEV_ACTION[x])
                                 if actions_in_img else "review_only")
                summary = {
                    "image_id": image_id,
                    "image_path": it.get("image_path"),
                    "width": it.get("width"), "height": it.get("height"),
                    "primary_type": primary_type, "primary_action": primary_action,
                    "types": sorted(types_in_img, key=lambda x: SEV_TYPE[x]),
                    "actions": sorted(actions_in_img, key=lambda x: SEV_ACTION[x]),
                    "details": details,
                    "audited_at": meta.get("audited_at"),
                }
                buckets_by_type[primary_type].append(summary)
                buckets_by_action[primary_action].append(summary)
                dist_by_type[primary_type] += 1
                dist_by_action[primary_action] += 1
            return {
                "task_id": task_id,
                "total_images": len(items),
                "audited_images": audited,
                "dist_by_type": dict(dist_by_type),
                "dist_by_action": dict(dist_by_action),
                "buckets_by_type": buckets_by_type,
                "buckets_by_action": buckets_by_action,
            }

        return await asyncio.to_thread(_scan)

    # ------------------------------------------------------------------
    # 内部辅助
    # ------------------------------------------------------------------
    async def _load_task_meta(self, task_id: str) -> Optional[dict]:
        task_file = settings.ANNOTATIONS_DIR / task_id / "task.json"
        if not task_file.exists():
            return None
        return await asyncio.to_thread(load_json, task_file)

    async def _get_item(self, task_id: str, image_id: str) -> Optional[dict]:
        meta = await self._load_task_meta(task_id)
        if not meta:
            return None
        for item in meta.get("items", []):
            if item["image_id"] == image_id:
                return item
        return None