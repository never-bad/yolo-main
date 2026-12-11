import json
import os
import re
import random
import subprocess
import signal
import shutil
import asyncio
import tempfile
import zipfile
import time
import yaml
from pathlib import Path
from datetime import datetime
import psutil
from src.core.lifecycle import record_error, record_heartbeat
from src.core.settings import settings
from src.db import shadow
from src.utils.fs_tree import build_tree
from src.utils.json_io import load_json, save_json_atomic
from src.yolo.gatekeeper import infer_business, _normalize_classes
from src.yolo.train_script import ensure_local_base_weights, parse_architecture
from src.services.device_manager import get_gpu_utilization, get_available_gpus
from src.services.dataset_service import (
    STAGE_TRAINING, STAGE_COMPLETED,
    TRAIN_STATUS_COMPLETED,
    TRAINABLE_STAGES, _ensure_stage_fields,
)


def _delete_file(path: Path):
    """同步删除文件"""
    if path.exists():
        path.unlink()


def resolve_registry_weights(meta: dict, registry_dir: Path) -> Path | None:
    """解析模型权重路径：绝对路径失效时按 model_id 在仓库内重定位。

    model.json 的 weights_path 记录的是模型生成机器的绝对路径；换机器/容器部署后
    该路径失效，但权重本身仍随仓库迁移在 registry/<model_id>/weights/ 下（best.pt 优先）。
    """
    weights_path = meta.get("weights_path")
    if weights_path and os.path.exists(weights_path):
        return Path(weights_path)
    model_id = meta.get("model_id")
    if model_id:
        wdir = registry_dir / model_id / "weights"
        if wdir.exists():
            best = wdir / "best.pt"
            if best.exists():
                return best
            for wf in wdir.glob("*.pt"):
                return wf
        for cand in registry_dir.glob(f"{model_id}/**/best.pt"):
            return cand
    return Path(weights_path) if weights_path else None


def _delete_directory(path: Path):
    """同步删除目录"""
    if path.exists():
        shutil.rmtree(path)


def _norm_class_name(name) -> str:
    """类别名归一化（小写 + 去空白），用于与模型标签字典 english_code 匹配"""
    return re.sub(r"\s+", "", str(name or "")).strip().lower()


def _names_list(names) -> list:
    """将 data.yaml 的 names（list / dict）归一化为按类 ID 排序的类别名列表"""
    if isinstance(names, dict):
        return [str(names[k]) for k in sorted(names)]
    if isinstance(names, list):
        return [str(n) for n in names]
    return []


def _link_or_copy(src: Path, dst: Path):
    """优先硬链接（零拷贝），失败（跨卷/无权限）回退普通复制"""
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


class LabelFilterError(ValueError):
    """阶段0.3 标签过滤失败（如数据集与微调模型类别零交集）→ 应中断创建任务而非回退原数据"""


class _RecoveredProcess:
    """后端重启后，为仍在运行的孤儿训练进程提供的轻量句柄适配器"""
    def __init__(self, pid: int):
        self.pid = pid
        self._proc = psutil.Process(pid)

    def poll(self):
        # psutil.Process 没有 poll()（那是 subprocess.Popen 的 API），
        # 旧实现会在后端重启接管训练进程后抛 AttributeError，进而打挂 /train/jobs。
        try:
            if self._proc.is_running() and self._proc.status() != psutil.STATUS_ZOMBIE:
                return None
            return 0
        except psutil.NoSuchProcess:
            return 0

    def wait(self, timeout=None):
        try:
            self._proc.wait(timeout=timeout)
        except psutil.NoSuchProcess:
            return

    def send_signal(self, sig):
        try:
            self._proc.send_signal(sig)
        except psutil.NoSuchProcess:
            pass

    def kill(self):
        try:
            self._proc.kill()
        except psutil.NoSuchProcess:
            pass


class TrainService:
    def __init__(self):
        self.jobs_dir = settings.JOBS_DIR
        self.datasets_dir = settings.DATASETS_DIR
        self.registry_dir = settings.REGISTRY_DIR
        self.running_processes = {}
        # P6 GPU 熔断（2.3）：任务 → GPU 索引；任务 → 首次低利用率时间戳
        self._job_gpu_index = {}
        self._gpu_low_since = {}
        # B-16：训练进程自报的 GPU 指纹（torch 视角 ↔ nvidia-smi 视角映射）
        self._gpu_fingerprint = {}

    @staticmethod
    def _count_images(path: Path) -> int:
        """统计目录下图片数量（jpg/jpeg/png/bmp/webp）"""
        if not path.exists():
            return 0
        exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        return sum(
            1 for f in path.rglob("*") if f.is_file() and f.suffix.lower() in exts
        )

    @staticmethod
    def _default_batch() -> int:
        """统一默认批次大小 32（避免 -1 自动校准在容器内触发 [Errno 22]，按默认 32 稳定训练）"""
        return 32

    # ---- 黄金参数模板（2.2，训练模块规范 §3.1）----
    # 各 scale 预训练权重近似体积（MB），用于 Batch 公式的"Model_Size"
    GOLDEN_ARCH_MB = {
        "n": 6.2, "s": 22.5, "m": 49.7, "l": 83.7, "x": 131.0,
        "t": 8.0, "b": 25.0, "c": 42.0, "e": 75.0,
    }
    GOLDEN_MODEL_GB_DEFAULT = 0.05   # 无法识别 scale 时的兜底模型体积
    GOLDEN_BASE_LR = 0.01            # 线性缩放基准学习率
    GOLDEN_BATCH_MIN, GOLDEN_BATCH_MAX = 4, 128
    # g5 GPU 熔断：OOM 恢复建议（写入任务失败元数据，前端"失败原因"弹窗展示可操作步骤）
    OOM_RECOVERY_HINT = (
        "训练因显存不足（OOM）被系统熔断停止。建议在「重新训练」前降低批次大小"
        "（如 32 → 16/8）、图片尺寸（如 640 → 512），或改选更小的预训练模型，"
        "避免再次占满显存。"
    )

    @staticmethod
    def _golden_params(vram_gb: float, model_name: str, image_count: int) -> dict:
        """黄金参数公式计算（训练模块规范 §3.1）：
          - Batch = (GPU_Mem - 2GB) / (Model_Size * 1.5)，向下取 2 的幂（钳制 [4,128]）
          - LR = Base_LR * (Batch / 64)（线性缩放）
          - Epochs = Max(300, 500000 / Total_Images)（防小数据过拟合，钳制 [10,1000]）
        返回 {batch, lr0, epochs, model_gb, formulas, tiers}：
          tiers = 三层分档（基准/白银/黄金）——黄金档即公式最优值，
          白银/基准档按 2 的幂逐级收缩 Batch 并线性缩放 LR、按档位调整 Epochs，
          供前端 L2 面板"分档展示与一键选择"。
        """
        import re as _re
        fname = (model_name or "").strip().split("/")[-1].replace(".pt", "").lower()
        m = _re.search(r"([nsmlxcbe])$", fname)
        scale = m.group(1) if m else ""
        model_mb = TrainService.GOLDEN_ARCH_MB.get(scale, 0.0)
        model_gb = (model_mb / 1024.0) if model_mb else TrainService.GOLDEN_MODEL_GB_DEFAULT

        if vram_gb > 2:
            raw_batch = (vram_gb - 2.0) / (model_gb * 1.5)
            # 向下取 2 的幂：如 raw=24.7 → 16；raw=33.5 → 32
            pow2 = 1 << (max(1, int(raw_batch)).bit_length() - 1)
            golden_batch = max(TrainService.GOLDEN_BATCH_MIN,
                               min(TrainService.GOLDEN_BATCH_MAX, pow2))
        else:
            golden_batch = TrainService.GOLDEN_BATCH_MIN
        golden_lr = round(TrainService.GOLDEN_BASE_LR * (golden_batch / 64.0), 5)
        n = max(image_count, 1)
        golden_epochs = max(10, min(1000, max(300, round(500000 / n))))

        def _pow2_down(val: int) -> int:
            """向下取 2 的幂（钳制 [4,128]）"""
            v = max(1, val)
            return max(TrainService.GOLDEN_BATCH_MIN,
                       min(TrainService.GOLDEN_BATCH_MAX, 1 << (v.bit_length() - 1)))

        # 三层分档：golden = 公式最优；silver = Batch 收缩一档（显存/机时均衡）；
        # baseline = 再收缩一档（稳健兜底，小 Batch 补足 Epochs）
        silver_batch = max(TrainService.GOLDEN_BATCH_MIN, _pow2_down(golden_batch // 2))
        baseline_batch = max(TrainService.GOLDEN_BATCH_MIN, _pow2_down(silver_batch // 2))
        silver_lr = round(TrainService.GOLDEN_BASE_LR * (silver_batch / 64.0), 5)
        baseline_lr = round(TrainService.GOLDEN_BASE_LR * (baseline_batch / 64.0), 5)
        baseline_epochs = max(30, min(1000, round(golden_epochs * 1.5)))  # 小 Batch 需更多轮收敛

        tiers = {
            "baseline": {
                "key": "baseline", "label": "基准（稳定优先）",
                "desc": "Batch 收缩 + 轮数补足，稳健兜底，适合数据噪声大/新手",
                "batch": baseline_batch, "lr0": baseline_lr, "epochs": baseline_epochs,
            },
            "silver": {
                "key": "silver", "label": "白银（均衡）",
                "desc": "Batch/LR 相对黄金收缩一档，显存与机时均衡的常规选择",
                "batch": silver_batch, "lr0": silver_lr, "epochs": golden_epochs,
            },
            "golden": {
                "key": "golden", "label": "黄金（效率最优）",
                "desc": "§3.1 公式最优：理论 Batch 上限 + 线性 LR，适合显存充裕",
                "batch": golden_batch, "lr0": golden_lr, "epochs": golden_epochs,
            },
        }
        return {
            "batch": golden_batch,
            "lr0": golden_lr,
            "epochs": golden_epochs,
            "model_gb": round(model_gb, 4),
            "scale": scale,
            "formulas": {
                "batch": f"Batch = (GPU_Mem({vram_gb:.1f}GB) - 2) / (Model({model_gb * 1024:.1f}MB 权重)×1.5) → 取 2 的幂 = {golden_batch}",
                "lr": f"LR = Base_LR(0.01) × (Batch({golden_batch}) / 64) = {golden_lr}",
                "epochs": f"Epochs = Max(300, 500000 / {n} 图) = {golden_epochs}",
            },
            "tiers": tiers,
        }

    @staticmethod
    def _classify_suggest_epochs(image_count: int, cuda_ok: bool) -> int:
        """L2c：分类微调轮数公式（数据量反比，钳制 [10,100]）。

        GPU：n<300 → 100；300≤n<1200 → 60；1200≤n<3000 → 40；n≥3000 → 20。
        CPU：以上各档减半（50/30/20/10），无 GPU 训练慢，控制在可接受机时。
        n 读不到（=0）→ GPU 50 / CPU 20。patience=50 早停兜底过拟合。
        与检测黄金公式（Max(300, 500000/n)，上限 1000）完全不同：分类头收敛快，
        10~100 轮是分类微调常规区间（K14 §3.3）。
        """
        n = image_count
        if n <= 0:
            tiers = (50, 20)
        elif n < 300:
            tiers = (100, 50)
        elif n < 1200:
            tiers = (60, 30)
        elif n < 3000:
            tiers = (40, 20)
        else:
            tiers = (20, 10)
        ep = tiers[0] if cuda_ok else tiers[1]
        return max(10, min(100, ep))

    async def suggest_params(self, dataset_id: str, version: str = "v1",
                             base_model_id: str = None, model_name: str = None) -> dict:
        """根据当前硬件（GPU显存）与数据集规模，自动推荐训练参数。

        推荐范围：epochs / imgsz / batch（基础）+ lr0 / optimizer / weight_decay / patience（高级）。
        - 新手可直接使用推荐值；专家可在此基础上手动微调。
        - 微调模式（base_model_id）会自动降低学习率、缩短早停轮数。
        - L2c：数据集 task=classify 时走分类分支（imgsz=224、epochs≤100、
          不套检测黄金公式）；detect/segment/obb 逐字段与改前一致。
        """
        # ---------- 1. 硬件信息 ----------
        device_info = {"type": "cpu", "name": "CPU", "vram_gb": 0}
        cuda_ok = False
        try:
            import torch
            if torch.cuda.is_available():
                cuda_ok = True
                props = torch.cuda.get_device_properties(0)
                vram_gb = round(props.total_memory / (1024 ** 3), 1)
                device_info = {
                    "type": "cuda",
                    "name": torch.cuda.get_device_name(0),
                    "vram_gb": vram_gb,
                }
        except Exception:
            cuda_ok = False

        # ---------- 2. 数据集统计 ----------
        # L2c：任务类型判据与训练链同源（meta.json task 优先、data.yaml 兜底、缺省 detect）
        from src.services.annotation_service import dataset_task
        ds_task = await asyncio.to_thread(dataset_task, self.datasets_dir / dataset_id)
        is_classify = ds_task == "classify"
        image_count = 0
        class_count = 0
        yaml_path = self._resolve_dataset_yaml(dataset_id, version)
        if yaml_path.exists():
            try:
                data_cfg = await asyncio.to_thread(self._load_yaml, yaml_path)
                names = data_cfg.get("names", {})
                class_count = len(names) if isinstance(names, (list, dict)) else 0
                base = yaml_path.parent
                # 统计 train/val 图片数
                for split_key in ("train", "val"):
                    rel = data_cfg.get(split_key)
                    if not rel:
                        continue
                    p = Path(rel)
                    if not p.is_absolute():
                        p = base / p
                    image_count += await asyncio.to_thread(self._count_images, p)
            except Exception:
                pass

        # ---------- 3. 推荐规则 ----------
        # 批次大小默认 32（大显存机型直接可用；小显存可手动调小）
        if cuda_ok:
            batch, imgsz = 32, 640
        else:
            batch, imgsz = 32, 512

        if is_classify:
            # L2c 分类分支：imgsz=224（分类官方默认，RandomResizedCrop 尺寸；
            # 512/640 是检测假设，算力约 5 倍且小数据易过拟合细节噪声）。
            # epochs 按数据量在 [10,100] 收敛（公式见 _classify_suggest_epochs）；
            # batch/lr0/optimizer 等沿用下方通用逻辑。
            imgsz = 224
            epochs = self._classify_suggest_epochs(image_count, cuda_ok)
        # 训练轮数随数据量反比：数据少多轮、数据多少轮；
        # CPU 环境自动调低轮数（无 GPU 时训练慢，200 轮耗时不可接受），有 GPU 才给足轮数
        elif image_count > 0:
            if cuda_ok:
                if image_count < 300:
                    epochs = 200
                elif image_count < 1200:
                    epochs = 120
                elif image_count < 3000:
                    epochs = 80
                else:
                    epochs = 50
            else:
                if image_count < 300:
                    epochs = 30
                elif image_count < 1200:
                    epochs = 20
                else:
                    epochs = 10
        else:
            epochs = 100 if cuda_ok else 20

        # 高级参数默认值（YOLO 推荐起点）
        lr0 = 0.01
        optimizer = "auto"
        weight_decay = 0.0005
        patience = 50

        # 黄金参数（2.2，训练模块规范 §3.1）：GPU 环境按公式计算，
        # 覆盖批次/学习率/轮数推荐（CPU 不套公式——300 轮在 CPU 上不可用）
        # L2c：classify 不套检测黄金公式（Batch 系数按检测@640 标定、
        # Epochs=Max(300,500000/n) 对分类严重过量），golden 保持 None，
        # batch=32/lr0=0.01 走通用起点；前端资源预估锚点仍是检测口径，
        # 在 reason 文案里标注（响应字段集合不变，不新增口径字段）。
        golden = None
        if cuda_ok and not is_classify:
            golden = self._golden_params(
                device_info["vram_gb"],
                model_name or "yolov8n.pt",
                image_count,
            )
            batch = golden["batch"]
            lr0 = golden["lr0"]
            epochs = golden["epochs"]

        mode = "全新训练"
        if base_model_id:
            # 微调模式：更小的学习率 → 更稳；早停更早避免过拟合；轮数减半（黄金公式轮数/2）
            mode = "基于已有模型微调"
            if golden:
                lr0 = round(max(0.0005, golden["lr0"] / 10), 6)  # 微调 lr 再降一档，保护已有权重
            else:
                lr0 = 0.001
            optimizer = "AdamW"
            patience = max(20, patience // 2)
            # L2c：classify 微调下限 10（检测下限 30 是检测口径）；上限仍 ≤100
            epochs = max(10 if is_classify else 30, epochs // 2)

        params = {
            "epochs": epochs,
            "imgsz": imgsz,
            "batch": batch,
            "lr0": lr0,
            "optimizer": optimizer,
            "weight_decay": weight_decay,
            "patience": patience,
            # 数据加载进程数推荐：容器 shm 已给 24G，多进程可行；
            # 图少时进程多了反而调度开销占主导，所以按规模给档。
            "workers": self._suggest_workers(image_count),
        }

        # ---------- 4. 说明文案（L2 展示黄金公式推导） ----------
        cpu_hint = "；当前为 CPU 环境，已自动调低训练轮数以节省时间" if not cuda_ok else ""
        golden_hint = ""
        if golden:
            _f = golden["formulas"]
            golden_hint = (
                f"；【黄金参数 L2 推荐】{_f['batch']}；{_f['lr']}；{_f['epochs']}"
            )
        if is_classify:
            # L2c：分类口径标注（不加响应字段，写进既有 reason 文案）。
            # 前端资源预估的显存/耗时锚点按检测@640 标定，对分类仅供参考。
            golden_hint += (
                "；【分类任务】imgsz=224 为分类惯例尺寸，epochs 按数据量收敛在 10~100"
                "（不套检测黄金公式）；显存/耗时预估锚点为检测口径，仅供参考"
            )
        reason = (
            f"检测到 {device_info['name']}"
            f"（{'CUDA 显存 ' + str(device_info['vram_gb']) + 'GB' if cuda_ok else 'CPU'}），"
            f"数据集约 {image_count} 张图 / {class_count} 类，"
            f"已按{mode}场景推荐参数（可手动修改）{cpu_hint}{golden_hint}。"
        )
        # 把 workers 推荐的依据写清楚：数字不是拍出来的，是「数据规模 + 可用核数」算的
        try:
            _aff = (len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity")
                    else (os.cpu_count() or 0))
        except Exception:
            _aff = os.cpu_count() or 0
        if _aff:
            reason += (f" 数据加载进程推荐 {params['workers']}"
                       f"（本机可用 {_aff} 核，最多取一半且不超过 8；"
                       f"这是共享服务器，实际收益随他人负载变化）。")

        return {
            "device": device_info,
            "dataset": {"image_count": image_count, "class_count": class_count},
            "mode": mode,
            "params": params,
            "golden": golden,   # 2.2：黄金参数公式（L2 只读展示；CPU/不可用为 None）
            "level": "L2",
            "reason": reason,
        }

    @staticmethod
    def _suggest_workers(image_count: int) -> int:
        """按数据集规模 + 本机真实可用 CPU 核数推荐数据加载进程数。

        依据：单进程时 GPU 会在每个 batch 后等 CPU 解码图片，
        实测 1.3 万张 / batch 12 的场景下每迭代 0.94 秒（正常应在 0.1 秒级）。
        进程数不是越多越好 —— 图少时调度与进程间通信开销会反超收益，
        且每个进程都要占一份内存，所以按规模分档，再用可用核数封顶。

        核数取 os.sched_getaffinity(0)（容器 cpuset 限制下比 os.cpu_count()
        更准，后者会报宿主总核数）；Windows 无此接口时退回 cpu_count。
        """
        try:
            n = int(image_count or 0)
        except Exception:
            n = 0
        if n < 500:
            target = 2
        elif n < 3000:
            target = 4
        elif n < 10000:
            target = 6
        else:
            target = 8

        # 用真实可用核数封顶：给数据加载留出余量（不要吃满，否则
        # 训练主进程与同机其他人的任务都会被拖慢）
        try:
            aff = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 0)
        except Exception:
            aff = os.cpu_count() or 0
        if aff > 0:
            # 最多用一半可用核，且至少留 1 核给主进程
            cap = max(1, min(8, aff // 2))
            target = min(target, cap)
        return target

    def _resolve_dataset_yaml(self, dataset_id: str, version: str = "v1") -> Path:
        """定位数据集训练用 data.yaml：
        封板后直接输出到 dataset_dir/data.yaml（标准 YOLO 格式）"""
        ds_dir = self.datasets_dir / dataset_id
        return ds_dir / "data.yaml"

    @staticmethod
    def _heal_dataset_yaml(yaml_path: Path) -> None:
        """B-09 存量自愈：旧封板 yaml 的 path 键可能指向已改名/删除/迁移的源目录，
        导致 ultralytics 按 stale path 解析 train/val 报 images not found。
        若 path 不存在且 yaml 同级的 images/train 存在，删除 path 键
        （ultralytics 缺 path 时自动回退到 yaml 所在目录），并回写文件。"""
        try:
            with open(yaml_path, "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f)
            if not isinstance(cfg, dict) or "path" not in cfg:
                return
            p = Path(str(cfg.get("path")))
            if p.exists():
                return
            if not (yaml_path.parent / "images" / "train").is_dir():
                return  # 删了 path 也救不活，保留原样让报错可见
            cfg.pop("path")
            with open(yaml_path, "w", encoding="utf-8") as f:
                yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)
            print(f"[heal_dataset_yaml] {yaml_path} 的 stale path 已移除: {p}")
        except Exception as e:
            print(f"[heal_dataset_yaml] {yaml_path} 自愈失败（跳过）: {e}")

    def _load_yaml(self, path: Path) -> dict:
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)

    async def infer_dataset_business(self, dataset_id: str, version: str = "v1") -> dict:
        """根据数据集类别名（data.yaml names）自动推断业务/算法类型。

        供前端选中数据集后自动分配业务场景使用；识别不出返回 general（通用）。
        """
        yaml_path = self._resolve_dataset_yaml(dataset_id, version)
        if not await asyncio.to_thread(lambda: yaml_path.exists()):
            return {"business": "general", "names": [], "error": "data.yaml 不存在"}
        try:
            data_cfg = await asyncio.to_thread(self._load_yaml, yaml_path)
        except Exception as e:
            return {"business": "general", "names": [], "error": str(e)}
        names = data_cfg.get("names", [])
        business = infer_business(names)
        return {
            "business": business,
            "names": _normalize_classes(names),
            "dataset_id": dataset_id,
            "version": version,
        }

    async def list_gpus(self) -> dict:
        """列出当前服务器的可用 GPU（训练节点），含显存总量/已用/剩余"""
        result = {"cuda_available": False, "gpus": []}
        try:
            import torch
            if not torch.cuda.is_available():
                return result
            result["cuda_available"] = True
            for i in range(torch.cuda.device_count()):
                free_b, total_b = torch.cuda.mem_get_info(i)
                used_b = max(0, total_b - free_b)
                g = {
                    "index": i,
                    "name": torch.cuda.get_device_name(i),
                    "total_gb": round(total_b / (1024 ** 3), 1),
                    "used_gb": round(used_b / (1024 ** 3), 1),
                    "free_gb": round(free_b / (1024 ** 3), 1),
                }
                result["gpus"].append(g)
        except Exception as e:
            print(f"[list_gpus] 检测 GPU 失败: {e}")
        return result

    async def prepare_base_weights(self, model_name: str) -> dict:
        """训练前确认/预下载预训练权重到本地 models/custom（镜像加速缓存），
        避免训练启动时 ultralytics 联网下载导致的长时间空窗。

        status:
          - ready:    本地已就绪（缓存命中或本次镜像下载完成）
          - fallback: 本地与镜像均不可用，将交由 ultralytics 内置下载兜底
        """
        try:
            path = await asyncio.to_thread(ensure_local_base_weights, model_name)
            return {"status": "ready" if os.path.exists(path) else "fallback", "path": path}
        except Exception as e:
            print(f"[prepare-weights] 权重准备失败: {e}")
            return {"status": "fallback", "path": model_name, "error": str(e)}
    
    @staticmethod
    def _parse_version(ver) -> float:
        """解析 'v1.0' 形式的版本号为数值，无法解析返回 None（None 不可比）"""
        if not ver or not str(ver).startswith("v"):
            return None
        try:
            return float(str(ver)[1:])
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _model_architecture(meta: dict, fallback_name: str) -> dict:
        """读取模型元数据的 architecture 三字段（M11 标准字段），缺失时从文件名兜底解析。

        仅当兜底名称可识别为 YOLO 命名（含 yolo 前缀，如 yolov5s/yolo11n）时才返回，
        避免旧模型（M11 之前，无 architecture 字段）被解析出垃圾架构名 → 2.4 迁移误触发。
        不可识别时返回空架构（调用方据此跳过跨代检测，按普通微调处理）。
        返回 {"architecture_family", "architecture_name", "model_scale"}。
        """
        meta = meta or {}
        arch = meta.get("architecture_name") or ""
        if arch:
            return {
                "architecture_family": meta.get("architecture_family") or "ultralytics",
                "architecture_name": arch,
                "model_scale": meta.get("model_scale") or "",
            }
        fallback = parse_architecture(fallback_name)
        if str(fallback.get("architecture_name", "")).lower().startswith("yolo"):
            return fallback
        # 无法识别架构 → 空架构（跨代检测跳过，保持普通微调语义）
        return {"architecture_family": "", "architecture_name": "", "model_scale": ""}

    def _pick_baseline(self, business: str, library_root_id: str = None):
        """模型守门员：自动选择"上一代生产模型"作为对比基准。

        优先取同算法库（library_root_id 相同）内 status=production_ready 且 version 最高者；
        库内无则退回同 business 全局最高版本（仅当 business 为真实业务，非通用兜底 "general"/空）；
        任何情况下都返回 (weights_path, model_id)；无可用生产模型（首版）返回 (None, None)，
        此时由 gatekeeper 判定 first_version 直接晋升。

        为什么加库约束 + 通用 business 不退回全局：此前只按 business 全局扫描，导致同属
        "general" 的无关算法库旧生产模型（如 9 月 call_phone 的 v1.3）被当成"上一代"，
        既污染血缘展示，又让守门员拿不同类别的数据做无意义对比。
        """
        if not self.registry_dir.exists():
            return None, None
        best_in_lib = best_global = None  # (score, path, id)
        for meta_file in self.registry_dir.glob("*/model.json"):
            try:
                meta = load_json(meta_file)
            except Exception:
                continue
            if meta.get("business") != business or meta.get("status") != "production_ready":
                continue
            score = self._parse_version(meta.get("version"))
            if score is None:
                continue
            w = resolve_registry_weights(meta, self.registry_dir)
            if not w or not w.exists():
                continue
            rec = (score, str(w), meta.get("model_id"))
            meta_lib = meta.get("library_root_id") or meta.get("model_id")
            if library_root_id and meta_lib == library_root_id:
                if best_in_lib is None or score > best_in_lib[0]:
                    best_in_lib = rec
            else:
                # 全局候选：仅在 business 为真实业务（非通用兜底 "general"/空）时采纳，
                # 避免通用 business 下把无关算法库的旧生产模型误当成"上一代"
                if business and business != "general":
                    if best_global is None or score > best_global[0]:
                        best_global = rec
        # 库内优先；库内无且 business 为真实业务时退回全局；否则（库内无 / 通用 business）视为首版
        chosen = best_in_lib or best_global
        if chosen is None:
            return None, None
        return chosen[1], chosen[2]

    def _baseline_by_id(self, model_id: str):
        """按 model_id 取回原守门员基准的权重路径（续训沿用原口径用）。

        与 _pick_baseline 不同：不重新挑选、也不检查 status。续训是同一个任务的延续，
        对比基准必须固定为建任务时定下的那一版；即使该模型后来退役/换代，
        仍应作为本任务的对比对象，否则前后两次判定不可比。
        """
        if not model_id or not self.registry_dir.exists():
            return None, None
        meta_file = self.registry_dir / model_id / "model.json"
        if not meta_file.exists():
            return None, None
        try:
            meta = load_json(meta_file)
        except Exception:
            return None, None
        w = resolve_registry_weights(meta, self.registry_dir)
        if not w or not w.exists():
            return None, None
        return str(w), meta.get("model_id") or model_id

    def _apply_label_filter(self, job_id: str, data_yaml: Path, base_model_id: str,
                            out_subdir: str = "filtered_data"):
        """阶段0.3：按基础模型的标签字典过滤数据集类别并生成训练副本（同步，线程内调用）。

        微调时仅训练模型标签字典（labels_dict.json）定义的类别：
          - 数据集里模型字典之外的类别 → 剔除对应标注；
          - 类别顺序与模型字典不一致 → 按模型字典顺序重映射 class id。
        图片经硬链接复用（零拷贝），labels 现场过滤重映射，不污染原始标注。

        返回 (实际使用的 data.yaml 路径, 过滤信息 dict)；无需过滤时直接返回原 yaml。
        """
        model_dir = self.registry_dir / base_model_id
        dict_file = model_dir / "labels_dict.json"
        if not dict_file.exists():
            return data_yaml, None

        try:
            dic = load_json(dict_file)
        except Exception:
            return data_yaml, None

        model_labels = sorted(dic.get("labels") or [], key=lambda x: int(x.get("index", 0)))
        code_to_original = {}
        for l in model_labels:
            ec = (l.get("english_code") or "").strip()
            if ec:
                code_to_original[_norm_class_name(ec)] = ec
        model_codes = list(code_to_original.keys())
        if not model_codes:
            return data_yaml, None

        data_cfg = self._load_yaml(data_yaml)
        names = _names_list(data_cfg.get("names", []))
        if not names:
            return data_yaml, None

        # 计算 old_id -> new_id（new_id 按模型字典顺序；模型字典外的类别被剔除）
        kept_codes = []       # 保留类别（归一化 key，按模型字典顺序）
        dropped = []          # 数据集有、模型字典没有 → 剔除
        mapping = {}          # old_id -> new_id
        kept_index = {}
        for i, n in enumerate(names):
            key = _norm_class_name(n)
            if key in model_codes:
                if key not in kept_index:
                    kept_index[key] = len(kept_codes)
                    kept_codes.append(key)
                mapping[str(i)] = str(kept_index[key])
            else:
                dropped.append(n)

        identity = all(int(k) == int(v) for k, v in mapping.items())
        new_names = [code_to_original[k] for k in kept_codes]  # 新类别名（英文原文）
        info = {
            "filtered": bool(dropped) or not identity,
            "model_id": base_model_id,
            "model_code": dic.get("model_code"),
            "dataset_classes": names,
            "kept": new_names,
            "dropped": dropped,
            "mapping": mapping,
        }
        if not info["filtered"]:
            # 数据集类别与模型字典一致（或为其同序子集）→ 直接用原 data.yaml
            return data_yaml, info
        if not kept_codes:
            # 数据集与模型标签字典零交集 → 训练毫无意义，阻止创建任务
            raise LabelFilterError(
                f"数据集类别与微调模型标签字典无交集（数据集: {names}，模型 labels_dict: {new_names or '空'}），"
                f"无法按模型类别训练。请选择类别匹配的数据集或更换微调模型。"
            )

        # ------- 生成过滤副本：图片硬链接 + labels 重映射 -------
        version_dir = data_yaml.parent
        img_src = version_dir / "images"
        lbl_src = version_dir / "labels"
        filtered_dir = self.jobs_dir / job_id / out_subdir
        if filtered_dir.exists():
            _delete_directory(filtered_dir)
        filtered_dir.mkdir(parents=True, exist_ok=True)

        if img_src.exists():
            shutil.copytree(img_src, filtered_dir / "images", copy_function=_link_or_copy)

        if lbl_src.exists():
            filter_log = {
                "mapping": mapping,
                "dropped": dropped,
                "converted_txt": 0,
                "dropped_rows": 0,
            }
            lbl_dst = filtered_dir / "labels"
            for txt in lbl_src.rglob("*.txt"):
                rel = txt.relative_to(lbl_src)
                dst = lbl_dst / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                new_lines = []
                with open(txt, "r", encoding="utf-8", errors="ignore") as f:
                    for line in f:
                        parts = line.split()
                        if not parts:
                            continue
                        if len(parts) < 5:
                            continue  # 非法行直接丢弃
                        new_id = mapping.get(parts[0])
                        if new_id is None:
                            filter_log["dropped_rows"] += 1
                            continue  # 模型字典外类别 → 丢弃该标注
                        parts[0] = new_id
                        # 整行原样保留（只换类别号）：截断到前 5 列会把分割顶点丢掉，
                        # 分割数据集被静默降级成检测框
                        new_lines.append(" ".join(parts) + "\n")
                with open(dst, "w", encoding="utf-8") as f:
                    f.writelines(new_lines)
                filter_log["converted_txt"] += 1
            save_json_atomic(filtered_dir / "filter.json", filter_log)

        new_yaml = {
            "path": str(filtered_dir.absolute()),
            "train": data_cfg.get("train", "images/train"),
            "val": data_cfg.get("val", "images"),
            "nc": len(new_names),
            "names": new_names,
        }
        if data_cfg.get("test"):
            new_yaml["test"] = data_cfg["test"]
        with open(filtered_dir / "data.yaml", "w", encoding="utf-8") as f:
            yaml.safe_dump(new_yaml, f, allow_unicode=True, sort_keys=False)

        print(f"[create_job] 标签过滤: 保留 {len(new_names)} 类（{new_names}），"
              f"剔除 {len(dropped)} 类（{dropped}），过滤副本: {filtered_dir}")
        return filtered_dir / "data.yaml", info

    def _aggregate_job_data(self, job_id: str, specs: list, base_model_id: str):
        """阶段1.3：多数据集聚合（雪球合训）。

        specs: [(dataset_id, version, data_yaml_path), ...]
        统一类别命名空间（可选按模型标签字典过滤）→ 逐数据集硬链接图片 + 重映射 labels
        → 生成聚合 data.yaml（train/val 支持列表）。返回 (data.yaml 路径, 聚合信息 dict)。

        - 类别空间统一规则：
            base_model_id 存在 → 仅保留模型标签字典类别（顺序 = 模型字典顺序，字典外剔除）；
            base_model_id 为空 → 各数据集类别并集（先见顺序）。
        - 每数据集独立子目录 images/{i}、labels/{i}，避免不同数据集文件名/划分结构冲突。
        """
        # ---------- 1. 统一类别命名空间 ----------
        model_codes = []
        if base_model_id:
            dict_file = self.registry_dir / base_model_id / "labels_dict.json"
            if dict_file.exists():
                try:
                    _dic = load_json(dict_file)
                    _labels = sorted(_dic.get("labels") or [], key=lambda x: int(x.get("index", 0)))
                    model_codes = [(l.get("english_code") or "").strip() for l in _labels]
                except Exception:
                    model_codes = []

        model_key_set = {_norm_class_name(c) for c in model_codes if c}
        unified_index = {}   # 归一化 key -> global class id
        unified_names = []   # 展示名（模型字典原文优先）
        for _ds_id, _ver, _yaml_p in specs:
            try:
                _cfg = self._load_yaml(_yaml_p)
            except Exception as e:
                raise ValueError(f"数据集 {_ds_id}/{_ver} 的 data.yaml 解析失败: {e}")
            for n in _names_list(_cfg.get("names", [])):
                key = _norm_class_name(n)
                if model_key_set and key not in model_key_set:
                    continue
                if key not in unified_index:
                    unified_index[key] = len(unified_names)
                    if model_key_set:
                        display = next((c for c in model_codes if _norm_class_name(c) == key), n)
                    else:
                        display = n
                    unified_names.append(display)
        if not unified_names:
            raise LabelFilterError(
                "聚合数据集类别与微调模型标签字典无交集（或全部为空），无法按模型类别训练。"
                "请选择类别匹配的数据集或更换微调模型。"
            )

        # ---------- 2. 逐数据集生成聚合副本 ----------
        agg_dir = self.jobs_dir / job_id / "aggregated"
        if agg_dir.exists():
            _delete_directory(agg_dir)
        agg_dir.mkdir(parents=True, exist_ok=True)
        img_agg = agg_dir / "images"
        lbl_agg = agg_dir / "labels"
        img_agg.mkdir()
        lbl_agg.mkdir()

        per_ds = []
        total_images = 0
        for i, (ds_id, ver, yaml_p) in enumerate(specs):
            cfg = self._load_yaml(yaml_p)
            src_names = _names_list(cfg.get("names", []))
            mapping = {}
            dropped = []
            for old, n in enumerate(src_names):
                key = _norm_class_name(n)
                if key in unified_index:
                    mapping[str(old)] = str(unified_index[key])
                else:
                    dropped.append(n)

            version_dir = yaml_p.parent
            img_src = version_dir / "images"
            lbl_src = version_dir / "labels"
            sub_img = img_agg / str(i)
            if img_src.exists():
                shutil.copytree(img_src, sub_img, copy_function=_link_or_copy)
                count_img = self._count_images(sub_img)
                total_images += count_img
            else:
                count_img = 0

            ds_log = {
                "dataset_id": ds_id,
                "version": ver,
                "images": count_img,
                "dropped_classes": dropped,
                "class_mapping": mapping,
            }
            if lbl_src.exists():
                sub_lbl = lbl_agg / str(i)
                converted = 0
                dropped_rows = 0
                for txt in lbl_src.rglob("*.txt"):
                    rel = txt.relative_to(lbl_src)
                    dst = sub_lbl / rel
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    new_lines = []
                    with open(txt, "r", encoding="utf-8", errors="ignore") as f:
                        for line in f:
                            parts = line.split()
                            if len(parts) < 5:
                                continue
                            new_id = mapping.get(parts[0])
                            if new_id is None:
                                dropped_rows += 1
                                continue
                            parts[0] = new_id
                            # 整行保留，截断到前 5 列 = 丢掉分割轮廓
                            new_lines.append(" ".join(parts) + "\n")
                    with open(dst, "w", encoding="utf-8") as f:
                        f.writelines(new_lines)
                    converted += 1
                ds_log["converted_txt"] = converted
                ds_log["dropped_rows"] = dropped_rows
            per_ds.append(ds_log)

        # ---------- 3. 生成聚合 data.yaml（train/val 为路径列表） ----------
        train_paths, val_paths = [], []
        for i in range(len(specs)):
            imgs_i = img_agg / str(i)
            if not imgs_i.exists():
                continue
            if (imgs_i / "train").is_dir():
                train_paths.append(f"images/{i}/train")
                if (imgs_i / "val").is_dir():
                    val_paths.append(f"images/{i}/val")
            else:
                train_paths.append(f"images/{i}")
        if not val_paths:
            val_paths = train_paths[:1]

        new_yaml = {
            "path": str(agg_dir.absolute()),
            "train": train_paths,
            "val": val_paths,
            "nc": len(unified_names),
            "names": unified_names,
        }
        with open(agg_dir / "data.yaml", "w", encoding="utf-8") as f:
            yaml.safe_dump(new_yaml, f, allow_unicode=True, sort_keys=False)

        agg_info = {
            "aggregated": True,
            "dataset_count": len(specs),
            "unified_names": unified_names,
            "datasets": per_ds,
            "total_images": total_images,
            "yaml": str(agg_dir / "data.yaml"),
        }
        save_json_atomic(agg_dir / "aggregation.json", agg_info)
        print(f"[create_job] 聚合完成: {len(specs)} 个数据集 → {len(unified_names)} 类"
              f"（{unified_names}），共 {total_images} 张图: {agg_dir}")
        return agg_dir / "data.yaml", agg_info

    def _find_trainable_incomplete(self, exclude_ids: set, business: str) -> list:
        """阶段1.4：扫描未完成训练数据集（stage∈{sealed,failed} 且 training_status=incomplete，
        同业务）→ 自动带进下一轮聚合训练（雪球）。返回 [(dataset_id, version), ...]"""
        candidates = []
        if not self.datasets_dir.exists():
            return candidates
        for d in self.datasets_dir.iterdir():
            if not d.is_dir() or d.name in exclude_ids:
                continue
            meta_p = d / "meta.json"
            if not meta_p.exists():
                continue
            try:
                meta = load_json(meta_p)
                _ensure_stage_fields(meta)
            except Exception:
                continue
            if meta.get("training_status") == TRAIN_STATUS_COMPLETED:
                continue
            if meta.get("stage") not in TRAINABLE_STAGES:
                continue
            # 批次3 修复⑤（雪球 task 过滤）：分类集不入检测聚合训练——聚合会把目录
            # 拍平成 images/+labels/ 检测结构，分类图会被当全背景样本误伤。
            # 检测/分割/OBB failed 集照常入选（行为不变）。
            if str(meta.get("task") or "").strip().lower() == "classify":
                continue
            ver = meta.get("version", "v1")
            yaml_p = self._resolve_dataset_yaml(d.name, ver)
            if not yaml_p.exists():
                continue
            try:
                cfg = self._load_yaml(yaml_p)
                # yaml 侧兜底：老 meta 无 task 字段时按 data.yaml 的 task 判定
                if str(cfg.get("task") or "").strip().lower() == "classify":
                    continue
                b = infer_business(cfg.get("names", []))
            except Exception:
                b = None
            if b != business:
                continue
            candidates.append((d.name, ver))
        return candidates

    # ------------------------------------------------------------------
    # 阶段1.5（回忆集混训）/ 阶段1.6（样本池抽样并入）
    # ------------------------------------------------------------------
    def _find_recall_dirs(self, business: str, exclude_ids: set, max_datasets: int = 3) -> list:
        """阶段1.5：扫描同业务已完成训练的数据集（stage=completed 且 training_status=completed），
        供增量训练混入少量旧数据（防灾难性遗忘）。返回 [{dir, yaml, names, dataset_id}, ...]"""
        recalls = []
        if not self.datasets_dir.exists():
            return recalls
        for d in self.datasets_dir.iterdir():
            if not d.is_dir() or d.name in exclude_ids:
                continue
            meta_p = d / "meta.json"
            if not meta_p.exists():
                continue
            try:
                meta = load_json(meta_p)
                _ensure_stage_fields(meta)
            except Exception:
                continue
            if meta.get("stage") != STAGE_COMPLETED:
                continue
            if meta.get("training_status") != TRAIN_STATUS_COMPLETED:
                continue
            ver = meta.get("version", "v1")
            yaml_p = self._resolve_dataset_yaml(d.name, ver)
            if not yaml_p.exists():
                continue
            try:
                cfg = self._load_yaml(yaml_p)
                names = _names_list(cfg.get("names", []))
                if infer_business(names) != business:
                    continue
            except Exception:
                continue
            recalls.append({"dataset_id": d.name, "version": ver, "yaml": yaml_p, "names": names})
            if len(recalls) >= max_datasets:
                break
        return recalls

    @staticmethod
    def _pool_image_files(root: Path) -> list:
        """样本池图片文件列表（jpg/jpeg/png/bmp/webp）"""
        if not root or not root.exists():
            return []
        exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        return [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in exts]

    def _merge_training_extras(self, job_id: str, data_yaml: str, base_model_id: str,
                               business: str, exclude_ids: set, recall_enabled: bool,
                               hard_ratio: float, bg_ratio: float):
        """阶段1.5/1.6：训练前把增强样本混入训练集（仅混入 train，不碰 val/test）。

        来源（互不影响，全部可选）：
        1) 回忆集（1.5）：增量训练（有 base_model_id）时，从同业务已完成训练的数据集
           随机抽取少量图片+标注（类别按名字重映射）；
        2) 困难样本库（1.6）：base_model_id 对应的 hard/{model_id}，按 hard_ratio 抽样，
           标注类别按名字重映射到本次训练的类别空间；
        3) 空白样本库（1.6）：全局 background 按 bg_ratio 抽样（配空标注 = 负样本）。

        增强样本统一放入 jobs/{job_id}/sample_pool_train/{images,labels}，并生成一份
        独立 data.yaml（train/val 转绝对路径列表）—— 不污染原数据集，resume 可复用。
        返回 (data.yaml 路径, 混合信息 dict | None)。
        """
        yaml_p = Path(data_yaml)
        if not yaml_p.exists():
            return yaml_p, None
        try:
            cfg = self._load_yaml(yaml_p)
        except Exception:
            return yaml_p, None
        names = _names_list(cfg.get("names", []))
        if not names:
            return yaml_p, None
        target_index = {_norm_class_name(n): i for i, n in enumerate(names)}

        rng = random.Random(abs(hash(job_id)))
        sp_dir = self.jobs_dir / job_id / "sample_pool_train"
        t_img = sp_dir / "images"
        t_lbl = sp_dir / "labels"
        t_img.mkdir(parents=True, exist_ok=True)
        t_lbl.mkdir(parents=True, exist_ok=True)

        merged = {"hard": 0, "background": 0, "recall": 0}
        used_stems = set()

        def _emit(kind: str, img_src: Path, label_lines: list):
            """复制图片 + 写标注到增强目录（前缀防重名）"""
            name = f"{kind}_{img_src.name}"
            stem = Path(name).stem
            if stem in used_stems:
                return
            used_stems.add(stem)
            shutil.copy2(img_src, t_img / name)
            if label_lines:
                (t_lbl / f"{stem}.txt").write_text("\n".join(label_lines) + "\n", encoding="utf-8")
            else:
                (t_lbl / f"{stem}.txt").touch()
            return stem

        # ---------- 1. 回忆集混训（1.5，仅增量训练） ----------
        if base_model_id and recall_enabled:
            try:
                recalls = self._find_recall_dirs(business, exclude_ids)
            except Exception as e:
                print(f"[merge_training_extras] 扫描回忆集失败（跳过）: {e}")
                recalls = []
            for rc in recalls:
                r_cfg = self._load_yaml(rc["yaml"])
                rc_names = _names_list(r_cfg.get("names", []))
                rc_imgs = self._pool_image_files(rc["yaml"].parent / "images")
                rng.shuffle(rc_imgs)
                # 每个旧数据集最多抽 20 张，总量 ≤ 100，防止喧宾夺主
                for im in rc_imgs[: min(20, len(rc_imgs))]:
                    if merged["recall"] >= 100:
                        break
                    txt = rc["yaml"].parent / "labels" / f"{im.stem}.txt"
                    lines = []
                    if txt.exists():
                        for line in txt.read_text(encoding="utf-8", errors="ignore").splitlines():
                            parts = line.split()
                            if len(parts) < 5:
                                continue
                            try:
                                old_id = int(parts[0])
                            except ValueError:
                                continue
                            src_name = rc_names[old_id] if 0 <= old_id < len(rc_names) else None
                            new_id = target_index.get(_norm_class_name(src_name)) if src_name else None
                            if new_id is None:
                                continue
                            parts[0] = str(new_id)
                            lines.append(" ".join(parts))  # 整行保留，别截断丢分割轮廓
                    if _emit("recall", im, lines):
                        merged["recall"] += 1

        # ---------- 2. 困难样本库（1.6，按模型） ----------
        if base_model_id and hard_ratio and hard_ratio > 0:
            hard_dir = settings.HARD_POOL_DIR / base_model_id
            if hard_dir.exists():
                try:
                    pool_meta = load_json(hard_dir / "meta.json")
                except Exception:
                    pool_meta = {}
                pool_names = pool_meta.get("names") or []
                pool_imgs = self._pool_image_files(hard_dir / "images")
                rng.shuffle(pool_imgs)
                limit = max(1, int(len(pool_imgs) * float(hard_ratio)))
                for im in pool_imgs[:limit]:
                    txt = hard_dir / "labels" / f"{im.stem}.txt"
                    lines = []
                    if txt.exists():
                        for line in txt.read_text(encoding="utf-8", errors="ignore").splitlines():
                            parts = line.split()
                            if len(parts) < 5:
                                continue
                            try:
                                old_id = int(parts[0])
                            except ValueError:
                                continue
                            src_name = pool_names[old_id] if 0 <= old_id < len(pool_names) else None
                            new_id = target_index.get(_norm_class_name(src_name)) if src_name else None
                            if new_id is None:
                                continue
                            parts[0] = str(new_id)
                            lines.append(" ".join(parts))  # 整行保留，别截断丢分割轮廓
                    if _emit("hard", im, lines):
                        merged["hard"] += 1

        # ---------- 3. 空白负样本库（1.6，全局共享） ----------
        if bg_ratio and bg_ratio > 0:
            bg_imgs = self._pool_image_files(settings.BACKGROUND_POOL_DIR / "images")
            rng.shuffle(bg_imgs)
            limit = max(1, int(len(bg_imgs) * float(bg_ratio)))
            for im in bg_imgs[:limit]:
                if _emit("bg", im, []):   # 空标注 = 背景负样本
                    merged["background"] += 1

        if not any(merged.values()):
            shutil.rmtree(sp_dir, ignore_errors=True)
            return yaml_p, None

        # ---------- 4. 生成独立 data.yaml（train/val 绝对路径列表） ----------
        def _resolve_entries(entries) -> list:
            root = Path(cfg.get("path") or yaml_p.parent)
            # B-09：旧封板 yaml 的 path 可能指向已改名/删除的源目录，回退到 yaml 所在目录
            if not root.exists():
                root = yaml_p.parent
            if isinstance(entries, str):
                entries = [entries]
            resolved = []
            for e in entries or []:
                e = str(e)
                p = Path(e)
                resolved.append(str(p if p.is_absolute() else root / e))
            return resolved

        train_abs = _resolve_entries(cfg.get("train")) or ["images/train"]
        val_abs = _resolve_entries(cfg.get("val")) or train_abs[:1]
        new_cfg = {
            "path": str(sp_dir.absolute()),
            "train": train_abs + ["images"],
            "val": val_abs,
            "nc": len(names),
            "names": names,
        }
        if cfg.get("test"):
            new_cfg["test"] = _resolve_entries(cfg.get("test"))
        with open(sp_dir / "data.yaml", "w", encoding="utf-8") as f:
            yaml.safe_dump(new_cfg, f, allow_unicode=True, sort_keys=False)

        info = merged | {
            "enabled": True,
            "dir": str(sp_dir),
            "yaml": str(sp_dir / "data.yaml"),
        }
        save_json_atomic(sp_dir / "extra.json", info)
        print(f"[merge_training_extras] 训练增强混入: 回忆集 {merged['recall']} 张，"
              f"困难样本 {merged['hard']} 张，空白负样本 {merged['background']} 张 → {sp_dir}")
        return sp_dir / "data.yaml", info

    async def create_job(self, dataset_id: str, version: str, model_name: str, 
                         epochs: int, imgsz: int, batch: int, base_model_id: str = None,
                         lr0: float = None, optimizer: str = None,
                         weight_decay: float = None, patience: int = None,
                         gpu_index: int = None, business: str = None,
                         workers: int = None,
                         dataset_ids: list = None, aggregate_incomplete: bool = False,
                         hard_sample_ratio: float = 0.1, background_sample_ratio: float = 0.05,
                         migration_target_model: str = None, recall_enabled: bool = True,
                         library_root_id: str = None, augment: dict = None):
        """创建训练任务（支持高级训练参数与训练节点选择、业务/算法类型隔离）

        阶段1.3（训练任务聚合）：支持多数据集聚合训练。
          - dataset_ids: 可选，待聚合训练的数据集列表（缺省=仅 dataset_id 单个）；
            聚合时统一类别命名空间（微调按模型标签字典过滤），训练副本落 jobs/{job_id}/aggregated。
          - aggregate_incomplete: 阶段1.4（雪球）— 自动扫描同业务未完成训练数据集
            （stage∈{sealed,failed} 且 training_status=incomplete）一并聚合进本轮训练。
          - 训练开始前，所有参与数据集置 stage=training，结果由 train_script 回写
            （合格→completed/已完成训练；不合格→failed/保持未完成，参与下一轮雪球）。
        2.4 跨代迁移训练（训练模块规范 §3.2.2）：base_model_id（源模型）+
          migration_target_model（目标架构，如 yolov8s.pt）且源/目标架构不同 →
          strict=False 加载 + lr0 自动降 10 倍 + [Migration] 日志。
        """
        job_id = f"job_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

        # ---------- 解析待训练数据集列表（1.3 聚合） ----------
        specs = []  # [(dataset_id, version, data_yaml_path), ...]
        seen_ids = set()

        def _push_spec(ds_id: str, ds_version: str = None):
            if ds_id in seen_ids:
                return
            use_ver = ds_version or version
            d_yaml = self._resolve_dataset_yaml(ds_id, use_ver)
            if not d_yaml.exists():
                # B-21：英文原文对用户毫无信息量，改成能直接照做的中文指引，
                # 并把封板中止的具体原因（若有）一起带上
                reason = ""
                try:
                    _meta = load_json(self.datasets_dir / ds_id / "meta.json")
                    reason = str(_meta.get("seal_skipped_reason") or "").strip().replace("\n", " ")
                except Exception:
                    reason = ""
                if reason:
                    raise ValueError(
                        f"数据集 {ds_id} 缺少训练产物（data.yaml 未生成，可能是封板时类别校验未通过）。"
                        f"原因：{reason}"
                    )
                raise ValueError(
                    f"数据集 {ds_id} 尚未生成训练产物（data.yaml 不存在）。"
                    f"请到「数据集」页面对该数据集执行封板后再训练。"
                )
            self._heal_dataset_yaml(d_yaml)  # B-09：训练前自动修 stale path
            seen_ids.add(ds_id)
            specs.append((ds_id, use_ver, d_yaml))

        _push_spec(dataset_id)
        if dataset_ids:
            for ds_id in dataset_ids:
                _push_spec(ds_id)

        # 阶段1.4（雪球）：自动带入同业务未完成训练数据集
        if aggregate_incomplete and len(specs) == 1:
            primary_yaml = specs[0][2]
            try:
                primary_cfg = await asyncio.to_thread(self._load_yaml, primary_yaml)
                primary_business = business or infer_business(primary_cfg.get("names", []))
            except Exception:
                primary_business = None
            if primary_business:
                try:
                    extra = await asyncio.to_thread(
                        self._find_trainable_incomplete, seen_ids, primary_business
                    )
                except Exception as e:
                    print(f"[create_job] 扫描未完成数据集失败（跳过自动聚合）: {e}")
                    extra = []
                for extra_ds_id, extra_ver in extra:
                    _push_spec(extra_ds_id, extra_ver)
                if extra:
                    print(f"[create_job] 1.4 雪球: 自动带入 {len(extra)} 个未完成数据集: {extra}")

        primary_id = specs[0][0]
        primary_yaml = specs[0][2]

        # 批次3 修复①：分类任务识别（读主数据集 yaml 的 task 字段；classify prepare/封板
        # 会写 task: classify）。classify 走目录数据链，检测/分割/OBB 完全不受影响。
        primary_task = "detect"
        try:
            _pt_cfg = await asyncio.to_thread(self._load_yaml, primary_yaml)
            primary_task = str(_pt_cfg.get("task") or "detect").strip().lower()
        except Exception:
            primary_task = "detect"
        is_classify = primary_task == "classify"

        # 业务/算法类型：未指定时根据主数据集类别名（data.yaml names）自动推断
        if not business:
            try:
                data_cfg = await asyncio.to_thread(self._load_yaml, primary_yaml)
                business = infer_business(data_cfg.get("names", []))
                print(f"[create_job] 自动识别业务/算法类型: {business}（主数据集 {primary_id}/{version}）")
            except Exception:
                business = "general"

        # 处理模型路径：如果提供了 base_model_id，使用已有模型的权重
        actual_model_path = model_name
        # 算法库归属：优先用调用方显式指定的库（从算法库详情页「发起训练」带入），
        # 其次取主数据集导入时选定的归属库（数据集页强制归属，故从训练页发起也认得库），
        # 再次继承基座模型所在的库；三者都没有则为不归属任何库的独立模型
        library_root_id = library_root_id or None
        if not library_root_id:
            try:
                ds_meta = await asyncio.to_thread(
                    load_json, self.datasets_dir / primary_id / "meta.json"
                )
                cand = ds_meta.get("library_root_id") or ds_meta.get("model_id") or None
                # 老数据集的 model_id 可能指向已删除的模型记录：记录不存在就不认，
                # 否则会凭空多出一个"库"（产出版本挂到不存在的库根上）
                if cand and await asyncio.to_thread(
                    lambda: (self.registry_dir / cand / "model.json").exists()
                ):
                    library_root_id = cand
            except Exception:
                library_root_id = None
        if library_root_id:
            print(f"[create_job] 产出模型归属算法库: {library_root_id}（主数据集 {primary_id}）")
        migration = None          # 2.4 跨代迁移训练信息（None = 常规微调/全新训练）
        if base_model_id:
            base_model_dir = self.registry_dir / base_model_id
            base_model_file = base_model_dir / "model.json"
            if not await asyncio.to_thread(lambda: base_model_file.exists()):
                raise ValueError(f"Base model {base_model_id} not found")
            
            base_model_meta = await asyncio.to_thread(load_json, base_model_file)
            # 继承基座模型的库归属；基座自身就是库根（无 library_root_id 的旧记录）时归到基座
            library_root_id = library_root_id or base_model_meta.get("library_root_id") or base_model_id
            
            weights_path = resolve_registry_weights(base_model_meta, self.registry_dir)
            if not weights_path or not await asyncio.to_thread(lambda: weights_path.exists()):
                raise ValueError(
                    f"Base model weights not found: {base_model_meta.get('weights_path')}"
                )
            
            actual_model_path = str(weights_path)
            model_name = f"{base_model_id}_fine_tuned"

            # 2.4 跨代迁移训练：用户显式指定目标架构（如 yolov5s 源 → yolov8s 目标），
            # 源/目标架构不同 → 进入迁移模式（strict=False 加载 + lr0 降 10 倍 + [Migration] 日志）
            if migration_target_model:
                src = self._model_architecture(base_model_meta, base_model_id)
                tgt = parse_architecture(migration_target_model)
                if (src.get("architecture_name") and tgt.get("architecture_name")
                        and src["architecture_name"] != tgt["architecture_name"]):
                    migration = {
                        "enabled": True,
                        "source_model_id": base_model_id,
                        "source_architecture":
                            f"{src['architecture_name']}{src.get('model_scale', '')}",
                        "target_model": migration_target_model,
                        "target_architecture":
                            f"{tgt['architecture_name']}{tgt.get('model_scale', '')}",
                        "strict": False,
                        # lr0 未显式指定 → 自动降 10 倍（在默认为 0.001 后执行）
                        "auto_lr0": lr0 is None,
                    }
                    model_name = f"{base_model_id}_migrate_to_{migration['target_architecture']}"
                    print(f"[create_job] 2.4 跨代迁移训练: {migration['source_architecture']}"
                          f" → {migration['target_architecture']}"
                          f"（源模型 {base_model_id}，strict=False，lr0 降 10 倍）")

        # M11 架构三字段：微调时基座是平台内模型的 best.pt，按文件名只能解析出
        # architecture_name="best"。这里由后端按业务语义推断真实架构写入 job_meta，
        # 训练脚本注册模型时优先采用；历史任务无该字段则回退按文件名兜底。
        architecture_override = None
        if migration:
            # 跨代迁移：产出模型是「目标架构」，不是源模型架构
            architecture_override = parse_architecture(
                migration.get("target_model") or migration_target_model
            )
        elif base_model_id:
            # 普通微调：继承父模型档案里记录的真实架构
            architecture_override = self._model_architecture(base_model_meta, base_model_id)
            if not architecture_override.get("architecture_name"):
                architecture_override = None  # M11 之前的旧档案无架构信息 → 交给脚本兜底

        # 并发训练数限制：防止 CPU/GPU 资源被过多训练任务占满
        max_concurrent = settings.MAX_CONCURRENT_TRAIN_JOBS
        active = await asyncio.to_thread(self._active_training_count)
        if active >= max_concurrent:
            raise ValueError(
                f"训练任务已达上限（{active}/{max_concurrent}），请等待某个训练完成后再试"
            )
        
        # 高级参数未提供时，按训练环境/模式给默认值（ultralytics 官方推荐）
        # 微调模式使用更保守的学习率/优化器，避免破坏已有权重
        if base_model_id:
            lr0 = lr0 if lr0 is not None else 0.001
            optimizer = optimizer or "AdamW"
            weight_decay = weight_decay if weight_decay is not None else 0.0005
            patience = patience if patience is not None else 25
        else:
            lr0 = lr0 if lr0 is not None else 0.01
            optimizer = optimizer or "auto"
            weight_decay = weight_decay if weight_decay is not None else 0.0005
            patience = patience if patience is not None else 50

        # 2.4 跨代迁移训练：lr0 自动降 10 倍（Backbone 已有强特征提取能力，防破坏已有知识）。
        # 用户未显式传 lr0 → 系统默认的微调 lr0(0.001) 再降 10 倍 → 0.0001；
        # 用户在 L3 高级模式显式指定 → 尊重用户覆盖值（训练模块规范 §3.2.2 待确认事项 3）。
        if migration:
            migration["lr0"] = lr0  # 降级前的值（记录溯源自用）
            if migration.pop("auto_lr0", False):
                lr0 = round(lr0 / 10, 6)   # 0.001 → 0.0001
                migration["lr0_degraded"] = True
                print(f"[create_job] 2.4 迁移训练 lr0 自动降 10 倍: 0.001 → {lr0}（可在 L3 高级参数覆盖）")
            else:
                migration["lr0_degraded"] = False

        # 批次大小归一化：-1/0(自动) 会触发 ultralytics 的 auto-batch 校准 + 多进程数据加载，
        # 在 Docker 容器环境里极易报 [Errno 22] Invalid argument 直接失败。
        # 这里按当前 GPU 显存给出确定的安全值，训练稳定优先。
        if batch is None or batch < 1:
            batch = self._default_batch()

        # 模型守门员：自动选择同业务上一代生产模型作为对比基准
        # 训练结束后 train_script 内评测新模型 vs 该基准；无生产模型（首版）由 gatekeeper 直晋
        baseline_path, baseline_model_id = self._pick_baseline(business, library_root_id)

        # ---------- 训练数据准备（单数据集 / 多数据集聚合） ----------
        actual_data_yaml = primary_yaml
        label_filter = None
        aggregation = None

        if is_classify:
            # 批次3 修复①：分类数据链（check_cls_dataset 只收数据集目录，不收 yaml）。
            # 标签过滤/多集聚合/回忆集/样本池混入均为检测语义（labels txt + images/），
            # 分类一律跳过，直接用原数据集目录（train/<类>/val/<类>/ 即标准 ImageFolder）。
            if len(specs) > 1:
                raise ValueError(
                    "分类数据集暂不支持多数据集聚合训练（聚合为检测语义），请单个分类数据集训练。"
                )
            actual_data_yaml = primary_yaml
        elif len(specs) == 1:
            # 单数据集：阶段0.3 微调时按基础模型标签字典过滤
            if base_model_id:
                try:
                    actual_data_yaml, label_filter = await asyncio.to_thread(
                        self._apply_label_filter, job_id, primary_yaml, base_model_id
                    )
                except LabelFilterError as e:
                    raise ValueError(str(e)) from e
                except Exception as e:
                    print(f"[create_job] 标签过滤执行异常，按原数据集训练: {e}")
                    actual_data_yaml = primary_yaml
        else:
            # 多数据集：阶段1.3 统一类别空间聚合（微调时仅保留模型字典类别）
            try:
                actual_data_yaml, aggregation = await asyncio.to_thread(
                    self._aggregate_job_data, job_id, specs, base_model_id
                )
            except LabelFilterError as e:
                raise ValueError(str(e)) from e
            except Exception as e:
                print(f"[create_job] 数据聚合执行异常，按主数据集训练: {e}")
                actual_data_yaml = primary_yaml

        # 阶段1.5/1.6：训练前混入增强样本（回忆集防遗忘 + 困难样本库 + 空白负样本库）
        # 只混入 train 划分，不改 val/test，保证守门员对比口径与前代一致
        sample_pool_info = None
        if not is_classify:
            # 批次3：样本池/回忆集混入是检测语义（往 train 混 images/+labels/ 并生成新 yaml），
            # 分类跳过（分类目录里没有 labels，混入会污染 ImageFolder 结构）；检测路径原样。
            try:
                actual_data_yaml, sample_pool_info = await asyncio.to_thread(
                    self._merge_training_extras, job_id, actual_data_yaml, base_model_id,
                    business, seen_ids, recall_enabled,
                    hard_sample_ratio, background_sample_ratio
                )
            except Exception as e:
                print(f"[create_job] 样本池/回忆集混入执行异常（忽略，按原数据训练）: {e}")

        # 创建job元数据
        job_meta = {
            "job_id": job_id,
            "dataset_id": primary_id,             # 兼容旧字段：主数据集
            "dataset_ids": [s[0] for s in specs],  # 1.3 参与训练的完整数据集列表
            "datasets": [
                {"dataset_id": s[0], "version": s[1]} for s in specs
            ],
            "aggregated": len(specs) > 1,          # 1.3 是否聚合训练
            "version": version,
            # 批次3：任务类型记账（classify → --data 传目录；其余原样 yaml）
            "task": primary_task,
            "data_yaml": str(actual_data_yaml),  # 实际用于训练的 data.yaml（可能是过滤/聚合副本）
            "label_filter": label_filter,          # 阶段0.3 标签过滤信息（无需过滤为 None）
            "aggregation": aggregation,            # 阶段1.3 聚合信息（非聚合为 None）
            "sample_pool": sample_pool_info,       # 阶段1.5/1.6 采样并入信息（未混入为 None）
            "model_name": model_name,
            "base_model_id": base_model_id,
            # M11：微调/迁移时由后端推断的真实架构（脚本注册模型时优先采用，避免 best.pt → "best"）
            "architecture_override": architecture_override,
            "library_root_id": library_root_id,   # 产出模型归属的算法库（继承基座；None=独立模型）
            "original_model_path": actual_model_path,  # 保存原始模型路径，用于恢复
            # 数据增强策略：用户显式配置才非空；写入档案便于「重新训练」复用
            "augment": augment or {},
            "epochs": epochs,
            "imgsz": imgsz,
            "batch": batch,
            "lr0": lr0,
            "optimizer": optimizer,
            "weight_decay": weight_decay,
            "patience": patience,
            "gpu_index": gpu_index,
            "workers": workers,
            "business": business,
            "baseline_model_id": baseline_model_id,   # 守门员对比基准（上一代同业务生产模型）
            # 2.4 跨代迁移训练信息（非迁移任务为 None；前端/守门员报告/模型血缘据此标记）
            "migration": migration,
            "status": "running",
            # g6 M5 状态机统一：创建即规范化落库（旧 status 保留兼容）
            "unified_status": "Running",
            "created_at": datetime.now().isoformat(),
            "log_file": str(self.jobs_dir / f"{job_id}.log")
        }
        
        job_file = self.jobs_dir / f"{job_id}.json"
        await asyncio.to_thread(save_json_atomic, job_file, job_meta)

        # 启动训练进程（在线程中执行）。先启动成功再标记数据集状态，
        # 启动失败（如 Popen 异常）则清理任务文件并回滚，避免留下"训练中"残留
        try:
            await asyncio.to_thread(
                self._start_training,
                job_id=job_id,
                data_yaml=actual_data_yaml,
                model_name=actual_model_path,
                epochs=epochs, imgsz=imgsz, batch=batch,
                resume=False,
                lr0=lr0, optimizer=optimizer,
                weight_decay=weight_decay, patience=patience,
                gpu_index=gpu_index,
                business=business,
                baseline_path=baseline_path,
                baseline_model_id=baseline_model_id,
                # 2.4 迁移训练：目标架构 + 迁移来源 + lr0 是否自动降级
                migration_target=migration.get("target_model") if migration else None,
                migration_source=(
                    f"{migration['source_model_id']} [{migration['source_architecture']}]"
                    if migration else None
                ),
                migration_lr0_degraded=bool(migration and migration.get("lr0_degraded")),
                library_root_id=library_root_id,
                base_model_id=base_model_id,
                # 血缘基座：新建任务时基座就是本次传入的原始权重（微调时 actual_model_path
                # 已是基座 .pt，与 job_meta["original_model_path"] 同源）。
                # 注意：这一位原来是 augment —— 位置错位导致 augment 从未真正生效，
                # 同时把 dict 当 lineage_base_model 传给脚本（`if lineage_base_model`
                # 为真 → 拼出 "--lineage-base-model {'mosaic': ...}" 的脏参数）。
                lineage_base_model=actual_model_path,
                augment=augment,
                workers=workers,
            )
        except Exception as e:
            try:
                _delete_file(job_file)
            except Exception:
                pass
            try:
                _delete_directory(self.jobs_dir / job_id)
            except Exception:
                pass
            raise RuntimeError(f"训练进程启动失败，任务已回滚: {e}") from e

        # 1.3：所有参与数据集置「训练中」（训练结果由 train_script 回写）
        await asyncio.to_thread(self._mark_datasets_training, specs)
        
        resp = {"job_id": job_id, "status": "running",
                "dataset_ids": [s[0] for s in specs], "aggregated": len(specs) > 1}
        if aggregation:
            resp["aggregation"] = {
                "dataset_count": aggregation.get("dataset_count"),
                "unified_names": aggregation.get("unified_names", []),
                "total_images": aggregation.get("total_images"),
            }
        elif label_filter and label_filter.get("filtered"):
            resp["label_filter"] = {
                "model_code": label_filter.get("model_code"),
                "kept": label_filter.get("kept", []),
                "dropped": label_filter.get("dropped", []),
            }
        return resp

    def _mark_datasets_training(self, specs: list):
        """1.3：训练开始前，将参与数据集置 stage=training（结果由 train_script 回写）"""
        for ds_id, version, _yaml_p in specs:
            meta_path = self.datasets_dir / ds_id / "meta.json"
            if not meta_path.exists():
                continue
            try:
                meta = load_json(meta_path)
                _ensure_stage_fields(meta)
                meta["stage"] = STAGE_TRAINING
                with open(meta_path, "w", encoding="utf-8") as f:
                    json.dump(meta, f, indent=2, ensure_ascii=False)
            except Exception as e:
                print(f"[create_job] 数据集 {ds_id} 置训练中失败（忽略）: {e}")
    
    def _active_training_count(self) -> int:
        """当前活跃训练进程数（先清理已结束的进程，避免残留计数）"""
        dead = [jid for jid, p in self.running_processes.items() if p.poll() is not None]
        for jid in dead:
            del self.running_processes[jid]
        return len(self.running_processes)

    # ------------------------------------------------------------------
    # P6 GPU 熔断（2.3）：GPU 利用率 < 阈值持续 N 秒 → 自动停训 + failed(gpu_abnormal)
    # ------------------------------------------------------------------
    async def gpu_watch_loop(self):
        """后台 GPU 熔断监控（随 FastAPI lifespan 启动）。

        采样各运行中任务的 GPU 利用率：利用率 < GPU_ABNORMAL_UTIL_PCT 开始计时，
        持续满 GPU_ABNORMAL_SECONDS（默认 5 分钟）判定 GPU 异常 → 自动停止训练，
        任务状态置 failed(reason="gpu_abnormal")，写入完整错误信息（前端失败弹窗可见）。
        恢复后由用户人工确认（重新训练/继续训练）方可重新排队——本监控不做自动重排。
        """
        if settings.GPU_WATCH_POLL_SECONDS <= 0:
            return
        while True:
            record_heartbeat("gpu_watch")
            try:
                await asyncio.to_thread(self._gpu_watch_once)
            except Exception as e:
                print(f"[gpu-watch] 熔断监控异常（忽略继续）: {e}")
                record_error("gpu_watch", e)
            await asyncio.sleep(settings.GPU_WATCH_POLL_SECONDS)

    def _read_gpu_fingerprint(self, job_id: str) -> dict | None:
        """读取训练进程写入的 GPU 指纹 sidecar（{job_id}.gpu.json）。

        容器内 torch 的 cuda:N 序号与 nvidia-smi 的 index 可能不一致（B-16：
        配 gpu_index=1 的训练实际跑在 nvidia-smi 的 0 号卡上），直接用
        job_meta["gpu_index"] 去查 nvidia-smi 会看错卡。sidecar 由训练进程
        在选卡后写入，含按 UUID / name+显存匹配出的真实 nvidia-smi index。
        """
        cached = self._gpu_fingerprint.get(job_id)
        if cached is not None:
            return cached
        fp = self.jobs_dir / f"{job_id}.gpu.json"
        try:
            if fp.exists():
                data = load_json(fp)
                if isinstance(data, dict) and data.get("nvml_index") is not None:
                    self._gpu_fingerprint[job_id] = data
                    return data
        except Exception:
            pass
        return None

    def _progress_age_seconds(self, job_id: str) -> float | None:
        """训练进展证据：任务日志 / results.csv 距上次更新的秒数。

        B-14 与 B-16 同源：GPU 利用率不是可靠的「在干活」证据——
        · 卡在联网下载权重时利用率天然 0%（B-14）
        · 监控看错卡时利用率恒为 0%（B-16）
        训练正常时 tqdm 每几秒刷一行，日志文件 mtime 必然在推进；
        results.csv 每轮验证后更新。取两者较新者作为进展时间戳。
        返回 None 表示两个文件都不存在（无法判断进展）。
        """
        candidates = [
            self.jobs_dir / f"{job_id}.log",
            self.jobs_dir / job_id / "train" / "results.csv",
        ]
        mtimes = []
        for p in candidates:
            try:
                if p.exists():
                    mtimes.append(p.stat().st_mtime)
            except Exception:
                continue
        if not mtimes:
            return None
        return max(0.0, time.time() - max(mtimes))

    def _any_gpu_busy(self, threshold: int) -> bool:
        """是否有任意一张 GPU 利用率达到阈值（无进展时的二次确认）。

        只看单张卡会重演 B-16（看错卡 → 恒闲），所以这里扫描全部可见 GPU：
        只要有卡在忙，就说明训练进程大概率还在干活（日志可能只是缓冲未刷盘，
        或正处于验证/保存权重阶段）。
        """
        for g in get_available_gpus():
            u = get_gpu_utilization(g["index"])
            if u is not None and u >= threshold:
                return True
        return False

    def _resolve_job_gpu(self, job_id: str, job_meta: dict) -> int | None:
        """确定任务使用的 GPU 索引（仅用于展示/日志，不参与熔断判定）。

        优先级：训练进程自报的 nvidia-smi index（B-16 指纹 sidecar）>
        任务显式指定的 gpu_index > 首次采样时按利用率推断。
        返回 None 表示 CUDA 不可用。
        """
        fp = self._read_gpu_fingerprint(job_id)
        if fp and fp.get("nvml_index") is not None:
            try:
                idx = int(fp["nvml_index"])
                if any(g["index"] == idx for g in get_available_gpus()):
                    return idx
            except (TypeError, ValueError):
                pass
        idx = job_meta.get("gpu_index")
        if idx is not None:
            return int(idx)
        if job_id in self._job_gpu_index:
            cached = self._job_gpu_index[job_id]
            # 缓存的索引必须仍真实存在：GPU 掉卡 / 驱动重置后 nvidia-smi 会少列出设备，
            # 此时沿用旧索引会去查一块不存在的卡（采样失败或恒为 0，进而误熔断）。
            if any(g["index"] == cached for g in get_available_gpus()):
                return cached
            self._job_gpu_index.pop(job_id, None)
        gpus = get_available_gpus()
        if not gpus:
            return None
        best_idx, best_util = 0, -1
        for g in gpus:
            u = get_gpu_utilization(g["index"])
            if u is None:
                continue
            if u > best_util:
                best_idx, best_util = g["index"], u
        self._job_gpu_index[job_id] = best_idx if best_util >= 0 else gpus[0]["index"]
        return self._job_gpu_index[job_id]

    def _gpu_watch_once(self):
        """单轮熔断采样（同步，线程内执行）"""
        threshold = settings.GPU_ABNORMAL_UTIL_PCT
        warn_seconds = settings.GPU_ABNORMAL_SECONDS
        if not self.running_processes:
            return
        now = time.time()
        alive = {jid: proc for jid, proc in self.running_processes.items() if proc.poll() is None}

        for job_id in list(self._gpu_low_since.keys()):
            if job_id not in alive:
                self._gpu_low_since.pop(job_id, None)
                self._job_gpu_index.pop(job_id, None)

        for job_id, proc in alive.items():
            job_file = self.jobs_dir / f"{job_id}.json"
            if not job_file.exists():
                continue
            try:
                job_meta = load_json(job_file)
            except Exception:
                continue
            if job_meta.get("status") != "running":
                continue

            # 启动宽限期：本轮训练启动后 grace 秒内不做熔断判定。
            # 训练启动阶段（环境/权重加载、数据集扫描、AMP 自检）GPU 利用率天然为 0，
            # 弱网下还可能卡在权重下载上十几分钟——这段窗口内熔断只会误杀正常任务
            # （2026-10-28：job_20261028_011142 卡在 AMP 自检下载 yolo11n.pt 被误熔断）。
            grace = getattr(settings, "GPU_ABNORMAL_GRACE_SECONDS", 900)
            if grace > 0:
                started_raw = job_meta.get("resumed_at") or job_meta.get("created_at")
                try:
                    started = datetime.fromisoformat(str(started_raw))
                    if (datetime.now() - started).total_seconds() < grace:
                        continue
                except Exception:
                    pass  # 时间戳缺失/格式异常 → 退回原逻辑，保持原有的监控强度

            gpu_idx = self._resolve_job_gpu(job_id, job_meta)
            util = get_gpu_utilization(gpu_idx) if gpu_idx is not None else None

            # ---- B-16：进展证据优先 -------------------------------------------
            # 日志 / results.csv 还在推进 = 训练确实在干活，无论利用率多少都不熔断。
            # 只信利用率会误杀：卡在联网下载时利用率天然 0%（B-14）、
            # 监控看错卡时利用率恒为 0%（B-16，配 gpu_index=1 的训练实际跑在
            # nvidia-smi 的 0 号卡上，监控盯着闲置的 1 号卡读 0%，20 分钟后误杀）。
            age = self._progress_age_seconds(job_id)
            no_progress = getattr(settings, "GPU_NO_PROGRESS_SECONDS", 600)
            if age is not None and age < no_progress:
                if job_id in self._gpu_low_since:
                    print(f"[gpu-watch] {job_id} 检测到训练进展"
                          f"（{int(age)}s 前有输出），熔断计时清零")
                self._gpu_low_since.pop(job_id, None)
                continue

            # 无进展 → 二次确认：任意一张 GPU 在忙也算在干活
            # （不看单张卡，避免重演 B-16 的「看错卡恒闲」）
            if self._any_gpu_busy(threshold):
                if job_id in self._gpu_low_since:
                    print(f"[gpu-watch] {job_id} 有 GPU 活动，熔断计时清零")
                self._gpu_low_since.pop(job_id, None)
                continue

            # 既无进展、又无任何 GPU 活动 → 才开始计时应熔断
            if job_id not in self._gpu_low_since:
                self._gpu_low_since[job_id] = now
                stall = f"{int(age)}s" if age is not None else "未知"
                print(f"[gpu-watch] {job_id} 无训练进展（最后输出于 {stall} 前）"
                      f"且无 GPU 活动，开始计时（{warn_seconds}s 后熔断）")
            elif (now - self._gpu_low_since[job_id]) >= warn_seconds:
                self._circuit_break(job_id, proc, gpu_idx, util, stall_seconds=age)

    def _circuit_break(self, job_id: str, proc, gpu_idx: int | None,
                       util: int | None, stall_seconds: float | None = None):
        """触发熔断：停止训练进程 → 任务状态 failed(reason=gpu_abnormal) → 写日志

        B-16：判据改为「无进展 + 无 GPU 活动」，文案按实际配置动态生成
        （旧文案写死「5 分钟」，与 GPU_ABNORMAL_SECONDS 实际值不符）。
        """
        secs = settings.GPU_ABNORMAL_SECONDS
        dur = f"{secs // 60} 分钟" if secs >= 60 else f"{secs} 秒"
        if stall_seconds is not None:
            stall = f"训练日志已 {int(stall_seconds)} 秒无更新"
        else:
            stall = "未检测到任何训练输出"
        gpu_txt = f"GPU{gpu_idx}" if gpu_idx is not None else "目标 GPU"
        reason = (
            f"训练无进展熔断：{stall}，且所有 GPU 利用率均低于 "
            f"{settings.GPU_ABNORMAL_UTIL_PCT}%（{gpu_txt} 采样 {util if util is not None else 0}%），"
            f"持续 {dur} 判定训练卡死，系统已自动停止训练。"
            f"请先查看任务日志最后几行确认是否只是权重下载/数据加载较慢；"
            f"若为真实卡死，检查显卡状态（nvidia-smi）、驱动与显存占用后，"
            f"人工重新发起训练（本平台不做自动重排队）。"
        )
        print(f"[gpu-watch] ⚡ 熔断 {job_id}: {reason}")
        try:
            proc.send_signal(signal.SIGTERM)
            proc.wait(timeout=5)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
        # 从运行中进程表移除，避免残留；保留 job 文件与状态供人工处置
        self.running_processes.pop(job_id, None)
        self._gpu_low_since.pop(job_id, None)
        self._job_gpu_index.pop(job_id, None)

        job_file = self.jobs_dir / f"{job_id}.json"
        try:
            job_meta = load_json(job_file)
            job_meta["status"] = "failed"
            job_meta["reason"] = "gpu_abnormal"
            job_meta["error"] = reason
            job_meta["gpu_abnormal"] = True
            job_meta["failed_at"] = datetime.now().isoformat()
            # g6 M5 状态机统一：失败 → Rejected（查询回填同值）
            job_meta["unified_status"] = "Rejected"
            save_json_atomic(job_file, job_meta)
        except Exception as e:
            print(f"[gpu-watch] 状态回写失败: {e}")

        # 熔断原因写入任务日志（前端日志面板可查）
        try:
            log_file = self.jobs_dir / f"{job_id}.log"
            with open(log_file, "a", encoding="utf-8", errors="replace") as f:
                f.write(f"\n[{datetime.now().isoformat()}] [GPU-WATCH] ⚡ {reason}\n")
        except Exception:
            pass

    def _start_training(self, job_id: str, data_yaml: Path, model_name: str,
                       epochs: int, imgsz: int, batch: int, resume: bool = False,
                       lr0: float = None, optimizer: str = None,
                       weight_decay: float = None, patience: int = None,
                       gpu_index: int = None, business: str = "general",
                       baseline_path: str = None, baseline_model_id: str = None,
                       migration_target: str = None, migration_source: str = None,
                       migration_lr0_degraded: bool = False,
                       library_root_id: str = None,
                       base_model_id: str = None,
                       lineage_base_model: str = None,
                       augment: dict = None,
                       workers: int = None):
        """启动训练进程（同步方法，在线程中调用）

        2.4 迁移训练参数（训练模块规范 §3.2.2）：
          - migration_target: 目标架构（如 yolov8s.pt），跨代迁移时启动脚本加载目标架构并
            strict=False 复用源模型 Backbone 层（按层名/形状匹配），Head 重新初始化；
          - migration_source: 源模型描述（"model_id [架构]"），写入 [Migration] 日志与模型血缘；
          - migration_lr0_degraded: 是否已由后端自动降 10 倍（仅做日志展示，不改变真值）。
        """
        log_file = self.jobs_dir / f"{job_id}.log"
        job_file = self.jobs_dir / f"{job_id}.json"
        
        # 准备训练脚本
        train_script = settings.BASE_DIR / "src" / "yolo" / "train_script.py"
        
        # 输出目录
        project_dir = self.jobs_dir / job_id

        # 批次3 修复①：task=classify 时 --data 传数据集目录（train/<类>/val/<类>/ 即
        # check_cls_dataset 期待的标准 ImageFolder）；yaml 文件会被分类 trainer 直接拒绝。
        # 其余任务（检测/分割/OBB）原样传 yaml，逐字节不变。
        data_arg = str(data_yaml)
        try:
            _dj_file = self.jobs_dir / f"{job_id}.json"
            if _dj_file.exists():
                _dj_task = str(load_json(_dj_file).get("task") or "").strip().lower()
                if _dj_task == "classify":
                    data_arg = str(Path(data_yaml).parent)
                    print(f"[start_training] {job_id} 分类任务：--data 传数据集目录 {data_arg}")
        except Exception as _dj_e:
            print(f"[start_training] 任务类型读取失败（按原 yaml 传参）: {_dj_e}")

        # 启动子进程
        cmd = [
            "python", str(train_script),
            "--data", data_arg,
            "--model", model_name,
            "--epochs", str(epochs),
            "--imgsz", str(imgsz),
            "--batch", str(batch),
            "--project", str(project_dir),
            "--name", "train",
            "--job_id", job_id,
            "--job_file", str(job_file),
            "--registry_dir", str(self.registry_dir),
            "--datasets_dir", str(self.datasets_dir),
            "--business", business
        ]
        
        # 模型守门员对比基准（上一代同业务生产模型），存在则传给训练脚本在训练结束后执行对比
        if baseline_path:
            cmd += ["--baseline", str(baseline_path)]
        if baseline_model_id:
            cmd += ["--baseline-model-id", str(baseline_model_id)]
        # 真正微调父（用于血缘 parent_model_id 展示）：仅微调训练时有值，从零训练为 None
        if base_model_id:
            cmd += ["--base-model-id", str(base_model_id)]
        
        # 2.4 跨代迁移训练：目标架构 / 迁移来源 / lr0 自动降级标记（写入 [Migration] 日志）
        if migration_target:
            cmd += ["--migration-target", str(migration_target)]
        if migration_source:
            cmd += ["--migration-source", str(migration_source)]
        if migration_lr0_degraded:
            cmd.append("--migration-lr0-degraded")
        
        # 算法库归属：产出模型注册时带上该字段，使同一库的多个版本聚合在一起
        if library_root_id:
            cmd += ["--library-root-id", str(library_root_id)]

        # 血缘基座：断点续训时 --model 是 last.pt，另传最初的原始基座供档案/架构解析使用
        if lineage_base_model:
            cmd += ["--lineage-base-model", str(lineage_base_model)]

        if resume:
            cmd.append("--resume")
        
        # 高级训练参数（仅非 resume 时透传；resume 使用 checkpoint 保存的参数）
        if not resume:
            if lr0 is not None:
                cmd += ["--lr0", str(lr0)]
            if optimizer:
                cmd += ["--optimizer", str(optimizer)]
            if weight_decay is not None:
                cmd += ["--weight-decay", str(weight_decay)]
            if patience is not None:
                cmd += ["--patience", str(patience)]
            # 训练节点：指定 GPU（多卡环境）。
            # 真正的物理卡隔离在启动 env 的 CUDA_VISIBLE_DEVICES 完成：
            # 隔离后容器内只可见那一张卡，torch 逻辑序号恒为 0，故脚本侧固定传 0，
            # 避免「用户选 GPU1 却落到 cuda:0=物理GPU0」的序号错乱（B-16 同类 OOM）。
            if gpu_index is not None:
                cmd += ["--gpu", "0"]
            # 数据加载进程数：用户显式指定才透传（缺省交给脚本按环境自动判断，
            # 容器内 auto 会落 0 = 单进程，GPU 会等 CPU 读图）
            if workers is not None:
                cmd += ["--workers", str(int(workers))]
            # 数据增强策略：用户显式配置才透传（键名下划线转连字符匹配 train_script 的 --xxx）
            for a_key, a_val in (augment or {}).items():
                if a_val is None:
                    continue
                cmd += [f"--{a_key.replace('_', '-')}", str(a_val)]
        
        # 如果是恢复训练，追加日志而不是覆盖
        mode = "a" if resume else "w"
        
        # 使用 UTF-8 编码打开日志文件，确保编码正确
        with open(log_file, mode, encoding="utf-8", errors="replace") as f:
            # 设置环境变量确保 Python 进程输出 UTF-8 编码
            env = os.environ.copy()
            env["PYTHONIOENCODING"] = "utf-8"
            # 物理卡隔离（B-16 修复核心）：把用户选的 gpu_index 设为唯一可见卡，
            # 配合上面 --gpu 0，彻底消除 torch cuda:N 序号与物理卡号错乱导致的选卡失败/OOM。
            if gpu_index is not None:
                env["CUDA_VISIBLE_DEVICES"] = str(gpu_index)
            
            process = subprocess.Popen(
                cmd,
                stdout=f,
                stderr=subprocess.STDOUT,
                cwd=settings.BASE_DIR,
                env=env
            )
        
        self.running_processes[job_id] = process

        # 持久化 PID，便于后端重启后重新接管仍在运行的训练进程
        try:
            job_file_path = self.jobs_dir / f"{job_id}.json"
            if job_file_path.exists():
                meta = load_json(job_file_path)
                meta["pid"] = process.pid
                save_json_atomic(job_file_path, meta)
        except Exception:
            pass
    
    async def list_jobs(self):
        """列出所有训练任务（自动检测崩溃的任务）"""
        def _list_jobs_sync():
            # 后端重启后，先重新接管仍在运行的训练进程，避免误判为崩溃
            self._recover_running_processes()

            jobs = []
            
            if not self.jobs_dir.exists():
                return jobs
            
            for job_file in self.jobs_dir.glob("*.json"):
                # B-43：跳过 GPU 指纹 sidecar（{job_id}.gpu.json）。它由训练子进程
                # 写在 jobs_dir 与任务档案同目录，glob("*.json") 会把它误当任务
                # 档案读进来——sidecar 只有 job_id/torch_* 字段，没有
                # model_name/epochs/created_at/status，于是训练历史每个跑过的
                # 任务下面多出一行只有任务号的空行。
                if job_file.name.endswith(".gpu.json"):
                    continue
                try:
                    job_meta = load_json(job_file)
                except Exception:
                    continue

                # 检查是否有运行中的任务实际已崩溃
                job_id = job_meta.get("job_id")
                if job_id and job_meta.get("status") == "running":
                    # 检查进程是否真的在运行
                    if job_id in self.running_processes:
                        process = self.running_processes[job_id]
                        if process.poll() is not None:
                            # 进程已死，但状态还是 running，标记为崩溃。
                            # g5：先扫描日志尾部识别 OOM（进程被显存不足强杀、未走脚本 except 分支
                            # 落盘），命中则按 failed(reason=oom) 归档，前端可给降配恢复建议。
                            oom_hint = self._scan_oom_hint(job_id)
                            if oom_hint:
                                job_meta["status"] = "failed"
                                job_meta["reason"] = "oom"
                                job_meta["oom"] = True
                                job_meta["oom_recovery"] = self.OOM_RECOVERY_HINT
                                job_meta["error"] = oom_hint
                                job_meta["failed_at"] = datetime.now().isoformat()
                                # g6 M5 状态机统一：失败 → Rejected
                                job_meta["unified_status"] = "Rejected"
                            else:
                                job_meta["status"] = "crashed"
                                job_meta["crashed_at"] = datetime.now().isoformat()
                                # g6 M5 状态机统一：崩溃 → Archived
                                job_meta["unified_status"] = "Archived"
                            # 清理进程记录
                            del self.running_processes[job_id]
                            # 保存更新后的状态
                            save_json_atomic(job_file, job_meta)
                    else:
                        # 不在运行进程列表中，但状态是 running，可能是崩溃后重启
                        # 检查是否有 checkpoint，如果有则标记为可恢复
                        train_dir = self.jobs_dir / job_id / "train"
                        checkpoint = train_dir / "weights" / "last.pt"
                        oom_hint = self._scan_oom_hint(job_id)
                        if oom_hint:
                            job_meta["status"] = "failed"
                            job_meta["reason"] = "oom"
                            job_meta["oom"] = True
                            job_meta["oom_recovery"] = self.OOM_RECOVERY_HINT
                            job_meta["error"] = oom_hint
                            job_meta["failed_at"] = datetime.now().isoformat()
                            # g6 M5 状态机统一：失败 → Rejected
                            job_meta["unified_status"] = "Rejected"
                            save_json_atomic(job_file, job_meta)
                        elif checkpoint.exists():
                            job_meta["status"] = "crashed"
                            job_meta["crashed_at"] = datetime.now().isoformat()
                            # g6 M5 状态机统一：崩溃 → Archived
                            job_meta["unified_status"] = "Archived"
                            save_json_atomic(job_file, job_meta)
                        elif self._train_proc_alive(job_meta.get("pid"), job_id) is False:
                            # 容器重建 / 进程被杀后 pid 已失效，且尚无可恢复 checkpoint：
                            # 明确落 stopped，杜绝 status=running 的幽灵任务永远停不掉。
                            job_meta["status"] = "stopped"
                            job_meta["stopped_at"] = datetime.now().isoformat()
                            job_meta["unified_status"] = "Archived"
                            job_meta["stop_reason"] = "process_gone"
                            save_json_atomic(job_file, job_meta)
                
                # 检查是否有 checkpoint 但状态不是可恢复状态
                train_dir = self.jobs_dir / job_id / "train"
                checkpoint = train_dir / "weights" / "last.pt"
                best_pt = train_dir / "weights" / "best.pt"
                # 如果有 last.pt 或 best.pt，标记为可恢复
                if (checkpoint.exists() or best_pt.exists()) and job_meta.get("status") not in ["completed", "running"]:
                    # 标记为可恢复
                    if "can_resume" not in job_meta:
                        job_meta["can_resume"] = True
                        # 保存更新
                        save_json_atomic(job_file, job_meta)
                
                # g6 M5 状态机统一：查询回填 unified_status（真实 status → 统一枚举），
                # 前端/下游按统一枚举消费，旧 status 字段保留兼容
                try:
                    from src.db.status import task_unified
                    job_meta["unified_status"] = task_unified(job_meta)
                except Exception:
                    job_meta["unified_status"] = job_meta.get("status", "")
                
                jobs.append(job_meta)
            
            return jobs
        
        jobs = await asyncio.to_thread(_list_jobs_sync)
        # 影子库收口：训练子进程 train_script.py 会绕过本进程直接改数据集 meta.json
        # （stage / training_status / trained_at / last_trained_round），写侧钩不到，
        # 因此在读侧按 mtime 水位自愈——未变动的数据集只付一次 stat。
        touched = [j.get("dataset_id") for j in jobs]
        for j in jobs:
            touched.extend(j.get("dataset_ids") or [])
        await shadow.refresh_datasets(touched)
        return {"jobs": sorted(jobs, key=lambda x: x.get("created_at", ""), reverse=True)}

    # g5 GPU 熔断：扫描任务日志尾部识别 OOM（进程被强杀时唯一取证来源）
    def _scan_oom_hint(self, job_id: str) -> str:
        """扫描任务日志尾部是否含 CUDA OOM 特征（进程被强杀时唯一取证来源）。

        命中返回可读的 OOM 摘要行；未命中返回空串。日志超大时只读尾部 64KB，
        避免每次任务列表轮询都在读大文件。
        """
        try:
            log_file = self.jobs_dir / f"{job_id}.log"
            if not log_file.exists():
                return ""
            size = log_file.stat().st_size
            with open(log_file, "rb") as f:
                if size > 65536:
                    f.seek(size - 65536)
                tail = f.read().decode("utf-8", errors="replace")
            low = tail.lower()
            if ("out of memory" in low or "cuda error" in low
                    or "outofmemoryerror" in low or "memoryerror" in low):
                # 返回日志中命中的原始行（截断），便于技术人员定位
                hit = ""
                for line in tail.splitlines():
                    if ("out of memory" in line.lower() or "cuda error" in line.lower()
                            or "outofmemoryerror" in line.lower() or "memoryerror" in line.lower()):
                        hit = line.strip()[:300]
                        break
                return hit or "CUDA out of memory detected in training log tail"
        except Exception:
            pass
        return ""

    async def get_job_tree(self, job_id: str):
        """获取训练任务输出目录树（权重/图表/日志等文件）"""
        job_file = self.jobs_dir / f"{job_id}.json"
        if not await asyncio.to_thread(lambda: job_file.exists()):
            return None
        job_dir = self.jobs_dir / job_id
        tree = await asyncio.to_thread(
            build_tree, job_dir, settings.DATA_DIR, 6, 300, True
        )
        log_path = self.jobs_dir / f"{job_id}.log"
        log_rel = None
        if await asyncio.to_thread(lambda: log_path.exists()):
            try:
                log_rel = log_path.relative_to(settings.DATA_DIR).as_posix()
            except ValueError:
                pass
        return {"tree": tree, "job_id": job_id, "log_file": log_rel}

    async def export_job(self, job_id: str):
        """打包导出训练任务输出目录（zip）。

        权重(.pt)/图片本身已难压缩，用 ZIP_STORED 打包提速（110MB 任务秒级完成）；
        返回临时文件路径，由路由层在响应完成后删除。
        """
        job_file = self.jobs_dir / f"{job_id}.json"
        if not await asyncio.to_thread(lambda: job_file.exists()):
            return None
        job_dir = self.jobs_dir / job_id
        if not await asyncio.to_thread(lambda: job_dir.exists()):
            return None

        def _create_zip():
            temp_zip = tempfile.NamedTemporaryFile(delete=False, suffix=".zip")
            temp_zip_path = temp_zip.name
            temp_zip.close()
            with zipfile.ZipFile(temp_zip_path, "w", zipfile.ZIP_STORED) as zipf:
                for f in sorted(job_dir.rglob("*")):
                    if f.is_file() and not f.name.startswith("."):
                        zipf.write(f, f.relative_to(job_dir).as_posix())
            return temp_zip_path

        return await asyncio.to_thread(_create_zip)

    @staticmethod
    def _train_proc_alive(pid, job_id) -> bool | None:
        """判断 job 档案里的 pid 是否仍是本任务的训练进程。

        返回 None = 信息不足（无 pid），不做判定；True = 活着且 cmdline 匹配；
        False = 进程已死或 PID 被复用成无关进程（容器重建后极常见）。
        """
        if not pid or not job_id:
            return None
        try:
            p = psutil.Process(int(pid))
            if not p.is_running() or p.status() == psutil.STATUS_ZOMBIE:
                return False
            cmdline = " ".join(p.cmdline())
            return "train_script.py" in cmdline and job_id in cmdline
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess,
                ValueError, TypeError):
            return False

    def _recover_running_processes(self):
        """后端重启后，重新接管仍在运行但句柄已丢失的训练进程"""
        if not self.jobs_dir.exists():
            return
        for job_file in self.jobs_dir.glob("*.json"):
            if job_file.name.endswith(".gpu.json"):
                continue  # B-43：GPU 指纹 sidecar 不是任务档案
            try:
                meta = load_json(job_file)
            except Exception:
                continue
            job_id = meta.get("job_id")
            if not job_id or meta.get("status") != "running":
                continue
            if job_id in self.running_processes:
                continue
            pid = meta.get("pid")
            if not pid:
                continue
            try:
                proc = psutil.Process(int(pid))
                if not proc.is_running() or proc.status() == psutil.STATUS_ZOMBIE:
                    continue
                # 校验 cmdline：容器重建后 PID 极易被复用，绝不把无关进程接管成训练进程
                try:
                    cmdline = " ".join(proc.cmdline())
                except psutil.Error:
                    cmdline = ""
                if "train_script.py" in cmdline and job_id in cmdline:
                    self.running_processes[job_id] = _RecoveredProcess(int(pid))
            except (psutil.NoSuchProcess, psutil.AccessDenied, ValueError, TypeError):
                pass

    async def get_job(self, job_id: str):
        """获取训练任务详情"""
        job_file = self.jobs_dir / f"{job_id}.json"
        
        if not await asyncio.to_thread(lambda: job_file.exists()):
            return None
        
        meta = await asyncio.to_thread(load_json, job_file)
        # g6 M5 状态机统一：详情同样回填 unified_status
        try:
            from src.db.status import task_unified
            meta["unified_status"] = task_unified(meta)
        except Exception:
            meta["unified_status"] = meta.get("status", "")
        # 影子库收口：详情页同样是训练子进程改完 meta.json 后的第一个读点
        await shadow.refresh_datasets([meta.get("dataset_id")] + list(meta.get("dataset_ids") or []))
        return meta
    
    async def stop_job(self, job_id: str):
        """停止训练任务（兼容后端/容器重启后内存句柄丢失的幽灵 running 任务）。

        旧实现只在 running_processes 里找进程，找不到就直接返回「Job not running」
        → 容器重建后 job 档案残留 status=running，前端按钮永远停在「停止」却停不掉。
        现在：内存句柄 → 档案 pid（校验 cmdline 防 PID 复用）→ 按 job_id 全进程扫描，
        三层兜底杀进程树（含 dataloader worker），并且只要档案存在就把状态落 stopped。
        """
        job_file = self.jobs_dir / f"{job_id}.json"

        def _kill_tree_by_pid(pid):
            """按 pid 杀训练进程树；cmdline 不含 train_script.py + job_id 一律不动（防误杀）。"""
            killed = []
            if not job_id:
                return killed
            try:
                parent = psutil.Process(int(pid))
            except (psutil.NoSuchProcess, psutil.AccessDenied, ValueError, TypeError):
                return killed
            try:
                cmdline = " ".join(parent.cmdline())
            except psutil.Error:
                cmdline = ""
            if "train_script.py" not in cmdline or job_id not in cmdline:
                return killed
            try:
                targets = parent.children(recursive=True) + [parent]
            except psutil.Error:
                targets = [parent]
            for p in targets:
                try:
                    p.terminate()
                    killed.append(p.pid)
                except psutil.Error:
                    pass
            _, alive = psutil.wait_procs(targets, timeout=5)
            for p in alive:
                try:
                    p.kill()
                except psutil.Error:
                    pass
            return killed

        def _kill_tree_by_scan():
            """句柄与 pid 都失效时，按 job_id 扫全进程兜底。"""
            killed = []
            if not job_id:
                return killed
            for p in psutil.process_iter(["pid", "cmdline"]):
                try:
                    cmdline = " ".join(p.info.get("cmdline") or [])
                    if "train_script.py" in cmdline and job_id in cmdline:
                        p.kill()
                        killed.append(p.pid)
                except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                    pass
            return killed

        killed = []
        proc = self.running_processes.get(job_id)
        if proc is not None:
            try:
                proc.send_signal(signal.SIGTERM)
                proc.wait(timeout=5)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
            self.running_processes.pop(job_id, None)
            try:
                pid = getattr(proc, "pid", None)
                if pid:
                    killed += await asyncio.to_thread(_kill_tree_by_pid, pid)
            except Exception:
                pass

        def _read_pid():
            if not job_file.exists():
                return None
            try:
                return load_json(job_file).get("pid")
            except Exception:
                return None

        pid = await asyncio.to_thread(_read_pid)
        if pid:
            killed += await asyncio.to_thread(_kill_tree_by_pid, pid)
        killed += await asyncio.to_thread(_kill_tree_by_scan)

        def _update_status():
            if not job_file.exists():
                return False
            job_meta = load_json(job_file)
            if job_meta.get("status") in (None, "", "running", "queued", "pending", "stopping"):
                job_meta["status"] = "stopped"
                job_meta["stopped_at"] = datetime.now().isoformat()
                # g6 M5 状态机统一：手动停止 → Archived
                job_meta["unified_status"] = "Archived"
                save_json_atomic(job_file, job_meta)
            return True

        exists = await asyncio.to_thread(_update_status)
        if not exists:
            return {"ok": False, "error": "Job not found"}
        return {"ok": True, "killed_pids": sorted(set(killed))}
    
    async def delete_job(self, job_id: str):
        """删除训练任务"""
        job_file = self.jobs_dir / f"{job_id}.json"
        
        if not await asyncio.to_thread(lambda: job_file.exists()):
            return None
        
        # 先停止任务（如果正在运行）
        if job_id in self.running_processes:
            try:
                await self.stop_job(job_id)
            except Exception as e:
                # 停止失败不影响删除，记录错误但继续
                print(f"Warning: Failed to stop job {job_id}: {e}")
        
        def _delete_job_files():
            errors = []
            
            # 删除任务文件
            try:
                _delete_file(job_file)
            except Exception as e:
                errors.append(f"Failed to delete job file: {e}")
            
            # 删除日志文件
            log_file = self.jobs_dir / f"{job_id}.log"
            try:
                _delete_file(log_file)
            except Exception as e:
                errors.append(f"Failed to delete log file: {e}")
            
            # 删除训练输出目录
            train_dir = self.jobs_dir / job_id
            try:
                _delete_directory(train_dir)
            except Exception as e:
                errors.append(f"Failed to delete train directory: {e}")
            
            # 如果有错误，但不影响主要删除操作（文件可能已经被删除或不存在）
            if errors:
                print(f"Warning: Some errors occurred while deleting job {job_id}: {errors}")
            
            return errors
        
        # 执行删除操作（忽略部分文件删除失败的错误）
        await asyncio.to_thread(_delete_job_files)
        
        return {"ok": True, "message": f"Job {job_id} deleted"}
    
    async def resume_job(self, job_id: str):
        """继续训练中断的任务（支持正常停止和崩溃恢复）"""
        job_file = self.jobs_dir / f"{job_id}.json"
        
        if not await asyncio.to_thread(lambda: job_file.exists()):
            raise ValueError(f"Job {job_id} not found")
        
        job_meta = await asyncio.to_thread(load_json, job_file)
        
        # 检查是否有训练输出目录和 checkpoint
        train_dir = self.jobs_dir / job_id / "train"
        checkpoint = train_dir / "weights" / "last.pt"
        best_pt = train_dir / "weights" / "best.pt"
        
        # 检查 checkpoint 是否存在
        def _check_checkpoints():
            return checkpoint.exists(), best_pt.exists()
        
        checkpoint_exists, best_pt_exists = await asyncio.to_thread(_check_checkpoints)
        
        model_to_use = None
        use_resume = False
        
        if checkpoint_exists:
            # 有 last.pt，可以正常恢复
            model_to_use = str(checkpoint)
            use_resume = True
        elif best_pt_exists:
            # 有 best.pt，可以使用它继续训练
            model_to_use = str(best_pt)
            use_resume = False
        else:
            # 没有 checkpoint，尝试从原始模型重新开始
            original_model_path = job_meta.get("original_model_path")
            base_model_id = job_meta.get("base_model_id")
            
            if base_model_id:
                # 如果是微调任务，从基础模型重新开始
                base_model_dir = self.registry_dir / base_model_id
                base_model_file = base_model_dir / "model.json"
                if await asyncio.to_thread(lambda: base_model_file.exists()):
                    base_model_meta = await asyncio.to_thread(load_json, base_model_file)
                    weights_path = Path(base_model_meta["weights_path"])
                    if await asyncio.to_thread(lambda: weights_path.exists()):
                        model_to_use = str(weights_path)
                        use_resume = False
                        print(f"Warning: No checkpoint found, restarting from base model {base_model_id}")
                    else:
                        raise ValueError(
                            "No checkpoint found and base model weights not found. "
                            "Cannot resume training. Please start a new training job."
                        )
                else:
                    raise ValueError(
                        f"No checkpoint found and base model {base_model_id} not found. "
                        f"Cannot resume training. Please start a new training job."
                    )
            elif original_model_path:
                # 从原始模型路径重新开始
                original_exists = await asyncio.to_thread(lambda: Path(original_model_path).exists())
                if original_exists or original_model_path.endswith('.pt'):
                    # 如果是预训练模型名称（如 yolov8n.pt），YOLO 会自动下载
                    model_to_use = original_model_path
                    use_resume = False
                    print(f"Warning: No checkpoint found, restarting from original model {original_model_path}")
                else:
                    raise ValueError(
                        f"No checkpoint found and original model path invalid: {original_model_path}. "
                        f"Cannot resume training. Please start a new training job."
                    )
            else:
                # 尝试使用 model_name（可能是预训练模型）
                model_name = job_meta.get("model_name", "yolov8n.pt")
                if model_name.endswith('.pt'):
                    model_to_use = model_name
                    use_resume = False
                    print(f"Warning: No checkpoint found, restarting from model {model_name}")
                else:
                    raise ValueError(
                        f"No checkpoint found for job {job_id}. "
                        f"The training was stopped before completing any epoch. "
                        f"Cannot resume training. Please start a new training job."
                    )
        
        # 检查数据集（恢复优先使用训练时保存的 data.yaml，可能是标签过滤副本）
        saved_yaml = job_meta.get("data_yaml")
        data_yaml = Path(saved_yaml) if saved_yaml else self._resolve_dataset_yaml(job_meta["dataset_id"], job_meta["version"])

        if not await asyncio.to_thread(lambda: data_yaml.exists()):
            raise ValueError(f"Dataset {job_meta['dataset_id']}/{job_meta['version']} not found")
        
        # 检查任务是否正在运行（防止重复启动）
        if job_id in self.running_processes:
            process = self.running_processes[job_id]
            # 检查进程是否真的在运行
            if process.poll() is None:
                raise ValueError(f"Job {job_id} is already running")
            else:
                # 进程已结束但未清理，清理它
                del self.running_processes[job_id]
        
        # 记录原始状态（用于判断是否是崩溃恢复）
        original_status = job_meta.get("status")
        was_crashed = original_status == "running" and job_meta.get("resume_count", 0) == 0
        
        # 更新任务状态
        job_meta["status"] = "running"
        job_meta["resumed_at"] = datetime.now().isoformat()
        job_meta["resume_count"] = job_meta.get("resume_count", 0) + 1
        # g6 M5 状态机统一：恢复训练 → Running
        job_meta["unified_status"] = "Running"
        # 清掉上一轮的失败残留：任务由 failed（OOM / GPU 熔断）续训后 status 已是 running，
        # 但 error/reason/gpu_abnormal/failed_at 等字段还在，前端会出现「训练中」却带着
        # 失败原因的自相矛盾状态（2026-10-28 job_20261028_011142）。本轮重新开始，归零。
        for _k in ("error", "reason", "gpu_abnormal", "oom", "oom_recovery",
                   "failed_at", "crashed_at", "crashed"):
            job_meta.pop(_k, None)
        
        # 如果之前是崩溃（状态为 running 但进程已死），记录崩溃恢复
        if was_crashed:
            job_meta["crashed"] = True
            if "crashed_at" not in job_meta:
                job_meta["crashed_at"] = datetime.now().isoformat()
        
        await asyncio.to_thread(save_json_atomic, job_file, job_meta)
        
        # 模型守门员对比基准：续训必须沿用建任务时定下的那一版，不能重新挑。
        # 否则训练中断期间若有其它模型晋升，同一个任务前后的「新模型 vs 上一代」
        # 口径会变，晋升判定不可比。job_meta.baseline_model_id 保存了原基准
        #（None = 首版直晋，也应保持 None，不能因为期间有人晋升就引入基准）。
        resume_business = job_meta.get("business", "general")
        resume_lib = job_meta.get("library_root_id")
        if "baseline_model_id" in job_meta:
            saved_id = job_meta.get("baseline_model_id")
            resume_baseline_path, resume_baseline_id = self._baseline_by_id(saved_id)
            if saved_id and not resume_baseline_path:
                # 原基准被删/权重丢失 → 降级按当前状态重挑一次（补上库约束）
                resume_baseline_path, resume_baseline_id = self._pick_baseline(
                    resume_business, resume_lib)
        else:
            # M11 之前的历史任务没存该字段 → 只能按当前状态挑（补上库约束）
            resume_baseline_path, resume_baseline_id = self._pick_baseline(
                resume_business, resume_lib)

        # 启动训练进程
        resume_mig = job_meta.get("migration") or {}
        # 2.4 恢复训练保持迁移语义：仅当无 checkpoint（从源模型权重重启）时执行迁移覆盖；
        # 从 checkpoint（last.pt/best.pt）恢复时权重已是目标架构，无需再 overlay
        need_mig = (not use_resume) and resume_mig.get("enabled")
        await asyncio.to_thread(
            self._start_training,
            job_id=job_id,
            data_yaml=data_yaml,
            model_name=model_to_use,
            epochs=job_meta["epochs"],
            imgsz=job_meta["imgsz"],
            batch=job_meta["batch"],
            resume=use_resume,
            lr0=job_meta.get("lr0"),
            optimizer=job_meta.get("optimizer"),
            weight_decay=job_meta.get("weight_decay"),
            patience=job_meta.get("patience"),
            gpu_index=job_meta.get("gpu_index"),
            business=resume_business,
            baseline_path=resume_baseline_path,
            baseline_model_id=resume_baseline_id,
            migration_target=resume_mig.get("target_model") if need_mig else None,
            migration_source=(
                f"{resume_mig.get('source_model_id')} [{resume_mig.get('source_architecture')}]"
                if need_mig else None
            ),
            migration_lr0_degraded=bool(resume_mig.get("lr0_degraded")),
            library_root_id=job_meta.get("library_root_id"),
            # 修复：续训原来漏传 base_model_id，导致产出模型的 parent_model_id
            # 退化成守门员基线（血缘链断裂）。job_meta 里本来就存着，补上即可
            base_model_id=job_meta.get("base_model_id"),
            # 血缘基座沿用最初的原始权重；--model 传的是 last.pt，只用于恢复训练
            lineage_base_model=(
                job_meta.get("original_model_path") or job_meta.get("model_name")
            ),
            # 续训沿用原任务的数据增强配置（checkpoint 会恢复 ultralytics 大部分
            # 训练超参，但这里显式传以保持与首次训练一致）
            augment=job_meta.get("augment"),
            # 数据加载进程数：续训沿用原任务的设置
            workers=job_meta.get("workers"),
        )
        
        return {"job_id": job_id, "status": "running", "message": "Training resumed from checkpoint"}
