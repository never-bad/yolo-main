import asyncio
import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from src.core.lifecycle import BG_LOOP_STATE
from src.core.settings import settings, load_runtime_overrides
from src.api.routes import datasets, annotations, train, logs, models, sam, sample_pool
from src.api.routes import classify_audit  # 分类数据集大模型审核（批次4a 重建，2026-12-10）

load_runtime_overrides()  # 应用 data/seal_threshold.json 等运行期在线配置

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """启动时挂载后台任务：
    1) PG 影子库初始化（幂等建表，容错：连不上不影响启动，JSON 仍为主存储）
    2) 模型消息队列轮询（定时打包 → 自动进入标注页）
    3) 桶灌/封板自动轮询（B 系列：A 包标完自动灌桶 → 满 settings.SEAL_MIN_IMAGES 自动封板）
    4) GPU 熔断轮询（利用率持续过低自动停训；配置关停时空转直接返回）
    """
    try:
        from src.db.engine import init_db
        from src.db import meta_store

        await init_db()
        # M5：状态机映射表种子（幂等；PG 不可用时静默跳过）
        await meta_store.seed_status_mapping()
        logger.info("PG 影子库 schema 就绪")
    except Exception as e:  # PG 不可用时容错，不阻断服务启动
        logger.warning("PG 影子库初始化跳过（服务继续以 JSON 为主存储运行）: %s", e)
    from src.services.queue_service import ModelQueueService
    from src.services.dataset_service import DatasetService
    from src.services.test_eval_service import test_eval_loop
    from src.api.routes import train as train_routes
    poll_task = asyncio.create_task(ModelQueueService().poll_loop())
    bucket_task = asyncio.create_task(DatasetService().bucket_poll_loop())
    seal_task = asyncio.create_task(DatasetService().seal_poll_loop())
    # P6 GPU 熔断（2.3）：复用路由层唯一 TrainService 实例（共享 running_processes），
    # GPU 利用率持续过低自动停训（配置关停时循环内直接 return）
    gpu_watch_task = asyncio.create_task(train_routes.train_service.gpu_watch_loop())
    # B-44 测试集评测后台循环：扫描 model.json 中 status=pending 的 test_eval 串行评测，
    # 训练在跑时避让 GPU；注册表按名写入 BG_LOOP_STATE，/health 可观测。
    test_eval_task = asyncio.create_task(test_eval_loop())
    try:
        yield
    finally:
        poll_task.cancel()
        bucket_task.cancel()
        seal_task.cancel()
        gpu_watch_task.cancel()
        test_eval_task.cancel()


app = FastAPI(title="YOLO Training Platform API", lifespan=lifespan)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 静态文件（用于访问图片等）
app.mount("/static", StaticFiles(directory=str(settings.DATA_DIR)), name="static")

# 路由
app.include_router(datasets.router)
app.include_router(annotations.router)
app.include_router(train.router)
app.include_router(logs.router)
app.include_router(models.router)
app.include_router(sam.router)
app.include_router(sample_pool.router)
app.include_router(classify_audit.router)

@app.get("/")
async def root():
    return {"message": "YOLO Training Platform API", "version": "1.0.0"}

@app.get("/health")
async def health():
    return {
        "status": "ok",
        # 批次4a 特征标志：分类审核重建（6 教训修复版）已挂载；运行中的旧进程无此字段
        # 批次4b1 特征标志：算法库分类模型 top1/top5 指标接入列表与详情接口
        # 批次4b：本地权重预分类（4a 骨架第二个建议来源）已挂载；旧进程无此字段
        "fixes": {"classify_audit_v2": True, "classify_model_metrics": True,
                  "classify_preclassify": True},
        "background_loops": {
            name: {k: v for k, v in state.items() if v is not None}
            for name, state in BG_LOOP_STATE.items()
        },
    }
