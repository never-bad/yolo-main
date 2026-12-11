<template>
  <div class="train">
    <div class="card">
      <h2>创建训练任务</h2>
      <div class="form-group">
        <label>选择数据集</label>
        <div class="ds-selectbar">
          <div class="ds-select-left">
            <button
              type="button"
              class="merge-btn"
              :disabled="merging || (!mergeMode && datasets.length < 2) || (mergeMode && !canMerge)"
              :title="mergeMode
                ? (canMerge ? '将选中的多个数据集合并为一个持久数据集（源不被覆盖）' : '请勾选 ≥2 个已准备的数据集')
                : '进入多选合并模式（平时点卡片为单选）'"
              @click="mergeMode ? mergeSelected() : (mergeMode = true)"
            >
              <span v-if="merging" class="loading-spinner"></span>
              {{ merging ? '合并中...' : (mergeMode ? '确认合并' : '合并为新数据集') }}
            </button>
            <button v-if="mergeMode && !merging" type="button" class="refresh-btn" @click="exitMergeMode">取消多选</button>
            <span v-if="mergeMode" class="ds-selected-count">合并模式：已选 {{ selectedDatasetIds.length }} 个（点卡片加选/取消）</span>
            <span v-else-if="selectedDatasetIds.length" class="ds-selected-count">已选 1 个</span>
            <label v-if="mergeMode" class="merge-dedup-opt" title="按图片内容精确匹配（MD5）：两个源里内容完全相同的图只保留一份，防止同一张图混进训练集和测试集导致指标虚高。裁剪/压缩过的相似图不受影响">
              <input type="checkbox" v-model="mergeDedup" :disabled="merging" />
              自动去掉完全相同的图片
            </label>
          </div>
          <button type="button" @click="loadDatasets" class="refresh-btn" :disabled="loadingDatasets">
            <span v-if="loadingDatasets" class="loading-spinner"></span>
            {{ loadingDatasets ? '加载中...' : '刷新' }}
          </button>
        </div>
        <div v-if="datasets.length > 0" class="ds-pager">
          <span class="ds-pager-info">共 {{ datasets.length }} 个 · 第 {{ dsPage }}/{{ dsPageCount }} 页</span>
          <span class="ds-pager-nav">
            <button type="button" class="ds-pager-btn" :disabled="dsPage <= 1" @click="dsPage = dsPage - 1">上一页</button>
            <button type="button" class="ds-pager-btn" :disabled="dsPage >= dsPageCount" @click="dsPage = dsPage + 1">下一页</button>
          </span>
          <select v-model.number="dsPageSize" class="ds-pager-size" :disabled="loadingDatasets">
            <option v-for="n in DS_PAGE_SIZES" :key="n" :value="n">每页 {{ n }} 个</option>
          </select>
        </div>
        <div class="ds-grid">
          <div
            v-for="ds in pagedDatasets"
            :key="ds.dataset_id"
            :class="['ds-card', { selected: isDsSelected(ds.dataset_id), disabled: !isDatasetPrepared(ds) }]"
            @click="selectDataset(ds)"
          >
            <div class="ds-card-header">
              <span class="ds-name">{{ dsTitle(ds) }} <span v-if="trainForm.dataset_id === ds.dataset_id" class="ds-main-tag">主</span></span>
              <span class="ds-task-text">类型：{{ taskBadgeLabel(ds) }}</span>
              <span :class="'status-badge status-' + ds.status">{{ getDatasetStatus(ds) }}</span>
            </div>
            <div class="ds-card-info">
              <span>数据集id：{{ ds.dataset_id }}</span>
              <span v-if="ds.image_count">{{ ds.image_count }} 张图片</span>
              <span v-if="ds.classes && ds.classes.length" class="ds-classes" :title="ds.classes.join(', ')">
                {{ ds.classes.length }} 类: {{ ds.classes.slice(0, 3).join(', ') }}<template v-if="ds.classes.length > 3"> 等</template>
              </span>
            </div>
            <div v-if="ds.seal_skipped_reason" class="ds-card-warn" :title="ds.seal_skipped_reason">封板中止，需先处理</div>
            <div v-else-if="!isDatasetPrepared(ds)" class="ds-card-warn">需先"准备"</div>
          </div>
          <div v-if="!loadingDatasets && datasets.length === 0" class="empty-state">暂无已标注导出的数据集，请先在标注页完成标注并导出</div>
        </div>
        <small>提示：仅显示已标注的数据集。平时点卡片为单选（点哪个选哪个）；需要多个数据集一起训练时，点「合并为新数据集」进入多选模式，勾选 ≥2 个后确认合并成一个持久数据集（源数据集不会被覆盖）</small>
        <small v-if="!presetLibraryRootId && primaryLibraryId" class="lib-pick-info">
          主数据集归属算法库「{{ libraryNameOf(primaryLibraryId) }}」——训练产出会作为该库的新版本
        </small>
        <small v-else-if="!presetLibraryRootId && selectedDatasetIds.length && !primaryLibraryId" class="lib-pick-info warn">
          ⚠ 主数据集尚未归属算法库，产出库将由基座模型推断；建议先到「数据集」页点「去归属」补选
        </small>
        <small v-if="crossLibraryDatasets.length" class="lib-pick-info warn">
          ⚠ 所选数据集中有 {{ crossLibraryDatasets.length }} 个属于其它算法库（{{ crossLibraryDatasets.map((d: any) => libraryNameOf(datasetLibraryId(d)) || '未归属').join('、') }}），
          本次产出只归入主数据集所在的库
        </small>
        <label class="aggregate-opt">
          <input type="checkbox" v-model="aggregateIncomplete" :disabled="training" />
          自动带入同业务「未完成训练」数据集（阶段1.4 雪球：上一轮不合格的一并合训）
        </label>
      </div>
      <div class="form-group">
        <label>优化目标</label>
        <select v-model="trainForm.business" :disabled="training">
          <option v-for="b in businessScenes" :key="b.value" :value="b.value">{{ b.label }}</option>
        </select>
        <small v-if="autoAssignedBiz">
          ✓ 已按数据类别自动分配为「{{ autoAssignedBiz }}」—— 新模型只会与同优化目标上一代生产模型对比；识别不准可手动调整
        </small>
        <small v-else>选择优化目标：以通用检测为默认；选择「高精度质检 / 实时视频流」等目标后系统自动锁定对应黄金超参模板</small>
      </div>
      <div class="form-group pretrain-block">
        <label class="check-line">
          <input type="checkbox" v-model="pretrainEnabled" :disabled="training" />
          启用预训练权重（推荐）
        </label>
        <div v-if="pretrainEnabled" class="pretrain-source">
          <div class="source-radios">
            <label class="source-radio">
              <input type="radio" value="universal" v-model="pretrainSource" :disabled="training" />
              通用预训练
            </label>
            <label class="source-radio">
              <input type="radio" value="business" v-model="pretrainSource" :disabled="training" />
              指定业务模型（历史最佳）
            </label>
          </div>
          <!-- 通用预训练：内置 YOLO / 自定义导入 -->
          <div v-if="pretrainSource === 'universal'" class="form-group">
            <label class="model-label">预训练模型</label>
            <!-- L3：已手选自定义权重时置灰版本/大小两下拉（保留 DOM，布局稳定），
                 下方给一行灰字说明；清除手选（选回「使用上方 YOLO 预训练模型」）即时恢复 -->
            <div class="model-selector" :class="{ 'manual-weight-locked': manualWeightSelected }">
              <div class="version-select">
                <label>YOLO版本</label>
                <select v-model="selectedVersion" :disabled="training || manualWeightSelected">
                  <option v-for="[key, config] in versionOptions" :key="key" :value="key">
                    {{ config.name }}
                  </option>
                </select>
              </div>
              <div class="size-select">
                <label>模型大小</label>
                <select v-model="selectedModelSize" :disabled="training || manualWeightSelected">
                  <option v-for="model in currentVersionModels" :key="model.size" :value="model.size">
                    {{ model.size.toUpperCase() }} - {{ model.name }}
                  </option>
                </select>
              </div>
            </div>
            <small v-if="manualWeightSelected" class="manual-weight-note">已手选权重文件，版本/大小选择不生效；在下方选回「使用上方 YOLO 预训练模型」可恢复</small>
            <div class="custom-model-block">
              <label class="custom-model-label">
                <button type="button" class="add-model-btn" @click="ptFile?.click()" :disabled="uploadingPt">
                  <span v-if="uploadingPt" class="loading-spinner"></span>
                  {{ uploadingPt ? '导入中...' : '添加' }}
                </button>
                自定义导入的模型
              </label>
              <!-- L2b（拍板 K14 §2.5c）：常驻当前任务徽标（复用数据集卡片 TASK_BADGE 口径），
                   让用户知道自己在什么态，权重下拉按此过滤 -->
              <span class="custom-task-badge" :title="selectedDatasetTask ? '自定义权重按该任务类型过滤' : '未选中数据集：显示全部自定义权重'">
                当前任务：{{ selectedDatasetTask ? TASK_BADGE[selectedDatasetTask] : '未选数据集（全部显示）' }}
              </span>
              <select v-if="filteredCustomModels.length || customModels.length" v-model="customSelectedPath" :disabled="training" @change="onSelectCustomModel">
                <option value="">-- 使用上方 YOLO 预训练模型 --</option>
                <option v-for="cm in filteredCustomModels" :key="cm.path" :value="cm.path">
                  {{ cm.filename }} ({{ (cm.size / 1024 / 1024).toFixed(1) }} MB)
                </option>
              </select>
              <small v-else-if="customModels.length">已导入的自定义模型均与当前数据集类型不匹配（按类型过滤后无可用项），可点「添加」上传对应类型权重{{ isClassifySelected ? '，或勾选下方「显示未识别权重」' : '' }}</small>
              <small v-else>尚未导入自定义模型，可点「添加」上传 .pt 权重文件</small>
              <!-- L2b（拍板 §2.5c）：classify 态默认只显 -cls（未知后缀也藏），
                   勾选后放行未知("")项兜底命名不规范的合法分类权重；detect/segment/obb 无此开关，逻辑零改动 -->
              <label v-if="isClassifySelected" class="unknown-weights-opt">
                <input type="checkbox" v-model="showUnknownClassifyWeights" :disabled="training" />
                显示未识别权重（文件名无法判定类型的权重，可能是命名不规范的分类权重）
              </label>
              <input ref="ptFile" type="file" accept=".pt" class="pt-file-input" @change="handlePtFile" />
            </div>
            <small>当前选择: {{ currentModelLabel }}</small>
          </div>
          <!-- 指定业务模型：算法库选择 + 跨代迁移入口二（§3.2.2） -->
          <div v-else class="form-group">
            <label>选择已有模型继续训练</label>
            <div class="select-with-refresh">
              <select v-model="trainForm.base_model_id" :disabled="loadingModels || training">
                <option value="">-- 请选择模型 --</option>
                <option v-for="model in baseModelOptions" :key="model.model_id" :value="model.model_id">
                  {{ modelOptTitle(model) }}（{{ modelOptSuffix(model) }}）
                </option>
              </select>
              <button type="button" @click="loadModels" class="refresh-btn" :disabled="loadingModels">
                <span v-if="loadingModels" class="loading-spinner"></span>
                {{ loadingModels ? '加载中...' : '刷新' }}
              </button>
            </div>
            <small v-if="autoPickInfo" class="auto-pick-info">{{ autoPickInfo }}</small>
            <small v-else>将所选模型作为预训练权重继续训练；若与数据集优化目标匹配到已训练模型会自动默认选中</small>
            <!-- 2.4 跨代迁移训练（高级）：位于"启用预训练权重（指定业务模型）"内 -->
            <div class="migration-block">
              <label class="migration-toggle">
                <input type="checkbox" v-model="migrationEnabled" :disabled="training || !trainForm.base_model_id" />
                跨代迁移训练（高级）：训练到不同的 YOLO 架构
              </label>
              <small>从所选源模型迁移到下方目标架构（如 yolov5s → yolov8s）；系统自动 strict=False 复用 Backbone 层、lr0 降 10 倍</small>
              <div v-if="migrationEnabled" class="model-selector migration-selector">
                <div class="version-select">
                  <label>目标 YOLO 版本</label>
                  <select v-model="migrationTargetVersion" :disabled="training">
                    <option v-for="(config, key) in yoloVersions" :key="key" :value="key">
                      {{ config.name }}
                    </option>
                  </select>
                </div>
                <div class="size-select">
                  <label>目标模型大小</label>
                  <select v-model="migrationTargetSize" :disabled="training">
                    <option v-for="model in yoloVersions[migrationTargetVersion as keyof typeof yoloVersions]?.models || []" :key="model.size" :value="model.size">
                      {{ model.size.toUpperCase() }} - {{ model.name }}
                    </option>
                  </select>
                </div>
                <small v-if="selectedBaseArch && selectedBaseArch + '.pt' !== migrationTargetName" class="migration-hint">
  ⟶ 将执行跨代迁移：{{ selectedBaseArch }} → {{ migrationTargetName }}
</small>
<small v-else-if="selectedBaseArch && selectedBaseArch + '.pt' === migrationTargetName" class="migration-hint warn">
  ⚠ {{ migrationTargetName }} 与源模型架构一致，将按普通微调处理（不会执行迁移）
</small>
              </div>
            </div>
          </div>
        </div>
        <div v-else class="from-scratch-note">
          ⚠️ 已按「强制从零初始化」配置：<b>不使用任何预训练权重</b>，模型权重将随机初始化后开始训练。
        </div>
      </div>
      <p v-if="effectiveLibraryName" class="auto-pick-info">
        本次训练产出将归入算法库「{{ effectiveLibraryName }}」，训练完成后作为该库的新版本出现在库详情的「模型版本」中
      </p>
      <div class="form-group">
        <label>训练节点（GPU）</label>
        <select v-model="trainForm.gpu_index" :disabled="training || !cudaAvailable">
          <option :value="null">自动选择（推荐）</option>
          <option v-for="g in gpus" :key="g.index" :value="g.index">
            GPU {{ g.index }} — {{ g.name }}（共 {{ g.total_gb }}G，空闲 {{ g.free_gb }}G）
          </option>
        </select>
        <small v-if="!cudaAvailable">当前服务器未检测到 GPU，将使用 CPU 训练</small>
        <small v-else>选择用于训练的显卡；不确定时保持"自动选择"</small>
      </div>
      <!-- L2 智能推荐区（三层分档：基准/白银/黄金，点击应用） -->
      <div v-if="suggestGolden || suggestReason" class="l2-panel">
        <div class="l2-head">
          <span class="l2-title">L2 智能推荐 —— 系统按硬件与数据量自动计算，点击档位一键应用</span>
          <!-- L2b（拍板 K14 §3.4a）：classify 态标注口径占位；数值不写死，一律按接口返回展示 -->
          <span v-if="isClassifySelected" class="l2-cls-note">推荐值按分类口径</span>
        </div>
        <!-- 三层分档卡片：基准（稳定优先）/ 白银（均衡）/ 黄金（效率最优） -->
        <div v-if="suggestTiers.length" class="tier-row">
          <button
            v-for="t in suggestTiers"
            :key="t.key"
            class="tier-card"
            :class="{ 'tier-active': activeTier === t.key }"
            @click="applyTier(t)"
            type="button"
          >
            <span class="tier-label">{{ t.label }}</span>
            <span class="tier-vals">Batch <b>{{ t.batch }}</b> · LR <b>{{ t.lr0 }}</b> · <b>{{ t.epochs }}</b>轮</span>
            <span class="tier-desc">{{ t.desc }}</span>
          </button>
        </div>
        <div v-if="suggestGolden" class="l2-body">
          <div class="l2-values">
            <div class="l2-value"><span>Batch</span><b>{{ suggestGolden.batch }}</b></div>
            <div class="l2-value"><span>LR</span><b>{{ suggestGolden.lr0 }}</b></div>
            <div class="l2-value"><span>Epochs</span><b>{{ suggestGolden.epochs }}</b></div>
            <div class="l2-value"><span>Img</span><b>{{ suggestParamsRes?.imgsz ?? 640 }}</b></div>
            <div class="l2-value"><span>Workers</span><b>{{ workersValue }}</b></div>
          </div>
          <div v-if="resourceEstimate.imageCount > 0" class="l2-resource">
            <span class="res-item">⏱ 预计耗时：约 {{ resourceEstimate.time }}</span>
            <span class="res-item">🖥 显存占用：约 {{ resourceEstimate.mem }}GB<template v-if="resourceEstimate.totalGpu"> / {{ resourceEstimate.totalGpu }}GB 可用</template></span>
            <!-- L2b：显存/耗时锚点（yolov8n@640@batch32）为检测标定，classify 态如实标注 -->
            <span v-if="isClassifySelected" class="res-note-cls">按检测口径估算，仅供参考</span>
          </div>
          <div class="l2-formulas">
            <div v-for="(f, k) in suggestGolden.formulas" :key="k" class="l2-formula">{{ f }}</div>
          </div>
        </div>
        <!-- L2b：CPU 环境 golden=null、资源预估区不渲染，classify 口径灰字挂面板底部兜底，保证常驻可见 -->
        <div v-if="isClassifySelected && !(suggestGolden && resourceEstimate.imageCount > 0)" class="res-note-cls l2-cls-foot">耗时/显存预估按检测口径估算，仅供参考</div>
        <div v-if="suggestReason" class="l2-reason">{{ suggestReason }}</div>
      </div>
      <div class="form-group adv-block">
        <label class="adv-toggle">
          <input type="checkbox" v-model="showAdvanced" :disabled="training" />
          自定义参数（L3 专家微调：批次 / 轮数 / 学习率 / 优化器 / 训练增强）
        </label>
        <span v-if="suggesting" class="suggest-status">
          <span class="loading-spinner"></span> 分析环境并推荐参数...
        </span>
        <span v-else-if="suggestReason" class="suggest-status">✓ 已自动推荐（展开可手动微调）</span>
      </div>
      <div v-if="showAdvanced">
        <div class="grid" style="grid-template-columns: repeat(3, 1fr);">
          <div class="form-group">
            <label>训练轮数</label>
            <input v-model.number="trainForm.epochs" type="number" :disabled="training" />
          </div>
          <div class="form-group">
            <label>图片尺寸</label>
            <input v-model.number="trainForm.imgsz" type="number" :disabled="training" />
          </div>
          <div class="form-group">
            <label>批次大小</label>
            <input v-model.number="trainForm.batch" type="number" placeholder="-1 表示自动" :disabled="training" />
            <small>提示：-1 表示根据显存自动计算最佳值（推荐），或手动设置如 24、32、48</small>
          </div>
        </div>
        <div class="grid adv-grid" style="grid-template-columns: repeat(4, 1fr);">
        <div class="form-group">
          <label>学习率 lr0</label>
          <input v-model.number="trainForm.lr0" type="number" step="0.0001" :disabled="training" />
          <small>初始学习率，越大收敛越快但易震荡</small>
        </div>
        <div class="form-group">
          <label>优化器</label>
          <select v-model="trainForm.optimizer" :disabled="training">
            <option value="auto">auto（自动）</option>
            <option value="SGD">SGD</option>
            <option value="Adam">Adam</option>
            <option value="AdamW">AdamW</option>
          </select>
          <small>auto 按模型规格自动选择</small>
        </div>
        <div class="form-group">
          <label>权重衰减</label>
          <input v-model.number="trainForm.weight_decay" type="number" step="0.0001" :disabled="training" />
          <small>正则化，防止过拟合</small>
        </div>
        <div class="form-group">
          <label>早停轮数 patience</label>
          <input v-model.number="trainForm.patience" type="number" min="0" :disabled="training" />
          <small>验证指标连续 N 轮不涨则停止（0 = 关闭）</small>
        </div>
        <!-- 数据加载进程数：默认 0（容器内最稳），但 GPU 会一直等 CPU 读图，
             大几千张图时慢到 8 倍。这里放出来让用户按机器情况自己调。 -->
        <div class="form-group">
          <label>
            数据加载进程 workers
            <span
              class="hint-dot"
              title="Dataloader 进程数。0=单进程（容器里最稳，但 GPU 常常在等数据）；多进程预取在数据集大时能快数倍。改这个不影响模型精度，只影响速度。"
            >?</span>
          </label>
          <select v-model.number="trainForm.workers" :disabled="training">
            <option :value="null">自动（容器内实际为 0）</option>
            <option :value="0">0 — 单进程（最稳）</option>
            <option :value="2">2 进程</option>
            <option :value="4">4 进程</option>
            <option :value="6">6 进程</option>
            <option :value="8">8 进程</option>
          </select>
          <small :class="{ 'warn-text': workersSpeedHint.warn }">{{ workersSpeedHint.text }}</small>
          <!-- 自动档且图片多时，把后端按规模算出的推荐值给个一键入口，
               省得用户只能凭手感猜数字 -->
          <button
            v-if="(trainForm.workers === null || trainForm.workers === undefined)
              && suggestParamsRes?.workers && resourceEstimate.imageCount > 2000"
            type="button"
            class="link-btn"
            :disabled="training"
            @click="applyRecommendedWorkers"
          >采用推荐值 {{ suggestParamsRes.workers }}</button>
        </div>
        <!-- B-65 数据增强策略：仅 L3 高级模式暴露；留空不传，沿用 ultralytics 默认值 -->
        <div class="augment-block" style="grid-column: 1 / -1; margin-top: 14px;">
          <div style="font-weight: 600; margin-bottom: 8px;">数据增强策略（留空 = 沿用 ultralytics 默认）</div>
          <div class="grid adv-grid" style="grid-template-columns: repeat(4, 1fr);">
            <!-- L2b（拍板 K14 §3.4a）：mosaic/mixup/copy_paste/perspective/close_mosaic 分类增强管线不消费
                 （ClassificationDataset 不读这些键，无效被忽略），classify 态条件渲染隐藏；
                 切回 detect/segment/obb 原样恢复。crop_fraction 是 ultralytics 8.3.251 已移除的僵尸键
                 （cfg removed_keys 静默丢弃），全 task 移除输入框，提交时统一不传（见 sanitizeTrainParams）。 -->
            <div v-if="!isClassifySelected" class="form-group">
              <label>Mosaic 概率</label>
              <input v-model.number="trainForm.mosaic" type="number" step="0.1" min="0" max="1" placeholder="1.0" :disabled="training" />
              <small>多图拼接增强 (0~1)</small>
            </div>
            <div v-if="!isClassifySelected" class="form-group">
              <label>MixUp 概率</label>
              <input v-model.number="trainForm.mixup" type="number" step="0.1" min="0" max="1" placeholder="0.0" :disabled="training" />
              <small>图像混合增强 (0~1)</small>
            </div>
            <div v-if="!isClassifySelected" class="form-group">
              <label>Copy-Paste 概率</label>
              <input v-model.number="trainForm.copy_paste" type="number" step="0.1" min="0" max="1" placeholder="0.0" :disabled="training" />
              <small>实例复制粘贴 (0~1)</small>
            </div>
            <div class="form-group">
              <label>垂直翻转 flipud</label>
              <input v-model.number="trainForm.flipud" type="number" step="0.1" min="0" max="1" placeholder="0.0" :disabled="training" />
              <small>上下翻转概率 (0~1)</small>
            </div>
            <div v-if="!isClassifySelected" class="form-group">
              <label>透视 perspective</label>
              <input v-model.number="trainForm.perspective" type="number" step="0.0001" min="0" max="0.001" placeholder="0.0" :disabled="training" />
              <small>透视畸变比例</small>
            </div>
            <div class="form-group">
              <label>随机擦除 erasing</label>
              <input v-model.number="trainForm.erasing" type="number" step="0.1" min="0" max="0.9" placeholder="0.4" :disabled="training" />
              <small>随机擦除概率</small>
            </div>
            <div v-if="!isClassifySelected" class="form-group">
              <label>收尾关 Mosaic</label>
              <input v-model.number="trainForm.close_mosaic" type="number" step="1" min="0" placeholder="10" :disabled="training" />
              <small>最后 N 轮关 Mosaic (0=不关)</small>
            </div>
            <!-- L2b：auto_augment 自由文本改下拉（全 task）。ultralytics 只认空/randaugment/augmix/autoaugment，
                 其它字符串 ValueError 训练启动即崩（检测同样崩，K14 §3.2 已证）。存量档案的其它值
                 以 disabled 的「自定义(原值)」项兼容展示，不崩、也选不了新非法值。 -->
            <div class="form-group">
              <label>自动增强策略 auto_augment</label>
              <select v-model="trainForm.auto_augment" :disabled="training">
                <option value="">关闭（默认，留空不传）</option>
                <option value="randaugment">randaugment</option>
                <option value="augmix">augmix</option>
                <option value="autoaugment">autoaugment</option>
                <option v-if="legacyAutoAugment" :value="legacyAutoAugment" disabled>自定义({{ legacyAutoAugment }})</option>
              </select>
              <small>{{ legacyAutoAugment ? '历史档案存有非标准值（ultralytics 不识别，会导致训练报错），请改选上方合法项' : '仅支持这几种策略；非法值会导致训练启动报错，已改为下拉防误填' }}</small>
            </div>
          </div>
        </div>
      </div>
      <!-- L2b（拍板 K14 §3.4a）：回忆集混训/困难样本/空白样本抽样对 classify 无效
           （后端 _merge_training_extras 仅 not is_classify 执行），classify 态整块条件渲染隐藏 -->
      <div v-if="!isClassifySelected" class="adv-enhance">
        <div class="form-group">
          <label class="check-line">
            <input type="checkbox" v-model="trainForm.recall_enabled" :disabled="training" />
            回忆集混训（增量训练防遗忘）
          </label>
          <small>从历史难例库抽取 {{ Math.round(recallRatio * 100) }}% 数据，防止模型遗忘旧场景。</small>
          <input id="recall_ratio" v-model.number="recallRatio" type="range" min="0.05" max="0.3" step="0.05" :disabled="training || !trainForm.recall_enabled" />
        </div>
        <div class="form-group">
          <label for="hard_ratio">困难样本比例 {{ trainForm.hard_sample_ratio }}</label>
          <input id="hard_ratio" v-model.number="trainForm.hard_sample_ratio" type="range" min="0" max="0.5" step="0.01" :disabled="training" />
          <small>从该模型困难样本库按比例抽样并入训练（0 = 关闭，默认）</small>
        </div>
        <div class="form-group">
          <label for="bg_ratio">空白样本抽样比例 {{ trainForm.background_sample_ratio }}</label>
          <input id="bg_ratio" v-model.number="trainForm.background_sample_ratio" type="range" min="0" max="0.5" step="0.01" :disabled="training" />
          <small>空白样本库（负样本）抽样比例（0 = 关闭，默认 5%）</small>
        </div>
      </div>
      <!-- §3.2.1 从零训练入口：仅 L3 高级模式底部提供 -->
      <div class="l3-block">
        <a class="scratch-link" href="javascript:void(0)" @click="confirmScratchInit">
          强制从零初始化
        </a>
      </div>
      </div>
      <div v-if="suggestReason" class="suggest-reason">{{ suggestReason }}</div>
      <div class="train-actions">
        <button @click="startTraining" :disabled="training || preparingWeight || !trainForm.dataset_id">
          <span v-if="training || preparingWeight" class="loading-spinner"></span>
          {{ training ? '训练中...' : (preparingWeight ? '准备权重中（仅首次下载）...' : '开始训练') }}
        </button>
        <!-- B-18：显式保存训练配置到 localStorage，切页/刷新不丢 -->
        <button @click="saveTrainFormConfig" :disabled="training" class="secondary">保存配置</button>
      </div>
    </div>

    <div class="card">
      <h2>训练任务列表</h2>
      <button @click="loadJobs()" :disabled="loadingJobs" class="secondary">
        <span v-if="loadingJobs" class="loading-spinner"></span>
        {{ loadingJobs ? '加载中...' : '刷新' }}
      </button>
      <div v-if="loadingJobs && !jobs.length" class="loading-state">
        <span class="loading-spinner large"></span>
        <span>加载任务列表...</span>
      </div>
      <div v-else class="jobs-list">
        <div v-for="job in jobs" :key="job.job_id" class="job-item">
          <div class="job-head">
            <h3 class="job-name" @click="openJobFiles(job.job_id)" title="点击查看任务文件">{{ jobTitle(job) }}</h3>
            <span class="job-pill" :class="'jp-' + jobPillKey(job.status)">{{ jobStatusText(job.status) }}</span>
          </div>
          <p>任务id: {{ job.job_id }}&nbsp;|&nbsp;模型: {{ (job.model_name || '').split(/[\\/]/).pop() }}&nbsp;|&nbsp;{{ job.epochs }} 轮&nbsp;|&nbsp;Img {{ job.imgsz }}&nbsp;|&nbsp;Batch {{ job.batch }}</p>
          <p>节点: {{ job.gpu_index != null && job.gpu_index !== undefined ? 'GPU ' + job.gpu_index : '自动选择' }}&nbsp;|&nbsp;启动: {{ new Date(job.created_at).toLocaleString() }}&nbsp;|&nbsp;训练时长: {{ jobDuration(job) }}<template v-if="job.workers != null">&nbsp;|&nbsp;加载进程: {{ job.workers }}</template></p>
          <p class="job-badges">
            <span v-if="job.gpu_abnormal" class="gpu-abnormal-badge" title="GPU 利用率持续过低，系统自动停止训练">⚠️ GPU 异常熔断</span>
            <span v-if="job.early_stopped" class="early-stop-badge" title="模型已收敛，系统自动提前停止训练以节省资源">✓ 已完成（早停）</span>
            <span v-if="job.migration?.enabled" class="migration-badge"
                  :title="`跨代迁移训练：${job.migration.source_architecture} → ${job.migration.target_architecture}`">
              🔄 迁移 {{ job.migration.source_architecture }} → {{ job.migration.target_architecture }}
            </span>
          </p>
          <div v-if="job.status === 'running'" class="job-progress">
            <div class="progress-bar">
              <div class="progress-fill" :style="{ width: jobProgress[job.job_id]?.percent + '%' }">
                <span v-if="jobProgress[job.job_id]?.has && jobProgress[job.job_id].percent > 0" class="progress-fill-text">
                  {{ jobProgress[job.job_id].percent }}%
                </span>
              </div>
            </div>
            <div class="progress-meta">
              <span v-if="jobProgress[job.job_id]?.has">
                Epoch {{ jobProgress[job.job_id].current }} / {{ jobProgress[job.job_id].total }}
              </span>
              <span v-else>等待训练启动...</span>
              <span class="progress-percent" v-if="jobProgress[job.job_id]?.has">{{ jobProgress[job.job_id].percent }}%</span>
            </div>
            <div class="progress-meta">
              <span class="progress-last" :class="{ warn: isStale(job.job_id) }">
                {{ lastActivityText(job.job_id) }}
              </span>
            </div>
            <!-- 迷你曲线（Sparkline）：实时渲染 mAP 走势，无需进入详情页 -->
            <div v-if="sparkPts(job)" class="spark-wrap">
              <span class="spark-label">mAP 走势</span>
              <svg class="spark" :viewBox="'0 0 100 26'" preserveAspectRatio="none">
                <polyline :points="sparkPts(job)" fill="none" stroke="#8e44ad" stroke-width="1.4" />
                <circle v-for="(pt, i) in sparkDots(job)" :key="i" :cx="pt.x" :cy="pt.y" r="1.5" fill="#6c2d82" />
              </svg>
            </div>
            <div v-if="jobProgress[job.job_id]?.lossLine" class="loss-line">{{ jobProgress[job.job_id].lossLine }}</div>
          </div>
          <p v-if="job.model_id">模型ID: {{ job.model_id }}
            <span v-if="modelMetaOf(job.model_id)">
              <span :class="'gk-badge gk-' + modelMetaOf(job.model_id).status">{{ gkStatusText(modelMetaOf(job.model_id)) }}</span>
              <span v-if="modelMetaOf(job.model_id).business" class="gk-version">业务: {{ bizLabel(modelMetaOf(job.model_id).business) }}</span>
              <span v-if="modelMetaOf(job.model_id).version" class="gk-version">版本: {{ modelMetaOf(job.model_id).version }}</span>
            </span>
          </p>
          <details v-if="gkReportOf(job.model_id)" class="gk-report">
            <summary>🛡️ 模型守门员评估报告</summary>
            <div class="gk-report-body">
              <div class="gk-report-text">{{ gkReportOf(job.model_id)!.report }}</div>
              <div v-if="gkReportOf(job.model_id)!.regressed_classes?.length" class="gk-regressed">
                退化类别: <span v-for="c in gkReportOf(job.model_id)!.regressed_classes" :key="c" class="gk-regressed-item">{{ c }}</span>
              </div>
            </div>
          </details>
          <p v-if="job.base_model_id">基础模型: {{ job.base_model_id }}</p>
          <p v-if="job.resume_count">续训次数: {{ job.resume_count }}</p>
          <p v-if="job.stopped_at">中断时间: {{ new Date(job.stopped_at).toLocaleString() }}</p>
          <p v-if="job.failed_at">失败时间: {{ new Date(job.failed_at).toLocaleString() }}</p>
          <p v-if="job.crashed_at">崩溃时间: {{ new Date(job.crashed_at).toLocaleString() }}</p>
          <p v-if="job.status === 'stopped'" style="color: #2ecc71; font-weight: bold;">✓ 可恢复训练</p>
          <p v-else-if="job.resume_count > 0" style="color: #2ecc71; font-weight: bold;">✓ 已恢复训练</p>
          <div class="job-actions">
            <!-- 主按钮（每行唯一，最高频操作） -->
            <button
              v-if="job.status === 'running'"
              @click="stopJob(job.job_id)" type="button" class="secondary"
              :disabled="stoppingJob === job.job_id"
            >
              <span v-if="stoppingJob === job.job_id" class="loading-spinner"></span>
              {{ stoppingJob === job.job_id ? '停止中...' : '停止' }}
            </button>
            <button
              v-else-if="job.status !== 'running' && (job.status === 'stopped' || job.status === 'failed' || job.status === 'crashed' || job.can_resume)"
              @click="resumeJob(job.job_id)" type="button" class="secondary"
              :disabled="resumingJob === job.job_id"
            >
              <span v-if="resumingJob === job.job_id" class="loading-spinner"></span>
              {{ resumingJob === job.job_id ? '恢复中...' : '继续训练' }}
            </button>
            <button
              v-else-if="job.status === 'failed' || job.status === 'crashed'"
              @click="retrainJob(job)" type="button" class="primary"
              :disabled="retrainingJob === job.job_id"
            >
              <span v-if="retrainingJob === job.job_id" class="loading-spinner"></span>
              {{ retrainingJob === job.job_id ? '重新训练中...' : '重新训练' }}
            </button>
            <!-- 次要操作收纳至 ⋯ 菜单（§2.2 操作收敛） -->
            <div class="job-more">
              <button type="button" class="ghost job-more-btn" @click="toggleJobMore(job.job_id)">⋯</button>
              <div v-if="jobMoreOpen === job.job_id" class="job-more-menu" @click.self="jobMoreOpen = ''">
                <button v-if="job.status === 'failed' || job.status === 'crashed'" type="button" class="job-more-item" @click="showFailureDialog(job)">失败原因</button>
                <button type="button" class="job-more-item" @click="openJobFiles(job.job_id)">查看文件</button>
                <router-link v-if="job.model_id" :to="`/models/${job.model_id}`" class="job-more-item link">查看模型</router-link>
                <button type="button" class="job-more-item danger" @click="deleteJobItem(job.job_id)" :disabled="deletingJob === job.job_id">
                  {{ deletingJob === job.job_id ? '删除中...' : '删除' }}
                </button>
              </div>
            </div>
          </div>
        </div>
        <div v-if="jobs.length === 0" class="empty-state">
          暂无训练任务
        </div>
      </div>
    </div>

    <!-- 任务文件浏览器弹窗 -->
    <div v-if="jobFiles" class="job-files-mask" @click.self="closeJobFiles">
      <div class="job-files-dialog">
        <div class="viewer-header">
          <h3>任务文件 - {{ jobFiles.job_id }}</h3>
          <div class="viewer-header-actions">
            <button class="secondary" :disabled="jobExporting" @click="exportJobFiles">
              <span v-if="jobExporting" class="loading-spinner"></span>
              {{ jobExporting ? '打包中...' : '⬇ 导出文件夹(zip)' }}
            </button>
            <button class="secondary viewer-close" @click="closeJobFiles">关闭</button>
          </div>
        </div>
        <div class="viewer-section-title">文件夹结构</div>
        <div v-if="jobFilesLoading" class="loading-state">
          <span class="loading-spinner large"></span>
          <span>加载任务文件...</span>
        </div>
        <div v-else-if="jobTree" class="viewer-tree">
          <FolderTree
            :nodes="jobTree.children"
            :depth="0"
            :expanded="jobTreeExpanded"
            @toggle-dir="toggleJobDir"
            @open-file="openJobFile"
          />
        </div>
        <div v-else class="empty-state">暂无输出文件</div>
        <div v-if="jobFiles?.log_file" class="job-log-link">
          <button class="secondary" @click="openJobFile({ name: '训练日志', path: jobFiles.log_file, ext: '.log', type: 'file' })">
            📄 查看训练日志
          </button>
        </div>
      </div>
    </div>

    <!-- 文件内容预览弹窗 -->
    <div v-if="jobFilePreview" class="file-preview-mask" @click.self="closeJobFilePreview">
      <div class="file-preview-dialog">
        <div class="viewer-header">
          <h3>{{ jobFilePreview.name }}</h3>
          <div class="viewer-header-actions">
            <a class="secondary" :href="'/prod-api/static/' + jobFilePreview.path" :download="jobFilePreview.name">⬇ 下载原文件</a>
            <button class="secondary viewer-close" @click="closeJobFilePreview">关闭</button>
          </div>
        </div>
        <div v-if="jobFilePreviewIsImage" class="file-preview-img-wrap">
          <img :src="'/prod-api/static/' + jobFilePreview.path" @error="handleFileImgError" />
        </div>
        <div v-else-if="jobFilePreviewIsText" class="text-preview-wrap">
          <pre class="file-preview-text">{{ jobFilePreviewContent || '加载中...' }}</pre>
        </div>
        <div v-else class="binary-file-note">
          该文件为二进制格式（{{ jobFilePreview.ext }}），不支持在线预览，请点击上方「下载原文件」获取。
        </div>
      </div>
    </div>

    <!-- 训练失败原因弹窗（面向客户的可读说明 + 操作步骤） -->
    <div v-if="failureModal" class="job-files-mask" @click.self="closeFailureDialog">
      <div class="job-files-dialog failure-dialog">
        <div class="viewer-header">
          <h3>
            <span class="fail-emoji">🛑</span> 训练未成功
          </h3>
          <button class="secondary viewer-close" @click="closeFailureDialog">关闭</button>
        </div>
        <div class="failure-body">
          <div class="fail-title">{{ failureModal.title }}</div>
          <div class="fail-reason">{{ failureModal.reason }}</div>
          <div v-if="failureModal.failedAt" class="fail-time">失败时间：{{ failureModal.failedAt }}</div>
          <div v-if="failureModal.steps && failureModal.steps.length" class="fail-steps">
            <div class="fail-steps-title">建议这样操作：</div>
            <ol>
              <li v-for="(s, i) in failureModal.steps" :key="i">{{ s }}</li>
            </ol>
          </div>
          <details class="fail-log">
            <summary>查看原始错误信息（技术人员用）</summary>
            <pre class="fail-log-text">{{ failureModal.rawError || '（无详细日志）' }}</pre>
          </details>
        </div>
      </div>
    </div>
  </div>
</template>

<script setup lang="ts">
import { ref, reactive, computed, onMounted, onUnmounted, onActivated, onDeactivated, watch } from 'vue'
import { useRouter, useRoute } from 'vue-router'
import { createTrainJob, listTrainJobs, deleteTrainJob, resumeTrainJob, getTrainJobTree, suggestTrainParams, inferBusiness, listGpus, prepareWeights, type TrainJobRequest } from '@/api/train'
import { listModels, uploadPretrainedPt, listCustomModels } from '@/api/models'
import { listDatasets, mergeDatasets } from '@/api/datasets'
import { dsTitle } from '@/utils/dsDisplay'
import { subscribeLogsSSE, pollLogsTail, getLogLines } from '@/api/logs'
import FolderTree from '@/components/FolderTree.vue'
import { useLogStore } from '@/store/logs'
import { useTrainStore } from '@/store/train'
import { showAlert, showConfirm } from '@/composables/useDialog'
import { showToast } from '@/utils/toast'

const logStore = useLogStore()
// 训练任务与进度提到 store：退出页面再进来时先画上次的结果，
// 不再整页骨架屏 + 进度条归零（数据源仍是服务器，多设备看到的是一致的）
const trainStore = useTrainStore()

const trainForm = ref<TrainJobRequest>({
  dataset_id: '',
  version: 'v1',
  model_name: 'yolov8n.pt',
  epochs: 10,
  imgsz: 640,
  batch: 32,  // 默认批次 32；-1 表示自动（后端归一化也为 32）
  base_model_id: undefined,
  business: 'general',
  gpu_index: null,  // null = 自动选择 GPU
  workers: null,    // null = 自动（容器内为 0）；手动可设 0/2/4/6/8
  // 1.5/1.6 训练增强：样本池抽样 + 回忆集混训
  hard_sample_ratio: 0,   // 困难样本抽样默认关闭（0），用户按需开启
  background_sample_ratio: 0.05,
  // 2.4 跨代迁移训练：目标架构（如 yolov8s.pt），与源模型架构不同时自动迁移
  migration_target_model: undefined,
  recall_enabled: false  // 回忆集混训默认关闭，需在 L3 专家微调中手动开启
})

// 回忆集混训抽取比例（L3 滑块 5%~30%，默认 10%）
const recallRatio = ref(0.1)

// 阶段1.3（训练任务聚合）：默认单选（点哪个选哪个）；
// 只有点「合并为新数据集」进入 mergeMode 后才允许多选切换（第一个选中者为主数据集）
const selectedDatasetIds = ref<string[]>([])
const mergeMode = ref(false)
// 退出多选模式：只保留主数据集（第一个选中），避免残留一堆旧选中项
const exitMergeMode = () => {
  mergeMode.value = false
  const main = trainForm.value.dataset_id || selectedDatasetIds.value[0] || ''
  selectedDatasetIds.value = main ? [main] : []
  trainForm.value.dataset_id = main
}
// 阶段1.4（雪球）：自动带入同业务「未完成训练」数据集
const aggregateIncomplete = ref(false)
const isDsSelected = (id: string) => selectedDatasetIds.value.includes(id)

// 业务/算法场景：模型按业务隔离存储与守门员对比
const businessScenes = [
  { value: 'general', label: '通用目标检测' },
  { value: 'pedestrian', label: '行人检测' },
  { value: 'vehicle', label: '车辆 / 车牌' },
  { value: 'defect', label: '工业缺陷检测' },
  { value: 'package', label: '包裹 / 物流' }
]
const bizLabel = (v: string) => businessScenes.find(b => b.value === v)?.label || v

// 任务状态中文文案（§2.2 任务列表状态色块）
const JOB_STATUS_TEXT: Record<string, string> = {
  running: '训练中', queued: '排队中', completed: '已完成',
  failed: '失败', crashed: '崩溃', stopped: '已停止',
  ready: '就绪', evaluating: '评估中'
}
const jobStatusText = (s: string) => JOB_STATUS_TEXT[s] || s
// 四色状态映射：done(绿 完成) / run(蓝 训练·排队) / fail(红 失败·崩溃) / stop(橙 已停止)
const jobPillKey = (status: string): string => {
  if (status === 'completed' || status === 'ready') return 'done'
  if (status === 'failed' || status === 'crashed') return 'fail'
  if (status === 'stopped') return 'stop'
  return 'run'
}

// 任务卡守门员状态：通过 job.model_id 在模型列表中找到对应模型入库状态
const modelMetaOf = (modelId: string) => {
  return models.value.find((m: any) => m.model_id === modelId)
}

// ===== 任务卡 Sparkline（§2.2：mAP 走势迷你曲线，无需进详情页） =====
// 数据源：任务/关联模型的 training_metrics.training_history.metrics_mAP50_95
const sparkHistory = (job: any): number[] => {
  const th = job?.training_metrics?.training_history
    || job?.training_history
    || modelMetaOf(job.model_id)?.training_metrics?.training_history
  const arr = th?.metrics_mAP50_95 || th?.metrics_mAP50 || []
  return (Array.isArray(arr) ? arr : []).filter((v: any) => typeof v === 'number' && isFinite(v))
}
const sparkRange = (vals: number[]) => {
  const min = Math.min(...vals)
  const max = Math.max(...vals)
  return { min, max, span: (max - min) || 1 }
}
const sparkPts = (job: any): string => {
  const vals = sparkHistory(job)
  if (vals.length < 2) return ''
  const { min, span } = sparkRange(vals)
  return vals.map((v, i) => {
    const x = (i / (vals.length - 1)) * 100
    const y = 24 - ((v - min) / span) * 22
    return `${x.toFixed(1)},${y.toFixed(1)}`
  }).join(' ')
}
const sparkDots = (job: any) => {
  const vals = sparkHistory(job)
  if (vals.length < 2) return []
  const { min, span } = sparkRange(vals)
  return vals.map((v, i) => ({
    x: (i / (vals.length - 1)) * 100,
    y: 24 - ((v - min) / span) * 22
  }))
}

// ⋯ 更多操作菜单（§2.2 操作收敛）：每次仅展开一个任务
const jobMoreOpen = ref('')
const toggleJobMore = (jobId: string) => {
  jobMoreOpen.value = jobMoreOpen.value === jobId ? '' : jobId
}
const gkReportOf = (modelId: string) => {
  return modelMetaOf(modelId)?.gatekeeper
}
const gkStatusText = (meta: any) => {
  switch (meta?.status) {
    case 'production_ready': return meta.override ? '生产就绪（人工覆盖）' : '✅ 生产就绪'
    case 'rejected': return '❌ 已淘汰（未入生产）'
    case 'superseded': return '⚠️ 已退役（被新版本替代）'
    case 'training': return '⏳ 训练中'
    case 'evaluating': return '🔍 评估中'
    default: return meta?.status || '未知状态'
  }
}

// 训练节点：服务器 GPU 列表
const gpus = ref<{ index: number; name: string; total_gb: number; free_gb: number }[]>([])
const cudaAvailable = ref(true)

const loadGpus = async () => {
  try {
    const res = await listGpus()
    cudaAvailable.value = res.cuda_available
    gpus.value = res.gpus || []
  } catch (e) {
    // 旧后端无此接口时静默降级：保持"自动选择"
    cudaAvailable.value = true
    gpus.value = []
  }
}

// 高级参数：L3 专家微调默认折叠；选中数据集+模型后 L2 会自动推荐并回填，展开可手动微调
const showAdvanced = ref(false)
// §3.2.1 强制从零初始化：仅 L3 高级模式底部提供入口，需二次确认；
// 确认后关闭预训练权重开关（不提交新字段，后端仍以 model_name 作为架构参考）
const confirmScratchInit = async () => {
  if (training.value) return
  const ok = await showConfirm(
    '强制从零初始化后，将不使用任何预训练权重，模型权重随机初始化开始训练。\n收敛更慢、最终精度可能偏低，仅当迁移/微调出现问题时使用。确定继续？',
    '从零初始化'
  )
  if (ok) {
    pretrainEnabled.value = false
    pretrainSource.value = 'universal'
    migrationEnabled.value = false
    trainForm.value.base_model_id = undefined
    trainForm.value.migration_target_model = undefined
  }
}
const suggesting = ref(false)
const suggestReason = ref('')
// 2.2 黄金参数（L2 只读展示）：公式结果 + 推荐参数快照
const suggestGolden = ref<any | null>(null)
const suggestParamsRes = ref<any | null>(null)
// 三层分档（基准/白银/黄金）：点击某档即应用其 批次/学习率/轮数 到表单
const suggestTiers = ref<any[]>([])
const activeTier = ref('golden')
const applyTier = (tier: any) => {
  if (!tier) return
  activeTier.value = tier.key
  trainForm.value.batch = tier.batch
  trainForm.value.epochs = tier.epochs
  if (trainForm.value.lr0 !== undefined) trainForm.value.lr0 = tier.lr0
  showToast('已应用「' + tier.label + '」档参数（可继续手动微调）', 'info', 4000)
}
let suggestTimer: any = null

// ===== L2 资源预估（§2.1 智能推荐区：Workers / 预计耗时 / 显存占用） =====
// 显存锚点（yolov8n@640@batch32 ≈ 4GB，按规格/批次/尺寸线性外推）
const SCALE_MEM: Record<string, number> = { t: 0.7, n: 1, s: 1.5, m: 2.5, b: 2, c: 3, l: 4, e: 8, x: 6 }
const resourceEstimate = computed(() => {
  const res = suggestParamsRes.value
  const cnt: number = res?.dataset?.image_count ?? 0
  const epochs = trainForm.value.epochs || 10
  const batch = trainForm.value.batch && trainForm.value.batch > 0 ? trainForm.value.batch : 32
  const imgsz = trainForm.value.imgsz || 640
  const m = /(?:yolo)(\d+)([a-z]*?)([tnslmxbce])\.pt/i.exec(trainForm.value.model_name || '') || []
  const scale = (m[3] || 'n').toLowerCase()
  const isGpu = res?.device?.type === 'cuda'
  // 显存 ≈ 锚点 × 规格系数 × (batch/32) × (imgsz/640)²
  const mem = Math.max(1, Math.round((4 * (SCALE_MEM[scale] ?? 1) * (batch / 32) * Math.pow(imgsz / 640, 2)) * 10) / 10)
  // 耗时 ≈ 轮数 × 每轮步数 × 单步耗时（GPU≈0.18s / CPU≈1.2s）
  const steps = Math.max(1, Math.ceil(cnt / batch))
  const secPerStep = isGpu ? 0.18 : 1.2
  return {
    imageCount: cnt,
    time: fmtDuration(steps * epochs * secPerStep),
    mem,
    totalGpu: isGpu ? (res?.device?.vram_gb ?? 0) : 0
  }
})
function fmtDuration(sec: number): string {
  const s = Math.max(1, Math.round(sec))
  if (s >= 3600) return `约 ${Math.floor(s / 3600)} 小时 ${Math.round((s % 3600) / 60)} 分`
  if (s >= 60) return `约 ${Math.round(s / 60)} 分钟`
  return `约 ${s} 秒`
}
// Workers：用户是否手动改过。改过之后不再被自动推荐覆盖
// （否则切一次数据集 / 换个模型就把手动调的值冲掉，用户会以为没生效）
const workersTouched = ref(false)
watch(() => trainForm.value.workers, (v) => {
  // 推荐逻辑写入时也会触发；用 suggestParamsRes 是否在填充来区分太脆弱，
  // 改为：只有当值不是当前推荐值时才认定是用户手动改的
  const rec = suggestParamsRes.value?.workers
  if (v !== null && v !== undefined && v !== rec) workersTouched.value = true
})

// Workers：YOLO 数据加载工作进程数
// 「自动」档位下容器内实际会跑 0（单进程）。这里不假装给个数字，
// 而是显示后端按数据集规模算出的推荐值，让用户知道「自动 = 慢，推荐 = 多少」。
const workersValue = computed(() => {
  if (trainForm.value.workers !== null && trainForm.value.workers !== undefined) {
    return String(trainForm.value.workers)
  }
  const rec = suggestParamsRes.value?.workers
  return rec === undefined || rec === null ? '0（自动）' : `0（推荐 ${rec}）`
})

// Workers 提示：默认自动时明确告知代价，并把推荐值摆出来让用户一键采用。
// 注意不写死「建议调到 N」—— 共享服务器上可用 CPU 核数随时变，
// 具体数值由后端按数据集规模推荐，用户可自行上下调。
const workersSpeedHint = computed(() => {
  const w = trainForm.value.workers
  const cnt = resourceEstimate.value.imageCount
  if (w === null || w === undefined) {
    const rec = suggestParamsRes.value?.workers
    if (cnt > 2000) {
      return {
        text: `当前是「自动」，容器内实际按单进程跑：${cnt} 张图每轮都要重新读盘，`
          + 'GPU 会有大量时间空等。'
          + (rec ? `按本数据集规模推荐 ${rec} 进程（右侧问号可看依据），可点下方按钮采用。` : '')
          + '这是共享服务器，实际能开到多少取决于当时空闲 CPU 核。',
        warn: true
      }
    }
    return {
      text: '自动 = 容器内按单进程跑（最稳）。图少时影响不大，'
        + '图多时建议手动选个多进程值。',
      warn: false
    }
  }
  if (w === 0) {
    return {
      text: cnt > 2000
        ? `单进程：${cnt} 张图时每轮要从磁盘重新读图，GPU 会有大量时间空等。`
          + '调到多少取决于当时机器上还有多少空闲 CPU 核（这是共享服务器），'
          + '建议先按默认再逐步往上加，并观察单轮耗时是否下降。'
        : '单进程：最稳，容器环境不易崩溃',
      warn: cnt > 2000
    }
  }
  return {
    text: `多进程预取：通常快 ${Math.min(8, Math.round(w / 0.9))} 倍以上；不影响精度，只影响速度`,
    warn: false
  }
})

// 一键采用后端推荐值（默认 aut 时的小按钮，避免用户只能凭手感瞎选）
const applyRecommendedWorkers = () => {
  const rec = suggestParamsRes.value?.workers
  if (!rec) {
    showToast('还没有拿到推荐值，请先选择数据集', 'info', 3000)
    return
  }
  trainForm.value.workers = rec
  showToast(`已将数据加载进程设为推荐值 ${rec}`, 'success', 2400)
}

// ===== 预训练权重开关（§3.2.1 从零训练 / §3.2.2 跨代迁移入口二） =====
// 勾选「启用预训练权重」→ 二选一来源：
//   universal（通用预训练）= 内置 YOLO 权重 / 自定义导入 .pt
//   business（指定业务模型）= 从算法库历史最佳继续训练（含跨代迁移入口）
// 关闭开关 = 强制从零初始化（随机权重，无任何预训练）
const pretrainEnabled = ref(true)
const pretrainSource = ref<'universal' | 'business'>('universal')
// 从算法库详情页「发起训练」跳转时带入的库 id（?library_root_id=xxx）：
// 优先级最高；未带入时由主数据集的归属推导（见 effectiveLibraryRootId）
const presetLibraryRootId = ref('')
const isBusinessPretrain = computed(
  () => pretrainEnabled.value && pretrainSource.value === 'business'
)

const models = ref<any[]>([])
// 数据集归属的算法库（库根记录 id）：导入页必选；老数据没写过该字段时退化到它挂的模型 id。
// 悬空 id（模型记录已删除）不认，交给后端按基座模型推导，避免凭空生成一个新库
const datasetLibraryId = (ds: any): string => {
  const id = ds?.library_root_id || ds?.model_id || ''
  if (!id) return ''
  return models.value.some((m: any) => (m.library_root_id || m.model_id) === m.model_id && m.model_id === id)
    ? id : ''
}
const libraryNameOf = (id: string): string => {
  if (!id) return ''
  const m = models.value.find((x: any) => x.model_id === id)
  return m?.display_name || m?.model_code || id
}
// 主数据集（trainForm.dataset_id）归属的库
const primaryLibraryId = computed(() => {
  const main = datasets.value.find((d: any) => d.dataset_id === trainForm.value.dataset_id)
  return main ? datasetLibraryId(main) : ''
})
// 本次产出的归属库：库详情页带入的库优先，其次按主数据集归属推导
const effectiveLibraryRootId = computed(() => presetLibraryRootId.value || primaryLibraryId.value)
const effectiveLibraryName = computed(() => libraryNameOf(effectiveLibraryRootId.value))
// 多数据集聚合训练时，归属以主数据集为准；列出属于其它库的数据集用于页面提示
const crossLibraryDatasets = computed(() => {
  const root = effectiveLibraryRootId.value
  if (!root || selectedDatasetIds.value.length <= 1) return []
  return datasets.value.filter(
    (d: any) => selectedDatasetIds.value.includes(d.dataset_id) && datasetLibraryId(d) !== root
  )
})
// 可作为"继续训练的已有模型"的选项：排除算法库的空白占位记录（它没有权重文件，选了必然报错）
// 批次3 新增⑥：选中数据集后按其 task 过滤（classify 只显分类模型，detect/segment/obb 各显自己
// 的类型）；类型判不出的（老档案无 task 字段）归「未知」仍显示，不误藏；未选数据集显示全部。
const baseModelOptions = computed(() => {
  const all = models.value.filter((m: any) => !m.empty)
  const t = selectedDatasetTask.value
  if (!t) return all
  return all.filter((m: any) => {
    const mt = String(m?.task || '').trim().toLowerCase()
    return !mt || mt === t
  })
})
// 下拉标题：业务名优先（display_name > name > model_id 原样保底）
const modelOptTitle = (m: any): string => {
  const dn = String(m?.display_name || '').trim()
  const nm = String(m?.name || '').trim()
  return dn || nm || String(m?.model_id || '')
}
// 后缀：[v{N} · ]N 类[ · 状态]；active/其它状态用日期代替状态
const modelOptSuffix = (m: any): string => {
  const parts: string[] = []
  const v = String(m?.version || '').trim()
  if (v) parts.push(v)
  parts.push(`${m?.classes?.length || 0} 类`)
  const st = String(m?.status || '')
  const stTxt = st === 'production_ready' ? '生产可用'
    : st === 'superseded' ? '已被替代'
    : st === 'rejected' ? '未通过' : ''
  if (stTxt) parts.push(stTxt)
  else {
    const d = String(m?.created_at || '').slice(0, 10)
    if (d) parts.push(d)
  }
  return parts.join(' · ')
}
// 「当前选择」显示：能在业务模型列表里找到就显业务名，找不到保持 model_name 原样
const currentModelLabel = computed(() => {
  const hit = baseModelOptions.value.find((m: any) => m.model_id === trainForm.value.model_name)
  return hit ? modelOptTitle(hit) : trainForm.value.model_name
})
const datasets = ref<any[]>([])
// 卡片网格分页（与标注页一致）：已标注数据集几十个，一次铺满会把「创建训练任务」卡片拉得很长。
// 这里只切分渲染范围；多选状态 selectedDatasetIds 是全量的，不受分页影响。
const dsPageSize = ref(10)          // 每页条数，默认 10
const dsPage = ref(1)               // 当前页（1-based）
const DS_PAGE_SIZES = [10, 20, 30, 50]
const dsPageCount = computed(() => Math.max(1, Math.ceil(datasets.value.length / dsPageSize.value)))
const pagedDatasets = computed(() => {
  const start = (dsPage.value - 1) * dsPageSize.value
  return datasets.value.slice(start, start + dsPageSize.value)
})
// 某个数据集落在第几页；不在列表里返回 0
const dsPageOf = (id: string) => {
  const i = datasets.value.findIndex((d: any) => d.dataset_id === id)
  return i < 0 ? 0 : Math.floor(i / dsPageSize.value) + 1
}
// 分页后避免「已选 N 个」但当前页一个选中卡片都看不到（URL 预选 / 恢复配置 / 刷新数据）：
// 仅当当前页完全没有选中项时才跳到主数据集所在页，避免刷新打断正在翻页的用户。
const ensureSelectedVisible = () => {
  if (!selectedDatasetIds.value.length) return
  const visible = pagedDatasets.value.some((d: any) => selectedDatasetIds.value.includes(d.dataset_id))
  if (visible) return
  const p = dsPageOf(selectedDatasetIds.value[0])
  if (p) dsPage.value = p
}
// 换页大小回到第 1 页；数据集减少时收敛页码（不无条件回第 1 页，避免刷新把多选用户踢走）
watch(dsPageSize, () => { dsPage.value = 1 })
watch(dsPageCount, (n) => { if (dsPage.value > n) dsPage.value = n })
const loadingDatasets = ref(false)
const loadingModels = ref(false)
const loadingJobs = ref(false)
const stoppingJob = ref<string | null>(null)
const resumingJob = ref<string | null>(null)
const deletingJob = ref<string | null>(null)
const retrainingJob = ref<string | null>(null)

// YOLO 版本配置
const yoloVersions = {
  v5: { 
    name: 'YOLOv5', 
    models: [
      { size: 'n', name: 'Nano (最快)' },
      { size: 's', name: 'Small' },
      { size: 'm', name: 'Medium' },
      { size: 'l', name: 'Large' },
      { size: 'x', name: 'XLarge (最准)' }
    ]
  },
  v8: { 
    name: 'YOLOv8', 
    models: [
      { size: 'n', name: 'Nano (最快)' },
      { size: 's', name: 'Small' },
      { size: 'm', name: 'Medium' },
      { size: 'l', name: 'Large' },
      { size: 'x', name: 'XLarge (最准)' }
    ]
  },
  v9: { 
    name: 'YOLOv9', 
    models: [
      { size: 't', name: 'Tiny (最快)' },
      { size: 's', name: 'Small' },
      { size: 'm', name: 'Medium' },
      { size: 'c', name: 'Compact' },
      { size: 'e', name: 'Extended (最准)' }
    ]
  },
  v10: { 
    name: 'YOLOv10', 
    models: [
      { size: 'n', name: 'Nano (最快)' },
      { size: 's', name: 'Small' },
      { size: 'm', name: 'Medium' },
      { size: 'b', name: 'Balanced' },
      { size: 'l', name: 'Large' },
      { size: 'x', name: 'XLarge (最准)' }
    ]
  },
  v11: {
    name: 'YOLO11',
    models: [
      { size: 'n', name: 'Nano (最快)' },
      { size: 's', name: 'Small' },
      { size: 'm', name: 'Medium' },
      { size: 'l', name: 'Large' },
      { size: 'x', name: 'XLarge (最准)' }
    ]
  }
}

// ===== 批次3 新增⑥：官方基座权重按数据集任务类型过滤 =====
// 规则：选中数据集 task=classify → 只显 -cls 系列；detect/segment/obb → 只显各自系列；
// 未选数据集 → 显示全部（现状）。分类官方权重走与现有官方权重同款的
// generateModelName → prepare-weights / ensure_local_base_weights 镜像下载缓存机制。
// ultralytics 官方分类资产只有 v8/v11 两代（v5/v9/v10 无 -cls 发布），如实只列这两代。
const CLS_VERSION_KEYS = ['v8', 'v11'] as const
// 当前主数据集的任务类型（未选/未知 → ''，不过滤）
const selectedDatasetTask = computed((): string => {
  if (!trainForm.value.dataset_id) return ''
  const ds = datasets.value.find((d: any) => d.dataset_id === trainForm.value.dataset_id)
  if (!ds) return ''
  const t = String(ds?.task || '').trim().toLowerCase()
  return ['detect', 'segment', 'obb', 'classify'].includes(t) ? t : ''
})
// 按任务生成官方权重名（与 generateModelName 同规则，加任务后缀）
const officialNameFor = (version: string, size: string, task: string): string => {
  const base = version === 'v11' ? `yolo11${size}` : `yolo${version}${size}`
  const suffix = task === 'classify' ? '-cls' : task === 'segment' ? '-seg' : task === 'obb' ? '-obb' : ''
  return `${base}${suffix}.pt`
}
// YOLO 版本下拉：分类只列有官方 -cls 资产的版本；其余任务/未选集不变
const versionOptions = computed(() => {
  const entries = Object.entries(yoloVersions)
  if (selectedDatasetTask.value === 'classify') {
    return entries.filter(([k]) => (CLS_VERSION_KEYS as readonly string[]).includes(k))
  }
  return entries
})

const selectedVersion = ref<keyof typeof yoloVersions>('v8')
const selectedModelSize = ref('n')
// 2.4 跨代迁移训练：目标架构选择（仅微调模式展示）+ 源架构提示
const migrationEnabled = ref(false)
const migrationTargetVersion = ref<keyof typeof yoloVersions>('v8')
const migrationTargetSize = ref('n')
const migrationTargetName = computed(() => {
  const v = migrationTargetVersion.value === 'v11' ? 'yolo11' : `yolo${migrationTargetVersion.value}`
  return `${v}${migrationTargetSize.value}.pt`
})

// ===== 训练配置持久化（B-18）：保存按钮 + localStorage =====
// 用户诉求：点"保存配置"后，切换页面 / 刷新浏览器都不丢配置，再次进入自动回填。
// 注意：持久化是显式动作（用户点了保存才算数），不做隐式自动覆盖。
const TRAIN_FORM_KEY = 'yolo-train-form-v1'

const saveTrainFormConfig = () => {
  try {
    const snapshot = {
      trainForm: trainForm.value,
      recallRatio: recallRatio.value,
      selectedDatasetIds: selectedDatasetIds.value,
      aggregateIncomplete: aggregateIncomplete.value,
      migrationEnabled: migrationEnabled.value
    }
    localStorage.setItem(TRAIN_FORM_KEY, JSON.stringify(snapshot))
    showToast('训练配置已保存，切换页面/刷新后自动恢复', 'success')
  } catch (e: any) {
    showToast('保存配置失败: ' + (e?.message || e), 'error', 4000)
  }
}

const restoreTrainFormConfig = () => {
  try {
    const raw = localStorage.getItem(TRAIN_FORM_KEY)
    if (!raw) return false
    const saved = JSON.parse(raw)
    if (saved?.trainForm && typeof saved.trainForm === 'object') {
      // 只合并不缺失，避免旧存档缺字段时把新增默认值冲掉
      trainForm.value = { ...trainForm.value, ...saved.trainForm }
    }
    if (typeof saved?.recallRatio === 'number') recallRatio.value = saved.recallRatio
    if (Array.isArray(saved?.selectedDatasetIds)) {
      const savedIds = saved.selectedDatasetIds.filter((x: any) => typeof x === 'string')
      // 旧版是多选模式，存档可能残留多个选中项；单选化后只恢复主数据集那一个，
      // 否则一进训练页就高亮一堆旧数据集，用户还得逐个点掉
      const main = trainForm.value.dataset_id
      selectedDatasetIds.value = main && savedIds.includes(main) ? [main] : savedIds.slice(0, 1)
      trainForm.value.dataset_id = selectedDatasetIds.value[0] || ''
    }
    if (typeof saved?.aggregateIncomplete === 'boolean') aggregateIncomplete.value = saved.aggregateIncomplete
    if (typeof saved?.migrationEnabled === 'boolean') migrationEnabled.value = saved.migrationEnabled
    return true
  } catch {
    // 存档损坏直接忽略，保持默认值
    return false
  }
}

// 自定义导入的 .pt 预训练模型
const customModels = ref<any[]>([])
const customSelectedPath = ref('')
// L3：是否已手选自定义权重（下拉选中即真值）。仅通用预训练来源下消费：
// 为真时版本/大小两下拉置灰（拼名逻辑零改动，watch 本就有 !customSelectedPath 保护），
// 选回「使用上方 YOLO 预训练模型」（''）即时恢复。全 task 一致生效。
const manualWeightSelected = computed(() => !!customSelectedPath.value)
const uploadingPt = ref(false)
const ptFile = ref<HTMLInputElement | null>(null)

// L2b（拍板 K14 §3.4a）：当前主数据集是否分类态——增强参数条件渲染 / L2 口径文案的统一开关。
// detect/segment/obb/未选集 → false，所有控件与 HEAD 一致。
const isClassifySelected = computed(() => selectedDatasetTask.value === 'classify')

// L2b（拍板 K14 §2.5c）：classify 态「显示未识别权重」开关。默认 false=只显 -cls；
// 勾上放行 task=''（文件名判不出类型）的项，兜底命名不规范的合法分类权重。
// 仅 classify 分支消费该开关，detect/segment/obb 与未选集全显兜底逻辑零改动。
const showUnknownClassifyWeights = ref(false)

// 批次3 新增⑥：自定义权重按数据集类型过滤（接口 task 字段=文件名特征判定；
// ''=未知仍显示，不误藏；未选数据集显示全部）
// L2b：classify 态收紧未知放行（拍板 §2.5c），勾选「显示未识别权重」后才放行 ''。
const filteredCustomModels = computed(() => {
  const t = selectedDatasetTask.value
  if (!t) return customModels.value
  if (t === 'classify') {
    return customModels.value.filter((cm: any) => {
      const ct = String(cm?.task || '').trim().toLowerCase()
      return ct === 'classify' || (showUnknownClassifyWeights.value && !ct)
    })
  }
  return customModels.value.filter((cm: any) => {
    const ct = String(cm?.task || '').trim().toLowerCase()
    return !ct || ct === t
  })
})

// L2b：存量档案兼容——auto_augment 已改下拉（全 task），旧 localStorage/任务档案若存了
// 非标准值，以 disabled 的「自定义(原值)」项展示；用户只能改选合法项，不能再输入新非法值。
const AUTO_AUGMENT_LEGAL = ['', 'randaugment', 'augmix', 'autoaugment']
const legacyAutoAugment = computed(() => {
  const v = String(trainForm.value.auto_augment ?? '')
  return v && !AUTO_AUGMENT_LEGAL.includes(v) ? v : ''
})

// 当前版本的模型列表
const currentVersionModels = computed(() => {
  return yoloVersions[selectedVersion.value]?.models || []
})

// 生成模型名称（批次3 新增⑥：按选中数据集任务类型带 -cls/-seg/-obb 后缀；
// 未选数据集/检测时与 HEAD 生成的名字逐字一致）
const generateModelName = () => {
  return officialNameFor(selectedVersion.value, selectedModelSize.value, selectedDatasetTask.value)
}

// 监听版本和大小变化，更新 model_name（或迁移目标架构）
// 保护：已选自定义导入权重时，改版本/大小不得覆盖用户选择（实测曾把 yolov8s.pt
// 悄悄换回官方 yolov8m.pt）。要回官方权重，请在自定义下拉选「使用上方 YOLO 预训练模型」。
watch([selectedVersion, selectedModelSize], () => {
  if (pretrainSource.value === 'universal' && !customSelectedPath.value) {
    trainForm.value.model_name = generateModelName()
  }
})
watch([migrationTargetVersion, migrationTargetSize], () => {
  if (migrationEnabled.value) {
    trainForm.value.migration_target_model = migrationTargetName.value
  }
})
// 指定业务模型：已选源模型的架构（如 yolov5s），用于迁移提示；computed 保证自动选中也能生效
const selectedBaseArch = computed(() => {
  if (!isBusinessPretrain.value || !trainForm.value.base_model_id) return ''
  const m = models.value.find((x: any) => x.model_id === trainForm.value.base_model_id)
  if (m?.architecture_name) return `${m.architecture_name}${m.model_scale || ''}`
  // 兜底：从血缘/基座文件名提取架构（如 yolov8n.pt → yolov8n），与后端 _model_architecture 一致
  const src = m?.lineage?.base_model || m?.model_name || m?.filename || ''
  return (/(yolov?\d+[a-z]*?)([nslmxbce])\.pt/i.exec(src) || []).slice(1, 3).join('') || ''
})
// 退出"指定业务模型"来源（切回通用预训练 / 关闭预训练）时，清空源模型与迁移设置（§3.2.2）
watch(isBusinessPretrain, (on) => {
  if (!on) {
    migrationEnabled.value = false
    trainForm.value.migration_target_model = undefined
    trainForm.value.base_model_id = undefined
  }
})

// 监听版本变化，重置模型大小为默认值
watch(selectedVersion, (newVersion) => {
  const models = yoloVersions[newVersion]?.models
  if (models && models.length > 0) {
    selectedModelSize.value = models[0].size
  }
})

// ===== 批次3 新增⑥：切换数据集任务类型时，把权重选择对齐到该类型 =====
// 只做「类型不匹配才调整」，类型相同/未选集时不碰用户选择（检测行为与 HEAD 一致）。
watch(selectedDatasetTask, (t) => {
  // L2b：切数据集回到 classify 态时重置「显示未识别权重」开关，保证默认只显 -cls
  if (t === 'classify') showUnknownClassifyWeights.value = false
  if (!t || pretrainSource.value !== 'universal') return
  // 官方版本：分类只有 v8/v11 有 -cls 资产，其它版本收敛到 v8
  if (t === 'classify' && !(CLS_VERSION_KEYS as readonly string[]).includes(selectedVersion.value)) {
    selectedVersion.value = 'v8'
  }
  // 自定义权重：已选权重类型与数据集不匹配 → 优先自动换成过滤列表里第一个同类型权重
  // （零功能损失：用户仍能用自己上传的权重）；没有同类型可用才清回官方。未知类型不动，不误藏。
  if (customSelectedPath.value) {
    const cm = customModels.value.find((x: any) => x.path === customSelectedPath.value)
    const ct = String(cm?.task || '').trim().toLowerCase()
    if (ct && ct !== t) {
      const alt = filteredCustomModels.value.find((x: any) => String(x?.task || '').toLowerCase() === t)
      if (alt) {
        customSelectedPath.value = alt.path
        trainForm.value.model_name = alt.path
        showToast(`已选自定义权重与数据集类型不匹配，已自动切换为 ${alt.filename}`, 'info', 4000)
      } else {
        customSelectedPath.value = ''
        trainForm.value.model_name = generateModelName()
        showToast('已选自定义权重与数据集类型不匹配，已切回官方预训练权重', 'info', 4000)
      }
    }
  }
  if (!customSelectedPath.value) {
    trainForm.value.model_name = generateModelName()
  }
})

// ===== 自动推荐训练参数 =====
// 根据硬件（GPU显存）与数据集规模推荐参数并回填表单；支持手动修改
const fetchSuggest = async () => {
  if (!trainForm.value.dataset_id) return
  suggesting.value = true
  try {
    const res = await suggestTrainParams(
      trainForm.value.dataset_id,
      trainForm.value.version || 'v1',
      isBusinessPretrain.value ? trainForm.value.base_model_id : undefined,
      // 2.4 迁移训练：按目标架构（大小）套用黄金参数 Batch/LR 公式
      isBusinessPretrain.value
        ? (migrationEnabled.value ? trainForm.value.migration_target_model : undefined)
        : trainForm.value.model_name
    )
    if (res?.params) {
      const p = res.params
      trainForm.value.epochs = p.epochs
      trainForm.value.imgsz = p.imgsz
      trainForm.value.batch = p.batch
      trainForm.value.lr0 = p.lr0
      trainForm.value.optimizer = p.optimizer
      trainForm.value.weight_decay = p.weight_decay
      trainForm.value.patience = p.patience
      // 数据加载进程数：用户手动选过就尊重他的选择，否则跟随推荐
      // （切数据集 / 换模型都会重新推荐，无脑覆盖会把手动调过的值冲掉）
      if (!workersTouched.value && p.workers !== undefined && p.workers !== null) {
        trainForm.value.workers = p.workers
      }
      suggestReason.value = res.reason || ''
      // 2.2：黄金参数 L2 只读展示（CPU/不可用时为 null）
      suggestGolden.value = res.golden || null
      // 三层分档（基准/白银/黄金）：后端 golden.tiers 为计算快照
      const tiersObj = res.golden?.tiers || null
      suggestTiers.value = tiersObj ? Object.values(tiersObj) : []
      // 表单当前值对应哪一档（batch 最接近者），用于默认高亮
      if (suggestTiers.value.length) {
        const cur = p.batch
        activeTier.value = suggestTiers.value
          .slice().sort((a: any, b: any) =>
            Math.abs(a.batch - cur) - Math.abs(b.batch - cur))[0]?.key || 'golden'
      }
      suggestParamsRes.value = res.params || null
    }
  } catch (e: any) {
    // 推荐失败不打断用户操作，保留当前值
    console.error('获取推荐参数失败:', e)
    const detail = e?.response?.data?.detail || e?.message || '网络异常'
    suggestReason.value = `自动推荐失败（已保留当前参数）：${detail}`
  } finally {
    suggesting.value = false
  }
}

// 数据集/版本/模型/微调开关变化 → 防抖自动推荐
watch(
  [
    () => trainForm.value.dataset_id,
    () => trainForm.value.version,
    () => trainForm.value.model_name,
    () => trainForm.value.base_model_id,
    // 2.4 迁移目标架构变化 → 重新推荐（黄金参数按目标模型大小计算）
    () => trainForm.value.migration_target_model,
    isBusinessPretrain
  ],
  () => {
    clearTimeout(suggestTimer)
    suggestTimer = setTimeout(fetchSuggest, 400)
  }
)

// ===== 业务场景自动分配 =====
// 选中数据集后，按数据集类别名（data.yaml names）自动推断业务/算法类型并回填，
// 无需手动选择；识别不准时仍可手动切换下拉。切换数据集/数据集版本会重新推断。
const autoAssignedBiz = ref('')
const autoAssignBusiness = async () => {
  if (!trainForm.value.dataset_id) {
    autoAssignedBiz.value = ''
    return
  }
  try {
    const res = await inferBusiness(trainForm.value.dataset_id, trainForm.value.version || 'v1')
    if (res?.business) {
      trainForm.value.business = res.business
      autoAssignedBiz.value = bizLabel(res.business)
    } else {
      autoAssignedBiz.value = ''
    }
  } catch (e: any) {
    console.error('自动分配业务场景失败:', e)
    autoAssignedBiz.value = ''
  }
}
watch(
  [() => trainForm.value.dataset_id, () => trainForm.value.version],
  () => autoAssignBusiness()
)

// ===== 微调模型自动匹配 =====
// 勾选「基于已有模型微调」时，按当前数据集的业务/算法类型（由类别名自动推断，
// 无需数据集命名规则）自动默认选中同业务已训练的生产模型（版本最高者）；
// 若无匹配则保持空，等待手动选择。
const pickScope = ref('')          // 已自动匹配过的 数据集:版本:业务 范围，避免重复请求
const autoPickInfo = ref('')       // 自动匹配结果提示
let autoPickTimer: any = null
const numOfVersion = (ver: any) => {
  const s = String(ver ?? '')
  if (!s.startsWith('v')) return 0
  const n = parseFloat(s.slice(1))
  return isNaN(n) ? 0 : n
}
const autoPickBaseModel = async () => {
  const datasetId = trainForm.value.dataset_id
  const version = trainForm.value.version || 'v1'
  if (!isBusinessPretrain.value || !datasetId) return
  const biz = trainForm.value.business || (await (async () => {
    try {
      const res = await inferBusiness(datasetId, version)
      return res?.business || ''
    } catch (e: any) {
      console.error('推断业务失败:', e)
      return ''
    }
  })())
  if (!biz) return
  if (pickScope.value === `${datasetId}:${version}:${biz}`) return
  pickScope.value = `${datasetId}:${version}:${biz}`
  if (!models.value.length) {
    try { await loadModels() } catch (e) { return }
  }
  // 从算法库详情页进来时，只在本库的版本里挑基座（产出会归入本库，不该借别的库的权重）
  const inScope = (m: any) => presetLibraryRootId.value
    ? (m.library_root_id || m.model_id) === presetLibraryRootId.value
    : m.business === biz
  // 批次3 新增⑥：自动匹配也按数据集任务类型过滤（未知类型不过滤，不误藏）
  const dsTask = selectedDatasetTask.value
  const candidates = models.value.filter(
    (m: any) => !m.empty && inScope(m) && m.status === 'production_ready'
      && (!dsTask || !String(m?.task || '').trim() || String(m.task).trim().toLowerCase() === dsTask)
  ).sort((a: any, b: any) => numOfVersion(b.version) - numOfVersion(a.version))
  if (candidates.length) {
    trainForm.value.base_model_id = candidates[0].model_id
    autoPickInfo.value = `✓ 已自动匹配${presetLibraryRootId.value ? '本算法库' : `同业务「${bizLabel(biz)}」`}的已训练模型 ${candidates[0].model_id}（可改选其它）`
  } else {
    autoPickInfo.value = presetLibraryRootId.value
      ? '本算法库暂无可选为基座的版本，将直接以官方预训练权重训练并归入本库'
      : `同业务「${bizLabel(biz)}」暂无已训练的生产模型，可手动选择任意模型`
  }
}
watch(
  [isBusinessPretrain, () => trainForm.value.dataset_id, () => trainForm.value.version],
  () => {
    clearTimeout(autoPickTimer)
    autoPickTimer = setTimeout(autoPickBaseModel, 300)
  }
)

const loadDatasets = async () => {
  loadingDatasets.value = true
  try {
    const result = await listDatasets()
    // 只显示已标注的数据集
    datasets.value = (result.datasets || []).filter((d: any) => d.annotated)
  } catch (error: any) {
    console.error('加载数据集失败:', error)
    if (!error?.__toastShown) showToast('加载数据集失败: ' + (error.response?.data?.detail || error.message), 'error', 4000)
  } finally {
    loadingDatasets.value = false
    // 数据刷新后把「已选」数据集所在页带出来（仅当前页看不到时才跳）
    ensureSelectedVisible()
  }
}

// 获取数据集准备状态
const getDatasetStatus = (dataset: any) => {
  if (dataset.status === 'prepared') return '已准备'
  if (dataset.status === 'uploaded') return '已上传'
  return dataset.status || '未知'
}

// 数据集卡片的任务类型徽标（与标注页同一口径）：detect/segment/obb/classify → 检测/分割/旋转框/分类。
// 训练页要按任务选模型（yolov8n-obb.pt 等），卡片上直接标出来免得选错。
// 批次3 修复④：补 classify 徽标「分类」（此前分类集被错标「目标检测」）。
const taskOf = (ds: any): 'detect' | 'segment' | 'obb' | 'classify' => {
  const t = String(ds?.task || '').trim().toLowerCase()
  return t === 'segment' || t === 'obb' || t === 'classify' ? t : 'detect'
}
const TASK_BADGE: Record<string, string> = { detect: '目标检测', segment: '实例分割', obb: '旋转框检测', classify: '分类' }
const taskBadgeLabel = (ds: any) => TASK_BADGE[taskOf(ds)]

// 检查数据集是否已准备（允许 prepared 和 uploaded 状态）
const isDatasetPrepared = (dataset: any) => {
  // 封板中止（类别与算法库字典冲突等）：产物 data.yaml 没生成，选了也训练不了
  if (dataset.seal_skipped_reason) return false
  return dataset.status === 'prepared' || dataset.status === 'uploaded'
}

// 卡片式选择数据集：
// - 平时（非合并模式）= 单选，点哪个就是哪个，替换掉之前的选中，不会残留多选；
// - 合并模式 = 多选切换（点击加入/取消；第一个选中者为主数据集，用于模型/版本推断与训练提交）
const selectDataset = (ds: any) => {
  if (!isDatasetPrepared(ds)) {
    // 封板中止的具体原因直接说清楚，别让用户对着英文报错猜
    const skip = String(ds.seal_skipped_reason || '')
    showToast(
      skip
        ? '该数据集封板中止，未生成训练产物：' + skip.split('\n').slice(0, 2).join(' ')
        : '该数据集尚未准备，请先在"数据集"页面执行"准备/封板"操作',
      'info', 6000
    )
    return
  }
  if (!mergeMode.value) {
    // 单选：直接替换，之前的选中自动取消
    selectedDatasetIds.value = [ds.dataset_id]
    trainForm.value.dataset_id = ds.dataset_id
    return
  }
  const idx = selectedDatasetIds.value.indexOf(ds.dataset_id)
  if (idx >= 0) {
    // 取消选择
    selectedDatasetIds.value.splice(idx, 1)
  } else {
    // 加入选中
    selectedDatasetIds.value.push(ds.dataset_id)
  }
  // 主数据集 = 第一个选中（用于模型/版本推断与训练提交）
  trainForm.value.dataset_id = selectedDatasetIds.value[0] || ''
}

// 合并数据集（方案 B）：选中 ≥2 且全部就绪 → 合并为持久新数据集，成功后刷新并自动选中它
const merging = ref(false)
// 合并时按图片 MD5 精确去重（默认开：防同图混进 train/test 数据泄漏；MD5 零误杀）
const mergeDedup = ref(true)
const canMerge = computed(() =>
  selectedDatasetIds.value.length >= 2 &&
  selectedDatasetIds.value.every((id: string) => {
    const d = datasets.value.find((x: any) => x.dataset_id === id)
    return d && isDatasetPrepared(d)
  })
)
const mergeSelected = async () => {
  if (!canMerge.value) return
  merging.value = true
  try {
    const ids = [...selectedDatasetIds.value]
    const first = datasets.value.find((d: any) => d.dataset_id === ids[0])
    const libraryRootId = first?.library_root_id || first?.model_id || null
    const libName = first ? libraryNameOf(libraryRootId) : ''
    const displayName = (libName ? libName + '合并' : '合并数据集') + `（${ids.length}源）`
    const res = await mergeDatasets(ids, libraryRootId, displayName, mergeDedup.value)
    const dedupN = Number(res.dedup_skipped || 0)
    const conflictN = (res.dedup_label_conflicts || []).length
    showToast(
      `已合并为「${res.display_name}」：${res.total_images} 张图、${res.unified_names.length} 类`
      + (dedupN ? `，自动去重 ${dedupN} 张相同图片` : '')
      + (conflictN ? `（其中 ${conflictN} 张两份标注不一致，已保留先选源那份）` : '')
      + '。可直接开始训练',
      'info', 6000
    )
    await loadDatasets()
    // 自动选中新合并的数据集（旧源保留，不覆盖），并退出多选模式回到单选
    selectedDatasetIds.value = [res.dataset_id]
    trainForm.value.dataset_id = res.dataset_id
    mergeMode.value = false
  } catch (e: any) {
    const detail = e?.response?.data?.detail || e?.message || '未知错误'
    showToast('合并失败：' + detail, 'error', 6000)
  } finally {
    merging.value = false
  }
}

// 加载已上传的自定义模型；若客户上传过模型（且尚未手动选择），默认优先使用它，
// 未上传任何模型时才保持内置预训练模型（首次使用时镜像下载并缓存）
let autoPickedCustom = false
const loadCustomModels = async () => {
  try {
    const result = await listCustomModels()
    customModels.value = result.models || []
    // 默认用客户上传的模型（仅页面进入第一次生效，后续尊重用户手动选择）
    // 批次3：默认挑选走按类型过滤后的列表（分类集不会默认选中检测权重）
    const pickList = filteredCustomModels.value
    if (!autoPickedCustom && !isBusinessPretrain.value && pickList.length) {
      autoPickedCustom = true
      customSelectedPath.value = pickList[0].path
      trainForm.value.model_name = pickList[0].path
    }
    // 若当前选中了已存在的自定义模型，保持状态
    if (customSelectedPath.value && !customModels.value.some(cm => cm.path === customSelectedPath.value)) {
      customSelectedPath.value = ''
      trainForm.value.model_name = generateModelName()
    }
    // 批次3：已选自定义权重被类型过滤隐藏时清掉选择，避免下拉显示与实选不一致
    if (customSelectedPath.value && !filteredCustomModels.value.some((cm: any) => cm.path === customSelectedPath.value)) {
      customSelectedPath.value = ''
      trainForm.value.model_name = generateModelName()
    }
  } catch (error: any) {
    console.error('加载自定义模型失败:', error)
  }
}

// L2b：classify 态下勾选/取消「显示未识别权重」后，若当前已选权重被过滤隐藏，
// 与 loadCustomModels 同口径清掉选择回落官方权重（取消勾选时可能把已选的未知项藏掉）
watch(filteredCustomModels, (list) => {
  if (customSelectedPath.value && !list.some((cm: any) => cm.path === customSelectedPath.value)) {
    customSelectedPath.value = ''
    trainForm.value.model_name = generateModelName()
  }
})

// 处理用户选择的 .pt 文件并上传
const handlePtFile = async (event: any) => {
  const file = event.target.files?.[0]
  if (!file) return
  if (!file.name.endsWith('.pt')) {
    showToast('仅支持 .pt 格式的模型权重文件', 'info', 4000)
    return
  }
  uploadingPt.value = true
  try {
    const result = await uploadPretrainedPt(file)
    await loadCustomModels()
    // 自动选中刚上传的模型
    customSelectedPath.value = result.path
    trainForm.value.model_name = result.path
    showToast('模型导入成功: ' + result.filename, 'info', 4000)
  } catch (error: any) {
    if (!error?.__toastShown) showToast('模型导入失败: ' + (error.response?.data?.detail || error.message), 'error', 4000)
  } finally {
    uploadingPt.value = false
    event.target.value = ''
  }
}

// 选择自定义模型
const onSelectCustomModel = () => {
  if (customSelectedPath.value) {
    trainForm.value.model_name = customSelectedPath.value
  } else {
    trainForm.value.model_name = generateModelName()
  }
}

const router = useRouter()
const route = useRoute()
const training = ref(false)
// 训练前准备权重（镜像下载缓存）的进行中标记，用于按钮提示
const preparingWeight = ref(false)
const currentJobId = ref<string | null>(null)
// UX-7 任务卡标题 = 数据集名 · 模型文件名（basename）；job_id 改由下方元信息行首段「任务id:」展示，灰小字副标题已去掉
const jobTitle = (job: any) => {
  const ds = datasets.value.find((d: any) => d.dataset_id === job.dataset_id)
  const model = (job.model_name || '').split(/[\\/]/).pop()
  return (ds ? dsTitle(ds) : job.dataset_id) + ' · ' + (model || '未知模型')
}
let eventSource: EventSource | null = null
let pollInterval: any = null
// 记住"当前正在看哪个任务的实时日志"，切走时关掉 SSE/轮询、切回时按它重新订阅
let currentLogJobId: string | null = null

// 任务列表与逐任务进度都存在 pinia（store/train.ts），组件卸载后仍保留：
// 切到别的页面再回来，列表和进度条立刻可见，不会被清空重来。
// 这里只是把 store 的响应式状态引进来用，模板不用改。
const jobs = computed(() => trainStore.jobs)
const jobProgress = computed(() => trainStore.jobProgress)
// 每个任务独立的轮询定时器
const jobPollers = new Map<string, any>()
// 每个任务独立的日志偏移量
const jobOffsets = new Map<string, number>()
// 每秒跳动一次，用于实时显示"最后更新 X 秒前"（判断训练是否卡住）
const nowTick = ref(Date.now())
let nowTimer: any = null

// 训练时长：已完成用 completed_at - created_at；进行中/排队中实时用 nowTick - created_at
const jobDuration = (job: any): string => {
  const start = job?.created_at ? new Date(job.created_at).getTime() : 0
  if (!start) return '—'
  const end = job?.completed_at
    ? new Date(job.completed_at).getTime()
    : ['running', 'training', 'pending', 'queued'].includes(job?.status)
      ? nowTick.value
      : job?.failed_at ? new Date(job.failed_at).getTime()
        : job?.stopped_at ? new Date(job.stopped_at).getTime()
          : job?.crashed_at ? new Date(job.crashed_at).getTime()
            : nowTick.value
  const sec = Math.max(0, Math.floor((end - start) / 1000))
  const h = Math.floor(sec / 3600)
  const m = Math.floor((sec % 3600) / 60)
  const s = sec % 60
  if (h > 0) return `${h}时${m}分${s}秒`
  if (m > 0) return `${m}分${s}秒`
  return `${s}秒`
}

// 去除 ANSI 转义码
const stripAnsi = (text: string): string => text.replace(/\x1B\[[0-9;]*[mK]/g, '')

// 可选数值字段：这些项留空表示「沿用默认」，不能把空字符串发给后端。
// v-model.number 在用户清空输入框时给的是 ""（不是 null），而 Pydantic 对
// Optional[float] 收到 "" 会直接报 float_parsing → 整个训练提交 422，
// 用户只清空了一个增强项、却连训练都发不出去，且报错信息看不出是哪个字段。
// 实测确认：mosaic='' / copy_paste='' / close_mosaic='' 三种都会 422。
const OPTIONAL_NUM_FIELDS = [
  'lr0', 'weight_decay', 'patience', 'gpu_index', 'workers',
  'mosaic', 'mixup', 'copy_paste', 'flipud', 'fliplr',
  'hsv_h', 'hsv_s', 'hsv_v', 'degrees', 'translate', 'scale', 'shear',
  'perspective', 'erasing', 'crop_fraction', 'close_mosaic',
  'hard_sample_ratio', 'background_sample_ratio'
] as const

const sanitizeTrainParams = (p: TrainJobRequest): TrainJobRequest => {
  const out: any = { ...p }
  for (const k of OPTIONAL_NUM_FIELDS) {
    const v = out[k]
    // 空字符串 / null 一律视为「不传」，交给后端与脚本用默认值
    if (v === '' || v === null) out[k] = undefined
  }
  // 必填数值项被清空时回落到安全默认，避免整体 422
  if (out.epochs === '' || out.epochs == null) out.epochs = 10
  if (out.imgsz === '' || out.imgsz == null) out.imgsz = 640
  if (out.batch === '' || out.batch == null) out.batch = 32
  // 文本框清空 = 关闭该项增强，不能传空字符串（argparse 会收到 --auto-augment ''）
  if (out.auto_augment === '') out.auto_augment = undefined
  // L2b：classify 态不传检测专属/分类无效的增强键与样本池参数（控件已隐藏，但 localStorage
  // 存档可能残留旧值；后端对分类本就忽略，这里统一不传保持请求干净）。detect 态零改动。
  if (isClassifySelected.value) {
    for (const k of ['mosaic', 'mixup', 'copy_paste', 'perspective', 'close_mosaic',
      'hard_sample_ratio', 'background_sample_ratio'] as const) {
      out[k] = undefined
    }
    out.recall_enabled = false
  }
  // L2b：crop_fraction 是 ultralytics 8.3.251 已移除的僵尸键（任何 task 都被静默丢弃），
  // 输入框已全 task 移除，提交统一不传（含旧存档残留值）。
  out.crop_fraction = undefined
  return out as TrainJobRequest
}

const startTraining = async () => {
  if (!trainForm.value.dataset_id) {
    showToast('请选择数据集', 'info', 4000)
    return
  }
  
  // 检查数据集是否已准备
  const selectedDataset = datasets.value.find(ds => ds.dataset_id === trainForm.value.dataset_id)
  if (selectedDataset && selectedDataset.status === 'uploaded') {
    showToast('数据集尚未准备（prepare）。请先在数据集上传页面执行"准备"操作后再开始训练。', 'info', 4000)
    return
  }
  
  if (isBusinessPretrain.value && !trainForm.value.base_model_id) {
    showToast('请选择要用作预训练权重的业务模型', 'info', 4000)
    return
  }
  
  training.value = true
  try {
    // 训练前先确保预训练权重已本地化（镜像下载缓存），避免启动阶段联网下载卡顿。
    // 自定义导入/微调模型本就是本地路径，命中缓存秒返；下载失败不阻断（训练脚本内仍有镜像/官方兜底）。
    // 2.4 跨代迁移：预下载"目标架构"权重（迁移训练将以目标架构建模）
    const toPrepare =
      (!isBusinessPretrain.value && trainForm.value.model_name?.endsWith('.pt') &&
       !trainForm.value.model_name.includes('/') && !trainForm.value.model_name.includes('\\'))
        ? trainForm.value.model_name
        : (migrationEnabled.value && trainForm.value.migration_target_model?.endsWith('.pt')
            ? trainForm.value.migration_target_model : undefined)
    if (toPrepare) {
      preparingWeight.value = true
      try {
        await prepareWeights(toPrepare)
      } catch (e: any) {
        console.warn('权重预下载失败，将由训练脚本兜底:', e?.message || e)
      } finally {
        preparingWeight.value = false
      }
    }
    const params: TrainJobRequest = {
      ...trainForm.value,
      base_model_id: isBusinessPretrain.value ? trainForm.value.base_model_id : undefined,
      // 2.4 跨代迁移训练：仅指定业务模型且开启迁移时透传目标架构
      migration_target_model: (isBusinessPretrain.value && migrationEnabled.value)
        ? trainForm.value.migration_target_model : undefined,
      // 阶段1.3/1.4：多选聚合 + 未完成回收
      dataset_ids: selectedDatasetIds.value.length > 1 ? [...selectedDatasetIds.value] : undefined,
      aggregate_incomplete: aggregateIncomplete.value ? true : undefined,
      // 算法库归属：库详情页发起训练时带入，否则由主数据集的归属推导，使产出成为该库的新版本
      library_root_id: effectiveLibraryRootId.value || undefined
    }
    
    const result = await createTrainJob(sanitizeTrainParams(params))
    currentJobId.value = result.job_id
    // 阶段1.3：聚合训练结果提示
    if (result.aggregated && result.aggregation) {
      showToast(
        `训练任务已启动！聚合 ${result.aggregation.dataset_count} 个数据集、` +
        `${result.aggregation.unified_names.length} 类统一命名空间、` +
        `${result.aggregation.total_images} 张图片进行训练。`,
        'info',
        4000
      )
    } else {
      const lf = result.label_filter
      if (lf && lf.dropped && lf.dropped.length > 0) {
        showToast(
          '训练任务已启动！\n\n' +
          '已按微调模型标签字典过滤数据集类别：\n' +
          `剔除（模型字典外）: ${lf.dropped.join('、')}\n` +
          `保留训练: ${lf.kept.join('、')}` +
          (lf.model_code ? `\n模型: ${lf.model_code}` : ''),
          'info',
          4000
        )
      } else {
        showToast('训练任务已启动!', 'success')
      }
    }
    
    // 开始订阅日志
    logStore.clearLogs()
    subscribeToLogs(result.job_id)
    
    loadJobs()
    
    // 重置表单（保留主数据集；聚合/雪球开关复位）
    const keepMain = trainForm.value.dataset_id
    selectedDatasetIds.value = keepMain ? [keepMain] : []
    aggregateIncomplete.value = false
    trainForm.value = {
      dataset_id: keepMain,
      version: 'v1',
      model_name: 'yolov8n.pt',
      epochs: 10,
      imgsz: 640,
      batch: 32,
      base_model_id: undefined,
      business: trainForm.value.business || 'general',
      gpu_index: null,
      hard_sample_ratio: 0,
      background_sample_ratio: 0.05,
      migration_target_model: undefined,
      recall_enabled: false
    }
    pretrainEnabled.value = true
    pretrainSource.value = 'universal'
    recallRatio.value = 0.1
    migrationEnabled.value = false
  } catch (error: any) {
    if (!error?.__toastShown) showToast('启动失败: ' + (error.response?.data?.detail || error.message), 'error', 4000)
  } finally {
    training.value = false
  }
}

// 重新训练：复用失败/中断任务的原参数，直接重新创建训练任务（"-1 自动"会由后端归一化）
const retrainJob = async (job: any) => {
  const prevScrollY = window.scrollY
  if (!(await showConfirm(`用相同参数重新创建训练任务？\n数据集: ${job.dataset_id} / 模型: ${job.model_name} / 轮数: ${job.epochs}`))) return

  retrainingJob.value = job.job_id
  try {
    const params: TrainJobRequest = {
      dataset_id: job.dataset_id,
      version: job.version || 'v1',
      model_name: job.model_name || 'yolov8n.pt',
      epochs: job.epochs ?? 10,
      imgsz: job.imgsz ?? 640,
      batch: job.batch ?? 32,
      base_model_id: job.base_model_id || undefined,
      // 2.4 迁移训练任务重跑保持迁移语义（源模型 + 目标架构）
      ...(job.migration?.enabled && job.migration.target_model
        ? { migration_target_model: job.migration.target_model } : {}),
      business: job.business || 'general',
      lr0: job.lr0 ?? undefined,
      optimizer: job.optimizer || undefined,
      weight_decay: job.weight_decay ?? undefined,
      patience: job.patience ?? undefined,
      gpu_index: job.gpu_index ?? undefined,
      // 重跑沿用原任务的数据加载进程数（旧任务可能没这个字段 → undefined = 自动）
      workers: job.workers ?? undefined,
      // 多选聚合已下线：重跑只使用主数据集（job.dataset_ids 不再透传）
      // 重跑保持原任务的算法库归属（产出仍落在同一个库下）
      library_root_id: job.library_root_id || undefined,
      // B-65 数据增强策略：复用原任务的增强配置（job.augment 由后端档案回传）
      ...(job.augment && typeof job.augment === 'object' ? job.augment : {})
    }
    const result = await createTrainJob(sanitizeTrainParams(params))
    restoreScroll(prevScrollY)
    showToast('已重新创建训练任务: ' + result.job_id, 'info', 4000)
    currentJobId.value = result.job_id
    subscribeToLogs(result.job_id)
    loadJobs()
  } catch (error: any) {
    restoreScroll(prevScrollY)
    if (!error?.__toastShown) showToast('重新训练失败: ' + (error.response?.data?.detail || error.message), 'error', 4000)
  } finally {
    retrainingJob.value = null
  }
}

// 恢复页面滚动位置（原生 alert 弹出/关闭可能引起页面跳动）
const restoreScroll = (y: number) => {
  requestAnimationFrame(() => {
    if (window.scrollY !== y) window.scrollTo(0, y)
  })
}

const stopJob = async (jobId: string) => {
  const prevScrollY = window.scrollY
  if (!(await showConfirm('确定要停止此训练任务吗？'))) return
  
  stoppingJob.value = jobId
  try {
    stopJobPolling(jobId)
    const { stopTrainJob } = await import('@/api/train')
    await stopTrainJob(jobId)
    showToast('任务已停止', 'success')
    restoreScroll(prevScrollY)
    loadJobs()
  } catch (error: any) {
    if (!error?.__toastShown) showToast('停止失败: ' + (error.response?.data?.detail || error.message), 'error', 4000)
    restoreScroll(prevScrollY)
  } finally {
    stoppingJob.value = null
  }
}

const resumeJob = async (jobId: string) => {
  const prevScrollY = window.scrollY
  if (!(await showConfirm('确定要继续训练此任务吗？\n如果有 checkpoint 将从 checkpoint 恢复，否则从原始模型重新开始。'))) return
  
  resumingJob.value = jobId
  try {
    stopJobPolling(jobId)
    await resumeTrainJob(jobId)
    showToast('训练已恢复!', 'success')
    restoreScroll(prevScrollY)
    
    // 开始订阅日志
    logStore.clearLogs()
    currentJobId.value = jobId
    subscribeToLogs(jobId)
    
    loadJobs()
  } catch (error: any) {
    // 提取更详细的错误信息
    let errorMsg = '恢复训练失败: '
    if (error.response?.data?.detail) {
      errorMsg += error.response.data.detail
    } else if (error.message) {
      errorMsg += error.message
    } else {
      errorMsg += '未知错误'
    }
    if (!error?.__toastShown) showToast(errorMsg, 'error', 4000)
  } finally {
    resumingJob.value = null
  }
}

const deleteJobItem = async (jobId: string) => {
  const prevScrollY = window.scrollY
  if (!(await showConfirm(`确定要删除任务 ${jobId} 吗？此操作不可恢复！`))) return
  
  deletingJob.value = jobId
  try {
    stopJobPolling(jobId)
    await deleteTrainJob(jobId)
    trainStore.dropProgress(jobId)   // 任务没了，进度快照也清掉，免得 store 里越积越多
    showToast('删除成功!', 'success')
    restoreScroll(prevScrollY)
    loadJobs()
  } catch (error: any) {
    if (!error?.__toastShown) showToast('删除失败: ' + (error.response?.data?.detail || error.message), 'error', 4000)
    restoreScroll(prevScrollY)
  } finally {
    deletingJob.value = null
  }
}

const loadModels = async () => {
  loadingModels.value = true
  try {
    const result = await listModels()
    models.value = result.models
  } catch (error: any) {
    console.error('加载模型失败:', error)
    if (!error?.__toastShown) showToast('加载模型失败: ' + (error.response?.data?.detail || error.message), 'error', 4000)
  } finally {
    loadingModels.value = false
  }
}

const subscribeToLogs = (jobId: string) => {
  currentLogJobId = jobId
  logStore.setStreaming(true)
  
  // 尝试SSE
  try {
    eventSource = subscribeLogsSSE(
      jobId,
      (line: string) => {
        logStore.addLog(line)
      },
      (error: any) => {
        console.error('SSE error, falling back to polling', error)
        logStore.setStreaming(false)
        startPolling(jobId)
      }
    )
  } catch (error) {
    console.error('Failed to start SSE, using polling', error)
    startPolling(jobId)
  }
}

let pollOffset = 0
const startPolling = (jobId: string) => {
  pollOffset = 0
  pollInterval = setInterval(async () => {
    try {
      const result = await pollLogsTail(jobId, pollOffset)
      result.lines.forEach((line: string) => {
        logStore.addLog(line)
      })
      pollOffset = result.offset
    } catch (error) {
      console.error('Polling error', error)
    }
  }, 2000)
}

// 从单条日志解析进度（返回 null 表示非进度行）
// 兼容 YOLO 日志格式：epoch 进度 "1/10 ..." + tqdm 批次百分比 "640: 57% ━ 4/7"
const parseProgressLine = (cleanLine: string): { epoch: number; totalEpochs: number; batchPct: number } | null => {
  const m = cleanLine.match(/^(\d+)\/(\d+)\s+/)
  if (!m) return null
  // 取行内最后一个 tqdm 百分比 NN%（epoch 内批次进度，0~100）
  const pcts = [...cleanLine.matchAll(/(\d+)%/g)].map((x) => parseInt(x[1]))
  const batchPct = pcts.length ? pcts[pcts.length - 1] : 100
  return { epoch: parseInt(m[1]), totalEpochs: parseInt(m[2]), batchPct }
}

// 更新单个任务的进度（细粒度：epoch + 批次百分比）
const updateJobProgress = (jobId: string, lines: string[]) => {
  let cur = jobProgress.value[jobId]?.current || 0
  let total = jobProgress.value[jobId]?.total || 0
  let lossLine = jobProgress.value[jobId]?.lossLine || ''
  for (const raw of lines) {
    const clean = stripAnsi(raw).trim()
    const p = parseProgressLine(clean)
    if (p) {
      // 细粒度进度：epoch 内按批次百分比推进，避免长时间停留在同一百分比
      cur = (p.epoch - 1) + p.batchPct / 100
      total = p.totalEpochs
      if (clean.includes('loss')) {
        lossLine = clean
      }
    }
  }
  trainStore.setProgress(jobId, {
    current: cur,
    total,
    percent: total > 0 ? Math.min(100, Math.round((cur / total) * 100)) : 0,
    has: total > 0,
    lossLine,
    lastActivity: Date.now()
  })
}

// B-17：/logs/tail 的 offset 是字节偏移，必须做安全整数防御。
// 后端历史版本曾返回 3.4e38 量级的污染值（文本模式 tell() cookie），
// 超出 JS Number.MAX_SAFE_INTEGER 后精度丢失 → 后续请求 422 → 轮询静默死亡。
const sanitizeOffset = (v: any): number => {
  const n = typeof v === 'number' ? v : Number(v)
  return Number.isFinite(n) && n >= 0 && n <= Number.MAX_SAFE_INTEGER ? Math.floor(n) : 0
}

// 为某个任务启动独立日志轮询（用于任务卡牌进度）
const startJobPolling = async (jobId: string) => {
  if (jobPollers.has(jobId)) return

  // B-17 修复：旧实现把 /logs/lines 的 total（行数）当作 /logs/tail 的 offset
  // （字节偏移）使用，首轮增量后 offset 被污染、轮询 422 静默死亡，进度条永远
  // 停在打开页面那一刻。现在：先 tail(-1) 锚定"文件末尾"字节位作为增量起点，
  // 初始进度仍由全量日志解析（两者顺序保证无漏读：全量解析覆盖到最新，锚点
  // 之后的少量新增行由下一轮增量补上，重叠解析幂等无害）。
  try {
    const anchor = await pollLogsTail(jobId, -1)
    jobOffsets.set(jobId, sanitizeOffset(anchor?.offset))
  } catch {
    jobOffsets.set(jobId, 0)
  }
  try {
    const result = await getLogLines(jobId, 0)
    if (result.lines && !result.error) {
      updateJobProgress(jobId, result.lines)
    }
  } catch {
    // 初始进度读取失败不阻塞轮询，下一轮增量会补齐
  }

  const timer = setInterval(async () => {
    try {
      const off = jobOffsets.get(jobId) || 0
      const result = await pollLogsTail(jobId, off)
      if (result.lines && result.lines.length) {
        updateJobProgress(jobId, result.lines)
      }
      if (result.offset !== undefined) {
        jobOffsets.set(jobId, sanitizeOffset(result.offset))
      }
    } catch (error) {
      console.error('Job polling error', jobId, error)
    }
  }, 2000)
  jobPollers.set(jobId, timer)
}

// 停止某个任务的独立轮询
const stopJobPolling = (jobId: string) => {
  const timer = jobPollers.get(jobId)
  if (timer) {
    clearInterval(timer)
    jobPollers.delete(jobId)
  }
  jobOffsets.delete(jobId)
}

// 判断某任务是否长时间无新日志（可能卡住，而非正在训练）
const isStale = (jobId: string): boolean => {
  const la = jobProgress.value[jobId]?.lastActivity || 0
  return la > 0 && (nowTick.value - la) > 60_000
}

// 显示"最后更新 X 秒/分钟前"
const lastActivityText = (jobId: string): string => {
  const la = jobProgress.value[jobId]?.lastActivity || 0
  if (!la) return '等待训练启动...'
  const sec = Math.max(0, Math.round((nowTick.value - la) / 1000))
  if (sec < 5) return '更新中...'
  if (sec < 60) return `最后更新 ${sec} 秒前`
  return `最后更新 ${Math.floor(sec / 60)} 分钟前`
}

// 为所有运行中的任务启动独立轮询
const startAllJobPolling = () => {
  jobs.value.forEach((job) => {
    if (job.status === 'running') {
      startJobPolling(job.job_id)
    }
  })
}

// 训练失败操作建议：匹配常见错误，返回"客户看得懂"的说明与操作步骤
const getFailureAdvice = (error: string = ''): { title: string; reason: string; steps: string[] } => {
  const e = error.toLowerCase()

  // 1. 显存不足
  if (e.includes('out of memory') || e.includes('cuda out of memory') || e.includes('cublas') || e.includes('cudnn')) {
    return {
      title: '显卡内存不够了',
      reason: '训练需要占用的显存超过了当前显卡的可用空间，最常见原因是一次性塞入的图片太多。',
      steps: [
        '在"训练参数"里把"批次大小"调小：从 32 依次试 16、8、4',
        '同时可把"图片尺寸"从 640 调到 512，显存占用会大幅下降',
        '如果有多个 GPU，可在"训练节点"下拉里换一块空闲的显卡再试'
      ]
    }
  }

  // 2. 系统内存不足（错误1455 / 页面文件）
  if (e.includes('1455') || e.includes('page file') || e.includes('i/o error') || e.includes('memoryerror')) {
    return {
      title: '服务器内存不够了',
      reason: '训练时系统的运行内存（RAM）被占满，程序被系统强制终止。',
      steps: [
        '关闭服务器上其他占用内存的程序（尤其是之前的训练进程）',
        '在"训练参数"里减小"批次大小"（如 16 → 8）',
        '重启服务器释放内存后再重新训练'
      ]
    }
  }

  // 3. 字体缺失/下载失败
  if (e.includes('arial.ttf') || e.includes('font') || e.includes('download failure')) {
    return {
      title: '缺少绘图字体',
      reason: '训练结束画图表时需要 Arial.ttf 字体，但当前环境里没有且无法联网下载。',
      steps: [
        '检查服务器能否访问外网（下载字体/模型文件）',
        '联系管理员把 arial.ttf 放到字体目录后重试'
      ]
    }
  }

  // 4. 权重文件损坏
  if (e.includes('pytorchstreamreader') || e.includes('zip archive') || e.includes('central directory') || e.includes('broken')) {
    return {
      title: '模型文件损坏或下载不完整',
      reason: '预训练权重文件损坏、被截断或格式不对，没法加载。',
      steps: [
        '重新上传/下载对应的 .pt 权重文件，注意文件大小要完整',
        '换一个预训练模型版本再试（如 yolov8n.pt 换 yolov8s.pt）'
      ]
    }
  }

  // 5. 文件缺失
  if (e.includes('filenotfound') || e.includes('no such file')) {
    return {
      title: '缺少文件',
      reason: '训练所需的某个文件（数据集、权重或输出目录）不存在。',
      steps: [
        '确认数据集已上传并执行过"准备数据集"',
        '确认选择的预训练模型/权重文件存在',
        '确认后重新创建训练任务'
      ]
    }
  }

  // 6. 权限不足/文件占用
  if (e.includes('permission') || e.includes('access is denied')) {
    return {
      title: '文件被占用或没有权限',
      reason: '需要写入的输出文件正被其他程序占用，或没有写入权限。',
      steps: [
        '关闭占用训练输出目录的其他程序',
        '检查服务器磁盘权限，或联系管理员处理后重试'
      ]
    }
  }

  // 7. 数据集为空/标注缺失
  if ((e.includes('dataset') || e.includes('labels') || e.includes('images')) && e.includes('empty')) {
    return {
      title: '数据集有问题',
      reason: '数据集里图片或标注缺失，训练无法从空数据开始。',
      steps: [
        '到"数据集"页面确认图片与标注文件完整',
        '重新执行"准备数据集"，然后回到训练页重新创建任务'
      ]
    }
  }

  // 8. GPU 驱动/深度学习依赖不匹配
  if (e.includes('nvidia driver') || e.includes('sm_version') || e.includes('not enough compute') || e.includes('nvcc') || e.includes('undefined symbol') || e.includes('so: cannot open')) {
    return {
      title: 'GPU 驱动或运行环境不兼容',
      reason: '服务器显卡驱动或深度学习组件与当前模型不兼容，编程层面无法自动修复。',
      steps: [
        '在服务器上执行 nvidia-smi 确认显卡驱动正常',
        '联系管理员升级显卡驱动或重启容器环境后再训练'
      ]
    }
  }

  // 9. 数据加载进程相关系统错误（Docker 容器里多进程 DataLoader 的典型故障）
  if (e.includes('errno 22') || e.includes('invalid argument') || e.includes('resource_sharer') || e.includes('sem_open') || e.includes('no space left on device')) {
    return {
      title: '训练环境的数据加载异常',
      reason: '训练启动时系统底层的数据加载进程出问题（容器内多进程读图不稳定），与你的数据集本身无关。',
      steps: [
        '点击"重新训练"重试一次，系统会自动改用单进程加载数据（更稳定）',
        '若仍失败，把"批次大小"改为 16 或 8（不要用 -1 自动）再试',
        '连续失败请联系管理员查看服务器训练日志'
      ]
    }
  }

  // 10. P6 GPU 熔断（2.3）：GPU 利用率持续过低自动停训
  if (e.includes('gpu_abnormal') || (e.includes('gpu') && (e.includes('熔断') || e.includes('利用率')))) {
    return {
      title: 'GPU 异常，已自动停止训练（熔断）',
      reason: '训练所用显卡的利用率长时间过低，系统判定 GPU 异常或训练卡死，已自动停止训练以保护资源。',
      steps: [
        '在服务器上执行 nvidia-smi 查看显卡状态、驱动与显存占用',
        '确认 GPU 恢复正常后，点击"重新训练"或"继续训练"重新发起',
        '若频繁熔断：检查是否多个训练任务挤占同一块 GPU（可在训练页分别指定不同训练节点）'
      ]
    }
  }

  // 默认：未知错误
  return {
    title: '训练没有成功',
    reason: '这次失败的具体原因比较特殊，未能自动分类；原始错误信息已折叠在下方，可直接提供给技术人员。',
    steps: [
      '先按常见问题自查：批次大小是否过大、服务器内存/磁盘是否充足、数据集是否已准备、权重文件是否完整',
      '点击下方"原始错误信息"，复制内容发给管理员或平台技术人员',
      '修复后重新创建训练任务即可'
    ]
  }
}

// ===== 任务文件浏览器 =====
const jobFiles = ref<any | null>(null)  // 正在浏览文件的任务
const jobFilesLoading = ref(false)
const jobTree = ref<any | null>(null)  // 任务目录树
const jobTreeExpanded = reactive(new Set<string>())
const jobFilePreview = ref<any | null>(null)
const jobFilePreviewIsImage = ref(false)
const jobFilePreviewIsText = ref(false)
const jobFilePreviewContent = ref('')
const jobExporting = ref(false)

// 导出整个任务文件夹（zip 下载；打包由后端完成，大任务需数秒）
const exportJobFiles = async () => {
  if (!jobFiles.value?.job_id || jobExporting.value) return
  jobExporting.value = true
  try {
    const res = await fetch('/prod-api/train/jobs/' + jobFiles.value.job_id + '/export')
    if (!res.ok) throw new Error('HTTP ' + res.status)
    const blob = await res.blob()
    const a = document.createElement('a')
    a.href = URL.createObjectURL(blob)
    a.download = jobFiles.value.job_id + '_export.zip'
    a.click()
    URL.revokeObjectURL(a.href)
  } catch (e: any) {
    showAlert('导出失败: ' + (e.message || e), '错误')
  } finally {
    jobExporting.value = false
  }
}

// 打开任务文件浏览器
const openJobFiles = async (jobId: string) => {
  jobFiles.value = { job_id: jobId, log_file: null }
  jobFilesLoading.value = true
  jobTree.value = null
  jobTreeExpanded.clear()
  try {
    const result = await getTrainJobTree(jobId)
    jobTree.value = result.tree
    jobFiles.value.log_file = result.log_file
  } catch (e: any) {
    jobTree.value = null
    showAlert('加载任务文件失败: ' + (e.response?.data?.detail || e.message), '错误')
  } finally {
    jobFilesLoading.value = false
  }
}

const closeJobFiles = () => {
  jobFiles.value = null
  jobTree.value = null
  jobTreeExpanded.clear()
  closeJobFilePreview()
}

const toggleJobDir = (node: any) => {
  if (jobTreeExpanded.has(node.path)) jobTreeExpanded.delete(node.path)
  else jobTreeExpanded.add(node.path)
}

const JOB_IMG_EXTS = ['jpg', 'jpeg', 'png', 'gif', 'webp', 'bmp']
const JOB_TEXT_EXTS = ['yaml', 'yml', 'csv', 'txt', 'log', 'json', 'py', 'md']

// 后端 build_tree 的 ext 自带点（'.png'），归一化为不带点再比对（B-19 乱码根因）
const fileExt = (ext?: string) => (ext || '').replace(/^\./, '').toLowerCase()

// ===== F-47：大日志预览「加载慢 + 关不掉」修复 =====
// 根因：训练日志（300 epoch 可达数 MB / 数万行）经 /static/ 全文返回后，
// 一次性塞进 <pre>（pre-wrap + break-all）触发整段布局，主线程长时间阻塞，
// 「关闭」按钮点不动；且 fetch 无取消机制，关弹窗后回包仍 setState。
// 修法：只渲染尾部 N 行（全文仍可「下载原文件」获取）+ AbortController 可取消。
// 用 window 挂开关供 e2e 反向对照（还原旧行为），生产环境恒为修复态。
const PREVIEW_TAIL_LINES = (window as any).__F47_TAIL_LINES ?? 2000
const PREVIEW_ABORT_ENABLED = (window as any).__F47_ABORT !== false
let jobFilePreviewAbort: AbortController | null = null

// 点击文件：图片直接预览，文本读取内容，二进制提示下载
const openJobFile = async (node: any) => {
  // 打开新预览前先取消上一次未完成的读取，避免旧回包覆盖新内容
  jobFilePreviewAbort?.abort()
  const ac = new AbortController()
  jobFilePreviewAbort = ac
  jobFilePreview.value = node
  jobFilePreviewContent.value = ''
  jobFilePreviewIsImage.value = JOB_IMG_EXTS.includes(fileExt(node.ext))
  jobFilePreviewIsText.value = JOB_TEXT_EXTS.includes(fileExt(node.ext))
  if (jobFilePreviewIsImage.value || !jobFilePreviewIsText.value) return
  try {
    const res = await fetch('/prod-api/static/' + node.path,
      PREVIEW_ABORT_ENABLED ? { signal: ac.signal } : undefined)
    if (!res.ok) throw new Error('HTTP ' + res.status)
    const text = await res.text()
    // 弹窗已关闭或已切到别的文件：丢弃回包，不再 setState
    if (jobFilePreview.value?.path !== node.path) return
    const lines = text.split('\n')
    if (PREVIEW_TAIL_LINES > 0 && lines.length > PREVIEW_TAIL_LINES) {
      // 只渲染尾部 N 行：巨量文本一次性进 DOM 会卡死主线程（「关不掉」的真因）
      jobFilePreviewContent.value =
        `…（文件共 ${lines.length} 行，仅显示最后 ${PREVIEW_TAIL_LINES} 行；完整内容请点右上「下载原文件」）\n` +
        lines.slice(-PREVIEW_TAIL_LINES).join('\n')
    } else {
      jobFilePreviewContent.value = text
    }
  } catch (e: any) {
    // 主动取消（关弹窗/切文件）不算错误，不写错误文案
    if (e?.name === 'AbortError') return
    if (jobFilePreview.value?.path !== node.path) return
    jobFilePreviewContent.value = '无法读取该文件：' + (e.message || e)
  }
}

const closeJobFilePreview = () => {
  // 加载中也要能关：立即中断下载，回包不再进 DOM
  jobFilePreviewAbort?.abort()
  jobFilePreviewAbort = null
  jobFilePreview.value = null
  jobFilePreviewContent.value = ''
  jobFilePreviewIsImage.value = false
  jobFilePreviewIsText.value = false
}

// ESC 关闭：只关最上层（内层预览优先），避免一次按键把两层全关
const onJobViewerKeydown = (e: KeyboardEvent) => {
  if (e.key !== 'Escape') return
  if (jobFilePreview.value) closeJobFilePreview()
  else if (jobFiles.value) closeJobFiles()
}
onMounted(() => window.addEventListener('keydown', onJobViewerKeydown))
onUnmounted(() => window.removeEventListener('keydown', onJobViewerKeydown))

const handleFileImgError = (e: any) => {
  const el = e.target as HTMLImageElement
  el.style.display = 'none'
}

// 弹窗展示训练失败原因与操作建议（面向客户的结构化说明）
const failureModal = ref<{
  title: string
  reason: string
  steps: string[]
  rawError: string
  failedAt: string
} | null>(null)

const closeFailureDialog = () => {
  failureModal.value = null
}

const showFailureDialog = (job: any) => {
  const { title, reason, steps } = getFailureAdvice(job.error || job.message || '')
  // 优先展示完整堆栈（技术人员排查用），其次展示错误摘要
  const rawError = (job.error_traceback || job.error || job.message || '未知错误').slice(0, 4000)
  failureModal.value = {
    title,
    reason,
    steps,
    rawError,
    failedAt: job.failed_at || job.crashed_at
      ? new Date(job.failed_at || job.crashed_at).toLocaleString()
      : ''
  }
}

// 已自动弹窗提示过的失败任务（避免重复提示），持久化到 localStorage 只提示一次
const FAIL_ALERT_KEY = 'yolo_train_failed_alerted'
const failedJobsAlerted = ref<Set<string>>(
  new Set(JSON.parse(localStorage.getItem(FAIL_ALERT_KEY) || '[]'))
)

// 监听任务状态变化，训练失败时先提醒，再询问是否跳转训练页面
watch(
  jobs,
  (list) => {
    list.forEach((job) => {
      if ((job.status === 'failed' || job.status === 'crashed') && !failedJobsAlerted.value.has(job.job_id)) {
        failedJobsAlerted.value.add(job.job_id)
        localStorage.setItem(FAIL_ALERT_KEY, JSON.stringify([...failedJobsAlerted.value]))
        showConfirm('训练失败，是否跳转到训练页面？', '训练失败').then((ok) => {
          if (ok) router.push({ name: 'Train' })
        })
      }
    })
  },
  { deep: true }
)

const loadJobs = async (silent = false) => {
  // silent=true（从别的页面切回来）：不显示骨架屏，先画 store 里的旧列表，
  // 让刷新在背后完成，避免整页「加载任务列表...」闪一下
  if (!silent) loadingJobs.value = true
  try {
    const result = await listTrainJobs()
    trainStore.setJobs(result.jobs)
    startAllJobPolling()
    // 同步刷新模型列表，保证任务卡的守门员状态徽章/报告最新
    loadModels()
  } catch (error: any) {
    if (!error?.__toastShown) showToast('加载失败: ' + (error.response?.data?.detail || error.message), 'error', 4000)
  } finally {
    loadingJobs.value = false
  }
}

onMounted(async () => {
  // 之前来过本页（store 里有旧任务列表）→ 静默刷新：直接画上次的列表和进度，
  // 后台再向服务器拉一遍最新状态。首次进入才显示骨架屏。
  loadJobs(trainStore.loadedOnce)
  loadModels()
  // 算法库详情页「发起训练」跳转：记住归属库，产出自动成为该库的新版本
  const libQ = route.query.library_root_id
  if (typeof libQ === 'string' && libQ) presetLibraryRootId.value = libQ
  // B-18：恢复上次"保存配置"的训练配置。
  // 带 dataset_ids 查询参数的跳转（模型仓库/算法库预选聚合）以 URL 为准，跳过恢复，
  // 避免旧存档的数据集选择与跳转预选混杂。
  const q = route.query.dataset_ids
  if (!(typeof q === 'string' && q)) {
    restoreTrainFormConfig()
  }
  // 1.7 模型仓库跳转：/train?dataset_ids=ds1,ds2 预选（单选化后只取第一个）
  if (typeof q === 'string' && q) {
    await loadDatasets()
    const ids = q.split(',').filter(Boolean)
    const selectable = ids.filter((id: string) => datasets.value.some((d: any) => d.dataset_id === id))
    if (selectable.length) {
      // 传真实数据集对象：假对象缺 status 会被 isDatasetPrepared 判为「未准备」而拒绝选中
      const target = datasets.value.find((d: any) => d.dataset_id === selectable[0])
      if (target) selectDataset(target)
      // 分页后自动翻到预选数据集所在页，避免用户看不到高亮卡片
      const p = dsPageOf(selectable[0])
      if (p) dsPage.value = p
    }
  } else {
    loadDatasets()
  }
  loadCustomModels()
  loadGpus()
  // 每秒跳动，刷新"最后更新 X 秒前"提示
  if (nowTimer) clearInterval(nowTimer)
  nowTimer = setInterval(() => { nowTick.value = Date.now() }, 1000)
})

// 停掉所有"往浏览器推数据"的长连接与定时器（切走时调用，避免在后台白耗连接）
const stopLiveUpdates = () => {
  if (eventSource) {
    eventSource.close()
    eventSource = null
  }
  if (pollInterval) {
    clearInterval(pollInterval)
    pollInterval = null
  }
  jobPollers.forEach((timer) => clearInterval(timer))
  jobPollers.clear()
  jobOffsets.clear()
  logStore.setStreaming(false)
}

// keep-alive 缓存后，onMounted 只跑一次；切回本页要走 activated。
// 首次挂载也会触发 activated，用标志位跳过，避免与 onMounted 重复请求。
let _trainFirstActivate = true
onActivated(() => {
  if (_trainFirstActivate) { _trainFirstActivate = false; return }
  // 训练在后台持续跑，缓存里的列表/进度会过期，切回时静默刷新一次
  loadJobs(true)
  // 重新订阅当前任务的实时日志（SSE 已在切走时关闭）
  if (currentLogJobId) subscribeToLogs(currentLogJobId)
  if (nowTimer) clearInterval(nowTimer)
  nowTimer = setInterval(() => { nowTick.value = Date.now() }, 1000)
})

// 切走：关 SSE/轮询/计时器；组件实例和已填的表单参数留在内存里，回来原样可见
onDeactivated(() => {
  stopLiveUpdates()
  if (nowTimer) {
    clearInterval(nowTimer)
    nowTimer = null
  }
})

onUnmounted(() => {
  stopLiveUpdates()
  if (nowTimer) {
    clearInterval(nowTimer)
    nowTimer = null
  }
})
</script>

<style scoped>
.train-progress {
  margin-bottom: 0.75rem;
}

.progress-bar {
  height: 18px;
  background: #eef0f3;
  border-radius: 9px;
  overflow: hidden;
  border: 1px solid #e0e3e8;
}

.progress-fill {
  position: relative;
  height: 100%;
  background: linear-gradient(90deg, #8e44ad, #6c2d82);
  border-radius: 9px;
  transition: width 0.4s ease;
  min-width: 0%;
  display: flex;
  align-items: center;
  justify-content: center;
}

/* 进度条内嵌百分比文字 */
.progress-fill-text {
  position: absolute;
  left: 50%;
  transform: translateX(-50%);
  color: #fff;
  font-size: 0.75rem;
  font-weight: bold;
  text-shadow: 0 1px 2px rgba(0, 0, 0, 0.35);
  white-space: nowrap;
  line-height: 1;
}

/* 高级参数面板 */
.adv-block {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 0.5rem;
  flex-wrap: wrap;
}

.adv-toggle {
  display: flex;
  align-items: center;
  gap: 0.4rem;
  cursor: pointer;
  font-size: 0.95rem;
  color: #2c3e50;
}

.adv-toggle input {
  width: auto;
}

.suggest-status {
  font-size: 0.8rem;
  color: #27ae60;
  display: inline-flex;
  align-items: center;
  gap: 0.35rem;
}

.auto-pick-info {
  font-size: 0.8rem;
  color: #27ae60;
}

/* 数据集归属算法库提示（产出归库 / 跨库聚合 / 未归属） */
.lib-pick-info {
  display: block;
  margin-top: 0.3rem;
  font-size: 0.8rem;
  line-height: 1.4;
  color: #27ae60;
}

.lib-pick-info.warn {
  color: #e67e22;
}

.adv-grid .form-group {
  min-width: 0;
}

.adv-enhance {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 1rem;
  margin-top: 0.75rem;
  padding: 0.8rem 1rem;
  background: #f6f9fc;
  border: 1px solid #e3eaf2;
  border-radius: 6px;
}

.adv-enhance .form-group {
  min-width: 0;
}

.adv-enhance .form-group small {
  display: block;
  margin-top: 0.25rem;
  color: #8593a6;
  line-height: 1.4;
}

/* 当前选择有明显代价时把说明变红，避免用户忽略 */
.form-group small.warn-text {
  color: #d97706;
  font-weight: 500;
}

/* 参数旁的问号提示点：鼠标悬停出原生 tooltip，不引入额外组件 */
.hint-dot {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 14px;
  height: 14px;
  margin-left: 4px;
  border-radius: 50%;
  background: #e6ebf2;
  color: #6b7a8d;
  font-size: 10px;
  font-weight: 700;
  cursor: help;
  vertical-align: middle;
  user-select: none;
}

.hint-dot:hover {
  background: #2563eb;
  color: #fff;
}

/* 「采用推荐值」这类行内文字按钮：不抢主按钮的视觉权重 */
.link-btn {
  margin-top: 6px;
  padding: 0;
  background: none;
  border: none;
  color: #2563eb;
  font-size: 12px;
  cursor: pointer;
  text-decoration: underline;
  text-underline-offset: 2px;
}

.link-btn:hover:not(:disabled) {
  color: #1d4ed8;
}

.link-btn:disabled {
  color: #9aa7b6;
  cursor: not-allowed;
}

.check-line {
  display: flex;
  width: fit-content;
  align-items: center;
  gap: 0.4rem;
  cursor: pointer;
  color: #2c3e50;
  font-weight: 600;
}

.check-line input {
  width: auto;
}

.suggest-reason {
  margin: 0.4rem 0 0.75rem;
  padding: 0.55rem 0.8rem;
  background: #eefbf3;
  border: 1px solid #c8ecd4;
  border-radius: 4px;
  font-size: 0.8rem;
  color: #1e7e46;
  line-height: 1.5;
}

/* B-18：开始训练 + 保存配置 并排（等宽，避免"开始训练"撑满整行） */
.train-actions {
  display: flex;
  gap: 0.6rem;
  align-items: stretch;
}
.train-actions button {
  flex: 1 1 0;
  min-width: 0;
}

/* ===== 2.2 黄金参数 L2 智能推荐区（只读高亮） ===== */
.l2-panel {
  margin: 0.5rem 0 0.75rem;
  border: 1px solid #c3d4f2;
  border-radius: 6px;
  background: linear-gradient(180deg, #f2f7ff, #eaf1fb);
  overflow: hidden;
}

/* 三层分档卡片：基准（稳定优先）/ 白银（均衡）/ 黄金（效率最优） */
.tier-row {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 0.5rem;
  padding: 0.6rem 0.8rem;
}

.tier-card {
  display: flex;
  flex-direction: column;
  gap: 0.3rem;
  padding: 0.55rem 0.7rem;
  border: 1px solid #d3dff5;
  border-radius: 6px;
  background: #fff;
  cursor: pointer;
  text-align: left;
  transition: all 0.15s ease;
}

.tier-card:hover {
  border-color: #7ba3e8;
  box-shadow: 0 1px 4px rgba(44, 90, 160, 0.12);
}

.tier-card.tier-active {
  border: 2px solid #2c5aa0;
  background: #e8f0ff;
  box-shadow: 0 1px 5px rgba(44, 90, 160, 0.2);
  transform: translateY(-1px);
}

.tier-label {
  font-weight: bold;
  font-size: 0.85rem;
  color: #2c5aa0;
}

.tier-vals {
  font-size: 0.78rem;
  color: #44506a;
}

.tier-vals b {
  color: #1c3a6e;
}

.tier-desc {
  font-size: 0.72rem;
  color: #7d8799;
  line-height: 1.4;
}

.l2-head {
  padding: 0.45rem 0.8rem;
  border-bottom: 1px dashed #c3d4f2;
}

.l2-title {
  font-size: 0.82rem;
  font-weight: bold;
  color: #2c5aa0;
}

.l2-body {
  padding: 0.6rem 0.8rem 0.7rem;
}

.l2-values {
  display: flex;
  gap: 0.75rem;
  flex-wrap: wrap;
  margin-bottom: 0.45rem;
}

.l2-value {
  display: inline-flex;
  align-items: baseline;
  gap: 0.35rem;
  background: #fff;
  border: 1px solid #d6e2f5;
  border-radius: 6px;
  padding: 0.3rem 0.7rem;
  font-size: 0.85rem;
  color: #4a6fa5;
}

.l2-value b {
  color: #8e44ad;
  font-size: 1.05rem;
  font-weight: 800;
}

.l2-formulas {
  display: flex;
  flex-direction: column;
  gap: 0.2rem;
}

.l2-formula {
  font-size: 0.75rem;
  color: #5a7cb0;
  font-family: 'Courier New', monospace;
  line-height: 1.5;
}

.l2-reason {
  padding: 0.4rem 0.8rem 0.6rem;
  font-size: 0.78rem;
  color: #3d6ca8;
  border-top: 1px dashed #d0dff2;
  line-height: 1.5;
}

.l2-panel + .adv-block .adv-toggle {
  font-weight: bold;
  color: #2c3e50;
}

/* L3 区块分隔（展开专家微调时） */

.progress-meta {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-top: 0.4rem;
  font-size: 0.9rem;
  color: #555;
}

.progress-percent {
  font-weight: bold;
  color: #8e44ad;
}

/* 最后更新提示：正常灰色，长时间无新日志变橙色警告 */
.progress-last {
  font-size: 0.8rem;
  color: #999;
}

.progress-last.warn {
  color: #e67e22;
  font-weight: bold;
}

.loss-line {
  margin-top: 0.4rem;
  padding: 0.5rem 0.75rem;
  background: #f7f0fb;
  border: 1px solid #ead9f2;
  border-radius: 4px;
  font-family: 'Courier New', monospace;
  font-size: 0.8rem;
  color: #6c2d82;
  word-break: break-all;
}

.jobs-list {
  margin-top: 1rem;
  display: grid;
  gap: 1rem;
}

.job-item {
  padding: 1rem;
  border: 1px solid #ddd;
  border-radius: 4px;
}

.job-item h3 {
  margin-bottom: 0.5rem;
  color: #2c3e50;
}

.job-item p {
  margin: 0.25rem 0;
  color: #7f8c8d;
}

.job-item .job-actions {
  margin-top: 0.5rem;
  display: flex;
  gap: 0.5rem;
  flex-wrap: wrap;
}

.job-item .job-actions button {
  margin-top: 0;
  display: inline-flex;
  align-items: center;
  gap: 0.25rem;
}

/* 失败原因按钮（红色描边） */
.job-item .job-actions button.danger-outline {
  background: #fff5f5;
  border: 1px solid #e74c3c;
  color: #e74c3c;
}

.job-item .job-actions button.danger-outline:hover {
  background: #fdecea;
}

.select-with-refresh {
  display: flex;
  gap: 0.5rem;
}

.select-with-refresh select {
  flex: 1;
}

.ds-selectbar {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-bottom: 0.5rem;
}

.ds-select-left {
  display: flex;
  align-items: center;
  gap: 0.6rem;
}

.ds-selected-count {
  font-size: 0.8rem;
  color: #5b6472;
}

.merge-dedup-opt {
  display: inline-flex;
  align-items: center;
  gap: 0.3rem;
  font-size: 0.8rem;
  color: #5b6472;
  cursor: pointer;
  user-select: none;
}

.merge-btn {
  padding: 0.35rem 0.8rem;
  border: 1px solid #2f7d3b;
  background: #eaf6ec;
  color: #2f7d3b;
  border-radius: 5px;
  cursor: pointer;
  font-size: 0.85rem;
}

.merge-btn:hover:not(:disabled) {
  background: #d8efdc;
}

.merge-btn:disabled {
  opacity: 0.5;
  cursor: not-allowed;
}

.ds-pager {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 0.5rem;
  margin-bottom: 0.5rem;
  font-size: 0.78rem;
  color: #5b6770;
}

.ds-pager-info {
  white-space: nowrap;
}

.ds-pager-nav {
  display: flex;
  gap: 0.4rem;
}

.ds-pager-btn {
  padding: 0.2rem 0.6rem;
  font-size: 0.78rem;
  color: #2c3e50;
  background: #fff;
  border: 1px solid #d0d3d8;
  border-radius: 4px;
  cursor: pointer;
  white-space: nowrap;
}

.ds-pager-btn:hover:not(:disabled) {
  border-color: #8e44ad;
  color: #8e44ad;
}

.ds-pager-btn:disabled {
  opacity: 0.5;
  cursor: not-allowed;
}

/* 全局 select 是 width:100%，分页条里要收成内容宽度 */
.ds-pager-size {
  width: auto;
  padding: 0.2rem 0.4rem;
  font-size: 0.78rem;
}

.ds-classes {
  word-break: break-all;
}

.ds-grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(220px, 1fr));
  gap: 0.6rem;
  margin-bottom: 0.5rem;
}

.ds-card {
  border: 1px solid #d0d3d8;
  border-radius: 6px;
  padding: 0.6rem 0.75rem;
  cursor: pointer;
  background: #fff;
  transition: all 0.15s ease;
}

.ds-card:hover {
  border-color: #8e44ad;
  box-shadow: 0 2px 6px rgba(142, 68, 173, 0.15);
}

.ds-card.selected {
  border-color: #8e44ad;
  background: #f7f0fb;
  box-shadow: 0 0 0 2px rgba(142, 68, 173, 0.25);
}

.ds-card.disabled {
  opacity: 0.55;
  cursor: not-allowed;
  background: #f8f9fa;
}

.ds-card-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 0.5rem;
  margin-bottom: 0.35rem;
}

.ds-name {
  font-weight: bold;
  font-size: 0.9rem;
  word-break: break-all;
  margin-right: auto;
}

/* 任务类型直接用文字说明，不靠颜色区分（颜色对色弱/小屏不友好） */
.ds-task-text {
  font-size: 0.72rem;
  color: #5b6673;
  white-space: nowrap;
}

.status-badge {
  font-size: 0.7rem;
  padding: 0.1rem 0.4rem;
  border-radius: 8px;
  white-space: nowrap;
  color: #fff;
}

.status-prepared {
  background: #2ecc71;
}

.status-uploaded {
  background: #f39c12;
}

.status-unknown {
  background: #95a5a6;
}

.ds-card-info {
  display: flex;
  flex-direction: column;
  gap: 0.15rem;
  font-size: 0.8rem;
  color: #7f8c8d;
}

.ds-card-warn {
  margin-top: 0.35rem;
  font-size: 0.75rem;
  color: #b9770e;
}

.ds-main-tag {
  font-size: 0.65rem;
  background: #8e44ad;
  color: #fff;
  border-radius: 4px;
  padding: 0.05rem 0.3rem;
  margin-left: 0.25rem;
  vertical-align: middle;
}

.aggregate-opt {
  display: flex;
  width: fit-content;
  align-items: center;
  gap: 0.35rem;
  margin-top: 0.4rem;
  font-size: 0.8rem;
  color: #27ae60;
  cursor: pointer;
}

.empty-state {
  grid-column: 1 / -1;
  text-align: center;
  color: #95a5a6;
  padding: 1rem;
  border: 1px dashed #d0d3d8;
  border-radius: 6px;
}

.model-label {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 0.5rem;
}

.add-model-btn {
  background: #8e44ad;
  color: white;
  border: none;
  padding: 0.3rem 1rem;
  border-radius: 4px;
  cursor: pointer;
  font-size: 0.85rem;
  font-weight: bold;
  display: inline-flex;
  align-items: center;
  gap: 0.3rem;
  box-shadow: 0 2px 4px rgba(142, 68, 173, 0.3);
}

.add-model-btn:disabled {
  background: #b9a0c9;
  cursor: not-allowed;
}

.pt-file-input {
  display: none;
}

.custom-model-block {
  margin-top: 0.6rem;
}

.custom-model-label {
  display: inline-flex;
  align-items: center;
  gap: 0.5rem;
  font-size: 0.875rem;
  color: #7f8c8d;
}

.custom-model-block select {
  width: 100%;
  margin-top: 0.25rem;
}

/* L2b：自定义权重下拉旁的常驻任务徽标（口径同数据集卡片 TASK_BADGE） */
.custom-task-badge {
  display: inline-block;
  margin-left: 0.5rem;
  padding: 0.1rem 0.5rem;
  font-size: 0.75rem;
  font-weight: 600;
  color: #2c5aa0;
  background: #eef4fd;
  border: 1px solid #c3d4f2;
  border-radius: 999px;
  vertical-align: middle;
}

/* L2b：classify 态「显示未识别权重」勾选开关 */
.unknown-weights-opt {
  display: flex;
  align-items: center;
  gap: 0.4rem;
  width: fit-content;
  margin-top: 0.35rem;
  font-size: 0.78rem;
  color: #5a6b81;
  cursor: pointer;
}
.unknown-weights-opt input {
  width: auto;
}

/* L2b：L2 面板 classify 口径占位文案 / 资源预估灰字 */
.l2-cls-note {
  margin-left: 0.5rem;
  font-size: 0.75rem;
  font-weight: 600;
  color: #8a6d1f;
  background: #fdf6e3;
  border: 1px solid #ecd9a0;
  border-radius: 999px;
  padding: 0.1rem 0.5rem;
}
.res-note-cls {
  font-size: 0.75rem;
  color: #8593a6;
  align-self: center;
}
.l2-cls-foot {
  padding: 0 0.8rem 0.4rem;
}

.refresh-btn {
  padding: 0.5rem 1rem;
  white-space: nowrap;
  display: inline-flex;
  align-items: center;
  gap: 0.25rem;
}

.model-selector {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 1rem;
}

.model-selector .version-select,
.model-selector .size-select {
  display: flex;
  flex-direction: column;
  gap: 0.25rem;
}

.model-selector label {
  font-size: 0.875rem;
  color: #7f8c8d;
}

.model-selector select {
  width: 100%;
}

/* L3：手选权重后版本/大小下拉置灰降级（保留 DOM，仅视觉降透明 + 禁用光标） */
.model-selector.manual-weight-locked {
  opacity: 0.55;
}
.model-selector.manual-weight-locked select {
  cursor: not-allowed;
}
/* L3：置灰原因说明，一行灰字 */
.manual-weight-note {
  display: block;
  margin-top: 4px;
  color: #95a5a6;
}

.loading-state {
  display: flex;
  align-items: center;
  justify-content: center;
  gap: 0.5rem;
  padding: 2rem;
  color: #7f8c8d;
}

.empty-state {
  padding: 2rem;
  text-align: center;
  color: #7f8c8d;
  background: #f8f9fa;
  border-radius: 4px;
}

button {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 0.25rem;
}

/* 任务名称可点击 */
.job-name {
  cursor: pointer;
}
.job-name:hover {
  color: #2c6fbb;
  text-decoration: underline;
}

/* 任务文件浏览器弹窗 */
.job-files-mask {
  position: fixed;
  inset: 0;
  background: rgba(0, 0, 0, 0.55);
  display: flex;
  align-items: center;
  justify-content: center;
  z-index: 1000;
  padding: 1.5rem;
}

.job-files-dialog {
  background: white;
  border-radius: 8px;
  width: 90%;
  max-width: 900px;
  max-height: 88vh;
  display: flex;
  flex-direction: column;
  overflow: hidden;
}

.viewer-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  padding: 1rem 1.25rem;
  border-bottom: 1px solid #eee;
}

.viewer-header h3 {
  margin: 0;
  color: #2c3e50;
}

.viewer-close {
  padding: 0.35rem 0.9rem;
  font-size: 0.875rem;
}

.viewer-header-actions {
  display: flex;
  align-items: center;
  gap: 0.5rem;
}

.viewer-header-actions a.secondary {
  text-decoration: none;
  display: inline-flex;
  align-items: center;
}

.binary-file-note {
  padding: 1.5rem 1.25rem;
  color: #666;
  font-size: 0.9rem;
  line-height: 1.6;
  text-align: center;
}

.binary-file-note::before {
  content: '📦';
  display: block;
  font-size: 2rem;
  margin-bottom: 0.5rem;
}

.viewer-section-title {
  padding: 0.75rem 1.25rem 0.25rem;
  font-weight: 600;
  color: #2c3e50;
  border-top: 1px solid #f0f0f0;
  margin-top: 0.5rem;
}

.viewer-tree {
  max-height: 50vh;
  overflow-y: auto;
  padding: 0.5rem 1.25rem 0.75rem;
}

.job-log-link {
  padding: 0.5rem 1.25rem 1rem;
  border-top: 1px solid #f0f0f0;
}

/* 文件内容预览弹窗 */
.file-preview-mask {
  position: fixed;
  inset: 0;
  background: rgba(0, 0, 0, 0.55);
  display: flex;
  align-items: center;
  justify-content: center;
  z-index: 1100;
  padding: 1.5rem;
}

.file-preview-dialog {
  background: white;
  border-radius: 8px;
  width: 80%;
  max-width: 900px;
  max-height: 88vh;
  display: flex;
  flex-direction: column;
  overflow: hidden;
}

.file-preview-img-wrap {
  flex: 1;
  overflow: auto;
  display: flex;
  align-items: center;
  justify-content: center;
  background: #f5f5f5;
  padding: 1rem;
}

.file-preview-img-wrap img {
  max-width: 100%;
  max-height: 100%;
  object-fit: contain;
}

/* 文本日志容器：必须成为 flex 滚动容器，否则 <pre> 撑出对话框、overflow:auto 失效、滚轮穿透到背景页 */
.text-preview-wrap {
  flex: 1 1 auto;
  min-height: 0;
  overflow: auto;
}

.file-preview-text {
  margin: 0;
  padding: 1rem 1.25rem;
  font-size: 0.8rem;
  line-height: 1.5;
  background: #fafbfc;
  white-space: pre-wrap;
  word-break: break-all;
  color: #2c3e50;
}

/* 早停完成徽标 */
.early-stop-badge {
  display: inline-block;
  margin-left: 0.4rem;
  padding: 0.1rem 0.5rem;
  background: #eafaf1;
  border: 1px solid #82e0aa;
  border-radius: 10px;
  color: #1e8449;
  font-size: 0.75rem;
  font-weight: bold;
  white-space: nowrap;
}

/* P6 GPU 熔断徽标（2.3） */
.gpu-abnormal-badge {
  display: inline-block;
  margin-left: 0.4rem;
  padding: 0.1rem 0.5rem;
  background: #fdf0ec;
  border: 1px solid #f0a08a;
  border-radius: 10px;
  color: #c0392b;
  font-size: 0.75rem;
  font-weight: bold;
  white-space: nowrap;
}

/* 2.4 跨代迁移徽标（任务卡） */
.migration-badge {
  display: inline-block;
  margin-left: 0.4rem;
  padding: 0.1rem 0.5rem;
  background: #eef3fd;
  border: 1px solid #9dbff2;
  border-radius: 10px;
  color: #1f5fbf;
  font-size: 0.75rem;
  font-weight: bold;
  white-space: nowrap;
}

/* ===== 2.4 跨代迁移训练区（微调模式） ===== */
.migration-block {
  margin-top: 0.75rem;
  padding: 0.6rem 0.75rem;
  background: #f6f9ff;
  border: 1px dashed #9dbff2;
  border-radius: 8px;
}
.migration-toggle {
  display: flex;
  width: fit-content; /* 批次E：勾选框行收紧为内容宽度，点右侧空白不再误勾选 */
  align-items: center;
  gap: 0.4rem;
  font-size: 0.85rem;
  cursor: pointer;
  color: #1f5fbf;
}
.migration-block > small {
  display: block;
  margin: 0.3rem 0 0.4rem;
  color: #7f8c8d;
}
.migration-selector {
  margin-top: 0.5rem;
  padding-top: 0.5rem;
  border-top: 1px solid #e3ebfa;
}
.migration-hint {
  display: block;
  margin-top: 0.4rem;
  color: #1f5fbf;
  font-weight: bold;
}
.migration-hint.warn {
  color: #e67e22;
}

/* ===== 训练失败原因弹窗（面向客户） ===== */
.failure-dialog {
  max-width: 560px;
}

.failure-body {
  padding: 1rem 1.25rem 1.25rem;
  overflow-y: auto;
}

.fail-emoji {
  margin-right: 0.2rem;
}

.fail-title {
  font-size: 1.15rem;
  font-weight: bold;
  color: #e74c3c;
}

.fail-reason {
  margin-top: 0.5rem;
  line-height: 1.6;
  color: #4a5568;
}

.fail-time {
  margin-top: 0.4rem;
  font-size: 0.8rem;
  color: #999;
}

.fail-steps {
  margin-top: 0.9rem;
  background: #fdf3f1;
  border: 1px solid #f5c6bc;
  border-radius: 6px;
  padding: 0.7rem 1rem 0.9rem;
}

.fail-steps-title {
  font-weight: bold;
  color: #c0392b;
  font-size: 0.9rem;
}

.fail-steps ol {
  margin: 0.5rem 0 0;
  padding-left: 1.25rem;
}

.fail-steps li {
  line-height: 1.7;
  font-size: 0.88rem;
  color: #34495e;
}

.fail-log {
  margin-top: 0.9rem;
}

.fail-log summary {
  cursor: pointer;
  font-size: 0.82rem;
  color: #7f8c8d;
  user-select: none;
}

.fail-log-text {
  margin: 0.5rem 0 0;
  padding: 0.6rem 0.8rem;
  background: #2d3436;
  color: #dfe6e9;
  font-size: 0.75rem;
  line-height: 1.5;
  border-radius: 4px;
  overflow: auto;
  max-height: 12rem;
  white-space: pre-wrap;
  word-break: break-all;
}

/* ===== 模型守门员：任务卡状态徽章与报告 ===== */
.gk-badge {
  display: inline-block;
  margin-left: 0.4rem;
  padding: 0.1rem 0.5rem;
  border-radius: 10px;
  font-size: 0.72rem;
  font-weight: bold;
  white-space: nowrap;
  vertical-align: middle;
}

.gk-production_ready {
  background: #eafaf1;
  border: 1px solid #82e0aa;
  color: #1e8449;
}

.gk-rejected {
  background: #fdecea;
  border: 1px solid #f5b7b1;
  color: #c0392b;
}

.gk-superseded {
  background: #fef9e7;
  border: 1px solid #f9e79f;
  color: #b7950b;
}

.gk-version {
  display: inline-block;
  margin-left: 0.5rem;
  font-size: 0.78rem;
  color: #7f8c8d;
  vertical-align: middle;
}

.gk-report {
  margin-top: 0.45rem;
  border: 1px solid #d7dde4;
  border-radius: 6px;
  background: #fafbfc;
}

.gk-report summary {
  cursor: pointer;
  padding: 0.45rem 0.7rem;
  font-size: 0.82rem;
  color: #34495e;
  user-select: none;
}

.gk-report-body {
  padding: 0.4rem 0.7rem 0.65rem;
  border-top: 1px dashed #dfe4ea;
}

.gk-report-text {
  font-size: 0.8rem;
  line-height: 1.6;
  color: #4a5568;
  word-break: break-word;
}

.gk-regressed {
  margin-top: 0.45rem;
  font-size: 0.78rem;
  color: #c0392b;
}

.gk-regressed-item {
  display: inline-block;
  margin: 0.15rem 0.25rem 0 0;
  padding: 0.05rem 0.45rem;
  background: #fdecea;
  border: 1px solid #f5b7b1;
  border-radius: 8px;
  font-weight: bold;
}

/* ===== 预训练权重开关 / 从零初始化（§3.2.1 / §3.2.2） ===== */
.pretrain-block {
  padding: 0.75rem 1rem;
  background: #f8f6fc;
  border: 1px solid #e8dff2;
  border-radius: 8px;
}
.check-line {
  font-weight: 700;
}
.pretrain-source {
  margin-top: 0.6rem;
  padding-top: 0.6rem;
  border-top: 1px dashed #dccfe8;
}
.source-radios {
  display: flex;
  gap: 1.25rem;
  margin-bottom: 0.5rem;
}
.source-radio {
  display: inline-flex;
  align-items: center;
  gap: 0.3rem;
  font-size: 0.85rem;
  color: #4a5568;
  cursor: pointer;
}
.source-radio input {
  width: auto;
}
.from-scratch-note {
  margin-top: 0.6rem;
  padding: 0.55rem 0.75rem;
  background: #fff8e6;
  border: 1px solid #f5dc9a;
  border-radius: 6px;
  font-size: 0.82rem;
  color: #8a6d1a;
  line-height: 1.5;
}
.from-scratch-note b {
  font-weight: bold;
}
/* 强制从零初始化链接（L3 高级模式底部） */
.l3-block {
  margin-top: 0.4rem;
  text-align: right;
}
.scratch-link {
  font-size: 0.78rem;
  color: #c0392b;
  text-decoration: underline dashed;
  cursor: pointer;
}
.scratch-link:hover {
  color: #922b21;
}

/* ===== L2 资源预估（§2.1：预计耗时 / 显存占用） ===== */
.l2-resource {
  display: flex;
  gap: 0.75rem;
  flex-wrap: wrap;
  margin-bottom: 0.45rem;
}
.res-item {
  font-size: 0.8rem;
  color: #34495e;
  background: #fff;
  border: 1px solid #d6e2f5;
  border-radius: 6px;
  padding: 0.25rem 0.6rem;
}

/* ===== 任务列表卡片（§2.2：状态色块 / Sparkline） ===== */
.job-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 0.6rem;
  margin-bottom: 0.5rem;
}
.job-head h3 {
  margin-bottom: 0;
}
.job-pill {
  flex-shrink: 0;
  font-size: 0.72rem;
  font-weight: bold;
  padding: 0.15rem 0.6rem;
  border-radius: 10px;
  color: #fff;
  white-space: nowrap;
}
.jp-done { background: #27ae60; }
.jp-run { background: #3498db; }
.jp-fail { background: #e74c3c; }
.jp-stop { background: #e67e22; }
.job-badges {
  display: flex;
  flex-wrap: wrap;
  gap: 0.25rem;
}
.job-badges span {
  margin-left: 0;
}
.spark-wrap {
  margin-top: 0.4rem;
  display: flex;
  align-items: center;
  gap: 0.5rem;
}
.spark-label {
  font-size: 0.72rem;
  color: #9b7ab8;
  white-space: nowrap;
}
.spark {
  flex: 1;
  height: 26px;
  border: 1px dashed #e3d8ee;
  border-radius: 4px;
  background: #fbf9fd;
}

/* ⋯ 更多操作菜单（§2.2 操作收敛） */
.job-more {
  position: relative;
}
.job-more-btn {
  padding: 0.3rem 0.6rem;
  font-size: 1rem;
  line-height: 1;
}
.job-more-menu {
  position: absolute;
  right: 0;
  top: calc(100% + 4px);
  z-index: 30;
  min-width: 130px;
  background: #fff;
  border: 1px solid #d7dde4;
  border-radius: 6px;
  box-shadow: 0 4px 14px rgba(0, 0, 0, 0.12);
  padding: 0.3rem;
  display: flex;
  flex-direction: column;
}
.job-more-item {
  display: block;
  width: 100%;
  text-align: left;
  padding: 0.4rem 0.6rem;
  font-size: 0.82rem;
  color: #34495e;
  background: none;
  border: none;
  border-radius: 4px;
  cursor: pointer;
}
.job-more-item:hover {
  background: #f2f5f9;
}
.job-more-item.link {
  color: #2c6fbb;
}
.job-more-item.danger {
  color: #e74c3c;
}
.job-more-item.danger:hover {
  background: #fdf0ee;
}
</style>
