<template>
  <div class="dataset-upload">
    <div class="card">
      <h2>上传数据集</h2>
      <div class="form-group">
        <label>上传目的</label>
        <div class="mode-seg">
          <button type="button" :class="{ on: uploadMode === 'train' }" @click="uploadMode = 'train'">训练集</button>
          <button type="button" :class="{ on: uploadMode === 'test' }" @click="uploadMode = 'test'">测试集（held-out）</button>
        </div>
        <small v-if="uploadMode === 'test'" class="form-hint">
          直接上传即成为该算法库的独立测试集（跳过灌桶/训练封板），用于同库多模型公平比对；仍会校验与同库训练图是否重复（泄漏检查），命中需强制放行。
        </small>
        <small v-else class="form-hint">上传后进入灌桶 → 封板 → 训练流程。</small>
      </div>
      <div class="form-group">
        <label>任务类型 <i class="required">*</i></label>
        <div class="mode-seg">
          <button type="button" :class="{ on: uploadTask === 'detect' }" @click="uploadTask = 'detect'">检测（水平框）</button>
          <button type="button" :class="{ on: uploadTask === 'segment' }" @click="uploadTask = 'segment'">分割（轮廓）</button>
          <button type="button" :class="{ on: uploadTask === 'obb' }" @click="uploadTask = 'obb'">旋转框（OBB）</button>
          <button type="button" :class="{ on: uploadTask === 'classify' }" @click="uploadTask = 'classify'">分类（整图打标）</button>
        </div>
        <small class="form-hint">
          决定标签的读法与写法：旋转框与分割四边形在标签文件里同形（9 列），必须靠这里声明区分。
          包内 data.yaml 带 task 时会自动识别，但仍以这里的选择为准；纯图片无标注的包也按此类型进入标注流程。
          分类数据集按「类别文件夹」上传，文件夹名即类别名（如 猫/001.jpg、狗/002.jpg），不含标注文件；标注方式是「看图改类别」，准备好后在列表点「去标注」逐张调整。
        </small>
      </div>
      <div class="form-group">
        <label>选择压缩包文件（支持 .zip / .tar / .tar.gz / .tgz）</label>
        <small class="form-hint">
          内置标准化引擎：VOC(XML) / COCO(JSON) 标注自动转换 YOLO 格式；文件夹结构不统一时自动扫描重组（图片与同名标签自动配对）。
          仅原图无标注时直接入池（status=unlabeled），随后到标注页画框。
        </small>
        <div v-if="selectedFile" class="selected-file">
          <span class="selected-file-icon">📦</span>
          <span class="selected-file-name">{{ selectedFile.name }}</span>
          <span class="selected-file-size">({{ formatSize(selectedFile.size) }})</span>
          <button v-if="!uploading" type="button" class="clear-file-btn" @click="clearSelectedFile" title="取消选择，重新挑选压缩包">✕ 取消选择</button>
        </div>
        <div v-else class="selected-file empty">尚未选择文件</div>
        <div class="upload-row">
          <input ref="fileInputRef" type="file" accept=".zip,.tar,.tgz,.tar.gz" id="datasetZip" @change="handleFileSelect" :disabled="uploading" class="file-input" />
          <label for="datasetZip" class="file-btn" :disabled="uploading">选择文件</label>
          <button class="upload-btn" @click="uploadFile" :disabled="!selectedFile || uploading || !uploadLibraryId">
            <span v-if="uploading" class="loading-spinner"></span>
            {{ uploading ? '上传中...' : (uploadMode === 'test' ? '上传为测试集' : '上传') }}
          </button>
          <!-- 上传中可随时中断；服务端会同步清理已接收的临时文件，不留残留 -->
          <button v-if="uploading" type="button" class="cancel-upload-btn" :disabled="cancellingUpload" @click="cancelUploadFlow">
            {{ cancellingUpload ? '清理中...' : '取消上传' }}
          </button>
        </div>
        <!-- 大压缩包上传耗时长，给出字节级进度，避免用户以为卡死重复点 -->
        <div v-if="uploading" class="upload-progress">
          <div class="upload-progress-bar" :style="{ width: uploadPercent + '%' }"></div>
          <span class="upload-progress-text">{{ uploadPercent }}%</span>
        </div>
        <small v-if="uploading" class="form-hint">取消会同时清理服务端已接收的临时文件，不会留下残留数据集。</small>
      </div>
      <div class="form-group">
        <label>归属算法库 <i class="required">*</i></label>
        <div class="library-row">
          <SearchableSelect
            v-model="uploadLibraryId"
            :options="librarySelectOptions"
            placeholder="点击输入关键字搜索算法库（如：安全带 / car）"
            :invalid="libraryTouched && !uploadLibraryId"
          />
          <button class="secondary" @click="createLibraryOpen = true" title="没有合适的算法库？先新建一个再归属">+ 新建算法库</button>
        </div>
        <small v-if="libraryTouched && !uploadLibraryId" class="form-hint error-hint">数据集必须归属一个算法库，请先选择；没有合适的库请点「+ 新建算法库」</small>
        <small v-else class="form-hint">归属决定训练产出的模型进入哪个算法库；导入后可在数据集列表里改归属</small>
      </div>
      <div v-for="task in uploadTasks" :key="task.datasetId" class="result">
        <button type="button" class="result-close" title="收起此卡片（数据集不受影响）" @click="removeTask(task)">✕</button>
        <p>✓ 上传成功: {{ task.datasetId }}<span class="auto-create-tag">（已归属算法库 {{ libraryName(task.libraryId) }}）</span></p>
        <p v-if="isPreparing(task.datasetId)" class="auto-prepare-tip">
          <span class="loading-spinner"></span>正在后台自动准备数据集（解压/重组/统计），期间可继续上传下一个数据集...
        </p>
        <!-- 选错文件夹时一键撤销：复用删除接口，清掉目录 + 原始压缩包 + 桶账本 + PG 影子库 -->
        <div class="result-undo">
          <button type="button" class="danger" :disabled="isPreparing(task.datasetId) || task.undoing" @click="undoUpload(task)">
            {{ task.undoing ? '撤销中...' : '撤销本次上传（选错了）' }}
          </button>
          <small v-if="isPreparing(task.datasetId)">正在自动准备数据集，准备完成后即可撤销。</small>
          <small v-else>会删除刚生成的数据集、上传的压缩包及全部关联记录，不保留任何文件。</small>
        </div>
        <div v-if="task.mode === 'test'" class="testset-result">
          <p v-if="task.sealed">✓ 已封板为算法库测试集：版本 v{{ task.sealed.sealed_version }}，共 {{ task.sealed.image_count }} 张，类别 {{ (task.sealed.names || []).join('、') }}</p>
          <p v-if="task.sealed && task.sealed.leakage" :class="['leak-verdict', task.sealed.leakage.verdict]">
            泄漏检查：{{ task.sealed.leakage.verdict === 'clean' ? '无重复（clean）' : ('命中 ' + task.sealed.leakage.overlap_md5 + ' 张重复图') }}
          </p>
          <p v-if="task.leak" class="leak-warn">⚠ 封板被拦截：{{ task.leak }}</p>
          <button v-if="task.leak" type="button" class="warning" :disabled="task.sealing" @click="forceAsTestSet(task)">
            {{ task.sealing ? '强制封板中...' : '强制放行（确认无泄漏风险）' }}
          </button>
        </div>
      </div>
    </div>

    <div class="card">
      <h2>数据集列表</h2>
      <button @click="loadDatasets()" :disabled="loading" class="secondary">
        <span v-if="loading" class="loading-spinner"></span>
        {{ loading ? '加载中...' : '刷新' }}
      </button>
      <div v-if="bucketNotice" class="bucket-notice" @click="dismissBucketNotice" title="点击关闭">{{ bucketNotice }}<span class="bucket-notice-close">✕</span></div>
      <button v-else-if="bucketNoticeDismissed && bucketNoticeLast" class="bucket-notice-restore" @click="restoreBucketNotice" title="恢复最近一次灌桶/封板提示">↻ 恢复上次提示</button>
      <div class="bucket-progress" :class="{ 'is-collapsed': bucketCollapsed }">
        <div class="bucket-progress-title">
          <span class="bucket-progress-heading">
            <button class="bucket-collapse-btn" @click="toggleBucketCollapsed" :title="bucketCollapsed ? '展开桶进度' : '收起桶进度'" :aria-expanded="!bucketCollapsed">{{ bucketCollapsed ? '▸' : '▾' }}</button>
            <span class="bucket-progress-label">桶进度（每桶满 <b>{{ sealMinImages }}</b> 张自动封板{{ perModelOverrideCount ? `，${perModelOverrideCount} 个库单独设置` : '' }}，标完的 A 包自动灌入）</span>
            <span v-if="bucketCollapsed && bucketBars.length" class="bucket-collapsed-summary">共 {{ bucketBars.length }} 个库</span>
          </span>
          <button class="threshold-gear" @click="openThresholdModal" title="修改封板/灌桶数量门槛">⚙ 门槛设置</button>
        </div>
        <template v-if="bucketBars.length && !bucketCollapsed">
          <div v-for="bar in bucketBars" :key="bar.model_id" class="bucket-model">
          <span class="bucket-model-tag">{{ modelName(bar.model_id) }}</span>
          <span v-if="bar.cap && bar.cap !== sealMinImages" class="bucket-own-th" :title="'该库单独门槛 ' + bar.cap + ' 张（全局默认 ' + sealMinImages + '）'">单独{{ bar.cap }}</span>
          <span v-for="s in bar.sealed" :key="s.version" class="bucket-sealed" :title="'已封板 ' + s.images + ' 张（' + formatTime(s.sealed_at) + '）'">B{{ String(s.version).replace('v', '') }} 已封板</span>
          <span class="bucket-recv">
            接收 B{{ bar.curIndex }}：
            <span class="bar"><span class="bar-fill" :style="{ width: bar.pct + '%' }"></span></span>
            <span class="bar-num">{{ bar.poured }} / {{ bar.cap || '--' }}</span>
          </span>
          </div>
        </template>
      </div>
      <!-- P1-5/P2-1：数据集列表筛选栏（按归属算法库 + 生命周期状态筛选） -->
      <div class="ds-filter-bar">
        <label class="ds-filter-item">
          <span>归属库</span>
          <select v-model="filterLibraryId">
            <option value="">全部库</option>
            <option value="__none__">未归属</option>
            <option v-for="lib in libraryOptions" :key="lib.model_id" :value="lib.model_id">{{ lib.display_name || lib.model_code || lib.model_id }}</option>
          </select>
        </label>
        <label class="ds-filter-item">
          <span>状态</span>
          <select v-model="filterStatus">
            <option value="">全部状态</option>
            <option v-for="s in statusOptions" :key="s" :value="s">{{ s }}</option>
          </select>
        </label>
        <span v-if="filterLibraryId || filterStatus" class="ds-filter-count">筛出 {{ visibleDatasets.length }} / {{ datasets.length }} 个</span>
      </div>
      <div v-if="loading" class="loading-state">
        <span class="loading-spinner large"></span>
        <span>加载数据集列表...</span>
      </div>
      <div v-else class="dataset-list">
        <!-- 数据池 ↔ 训练仓库分离（数据模块规范 §3）：未封板数据在池中可编辑，封板后为只读快照 -->
        <div v-for="section in datasetSections" :key="section.key" class="ds-section">
          <div class="ds-section-head">
            <span class="ds-section-title">{{ section.title }}</span>
            <small class="ds-section-desc">{{ section.desc }}</small>
            <span class="ds-section-count">{{ section.items.length }} 个</span>
          </div>
          <div v-if="!section.items.length" class="empty-state mini">{{ section.emptyText }}</div>
          <div v-for="dataset in section.items" :key="dataset.dataset_id" class="dataset-item" :data-ds="dataset.dataset_id">
          <div class="dataset-header">
            <h3 class="dataset-name" @click="viewDataset(dataset)" title="点击查看数据集文件夹结构">
              {{ dsTitle(dataset) }}
              <span v-if="dataset.task === 'classify'" class="badge badge-classify" title="分类（整图打标）数据集：类别 = 上传时的文件夹名">分类</span>
              <span v-if="dataset.task === 'classify' && dataset.user_keep_splits === true" class="badge badge-keep-splits" title="封板时保留你上传的 train/val 划分（仅对无验证集图的类别补抽）">保留上传划分</span>
              <span v-if="bucketBadge(dataset).text" :class="'badge ' + bucketBadge(dataset).cls">{{ bucketBadge(dataset).text }}</span>
              <span v-if="validationBadge(dataset).text" :class="'badge ' + validationBadge(dataset).cls" :title="validationBadge(dataset).tip">{{ validationBadge(dataset).text }}</span>
              <span v-if="alignmentBadge(dataset).text" :class="'badge ' + alignmentBadge(dataset).cls" :title="alignmentBadge(dataset).tip">{{ alignmentBadge(dataset).text }}</span>
              <!-- 准备失败态：仅 status==='failed' 显示（'uploaded' = 还没准备，不算失败），红色标签便于一眼识别 -->
              <span v-if="dataset.status === 'failed'" class="badge badge-prepare-failed" title="上次「准备」未成功，点右侧「准备」可重试">准备失败</span>
            </h3>
            <div class="dataset-actions">
              <button 
                @click="viewDataset(dataset)" 
                class="secondary"
                title="查看数据集图片"
              >查看</button>
              <button
                v-if="canPrepare(dataset)"
                @click="prepareItem(dataset)"
                class="secondary"
                :disabled="preparingDataset === dataset.dataset_id"
                title="从原始压缩包解压/重组/统计；用于修复准备中断、卡在未准备状态的数据集"
              >
                <span v-if="preparingDataset === dataset.dataset_id" class="loading-spinner"></span>
                {{ preparingDataset === dataset.dataset_id ? '准备中...' : '准备' }}
              </button>
              <button
                v-if="canReprepare(dataset)"
                @click="prepareItem(dataset, true)"
                class="secondary"
                :disabled="preparingDataset === dataset.dataset_id"
                title="重新解压/重组/统计（会先清空数据目录；仅对尚无标注的数据集开放）"
              >
                <span v-if="preparingDataset === dataset.dataset_id" class="loading-spinner"></span>
                {{ preparingDataset === dataset.dataset_id ? '准备中...' : '重新准备' }}
              </button>
              <button 
                v-if="dataset.status === 'prepared'"
                @click="goAnnotate(dataset)"
                class="secondary"
                :title="dataset.task === 'classify' ? '进入分类标注：查看图片并修改类别（封板后为只读）' : '打开该数据集的标注任务（无任务自动创建，直达标注页）'"
              >去标注</button>
              <button
                v-if="validationBadge(dataset).text"
                @click="revalidateItem(dataset)"
                class="secondary"
                :disabled="revalidatingDataset === dataset.dataset_id"
                title="重新扫描标签文件并刷新校验结果（导出/修复标注后点这里，再封板）"
              >
                <span v-if="revalidatingDataset === dataset.dataset_id" class="loading-spinner"></span>
                {{ revalidatingDataset === dataset.dataset_id ? '校验中...' : '重新校验' }}
              </button>
              <button
                v-if="canApprove(dataset)"
                @click="approveItem(dataset)"
                class="primary"
                :disabled="approvingDataset === dataset.dataset_id"
                title="人工审核确认标注无误后，该包才允许自动灌桶/封板"
              >
                <span v-if="approvingDataset === dataset.dataset_id" class="loading-spinner"></span>
                {{ approvingDataset === dataset.dataset_id ? '确认中...' : '审核通过' }}
              </button>
              <button
                v-if="canUnpour(dataset)"
                @click="unpourItem(dataset)"
                class="secondary"
                :disabled="unpouringDataset === dataset.dataset_id"
                title="撤回该包：把已灌入接收桶但尚未封板的图片退回，恢复可编辑"
              >
                <span v-if="unpouringDataset === dataset.dataset_id" class="loading-spinner"></span>
                {{ unpouringDataset === dataset.dataset_id ? '撤回中...' : '撤回' }}
              </button>
              <button 
                v-if="canSeal(dataset)"
                @click="sealDatasetItem(dataset)" 
                class="primary"
                :disabled="sealingDataset === dataset.dataset_id"
                title="封板后数据集只读，等待进入训练队列"
              >
                <span v-if="sealingDataset === dataset.dataset_id" class="loading-spinner"></span>
                {{ sealingDataset === dataset.dataset_id ? '封板中...' : '封板' }}
              </button>
              <button 
                v-else-if="dataset.stage === 'sealed'"
                class="secondary"
                disabled
                title="已封板（只读，等待训练）"
              >已封板</button>
              <button 
                @click="editDataset(dataset)" 
                class="secondary"
                :disabled="editingDataset === dataset.dataset_id || dataset.stage === 'sealed'"
              >
                <span v-if="editingDataset === dataset.dataset_id" class="loading-spinner"></span>
                {{ editingDataset === dataset.dataset_id ? '保存中...' : '编辑' }}
              </button>
              <button 
                v-if="dataset.status === 'prepared'"
                @click="exportAnnotated(dataset)" 
                class="secondary"
                :disabled="exportingDataset === dataset.dataset_id + '_annotated'"
              >
                <span v-if="exportingDataset === dataset.dataset_id + '_annotated'" class="loading-spinner"></span>
                {{ exportingDataset === dataset.dataset_id + '_annotated' ? '导出中...' : '导出（标注后）' }}
              </button>
              <button 
                v-if="dataset.status === 'prepared'"
                @click="exportOriginal(dataset)" 
                class="secondary"
                :disabled="exportingDataset === dataset.dataset_id + '_original' || dataset.task === 'classify'"
                :title="dataset.task === 'classify' ? '分类数据集请使用导出（标注后）' : ''"
              >
                <span v-if="exportingDataset === dataset.dataset_id + '_original'" class="loading-spinner"></span>
                {{ exportingDataset === dataset.dataset_id + '_original' ? '导出中...' : '导出（标注前）' }}
              </button>
              <button 
                @click="deleteDatasetItem(dataset.dataset_id)" 
                class="danger"
                :disabled="deletingDataset === dataset.dataset_id"
              >
                <span v-if="deletingDataset === dataset.dataset_id" class="loading-spinner"></span>
                {{ deletingDataset === dataset.dataset_id ? '删除中...' : '删除' }}
              </button>
            </div>
          </div>
          <p>数据集id：{{ dataset.dataset_id }}</p>
          <p class="lib-row">
            归属算法库:
            <b v-if="datasetLibraryId(dataset)">{{ libraryName(datasetLibraryId(dataset)) }}</b>
            <span v-else-if="libraryOrphaned(dataset)" class="badge badge-orphan" title="原归属算法库已被删除；数据集与标注数据均保留，点右侧「去归属」可重新归属">库已删除</span>
            <span v-else class="badge badge-unassigned">未归属</span>
            <button class="link-btn" @click="openBindDialog(dataset)" title="数据集必须归属一个算法库，训练产出才会进入该库">
              {{ datasetLibraryId(dataset) ? '改归属' : '去归属' }}
            </button>
          </p>
          <p>大小: {{ formatSize(dataset.size) }}</p>
          <p class="life-row">
            <span class="life-pill" :class="'life-' + lifecycleOf(dataset).key" :title="lifecycleOf(dataset).hint">{{ lifecycleOf(dataset).text }}</span>
            <span v-if="['training', 'completed'].includes(dataset.stage) && dataset.training_status" class="life-sub" :title="'training_status'">{{ trainingLabel(dataset.training_status) }}</span>
            <span v-if="dataset.stage === 'sealed'" class="life-lock" title="封板后为不可变快照（硬链接共享数据，仅供训练调用，不允许修改/删除）">🔒 不可变快照</span>
          </p>
          <!-- 生命周期进度条（数据模块 §3 状态机：入池 → 标注 → 审核 → 封板） -->
          <div class="life-track" :class="{ sk: lifecycleOf(dataset).skip }">
            <div v-for="(seg, i) in lifeSegments" :key="seg" class="life-seg" :class="{ on: i < lifecycleOf(dataset).idx, cur: i === lifecycleOf(dataset).idx }">
              <span class="life-dot"></span>
              <span class="life-seg-label">{{ seg }}</span>
            </div>
          </div>
          <p v-if="dataset.sealed_at">封板时间: {{ formatTime(dataset.sealed_at) }}</p>
          <!-- 准备失败原因：直接铺在卡片上（一行省略，悬停看全文），不让用户去别处找 -->
          <p v-if="dataset.status === 'failed' && dataset.prepare_error" class="ds-prepare-error" :title="dataset.prepare_error">准备失败原因: {{ dataset.prepare_error }}</p>
          <p v-if="dataset.image_count">图片数: {{ dataset.image_count }}<span v-if="dataset.stage === 'annotating' && !dataset.bucket_archived && thresholdForModel(datasetLibraryId(dataset)) > 0" style="color:#b26a00;font-size:0.8rem">（待封板 {{ dataset.image_count }} / {{ thresholdForModel(datasetLibraryId(dataset)) }} 张{{ dataset.image_count < thresholdForModel(datasetLibraryId(dataset)) ? `，还差 ${thresholdForModel(datasetLibraryId(dataset)) - dataset.image_count} 张` : '' }}）</span></p>
          <p v-if="dataset.label_count">标签数: {{ dataset.label_count }}</p>
          <p v-if="dataset.classes">类别: {{ dataset.classes.join(', ') }}</p>
          <p v-if="dataset.task === 'classify' && classDistText(dataset)">类别分布: {{ classDistText(dataset) }}</p>
          <p v-if="dataset.annotation_task_id" class="auto-task-hint">
              ✓ 已自动创建标注任务（{{ dataset.annotation_task_id }}）→ 点「去标注」直接标注
            </p>
          <p v-if="dataset.description">描述: {{ dataset.description }}</p>
          <p v-if="dataset.tags && dataset.tags.length">标签: {{ dataset.tags.join(', ') }}</p>
          </div><!-- /dataset-item -->
          </div><!-- /ds-section -->
        <div v-if="datasets.length === 0" class="empty-state">
          暂无数据集，请上传数据集
        </div>
      </div>
    </div>

    <!-- 数据集查看弹窗（统计信息 + 图片预览） -->
    <div v-if="viewingDataset" class="viewer-mask" @click.self="closeViewer">
      <div class="viewer-dialog">
        <div class="viewer-header">
          <h3>{{ viewingDataset.dataset_id }}</h3>
          <button class="secondary viewer-close" @click="closeViewer">关闭</button>
        </div>
        <div v-if="viewerLoading" class="loading-state">
          <span class="loading-spinner large"></span>
          <span>加载数据集详情...</span>
        </div>
        <div v-else class="viewer-body">
          <!-- 统计信息 -->
          <div class="viewer-stats">
            <div class="stat-item">
              <span class="stat-label">状态</span>
              <span class="stat-value">{{ viewerDetail?.status || viewingDataset.status }}</span>
            </div>
            <div class="stat-item">
              <span class="stat-label">任务类型</span>
              <span class="stat-value">{{ taskLabel(viewerDetail || viewingDataset) }}</span>
            </div>
            <div class="stat-item" v-if="(viewerDetail || viewingDataset)?.task === 'classify' && (viewerDetail || viewingDataset)?.user_keep_splits === true">
              <span class="stat-label">划分方式</span>
              <span class="stat-value"><span class="badge badge-keep-splits" title="封板时保留你上传的 train/val 划分（仅对无验证集图的类别补抽）">保留上传划分</span></span>
            </div>
            <div class="stat-item" v-if="classDistText(viewerDetail || viewingDataset)">
              <span class="stat-label">类别分布</span>
              <span class="stat-value">{{ classDistText(viewerDetail || viewingDataset) }}</span>
            </div>
            <div class="stat-item" v-if="viewerDetail?.image_count || viewingDataset.image_count">
              <span class="stat-label">图片数</span>
              <span class="stat-value">{{ viewerDetail?.image_count || viewingDataset.image_count }}</span>
            </div>
            <div class="stat-item" v-if="viewerDetail?.label_count || viewingDataset.label_count">
              <span class="stat-label">标注数</span>
              <span class="stat-value">{{ viewerDetail?.label_count || viewingDataset.label_count }}</span>
            </div>
            <div class="stat-item" v-if="viewerDetail?.images">
              <span class="stat-label">预览图</span>
              <span class="stat-value">{{ viewerDetail.images.length }} 张</span>
            </div>
            <div class="stat-item" v-if="viewerDetail?.prepared_at">
              <span class="stat-label">准备时间</span>
              <span class="stat-value">{{ formatTime(viewerDetail.prepared_at) }}</span>
            </div>
          </div>
          <div class="viewer-classes" v-if="viewerDetail?.classes?.length || viewingDataset.classes?.length">
            <span class="stat-label">类别:</span>
            <span class="viewer-class-tags">
              <span v-for="(c, i) in (viewerDetail?.classes || viewingDataset.classes)" :key="i" class="class-tag">{{ c }}</span>
            </span>
          </div>
          <!-- B-64 类别对齐闸门：未确认时封板会被明确拒绝，这里提供逐类确认入口 -->
          <div v-if="viewerDetail?.class_alignment" class="align-card" :class="'align-' + viewerDetail.class_alignment.status">
            <div class="align-head">
              <span class="align-title">类别对齐</span>
              <span :class="'align-status ' + viewerDetail.class_alignment.status">{{ alignStatusText(viewerDetail.class_alignment.status) }}</span>
            </div>
            <p class="align-summary">{{ viewerDetail.class_alignment.summary }}</p>
            <div v-if="viewerDetail.class_alignment.status === 'needs_confirm'" class="align-rows">
              <div class="align-row" v-for="p in (viewerDetail.class_alignment.pairs || [])" :key="p.src_index">
                <span class="align-src">{{ p.src_name }} <small>第 {{ p.src_index }} 类</small></span>
                <span class="align-arrow">→</span>
                <select v-model="alignChoices[p.src_index]" class="align-select">
                  <option value="">请选择…</option>
                  <option v-for="(nm, i) in (viewerDetail.class_alignment.canonical_names || [])" :key="i" :value="i">{{ nm }}（第 {{ i }} 类）</option>
                  <option value="__ignore__">忽略该类（丢弃这些框）</option>
                </select>
                <span v-if="p.status === 'ambiguous'" class="align-warn">有歧义，候选 {{ (p.candidates || []).join(', ') }}</span>
              </div>
              <div class="align-actions">
                <!-- F-30：未匹配类一键入库 + 自动映射（不必先去模型页手工加标签） -->
                <button class="secondary adopt-new-labels-btn" :disabled="alignSubmitting || adoptSubmitting"
                  title="把未匹配的源类批量追加进算法库标签字典，并自动完成映射" @click="adoptAndMapNewLabels">
                  <span v-if="adoptSubmitting" class="loading-spinner"></span>
                  {{ adoptSubmitting ? '入库中…' : '新增到算法库' }}
                </button>
                <button class="primary" :disabled="alignSubmitting || adoptSubmitting" @click="submitClassAlignment">
                  {{ alignSubmitting ? '处理中…' : '确认映射' }}
                </button>
                <span class="align-hint">未匹配的类可「新增到算法库」一键入库并自动映射；或逐类选择后确认。未确认不能封板/训练</span>
              </div>
            </div>
          </div>
          <div class="viewer-description" v-if="viewerDetail?.description || viewingDataset.description">
            {{ viewerDetail?.description || viewingDataset.description }}
          </div>

          <!-- 文件夹结构 -->
          <div class="viewer-section-title">文件夹结构</div>
          <div v-if="treeLoading" class="loading-state">
            <span class="loading-spinner large"></span>
            <span>加载文件夹结构...</span>
          </div>
          <div v-else-if="treeData" class="viewer-tree">
            <FolderTree
              :nodes="treeData.children"
              :depth="0"
              :expanded="treeExpanded"
              @toggle-dir="toggleDir"
              @open-file="openFile"
            />
          </div>
          <div v-else class="empty-state">暂无文件夹信息</div>

          <!-- 图片预览 + 样本池入库（1.6） -->
          <div class="viewer-section-title">
            图片预览
            <span class="section-hint">勾选图片可加入样本池（困难样本/背景负样本），训练时自动抽样并入</span>
          </div>
          <div v-if="viewerImages.length === 0" class="empty-state">
            该数据集尚无图片（或未执行"准备"操作）
          </div>
          <template v-else>
            <div class="pool-toolbar">
              <label class="pool-model-label">困难样本归属模型:</label>
              <select v-model="poolModelId" class="pool-model-select" title="困难样本必须归属模型，训练该模型时才会抽样并入">
                <option value="">-- 选择模型（困难样本必填）--</option>
                <option v-for="m in poolModels" :key="m.model_id" :value="m.model_id">
                  {{ m.display_name || m.name || m.model_code || m.model_id }}
                </option>
              </select>
              <button class="secondary pool-btn" @click="addSelectionToHardPool" :disabled="poolImagesSelected.length === 0 || !poolModelId || !!poolBusy">
                <span v-if="poolBusy === 'hard'" class="loading-spinner"></span>
                {{ poolBusy === 'hard' ? '入库中...' : `加入困难样本库（${poolImagesSelected.length}张）` }}
              </button>
              <button class="secondary pool-btn" @click="addSelectionToBackground" :disabled="poolImagesSelected.length === 0 || !!poolBusy">
                <span v-if="poolBusy === 'bg'" class="loading-spinner"></span>
                {{ poolBusy === 'bg' ? '入库中...' : `加入空白样本库（${poolImagesSelected.length}张）` }}
              </button>
              <button class="secondary pool-btn" @click="poolSelected = {}" :disabled="poolImagesSelected.length === 0">取消选择</button>
            </div>
            <div class="viewer-grid">
              <div v-for="img in viewerImages" :key="img" class="viewer-thumb" :class="{ 'thumb-selected': !!poolSelected[img] }" @click="togglePoolSelect(img)">
                <img :src="'/prod-api/static/' + img" loading="lazy" @error="handleImgError" />
                <span class="thumb-check" :class="{ checked: !!poolSelected[img] }">{{ poolSelected[img] ? '✓' : '' }}</span>
              </div>
            </div>
          </template>
        </div>
      </div>
    </div>

    <!-- 文件内容预览弹窗 -->
    <div v-if="filePreview" class="file-preview-mask" @click.self="closeFilePreview">
      <div class="file-preview-dialog">
        <div class="viewer-header">
          <h3>{{ filePreview.name }}</h3>
          <button class="secondary viewer-close" @click="closeFilePreview">关闭</button>
        </div>
        <div v-if="filePreviewIsImage" class="file-preview-img-wrap">
          <img :src="'/prod-api/static/' + filePreview.path" @error="handleImgError" />
        </div>
        <pre v-else class="file-preview-text">{{ filePreviewContent || '加载中...' }}</pre>
      </div>
    </div>

    <!-- 归属算法库：导入时必选，老数据可在这里补选，已归属的可改挂到其它库 -->
    <LibraryCreateModal v-model:open="createLibraryOpen" confirm-text="创建并选中" @created="onLibraryCreated" />

    <div v-if="bindDialog" class="modal-mask" @click.self="bindDialog = null">
      <div class="modal bind-modal">
        <h3>{{ datasetLibraryId(bindDialog) ? '修改归属算法库' : '选择归属算法库' }}</h3>
        <p class="modal-sub">{{ bindDialog.dataset_id }}<br />数据集必须归属一个算法库，训练产出的模型才会进入该库</p>
        <div class="form-field">
          <label>归属算法库 <i>*</i></label>
          <SearchableSelect v-model="bindLibraryId" :options="librarySelectOptions" placeholder="输入关键字搜索算法库" />
        </div>
        <div v-if="bindError" class="form-error">{{ bindError }}</div>
        <div class="modal-actions">
          <button class="secondary" @click="createLibraryOpen = true">+ 新建算法库</button>
          <button class="secondary" @click="bindDialog = null">取消</button>
          <button class="primary" @click="submitBind" :disabled="!bindLibraryId || binding">
            {{ binding ? '保存中...' : '保存' }}
          </button>
        </div>
      </div>
    </div>

    <!-- 改库拦截：类别对齐待确认弹窗 -->
    <ClassAlignConfirmDialog
      v-model:visible="alignConfirmOpen"
      :dataset-id="alignPending?.datasetId || ''"
      :report="alignPending?.report"
      :target-model-id="alignPending?.target || null"
      @confirmed="onAlignConfirmed"
    />

    <!-- B2/2a 分类上传保留划分询问框（仅 classify + train_val 布局弹出；检测/分割/OBB 不弹） -->
    <div v-if="keepSplitAsk" class="modal-mask" @click.self="resolveKeepSplitAsk(null)">
      <div class="modal keep-split-modal">
        <h3>该数据集已带 train/val 划分，是否保留？</h3>
        <p class="modal-sub">{{ keepSplitAsk.fileName }}</p>
        <div class="keep-split-options">
          <button type="button" class="keep-split-option primary" @click="resolveKeepSplitAsk(true)">
            <b>保留我的划分（推荐）</b>
            <small>封板时保留你的 train/val，一张不动；仅对没有验证集图的类别按 20% 补抽（已有 val 的类别不补差）。</small>
          </button>
          <button type="button" class="keep-split-option secondary" @click="resolveKeepSplitAsk(false)">
            <b>拆平重划（val 并入 train，封板时统一重划）</b>
            <small>把 val 里的图并回 train，封板时按每类 8:2 统一重新划分（与现行分类封板一致）。</small>
          </button>
        </div>
        <div class="modal-actions">
          <button class="secondary" @click="resolveKeepSplitAsk(null)" title="不选择：按平台缺省处理（保留划分）">跳过（默认保留）</button>
        </div>
      </div>
    </div>

    <!-- 封板/灌桶数量门槛设置弹窗 -->
    <div v-if="thresholdOpen" class="modal-mask" @click.self="thresholdOpen = false">
      <div class="modal threshold-modal">
        <h3>封板 / 灌桶数量门槛</h3>
        <p class="modal-sub">图片数达到该值才允许封板；自动灌桶每满该值封一个 B 桶。<br />未达门槛时仍可在封板确认里走「强制封板」，或等 {{ sealMaxDays }} 天时间窗口兜底。</p>
        <div class="form-field">
          <label>作用范围</label>
          <SearchableSelect v-model="thresholdScope" :options="thresholdScopeOptions" placeholder="输入关键字搜索算法库" />
          <small v-if="thresholdScope !== '__global__' && perModelOverrides[thresholdScope] === undefined" class="form-hint">该库当前跟随全局默认（{{ sealMinImages }} 张），保存后改为单独值</small>
          <small v-else-if="thresholdScope !== '__global__'" class="form-hint">该库已单独设置：{{ perModelOverrides[thresholdScope] }} 张</small>
        </div>
        <div class="form-field">
          <label>门槛值（张）</label>
          <input v-model.number="thresholdDraft" type="number" min="0" step="100" class="threshold-input" @keyup.enter="saveThreshold" />
          <small class="form-hint">0 = 关闭数量门槛（审核通过即可封板）；范围 0 ~ 1,000,000</small>
          <button v-if="thresholdScope !== '__global__'" class="link-btn" @click="resetScopeToGlobal">恢复跟随全局默认</button>
        </div>
        <div class="threshold-presets">
          <button v-for="p in [0, 1000, 2000, 5000, 10000]" :key="p" class="preset-btn" :class="{ active: thresholdDraft === p }" @click="thresholdDraft = p">
            {{ p === 0 ? '关闭门槛' : p + ' 张' }}
          </button>
        </div>
        <div v-if="thresholdError" class="form-error">{{ thresholdError }}</div>
        <!-- 手滑防护：新门槛会让该范围现存接收桶立即达到封板线，需勾选确认才能保存 -->
        <div v-if="pendingSealPreview.length" class="threshold-warn" :class="{ armed: thresholdAck }">
          <div class="threshold-warn-title">⚠ 保存后这些库的当前接收桶将<b>立即封板（不可逆）</b>：</div>
          <ul>
            <li v-for="p in pendingSealPreview" :key="p.model_id">{{ p.name }}：已灌 {{ p.poured }} 张 ≥ {{ thresholdDraft }}，封板为 B{{ p.curIndex }}</li>
          </ul>
          <label class="threshold-ack">
            <input type="checkbox" v-model="thresholdAck" /> 我已确认，接受以上封板结果
          </label>
        </div>
        <div class="modal-actions">
          <button class="secondary" @click="thresholdOpen = false">取消</button>
          <button class="primary" :class="{ danger: pendingSealPreview.length && !thresholdAck }" :disabled="savingThreshold || (pendingSealPreview.length > 0 && !thresholdAck)" @click="saveThreshold">
            {{ savingThreshold ? '保存中...' : (pendingSealPreview.length && !thresholdAck ? '请先勾选确认' : '保存') }}
          </button>
        </div>
      </div>
    </div>
  </div>
</template>

<script setup lang="ts">
import { ref, reactive, computed, watch, onMounted, onActivated, onDeactivated, nextTick } from 'vue'
import { useRouter, useRoute } from 'vue-router'
import { uploadDataset, cancelUpload, prepareDataset as prepareDst, listDatasets, getDataset, getDatasetTree, updateDataset, deleteDataset, sealDataset as sealDst, exportAnnotatedDataset, exportOriginalDataset, advanceBuckets, approveDatasetReview, unpourDatasetBucket, bindDatasetModel, getSealThreshold, setSealThreshold, setDatasetAsTestSet, confirmClassAlignment, adoptNewLabels, validateDataset } from '@/api/datasets'
import { listModels } from '@/api/models'
import { addHardSamples, addBackgroundSamples } from '@/api/samplePool'
import { downloadFile } from '@/utils/download'
import { dsTitle } from '@/utils/dsDisplay'
import { showConfirm, showPrompt } from '@/composables/useDialog'
import { showToast } from '@/utils/toast'
import { normalizeDetail } from '@/api/axios'
import FolderTree from '@/components/FolderTree.vue'
import LibraryCreateModal from '@/components/LibraryCreateModal.vue'
import ClassAlignConfirmDialog from '@/components/ClassAlignConfirmDialog.vue'
import SearchableSelect from '@/components/SearchableSelect.vue'

const selectedFile = ref<File | null>(null)
const router = useRouter()
const route = useRoute()
const uploadLibraryId = ref('')   // 导入时必选的归属算法库（库根记录 id）
const libraryTouched = ref(false) // 点过上传但没选库 → 显示红字提示
const createLibraryOpen = ref(false)
const uploadMode = ref<'train' | 'test'>('train')  // B-47：上传目的（训练集 / 测试集）
const uploadTask = ref<'detect' | 'segment' | 'obb' | 'classify'>('detect')  // 任务类型（必选，默认检测）：OBB 与分割标签同形，靠声明区分；classify=按类别文件夹上传
// B-50：上传结果改为任务卡列表——每次上传一张卡，新上传不挤旧卡（撤销/泄漏 verdict 各自独立）
interface UploadTaskCard {
  datasetId: string
  uploadId: string        // 服务端上传登记 id（撤销时按它清理登记条目）
  libraryId: string       // 快照：归属算法库（下拉框上传后自动清空，卡片显示不受影响）
  mode: 'train' | 'test'  // 快照：上传目的
  sealed: any             // 测试集封板结果（role=test 时）
  leak: string | null     // 泄漏拦截文案（非空时显示「强制放行」按钮）
  sealing: boolean        // 强制封板请求进行中
  undoing: boolean        // 撤销请求进行中
  prepareFailed?: boolean // 准备失败（保留卡片供撤销/重试判断）
  dismissTimer?: any      // 自动消失定时器（完成态卡片挂一段合理时间后自动收起）
}
const uploadTasks = ref<UploadTaskCard[]>([])

// B-51：任务卡生命周期 —— 完成态不永久挂屏
// 手动 ✕ 随时可关（准备中关掉会失去撤销入口，仅提示）；成功完成后 15s 自动收起；
// 泄漏待放行 / 准备失败的卡不自动消失，等用户处理完。
const removeTask = (task: UploadTaskCard) => {
  if (task.dismissTimer) { clearTimeout(task.dismissTimer); task.dismissTimer = null }
  const i = uploadTasks.value.indexOf(task)
  if (i >= 0) uploadTasks.value.splice(i, 1)
}
const scheduleTaskDismiss = (task: UploadTaskCard, delay = 15000) => {
  if (task.leak) return  // 泄漏待放行：保留操作入口
  if (task.dismissTimer) clearTimeout(task.dismissTimer)
  task.dismissTimer = setTimeout(() => removeTask(task), delay)
}
const allModels = ref<any[]>([]) // registry 记录（算法库下拉数据源）
const uploading = ref(false)
const uploadPercent = ref(0)   // 上传字节进度（0~100），仅在 uploading 时显示
// ===== B-38 上传可取消（选中后清空 / 上传中中断 / 完成后撤销）=====
const fileInputRef = ref<HTMLInputElement | null>(null)
const uploadAbort = ref<AbortController | null>(null)  // 中断上传请求
const currentUploadId = ref('')                        // 本次上传标识，服务端据此清理在途产物
const uploadCancelled = ref(false)                     // 防止「取消后响应才回来」又走成功分支
const cancellingUpload = ref(false)
const sealMinImages = ref(0)  // #6 封板数量门槛（来自后端），列表展示待封板进度
// 门槛在线设置（独立弹窗，持久化到后端 data/seal_threshold.json）
const thresholdOpen = ref(false)
const thresholdDraft = ref(0)
const thresholdError = ref('')
const sealMaxDays = ref(7)
const savingThreshold = ref(false)
const thresholdAck = ref(false)
// 作用范围：'__global__' = 全局默认；其他值 = 按库单独覆盖的 model_id
const thresholdScope = ref('__global__')
const perModelOverrides = ref<Record<string, number>>({})
const perModelOverrideCount = computed(() => buckets.value.filter((b: any) => Number(b.threshold) > 0 && Number(b.threshold) !== sealMinImages.value).length)
// 手滑防护：预览"若按 thresholdDraft 保存，哪些现存接收桶会立即封板"（只看作用范围内会封的桶）
const pendingSealPreview = computed(() => {
  const cap = Number(thresholdDraft.value)
  if (!Number.isInteger(cap) || cap <= 0) return []  // 0/非法值 = 关闭自动灌桶，不触发封板
  return bucketBars.value
    .filter(b => {
      if (thresholdScope.value !== '__global__' && b.model_id !== thresholdScope.value) return false
      return b.poured >= cap
    })
    .map(b => ({ model_id: b.model_id, name: modelName(b.model_id), poured: b.poured, curIndex: b.curIndex }))
})
// 门槛草稿值一变，确认勾选作废（防止先看清 2000 的后果、又改成 100 却没重新评估）
watch(thresholdDraft, () => { thresholdAck.value = false })
// 切换作用范围时，输入框回显该范围当前生效值
watch(thresholdScope, (scope) => {
  thresholdAck.value = false
  thresholdError.value = ''
  if (scope === '__global__') thresholdDraft.value = sealMinImages.value
  else thresholdDraft.value = perModelOverrides.value[scope] ?? sealMinImages.value
})
const openThresholdModal = async () => {
  thresholdError.value = ''
  thresholdAck.value = false
  try {
    const t = await getSealThreshold()
    sealMinImages.value = t.seal_min_images
    perModelOverrides.value = t.per_model || {}
    sealMaxDays.value = t.seal_max_days || 7
  } catch { /* 用列表接口已带回的值兜底 */ }
  thresholdScope.value = '__global__'
  thresholdDraft.value = sealMinImages.value
  thresholdOpen.value = true
}
// 当前库恢复跟随全局（删除按库覆盖）
const resetScopeToGlobal = async () => {
  if (thresholdScope.value === '__global__') return
  savingThreshold.value = true
  try {
    await setSealThreshold(-1, thresholdScope.value)
    thresholdOpen.value = false
    await loadDatasets(true)
  } catch (e: any) {
    thresholdError.value = '操作失败: ' + (e.response?.data?.detail || e.message)
  } finally {
    savingThreshold.value = false
  }
}
const saveThreshold = async () => {
  const v = Number(thresholdDraft.value)
  if (!Number.isInteger(v) || v < 0 || v > 1000000) {
    thresholdError.value = '门槛需为 0 ~ 1,000,000 的整数（0 表示关闭数量门槛）'
    return
  }
  if (pendingSealPreview.value.length && !thresholdAck.value) {
    thresholdError.value = '存在保存后会立即封板的接收桶，请先勾选确认'
    return
  }
  savingThreshold.value = true
  try {
    const scope = thresholdScope.value === '__global__' ? null : thresholdScope.value
    await setSealThreshold(v, scope)
    thresholdOpen.value = false
    await loadDatasets(true)  // 刷新列表，桶进度条按新门槛重算
  } catch (e: any) {
    thresholdError.value = '保存失败: ' + (e.response?.data?.detail || e.message)
  } finally {
    savingThreshold.value = false
  }
}
const datasets = ref<any[]>([])
const buckets = ref<any[]>([])      // B 系列：按模型桶进度（receiving + sealed）
const bucketNotice = ref('')        // 灌桶/封板结果提示（点击关闭）
// UX-4：提示持久化——✕ 关闭后留 ↻ 恢复入口；页面加载会自动重算提示，故同内容不视为新提示，避免关掉又弹回
const BN_LAST = 'bucket_notice_last', BN_KEY = 'bucket_notice_dismissed'
const bucketNoticeLast = ref(localStorage.getItem(BN_LAST) || '')
const bucketNoticeDismissed = ref(localStorage.getItem(BN_KEY) === '1')
watch(bucketNotice, (v) => {
  if (!v) return
  const isNew = v !== bucketNoticeLast.value
  bucketNoticeLast.value = v; localStorage.setItem(BN_LAST, v); if (isNew) { bucketNoticeDismissed.value = false; localStorage.removeItem(BN_KEY) } else if (bucketNoticeDismissed.value) bucketNotice.value = ''
})
const dismissBucketNotice = () => { bucketNotice.value = ''; bucketNoticeDismissed.value = true; localStorage.setItem(BN_KEY, '1') }
const restoreBucketNotice = () => { bucketNotice.value = bucketNoticeLast.value; bucketNoticeDismissed.value = false; localStorage.removeItem(BN_KEY) }
// 桶进度面板折叠状态持久化：切到别的页面再回来（组件重建）也不重置，避免每次展开一长列
const BK_COLLAPSED_KEY = 'bucket_progress_collapsed'
const bucketCollapsed = ref(localStorage.getItem(BK_COLLAPSED_KEY) === '1')
const toggleBucketCollapsed = () => {
  bucketCollapsed.value = !bucketCollapsed.value
  localStorage.setItem(BK_COLLAPSED_KEY, bucketCollapsed.value ? '1' : '0')
}
const loading = ref(false)
const preparingIds = ref(new Set<string>())  // B-49：正在自动准备的数据集 id 集合（上传口释放后可多个并发准备）
const isPreparing = (dsId: string) => preparingIds.value.has(dsId)
const editingDataset = ref<string | null>(null)  // 正在编辑的数据集ID
const deletingDataset = ref<string | null>(null)  // 正在删除的数据集ID
const exportingDataset = ref<string | null>(null)  // 正在导出的数据集ID
const sealingDataset = ref<string | null>(null)  // 正在封板的数据集ID
const revalidatingDataset = ref<string | null>(null)  // 正在重新校验的数据集ID
const approvingDataset = ref<string | null>(null)  // 正在审核确认的数据集ID
const unpouringDataset = ref<string | null>(null)  // 正在撤回（退桶）的数据集ID
const viewingDataset = ref<any | null>(null)  // 正在预览的数据集
const viewerImages = ref<string[]>([])  // 预览图片列表
const viewerLoading = ref(false)  // 预览加载状态
const viewerDetail = ref<any | null>(null)  // 数据集详情（统计信息）
const treeData = ref<any | null>(null)  // 文件夹结构树
const treeLoading = ref(false)  // 文件夹结构加载状态
const treeExpanded = reactive(new Set<string>())  // 已展开的目录节点
const filePreview = ref<any | null>(null)  // 正在预览的文件
const filePreviewIsImage = ref(false)  // 预览的是否为图片
const filePreviewContent = ref('')  // 文本文件内容

// ===== 样本池入库（1.6）=====
const poolModels = ref<any[]>([])      // 模型列表（困难样本归属选择）
const poolModelId = ref('')            // 选中的模型 id
const poolSelected = ref<Record<string, boolean>>({})  // 勾选的图片路径
const poolBusy = ref<'' | 'hard' | 'bg'>('')

/** 勾选图片路径集合（返回相对路径数组，入库时后端按文件名 stem 匹配） */
const poolImagesSelected = computed(() => Object.keys(poolSelected.value).filter(k => poolSelected.value[k]))

const togglePoolSelect = (imgPath: string) => {
  poolSelected.value[imgPath] = !poolSelected.value[imgPath]
}

// 加载模型列表（困难样本入库时选择归属模型）
const loadPoolModels = async () => {
  try {
    const result = await listModels()
    poolModels.value = (result.models || []).filter((m: any) => m.status !== 'deleted')
  } catch (e) {
    poolModels.value = []
  }
}

/** 加载算法库列表，供导入时必选归属（库 = 自身即库根的 registry 记录） */
const loadUploadModels = async () => {
  try {
    const result = await listModels()
    allModels.value = (result.models || []).filter((m: any) => m.status !== 'deleted')
    if (uploadLibraryId.value && !libraryOptions.value.some((l: any) => l.model_id === uploadLibraryId.value)) {
      uploadLibraryId.value = ''
    }
  } catch (e) {
    allModels.value = []
  }
}

// 算法库下拉数据源：library_root_id 指向自身（或老数据未写该字段）的记录的才是库，
// 训练产出的版本记录 library_root_id 指向所属库，不会出现在这里
const libraryOptions = computed(() =>
  allModels.value.filter((m: any) => (m.library_root_id || m.model_id) === m.model_id)
)

// 可搜索下拉的选项：保留「已挂 N 个数据集」提示，搜索时按整串匹配
const librarySelectOptions = computed(() => libraryOptions.value.map((lib: any) => ({
  value: lib.model_id,
  label: `${lib.display_name || lib.model_code || lib.model_id}${lib.dataset_count ? `（已挂 ${lib.dataset_count} 个数据集）` : ''}`,
})))
// 门槛弹窗多一个「全局默认」选项
const thresholdScopeOptions = computed(() => [
  { value: '__global__', label: '全局默认（未单独设置的算法库都用它）' },
  ...libraryOptions.value.map((lib: any) => ({
    value: lib.model_id,
    label: `仅 ${lib.display_name || lib.model_code || lib.model_id}（单独覆盖）`,
  })),
])

const libraryName = (id: string) => {
  const m = allModels.value.find(x => x.model_id === id)
  return m ? (m.display_name || m.model_code || m.model_id) : (id || '未归属')
}

// 数据集归属展示：新数据写 library_root_id，老数据只有 model_id（可能就是库根本身）；
// 指向已删除模型记录的悬空 id 不算归属，按「未归属」处理并允许补选
const datasetLibraryId = (d: any) => {
  const id = d?.library_root_id || d?.model_id || ''
  if (!id) return ''
  return libraryOptions.value.some((l: any) => l.model_id === id) ? id : ''
}

// P2-5：孤儿提示——归属字段有值但指向的算法库已被删除（datasetLibraryId 已做悬空归一）；
// allModels 未加载完成时不判，避免首帧把正常归属误闪为孤儿
const libraryOrphaned = (d: any) => {
  if (!allModels.value.length) return false
  const raw = d?.library_root_id || d?.model_id || ''
  return !!raw && !datasetLibraryId(d)
}

// 导入页新建算法库：只选中新库，不做页面跳转
function onLibraryCreated(meta: any) {
  loadUploadModels()
  if (meta?.model_id) {
    uploadLibraryId.value = meta.model_id
    libraryTouched.value = false
    if (bindDialog.value) bindLibraryId.value = meta.model_id
  }
}

// ===== 补选 / 改挂归属算法库（历史未归属的老数据集用这个）=====
const bindDialog = ref<any | null>(null)
const bindLibraryId = ref('')
const bindError = ref('')
const binding = ref(false)

// 改库触发类别对齐 needs_confirm：拦截后弹确认框（拦截式，不静默换库）
const alignConfirmOpen = ref(false)
const alignPending = ref<{ datasetId: string; target: string; report: any } | null>(null)

function openBindDialog(dataset: any) {
  bindDialog.value = dataset
  bindLibraryId.value = datasetLibraryId(dataset)
  bindError.value = ''
}

async function submitBind() {
  if (!bindDialog.value || !bindLibraryId.value) return
  binding.value = true
  bindError.value = ''
  try {
    await bindDatasetModel(bindDialog.value.dataset_id, bindLibraryId.value)
    bindDialog.value = null
    loadDatasets()
    loadUploadModels()
  } catch (e: any) {
    // 拦截式：换库触发类别对齐待确认 → 409 带报告，弹框让用户逐类确认后再发（带 decisions）
    if (e?.response?.status === 409 && e?.response?.data?.status === 'needs_confirm') {
      alignPending.value = {
        datasetId: bindDialog.value.dataset_id,
        target: bindLibraryId.value,
        report: e.response.data,
      }
      alignConfirmOpen.value = true
      return
    }
    bindError.value = '保存失败: ' + (e.response?.data?.detail || e.message)
  } finally {
    binding.value = false
  }
}

function onAlignConfirmed() {
  alignPending.value = null
  bindDialog.value = null
  loadDatasets()
  loadUploadModels()
}

// 从图片相对路径提取 stem（文件名去扩展名），供后端匹配图片与标注
const imageStems = (paths: string[]) =>
  paths.map(p => {
    const name = p.split('/').pop() || p
    const extIdx = name.lastIndexOf('.')
    return extIdx > 0 ? name.slice(0, extIdx) : name
  })

const addSelectionToHardPool = async () => {
  if (!viewingDataset.value || poolImagesSelected.value.length === 0) return
  if (!poolModelId.value) {
    showToast('请先选择困难样本归属模型（困难样本库按模型 1:1 隔离，训练该模型时才会抽样并入）', 'info', 4000)
    return
  }
  const ok = await showConfirm(`将 ${poolImagesSelected.value.length} 张图片（连同标注）加入模型 ${poolModelId.value} 的困难样本库？\n标注缺失的图片会跳过。`)
  if (!ok) return
  poolBusy.value = 'hard'
  try {
    const res = await addHardSamples({
      dataset_id: viewingDataset.value.dataset_id,
      model_id: poolModelId.value,
      image_names: imageStems(poolImagesSelected.value),
      version: 'v1'
    })
    showToast(`入库完成：新增 ${res.added} 张，跳过 ${res.skipped} 张（未找到/已存在）。\n该模型困难样本库现有 ${res.pool_image_count} 张。`, 'info', 4000)
  } catch (e: any) {
    if (!e?.__toastShown) showToast('加入困难样本库失败: ' + (e.response?.data?.detail || e.message), 'error', 4000)
  } finally {
    poolBusy.value = ''
  }
}

const addSelectionToBackground = async () => {
  if (!viewingDataset.value || poolImagesSelected.value.length === 0) return
  const ok = await showConfirm(`将 ${poolImagesSelected.value.length} 张图片作为无目标背景（负样本，配空标注）加入全局空白样本库？\n训练任意模型时可按比例抽样并入。`)
  if (!ok) return
  poolBusy.value = 'bg'
  try {
    const res = await addBackgroundSamples({
      dataset_id: viewingDataset.value.dataset_id,
      image_names: imageStems(poolImagesSelected.value),
      version: 'v1'
    })
    showToast(`入库完成：新增 ${res.added} 张，跳过 ${res.skipped} 张。`, 'info', 4000)
  } catch (e: any) {
    if (!e?.__toastShown) showToast('加入空白样本库失败: ' + (e.response?.data?.detail || e.message), 'error', 4000)
  } finally {
    poolBusy.value = ''
  }
}

// 打开数据集查看（统计信息 + 图片预览）
const viewDataset = async (dataset: any) => {
  if (dataset.status !== 'prepared') {
    showToast('该数据集尚未"准备"，无法查看。请先执行"准备"操作。', 'info', 4000)
    return
  }
  viewingDataset.value = dataset
  viewerLoading.value = true
  viewerImages.value = []
  viewerDetail.value = null
  poolSelected.value = {}  // 打开新数据集时清空勾选
  Object.keys(alignChoices).forEach(k => delete alignChoices[Number(k)])  // 清空上次类别选择
  try {
    const result = await getDataset(dataset.dataset_id)
    viewerDetail.value = result
    viewerImages.value = result.images || []
  } catch (e: any) {
    if (!e?.__toastShown) showToast('加载数据集详情失败: ' + (e.response?.data?.detail || e.message), 'error', 4000)
  } finally {
    viewerLoading.value = false
  }
  loadTree(dataset.dataset_id)
}

// 雪球闭环（1.8）：直达标注页 —— ?dataset_id=xxx，标注页优先复用已有任务/自动创建
// P-01：改用 router.push 走 SPA 跳转，避免整页刷新丢失前端状态
const goAnnotate = (dataset: any) => {
  router.push('/annotate?dataset_id=' + dataset.dataset_id)
}

// 关闭预览
const closeViewer = () => {
  viewingDataset.value = null
  viewerImages.value = []
  viewerDetail.value = null
  treeData.value = null
  treeExpanded.clear()
  closeFilePreview()
}

// 加载数据集文件夹结构
const loadTree = async (datasetId: string) => {
  treeLoading.value = true
  treeData.value = null
  treeExpanded.clear()
  try {
    const result = await getDatasetTree(datasetId)
    treeData.value = result.tree
  } catch (e) {
    treeData.value = null
  } finally {
    treeLoading.value = false
  }
}

// 展开/折叠目录
const toggleDir = (node: any) => {
  if (treeExpanded.has(node.path)) treeExpanded.delete(node.path)
  else treeExpanded.add(node.path)
}

const FILE_IMG_EXTS = ['jpg', 'jpeg', 'png', 'gif', 'webp', 'bmp']
// 后端返回的 ext 可能带点（如 ".jpg"），统一去掉点并转小写
const normalizeExt = (ext?: string) => (ext || '').replace(/^\./, '').toLowerCase()

// 点击文件：图片直接预览，文本读取内容
const openFile = async (node: any) => {
  filePreview.value = node
  filePreviewContent.value = ''
  filePreviewIsImage.value = FILE_IMG_EXTS.includes(normalizeExt(node.ext))
  if (filePreviewIsImage.value) return
  try {
    const res = await fetch('/prod-api/static/' + node.path)
    if (!res.ok) throw new Error('HTTP ' + res.status)
    filePreviewContent.value = await res.text()
  } catch (e: any) {
    filePreviewContent.value = '无法读取该文件：' + (e.message || e)
  }
}

// 关闭文件预览
const closeFilePreview = () => {
  filePreview.value = null
  filePreviewContent.value = ''
}

// 图片加载失败时的兜底（隐藏占位）
const handleImgError = (e: any) => {
  const el = e.target as HTMLImageElement
  el.style.display = 'none'
}

// 时间格式化
const formatTime = (t: any) => {
  if (!t) return ''
  const d = new Date(t)
  if (isNaN(d.getTime())) return String(t).slice(0, 19).replace('T', ' ')
  return d.toLocaleString('zh-CN')
}

// P2-6：文件大小按量级切换 B/KB/MB/GB，避免 <1MB 文件显示「0.00 MB」
const formatSize = (bytes: any) => {
  const n = Number(bytes || 0)
  if (!Number.isFinite(n) || n <= 0) return '0 B'
  if (n < 1024) return `${n} B`
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(2)} KB`
  if (n < 1024 * 1024 * 1024) return `${(n / 1024 / 1024).toFixed(2)} MB`
  return `${(n / 1024 / 1024 / 1024).toFixed(2)} GB`
}

// ===== 数据集生命周期状态（MLOps 1.1）：文字由 lifecycleOf 胶囊提供；训练子状态单独展示 =====
const TRAIN_STATUS_LABELS: Record<string, string> = {
  incomplete: '未完成训练',
  completed: '已完成训练',
}
const trainingLabel = (s?: string) => TRAIN_STATUS_LABELS[s || ''] || s || ''

// ===== B 系列：A包/归档/成品 标识 + 桶进度 =====
const modelName = (mid: string) => {
  const m = allModels.value.find(x => x.model_id === mid)
  return m ? (m.display_name || m.name || m.model_code || mid) : mid
}

// 卡片徽标：素材袋=A包，已归档=已归档→B{N}，桶成品=成品 B{N}（恒返回对象，便于模板直接用）
const bucketBadge = (d: any) => {
  if (!d) return { text: '', cls: '' }
  if (d.is_bucket_snapshot) return { text: `成品 B${d.bucket_index ?? ''}`, cls: 'badge-b' }
  if (d.bucket_archived) return { text: `已归档 → B${d.bucket_index ?? ''}`, cls: 'badge-archived' }
  if (d.model_id && d.stage && ['annotating', 'collecting'].includes(d.stage)) {
    const total = Number(d.image_count || 0)
    const done = Number(d.label_count || 0)
    if (d.review_approved) return { text: 'A包·已审核', cls: 'badge-a' }
    if (total > 0 && done >= total) return { text: 'A包·待审核', cls: 'badge-pending-review' }
    return { text: 'A包', cls: 'badge-a' }
  }
  return { text: '', cls: '' }
}

// 任务类型展示（分类数据集第一步：只在数据集页展示，标注/训练仍走原逻辑）
const TASK_LABELS: Record<string, string> = { detect: '检测', segment: '分割', obb: '旋转框', classify: '分类' }
const taskLabel = (d: any) => TASK_LABELS[d?.task] || '检测'
// 分类数据集类别分布：{"猫":12,"狗":8} → "猫 12 / 狗 8"
const classDistText = (d: any) => {
  const counts = d?.class_counts || {}
  return Object.keys(counts).map((k) => `${k} ${counts[k]}`).join(' / ')
}

// P2-3：标注校验徽标——后端 label_validation 为 failed 时卡片显示红色徽标，
// 悬浮（原生 title）展示明细：无效文件/行数 + 前 5 条错误，零新增组件
const validationBadge = (d: any) => {
  const v = d?.label_validation
  if (!v || v.status !== 'failed') return { text: '', cls: '', tip: '' }
  const errs: string[] = v.errors || []
  const tip = [
    `标注校验未通过：${v.invalid_files ?? 0} 个文件 / ${v.invalid_lines ?? 0} 行无效（已检查 ${v.checked_files ?? 0} 文件 ${v.lines_checked ?? 0} 行）`,
    v.checked_at ? `校验时间：${formatTime(v.checked_at)}` : '',
    ...errs.slice(0, 5),
    errs.length > 5 ? `…另有 ${errs.length - 5} 条错误` : ''
  ].filter(Boolean).join('\n')
  return { text: `校验✗ ${v.invalid_lines ?? 0} 行`, cls: 'badge-invalid', tip }
}

// 重新校验：校验✗ 徽标出现时卡片直接给入口（原来只在算法库页 ⋯ 菜单里，藏太深）。
// 导出/修复标注后旧 label_validation 缓存不会自动刷新，点这里重扫并更新徽标，再封板。
async function revalidateItem(d: any) {
  revalidatingDataset.value = d.dataset_id
  try {
    const v: any = await validateDataset(d.dataset_id)
    if (v?.status === 'ok') {
      showToast('校验通过：0 行异常，可以封板', 'success', 4000)
    } else {
      showToast(`校验仍未通过：${v?.invalid_lines ?? 0} 行异常（${v?.invalid_files ?? 0} 个文件），请修复标注或先导出`, 'error', 5000)
    }
  } catch (e: any) {
    if (!e?.__toastShown) showToast('校验失败: ' + (e.response?.data?.detail || e.message), 'error', 4000)
  } finally {
    revalidatingDataset.value = null
    loadDatasets(true)
  }
}

// B-64 类别对齐闸门：卡片徽标 + 详情弹窗里逐类人工确认（零新增组件库依赖）
const alignChoices = reactive<Record<number, string>>({})
const alignSubmitting = ref(false)
const alignStatusText = (s: string) => ({
  aligned: '已对齐', needs_confirm: '待确认', confirmed: '已人工确认', no_model: '无标签字典'
} as Record<string, string>)[s] || s

const alignmentBadge = (d: any) => {
  const a = d?.class_alignment
  if (a?.status === 'needs_confirm') {
    return { text: '类别待确认', cls: 'badge-align-warn', tip: a.summary || '类别与库标签字典未对齐' }
  }
  return { text: '', cls: '', tip: '' }
}

const submitClassAlignment = async () => {
  const a = viewerDetail.value?.class_alignment
  const dsId = viewingDataset.value?.dataset_id
  if (!a || !dsId || a.status !== 'needs_confirm') return
  const decisions: Array<{ src_index: number; target_id: number | null }> = []
  for (const i of (a.unresolved || [])) {
    const v = alignChoices[i]
    // 目标类下标可为 0（数字 0 是 falsy），不能用 !v 判断未选
    if (v === undefined || v === null || v === '') {
      showToast(`请先为「${a.source_classes?.[i] ?? '第 ' + i + ' 类'}」选择对应标签，或选择「忽略该类」`, 'info', 4000)
      return
    }
    decisions.push({ src_index: Number(i), target_id: v === '__ignore__' ? null : Number(v) })
  }
  alignSubmitting.value = true
  try {
    const res = await confirmClassAlignment(dsId, decisions)
    showToast(res.summary || '类别映射已确认', 'success', 4000)
    viewerDetail.value = await getDataset(dsId)
    Object.keys(alignChoices).forEach(k => delete alignChoices[Number(k)])
    await loadDatasets(true)
  } catch (e: any) {
    showToast('确认失败: ' + (e.response?.data?.detail || e.message), 'error', 5000)
  } finally {
    alignSubmitting.value = false
  }
}

// F-30 标签一键入库：未匹配源类批量入库 → 用返回的 mapping_suggestions 整表 confirm → 刷新状态
const adoptSubmitting = ref(false)
const adoptAndMapNewLabels = async () => {
  const dsId = viewingDataset.value?.dataset_id
  if (!dsId || adoptSubmitting.value || alignSubmitting.value) return  // 防重复点击
  adoptSubmitting.value = true
  try {
    const res = await adoptNewLabels(dsId)  // 不传 items = 全部未匹配源类，中文名后端兜底
    // 入库后先刷新详情：拿到重算后的对齐报告（新 canonical 快照 + 剩余 unresolved）
    viewerDetail.value = await getDataset(dsId)
    const srcNames = (viewerDetail.value?.class_alignment?.source_classes || [])
    const leftTxt = (res.unresolved_after || []).map((i: number) => srcNames[i] ?? `第 ${i} 类`).join('、')
    // B-30 契约①：已人工确认分支（mapping_suggestions 为空），如实透出不谎报
    if (res.status === 'confirmed' && res.message) {
      showToast(res.message, 'info', 4500)
    } else if ((res.mapping_suggestions || []).length) {
      // 推荐链路：整表提交映射建议；aligned 时后端幂等早退返回 aligned，两种 status 均视为成功。
      // unresolved_after 非空时后端 confirm 要求剩余类全部给出决定（部分提交必 400），
      // 此分支不盲提，留给用户在弹窗里人工选完再点「确认映射」。
      if ((res.unresolved_after || []).length === 0) {
        const conf = await confirmClassAlignment(dsId, res.mapping_suggestions)
        if (conf.status === 'aligned' || conf.status === 'confirmed') {
          const addedTxt = (res.added || []).length
            ? `已新增标签：${res.added.join('、')}；`
            : '已入库，无需重复新增；'  // added 为空但 ok=true：幂等重提，如实提示而非报错
          showToast(`${addedTxt}已自动完成映射，可以封板`, 'success', 5000)
        } else {
          showToast('入库成功，但映射确认返回异常状态：' + (conf.status || '未知'), 'error', 5000)
        }
      } else {
        showToast(`已入库 ${(res.added || []).length} 个标签，但仍有 ${res.unresolved_after.length} 个类别未解析（${leftTxt}），请为剩余类选择标签或忽略后再确认映射`, 'info', 6000)
      }
    } else if ((res.unresolved_after || []).length) {
      // 无任何可提交建议且仍有未解析类：不谎报完成
      showToast(`仍有 ${res.unresolved_after.length} 个类别未解析（${leftTxt}），请人工选择标签或忽略后再确认映射`, 'info', 6000)
    } else {
      // B-30 契约②：没有待入库的未匹配源类（幂等兜底），如实透出
      showToast(res.message || '已入库，无需重复新增', 'info', 4500)
    }
    // 按刷新后的报告预填：已唯一解析的默认选中，剩余 ambiguous/unknown 留空待人工选
    const c: Record<number, string> = {}
    for (const pr of (viewerDetail.value?.class_alignment?.pairs || [])) {
      c[pr.src_index] = (pr.status === 'exact' || pr.status === 'alias' || pr.status === 'confirmed')
        ? String(pr.class_id) : ''
    }
    Object.keys(alignChoices).forEach(k => delete alignChoices[Number(k)])
    Object.assign(alignChoices, c)
    await loadDatasets(true)  // 静默刷新列表/卡片徽标
  } catch (e: any) {
    // 未绑定算法库等 400：原样透出后端指引文案，不静默失败
    showToast('一键入库失败: ' + (e.response?.data?.detail || e.message), 'error', 6000)
  } finally {
    adoptSubmitting.value = false
  }
}

// 桶进度条（每个模型一行：已封板版本 + 接收桶已灌/该库生效门槛）
const bucketBars = computed(() => buckets.value.map(b => {
  const recv = b.receiving || { index: 1, poured: 0 }
  const cap = Number(b.threshold ?? sealMinImages.value) || 0
  const poured = Number(recv.poured) || 0
  return {
    model_id: b.model_id,
    sealed: b.sealed || [],
    curIndex: recv.index,
    poured,
    cap,
    pct: cap > 0 ? Math.min(100, Math.round((poured / cap) * 100)) : 0,
  }
}))

// 某算法库生效的封板门槛（按库覆盖优先，否则全局默认）
const thresholdForModel = (mid: string | undefined) => {
  if (!mid) return sealMinImages.value
  const b = buckets.value.find((x: any) => x.model_id === mid)
  return Number(b?.threshold ?? sealMinImages.value) || 0
}

// 是否可封板：已准备 且 未进入 sealed/training/completed/failed 阶段 且 未归档（已归档的包已灌入桶）
const canSeal = (d: any) => {
  if (!d) return false
  if (d.bucket_archived) return false
  const s = d.stage
  if (['sealed', 'training', 'completed', 'failed'].includes(s)) return false
  return d.status === 'prepared'
}

// P1-5：库筛选（「未归属」用特殊值 __none__，悬空 library_root_id 经 datasetLibraryId 归一为未归属）
const filterLibraryId = ref('')
const matchLibrary = (d: any) => {
  if (!filterLibraryId.value) return true
  const id = datasetLibraryId(d)
  return filterLibraryId.value === '__none__' ? !id : id === filterLibraryId.value
}
// P2-1（含 P2-4）：状态筛选，选项与匹配依据均取自 lifecycleOf 的状态文案，与卡片进度条展示同源
const filterStatus = ref('')
// N-2-tidy：补「已归档」——lifecycleOf 在 bucket_archived=True 时返回该文案，缺此项会导致归档包在状态筛选里选不出来
const statusOptions = ['待标注', '标注中', '待审核', '待封板', '已封板', '已归档', '训练中', '已完成训练', '训练失败', '未归属']
const matchStatus = (d: any) => !filterStatus.value || lifecycleOf(d).text === filterStatus.value
const visibleDatasets = computed(() => datasets.value.filter((d: any) => matchLibrary(d) && matchStatus(d)))

// ===== 数据池 ↔ 训练仓库双分区（数据模块 §3/§4：未封板=池，封板=不可变快照） =====
// N-2：bucket_archived=True 的包已灌入接收桶（不再可编辑），强制归入训练仓库分区，
// 避免「已归档」的包仍留在「🌊 数据池（未封板 · 可编辑）」里与徽标语义打架
const poolDatasets = computed(() =>
  visibleDatasets.value.filter((d: any) => !d.bucket_archived && !['sealed', 'training', 'completed'].includes(d.stage))
)
const frozenDatasets = computed(() =>
  visibleDatasets.value.filter((d: any) => !!d.bucket_archived || ['sealed', 'training', 'completed'].includes(d.stage))
)
const datasetSections = computed(() => [
  {
    key: 'pool',
    title: '🌊 数据池（未封板 · 可编辑）',
    desc: '上传即入池：标注完成后达到封板阈值 → 点击「封板」生成不可变快照',
    emptyText: '数据池为空，请先在上方上传数据集',
    items: poolDatasets.value
  },
  {
    key: 'frozen',
    title: '🧊 训练数据集（已封板·可撤回）',
    desc: '已归档或封板后形成的不可变数据集版本，可被多个训练任务同时复用（硬链接零额外存储）',
    emptyText: '暂无已封板数据集：完成标注后在数据池中点击「封板」',
    items: frozenDatasets.value
  }
])

// 生命周期状态机（数据模块 §4.3）：Raw 入池 → 标注 → 审核待封板 → Frozen 封板
const lifeSegments = ['入池', '标注', '审核', '封板']
const lifecycleOf = (d: any) => {
  const s = d?.stage
  if (['sealed', 'training', 'completed'].includes(s)) {
    const text = s === 'sealed' ? '已封板' : s === 'training' ? '训练中' : '已完成训练'
    return { key: 'sealed', text, idx: 3, hint: '数据已封板为不可变快照，仅供训练任务调用', skip: false }
  }
  if (s === 'failed') {
    return { key: 'failed', text: '训练失败', idx: 2, hint: '该数据集训练未通过，保持未完成状态，可重新标注/封板参与下一轮训练', skip: true }
  }
  // N-2：bucket_archived=True = 该包已灌入接收桶（已归档），生命周期不再走「待封板/标注中」语义，
  // 否则会与卡片上的「已归档 → B{N}」徽标自相矛盾（徽标说已归档，胶囊说标注中/待封板）
  if (d?.bucket_archived) {
    return { key: 'archived', text: '已归档', idx: 3, hint: '该包已归档并灌入接收桶，不再参与待封板流程；如需恢复编辑可点「撤回」', skip: false }
  }
  if (!d?.model_id && !d?.bucket_archived) {
    return { key: 'unassigned', text: '未归属', idx: 0, hint: '尚未归属任何算法库，点数据集上的「去归属」补选后才能用于训练', skip: false }
  }
  if (s === 'collecting') {
    return { key: 'todo', text: '待标注', idx: 0, hint: '数据已导入数据池，尚未开始标注', skip: false }
  }
  if (canSeal(d)) {
    // P2-2：已 prepared 但未审核通过的，状态应为「待审核」而非「待封板」（复用 pending 样式）
    if (!d?.review_approved) {
      return { key: 'pending', text: '待审核', idx: 2, hint: '标注已准备就绪，等待人工审核通过后才能封板', skip: false }
    }
    return { key: 'pending', text: '待封板', idx: 2, hint: '标注完成且达到封板门槛（或准备就绪），等待封板确认', skip: false }
  }
  return { key: 'annotating', text: '标注中', idx: 1, hint: '标注工作正在进行', skip: false }
}

// 封板结果提示：把「这次到底导出了多少分割轮廓」说清楚，避免误以为整包都是分割标注
const sealMsg = (res: any, head: string) => {
  const s = res?.sealed_split
  if (!s || typeof s.segment_boxes !== 'number') return head
  if (!s.has_segment) return `${head}\n本批标注均为普通框（无轮廓），data.yaml 标记 task: detect`
  const extra = s.rect_boxes ? `\n另有 ${s.rect_boxes} 个普通框（无轮廓），训练分割时不会生成掩码` : ''
  return `${head}\n导出分割轮廓 ${s.segment_boxes} 个，data.yaml 已标记 task: segment${extra}`
}

// ===== 分类（classify）数据集封板：按类别 8:2 固定划分，比例不问用户 =====
// 分类的类别真值只存在于文件夹名（train/猫/001.jpg）里，封板由后端按每类 8:2 重新划分
// train/val 并生成**新数据集**（响应带 new_id，id 会变），所以前端：
//   1) 不弹「输入划分比例」，只弹一次确认；
//   2) 不提供「强制封板」后路（分类没有数量门槛，force 只会把类别数据搞坏）；
//   3) 成功后必须刷新列表 —— 旧 id 那一行已经失效。
const isClassifyDataset = (d: any) => String(d?.task || '').trim().toLowerCase() === 'classify'

// ===== B2/2a 上传保留划分询问框（仅 classify + 包内 train/val 都有图时弹） =====
// 布局判定只在浏览器端做（zip 中央目录只读成员名，不解压图片），不依赖 prepare 新字段——
// 后端 8000 旧代码 prepare 响应无 split_layout 时询问框照样能弹（待主会话重启后端联调）。
// 判定规则对齐后端 analyze_dataset_layout（dataset_service.py:781）：
//   顶层 train/ 或 val/ 存在 → split 模式；类别 = train|val 下第一层子目录；
//   train 与 val 都识别到类别图片 → train_val（否则 train_only，不弹框）。
//   过滤隐藏文件/__MACOSX/预览图（_result/_predict/_detect），后缀白名单同 IMG_SUFFIX。
const F2_IMG_SUFFIX = ['.jpg', '.jpeg', '.png', '.bmp', '.webp']
const F2_EXCLUDE_STEMS = ['_result', '_predict', '_detect']

// 只读 zip 中央目录（EOCD + central directory），拿全部成员名；非 zip / 读不出返回 null
const readZipEntryNames = async (file: File): Promise<string[] | null> => {
  try {
    const size = file.size
    if (size < 22) return null
    const tailLen = Math.min(size, 22 + 65535)
    const tail = new Uint8Array(await file.slice(size - tailLen).arrayBuffer())
    const dv = new DataView(tail.buffer)
    let eocd = -1
    for (let i = tail.length - 22; i >= 0; i--) {
      if (dv.getUint32(i, true) === 0x06054b50) { eocd = i; break }
    }
    if (eocd < 0) return null
    const count = dv.getUint16(eocd + 10, true)
    const cdOffset = dv.getUint32(eocd + 16, true)
    const cdSize = dv.getUint32(eocd + 12, true)
    if (cdOffset + cdSize > size) return null  // zip64 等异常布局：交给后端预检兜底
    const cd = new Uint8Array(await file.slice(cdOffset, cdOffset + cdSize).arrayBuffer())
    const cdv = new DataView(cd.buffer)
    const dec = new TextDecoder('utf-8')
    const names: string[] = []
    let p = 0
    for (let i = 0; i < count && p + 46 <= cd.length; i++) {
      if (cdv.getUint32(p, true) !== 0x02014b50) break
      const nameLen = cdv.getUint16(p + 28, true)
      const extraLen = cdv.getUint16(p + 30, true)
      const commentLen = cdv.getUint16(p + 32, true)
      names.push(dec.decode(cd.subarray(p + 46, p + 46 + nameLen)))
      p += 46 + nameLen + extraLen + commentLen
    }
    return names
  } catch {
    return null  // 解析失败不挡上传：布局判不出来就不弹框（缺省=保留，与后端一致）
  }
}

// 与后端 analyze_dataset_layout 同规则的纯前端判定：返回 'train_val' | 'train_only' | null（无法判定）
const detectClassifyLayout = (names: string[]): 'train_val' | 'train_only' | null => {
  const files: string[][] = []
  let hasSplit = false
  for (const rel of names) {
    const s = rel.replace(/\\/g, '/').trim()
    const parts = s.split('/').filter(p => p !== '' && p !== '.')
    if (!parts.length) continue
    const low = parts.map(p => p.toLowerCase())
    if (low.some(p => p.startsWith('.')) || low.includes('__macosx')) continue
    if (parts.length >= 2 && (low[0] === 'train' || low[0] === 'val')) hasSplit = true
    if (s.endsWith('/')) continue  // 目录条目
    const name = low[low.length - 1]
    const dot = name.lastIndexOf('.')
    if (dot < 0 || !F2_IMG_SUFFIX.includes(name.slice(dot))) continue
    const stem = name.slice(0, dot)
    if (F2_EXCLUDE_STEMS.some(k => stem.endsWith(k))) continue
    files.push(parts)
  }
  if (!hasSplit) return 'train_only'  // 无 train/val 顶层：准备后归 train_only，不弹框
  const seen = { train: false, val: false }
  for (const parts of files) {
    const top = parts[0].toLowerCase()
    if ((top === 'train' || top === 'val') && parts.length >= 3) seen[top as 'train' | 'val'] = true
  }
  return seen.train && seen.val ? 'train_val' : 'train_only'
}

// 询问框状态：null=不弹；选择 keep=true/false，直接关框/跳过 → 缺省不传（后端默认保留）
const keepSplitAsk = ref<{ fileName: string, resolve: (v: boolean | null) => void } | null>(null)
const askKeepSplits = (fileName: string) => new Promise<boolean | null>((resolve) => {
  keepSplitAsk.value = { fileName, resolve }
})
const resolveKeepSplitAsk = (v: boolean | null) => {
  const ask = keepSplitAsk.value
  keepSplitAsk.value = null
  ask?.resolve(v)
}

// 每类 8:2 预估（与后端同规则：验证集 = ceil(每类张数 × 20%)，至少 1 张，训练集至少留 1 张）
const classifySplitPlan = (d: any): Array<{ name: string, total: number, train: number, val: number }> => {
  const counts = d?.class_counts || {}
  return Object.keys(counts).map((name) => {
    const total = Number(counts[name]) || 0
    const val = Math.min(Math.max(Math.ceil(total * 0.2), 1), Math.max(total - 1, 0))
    return { name, total, train: total - val, val }
  })
}

// ===== B2/2b 保留路径封板确认框：三列真实数字（保留 train X / 保留 val Y / 补抽 Z） =====
// 数字来源：prepare 响应/meta 的 split_counts（B2 契约：{"train":{类别:张数},"val":{...}}）。
// 后端无独立预检接口（B2 文档只给 seal 响应三列），确认框在封板前按 split_counts 用与
// _seal_classify_keep_split（dataset_service.py:5206-5227）完全相同的规则计算预估：
//   仅 val=0 的类别补抽 ceil(n×0.2)、n≤1 抽 0、train 保底 1；已有 val 的类别不补差；
//   n==1 独苗不补抽、警告放行（文案与后端 :5217 逐字一致）。
// 拿不到 split_counts（旧后端/旧数据）→ 不编数，只讲规则。
const classifyKeepSealPlan = (d: any) => {
  const sc = d?.split_counts
  if (!sc || typeof sc !== 'object' || !sc.train || typeof sc.train !== 'object') return null
  const train: Record<string, number> = {}
  const val: Record<string, number> = {}
  for (const k of Object.keys(sc.train)) train[k] = Number(sc.train[k]) || 0
  for (const k of Object.keys(sc.val || {})) val[k] = Number((sc.val || {})[k]) || 0
  const classes = Array.from(new Set([...Object.keys(train), ...Object.keys(val)])).sort()
  let keptTrain = 0, keptVal = 0, supplemented = 0
  const warnings: string[] = []
  const suppClasses: Record<string, number> = {}
  for (const c of classes) {
    const n = train[c] || 0
    const v = val[c] || 0
    keptTrain += n
    keptVal += v
    if (v > 0) continue  // 已有 val：一张不动，不补差（Q10）
    if (n <= 1) {
      if (n === 1) warnings.push(`类别「${c}」只有 1 张图且无验证集图，无法补抽（全留训练集），已放行`)
      continue
    }
    let pick = Math.ceil(n * 0.2)
    if (n - pick < 1) pick = n - 1  // train 保底 1
    if (pick > 0) { supplemented += pick; suppClasses[c] = pick }
  }
  return { keptTrain, keptVal, supplemented, warnings, suppClasses }
}

// 保留路径确认文案：三列真实数字 + 补抽口径 + 独苗警告（后端同文案）
const classifyKeepSealConfirmText = (d: any) => {
  const plan = classifyKeepSealPlan(d)
  const head = '将保留你上传的 train/val 划分（已有验证集图的类别一张不动、不补差）；仅对没有 val 的类别按 20% 从 train 补抽（训练集至少留 1 张）。'
  if (!plan) return `${head}\n（暂无各类别 train/val 张数统计，实际数字以封板结果为准。）\n确定封板？`
  const suppNote = Object.keys(plan.suppClasses).length
    ? `（补抽类别：${Object.keys(plan.suppClasses).map(c => `${c} ${plan.suppClasses[c]} 张`).join('、')}）`
    : '（仅无 val 的类别）'
  const warnLines = plan.warnings.length ? `\n⚠ ${plan.warnings.join('\n⚠ ')}` : ''
  return `${head}\n保留 train ${plan.keptTrain} 张 / 保留 val ${plan.keptVal} 张 / 补抽 ${plan.supplemented} 张${suppNote}${warnLines}\n确定封板？`
}

// 分类封板确认文案：能拿到 class_counts 就摆真实数字，拿不到只讲规则，不编数
const classifySealConfirmText = (d: any) => {
  const head = '将按每个类别 8:2 划分：每类抽取约 20% 图片作为验证集（至少留 1 张在训练集）。'
  const plan = classifySplitPlan(d)
  if (!plan.length) return `${head}确定封板？`
  const lines = plan.map((p) => `${p.name} ${p.total} 张 → 训练 ${p.train} / 验证 ${p.val}`).join('；')
  return `${head}\n按当前分布预计：${lines}\n确定封板？`
}

// 分类封板成功提示：把后端返回的 class_splits 念出来，如「猫 训练 1 / 验证 1，狗 训练 1 / 验证 1」
const classifySealResultText = (res: any, oldId = '') => {
  const sp = res?.class_splits
  const newId = String(res?.new_id || '')
  const tail = newId && newId !== oldId ? `\n新数据集：${newId}` : ''
  // B2/2b 保留路径：响应带 seal_kept_user_splits / sealed_split.kept_user_splits 时，
  // 念三列真实数字（kept_train/kept_val/supplemented 顶层字段）+ 后端 warnings（独苗放行）
  if (res?.seal_kept_user_splits === true || res?.sealed_split?.kept_user_splits === true) {
    const kt = Number(res?.kept_train ?? 0), kv = Number(res?.kept_val ?? 0), su = Number(res?.supplemented ?? 0)
    const warns: string[] = Array.isArray(res?.sealed_split?.warnings) ? res.sealed_split.warnings : []
    const warnTail = warns.length ? `\n⚠ ${warns.join('\n⚠ ')}` : ''
    return `封板完成（保留上传划分）：保留 train ${kt} 张 / 保留 val ${kv} 张 / 补抽 ${su} 张${warnTail}${tail}`
  }
  const parts = (sp && typeof sp === 'object')
    ? Object.keys(sp).map((k) => {
        const s: any = (sp as any)[k] || {}
        return `${k} 训练 ${Number(s.train ?? 0)} / 验证 ${Number(s.val ?? 0)}`
      })
    : []
  if (!parts.length) return `封板完成：数据集已按每类 8:2 重新划分${tail}`
  return `封板完成：${parts.join('，')}${tail}`
}

// 封板（标注不完整时后端拒绝，可走强制封板 = 时间窗口兜底）
const sealDatasetItem = async (d: any) => {
  // 分类数据集：独立路径 —— 比例固定 8:2（不问用户），失败不提供 force 兜底
  if (isClassifyDataset(d)) {
    // B2/2b：user_keep_splits=true → 保留路径确认框（三列真实数字）；
    // false/null（旧数据/拆平集）确认框与 HEAD 逐字一致。
    const confirmText = d?.user_keep_splits === true
      ? classifyKeepSealConfirmText(d)
      : classifySealConfirmText(d)
    if (!(await showConfirm(confirmText))) return
    sealingDataset.value = d.dataset_id
    try {
      const res = await sealDst(d.dataset_id, false)
      showToast(classifySealResultText(res, d.dataset_id), 'success', 6000)
    } catch (e: any) {
      // 分类没有 force 这条后路（如「每类只有 1 张图」「已封板」）：直接展示后端原因
      if (!e?.__toastShown) {
        showToast('封板失败：' + (normalizeDetail(e?.response?.data?.detail) || e?.message || '未知错误'), 'error', 6000)
      }
    } finally {
      sealingDataset.value = null
      await loadDatasets()   // new_id ≠ 旧 id，不刷新这一行就是「死 id」
    }
    return
  }
  // 数量门槛提示（#6）：标注中且数量未达门槛 → 明确提示差额，避免封板被后端拒绝
  const imgN = Number(d.image_count || 0)
  const minN = thresholdForModel(datasetLibraryId(d))
  const sealNote = minN > 0 && imgN > 0 && imgN < minN
    ? `\n⚠ 当前 ${imgN} 张 < 封板门槛 ${minN} 张：直接封板会被拒绝，需走「强制封板」兜底`
    : ''
  const ratio = d.split_ratio || { train: 0.7, val: 0.15, test: 0.15 }
  const input = window.prompt(
    '请输入数据集划分比例（训练,验证,测试，逗号分隔，如 0.7,0.15,0.15）：' + sealNote,
    `${ratio.train},${ratio.val},${ratio.test ?? 0}`
  )
  if (input === null) return
  const parts = input.split(/[,，、\s]+/).map(Number)
  if (parts.length < 2 || parts.some(n => Number.isNaN(n) || n < 0) || parts.reduce((a, b) => a + b, 0) <= 0) {
    showToast('输入无效，请用逗号分隔三个非负数字，如：0.7,0.15,0.15', 'info', 4000)
    return
  }
  const t = parts[0], v = parts[1], te = parts[2] ?? 0
  const ok = await showConfirm(
    `确定封板数据集 ${d.dataset_id} 吗？\n` +
    `划分比例：训练:验证:测试 = ${t} : ${v} : ${te}\n` +
    `封板后数据集变为只读，等待进入训练队列。`
  )
  if (!ok) return
  sealingDataset.value = d.dataset_id
  try {
    const res = await sealDst(d.dataset_id, false, { train: t, val: v, test: te })
    showToast(sealMsg(res, '封板成功'), 'info', 4000)
  } catch (e: any) {
    const msg = normalizeDetail(e?.response?.data?.detail) || e?.message || '封板失败'
    // 后端业务闸门（类别未对齐等）拒绝时没有再问「强制封板」的意义：直接展示原因。
    // 分类现在有独立分支、走不到这里；保留「分类数据集/暂不支持」判定是为了兜底
    // （旧后端 / 列表接口缺 task 字段时会被误判成非分类），免得再多挨一次同样的拒绝。
    if (msg.includes('分类数据集') || msg.includes('暂不支持')) {
      if (!e?.__toastShown) showToast('封板被拦截：' + msg, 'error', 6000)
      return
    }
    const force = await showConfirm(`${msg}\n\n是否需要强制封板（时间窗口兜底，跳过标注完成条件）？`)
    if (force) {
      try {
        const res2 = await sealDst(d.dataset_id, true, { train: t, val: v, test: te })
        showToast(sealMsg(res2, '强制封板成功'), 'info', 4000)
      } catch (e2: any) {
        if (!e2?.__toastShown) showToast('封板失败: ' + (normalizeDetail(e2?.response?.data?.detail) || e2?.message), 'error', 4000)
      }
    }
  } finally {
    sealingDataset.value = null
    loadDatasets()
  }
}

// ===== 审核门槛 / 撤回（灌桶前人工确认；未封板的已灌桶包可撤回恢复编辑） =====
// 可审核：已准备、未封板、未归档、尚未审核通过，且标注完成度达标
// P2-2：annotated_count 与后端 approve_review 判据同源（annotations/*.json 数 >= image_count），
// 避免前端出按钮但后端 400（image_count=0 时 0>=0 为真，与后端跳过校验一致）
const canApprove = (d: any) => {
  if (!d) return false
  if (d.review_approved || d.bucket_archived) return false
  if (['sealed', 'training', 'completed', 'failed'].includes(d.stage)) return false
  return d.status === 'prepared' && Number(d.annotated_count || 0) >= Number(d.image_count || 0)
}

// ===== 准备 / 重新准备（用户反馈 #46：准备中断后页面没有救回入口，只能删了重传） =====
const preparingDataset = ref<string | null>(null)   // 正在准备的数据集 id

const isFrozen = (d: any) => ['sealed', 'training', 'completed', 'failed'].includes(d?.stage)
// 可「准备」：尚未准备且未冻结
const canPrepare = (d: any) => !!d && d.status !== 'prepared' && !isFrozen(d)
// 可「重新准备」：已准备、无任何标注、未冻结（避免清目录破坏已标注数据）
const canReprepare = (d: any) =>
  !!d && d.status === 'prepared' && !isFrozen(d) && Number(d.annotated_count || 0) === 0

// 准备失败原因（可直接展示给用户）：优先用后端 detail（中文业务原因），
// 其次区分网络异常 / 服务端异常，避免把裸状态码或 axios 英文 message 甩给用户
const prepareFailReason = (error: any): string => {
  const detail = normalizeDetail(error?.response?.data?.detail)
  if (detail) return detail
  if (!error?.response) return '网络异常或请求超时'
  return '服务端异常，可稍后点「准备」重试'
}

// 上传失败原因（可直接展示给用户）：与 prepareFailReason 同构，但兜底文案针对「上传」场景
// （不能出现「点准备重试」这类误导）。优先后端 detail——上传前结构校验失败是 400 + 中文原因，
// 例如「分类数据集必须按类别文件夹上传：应形如 猫/001.jpg、狗/002.jpg…」
const uploadFailReason = (error: any): string => {
  const detail = normalizeDetail(error?.response?.data?.detail)
  if (detail) return detail
  if (!error?.response) return '网络异常或请求超时'
  return '服务端异常，请稍后重试'
}

const prepareItem = async (d: any, reprepare = false) => {
  const ok = await showConfirm(
    reprepare
      ? `要对数据集 ${d.dataset_id} 重新准备吗？\n「准备」会清空该数据集的数据目录并从原始压缩包重新解压、重新统计。\n（仅对尚无标注的数据集开放此操作）`
      : `要准备数据集 ${d.dataset_id} 吗？\n将从原始压缩包解压、重组为标准格式并统计（用于修复准备中断的数据集）。`
  )
  if (!ok) return
  preparingDataset.value = d.dataset_id
  try {
    await prepareDst(d.dataset_id)
    showToast('准备完成！', 'success')
  } catch (e: any) {
    // 后端业务校验失败已改为 400 + 中文 detail（拦截器不弹 4xx），这里直接把原因展示给用户
    if (!e?.__toastShown) showToast('准备失败：' + prepareFailReason(e), 'error', 5000)
  } finally {
    preparingDataset.value = null
    loadDatasets()
  }
}

// 可撤回：已灌入接收桶（archived/pending>0）但桶尚未封板（bucket_sealed==0）
const canUnpour = (d: any) => {
  if (!d) return false
  if (['sealed', 'training', 'completed'].includes(d.stage)) return false
  if ((Number(d.bucket_sealed) || 0) > 0) return false
  return !!d.bucket_archived || (Number(d.bucket_pending) || 0) > 0
}

const approveItem = async (d: any) => {
  const ok = await showConfirm(
    `确认数据集 ${d.dataset_id} 的标注已人工审核无误？\n` +
    `审核通过后该包才允许自动灌桶/封板（灌桶后仍可撤回，封板后不可逆）。`
  )
  if (!ok) return
  approvingDataset.value = d.dataset_id
  try {
    await approveDatasetReview(d.dataset_id)
  } catch (e: any) {
    if (!e?.__toastShown) showToast('审核确认失败: ' + (e.response?.data?.detail || e.message), 'error', 4000)
  } finally {
    approvingDataset.value = null
    loadDatasets()
  }
}

const unpourItem = async (d: any) => {
  const ok = await showConfirm(
    `撤回数据集 ${d.dataset_id}？\n` +
    `将把该包已灌入接收桶但尚未封板的图片退回，恢复为可编辑状态（需重新审核通过后才会再次灌桶）。`
  )
  if (!ok) return
  unpouringDataset.value = d.dataset_id
  try {
    await unpourDatasetBucket(d.dataset_id)
  } catch (e: any) {
    if (!e?.__toastShown) showToast('撤回失败: ' + (e.response?.data?.detail || e.message), 'error', 4000)
  } finally {
    unpouringDataset.value = null
    loadDatasets()
  }
}

const handleFileSelect = (event: Event) => {
  const target = event.target as HTMLInputElement
  if (target.files && target.files[0]) {
    selectedFile.value = target.files[0]
    // B-50：结果卡是任务列表，选新文件/取消选择均不影响旧卡
  }
}

// 清空所选文件（含 input.value，保证重新选同一个文件也会触发 change）
// B-50：结果卡是任务列表，与文件选择彻底解耦；「撤销本次上传」成功时才移除对应卡
const clearSelectedFile = () => {
  selectedFile.value = null
  uploadPercent.value = 0
  if (fileInputRef.value) fileInputRef.value.value = ''
}

const genUploadId = () => `u_${Date.now()}_${Math.random().toString(36).slice(2, 10)}`

// 取消上传：中断请求 + 通知服务端按 upload_id 清理在途产物（幂等，可与上传并发）
const cancelUploadFlow = async () => {
  if (!uploading.value) { clearSelectedFile(); return }
  if (cancellingUpload.value) return
  cancellingUpload.value = true
  uploadCancelled.value = true
  const id = currentUploadId.value
  uploadAbort.value?.abort()
  try {
    await cancelUpload(id)
    showToast('已取消上传，服务端临时文件已清理', 'info', 3000)
  } catch (error: any) {
    showToast('已中断上传，但服务端清理请求失败：' + (error.response?.data?.detail || error.message), 'error', 5000)
  } finally {
    clearSelectedFile()
    cancellingUpload.value = false
  }
}

// 撤销某次上传（选错文件夹）：复用删除接口，目录/压缩包/桶账本/PG 影子库一并清掉
const undoUpload = async (task: UploadTaskCard) => {
  const dsId = task.datasetId
  if (!dsId || task.undoing) return
  if (!(await showConfirm(`确定撤销本次上传吗？将删除数据集 ${dsId}、上传的压缩包及全部关联记录，不保留任何文件。`))) return
  task.undoing = true
  try {
    await deleteDataset(dsId)
    // 顺带清掉服务端上传登记条目（按本次上传自己的 upload_id）；失败不影响撤销结果（条目有 TTL 兜底）
    try { await cancelUpload(task.uploadId) } catch { /* 忽略 */ }
    removeTask(task)  // B-50/B-51：撤销成功移除对应卡（并清掉自动收起定时器）
    preparingIds.value.delete(dsId)  // 兜底：若撤销时该数据集仍在准备队列，同步移除
    clearSelectedFile()
    await loadDatasets()
    showToast('已撤销本次上传，相关文件全部清理', 'success')
  } catch (error: any) {
    if (!error?.__toastShown) showToast('撤销失败: ' + (error.response?.data?.detail || error.message), 'error', 4000)
  } finally {
    task.undoing = false
  }
}

const uploadFile = async () => {
  if (!selectedFile.value) return
  libraryTouched.value = true
  if (!uploadLibraryId.value) {
    showToast('请先选择该数据集归属的算法库（没有合适的库请点「+ 新建算法库」）', 'info', 4000)
    return
  }

  const mode = uploadMode.value  // B-49：快照上传目的，防止准备期间用户切换导致封板分支误判
  const taskType = uploadTask.value  // 快照任务类型（上传成功后可能切换，本次上传按快照声明）
  const libId = uploadLibraryId.value  // B-50：快照归属库（上传成功后下拉自动清空，卡片/toast 用快照）
  const uploadFileBlob = selectedFile.value  // B2/2a：快照本次上传的 zip（上传口随后清空，询问框还要读它的成员名）
  const controller = new AbortController()
  uploadAbort.value = controller
  currentUploadId.value = genUploadId()
  uploadCancelled.value = false
  uploading.value = true
  uploadPercent.value = 0
  try {
    const result = await uploadDataset(
      selectedFile.value, uploadLibraryId.value,
      (p) => { uploadPercent.value = p },
      { uploadId: currentUploadId.value, signal: controller.signal, role: mode, task: taskType }
    )
    // 取消竞态：响应回来前用户已取消，不要再落结果、不要再触发自动准备
    if (uploadCancelled.value) return
    loadDatasets()
    // B-50：为本次上传建一张结果任务卡（快照归属库/上传目的），后续上传只增卡不覆盖
    const task: UploadTaskCard = {
      datasetId: result.dataset_id, uploadId: currentUploadId.value,
      libraryId: libId, mode, sealed: null, leak: null, sealing: false, undoing: false,
    }
    uploadTasks.value.unshift(task)
    // B-50：归属下拉自动清空（卡片已快照归属，显示不受影响），迎接下一个数据集
    uploadLibraryId.value = ''
    libraryTouched.value = false
    // B-49：字节上传已完成、数据集已落库 —— 此刻立即释放上传口（清选择区 + 复位进度），
    // 自动准备在后台继续，准备期间即可选择并上传下一个数据集（大包解压不再堵住上传口）
    uploading.value = false
    uploadAbort.value = null
    uploadPercent.value = 0
    selectedFile.value = null
    if (fileInputRef.value) fileInputRef.value.value = ''
    // 上传成功后自动准备（后台执行，无需用户额外操作）
    preparingIds.value.add(result.dataset_id)
    try {
      // B2/2a：仅分类训练集上传弹「保留划分」询问框（检测/分割/OBB 一律不弹，测试集直封流程不弹）。
      // 布局在前端按 zip 成员名判定（train+val 都有类别图 = train_val）；判定失败不弹框。
      // 选保留 → keep_splits=true；选拆平 → false；关框/跳过 → 不传（后端缺省=保留，Q6）。
      let keepSplits: boolean | null | undefined = undefined
      if (taskType === 'classify' && mode === 'train') {
        const names = await readZipEntryNames(uploadFileBlob)
        if (names && detectClassifyLayout(names) === 'train_val') {
          const choice = await askKeepSplits(uploadFileBlob.name)
          if (choice !== null) keepSplits = choice
        }
      }
      await prepareDst(result.dataset_id, undefined, undefined, keepSplits)
      if (uploadCancelled.value) return
      if (mode === 'test') {
        // 直接上传测试集：准备完成后自动封板为 held-out 测试集（含泄漏检查）
        await sealTestSetAfterPrepare(task)
      } else {
        showToast(`上传并准备成功！数据集已归属算法库「${libraryName(libId)}」`, 'info', 4000)
        // B-51：训练集全部完成 → 挂 15s 供确认/撤销，然后自动收起
        scheduleTaskDismiss(task)
      }
      // B-50：任务卡一直保留，「撤销本次上传」在准备完成后仍然可用
      loadDatasets()
      loadUploadModels()
    } catch (error: any) {
      task.prepareFailed = true  // B-51：准备失败保留卡片（撤销入口），不自动消失
      // 字节上传本身已成功，文案必须区分「已上传，但准备失败」，并直接展示后端的中文原因。
      // toast 是单例（新提示覆盖旧提示），所以这里不看 __toastShown：拦截器那句会被这句覆盖，不会叠两条。
      showToast('已上传，但准备失败：' + prepareFailReason(error), 'error', 6000)
      loadDatasets()  // 刷新列表，让卡片带上 status=failed / prepare_error 的失败态
    } finally {
      preparingIds.value.delete(result.dataset_id)
    }
  } catch (error: any) {
    // 用户主动取消：不弹「上传失败」，清理提示由 cancelUploadFlow 给出
    if (uploadCancelled.value || controller.signal.aborted) return
    // 上传阶段被拒（如结构校验 400）：后端没有创建任何数据集记录，
    // 因此这里不跳转、不 loadDatasets()（否则会去刷一条不存在的记录）、不清空已选压缩包
    // （用户改完目录结构可直接重传）。文案固定「上传未成功：<原因>」，绝不出现「已上传」。
    if (!error?.__toastShown) showToast('上传未成功：' + uploadFailReason(error), 'error', 6000)
  } finally {
    // 成功 / 失败 / 取消 / 被拒 都会走到这里：必须复位上传口，
    // 否则 400 返回后按钮会卡在「上传中...」（进度条只在 uploading 时显示，一并归零）
    uploading.value = false
    uploadAbort.value = null
    uploadPercent.value = 0
  }
}

// B-47：直接上传测试集——准备完成后自动封板为算法库 held-out 测试集（含泄漏检查）
const sealTestSetAfterPrepare = async (task: UploadTaskCard) => {
  try {
    const r = await setDatasetAsTestSet(task.datasetId, false)
    task.sealed = r
    task.leak = null
    showToast('已封板为算法库测试集（held-out），可用于同库模型比对', 'success', 4000)
    // B-51：封板成功（含泄漏 clean）→ 挂 15s 供确认，然后自动收起
    scheduleTaskDismiss(task)
  } catch (error: any) {
    const detail = error.response?.data?.detail || error.message
    task.leak = detail
    if (!error?.__toastShown) showToast('测试集封板被拦截：' + detail, 'error', 5000)
  }
}

// 泄漏检查命中时，用户确认无风险后强制放行
const forceAsTestSet = async (task: UploadTaskCard) => {
  if (!task.leak) return
  task.sealing = true
  try {
    const r = await setDatasetAsTestSet(task.datasetId, true)
    task.sealed = r
    task.leak = null
    showToast('已强制封板为算法库测试集', 'success', 4000)
    scheduleTaskDismiss(task)  // B-51：强制放行成功也进入完成态自动收起
  } catch (error: any) {
    if (!error?.__toastShown) showToast('强制封板失败: ' + (error.response?.data?.detail || error.message), 'error', 5000)
  } finally {
    task.sealing = false
  }
}

const loadDatasets = async (silent = false) => {
  if (!silent) loading.value = true
  try {
    // B 系列：先触发按模型滚动灌桶（幂等，标注完成返回列表时自动执行），再拉取最新列表
    try {
      const adv = await advanceBuckets()
      const sealedN = (adv.sealed || []).length
      const pouredN = (adv.poured || []).length
      if (sealedN > 0) {
        bucketNotice.value = `自动灌桶完成：${pouredN} 个 A 包已入池，${sealedN} 个桶已封板`
      } else if (pouredN > 0) {
        bucketNotice.value = `已自动灌桶 ${pouredN} 个 A 包`
      }
      const reviewN = (adv.pending_review || []).length
      if (reviewN > 0) {
        bucketNotice.value = (bucketNotice.value ? bucketNotice.value + '；' : '') + `${reviewN} 个包标注完成，待人工审核通过后才会灌桶`
      }
    } catch (e) {
      // 灌桶失败不阻塞列表展示
    }
    const result = await listDatasets()
    datasets.value = result.datasets
    sealMinImages.value = result.seal_min_images || 0
    buckets.value = result.buckets || []
  } catch (error: any) {
    if (!error?.__toastShown) showToast('加载失败: ' + (error.response?.data?.detail || error.message), 'error', 4000)
  } finally {
    loading.value = false
  }
}

const editDataset = async (dataset: any) => {
  const description = await showPrompt('请输入数据集描述（可选）:', dataset.description || '')
  if (description === null) return
  
  const tagsInput = await showPrompt('请输入标签（逗号分隔，可选）:', dataset.tags ? dataset.tags.join(',') : '')
  const tags = tagsInput ? tagsInput.split(',').map(t => t.trim()).filter(t => t) : undefined
  
  editingDataset.value = dataset.dataset_id
  try {
    await updateDataset(dataset.dataset_id, {
      description: description || undefined,
      tags: tags
    })
    showToast('更新成功!', 'success')
    loadDatasets()
  } catch (error: any) {
    if (!error?.__toastShown) showToast('更新失败: ' + (error.response?.data?.detail || error.message), 'error', 4000)
  } finally {
    editingDataset.value = null
  }
}

const deleteDatasetItem = async (datasetId: string) => {
  if (!(await showConfirm(`确定要删除数据集 ${datasetId} 吗？此操作不可恢复！`))) return
  
  deletingDataset.value = datasetId
  try {
    await deleteDataset(datasetId)
    showToast('删除成功!', 'success')
    loadDatasets()
  } catch (error: any) {
    if (!error?.__toastShown) showToast('删除失败: ' + (error.response?.data?.detail || error.message), 'error', 4000)
  } finally {
    deletingDataset.value = null
  }
}

// 导出文件名：有业务名（dsTitle 且不等于 dataset_id）时前置业务名，否则保持原样
const exportName = (d: any, kind: string) => {
  const id = String(d?.dataset_id || '')
  const title = String(dsTitle(d) || '').trim()
  const prefix = title && title !== id ? `${title}_` : ''
  return `${prefix}${id}_${kind}.zip`
}

// 导出标注后的数据集
const exportAnnotated = async (d: any) => {
  const datasetId = d.dataset_id
  exportingDataset.value = datasetId + '_annotated'
  try {
    const blob = await exportAnnotatedDataset(datasetId)
    downloadFile(blob, exportName(d, 'annotated'))
    showToast('导出成功!', 'success')
  } catch (error: any) {
    if (!error?.__toastShown) showToast('导出失败: ' + (error.response?.data?.detail || error.message), 'error', 4000)
  } finally {
    exportingDataset.value = null
  }
}

// 导出标注前的数据集
const exportOriginal = async (d: any) => {
  const datasetId = d.dataset_id
  exportingDataset.value = datasetId + '_original'
  try {
    const blob = await exportOriginalDataset(datasetId)
    downloadFile(blob, exportName(d, 'original'))
    showToast('导出成功!', 'success')
  } catch (error: any) {
    if (!error?.__toastShown) showToast('导出失败: ' + (error.response?.data?.detail || error.message), 'error', 4000)
  } finally {
    exportingDataset.value = null
  }
}

// D-02：滚动 + 高亮指定数据集卡片（列表渲染完成后再定位）
// 用内联 style 而非 classList：Vue patch 元素时会把 class 重置回模板值，外部加的 class 会被抹掉，
// 但未绑定的内联 style 不受 class patch 影响，故高亮更稳。
const applyFocus = (id: string) => {
  const tryLocate = (attempt: number) => {
    const el = document.querySelector(`[data-ds="${CSS.escape(id)}"]`) as HTMLElement | null
    if (!el) {
      if (attempt < 10) setTimeout(() => tryLocate(attempt + 1), 100)  // 列表尚未渲染，重试
      return
    }
    el.scrollIntoView({ behavior: 'smooth', block: 'center' })
    el.style.setProperty('outline', '3px solid #f59e0b')
    el.style.setProperty('outline-offset', '1px')
    el.style.setProperty('box-shadow', '0 0 0 6px rgba(245, 158, 11, 0.35)')
    setTimeout(() => {
      el.style.removeProperty('outline')
      el.style.removeProperty('outline-offset')
      el.style.removeProperty('box-shadow')
    }, 4000)  // 高亮 4s 后淡出
  }
  nextTick(() => tryLocate(0))
}

const consumeFocus = () => {
  const f = (route.query.focus as string) || ''
  if (f) applyFocus(f)
  if (route.query.stage) filterStatus.value = route.query.stage === 'sealed' ? '已封板' : '训练失败'
}

// 弹窗打开期间锁住背景滚动：本页任一弹窗打开时，滚轮不再带动背后整页滚动
// （弹窗内部滚动由 .viewer-body / .file-preview-* 自己承接，overscroll-behavior 防穿透）。
// 关闭全部弹窗后恢复原值；keep-alive 切走页面时也必须恢复，避免把锁带到别的页面。
const anyModalOpen = computed(() =>
  !!viewingDataset.value || !!filePreview.value || !!bindDialog.value ||
  thresholdOpen.value || alignConfirmOpen.value || createLibraryOpen.value ||
  !!keepSplitAsk.value)  // B2/2a 保留划分询问框同样锁滚动
let _savedBodyOverflow = ''
let _bodyLocked = false
const lockBodyScroll = () => {
  if (_bodyLocked) return
  _savedBodyOverflow = document.body.style.overflow
  document.body.style.overflow = 'hidden'
  _bodyLocked = true
}
const unlockBodyScroll = () => {
  if (!_bodyLocked) return
  document.body.style.overflow = _savedBodyOverflow
  _bodyLocked = false
}
watch(anyModalOpen, (open) => { open ? lockBodyScroll() : unlockBodyScroll() })
onDeactivated(() => unlockBodyScroll())
// keep-alive 切回时若弹窗仍开着，watch 不会重触发（值没变），须按当前态补锁
onActivated(() => { if (anyModalOpen.value) lockBodyScroll() })

onMounted(async () => {
  // D-02：消费 ?focus= —— 列表加载后滚动到目标数据集并高亮
  await loadDatasets()
  loadPoolModels()
  loadUploadModels()
  consumeFocus()
})

// B-10：keep-alive 缓存后，切回本页不再无条件刷新。
// 之前每次 activated 都调 loadDatasets(true)，而它内部会执行 advance-buckets（灌桶/封板写操作）
// + 重新拉取列表 —— 普通切页也会触发，导致桶进度被改动、弹灌桶提示、列表重排，看起来像"刷新/状态丢失"。
// 现在只有从标注页/模型页带 ?focus= 或 ?stage= 返回时（确实需要重新定位）才刷新；
// 普通页面切换完全依赖缓存，不发任何请求。
let _dsFirstActivate = true
onActivated(() => {
  const skipRefresh = _dsFirstActivate
  _dsFirstActivate = false
  if (skipRefresh) return
  const needsRelocate = !!(route.query.focus || route.query.stage)
  if (needsRelocate) {
    loadDatasets(true)
    consumeFocus()
  }
})
</script>

<style scoped>
.upload-row {
  display: flex;
  align-items: center;
  gap: 0.75rem;
  margin-top: 0.25rem;
}

.upload-progress { position: relative; height: 18px; margin-top: .4rem; background: #eef1f3; border-radius: 4px; overflow: hidden; }
.upload-progress-bar { height: 100%; background: #3498db; transition: width .15s ease; }
.upload-progress-text { position: absolute; inset: 0; display: flex; align-items: center; justify-content: center; font-size: .72rem; color: #2c3e50; }

/* B-38：取消选择 / 取消上传 / 撤销本次上传 */
.clear-file-btn {
  margin-left: auto;
  flex-shrink: 0;
  padding: 0.2rem 0.55rem;
  font-size: 0.8rem;
  color: #c0392b;
  background: #fff;
  border: 1px solid #e6b0aa;
  border-radius: 4px;
  cursor: pointer;
  white-space: nowrap;
}
.clear-file-btn:hover { background: #fdedec; }

.cancel-upload-btn {
  height: 38px;
  padding: 0 1rem;
  font-size: 0.95rem;
  color: #c0392b;
  background: #fff;
  border: 1px solid #e6b0aa;
  border-radius: 4px;
  cursor: pointer;
  white-space: nowrap;
}
.cancel-upload-btn:hover:not(:disabled) { background: #fdedec; }
.cancel-upload-btn:disabled { opacity: 0.55; cursor: not-allowed; }

.result-undo {
  display: flex;
  align-items: center;
  gap: 0.75rem;
  flex-wrap: wrap;
  margin-top: 0.5rem;
}
.result-undo small { color: #7f8c8d; }

/* B-47：上传目的切换 + 测试集结果 */
.mode-seg { display: inline-flex; border: 1px solid #d9e1ea; border-radius: 8px; overflow: hidden; margin-bottom: 0.5rem; }
.mode-seg button { border: 0; background: #fff; padding: 0.5rem 1rem; cursor: pointer; font-size: 0.9rem; color: #4a5a6a; }
.mode-seg button.on { background: #2c6ec5; color: #fff; font-weight: 600; }
.mode-seg button:not(.on):hover { background: #f2f6fb; }

.testset-result { margin-top: 0.75rem; padding: 0.75rem; background: #f7fbff; border: 1px solid #d6e8fb; border-radius: 8px; }
.testset-result p { margin: 0.25rem 0; }
.testset-result .leak-verdict.clean { color: #1f9d55; font-weight: 600; }
.testset-result .leak-verdict.overlap { color: #e67e22; font-weight: 600; }
.testset-result .leak-warn { color: #c0392b; font-weight: 600; }
.testset-result .warning { background: #e67e22; color: #fff; border: 0; border-radius: 6px; padding: 0.45rem 0.9rem; cursor: pointer; margin-top: 0.5rem; }
.testset-result .warning:disabled { opacity: 0.55; cursor: not-allowed; }

.file-input {
  display: none;
}

.file-btn {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  height: 38px;
  padding: 0 1rem;
  background: #eef0f3;
  border: 1px solid #d0d3d8;
  border-radius: 4px;
  cursor: pointer;
  font-size: 0.95rem;
  color: #333;
  white-space: nowrap;
}

.file-btn:hover {
  background: #e2e5ea;
}

.upload-btn {
  background: #8e44ad;
  color: white;
  border: none;
  height: 38px;
  padding: 0 1.2rem;
  border-radius: 4px;
  cursor: pointer;
  font-weight: bold;
  font-size: 0.95rem;
  display: inline-flex;
  align-items: center;
  gap: 0.35rem;
  box-shadow: 0 2px 4px rgba(142, 68, 173, 0.3);
}

.upload-btn:disabled {
  background: #b9a0c9;
  cursor: not-allowed;
}

.selected-file {
  display: flex;
  align-items: center;
  gap: 0.5rem;
  margin-bottom: 0.75rem;
  padding: 0.75rem 1rem;
  background: #eaf4fb;
  border: 1px solid #3498db;
  border-radius: 6px;
  font-size: 1rem;
  color: #1a5276;
}

.selected-file.empty {
  background: #f8f9fa;
  border: 1px dashed #c0c4cc;
  color: #9aa0a6;
}

.selected-file-icon {
  font-size: 1.25rem;
}

.selected-file-name {
  font-weight: bold;
  color: #2c3e50;
  word-break: break-all;
}

.selected-file-size {
  color: #7f8c8d;
  white-space: nowrap;
}

.result {
  margin-top: 1rem;
  padding: 1rem;
  background: #d5f4e6;
  border-radius: 4px;
  position: relative;
}
/* B-51：任务卡右上角手动收起按钮 */
.result-close {
  position: absolute;
  top: 6px;
  right: 8px;
  border: none;
  background: transparent;
  color: #6b7a6e;
  font-size: 14px;
  cursor: pointer;
  padding: 2px 6px;
  border-radius: 4px;
  line-height: 1;
}
.result-close:hover {
  background: rgba(0, 0, 0, 0.08);
  color: #222;
}

.auto-prepare-tip {
  margin-top: 0.5rem;
  display: flex;
  align-items: center;
  gap: 0.5rem;
  color: #1f6f4a;
}

.model-code-input {
  width: 100%;
  padding: 8px 10px;
  border: 1px solid #d5dee8;
  border-radius: 8px;
  font-size: 0.9rem;
}

.model-code-input:focus {
  border-color: #2c6ec5;
  outline: none;
}

.form-hint {
  color: #9aa7b6;
  font-size: 0.78rem;
}

.auto-create-tag {
  color: #2c6ec5;
  font-weight: 600;
}

.dataset-list {
  margin-top: 1rem;
  display: grid;
  gap: 1rem;
}

.dataset-item {
  padding: 1rem;
  border: 1px solid #ddd;
  border-radius: 4px;
}

/* D-02：从模型详情跳转聚焦时的临时高亮 */
.dataset-item.ds-focus {
  border-color: #f59e0b;
  box-shadow: 0 0 0 3px rgba(245, 158, 11, 0.35);
  transition: box-shadow 0.6s ease, border-color 0.6s ease;
}

.dataset-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-bottom: 0.5rem;
}

.dataset-header h3 {
  margin: 0;
  color: #2c3e50;
}

.dataset-actions {
  display: flex;
  gap: 0.5rem;
}

.dataset-actions button {
  padding: 0.25rem 0.75rem;
  font-size: 0.875rem;
  display: flex;
  align-items: center;
  gap: 0.25rem;
}

.dataset-item p {
  margin: 0.25rem 0;
  color: #7f8c8d;
}

.auto-task-hint {
  color: #2e7d32 !important;
  background: #e8f5e9;
  border: 1px solid #c8e6c9;
  border-radius: 4px;
  padding: 0.15rem 0.5rem;
  display: inline-block;
  font-size: 0.8rem;
}

/* ===== B 系列：A包/归档/成品徽标 + 桶进度 ===== */
.badge {
  display: inline-block;
  font-size: 0.72rem;
  font-weight: 600;
  border-radius: 10px;
  padding: 0.1rem 0.55rem;
  margin-left: 0.5rem;
  vertical-align: middle;
}
.badge-a {
  background: #e8d9f5;
  color: #6c3483;
  border: 1px solid #c9a8e0;
}
.badge-pending-review {
  background: #fdecea;
  color: #b23b2e;
  border: 1px solid #f0b8b1;
}
.badge-archived {
  background: #eee5d5;
  color: #8a6d1b;
  border: 1px solid #d8c490;
}
.badge-b {
  background: #d4efdf;
  color: #1e7e4a;
  border: 1px solid #9ed4b4;
}
/* 分类数据集标识（类别来自文件夹名；标注走标注页的创建任务 → 逐张审阅，改类别即移动文件夹） */
.badge-classify {
  background: #e3edfb;
  color: #1f4e8c;
  border: 1px solid #a9c6ec;
}
/* B2/2a：保留上传划分标识（user_keep_splits=true 的分类集；样式与现有徽标同构） */
.badge-keep-splits {
  background: #d4efdf;
  color: #1e7e4a;
  border: 1px solid #9ed4b4;
}
/* P2-3：标注校验失败徽标（悬浮看明细） */
.badge-invalid {
  background: #f8d7da;
  color: #842029;
  border: 1px solid #f1aeb5;
  cursor: help;
}
/* 准备失败徽标（红色，区别于「校验✗」「未归属」等其它状态徽标） */
.badge-prepare-failed {
  background: #fdecea;
  color: #c62828;
  border: 1px solid #f0b8b1;
}
/* 卡片内直接展示的准备失败原因：一行省略，超长悬停 title 看全文 */
.dataset-item p.ds-prepare-error {
  color: #c62828;
  font-size: 0.8rem;
  max-width: 100%;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}

/* ===== P1-5/P2-1：数据集列表筛选栏 ===== */
.ds-filter-bar {
  display: flex;
  align-items: center;
  gap: 1rem;
  flex-wrap: wrap;
  margin: 0.75rem 0;
}
.ds-filter-item {
  display: flex;
  align-items: center;
  gap: 0.4rem;
  font-size: 0.85rem;
  color: #4a5568;
}
.ds-filter-item select {
  padding: 0.25rem 0.5rem;
  border: 1px solid #cbd5e0;
  border-radius: 6px;
  background: #fff;
  font-size: 0.85rem;
  color: #2d3748;
}
.ds-filter-count {
  font-size: 0.8rem;
  color: #718096;
}

.bucket-notice {
  margin-top: 0.75rem;
  padding: 0.5rem 0.9rem;
  background: #fdf3d8;
  border: 1px solid #ead9a8;
  border-radius: 6px;
  color: #8a6d1b;
  font-size: 0.85rem;
  cursor: pointer;
  display: flex;
  align-items: center;
  justify-content: space-between;
}
.bucket-notice-restore { margin: 0.75rem 0 0; padding: 2px 10px; background: none; border: 1px dashed #ead9a8; border-radius: 6px; color: #8a6d1b; font-size: 0.75rem; cursor: pointer; }
.bucket-notice-close {
  margin-left: 0.75rem;
  font-weight: bold;
  color: #b39d5e;
}

.bucket-progress {
  margin-top: 0.9rem;
  padding: 0.75rem 1rem;
  background: #f7f9fb;
  border: 1px solid #e2e8f0;
  border-radius: 6px;
}
.bucket-progress.is-collapsed { padding-bottom: 0.55rem; }
.bucket-progress.is-collapsed .bucket-progress-title { margin-bottom: 0; }
.bucket-progress-title {
  font-size: 0.8rem;
  color: #5a6a7a;
  margin-bottom: 0.5rem;
  font-weight: 600;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 0.6rem;
  flex-wrap: wrap;
}
/* 桶进度折叠：标题左侧 箭头 + 文案 + 折叠时摘要 */
.bucket-progress-heading { display: inline-flex; align-items: center; gap: 0.4rem; min-width: 0; }
.bucket-collapse-btn {
  border: 1px solid #cbd5e1;
  background: #fff;
  color: #5a6a7a;
  border-radius: 4px;
  width: 1.35rem;
  height: 1.35rem;
  line-height: 1;
  padding: 0;
  font-size: 0.85rem;
  cursor: pointer;
  flex: 0 0 auto;
}
.bucket-collapse-btn:hover { background: rgba(26, 115, 232, 0.08); border-color: #1a73e8; color: #1a73e8; }
.bucket-progress-label { min-width: 0; }
.bucket-collapsed-summary {
  color: #1a73e8;
  background: rgba(26, 115, 232, 0.08);
  border-radius: 10px;
  padding: 0.05rem 0.5rem;
  font-size: 0.72rem;
  font-weight: 500;
  white-space: nowrap;
}
.threshold-gear {
  border: 1px solid #cbd5e1;
  background: #fff;
  color: #1a73e8;
  border-radius: 5px;
  padding: 0.1rem 0.55rem;
  font-size: 0.75rem;
  cursor: pointer;
  font-weight: 500;
}
.threshold-gear:hover { background: rgba(26, 115, 232, 0.08); border-color: #1a73e8; }
.threshold-input {
  width: 140px;
  padding: 0.3rem 0.5rem;
  font-size: 0.9rem;
  border: 1px solid #cbd5e1;
  border-radius: 4px;
}
.threshold-presets {
  display: flex;
  gap: 0.4rem;
  flex-wrap: wrap;
  margin: 0.5rem 0 0.2rem;
}
.preset-btn {
  border: 1px solid #cbd5e1;
  background: #f7f9fb;
  border-radius: 14px;
  padding: 0.15rem 0.7rem;
  font-size: 0.78rem;
  cursor: pointer;
  color: #445;
}
.preset-btn:hover { border-color: #1a73e8; color: #1a73e8; }
.preset-btn.active { background: #1a73e8; border-color: #1a73e8; color: #fff; }
.threshold-warn {
  margin-top: 0.6rem;
  border: 1px solid #f59e0b;
  background: #fffbeb;
  border-radius: 6px;
  padding: 0.5rem 0.7rem;
  font-size: 0.8rem;
  color: #92400e;
}
.threshold-warn.armed { border-color: #16a34a; background: #f0fdf4; color: #166534; }
.threshold-warn-title { font-weight: 600; margin-bottom: 0.25rem; }
.threshold-warn ul { margin: 0.2rem 0 0.4rem 1.2rem; padding: 0; }
.threshold-ack {
  display: flex;
  width: fit-content; /* 批次E：勾选框行收紧为内容宽度，点右侧空白不再误勾选 */
  align-items: center;
  gap: 0.4rem;
  cursor: pointer;
  font-weight: 600;
}
.threshold-ack input { cursor: pointer; }
.threshold-scope {
  width: 100%;
  padding: 0.3rem 0.5rem;
  font-size: 0.85rem;
  border: 1px solid #cbd5e1;
  border-radius: 4px;
}
.bucket-own-th {
  background: #eef4ff;
  color: #1a56b8;
  border: 1px solid #c4d7f5;
  border-radius: 10px;
  padding: 0 0.5rem;
  font-size: 0.72rem;
  white-space: nowrap;
}
.bucket-model {
  display: flex;
  align-items: center;
  gap: 0.6rem;
  flex-wrap: wrap;
  padding: 0.3rem 0;
}
.bucket-model-tag {
  font-size: 0.8rem;
  font-weight: 700;
  color: #2c3e50;
  background: #eaf0f6;
  border-radius: 10px;
  padding: 0.1rem 0.6rem;
  white-space: nowrap;
}
.bucket-sealed {
  font-size: 0.75rem;
  color: #1e7e4a;
  background: #d4efdf;
  border: 1px solid #9ed4b4;
  border-radius: 10px;
  padding: 0.08rem 0.5rem;
  white-space: nowrap;
}
.bucket-recv {
  display: inline-flex;
  align-items: center;
  gap: 0.45rem;
  font-size: 0.8rem;
  color: #5a6a7a;
  white-space: nowrap;
}
.bar {
  width: 120px;
  height: 8px;
  background: #e3e8ee;
  border-radius: 4px;
  overflow: hidden;
  display: inline-block;
}
.bar-fill {
  display: block;
  height: 100%;
  background: linear-gradient(90deg, #8e44ad, #a569bd);
  border-radius: 4px;
  transition: width 0.3s;
}
.bar-num {
  font-size: 0.75rem;
  color: #7f8c8d;
  font-variant-numeric: tabular-nums;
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
  gap: 0.25rem;
}

/* 图片预览弹窗 */
/* B-64 类别对齐闸门 */
.badge-align-warn { background: #fff3d6; color: #8a5a00; border: 1px solid #f0c36d; }
.align-card { margin: 14px 0; padding: 12px 14px; border: 1px solid #d9dee5; border-radius: 8px; background: #f8fafc; }
.align-card.align-needs_confirm { border-color: #f0c36d; background: #fffbf2; }
.align-card.align-aligned, .align-card.align-confirmed { border-color: #a8dcc4; background: #f4fbf7; }
.align-head { display: flex; align-items: center; gap: 10px; }
.align-title { font-weight: 500; font-size: 13px; }
.align-status { font-size: 12px; padding: 1px 8px; border-radius: 10px; background: #eef1f5; color: #5b6472; }
.align-status.needs_confirm { background: #fde8c4; color: #8a5a00; }
.align-status.aligned, .align-status.confirmed { background: #d8f2e4; color: #177245; }
.align-summary { margin: 8px 0 10px; font-size: 12px; color: #55606e; line-height: 1.6; }
.align-rows { display: flex; flex-direction: column; gap: 8px; }
.align-row { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; font-size: 13px; }
.align-src { min-width: 150px; }
.align-src small { color: #9099a5; margin-left: 4px; }
.align-arrow { color: #98a2ae; }
.align-select { padding: 4px 8px; border: 1px solid #cfd6df; border-radius: 6px; background: #fff; font-size: 13px; min-width: 190px; }
.align-warn { color: #b26a00; font-size: 12px; }
.align-actions { display: flex; align-items: center; gap: 10px; margin-top: 6px; flex-wrap: wrap; }
.align-hint { font-size: 12px; color: #8a94a1; }

.viewer-mask {
  position: fixed;
  inset: 0;
  background: rgba(0, 0, 0, 0.55);
  display: flex;
  align-items: center;
  justify-content: center;
  z-index: 1000;
  padding: 1.5rem;
}

.viewer-dialog {
  background: white;
  border-radius: 8px;
  width: 90%;
  max-width: 1100px;
  max-height: 90vh;
  display: flex;
  flex-direction: column;
  overflow: hidden;
}

/* 滚动收进弹窗本体：内容超高时在弹窗内部滚，头部固定；
   overscroll-behavior 防止滚到底后继续滚动穿透到背后页面 */
.viewer-body {
  flex: 1;
  min-height: 0;
  overflow-y: auto;
  overscroll-behavior: contain;
  padding-bottom: 1rem;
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

.viewer-stats {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(150px, 1fr));
  gap: 0.75rem 1.25rem;
  padding: 1rem 1.25rem 0.5rem;
}

.stat-item {
  display: flex;
  flex-direction: column;
  gap: 0.15rem;
}

.stat-label {
  font-size: 0.75rem;
  color: #95a5a6;
}

.stat-value {
  font-size: 0.95rem;
  color: #2c3e50;
  font-weight: 600;
}

.viewer-classes {
  padding: 0.5rem 1.25rem;
  display: flex;
  align-items: center;
  gap: 0.4rem;
  flex-wrap: wrap;
}

.viewer-class-tags {
  display: flex;
  gap: 0.35rem;
  flex-wrap: wrap;
}

.class-tag {
  background: #eef4fb;
  color: #2c6fbb;
  border-radius: 12px;
  padding: 0.15rem 0.6rem;
  font-size: 0.8rem;
}

.viewer-description {
  padding: 0.25rem 1.25rem;
  color: #7f8c8d;
  font-size: 0.85rem;
}

.viewer-section-title {
  padding: 0.75rem 1.25rem 0.25rem;
  font-weight: 600;
  color: #2c3e50;
  border-top: 1px solid #f0f0f0;
  margin-top: 0.5rem;
}

.viewer-grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(140px, 1fr));
  gap: 0.75rem;
  padding: 0.75rem 1.25rem 1.25rem;
  overflow-y: auto;
}

.viewer-thumb {
  aspect-ratio: 1;
  border-radius: 6px;
  overflow: hidden;
  border: 1px solid #e0e0e0;
  background: #f5f5f5;
}

.viewer-thumb img {
  width: 100%;
  height: 100%;
  object-fit: cover;
  display: block;
}

/* 样本池入库（1.6）*/
.section-hint {
  font-size: 0.75rem;
  color: #95a5a6;
  font-weight: normal;
  margin-left: 0.5rem;
}

.pool-toolbar {
  display: flex;
  align-items: center;
  gap: 0.5rem;
  flex-wrap: wrap;
  padding: 0.5rem 1.25rem;
  border-bottom: 1px solid #f0f0f0;
}

.pool-model-label {
  font-size: 0.8rem;
  color: #555;
}

.pool-model-select {
  max-width: 240px;
  padding: 0.35rem;
  border: 1px solid #ddd;
  border-radius: 4px;
  background: white;
  font-size: 0.85rem;
}

.pool-btn {
  padding: 0.3rem 0.7rem;
  font-size: 0.8rem;
  display: inline-flex;
  align-items: center;
  gap: 0.3rem;
}

.viewer-thumb {
  position: relative;
  cursor: pointer;
  transition: border-color 0.15s, box-shadow 0.15s;
}

.viewer-thumb:hover {
  border-color: #8e44ad;
}

.viewer-thumb.thumb-selected {
  border: 2px solid #8e44ad;
  box-shadow: 0 0 0 2px rgba(142, 68, 173, 0.25);
}

.thumb-check {
  position: absolute;
  top: 6px;
  right: 6px;
  width: 22px;
  height: 22px;
  border-radius: 50%;
  background: rgba(0, 0, 0, 0.45);
  color: white;
  font-size: 14px;
  font-weight: bold;
  display: flex;
  align-items: center;
  justify-content: center;
  border: 1px solid rgba(255, 255, 255, 0.7);
}

.thumb-check.checked {
  background: #8e44ad;
  border-color: #8e44ad;
}

/* 数据集名称可点击 */
.dataset-name {
  cursor: pointer;
}
.dataset-name:hover {
  color: #2c6fbb;
  text-decoration: underline;
}

/* 文件夹结构树 */
.viewer-tree {
  max-height: 400px;
  overflow-y: auto;
  padding: 0.5rem 1.25rem 0.75rem;
  border-bottom: 1px solid #f0f0f0;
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
  overscroll-behavior: contain;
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

.file-preview-text {
  flex: 1;
  overflow: auto;
  overscroll-behavior: contain;
  margin: 0;
  padding: 1rem 1.25rem;
  font-size: 0.8rem;
  line-height: 1.5;
  background: #fafbfc;
  white-space: pre-wrap;
  word-break: break-all;
  color: #2c3e50;
}

/* ===== 数据池 ↔ 训练仓库双分区（数据模块 §3） ===== */
.ds-section {
  margin-top: 0.6rem;
  padding: 0.75rem 0.9rem;
  background: #fbfcfe;
  border: 1px solid #e7ecf2;
  border-radius: 8px;
}
.ds-section-head {
  display: flex;
  align-items: baseline;
  gap: 0.6rem;
  flex-wrap: wrap;
  margin-bottom: 0.55rem;
}
.ds-section-title {
  font-weight: 700;
  font-size: 0.95rem;
  color: #2c3e50;
}
.ds-section-desc {
  font-size: 0.75rem;
  color: #95a5a6;
  flex: 1 1 auto;
  min-width: 200px;
}
.ds-section-count {
  font-size: 0.75rem;
  color: #7f8c8d;
  background: #eef0f3;
  border-radius: 10px;
  padding: 0.1rem 0.55rem;
  white-space: nowrap;
}
.empty-state.mini {
  padding: 0.8rem;
  font-size: 0.82rem;
}

/* ===== 生命周期状态胶囊（3.3 六色：灰/蓝/橙/绿/白/红，与算法库详情页一致） ===== */
.life-row {
  display: flex;
  align-items: center;
  gap: 0.5rem;
  flex-wrap: wrap;
}
.life-pill {
  font-size: 0.75rem;
  padding: 3px 10px;
  border-radius: 10px;
  border: 1px solid transparent;
  white-space: nowrap;
  display: inline-block;
  font-weight: 600;
}
.life-todo { background: #eef0f3; color: #6b7c93; }
.life-annotating { background: #e3f2fd; color: #1565c0; }
.life-pending { background: #fff3e0; color: #b26a00; border-color: #ffd9a0; font-weight: 700; }
.life-sealed { background: #e8f5e9; color: #2e7d32; border-color: #c8e6c9; }
.life-unassigned { background: #fff; color: #9aa7b6; border-color: #eaedf1; }
.life-failed { background: #ffebee; color: #c62828; border-color: #ffcdd2; }
/* N-2：已归档胶囊（与 .badge-archived 同色系，土黄），区别于「已封板」绿 */
.life-archived { background: #eee5d5; color: #8a6d1b; border-color: #d8c490; }
.life-sub {
  font-size: 0.72rem;
  color: #7f8c8d;
  background: #f4f6f8;
  border-radius: 8px;
  padding: 2px 8px;
}
.life-lock {
  font-size: 0.72rem;
  color: #2e7d32;
  background: #e8f5e9;
  border: 1px solid #c8e6c9;
  border-radius: 8px;
  padding: 2px 8px;
  font-weight: 600;
}

/* ===== 生命周期进度条（Raw → 标注 → 审核 → 封板） ===== */
.life-track {
  display: flex;
  margin: 0.4rem 0 0.2rem;
  max-width: 420px;
}
.life-seg {
  flex: 1;
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 2px;
  position: relative;
}
.life-seg:not(:last-child)::after {
  content: '';
  position: absolute;
  top: 4px;
  left: 50%;
  width: 100%;
  height: 2px;
  background: #e3e8ee;
}
.life-dot {
  position: relative;
  z-index: 1;
  width: 10px;
  height: 10px;
  border-radius: 50%;
  background: #e3e8ee;
  border: 2px solid #fff;
  box-shadow: 0 0 0 1px #e3e8ee;
}
.life-seg-label {
  font-size: 0.7rem;
  color: #aab5c0;
}
.life-seg.on .life-dot {
  background: #8e44ad;
  box-shadow: 0 0 0 1px #8e44ad;
}
.life-seg.on .life-seg-label {
  color: #6c2d82;
  font-weight: 600;
}
.life-seg.on:not(:last-child)::after {
  background: #c9a8e0;
}
.life-seg.cur .life-dot {
  background: #6c2d82;
  box-shadow: 0 0 0 3px rgba(108, 45, 130, 0.25);
}
.life-track.sk .life-seg.cur .life-dot {
  background: #e74c3c;
  box-shadow: 0 0 0 3px rgba(231, 76, 60, 0.25);
}
.life-track.sk .life-seg.cur .life-seg-label {
  color: #c0392b;
}

/* ===== 归属算法库：导入必选 + 列表展示 + 补选弹窗 ===== */
.library-row {
  display: flex;
  align-items: center;
  gap: 0.5rem;
}

.library-row .model-code-input {
  flex: 1;
}

.model-code-input.invalid {
  border-color: #c62828;
}

.required {
  color: #c62828;
  font-style: normal;
}

.error-hint {
  color: #c62828;
}

.lib-row {
  display: flex;
  align-items: center;
  gap: 0.35rem;
}

.link-btn {
  background: none;
  border: none;
  color: #2c6ec5;
  font-size: 0.78rem;
  cursor: pointer;
  padding: 0 0.2rem;
  text-decoration: underline;
}

.badge-unassigned {
  background: #fdecea;
  color: #b23b2e;
  border: 1px solid #f0b8b1;
}

/* P2-5：库已删除（孤儿数据集）警示徽标，悬停原生 title 说明数据已保留 */
.badge-orphan {
  background: #fff3cd;
  color: #664d03;
  border: 1px solid #ffecb5;
  cursor: help;
}

.modal-mask {
  position: fixed;
  inset: 0;
  background: rgba(20, 30, 45, 0.35);
  display: flex;
  align-items: center;
  justify-content: center;
  z-index: 100;
}

.modal {
  background: #fff;
  border-radius: 14px;
  padding: 22px;
  width: 480px;
  max-width: 90vw;
  box-shadow: 0 18px 48px rgba(20, 40, 70, 0.28);
}

.modal h3 {
  color: #1f2d3d;
  margin: 0 0 4px;
}

.modal-sub {
  color: #7a8aa0;
  font-size: 0.82rem;
  margin: 0 0 14px;
  word-break: break-all;
}

.form-field {
  margin-bottom: 12px;
  text-align: left;
}

.form-field label {
  display: block;
  font-size: 0.85rem;
  color: #445;
  margin-bottom: 5px;
}

.form-field label i {
  color: #c62828;
  font-style: normal;
}

.form-field select {
  width: 100%;
  padding: 8px 10px;
  border: 1px solid #d5dee8;
  border-radius: 8px;
  font-size: 0.88rem;
  box-sizing: border-box;
  outline: none;
  font-family: inherit;
}

.form-field select:focus {
  border-color: #2c6ec5;
}

.form-error {
  color: #c62828;
  font-size: 0.82rem;
  margin-bottom: 10px;
}

.modal-actions {
  display: flex;
  justify-content: flex-end;
  gap: 10px;
  margin-top: 8px;
}

/* ===== B2/2a 保留划分询问框：两个大选项按钮（竖排，各带一行说明） ===== */
.keep-split-modal {
  width: 520px;
}

.keep-split-options {
  display: flex;
  flex-direction: column;
  gap: 10px;
  margin: 6px 0 10px;
}

.keep-split-option {
  display: block;
  width: 100%;
  text-align: left;
  border-radius: 10px;
  padding: 12px 14px;
  cursor: pointer;
  line-height: 1.5;
}

.keep-split-option b {
  display: block;
  font-size: 0.95rem;
  margin-bottom: 4px;
}

.keep-split-option small {
  display: block;
  font-size: 0.8rem;
  opacity: 0.85;
}

.keep-split-option.secondary {
  background: #f4f6f9;
  border: 1px solid #cbd5e0;
  color: #2d3748;
}

.keep-split-option.secondary:hover {
  background: #e9edf3;
}

.primary {
  background: #2c6ec5;
  color: #fff;
  border: 1px solid #2c6ec5;
  border-radius: 8px;
  padding: 8px 16px;
  cursor: pointer;
  font-size: 0.9rem;
}

.primary:hover {
  background: #2459a5;
}

.primary:disabled {
  opacity: 0.6;
  cursor: not-allowed;
}
</style>
