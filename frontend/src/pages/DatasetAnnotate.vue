<template>
  <div class="annotate">
    <div class="card">
      <h2>创建标注任务</h2>
      <div class="info-box">
        ⚠ 请确保数据集已完成准备（prepare）操作，否则无法创建标注任务
      </div>
      <div class="form-group">
        <label>选择数据集</label>
        <div class="select-with-refresh">
          <select v-model="newTask.datasetId" :disabled="loadingDatasets || creatingTask" @change="onDatasetSelectChange">
            <option value="">-- 请选择数据集 --</option>
            <option 
              v-for="ds in preparedDatasets" 
              :key="ds.dataset_id" 
              :value="ds.dataset_id"
            >
              {{ ds.display_name || ds.dataset_id }} ({{ getDatasetStatus(ds) }}) 
              {{ ds.image_count ? `- ${ds.image_count}张图片` : '' }}
            </option>
          </select>
          <button type="button" @click="loadDatasets" class="refresh-btn" :disabled="loadingDatasets">
            <span v-if="loadingDatasets" class="loading-spinner"></span>
            {{ loadingDatasets ? '加载中...' : '刷新' }}
          </button>
        </div>
        <div v-if="preparedDatasets.length > 0" class="ds-pager">
          <span class="ds-pager-info">共 {{ preparedDatasets.length }} 个 · 第 {{ dsPage }}/{{ dsPageCount }} 页</span>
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
            :class="['ds-card', { selected: newTask.datasetId === ds.dataset_id }]"
            @click="selectDataset(ds)"
          >
            <div class="ds-card-header">
              <span class="ds-name">{{ dsTitle(ds) }}</span>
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
          </div>
          <div v-if="!loadingDatasets && preparedDatasets.length === 0" class="empty-state">暂无已准备的数据集，请先在数据集页执行"准备"</div>
        </div>
        <small>提示：仅展示已准备（prepared）的数据集</small>
      </div>
      <div class="form-group">
        <label>类别（逗号分隔，可选）</label>
        <input v-model="classesInput" type="text" placeholder="留空则自动读取类别文件；多个类别用逗号分隔（中英文逗号均可）" :disabled="creatingTask || selectedIsClassify" />
        <small v-if="selectedIsClassify" class="cls-classes-note">分类数据集的类别由文件夹名自动确定，此处无需填写（填写也不会生效）</small>
        <small v-else>提示：切换数据集会自动填充其已有类别，可在此基础上追加/删改；留空则创建时自动从类别文件读取</small>
      </div>
      <button @click="createTask" :disabled="creatingTask || !newTask.datasetId">
        <span v-if="creatingTask" class="loading-spinner"></span>
        {{ creatingTask ? '创建中...' : '创建任务' }}
      </button>
    </div>

    <div v-if="currentTask && !isClassifyTask" class="annotate-workspace">
      <div class="sidebar">
        <!-- 计数跟着真正显示的图片走：筛/搜之后括号里是结果数，后面灰字是全量 -->
        <h3 class="list-title" @dblclick="jumpToIndex" title="双击可跳转到指定张数">
          图片列表 ({{ visibleItems.length }}<span v-if="visibleItems.length !== items.length" class="list-count-total"> / {{ items.length }}</span>)
        </h3>
        <div v-if="pinnedUnannotatedCount" class="pinned-hint" title="这些图刚才在「未标注」队列里标完，先留在列表方便连续翻图；换筛选或刷新列表后按真实状态重新归类">
          含刚标注 {{ pinnedUnannotatedCount }} 张（继续翻图不受影响）
        </div>
        <div v-if="importedCount > 0" class="import-info">
          已导入 {{ importedCount }} 个标注
        </div>
        <div class="image-filter">
          <div class="image-search">
            <input
              v-model="imageQuery"
              type="text"
              class="image-search-input"
              placeholder="搜索图片名，如 hsz / 0012"
              title="按图片文件名子串匹配，不区分大小写，与下方的类别筛选叠加生效"
            />
            <button v-if="imageQuery" class="image-search-clear" title="清空搜索" @click="imageQuery = ''">✕</button>
          </div>
          <div class="filter-dropdown" @click.stop>
            <button class="filter-trigger" @click="filterOpen = !filterOpen">
              <span>{{ currentFilterLabel }}</span>
              <span class="filter-caret">{{ filterOpen ? '▲' : '▼' }}</span>
            </button>
            <div v-if="filterOpen" class="filter-menu">
              <div
                class="filter-menu-item"
                :class="{ active: imageFilter === 'all' }"
                @click="setFilter('all')"
              >全部（{{ counts.total }}）</div>
              <div class="filter-menu-group">
                <div
                  class="filter-menu-item group-header"
                  :class="{ active: imageFilter === 'annotated' }"
                  @click="setFilter('annotated')"
                >已标注（{{ counts.annotated }}）</div>
                <div
                  class="filter-menu-item sub"
                  :class="{ active: imageFilter === 'manual' }"
                  @click="setFilter('manual')"
                >↳ 人工标注（{{ counts.manual }}）</div>
                <div
                  class="filter-menu-item sub"
                  :class="{ active: imageFilter === 'ai' }"
                  @click="setFilter('ai')"
                >↳ AI标注（{{ counts.ai }}）</div>
              </div>
              <!-- 轮廓质量：按"图上有没有轮廓 + 人工有没有修过"分三档，挑图精修不用自己翻。
                   只对分割任务有意义：检测/旋转框数据集没有轮廓，这一组恒为「还没有」，纯干扰 -->
              <div v-if="isSegTask" class="filter-menu-group">
                <div class="filter-menu-item group-header label-only">轮廓质量</div>
                <div
                  class="filter-menu-item sub"
                  :class="{ active: imageFilter === 'poly_draft' }"
                  @click="setFilter('poly_draft')"
                  title="SAM/AI 批量描的轮廓还没人工复核过，需要挑着修"
                >↳ 待修正·AI稿（{{ counts.poly_draft }}）</div>
                <div
                  class="filter-menu-item sub"
                  :class="{ active: imageFilter === 'poly_refined' }"
                  @click="setFilter('poly_refined')"
                  title="在画布上编辑过并保存过的轮廓，算人工把关过"
                >↳ 已修过（{{ counts.poly_refined }}）</div>
                <div
                  class="filter-menu-item sub"
                  :class="{ active: imageFilter === 'poly_none' }"
                  @click="setFilter('poly_none')"
                  title="图上还没有任何分割轮廓（可能没标、也可能只画了方框），可拿去描新轮廓"
                >↳ 还没有轮廓（{{ counts.poly_none }}）</div>
              </div>
              <div
                class="filter-menu-item"
                :class="{ active: imageFilter === 'unannotated' }"
                @click="setFilter('unannotated')"
              >未标注（{{ counts.unannotated }}）</div>
              <!-- 审核结果：按最严重一类筛，点一类只列该类，方便挨个人工二审 -->
              <div class="filter-menu-group">
                <div class="filter-menu-item group-header label-only">审核结果（批量审核后可用）</div>
                <div
                  v-for="k in AUDIT_FILTER_KEYS"
                  :key="k"
                  class="filter-menu-item sub"
                  :class="{ active: imageFilter === k }"
                  @click="setFilter(k)"
                  :title="'只显示「' + filterLabels[k] + '」的图片，按顺序逐张查阅'"
                >↳ {{ filterLabels[k] }}（{{ counts[k] }}）</div>
                <div
                  class="filter-menu-item sub audit-refresh"
                  @click="refreshAuditClassify(); filterOpen = false"
                  title="批量审核进行中/结束后，手动刷新分类结果"
                >↳ ⟳ 刷新审核结果</div>
              </div>
            </div>
          </div>
        </div>
        <div v-if="loadingItems" class="loading-state">
          <span class="loading-spinner"></span>
          <span>加载图片列表...</span>
        </div>
        <div v-else ref="imageListRef" class="image-list" @scroll.passive="onListScroll">
          <!-- 列表只渲染当前图附近的一段；滚到边缘时自动平移窗口，体感是连续滚动 -->
          <div
            v-for="item in windowedItems"
            :key="item.image_id"
            :data-img="item.image_id"
            :class="['image-item', { active: currentImage?.image_id === item.image_id, annotated: item.annotated }]"
            @click="selectImageByItem(item)"
          >
            <span class="image-item-name">{{ item.image_id }}</span>
            <span class="image-item-badges">
              <span v-if="item.sample_type === 'hard'" class="img-badge hard" title="困难样本：AI 低置信度/检空，需重点审核">难</span>
              <span v-else-if="item.sample_type === 'background'" class="img-badge bg" title="空白样本（负样本）：无目标框">空</span>
              <span v-if="item.annotated" class="img-badge ok" title="已有标注">✓</span>
              <span v-if="item.ai_annotated" class="img-badge ai" title="AI 预标注，建议人工审核">AI</span>
              <!-- 审核结论徽标：与筛选下拉同源，颜色按严重度 -->
              <span
                v-if="auditTypeByImage[item.image_id]"
                class="img-badge audit"
                :class="'at-' + auditTypeByImage[item.image_id]"
                :title="AUDIT_TYPE_LABELS[auditTypeByImage[item.image_id]] + '（批量审核结论，仅供参考，请人工复核）'"
              >{{ AUDIT_TYPE_SHORT[auditTypeByImage[item.image_id]] }}</span>
            </span>
          </div>
          <div v-if="visibleItems.length === 0" class="empty-filter">
            <template v-if="imageQuery.trim() && imageFilter !== 'all'">
              「{{ filterLabels[imageFilter] }}」里没有文件名包含「{{ imageQuery.trim() }}」的图片
            </template>
            <template v-else-if="imageQuery.trim()">没有文件名包含「{{ imageQuery.trim() }}」的图片</template>
            <template v-else>该筛选条件下没有图片</template>
          </div>
        </div>
        <!-- 翻页用画布两侧的 ‹ › 或键盘 ←/→，这里只留一个游标，表示当前图在筛选/搜索结果里的位置 -->
        <!-- 游标可点击：输入序号直接跳到第 N 张（千张级任务里比连点 → 快得多） -->
        <div
          class="nav-pos"
          :class="{ editing: posEditing, jumpable: !!visibleItems.length }"
          :title="visibleItems.length ? '点击输入序号，直接跳到第 N 张' : ''"
          @click="startPosJump"
        >
          <template v-if="posEditing">
            <span class="pos-text">第</span>
            <input
              ref="posInputRef"
              v-model="posInput"
              class="nav-pos-input"
              :style="{ width: Math.max(2, posInput.length) + 1 + 'ch' }"
              inputmode="numeric"
              autocomplete="off"
              @keydown.enter.prevent="commitPosJump(true)"
              @keydown.esc.prevent="cancelPosJump"
              @blur="onPosBlur"
            />
            <span class="pos-text">/ {{ visibleItems.length }} 张</span>
          </template>
          <span v-else-if="visibleIdx >= 0">第 {{ visibleIdx + 1 }} / {{ visibleItems.length }} 张</span>
          <span v-else>{{ visibleItems.length ? '当前无匹配图片（点此跳转）' : '当前无匹配图片' }}</span>
        </div>
      </div>

      <div class="canvas-area">
        <h3>
          {{ currentImage?.image_id }}
          <span v-if="loadingAnnotation" class="loading-indicator">
            <span class="loading-spinner"></span> 加载标注中...
          </span>
        </h3>
        <div class="ai-toolbar">
          <button class="ai-btn" @click="runAutoLabel" :disabled="!currentImage">
            <span v-if="aiLabeling" class="loading-spinner"></span>
            {{ aiLabeling ? 'AI标注中(点击取消)...' : 'AI 预标注' }}
          </button>
          <button class="ai-btn batch-btn" @click="runBatchLabel" :disabled="batchRunning || !items.length" title="对任务内全部未标注图片执行 AI 预标注">
            <span v-if="batchRunning" class="loading-spinner"></span>
            {{ batchRunning ? '批量预标注中...' : '批量预标注' }}
          </button>
          <!-- 批量 L2 审核：只审已有标注框，不改框本身，结论写回每图 JSON 供人工二审 -->
          <button class="ai-btn batch-btn audit-batch-btn" @click="runAuditBatch" :disabled="auditBatchRunning || !items.length" title="对任务内全部已标注图片并发跑千问 L2 语义二审（漏标/粘连/标签错误/框质量/合规），结论写回每图 JSON 供人工二审">
            <span v-if="auditBatchRunning" class="loading-spinner"></span>
            {{ auditBatchRunning ? '批量审核中...' : '批量审核' }}
          </button>
          <!-- 审核结果分类：按问题类型 / 建议动作双维度列出需人工二审的图片 -->
          <button class="ai-btn" @click="openAuditClassify" :disabled="!items.length" title="按问题类型 / 建议动作双维度列出需人工二审的图片">
            审核结果分类
          </button>
          <!-- 清洗审核结论：二审结束后点，只丢已处理的（已补上的漏标/已采纳的类别建议），未处理的原样保留 -->
          <button class="ai-btn" @click="cleanAuditMetaNow" :disabled="cleaningAudit || !items.length" title="清洗已处理的审核结论：删掉「已补上的漏标建议」和「已采纳的类别建议」，真漏标与待修正判定一律保留。建议二审完再点，清空前自动备份">
            <span v-if="cleaningAudit" class="loading-spinner"></span>
            {{ cleaningAudit ? '清洗中...' : '清洗已处理结论' }}
          </button>
          <!-- M3 重复图扫描：MD5+dHash 感知哈希全库查重，不调千问、纯 CPU 数十秒 -->
          <button class="ai-btn batch-btn dup-scan-btn" @click="runDupScan" :disabled="dupScanRunning || !items.length" title="全库重复图检测（MD5 精确 + dHash 感知哈希）：找相同图/近重复图（缩放、压缩、调色），结论写回每图 JSON，审核筛选里出现「重复图片」分组。纯 CPU，1 万张约 1~2 分钟，不调千问">
            <span v-if="dupScanRunning" class="loading-spinner"></span>
            {{ dupScanRunning ? '重复图扫描中...' : '重复图扫描' }}
          </button>
          <!-- 人工二审入口：批量审核 / 重复图扫描跑完后，跳审核台并排看图、批量通过/删除。
               独立页面（新标签打开），审完点「审核完成」核对成果，再回本页刷新即可。 -->
          <button class="ai-btn review-btn" @click="openReviewWorkbench" :disabled="!currentTask || !items.length"
            title="打开人工审核台（新标签页）：并排看多张图，按问题类型分类，快速通过/删除、批量采纳 AI 建议、重复组只留一张。&#10;建议先跑「批量审核」和「重复图扫描」，审核台会直接按结论分类。&#10;审完在审核台点「审核完成」核对是否已写入数据集，再回本页点「刷新」。">
            人工二审 →
          </button>
          <!-- 一级入口：选哪个 AI 模型（原来藏在 ⋯更多 → 标注模型设置，不好找） -->
          <button class="ai-btn model-btn" @click="openModelCfg"
            :title="'当前 AI 识别模型：' + detectorLabel + '\n点击可选择/切换模型（支持多个引擎同时检测）'">
            模型: {{ detectorLabel }}
          </button>
          <!-- 一级开关：AI 出的是「轮廓（多边形/分割）」还是「方框（四边形/检测）」。
               形态由数据集导入时声明的任务类型决定，检测/旋转框任务不给切（切了也不该出轮廓） -->
          <span v-if="isSegTask" class="shape-seg" :title="samOn
            ? '当前 AI 沿目标边缘描轮廓 → 多边形分割标注（可训练分割模型，较慢）。\n图中特征：轮廓内有半透明填充、拐角是实心小方块，右侧列表带「分割」徽标'
            : '当前 AI 只画外接方框 → 普通检测标注（速度快）。\n图中特征：只有一圈边框线，选中后八向手柄可拉伸'">
            <button class="seg-btn" :class="{ active: samOn }" :disabled="samSaving" @click="setSamEnabled(true)">轮廓·分割</button>
            <button class="seg-btn" :class="{ active: !samOn }" :disabled="samSaving" @click="setSamEnabled(false)">方框·检测</button>
          </span>
          <!-- 描轮廓绘制开关：选「轮廓·分割」时会自动进入，这里给一个显性的手动入口/退出。仅分割任务 -->
          <button v-if="isSegTask" class="ai-btn poly-toggle" :class="{ active: polyDrawMode }" @click="togglePolyDrawMode"
            :title="polyDrawMode
              ? '正在逐点描轮廓：左键逐个点顶点 · 回车或点回起点闭合 · Esc 取消本条 · 右键顶点删点。点此退出，恢复拖框绘制'
              : '手动描分割轮廓（多边形）：逐点落顶点，用于修正 AI 轮廓或精雕边界'">
            {{ polyDrawMode ? '描轮廓中·退出' : '手动描轮廓' }}
          </button>
          <!-- 批量预标注是另一套开关（默认只出方框），这里明示避免分不清。仅分割任务 -->
          <button v-if="isSegTask" class="shape-note" @click="openModelCfg"
            title="批量预标注默认只出方框（比出轮廓快一倍以上）；点这里在「AI 标注模型设置」里勾选「批量也描轮廓」">
            批量出: {{ batchSamOn ? '轮廓' : '方框' }}
          </button>
          <span class="ai-classes-label" v-if="classes.length" :title="'检测类别（由当前算法库自动同步）：\n' + classes.join('、')">
            检测类别: {{ classes.length }}个
          </span>
          <details class="ai-params">
            <summary title="置信度 / IoU 阈值参数（AI 预标注即用）">参数</summary>
            <div class="ai-params-body">
              <label class="ai-conf-label">置信度:</label>
              <input type="number" v-model.number="aiConf" min="0" max="1" step="0.05" class="conf-input" />
              <label class="ai-conf-label">IoU:</label>
              <input type="number" v-model.number="aiIou" min="0" max="1" step="0.05" class="conf-input" />
              <button class="ai-btn small" @click="onThreshChange" title="保存置信度/IoU 阈值，AI 标注即用">保存阈值</button>
            </div>
          </details>
          <div v-if="batchId" class="batch-progress">
            <span>批量预标注: {{ batchProgress?.done || 0 }}/{{ batchProgress?.total || 0 }}</span>
            <div class="progress-bar">
              <div class="progress-fill" :style="{ width: batchPercent + '%' }"></div>
            </div>
            <div v-if="batchProgress?.audit" class="audit-batch-line">
              L2 审核: {{ batchProgress.audit.checked }} 图/{{ batchProgress.audit.boxes }} 框
              · <span class="a-keep">✓{{ batchProgress.audit.stats.keep }}</span>
              <span class="a-modify">~{{ batchProgress.audit.stats.modify }}</span>
              <span class="a-reject">✗{{ batchProgress.audit.stats.reject }}</span>
              <span class="a-split">⧉{{ batchProgress.audit.stats.split }}</span>
              <span class="a-missed">漏{{ batchProgress.audit.stats.missed }}</span>
              <span v-if="batchProgress.audit.errors" class="a-reject">({{ batchProgress.audit.errors }} 次失败)</span>
            </div>
            <button class="danger small" @click="stopBatch" :disabled="!batchRunning">停止</button>
          </div>
          <!-- 批量 L2 审核进度（与预标注进度独立，共用 /sam/batch/{id} 端点） -->
          <div v-if="auditBatchId" class="batch-progress audit-batch-progress">
            <span>批量审核: {{ auditBatchProgress?.done || 0 }}/{{ auditBatchProgress?.total || 0 }}</span>
            <div class="progress-bar">
              <div class="progress-fill" :style="{ width: auditBatchPercent + '%' }"></div>
            </div>
            <div v-if="auditBatchProgress?.audit" class="audit-batch-line">
              已审 {{ auditBatchProgress.audit.checked }} 图/{{ auditBatchProgress.audit.boxes }} 框
              · <span class="a-keep">✓{{ auditBatchProgress.audit.stats.keep }}</span>
              <span class="a-modify">~{{ auditBatchProgress.audit.stats.modify }}</span>
              <span class="a-reject">✗{{ auditBatchProgress.audit.stats.reject }}</span>
              <span class="a-split">⧉{{ auditBatchProgress.audit.stats.split }}</span>
              <span class="a-missed">漏{{ auditBatchProgress.audit.stats.missed }}</span>
              <span v-if="auditBatchProgress.audit.skipped_no_box" class="audit-skip-nobox">
                （{{ auditBatchProgress.audit.skipped_no_box }} 张无框跳过）
              </span>
            </div>
            <!-- 失败数必须在跑的过程中就显示：模型名配错/端点不通时 checked 恒为 0，
                 若只在结束后提示，进度条看起来一切正常，排查会非常困难 -->
            <div v-if="auditBatchProgress?.audit?.errors" class="audit-batch-line audit-fail-line">
              <span class="a-reject">⚠ {{ auditBatchProgress.audit.errors }} 张审核失败</span>
              <span v-if="auditBatchProgress.audit.last_error" class="audit-last-error"
                    :title="auditBatchProgress.audit.last_error">
                原因：{{ auditBatchProgress.audit.last_error }}
              </span>
            </div>
            <div v-if="auditBatchProgress?.failed_images" class="audit-batch-line">
              <span class="a-reject">⚠ {{ auditBatchProgress.failed_images }} 张审核异常被跳过（非「无框」）</span>
              <span v-if="auditBatchProgress?.last_error" class="audit-last-error" :title="auditBatchProgress.last_error">
                最后错误：{{ auditBatchProgress.last_error }}
              </span>
            </div>
            <!-- 全军覆没的早期预警：跑了 20 张以上、一张都没审成，几乎必然是配置问题 -->
            <div v-if="auditAllFailing" class="audit-batch-line audit-fail-line">
              <span class="a-reject">已处理 {{ auditBatchProgress?.done }} 张但无一审核成功，请检查「模型」名称与端点是否正确</span>
            </div>
            <button class="danger small" @click="stopAuditBatch" :disabled="!auditBatchRunning">停止</button>
          </div>
          <!-- M3 重复图扫描进度（独立于批量审核，走 /sam/duplicates/scan/* 端点） -->
          <div v-if="dupScanId" class="batch-progress audit-batch-progress">
            <span>重复图扫描: {{ dupScanProgress?.done || 0 }}/{{ dupScanProgress?.total || 0 }}（{{ dupPhaseLabel }}）</span>
            <div class="progress-bar">
              <div class="progress-fill" :style="{ width: dupScanPercent + '%' }"></div>
            </div>
            <div v-if="dupScanProgress?.status === 'done' && dupScanProgress?.result_summary" class="audit-batch-line">
              重复组 {{ dupScanProgress.result_summary.groups }} 个 · 重复图 {{ dupScanProgress.result_summary.duplicate_images }} 张
              <span v-if="dupScanProgress.result_summary.skipped_no_ann">（{{ dupScanProgress.result_summary.skipped_no_ann }} 张无标注未写回）</span>
              <span v-if="dupScanProgress.result_summary.failed_images" class="a-reject">（{{ dupScanProgress.result_summary.failed_images }} 张坏图跳过）</span>
            </div>
            <button class="danger small" @click="stopDupScanTask" :disabled="!dupScanRunning">停止</button>
          </div>
        </div>
        <div class="canvas-container" @mousedown="startDrawing" @mousemove="drawing" @mouseup="endDrawing" @wheel="onWheel" @mouseleave="onCanvasLeave" @contextmenu="onCanvasContextMenu">
          <button
            class="img-nav-btn prev"
            @click.stop="prevImage"
            @mousedown.stop
            :disabled="!canPrev || loadingAnnotation"
            title="上一张（← / A）"
          >‹</button>
          <canvas ref="canvasRef" @click="onCanvasClick" @dblclick="onCanvasDblClick"></canvas>
          <button
            class="img-nav-btn next"
            @click.stop="nextImage"
            @mousedown.stop
            :disabled="!canNext || loadingAnnotation"
            title="下一张（→ / D）"
          >›</button>
        </div>
        <!-- 缩放/绘制工具条：放在画面下方独占一行，不再浮在画布上挡住要标的区域 -->
        <div class="view-toolbar">
          <!-- 提示语保持精简：详细操作写在 title 悬浮提示里 -->
          <span
            v-if="cutoutMode"
            class="view-hint poly-hint"
            title="左键点目标内部 → 后台排队抠轮廓，点完立刻可以点下一个（也可以直接切到别的图接着点，结果各回各图）· 同一个目标上继续左键=补点微调、右键=点抠多了的地方 · 回车或双击换下一个目标 · 再按一次 G 或 Esc 退出（退出会撤掉还没算的任务，已落地的框用 Ctrl+Z 撤销）"
          >抠图中：点哪儿抠哪儿 · 可切图连着点
            <em v-if="cutoutQueue.length">· 排队中 {{ cutoutQueue.length }} 个</em>
            <em v-if="cutoutDone">· 已抠好 {{ cutoutDone }} 个</em>
            · G/Esc 退出</span>
          <span
            v-else-if="polyDrawMode"
            class="view-hint poly-hint"
            title="空白处左键逐个点顶点 · 点回起点或按回车闭合成一个分割标注 · 绘制中右键=删上一个点 · Esc 取消本条 · 按 F 复位视图 · 已有目标：点住白色方块拖动改拐点、点轮廓内部拖动整体平移、边上空心圆加点、右键点删点"
          >描轮廓中：空白处逐点画新轮廓 · 点已有目标先选中，拖方块改拐点、拖内部平移</span>
          <span v-else-if="isObbTask" class="view-hint" title="滚轮缩放 · 空格+拖拽平移 · 按 F 或双击复位 · 空白处拖框新建旋转框 · 选中后拖四角方块改角点、拖顶部圆柄旋转（按住 Shift 每 15° 吸附）· 拖框内部整体平移 · 按 C 清空本图所有标注框（Ctrl+Z 撤销）">滚轮缩放 · 拖框画旋转框 · 拖角点改形 · 拖圆柄旋转(Shift 15°) · 按 F 复位</span>
          <span v-else class="view-hint" title="滚轮缩放 · 空格+拖拽平移 · 按 F 或双击复位 · 拖框移动/角点缩放 · 分割目标：点住拐点直接拖、拖轮廓内部整体平移 · 按 G 进入智能抠图（点哪儿抠哪儿）· 按 C 清空本图所有标注框（Ctrl+Z 撤销）">滚轮缩放 · 拖框绘制 · 按 F 复位 · 按 G 抠图 · 按 C 清空</span>
          <span>缩放 {{ Math.round(viewScale * 100) }}%</span>
          <button class="small" @click.stop="zoomBy(1.2)" title="放大">+</button>
          <button class="small" @click.stop="zoomBy(1 / 1.2)" title="缩小">−</button>
          <button class="small" @click.stop="fitView" title="适应窗口">适应窗口</button>
          <!-- 以下四项都是分割轮廓专用（描点 / 判边 / 贴边 / 掩码填充），
               检测与旋转框任务下没有轮廓可描，一律隐藏，工具条只留缩放三件 -->
          <button
            v-if="isSegTask"
            class="small"
            :class="{ active: polyDrawMode }"
            @click.stop="togglePolyDrawMode"
            title="手动描分割轮廓（多边形）：用于修正 AI 轮廓或给目标精雕边界"
          >{{ polyDrawMode ? '退出轮廓绘制' : '轮廓绘制' }}</button>
          <button
            v-if="isSegTask"
            class="small"
            :class="{ active: edgeOverlayOn }"
            @click.stop="edgeOverlayOn = !edgeOverlayOn; onEdgeOverlayToggle()"
            title="边缘增强叠加层（快捷键 E）：青色细线显形 Sobel 强梯度（水陆过渡带、纹理恢复线），用于规范 v1.3 §1.6 的 B/C 类模糊边界判边"
          >边缘</button>
          <button
            v-if="isSegTask"
            class="small"
            :class="{ active: snapToEdgeOn }"
            @click.stop="snapToEdgeOn = !snapToEdgeOn; onSnapToggle()"
            title="顶点吸附（快捷键 S）：落点/拖点自动贴到半径内最强边缘（A/B 类边界可压到 ±2px）。C 类不可见边界按物理线索画时建议关闭"
          >吸附</button>
          <label v-if="isSegTask" class="alpha-ctl" title="分割标注内部填充的遮盖度：调低看清水面原貌，调高看清标注范围；0=只显示描边">
            填充
            <input type="range" min="0" max="0.4" step="0.02" v-model.number="maskAlpha" @input="onMaskAlphaChange" />
          </label>
        </div>
        <div class="controls">
          <label>当前类别:</label>
          <select v-model="currentClass" title="仅控制画布显示哪些类别的框，不影响新画框的类别">
            <option :value="-1">全部标签</option>
            <option v-for="(cls, idx) in classes" :key="idx" :value="idx">{{ cls }}</option>
          </select>
          <label>绘制类别:</label>
          <select v-model="drawClass" title="新画框落盘使用的类别，与显示过滤无关">
            <option v-for="(cls, idx) in classes" :key="idx" :value="idx">{{ cls }}</option>
          </select>
        </div>
      </div>

      <div class="annotations-panel">
        <div class="ann-panel-header">
          <h3>当前标注</h3>
          <div class="more-wrap">
            <button class="more-btn" :class="{ active: moreOpen }" @click="moreOpen = !moreOpen" title="全局 / 批量操作">⋯ 更多</button>
            <div v-if="moreOpen" class="menu-backdrop" @click="moreOpen = false"></div>
            <div v-if="moreOpen" class="more-menu" @click.stop>
              <button class="cfg-entry" @click="openModelCfg(); moreOpen = false" title="选择检测引擎（可多选同时检测）、调阈值、配置千问 VL">
                标注模型设置
              </button>
              <button
                @click="auditCurrentImage(); moreOpen = false"
                :disabled="auditing || !currentBoxes.length"
                title="对当前图片标注框调用千问 L2 审核：漏标/粘连/标签错误/框质量/合规。绿=通过、橙=待修正、红=建议删除、蓝虚线=漏标建议，可一键采纳"
              >
                <span v-if="auditing" class="loading-spinner"></span>
                {{ auditing ? 'AI 审核中...' : 'AI 审核当前图（千问 L2）' }}
              </button>
              <button
                @click="openAuditIssues(); moreOpen = false"
                :disabled="loadingIssueList"
                title="列出任务中带审核异议的图片（建议删除/待修正/粘连），点击直达，不用逐张翻图"
              >
                <span v-if="loadingIssueList" class="loading-spinner"></span>
                审核问题图片
              </button>
              <button
                @click="toggleInteractiveMode(); moreOpen = false"
                :disabled="interactiveBusy || !items.length"
                :class="{ active: interactiveMode }"
                title="框选局部区域 + 文本提示（当前类别）检测，避免全图盲扫误标"
              >
                {{ interactiveMode ? '退出交互式标注' : '交互式标注' }}
              </button>
              <button class="danger" @click="clearAllAiLabels(); moreOpen = false" :disabled="counts.ai === 0" title="误标过多时一键清除，重新标注">
                清除全部AI标注（{{ counts.ai }}）
              </button>
              <button
                class="danger"
                @click="clearAllLabels(); moreOpen = false"
                :disabled="counts.annotated === 0 || clearingAll"
                title="清空本数据集所有标注框（AI 标注 + 人工标注一视同仁）；清空前后端会自动打包备份，可解压回退"
              >
                {{ clearingAll ? '清除中...' : `清除全部标注（${counts.annotated}）` }}
              </button>
              <button class="danger" @click="cleanOverlaps(); moreOpen = false" :disabled="counts.annotated === 0" title="清理历史遗留的高度重合标注框（跨类别/同类重复）">
                清理重叠框
              </button>
              <button class="danger" @click="deleteCurrentImage(); moreOpen = false" :disabled="deletingImage || !currentImage" title="删除当前图片（同时删除其标注与同名标签文件），不可恢复，批量标注中也可删除">
                {{ deletingImage ? '删除中...' : '删除图片' }}
              </button>
              <button
                v-if="approveEligible"
                class="primary"
                @click="approveCurrentDataset(); moreOpen = false"
                :disabled="approvingReview"
                title="本批标注已人工复核完毕，确认审核通过：数据集即可自动灌入训练桶（也可到数据集页点同一按钮，效果一样）"
              >
                <span v-if="approvingReview" class="loading-spinner"></span>
                {{ approvingReview ? '确认中...' : `✓ 审核通过本数据集（${counts.annotated}/${counts.total}）` }}
              </button>
              <div v-else-if="taskDatasetId && counts.total > 0" class="menu-hint" :title="approveHintTitle">
                {{ approveHintText }}
              </div>
              <!-- 「已修过」= 人工复核标记（reviewed），三种任务通用；
                   标签格式由后端按数据集任务类型写（detect 5 列 / segment 多边形 / obb 四角点） -->
              <button @click="exportReviewedPackage(); moreOpen = false" :disabled="exportingReviewed || counts.reviewed === 0" :title="'只把人工复核过的图片+YOLO标签打包成 zip 下载，labels 按本数据集任务类型写（' + (isObbTask ? '旋转框四角点' : isSegTask ? '分割多边形' : '检测方框') + '），解压即可用'">
                <span v-if="exportingReviewed" class="loading-spinner"></span>
                {{ exportingReviewed ? '打包中...' : `导出已复核 zip（${counts.reviewed}）` }}
              </button>
              <label class="import-label" title="导入 X-AnyLabeling 等外部工具导出的 YOLO 标注（zip 内含 labels/*.txt）">
                <input type="file" accept=".zip" class="import-input" @change="onImportYolo" />
                <span v-if="importing" class="loading-spinner"></span>
                {{ importing ? '导入中...' : '导入YOLO标注' }}
              </label>
            </div>
          </div>
        </div>
        <!-- 审核问题图片弹窗：任务级检索有异议的图片 -->
        <div v-if="auditIssuesOpen" class="issue-mask" @click.self="auditIssuesOpen = false">
          <div class="issue-dialog">
            <div class="issue-dialog-head">
              <strong>审核问题图片（{{ auditIssues.length }}）</strong>
              <span class="issue-hint">建议删除 ✗ · 待修正 ~ · 粘连 ⧉</span>
              <button class="small" @click="refreshAuditIssues" :disabled="loadingIssueList">刷新</button>
              <button class="small" @click="auditIssuesOpen = false">关闭</button>
            </div>
            <div v-if="loadingIssueList && !auditIssues.length" class="issue-loading">加载中...</div>
            <div v-else-if="!auditIssues.length" class="issue-empty">没有发现审核异议的图片</div>
            <ul v-else class="issue-list">
              <li v-for="it in auditIssues" :key="it.image_id" @click="gotoIssueImage(it.image_id)" title="点击跳转到该图">
                <span class="issue-img">{{ it.image_id }}</span>
                <span class="issue-badges">
                  <em v-if="it.actions.reject" class="a-reject">✗{{ it.actions.reject }}</em>
                  <em v-if="it.actions.modify" class="a-modify">~{{ it.actions.modify }}</em>
                  <em v-if="it.actions.split" class="a-split">⧉{{ it.actions.split }}</em>
                </span>
              </li>
            </ul>
          </div>
        </div>
        <!-- 批量审核分类归集：双维度（问题类型 / 建议动作）列出需人工二审的图片 -->
        <div v-if="auditClassifyOpen" class="issue-mask" @click.self="auditClassifyOpen = false">
          <div class="issue-dialog classify-dialog">
            <div class="issue-dialog-head">
              <strong>审核结果分类</strong>
              <span class="issue-hint">
                共 {{ auditClassifyData?.total_images || 0 }} 张 · 已审 {{ auditClassifyData?.audited_images || 0 }} 张
              </span>
              <div class="seg-tabs">
                <button class="seg-btn" :class="{ active: auditClassifyTab === 'type' }" @click="auditClassifyTab = 'type'">按问题类型</button>
                <button class="seg-btn" :class="{ active: auditClassifyTab === 'action' }" @click="auditClassifyTab = 'action'">按建议动作</button>
              </div>
              <button class="small" @click="openAuditClassify" :disabled="!currentTask">刷新</button>
              <button class="small" @click="auditClassifyOpen = false">关闭</button>
            </div>
            <div v-if="!auditClassifyData?.audited_images" class="issue-empty">该任务还没有批量审核结论，请先跑「批量审核」。</div>
            <div v-else class="classify-body">
              <div v-for="b in classifyBucketsArr" :key="b.key" class="classify-group">
                <div class="classify-group-head" :class="'cg-' + b.key">
                  <span class="cg-label">{{ b.label }}</span>
                  <span class="cg-count">{{ b.items.length }}</span>
                </div>
                <ul class="classify-list">
                  <li v-for="s in b.items" :key="s.image_id" @click="gotoClassifyImage(s.image_id)" :title="classifyItemTip(s)">
                    <span class="issue-img">{{ s.image_id }}</span>
                    <span class="classify-meta">
                      <span class="cg-tag">{{ AUDIT_TYPE_LABELS[s.primary_type] }}</span>
                      <span class="cg-tag cg-action">{{ AUDIT_ACTION_LABELS[s.primary_action] }}</span>
                    </span>
                  </li>
                </ul>
              </div>
            </div>
          </div>
        </div>
        <div class="box-list">
          <div
            v-for="(box, idx) in currentBoxes"
            :key="idx"
            class="box-item"
            :class="{ 'box-item-selected': idx === selectedBoxIndex }"
            @click="selectBoxFromPanel(idx)"
          >
            <span class="box-color" :style="{ background: classColors[box.class_id] || '#999' }"></span>
            <span class="box-class-name" :title="classes[box.class_id] || ('类别' + box.class_id)">{{ classes[box.class_id] || ('类别' + box.class_id) }}</span>
            <span v-if="box.polygon && box.polygon.length >= 3" class="seg-chip" :title="'分割标注：' + box.polygon.length + ' 个轮廓顶点（选中后可在图上拖点微调）'">分割</span>
            <span v-else-if="box.obb && box.obb.length === 4" class="seg-chip obb-chip" :title="'旋转框：角度 ' + obbAngleDeg(box.obb).toFixed(1) + '°（选中后拖四角改形、拖顶部圆柄旋转）'">旋转 {{ obbAngleDeg(box.obb).toFixed(0) }}°</span>
            <span
              v-if="box.audit"
              class="audit-chip"
              :class="'a-' + (box.audit.action || 'keep')"
              :title="'AI 审核: ' + (box.audit.reason || box.audit.action) + (box.audit.kind === 'label_error' ? '（标签错误）' : '') + (box.audit.kind === 'merged' ? '（粘连）' : '') + (box.audit.tags?.length ? ' ' + box.audit.tags.join(' ') : '')"
            >
              {{ box.audit.action === 'keep' ? '✓' : box.audit.action === 'reject' ? '✗' : box.audit.action === 'modify' ? '~' : '⧉' }}
            </span>
            <button v-if="box.audit?.suggested_class_id != null" class="small fix-btn" @click.stop="fixBoxClass(idx)" :title="'采纳 AI 建议类别：' + (classes[box.audit.suggested_class_id] ?? '')">
              用{{ classes[box.audit.suggested_class_id] ?? '' }}
            </button>
            <button v-if="box.audit?.suggested_bbox" class="small fix-btn suggest-btn" @click.stop="adoptSuggestedBox(idx)" title="采纳 AI 建议框：用模型给的贴合框替换当前框（画布绿虚线位置），Ctrl+Z 可撤销">
              用建议框
            </button>
            <button v-if="box.audit?.sub_bboxes?.length >= 2" class="small fix-btn suggest-btn" @click.stop="adoptSubBoxes(idx)" :title="'采纳 AI 拆分建议：把这个粘连框拆成 ' + box.audit.sub_bboxes.length + ' 个独立目标框（画布绿虚线位置），Ctrl+Z 可撤销'">
              拆{{ box.audit.sub_bboxes.length }}框
            </button>
            <!-- 旋转框数据集里，历史水平框（AI 预标注/旧导入）给一个显式转换入口 -->
            <button
              v-if="isObbTask && !(box.obb && box.obb.length === 4)"
              class="small fix-btn"
              @click.stop="convertBoxToObb(idx)"
              title="把这个水平框转成旋转框（四角点），转换后可拖角点改形、拖圆柄旋转"
            >转旋转框</button>
            <!-- 角度精调：只对选中的旋转框显示，避免每行都塞一个输入框把列表撑爆 -->
            <span
              v-if="isObbTask && idx === selectedBoxIndex && box.obb && box.obb.length === 4"
              class="obb-angle-ctl"
              @click.stop
              title="旋转框角度（度，第 0→1 边与水平方向的夹角）：输入数值回车即精确定角，也可用上下方向键微调"
            >
              <input
                type="number"
                class="obb-angle-input"
                step="1"
                v-model="obbAngleText"
                @keydown.enter.prevent="commitObbAngle(idx)"
                @blur="commitObbAngle(idx)"
              />°
            </span>
            <select :value="box.class_id" class="box-class-select" :title="classes[box.class_id] || ''" @click.stop @change="onBoxClassChange($event, idx)">
              <option v-for="(cls, cIdx) in classes" :key="cIdx" :value="cIdx">{{ cls }}</option>
            </select>
            <button class="danger small" @click.stop="removeBox(idx)">删除</button>
          </div>
          <div v-if="!currentBoxes.length" class="box-empty">暂无标注框，可手动绘制或使用 AI 预标注</div>
        </div>
        <!-- 千问 L2 审核汇总（设计文档 §6.3）：统计 + 漏标补框 + 一键操作 -->
        <div v-if="imageAudit?.ok" class="audit-summary">
          <div class="audit-head">
            <span class="audit-title">AI 审核 · 千问 L2</span>
            <button class="small" @click="clearAudit" title="去掉审核颜色/标签/漏标虚线，保留标注框">清除审核标记</button>
          </div>
          <div class="audit-stats">
            <span class="a-keep">✓ 通过 {{ imageAudit.stats?.keep || 0 }}</span>
            <span class="a-modify">~ 待修正 {{ imageAudit.stats?.modify || 0 }}</span>
            <span class="a-reject">✗ 建议删除 {{ imageAudit.stats?.reject || 0 }}</span>
            <span class="a-split">⧉ 粘连 {{ imageAudit.stats?.split || 0 }}</span>
            <span class="a-miss">漏标 {{ missedPendingCount }}<template v-if="(imageAudit.missed_targets?.length || 0) > missedPendingCount">（已补 {{ (imageAudit.missed_targets?.length || 0) - missedPendingCount }}）</template></span>
            <span v-if="auditSuggestCount" class="a-suggest" title="模型对问题框给出的修正建议（画布绿虚线），在左侧框列表点「用建议框/拆N框」采纳">◈ 建议框 {{ auditSuggestCount }}</span>
          </div>
          <!-- 清点自检：模型自述「符合类别定义的目标共几个、已覆盖几个、未覆盖几个」。
               用来判断它有没有真的做「查全」，而不是只看框里对不对就整张放行。 -->
          <div v-if="imageAudit.scan_summary" class="audit-scan" title="模型对整张画面的清点结果，供你判断是否存在漏标；仅供参考，不自动改动标注">
            <span class="scan-label">画面清点</span>{{ imageAudit.scan_summary }}
          </div>
          <div v-if="auditRejectCount" class="audit-actions">
            <button class="danger small" @click="removeRejectedBoxes">删除被拒框（{{ auditRejectCount }}）</button>
          </div>
          <div v-if="imageAudit.missed_targets?.length" class="audit-missed">
            <div class="audit-missed-title">漏标建议（画布蓝虚线位置，点击补标即落框）</div>
            <div v-for="(mt, i) in imageAudit.missed_targets" :key="'mt' + i" :class="['audit-mt-row', { 'mt-done': missedCovered(mt) }]">
              <span class="mt-info">
                {{ classes[mt.class_id] || mt.class_id }}<em v-if="mt.reason">（{{ mt.reason }}）</em>
                <b v-if="missedCovered(mt)" class="mt-done-badge" title="该位置已有标注框与它重叠，视为已补标；审核结论仍保留供二审">已补标</b>
              </span>
              <button class="small primary" @click="addMissedTarget(mt)" :disabled="missedCovered(mt)">补标</button>
            </div>
          </div>
        </div>
        <div v-if="cutoutMode && !cutoutBusy" class="interactive-hint">
          抠图模式：左键连续点水洼（相连的点自动并成一个闭合区域，不相连的自动拆成多个框）· 已抠出来的目标上继续点＝微调 · 右键拖框＝挖掉多余那块（只点不拖＝抠掉那个点）· 等的时候可以直接切图接着点，抠好的会各自回到原图 · 回车/双击换下一个目标 · Esc 退出
        </div>
        <div v-if="cutoutMode && cutoutBusy" class="interactive-hint">
          <span class="loading-spinner"></span> 正在判断点位连通性并抠图：排队 {{ cutoutQueue.length }} 个 · 已完成 {{ cutoutDone }} 个，可以先切图继续点
        </div>
        <div v-if="interactiveMode && !interactiveBusy" class="interactive-hint">
          在图上拖拽框选要标注的区域（建议先选好"当前类别"），Esc 退出
        </div>
        <div v-if="interactiveBusy" class="interactive-hint">
          <span class="loading-spinner"></span> 正在解析所选区域...
        </div>
        <div class="ann-fixed-actions" title="">
          <div class="sample-type-group" title="标注完成后给该图片分级：普通/困难（AI 低置信度或漏检，重点审核）/空白（无目标负样本）；不选则自动判定">
            <span class="sample-type-label">样本</span>
            <template v-for="st in SAMPLE_TYPES" :key="st.value">
              <button
                v-if="st.value !== ''"
                class="sample-type-btn"
                :class="{ active: currentSampleType === st.value }"
                @click="setSampleType(st.value)"
              >{{ st.label }}</button>
            </template>
          </div>
          <div class="ann-action-row">
            <button class="primary" @click="saveAnnotation" :disabled="savingAnnotation" title="快捷键 Ctrl+S / Cmd+S 保存当前标注">
              <span v-if="savingAnnotation" class="loading-spinner"></span>
              {{ savingAnnotation ? '保存中...' : '保存' }}
            </button>
            <button class="danger" @click="clearCurrentBoxes" :disabled="!currentBoxes.length" title="清空本图所有标注框">
              清空本图
            </button>
            <button @click="exportTask" :disabled="exporting" title="把本数据集已标注结果导出为 YOLO 格式（labels/*.txt）写入数据集目录">
              <span v-if="exporting" class="loading-spinner"></span>
              {{ exporting ? '导出中...' : '导出' }}
            </button>
          </div>
        </div>
      </div>
    </div>

    <!-- 分类数据集作业区：与检测共用「创建标注任务 → 下面逐张审阅」，
         只把画框 / AI / 分割 / 标注动作区收起来（本块不渲染画布，所以也不会挂画框事件）。
         数据全部来自任务 items：每条带 class_name，image_path 是相对数据集根的路径
         （如 train/甲/101.jpg）。分类没有标注框，因此不调保存标注接口。 -->
    <div v-if="currentTask && isClassifyTask" class="annotate-workspace cls-workspace">
      <!-- 左：类别索引（带张数） -->
      <div class="sidebar">
        <div v-if="clsSplits.length > 1" class="cls-split-tabs">
          <button
            v-for="s in clsSplits"
            :key="s"
            type="button"
            :class="['cls-split-tab', { on: clsSplit === s }]"
            @click="clsSetSplit(s)"
          >{{ s === 'train' ? 'train（训练）' : 'val（验证）' }}</button>
        </div>
        <h3 class="list-title">类别 ({{ clsClassNames.length }})</h3>
        <div v-if="!clsClassNames.length" class="empty-state">该 split 下没有图片</div>
        <ul v-else class="cls-list">
          <li
            v-for="c in clsClassNames"
            :key="c"
            :class="['cls-item', { on: c === clsActiveClass }]"
            :title="c + '：' + clsSplit + ' 下 ' + clsCountOf(c) + ' 张'"
            @click="clsSelectClass(c)"
          >
            <span class="cls-name">{{ c }}</span>
            <span class="cls-num">{{ clsCountOf(c) }} 张</span>
          </li>
        </ul>
        <p class="cls-foot">共 {{ clsSplitItems.length }} 张图（{{ clsSplit }}）</p>
      </div>

      <!-- 中：大图 + 缩略图；顶部工具条仅保留分类相关展示 -->
      <div class="canvas-area">
        <h3>
          {{ clsSplit }} / {{ clsActiveClass || '—' }}
          <span class="cls-tag">分类</span>
          <span v-if="clsSealed" class="cls-sealed">🔒 已封板</span>
        </h3>
        <div class="ai-toolbar">
          <span class="ai-classes-label">分类类别: {{ clsClassNames.length }}个</span>
          <!-- 批次4a：大模型审核入口（页内展开，不跳页）；封板集禁用＋中文 title -->
          <button
            type="button"
            class="toolbar-entry"
            :disabled="clsSealed"
            :title="clsSealed ? '该数据集已封板（只读）：不能启动大模型审核，也不会移动任何文件' : '大模型挑出可能放错类别的图，逐张确认后才会改文件'"
            @click="auditOpenPanel"
          >大模型审核</button>
          <!-- 批次4b：模型预分类入口（与 4a 同区同形；封板禁用；复用同一张复核清单） -->
          <button
            type="button"
            class="toolbar-entry"
            :disabled="clsSealed"
            :title="clsSealed ? '该数据集已封板（只读）：不能启动模型预分类，也不会移动任何文件' : '用本地分类权重出建议，逐张复核确认后才会改文件'"
            @click="auditOpenPrePanel"
          >模型预分类</button>
          <span class="cls-pos">第 {{ clsActiveItem ? clsActiveIndex + 1 : 0 }} / {{ clsActiveImages.length }} 张</span>
        </div>

        <!-- 批次4a：分类大模型审核 · 页内三步面板（契约：分类审核_后端契约_20261210.md §2/§5；
             交互照 分类审核_demo_减法版.html；确认是唯一写动作；关闭即重置，重开按 batch_id 恢复） -->
        <section v-if="auditOpen" class="audit-panel" aria-label="页内审核面板">
          <div class="audit-head">
            <span class="audit-title">{{ isPreMode ? '模型预分类 · 页内完成' : '大模型审核 · 页内完成' }}</span>
            <span v-if="isPreMode" class="audit-verify-note" :title="'接口 source=' + auditSource + '（本地分类权重单次推理）'">来源：本地模型</span>
            <!-- 教训②：复核方式按接口 verify_mode 实时映射，不写死；未知取值兜底显示原文 -->
            <span v-if="auditVerifyMode" class="audit-verify-note" :title="'接口 verify_mode=' + auditVerifyMode">{{ auditVerifyText }}</span>
            <button type="button" class="audit-close" title="关闭审核面板，继续翻图" @click="auditClosePanel">×</button>
          </div>
          <!-- 教训⑥：接口 mock=true 时面板顶部常驻横幅（范围/清单/结果/报告四步全在），文案用接口 mock_note -->
          <div v-if="auditMock" class="audit-mock-banner" role="status">{{ auditMockNote || '模拟模式，未调用真实模型' }}</div>
          <div class="audit-steps">
            <span :class="['audit-step', { on: auditStage === 'scope' }]">① 选范围</span>
            <span :class="['audit-step', { on: auditStage === 'list' }]">② 看清单</span>
            <span :class="['audit-step', { on: auditStage === 'result' }]">③ 确认应用</span>
            <span :class="['audit-step', { on: auditStage === 'report' }]">改动报告</span>
          </div>

          <div v-if="auditStage === 'scope'" class="panel-view">
            <div class="narrow">
              <div class="flow-title"><span class="step-no">①</span>选范围，开局</div>
              <p v-if="auditError && auditScope" class="audit-error">{{ auditError }}</p>
              <!-- 批次4b：本地预分类的每批次参数（契约 §9，不写全局配置；仅建议=不自动落盘） -->
              <div v-if="isPreMode" class="pre-cfg">
                <label class="pre-row">
                  <span>分类模型版本</span>
                  <select v-model="modelCfg.preModelId" :disabled="auditScope?.writable === false">
                    <option value="">请选择已落盘 best.pt 的分类模型</option>
                    <option v-for="v in preVersions" :key="v.model_id" :value="v.model_id">
                      {{ v.display_name || v.version || v.model_id }}｜{{ v.classes?.length || 0 }} 类｜{{ v.status }}
                    </option>
                  </select>
                </label>
                <p v-if="!preVersions.length" class="flow-sub">{{ preVersionsNote || '正在读取分类模型版本…' }}</p>
                <label class="pre-row">
                  <span>top1 置信度门槛</span>
                  <input v-model.number="modelCfg.preTop1Threshold" type="number" min="0" max="1" step="0.05" class="w-input short" />
                </label>
                <label class="pre-row inline"><input v-model="modelCfg.preWithTop5" type="checkbox" /> 返回 top5 候选（复核备选下拉）</label>
                <p class="flow-sub">仅建议模式：本地推理只出建议、绝不自动落盘；不传 only_advice 参数，必须人工确认后才会改文件。本地单次推理，非独立复核。</p>
              </div>
              <template v-if="auditScope">
                <div class="split-seg">
                  <label><input v-model="auditSplitTrain" type="checkbox" /> train（{{ auditSplitCount('train') }} 张）</label>
                  <label><input v-model="auditSplitVal" type="checkbox" /> val（{{ auditSplitCount('val') }} 张）</label>
                </div>
                <div class="cat-list">
                  <label v-for="(c, ci) in auditScopeClasses" :key="c" class="cat-row">
                    <input v-model="auditCatChecked[c]" type="checkbox" />
                    <span class="cat-color" :style="{ background: auditCatColor(ci) }"></span>{{ c }}
                    <span class="cat-n">{{ auditCatCount(c) }} 张</span>
                  </label>
                </div>
                <div class="scope-foot">
                  <span class="scope-sum">已选 {{ auditSelectedClassCount }} 类 · 覆盖 {{ auditSelectedImageCount }} 张图</span>
                  <button
                    type="button"
                    class="ai-btn audit-ai-btn"
                    :disabled="auditBusy || auditScope.sealed || !auditScope.writable || auditSelectedImageCount === 0"
                    :title="auditScope.sealed || !auditScope.writable ? (isPreMode ? '该数据集已封板（只读）：不能启动模型预分类，也不会移动任何文件' : '该数据集已封板（只读）：不能启动大模型审核，也不会移动任何文件') : (isPreMode ? '提交后在后台用本地分类权重出建议（单次推理，非独立复核）' : '提交后在后台完成 AI 归类与复核（' + auditVerifyText + '）')"
                    @click="auditStart"
                  >{{ auditBusy ? '提交中…' : (isPreMode ? '开始预分类' : '开始审核') }}</button>
                </div>
              </template>
              <div v-else class="flow-sub">{{ auditScopeLoading ? '正在读取范围…' : (auditError || '范围数据未加载，关闭面板后重试') }}</div>
              <p class="flow-sub" :title="(auditScope?.warnings || []).join('；') || undefined">备份 / 阈值 / 重试 / 报告生成均在后台完成；改前已自动备份，出问题可撤回。</p>
            </div>
          </div>

          <div v-if="auditStage === 'list'" class="panel-view">
            <div class="wide">
              <div class="flow-title"><span class="step-no">②</span>看结论，定改动</div>
              <div class="review-head">
                <span class="done-text">已审 {{ auditDone }}/{{ auditTotal }}</span>
                <span class="thin-bar"><i :style="{ width: (auditTotal ? Math.round(auditDone / auditTotal * 100) : 0) + '%' }"></i></span>
              </div>
              <p v-if="auditError" class="audit-error">{{ auditError }}</p>
              <!-- paused/cancelled/error/interrupted：中文原因横幅＋续跑（resume 重跑无结果＋上轮失败，failed 归零重算） -->
              <div v-if="auditResumable" class="audit-pause-banner">
                <span>{{ auditPauseText }}</span>
                <button type="button" class="ai-btn audit-ai-btn" :disabled="auditResuming" @click="auditResume">{{ auditResuming ? '续跑中…' : '继续审核（续跑）' }}</button>
              </div>
              <p class="backup-hint">改前已自动备份，出问题可撤回。</p>
              <div class="table-wrap">
                <table class="sug">
                  <thead><tr>
                    <th style="width:26%">图片</th><th>当前类别</th><th>建议类别</th><th v-if="isPreMode">top1 / top5 置信度</th><th v-else>置信度</th><th style="width:9%">排除</th><th style="width:15%">改判</th>
                  </tr></thead>
                  <tbody>
                    <tr v-for="row in auditMainRows" :key="row.image_id" :class="{ excluded: !!auditExcluded[row.image_id] }">
                      <td>
                        <div class="cell-img">
                          <img :src="clsImgUrl(row.image_id)" :alt="row.image_id" loading="lazy" />
                          <span class="fname">{{ row.filename }}</span>
                        </div>
                        <!-- 每行一句改动原因（模型 reason，异常行补 note） -->
                        <div v-if="auditRowReason(row)" class="row-reason" :title="auditRowReason(row)">{{ auditRowReason(row) }}</div>
                      </td>
                      <td>{{ row.from_class }}</td>
                      <td><span class="tag sug-tag">{{ auditEffective(row) || '—' }}</span></td>
                      <td v-if="isPreMode" class="pre-conf">
                        <span :class="['tag', 'conf-' + (row.confidence_level || '低')]">top1 {{ row.confidence ?? '—' }}</span>
                        <div class="top5-list" :title="auditTop5Text(row)">top5 {{ auditTop5Text(row) }}</div>
                      </td>
                      <td v-else><span :class="['tag', 'conf-' + (row.confidence_level || '低')]">{{ row.confidence_level || '—' }}</span></td>
                      <td class="ck"><input v-model="auditExcluded[row.image_id]" type="checkbox" /></td>
                      <td class="sel">
                        <select
                          :value="auditEffective(row)"
                          :disabled="!auditCandidateClasses.length"
                          @change="auditSetOverride(row, ($event.target as HTMLSelectElement).value)"
                        >
                          <option v-if="!row.suggested_class" value="">—</option>
                          <option v-for="c in auditOverrideOptions(row)" :key="c" :value="c">{{ c }}</option>
                        </select>
                      </td>
                    </tr>
                    <tr v-if="!auditRows.length"><td colspan="6" class="audit-empty">正在生成建议清单…</td></tr>
                  </tbody>
                </table>
              </div>
              <!-- 另 N 张需留意（低置信度/存疑/失败），默认折叠；行内仍可排除/改判人工纳入 -->
              <details v-if="auditAttentionRows.length" class="attention-fold">
                <summary>另 {{ auditAttentionRows.length }} 张需留意（低置信度 / 存疑 / 失败）</summary>
                <div class="table-wrap attention-wrap">
                  <table class="sug">
                    <thead><tr>
                      <th style="width:26%">图片</th><th>当前类别</th><th>建议类别</th><th v-if="isPreMode">top1 / top5 置信度</th><th v-else>置信度</th><th style="width:9%">排除</th><th style="width:15%">改判</th>
                    </tr></thead>
                    <tbody>
                      <tr v-for="row in auditAttentionRows" :key="row.image_id" :class="{ excluded: !!auditExcluded[row.image_id] }">
                        <td>
                          <div class="cell-img">
                            <img :src="clsImgUrl(row.image_id)" :alt="row.image_id" loading="lazy" />
                            <span class="fname">{{ row.filename }}</span>
                            <span v-if="auditExcNote(row)" class="exc-mark" :title="auditExcNote(row)">!</span>
                          </div>
                          <div v-if="auditRowReason(row)" class="row-reason" :title="auditRowReason(row)">{{ auditRowReason(row) }}</div>
                        </td>
                        <td>{{ row.from_class }}</td>
                        <td><span class="tag sug-tag">{{ auditEffective(row) || '—' }}</span></td>
                        <td><span :class="['tag', 'conf-' + (row.confidence_level || '低')]">{{ row.confidence_level || '—' }}</span></td>
                        <td class="ck"><input v-model="auditExcluded[row.image_id]" type="checkbox" /></td>
                        <td class="sel">
                          <select
                            :value="auditEffective(row)"
                            :disabled="!auditCandidateClasses.length"
                            @change="auditSetOverride(row, ($event.target as HTMLSelectElement).value)"
                          >
                            <option v-if="!row.suggested_class" value="">—</option>
                            <option v-for="c in auditOverrideOptions(row)" :key="c" :value="c">{{ c }}</option>
                          </select>
                        </td>
                      </tr>
                    </tbody>
                  </table>
                </div>
              </details>
              <div class="list-foot">
                <span class="foot-note">点确认应用将改 {{ auditPendingCount }} 张</span>
                <button
                  type="button"
                  class="ai-btn audit-ai-btn"
                  :disabled="auditBusy || auditConfirming || auditRunning || auditPendingCount === 0"
                  :title="auditRunning ? '后台审核未完成，跑完即可确认' : '确认后才会移动文件；改前自动备份，可撤回'"
                  @click="auditConfirm"
                >{{ auditConfirming ? '应用中…' : `确认应用（将改 ${auditPendingCount} 张）` }}</button>
              </div>
              <p class="flow-sub">带 <span class="exc-mark" title="异常已在后台自动处理，不阻断本次审核">!</span> 的行有异常，后台已重试 / 跳过并记录，悬停可看说明。</p>
            </div>
          </div>

          <div v-if="auditStage === 'result'" class="panel-view">
            <div class="narrow">
              <div class="flow-title"><span class="step-no">③</span>确认应用</div>
              <p v-if="auditError" class="audit-error">{{ auditError }}</p>
              <div class="result-msg">{{ auditConfirming ? `正在应用改动…已改 ${auditStatus?.applied ?? 0}/${auditStatus?.apply_total ?? auditPendingCount} 张` : auditResultMsg }}</div>
              <div class="result-actions">
                <button type="button" class="danger" :disabled="auditUndone || auditBusy || auditConfirming" @click="auditUndo">{{ auditUndone ? '已撤回' : '撤回本次' }}</button>
                <a href="#" @click.prevent="auditShowReport">查看改动报告 →</a>
              </div>
              <p class="result-note">备份、重试、分批与报告生成均由后台自动完成；改前已自动备份，出问题可撤回。</p>
            </div>
          </div>

          <div v-if="auditStage === 'report'" class="panel-view">
            <div class="wide">
              <div class="flow-title">改动报告</div>
              <p v-if="auditError" class="audit-error">{{ auditError }}</p>
              <div class="table-wrap" style="max-height:none">
                <table class="report-table">
                  <thead><tr><th>图片</th><th>原类别</th><th>新类别</th><th>置信度</th><th>是否人工改判</th><th>结果</th></tr></thead>
                  <tbody>
                    <tr v-for="it in auditReportRows" :key="it.image_id">
                      <td>{{ it.filename }}</td>
                      <td>{{ it.from_class }}</td>
                      <td>{{ it.to_class || '—' }}</td>
                      <td>{{ it.confidence_level || '—' }}</td>
                      <td>{{ it.human_edited ? '是' : '否' }}</td>
                      <td :class="{ 'ok-text': it.result === 'moved' }">{{ auditResultText(it) }}</td>
                    </tr>
                    <tr v-if="!auditReportRows.length"><td colspan="6" class="audit-empty">报告加载中…</td></tr>
                  </tbody>
                </table>
              </div>
              <p class="flow-sub">未处理 {{ auditReport?.unprocessed?.length || 0 }} 张 · 后台已自动重试并跳过，详情不需占用主路径。</p>
              <!-- 教训③：导出 CSV 默认只导改动行，脚注口径与后端 report.csv 一致 -->
              <p class="flow-sub report-actions">
                <a href="#" class="back-link" @click.prevent="auditStage = 'result'">← 返回结果</a>
                <button type="button" class="audit-export-btn" :disabled="auditExporting || !clsAuditBatchId" @click="auditExportCsv">{{ auditExporting ? '导出中…' : '导出 CSV' }}</button>
              </p>
              <p class="flow-sub">CSV 由后端生成，仅含本批改动行（7 列：图片、原类别、新类别、置信度、是否人工改判、结果、说明），可按「结果」列筛选。</p>
            </div>
          </div>
        </section>

        <div class="cls-stage">
          <!-- 批次1：鼠标翻图键（形态照检测通用翻图键），到头禁用；与 A/D 键同一套 clsStep 逻辑 -->
          <button
            type="button"
            class="img-nav-btn prev cls-nav-prev"
            :disabled="!clsActiveItem || clsActiveIndex <= 0 || clsMoving"
            title="上一张（← / A）"
            @click.stop="clsStep(-1)"
          >‹</button>
          <template v-if="clsActiveItem">
            <img
              v-if="!clsImgBroken"
              class="cls-big"
              :src="clsImgUrl(clsActiveItem.image_path)"
              :alt="clsActiveItem.image_id"
              @error="clsImgBroken = true"
            />
            <div v-else class="cls-broken">
              <p>图片加载失败：{{ clsActiveItem.image_id }}</p>
              <p class="cls-dim">{{ clsImgUrl(clsActiveItem.image_path) }}</p>
              <p class="cls-dim">检查后端静态文件服务（/static）是否正常，或该文件是否已被移动</p>
            </div>
          </template>
          <div v-else class="empty-state">当前类别下没有图片</div>
          <button
            type="button"
            class="img-nav-btn next cls-nav-next"
            :disabled="!clsActiveItem || clsActiveIndex >= clsActiveImages.length - 1 || clsMoving"
            title="下一张（→ / D）"
            @click.stop="clsStep(1)"
          >›</button>
        </div>
        <!-- 批次1（Q11a+b）：缩略图工具行——范围（本类别/全部类别）＋尺寸档（小/中/大，默认小=原尺寸） -->
        <div class="cls-thumb-toolbar">
          <div class="cls-scope-seg">
            <button type="button" :class="['cls-seg-btn', { on: clsThumbScope === 'class' }]" title="只看当前类别的图" @click="clsThumbScope = 'class'">本类别</button>
            <button type="button" :class="['cls-seg-btn', { on: clsThumbScope === 'all' }]" title="看全部类别：角标标类别，异类图角标变色，一眼扫出错放的图" @click="clsThumbScope = 'all'">全部类别</button>
          </div>
          <div class="cls-size-seg">
            <button type="button" :class="['cls-seg-btn', { on: clsThumbSize === 'sm' }]" title="小缩略图（默认）" @click="clsThumbSize = 'sm'">小</button>
            <button type="button" :class="['cls-seg-btn', { on: clsThumbSize === 'md' }]" title="中缩略图" @click="clsThumbSize = 'md'">中</button>
            <button type="button" :class="['cls-seg-btn', { on: clsThumbSize === 'lg' }]" title="大缩略图" @click="clsThumbSize = 'lg'">大</button>
          </div>
        </div>
        <div :class="['cls-thumbs', 'sz-' + clsThumbSize]">
          <button
            v-for="(it, i) in clsThumbList"
            :key="it.image_id"
            type="button"
            :class="['cls-thumb', { on: clsThumbScope === 'class' ? i === clsActiveIndex : it.image_id === clsActiveId }]"
            :title="it.image_id"
            @click="clsOnThumbClick(it)"
          >
            <img :src="clsImgUrl(it.image_path)" :alt="it.image_id" loading="lazy" />
            <span
              class="cls-thumb-badge"
              :class="{ foreign: clsThumbScope === 'all' && it.class_name !== clsActiveClass }"
              :style="{ background: clsThumbScope === 'all' ? clsBadgeColor(it.class_name) : clsBadgeColor(clsActiveClass) }"
            >{{ it.class_name }}</span>
            <span class="cls-thumb-name">{{ clsFileOf(it) }}</span>
          </button>
        </div>
      </div>

      <!-- 右：当前类别下拉（改类别 = 移动文件） -->
      <div class="annotations-panel">
        <div class="ann-panel-header"><h3>当前图片</h3></div>
        <div class="cls-block">
          <div class="cls-row">
            <span class="cls-label">图片：</span>
            <span class="cls-path">{{ clsActiveItem ? clsActiveItem.image_path : '—' }}</span>
          </div>
          <div class="cls-row">
            <span class="cls-label">当前类别：</span>
            <select
              ref="clsSelectEl"
              class="cls-select"
              :value="clsActiveClass"
              :disabled="clsSealed || clsMoving || !clsActiveItem || clsClassNames.length < 2"
              :title="clsSealed ? '已封板，不可修改类别' : '把当前图片改到其它类别（等于移动到目标类别文件夹）'"
              @change="clsOnChangeClass"
            >
              <option v-for="c in clsClassNames" :key="c" :value="c">{{ c }}</option>
            </select>
          </div>
          <div class="cls-row">
            <span class="cls-label">张数：</span>
            <span>{{ clsCountOf(clsActiveClass) }} 张（{{ clsSplit }} 共 {{ clsSplitItems.length }} 张）</span>
          </div>
          <p v-if="clsMoving" class="cls-dim">移动中…</p>
          <div v-if="clsMoveTip" class="cls-move-tip">{{ clsMoveTip }}</div>
          <p v-if="clsSealed" class="cls-lock-tip">🔒 已封板，不可修改类别（只读）</p>
        </div>
        <p v-if="!clsSealed" class="cls-hint">
          改类别＝把图片移到目标类别文件夹。改完停在原类别、落到原下标（被移走那张后面的图顶上来）；原类别被清空才切到目标类别。
          图片外观不会随类别变化。
        </p>
        <p v-else class="cls-hint">
          该数据集已封板：可以照常翻图、查看类别与张数，类别下拉已锁定，不可修改类别。
        </p>
        <!-- 批次1：通用键（保存=只读体检 / 导出zip / 删除图片）；批次4a 补上「模型设置」（分类配置区）。 -->
        <div class="cls-actions">
          <div class="cls-actions-row">
            <button
              type="button"
              class="secondary cls-modelcfg-btn"
              title="配置分类大模型审核（qwen_classify_* 独立键：开关/模型接入/阈值/提示词/模拟模式）"
              @click="openModelCfg"
            >模型设置</button>
            <button
              type="button"
              class="secondary cls-save-btn"
              :disabled="clsSaving || !clsActiveItem"
              title="只读核对当前划分与磁盘一致（不写盘）。分类改类别是即时落盘的，任何时刻划分都已保存"
              @click="clsSaveCheck"
            >{{ clsSaving ? '核对中…' : '保存' }}</button>
            <button
              type="button"
              class="secondary cls-export-btn"
              :disabled="clsExporting"
              title="下载分类数据集 zip（含当前划分），与数据集页「导出（标注后）」同一产物"
              @click="clsExportZip"
            >{{ clsExporting ? '导出中…' : '导出' }}</button>
          </div>
          <button
            type="button"
            class="danger cls-delete-btn"
            :disabled="clsSealed || clsDeleting || clsMoving || !clsActiveItem"
            :title="clsSealed ? '数据集已封板（只读），无法删除图片' : '删除当前图片（X 键同款，删除前弹确认；删除后不可恢复）'"
            @click="clsRequestDelete"
          >{{ clsDeleting ? '删除中…' : '删除图片' }}</button>
          <!-- 保存反馈常驻（非10秒即逝）：✓已核对+时间戳；发现不一致明示差异并给刷新入口 -->
          <div v-if="clsSaveState" :class="['cls-save-status', clsSaveState.kind]">
            <template v-if="clsSaveState.kind === 'ok'">
              ✓ {{ clsSaveState.text }}
              <span class="cls-save-time">{{ clsSaveState.time }}</span>
            </template>
            <template v-else>
              ⚠ {{ clsSaveState.text }}
              <span class="cls-save-time">{{ clsSaveState.time }}</span>
              <button type="button" class="secondary small cls-save-refresh" :disabled="clsSaving" @click="clsRefreshItems">刷新列表</button>
            </template>
          </div>
        </div>
      </div>
    </div>
  </div>
  <!-- AI 标注模型设置弹窗（多引擎可同时检测） -->
  <div v-if="showModelCfg" class="modal-overlay" @click.self="closeModelCfg">
    <div class="modal-box model-cfg-modal">
      <h3>AI 标注模型设置</h3>
      <p class="hint" v-if="!isClassifyTask">支持同时启用多个检测引擎，多引擎检测结果自动合并去重。保存后立即生效，无需重启后端。<br />启用千问后，AI 预标注会自动附加 <b>L2 审核</b>（漏标/粘连/标签错误/框质量/合规），也可通过"⋯更多 → AI 审核当前图"手动审核。</p>
      <!-- 批次4a：分类数据集只显示下方「分类审核配置区」；检测/分割/OBB 弹窗各块零变化 -->
      <div class="cfg-block" v-if="!isClassifyTask">
        <span class="cfg-title">检测引擎（可多选，同时使用）</span>
        <label class="row">
          <input type="checkbox" value="grounding_dino" v-model="modelCfg.detectors" />
          <span>GroundingDINO <em class="dim">（零样本文本检测，无需权重）</em></span>
        </label>
        <label class="row">
          <input type="checkbox" value="yolo_world" v-model="modelCfg.detectors" />
          <span>YOLO-World（.pt 权重）</span>
        </label>
        <div class="row indent" v-if="modelCfg.detectors.includes('yolo_world')">
          <span>权重文件：</span>
          <select v-model="modelCfg.detector_weights">
            <option v-for="m in availableModels" :key="m.name" :value="m.name">{{ m.name }}（{{ m.size_mb }}MB）</option>
            <option v-if="!availableModels.length" value="yolov8s-world.pt">yolov8s-world.pt（默认）</option>
          </select>
        </div>
        <label class="row">
          <input type="checkbox" value="qwen_vl" v-model="modelCfg.detectors" />
          <span>千问 VL（云端 / 本地 VLM 大模型）</span>
        </label>
        <label class="row">
          <input type="checkbox" value="trained_model" v-model="modelCfg.detectors" />
          <span>本库已训模型 <em class="dim">（用这个算法库自己训练出来的模型预标注，比只靠文字提示的引擎准得多）</em></span>
        </label>
        <template v-if="modelCfg.detectors.includes('trained_model')">
          <div class="row indent">
            <span>模型版本：</span>
            <select v-model="modelCfg.trained_model_id">
              <option value="">（请选择）</option>
              <option v-for="v in trainedVersions" :key="v.model_id" :value="v.model_id">{{ trainedVersionLabel(v) }}</option>
            </select>
          </div>
          <p class="hint" v-if="!trainedVersions.length">
            目前还没有能用于预标注的模型：<b>需要先在这个算法库里训练完成一次</b>（训练产出权重后才会出现在这里）。<br />
            下拉只列出<b>本算法库</b>自己训练的模型；其他库的模型因类别字典对不上会一个框都标不出来，已隐藏。
          </p>
          <p class="hint" v-else>
            用法：人工先标一小批 → 训练出第一版 → 回来勾上它批量预标剩下的图 → 人只删错的、补漏的。<br />
            模型学到的类别名要和标签的<b>英文名</b>一致（例如 jishui），对不上的类别会自动忽略，不会乱标。<br />
            标了「分割」的版本会直接沿边缘描出轮廓；标了「检测」的版本只出方框。
          </p>
        </template>
      </div>
      <!-- 标注形态只对分割任务开放：检测/旋转框数据集的形态由导入时声明的任务类型定死，
           在这里勾轮廓只会产出与任务不符的标签 -->
      <div class="cfg-block" v-if="isSegTask && !isClassifyTask">
        <span class="cfg-title">标注形态：轮廓（多边形）还是方框（四边形）</span>
        <label class="row">
          <input type="checkbox" v-model="samEnabledModel" />
          <span>单图「AI 预标注」与「交互式标注」沿边缘描轮廓 <em class="dim">（勾=分割标注，不勾=只出方框）</em></span>
        </label>
        <label class="row">
          <input type="checkbox" v-model="batchSamModel" />
          <span>「批量预标注」也描轮廓 <em class="dim">（默认不勾：批量只出方框，速度快一倍以上）</em></span>
        </label>
        <p class="hint">怎么在图上分辨两种标注：<b>轮廓</b>=形状内有半透明填充、拐角是实心小方块（可拖动微调）、右侧列表带「分割」徽标；<b>方框</b>=只有一圈边框线、选中后八个手柄拉伸。</p>
      </div>
      <div class="cfg-block" v-else-if="!isClassifyTask">
        <span class="cfg-title">标注形态</span>
        <p class="hint">
          本数据集任务类型为 <b>{{ isObbTask ? '旋转框（obb）' : '检测（detect）' }}</b>，形态在导入时已确定，不能在这里切换。<br />
          {{ isObbTask
            ? 'AI 预标注先出水平框，人工在框列表点「转旋转框」后拖角点/圆柄摆正角度；保存时统一写成四角点格式。'
            : 'AI 预标注只出水平方框；如需分割轮廓，请在上传数据集时选「分割」任务类型。' }}
        </p>
      </div>
      <div class="cfg-block" v-if="!isClassifyTask">
        <span class="cfg-title">AI 阈值</span>
        <label class="row">
          <span>置信度</span>
          <input type="number" v-model.number="modelCfg.conf" min="0" max="1" step="0.05" class="w-input short" />
          <span>IoU</span>
          <input type="number" v-model.number="modelCfg.iou" min="0" max="1" step="0.05" class="w-input short" />
        </label>
      </div>
      <div class="cfg-block" v-if="modelCfg.detectors.includes('qwen_vl') && !isClassifyTask">
        <span class="cfg-title">千问 VL 配置</span>
        <!-- 原来这里还有一个「启用千问 VL」复选框，勾了引擎还要再勾一次它才生效，
             容易漏（表现为保存后千问其实没跑）。现在以引擎勾选框为唯一开关。 -->
        <div class="row">
          <span>✓ 已随上方引擎勾选自动启用</span>
        </div>
        <label class="row">
          <span>接入方式：</span>
          <select v-model="modelCfg.qwen_backend">
            <option value="ollama">Ollama（本地大模型，免费）</option>
            <option value="dashscope">阿里云百炼 DashScope（云端 API）</option>
          </select>
        </label>
        <label class="row">
          <span>服务地址：</span>
          <input type="text" v-model="modelCfg.qwen_endpoint" class="w-input" />
        </label>
        <label class="row">
          <span>模型名：</span>
          <input type="text" v-model="modelCfg.qwen_model" class="w-input" />
        </label>
        <label class="row">
          <span>API Key：</span>
          <input type="password" v-model="modelCfg.qwen_api_key" class="w-input" />
        </label>
        <label class="row">
          <span>单图超时(秒)：</span>
          <input type="number" v-model.number="modelCfg.qwen_timeout" min="10" max="600" class="w-input short" />
        </label>
        <label class="row" v-if="modelCfg.qwen_backend === 'ollama'">
          <span>keep_alive(驻留)：</span>
          <input type="text" v-model="modelCfg.qwen_keep_alive" placeholder="5m / 30m / -1=常驻" class="w-input short" />
          <span>并行数：</span>
          <input type="number" v-model.number="modelCfg.qwen_num_parallel" min="1" max="16" class="w-input short" />
        </label>
        <label class="row">
          <input type="checkbox" v-model="modelCfg.qwen_mock" />
          <span>模拟框模式（本地联调，不调用真实模型）</span>
        </label>
        <div class="row" style="flex-direction:column;align-items:stretch;gap:4px;margin-top:8px">
          <span>千问 L2 审核提示词模板 <em class="dim">（留空用内置默认；可用占位符 {labels_text} 类别定义、{dets_text} 预标注框JSON、{bbox_hint} 坐标说明）</em></span>
          <textarea v-model="modelCfg.qwen_audit_prompt_template" rows="9" class="w-input"
            style="font-family:monospace;font-size:12px;white-space:pre;resize:vertical"
            placeholder="留空使用内置审核提示词（6 维度：语义/标签错误/漏标/粘连/边界/合规）"></textarea>
        </div>
        <!-- 速度开关：实测 qwen3-vl:4b 上"检测"约 0.45s、"L2 审核"约 1.35s，
             审核比检测还贵，所以单独给开关；批量里审核只进统计，默认不做。 -->
        <span class="cfg-title" style="display:block;margin-top:10px">准确性</span>
        <label class="row">
          <input type="checkbox" v-model="modelCfg.qwen_verify_enabled" />
          <span>框级二次校验（防乱标）
            <em class="dim">（每个候选框裁剪小图再问一次模型"是不是"，回答否则丢弃；每框约 +0.3~0.6s，强烈建议开着）</em></span>
        </label>
        <label class="row">
          <input type="checkbox" v-model="modelCfg.qwen_audit_draw_boxes" />
          <span>审核时把待审框画在发给模型的图上
            <em class="dim">（带 #编号，模型直接看图对框；关掉则只发无框原图+坐标数字，小模型容易把结论安到错的框上。原图文件不改动）</em></span>
        </label>
        <span class="cfg-title" style="display:block;margin-top:10px">速度</span>
        <label class="row">
          <input type="checkbox" v-model="modelCfg.qwen_audit_enabled" />
          <span>单图预标注后自动做 L2 审核
            <em class="dim">（关掉单图约 0.5s，开着约 2.2s；需要审核时点「⋯更多 → AI 审核当前图」）</em></span>
        </label>
        <label class="row">
          <input type="checkbox" v-model="modelCfg.qwen_audit_batch" />
          <span>批量预标注也做 L2 审核
            <em class="dim">（默认关：批量里审核只进统计不改框，却让每图从 ~0.5s 涨到 ~2.2s）</em></span>
        </label>
        <label class="row">
          <span>送模型图片最长边：</span>
          <input type="number" v-model.number="modelCfg.qwen_image_max_side" min="320" max="2048" step="64" class="w-input short" />
          <span class="dim">px（1024 够用；实测压到 768 并不会更快）</span>
        </label>
      </div>
      <!-- ===== 批次4a：分类审核配置区（仅分类数据集显示；B4 §4.3 控件清单 13 键全在位，
           读写走 GET/POST /sam/config；与检测 qwen_* 完全独立，保存只提交 qwen_classify_* 键） ===== -->
      <template v-if="isClassifyTask">
        <p class="hint">本数据集为<b>分类</b>任务：这里只配置「大模型审核」（qwen_classify_* 独立键），不影响检测/分割/OBB 的 AI 标注配置。保存后立即生效。</p>
        <!-- 批次4b：本地模型预分类参数（契约 §9：每批次请求参数，不写入 sam_config、不新增全局键） -->
        <div class="cfg-block cls-cfg-block pre-cfg-block">
          <span class="cfg-title">模型预分类 · 本地权重（仅建议，不自动落盘）</span>
          <label class="row">
            <span>分类模型版本：</span>
            <select v-model="modelCfg.preModelId" :disabled="clsSealed">
              <option value="">请选择已落盘 best.pt 的分类模型</option>
              <option v-for="v in preVersions" :key="v.model_id" :value="v.model_id">
                {{ v.display_name || v.version || v.model_id }}｜{{ v.classes?.length || 0 }} 类｜{{ v.status }}
              </option>
            </select>
          </label>
          <p v-if="!preVersions.length" class="hint">{{ preVersionsNote || '正在读取分类模型版本…' }}</p>
          <label class="row">
            <span>top1 置信度门槛：</span>
            <input v-model.number="modelCfg.preTop1Threshold" type="number" min="0" max="1" step="0.05" class="w-input short" :disabled="clsSealed" />
            <span class="dim">低于门槛标「待人工」，默认不进改动清单</span>
          </label>
          <label class="row">
            <input v-model="modelCfg.preWithTop5" type="checkbox" :disabled="clsSealed" />
            <span>返回 top5 候选（复核时作备选下拉；关闭时仍返回 top1）</span>
          </label>
          <div class="row">
            <span>作用范围（默认，开局仍可在面板改）：</span>
            <label><input v-model="modelCfg.preSplitTrain" type="checkbox" :disabled="clsSealed" /> train</label>
            <label><input v-model="modelCfg.preSplitVal" type="checkbox" :disabled="clsSealed" /> val</label>
          </div>
          <div class="row pre-classes">
            <span>类别：</span>
            <label v-for="c in clsClassNames" :key="c" class="pre-class-chip">
              <input v-model="modelCfg.preClasses" type="checkbox" :value="c" :disabled="clsSealed" /> {{ c }}
            </label>
          </div>
          <p class="hint">仅建议模式：本地推理只生成建议、绝不自动落盘；人工复核确认后才会改文件（不使用 only_advice 参数）。这些参数按批次提交，不写入全局配置。</p>
          <p v-if="clsSealed" class="hint">🔒 该数据集已封板（只读）：不能启动预分类，也不会移动任何文件。</p>
        </div>
        <div class="cfg-block cls-cfg-block">
          <span class="cfg-title">分类审核 · 开关</span>
          <label class="row">
            <input type="checkbox" v-model="modelCfg.qwen_classify_enabled" />
            <span>启用分类大模型审核 <em class="dim">（独立开关；配置了下方独立服务地址时，即使检测千问总开关关闭也能启用）</em></span>
          </label>
          <label class="row">
            <input type="checkbox" v-model="modelCfg.qwen_classify_mock" />
            <span>模拟模式（测试注入，<b>绝不调用真实模型</b>）<em class="dim">（开启后审核面板顶部常驻「模拟模式，未调用真实模型」横幅）</em></span>
          </label>
        </div>
        <div class="cfg-block cls-cfg-block">
          <span class="cfg-title">分类审核 · 模型接入（留空复用全局千问配置）</span>
          <label class="row">
            <span>接入方式：</span>
            <select v-model="modelCfg.qwen_classify_backend">
              <option value="">（复用全局）</option>
              <option value="ollama">Ollama（本地大模型，免费）</option>
              <option value="dashscope">阿里云百炼 DashScope（云端 API）</option>
            </select>
          </label>
          <label class="row">
            <span>服务地址：</span>
            <input type="text" v-model="modelCfg.qwen_classify_endpoint" class="w-input" placeholder="留空复用全局；配独立端点可绕过检测总开关" />
          </label>
          <label class="row">
            <span>模型名：</span>
            <input type="text" v-model="modelCfg.qwen_classify_model" class="w-input" placeholder="留空复用全局模型名" />
          </label>
          <label class="row">
            <span>API Key：</span>
            <input type="password" v-model="modelCfg.qwen_classify_api_key" class="w-input" placeholder="留空复用全局" />
          </label>
          <label class="row">
            <span>单图超时(秒)：</span>
            <input type="number" v-model.number="modelCfg.qwen_classify_timeout" min="10" max="600" class="w-input short" placeholder="留空复用全局" />
          </label>
        </div>
        <div class="cfg-block cls-cfg-block">
          <span class="cfg-title">分类审核 · 判定与保留</span>
          <label class="row">
            <span>置信度门槛：</span>
            <input type="number" v-model.number="modelCfg.qwen_classify_confidence_threshold" min="0" max="1" step="0.05" class="w-input short" />
            <span class="dim">0~1（两轮置信度取较小值；低于门槛不自动进改动清单，人工兜底）</span>
          </label>
          <label class="row">
            <span>失败暂停比例：</span>
            <input type="number" v-model.number="modelCfg.qwen_classify_pause_failure_ratio" min="0" max="1" step="0.05" class="w-input short" />
            <span class="dim">0~1（本轮失败比例超过即自动暂停；续跑后失败计数归零重算）</span>
          </label>
          <label class="row">
            <span>报告/备份保留(天)：</span>
            <input type="number" v-model.number="modelCfg.qwen_classify_retention_days" min="1" max="3650" step="1" class="w-input short" />
            <span class="dim">整数天（默认 180；过期批次目录在开局/启动时自动清理）</span>
          </label>
        </div>
        <div class="cfg-block cls-cfg-block">
          <span class="cfg-title">分类审核 · 提示词（留空用内置默认；文件名不进提示词）</span>
          <div class="row" style="flex-direction:column;align-items:stretch;gap:4px">
            <span>第一轮归类模板 <em class="dim">（占位符 {candidate_text} 候选类别定义）</em></span>
            <textarea v-model="modelCfg.qwen_classify_prompt_template" rows="6" class="w-input"
              style="font-family:monospace;font-size:12px;white-space:pre;resize:vertical"
              placeholder="留空使用内置 CLASSIFY_PROMPT"></textarea>
          </div>
          <div class="row" style="flex-direction:column;align-items:stretch;gap:4px;margin-top:8px">
            <span>第二轮复核模板 <em class="dim">（占位符 {candidate_text} {given_class}；同一模型内部一致性检查，非独立复核）</em></span>
            <textarea v-model="modelCfg.qwen_classify_verify_prompt_template" rows="6" class="w-input"
              style="font-family:monospace;font-size:12px;white-space:pre;resize:vertical"
              placeholder="留空使用内置 CLASSIFY_VERIFY_PROMPT"></textarea>
          </div>
        </div>
        <div class="cfg-block cls-cfg-block">
          <details class="cls-cfg-advanced">
            <summary>高级：模拟结果注入表（qwen_classify_mock_map，JSON）</summary>
            <p class="hint">格式：{"图片路径": {"class":"类别","confidence":0.95,"verify_class":"类别","error":"错误文案"}}；仅模拟模式生效，未命中按图片内容稳定选类。</p>
            <textarea v-model="modelCfg.qwen_classify_mock_map_text" rows="6" class="w-input"
              style="font-family:monospace;font-size:12px;white-space:pre;resize:vertical"
              placeholder="{}"></textarea>
          </details>
        </div>
      </template>
      <div class="modal-footer">
        <button @click="closeModelCfg">取消</button>
        <button class="primary" @click="saveModelCfg">保存并应用</button>
      </div>
    </div>
  </div>

  <div v-if="suggestDialogOpen" class="modal-overlay" @click.self="suggestDialogOpen = false">
      <div class="modal suggest-modal">
        <h3>🤖 AI 识别新标签</h3>
        <p class="suggest-hint">千问 VL 正在查看本任务中困难/空白样本图，找出已知标签之外的新目标</p>
        <div v-if="suggestLoading" class="suggest-msg">✨ 正在分析候选图片，请稍候…</div>
        <template v-else>
          <div v-if="suggestMsg" class="suggest-msg">{{ suggestMsg }}</div>
          <label v-for="c in suggestCandidates" :key="c.english_code" class="suggest-item">
            <input type="checkbox" :value="c" v-model="suggestSelected" />
            <div class="suggest-item-body">
              <b>{{ c.chinese_name }}</b>
              <code>{{ c.english_code }}</code>
              <span class="suggest-desc">{{ c.chinese_desc }}</span>
              <span class="suggest-imgs">命中 {{ (c.images || []).length }} 张图</span>
            </div>
          </label>
          <div v-if="suggestCandidates.length === 0" class="suggest-msg">未发现已知类别之外的新目标。</div>
          <div v-if="suggestCandidates.length" class="suggest-actions">
            <button class="primary" @click="adoptSuggest" :disabled="suggestAdopting || suggestSelected.length === 0">
              {{ suggestAdopting ? '采纳中…' : `采纳选中（${suggestSelected.length}）` }}
            </button>
            <button @click="suggestDialogOpen = false">关闭</button>
          </div>
        </template>
      </div>
    </div>

    <!-- 困难/空白样本提醒弹窗：进入任务且存在这类样本时弹一次，不再常驻横幅 -->
    <div v-if="suggestPromptOpen" class="modal-overlay" @click.self="suggestPromptOpen = false">
      <div class="modal suggest-modal">
        <h3>⚠ 困难/空白样本提醒</h3>
        <p class="suggest-hint">
          本任务有 <b>{{ suggestBannerCount }}</b> 张困难/空白样本，AI 检空或低置信度，可能漏检了某些目标
        </p>
        <div class="suggest-actions">
          <button v-if="taskModelId" class="btn-soft" @click="suggestPromptOpen = false; openSuggestDialog()">🤖 分析新类别</button>
          <button @click="suggestPromptOpen = false">知道了</button>
        </div>
      </div>
    </div>
</template>

<script setup lang="ts">
import { ref, computed, onMounted, onUnmounted, onActivated, onDeactivated, nextTick, watch } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import type { BBox } from '@/api/annotations'
import { createAnnotationTask, findAnnotationTask, getTaskItems, getImageAnnotation, saveAnnotation as saveAnn, exportAnnotations, exportReviewedZip, clearAiAnnotations, clearAllAnnotations, cleanTaskOverlaps, cleanAuditMeta, importYoloLabels, deleteTaskImage } from '@/api/annotations'
import { autoLabelImage, interactiveLabelImage, pointLabelImage, erasePolygonRegion, startBatchLabel, getBatchProgress, stopBatchLabel, auditBatchStart, listAuditClassify, dupScanStart, getDupScanStatus, stopDupScan, getSamConfig, updateSamConfig, getSamModels, getSamTrainedVersions, auditImage, listAuditIssues } from '@/api/sam'
import { listDatasets, approveDatasetReview } from '@/api/datasets'
// 分类作业区：改类别 = 调后端把文件移到目标类别文件夹；批次1 新增分类删除接口 + 导出 zip（数据集页同款）
import { reclassifyClassifyImage, getDatasetTree, deleteClassifyImage, exportAnnotatedDataset } from '@/api/datasets'
// 批次4a：分类大模型审核（契约 分类审核_后端契约_20261210.md；确认是唯一写动作）
import {
  getClassifyAuditScope, startClassifyAuditBatch, getClassifyAuditBatch, getClassifyAuditSuggestions,
  confirmClassifyAuditBatch, getClassifyAuditReport, rollbackClassifyAuditBatch,
  resumeClassifyAuditBatch, downloadClassifyAuditReportCsv,
} from '@/api/classifyAudit'
// 批次4b：分类模型预分类（独立 API 文件；本地来源字段逐项对齐 P4b 契约，4a 封装零改动）
import { getClassifyPreModels, startClassifyPreBatch } from '@/api/classifyPre'
import { showConfirm, showPrompt, showAlert } from '@/composables/useDialog'
import { downloadFile } from '@/utils/download'
import { showToast } from '@/utils/toast'
import { dsTitle } from '@/utils/dsDisplay'
import { suggestModelLabels, adoptSuggestedLabels } from '@/api/models'

const newTask = ref({ datasetId: '', version: 'v1' })
const route = useRoute()
const router = useRouter()
const datasets = ref<any[]>([])
const loadingDatasets = ref(false)
const creatingTask = ref(false)
const loadingItems = ref(false)
const savingAnnotation = ref(false)
// 保存请求串行链：早先这里是「有请求在飞就直接 return」，而切图路径会 await 它，
// 结果拿到 false 后照样清空画布，新画的框被静默丢弃 —— 就是「切走再切回来框没了」。
// 现在所有保存请求排成一条链依次执行，调用方 await 到的一定是「自己那次改动已落盘」。
let saveChain: Promise<any> = Promise.resolve()
// 在途保存计数：>0 时按钮保持「保存中」，全部落地才关
let pendingSaves = 0
// 画布内容的修改代数。每次 markDirty +1，保存时带上快照代数：
// 落地时代数没变才能清 dirty（变了说明期间又改过，dirty 必须留着）
let dirtyVersion = 0
const deletingImage = ref(false)
// 右侧面板"⋯ 更多"（全局/批量操作）菜单开关
const moreOpen = ref(false)
// AI 标注模型设置弹窗（多引擎可同时检测）
const showModelCfg = ref(false)
const availableModels = ref<any[]>([])
// 「本库已训模型」引擎的可选版本（后端只返回权重已落盘的模型版本）
const trainedVersions = ref<any[]>([])
const trainedVersionLabel = (v: any) => {
  // 主标识用模型管理页的重命名：version（如 v1）和 model_id 对人毫无辨识度，
  // 多个库都叫 v1 时根本挑不出该用哪个权重。没改过名才退回 version / model_id。
  const name = v.display_name || v.version || v.model_id
  // B-60：下拉只返回本库版本，不再出现跨库项（跨库类别字典不一致会静默 0 框）
  const scope = '本库'
  const task = v.task === 'segment' ? '分割' : v.task === 'detect' ? '检测' : (v.task || '未知')
  const cls = (v.classes && v.classes.length) ? `${v.classes.length}类` : '未知类别'
  // 跨库时补上所属算法库；未归库的模型库名等于自身名字，不重复显示
  const lib = v.library_name && v.library_name !== name ? `｜${v.library_name}` : ''
  return `${scope}｜${name}${lib}｜${task}｜${cls}｜${v.size_mb}MB`
}
const modelCfg = ref<any>({
  detectors: [] as string[],
  detector_weights: 'yolov8s-world.pt',
  trained_model_id: '',
  conf: 0.25,
  iou: 0.4,
  qwen_enabled: false,
  qwen_backend: 'ollama',
  qwen_endpoint: 'http://localhost:11434',
  qwen_model: 'qwen3-vl:4b-instruct',
  qwen_api_key: '',
  qwen_timeout: 90,
  qwen_mock: false,
  qwen_keep_alive: '5m',
  qwen_num_parallel: 1,
  qwen_image_max_side: 1024,
  qwen_verify_enabled: true,
  qwen_audit_draw_boxes: true,
  qwen_audit_enabled: true,
  qwen_audit_batch: false,
  qwen_audit_prompt_template: '',
  // ---- 批次4a：分类审核独立键（契约 §3 全表 13 键；仅分类数据集弹窗读写，检测键零触碰）----
  qwen_classify_enabled: false,
  qwen_classify_prompt_template: '',
  qwen_classify_verify_prompt_template: '',
  qwen_classify_confidence_threshold: 0.75,
  qwen_classify_pause_failure_ratio: 0.1,
  qwen_classify_retention_days: 180,
  qwen_classify_backend: '',
  qwen_classify_endpoint: '',
  qwen_classify_model: '',
  qwen_classify_api_key: '',
  qwen_classify_timeout: null as number | null,
  qwen_classify_mock: false,
  qwen_classify_mock_map_text: '{}',
  // ---- 批次4b：本地预分类的每批次参数（不写入 sam_config，不新增全局键；契约 §9）----
  preModelId: '',
  preTop1Threshold: 0.5,
  preWithTop5: true,
  preSplitTrain: true,
  preSplitVal: false,
  preClasses: [] as string[],
})
// 自动保存（防抖）
const autoSaveTimer = ref<any>(null)
const dirty = ref(false)
// 当前图是否被"人工编辑"过：画布上真正改动标注（pushUndo）才置真，AI 结果自动合入不算；
// 切图时初始值取后端已存的 reviewed，保存时随请求落盘（粘性），供"轮廓质量"筛选挑图
const manualTouched = ref(false)
// 导入 YOLO 标注
const importing = ref(false)
const exporting = ref(false)
const exportingReviewed = ref(false)
// 清除全部标注（AI + 人工）进行中，防止重复触发
const clearingAll = ref(false)
// 清洗审核结论（只丢已处理项）进行中，防止重复触发
const cleaningAudit = ref(false)
// 审核通过（标注页顺手点）：与数据集页同一接口，成功后该包进入灌桶资格
const approvingReview = ref(false)
const taskDatasetMeta = computed(() =>
  (datasets.value || []).find((d: any) => d.dataset_id === taskDatasetId.value) || null)
// 当前任务数据集的任务类型（导入时声明，后端 list/get 统一暴露）：
// detect=水平框（存量默认）/ segment=分割轮廓 / obb=旋转框。
// 工具条按钮显隐、画布画法、保存读法全按它走；读不到一律 detect，存量零感知。
const dsTask = computed<'detect' | 'segment' | 'obb'>(() => {
  const t = String(taskDatasetMeta.value?.task || '').trim().toLowerCase()
  return (t === 'segment' || t === 'obb') ? t : 'detect'
})
const isObbTask = computed(() => dsTask.value === 'obb')
const isSegTask = computed(() => dsTask.value === 'segment')
const approveEligible = computed(() => {
  const d = taskDatasetMeta.value
  if (!d || !taskDatasetId.value) return false
  if (d.review_approved || d.bucket_archived) return false
  if (['sealed', 'training', 'completed', 'failed'].includes(d.stage)) return false
  // 标注页现场判定：每张图都有标注 JSON 才允许审核（与后端校验同口径）
  return counts.value.total > 0 && counts.value.annotated === counts.value.total
})
const approveHintText = computed(() => {
  const d = taskDatasetMeta.value
  if (d?.review_approved) return '✓ 本数据集已审核通过'
  if (counts.value.total > 0 && counts.value.annotated < counts.value.total) {
    return `还有 ${counts.value.total - counts.value.annotated} 张未标注，全部标完才能审核通过`
  }
  return ''
})
const approveHintTitle = computed(() => '审核通过条件：数据集已归属算法库、全部图片完成标注、尚未审核')
const approveCurrentDataset = async () => {
  const dsId = taskDatasetId.value
  if (!dsId || approvingReview.value) return
  const ok = await showConfirm(
    `确认审核通过本数据集（${counts.value.annotated} 张已全部标注）？\n\n` +
    `通过后该包将自动灌入所属算法库的训练桶，桶满即封板（封板后只读）。\n` +
    `封板前如需继续修改，可到数据集页点「撤回」。`)
  if (!ok) return
  approvingReview.value = true
  try {
    await approveDatasetReview(dsId)
    await loadDatasets()  // 刷新徽标状态（按钮变为"已审核通过"）
    showToast('已审核通过 ✓ 该数据集进入灌桶队列，下次刷新数据集页自动灌入训练桶', 'success', 4000)
  } catch (e: any) {
    if (!e?.__toastShown) showToast('审核确认失败: ' + (e.response?.data?.detail || e.message), 'error', 4000)
  } finally {
    approvingReview.value = false
  }
}
// 标注任务持久化 key，用于中途离开页面后返回时恢复
const ANNOTATE_STORE_KEY = 'annotate_task_resume'

const loadDatasets = async () => {
  loadingDatasets.value = true
  try {
    const result = await listDatasets()
    datasets.value = result.datasets || []
  } catch (error: any) {
    console.error('加载数据集失败:', error)
    if (!error?.__toastShown) showToast('加载数据集失败: ' + (error.response?.data?.detail || error.message), 'error', 4000)
  } finally {
    loadingDatasets.value = false
  }
}

// 获取数据集准备状态
const getDatasetStatus = (dataset: any) => {
  if (dataset.status === 'prepared') return '已准备'
  if (dataset.status === 'uploaded') return '已上传'
  return dataset.status || '未知'
}

// 数据集卡片上的任务类型徽标：detect=检测 / segment=分割 / obb=旋转框。
// 后端 list_datasets 已统一暴露 task（存量无值兜底 detect），这里只做归一化和文案映射，
// 避免同一份「detect/segment/obb → 中文」判断在两个页面各写一遍。
const taskOf = (ds: any): 'detect' | 'segment' | 'obb' | 'classify' => {
  const t = String(ds?.task || '').trim().toLowerCase()
  return t === 'segment' || t === 'obb' || t === 'classify' ? t : 'detect'
}
const TASK_BADGE: Record<string, string> = { detect: '目标检测', segment: '实例分割', obb: '旋转框检测', classify: '分类' }
const taskBadgeLabel = (ds: any) => TASK_BADGE[taskOf(ds)]

// 当前建任务表单选中的数据集是不是分类：分类的类别由文件夹名决定，类别输入框禁用
const selectedIsClassify = computed(() => {
  const d = (datasets.value || []).find((x: any) => x.dataset_id === newTask.value.datasetId)
  return String(d?.task || '').trim().toLowerCase() === 'classify'
})

// 标注页只展示"已准备"的数据集（未准备无法创建标注任务）
const preparedDatasets = computed(() => {
  return (datasets.value || []).filter((d: any) => d.status === 'prepared')
})

// 卡片网格分页：已准备的数据集有几十个，一次性铺满会把「新建任务」卡片拉得很长，
// 这里只切分渲染范围，下拉框仍然是全量（下拉自身可滚动，不受分页影响）。
const dsPageSize = ref(10)          // 每页条数，默认 10
const dsPage = ref(1)               // 当前页（1-based）
const DS_PAGE_SIZES = [10, 20, 30, 50]
const dsPageCount = computed(() => Math.max(1, Math.ceil(preparedDatasets.value.length / dsPageSize.value)))
const pagedDatasets = computed(() => {
  const start = (dsPage.value - 1) * dsPageSize.value
  return preparedDatasets.value.slice(start, start + dsPageSize.value)
})
// 某个数据集落在第几页；不在已准备列表里返回 0
const dsPageOf = (id: string) => {
  const i = preparedDatasets.value.findIndex((d: any) => d.dataset_id === id)
  return i < 0 ? 0 : Math.floor(i / dsPageSize.value) + 1
}
// 换页大小、数据集增删都回到第 1 页，避免停在已不存在的页码上
watch(dsPageSize, () => { dsPage.value = 1 })
watch(preparedDatasets, () => { dsPage.value = 1 })

// 切换数据集时自动刷新类别输入框：跟随所选数据集的类别；
// 数据集无类别则清空，避免把上一个数据集的类别误带到新数据集
const syncClassesFromDataset = (dsId: string) => {
  const ds = datasets.value.find(d => d.dataset_id === dsId)
  if (!ds) return
  const dsClasses = Array.isArray(ds.classes) ? ds.classes : []
  classesInput.value = dsClasses.join(', ')
}

// 卡片式选择数据集
const selectDataset = (ds: any) => {
  newTask.value.datasetId = ds.dataset_id
  syncClassesFromDataset(ds.dataset_id)
  const p = dsPageOf(ds.dataset_id)
  if (p > 0) dsPage.value = p
}
// 下拉框选中：下拉是全量的，选中的数据集卡片可能不在当前页，顺带跳到它所在的页
const onDatasetSelectChange = () => {
  const id = newTask.value.datasetId
  syncClassesFromDataset(id)
  const p = dsPageOf(id)
  if (p > 0) dsPage.value = p
}
const classesInput = ref('')  // 默认为空，从数据集自动读取
const classes = ref<string[]>([])
const currentTask = ref<string | null>(null)
const items = ref<any[]>([])
const currentIndex = ref(0)
const currentImage = ref<any>(null)
const currentClass = ref(-1)  // -1 表示"全部标签"，仅控制画布显示哪些类别的框
const drawClass = ref(0)      // 新画框落盘使用的类别索引，与显示过滤无关
const currentBoxes = ref<BBox[]>([])
const selectedBoxIndex = ref(-1)  // 当前选中的标注框索引（点击画布或左侧列表时更新）
const importedCount = ref(0)  // 导入的标注数量
const loadingAnnotation = ref(false)  // 加载标注状态
// 当前图片样本类型（人工可改）：'' 未定 | normal 普通 | hard 困难 | background 空白负样本
const currentSampleType = ref('')
const SAMPLE_TYPES = [
  { value: '', label: '自动' },
  { value: 'normal', label: '普通' },
  { value: 'hard', label: '困难' },
  { value: 'background', label: '空白' },
]
const setSampleType = (t: string) => {
  if (currentSampleType.value === t) return
  currentSampleType.value = t
  if (currentImage.value) currentImage.value.sample_type = t
  if (currentIndex.value >= 0 && items.value[currentIndex.value]) {
    items.value[currentIndex.value].sample_type = t
  }
  markDirty()  // 触发防抖自动保存，无需手动点保存
}

// ===== 新类别主动提醒：任务中有困难/空白样本 → 横幅提示 → 点击才跑 AI 识别 =====
const taskDatasetId = ref('')
const taskModelId = ref('')
const suggestPromptOpen = ref(false)
const suggestPrompted = ref(false)
const suggestDialogOpen = ref(false)
const suggestLoading = ref(false)
const suggestAdopting = ref(false)
const suggestCandidates = ref<any[]>([])
const suggestSelected = ref<any[]>([])
const suggestMsg = ref('')

// 横幅计数：困难/空白样本数（不调用千问，仅统计，提醒用户可能漏检新类别）
const suggestBannerCount = computed(() => {
  return items.value.filter((it: any) => it.sample_type === 'hard' || it.sample_type === 'background').length
})

const openSuggestDialog = async () => {
  suggestDialogOpen.value = true
  suggestCandidates.value = []
  suggestSelected.value = []
  suggestMsg.value = ''
  await runSuggest()
}

const runSuggest = async () => {
  if (!taskModelId.value || !taskDatasetId.value) {
    suggestMsg.value = '该任务未绑定模型，无法识别新类别'
    return
  }
  suggestLoading.value = true
  suggestCandidates.value = []
  suggestSelected.value = []
  suggestMsg.value = ''
  try {
    const res = await suggestModelLabels(taskModelId.value, taskDatasetId.value, 3)
    if (res.ok) {
      suggestCandidates.value = res.candidates || []
      if (suggestCandidates.value.length === 0 && res.message) suggestMsg.value = res.message
    } else {
      suggestMsg.value = res.message || '识别失败'
    }
  } catch (error: any) {
    suggestMsg.value = '识别失败: ' + (error.response?.data?.detail || error.message)
  } finally {
    suggestLoading.value = false
  }
}

const adoptSuggest = async () => {
  if (!taskModelId.value || suggestSelected.value.length === 0) return
  suggestAdopting.value = true
  try {
    const res = await adoptSuggestedLabels(taskModelId.value, suggestSelected.value.map(c => ({
      english_code: c.english_code,
      chinese_name: c.chinese_name,
      chinese_desc: c.chinese_desc
    })))
    const added = res.added || []
    showToast(`已采纳 ${added.length} 个新标签，追加到模型标签字典末尾：${added.join('、') || '（无新增）'}`, 'info', 4000)
    suggestDialogOpen.value = false
  } catch (error: any) {
    if (!error?.__toastShown) showToast('采纳失败: ' + (error.response?.data?.detail || error.message), 'error', 4000)
  } finally {
    suggestAdopting.value = false
  }
}

const canvasRef = ref<HTMLCanvasElement | null>(null)
const ctx = ref<CanvasRenderingContext2D | null>(null)
const img = ref<HTMLImageElement | null>(null)
// 切图时序闸门：图片 onload 之前禁止 redrawCanvas 画框，否则新框会先画在上一张图上。
// loadToken 让快速连点时的过期 onload 直接作废，防止旧图后到覆盖新图。
const imageReady = ref(false)
let imageLoadToken = 0
const isDrawing = ref(false)
const startPos = ref({ x: 0, y: 0 })
const currentPos = ref({ x: 0, y: 0 })

// 画布视图变换（缩放/平移）
const viewScale = ref(1)
const viewOffset = ref({ x: 0, y: 0 })
const isPanning = ref(false)
// 分割标注内部填充的遮盖度：0.18 在暗光图上会把积水本身盖住、看不清轮廓贴不贴合，
// 做成可调（0=只显示描边），选择记在 localStorage 里下次自动恢复
const maskAlpha = ref((() => {
  const v = Number(localStorage.getItem("annotate_mask_alpha"))
  return Number.isFinite(v) && v >= 0 && v <= 0.5 ? v : 0.08
})())
const onMaskAlphaChange = () => {
  localStorage.setItem("annotate_mask_alpha", String(maskAlpha.value))
  redrawCanvas()
}
// ----------------------------------------------------------------------
// 边缘辅助（规范 v1.3 §1.6）：Sobel 梯度叠加层 + 顶点吸附
// 图片加载后离线算一次梯度；叠加层把"水陆过渡带/纹理恢复线"显形，
// 吸附让落点/拖点自动贴到半径内最强边缘（A/B 类边界误差压到 ±2px；C 类可关）
// ----------------------------------------------------------------------
const edgeOverlayOn = ref(localStorage.getItem("annotate_edge_overlay") === "1")
const snapToEdgeOn = ref(localStorage.getItem("annotate_edge_snap") !== "0")  // 默认开
let edgeData: { w: number; h: number; grad: Float32Array } | null = null
let edgeOverlayCanvas: HTMLCanvasElement | null = null
const onEdgeOverlayToggle = () => {
  localStorage.setItem("annotate_edge_overlay", edgeOverlayOn.value ? "1" : "0")
  redrawCanvas()
}
const onSnapToggle = () => {
  localStorage.setItem("annotate_edge_snap", snapToEdgeOn.value ? "1" : "0")
}
// 构建当前图的 Sobel 梯度场与青色边缘叠加层（1080p 约 100-200ms，随图片加载做一次）
const buildEdgeMap = () => {
  edgeData = null
  edgeOverlayCanvas = null
  const im = img.value
  if (!im || !im.width) return
  const w = im.width, h = im.height
  const cv = document.createElement("canvas")
  cv.width = w; cv.height = h
  const c2 = cv.getContext("2d", { willReadFrequently: true })
  if (!c2) return
  c2.drawImage(im, 0, 0)
  let data: ImageData
  try { data = c2.getImageData(0, 0, w, h) } catch { return }  // 跨域污染时静默降级
  const px = data.data
  const gray = new Float32Array(w * h)
  for (let i = 0, j = 0; i < px.length; i += 4, j++) gray[j] = 0.299 * px[i] + 0.587 * px[i + 1] + 0.114 * px[i + 2]
  const grad = new Float32Array(w * h)
  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      const i0 = y * w + x
      const gx = -gray[i0 - w - 1] - 2 * gray[i0 - 1] - gray[i0 + w - 1] + gray[i0 - w + 1] + 2 * gray[i0 + 1] + gray[i0 + w + 1]
      const gy = -gray[i0 - w - 1] - 2 * gray[i0 - w] - gray[i0 - w + 1] + gray[i0 + w - 1] + 2 * gray[i0 + w] + gray[i0 + w + 1]
      grad[i0] = Math.hypot(gx, gy)
    }
  }
  edgeData = { w, h, grad }
  const oc = document.createElement("canvas")
  oc.width = w; oc.height = h
  const octx = oc.getContext("2d")
  if (!octx) return
  const od = octx.createImageData(w, h)
  const thr = 90  // Sobel 幅值阈值：只显形真实边缘，噪声不干扰
  for (let j = 0; j < grad.length; j++) {
    const g = grad[j]
    if (g > thr) {
      od.data[j * 4] = 0
      od.data[j * 4 + 1] = 220
      od.data[j * 4 + 2] = 255
      od.data[j * 4 + 3] = Math.min(255, (g - thr) * 3)
    }
  }
  octx.putImageData(od, 0, 0)
  edgeOverlayCanvas = oc
}
// 吸附：搜索半径内（屏幕 ~8px）最强梯度点；弱于阈值 80 不吸附，避免贴到噪声上
const snapToEdge = (p: { x: number; y: number }): { x: number; y: number } => {
  if (!snapToEdgeOn.value || !edgeData) return p
  const { w, h, grad } = edgeData
  const r = Math.max(2, Math.min(16, Math.round(8 / viewScale.value)))
  const cx = Math.round(p.x), cy = Math.round(p.y)
  let bx = -1, by = -1, best = 80
  const y1 = Math.max(1, cy - r), y2 = Math.min(h - 2, cy + r)
  const x1 = Math.max(1, cx - r), x2 = Math.min(w - 2, cx + r)
  for (let y = y1; y <= y2; y++) {
    for (let x = x1; x <= x2; x++) {
      const g = grad[y * w + x]
      if (g > best) { best = g; bx = x; by = y }
    }
  }
  return bx >= 0 ? { x: bx, y: by } : p
}
const panStart = ref({ x: 0, y: 0 })
const spaceDown = ref(false)

// 交互/编辑状态
const editMode = ref<'idle' | 'draw' | 'move' | 'resize' | 'vertex' | 'obb_corner' | 'obb_rotate'>('idle')
const resizeHandle = ref(-1)  // 控制点索引 0-3 角 / 4-7 边
const moveStartPt = ref<{ x: number; y: number } | null>(null)
const origBox = ref<BBox | null>(null)
// 旋转框编辑状态：被拖的角点下标（0-3）；旋转柄按下时的起始角度
const obbCornerIdx = ref(-1)
const obbRotateStart = ref<{ angle: number; pts: number[][] } | null>(null)
// F-32 拖角交互期实时宽高提示（松手清空）
const obbDragWH = ref<{ x: number; y: number; w: number; h: number } | null>(null)
// 旋转柄位置：顶边中点沿外法线方向外推 24 屏幕像素
const obbRotateHandlePos = (pts: number[][]) => {
  const mx = (pts[0][0] + pts[1][0]) / 2
  const my = (pts[0][1] + pts[1][1]) / 2
  const c = obbCenter(pts)
  let nx = mx - c.x, ny = my - c.y
  const len = Math.hypot(nx, ny) || 1
  const d = 24 / viewScale.value
  return { x: mx + nx / len * d, y: my + ny / len * d, mx, my }
}
// 命中旋转框手柄：0-3=四角点，4=旋转柄，-1=未命中
const hitObbHandle = (idx: number, p: { x: number; y: number }) => {
  const pts = obbOf(currentBoxes.value[idx])
  if (!pts) return -1
  const r = hitRadius()
  for (let i = 0; i < 4; i++) {
    if (Math.abs(p.x - pts[i][0]) <= r && Math.abs(p.y - pts[i][1]) <= r) return i
  }
  const h = obbRotateHandlePos(pts)
  if (Math.abs(p.x - h.x) <= r && Math.abs(p.y - h.y) <= r) return 4
  return -1
}

// ----------------------------------------------------------------------
// 分割轮廓（多边形）交互状态
// ----------------------------------------------------------------------
const polyDrawMode = ref(false)        // 多边形绘制模式（左键逐点，回车/点起点闭合，Esc 取消）
const polyDraft = ref<number[][]>([])  // 正在绘制中的顶点（图像坐标）
const dragVertexIdx = ref(-1)          // 正在拖动的顶点下标；插入模式为 -(边下标+1)
const moveUndoPushed = ref(false)      // 本次平移是否已压撤销快照（真拖动才算改）
const polyMoveHintShown = ref('')      // 平移提示每条图只弹一次，避免刷屏
const suppressCanvasClick = ref(false) // 描轮廓模式下"按下选中"后，跟随的 click 不再改选中态
// 描轮廓模式下的"按下待判定"：按住已有目标时先挂起，移动了 = 改拐点 / 整体平移，没移动 = 选中该目标
const polyPending = ref<{ kind: 'vertex' | 'move'; idx: number; v: number; pt: { x: number; y: number }; sx: number; sy: number } | null>(null)
const hitRadius = () => 9 / viewScale.value

// 取框的轮廓（不足 3 点视为无轮廓 = 普通检测框）
const polyOf = (b: BBox | null | undefined): number[][] | null =>
  (Array.isArray(b?.polygon) && (b!.polygon as number[][]).length >= 3 ? (b!.polygon as number[][]) : null)

// ----------------------------------------------------------------------
// 旋转框（OBB）工具函数：四角点 [[x,y]×4] 与外接矩形同步，obb 与 polygon 互斥
// ----------------------------------------------------------------------
const obbOf = (b: BBox | null | undefined): number[][] | null =>
  (Array.isArray(b?.obb) && (b!.obb as number[][]).length === 4 ? (b!.obb as number[][]) : null)

// 水平矩形 → 0° 旋转框四角点（左上起顺时针）
const rectToObb = (x1: number, y1: number, x2: number, y2: number): number[][] =>
  [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]

// 四角点外接矩形写回 x1..y2（与后端 polygon_to_bbox 同口径）
const syncBBoxFromObb = (b: BBox) => {
  const pts = obbOf(b)
  if (!pts) return
  let x1 = Infinity, y1 = Infinity, x2 = -Infinity, y2 = -Infinity
  pts.forEach(pt => {
    x1 = Math.min(x1, pt[0]); y1 = Math.min(y1, pt[1])
    x2 = Math.max(x2, pt[0]); y2 = Math.max(y2, pt[1])
  })
  b.x1 = x1; b.y1 = y1; b.x2 = x2; b.y2 = y2
}

// 四角点质心（旋转中心）
const obbCenter = (pts: number[][]) => ({
  x: pts.reduce((s, p) => s + p[0], 0) / 4,
  y: pts.reduce((s, p) => s + p[1], 0) / 4,
})

// 旋转框角度（度）：取第 0→1 边与水平方向的夹角，归一化到 [-90, 90)
const obbAngleDeg = (pts: number[][]): number => {
  const dx = pts[1][0] - pts[0][0], dy = pts[1][1] - pts[0][1]
  let a = Math.atan2(dy, dx) * 180 / Math.PI
  while (a >= 90) a -= 180
  while (a < -90) a += 180
  return a
}

// 绕质心旋转四角点（角度制），返回新数组
const rotateObb = (pts: number[][], deg: number): number[][] => {
  const c = obbCenter(pts)
  const rad = deg * Math.PI / 180
  const cos = Math.cos(rad), sin = Math.sin(rad)
  return pts.map(p => {
    const dx = p[0] - c.x, dy = p[1] - c.y
    return [c.x + dx * cos - dy * sin, c.y + dx * sin + dy * cos]
  })
}

// 四角点逐点钳制到图内（与后端 _clamp_boxes_to_image 同口径：钳后零面积丢弃由调用方判）
const clampObbToImage = (pts: number[][]): number[][] => {
  const iw = img.value?.width || 0
  const ih = img.value?.height || 0
  return pts.map(p => [
    iw > 0 ? Math.min(Math.max(p[0], 0), iw) : p[0],
    ih > 0 ? Math.min(Math.max(p[1], 0), ih) : p[1],
  ])
}

// 旋转框面积（鞋带公式）：钳制后判零面积用
const obbArea = (pts: number[][]): number => {
  let s = 0
  for (let i = 0; i < pts.length; i++) {
    const a = pts[i], b = pts[(i + 1) % pts.length]
    s += a[0] * b[1] - b[0] * a[1]
  }
  return Math.abs(s) / 2
}

// F-32 拖角保持矩形（对标 roLabelImg getAdjointPoints，但用向量投影替代 tan(theta) 求交，
// 避免 90° 附近除零/数值爆炸）：锚定被拖角的对角点，沿框自身两条正交轴把鼠标位置投影成
// 新宽高，再由 锚点+两轴 重建四点 → 四点恒为矩形、旋转角不变，拖角只改尺寸。
// 纯函数不碰状态，便于测试注入对照。返回 null = 本步非法（退化/越界），调用方拒绝整步。
const OBB_MIN_SIDE = 2   // 最小边长（图像像素）：拖到宽高趋零时拒绝该步，不产生退化四点
const obbCornerResize = (pts: number[][], idx: number, px: number, py: number, iw: number, ih: number): number[][] | null => {
  const anchor = pts[(idx + 2) % 4]
  // 轴 A = 框的角度基准边（0→1 边）方向：拖角只改宽高、旋转角不变，所以轴向必须取
  // 基准边而不是「锚点连相邻角」的边——存量数据经保存期钳制可能已是非矩形，
  // 若取邻边为轴会把歪斜固化下来；取基准边+其垂线则第一次拖角就把框重建回矩形。
  const eA = [pts[1][0] - pts[0][0], pts[1][1] - pts[0][1]]
  const lA = Math.hypot(eA[0], eA[1])
  if (lA < 1e-9) return null   // 已退化的框不再参与重建
  const uA = [eA[0] / lA, eA[1] / lA]
  const uB = [-uA[1], uA[0]]   // 垂直轴（向量旋转 90°，无 tan/除法，任意角度数值稳定）
  const vx = px - anchor[0], vy = py - anchor[1]
  const w = vx * uA[0] + vy * uA[1]   // 鼠标位移在轴 A 上的投影 = 新边长（带符号，允许拖过锚点翻边）
  const h = vx * uB[0] + vy * uB[1]
  if (Math.abs(w) < OBB_MIN_SIDE || Math.abs(h) < OBB_MIN_SIDE) return null
  const out: number[][] = [[0, 0], [0, 0], [0, 0], [0, 0]]
  out[(idx + 2) % 4] = [anchor[0], anchor[1]]
  out[(idx + 1) % 4] = [anchor[0] + uA[0] * w, anchor[1] + uA[1] * w]
  out[(idx + 3) % 4] = [anchor[0] + uB[0] * h, anchor[1] + uB[1] * h]
  out[idx] = [anchor[0] + uA[0] * w + uB[0] * h, anchor[1] + uA[1] * w + uB[1] * h]
  // 交互期越界拒绝整步（保住矩形；保存期钳制口径在 endDrawing，不动）
  if (iw > 0 && ih > 0 && out.some(q => q[0] < 0 || q[1] < 0 || q[0] > iw || q[1] > ih)) return null
  return out
}

// 有轮廓时矩形必须跟着轮廓走，否则导出会出现"框与分割掩码不符"
const syncBBoxFromPolygon = (b: BBox) => {
  const p = polyOf(b)
  if (!p) return
  let x1 = Infinity, y1 = Infinity, x2 = -Infinity, y2 = -Infinity
  p.forEach(pt => {
    x1 = Math.min(x1, pt[0]); y1 = Math.min(y1, pt[1])
    x2 = Math.max(x2, pt[0]); y2 = Math.max(y2, pt[1])
  })
  b.x1 = x1; b.y1 = y1; b.x2 = x2; b.y2 = y2
}

// polygon → 外接矩形（纯函数，与 syncBBoxFromPolygon/后端 polygon_to_bbox 同口径）。
// F-21b：detect/obb 任务收到「只有 polygon 没有矩形」的历史分割框时，用它现算矩形收下，绝不丢框。
const polygonToBBox = (poly: number[][]) => {
  let x1 = Infinity, y1 = Infinity, x2 = -Infinity, y2 = -Infinity
  poly.forEach(pt => {
    x1 = Math.min(x1, pt[0]); y1 = Math.min(y1, pt[1])
    x2 = Math.max(x2, pt[0]); y2 = Math.max(y2, pt[1])
  })
  return { x1, y1, x2, y2 }
}

// F-21b 任务类型兜底闸门：AI 结果（单图预标注/交互式/点选抠图）里的 polygon 只在分割任务透传。
// detect/obb 任务即使后端（历史数据/跨库已训分割模型）送来 polygon 也一律丢弃、只留矩形；
// 框若只有 polygon 没有矩形（历史分割落盘形态，写盘口会剥掉矩形），由 polygon 现算外接矩形收下。
// polygon-only 且不足 3 点的框无几何可收，返回 null 由调用方过滤。
const gateAiBox = (b: any): { x1: number; y1: number; x2: number; y2: number; polygon?: number[][] } | null => {
  const poly = (Array.isArray(b?.polygon) && b.polygon.length >= 3) ? b.polygon as number[][] : null
  const keepPoly = isSegTask.value && !!poly
  const hasRect = [b?.x1, b?.y1, b?.x2, b?.y2].every(v => typeof v === 'number' && Number.isFinite(v))
  let rect: { x1: number; y1: number; x2: number; y2: number }
  if (hasRect) rect = { x1: b.x1, y1: b.y1, x2: b.x2, y2: b.y2 }
  else if (poly) rect = polygonToBBox(poly)
  else return null
  return keepPoly ? { ...rect, polygon: poly! } : rect
}

// 整体平移（框 + 轮廓一起动）：每次从快照重放，避免 mousemove 累加漂移。
// 位移必须按图边界收敛：光标钳制只约束"当前点"，若从图内往留白拖，
// dx/dy 仍可把整个框推到图外（框宽不变，钳制光标挡不住），故这里再夹一次。
const applyMove = (box: BBox, orig: BBox, dx: number, dy: number) => {
  const iw = img.value?.width || 0
  const ih = img.value?.height || 0
  if (iw > 0) dx = Math.min(Math.max(dx, -orig.x1), iw - orig.x2)
  if (ih > 0) dy = Math.min(Math.max(dy, -orig.y1), ih - orig.y2)
  box.x1 = orig.x1 + dx; box.y1 = orig.y1 + dy
  box.x2 = orig.x2 + dx; box.y2 = orig.y2 + dy
  const op = polyOf(orig), p = polyOf(box)
  if (op && p) {
    for (let i = 0; i < p.length && i < op.length; i++) {
      p[i][0] = op[i][0] + dx
      p[i][1] = op[i][1] + dy
    }
  }
  // 旋转框：四角点随外接矩形一起平移（dx/dy 已按外接矩形钳过，角点必在图内）
  const oo = obbOf(orig), ob = obbOf(box)
  if (oo && ob) {
    for (let i = 0; i < 4; i++) {
      ob[i][0] = oo[i][0] + dx
      ob[i][1] = oo[i][1] + dy
    }
  }
}

// 射线法：点是否落在多边形轮廓内
const pointInPolygon = (p: { x: number; y: number }, poly: number[][]) => {
  let inside = false
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const xi = poly[i][0], yi = poly[i][1]
    const xj = poly[j][0], yj = poly[j][1]
    if ((yi > p.y) !== (yj > p.y) && p.x < ((xj - xi) * (p.y - yi)) / (yj - yi) + xi) inside = !inside
  }
  return inside
}

// 复制一份框（轮廓/旋转框角点必须深拷贝，否则拖动时 origBox 与当前框共享同一数组）
const cloneBox = (b: BBox): BBox => ({
  ...b,
  polygon: polyOf(b)?.map(pt => [pt[0], pt[1]]),
  obb: obbOf(b)?.map(pt => [pt[0], pt[1]]),
})

// 命中选中框的轮廓顶点：返回 ≥0 为顶点下标，-(边下标+2) 为该边中点（点击即插入新顶点），-1 未命中
const hitVertex = (idx: number, p: { x: number; y: number }) => {
  const poly = polyOf(currentBoxes.value[idx])
  if (!poly) return -1
  const r = hitRadius()
  for (let i = 0; i < poly.length; i++) {
    if (Math.abs(p.x - poly[i][0]) <= r && Math.abs(p.y - poly[i][1]) <= r) return i
  }
  for (let i = 0; i < poly.length; i++) {
    const a = poly[i], b = poly[(i + 1) % poly.length]
    const mx = (a[0] + b[0]) / 2, my = (a[1] + b[1]) / 2
    if (Math.abs(p.x - mx) <= r && Math.abs(p.y - my) <= r) return -(i + 2)
  }
  return -1
}

// 描轮廓模式下判断"点是否落在某个分割目标轮廓内部"。
// 只认轮廓内、不认外接矩形，否则两个相邻目标之间的空白会被误判成"要平移"。
const hitPolygonInterior = (p: { x: number; y: number }) => {
  const cur = currentClass.value
  const visible = (b: BBox) => String(cur) === '-1' || b.class_id === Number(cur)
  for (let i = currentBoxes.value.length - 1; i >= 0; i--) {
    const b = currentBoxes.value[i]
    if (!visible(b)) continue
    const poly = polyOf(b)
    if (poly && pointInPolygon(p, poly)) return i
  }
  return -1
}

// 抠图模式：判断"点是否落在某个分割目标上"。
// 有轮廓就只认轮廓内（和外接矩形不同，轮廓外的空白不该算命中），没轮廓才退回外接矩形。
const pointInsideBox = (b: BBox, p: { x: number; y: number }) => {
  const poly = polyOf(b)
  if (poly) return pointInPolygon(p, poly)
  const ob = obbOf(b)
  if (ob) return pointInPolygon(p, ob)
  return p.x >= b.x1 && p.x <= b.x2 && p.y >= b.y1 && p.y <= b.y2
}

// 同一个位置连点（习惯性双击、手抖）不能算成两个目标，否则图上会叠出两个几乎一样的框。
// 两道判断：① 离本目标上一个点太近；② 离最近一个"还在排队/在算的新目标"的点太近。
let cutoutLastNew: { imageId: string; x: number; y: number } | null = null
const cutoutTooClose = (p: { x: number; y: number }) => {
  const r = 12 / viewScale.value
  const last = cutoutPts.value[cutoutPts.value.length - 1]
  if (last && Math.hypot(p.x - last.x, p.y - last.y) <= r) return true
  const curId = currentImage.value ? currentImage.value.image_id : ''
  if (cutoutLastNew && cutoutLastNew.imageId === curId &&
      Math.hypot(p.x - cutoutLastNew.x, p.y - cutoutLastNew.y) <= r) return true
  return cutoutQueue.value.some(j => !j.box && j.imageId === curId &&
    j.pts.some(pt => pt.label === 1 && Math.hypot(p.x - pt.x, p.y - pt.y) <= r))
}

// 抓轮廓顶点：优先选中框，其次图上任意可见分割框（不用先选中就能点住拐点改位置）
// 返回 [框下标, 命中码]，命中码含义同 hitVertex；未命中返回 [-1, -1]
const hitAnyVertex = (p: { x: number; y: number }): [number, number] => {
  const sel = selectedBoxIndex.value
  if (sel >= 0) {
    const v = hitVertex(sel, p)
    if (v !== -1) return [sel, v]
  }
  const cur = currentClass.value
  const visible = (b: BBox) => String(cur) === '-1' || b.class_id === Number(cur)
  for (let i = currentBoxes.value.length - 1; i >= 0; i--) {
    if (i === sel || !visible(currentBoxes.value[i])) continue
    const v = hitVertex(i, p)
    if (v !== -1) return [i, v]
  }
  return [-1, -1]
}

// 进入"顶点微调"：命中边中点时先插一个点再拖，返回是否成功进入
const grabVertex = (idx: number, v: number): boolean => {
  if (idx < 0 || v === -1) return false
  const box = currentBoxes.value[idx]
  const poly = polyOf(box)
  if (!poly) return false
  let vi = v
  pushUndo()
  if (v <= -2) {
    const edge = -v - 2
    const a = poly[edge], b = poly[(edge + 1) % poly.length]
    poly.splice(edge + 1, 0, [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2])
    vi = edge + 1
  }
  selectedBoxIndex.value = idx
  editMode.value = 'vertex'
  dragVertexIdx.value = vi
  redrawCanvas()
  return true
}

// 点是否贴住某个分割框的轮廓边（屏幕上 ~14px 内，且落在外接矩形附近）：
// 返回 [框下标, 边下标, 投影点x, 投影点y]。放大后想微调拐点却没点准时走这条，
// 在投影点插顶点直接拖，而不是落进轮廓内部误触发整体平移。
const hitPolyEdgeNear = (p: { x: number; y: number }): [number, number, number, number] | null => {
  const r = 14 / viewScale.value
  const cur = currentClass.value
  const visible = (b: BBox) => String(cur) === '-1' || b.class_id === Number(cur)
  for (let i = currentBoxes.value.length - 1; i >= 0; i--) {
    const b = currentBoxes.value[i]
    if (!visible(b)) continue
    const poly = polyOf(b)
    if (!poly) continue
    if (p.x < b.x1 - r || p.x > b.x2 + r || p.y < b.y1 - r || p.y > b.y2 + r) continue
    let best = -1, bd = r, bpx = 0, bpy = 0
    for (let e = 0; e < poly.length; e++) {
      const a = poly[e], q = poly[(e + 1) % poly.length]
      const dx = q[0] - a[0], dy = q[1] - a[1]
      const len2 = dx * dx + dy * dy
      let t = len2 ? ((p.x - a[0]) * dx + (p.y - a[1]) * dy) / len2 : 0
      t = Math.max(0, Math.min(1, t))
      const px = a[0] + t * dx, py = a[1] + t * dy
      const d = Math.hypot(p.x - px, p.y - py)
      if (d <= bd) { bd = d; best = e; bpx = px; bpy = py }
    }
    if (best >= 0) return [i, best, bpx, bpy]
  }
  return null
}

// 在轮廓边投影点插入新顶点并立即进入拖动；投影点已贴近端点则直接抓端点（避免叠点）
const grabEdgeVertex = (idx: number, edge: number, px: number, py: number): boolean => {
  const box = currentBoxes.value[idx]
  const poly = polyOf(box)
  if (!poly) return false
  const a = poly[edge], q = poly[(edge + 1) % poly.length]
  const near = 3 / viewScale.value
  if (Math.hypot(px - a[0], py - a[1]) <= near) return grabVertex(idx, edge)
  if (Math.hypot(px - q[0], py - q[1]) <= near) return grabVertex(idx, (edge + 1) % poly.length)
  pushUndo()
  const sp = snapToEdge({ x: px, y: py })   // 插点也吸附到最强边缘
  poly.splice(edge + 1, 0, [sp.x, sp.y])
  selectedBoxIndex.value = idx
  editMode.value = 'vertex'
  dragVertexIdx.value = edge + 1
  redrawCanvas()
  return true
}

// 进入"整体平移"：框和轮廓一起动（撤销快照等真正拖动起来再压，避免单击就变脏）
const grabMove = (idx: number, p: { x: number; y: number }) => {
  if (idx < 0) return
  selectedBoxIndex.value = idx
  editMode.value = 'move'
  moveStartPt.value = p
  origBox.value = cloneBox(currentBoxes.value[idx])
  moveUndoPushed.value = false
  redrawCanvas()
}

// 结束绘制：顶点数合法则收为一个分割框，否则丢弃
const finishPolygonDraft = () => {
  if (polyDraft.value.length >= 3) {
    let cls = Number(drawClass.value)
    if (Number.isNaN(cls) || cls < 0) cls = 0
    if (classes.value.length && cls >= classes.value.length) cls = classes.value.length - 1
    const poly = polyDraft.value.map(pt => [pt[0], pt[1]])
    const box: BBox = { class_id: cls, x1: 0, y1: 0, x2: 0, y2: 0, polygon: poly, source: 'manual' }
    syncBBoxFromPolygon(box)
    pushUndo()
    currentBoxes.value.push(box)
    selectedBoxIndex.value = currentBoxes.value.length - 1
  }
  polyDraft.value = []
  persistPointDraft()
  redrawCanvas()
}

const cancelPolygonDraft = () => {
  polyDraft.value = []
  polyPending.value = null
  persistPointDraft()
  redrawCanvas()
}

// 描轮廓：落一个顶点。点回起点（≥3 点）用全部点闭合；点更早的顶点 = 把最后一条边
// 收拢到该点，用 [该点..最新点] 这段闭合（沿边界描回来的自然语义），区域点数须 >5。
const addDraftPoint = (p: { x: number; y: number }) => {
  selectedBoxIndex.value = -1
  const d = polyDraft.value
  let hitIdx = -1
  // 排除最后一个点：快速双击时第二下会命中刚落的点，那不是闭合意图（闭合请点起点/更早的顶点）
  for (let i = 0; i < d.length - 1; i++) {
    if (Math.abs(p.x - d[i][0]) <= hitRadius() && Math.abs(p.y - d[i][1]) <= hitRadius()) { hitIdx = i; break }
  }
  if (hitIdx === 0 && d.length >= 3) {
    finishPolygonDraft()
    return
  }
  if (hitIdx > 0) {
    const seg = d.slice(hitIdx)   // 该点之后的所有点（含最新点）
    if (seg.length > 5) {
      polyDraft.value = seg
      finishPolygonDraft()
    } else {
      showToast(`从该点到最新点只有 ${seg.length} 个点（需大于 5）；请点更靠前的顶点或点回起点闭合`, 'info')
    }
    return
  }
  const sp = snapToEdge(p)   // 顶点吸附：新落点贴到半径内最强边缘
  polyDraft.value = [...d, [sp.x, sp.y]]
  persistPointDraft()
  redrawCanvas()
}

// 启用/退出多边形绘制模式（与交互式标注互斥，两者都要用鼠标框选）
const togglePolyDrawMode = () => {
  // 任务类型闸门：检测/旋转框数据集不该出轮廓（按钮已隐藏，这里挡住快捷键与残留调用）
  if (!isSegTask.value) {
    showToast('当前数据集是「' + (isObbTask.value ? '旋转框' : '检测') + '」任务，不支持描轮廓；如需分割请在导入时选「分割」', 'info')
    return
  }
  polyDrawMode.value = !polyDrawMode.value
  polyPending.value = null
  if (!polyDrawMode.value) cancelPolygonDraft()
  if (polyDrawMode.value) {
    interactiveMode.value = false
    interactiveRegion.value = null
    selectedBoxIndex.value = -1
    exitCutoutMode()
  }
  redrawCanvas()
}

// 删除选中框的某个顶点（少于 3 点则该框退回普通检测框，由调用方判断）
const removeVertex = (idx: number, vIdx: number) => {
  const box = currentBoxes.value[idx]
  const poly = polyOf(box)
  if (!box || !poly || vIdx < 0 || vIdx >= poly.length) return
  pushUndo()
  poly.splice(vIdx, 1)
  if (poly.length >= 3) {
    syncBBoxFromPolygon(box)
  } else {
    delete box.polygon   // 点不够了 → 退回矩形框
  }
  redrawCanvas()
}

// 撤销/重做
const undoStack = ref<BBox[][]>([])
const redoStack = ref<BBox[][]>([])

// 类别颜色（渲染时自动分配）
const classColors = ref<string[]>([])

// SAM 大模型预标注状态
const aiLabeling = ref(false)
const aiAbortCtrl = ref<AbortController | null>(null)
const aiConf = ref(0.25)
const aiIou = ref(0.4)
// 交互式标注状态（框选局部区域 + 文本提示，避免全图盲扫误标）
const interactiveMode = ref(false)
const interactiveBusy = ref(false)
const interactiveRegion = ref<{ x1: number; y1: number; x2: number; y2: number } | null>(null)
// 点选抠图（智能抠图）：快捷键 G 进入，点哪儿抠哪儿，一次点击直接落一个分割标注
const cutoutMode = ref(false)
// 当前目标累积的提示点（同一目标可连点微调）+ 这些点已经落成了哪个框
const cutoutPts = ref<{ x: number; y: number; label: number }[]>([])
const cutoutBox = ref<BBox | null>(null)
// 后端回传的"这些点是否连成一片"结论：1=全部相连（一个闭合区域），<1=有断开（自动拆框）
const cutoutCoverage = ref(1)
// 目标的会话编号：每换一次目标 / 切一次图 +1。
// 结果回来时只有编号还对得上的才允许认领"当前目标"，否则会把用户后来的点击带偏。
const cutoutSid = ref(0)
// 抠图队列：点一下就把任务丢进队列，后台按顺序一个一个算（CPU 一次只能算一张，
// 串行才不会互相拖慢）。每个任务记着自己属于哪张图，结果只往那张图上落 ——
// 这样"这张点完切下一张接着点"才不会把 A 图的轮廓掉进 B 图（脏标签）。
type CutoutJob = {
  taskId: string
  imageId: string
  classId: number
  pts: { x: number; y: number; label: number }[]
  box: BBox | null      // 非空 = 给这个已落地的目标补点微调；空 = 新目标
  sid: number
  exitSeq: number       // 提交时的"退出抠图模式"计数，回来时对不上就作废
}
const cutoutQueue = ref<CutoutJob[]>([])
const cutoutRunning = ref(false)
// 退出抠图模式的次数：任务提交时记下的值和当前值不一致 = 中途用户已退出 → 结果作废
let cutoutExitSeq = 0
// 离页标记：队列清空 + 在途结果不再落地，免得往已卸载的画布上写
let cutoutGone = false
// 本次会话累计抠好了几个（提示条上给用户个准数，方便"一起检验"时核对有没有漏）
const cutoutDone = ref(0)
// 有任务在算或在排 = 忙（提示条转圈用）
const cutoutBusy = computed(() => cutoutRunning.value || cutoutQueue.value.length > 0)
// 右键拖拽=区域擦除：按下时命中的分割目标 + 拖出的矩形（松开即把那块从轮廓里挖掉）
const cutoutErase = ref<{ box: BBox | null; x1: number; y1: number; x2: number; y2: number } | null>(null)
const currentImageHasAi = ref(false)  // 当前图片是否由 AI 生成了标注框（用于保存时标记 AI 来源）
const imageAudit = ref<any>(null)     // 当前图千问 L2 审核结果 {ok,box_reviews,missed_targets,stats}
const auditing = ref(false)           // 审核请求中
// 问题图片检索（任务级）：列出带审核异议的图片，点击直达
const auditIssues = ref<any[]>([])
const auditIssuesOpen = ref(false)
const loadingIssueList = ref(false)
const samConfig = ref<any>({ detector_weights: 'yolov8s-world.pt', conf: 0.15 })
// ---- 工具条上的 AI 形态开关：轮廓（多边形/分割）还是方框（四边形/检测）----
const samSaving = ref(false)
const DETECTOR_LABELS: Record<string, string> = {
  grounding_dino: 'GroundingDINO',
  yolo_world: 'YOLO-World',
  qwen_vl: '千问VL',
}
// 后端未显式关闭时按默认（开启轮廓）处理，避免配置里没有这个键时显示反了
const samOn = computed(() => samConfig.value?.sam_enabled !== false)
const batchSamOn = computed(() => samConfig.value?.batch_sam_enabled === true)
const detectorLabel = computed(() => {
  const cfg = samConfig.value || {}
  const list: string[] = (cfg.detectors && cfg.detectors.length)
    ? cfg.detectors
    : ((cfg.detector && cfg.detector !== 'none') ? [cfg.detector] : [])
  if (!list.length) return '未选择'
  return list.map((d) => DETECTOR_LABELS[d] || d).join(' + ')
})
// 只提交单个字段，保存后立即回读，无需重启后端
const setSamEnabled = async (v: boolean) => {
  if (samSaving.value || samOn.value === v) return
  samSaving.value = true
  try {
    await updateSamConfig({ sam_enabled: v })
    samConfig.value = await getSamConfig()
    showToast(v ? '已切换为「轮廓·分割」：AI 预标注会沿边缘描轮廓' : '已切换为「方框·检测」：AI 预标注只出方框', 'success')
  } catch (e: any) {
    showToast('切换失败: ' + (e.response?.data?.detail || e.message), 'error')
  } finally {
    samSaving.value = false
  }
}
// 弹窗里的两个勾与工具条开关共用同一份数据（samConfig），杜绝"弹窗保存把工具条开关打回去"
const samEnabledModel = computed({
  get: () => samOn.value,
  set: (v: boolean) => { samConfig.value.sam_enabled = !!v },
})
const batchSamModel = computed({
  get: () => batchSamOn.value,
  set: (v: boolean) => { samConfig.value.batch_sam_enabled = !!v },
})
// 形态开关联动画布绘制方式：切到「轮廓·分割」= 自动进入逐点描轮廓（和 CVAT 切换工具一致）
watch(samOn, (on) => {
  if (!img.value) return // 还没打开图片时不预设，避免一进页面就被锁成描轮廓
  if (!isSegTask.value) return // 非分割任务：全局 SAM 开关变化不该把画布锁进描轮廓
  polyDrawMode.value = on
  if (on) {
    interactiveMode.value = false
    interactiveRegion.value = null
    selectedBoxIndex.value = -1
    exitCutoutMode()
    showToast('已进入「描轮廓」绘制：图上左键逐个点顶点，回车或点回起点闭合成一个分割标注', 'info')
  } else {
    cancelPolygonDraft()
    showToast('已退出描轮廓：可以直接在图上拖框绘制', 'info')
  }
  redrawCanvas()
})
// 换任务（换数据集）时，分割专属的绘制模式必须复位：
// 上一个分割任务留在描轮廓/抠图态，切到检测/旋转框任务后左键仍被逐点占用，
// 按钮又已隐藏，用户会以为画布坏了。轮廓质量筛选同理要退回「全部」。
watch(dsTask, (t) => {
  if (t === 'segment') return
  if (polyDrawMode.value || cutoutMode.value || polyDraft.value.length) {
    polyDrawMode.value = false
    polyPending.value = null
    cancelPolygonDraft()
    exitCutoutMode()
    redrawCanvas()
  }
  if (String(imageFilter.value).startsWith('poly_')) imageFilter.value = 'all'
})
const batchId = ref<string | null>(null)
const batchProgress = ref<any>(null)
const batchTimer = ref<any>(null)

// 常见中文类别 → 英文提示词映射，用于提升 YOLO-World 对中文类别的识别率
const CLASS_EN_MAP: Record<string, string> = {
  '人': 'person', '行人': 'person', '人体': 'person',
  '车': 'car', '汽车': 'car', '轿车': 'car', '小汽车': 'car',
  '卡车': 'truck', '货车': 'truck', '公交车': 'bus', '大巴': 'bus',
  '自行车': 'bicycle', '摩托车': 'motorcycle', '电动车': 'motorcycle',
  '狗': 'dog', '猫': 'cat', '马': 'horse', '牛': 'cow', '羊': 'sheep',
  '猪': 'pig', '鸟': 'bird', '飞机': 'airplane', '轮船': 'boat', '船': 'boat',
  '火车': 'train', '瓶子': 'bottle', '杯子': 'cup', '碗': 'bowl',
  '椅子': 'chair', '桌子': 'table', '餐桌': 'dining table', '沙发': 'sofa',
  '床': 'bed', '电视': 'tv', '显示器': 'tv monitor', '电脑': 'laptop',
  '键盘': 'keyboard', '鼠标': 'mouse', '手机': 'cell phone', '手机架': 'cell phone',
  '遥控器': 'remote', '书': 'book', '钟': 'clock', '花瓶': 'vase',
  '剪刀': 'scissors', '香蕉': 'banana', '苹果': 'apple', '橙子': 'orange',
  '胡萝卜': 'carrot', '披萨': 'pizza', '蛋糕': 'cake', '面包': 'bread',
  '安全帽': 'helmet', '头盔': 'helmet', '帽子': 'hat',
  '背心': 'vest', '手套': 'glove', '口罩': 'mask',
  '消防栓': 'fire hydrant', '斑马线': 'zebra crossing', '交通灯': 'traffic light',
  '红绿灯': 'traffic light', '停靠牌': 'stop sign', '停车标志': 'stop sign',
  '限速牌': 'speed limit sign', '路标': 'traffic sign', '指示牌': 'signboard',
  '树木': 'tree', '树': 'tree', '花': 'flower', '草': 'grass',
  '建筑': 'building', '楼房': 'building', '房子': 'house', '烟囱': 'chimney',
  '路灯': 'street light', '电线杆': 'pole', '电线': 'wire',
  '摄像头': 'camera', '监控': 'cctv camera',
  '箱子': 'box', '纸箱': 'cardboard box', '包裹': 'package', '包裹箱': 'package',
  '垃圾桶': 'trash can', '垃圾箱': 'trash can', '饮料瓶': 'bottle',
  '雨伞': 'umbrella', '球': 'sports ball', '棒球棒': 'baseball bat',
  '网球拍': 'tennis racket', '滑雪板': 'skis', '滑板': 'skateboard',
  '冲浪板': 'surfboard', '风筝': 'kite', '棒球手套': 'baseball glove',
  '方向盘': 'steering wheel', '轮胎': 'tire', '车轮': 'wheel',
  '停车场': 'parking meter', '水杯': 'cup', '水壶': 'kettle',
  '书包': 'backpack', '行李箱': 'suitcase', '手提包': 'handbag',
  '领带': 'tie', '围巾': 'scarf', '外套': 'coat', '裤子': 'pants',
  '裙子': 'skirt', '鞋': 'shoe', '衬衫': 'shirt', '短裤': 'shorts',
  '袜子': 'socks', '蝴蝶结': 'tie', '领结': 'tie',
  '火车头': 'train', '地铁': 'train',
  '车牌': 'license plate', '车门': 'car door', '车窗': 'car window',
  '运动员': 'person', '工人': 'person',
  '油桶': 'bucket', '桶': 'bucket', '灭火器': 'fire extinguisher',
}

// 将类别列表转换为与 classes 一一对应的英文提示词（用于 YOLO-World 文本检测）
const buildPrompts = (classesList: string[]): string[] => {
  return classesList.map(c => CLASS_EN_MAP[c] || c)
}

const batchRunning = computed(() =>
  !!batchProgress.value && ['running', 'pending'].includes(batchProgress.value.status)
)
const batchPercent = computed(() => {
  if (!batchProgress.value || !batchProgress.value.total) return 0
  return Math.round((batchProgress.value.done / batchProgress.value.total) * 100)
})

// ===== 批量 L2 审核（审已有标注，结论写回每图 JSON，双维度分类供人工二审）=====
const auditBatchId = ref<string | null>(null)
const auditBatchProgress = ref<any>(null)
const auditBatchTimer = ref<any>(null)
// 本地「已收尾」闸门：用户点过停止、或已判定批次结束后置 true。
// 为什么不能只看后端 status：stop_batch 只置 bt.cancelled=True，不改 status，
// 要等当前 chunk（concurrency*4，默认 64 张）全部 gather 完才转 cancelled；
// 停止请求失败/超时时后端更是完全不知情。只靠 status 判 running，
// 按钮就会一直转（真机 2026-11-18：取消后按钮转了很久）。
const auditBatchSettled = ref(false)
const auditStopping = ref(false)
const auditBatchRunning = computed(() =>
  !auditBatchSettled.value
  && !!auditBatchProgress.value
  && ['running', 'pending'].includes(auditBatchProgress.value.status)
)
// 轮询「代号」：每次启动/恢复/收尾都 +1。在飞的请求回来时代号对不上就整段丢弃，
// 否则停止后那次已在途的进度响应会把 running 写回来，按钮又开始转。
let auditPollToken = 0
const clearAuditBatchTimer = () => {
  if (auditBatchTimer.value) {
    clearTimeout(auditBatchTimer.value)
    auditBatchTimer.value = null
  }
}
// 统一收尾：清定时器 + 作废在飞轮询 + 清 id/进度 + 落盘。
// 停止、完成、取消、出错、404、切页停用全部走这里，避免各分支漏清一样东西。
const settleAuditBatch = () => {
  auditPollToken += 1
  clearAuditBatchTimer()
  auditBatchSettled.value = true
  auditBatchId.value = null
  auditBatchProgress.value = null
  saveAnnotateState()
}
const auditBatchPercent = computed(() => {
  if (!auditBatchProgress.value || !auditBatchProgress.value.total) return 0
  return Math.round((auditBatchProgress.value.done / auditBatchProgress.value.total) * 100)
})
// 「全军覆没」早期预警：已处理 20 张以上，成功数为 0，且失败数已占已处理数的一半以上。
// 排除「大量无框图」的正常情形（那种情况 skipped_no_box 会很高而 errors 为 0）。
// 目的是让模型名配错这类问题在几十秒内暴露，而不是等上万张跑完才发现。
const auditAllFailing = computed(() => {
  const p = auditBatchProgress.value
  if (!p || p.status !== 'running') return false
  const a = p.audit
  if (!a || (a.checked || 0) > 0) return false
  const done = p.done || 0
  const errs = (a.errors || 0) + (p.failed_images || 0)
  return done >= 20 && errs >= Math.max(10, Math.floor(done * 0.5))
})

// ===== M3 重复图扫描（MD5+dHash 感知哈希，独立于千问批量审核）=====
const dupScanId = ref<string | null>(null)
const dupScanProgress = ref<any>(null)
const dupScanTimer = ref<any>(null)
const dupScanRunning = computed(() =>
  !!dupScanProgress.value && ['running', 'pending'].includes(dupScanProgress.value.status)
)
const dupScanPercent = computed(() => {
  if (!dupScanProgress.value || !dupScanProgress.value.total) return 0
  return Math.round((dupScanProgress.value.done / dupScanProgress.value.total) * 100)
})
const DUP_PHASE_LABELS: Record<string, string> = { hash: '算哈希', cluster: '聚类', writeback: '写回' }
const dupPhaseLabel = computed(() => DUP_PHASE_LABELS[dupScanProgress.value?.phase] || '进行中')

// 审核分类归集（双维度：问题类型 / 建议动作）
const auditClassifyData = ref<any>(null)
const auditClassifyOpen = ref(false)
const auditClassifyTab = ref<'type' | 'action'>('type')
// 图片列表联动：image_id → 该图的 primary_type（只归最严重一类），用于徽标 + 筛选
const auditTypeByImage = ref<Record<string, string>>({})
// image_id → 重复组编号（来自 classify 明细里的 duplicate.group_id），用于「审核·重复图片」筛选按组相邻排列
const dupGroupByImage = ref<Record<string, string>>({})
const AUDIT_TYPE_SHORT: Record<string, string> = {
  label_error: '标错', missing: '漏标', duplicate: '重复',
  merged: '粘连', imprecise: '不精准', compliance: '合规', clean: '通过'
}
const AUDIT_TYPE_LABELS: Record<string, string> = {
  label_error: '标签错误', missing: '漏标', duplicate: '重复图片',
  merged: '粘连', imprecise: '框不精准', compliance: '合规风险', clean: '无问题'
}
const AUDIT_ACTION_LABELS: Record<string, string> = {
  relabel: '建议重标', delete: '建议删除', split: '建议拆分',
  add: '建议补标', adjust: '建议修正', review_only: '仅复核'
}
// 按当前维度把 buckets 字典转成有序数组（后端 dict 已按严重度顺序排列）
const classifyBucketsArr = computed(() => {
  const d = auditClassifyData.value
  if (!d) return []
  const isType = auditClassifyTab.value === 'type'
  const buckets = isType ? d.buckets_by_type : d.buckets_by_action
  const labels = isType ? AUDIT_TYPE_LABELS : AUDIT_ACTION_LABELS
  return Object.keys(buckets).map((k) => ({
    key: k,
    label: labels[k] || k,
    items: buckets[k] || []
  }))
})
// 列表项悬浮提示：把该图全部问题明细拼成多行文本
const classifyItemTip = (s: any) => {
  const parts: string[] = []
  for (const det of (s.details || [])) {
    if (det.type === 'missing') {
      parts.push(`漏标(${classes.value[det.class_id] ?? det.class_id})` + (det.reason ? '：' + det.reason : ''))
    } else {
      const t = AUDIT_TYPE_LABELS[det.type] || det.type
      parts.push(t + (det.reason ? '：' + det.reason : ''))
    }
  }
  return parts.join('\n') || '无问题'
}

// ===== 图片列表分类过滤（级联下拉菜单） =====
// poly_* 三档按"轮廓质量"分：修过（人工复核）/ 待修（AI 歪稿）/ 还没轮廓，方便挑图精修
// 审核结果 7 类筛选：按最严重一类归集，与后端 classify 的 buckets_by_type 同源
// （duplicate 由 M3 重复图扫描写入 audit_meta.duplicate，与批量审核共用这套筛选）
type AuditFilterKey = 'audit_label_error' | 'audit_missing' | 'audit_duplicate' | 'audit_merged' | 'audit_imprecise' | 'audit_compliance' | 'audit_clean'
type FilterKey = 'all' | 'annotated' | 'ai' | 'manual' | 'unannotated' | 'poly_refined' | 'poly_draft' | 'poly_none' | AuditFilterKey
const AUDIT_FILTER_KEYS: AuditFilterKey[] = ['audit_label_error', 'audit_missing', 'audit_duplicate', 'audit_merged', 'audit_imprecise', 'audit_compliance', 'audit_clean']
const auditTypeOfFilter = (k: AuditFilterKey) => k.slice(6)  // 去掉 'audit_' 前缀
const imageFilter = ref<FilterKey>('all')
const filterOpen = ref(false)
const counts = computed<Record<string, number>>(() => {
  const total = items.value.length
  const annotated = items.value.filter(i => i.annotated).length
  const ai = items.value.filter(i => i.ai_annotated).length
  const manual = items.value.filter(i => i.annotated && !i.ai_annotated).length
  const unannotated = items.value.filter(i => !i.annotated).length
  const poly_refined = items.value.filter(i => i.has_polygon && i.reviewed).length
  const poly_draft = items.value.filter(i => i.has_polygon && !i.reviewed).length
  const poly_none = items.value.filter(i => !i.has_polygon).length
  const reviewed = items.value.filter(i => i.reviewed).length
  const auditCounts: Record<string, number> = {}
  for (const k of AUDIT_FILTER_KEYS) auditCounts[k] = 0
  for (const i of items.value) {
    const t = auditTypeByImage.value[i.image_id]
    if (t) {
      const k = 'audit_' + t
      if (k in auditCounts) auditCounts[k]++
    }
  }
  return { total, annotated, ai, manual, unannotated, poly_refined, poly_draft, poly_none, reviewed, ...auditCounts }
})
const filterLabels: Record<string, string> = {
  all: '全部',
  annotated: '已标注',
  ai: 'AI标注',
  manual: '人工标注',
  unannotated: '未标注',
  poly_refined: '轮廓·已修过',
  poly_draft: '轮廓·待修正',
  poly_none: '轮廓·还没有',
  audit_label_error: '审核·标签错误',
  audit_missing: '审核·漏标',
  audit_duplicate: '审核·重复图片',
  audit_merged: '审核·粘连',
  audit_imprecise: '审核·框不精准',
  audit_compliance: '审核·合规风险',
  audit_clean: '审核·无问题',
}
const currentFilterLabel = computed(() => {
  const label = filterLabels[imageFilter.value] || '全部'
  const count = counts.value[imageFilter.value === 'all' ? 'total' : imageFilter.value]
  return `${label}（${count}）`
})
const setFilter = (val: FilterKey) => {
  imageFilter.value = val
  filterOpen.value = false
  // 换筛选=用户主动重建队列，之前的「刚标注仍留在未标注队列」钉住项一并失效
  pinnedUnannotated.value = new Set()
}

// 「未标注」队列钉住项：标完一张后 row.annotated 会变 true，
// 若立刻从未标注列表移除，用户就没法在当前队列里上一张/下一张连续标了。
// 这里把本次会话里在「未标注」筛选下标过的图钉住，直到用户主动换筛选或刷新列表。
// 只影响列表呈现，counts.unannotated 仍按真实状态递减，不伪造统计。
const pinnedUnannotated = ref<Set<string>>(new Set())
const pinnedUnannotatedCount = computed(() => {
  if (imageFilter.value !== 'unannotated') return 0
  let n = 0
  for (const it of items.value) {
    if (it.annotated && pinnedUnannotated.value.has(it.image_id)) n += 1
  }
  return n
})
// 从 classify 结果一次性构建两张映射表：
//  - image_id → primary_type（徽标/筛选计数）
//  - image_id → 重复组 group_id（duplicate 明细里带，供重复图片按组相邻排列）
// 明细里每条 duplicate 都带 group_id 与 similar_image_id；一张图可能有多条，任取其一即可。
const applyAuditClassify = (res: any) => {
  auditClassifyData.value = res
  const typeMap: Record<string, string> = {}
  const groupMap: Record<string, string> = {}
  for (const [type, arr] of Object.entries(res?.buckets_by_type || {})) {
    for (const s of (arr as any[]) || []) {
      if (!s?.image_id) continue
      typeMap[s.image_id] = type
      // 从全量明细收集组号：一张图可能同时有多个问题，duplicate 明细未必在 duplicate 桶里
      const det = (s.details || []).find((x: any) => x?.type === 'duplicate' && x.group_id)
      if (det?.group_id) groupMap[s.image_id] = det.group_id
    }
  }
  auditTypeByImage.value = typeMap
  dupGroupByImage.value = groupMap
}

// 重复图片按「相似组」相邻排列：同一 group_id 的图挨在一起，组内按 image_id 升序
// （代表图最小、排最前），组间按各组代表图升序；没有组号的图保持原有相对顺序、排末尾。
// group_id 来自 classify 明细，需刷新审核分类后才有；没数据时返回原顺序，不报错。
const sortByDupGroup = (list: any[]) => {
  const groupOf = dupGroupByImage.value
  if (!groupOf || !Object.keys(groupOf).length) return list
  const members: Record<string, string[]> = {}   // group_id -> 组内 image_id 升序
  const gidOf = new Map<string, string>()        // image_id -> group_id
  for (const it of list) {
    const id = String(it.image_id)
    const gid = groupOf[id]
    if (!gid) continue
    gidOf.set(id, gid)
    ;(members[gid] = members[gid] || []).push(id)
  }
  for (const ids of Object.values(members)) ids.sort()
  const cmp = (a: string, b: string) => (a < b ? -1 : a > b ? 1 : 0)
  // 组间顺序按各组代表图（最小 image_id）升序，稳定可复现
  const order = Object.keys(members).sort((x, y) => cmp(members[x][0], members[y][0]))
  const rank = new Map(order.map((g, i) => [g, i]))
  return list.slice().sort((a, b) => {
    const ia = String(a.image_id), ib = String(b.image_id)
    const ga = gidOf.get(ia), gb = gidOf.get(ib)
    if (!ga && !gb) return 0            // 都无组：保持相对顺序
    if (!ga) return 1                   // 无组的排末尾
    if (!gb) return -1
    if (ga !== gb) return rank.get(ga)! - rank.get(gb)!
    return cmp(ia, ib)                  // 同组：代表图在前
  })
}
const filteredItems = computed(() => {
  const f = imageFilter.value
  if (f.startsWith('audit_')) {
    const t = auditTypeOfFilter(f as AuditFilterKey)
    const matched = items.value.filter(i => auditTypeByImage.value[i.image_id] === t)
    // 重复图片：按重复组相邻排列，方便一组一组核对（其余类型保持原顺序）
    return t === 'duplicate' ? sortByDupGroup(matched) : matched
  }
  switch (f) {
    case 'annotated': return items.value.filter(i => i.annotated)
    case 'ai': return items.value.filter(i => i.ai_annotated)
    case 'manual': return items.value.filter(i => i.annotated && !i.ai_annotated)
    case 'unannotated': return items.value.filter(i => !i.annotated || pinnedUnannotated.value.has(i.image_id))
    case 'poly_refined': return items.value.filter(i => i.has_polygon && i.reviewed)
    case 'poly_draft': return items.value.filter(i => i.has_polygon && !i.reviewed)
    case 'poly_none': return items.value.filter(i => !i.has_polygon)
    default: return items.value
  }
})
// 点击过滤后的图片，定位到原始 items 索引
const selectImageByItem = (item: any) => {
  const idx = items.value.findIndex(i => i.image_id === item.image_id)
  if (idx >= 0) selectImage(idx)
}

// ===== 列表真正呈现的集合：类别过滤 ∩ 文件名搜索 =====
// 之前列表按 filteredItems 渲染，而标题计数、上一张/下一张都走全量 items，
// 三者口径不一致：筛完只剩 120 张，标题仍写 787，翻图还会翻到列表里找不到的图上。
// 现在统一以 visibleItems 为唯一口径（列表、计数、翻页、窗口都用它）。
const imageQuery = ref('')
const visibleItems = computed(() => {
  const base = filteredItems.value
  const q = imageQuery.value.trim().toLowerCase()
  if (!q) return base
  return base.filter(i => String(i.image_id || '').toLowerCase().includes(q))
})
// 当前图在可见集合里的位置；-1 表示这张被筛选/搜索条件挡掉了
const visibleIdx = computed(() => {
  const id = currentImage.value?.image_id
  if (!id) return -1
  return visibleItems.value.findIndex(i => i.image_id === id)
})
const canPrev = computed(() => visibleIdx.value > 0)
const canNext = computed(() => visibleIdx.value >= 0 && visibleIdx.value < visibleItems.value.length - 1)

// 窗口化渲染：只把当前图附近的一段条目放进 DOM（千张级的任务里
// 全量渲染会让滚动和切换都变钝），窗口跟着当前图滑动，
// 列表更长时由滚动到边缘触发平移。
const LIST_WINDOW = 80
const clampIdx = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(v, hi))
// 手动浏览产生的平移偏移：选图或改筛选/搜索条件后归零，重新回到跟随当前图
const browseOffset = ref(0)
const windowStart = computed(() => {
  const n = visibleItems.value.length
  if (n <= LIST_WINDOW) return 0
  const anchor = visibleIdx.value >= 0 ? visibleIdx.value - Math.floor(LIST_WINDOW / 2) : 0
  // H-2r：先把 anchor 收敛成「以当前图为中心」的合法基础位，再叠加浏览偏移整体收敛。
  // 原实现 anchor 未先收敛，当前图在列表头部（anchor=-40）时首次触底的 +40 偏移
  // 被下限 0 吞掉，表现为「滚到底没反应，须第二次滚动才平移」（批次 H 验收实测发现）。
  const base = clampIdx(anchor, 0, n - LIST_WINDOW)
  return clampIdx(base + browseOffset.value, 0, n - LIST_WINDOW)
})
const windowEnd = computed(() => Math.min(windowStart.value + LIST_WINDOW, visibleItems.value.length))
const windowedItems = computed(() => visibleItems.value.slice(windowStart.value, windowEnd.value))
const hasEarlier = computed(() => windowStart.value > 0)
const hasLater = computed(() => windowEnd.value < visibleItems.value.length)
// 滚到列表边缘时把窗口平移一段，取代原来的「更早/更晚」按钮
const LIST_SHIFT = 40          // 每次平移条数
const isShifting = ref(false)
const shiftWindow = async (delta: number) => {
  if (isShifting.value) return
  const el = imageListRef.value
  if (!el) return
  isShifting.value = true
  // 锚定：取当前视口顶部第一个可见项
  const listRect = el.getBoundingClientRect()
  let anchor: HTMLElement | null = null
  const kids = el.querySelectorAll<HTMLElement>('.image-item[data-img]')
  for (const k of Array.from(kids)) {
    if (k.getBoundingClientRect().bottom > listRect.top + 1) { anchor = k; break }
  }
  const anchorId = anchor?.dataset.img || ''
  const beforeTop = anchor ? anchor.getBoundingClientRect().top : 0
  browseOffset.value += delta
  await nextTick()
  if (anchorId) {
    const again = el.querySelector<HTMLElement>(`.image-item[data-img="${anchorId}"]`)
    if (again) {
      const afterTop = again.getBoundingClientRect().top
      el.scrollTop += (afterTop - beforeTop)   // 视觉位置保持不跳
    }
  }
  isShifting.value = false
}
const onListScroll = () => {
  const el = imageListRef.value
  if (!el || isShifting.value) return
  const NEAR = 8
  if (el.scrollTop <= NEAR && hasEarlier.value) shiftWindow(-LIST_SHIFT)
  else if (el.scrollHeight - el.scrollTop - el.clientHeight <= NEAR && hasLater.value) shiftWindow(LIST_SHIFT)
}

// 双击「图片列表 (N)」计数：输入序号直接跳到那一张
const jumpToIndex = async () => {
  const n = visibleItems.value.length
  if (!n) return
  const input = await showPrompt(`跳转到第几张？（1 ~ ${n}）`, String(visibleIdx.value + 1), '跳转图片')
  if (input == null) return
  const p = parseInt(String(input).trim(), 10)
  if (!Number.isFinite(p) || p < 1 || p > n) { showAlert(`请输入 1 ~ ${n} 之间的整数`); return }
  selectImageByItem(visibleItems.value[p - 1])   // 复用：会触发 selectImage → watch(currentImage) 重置 browseOffset 并把窗口对准
}

const imageListRef = ref<HTMLElement | null>(null)
// block:'nearest' 只在当前项真看不见时才动，避免每次切图列表都跳到顶上
const scrollActiveIntoView = async () => {
  await nextTick()
  imageListRef.value?.querySelector('.image-item.active')?.scrollIntoView({ block: 'nearest' })
}
// 换筛选/搜索条件后当前图可能被挡掉：自动落到结果里的第一张，
// 否则画布显示的图在列表里找不到，翻页也会因为没有游标而彻底卡住。
watch([imageFilter, imageQuery], () => {
  browseOffset.value = 0
  const list = visibleItems.value
  if (list.length && visibleIdx.value < 0) selectImageByItem(list[0])
  else scrollActiveIntoView() // 当前图仍在结果里时，窗口重锚了也要把它滚回视野
})
// 切图后把当前项滚进视野
watch(currentImage, () => {
  browseOffset.value = 0
  scrollActiveIntoView()
})

const createTask = async () => {
  if (!newTask.value.datasetId) {
    showToast('请选择数据集', 'info', 4000)
    return
  }
  
  // 检查数据集是否已准备
  const selectedDataset = datasets.value.find(ds => ds.dataset_id === newTask.value.datasetId)
  if (selectedDataset && selectedDataset.status === 'uploaded') {
    showToast('数据集尚未准备（prepare）。请先在数据集上传页面执行"准备"操作后再创建标注任务。', 'info', 4000)
    return
  }
  
  // 类别优先级：数据集类别文件能读到则以后端读取为准（真实类别名）；
  // 读不到（如尚未标注过的新数据集）时用输入框填写的类别兜底，避免标注任务无类别导致"请先设置类别"
  const rawClasses = (classesInput.value || '').trim()
  // 兼容中英文逗号分隔（", " / "， "混用均可）
  // 分类数据集的类别由文件夹名决定，手输没有意义：一律不传（后端会以目录为准）
  const inputClasses = selectedIsClassify.value ? undefined : (rawClasses
    ? rawClasses.split(/[,，]/).map((s: string) => s.trim()).filter(Boolean)
    : undefined)
  
  creatingTask.value = true
  try {
    const result = await createAnnotationTask(newTask.value.datasetId, newTask.value.version, inputClasses)
    currentTask.value = result.task_id
    
    // 使用返回的类别（从数据集类别文件读取，覆盖输入框内容）
    if (result.classes && result.classes.length > 0) {
      classes.value = result.classes
      classesInput.value = result.classes.join(', ')
    }
    
    // 显示导入信息
    if (result.imported_annotations > 0) {
      importedCount.value = result.imported_annotations
      showToast(`任务创建成功！\n共 ${result.total_images} 张图片\n已导入 ${result.imported_annotations} 个已有标注`, 'info', 4000)
    }
    
    await loadTaskItems()
    saveAnnotateState()
  } catch (error: any) {
    if (!error?.__toastShown) showToast('创建任务失败: ' + (error.response?.data?.detail || error.message), 'error', 4000)
  } finally {
    creatingTask.value = false
  }
}

const loadTaskItems = async () => {
  if (!currentTask.value) return
  // 重新拉列表=队列重建（用户刷新 / 审核台回传 / 换任务），钉住项失效
  pinnedUnannotated.value = new Set()

  loadingItems.value = true
  try {
    const result = await getTaskItems(currentTask.value)
    taskDatasetId.value = result.dataset_id || ''
    // 分类任务：先按磁盘真值校正快照里的过期路径，再落 items。
    // 若先赋 items 再校正，Vue 会先用旧路径渲染一帧 → 必然 404。
    const rawItems = result.items || []
    items.value = rawItems.some((it: any) => !!it?.class_name)
      ? await clsHealClassifyItems(result.dataset_id || '', rawItems)
      : rawItems
    taskModelId.value = result.model_id || ''
    // 每次进入任务重置：存在困难/空白样本时弹一次提醒（「知道了」仅本次会话生效）
    suggestPrompted.value = false
    nextTick(() => {
      if (suggestBannerCount.value > 0 && !suggestPrompted.value) {
        suggestPromptOpen.value = true
        suggestPrompted.value = true
      }
    })
    
    // 更新类别（如果后端返回了）
    if (result.classes && result.classes.length > 0) {
      classes.value = result.classes
      if (!classesInput.value) {
        classesInput.value = result.classes.join(', ')
      }
    }
    
    // 记录导入的标注数量
    if (result.imported_annotations) {
      importedCount.value = result.imported_annotations
    }
    
    if (items.value.length > 0) {
      selectImage(0)
    }
    // 异步拉审核分类（约 2s），不阻塞列表渲染；完成后徽标与筛选自动出现
    refreshAuditClassify()
  } catch (error: any) {
    if (!error?.__toastShown) showToast('加载失败: ' + (error.response?.data?.detail || error.message), 'error', 4000)
  } finally {
    loadingItems.value = false
  }
}

// 持久化当前标注任务，便于中途离开页面后返回继续标注
const saveAnnotateState = () => {
  try {
    localStorage.setItem(ANNOTATE_STORE_KEY, JSON.stringify({
      taskId: currentTask.value,
      imageId: currentImage.value?.image_id || null,
      index: currentIndex.value,
      batchId: batchId.value,  // 恢复批量预标注轮询
      auditBatchId: auditBatchId.value,  // 恢复批量审核轮询
      dupScanId: dupScanId.value,  // 恢复重复图扫描轮询
    }))
  } catch (e) {
    console.error('保存标注状态失败:', e)
  }
}

// 清空持久化的标注任务（任务删除或完成后）
const clearAnnotateState = () => {
  try {
    localStorage.removeItem(ANNOTATE_STORE_KEY)
  } catch (e) {
    console.error('清空标注状态失败:', e)
  }
}

// ------------------------------------------------------------------
// 未闭合的点位草稿（描轮廓顶点 / 抠图会话点）单独持久化：
// 页面刷新、浏览器崩溃、误关标签页后回来，点了一半的区域还能接着连。
// 每落一个点就同步写一次 localStorage（不依赖 watch/卸载事件，刷新瞬间也不丢）；
// 闭合、取消、切图时清掉 —— 草稿是"这一张图、这一次未完成的描点"，不该跨图复活。
// ------------------------------------------------------------------
const POINT_DRAFT_KEY = 'annotate_point_draft'
const POINT_DRAFT_TTL_MS = 7 * 24 * 3600 * 1000   // 超过 7 天的残留草稿直接作废
// 刷新恢复后、用户还没按 G 进抠图模式前，抠图点位暂存这里（toggleCutoutMode 时接上）
let pendingCutoutPts: { x: number; y: number; label: number }[] | null = null

const persistPointDraft = () => {
  try {
    const poly = polyDraft.value
    const cutout = cutoutPts.value.length ? cutoutPts.value : (pendingCutoutPts || [])
    if (!poly.length && !cutout.length) { localStorage.removeItem(POINT_DRAFT_KEY); return }
    localStorage.setItem(POINT_DRAFT_KEY, JSON.stringify({
      taskId: currentTask.value,
      imageId: currentImage.value?.image_id || null,
      poly: poly.map(pt => [pt[0], pt[1]]),
      cutout: cutout.map(p => ({ x: p.x, y: p.y, label: p.label })),
      ts: Date.now(),
    }))
  } catch (e) {
    console.error('保存点位草稿失败:', e)
  }
}

// 读取指定任务+图片的未完成草稿；对不上号或过期一律视为没有
const peekPointDraft = (taskId: string, imageId: string) => {
  try {
    const raw = localStorage.getItem(POINT_DRAFT_KEY)
    if (!raw) return null
    const d = JSON.parse(raw)
    if (!d || d.taskId !== taskId || d.imageId !== imageId) return null
    if (!d.ts || Date.now() - d.ts > POINT_DRAFT_TTL_MS) { localStorage.removeItem(POINT_DRAFT_KEY); return null }
    return d
  } catch {
    return null
  }
}

// 把恢复出来的草稿接回会话：轮廓草稿直接进描轮廓模式；抠图点位等按 G 时再接上
const applyPointDraft = (draft: any) => {
  const poly: number[][] = Array.isArray(draft.poly) ? draft.poly : []
  const cutout: { x: number; y: number; label: number }[] = Array.isArray(draft.cutout) ? draft.cutout : []
  // F-21b：非分割任务不得把画布锁进描轮廓模式（与 watch(samOn)/loadSamConfigAndModels 同口径）；
  // 残留的轮廓草稿不恢复，落到下面抠图点位分支或由 persistPointDraft 清掉
  if (isSegTask.value && poly.length >= 2) {
    polyDrawMode.value = true
    polyDraft.value = poly
    showToast(`已恢复上次未闭合的轮廓草稿（${poly.length} 个顶点）：继续描点，点回起点或回车闭合`, 'info', 8000)
  } else if (cutout.length) {
    pendingCutoutPts = cutout
    showToast(`已恢复上次未完成的抠图点位（${cutout.length} 个点）：按 G 进入抠图模式即可接着点`, 'info', 8000)
  }
  redrawCanvas()
  persistPointDraft()
}

// 恢复上次未完成的标注任务
const restoreAnnotateState = async () => {
  // URL 直达（?dataset_id=xxx）优先，跳过本地恢复，避免旧任务覆盖直达任务
  if (new URLSearchParams(window.location.search).has('dataset_id')) return
  let saved: any = null
  try {
    const raw = localStorage.getItem(ANNOTATE_STORE_KEY)
    if (raw) saved = JSON.parse(raw)
  } catch (e) {
    return
  }
  if (!saved?.taskId) return
  // 优先恢复批量预标注轮询：不因下面的任务/图片加载失败而中断（批量任务在后端后台仍在运行）
  if (saved.batchId) {
    batchId.value = saved.batchId
    batchProgress.value = { status: 'running', total: 1, done: 0, boxes_written: 0, current_image: '' }
    pollBatch()
  }
  // 同样恢复批量审核轮询（audit_ 前缀的独立 batch_id，复用 /sam/batch/{id}）
  if (saved.auditBatchId) {
    clearAuditBatchTimer()
    auditPollToken += 1
    auditBatchSettled.value = false
    auditStopping.value = false
    auditBatchId.value = saved.auditBatchId
    auditBatchProgress.value = { status: 'running', total: 1, done: 0, current_image: '' }
    pollAuditBatch()
  }
  // 恢复重复图扫描轮询（dup_ 前缀的独立 batch_id，走 /sam/duplicates/scan/*）
  if (saved.dupScanId) {
    dupScanId.value = saved.dupScanId
    dupScanProgress.value = { status: 'running', total: 1, done: 0, phase: 'hash' }
    pollDupScan()
  }
  currentTask.value = saved.taskId
  if (!currentTask.value) return
  try {
    const result = await getTaskItems(currentTask.value)
    // 刷新恢复必须和 loadTaskItems 一样回填数据集 id：
    // taskDatasetMeta / dsTask 全靠它取，漏了之后刷新页面（URL 参数已被 replace 清掉）
    // 会把分割/OBB 数据集退回 detect，轮廓筛选和旋转框工具条凭空消失。
    taskDatasetId.value = result.dataset_id || ''
    const rawItems = result.items || []
    items.value = rawItems.some((it: any) => !!it?.class_name)
      ? await clsHealClassifyItems(result.dataset_id || '', rawItems)
      : rawItems
    taskModelId.value = result.model_id || ''
    if (result.classes && result.classes.length > 0) {
      classes.value = result.classes
      classesInput.value = result.classes.join(', ')
    }
    if (result.imported_annotations) {
      importedCount.value = result.imported_annotations
    }
    if (items.value.length > 0) {
      const targetIdx = (saved.index && saved.index < items.value.length) ? saved.index : 0
      // 必须在 selectImage 之前读草稿：selectImage 会清会话状态并同步删除本地草稿记录
      const draft = peekPointDraft(saved.taskId, items.value[targetIdx]?.image_id || '')
      await selectImage(targetIdx)
      // 刷新/崩溃恢复：上一张图点了一半还没闭合的轮廓草稿 / 抠图点位接回来
      if (draft) applyPointDraft(draft)
    }
  } catch (e: any) {
    // 任务已不存在或加载失败：清空本地恢复记录，避免每次刷新都重复失败而清空图片列表
    currentTask.value = null
    items.value = []
    clearAnnotateState()
    if (!e?.__toastShown) showToast('恢复标注任务失败，已清空记录，请重新创建任务: ' + (e.response?.data?.detail || e.message), 'error', 4000)
  }
}

const selectImage = async (index: number) => {
  // 若有未保存改动，先立即保存再切换（避免切图丢弃 1.5s 防抖窗口内的修改）
  if (dirty.value) {
    clearTimeout(autoSaveTimer.value)
    await persistAnnotation(true)
  }
  currentIndex.value = index
  currentImage.value = items.value[index]
  currentBoxes.value = []
  selectedBoxIndex.value = -1
  currentImageHasAi.value = false
  imageAudit.value = null  // 切图清空上一张的审核结果
  currentSampleType.value = ''  // 切换图片重置样本类型（已有标注时由 loadExistingAnnotation 回填）
  // 切换图片：取消上一张的待保存状态（未保存的改动在离页时统一处理）
  dirty.value = false
  clearTimeout(autoSaveTimer.value)
  // 切换图片时重置编辑/撤销状态与视图
  editMode.value = 'idle'
  isDrawing.value = false
  isPanning.value = false
  moveStartPt.value = null
  origBox.value = null
  resizeHandle.value = -1
  polyDraft.value = []      // 未闭合的轮廓草稿不能跨图残留
  polyPending.value = null
  clearCutoutSession()      // 抠图的提示点同样不能跨图残留（模式本身保留，方便连抠）
  dragVertexIdx.value = -1
  undoStack.value = []
  redoStack.value = []
  // 人工编辑标记先清零，已有标注的图由 loadExistingAnnotation 回读后端 reviewed
  manualTouched.value = false

  await nextTick()

  // 图片与标注并行取，但图片必须先落下 imageReady=false 闸门再发标注请求：
  // 标注先回时只写数据，redrawCanvas 被闸门挡住；图片 onload 的 fitView 会用已到的框重绘。
  // 两个请求并行，切图总时长从「图片 + 标注」降到 max(图片, 标注)，不会因防框先出现而变慢。
  const imagePromise = loadImageToCanvas()
  const annotationPromise = (currentImage.value.annotated && currentTask.value)
    ? loadExistingAnnotation()
    : Promise.resolve()
  await Promise.all([imagePromise, annotationPromise])

  saveAnnotateState()
}

// 加载已有标注
const loadExistingAnnotation = async () => {
  if (!currentTask.value || !currentImage.value) return
  // 记下这次是为哪张图发的请求：快速连翻时响应会乱序回来，
  // 不校验就会把上一张的框画到当前图上（表现为「框变了/框没了」）
  const imageId = currentImage.value.image_id
  const taskId = currentTask.value
  loadingAnnotation.value = true
  try {
    const result = await getImageAnnotation(taskId, imageId)
    // 期间用户已经切到别的图：这份结果直接丢弃
    if (currentImage.value?.image_id !== imageId) return
    if (result) {
      currentSampleType.value = result.sample_type || ''
      // 回读"人工复核过"标记：之前修过的图再打开仍算已修，不会被筛回"待修正"
      manualTouched.value = !!result.reviewed
      // 无条件赋值：图确实是「无框」状态时也要显式清空，
      // 不能只在有框时才写（否则上一次的框会残留在画布上）
      // F-21b：加载链路同样过任务类型闸门——批量预标注/历史分割落盘（polygon-only）由后端写盘、
      // 前端切图回读时经此渲染；detect/obb 不得把 polygon 当分割收下，polygon-only 现算外接矩形。
      // 分割任务轮廓照常回填（顶点可微调）；obb/audit/confidence/source 原样保留。
      currentBoxes.value = (result.boxes || [])
        .map((box: any) => {
          const g = gateAiBox(box)
          if (!g) return null
          return {
            class_id: box.class_id,
            ...g,
            // 旋转框四角点同理：不回填就只剩外接矩形，角度信息丢失（保存是整体覆盖写）
            ...(box.obb && box.obb.length === 4 ? { obb: box.obb as number[][] } : {}),
            // 这三个字段必须原样带回：保存是「整体覆盖写」，不回填就等于
            // 一改框就把大模型审核结论（audit）、置信度、来源全清掉，
            // 该图也会从「问题图」队列里静默消失。
            ...(box.confidence != null ? { confidence: box.confidence } : {}),
            ...(box.source ? { source: box.source } : {}),
            ...(box.audit ? { audit: box.audit } : {})
          }
        })
        .filter((x: any) => x !== null)
      // 图级审核摘要还原：批量审核把 missed_targets / scan_summary / stats 落进
      // 每图 JSON 的 audit_meta（无框图走旁路），以前加载只读 boxes，导致刷新后
      // 框上的审核徽标还在（box.audit），「AI 审核」汇总面板和漏标蓝虚线却整个消失。
      // 后端落盘结构没有 ok 标志，这里补上；且只在确有审核内容时才挂面板，
      // 避免 M3 重复扫描只写 audit_meta.duplicate 的图显示一排全 0 的假统计。
      const auditMeta: any = result.audit_meta
      const ast: any = auditMeta?.stats || {}
      const hasAudit = !!auditMeta && (
        (auditMeta.missed_targets || []).length > 0 ||
        !!auditMeta.scan_summary ||
        ['keep', 'modify', 'reject', 'split', 'missed'].some((k) => (ast[k] || 0) > 0)
      )
      imageAudit.value = hasAudit
        ? { ...auditMeta, ok: true, box_reviews: auditMeta.box_reviews || [] }
        : null
      // 服务端态整体替换了画布：此前的撤销历史描述的是「另一份数据」，必须作废。
      // 不作废的后果（实测）：批量审核停止/完成会异步重载当前图，用户接着拖一下框再按
      // Ctrl+Z，第一次看着正常，第二次就跳回重载前的旧坐标——框凭空变样/移位，
      // 而且这份旧坐标还会被自动保存写回后端，把审核刚写的数据覆盖掉。
      // 切图路径（selectImage）本来就会清栈，这里补齐「同一张图被重载」这条路径。
      undoStack.value = []
      redoStack.value = []
      // 选中下标指向的是旧数组里的框，重载后必须解除，否则拖动会改到别的框上
      selectedBoxIndex.value = -1
      editMode.value = 'idle'
      moveStartPt.value = null
      origBox.value = null
      dragVertexIdx.value = -1
      // 以服务端为准重新拉画布，避免"框坐标在但看不见"
      redrawCanvas()
    }
  } catch (error: any) {
    console.error('加载标注失败:', error)
    // 以前这里只打 console：请求超时/失败时画布是空的，用户会以为标注丢了，
    // 随手再画一遍就把服务端数据覆盖成半个框。必须让用户看见。
    if (!error?.__toastShown) {
      showToast('加载该图标注失败，画布可能不完整，请刷新后再修改: '
        + (error.response?.data?.detail || error.message), 'error', 6000)
    }
  } finally {
    loadingAnnotation.value = false
  }
}

const loadImageToCanvas = (): Promise<void> => {
  return new Promise<void>((resolve) => {
    if (!currentImage.value || !canvasRef.value) {
      resolve()
      return
    }
    const token = ++imageLoadToken
    const wantedId = currentImage.value.image_id
    // 切图第一帧先清屏：旧图旧框不能留在新图加载的空窗里
    imageReady.value = false

    // 切图先清掉上一张的边缘数据：onload 前若有重绘（fitView/标注刷新），旧图叠加层会"残留"到新图上
    edgeData = null
    edgeOverlayCanvas = null

    const canvas = canvasRef.value
    ctx.value = canvas.getContext('2d')
    ctx.value?.clearRect(0, 0, canvas.width, canvas.height)

    // 处理图片路径
    // 后端返回的路径应该是相对于 DATA_DIR 的（例如：datasets/ds_xxx/images/xxx.jpg）
    // 静态文件服务挂载在 /static，目录是 backend/data
    // 所以需要：/static/datasets/...
    let imagePath = currentImage.value.image_path
    // 统一转换为正斜杠
    imagePath = imagePath.replace(/\\/g, '/')
    // 去掉可能的 backend/data/ 或 data/ 前缀（兼容旧格式）
    imagePath = imagePath.replace(/^(backend\/)?data\//, '')
    // 确保路径不以 / 开头（因为会加上 /prod-api/static/ 前缀）
    imagePath = imagePath.replace(/^\//, '')
    // 静态文件路径统一走 /prod-api/static 通道（经 nginx 重写到后端 /static，兼容外网隧道/反代）
    const imageUrl = '/prod-api/static/' + imagePath

    const next = new Image()
    next.crossOrigin = 'anonymous'

    next.onload = () => {
      // 快速连点切图时，后到的旧图直接作废，不能覆盖当前选中图
      if (token !== imageLoadToken || currentImage.value?.image_id !== wantedId) {
        resolve()
        return
      }
      img.value = next
      canvas.width = next.width
      canvas.height = next.height
      imageReady.value = true

      // 边缘辅助：离线构建 Sobel 梯度场与叠加层（异步不阻塞首帧）
      setTimeout(buildEdgeMap, 0)

      // 新图片加载后重置视图并居中（fitView 内部会 redrawCanvas，此时画的是新图）
      fitView()
      resolve()
    }

    next.onerror = (error) => {
      if (token !== imageLoadToken) {
        resolve()
        return
      }
      console.error('Image load error:', {
        url: imageUrl,
        originalPath: currentImage.value?.image_path,
        error
      })
      imageReady.value = false
      const errorMsg = `图片加载失败\n路径: ${imageUrl}\n\n请检查：\n1. 后端服务是否运行\n2. 静态文件服务是否正常\n3. 图片文件是否存在`
      showToast(errorMsg, 'error', 5000)
      resolve()
    }

    next.src = imageUrl
  })
}

// 画布尺寸 = 容器尺寸，图片居中显示，四周有留白；留白区也能按下/松手，
// 换算出来的图片坐标会是负数或超出图宽高。以前不钳制 → 一个拖出边界的框
// 会让整张图保存被后端拒绝（实测 4032×3024 的图出现 y2=3571.6），
// 其它几十个框一起存不上。这里在坐标入口就钳到图内，从源头不产生越界框。
const screenToImg = (e: MouseEvent) => {
  const rect = canvasRef.value!.getBoundingClientRect()
  const iw = img.value?.width || 0
  const ih = img.value?.height || 0
  let x = (e.clientX - rect.left - viewOffset.value.x) / viewScale.value
  let y = (e.clientY - rect.top - viewOffset.value.y) / viewScale.value
  if (iw > 0) x = Math.min(Math.max(x, 0), iw)
  if (ih > 0) y = Math.min(Math.max(y, 0), ih)
  return { x, y }
}

const getContainerSize = () => {
  const el = canvasRef.value?.parentElement
  return el ? { w: el.clientWidth, h: el.clientHeight } : { w: 800, h: 600 }
}

// 视图适应窗口（图片居中显示）
const fitView = () => {
  if (!img.value || !canvasRef.value) return
  const { w, h } = getContainerSize()
  canvasRef.value.width = Math.max(w, 1)
  canvasRef.value.height = Math.max(h, 1)
  if (!img.value.width) return
  const s = Math.min(w / img.value.width, h / img.value.height)
  viewScale.value = s
  viewOffset.value = {
    x: Math.max((w - img.value.width * s) / 2, 0),
    y: Math.max((h - img.value.height * s) / 2, 0)
  }
  redrawCanvas()
}

const zoomBy = (factor: number) => {
  if (!img.value || !canvasRef.value) return
  const { w, h } = getContainerSize()
  const cx = w / 2
  const cy = h / 2
  const ns = Math.min(Math.max(viewScale.value * factor, 0.05), 20)
  viewOffset.value = {
    x: cx - (cx - viewOffset.value.x) * (ns / viewScale.value),
    y: cy - (cy - viewOffset.value.y) * (ns / viewScale.value)
  }
  viewScale.value = ns
  redrawCanvas()
}

// 滚轮缩放（以鼠标为中心）
const onWheel = (e: WheelEvent) => {
  e.preventDefault()
  if (!img.value || !canvasRef.value) return
  const rect = canvasRef.value.getBoundingClientRect()
  const mx = e.clientX - rect.left
  const my = e.clientY - rect.top
  const factor = e.deltaY < 0 ? 1.15 : 1 / 1.15
  const ns = Math.min(Math.max(viewScale.value * factor, 0.05), 20)
  viewOffset.value = {
    x: mx - (mx - viewOffset.value.x) * (ns / viewScale.value),
    y: my - (my - viewOffset.value.y) * (ns / viewScale.value)
  }
  viewScale.value = ns
  redrawCanvas()
}

const onCanvasLeave = () => {
  // 挂起的"按下待判定"移出画布后可能再也等不到 mouseup，直接取消，避免残留
  polyPending.value = null
  cutoutErase.value = null   // 右键擦除拖到画布外收不到 mouseup，移出即取消
  if (isDrawing.value) {
    isDrawing.value = false
    editMode.value = 'idle'
  }
  // 顶点拖动中途移出画布：不收尾会卡在 vertex 态，鼠标一动就乱改轮廓
  if (editMode.value === 'vertex') {
    const box = currentBoxes.value[selectedBoxIndex.value]
    if (box) syncBBoxFromPolygon(box)
    editMode.value = 'idle'
    dragVertexIdx.value = -1
  }
  isPanning.value = false
}

// 命中点 p 是否在某个可见框内（从后往前，后画的在上层）
// 分割框按轮廓判定：外接矩形会盖住紧挨着的相邻目标，只看矩形极易误选错框
const hitBox = (p: { x: number; y: number }) => {
  const cur = currentClass.value
  const visible = (b: BBox) => String(cur) === '-1' || b.class_id === Number(cur)
  // 第一轮：精确命中（分割框=点在轮廓内，旋转框=点在四角形内，检测框=点在矩形内）
  for (let i = currentBoxes.value.length - 1; i >= 0; i--) {
    const b = currentBoxes.value[i]
    if (!visible(b)) continue
    const poly = polyOf(b)
    if (poly) {
      if (pointInPolygon(p, poly)) return i
      continue
    }
    const ob = obbOf(b)
    if (ob) {
      if (pointInPolygon(p, ob)) return i
      continue
    }
    if (p.x >= b.x1 && p.x <= b.x2 && p.y >= b.y1 && p.y <= b.y2) {
      return i
    }
  }
  // 第二轮：兜底按外接矩形命中，保证分割框在小图上依然可点选/拖动
  for (let i = currentBoxes.value.length - 1; i >= 0; i--) {
    const b = currentBoxes.value[i]
    if (!visible(b)) continue
    if (p.x >= b.x1 && p.x <= b.x2 && p.y >= b.y1 && p.y <= b.y2) return i
  }
  return -1
}

// 命中选中框的控制点（0-3 角，4-7 边中点），未命中返回 -1
const hitHandle = (idx: number, p: { x: number; y: number }) => {
  const b = currentBoxes.value[idx]
  // 分割框不允许拖角缩放：矩形是由轮廓反推出来的，单独改矩形会让框与轮廓对不上
  if (!b || polyOf(b)) return -1
  // 旋转框走专用手柄（四角+旋转柄），不走八向矩形手柄
  if (obbOf(b)) return -1
  const hw = 10 / viewScale.value
  const pts = [
    { x: b.x1, y: b.y1 }, { x: (b.x1 + b.x2) / 2, y: b.y1 }, { x: b.x2, y: b.y1 },
    { x: b.x2, y: (b.y1 + b.y2) / 2 }, { x: b.x2, y: b.y2 }, { x: (b.x1 + b.x2) / 2, y: b.y2 },
    { x: b.x1, y: b.y2 }, { x: b.x1, y: (b.y1 + b.y2) / 2 }
  ]
  for (let i = 0; i < 8; i++) {
    if (Math.abs(p.x - pts[i].x) <= hw && Math.abs(p.y - pts[i].y) <= hw) return i
  }
  return -1
}

// 根据控制点缩放选中框
const applyResize = (p: { x: number; y: number }) => {
  const b = origBox.value
  const idx = selectedBoxIndex.value
  if (!b || idx < 0) return
  const h = resizeHandle.value
  let x1 = b.x1, y1 = b.y1, x2 = b.x2, y2 = b.y2
  if (h === 0 || h === 6 || h === 7) x1 = p.x
  if (h === 2 || h === 4 || h === 3) x2 = p.x
  if (h === 0 || h === 1 || h === 2) y1 = p.y
  if (h === 4 || h === 5 || h === 6) y2 = p.y
  if (x1 > x2) [x1, x2] = [x2, x1]
  if (y1 > y2) [y1, y2] = [y2, y1]
  const box = currentBoxes.value[idx]
  if (box) { box.x1 = x1; box.y1 = y1; box.x2 = x2; box.y2 = y2 }
}

// 画框/移动/缩放交互入口
const startDrawing = (e: MouseEvent) => {
  if (!canvasRef.value || !img.value) return
  suppressCanvasClick.value = false
  // 按住空格 + 左键 = 平移
  if (spaceDown.value) {
    isPanning.value = true
    panStart.value = { x: e.clientX, y: e.clientY }
    return
  }
  const p = screenToImg(e)
  // 抠图模式：左键点目标 → 丢进队列后台算，点完立刻可以点下一个，不用干等
  if (cutoutMode.value) {
    // 右键按下：先记下"擦除候选"（命中带轮廓的目标才有效），拖出距离够就在松手时挖掉那块；
    // 只点不拖 = 老行为（补一个"抠多了"的负点），判定都放到 endDrawing
    if (e.button === 2) {
      const hit = hitBox(p)
      const box = hit >= 0 ? currentBoxes.value[hit] : null
      cutoutErase.value = {
        box: box && polyOf(box) ? box : null,
        x1: p.x, y1: p.y, x2: p.x, y2: p.y
      }
      redrawCanvas()
      return
    }
    if (e.button !== 0) return
    if (cutoutTooClose(p)) return
    // 离散点击点的"同一片区域"判定交给后端（逐点掩码互含分组）：
    // 点在当前目标上 = 补点微调；点在另一个已落地目标上 = 换目标继续累积；
    // 点在空白处 = 先当作"可能相连"累积进当前会话，等后端回 coverage 再决定
    // 是并入当前目标还是自动拆成新目标（见 landCutout）。
    const hitExisting = currentBoxes.value.find(b => pointInsideBox(b, p))
    if (hitExisting && hitExisting !== cutoutBox.value) {
      // 命中另一个已有目标：并入它。若当前会话还攥着上一个目标，先给它收尾，
      // 免得会话点位被两个目标混在一起。
      if (cutoutBox.value) clearCutoutSession()
      cutoutSid.value++
      cutoutBox.value = hitExisting
      cutoutPts.value = []
    } else if (!cutoutBox.value && !hitExisting && !cutoutPts.value.length) {
      clearCutoutSession()   // 全新目标：换会话编号，在途结果不再认领这个位置
      // 注：cutoutPts 非空 = 刷新恢复出来的未处理点位（还没落成框），不清会话、继续累积，
      // 由后端的连通判断决定并入哪片区域
    }
    cutoutPts.value = [...cutoutPts.value, { x: p.x, y: p.y, label: 1 }]
    persistPointDraft()
    redrawCanvas()
    queueCutout()
    return
  }
  // 多边形绘制模式：左键逐点落轮廓顶点，点回起点附近（≥3 点）即闭合成一个分割框
  if (polyDrawMode.value) {
    if (e.button !== 0 || interactiveBusy.value) return
    // 草稿还没起头时，若按在已有分割目标的拐点或轮廓内，先挂起不决定：
    // 真的拖了 → 改拐点 / 整体平移；只是点了一下 → 仍按"落一个轮廓顶点"处理。
    if (polyDraft.value.length === 0) {
      const [vi, vh] = hitAnyVertex(p)
      const en = vh !== -1 ? null : hitPolyEdgeNear(p)
      const inside = (vh === -1 && !en) ? hitPolygonInterior(p) : -1
      if (vh !== -1 || en || inside >= 0) {
        polyPending.value = {
          kind: (vh !== -1 || en) ? 'vertex' : 'move',
          idx: vh !== -1 ? vi : (en ? en[0] : inside),
          v: vh,
          pt: p,
          sx: e.clientX,
          sy: e.clientY
        }
        return
      }
    }
    addDraftPoint(p)
    return
  }
  // 交互式标注模式：拖拽框选局部提示区域（不生成类别框）
  if (interactiveMode.value) {
    if (interactiveBusy.value) return
    selectedBoxIndex.value = -1
    editMode.value = 'draw'
    startPos.value = p
    currentPos.value = p
    isDrawing.value = true
    redrawCanvas()
    return
  }
  // 1) 命中分割轮廓顶点 → 进入顶点微调（不用先选中，点住拐点即可拖；点边中点先插点再拖）
  const [vi, vh] = hitAnyVertex(p)
  if (vh !== -1 && grabVertex(vi, vh)) return
  // 1.5) 贴住轮廓边（放大后没点准拐点）→ 在投影点插顶点并拖动，避免误触发整体平移
  const en = hitPolyEdgeNear(p)
  if (en && grabEdgeVertex(en[0], en[1], en[2], en[3])) return
  // 1.8) 旋转框手柄：四角点拖动改形 / 旋转柄绕质心转（obb 数据集专用）
  if (selectedBoxIndex.value >= 0 && obbOf(currentBoxes.value[selectedBoxIndex.value])) {
    const oh = hitObbHandle(selectedBoxIndex.value, p)
    if (oh >= 0) {
      const box = currentBoxes.value[selectedBoxIndex.value]
      origBox.value = cloneBox(box)
      pushUndo()
      if (oh === 4) {
        editMode.value = 'obb_rotate'
        const pts = obbOf(box)!
        const c = obbCenter(pts)
        obbRotateStart.value = { angle: Math.atan2(p.y - c.y, p.x - c.x), pts: pts.map(q => [q[0], q[1]]) }
      } else {
        editMode.value = 'obb_corner'
        obbCornerIdx.value = oh
      }
      redrawCanvas()
      return
    }
  }
  // 2) 命中矩形控制点 → 缩放
  if (selectedBoxIndex.value >= 0) {
    const h = hitHandle(selectedBoxIndex.value, p)
    if (h >= 0) {
      editMode.value = 'resize'
      resizeHandle.value = h
      origBox.value = cloneBox(currentBoxes.value[selectedBoxIndex.value])
      pushUndo()
      return
    }
  }
  // 3) 命中某个框内部 → 选中并移动
  const hit = hitBox(p)
  if (hit >= 0) {
    grabMove(hit, p)
    return
  }
  // 3) 空白处 → 画新框
  selectedBoxIndex.value = -1
  editMode.value = 'draw'
  startPos.value = p
  currentPos.value = p
  isDrawing.value = true
  redrawCanvas()
}

const drawing = (e: MouseEvent) => {
  if (!canvasRef.value) return
  // 抠图模式右键拖拽：更新擦除矩形（拖到哪挖到哪的预览）
  if (cutoutErase.value) {
    const p = screenToImg(e)
    cutoutErase.value.x2 = p.x
    cutoutErase.value.y2 = p.y
    redrawCanvas()
    return
  }
  if (isPanning.value) {
    viewOffset.value = {
      x: viewOffset.value.x + (e.clientX - panStart.value.x),
      y: viewOffset.value.y + (e.clientY - panStart.value.y)
    }
    panStart.value = { x: e.clientX, y: e.clientY }
    redrawCanvas()
    return
  }
  if (editMode.value === 'draw' && isDrawing.value) {
    currentPos.value = screenToImg(e)
    redrawCanvas()
    return
  }
  // 描轮廓模式的"按下待判定"：移动超过几个像素才算编辑（改拐点 / 整体平移），否则算落点
  const pend = polyPending.value
  if (pend) {
    if (e.buttons !== 1) { polyPending.value = null; return }
    if (Math.abs(e.clientX - pend.sx) + Math.abs(e.clientY - pend.sy) < 4) return
    polyPending.value = null
    if (pend.kind === 'vertex') {
      if (pend.v !== -1) { grabVertex(pend.idx, pend.v) }
      else {
        const e2 = hitPolyEdgeNear(pend.pt)
        if (e2) grabEdgeVertex(e2[0], e2[1], e2[2], e2[3])
      }
    } else grabMove(pend.idx, pend.pt)
    // 不 return：本次移动直接交给下面的顶点/平移分支处理
  }
  // 鼠标在画布外松开时收不到 mouseup：按键已抬起就立即收尾，否则框/拐点会跟着光标跑
  if (e.buttons !== 1 && editMode.value !== 'idle' && editMode.value !== 'draw') {
    endDrawing(e)
    return
  }
  if (editMode.value === 'move' && selectedBoxIndex.value >= 0 && moveStartPt.value && origBox.value) {
    const p = screenToImg(e)
    const dx = p.x - moveStartPt.value.x
    const dy = p.y - moveStartPt.value.y
    if (!moveUndoPushed.value && (Math.abs(dx) > 1 || Math.abs(dy) > 1)) { pushUndo(); moveUndoPushed.value = true }
    const box = currentBoxes.value[selectedBoxIndex.value]
    applyMove(box, origBox.value, dx, dy)
    redrawCanvas()
    return
  }
  // 顶点微调：只动被抓住的那个点（矩形在最后由轮廓反推）
  if (editMode.value === 'vertex' && selectedBoxIndex.value >= 0 && dragVertexIdx.value >= 0) {
    const poly = polyOf(currentBoxes.value[selectedBoxIndex.value])
    if (poly && dragVertexIdx.value < poly.length) {
      const p = snapToEdge(screenToImg(e))   // 拖点吸附：松手前顶点持续贴边
      poly[dragVertexIdx.value] = [p.x, p.y]
      redrawCanvas()
    }
    return
  }
  if (editMode.value === 'resize' && selectedBoxIndex.value >= 0) {
    applyResize(screenToImg(e))
    redrawCanvas()
    return
  }
  // F-32 旋转框角点拖动：保持矩形——固定对角点、旋转角不变，沿框自身两轴投影重建四点；
  // 任一新角点出图或宽高趋零 → 拒绝整步（保持上一合法状态），不再是单点自由移动
  if (editMode.value === 'obb_corner' && selectedBoxIndex.value >= 0 && obbCornerIdx.value >= 0) {
    const box = currentBoxes.value[selectedBoxIndex.value]
    const pts = obbOf(box)
    if (pts) {
      const p = screenToImg(e)
      const next = obbCornerResize(pts, obbCornerIdx.value, p.x, p.y, img.value?.width || 0, img.value?.height || 0)
      if (next) {
        for (let i = 0; i < 4; i++) { pts[i][0] = next[i][0]; pts[i][1] = next[i][1] }
        syncBBoxFromObb(box)
        // 实时宽高反馈（对标 roLabelImg 的 width/height 提示）：画在被拖角旁
        obbDragWH.value = { x: next[obbCornerIdx.value][0], y: next[obbCornerIdx.value][1],
                            w: Math.hypot(next[1][0] - next[0][0], next[1][1] - next[0][1]),
                            h: Math.hypot(next[3][0] - next[0][0], next[3][1] - next[0][1]) }
        redrawCanvas()
      }
    }
    return
  }
  // 旋转柄拖动：绕质心整体旋转（每次从按下时的快照重放，避免累加漂移）
  if (editMode.value === 'obb_rotate' && selectedBoxIndex.value >= 0 && obbRotateStart.value) {
    const box = currentBoxes.value[selectedBoxIndex.value]
    const pts = obbOf(box)
    if (pts) {
      const p = screenToImg(e)
      const c = obbCenter(obbRotateStart.value.pts)
      const a = Math.atan2(p.y - c.y, p.x - c.x)
      let deg = (a - obbRotateStart.value.angle) * 180 / Math.PI
      // 按住 Shift：15° 步进吸附，方便摆正
      if (e.shiftKey) deg = Math.round(deg / 15) * 15
      const rotated = rotateObb(obbRotateStart.value.pts, deg)
      for (let i = 0; i < 4; i++) { pts[i][0] = rotated[i][0]; pts[i][1] = rotated[i][1] }
      syncBBoxFromObb(box)
      redrawCanvas()
    }
    return
  }
}

const endDrawing = async (e: MouseEvent) => {
  // 抠图模式右键收尾：拖出距离够 = 区域擦除（把矩形那块从轮廓挖掉）；只点不拖 = 补一个负点
  if (cutoutErase.value) {
    const er = cutoutErase.value
    cutoutErase.value = null
    const p = screenToImg(e)
    const w = Math.abs(p.x - er.x1)
    const h = Math.abs(p.y - er.y1)
    if (er.box && (w > 8 || h > 8)) {
      await applyErase(er.box, { x1: Math.min(er.x1, p.x), y1: Math.min(er.y1, p.y),
                                 x2: Math.max(er.x1, p.x), y2: Math.max(er.y1, p.y) })
      redrawCanvas()
      return
    }
    // 没拖出矩形 = 老行为：右键点一下抠多了的地方
    if (!er.box && !cutoutBox.value) {
      showToast(cutoutBusy.value ? '这个目标还在算，等它出轮廓后再用右键点多余处'
                                 : '先左键点一下目标内部，抠出来后再用右键点抠多了的地方', 'info')
      redrawCanvas()
      return
    }
    if (cutoutBox.value) {
      cutoutPts.value = [...cutoutPts.value, { x: p.x, y: p.y, label: 0 }]
      persistPointDraft()
      redrawCanvas()
      queueCutout()
    } else {
      showToast('右键点一下=抠掉这个点；拖一个框=整块挖掉', 'info')
      redrawCanvas()
    }
    return
  }
  if (isPanning.value) {
    isPanning.value = false
    return
  }
  // 描轮廓模式下按下却没拖动 = 想选中这个已有目标（拖起来才是改拐点/平移），
  // 不能把它当成新轮廓的第一个点，否则点一下就冒出个草稿尖角。
  if (polyPending.value) {
    const pd = polyPending.value
    polyPending.value = null
    suppressCanvasClick.value = true
    editMode.value = 'idle'
    dragVertexIdx.value = -1
    selectedBoxIndex.value = pd.idx
    if (polyMoveHintShown.value !== (currentImage.value?.image_id || '')) {
      polyMoveHintShown.value = currentImage.value?.image_id || ''
      showToast('已选中分割目标：按住白色方块拖动改拐点 · 按住轮廓内部拖动整体平移 · 空心圆加点 · 右键点删点', 'info')
    }
    redrawCanvas()
    return
  }
  if (editMode.value === 'draw' && isDrawing.value) {
    isDrawing.value = false
    currentPos.value = screenToImg(e)
    const x1 = Math.min(startPos.value.x, currentPos.value.x)
    const y1 = Math.min(startPos.value.y, currentPos.value.y)
    const x2 = Math.max(startPos.value.x, currentPos.value.x)
    const y2 = Math.max(startPos.value.y, currentPos.value.y)
    editMode.value = 'idle'
    // 交互式标注：框选完成 → 调接口在该区域内检测
    if (interactiveMode.value) {
      if (x2 - x1 > 5 && y2 - y1 > 5) {
        interactiveRegion.value = { x1, y1, x2, y2 }
        runInteractiveLabel()
      }
      redrawCanvas()
      return
    }
    if (x2 - x1 > 5 && y2 - y1 > 5) {
      // 新框类别只取"绘制类别"下拉框，与显示过滤器（currentClass）无关
      let cls = Number(drawClass.value)
      if (Number.isNaN(cls) || cls < 0) cls = 0
      if (classes.value.length && cls >= classes.value.length) cls = classes.value.length - 1
      pushUndo()
      if (isObbTask.value) {
        // 旋转框数据集：拖出的矩形先落成 0° 四角点，再用旋转柄/角点/角度输入调姿态
        const box: BBox = { class_id: cls, x1, y1, x2, y2, obb: rectToObb(x1, y1, x2, y2), source: 'manual' }
        currentBoxes.value.push(box)
      } else {
        currentBoxes.value.push({ class_id: cls, x1, y1, x2, y2 })
      }
      selectedBoxIndex.value = currentBoxes.value.length - 1
    }
    redrawCanvas()
    return
  }
  if (editMode.value === 'vertex') {
    const box = currentBoxes.value[selectedBoxIndex.value]
    if (box) syncBBoxFromPolygon(box)
    editMode.value = 'idle'
    dragVertexIdx.value = -1
    redrawCanvas()
    return
  }
  // 旋转框编辑收尾：四角点钳制到图内（越界必须裁不能拒），零面积丢弃并提示
  if (editMode.value === 'obb_corner' || editMode.value === 'obb_rotate') {
    const idx = selectedBoxIndex.value
    const box = idx >= 0 ? currentBoxes.value[idx] : null
    const pts = box ? obbOf(box) : null
    if (box && pts) {
      if (obbArea(pts) < 1) {
        // 拖成零面积 = 无效框：回退到本次编辑前的快照（撤销栈顶就是按下时压的）
        showToast('旋转框被拖成零面积，已还原', 'info')
        undo()
      } else if (editMode.value === 'obb_rotate') {
        // F-32 仅旋转柄保留收尾逐点钳制（保存期「越界必须裁不能拒」口径不动）；
        // 拖角路径交互期已拒绝整步、四点恒在图内，收尾不再钳制以免破坏矩形
        const clamped = clampObbToImage(pts)
        for (let i = 0; i < 4; i++) { pts[i][0] = clamped[i][0]; pts[i][1] = clamped[i][1] }
        syncBBoxFromObb(box)
      } else {
        syncBBoxFromObb(box)
      }
    }
    editMode.value = 'idle'
    obbCornerIdx.value = -1
    obbRotateStart.value = null
    obbDragWH.value = null
    origBox.value = null
    // 角度输入框跟着画布走，否则拖完柄数字还停在旧角度
    const nowPts = box ? obbOf(box) : null
    if (nowPts) obbAngleText.value = obbAngleDeg(nowPts).toFixed(1)
    redrawCanvas()
    return
  }
  if (editMode.value === 'move' || editMode.value === 'resize') {
    editMode.value = 'idle'
    moveStartPt.value = null
    origBox.value = null
    resizeHandle.value = -1
    moveUndoPushed.value = false
  }
}

const onCanvasClick = (e: MouseEvent) => {
  if (!canvasRef.value || !img.value) return
  if (suppressCanvasClick.value) { suppressCanvasClick.value = false; return }
  if (editMode.value !== 'idle') return
  if (interactiveMode.value) return
  if (cutoutMode.value) return
  const p = screenToImg(e)
  // 描轮廓模式：正在落点时交给 mousedown 逐点处理；空闲时点击仍可选中已有分割目标
  if (polyDrawMode.value) {
    if (polyDraft.value.length) return
    const hit = hitBox(p)
    if (hit >= 0) { selectedBoxIndex.value = hit; redrawCanvas() }
    return
  }
  selectedBoxIndex.value = hitBox(p)
  redrawCanvas()
}

// 右键：抠图模式下 = 拖框挖掉多余那块（点不拖=负点微调，见 endDrawing）；描轮廓模式下 = 删掉某个轮廓顶点
const onCanvasContextMenu = (e: MouseEvent) => {
  if (!canvasRef.value || !img.value) return
  e.preventDefault()
  // 抠图模式的右键语义已由 mousedown/endDrawing 接管（拖=擦除，点=负点），这里只拦默认菜单
  if (cutoutMode.value) return
  const p = screenToImg(e)
  if (polyDrawMode.value && polyDraft.value.length) {
    // 绘制中右键 = 单点回退：命中哪个顶点删哪个，没命中则删最后一个点（不再清空整条草稿）
    const d = polyDraft.value
    let vi = -1
    for (let i = d.length - 1; i >= 0; i--) {
      if (Math.abs(p.x - d[i][0]) <= hitRadius() && Math.abs(p.y - d[i][1]) <= hitRadius()) { vi = i; break }
    }
    const del = vi >= 0 ? vi : d.length - 1
    polyDraft.value.splice(del, 1)
    if (!polyDraft.value.length) cancelPolygonDraft()
    else redrawCanvas()
    return
  }
  let idx = selectedBoxIndex.value
  let v = idx >= 0 ? hitVertex(idx, p) : -1
  if (v === -1) {
    const [i, vv] = hitAnyVertex(p)
    idx = i
    v = vv
  }
  if (v >= 0) removeVertex(idx, v)
}

// 双击：抠图模式下表示"这个目标抠好了，换下一个"；描轮廓落点中双击=误触，吞掉
// （既不闭合也不复位视图，防止打断标注）；其余情况仍是复位视图
const onCanvasDblClick = () => {
  if (cutoutMode.value) { finishCutoutTarget(); return }
  if (polyDrawMode.value && polyDraft.value.length) return
  fitView()
}

// 交互式标注：在用户框选的局部区域内按文本提示检测目标，追加到当前标注
const runInteractiveLabel = async () => {
  if (!interactiveRegion.value || !currentTask.value || !currentImage.value) return
  if (!classes.value.length) {
    showToast('当前任务没有类别，无法进行交互式标注', 'info', 4000)
    return
  }
  interactiveBusy.value = true
  try {
    // 交互式标注只按"绘制类别"检测（文本提示），返回的 class_id 是子集索引需映射回全局
    const single = drawClass.value >= 0 && drawClass.value < classes.value.length
    const cls = single ? [classes.value[drawClass.value]] : classes.value
    const res = await interactiveLabelImage(
      currentTask.value,
      currentImage.value.image_id,
      cls,
      aiConf.value,
      buildPrompts(cls),
      interactiveRegion.value
    )
    const base = single ? drawClass.value : 0
    // SAM 精修返回的分割轮廓必须透传，否则前端只显示矩形，分割标注就白做了
    const newBoxes: BBox[] = (res.boxes || [])
      .map((b: any) => {
        const g = gateAiBox(b)   // F-21b：非分割任务丢 polygon，polygon-only 框现算外接矩形
        return g ? { class_id: base + (b.class_id ?? 0), ...g } : null
      })
      .filter((x: BBox | null): x is BBox => x !== null)
    if (newBoxes.length) {
      pushUndo()
      currentBoxes.value.push(...newBoxes)
      showToast(`已在所选区域标注 ${newBoxes.length} 个目标`, 'info', 4000)
    } else {
      showToast('该区域未检测到目标，可调整区域范围或类别后重试', 'info', 4000)
    }
    redrawCanvas()
  } catch (e: any) {
    if (!e?.__toastShown) showToast('交互式标注失败: ' + (e.response?.data?.detail || e.message), 'error', 4000)
  } finally {
    interactiveBusy.value = false
    interactiveRegion.value = null
  }
}

// 启用/退出交互式标注模式
const toggleInteractiveMode = () => {
  interactiveMode.value = !interactiveMode.value
  if (!interactiveMode.value) {
    interactiveRegion.value = null
  }
  // 两种模式都要占鼠标，互斥切换
  if (interactiveMode.value) {
    if (polyDrawMode.value) {
      polyDrawMode.value = false
      cancelPolygonDraft()
    }
    exitCutoutMode()
  }
  redrawCanvas()
}

// ------------------------------------------------------------------
// 点选抠图：把修图软件里"点一下抠一个"的交互搬到分割标注上。
// 和「轮廓·分割」的区别：那条要检测器先猜出方框，碎水洼、连片浅水面猜不出来；
// 这条完全由用户点的位置决定，点哪儿抠哪儿，拐角不用人一个一个描。
// ------------------------------------------------------------------
// 放弃"当前正在抠的这个目标"（已落到标注列表里的框保留，Ctrl+Z 可撤销）
const clearCutoutSession = () => {
  cutoutSid.value++      // 换目标/切图：在途任务回来后不再认领"当前目标"这个位置
  cutoutPts.value = []
  cutoutBox.value = null
  cutoutCoverage.value = 1
  pendingCutoutPts = null   // 会话作废：刷新恢复的暂存点同样不再接上（调用方若要先恢复，须先取走）
  persistPointDraft()
}

const exitCutoutMode = () => {
  if (!cutoutMode.value) return
  cutoutMode.value = false
  // 退出即"别再抠了"：排队中的直接撤掉，在途那份回来后也只字不落地。
  // 否则会出现"人都退出了，图框还在往外冒"，切了图甚至会落到别的图上。
  cutoutExitSeq++
  cutoutQueue.value = []
  clearCutoutSession()
}

// 区域擦除：把矩形那块从目标的轮廓里挖掉（后端纯几何、毫秒级）。
// 剩多块 → 第一块改回原框，其余作为新框插入；全挖空 → 删掉该框。Ctrl+Z 可撤销。
const applyErase = async (box: BBox, rect: { x1: number; y1: number; x2: number; y2: number }) => {
  const poly = polyOf(box)
  if (!poly || !currentImage.value) return
  try {
    const res = await erasePolygonRegion(poly, [rect],
      currentImage.value.width, currentImage.value.height, Number(box.class_id))
    const boxes: any[] = Array.isArray(res?.boxes) ? res.boxes : []
    pushUndo()
    const i = currentBoxes.value.indexOf(box)
    if (i < 0) return
    if (!boxes.length) {
      currentBoxes.value.splice(i, 1)
      if (cutoutBox.value === box) clearCutoutSession()
      if (selectedBoxIndex.value === i) selectedBoxIndex.value = -1
      showToast('这块挖没了，已删除该标注（Ctrl+Z 可撤销）', 'success')
      return
    }
    const b0 = boxes[0]
    Object.assign(currentBoxes.value[i], {
      x1: b0.x1, y1: b0.y1, x2: b0.x2, y2: b0.y2,
      polygon: b0.polygon && b0.polygon.length >= 3 ? b0.polygon : undefined
    })
    if (!b0.polygon) delete (currentBoxes.value[i] as any).polygon
    for (let k = 1; k < boxes.length; k++) {
      const nb = boxes[k]
      const box2: any = { class_id: nb.class_id, x1: nb.x1, y1: nb.y1, x2: nb.x2, y2: nb.y2 }
      if (nb.polygon && nb.polygon.length >= 3) box2.polygon = nb.polygon
      currentBoxes.value.push(box2)
    }
    showToast(boxes.length > 1
      ? `已挖掉那块，轮廓断成 ${boxes.length} 块（其余为新标注）`
      : '已挖掉那块（Ctrl+Z 可撤销）', 'success')
  } catch (e: any) {
    showToast('擦除失败: ' + (e.response?.data?.detail || e.message), 'error')
  }
}

// 把当前累积的点位打成一个任务丢进队列：点完就走，不等结果（这才敢连着点）
const queueCutout = () => {
  if (!currentTask.value || !currentImage.value || !cutoutPts.value.length) return
  if (drawClass.value < 0 || drawClass.value >= classes.value.length) {
    showToast('请先在下方「绘制类别」里选好类别，再点目标', 'error')
    return
  }
  cutoutQueue.value.push({
    taskId: currentTask.value,
    imageId: currentImage.value.image_id,
    // 微调已落地的目标时沿用那个目标原本的类别，别被「绘制类别」悄悄改掉
    classId: cutoutBox.value ? Number(cutoutBox.value.class_id) : Number(drawClass.value),
    pts: cutoutPts.value.map(p => ({ ...p })),
    box: cutoutBox.value,
    sid: cutoutSid.value,
    exitSeq: cutoutExitSeq
  })
  if (!cutoutBox.value) {
    const fg = cutoutPts.value.filter(pt => pt.label === 1).pop()
    cutoutLastNew = fg ? { imageId: currentImage.value.image_id, x: fg.x, y: fg.y } : null
  }
  pumpCutout()
}

// 结果落地：先分"还是眼前这张图"和"已经切走的图"两种走法。
// 后端可能回多个框（用户连点的点不连通 → 自动拆成多个闭合区域）：
// 第 1 框并入当前目标（或成为新目标），其余框作为新标注插入。
// keepIdx = 第 1 框实际吸收的会话点位下标（后端 point_indices），用于把已拆走的点移出会话。
const landCutout = async (job: CutoutJob, geoms: Partial<BBox>[], split: boolean, keepIdx?: number[]) => {
  const curId = currentImage.value ? currentImage.value.image_id : ''
  if (job.imageId === curId) {
    // 当前图：改内存里的标注列表，自动保存（1.5s 防抖）会带上去
    pushUndo()   // 人工点过目标 = 动过标注，pushUndo 内部会置「已修过」并起自动保存
    const i = job.box ? currentBoxes.value.indexOf(job.box) : -1
    if (i >= 0) {
      Object.assign(currentBoxes.value[i], geoms[0])
      showToast(split
        ? `这些点不在同一片区域：已按最近的点重抠该目标，断开处另起 ${geoms.length - 1} 个新目标`
        : '已按新的点位重抠该目标（不准可继续点，或 Ctrl+Z 回退）', 'success')
    } else {
      const box = { ...geoms[0] } as BBox
      currentBoxes.value.push(box)
      // 只有"这个目标还是当前会话的目标"时才把它认作微调对象，
      // 否则用户已经点向下一个目标了，抢这个位置会把后续点击带偏
      if (!job.box && job.sid === cutoutSid.value) {
        cutoutBox.value = box
        // 拆出去的点已另起新框，从会话中剔除（保留本次任务之后新补的点）
        if (split && keepIdx) {
          const keep = new Set(keepIdx)
          cutoutPts.value = cutoutPts.value.filter((_, k) => k >= job.pts.length || keep.has(k))
        }
      }
      showToast(split
        ? `检测到 ${geoms.length} 片不相连的区域，已各自成框（第 1 片是当前目标）`
        : '已抠出一个目标：继续点它是微调，点别处开新目标', 'success')
    }
    for (let k = 1; k < geoms.length; k++) {
      currentBoxes.value.push({ ...geoms[k] } as BBox)
    }
    persistPointDraft()   // 拆出去的点已从会话里剔除，同步刷新草稿
    redrawCanvas()
    return
  }
  // 已经切走的图：直接写那张图的标注文件，切回去就能看到，不用等用户回来补存
  const ann = await getImageAnnotation(job.taskId, job.imageId)
  const boxes: any[] = Array.isArray(ann && ann.boxes) ? ann.boxes : []
  const sameGeom = (x: any) =>
    Math.abs(x.x1 - job.box!.x1) < 1 && Math.abs(x.y1 - job.box!.y1) < 1 &&
    Math.abs(x.x2 - job.box!.x2) < 1 && Math.abs(x.y2 - job.box!.y2) < 1
  const i = job.box ? boxes.findIndex(sameGeom) : -1
  if (i >= 0) boxes[i] = { ...boxes[i], ...geoms[0] }
  else boxes.push({ ...geoms[0] })
  for (let k = 1; k < geoms.length; k++) boxes.push({ ...geoms[k] })
  await saveAnn(job.taskId, job.imageId, boxes as BBox[], !!ann && !!ann.ai_annotated,
                ann && ann.sample_type ? ann.sample_type : undefined, undefined, true)
  const ii = items.value.findIndex(it => it.image_id === job.imageId)
  if (ii >= 0) {
    items.value[ii].annotated = true
    items.value[ii].reviewed = true    // 后端 reviewed 是粘性标记，这里同步本地筛选计数
    items.value[ii].has_polygon = true
  }
  showToast('有张图抠好了（你已切走），切回那张图核对轮廓', 'success')
}

// 队列工人：一次只算一个。SAM 推理在后端是加锁串行的，CPU 上一次也只吃得下一张，
// 并发发请求只会让每一个都变慢，所以排队发、算完一个再发下一个。
const pumpCutout = async () => {
  if (cutoutRunning.value) return
  const job = cutoutQueue.value.shift()
  if (!job) return
  cutoutRunning.value = true
  const done = cutoutDone.value
  try {
    const res = await pointLabelImage(job.taskId, job.imageId, job.classId, job.pts)
    // 算完这几秒里，用户可能已经退出抠图模式，甚至已经离开了这个页面。
    // 这两种情况下结果一律作废 —— 修的就是"人退出了，框还在往外冒"。
    if (cutoutGone || job.exitSeq !== cutoutExitSeq) return
    const raw: any[] = res.boxes || []
    if (!raw.length) {
      cutoutCoverage.value = 1
      showToast('这个点没抠出目标，往水洼内部再点一下', 'error')
    } else if (job.box && cutoutQueue.value.some(j => j.box === job.box)) {
      // 同一个目标后面还排着更新的点位 → 这份中间结果不落地，免得轮廓来回跳、白费算力
      cutoutCoverage.value = Number(raw[0].coverage ?? 1)
    } else {
      // coverage / point_indices 是"点是否连成一片"的判定元数据，不能混进标注体系落库
      // F-21b：非分割任务丢 polygon，polygon-only 框现算外接矩形（gateAiBox）
      const geoms = raw
        .map(b => {
          const g = gateAiBox(b)
          return g ? { class_id: job.classId, ...g } : null
        })
        .filter((x): x is { class_id: number; x1: number; y1: number; x2: number; y2: number; polygon?: number[][] } => x !== null)
      const split = raw.length > 1 || Number(raw[0].coverage ?? 1) < 1
      cutoutCoverage.value = Number(raw[0].coverage ?? 1)
      await landCutout(job, geoms, split, Array.isArray(raw[0].point_indices) ? raw[0].point_indices : undefined)
      cutoutDone.value = done + 1
    }
  } catch (e: any) {
    if (!cutoutGone && job.exitSeq === cutoutExitSeq)
      showToast('抠图失败: ' + (e.response?.data?.detail || e.message), 'error')
  } finally {
    cutoutRunning.value = false
    if (cutoutQueue.value.length) pumpCutout()
  }
}

// 抠图模式的开/关（只做快捷键入口，工具条上不摆按钮）
const toggleCutoutMode = () => {
  if (cutoutMode.value) {
    exitCutoutMode()
    showToast('已退出抠图模式', 'info')
    redrawCanvas()
    return
  }
  // 任务类型闸门：抠图产物是分割轮廓，检测/旋转框任务不该进这个模式
  if (!isSegTask.value) {
    showToast('当前数据集是「' + (isObbTask.value ? '旋转框' : '检测') + '」任务，智能抠图只用于分割数据集', 'info')
    return
  }
  if (!img.value) {
    showToast('先打开一张图再抠图', 'info')
    return
  }
  cutoutMode.value = true
  // 三种鼠标交互互斥：抠图占了左右键，描轮廓和框选区域都得让开
  polyDrawMode.value = false
  polyPending.value = null
  cancelPolygonDraft()
  interactiveMode.value = false
  interactiveRegion.value = null
  selectedBoxIndex.value = -1
  // 刷新恢复出来的未处理点位：进模式即接上，用户接着点就继续累积（连通判断在后端）
  const restored = pendingCutoutPts
  pendingCutoutPts = null
  clearCutoutSession()
  persistPointDraft()
  redrawCanvas()
  if (restored?.length) {
    cutoutPts.value = restored
    cutoutSid.value++
    persistPointDraft()
    showToast(`接上之前点的 ${restored.length} 个点：继续点水洼即可，系统会判断它们连不连成一片`, 'info', 8000)
    return
  }
  showToast('抠图模式：左键连续点水洼，相连的点自动连成一个闭合区域、不相连的自动拆成多个框；右键点抠多了的地方；回车/双击换下一个目标；Esc 退出', 'info')
}

// 当前目标抠完了：放掉点位，下一次左键开一个新目标
const finishCutoutTarget = () => {
  if (!cutoutMode.value) return
  if (!cutoutPts.value.length) {
    exitCutoutMode()
    showToast('已退出抠图模式', 'info')
    redrawCanvas()
    return
  }
  clearCutoutSession()
  showToast('这个目标已落定，直接点下一个', 'info')
  redrawCanvas()
}

// 点击左侧列表：选中该标注框并在画布高亮
const selectBoxFromPanel = (index: number) => {
  selectedBoxIndex.value = index
  redrawCanvas()
}

const drawBox = (box: BBox, index = -1) => {
  if (!ctx.value) return
  const selected = index === selectedBoxIndex.value
  // 框本体颜色 = 类别色（保持原有语义，不与审核结论混淆）
  const color = classColors.value[box.class_id] || 'lime'
  const a = box.audit
  const poly = polyOf(box)
  const obb = obbOf(box)
  ctx.value.strokeStyle = selected ? 'orange' : color
  // 线宽按屏幕像素恒定：画布坐标系已乘 viewScale，不除的话放大后线条成倍变粗糊住边界
  ctx.value.lineWidth = (selected ? 3 : 2) / viewScale.value
  if (poly) {
    // 分割标注：沿轮廓描边 + 半透明填充，一眼能和普通检测框区分开
    ctx.value.beginPath()
    poly.forEach((pt, i) => (i === 0 ? ctx.value!.moveTo(pt[0], pt[1]) : ctx.value!.lineTo(pt[0], pt[1])))
    ctx.value.closePath()
    ctx.value.save()
    ctx.value.globalAlpha = maskAlpha.value
    ctx.value.fillStyle = selected ? 'orange' : color
    ctx.value.fill()
    ctx.value.restore()
    ctx.value.stroke()
  } else if (obb) {
    // 旋转框：沿四角点描边（不填充，与分割的半透明填充区分）；
    // 顶边中点画一根短刻度线标示"这条边是角度基准"
    ctx.value.beginPath()
    obb.forEach((pt, i) => (i === 0 ? ctx.value!.moveTo(pt[0], pt[1]) : ctx.value!.lineTo(pt[0], pt[1])))
    ctx.value.closePath()
    ctx.value.stroke()
    const mx = (obb[0][0] + obb[1][0]) / 2, my = (obb[0][1] + obb[1][1]) / 2
    const c = obbCenter(obb)
    let nx = mx - c.x, ny = my - c.y
    const len = Math.hypot(nx, ny) || 1
    const tick = 6 / viewScale.value
    ctx.value.beginPath()
    ctx.value.moveTo(mx, my)
    ctx.value.lineTo(mx + nx / len * tick, my + ny / len * tick)
    ctx.value.stroke()
  } else {
    ctx.value.strokeRect(box.x1, box.y1, box.x2 - box.x1, box.y2 - box.y1)
  }
  ctx.value.fillStyle = selected ? 'orange' : color
  ctx.value.font = '14px Arial'
  let label = classes.value[box.class_id] || ''
  if (a?.tags?.length) label += ' ' + a.tags.join(' ')
  ctx.value.fillText(label, box.x1, Math.max(box.y1 - 5, 12))
  // 审核结论走独立通道：框右上角徽标（reject ✗红 / modify ~橙 / split⧉黄），keep 无标记；
  // 类别色与审核色不再混叠，只突出有异议的框
  if (a && a.action && a.action !== 'keep') {
    const sym = a.action === 'reject' ? '✗' : a.action === 'modify' ? '~' : '⧉'
    const bg = a.action === 'reject' ? '#e74c3c' : a.action === 'modify' ? '#f39c12' : '#f1c40f'
    const bs = 16
    ctx.value.fillStyle = bg
    ctx.value.fillRect(box.x2 - bs, box.y1, bs, bs)
    ctx.value.fillStyle = '#fff'
    ctx.value.font = 'bold 13px Arial'
    ctx.value.textAlign = 'center'
    ctx.value.fillText(sym, box.x2 - bs / 2, box.y1 + 12)
    ctx.value.textAlign = 'left'
  }
  if (selected) {
    const s = 8 / viewScale.value
    if (poly) {
      // 顶点=实心方块（可拖动），边中点=空心圆（点上去即插入新顶点）
      ctx.value.fillStyle = '#fff'
      ctx.value.strokeStyle = 'orange'
      ctx.value.lineWidth = 1.5 / viewScale.value
      poly.forEach(pt => ctx.value!.fillRect(pt[0] - s / 2, pt[1] - s / 2, s, s))
      const r = s * 0.45
      ctx.value.beginPath()
      poly.forEach((pt, i) => {
        const q = poly[(i + 1) % poly.length]
        ctx.value!.moveTo((pt[0] + q[0]) / 2 + r, (pt[1] + q[1]) / 2)
        ctx.value!.arc((pt[0] + q[0]) / 2, (pt[1] + q[1]) / 2, r, 0, Math.PI * 2)
      })
      ctx.value.stroke()
      // 轮廓中心的"米"字标记 = 提示这块可以整体拖动（放在质心，避免与顶点混淆）
      const cx = poly.reduce((sum, pt) => sum + pt[0], 0) / poly.length
      const cy = poly.reduce((sum, pt) => sum + pt[1], 0) / poly.length
      const k = s * 0.9
      ctx.value.beginPath()
      ctx.value.moveTo(cx - k, cy); ctx.value.lineTo(cx + k, cy)
      ctx.value.moveTo(cx, cy - k); ctx.value.lineTo(cx, cy + k)
      ctx.value.stroke()
    } else if (obb) {
      // 旋转框手柄：四角实心方块（拖=改角点）+ 顶边外法线方向的圆柄（拖=整体旋转）
      ctx.value.fillStyle = '#fff'
      ctx.value.strokeStyle = 'orange'
      ctx.value.lineWidth = 1.5 / viewScale.value
      obb.forEach(pt => {
        ctx.value!.fillRect(pt[0] - s / 2, pt[1] - s / 2, s, s)
        ctx.value!.strokeRect(pt[0] - s / 2, pt[1] - s / 2, s, s)
      })
      const h = obbRotateHandlePos(obb)
      // 连接杆：让用户看出圆柄属于这个框，而不是凭空一个点
      ctx.value.beginPath()
      ctx.value.moveTo(h.mx, h.my); ctx.value.lineTo(h.x, h.y)
      ctx.value.stroke()
      const r = s * 0.55
      ctx.value.beginPath()
      ctx.value.arc(h.x, h.y, r, 0, Math.PI * 2)
      ctx.value.fill(); ctx.value.stroke()
      // F-32 拖角实时宽高提示（对标 roLabelImg 的 width/height 显示）
      if (editMode.value === 'obb_corner' && obbDragWH.value) {
        const wh = obbDragWH.value
        ctx.value.fillStyle = 'orange'
        ctx.value.font = `${12 / viewScale.value}px Arial`
        ctx.value.fillText(`宽 ${Math.round(wh.w)} × 高 ${Math.round(wh.h)}`, wh.x + 8 / viewScale.value, wh.y - 8 / viewScale.value)
      }
      // 质心十字 = 提示框内部可整体拖动
      const c = obbCenter(obb)
      const k = s * 0.9
      ctx.value.beginPath()
      ctx.value.moveTo(c.x - k, c.y); ctx.value.lineTo(c.x + k, c.y)
      ctx.value.moveTo(c.x, c.y - k); ctx.value.lineTo(c.x, c.y + k)
      ctx.value.stroke()
    } else {
      const pts = [
        { x: box.x1, y: box.y1 }, { x: (box.x1 + box.x2) / 2, y: box.y1 }, { x: box.x2, y: box.y1 },
        { x: box.x2, y: (box.y1 + box.y2) / 2 }, { x: box.x2, y: box.y2 }, { x: (box.x1 + box.x2) / 2, y: box.y2 },
        { x: box.x1, y: box.y2 }, { x: box.x1, y: (box.y1 + box.y2) / 2 }
      ]
      ctx.value.fillStyle = '#fff'
      ctx.value.strokeStyle = 'orange'
      ctx.value.lineWidth = 1.5 / viewScale.value
      pts.forEach(pt => {
        ctx.value!.fillRect(pt.x - s / 2, pt.y - s / 2, s, s)
        ctx.value!.strokeRect(pt.x - s / 2, pt.y - s / 2, s, s)
      })
    }
  }
}

// 判断一条漏标建议是否「已被补上」：画布上已有框与它位置高度重叠即视为已处理。
// 用途：漏标结论按你的要求保留在 JSON 里便于二审，但界面上要能一眼区分
// 「真漏标」和「你已经补过了的」，否则补完还显示待办，二审会被误导。
const missedCovered = (mt: any): boolean => {
  const a = [mt.x1, mt.y1, mt.x2, mt.y2]
  const area = (b: number[]) => Math.max(0, b[2] - b[0]) * Math.max(0, b[3] - b[1])
  const aArea = area(a)
  if (aArea <= 0) return false
  return currentBoxes.value.some((b: any) => {
    const c = [b.x1, b.y1, b.x2, b.y2]
    const ix1 = Math.max(a[0], c[0]), iy1 = Math.max(a[1], c[1])
    const ix2 = Math.min(a[2], c[2]), iy2 = Math.min(a[3], c[3])
    if (ix2 <= ix1 || iy2 <= iy1) return false
    const inter = (ix2 - ix1) * (iy2 - iy1)
    const union = aArea + area(c) - inter
    // 判据1：IoU>=0.5，与后端漏标闸门同口径（大模型报的漏标若与已有框 IoU>=0.5 本就会被丢弃）
    if (union > 0 && inter / union >= 0.5) return true
    // 判据2：漏标区域被这个框覆盖 >=80%。专治「框画得比目标大」的情况——
    // 大框包住小目标时 IoU 只有 0.25，单靠判据1 会一直显示待补标，二审照样被误导。
    return inter / aArea >= 0.8
  })
}
// 未处理的漏标条数（面板标题/统计用它，避免补完还显示"漏标 2"）
const missedPendingCount = computed(() =>
  (imageAudit.value?.missed_targets || []).filter((m: any) => !missedCovered(m)).length
)

const redrawCanvas = () => {
  if (!ctx.value || !canvasRef.value || !img.value) return
  const c = canvasRef.value
  // 图片还没就位时只清屏，绝不把框画到上一张图上
  if (!imageReady.value) {
    ctx.value.clearRect(0, 0, c.width, c.height)
    return
  }
  ctx.value.clearRect(0, 0, c.width, c.height)
  ctx.value.save()
  ctx.value.translate(viewOffset.value.x, viewOffset.value.y)
  ctx.value.scale(viewScale.value, viewScale.value)
  ctx.value.drawImage(img.value, 0, 0)
  // 边缘增强叠加层：青色 Sobel 边缘显形"水陆过渡带/纹理恢复线"（规范 v1.3 §1.6）
  if (edgeOverlayOn.value && edgeOverlayCanvas) {
    ctx.value.globalAlpha = 0.5
    ctx.value.drawImage(edgeOverlayCanvas, 0, 0)
    ctx.value.globalAlpha = 1
  }
  const cur = currentClass.value
  currentBoxes.value.forEach((box, idx) => {
    if (String(cur) === '-1' || box.class_id === Number(cur)) {
      drawBox(box, idx)
    }
  })
  // 千问审核漏标补框：蓝色虚线框（不参与框选中/移动，是"建议"，点面板补标才落框）
  // 已被补上的漏标改灰细虚线：结论保留，但不再当作待办干扰复核
  ;(imageAudit.value?.missed_targets || []).forEach((mt: any) => {
    if (String(cur) !== '-1' && mt.class_id !== Number(cur)) return
    const done = missedCovered(mt)
    ctx.value!.strokeStyle = done ? '#9aa5b1' : '#00bcd4'
    ctx.value!.lineWidth = (done ? 1.5 : 2) / viewScale.value
    ctx.value!.setLineDash(done ? [4, 4] : [8, 6])
    ctx.value!.strokeRect(mt.x1, mt.y1, mt.x2 - mt.x1, mt.y2 - mt.y1)
    ctx.value!.setLineDash([])
    ctx.value!.fillStyle = done ? '#9aa5b1' : '#00bcd4'
    ctx.value!.font = '14px Arial'
    ctx.value!.fillText((done ? '已补:' : '漏:') + (classes.value[mt.class_id] || mt.class_id), mt.x1, Math.max(mt.y1 - 5, 12))
  })
  // 千问审核建议框：绿色虚线（modify 的贴合修正框 / split 的拆分子框）。
  // 与漏标蓝虚线区分：蓝=「这里缺个框」，绿=「这个框该改成这样」。
  // 同样是"建议"不参与选中/移动，点框列表的「用建议框/拆N框」才真正替换。
  currentBoxes.value.forEach((box: any) => {
    if (String(cur) !== '-1' && box.class_id !== Number(cur)) return
    const a = box.audit
    if (!a) return
    const rects: any[] = []
    if (a.suggested_bbox) rects.push(a.suggested_bbox)
    if (Array.isArray(a.sub_bboxes)) rects.push(...a.sub_bboxes)
    rects.forEach((sb: any) => {
      if (!sb || !(sb.x2 > sb.x1 && sb.y2 > sb.y1)) return
      ctx.value!.strokeStyle = '#00c853'
      ctx.value!.lineWidth = 2 / viewScale.value
      ctx.value!.setLineDash([6, 4])
      ctx.value!.strokeRect(sb.x1, sb.y1, sb.x2 - sb.x1, sb.y2 - sb.y1)
      ctx.value!.setLineDash([])
      ctx.value!.fillStyle = '#00c853'
      ctx.value!.font = '13px Arial'
      ctx.value!.fillText('建议', sb.x1, Math.max(sb.y1 - 4, 12))
    })
  })
  // 正在画的新框
  if (isDrawing.value && editMode.value === 'draw') {
    ctx.value.strokeStyle = 'red'
    ctx.value.lineWidth = 2 / viewScale.value
    ctx.value.strokeRect(
      startPos.value.x, startPos.value.y,
      currentPos.value.x - startPos.value.x, currentPos.value.y - startPos.value.y
    )
  }
  // 正在绘制中的分割轮廓草稿：青色虚线 + 已落顶点，起点套圈提示"可闭合"
  if (polyDraft.value.length) {
    const pts = polyDraft.value
    ctx.value.strokeStyle = '#00e5ff'
    ctx.value.lineWidth = 2 / viewScale.value
    ctx.value.setLineDash([6, 4])
    ctx.value.beginPath()
    pts.forEach((pt, i) => (i === 0 ? ctx.value!.moveTo(pt[0], pt[1]) : ctx.value!.lineTo(pt[0], pt[1])))
    ctx.value.stroke()
    ctx.value.setLineDash([])
    const s = 8 / viewScale.value
    // 顶点用白底黑边：青色叠加层开着时纯青方块会淹在边缘线里，白底在任何背景上都醒目
    pts.forEach(pt => {
      ctx.value!.fillStyle = '#ffffff'
      ctx.value!.fillRect(pt[0] - s / 2, pt[1] - s / 2, s, s)
      ctx.value!.strokeStyle = '#003a44'
      ctx.value!.lineWidth = 1.5 / viewScale.value
      ctx.value!.strokeRect(pt[0] - s / 2, pt[1] - s / 2, s, s)
    })
    ctx.value.beginPath()
    ctx.value.arc(pts[0][0], pts[0][1], s, 0, Math.PI * 2)
    ctx.value.strokeStyle = pts.length >= 3 ? '#ff4d4f' : '#00e5ff'
    ctx.value.lineWidth = 2 / viewScale.value
    ctx.value.stroke()
  }
  // 抠图模式的提示点：绿点=要这块（前景），红点=抠掉这块（背景），让用户看清自己点了哪儿
  if (cutoutMode.value && cutoutPts.value.length) {
    const r = 6 / viewScale.value
    // 实时预览：前景点按点击顺序虚线串联，直观展示"这些点被当成同一片区域在判断"
    const fgs = cutoutPts.value.filter(pt => pt.label === 1)
    if (fgs.length >= 2) {
      ctx.value!.save()
      ctx.value!.strokeStyle = 'rgba(0, 230, 118, 0.85)'
      ctx.value!.lineWidth = 1.5 / viewScale.value
      ctx.value!.setLineDash([8 / viewScale.value, 6 / viewScale.value])
      ctx.value!.beginPath()
      fgs.forEach((pt, k) => (k === 0 ? ctx.value!.moveTo(pt.x, pt.y) : ctx.value!.lineTo(pt.x, pt.y)))
      ctx.value!.stroke()
      ctx.value!.restore()
    }
    cutoutPts.value.forEach(pt => {
      ctx.value!.beginPath()
      ctx.value!.arc(pt.x, pt.y, r, 0, Math.PI * 2)
      ctx.value!.fillStyle = pt.label === 1 ? '#00e676' : '#ff1744'
      ctx.value!.fill()
      ctx.value!.strokeStyle = '#ffffff'
      ctx.value!.lineWidth = 1.5 / viewScale.value
      ctx.value!.stroke()
    })
    // 最后一个前景点上标一圈脉冲环，提示"系统正在判断它与前面的点是否连成一片"
    const last = fgs[fgs.length - 1]
    if (last && cutoutBusy.value) {
      ctx.value!.beginPath()
      ctx.value!.arc(last.x, last.y, r * 2.2, 0, Math.PI * 2)
      ctx.value!.strokeStyle = '#00e5ff'
      ctx.value!.lineWidth = 2 / viewScale.value
      ctx.value!.stroke()
    }
  }
  // 右键拖拽中的擦除矩形：红色半透明，预览"这块要被挖掉"
  if (cutoutErase.value) {
    const er = cutoutErase.value
    ctx.value!.save()
    ctx.value!.fillStyle = 'rgba(255, 23, 68, 0.18)'
    ctx.value!.strokeStyle = '#ff1744'
    ctx.value!.lineWidth = 1.5 / viewScale.value
    ctx.value!.setLineDash([6 / viewScale.value, 4 / viewScale.value])
    ctx.value!.fillRect(Math.min(er.x1, er.x2), Math.min(er.y1, er.y2),
                        Math.abs(er.x2 - er.x1), Math.abs(er.y2 - er.y1))
    ctx.value!.strokeRect(Math.min(er.x1, er.x2), Math.min(er.y1, er.y2),
                          Math.abs(er.x2 - er.x1), Math.abs(er.y2 - er.y1))
    ctx.value!.restore()
  }
  ctx.value.restore()
}

const removeBox = (index: number) => {
  pushUndo()
  currentBoxes.value.splice(index, 1)
  if (selectedBoxIndex.value === index) selectedBoxIndex.value = -1
  redrawCanvas()
}

// 快捷键 C：一键清空当前图片上的所有标注框（走 pushUndo，可用 Ctrl+Z 整体撤销）
const clearAllBoxes = () => {
  if (!currentImage.value) return
  const n = currentBoxes.value.length
  if (!n) {
    showToast('这张图上没有标注框', 'info')
    return
  }
  pushUndo()
  currentBoxes.value = []
  selectedBoxIndex.value = -1
  redrawCanvas()
  showToast(`已清空 ${n} 个标注框，Ctrl+Z 可撤销`, 'info')
}

// 撤销/重做
const pushUndo = () => {
  // 走到这里的一定是人工编辑动作（画框/描轮廓/拖拐点/删框/改类等），标记本图已被人工动过
  manualTouched.value = true
  undoStack.value.push(JSON.parse(JSON.stringify(currentBoxes.value)))
  if (undoStack.value.length > 50) undoStack.value.shift()
  redoStack.value = []
  markDirty()
}

const undo = () => {
  if (!undoStack.value.length) return
  // 跳过「与当前态完全相同」的空快照：点住顶点/边中点/矩形角点却没真拖动时，
  // 按下那一刻就压了一层同样的态（grabVertex / grabEdgeVertex / resize 分支）。
  // 不跳过的话用户按一次 Ctrl+Z 画面毫无反应，会以为撤销坏了而连按，
  // 第二下就跳过真正想撤的那步、退回更早的状态（表现为「框突然变样」）。
  const cur = JSON.stringify(currentBoxes.value)
  let snap: BBox[] | undefined
  while (undoStack.value.length) {
    const top = undoStack.value[undoStack.value.length - 1]
    if (JSON.stringify(top) !== cur) { snap = undoStack.value.pop()!; break }
    undoStack.value.pop()
  }
  if (!snap) return   // 全是空快照 = 没有可撤销的实际改动，不动数据也不标脏
  redoStack.value.push(JSON.parse(cur))
  currentBoxes.value = snap
  selectedBoxIndex.value = -1
  redrawCanvas()
  markDirty()
}

const redo = () => {
  if (!redoStack.value.length) return
  const cur = JSON.stringify(currentBoxes.value)
  let snap: BBox[] | undefined
  while (redoStack.value.length) {
    const top = redoStack.value[redoStack.value.length - 1]
    if (JSON.stringify(top) !== cur) { snap = redoStack.value.pop()!; break }
    redoStack.value.pop()
  }
  if (!snap) return
  undoStack.value.push(JSON.parse(cur))
  currentBoxes.value = snap
  selectedBoxIndex.value = -1
  redrawCanvas()
  markDirty()
}

// 修改标注框类别（支持撤销）
const onBoxClassChange = (e: Event, idx: number) => {
  const old = currentBoxes.value[idx].class_id
  const val = Number((e.target as HTMLSelectElement).value)
  if (val === old) return
  pushUndo()
  currentBoxes.value[idx].class_id = val
  redrawCanvas()
}

// 旋转框角度精调：鼠标拖柄摆到 ±1° 很难，给一个数值输入直接定角。
// 语义是「把第 0→1 边摆到指定角度」，所以按当前角与目标角之差绕质心旋转，
// 不重排角点顺序（保持导入时的角点语义，避免长宽被交换）。
const obbAngleText = ref('')
watch(selectedBoxIndex, (i) => {
  const pts = i >= 0 ? obbOf(currentBoxes.value[i]) : null
  obbAngleText.value = pts ? obbAngleDeg(pts).toFixed(1) : ''
})
const commitObbAngle = (idx: number) => {
  const box = currentBoxes.value[idx] as BBox
  const pts = obbOf(box)
  const deg = parseFloat(obbAngleText.value)
  if (!pts || !Number.isFinite(deg)) {
    obbAngleText.value = pts ? obbAngleDeg(pts).toFixed(1) : ''
    return
  }
  const delta = deg - obbAngleDeg(pts)
  if (Math.abs(delta) < 0.05) return
  const rotated = clampObbToImage(rotateObb(pts, delta))
  // 旋出图外被钳成零面积：不压撤销快照、不写回，输入框退回原角度
  if (obbArea(rotated) < 1) {
    showToast('这个角度会把框转出图片外，已还原', 'info')
    obbAngleText.value = obbAngleDeg(pts).toFixed(1)
    return
  }
  pushUndo()
  box.obb = rotated
  syncBBoxFromObb(box)
  obbAngleText.value = obbAngleDeg(rotated).toFixed(1)
  redrawCanvas()
}

// 水平框 → 旋转框（旋转框数据集里，AI 预标注/导入的历史水平框可以一键转成可旋转的四角点）
const convertBoxToObb = (idx: number) => {
  const box = currentBoxes.value[idx] as BBox
  if (obbOf(box)) return
  pushUndo()
  box.obb = rectToObb(box.x1, box.y1, box.x2, box.y2)
  delete (box as any).polygon   // obb 与 polygon 互斥
  selectedBoxIndex.value = idx
  redrawCanvas()
  showToast('已转为旋转框：拖四角改形状，拖顶部圆柄旋转（Shift 每 15° 吸附）', 'success')
}

// 类别颜色：按黄金角在 HSL 色环上均匀分配，肉眼可区分
const assignClassColors = (count: number) => {
  const colors: string[] = []
  for (let i = 0; i < count; i++) {
    colors.push(`hsl(${(i * 137.508) % 360}, 70%, 50%)`)
  }
  return colors
}

// 切换"当前类别"时重绘画布，实现按类别过滤显示框
watch(currentClass, () => {
  redrawCanvas()
})

// 类别列表变化时重新生成颜色
watch(classes, (val) => {
  classColors.value = assignClassColors(val.length)
}, { immediate: true })

// 一键清空当前图片的所有标注（针对误把置信度调成0导致标注过多的情况）
const clearCurrentBoxes = async () => {
  if (!currentBoxes.value.length) return
  if (!(await showConfirm(`确定清空当前图片的 ${currentBoxes.value.length} 个标注框吗？\n\n清空后需点击"保存"才会写入文件。`))) return
  pushUndo()
  currentBoxes.value = []
  redrawCanvas()
}

// 删除当前图片（连同标注 JSON 与同名标签文件，从数据集移除，不可恢复）
const deleteCurrentImage = async () => {
  if (!currentTask.value || !currentImage.value) return
  deletingImage.value = true
  try {
    // 落点按「可见集合」（类别筛选 ∩ 文件名搜索）算，不能用全量 items 下标：
    // 旧实现记录全量下标 idx，删完 items 整体前移一位，同一 idx 落到的是另一张图，
    // 而那张往往被当前筛选挡掉 → 表现为「删完跳到类别以外的图」。
    // 删除后 visibleItems 里原位置上的就是同一类别里的下一张，正是用户期望的落点。
    const pos = visibleIdx.value
    const wasVisible = pos >= 0
    const prevId = currentImage.value.image_id
    // 这张图马上要被删掉，画布上的未保存改动不该再回写：
    // 否则 selectImage 里的 persistAnnotation 会 POST 到已删除的图片（404
    // 或留下指向已删图片的孤立标注文件）。改动本身也随图片一起作废。
    const wasDirty = dirty.value
    dirty.value = false
    clearTimeout(autoSaveTimer.value)

    let res: any
    try {
      res = await deleteTaskImage(currentTask.value, prevId)
    } catch (e) {
      // 删除没成功，图片还在：把未保存状态交还给自动保存，别把用户刚改的框丢了
      if (wasDirty) markDirty()
      throw e
    }
    const removedId = res?.image_id || prevId
    const fallbackIdx = items.value.findIndex(it => it.image_id === removedId)
    items.value = items.value.filter(it => it.image_id !== removedId)

    const list = visibleItems.value   // items 已被替换，这里读到的是删除后重算的集合
    if (items.value.length === 0) {
      currentImage.value = null
      currentBoxes.value = []
      currentSampleType.value = ''
      redrawCanvas()
    } else if (wasVisible && list.length) {
      // 停在原位置（删除后该位置即原下一张）；删的是最后一张则退到新的最后一张
      selectImageByItem(list[Math.min(pos, list.length - 1)])
    } else if (wasVisible) {
      // 当前这类筛选已经删空：不要硬塞一张类别外的图进来（画布与列表会自相矛盾），
      // 清空画布，让列表显示「该筛选条件下没有图片」
      currentImage.value = null
      currentBoxes.value = []
      currentSampleType.value = ''
      redrawCanvas()
      showToast(`「${currentFilterLabel.value}」已无图片：${removedId} 是最后一张`, 'info', 4000)
    } else {
      // 当前图本就被筛选挡住（如搜索命中）：按全量下标就近落位
      selectImage(Math.min(Math.max(fallbackIdx, 0), items.value.length - 1))
    }
    saveAnnotateState()
    showToast(`已删除图片 ${removedId}，当前图片总数：${res.image_count}`, 'success')
  } catch (error: any) {
    showToast('删除图片失败: ' + (error.response?.data?.detail || error.message), 'error')
  } finally {
    deletingImage.value = false
  }
}

// ===== AI 预标注配置 =====
const loadSamConfigAndModels = async () => {
  try {
    const cfg = await getSamConfig()
    samConfig.value = cfg
    // 页面打开时按已保存的形态对齐绘制工具：上次选的是「轮廓·分割」就直接进入描轮廓
    // F-21b：与 watch(samOn) 同口径——非分割任务不得把画布锁进描轮廓模式
    polyDrawMode.value = isSegTask.value && samOn.value
    if (typeof cfg.conf === 'number') aiConf.value = cfg.conf
    if (typeof cfg.iou === 'number') aiIou.value = cfg.iou
  } catch (e: any) {
    console.error('加载 SAM 配置失败:', e)
  }
}

const openModelCfg = async () => {
  try {
    const [cfg, models, trained] = await Promise.all([
      getSamConfig(), getSamModels(), getSamTrainedVersions(currentTask.value || '').catch(() => null),
    ])
    availableModels.value = models
    trainedVersions.value = (trained && trained.versions) || []
    const dets = (cfg.detectors && cfg.detectors.length)
      ? cfg.detectors
      : ((cfg.detector && cfg.detector !== 'none') ? [cfg.detector] : [])
    modelCfg.value.detectors = dets
    modelCfg.value.detector_weights = cfg.detector_weights || 'yolov8s-world.pt'
    // 本库已训模型：没选过或选的那个版本已不存在时，默认帮用户挑第一个（本库优先）
    const savedTid = cfg.trained_model_id || ''
    modelCfg.value.trained_model_id = trainedVersions.value.some((v: any) => v.model_id === savedTid)
      ? savedTid
      : (trainedVersions.value[0]?.model_id || '')
    modelCfg.value.conf = typeof cfg.conf === 'number' ? cfg.conf : 0.25
    modelCfg.value.iou = typeof cfg.iou === 'number' ? cfg.iou : 0.4
    // 分割形态两个开关直接读自 samConfig（与工具条同源），弹窗里改勾选即时反映到工具条
    samConfig.value = cfg
    // 千问是否启用：保留后端现值（可能由接口/批量审核链路开启），或引擎里勾了千问 VL。
    // 不能只按 detectors 推导——否则用户在弹窗点保存会把 curl 写入的 qwen_enabled:true
    // 冲成 false，导致批量审核直接报「千问未启用」。
    modelCfg.value.qwen_enabled = !!cfg.qwen_enabled || dets.includes('qwen_vl')
    modelCfg.value.qwen_backend = cfg.qwen_backend || 'ollama'
    modelCfg.value.qwen_endpoint = cfg.qwen_endpoint || 'http://localhost:11434'
    modelCfg.value.qwen_model = cfg.qwen_model || 'qwen3-vl:4b-instruct'
    modelCfg.value.qwen_api_key = cfg.qwen_api_key || ''
    modelCfg.value.qwen_timeout = cfg.qwen_timeout ?? 90
    modelCfg.value.qwen_mock = !!cfg.qwen_mock
    modelCfg.value.qwen_keep_alive = cfg.qwen_keep_alive || '5m'
    modelCfg.value.qwen_num_parallel = typeof cfg.qwen_num_parallel === 'number' ? cfg.qwen_num_parallel : 1
    modelCfg.value.qwen_image_max_side = typeof cfg.qwen_image_max_side === 'number' ? cfg.qwen_image_max_side : 1024
    modelCfg.value.qwen_verify_enabled = cfg.qwen_verify_enabled !== false
    modelCfg.value.qwen_audit_draw_boxes = cfg.qwen_audit_draw_boxes !== false
    modelCfg.value.qwen_audit_enabled = cfg.qwen_audit_enabled !== false
    modelCfg.value.qwen_audit_batch = cfg.qwen_audit_batch === true
    modelCfg.value.qwen_audit_prompt_template = cfg.qwen_audit_prompt_template || ''
    // ---- 批次4a：分类审核配置区回显（契约 §3 全表 13 键；只读回显，不写检测键）----
    modelCfg.value.qwen_classify_enabled = cfg.qwen_classify_enabled === true
    modelCfg.value.qwen_classify_prompt_template = cfg.qwen_classify_prompt_template || ''
    modelCfg.value.qwen_classify_verify_prompt_template = cfg.qwen_classify_verify_prompt_template || ''
    modelCfg.value.qwen_classify_confidence_threshold =
      typeof cfg.qwen_classify_confidence_threshold === 'number' ? cfg.qwen_classify_confidence_threshold : 0.75
    modelCfg.value.qwen_classify_pause_failure_ratio =
      typeof cfg.qwen_classify_pause_failure_ratio === 'number' ? cfg.qwen_classify_pause_failure_ratio : 0.1
    modelCfg.value.qwen_classify_retention_days =
      typeof cfg.qwen_classify_retention_days === 'number' ? cfg.qwen_classify_retention_days : 180
    modelCfg.value.qwen_classify_backend = cfg.qwen_classify_backend || ''
    modelCfg.value.qwen_classify_endpoint = cfg.qwen_classify_endpoint || ''
    modelCfg.value.qwen_classify_model = cfg.qwen_classify_model || ''
    modelCfg.value.qwen_classify_api_key = cfg.qwen_classify_api_key || ''
    modelCfg.value.qwen_classify_timeout = cfg.qwen_classify_timeout ?? null
    modelCfg.value.qwen_classify_mock = cfg.qwen_classify_mock === true
    modelCfg.value.qwen_classify_mock_map_text = JSON.stringify(cfg.qwen_classify_mock_map || {}, null, 2)
    // 批次4b：分类版本下拉仅 task=classify 且有 best.pt；不作为全局配置保存
    if (isClassifyTask.value) {
      await loadPreVersions()
      modelCfg.value.preClasses = (modelCfg.value.preClasses || []).filter((c: string) => clsClassNames.value.includes(c))
    }
    showModelCfg.value = true
  } catch (e: any) {
    if (!e?.__toastShown) showToast('读取 AI 标注配置失败: ' + (e.response?.data?.detail || e.message), 'error', 4000)
  }
}

// 取消/关闭弹窗：形态两个开关是即时生效的本地状态，这里回读后端，未保存的勾选不落到工具条
const closeModelCfg = async () => {
  showModelCfg.value = false
  try { samConfig.value = await getSamConfig() } catch { /* 回读失败不影响关闭 */ }
}

// 数字输入框清空会得到 ''，直接 POST 会被 Pydantic 判 422。
// 统一转 Number；空串/null/NaN 回退默认值，保证配置接口永远收到合法数字。
const numOr = (v: any, fallback: number): number => {
  if (v === '' || v === null || v === undefined) return fallback
  const n = Number(v)
  return Number.isFinite(n) ? n : fallback
}
// 把 FastAPI 422 的 detail 数组转成可读文本（旧版直接拼对象 → [object Object]）
const errText = (e: any): string => {
  const d = e?.response?.data?.detail
  if (Array.isArray(d)) {
    return d.map((x: any) => {
      const loc = Array.isArray(x?.loc) ? x.loc.slice(1).join('.') : ''
      return `${loc ? loc + ': ' : ''}${x?.msg || JSON.stringify(x)}`
    }).join('；')
  }
  if (d && typeof d === 'object') return JSON.stringify(d)
  return String(d || e?.message || '未知错误')
}

const saveModelCfg = async () => {
  try {
    // ---- 批次4a：分类数据集走独立保存分支——只提交 qwen_classify_* 13 键（POST /sam/config
    //      为 exclude_unset 部分更新），绝不携带/覆盖任何检测 qwen_* 键与检测引擎配置 ----
    if (isClassifyTask.value) {
      let mockMap: Record<string, any> = {}
      const rawMap = String(modelCfg.value.qwen_classify_mock_map_text || '').trim()
      if (rawMap) {
        try {
          const parsed = JSON.parse(rawMap)
          if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) throw new Error('not-object')
          mockMap = parsed
        } catch {
          showToast('模拟结果注入表不是合法 JSON 对象，请检查后再保存', 'error', 5000)
          return
        }
      }
      await updateSamConfig({
        qwen_classify_enabled: !!modelCfg.value.qwen_classify_enabled,
        qwen_classify_prompt_template: modelCfg.value.qwen_classify_prompt_template || '',
        qwen_classify_verify_prompt_template: modelCfg.value.qwen_classify_verify_prompt_template || '',
        qwen_classify_confidence_threshold: numOr(modelCfg.value.qwen_classify_confidence_threshold, 0.75),
        qwen_classify_pause_failure_ratio: numOr(modelCfg.value.qwen_classify_pause_failure_ratio, 0.1),
        qwen_classify_retention_days: Math.round(numOr(modelCfg.value.qwen_classify_retention_days, 180)),
        qwen_classify_backend: modelCfg.value.qwen_classify_backend || '',
        qwen_classify_endpoint: modelCfg.value.qwen_classify_endpoint || '',
        qwen_classify_model: modelCfg.value.qwen_classify_model || '',
        qwen_classify_api_key: modelCfg.value.qwen_classify_api_key || '',
        // 超时留空 = null（后端按 None 忽略 = 复用全局），清空不会被误写成 0
        qwen_classify_timeout: modelCfg.value.qwen_classify_timeout === '' || modelCfg.value.qwen_classify_timeout === null
          ? null : Math.round(numOr(modelCfg.value.qwen_classify_timeout, 90)),
        qwen_classify_mock: !!modelCfg.value.qwen_classify_mock,
        qwen_classify_mock_map: mockMap,
      })
      samConfig.value = await getSamConfig()
      showModelCfg.value = false
      showToast('分类审核配置已保存并生效', 'success')
      return
    }
    if (!modelCfg.value.detectors.length) {
      showToast('请至少勾选一个检测引擎', 'info', 4000)
      return
    }
    // 勾了「本库已训模型」却没选版本 = 这个引擎永远出不了框，保存前先拦住
    if (modelCfg.value.detectors.includes('trained_model') && !modelCfg.value.trained_model_id) {
      showToast('请为「本库已训模型」选择一个模型版本（列表为空说明这个库还没训练过）', 'info', 4000)
      return
    }
    await updateSamConfig({
      detectors: [...modelCfg.value.detectors],
      detector: modelCfg.value.detectors[0],   // 兼容旧字段（批量兜底重试等仍引用）
      detector_weights: modelCfg.value.detector_weights,
      trained_model_id: modelCfg.value.trained_model_id || '',
      // 数字输入框被清空会得到 ''，Pydantic 无法把 '' 转 int/float → 422。
      // 统一 Number() 强转 + 空值/NaN 回退默认，避免弹窗保存报 [object Object]。
      conf: numOr(modelCfg.value.conf, 0.25),
      iou: numOr(modelCfg.value.iou, 0.4),
      // 分割轮廓开关：单图 AI 与批量各一个（关掉即只出方框，不跑 SAM 所以更快）
      // 取自 samConfig（与工具条同一份数据），不会把工具条刚切好的形态覆盖回去
      sam_enabled: samEnabledModel.value,
      batch_sam_enabled: batchSamModel.value,
      // 保留后端现值 OR 引擎勾选：批量 L2 审核依赖 qwen_enabled，但不要求
      // 把千问挂成检测引擎，故不能因「没勾 qwen_vl」就把开关关掉。
      qwen_enabled: !!modelCfg.value.qwen_enabled || modelCfg.value.detectors.includes('qwen_vl'),
      qwen_backend: modelCfg.value.qwen_backend,
      qwen_endpoint: modelCfg.value.qwen_endpoint,
      qwen_model: modelCfg.value.qwen_model,
      qwen_api_key: modelCfg.value.qwen_api_key,
      qwen_timeout: numOr(modelCfg.value.qwen_timeout, 90),
      qwen_mock: !!modelCfg.value.qwen_mock,
      qwen_keep_alive: modelCfg.value.qwen_keep_alive,
      qwen_num_parallel: numOr(modelCfg.value.qwen_num_parallel, 1),
      qwen_image_max_side: numOr(modelCfg.value.qwen_image_max_side, 1024),
      qwen_verify_enabled: !!modelCfg.value.qwen_verify_enabled,
      qwen_audit_draw_boxes: !!modelCfg.value.qwen_audit_draw_boxes,
      qwen_audit_enabled: !!modelCfg.value.qwen_audit_enabled,
      qwen_audit_batch: !!modelCfg.value.qwen_audit_batch,
      qwen_audit_prompt_template: modelCfg.value.qwen_audit_prompt_template || '',
    })
    // 同步页面阈值并刷新本地配置
    aiConf.value = modelCfg.value.conf
    aiIou.value = modelCfg.value.iou
    samConfig.value = await getSamConfig()
    showModelCfg.value = false
    showToast('AI 标注模型配置已保存并生效', 'success')
  } catch (e: any) {
    if (!e?.__toastShown) showToast('保存 AI 标注配置失败: ' + errText(e), 'error', 5000)
  }
}

// 计算两个框的 IoU（交并比），用于去重
const iou = (a: any, b: any) => {
  const x1 = Math.max(a.x1, b.x1)
  const y1 = Math.max(a.y1, b.y1)
  const x2 = Math.min(a.x2, b.x2)
  const y2 = Math.min(a.y2, b.y2)
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1)
  const areaA = (a.x2 - a.x1) * (a.y2 - a.y1)
  const areaB = (b.x2 - b.x1) * (b.y2 - b.y1)
  const union = areaA + areaB - inter
  return union > 0 ? inter / union : 0
}

const runAutoLabel = async () => {
  if (!currentTask.value || !currentImage.value) return
  // 若正在标注中，再次点击则询问是否取消
  if (aiLabeling.value) {
    if (!(await showConfirm('是否取消当前 AI 标注？'))) return
    aiAbortCtrl.value?.abort()
    aiLabeling.value = false
    aiAbortCtrl.value = null
    return
  }
  if (!classes.value.length) {
    showToast('请先设置类别', 'info', 4000)
    return
  }
  aiLabeling.value = true
  aiAbortCtrl.value = new AbortController()
  try {
    const result = await autoLabelImage(
      currentTask.value,
      currentImage.value.image_id,
      classes.value,
      aiConf.value,
      buildPrompts(classes.value.map((c: any) => (typeof c === 'string' ? c : c.name))),
      aiAbortCtrl.value.signal
    )
    if (result.error) {
      showToast('AI 预标注失败: ' + result.error, 'error', 4000)
      return
    }
    const auditMap = new Map<number, any>()
    ;(result.audit?.box_reviews || []).forEach((r: any) => auditMap.set(r.box_id, r))
    const aiBoxes = (result.boxes || [])
      .map((b: any) => {
        // F-21b：非分割任务丢 polygon，polygon-only 框现算外接矩形（gateAiBox）
        const g = gateAiBox(b)
        return g ? {
          class_id: b.class_id,
          ...g,
          source: b.source || 'ai',
          box_id: b.box_id != null ? b.box_id : undefined
        } : null
      })
      .filter((x: any) => x !== null)
    // 按 IoU 去重：与已有任意类别框重叠 >=0.5 的视为同一目标，避免重复标注（含跨类别）
    const newAiBoxes = aiBoxes.filter(
      (ab: any) => !currentBoxes.value.some((cb: any) => iou(cb, ab) >= 0.5)
    )
    // 把对应审核结论（box_id 映射回预标注下标）粘到新增框上，供画布/列表渲染；box_id 不落盘
    newAiBoxes.forEach((ab: any) => {
      if (ab.box_id != null) {
        const r = auditMap.get(ab.box_id)
        if (r) ab.audit = { ...r }
      }
      delete ab.box_id
    })
    currentBoxes.value.push(...newAiBoxes)
    if (newAiBoxes.length > 0) {
      currentImageHasAi.value = true
      markDirty()
    }
    // 持有审核汇总（统计 + 漏标补框），面板与画布虚线框据此渲染
    imageAudit.value = result.audit && result.audit.ok ? result.audit : null
    redrawCanvas()
    const st = imageAudit.value?.stats
    if (st) {
      const j = (x: any) => x || 0
      const parts: string[] = []
      if (j(st.keep)) parts.push(`通过 ${j(st.keep)}`)
      if (j(st.modify)) parts.push(`待修正 ${j(st.modify)}`)
      if (j(st.reject)) parts.push(`建议删除 ${j(st.reject)}`)
      if (j(st.split)) parts.push(`粘连 ${j(st.split)}`)
      if (j(st.missed)) parts.push(`漏标 ${j(st.missed)}`)
      if (j(st.suggested)) parts.push(`建议框 ${j(st.suggested)}`)
      showToast(`L2 审核：${parts.join(' · ') || '全部通过'}`, parts.length ? 'info' : 'success')
    }
    if (!aiBoxes.length) {
      showToast('未检测到目标，可调低置信度重试', 'info', 4000)
    } else if (!newAiBoxes.length) {
      showToast(`检测到 ${aiBoxes.length} 个目标，但均与已有标注重复，未新增`, 'info', 4000)
    }
  } catch (e: any) {
    if (e?.code === 'ERR_CANCELED' || e?.message === 'canceled') {
      showToast('已取消 AI 标注', 'info', 4000)
    } else {
      if (!e?.__toastShown) showToast('AI 预标注失败: ' + (e.response?.data?.detail || e.message), 'error', 4000)
    }
  } finally {
    aiLabeling.value = false
    aiAbortCtrl.value = null
  }
}

// ===== 千问 L2 审核（设计文档 §6.2.2/§6.3）=====
// 审核结论按 box_id（= 提交审核时的数组下标）回写；reject 红框 / modify 橙框 / keep 绿框 / split 黄框，
// missed_targets 蓝虚线框可一键补标；label_errors 一键修正类别，tags（#occluded/#blur/#compliance_issue）随框显示。
const applyAudit = (audit: any) => {
  imageAudit.value = audit && audit.ok ? audit : null
  if (audit && !audit.ok) {
    showToast('AI 审核失败: ' + (audit.error || '未知异常'), 'error', 4000)
    return
  }
  const map = new Map<number, any>()
  ;(audit?.box_reviews || []).forEach((r: any) => map.set(r.box_id, r))
  currentBoxes.value.forEach((b: any, idx: number) => {
    const r = map.get(idx)
    if (r) b.audit = { ...r }
    else delete b.audit
  })
  redrawCanvas()
  const st = imageAudit.value?.stats
  if (st) {
    const j = (x: any) => x || 0
    const parts: string[] = []
    if (j(st.keep)) parts.push(`通过 ${j(st.keep)}`)
    if (j(st.modify)) parts.push(`待修正 ${j(st.modify)}`)
    if (j(st.reject)) parts.push(`建议删除 ${j(st.reject)}`)
    if (j(st.split)) parts.push(`粘连 ${j(st.split)}`)
    if (j(st.missed)) parts.push(`漏标 ${j(st.missed)}`)
    if (j(st.suggested)) parts.push(`建议框 ${j(st.suggested)}`)
    showToast(`L2 审核：${parts.join(' · ') || '全部通过'}`, parts.length ? 'info' : 'success')
  }
}

// 手动审核当前图（⋯更多 → AI 审核当前图）：把画布上当前框发给千问审核，未保存也可审
const auditCurrentImage = async () => {
  if (!currentTask.value || !currentImage.value) return
  if (!currentBoxes.value.length) {
    showToast('当前图片没有标注框，无法审核', 'info', 4000)
    return
  }
  auditing.value = true
  try {
    const res = await auditImage(
      currentTask.value,
      currentImage.value.image_id,
      currentBoxes.value.map((b: any) => ({
        class_id: b.class_id, x1: b.x1, y1: b.y1, x2: b.x2, y2: b.y2
      }))
    )
    if (res.message && !res.audit) {
      showToast(res.message, 'info', 4000)
      return
    }
    applyAudit(res.audit)
  } catch (e: any) {
    if (!e?.__toastShown) showToast('AI 审核失败: ' + (e.response?.data?.detail || e.message), 'error', 4000)
  } finally {
    auditing.value = false
  }
}

// 问题图片检索：列出任务中带审核异议（reject/modify/split）的图片，点击直达
const openAuditIssues = async () => {
  if (!currentTask.value) return
  auditIssuesOpen.value = true
  await refreshAuditIssues()
}

const refreshAuditIssues = async () => {
  if (!currentTask.value) return
  loadingIssueList.value = true
  try {
    const res = await listAuditIssues(currentTask.value)
    auditIssues.value = res?.issues || []
  } catch (e: any) {
    if (!e?.__toastShown) showToast('加载审核问题列表失败: ' + (e.response?.data?.detail || e.message), 'error', 4000)
  } finally {
    loadingIssueList.value = false
  }
}

const gotoIssueImage = (imageId: string) => {
  const idx = items.value.findIndex((it: any) => it.image_id === imageId)
  if (idx < 0) return
  auditIssuesOpen.value = false
  selectImage(idx)
}

// 审核建议的漏标补框：一键添加为新标注框
const addMissedTarget = (mt: any) => {
  pushUndo()
  currentBoxes.value.push({
    class_id: mt.class_id, x1: mt.x1, y1: mt.y1, x2: mt.x2, y2: mt.y2,
    source: 'ai_audit'
  })
  currentImageHasAi.value = true
  markDirty()
  redrawCanvas()
  if (imageAudit.value) {
    imageAudit.value.missed_targets = (imageAudit.value.missed_targets || []).filter(
      (m: any) => m !== mt
    )
    if (imageAudit.value.stats) imageAudit.value.stats.missed = imageAudit.value.missed_targets.length
  }
  showToast(`已补标：${classes.value[mt.class_id] || mt.class_id}`, 'success')
}

// 一键采纳"建议类别"（label_errors 修正）
const fixBoxClass = (idx: number) => {
  const b = currentBoxes.value[idx]
  if (!b?.audit || b.audit.suggested_class_id == null) return
  pushUndo()
  b.class_id = b.audit.suggested_class_id
  delete b.audit
  redrawCanvas()
  showToast(`已修正类别为：${classes.value[b.class_id] || b.class_id}`, 'success')
}

// 一键采纳"建议框"（modify 修正）：用模型给的贴合框替换当前框坐标。
// 采纳后清掉 audit（与 fixBoxClass 同范式）——结论已落实，不再当待办；可 Ctrl+Z 撤销。
const adoptSuggestedBox = (idx: number) => {
  const b = currentBoxes.value[idx]
  const sb = b?.audit?.suggested_bbox
  if (!sb || !(sb.x2 > sb.x1 && sb.y2 > sb.y1)) return
  pushUndo()
  b.x1 = sb.x1; b.y1 = sb.y1; b.x2 = sb.x2; b.y2 = sb.y2
  // 建议框是矩形修正，原分割轮廓不再适用（轮廓还留着会画成旧形状）
  delete b.polygon
  delete b.audit
  redrawCanvas()
  showToast('已采纳建议框（Ctrl+Z 可撤销）', 'success')
}

// 一键采纳"拆分子框"（split 修正）：粘连大框换成模型给的各独立目标框。
// 原框被替换（不是追加），类别沿用原框；同样清 audit、可撤销。
const adoptSubBoxes = (idx: number) => {
  const b = currentBoxes.value[idx]
  const subs = b?.audit?.sub_bboxes
  if (!Array.isArray(subs) || subs.length < 2) return
  pushUndo()
  const news = subs
    .filter((s: any) => s && s.x2 > s.x1 && s.y2 > s.y1)
    .map((s: any) => ({ class_id: b.class_id, x1: s.x1, y1: s.y1, x2: s.x2, y2: s.y2, source: 'ai_audit' }))
  if (news.length < 2) {
    showToast('子框数据不完整，未拆分', 'info', 4000)
    return
  }
  currentBoxes.value.splice(idx, 1, ...news)
  selectedBoxIndex.value = -1
  redrawCanvas()
  showToast(`已拆分为 ${news.length} 个框（Ctrl+Z 可撤销）`, 'success')
}

// 待采纳的建议框数（modify 的贴合框 + split 的子框组），面板统计用
const auditSuggestCount = computed(() =>
  currentBoxes.value.filter((b: any) => b.audit?.suggested_bbox || (b.audit?.sub_bboxes?.length >= 2)).length
)

// 一键删除被审核拒绝的框（reject / label_error / merged-reject）
const auditRejectCount = computed(() =>
  currentBoxes.value.filter((b) => b.audit && b.audit.action === 'reject').length
)

const removeRejectedBoxes = async () => {
  const n = auditRejectCount.value
  if (!n) return
  if (!(await showConfirm(`${n} 个审核拒绝的框将被删除，是否继续？`))) return
  pushUndo()
  currentBoxes.value = currentBoxes.value.filter((b: any) => !(b.audit && b.audit.action === 'reject'))
  redrawCanvas()
  markDirty()
  showToast(`已删除 ${n} 个审核拒绝的框`, 'success')
}

// 清除审核标记：保留框，去掉颜色/标签/漏标虚线
const clearAudit = () => {
  currentBoxes.value.forEach((b: any) => delete b.audit)
  imageAudit.value = null
  redrawCanvas()
  showToast('已清除 AI 审核标记（标注框保留）', 'info')
}

const runBatchLabel = async () => {
  if (!currentTask.value) return
  if (!classes.value.length) {
    showToast('请先设置类别', 'info', 4000)
    return
  }
  if (!(await showConfirm(`确认对 ${items.value.length} 张图片执行批量 AI 预标注？已标注的类别不会被覆盖，仅会为尚未标注的新类别追加检测框。`))) return
  try {
    const result = await startBatchLabel(
      currentTask.value,
      classes.value,
      aiConf.value,
      buildPrompts(classes.value.map((c: any) => (typeof c === 'string' ? c : c.name)))
    )
    batchId.value = result.batch_id
    batchProgress.value = { status: 'running', total: result.total, done: 0, boxes_written: 0, current_image: '' }
    pollBatch()
  } catch (e: any) {
    if (!e?.__toastShown) showToast('启动批量预标注失败: ' + (e.response?.data?.detail || e.message), 'error', 4000)
  }
}

const pollBatch = async () => {
  if (!batchId.value) return
  let res: any
  try {
    res = await getBatchProgress(batchId.value)
  } catch {
    batchTimer.value = setTimeout(pollBatch, 2000)
    return
  }
  if (!res) {
    // 批量任务不存在（例如后端重启导致内存任务丢失），已标注的图片已保存，不丢数据
    batchId.value = null
    batchProgress.value = null
    saveAnnotateState()
    showToast('批量预标注任务已中断（可能因后端重启），之前已完成图片的标注已保存。', 'info', 4000)
    await loadTaskItems()
    return
  }
  batchProgress.value = res
  // 批量增量刷新：只更新左侧列表的标注状态徽标/计数，**绝不重载当前画布**
  // （避免打断正在进行的标注）。当前图被批量写入后，切走再切回时
  // selectImage 会自然加载最新标注，无需主动刷新。
  if (Array.isArray(res.annotated_images) && res.annotated_images.length) {
    const written = new Set<string>(res.annotated_images)
    for (const it of items.value) {
      if (written.has(it.image_id) && !it.annotated) {
        it.annotated = true
        it.ai_annotated = true
      }
    }
  }
  if (res.status === 'done') {
    batchId.value = null
    saveAnnotateState()
    const annotated = res.summary?.annotated ?? res.boxes_written ?? 0
    const retried = res.retried || 0
    const skipped = (res.skipped_candidates || []).length
    let msg = `批量预标注完成！共标注 ${annotated} 张图片`
    if (retried > 0) msg += `\n其中 ${retried} 张通过降阈值/双引擎兜底补标成功`
    if (skipped > 0) msg += `\n仍有 ${skipped} 张两次兜底都未检出目标（可能需要人工复核或调整类别）`
    const au = res.audit
    if (au) {
      msg += `\nL2 审核: ${au.checked} 图 / ${au.boxes} 框`
      msg += ` · 通过 ${au.stats.keep} · 待修正 ${au.stats.modify} · 建议删除 ${au.stats.reject} · 粘连 ${au.stats.split} · 漏标 ${au.stats.missed}`
      if (au.errors > 0) msg += `（${au.errors} 张审核失败）`
    }
    showToast(msg, 'info', 5000)
    await loadTaskItems()
  } else if (res.status === 'cancelled') {
    batchId.value = null
    saveAnnotateState()
    const done = res.done || 0
    const annotated = res.annotated_images ?? done
    showToast(`批量预标注已取消，已标注 ${annotated} 张图片`, 'info', 4000)
    await loadTaskItems()
  } else if (res.status === 'error') {
    batchId.value = null
    saveAnnotateState()
    showToast('批量预标注出错: ' + (res.error || '未知错误'), 'error', 4000)
  } else {
    saveAnnotateState()
    batchTimer.value = setTimeout(pollBatch, 1500)
  }
}

// 一键清除本任务所有 AI 预标注（误标过多时清理重标）
const clearAllAiLabels = async () => {
  if (!currentTask.value) return
  if (!(await showConfirm(`确定清除本任务全部 ${counts.value.ai} 张 AI 预标注图片吗？\n将删除这些图片的标注（含之后人工修改），不可恢复。`))) return
  try {
    const res = await clearAiAnnotations(currentTask.value)
    showToast(`已清除 ${res.removed ?? 0} 张图片的 AI 标注，可重新标注`, 'info', 4000)
    await loadTaskItems()
    if (currentImage.value?.annotated) {
      await loadExistingAnnotation()
    } else {
      currentBoxes.value = []
      currentImageHasAi.value = false
      loadImageToCanvas()
    }
  } catch (e: any) {
    if (!e?.__toastShown) showToast('清除失败: ' + (e.response?.data?.detail || e.message), 'error', 4000)
  }
}

// 一键清除本数据集全部标注（AI 标注 + 人工标注一视同仁）
// 后端在清空前会把 annotations/*.json、labels/*.txt、meta.json 打包备份，误清可解压回退；
// 已封板 / 已入桶 / 已归档的数据集会被后端拒绝（400）。
const clearAllLabels = async () => {
  if (!currentTask.value || clearingAll.value) return
  const ok = await showConfirm(
    `将清空本数据集全部 ${counts.value.annotated} 张已标注图片的标注框：\n` +
      'AI 预标注与人工标注一视同仁，全部删除。\n\n' +
      '· 清空前后端会自动打包备份，误清可解压回退\n' +
      '· 样本类型标记（正常/困难/背景）保留，只清框\n' +
      '· 派生的 YOLO txt 标签同步删除，避免两份真相\n' +
      '· 数据集的审核通过状态会回退，需重新复核\n' +
      '· 已封板 / 已入桶 / 已归档的数据集不允许执行\n\n' +
      '是否继续？',
    '清除全部标注'
  )
  if (!ok) return
  const word = await showPrompt('此操作影响整个数据集，请输入「删除」以最终确认：', '', '二次确认')
  if (word === null) return
  if (word.trim() !== '删除') {
    await showAlert('输入不匹配，已取消清除全部标注', '已取消')
    return
  }
  clearingAll.value = true
  try {
    const res = await clearAllAnnotations(currentTask.value)
    await showAlert(
      `已清除 ${res.cleared_images ?? 0} 张图片、${res.cleared_boxes ?? 0} 个标注框` +
        (res.removed_label_files ? `，并删除 ${res.removed_label_files} 个派生 YOLO 标签文件` : '') +
        `\n\n备份文件：${res.backup || '（无可备份内容，未生成）'}`,
      '清除完成'
    )
    await loadTaskItems()
    currentBoxes.value = []
    currentImageHasAi.value = false
    dirty.value = false
    manualTouched.value = false
    loadImageToCanvas()
  } catch (e: any) {
    await showAlert('清除失败: ' + (e.response?.data?.detail || e.message), '错误')
  } finally {
    clearingAll.value = false
  }
}

// 一键清理本任务全部图片的高度重合标注框（历史遗留重叠框统一根治，对所有检测模型生效）
const cleanOverlaps = async () => {
  if (!currentTask.value) return
  if (!(await showConfirm(
    '将对本任务全部图片执行重叠框清理：\n' +
    '1. 跨类别高度重合（IoU≥0.5）只保留一个\n' +
    '2. 同类高度重叠/紧邻的框合并\n\n' +
    '此操作会覆盖图片标注，不可恢复，是否继续？'
  ))) return
  try {
    const res = await cleanTaskOverlaps(currentTask.value)
    showToast(`清理完成：${res.images_cleaned ?? 0} 张图片、${res.boxes_removed ?? 0} 个重叠框被清理`, 'info', 4000)
    await loadTaskItems()
    if (currentImage.value?.annotated) {
      await loadExistingAnnotation()
    } else {
      currentBoxes.value = []
      currentImageHasAi.value = false
      loadImageToCanvas()
    }
  } catch (e: any) {
    if (!e?.__toastShown) showToast('清理失败: ' + (e.response?.data?.detail || e.message), 'error', 4000)
  }
}

// 清洗审核结论：二审结束后手动点，只丢掉「已处理」的（已补上的漏标、已采纳的类别建议），
// 未处理的（真漏标、待修正判定）原样保留，避免把真待办一起清掉。
const cleanAuditMetaNow = async () => {
  if (!currentTask.value) return
  if (!(await showConfirm(
    '将清洗本任务全部图片的审核结论，规则：\n' +
    '1. 漏标建议：该位置已有框与它重叠（IoU≥0.5 或覆盖≥80%）→ 视为已补上，删掉这条建议\n' +
    '2. 类别建议：当前框类别已等于 AI 建议 → 视为已采纳，去掉建议按钮\n' +
    '3. 没处理的（真漏标、待修正/建议删除的判定）一律保留，不会误清\n\n' +
    '清空前会自动打包备份，误清可解压回退。\n' +
    '建议先二审完再点，是否继续？'
  ))) return
  cleaningAudit.value = true
  try {
    const res = await cleanAuditMeta(currentTask.value)
    await showAlert(
      `已清洗 ${res.cleaned_images ?? 0} 张图片\n` +
        `· 移除已补上的漏标建议：${res.removed_missed ?? 0} 条\n` +
        `· 移除已采纳的类别建议：${res.removed_suggestions ?? 0} 个\n\n` +
        `备份文件：${res.backup || '（无审核结论，未生成）'}`,
      '清洗完成'
    )
    // 重载当前图：结论变了，面板和画布虚线要一起刷新
    if (currentImage.value?.annotated) {
      await loadExistingAnnotation()
    } else {
      imageAudit.value = null
      redrawCanvas()
    }
    await loadTaskItems()
  } catch (e: any) {
    if (!e?.__toastShown) showAlert('清洗失败: ' + (e.response?.data?.detail || e.message), '错误')
  } finally {
    cleaningAudit.value = false
  }
}

const stopBatch = async () => {
  if (!batchId.value) return
  try {
    await stopBatchLabel(batchId.value)
    // 提示已标注的图片数量后清理本地状态
    const done = batchProgress.value?.done || 0
    const annotated = batchProgress.value?.annotated_images ?? done
    batchId.value = null
    batchProgress.value = null
    saveAnnotateState()
    showToast(`批量预标注已取消，已标注 ${annotated} 张图片`, 'info', 4000)
    await loadTaskItems()
  } catch (e: any) {
    // 任务不存在（例如后端重启后内存任务清空），清理本地状态并友好提示
    if (e.response?.status === 404) {
      batchId.value = null
      batchProgress.value = null
      saveAnnotateState()
      showToast('预标注任务已不存在（可能已重启），已停止', 'info', 4000)
      return
    }
    if (!e?.__toastShown) showToast('停止失败: ' + (e.response?.data?.detail || e.message), 'error', 4000)
  }
}

// ===== 批量 L2 审核（审已有标注，结论写回每图 JSON，双维度分类供人工二审）=====
const runAuditBatch = async () => {
  if (!currentTask.value) return
  if (!(await showConfirm(
    `确认对 ${items.value.length} 张图片执行批量 L2 审核？\n` +
    '· 只对已有标注框做语义二审（漏标/粘连/标签错误/框质量/合规），不改框本身\n' +
    '· 结论写回每图 JSON（框级 box.audit + 图级 audit_meta），供你人工二审\n' +
    '· 默认 16 路并发（全平台共享上限，多人同开自动排队）；1 万张约 30 分~2 小时\n' +
    '· 中途可「停止」，已完成图片的审核结论已落盘，可继续'
  ))) return
  try {
    const result = await auditBatchStart(currentTask.value, 16)
    clearAuditBatchTimer()
    auditPollToken += 1
    auditBatchSettled.value = false
    auditStopping.value = false
    auditBatchId.value = result.batch_id
    if (result.reused) {
      // 同任务已有别人（或自己另一台设备）发起的审核批次：不另起一批，直接围观进度。
      // 进度不置 0，先拉一次真实状态，避免显示「0/N」倒退。
      showToast('该任务已有批量审核正在进行，已接入同一批次的进度（不会重复审核）', 'info', 5000)
      try {
        const st = await getBatchProgress(result.batch_id)
        auditBatchProgress.value = st
      } catch {
        auditBatchProgress.value = { status: 'running', total: result.total, done: 0, current_image: '' }
      }
    } else {
      auditBatchProgress.value = { status: 'running', total: result.total, done: 0, current_image: '' }
    }
    pollAuditBatch()
  } catch (e: any) {
    if (!e?.__toastShown) showToast('启动批量审核失败: ' + (e.response?.data?.detail || e.message), 'error', 4000)
  }
}

const pollAuditBatch = async () => {
  if (!auditBatchId.value || auditBatchSettled.value) return
  const token = auditPollToken
  const batchId = auditBatchId.value
  let res: any
  try {
    res = await getBatchProgress(batchId)  // 复用 /sam/batch/{id}
  } catch (e: any) {
    // 代号变了（已停止/已收尾/已重启新一轮）→ 这次响应作废，别再排下一次
    if (token !== auditPollToken || auditBatchSettled.value) return
    if (e?.response?.status === 404) {
      // 后端重启导致内存批次丢失：已写回的结论不丢，直接收尾，不能无限重试
      settleAuditBatch()
      showToast('批量审核任务已中断（可能因后端重启），已完成图片的审核结论已保存。', 'info', 4000)
      refreshAuditClassify()
      return
    }
    clearAuditBatchTimer()
    auditBatchTimer.value = setTimeout(pollAuditBatch, 2000)
    return
  }
  // 在飞期间用户点了停止 / 批次已收尾 → 丢弃这次结果（否则 running 被写回，按钮又转）
  if (token !== auditPollToken || auditBatchSettled.value || auditBatchId.value !== batchId) return
  if (!res) {
    // 批量审核任务不存在（例如后端重启导致内存任务丢失），已写回的审核结论已保存，不丢数据
    settleAuditBatch()
    showToast('批量审核任务已中断（可能因后端重启），已完成图片的审核结论已保存。', 'info', 4000)
    refreshAuditClassify()  // 不重载列表：标注数据未变，保住当前图与筛选
    return
  }
  auditBatchProgress.value = res
  if (res.status === 'done') {
    settleAuditBatch()
    const st = res.audit?.stats || {}
    const checked = res.audit?.checked ?? res.result_summary?.checked ?? 0
    const boxes = res.audit?.boxes ?? res.result_summary?.boxes ?? 0
    const errs = res.audit?.errors ?? res.result_summary?.errors ?? 0
    const skipped = res.audit?.skipped_no_box ?? 0
    let msg = `批量审核完成！共审 ${checked} 张图 / ${boxes} 框`
    msg += `\n通过 ${st.keep || 0} · 待修正 ${st.modify || 0} · 建议删除 ${st.reject || 0} · 粘连 ${st.split || 0} · 漏标 ${st.missed || 0}`
    if (skipped > 0) msg += `\n无框跳过 ${skipped} 张`
    if (errs > 0) {
      msg += `\n失败 ${errs} 张`
      const why = res.audit?.last_error
      if (why) msg += `\n原因：${why}`
    }
    // 一张都没审成时不能报「完成」，那会让人以为任务正常结束
    if (checked === 0) {
      msg = `批量审核未产生任何结论（共处理 ${res.done || 0} 张）` +
            (skipped > 0 ? `\n无框跳过 ${skipped} 张` : '') +
            (errs > 0 ? `\n失败 ${errs} 张` : '') +
            (res.audit?.last_error ? `\n原因：${res.audit.last_error}` : '') +
            `\n请检查「模型」名称与端点是否正确`
      showToast(msg, 'error', 10000)
    } else {
      showToast(msg, errs > 0 ? 'error' : 'info', errs > 0 ? 10000 : 6000)
    }
    // 完成同样不重载列表：审核只写 audit 字段，标注/框数没变，
    // 重载会 selectImage(0) 冲掉用户正在看的图。只刷徽标与当前图面板。
    refreshAuditClassify()
    if (currentImage.value?.annotated) await loadExistingAnnotation()
  } else if (res.status === 'cancelled') {
    const checked = res.audit?.checked ?? 0
    settleAuditBatch()
    showToast(`批量审核已取消，已审 ${checked} 张图`, 'info', 4000)
    // 同上：取消不重载列表，避免冲掉当前图与筛选状态
    refreshAuditClassify()
    if (currentImage.value?.annotated) await loadExistingAnnotation()
  } else if (res.status === 'error') {
    const why = res.error || res.audit?.last_error || res.last_error || '未知错误'
    settleAuditBatch()
    showToast('批量审核出错: ' + why, 'error', 8000)
    refreshAuditClassify()
  } else {
    saveAnnotateState()
    clearAuditBatchTimer()
    auditBatchTimer.value = setTimeout(pollAuditBatch, 1500)
  }
}

// 停止批量审核：**先本地立即收尾，再尽力通知后端**。
// 顺序很重要：停止请求可能 500、可能长时间挂住（后端 stop_batch 只置标志位，
// 真正转 cancelled 要等当前 chunk 跑完）。以前是「等接口成功才清本地状态」，
// 接口一失败就什么都不清 → 按钮永远转、刷新还会从 localStorage 复活。
// 现在无论接口结果如何，界面都立刻回到可再次发起的状态；通知失败时明确告知
// 「后端可能仍在跑」，而不是假装已取消。
const stopAuditBatch = async () => {
  const batchId = auditBatchId.value
  if (!batchId || auditStopping.value) return
  auditStopping.value = true
  const done = auditBatchProgress.value?.done || 0
  const checked = auditBatchProgress.value?.audit?.checked ?? done
  // ① 本地立即收尾（清定时器 + 作废在飞轮询 + 清 id/进度 + 落盘）
  settleAuditBatch()
  showToast(`批量审核已停止，已审 ${checked} 张图`, 'info', 4000)
  // ② 立刻发停止通知，**不 await**：这一步可能挂很久（后端要跑完当前 chunk），
  //    绝不能让「刷新徽标 / 重载当前图」排在它后面，否则点停止后界面半天没反应。
  void notifyAuditStop(batchId)
  // ③ 取消不改变任何标注数据，无需重载整个图片列表（万张图重载很慢，
  //    且 loadTaskItems 会 selectImage(0) 把用户当前看的图和筛选状态冲掉）。
  refreshAuditClassify()
  if (currentImage.value?.annotated) await loadExistingAnnotation()
}

// 通知后端停止（后台进行）。带 8s 超时：axios 默认 300s，
// 挂住的请求会让 auditStopping 长期为 true，用户再点停止就被静默忽略。
// 无论成败都不改本地状态——界面在点停止那一刻就已经收尾了。
const notifyAuditStop = async (batchId: string) => {
  const ctl = new AbortController()
  const timer = setTimeout(() => ctl.abort(), 8000)
  try {
    await stopBatchLabel(batchId, ctl.signal)
  } catch (e: any) {
    if (e?.response?.status === 404) {
      showToast('审核任务在后端已不存在（可能已重启），已停止', 'info', 4000)
    } else {
      const why = e?.response?.data?.detail || (ctl.signal.aborted ? '请求超时' : (e?.message || '网络异常'))
      showToast('停止请求未送达（' + why
        + '）。界面已停止跟踪，但后端可能仍在跑完当前一批；如需彻底停止请稍后再点一次或重启服务。',
        'error', 9000)
    }
  } finally {
    clearTimeout(timer)
    auditStopping.value = false
  }
}

// ===== M3 重复图扫描：MD5 精确 + dHash 感知哈希全库查重（不调千问，纯 CPU）=====
const runDupScan = async () => {
  if (!currentTask.value) return
  if (!(await showConfirm(
    `确认对 ${items.value.length} 张图片执行重复图扫描？\n` +
    '· MD5 精确 + dHash 感知哈希：找相同图与近重复图（缩放/压缩/轻微调色）\n' +
    '· 结论写回每图 JSON（audit_meta.duplicate），审核筛选出现「重复图片」分组\n' +
    '· 纯 CPU 不调千问，1 万张约 1~2 分钟，可中途停止'
  ))) return
  try {
    const result = await dupScanStart(currentTask.value, 6)
    dupScanId.value = result.batch_id
    dupScanProgress.value = { status: 'running', total: result.total, done: 0, phase: 'hash' }
    pollDupScan()
  } catch (e: any) {
    if (!e?.__toastShown) showToast('启动重复图扫描失败: ' + (e.response?.data?.detail || e.message), 'error', 4000)
  }
}

const pollDupScan = async () => {
  if (!dupScanId.value) return
  let res: any
  try {
    res = await getDupScanStatus(dupScanId.value)
  } catch (e: any) {
    if (e?.response?.status === 404) {
      // 任务在后端已不存在（重启丢内存态）：已写回的结论不丢，提示后收尾
      dupScanId.value = null
      dupScanProgress.value = null
      saveAnnotateState()
      showToast('重复图扫描任务已中断（可能因后端重启），已写回的结论已保存。', 'info', 4000)
      refreshAuditClassify()
      return
    }
    dupScanTimer.value = setTimeout(pollDupScan, 2000)
    return
  }
  if (!res) {
    dupScanTimer.value = setTimeout(pollDupScan, 2000)
    return
  }
  dupScanProgress.value = res
  if (res.status === 'done') {
    dupScanId.value = null
    saveAnnotateState()
    const s = res.result_summary || {}
    let msg = `重复图扫描完成：${s.groups || 0} 个重复组 / ${s.duplicate_images || 0} 张重复图`
    if (s.skipped_no_ann) msg += `（${s.skipped_no_ann} 张无标注未写回）`
    if (s.failed_images) msg += `（${s.failed_images} 张坏图跳过）`
    showToast(msg, 'info', 6000)
    refreshAuditClassify()  // 刷新筛选计数，「审核·重复图片」分组出现
  } else if (res.status === 'cancelled') {
    dupScanId.value = null
    saveAnnotateState()
    showToast('重复图扫描已取消，已完成部分的结论已保存', 'info', 4000)
    refreshAuditClassify()
  } else if (res.status === 'error') {
    dupScanId.value = null
    saveAnnotateState()
    showToast('重复图扫描出错: ' + (res.error || '未知错误'), 'error', 4000)
  } else {
    saveAnnotateState()
    dupScanTimer.value = setTimeout(pollDupScan, 1500)
  }
}

const stopDupScanTask = async () => {
  if (!dupScanId.value) return
  try {
    await stopDupScan(dupScanId.value)
    dupScanId.value = null
    dupScanProgress.value = null
    saveAnnotateState()
    showToast('重复图扫描已取消，已完成部分的结论已保存', 'info', 4000)
    refreshAuditClassify()
  } catch (e: any) {
    if (e.response?.status === 404) {
      dupScanId.value = null
      dupScanProgress.value = null
      saveAnnotateState()
      showToast('重复图扫描任务已不存在（可能已重启）', 'info', 4000)
      return
    }
    if (!e?.__toastShown) showToast('停止失败: ' + (e.response?.data?.detail || e.message), 'error', 4000)
  }
}

// 静默拉取审核分类并构建 image_id → primary_type 映射（供图片列表徽标/筛选使用）。
// 异步、失败静默：分类接口要扫描上万张标注，不能阻塞标注页主流程。
const refreshAuditClassify = async () => {
  if (!currentTask.value) return
  try {
    const res = await listAuditClassify(currentTask.value)
    applyAuditClassify(res)
  } catch (e) {
    // 静默：接口未就绪/任务无审核结论时不影响标注
  }
}

// 审核结果分类归集（双维度）：拉取并打开分类弹窗
const openAuditClassify = async () => {
  if (!currentTask.value) return
  auditClassifyOpen.value = true
  try {
    const res = await listAuditClassify(currentTask.value)
    applyAuditClassify(res)
    if (!res?.audited_images) {
      showToast('该任务还没有批量审核结论，请先跑「批量审核」', 'info', 4000)
    }
  } catch (e: any) {
    if (!e?.__toastShown) showToast('获取审核分类失败: ' + (e.response?.data?.detail || e.message), 'error', 4000)
  }
}

// 打开人工审核台（独立静态页，部署在后端 DATA_DIR/tools/ 下，经 /static 暴露）。
// 用新标签页而不是内嵌 iframe：审核台是全屏工作台，需要完整的屏幕高度和键盘焦点，
// 嵌在标注页里两者会互相挤占。新标签打开后本页状态原样保留，审完回来刷新即可。
const openReviewWorkbench = () => {
  // F-45：刷新/keep-alive 恢复路径（restoreAnnotateState）只回填 taskDatasetId，
  // 不回填创建表单的 newTask.datasetId。只认表单值会把"已在任务里、图已加载"的
  // 用户误拦成「请先选择数据集」。用当前任务的数据集兜底；两者都空仍拦住，
  // 避免打开一个没有数据集上下文的无效审核台。
  const dsId = newTask.value.datasetId || taskDatasetId.value
  if (!dsId) {
    showToast('请先选择数据集', 'info', 3000)
    return
  }
  // 审核台内部用 /prod-api 取数，与生产静态路径一致；
  // 开发环境下 vite 已把 /prod-api 代理并剥前缀转发到后端，同样可用。
  const url = `/prod-api/static/tools/review.html?from=platform&dataset=${encodeURIComponent(dsId)}`
  const w = window.open(url, '_blank')
  if (!w) {
    showToast('浏览器拦截了新标签页，请允许弹出窗口后重试', 'error', 5000)
    return
  }
  showToast('已在新标签页打开审核台，审完回来点「刷新」同步结果', 'info', 4500)
}

// 从分类清单跳转到指定图片
const gotoClassifyImage = (imageId: string) => {
  const idx = items.value.findIndex((it: any) => it.image_id === imageId)
  if (idx < 0) return
  auditClassifyOpen.value = false
  selectImage(idx)
}

onUnmounted(() => {
  if (batchTimer.value) {
    clearTimeout(batchTimer.value)
  }
  if (auditBatchTimer.value) {
    clearTimeout(auditBatchTimer.value)
  }
  if (dupScanTimer.value) {
    clearTimeout(dupScanTimer.value)
  }
})

// 保存标注（silent=true 用于自动保存，不弹提示打扰）
// 三个必须守住的点（都是「切走再切回来框没了」的成因）：
//  1) 在飞时不能直接放弃，否则调用方以为存好了，随后 currentBoxes 被清空 → 新框永久丢失；
//  2) 发请求前要把 image_id / 画布框 / 代数 全部快照，await 期间用户可能已经切图；
//  3) 回写列表状态必须按 image_id 定位，不能用 currentIndex（那时候早就是另一张图了）。
// 快照必须在「排队那一刻」取，不能在 await 之后取 —— 所以把真正干活的部分包成闭包，
// 交给 saveChain 串行执行，闭包里用的全是入队时的值。
const persistAnnotation = (silent = false): Promise<boolean> => {
  if (!currentTask.value || !currentImage.value) return Promise.resolve(false)
  // ↓ 入队即快照，此后用户切图/改画布都不影响这次要落盘的内容
  const taskId = currentTask.value
  const imageId = currentImage.value.image_id
  const imgRef = currentImage.value
  const boxes = currentBoxes.value.map((b: any) => ({ ...b }))
  const aiFlag = currentImageHasAi.value || !!imgRef.ai_annotated
  const manualType = currentSampleType.value || undefined
  const touched = manualTouched.value
  const ver = dirtyVersion
  pendingSaves += 1
  savingAnnotation.value = true

  const job = saveChain.then(async (): Promise<boolean> => {
    // 前一次保存失败也要继续往下跑（catch 过），不能因为一条链断了就永久罢工
    try {
      // 人工框标 source=manual（AI 框保存 source=ai_x），后端据此识别"人工补框→困难样本"
      // audit 落盘（供"问题图片检索"），box_id 是预标注临时索引不落盘
      const payloadBoxes = boxes.map((b: any) => {
        const { box_id, ...rest } = b
        return rest.source ? rest : { ...rest, source: 'manual' }
      })
      await saveAnn(taskId, imageId, payloadBoxes, aiFlag, manualType, manualType ? 'manual' : undefined, touched)
      // 列表状态按 image_id 回写（await 后 currentIndex 可能已指向别的图）
      // 未标注队列里标完的图先钉住，否则它立刻从列表消失，没法在当前队列继续翻上一张/下一张
      if (imageFilter.value === 'unannotated') {
        pinnedUnannotated.value = new Set(pinnedUnannotated.value).add(imageId)
      }
      const row = items.value.find((it: any) => it.image_id === imageId)
      if (row) {
        row.annotated = true
        if (aiFlag) row.ai_annotated = true
        if (manualType) row.sample_type = manualType
        // 即时刷新"轮廓质量"筛选所需的本地标记（免得重进页面才更新列表）
        row.reviewed = row.reviewed || touched
        row.has_polygon = payloadBoxes.some((b: any) => (b.polygon?.length || 0) >= 3)
      }
      // 只有「代数没变 + 还停在这张图上」才能清 dirty：代数变了说明期间又改过，
      // 用户切走了则 dirty 属于新图（selectImage 刚置的 false），都不能碰
      if (dirtyVersion === ver && currentImage.value?.image_id === imageId) dirty.value = false
      if (!silent) showToast('保存成功!', 'success')
      return true
    } catch (error: any) {
      // 自动保存失败也必须吭声：以前静默吞掉，用户以为存上了，切图后照样丢框
      if (!error?.__toastShown) {
        showToast('保存失败: ' + (error.response?.data?.detail || error.message), 'error', 4000)
      }
      return false
    }
  })
  // 链本身要吞掉异常，但调用方仍然拿到 false
  saveChain = job.catch(() => false)
  job.finally(() => {
    pendingSaves = Math.max(0, pendingSaves - 1)
    if (pendingSaves === 0) savingAnnotation.value = false
  }).catch(() => {})
  return job
}

const saveAnnotation = () => persistAnnotation(false)

// 标记脏状态并防抖自动保存（所有编辑操作经 pushUndo 触发）
const markDirty = () => {
  dirty.value = true
  dirtyVersion += 1
  clearTimeout(autoSaveTimer.value)
  autoSaveTimer.value = setTimeout(() => persistAnnotation(true), 1500)
}

// 在线调置信度/IoU 阈值：保存到后端配置，AI 标注与交互式标注立即生效
const onThreshChange = async () => {
  try {
    await updateSamConfig({ conf: aiConf.value, iou: aiIou.value })
    showToast(`已保存阈值：置信度 ${aiConf.value}，IoU ${aiIou.value}`, 'info', 4000)
  } catch (e: any) {
    if (!e?.__toastShown) showToast('保存阈值失败: ' + (e.response?.data?.detail || e.message), 'error', 4000)
  }
}

// 导入 YOLO 标注（zip 内含 labels/*.txt）
const onImportYolo = async (e: any) => {
  const file = e.target.files?.[0]
  e.target.value = ''
  if (!file || !currentTask.value) return
  if (!(await showConfirm(
    `导入 ${file.name}？\n\n` +
    `将按文件名匹配任务图片，写入 YOLO 标注。\n` +
    `同名图片的现有标注会被导入内容覆盖，是否继续？`
  ))) return
  importing.value = true
  try {
    const res = await importYoloLabels(currentTask.value, file)
    const msg = `导入完成：${res.imported ?? 0} 张图片`
    const skipped = (res.skipped || []).slice(0, 5).join('、')
    showToast(skipped ? `${msg}\n跳过未匹配: ${skipped}${res.skipped.length > 5 ? ' ...' : ''}` : msg, 'info', 4000)
    await loadTaskItems()
    if (currentImage.value?.annotated) {
      await loadExistingAnnotation()
    }
  } catch (err: any) {
    if (!err?.__toastShown) showToast('导入失败: ' + (err.response?.data?.detail || err.message), 'error', 4000)
  } finally {
    importing.value = false
  }
}

const exportTask = async () => {
  if (!currentTask.value) return
  if (!(await showConfirm(
    `确认导出已标注数据集？\n\n` +
    `将把标注结果导出为 YOLO 格式（labels/*.txt）写入数据集目录。\n` +
    `数据集划分将在「封板」时进行。`
  ))) return

  exporting.value = true
  try {
    const result = await exportAnnotations(currentTask.value)
    // 后端返回字段是 exported_count（原来读的 total 并不存在，弹框里一直显示 undefined）
    const cnt = result.exported_count ?? result.total ?? 0
    // segment_boxes = 本次导出带分割轮廓的框数；为 0 说明标注里根本没有轮廓，
    // 导出的标签行只有 5 列，只能训检测、不能训分割，这里直接告诉用户
    const segNote = result.segment_boxes
      ? `\n其中 ${result.segment_boxes} 条含分割轮廓（标签行大于 5 列，可训练分割模型）`
      : '\n注意：本次导出的标签全部只有 5 列（纯方框检测标注），无法用于训练分割模型'
    showToast(
      `导出成功！共 ${cnt} 张已标注图片${segNote}\n` +
      `YOLO 标注已写入数据集目录，划分随封板进行。`,
      'info',
      5000
    )
  } catch (error: any) {
    if (!error?.__toastShown) showToast('导出失败: ' + (error.response?.data?.detail || error.message), 'error', 4000)
  } finally {
    exporting.value = false
  }
}

// 单独提取"已修过"的图：后端只打包人工修过且有标注框的图片 + YOLO 分割标签，zip 直接下载
const exportReviewedPackage = async () => {
  if (!currentTask.value) return
  exportingReviewed.value = true
  try {
    const blob = await exportReviewedZip(currentTask.value)
    // 文件名前置数据集业务名，方便下载后一眼认出是哪个库；查不到元数据时退化为原名
    const meta = taskDatasetMeta.value
    const title = meta ? String(dsTitle(meta) || '').trim() : ''
    const prefix = title ? `${title}_` : ''
    downloadFile(blob, `${prefix}${currentTask.value}_reviewed.zip`)
    showToast(
      `已开始下载 zip：包含您人工复核过的 ${counts.value.reviewed} 张图片。\n` +
      `解压后：images/ 是图片，labels/ 是 YOLO 标签（${isObbTask.value ? '旋转框四角点' : isSegTask.value ? '含分割轮廓' : '检测方框'}），data.yaml 带 task 声明，可直接用于训练。`,
      'info',
      5000
    )
  } catch (error: any) {
    // 出错时后端返回的也是 blob（JSON 内容），需要读出来才能看到具体原因
    let msg = ''
    const data = error?.response?.data
    if (data instanceof Blob) {
      try {
        msg = JSON.parse(await data.text())?.detail || ''
      } catch {
        msg = ''
      }
    } else {
      msg = data?.detail || error?.message || ''
    }
    if (!error?.__toastShown) showToast('导出失败: ' + (msg || '未知错误'), 'error', 4000)
  } finally {
    exportingReviewed.value = false
  }
}

// 翻页走可见集合（类别过滤 ∩ 搜索），不再跑到列表里根本看不到的图上；
// 索引换算交给 selectImageByItem，它负责映射回全量 items 的下标。
const prevImage = () => {
  const p = visibleIdx.value
  if (p > 0) selectImageByItem(visibleItems.value[p - 1])
}

const nextImage = () => {
  const p = visibleIdx.value
  if (p >= 0 && p < visibleItems.value.length - 1) selectImageByItem(visibleItems.value[p + 1])
}

// ===== 游标跳转：点「第 N / M 张」输入序号直达 =====
// 千张级任务里靠 ← / → 挪几十张太慢，直接输入序号最省事。
// 序号口径与游标一致：可见集合（类别筛选 ∩ 文件名搜索）里的第 N 张，从 1 开始。
const posEditing = ref(false)
const posInput = ref('')
const posInputRef = ref<HTMLInputElement | null>(null)
let posJumpBase = ''   // 进入编辑时的原值，用于判断「有没有真的改过」

const startPosJump = async () => {
  if (!visibleItems.value.length || posEditing.value) return
  // 当前图被筛掉时游标是 -1，从 1 开始输入更符合直觉
  posInput.value = visibleIdx.value >= 0 ? String(visibleIdx.value + 1) : ''
  posJumpBase = posInput.value
  posEditing.value = true
  await nextTick()
  posInputRef.value?.focus()
  posInputRef.value?.select()
}

const cancelPosJump = () => {
  posEditing.value = false
  posInput.value = ''
}

// 失焦也算提交（输完号直接点画布/别处就跳过去），但没改动过就不动，避免误触发
const onPosBlur = () => {
  if (posInput.value.trim() === posJumpBase.trim()) cancelPosJump()
  else commitPosJump(false)
}

// keepOnError=true（回车触发）：越界时留在输入框里并把内容选中，
// 用户可以接着改数字，不必重新点开一次；失焦触发时则正常退出编辑态。
const commitPosJump = (keepOnError = false) => {
  if (!posEditing.value) return
  const n = visibleItems.value.length
  const raw = posInput.value.trim()
  // 清空后回车/失焦 = 放弃跳转，不提示（用户就是想退出来）
  if (!raw || n === 0) { cancelPosJump(); return }
  const parsed = /^\d+$/.test(raw) ? parseInt(raw, 10) : NaN   // 拒绝 "12abc" 这类半截数字
  const outOfRange = Number.isNaN(parsed) || parsed < 1 || parsed > n
  if (outOfRange) {
    // 越界不跳：夹到边界等于替用户做决定，还可能连当前图都丢了；
    // 保持画面不动、只说明合法范围，让用户自己改一个数。
    showToast(
      Number.isNaN(parsed)
        ? '请输入数字序号（只能填正整数）'
        : `序号超出范围：当前筛选共 ${n} 张，请输入 1 ~ ${n}`,
      'info', 3500
    )
    if (keepOnError) {
      // 留在输入框并选中内容，接着改数字即可，不必重新点开
      nextTick(() => { posInputRef.value?.focus(); posInputRef.value?.select() })
      return
    }
    cancelPosJump()
    return
  }
  posEditing.value = false
  posInput.value = ''
  const target = parsed - 1
  if (target === visibleIdx.value) return
  selectImageByItem(visibleItems.value[target])
}

const handleKeydown = (e: KeyboardEvent) => {
  const tag = (e.target as HTMLElement)?.tagName
  if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return
  if (!currentTask.value || loadingAnnotation.value) return
  // 分类任务没有画布/标注框：保存、撤销重做、抠图、描轮廓、清空等快捷键一律不生效（只保留翻图）
  const clsMode = isClassifyTask.value

  // Ctrl/Cmd 组合键
  if (e.ctrlKey || e.metaKey) {
    if (clsMode) return
    const k = e.key.toLowerCase()
    if (k === 's') {
      e.preventDefault()
      saveAnnotation()
    } else if (k === 'z') {
      e.preventDefault()
      if (e.shiftKey) redo()
      else undo()
    } else if (k === 'y') {
      e.preventDefault()
      redo()
    }
    return
  }

  // 空格：按住平移（只在画布未被聚焦交互时启用）
  if (e.code === 'Space') {
    if (clsMode) return
    e.preventDefault()
    spaceDown.value = true
    return
  }

  switch (e.key) {
    case 'Escape':
      // 分层退出：先丢弃绘制中的轮廓 → 再退抠图模式 → 退多边形模式 → 最后退交互式标注
      if (cutoutMode.value) {
        exitCutoutMode()
        redrawCanvas()
      } else if (polyPending.value) {
        polyPending.value = null
      } else if (polyDraft.value.length) {
        cancelPolygonDraft()
      } else if (polyDrawMode.value) {
        polyDrawMode.value = false
        redrawCanvas()
      } else if (interactiveMode.value) {
        interactiveMode.value = false
        interactiveRegion.value = null
        redrawCanvas()
      }
      break
    case 'Enter':
      // 回车：抠图模式下落定当前目标，描轮廓模式下闭合当前轮廓
      if (cutoutMode.value) {
        e.preventDefault()
        finishCutoutTarget()
      } else if (polyDrawMode.value && polyDraft.value.length) {
        e.preventDefault()
        finishPolygonDraft()
      }
      break
    case 'f':
    case 'F':
      // 快捷键 F：恢复画面大小（适配窗口）。描轮廓/抠图时左键被占用，复位视图走键盘
      if (clsMode) break
      e.preventDefault()
      fitView()
      break
    case 'e':
    case 'E':
      // 快捷键 E：边缘增强叠加层开关（规范 v1.3 §1.6 判边辅助）。
      // 判边是给描轮廓用的，检测/旋转框任务下按钮已隐藏，快捷键一并失效
      if (clsMode || !isSegTask.value) break
      edgeOverlayOn.value = !edgeOverlayOn.value
      onEdgeOverlayToggle()
      break
    case 's':
    case 'S':
      // 快捷键 S：顶点吸附开关（C 类不可见边界按物理线索画时关掉）。仅分割任务
      if (clsMode || !isSegTask.value) break
      snapToEdgeOn.value = !snapToEdgeOn.value
      onSnapToggle()
      break
    case 'g':
    case 'G':
      // 快捷键 G：进出智能抠图（点哪儿抠哪儿，一键出分割标注）
      if (clsMode) break
      e.preventDefault()
      toggleCutoutMode()
      break
    case 'ArrowRight':
    case 'd':
    case 'D':
      e.preventDefault()
      // 分类没有画布/标注：翻图走自己的类别内序列，不能落到检测的 selectImage（会去拉不存在的标注 JSON）
      if (clsMode) { clsStep(1); break }
      nextImage()
      break
    case 'ArrowLeft':
    case 'a':
    case 'A':
      e.preventDefault()
      if (clsMode) { clsStep(-1); break }
      prevImage()
      break
    case 'c':
    case 'C':
      // 快捷键 C：一键清空当前图片的所有标注框（不删图片本身，Ctrl+Z 可撤销）
      if (clsMode) break
      e.preventDefault()
      clearAllBoxes()
      break
    case 'x':
    case 'X':
      // 快捷键 X：直接删除当前图片（不弹确认；批量标注中也可删）
      // 批次1：分类下 X 接分类删除逻辑（弹确认→新接口），不再空转/误发检测 DELETE
      e.preventDefault()
      if (clsMode) { clsRequestDelete(); break }
      deleteCurrentImage()
      break
    case 'Delete':
    case 'Backspace':
      if (selectedBoxIndex.value >= 0) {
        e.preventDefault()
        removeBox(selectedBoxIndex.value)
      }
      break
  }
}

// 松开空格等按键时复位状态
const handleKeyup = (e: KeyboardEvent) => {
  if (e.code === 'Space') {
    spaceDown.value = false
    if (isPanning.value) {
      isPanning.value = false
      redrawCanvas()
    }
  }
}

// 点击页面其他区域时关闭筛选下拉菜单
const handleDocClick = () => {
  filterOpen.value = false
}

onMounted(() => {
  loadDatasets()
  loadSamConfigAndModels()
  bindWindowListeners()
  // 跨标签消息监听独立于 keep-alive 的摘挂：审核台在另一个标签页，
  // 用户可能审着审着顺手切到数据集页，此时标注页 deactivated 会摘掉普通监听，
  // 但审核完成的 postMessage 照样会到 —— 必须让 message 监听一直活着。
  bindReviewMessageListener()
  handleUrlEntry()
  restoreAnnotateState()
})

// 审核台（独立标签页）审完/中途退出时会 postMessage 回来。
// 收到就自动刷新图片清单 —— 用户切回本页看到的就是最新结果，不用手点刷新。
// 只认同源 + source 标记，避免被其它页面/扩展的消息误触发。
const handleReviewMessage = async (e: MessageEvent) => {
  if (e.origin !== window.location.origin) return
  const d: any = e.data
  if (!d || d.source !== 'wb-review') return
  if (d.type !== 'review-finished' && d.type !== 'review-close') return
  const p = d.payload || {}
  // 只处理当前数据集的消息（用户可能同时开着别的审核台标签）。
  // F-45：与二审入口同口径 —— 恢复路径下 newTask.datasetId 为空，
  // 只认它会把本任务审完的回传误丢弃（列表不自动刷新），须用 taskDatasetId 兜底。
  if (p.datasetId && p.datasetId !== (newTask.value.datasetId || taskDatasetId.value)) return
  await loadTaskItems()
  refreshAuditClassify()
  if (d.type === 'review-finished') {
    showToast(`人工二审已完成：现存 ${p.liveCount ?? '—'} 张，本次删除 ${p.deletedCount ?? 0} 张。可以封板训练了`, 'success', 6000)
  } else {
    showToast(`已退出人工二审（还剩 ${p.undecidedCount ?? 0} 张未决），进度已保存，可随时再进去接着审`, 'info', 5000)
  }
}

// keep-alive 下组件被缓存不销毁，message 监听跟着页面可见性摘挂会丢消息：
// 审核台 postMessage 的那一刻标注页可能正处于 deactivated（用户切去别的页面了）。
// 所以这个监听只在 onMounted 挂、onUnmounted 摘，与 bindWindowListeners 彻底分开。
// 模块级 flag 守卫避免重复挂载（Vue 严格模式下 onMounted 理论上只触发一次，但多实例/热更新保险）。
let reviewMessageBound = false
const bindReviewMessageListener = () => {
  if (reviewMessageBound) return
  window.addEventListener('message', handleReviewMessage)
  reviewMessageBound = true
}
const unbindReviewMessageListener = () => {
  if (!reviewMessageBound) return
  window.removeEventListener('message', handleReviewMessage)
  reviewMessageBound = false
}

const bindWindowListeners = () => {
  window.addEventListener('keydown', handleKeydown)
  window.addEventListener('keyup', handleKeyup)
  window.addEventListener('resize', fitView)
  document.addEventListener('click', handleDocClick)
}
const unbindWindowListeners = () => {
  window.removeEventListener('keydown', handleKeydown)
  window.removeEventListener('keyup', handleKeyup)
  window.removeEventListener('resize', fitView)
  document.removeEventListener('click', handleDocClick)
}

// keep-alive 缓存后，切走组件不销毁，但全局键盘监听必须摘掉：
// 否则在训练/数据集页敲 S、C、G、方向键会误触标注页的快捷键（改到看不见的画布上）。
// 切回时重新挂上监听，并处理"从数据集页点『去标注』带 dataset_id 跳过来"的情形——
// 缓存后 onMounted 不再触发，handleUrlEntry 必须在这里补跑，否则切不了数据集。
onActivated(async () => {
  bindWindowListeners()
  // 组件一直活着，重新量一次画布尺寸（切走期间窗口可能变过）
  await nextTick()
  fitView()
  // 切回：若本地还记着在跑的审核批次，重新拉一次真实状态再决定要不要继续轮询。
  // 不无条件恢复 running —— 切走期间批次可能已完成/已取消/后端已重启。
  if (auditBatchId.value && !auditBatchTimer.value) {
    auditBatchSettled.value = false
    pollAuditBatch()
  }
})

// 切走：摘掉全局监听、清掉在途的抠图队列（免得往已隐藏的画布上写）
onDeactivated(() => {
  unbindWindowListeners()
  cutoutGone = true
  cutoutQueue.value = []
  if (dirty.value) persistAnnotation(true)
  saveAnnotateState()
  // 切走必须停掉批量审核轮询：组件被 keep-alive 缓存不会销毁，
  // 定时器会一直往隐藏页面打接口；且切回时若批次早已结束，
  // 旧 running 快照会让按钮一直转。切回时按 localStorage 里的 id 重新拉一次真实状态。
  clearAuditBatchTimer()
  auditPollToken += 1
})

// 雪球闭环（1.8）：?dataset_id=xxx 直达 —— 优先复用该数据集已有标注任务，
// 无任务则自动创建并进入（对应数据集页"准备"后自动建任务 + "去标注"按钮跳转）
const handleUrlEntry = async () => {
  const params = new URLSearchParams(window.location.search)
  const dsId = params.get('dataset_id')
  if (!dsId) return
  // 首次挂载走这里；组件已被缓存时（再次从数据集页点"去标注"）走下面 watch
  await enterDataset(dsId)
}

// 分类数据集自动建任务：同一次页面会话只提交一次。
// 目的：连续点「去标注」/路由参数抖动时，不让同一个数据集刷出多个任务。
// 后端已有 classify 幂等（同数据集返回已有任务）作为兜底，但前端不依赖它。
const clsAutoCreateTried = ref(false)

// 分类数据集自动建任务（只服务 task === 'classify'；检测/分割/OBB 仍走原 createTask）。
// 失败必须把原因说清楚（取后端 detail）并让出 loading，页面停在上方表单，不白屏、不转圈。
const autoCreateClassifyTask = async (dsId: string): Promise<boolean> => {
  creatingTask.value = true
  try {
    // 分类的类别由目录名决定，这里固定不传 classes（与 createTask 的分类分支同口径）
    const result = await createAnnotationTask(dsId, newTask.value.version || 'v1', undefined)
    currentTask.value = result.task_id
    if (result.classes && result.classes.length > 0) {
      classes.value = result.classes
      classesInput.value = result.classes.join(', ')
    }
    if (result.imported_annotations > 0) importedCount.value = result.imported_annotations
    await loadTaskItems()
    saveAnnotateState()
    return true
  } catch (e: any) {
    const raw = e?.response?.data?.detail
    const detail = typeof raw === 'string' && raw
      ? raw
      : (Array.isArray(raw) && raw[0]?.msg ? String(raw[0].msg) : (e?.message || '未知错误'))
    if (!e?.__toastShown) {
      showToast('自动创建标注任务失败：' + detail + '（可在上方表单点「创建任务」重试）', 'error', 6000)
    }
    return false
  } finally {
    creatingTask.value = false
  }
}

// 直接进入某个数据集的标注任务（直达与缓存态跳转共用）
const enterDataset = async (dsId: string) => {
  await loadDatasets()
  const ds = datasets.value.find((d: any) => d.dataset_id === dsId)
  if (!ds) {
    showToast('未找到数据集 ' + dsId + '，请先上传并准备', 'info', 4000)
    return
  }
  newTask.value.datasetId = dsId
  syncClassesFromDataset(dsId)
  try {
    const found = await findAnnotationTask(dsId, 'v1')
    if (found?.task) {
      currentTask.value = found.task.task_id
      if ((found.task.classes || []).length) {
        classes.value = found.task.classes
        classesInput.value = found.task.classes.join(', ')
      }
      if (found.task.imported_annotations) importedCount.value = found.task.imported_annotations
      await loadTaskItems()
      // 直达成功后清掉 URL 参数，避免刷新时重复触发。
      // 必须走 router.replace 而不是 window.history.replaceState：
      // 后者只改地址栏、不同步 vue-router 的内部状态，路由记录与真实 URL 错位后，
      // 下一次「去标注」跳转会被判定为同一路由而不生效（实测偶发：URL 变了页面没换）。
      if (route.query.dataset_id) {
        await router.replace({ path: '/annotate' })
      }
    } else {
      // 分类数据集：没查到任务就自动建一个，直接进审阅区（用户不用再点「创建任务」）
      const isCls = String(ds?.task || '').trim().toLowerCase() === 'classify'
      if (isCls) {
        if (clsAutoCreateTried.value) {
          // 本会话已经试过一次：不再重复提交，明确告诉用户怎么继续，避免刷出多个任务
          showToast('本次会话已尝试过自动创建任务，为避免重复建任务不再自动提交；可点上方「创建任务」，或刷新页面重试', 'info', 6000)
          return
        }
        clsAutoCreateTried.value = true
        const created = await autoCreateClassifyTask(dsId)
        // 建成功后同样清掉 URL 参数，刷新不会重复触发直达
        if (created && route.query.dataset_id) {
          await router.replace({ path: '/annotate' })
        }
        return
      }
      await createTask()  // 检测/分割/OBB：原逻辑不变（无任务 → 手动/雪球闭环自动建）
    }
  } catch (e: any) {
    if (!e?.__toastShown) showToast('进入标注任务失败: ' + (e.response?.data?.detail || e.message), 'error', 4000)
  }
}

// 标注页被缓存后，从数据集页点"去标注"（/annotate?dataset_id=xxx）不会再触发 onMounted，
// 组件不会重建 → 必须靠路由参数变化来切换数据集。
// 这里直接用 watch 触发切换（flush:'post' 等 DOM 更新完再跑），不再依赖 onActivated 的时序：
// 切过来时 activated 与 query 变化谁先谁后并不固定，只靠 activated 消费会漏掉。
watch(
  () => route.query.dataset_id,
  async (dsId) => {
    if (typeof dsId !== 'string' || !dsId) return
    // 已经是这个数据集就不用重复加载（例如进入后自己 replace 掉参数的瞬间）
    if (currentTask.value && newTask.value.datasetId === dsId) return
    await enterDataset(dsId)
  },
  { flush: 'post' }
)

// ==================================================================
// 分类任务作业区（数据集 task === 'classify'）
// 与检测共用「创建标注任务 → 下面逐张审阅」：数据全部来自任务 items。
// 分类条目的 image_id / image_path 都是相对数据集根的路径（train/甲/101.jpg），
// 并额外带 class_name（所属文件夹名）。分类没有标注框：
// 不渲染画布 → 不挂画框事件、不调保存标注接口。
// ==================================================================
const clsSplit = ref<'train' | 'val'>('train')
const clsPickedClass = ref('')
const clsActiveId = ref('')
const clsMoving = ref(false)
const clsImgBroken = ref(false)
const clsMoveTip = ref('')
const clsSelectEl = ref<HTMLSelectElement | null>(null)
let clsMoveTipTimer: any = null
// —— 批次1 通用键状态 ——
const clsSaving = ref(false)        // 保存=只读体检进行中
const clsExporting = ref(false)     // 导出 zip 下载中
const clsDeleting = ref(false)      // 删除请求进行中
// 保存反馈常驻（不设超时清除；换任务才重置）：kind=ok「已核对」/ diff「不一致」
const clsSaveState = ref<{ kind: 'ok' | 'diff'; text: string; time: string } | null>(null)
// 缩略图：范围（本类别/全部类别）＋尺寸档（默认小=与原尺寸一致）
const clsThumbScope = ref<'class' | 'all'>('class')
const clsThumbSize = ref<'sm' | 'md' | 'lg'>('sm')

// 任务所属数据集：taskDatasetId 在 items 回填后才可用，建任务瞬间用表单值兜底
const clsDatasetId = computed(() => taskDatasetId.value || newTask.value.datasetId || '')
// 判定照 isSegTask / isObbTask 的模式写：直接看数据集声明的 task
const isClassifyTask = computed(() => {
  if (!currentTask.value) return false
  // 任务条目带 class_name 就一定是分类任务：不依赖 datasets 列表是否已加载
  // （刷新恢复时 items 比 loadDatasets 先到，只按数据集元数据判定会漏掉分类形态）
  if (items.value.some((it: any) => !!it?.class_name)) return true
  const id = clsDatasetId.value
  const d = (datasets.value || []).find((x: any) => x.dataset_id === id)
  return String(d?.task || '').trim().toLowerCase() === 'classify'
})
const clsSealed = computed(() => {
  const d = taskDatasetMeta.value
  if (!d) return false
  return !!d.sealed_at || String(d.stage || '') === 'sealed'
})
const clsItemSplit = (it: any) => String(it?.image_path || '').split('/')[0] || 'train'
const clsFileOf = (it: any) => String(it?.image_path || '').split('/').pop() || ''
// train/val 只按 items 里的真实路径决定：没有 val 图就不出现 val 切换
const clsSplits = computed<Array<'train' | 'val'>>(() => {
  const seen = new Set<string>()
  for (const it of items.value) {
    if (!it?.class_name) continue
    const sp = clsItemSplit(it)
    if (sp === 'train' || sp === 'val') seen.add(sp)
  }
  return (['train', 'val'] as const).filter((sp) => seen.has(sp)) as Array<'train' | 'val'>
})
const clsSplitItems = computed(() =>
  items.value.filter((it: any) => !!it?.class_name && clsItemSplit(it) === clsSplit.value))
const clsClassNames = computed(() => {
  const out: string[] = []
  for (const it of clsSplitItems.value) if (!out.includes(it.class_name)) out.push(it.class_name)
  // 张数多的类别在前（同张数按名称），默认落在最大类别上，审阅时少点一次
  return out.sort((a, b) =>
    clsSplitItems.value.filter((it: any) => it.class_name === b).length -
    clsSplitItems.value.filter((it: any) => it.class_name === a).length ||
    a.localeCompare(b, 'zh'))
})
const clsCountOf = (c: string) => (c ? clsSplitItems.value.filter((it: any) => it.class_name === c).length : 0)
const clsCountIn = (split: string, c: string) =>
  items.value.filter((it: any) => it?.class_name === c && clsItemSplit(it) === split).length
// 选中的类别不存在（改类别后目录变了）时兜底到第一个类别
const clsActiveClass = computed(() =>
  clsClassNames.value.includes(clsPickedClass.value) ? clsPickedClass.value : (clsClassNames.value[0] || ''))
const clsActiveImages = computed(() =>
  clsSplitItems.value.filter((it: any) => it.class_name === clsActiveClass.value))
const clsActiveIndex = computed(() => {
  const i = clsActiveImages.value.findIndex((it: any) => it.image_id === clsActiveId.value)
  return i >= 0 ? i : 0
})
const clsActiveItem = computed(() => clsActiveImages.value[clsActiveIndex.value] || null)

// —— 批次1 缩略图小改善（Q11 a+b）——
// 缩略图列表：本类别模式沿用原过滤；全部类别模式展示当前 split 全部图（角标标类别，异类变色）
const clsThumbList = computed(() =>
  clsThumbScope.value === 'all' ? clsSplitItems.value : clsActiveImages.value)
// 类别角标颜色：复用平台类别色方案（assignClassColors 黄金角 HSL），按类别名哈希取固定色，
// 不依赖类别排序/主题硬编码；同类别在任何视图下颜色恒定
const clsBadgeColor = (name: string) => {
  let h = 0
  const s = String(name || '')
  for (let i = 0; i < s.length; i++) h = (h * 31 + s.charCodeAt(i)) >>> 0
  return assignClassColors(8)[h % 8]
}
// 点缩略图：本类别模式与原行为一致；全部类别模式点异类图自动切到该类别并选中该图
const clsOnThumbClick = (it: any) => {
  if (clsThumbScope.value === 'all' && it?.class_name && it.class_name !== clsActiveClass.value) {
    clsPickedClass.value = it.class_name
  }
  clsSelectItem(it.image_id)
}

// 分类条目的 image_path 是相对数据集根的（train/甲/101.jpg），必须补 datasets/<id>/ 前缀；
// 检测条目的 image_path 本身已含 datasets/<id>/，这里用正则兜底避免重复拼接。
const clsImgUrl = (p: string) => {
  const clean = String(p || '').replace(/\\/g, '/').replace(/^\//, '').replace(/^(backend\/)?data\//, '')
  const withRoot = /^datasets\//.test(clean) ? clean : `datasets/${clsDatasetId.value}/${clean}`
  return '/prod-api/static/' + encodeURI(withRoot)
}

// 换图后重置图片加载失败状态
watch(clsActiveItem, () => { clsImgBroken.value = false })
// 当前 split 在任务条目里不存在（如只有 val、或 val 被移空）时退回第一个可用 split
watch(clsSplits, (list) => {
  if (list.length && !list.includes(clsSplit.value)) clsSplit.value = list[0]
}, { immediate: true })
// 换任务：分类浏览状态归零
watch(currentTask, () => {
  clsSplit.value = 'train'
  clsPickedClass.value = ''
  clsActiveId.value = ''
  clsMoveTip.value = ''
  clsImgBroken.value = false
  clsSaveState.value = null
  clsThumbScope.value = 'class'
})

const clsShowMoveTip = (text: string) => {
  clsMoveTip.value = text
  if (clsMoveTipTimer) clearTimeout(clsMoveTipTimer)
  clsMoveTipTimer = setTimeout(() => { clsMoveTip.value = '' }, 10000)
}
const clsSelectClass = (name: string) => {
  if (name === clsActiveClass.value) return
  clsPickedClass.value = name
  clsActiveId.value = ''
}
const clsSelectItem = (id: string) => { clsActiveId.value = id }
// 键盘翻图（←/→ 或 A/D）：只在当前类别内循环，和缩略图点击同一套状态
const clsStep = (delta: number) => {
  const list = clsActiveImages.value
  if (!list.length || clsMoving.value) return
  const i = clsActiveIndex.value
  clsActiveId.value = list[(i + delta + list.length) % list.length].image_id
}
const clsSetSplit = (sp: 'train' | 'val') => {
  if (clsSplit.value === sp) return
  clsSplit.value = sp
  clsPickedClass.value = ''
  clsActiveId.value = ''
}
// 下拉框 DOM 值回滚：失败/原地不动时 activeClass 不变，Vue 不会重写 value
const clsSyncSelect = () => {
  if (clsSelectEl.value) clsSelectEl.value.value = clsActiveClass.value
}

// ===================== 批次1 通用键 =====================
const clsNowTime = () => new Date().toLocaleTimeString('zh-CN', { hour12: false })

// 保存（Q5b 校验式只读体检）：GET 任务详情 + GET 目录树，核对 items 与磁盘归属一致。
// 零写盘：不发任何 POST/PUT；反馈常驻（clsSaveState 不设超时），发现不一致给刷新入口。
const clsSaveCheck = async () => {
  if (clsSaving.value || !currentTask.value) return
  clsSaving.value = true
  try {
    const dsId = clsDatasetId.value
    const [detail, tree]: any[] = await Promise.all([getTaskItems(currentTask.value), getDatasetTree(dsId)])
    // 磁盘真值集合：split/类别/文件名 → 类别（目录树口径，与 clsHealClassifyItems 相同）
    const map = new Map<string, string>()
    let truncated = false
    for (const splitNode of tree?.tree?.children || []) {
      if (splitNode?.type !== 'dir' || !['train', 'val', 'test'].includes(splitNode.name)) continue
      for (const classNode of splitNode.children || []) {
        if (classNode?.type !== 'dir') continue
        if (classNode.truncated) truncated = true
        for (const f of classNode.children || []) {
          if (f?.type === 'file') map.set(`${splitNode.name}/${classNode.name}/${f.name}`, classNode.name)
        }
      }
    }
    const rawItems = (detail?.items || []).filter((it: any) => !!it?.class_name)
    // 页面 items 是「台账+目录树」校正后的展示值：按 image_path 对照磁盘归属
    const pageItems = items.value.filter((it: any) => !!it?.class_name)
    const missing: string[] = []
    const mismatched: string[] = []
    for (const it of pageItems) {
      const p = String(it.image_path || '')
      if (!map.has(p)) { missing.push(p); continue }
      if (map.get(p) !== it.class_name) mismatched.push(p)
    }
    const time = clsNowTime()
    if (truncated) {
      // 目录树被截断（单目录>300）：无法完整核对，如实说明，不装作核对通过
      clsSaveState.value = { kind: 'diff', text: '目录树被截断（单目录超过 300 个文件），本次无法完整核对；页面张数按任务快照显示', time }
    } else if (!missing.length && !mismatched.length) {
      const nTrain = pageItems.filter((it: any) => clsItemSplit(it) === 'train').length
      const nVal = pageItems.filter((it: any) => clsItemSplit(it) === 'val').length
      const extra = map.size - rawItems.length
      clsSaveState.value = {
        kind: 'ok',
        text: `已核对，当前划分已保存（改类别即时落盘）。train ${nTrain} / val ${nVal}，共 ${pageItems.length} 张与磁盘一致` +
          (extra > 0 ? `；磁盘另有 ${extra} 张未入本任务（不影响保存）` : ''),
        time,
      }
    } else {
      const parts: string[] = []
      if (missing.length) parts.push(`${missing.length} 张在磁盘上找不到（如 ${missing[0]}）`)
      if (mismatched.length) parts.push(`${mismatched.length} 张类别与磁盘不一致（如 ${mismatched[0]}）`)
      clsSaveState.value = { kind: 'diff', text: '发现不一致：' + parts.join('；') + '。点「刷新列表」按磁盘真值重建', time }
    }
  } catch (e: any) {
    clsSaveState.value = { kind: 'diff', text: '核对失败：' + String(e?.response?.data?.detail || e?.message || '未知错误'), time: clsNowTime() }
  } finally {
    clsSaving.value = false
  }
}

// 不一致时的刷新入口：重拉任务详情（内部走 clsHealClassifyItems 按磁盘校正），刷新后自动复核一次
const clsRefreshItems = async () => {
  await loadTaskItems()
  await clsSaveCheck()
}

// 导出：调数据集页同款 GET /datasets/{id}/export/annotated 下载 zip，不新造产物
const clsExportZip = async () => {
  if (clsExporting.value) return
  const dsId = clsDatasetId.value
  if (!dsId) return
  clsExporting.value = true
  try {
    const blob = await exportAnnotatedDataset(dsId)
    downloadFile(blob, `${dsId}_annotated.zip`)
    showToast('导出成功：已下载分类数据集 zip（含当前划分）', 'success', 3500)
  } catch (e: any) {
    // blob 响应下错误 detail 也是 Blob，尽量读出中文
    let detail = e?.response?.data?.detail || e?.message || '未知错误'
    const data = e?.response?.data
    if (data instanceof Blob) {
      try { detail = JSON.parse(await data.text())?.detail || detail } catch { /* 保留默认 */ }
    }
    showToast('导出失败：' + String(detail), 'error', 4500)
  } finally {
    clsExporting.value = false
  }
}

// 删除图片（按钮与 X 键同一入口）：先弹确认（展示文件名），确认后调分类专属新接口。
// 封板集按钮已禁用，这里再兜一道；成功后刷新 items/类别计数并选中下一张。
const clsRequestDelete = async () => {
  if (clsDeleting.value || clsMoving.value) return
  const item = clsActiveItem.value
  if (!item) return
  if (clsSealed.value) {
    showToast('数据集已封板（只读），无法删除图片', 'error', 3500)
    return
  }
  const ok = await showConfirm(
    `删除后不可恢复，确定删除这张图？\n\n文件：${clsFileOf(item)}\n路径：${item.image_path}`,
    '删除图片'
  )
  if (!ok) return
  clsDeleting.value = true
  const fromClass = clsActiveClass.value
  const split = clsSplit.value
  const delIdx = clsActiveIndex.value
  try {
    const res = await deleteClassifyImage(clsDatasetId.value, { image_path: String(item.image_path || '') })
    // 刷新 items（loadTaskItems 内部按磁盘目录树校正快照）；类别张数由 items 派生自动更新
    await loadTaskItems()
    // 选中下一张：原下标位置顶上来那张；删的是最后一张则退到前一张；类别清空则兜底第一类
    const rest = items.value.filter((it: any) => it?.class_name === fromClass && clsItemSplit(it) === split)
    if (rest.length) {
      clsPickedClass.value = fromClass
      clsActiveId.value = rest[Math.min(delIdx, rest.length - 1)]?.image_id || ''
    } else {
      clsPickedClass.value = ''
      clsActiveId.value = ''
    }
    // 删除即时落盘：保存状态自动更新为「已保存」
    clsSaveState.value = {
      kind: 'ok',
      text: `已删除「${clsFileOf(item)}」，划分已保存（共 ${Number(res?.image_count ?? items.value.length)} 张）`,
      time: clsNowTime(),
    }
    showToast(`已删除「${clsFileOf(item)}」`, 'success', 3000)
  } catch (e: any) {
    if (!e?.__toastShown) {
      showToast('删除失败：' + String(e?.response?.data?.detail || e?.message || '未知错误'), 'error', 5000)
    }
  } finally {
    clsDeleting.value = false
  }
}


// 校正分类任务 items 里已经过期的路径：task.json 是建任务时的快照，改类别（移动文件）
// 不会回写快照，刷新页面后仍会按旧路径取图 → 404。这里只用一次数据集目录树做校验，
// 树里的图片集合与任务条目一一对应（同 split 同文件名唯一时即判定为同一张）。
// 目录树存在截断（单目录超 300）时整段跳过，绝不用不完整的树去裁任务条目。
// 改类别后的「旧路径 → 新路径」台账（按 taskId 存 localStorage）。
// 任务快照不会随移动自动改写，同名冲突时后端还会改名（甲/101.jpg → 乙_101.jpg），
// 只靠目录树按文件名反查会撞到目标目录里本来就存在的同名文件，所以把响应里的
// from/to 记下来，刷新后先按这份台账精确还原，再用目录树兜底。
const CLS_MOVE_MAP_KEY = 'annotate_classify_move_map'
const clsReadMoveMap = (taskId: string): Record<string, string> => {
  try {
    const all = JSON.parse(localStorage.getItem(CLS_MOVE_MAP_KEY) || '{}')
    const one = all?.[taskId]
    return one && typeof one === 'object' ? one : {}
  } catch { return {} }
}
const clsRememberMove = (taskId: string, from: string, to: string) => {
  if (!taskId || !from || !to || from === to) return
  try {
    const all = JSON.parse(localStorage.getItem(CLS_MOVE_MAP_KEY) || '{}')
    const one = all[taskId] && typeof all[taskId] === 'object' ? all[taskId] : {}
    one[from] = to
    // 只保留最近 500 条，避免长期使用撑爆 localStorage
    const keys = Object.keys(one)
    if (keys.length > 500) for (const k of keys.slice(0, keys.length - 500)) delete one[k]
    all[taskId] = one
    localStorage.setItem(CLS_MOVE_MAP_KEY, JSON.stringify(all))
  } catch { /* localStorage 不可用就只靠目录树兜底 */ }
}

const clsHealClassifyItems = async (dsId: string, list: any[]) => {
  if (!dsId || !list.some((it: any) => !!it?.class_name)) return list
  // 先按台账精确还原（含后端改名的条目），再拉目录树兜底
  const moves = clsReadMoveMap(currentTask.value || '')
  const applyMoves = (mv: Record<string, string>) => list.map((it: any) => {
    if (!it?.class_name) return it
    const np = mv[String(it.image_path || '')]
    if (!np) return it
    const parts = String(np).split('/')
    return { ...it, image_id: np, image_path: np, class_name: parts.length >= 3 ? parts[1] : it.class_name }
  })
  const mapped = applyMoves(moves)
  try {
    const tree: any = await getDatasetTree(dsId)
    const root = tree?.tree
    const map = new Map<string, string>()
    let truncated = false
    for (const splitNode of root?.children || []) {
      if (splitNode?.type !== 'dir' || !['train', 'val', 'test'].includes(splitNode.name)) continue
      for (const classNode of splitNode.children || []) {
        if (classNode?.type !== 'dir') continue
        if (classNode.truncated) truncated = true
        for (const f of classNode.children || []) {
          if (f?.type === 'file') map.set(`${splitNode.name}/${classNode.name}/${f.name}`, classNode.name)
        }
      }
    }
    if (truncated || !map.size) return mapped
    // 台账是「历史移动」不是「当前真值」：同一张图可能先被改类/审核移动、又被撤回或手工改回。
    // 台账目标已不在磁盘（且原路径仍在）→ 该条映射过期，丢弃后按磁盘真值兜底，
    // 避免把已回原位的图再次映射到不存在的旧目标（左栏计数错＋大图/缩略图 404）。
    const stale = Object.entries(moves).filter(([from, to]) => !map.has(to) && map.has(from))
    if (stale.length) {
      const fresh = { ...moves }
      for (const [from] of stale) delete fresh[from]
      return clsHealWithTree(applyMoves(fresh), map)
    }
    return clsHealWithTree(mapped, map)
  } catch {
    // 目录树拉不到就保持台账还原后的结果，不影响渲染
    return mapped
  }
}
// 目录树真值兜底（从 clsHealClassifyItems 拆出，行为不变）：路径在磁盘→校正类别；
// 不在→同 split 同文件名唯一候选则跟随；否则丢弃，避免必然 404 的条目留在列表。
const clsHealWithTree = (mapped: any[], map: Map<string, string>) => {
    // 同 split 同文件名 → 候选路径（改类别只换目录，不改文件名；后端改名会带类别前缀）
    const byName = new Map<string, Array<[string, string]>>()
    for (const [p, c] of map) {
      const parts = p.split('/')
      const key = `${parts[0]}/${parts[parts.length - 1]}`
      const arr = byName.get(key) || []
      arr.push([p, c])
      byName.set(key, arr)
    }
    const healed: any[] = []
    for (const it of mapped) {
      if (!it?.class_name) { healed.push(it); continue }
      const p = String(it.image_path || '')
      if (map.has(p)) { healed.push({ ...it, class_name: map.get(p) }); continue }
      const parts = p.split('/')
      const cands = byName.get(`${parts[0]}/${parts[parts.length - 1]}`) || []
      if (cands.length === 1) {
        const [np, nc] = cands[0]
        healed.push({ ...it, image_id: np, image_path: np, class_name: nc })
      }
      // 磁盘上已不存在且无法唯一对应 → 丢弃，避免把必然 404 的条目留在列表里
    }
    return healed
}

// 改类别：调 /classify/reclassify 移动文件。成功后**必须重拉任务详情**：
// 文件已被移走，任务里存的 image_path 全部过期，不刷新下一张就是 404。
const clsOnChangeClass = async (ev: Event) => {
  const sel = ev.target as HTMLSelectElement
  const toClass = String(sel?.value || '')
  const fromClass = clsActiveClass.value
  const item = clsActiveItem.value
  if (!item || !fromClass || toClass === fromClass || clsSealed.value || clsMoving.value) {
    clsSyncSelect()
    return
  }
  const fromIdx = clsActiveIndex.value
  const split = clsSplit.value
  const fromName = clsFileOf(item)
  const oldPath0 = `${split}/${fromClass}/${fromName}`
  clsMoving.value = true
  let newPath0 = ''
  try {
    const res: any = await reclassifyClassifyImage(clsDatasetId.value, {
      split,
      from_class: fromClass,
      filename: fromName,
      to_class: toClass,
    })
    // 后端同名冲突会自动改名，以返回的 to 为准
    const toName = String(res?.to || '').split('/').pop() || fromName
    newPath0 = String(res?.to || `${split}/${toClass}/${toName}`)
    const renamed = toName !== fromName
    // 记台账：刷新后据此把这条任务快照里的旧路径改到新路径（含同名改名的真实新名字）
    clsRememberMove(currentTask.value || '', oldPath0, newPath0)
    // 刷新前先摘掉当前图：否则旧路径（已被移走）会在 items 刷新的空档里再被请求一次 → 404
    clsActiveId.value = ''
    // 重新拉一次任务详情：文件已不在原位，items 里的路径对这张图已经过期
    await loadTaskItems()
    // task.json 快照不会随磁盘移动自动改写（get_task_items 直接读快照），
    // 这里按 reclassify 返回的 from/to 把这一条的路径就地修正，否则这张图会一直 404。
    const oldPath = String(res?.from || `${split}/${fromClass}/${fromName}`)
    const newPath = String(res?.to || `${split}/${toClass}/${toName}`)
    const movedIdx = items.value.findIndex((it: any) => it.image_path === oldPath || it.image_id === oldPath)
    if (movedIdx >= 0) {
      items.value[movedIdx] = {
        ...items.value[movedIdx],
        image_id: newPath,
        image_path: newPath,
        class_name: toClass,
      }
    }
    // 刷新后 val 可能已不存在（被移空），退回可用 split
    if (!clsSplits.value.includes(split)) clsSplit.value = clsSplits.value[0] || 'train'
    const rest = items.value.filter((it: any) => it?.class_name === fromClass && clsItemSplit(it) === split)
    if (rest.length) {
      // 停在原类别，落到原下标：被移走那张后面的图顶上来（已是最后一张则退到前一张）
      clsPickedClass.value = fromClass
      clsActiveId.value = rest[Math.min(fromIdx, rest.length - 1)]?.image_id || ''
      clsShowMoveTip(
        `已把「${fromName}」改到「${toClass}」` +
        (renamed ? `；目标类别已有同名文件，已改名为「${toName}」（原「${fromName}」→ 现「${toName}」）` : '') +
        `。${toClass} 现有 ${Number.isFinite(Number(res?.class_counts?.[toClass])) ? Number(res.class_counts[toClass]) : clsCountIn(split, toClass)} 张`
      )
    } else {
      // 原类别被清空：才切到目标类别，并选中刚移过去那张
      clsPickedClass.value = toClass
      const moved = items.value.find((it: any) =>
        it?.class_name === toClass && clsItemSplit(it) === split && clsFileOf(it) === toName)
      clsActiveId.value = moved?.image_id || ''
      clsShowMoveTip(
        `已把「${fromName}」改到「${toClass}」` +
        (renamed ? `；目标类别已有同名文件，已改名为「${toName}」（原「${fromName}」→ 现「${toName}」）` : '') +
        `。「${fromClass}」已清空，已切到「${toClass}」`
      )
    }
    // 批次1：改类别成功=即时落盘，保存状态自动更新为「已保存」（常驻）
    clsSaveState.value = { kind: 'ok', text: `已把「${fromName}」改到「${toClass}」，划分已保存（即时落盘）`, time: clsNowTime() }
  } catch (e: any) {
    if (!e?.__toastShown) {
      showToast('改类别失败：' + String(e?.response?.data?.detail || e?.message || '未知错误'), 'error', 4500)
    }
    // 失败时磁盘没变，但可能和目标类别目录不同步 → 仍重拉一次，保证看到磁盘真值
    try { await loadTaskItems() } catch { /* 忽略：下面 syncSelect 兜底 */ }
  } finally {
    clsMoving.value = false
    clsSyncSelect()
  }
}

// ==================================================================
// 批次4a：分类大模型审核（页内展开面板，交互照 分类审核_demo_减法版.html）
// 契约：/classify-audit（分类审核_后端契约_20261210.md）。确认是唯一写动作；
// 确认前不提前改本地状态。关闭面板即重置全部状态（批次已在后台的，重开按 batch_id 恢复）。
// ==================================================================
// 批次4b：同一张复核清单接第二个建议来源，4a 默认 qwen 逐字不变
const auditSource = ref<'qwen' | 'local_classify'>('qwen')
const isPreMode = computed(() => auditSource.value === 'local_classify')
const preVersions = ref<any[]>([])
const preVersionsNote = ref('')
const auditOpen = ref(false)
const auditStage = ref<'scope' | 'list' | 'result' | 'report'>('scope')
const auditScope = ref<any>(null)
const auditScopeLoading = ref(false)
const auditSplitTrain = ref(true)
const auditSplitVal = ref(false)
const auditCatChecked = ref<Record<string, boolean>>({})
const clsAuditBatchId = ref('')
const auditStatus = ref<any>(null)
const auditSuggestionsMeta = ref<any>(null)   // suggestions 顶层元信息（verify_mode/mock 等），与批次状态互为兜底
const auditRows = ref<any[]>([])
const auditCandidateClasses = ref<string[]>([])
const auditExcluded = ref<Record<string, boolean>>({})
const auditOverrides = ref<Record<string, string>>({})
const auditBusy = ref(false)
const auditConfirming = ref(false)
const auditUndone = ref(false)
const auditReport = ref<any>(null)
const auditConfirmedCount = ref(0)
const auditError = ref('')
let clsAuditPollTimer: ReturnType<typeof setTimeout> | null = null
let clsAuditPollToken = 0

const auditTotal = computed(() => Number(auditStatus.value?.total ?? auditRows.value.length ?? 0))
const auditDone = computed(() => Number(auditStatus.value?.done ?? 0))
const auditRunning = computed(() => ['running', 'applying'].includes(String(auditStatus.value?.status || '')))
// 教训②：复核方式取接口真实 verify_mode（批次状态 > 清单 > scope），文案随取值映射，未知值兜底显示原文
const auditVerifyMode = computed(() => isPreMode.value
  ? String(auditStatus.value?.verify_mode || auditSuggestionsMeta.value?.verify_mode || 'local_classify_top1_only')
  : String(auditStatus.value?.verify_mode || auditSuggestionsMeta.value?.verify_mode || auditScope.value?.verify_mode || ''))
const AUDIT_VERIFY_TEXT: Record<string, string> = {
  internal_consistency: '复核：同一模型内部一致性检查，非独立复核',
  independent: '复核：独立模型复核',
  local_classify_top1_only: '复核：本地模型单次推理，非独立复核',
}
const auditVerifyText = computed(() => {
  const m = auditVerifyMode.value
  if (!m) return ''
  return AUDIT_VERIFY_TEXT[m] || `复核方式：${m}`
})
// 教训⑥：mock 横幅——接口 mock===true 时常驻（scope/进度/清单/报告四处随取值），文案用接口 mock_note
const auditMock = computed(() => isPreMode.value
  ? (auditStatus.value?.mock === true || auditSuggestionsMeta.value?.mock === true || auditReport.value?.mock === true)
  : (auditStatus.value?.mock === true || auditSuggestionsMeta.value?.mock === true ||
     auditReport.value?.mock === true || auditScope.value?.mock === true))
const auditMockNote = computed(() => String(
  auditStatus.value?.mock_note || auditSuggestionsMeta.value?.mock_note ||
  auditReport.value?.mock_note || auditScope.value?.mock_note || ''))
// paused/cancelled/error/interrupted → 可续跑（已确认应用的批次后端不允许，排除）
const auditResumable = computed(() =>
  ['paused', 'cancelled', 'error', 'interrupted'].includes(String(auditStatus.value?.status || '')))
const auditPauseText = computed(() => String(
  auditStatus.value?.pause_reason || auditStatus.value?.error || '批次已暂停，已完成结果保留，可续跑'))
const auditResuming = ref(false)
const auditExporting = ref(false)
// needs_attention / failed 行单独进「另 N 张需留意」折叠区，主表只放正常行
const auditMainRows = computed(() => auditRows.value.filter((r) => !r.needs_attention && r.status !== 'failed'))
const auditAttentionRows = computed(() => auditRows.value.filter((r) => r.needs_attention || r.status === 'failed'))
const auditRowReason = (row: any) => {
  const reason = String(row?.reason || '').trim()
  const note = String(row?.note || '').trim()
  if (reason && note && reason !== note) return `${reason}（${note}）`
  return reason || note
}
// 范围面板类别顺序与左栏一致（张数多的在前），与 demo 快照同口径
const auditScopeClasses = computed(() => {
  const sc = auditScope.value
  if (!sc) return [] as string[]
  const n = (c: string) => Number(sc.counts?.train?.[c] || 0) + Number(sc.counts?.val?.[c] || 0)
  return [...(sc.classes || [])].sort((a: string, b: string) => n(b) - n(a) || a.localeCompare(b, 'zh'))
})
// 类别色块：沿用平台类别色方案（clsBadgeColor 按类别名哈希取固定色），同类别任何视图颜色恒定
const auditCatColor = (i: number) => clsBadgeColor(auditScopeClasses.value[i] || '')
const auditSelectedClasses = computed(() =>
  (auditScope.value?.classes || []).filter((c: string) => auditCatChecked.value[c]))
const auditSelectedClassCount = computed(() => auditSelectedClasses.value.length)
const auditSplitCount = (sp: string) => {
  const d = auditScope.value?.counts?.[sp] || {}
  return Object.values(d).reduce((s: number, n: any) => s + Number(n || 0), 0)
}
const auditCatCount = (c: string) => {
  let n = 0
  if (auditSplitTrain.value) n += Number(auditScope.value?.counts?.train?.[c] || 0)
  if (auditSplitVal.value) n += Number(auditScope.value?.counts?.val?.[c] || 0)
  return n
}
const auditSelectedImageCount = computed(() =>
  auditSelectedClasses.value.reduce((s: number, c: string) => s + auditCatCount(c), 0))
const auditEffective = (row: any) => {
  const v = auditOverrides.value[row.image_id]
  return v !== undefined ? v : (row.suggested_class || '')
}
const auditSetOverride = (row: any, v: string) => {
  // 选回原建议 = 取消人工改判（与 demo overrides 语义一致）
  if (!v || v === row.suggested_class) delete auditOverrides.value[row.image_id]
  else auditOverrides.value[row.image_id] = v
}
// 批次4b：top5 候选只用于复核备选下拉与展示（契约 §5，with_top5=false 时后端返回 []）
const auditTop5Text = (row: any) => {
  const list = Array.isArray(row?.top5_candidates) ? row.top5_candidates : []
  if (!list.length) return '—'
  return list.map((c: any) => `${c.class} ${c.confidence}`).join(' / ')
}
const auditOverrideOptions = (row: any) => {
  const opts = [...auditCandidateClasses.value]
  if (isPreMode.value) {
    for (const c of (Array.isArray(row?.top5_candidates) ? row.top5_candidates : [])) {
      if (c?.class && !opts.includes(String(c.class))) opts.push(String(c.class))
    }
  }
  return opts
}
const loadPreVersions = async () => {
  preVersionsNote.value = ''
  try {
    const res: any = await getClassifyPreModels()
    preVersions.value = Array.isArray(res?.versions) ? res.versions : []
    preVersionsNote.value = String(res?.note || '')
    if (!modelCfg.value.preModelId && preVersions.value.length) {
      modelCfg.value.preModelId = preVersions.value[0].model_id
    }
    if (modelCfg.value.preModelId && !preVersions.value.some((v: any) => v.model_id === modelCfg.value.preModelId)) {
      modelCfg.value.preModelId = preVersions.value[0]?.model_id || ''
    }
  } catch (e: any) {
    preVersions.value = []
    const d = e?.response?.data?.detail
    preVersionsNote.value = typeof d === 'string' && d ? d : '分类模型版本读取失败，请稍后重试'
  }
}
const auditExcNote = (row: any) => String(row?.note || '').trim()
const auditWillChange = (row: any) => {
  if (auditExcluded.value[row.image_id]) return false
  const eff = auditEffective(row)
  if (!eff || eff === row.from_class) return false
  // 契约：in_change_list=false（低置信度/存疑/失败）默认不进改动清单；人工改判视为显式纳入
  const human = Object.prototype.hasOwnProperty.call(auditOverrides.value, row.image_id)
  return human || row.in_change_list === true
}
const auditPendingCount = computed(() => auditRows.value.filter(auditWillChange).length)
const auditReportRows = computed(() =>
  ((auditReport.value?.items || []) as any[]).filter((it) => ['moved', 'restored', 'already_restored', 'conflict'].includes(String(it.result))))
const auditResultText = (it: any) => {
  const map: Record<string, string> = {
    moved: '已改', restored: '已撤回', already_restored: '已撤回',
    conflict: '冲突未覆盖', failed: '失败', skipped: '未改',
  }
  return map[String(it.result)] || String(it.result || '')
}
const auditResultMsg = computed(() => {
  if (auditUndone.value) return `已撤回本次（${auditConfirmedCount.value} 张），文件已恢复到改前状态`
  const s = auditReport.value?.summary
  if (s && Number(s.failed) > 0 && Number(s.success) < Number(s.changed)) {
    return `应用未全部成功：已改 ${s.success}/${s.changed} 张，失败项已按备份自动撤回，文件保持改前状态`
  }
  return `已改 ${auditConfirmedCount.value} 张，已备份，可撤回`
})

// 教训⑤：错误统一中文可读——业务错误取接口中文 detail（422 数组转文本）；
// 兜底文案绝不回显 SystemExit 等内部原文（后端已归一，这里再兜一层网络/未知异常）
const auditErrText = (e: any, fallback: string): string => {
  // 接口中文 detail 优先（5xx 已由全局拦截器 toast 过，这里仍要在面板行内常驻可见）
  const d = e?.response?.data?.detail
  if (typeof d === 'string' && d) return d
  if (d) return errText(e)
  if (e?.__toastShown) return ''   // 网络级异常已弹「网络异常」toast，不再重复
  const m = String(e?.message || '')
  if (!m || /SystemExit|Traceback|internal server error/i.test(m)) return fallback
  return m
}

const auditStopPolling = () => {
  clsAuditPollToken++
  if (clsAuditPollTimer) { clearTimeout(clsAuditPollTimer); clsAuditPollTimer = null }
}
const auditResetState = () => {
  auditStopPolling()
  auditScope.value = null
  auditScopeLoading.value = false
  clsAuditBatchId.value = ''
  auditStatus.value = null
  auditSuggestionsMeta.value = null
  auditRows.value = []
  auditResuming.value = false
  auditExporting.value = false
  auditCandidateClasses.value = []
  auditExcluded.value = {}
  auditOverrides.value = {}
  auditBusy.value = false
  auditConfirming.value = false
  auditUndone.value = false
  auditReport.value = null
  auditConfirmedCount.value = 0
  auditError.value = ''
  auditSplitTrain.value = true
  auditSplitVal.value = false
}
const auditApplyStatus = (st: any) => {
  auditStatus.value = st
  if (Array.isArray(st?.candidate_classes) && st.candidate_classes.length) {
    auditCandidateClasses.value = st.candidate_classes
  }
}
// 按批次状态决定落在哪一步（重开面板恢复 / 轮询收敛共用）
const auditStageForStatus = (st: any) => {
  const s = String(st?.status || '')
  if (['applied', 'rolled_back', 'partial_rollback'].includes(s)) {
    auditConfirmedCount.value = Number(st.applied || auditConfirmedCount.value || 0)
    auditUndone.value = ['rolled_back', 'partial_rollback'].includes(s)
    auditStage.value = 'result'
  } else if (s === 'apply_failed') {
    auditStage.value = 'result'
  } else {
    auditStage.value = 'list'
  }
}
const auditLoadSuggestions = async () => {
  if (!clsAuditBatchId.value) return
  const res: any = await getClassifyAuditSuggestions(clsAuditBatchId.value)
  auditSuggestionsMeta.value = res
  auditRows.value = res.suggestions || []
  if (Array.isArray(res.candidate_classes) && res.candidate_classes.length) {
    auditCandidateClasses.value = res.candidate_classes
  }
  if (!auditStatus.value) auditApplyStatus(res)
}
const auditPoll = async () => {
  if (!auditOpen.value || !clsAuditBatchId.value) return
  const token = clsAuditPollToken
  try {
    const st: any = await getClassifyAuditBatch(clsAuditBatchId.value)
    if (token !== clsAuditPollToken || !auditOpen.value) return
    auditApplyStatus(st)
    const s = String(st.status || '')
    if (s === 'running') {
      clsAuditPollTimer = setTimeout(auditPoll, 1500)
      return
    }
    if (s === 'applying') {
      // 确认应用在后台移动文件：只轮询进度（applied/apply_total），不动清单
      auditConfirmedCount.value = Number(st.applied || 0)
      clsAuditPollTimer = setTimeout(auditPoll, 1500)
      return
    }
    // 非 running：拉全量清单落定；error/paused 把原因显给当前行区
    await auditLoadSuggestions()
    if (token !== clsAuditPollToken || !auditOpen.value) return
    if (s === 'error' || s === 'paused') {
      auditError.value = String(st.pause_reason || st.error || '批次已暂停，可在后台续跑后再确认')
    }
    if (['applied', 'apply_failed', 'rolled_back', 'partial_rollback'].includes(s)) {
      try { auditReport.value = await getClassifyAuditReport(clsAuditBatchId.value) } catch { /* 报告缺失不阻断 */ }
      auditConfirmedCount.value = Number(st.applied || auditReport.value?.summary?.changed || 0)
      auditStageForStatus(st)
    }
  } catch (e: any) {
    if (token !== clsAuditPollToken || !auditOpen.value) return
    const t = auditErrText(e, '读取审核进度失败，正在自动重试')
    if (t) auditError.value = t
    clsAuditPollTimer = setTimeout(auditPoll, 3000)
  }
}
const auditOpenPanelWithSource = async (source: 'qwen' | 'local_classify') => {
  if (clsSealed.value || !clsDatasetId.value) return
  auditSource.value = source
  if (isPreMode.value && !preVersions.value.length) await loadPreVersions()
  auditResetState()
  auditOpen.value = true
  auditStage.value = 'scope'
  auditScopeLoading.value = true
  try {
    const sc: any = await getClassifyAuditScope(clsDatasetId.value)
    auditScope.value = sc
    const checked: Record<string, boolean> = {}
    for (const c of sc.classes || []) {
      checked[c] = isPreMode.value
        ? ((modelCfg.value.preClasses || []).length ? modelCfg.value.preClasses.includes(c) : true)
        : true   // 4a 默认全选逐字不变
    }
    auditCatChecked.value = checked
    // 4a 默认只勾 train；4b 取模型设置里的作用范围默认
    auditSplitTrain.value = isPreMode.value ? modelCfg.value.preSplitTrain !== false : true
    auditSplitVal.value = isPreMode.value ? modelCfg.value.preSplitVal === true : false
    // 面板关着时批次仍在后台跑：重开按 batch_id 恢复，不重复开局（4a/4b 键隔离）
    const batchKey = isPreMode.value
      ? 'classifyPreLastBatch:' + clsDatasetId.value
      : 'classifyAuditLastBatch:' + clsDatasetId.value
    const lastId = sessionStorage.getItem(batchKey) || ''
    if (lastId) {
      try {
        const st: any = await getClassifyAuditBatch(lastId)
        const dsId = clsDatasetId.value
        clsAuditBatchId.value = lastId
        auditApplyStatus(st)
        const s = String(st.status || '')
        if (s === 'running') {
          auditStage.value = 'list'
          await auditLoadSuggestions()
          auditPoll()
        } else if (s === 'applying') {
          // 确认应用后台进行中：落结果页并轮询到终态（auditPoll 会取报告）
          auditStage.value = 'result'
          auditConfirmedCount.value = Number(st.applied || 0)
          auditPoll()
        } else if (['done', 'paused', 'cancelled', 'error', 'interrupted', 'applied', 'apply_failed', 'rolled_back', 'partial_rollback'].includes(s)) {
          await auditLoadSuggestions()
          // 暂停/出错重开面板也要看到原因（续跑按钮由 auditResumable 自动出现）
          if (['paused', 'error', 'interrupted'].includes(s)) {
            auditError.value = String(st.pause_reason || st.error || '批次已中断，可续跑')
          }
          if (['applied', 'apply_failed', 'rolled_back', 'partial_rollback'].includes(s)) {
            try { auditReport.value = await getClassifyAuditReport(lastId) } catch { /* 忽略 */ }
            auditConfirmedCount.value = Number(st.applied || auditReport.value?.summary?.changed || 0)
          }
          auditStageForStatus(st)
          if (clsDatasetId.value !== dsId) return
        }
      } catch { /* 旧批次已清理：留在范围步 */ }
    }
  } catch (e: any) {
    const t = auditErrText(e, '读取审核范围失败，请稍后重试')
    if (t) auditError.value = t
  } finally {
    auditScopeLoading.value = false
  }
}
// 模板入口：4a 按钮仍调原函数（默认 qwen），预分类按钮显式切到 local_classify
const auditOpenPanel = () => auditOpenPanelWithSource('qwen')
const auditOpenPrePanel = () => auditOpenPanelWithSource('local_classify')
const auditClosePanel = () => {
  auditOpen.value = false
  auditResetState()
}
const auditStart = async () => {
  const sc = auditScope.value
  if (!sc || auditBusy.value) return
  if (sc.sealed || !sc.writable) {
    auditError.value = isPreMode.value
      ? '该数据集已封板（只读）：不能启动模型预分类，也不会移动任何文件'
      : '该数据集已封板（只读）：不能启动大模型审核，也不会移动任何文件'
    return
  }
  const splits = [
    ...(auditSplitTrain.value ? ['train'] : []),
    ...(auditSplitVal.value ? ['val'] : []),
  ]
  if (!splits.length) { auditError.value = '请至少勾选一个划分（train / val）'; return }
  if (!auditSelectedClassCount.value || !auditSelectedImageCount.value) {
    auditError.value = '请至少勾选一个有图片的类别'
    return
  }
  if (isPreMode.value) {
    if (!modelCfg.value.preModelId) {
      auditError.value = '本地预分类必须选择分类模型版本（model_id）'
      return
    }
    const th = Number(modelCfg.value.preTop1Threshold)
    if (!Number.isFinite(th) || th < 0 || th > 1) {
      auditError.value = 'top1_threshold 必须是 0~1 的数字'
      return
    }
  }
  auditBusy.value = true
  auditError.value = ''
  try {
    // 4a 请求逐字不变；4b 走独立 API 封装，字段按契约（不传 only_advice / concurrency）
    const res: any = isPreMode.value
      ? await startClassifyPreBatch({
          task_id: currentTask.value || sc.task_id || '',
          dataset_id: clsDatasetId.value,
          classes: auditSelectedClasses.value,
          splits,
          source: 'local_classify',
          model_id: modelCfg.value.preModelId,
          top1_threshold: Number(modelCfg.value.preTop1Threshold),
          with_top5: !!modelCfg.value.preWithTop5,
        })
      : await startClassifyAuditBatch({
          task_id: currentTask.value || sc.task_id || '',
          dataset_id: clsDatasetId.value,
          classes: auditSelectedClasses.value,   // 全选也显式传，避免后端按全目录取
          splits,
        })
    clsAuditBatchId.value = res.batch_id
    const batchKey = isPreMode.value
      ? 'classifyPreLastBatch:' + clsDatasetId.value
      : 'classifyAuditLastBatch:' + clsDatasetId.value
    sessionStorage.setItem(batchKey, res.batch_id)
    auditApplyStatus(res)
    auditRows.value = []
    auditExcluded.value = {}
    auditOverrides.value = {}
    auditStage.value = 'list'
    await auditLoadSuggestions().catch(() => { /* 首拉失败由轮询兜底 */ })
    auditPoll()
  } catch (e: any) {
    const t = auditErrText(e, '启动审核失败，请稍后重试')
    if (t) auditError.value = t
  } finally {
    auditBusy.value = false
  }
}
// 确认成功/撤回后：按报告台账记「旧路径→新路径」，再重拉任务条目。
// 不提前改 items：磁盘真值以 loadTaskItems（含 clsHealClassifyItems 校正）为准。
const auditSyncAfterWrite = async (report: any) => {
  const taskId = currentTask.value || ''
  for (const it of report?.items || []) {
    const from = String(it.image_id || '')
    if (it.result === 'moved' && it.actual_path) clsRememberMove(taskId, from, String(it.actual_path))
    // 撤回：台账记「移动后路径→原位」（旧版记 from→from 是空操作，清不掉 confirm 写入的
    // from→新路径 映射，导致撤回后左栏仍按旧映射显示、且对已不存在的旧路径发 404 请求）
    if (['restored', 'already_restored'].includes(String(it.result)) && it.actual_path) {
      clsRememberMove(taskId, String(it.actual_path), from)
    }
  }
  await loadTaskItems()
}
const auditConfirm = async () => {
  if (!clsAuditBatchId.value || auditConfirming.value || auditRunning.value) return
  const changes = auditRows.value.filter(auditWillChange).map((row) => ({
    image_id: row.image_id,
    to_class: auditEffective(row),
    human_edited: Object.prototype.hasOwnProperty.call(auditOverrides.value, row.image_id),
  }))
  if (!changes.length) return
  auditConfirming.value = true
  auditError.value = ''
  const token = clsAuditPollToken
  try {
    // 后端 confirm 为异步：立即返回 applying（或空清单时直接 applied+report），
    // 真正移动在后台协程完成，必须轮询批次状态到终态再取报告，不能把 applying 当失败。
    const res: any = await confirmClassifyAuditBatch(clsAuditBatchId.value, changes)
    auditStage.value = 'result'
    let report: any = res?.report || null
    let st: any = res
    if (!report) {
      for (let i = 0; i < 240; i++) {   // 1.5s × 240 ≈ 6 分钟上限，超时留在结果页可刷新
        await new Promise((r) => setTimeout(r, 1500))
        if (token !== clsAuditPollToken || !auditOpen.value) return
        st = await getClassifyAuditBatch(clsAuditBatchId.value)
        auditApplyStatus(st)
        if (String(st.status || '') !== 'applying') break
      }
      if (String(st.status || '') === 'applying') {
        auditError.value = '应用仍在后台进行，可稍后重开面板查看结果'
        return
      }
      try { report = await getClassifyAuditReport(clsAuditBatchId.value) } catch { /* 报告缺失不阻断 */ }
    }
    auditReport.value = report
    auditApplyStatus(st)
    auditConfirmedCount.value = Number(report?.summary?.success ?? st?.applied ?? changes.length)
    // apply_failed / partial_rollback 时后端已自动撤回；applied 保持可撤
    auditUndone.value = ['rolled_back', 'partial_rollback', 'apply_failed'].includes(String(st?.status || report?.status || ''))
    if (String(st?.status || '') === 'apply_failed') {
      auditError.value = String(st?.error || '应用失败，已按备份自动撤回')
    }
    await auditSyncAfterWrite(report)
  } catch (e: any) {
    const t = auditErrText(e, '确认应用失败，请稍后重试')
    if (t) auditError.value = t
  } finally {
    auditConfirming.value = false
  }
}
const auditUndo = async () => {
  if (!clsAuditBatchId.value || auditUndone.value || auditBusy.value) return
  auditBusy.value = true
  auditError.value = ''
  try {
    const res: any = await rollbackClassifyAuditBatch(clsAuditBatchId.value)
    auditUndone.value = true
    auditReport.value = res.report || auditReport.value
    if ((res.conflicts || []).length) {
      auditError.value = `有 ${res.conflicts.length} 张原位已有不同文件，未覆盖（详见报告「冲突未覆盖」行）`
    }
    await auditSyncAfterWrite(res.report)
  } catch (e: any) {
    const t = auditErrText(e, '撤回失败，请稍后重试')
    if (t) auditError.value = t
  } finally {
    auditBusy.value = false
  }
}
// 续跑（后端重跑无结果＋上轮 failed，failed 归零重算，batch_id 不变）；resumed=0 表示已跑完，直接落定
const auditResume = async () => {
  if (!clsAuditBatchId.value || auditResuming.value) return
  auditResuming.value = true
  auditError.value = ''
  try {
    const res: any = await resumeClassifyAuditBatch(clsAuditBatchId.value)
    const st: any = await getClassifyAuditBatch(clsAuditBatchId.value)
    auditApplyStatus(st)
    if (String(res?.status || st.status) === 'running') {
      auditPoll()
    } else {
      await auditLoadSuggestions()
    }
  } catch (e: any) {
    const t = auditErrText(e, '续跑失败，请稍后重试')
    if (t) auditError.value = t
  } finally {
    auditResuming.value = false
  }
}
// 教训③：导出报告 CSV（后端 /report.csv 生成，UTF-8 BOM；默认只导改动行，脚注口径一致）
const auditExportCsv = async () => {
  if (!clsAuditBatchId.value || auditExporting.value) return
  auditExporting.value = true
  try {
    const blob = await downloadClassifyAuditReportCsv(clsAuditBatchId.value)
    downloadFile(blob, `${clsAuditBatchId.value}_report.csv`)
  } catch (e: any) {
    if (!e?.__toastShown) {
      showToast('导出 CSV 失败：' + (auditErrText(e, '未知错误') || '未知错误'), 'error', 4000)
    }
  } finally {
    auditExporting.value = false
  }
}
const auditShowReport = async () => {
  auditStage.value = 'report'
  if (auditReport.value || !clsAuditBatchId.value) return
  try {
    auditReport.value = await getClassifyAuditReport(clsAuditBatchId.value)
  } catch (e: any) {
    const t = auditErrText(e, '读取报告失败，请稍后重试')
    if (t) auditError.value = t
  }
}
// 换任务：面板与状态全部归零，绝不把上一个数据集的批次带过来
watch(currentTask, () => {
  auditOpen.value = false
  auditResetState()
})

onUnmounted(() => {
  auditStopPolling()
  unbindWindowListeners()
  // 组件真正销毁才摘跨标签消息监听（keep-alive 的 deactivated 不会走这里）
  unbindReviewMessageListener()
  // 离开页面：抠图队列清空，在途结果也不再落地，免得往已经卸载的画布上写
  cutoutGone = true
  cutoutQueue.value = []
  // 离页时若有未保存改动，尝试立即保存
  if (dirty.value) persistAnnotation(true)
  saveAnnotateState()
})
</script>

<style scoped>
/* 千问 VL 配置弹窗 */
.modal-overlay {
  position: fixed;
  inset: 0;
  background: rgba(0, 0, 0, 0.45);
  display: flex;
  align-items: center;
  justify-content: center;
  z-index: 1000;
}
.modal-box {
  background: #fff;
  border-radius: 10px;
  padding: 20px 24px;
  width: 460px;
  max-width: 92vw;
  max-height: 86vh;
  overflow: auto;
  box-shadow: 0 8px 32px rgba(0, 0, 0, 0.2);
}
.modal-box h3 {
  margin: 0 0 8px;
  font-size: 16px;
}
.modal-box .row {
  display: flex;
  align-items: center;
  gap: 8px;
  margin: 10px 0;
  font-size: 13px;
  color: #333;
}
/* 批次E：仅收紧"勾选框行"。不能改 .modal-box .row 本体 —— 同一弹窗里
   「接入方式/服务地址/模型名/API Key/超时」等行内是 .w-input{flex:1}，
   若整条 .row 收成 fit-content，这些输入框会塌成默认窄宽（回归）。 */
.modal-box .row:has(> input[type="checkbox"]) {
  width: fit-content;
}
.modal-box .hint {
  font-size: 12px;
  color: #7f8c8d;
  line-height: 1.5;
  margin: 4px 0 12px;
  background: #f8f9fa;
  border-radius: 6px;
  padding: 8px 10px;
}
.modal-box .w-input {
  flex: 1;
  min-width: 0;
  padding: 6px 8px;
  border: 1px solid #d0d7de;
  border-radius: 6px;
  font-size: 13px;
}
.modal-box .w-input.short {
  flex: 0 0 80px;
}
.modal-footer {
  display: flex;
  justify-content: flex-end;
  gap: 10px;
  margin-top: 16px;
}
.modal-footer button {
  padding: 7px 18px;
  border-radius: 6px;
  border: 1px solid #d0d7de;
  background: #fff;
  cursor: pointer;
}
.modal-footer button.primary {
  background: #3d7eff;
  color: #fff;
  border-color: #3d7eff;
}
.info-box {
  background: #fff3cd;
  border: 1px solid #ffc107;
  padding: 0.75rem;
  border-radius: 4px;
  margin-bottom: 1rem;
  color: #856404;
}

.form-group small {
  display: block;
  margin-top: 0.25rem;
  color: #7f8c8d;
  font-size: 0.875rem;
}

.annotate-workspace {
  display: grid;
  grid-template-columns: 200px 1fr 250px;
  gap: 1rem;
  margin-top: 1rem;
}

.sidebar, .canvas-area, .annotations-panel {
  background: white;
  border-radius: 8px;
  padding: 1rem;
}

/* grid 列允许收缩：防止大尺寸画布把中间列撑到原图宽度，顶开右侧面板 */
.canvas-area, .annotations-panel {
  min-width: 0;
}

/* 右侧标注面板：贴住视口顶部，长列表滚动时操作区始终可见 */
.annotations-panel {
  position: sticky;
  top: 1rem;
  align-self: start;
  display: flex;
  flex-direction: column;
}

.ann-panel-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 0.5rem;
}

.ann-panel-header h3 {
  margin: 0;
}

.more-wrap {
  position: relative;
}

.more-btn {
  width: auto !important;
  margin-bottom: 0 !important;
  padding: 0.3rem 0.6rem;
  font-size: 0.8rem;
  background: #eef0f3;
  border: 1px solid #d0d3d8;
  border-radius: 4px;
  color: #333;
  cursor: pointer;
  display: inline-flex;
  align-items: center;
  white-space: nowrap;
}

.more-btn:hover,
.more-btn.active {
  background: #e2e5ea;
}

.menu-backdrop {
  position: fixed;
  inset: 0;
  z-index: 24;
}

.more-menu {
  position: absolute;
  right: 0;
  top: calc(100% + 4px);
  width: 210px;
  background: #fff;
  border: 1px solid #ddd;
  border-radius: 6px;
  box-shadow: 0 4px 12px rgba(0, 0, 0, 0.12);
  z-index: 25;
  padding: 0.4rem;
}

.more-menu button,
.more-menu .import-label {
  width: 100%;
  margin-bottom: 0.25rem;
  font-size: 0.85rem;
}

.more-menu button.primary {
  background: #1c64f2;
  color: #fff;
  border: none;
}
.more-menu button.primary:hover { background: #1a56d8; }
.more-menu .menu-hint {
  padding: 0.35rem 0.5rem;
  margin-bottom: 0.25rem;
  font-size: 0.78rem;
  color: #92400e;
  background: #fffbeb;
  border: 1px dashed #f5c26b;
  border-radius: 4px;
  text-align: center;
}

.more-menu .import-label {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 0.25rem;
  padding: 0.5rem;
  border: 1px solid #d0d3d8;
  border-radius: 4px;
  background: #eef0f3;
  color: #333;
  cursor: pointer;
  text-align: center;
  box-sizing: border-box;
}

.more-menu .import-label:hover {
  background: #e2e5ea;
}

/* 单图操作固定栏：标签列表滚动时保持可见 */
.ann-fixed-actions {
  margin-top: 0.5rem;
  border-top: 1px solid #eee;
  padding-top: 0.5rem;
}

.ann-action-row {
  display: flex;
  gap: 0.4rem;
  margin-top: 0.5rem;
}

.ann-action-row button {
  flex: 1;
  margin-bottom: 0 !important;
  min-width: 0;
}

.ann-action-row .primary {
  background: #3498db;
  border-color: #3498db;
  color: #fff;
}

.ann-action-row .primary:hover:not(:disabled) {
  background: #2980b9;
}

.image-list {
  max-height: 400px;
  overflow-y: auto;
  margin: 1rem 0;
}

/* 「图片列表 (N)」可双击跳转到指定张数 */
.list-title {
  cursor: pointer;
  user-select: none;
}

/* 未标注队列里刚标完仍被钉住的图，给一行说明，避免「筛选数字 vs 列表张数」看着不一致 */
.pinned-hint {
  font-size: 0.7rem;
  color: #2c6ec5;
  background: #eaf2ff;
  border-radius: 6px;
  padding: 3px 6px;
  margin-bottom: 0.4rem;
}

/* 图片名搜索框 */
.image-search {
  position: relative;
  display: flex;
  align-items: center;
  margin-bottom: 0.4rem;
}

.image-search-input {
  width: 100%;
  padding: 0.4rem 1.7rem 0.4rem 0.6rem;
  font-size: 0.85rem;
  border-radius: 6px;
  border: 1px solid #ddd;
  background: #fff;
  color: #333;
  box-sizing: border-box;
}

.image-search-input:focus {
  outline: none;
  border-color: #3498db;
}

.image-search-clear {
  position: absolute;
  right: 0.35rem;
  padding: 0.1rem 0.3rem;
  font-size: 0.8rem;
  line-height: 1;
  color: #95a5a6;
  background: none;
  border: none;
  cursor: pointer;
}

.image-search-clear:hover {
  color: #2c3e50;
}

/* 筛选/搜索生效时，标题里的全量数用灰字弱化 */
.list-count-total {
  color: #95a5a6;
  font-weight: normal;
  font-size: 0.85em;
}

.nav-pos {
  padding: 0.4rem 0 0.1rem;
  text-align: center;
  font-size: 0.78rem;
  color: #7f8c8d;
  font-variant-numeric: tabular-nums;
}

/* 游标可点击跳转：默认只做轻微提示，避免抢列表的视觉重心 */
.nav-pos.jumpable {
  cursor: pointer;
  border-radius: 4px;
  transition: background 0.15s, color 0.15s;
}
.nav-pos.jumpable:hover {
  background: #eef3f8;
  color: #2c3e50;
}
.nav-pos.editing {
  display: flex;
  align-items: center;
  justify-content: center;
  gap: 0.25rem;
  color: #2c3e50;
}
.nav-pos .pos-text {
  white-space: nowrap;
}
.nav-pos-input {
  padding: 0.1rem 0.3rem;
  border: 1px solid #3498db;
  border-radius: 3px;
  font-size: 0.78rem;
  font-family: inherit;
  font-variant-numeric: tabular-nums;
  text-align: center;
  color: #2c3e50;
  background: #fff;
  outline: none;
  min-width: 2.5ch;
}

.image-filter {
  position: relative;
  margin: 0.75rem 0 0.25rem;
}

.filter-dropdown {
  position: relative;
}

.filter-trigger {
  width: 100%;
  padding: 0.4rem 0.6rem;
  font-size: 0.85rem;
  border-radius: 6px;
  border: 1px solid #ddd;
  background: #fff;
  color: #333;
  cursor: pointer;
  display: flex;
  justify-content: space-between;
  align-items: center;
}

.filter-trigger:hover {
  border-color: #3498db;
}

.filter-caret {
  font-size: 0.7rem;
  color: #95a5a6;
}

.filter-menu {
  position: absolute;
  top: calc(100% + 4px);
  left: 0;
  right: 0;
  background: #fff;
  border: 1px solid #ddd;
  border-radius: 6px;
  box-shadow: 0 4px 12px rgba(0, 0, 0, 0.12);
  z-index: 20;
  padding: 0.25rem 0;
}

.filter-menu-item {
  padding: 0.4rem 0.75rem;
  font-size: 0.85rem;
  color: #333;
  cursor: pointer;
  display: flex;
  justify-content: space-between;
  align-items: center;
}

.filter-menu-item:hover {
  background: #f0f6ff;
}

.filter-menu-item.active {
  background: #3498db;
  color: #fff;
}

.filter-menu-item.sub {
  padding-left: 1.5rem;
  color: #555;
}

.filter-menu-group {
  border-top: 1px solid #f0f0f0;
  border-bottom: 1px solid #f0f0f0;
  margin: 0.15rem 0;
}

.filter-menu-item.group-header {
  font-weight: 600;
}

/* "轮廓质量"这类纯分组标题：不可点、无悬停态 */
.filter-menu-item.group-header.label-only {
  cursor: default;
  pointer-events: none;
  color: #888;
}

.filter-count {
  font-size: 0.7rem;
  background: rgba(0, 0, 0, 0.08);
  border-radius: 8px;
  padding: 0 0.35rem;
  line-height: 1.3;
  flex-shrink: 0;
}

.filter-menu-item.active .filter-count {
  background: rgba(255, 255, 255, 0.25);
}

.empty-filter {
  padding: 1rem;
  color: #95a5a6;
  text-align: center;
  font-size: 0.85rem;
}

.image-item {
  padding: 0.5rem;
  cursor: pointer;
  border-radius: 4px;
  margin-bottom: 0.25rem;
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 0.4rem;
}

.image-item-name {
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
  flex: 1;
}

.image-item-badges {
  display: flex;
  gap: 0.25rem;
  flex-shrink: 0;
}

.img-badge {
  font-size: 0.7rem;
  line-height: 1;
  padding: 0.2rem 0.35rem;
  border-radius: 4px;
  font-weight: 600;
}

.img-badge.ok {
  color: #2ecc71;
  background: rgba(46, 204, 113, 0.12);
}

.img-badge.ai {
  color: #fff;
  background: #e67e22;
}

.img-badge.hard {
  color: #e74c3c;
  background: rgba(231, 76, 60, 0.15);
}

.img-badge.bg {
  color: #7f8c8d;
  background: rgba(127, 140, 141, 0.15);
}

/* 批量审核结论徽标：颜色按严重度（红=需改标签/删框，橙=漏标粘连，黄=不精准，紫=合规，绿=通过） */
.img-badge.audit { font-size: 0.66rem; padding: 0.2rem 0.3rem; letter-spacing: -0.3px; }
.img-badge.audit.at-label_error { color: #fff; background: #c0392b; }
.img-badge.audit.at-missing     { color: #fff; background: #e67e22; }
.img-badge.audit.at-merged      { color: #fff; background: #d35400; }
.img-badge.audit.at-imprecise   { color: #7d5a00; background: #f5d76e; }
.img-badge.audit.at-compliance  { color: #fff; background: #8e44ad; }
.img-badge.audit.at-clean       { color: #1e8449; background: rgba(46, 204, 113, 0.18); }
.filter-menu-item.audit-refresh { color: #2980b9; font-style: italic; }

.sample-type-group {
  display: inline-flex;
  align-items: center;
  gap: 0.3rem;
  margin-right: 0.5rem;
}

.sample-type-label {
  font-size: 0.78rem;
  color: #7f8c8d;
}

.sample-type-btn {
  font-size: 0.75rem;
  padding: 0.25rem 0.5rem;
  border: 1px solid #bdc3c7;
  border-radius: 4px;
  background: #fff;
  color: #555;
  cursor: pointer;
}

.sample-type-btn.active {
  border-color: #3498db;
  background: #3498db;
  color: #fff;
}

.image-item:hover {
  background: #ecf0f1;
}

.image-item.active {
  background: #3498db;
  color: white;
}

.image-item.active .img-badge.ok {
  color: #fff;
  background: transparent;
}

.image-item.active .img-badge.ai {
  color: #fff;
  background: rgba(255, 255, 255, 0.35);
}

.image-item.annotated {
  border-left: 3px solid #2ecc71;
}

.canvas-container {
  position: relative;
  border: 2px solid #ddd;
  overflow: hidden;
  /* 确定高度（而非依赖画布内容自撑）：大图不再把布局顶开，小图也有稳定的适配区域
     底部让出工具条那一行的高度，整块区域总高保持不变 */
  height: min(600px, calc(100vh - 376px));
  min-height: 240px;
  cursor: crosshair;
  /* 图片小于显示框时居中；图片过大溢出时 margin 自动归零，从左上滚动不受影响 */
  display: flex;
}

/* 缩放/绘制工具条：画布下方独占一行，不再浮在画面上挡住要标注的区域 */
.view-toolbar {
  display: flex;
  align-items: center;
  gap: 0.5rem;
  background: #33363d;
  color: #fff;
  border: 2px solid #ddd;
  border-top: none;
  border-radius: 0 0 6px 6px;
  padding: 5px 8px;
  font-size: 0.8rem;
  /* 窗口太窄时折行，而不是把右边的按钮裁掉（这一行在画面外，变高也不挡图） */
  flex-wrap: wrap;
}

/* 分割填充遮盖度滑块 */
.alpha-ctl {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  color: #ccc;
  font-size: 0.75rem;
  white-space: nowrap;
}
.alpha-ctl input[type="range"] {
  width: 72px;
  accent-color: #4a9eff;
  cursor: pointer;
}

.view-hint {
  color: #ccc;
  font-size: 0.75rem;
  margin-right: 0.5rem;
  /* 独占剩余宽度并把按钮顶到右侧；窗口太窄时自己省略号，不撑破这一行 */
  flex: 1;
  min-width: 0;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}

.view-toolbar .small {
  min-width: 26px;
  height: 26px;
  padding: 0;
  line-height: 1;
}

/* 工具条开关按钮（边缘/吸附/轮廓绘制）激活态：红色 = 功能已开启，一眼可辨 */
.view-toolbar .small.active {
  background: #dc3545;
  border-color: #dc3545;
  color: #fff;
  width: auto;
  padding: 0 0.5rem;
}

.view-hint.poly-hint {
  color: #17a2b8;
}

/* 左侧标注框条目标签前的颜色块 */
.box-color {
  display: inline-block;
  width: 12px;
  height: 12px;
  border-radius: 3px;
  margin-right: 0.5rem;
  flex: none;
}

/* 交互式标注提示条与激活按钮 */
.interactive-hint {
  font-size: 0.8rem;
  color: #e67e22;
  background: #fdf3e7;
  border: 1px solid #f5c6a0;
  border-radius: 4px;
  padding: 0.4rem 0.6rem;
  margin-bottom: 0.5rem;
  display: flex;
  align-items: center;
  gap: 0.4rem;
}

.annotations-panel button.active {
  background: #e67e22;
  color: #fff;
  border-color: #e67e22;
}

/* 导入 YOLO 标注按钮（label 包裹 file input） */
.import-label {
  display: inline-flex;
  align-items: center;
  gap: 0.4rem;
  padding: 0.45rem 0.8rem;
  border: 1px solid #ddd;
  border-radius: 4px;
  background: #fff;
  cursor: pointer;
  font-size: 0.9rem;
}

.import-label:hover {
  border-color: #42b983;
  color: #42b983;
}

.import-input {
  display: none;
}

.ai-btn.small {
  padding: 0.3rem 0.6rem;
  font-size: 0.8rem;
}

.img-nav-btn {
  position: absolute;
  top: 50%;
  transform: translateY(-50%);
  width: 44px;
  height: 44px;
  padding: 0;
  border-radius: 50%;
  background: rgba(0, 0, 0, 0.45);
  color: #fff;
  font-size: 28px;
  font-weight: bold;
  line-height: 1;
  display: flex;
  align-items: center;
  justify-content: center;
  cursor: pointer;
  z-index: 5;
  border: none;
  transition: background 0.2s;
}

.img-nav-btn.prev {
  left: 8px;
}

.img-nav-btn.next {
  right: 8px;
}

.img-nav-btn:hover:not(:disabled) {
  background: rgba(52, 152, 219, 0.9);
}

.img-nav-btn:disabled {
  background: rgba(0, 0, 0, 0.25);
  opacity: 0.4;
  cursor: not-allowed;
}

canvas {
  display: block;
  margin: auto;
  /* 显示尺寸上限=容器，避免任何时刻画布缓冲过大把布局撑开 */
  max-width: 100%;
  max-height: 100%;
  min-width: 0;
  min-height: 0;
}

.controls {
  margin-top: 1rem;
  display: flex;
  align-items: center;
  gap: 0.5rem;
}

.controls select {
  flex: 1;
}

.box-list {
  margin: 1rem 0;
  max-height: 400px;
  overflow-y: auto;
}

.box-item {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  padding: 0.5rem;
  border: 1px solid #ddd;
  border-radius: 4px;
  margin-bottom: 0.5rem;
  cursor: pointer;
  transition: border-color 0.15s, background-color 0.15s;
}

.box-item:hover {
  border-color: #aaa;
}

.box-item-selected {
  border-color: orange;
  background: rgba(255, 165, 0, 0.12);
}

.box-class-select {
  flex: 1;
  margin-right: 0.5rem;
  padding: 0.25rem;
  border: 1px solid #ccc;
  border-radius: 4px;
  min-width: 0;
}

.box-class-name {
  font-size: 0.85rem;
  color: #333;
  margin-right: 0.5rem;
  white-space: normal;
  word-break: break-all;
  flex: 1 1 100%;
  min-width: 0;
}

.box-empty {
  color: #999;
  font-size: 0.85rem;
  padding: 0.5rem 0;
  text-align: center;
}

/* ===== 千问 L2 审核（设计文档 §6.3：绿/橙/红/黄框 + 蓝色虚线漏标 + 一键操作） ===== */
.audit-chip {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  margin-right: 0.35rem;
  padding: 0.05rem 0.4rem;
  border-radius: 10px;
  font-size: 0.7rem;
  font-weight: 700;
  min-width: 1.1rem;
  color: #fff;
}
.audit-chip.a-keep { background: #2ecc71; }
.audit-chip.a-modify { background: #f39c12; }
.audit-chip.a-reject { background: #e74c3c; }
.audit-chip.a-split, .audit-chip.a-merged { background: #f1c40f; color: #333; }
/* 分割标注标记：列表里一眼看出这个框带轮廓（可微调顶点） */
.seg-chip {
  display: inline-flex;
  align-items: center;
  margin-right: 0.35rem;
  padding: 0.05rem 0.35rem;
  border-radius: 3px;
  font-size: 0.68rem;
  color: #fff;
  background: #17a2b8;
  flex: none;
}
/* 旋转框徽标用紫色，与分割的青色区分开 */
.obb-chip {
  background: #8e44ad;
}
.obb-angle-ctl {
  display: inline-flex;
  align-items: center;
  gap: 0.15rem;
  margin-right: 0.4rem;
  font-size: 0.72rem;
  color: #666;
  flex: none;
}
.obb-angle-input {
  width: 3.6rem;
  padding: 0.1rem 0.2rem;
  font-size: 0.72rem;
  border: 1px solid #ccc;
  border-radius: 3px;
  background: #fff;
  color: #333;
}
.fix-btn {
  flex: initial !important;
  width: auto !important;
  margin-right: 0.4rem !important;
  margin-bottom: 0 !important;
  padding: 0.15rem 0.4rem !important;
  font-size: 0.72rem !important;
  background: #fff3cd;
  color: #856404;
  border: 1px solid #ffc107;
  border-radius: 4px;
  cursor: pointer;
}
.fix-btn:hover { background: #ffe69c; }
/* 建议框采纳按钮：绿色系，与「用类别」的黄色系区分（绿虚线=建议框） */
.fix-btn.suggest-btn { background: #e8f5e9; color: #1b5e20; border-color: #66bb6a; }
.fix-btn.suggest-btn:hover { background: #c8e6c9; }

.audit-summary {
  margin-top: 0.75rem;
  padding: 0.6rem;
  border: 1px solid #d1e7ff;
  border-radius: 6px;
  background: #f6faff;
  font-size: 0.8rem;
}
.audit-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 0.5rem;
  margin-bottom: 0.4rem;
}
.audit-title { font-weight: 600; color: #1c64f2; }
.audit-summary button { width: auto !important; margin-bottom: 0 !important; }
.audit-stats {
  display: flex;
  flex-wrap: wrap;
  gap: 0.35rem 0.6rem;
  margin-bottom: 0.4rem;
}
.audit-stats span { font-size: 0.75rem; padding: 0.1rem 0.35rem; border-radius: 4px; }
.a-keep { background: #e6f9ef; color: #0e9f6e; }
.a-modify { background: #fef3e2; color: #b45309; }
.a-reject { background: #fde8e8; color: #e02424; }
.a-split { background: #fef9e7; color: #a16207; }
.a-missed { background: #e0f7fa; color: #0097a7; }
.audit-batch-line { margin-top: 6px; font-size: 12px; color: #666; line-height: 1.5; word-break: break-all; }
.audit-batch-line .a-keep, .audit-batch-line .a-modify, .audit-batch-line .a-reject,
.audit-batch-line .a-split, .audit-batch-line .a-missed { padding: 0 4px; border-radius: 3px; margin: 0 2px; }
.audit-last-error { display: block; margin-top: 3px; font-size: 11px; color: #c0392b; max-height: 34px; overflow: hidden; text-overflow: ellipsis; }
/* 失败提示要在跑的过程中就醒目可见（模型名配错时进度条照涨，极易误判为正常） */
.audit-fail-line { background: #fde8e8; border-radius: 4px; padding: 4px 6px; color: #c81e1e; }
.audit-skip-nobox { color: #888; }
/* 批量审核按钮（蓝色，区别于预标注蓝绿） */
.audit-batch-btn { background: #1c64f2; }
.audit-batch-btn:hover:not(:disabled) { background: #1552d6; }
.audit-batch-progress { border-left: 3px solid #1c64f2; }
/* 人工二审入口：AI 审核链路的终点，用紫色区别于前面几个蓝/蓝绿按钮，
   加粗描边让「跑完 AI 该去人工二审了」这一步在工具栏里一眼可见 */
.review-btn { background: #7c3aed; font-weight: 600; box-shadow: 0 0 0 1px rgba(124,58,237,.35); }
.review-btn:hover:not(:disabled) { background: #6d28d9; }
/* 双维度分类弹窗 */
.classify-dialog { width: 720px; max-width: 92vw; }
.seg-tabs { display: inline-flex; gap: 4px; }
.classify-body { max-height: 60vh; overflow: auto; padding: 0 4px; }
.classify-group { margin-bottom: 10px; }
.classify-group-head { display: flex; align-items: center; gap: 8px; padding: 5px 10px; border-radius: 6px; font-weight: 600; font-size: 13px; }
.classify-group-head .cg-count { margin-left: auto; color: #555; font-size: 12px; background: rgba(0,0,0,.06); padding: 1px 8px; border-radius: 10px; }
.cg-label_error, .cg-relabel, .cg-delete { background: #fde8e8; color: #c81e1e; }
.cg-missing, .cg-imprecise, .cg-add, .cg-adjust { background: #fef3c7; color: #b45309; }
.cg-merged, .cg-split { background: #fef9c3; color: #854d0e; }
.cg-compliance { background: #ede9fe; color: #6d28d9; }
.cg-clean, .cg-review_only { background: #e7f6ec; color: #15803d; }
.classify-list { list-style: none; margin: 4px 0 0; padding: 0 0 0 8px; }
.classify-list li { display: flex; align-items: center; gap: 10px; padding: 4px 8px; border-radius: 5px; cursor: pointer; font-size: 13px; }
.classify-list li:hover { background: #eef3ff; }
.classify-meta { display: inline-flex; gap: 6px; margin-left: auto; }
.cg-tag { font-size: 12px; padding: 1px 7px; border-radius: 4px; background: #f1f5f9; color: #475569; }
.cg-tag.cg-action { background: #eef2ff; color: #4338ca; }
.issue-mask { position: fixed; inset: 0; background: rgba(0, 0, 0, .45); z-index: 1000; display: flex; align-items: center; justify-content: center; }
.issue-dialog { background: #fff; border-radius: 10px; width: 580px; max-width: 92vw; max-height: 76vh; display: flex; flex-direction: column; box-shadow: 0 8px 30px rgba(0, 0, 0, .25); padding: 14px 16px; }
.issue-dialog-head { display: flex; align-items: center; gap: 10px; margin-bottom: 8px; font-size: 14px; }
.issue-hint { color: #999; font-size: 12px; flex: 1; }
.issue-loading, .issue-empty { padding: 24px; text-align: center; color: #999; font-size: 13px; }
.issue-list { list-style: none; margin: 0; padding: 0; overflow-y: auto; }
.issue-list li { display: flex; align-items: center; gap: 10px; padding: 8px 10px; border-radius: 6px; cursor: pointer; font-size: 13px; }
.issue-list li:hover { background: #f0f7ff; }
.issue-img { flex: 1; font-family: monospace; word-break: break-all; }
.issue-badges em { font-style: normal; margin-left: 4px; padding: 1px 6px; border-radius: 4px; font-size: 12px; }
.a-miss { background: #e0f7fa; color: #0097a7; }
.a-suggest { background: #e8f5e9; color: #1b5e20; }
.audit-actions { margin-bottom: 0.4rem; }
.audit-scan { margin: 0.35rem 0; padding: 0.3rem 0.45rem; background: #f1f8f9; border-left: 3px solid #0097a7;
  border-radius: 0.2rem; font-size: 0.72rem; color: #37474f; line-height: 1.5; }
.audit-scan .scan-label { display: inline-block; margin-right: 0.35rem; padding: 0 0.3rem; border-radius: 0.2rem;
  background: #0097a7; color: #fff; font-size: 0.66rem; font-weight: 600; }
.audit-missed-title { font-size: 0.75rem; font-weight: 600; color: #0097a7; margin-bottom: 0.3rem; }
.audit-mt-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 0.5rem;
  padding: 0.25rem 0;
  border-top: 1px dashed #c7e9ef;
}
.mt-info { flex: 1; min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.mt-info em { color: #999; font-style: normal; font-size: 0.72rem; }
/* 已补标：结论保留供二审，但整行置灰、按钮禁用，避免补完还当待办 */
.audit-mt-row.mt-done { opacity: 0.55; }
.audit-mt-row.mt-done .mt-info { text-decoration: line-through; text-decoration-color: #9aa5b1; }
.mt-done-badge {
  display: inline-block;
  margin-left: 0.3rem;
  padding: 0 0.3rem;
  border-radius: 0.2rem;
  background: #eceff1;
  color: #607d8b;
  font-size: 0.66rem;
  font-weight: 600;
  text-decoration: none;
  vertical-align: middle;
}
.audit-summary .primary[disabled] {
  background: #e0e0e0;
  color: #9e9e9e;
  cursor: not-allowed;
}
.audit-summary .primary { background: #1c64f2; color: #fff; border: none; }
.audit-summary .danger { background: #e02424; color: #fff; border: none; }

.annotations-panel button {
  width: 100%;
  margin-bottom: 0.5rem;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 0.25rem;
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
  justify-content: flex-end;
  margin-bottom: 0.5rem;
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

.empty-state {
  grid-column: 1 / -1;
  text-align: center;
  color: #95a5a6;
  padding: 1rem;
  border: 1px dashed #d0d3d8;
  border-radius: 6px;
}

.refresh-btn {
  padding: 0.5rem 1rem;
  white-space: nowrap;
  display: inline-flex;
  align-items: center;
  gap: 0.25rem;
}

.import-info {
  background: #d4edda;
  border: 1px solid #c3e6cb;
  color: #155724;
  padding: 0.5rem;
  border-radius: 4px;
  font-size: 0.875rem;
  margin-bottom: 0.5rem;
}

.loading-state {
  display: flex;
  align-items: center;
  justify-content: center;
  gap: 0.5rem;
  padding: 2rem;
  color: #7f8c8d;
}

.loading-indicator {
  font-size: 0.875rem;
  color: #7f8c8d;
  font-weight: normal;
  display: inline-flex;
  align-items: center;
  gap: 0.25rem;
}

button {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 0.25rem;
}

button.small {
  padding: 0.25rem 0.5rem;
  font-size: 0.75rem;
}

.ai-btn {
  background: #8e44ad;
  color: white;
  border: none;
  padding: 0.4rem 0.75rem;
  border-radius: 4px;
  cursor: pointer;
  white-space: nowrap;
}
.ai-btn:hover:not(:disabled) {
  background: #732d91;
}

/* 批量预标注：与单图 AI 预标注区分的高亮操作，显眼醒目 */
.ai-btn.batch-btn {
  background: #0e9f6e;
  box-shadow: 0 2px 4px rgba(14, 159, 110, 0.35);
}

.ai-btn.batch-btn:hover:not(:disabled) {
  background: #0b7a54;
}

.ai-toolbar {
  display: flex;
  align-items: center;
  gap: 0.75rem;
  padding: 0.6rem 0.75rem;
  margin-bottom: 0.75rem;
  background: linear-gradient(90deg, #f3e8f9, #eef3fb);
  border: 1px solid #d9c4e8;
  border-radius: 6px;
  flex-wrap: wrap;
}

.ai-btn {
  background: #8e44ad;
  color: white;
  border: none;
  padding: 0.5rem 1.1rem;
  border-radius: 4px;
  cursor: pointer;
  white-space: nowrap;
  font-weight: bold;
  font-size: 0.95rem;
  box-shadow: 0 2px 4px rgba(142, 68, 173, 0.3);
  display: inline-flex;
  align-items: center;
  gap: 0.35rem;
}

.ai-conf-label {
  margin-left: 0.25rem;
  color: #555;
}

.conf-input {
  width: 70px;
  padding: 0.35rem;
  border: 1px solid #ddd;
  border-radius: 4px;
}

.ai-classes-label {
  display: inline-block;
  background: #eef0f3;
  border: 1px dashed #b8bcc4;
  border-radius: 999px;
  padding: 0.25rem 0.7rem;
  color: #666;
  font-size: 0.85rem;
  cursor: help;
  white-space: nowrap;
}

/* 一级入口：当前 AI 识别模型（点开=标注模型设置弹窗），与紫色 AI 按钮区分 */
.ai-btn.model-btn {
  background: #2d6cdf;
  box-shadow: 0 2px 4px rgba(45, 108, 223, 0.3);
  font-size: 0.85rem;
  font-weight: normal;
  padding: 0.4rem 0.8rem;
}

.ai-btn.model-btn:hover:not(:disabled) {
  background: #1f52ad;
}

/* 手动描轮廓：默认低调描边，进入绘制后与「轮廓·分割」同色，一眼看出当前画法 */
.ai-btn.poly-toggle {
  background: #fff;
  color: #8e44ad;
  border: 1px solid #c9a8dd;
  box-shadow: none;
  font-size: 0.85rem;
  padding: 0.4rem 0.8rem;
}

.ai-btn.poly-toggle.active {
  background: #8e44ad;
  color: #fff;
  border-color: #8e44ad;
  font-weight: bold;
}

/* 结果形态分段开关：轮廓（多边形/分割） / 方框（四边形/检测） */
.shape-seg {
  display: inline-flex;
  align-items: center;
  border: 1px solid #b9a3c9;
  border-radius: 999px;
  overflow: hidden;
  background: #fff;
}

.shape-seg .seg-btn {
  border: none;
  background: transparent;
  color: #6b5b78;
  padding: 0.32rem 0.7rem;
  font-size: 0.85rem;
  cursor: pointer;
  white-space: nowrap;
}

.shape-seg .seg-btn.active {
  background: #8e44ad;
  color: #fff;
  font-weight: bold;
}

.shape-seg .seg-btn:disabled {
  opacity: 0.6;
  cursor: default;
}

/* 批量预标注走的是独立开关，明示当前出轮廓还是出方框，点击进设置 */
button.shape-note {
  border: 1px dashed #b8bcc4;
  background: #eef0f3;
  color: #666;
  border-radius: 999px;
  padding: 0.25rem 0.65rem;
  font-size: 0.82rem;
  cursor: pointer;
  white-space: nowrap;
}

button.shape-note:hover {
  border-color: #8e44ad;
  color: #8e44ad;
}

.ai-params {
  position: relative;
}

.ai-params summary {
  cursor: pointer;
  color: #8e44ad;
  font-size: 0.9rem;
  user-select: none;
  list-style: none;
}

.ai-params summary::-webkit-details-marker {
  display: none;
}

.ai-params-body {
  position: absolute;
  top: calc(100% + 4px);
  left: 0;
  z-index: 20;
  display: flex;
  align-items: center;
  gap: 0.5rem;
  padding: 0.5rem 0.75rem;
  background: white;
  border: 1px solid #ddd;
  border-radius: 6px;
  box-shadow: 0 4px 12px rgba(0, 0, 0, 0.12);
  white-space: nowrap;
}

.batch-progress {
  margin: 0.75rem 0;
  padding: 0.5rem;
  background: #eef3fb;
  border-radius: 4px;
  display: flex;
  flex-direction: column;
  gap: 0.4rem;
  font-size: 0.875rem;
}

.progress-bar {
  height: 8px;
  background: #dfe6ed;
  border-radius: 4px;
  overflow: hidden;
}

.progress-fill {
  height: 100%;
  background: #3498db;
  transition: width 0.3s ease;
}

/* ===== 新类别主动提醒（困难/空白样本弹窗 + AI 识别弹窗） ===== */
.btn-soft {
  background: #8e44ad;
  color: #fff;
  border: none;
  padding: 0.4rem 0.9rem;
  border-radius: 4px;
  cursor: pointer;
  font-weight: bold;
}

.btn-ghost {
  background: transparent;
  border: 1px solid #d0d3d8;
  color: #666;
  padding: 0.4rem 0.9rem;
  border-radius: 4px;
  cursor: pointer;
}

.model-cfg-modal .cfg-block {
  margin-bottom: 0.6rem;
  padding-bottom: 0.6rem;
  border-bottom: 1px solid #f0f0f0;
}

.model-cfg-modal .cfg-title {
  display: block;
  font-weight: bold;
  color: #444;
  margin-bottom: 0.35rem;
}

.model-cfg-modal .indent {
  margin-left: 1.3rem;
}

.model-cfg-modal .dim {
  font-style: normal;
  color: #999;
}

.model-cfg-modal select {
  padding: 0.35rem;
  border: 1px solid #ddd;
  border-radius: 4px;
}

.suggest-modal .suggest-hint {
  color: #777;
  font-size: 0.88rem;
  margin-bottom: 0.8rem;
}

.suggest-modal .suggest-msg {
  color: #8e44ad;
  padding: 0.5rem 0;
  font-size: 0.92rem;
}

.suggest-modal .suggest-item {
  display: flex;
  align-items: flex-start;
  gap: 0.6rem;
  padding: 0.55rem 0.6rem;
  border: 1px solid #eee;
  border-radius: 6px;
  margin-bottom: 0.5rem;
  cursor: pointer;
}

.suggest-modal .suggest-item:hover {
  background: #f7f4fb;
}

.suggest-item-body {
  display: flex;
  align-items: baseline;
  gap: 0.5rem;
  flex-wrap: wrap;
  flex: 1;
}

.suggest-item-body code {
  background: #f0ecf5;
  color: #7d3c98;
  border-radius: 3px;
  padding: 0.05rem 0.35rem;
  font-size: 0.82rem;
}

.suggest-desc {
  color: #777;
  font-size: 0.86rem;
}

.suggest-imgs {
  color: #e67e22;
  font-size: 0.82rem;
  margin-left: auto;
}

.suggest-actions {
  display: flex;
  gap: 0.6rem;
  margin-top: 0.8rem;
}

/* ============================================================
   分类任务作业区 —— 全部 cls- 前缀，只服务 task === 'classify' 的三栏布局
   （左类别索引 / 中大图 / 右改类别），不影响上面任何已有规则
   ============================================================ */
.cls-split-tabs {
  display: inline-flex;
  border: 1px solid #d9e1ea;
  border-radius: 8px;
  overflow: hidden;
  margin-bottom: 0.5rem;
}
.cls-split-tab {
  border: 0;
  background: #fff;
  color: #4a5a6a;
  padding: 0.35rem 0.7rem;
  font-size: 0.8rem;
  cursor: pointer;
  border-radius: 0;
  width: auto;
  margin: 0;
}
.cls-split-tab:hover { background: #f2f6fb; }
.cls-split-tab.on { background: #2c6ec5; color: #fff; font-weight: 600; }
.cls-tag {
  font-size: 0.72rem;
  padding: 0.1rem 0.45rem;
  border-radius: 4px;
  background: #eaf3ff;
  color: #2c6ec5;
  border: 1px solid #cfe2fb;
  font-weight: 400;
  vertical-align: middle;
}
.cls-sealed {
  font-size: 0.72rem;
  padding: 0.1rem 0.45rem;
  border-radius: 4px;
  background: #f4f6f8;
  color: #6b7a88;
  border: 1px solid #dde2e8;
  font-weight: 400;
  vertical-align: middle;
}
.cls-pos { font-size: 0.78rem; color: #8a97a3; margin-left: auto; }
.cls-list { list-style: none; margin: 0.6rem 0 0; padding: 0; max-height: 62vh; overflow: auto; }
.cls-item {
  display: flex;
  align-items: baseline;
  gap: 0.4rem;
  padding: 0.4rem 0.5rem;
  border-radius: 6px;
  cursor: pointer;
  font-size: 0.88rem;
  color: #37424d;
}
.cls-item:hover { background: #f2f6fb; }
.cls-item.on { background: #eaf3ff; color: #2c6ec5; font-weight: 600; }
.cls-name { flex: 1 1 auto; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.cls-num { font-size: 0.78rem; color: #7f8c8d; }
.cls-item.on .cls-num { color: #2c6ec5; }
.cls-foot { margin: 0.5rem 0 0; font-size: 0.75rem; color: #8a97a3; line-height: 1.5; }
.cls-stage {
  display: flex;
  align-items: center;
  justify-content: center;
  min-height: 46vh;
  background: #1f2429;
  border-radius: 8px;
  overflow: hidden;
  /* 批次1：翻图键复用 .img-nav-btn（absolute 定位），这里给定位上下文 */
  position: relative;
}
.cls-big { max-width: 100%; max-height: 60vh; object-fit: contain; }
.cls-broken { color: #dfe6ec; text-align: center; font-size: 0.85rem; padding: 1rem; word-break: break-all; }
.cls-broken .cls-dim, .cls-dim { color: #9aa7b2; font-size: 0.78rem; margin-top: 0.3rem; }
/* 批次1：缩略图工具行（范围切换 + 尺寸档） */
.cls-thumb-toolbar { display: flex; align-items: center; justify-content: space-between; margin-top: 0.6rem; gap: 0.5rem; }
.cls-scope-seg, .cls-size-seg { display: inline-flex; border: 1px solid #d9e1ea; border-radius: 6px; overflow: hidden; }
.cls-seg-btn {
  padding: 0.2rem 0.6rem;
  border: none;
  background: #fff;
  color: #5b6873;
  font-size: 0.74rem;
  cursor: pointer;
}
.cls-seg-btn + .cls-seg-btn { border-left: 1px solid #d9e1ea; }
.cls-seg-btn.on { background: #eaf3ff; color: #2c6ec5; font-weight: 600; }
.cls-thumbs { display: flex; flex-wrap: wrap; gap: 0.45rem; margin-top: 0.5rem; max-height: 26vh; overflow: auto; }
.cls-thumb {
  width: 96px;
  padding: 0;
  border: 2px solid transparent;
  border-radius: 6px;
  background: #f4f6f8;
  cursor: pointer;
  overflow: hidden;
  position: relative; /* 类别角标定位上下文 */
}
.cls-thumb img { display: block; width: 100%; height: 66px; object-fit: cover; }
/* 尺寸档：小=原尺寸（96×66）；中/大放大便于看清内容 */
.cls-thumbs.sz-md .cls-thumb { width: 140px; }
.cls-thumbs.sz-md .cls-thumb img { height: 96px; }
.cls-thumbs.sz-lg .cls-thumb { width: 192px; }
.cls-thumbs.sz-lg .cls-thumb img { height: 132px; }
/* 类别角标：本色=当前类别；foreign=异类图（深色底白字加警示边，一眼扫出混入的异类） */
.cls-thumb-badge {
  position: absolute;
  top: 3px;
  left: 3px;
  max-width: calc(100% - 6px);
  padding: 0 0.3rem;
  border-radius: 4px;
  font-size: 0.64rem;
  line-height: 1.35;
  color: #fff;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
  text-shadow: 0 1px 2px rgba(0, 0, 0, 0.45);
  pointer-events: none;
}
.cls-thumb-badge.foreign {
  color: #fff;
  outline: 2px solid #e74c3c;
  font-weight: 700;
  text-shadow: 0 1px 2px rgba(0, 0, 0, 0.7);
}
.cls-thumb-name {
  display: block;
  font-size: 0.66rem;
  color: #5b6873;
  padding: 0.15rem 0.25rem 0.25rem;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
  background: #fff;
}
.cls-thumb.on { border-color: #2c6ec5; }
.cls-thumb.on .cls-thumb-name { color: #2c6ec5; font-weight: 600; }
.cls-block { padding: 0.2rem 0.1rem 0; }
.cls-row { display: flex; align-items: baseline; gap: 0.35rem; font-size: 0.82rem; color: #37424d; margin-bottom: 0.5rem; }
.cls-label { color: #8a97a3; flex: 0 0 auto; }
.cls-path { word-break: break-all; font-family: ui-monospace, Consolas, monospace; font-size: 0.76rem; }
.cls-select { width: auto; min-width: 110px; padding: 0.3rem 0.5rem; font-size: 0.84rem; border: 1px solid #d9e1ea; border-radius: 6px; background: #fff; }
.cls-select:disabled { background: #f4f6f8; color: #95a5a6; cursor: not-allowed; }
.cls-move-tip {
  margin: 0.45rem 0 0;
  padding: 0.35rem 0.5rem;
  border-radius: 4px;
  font-size: 0.76rem;
  line-height: 1.45;
  color: #155724;
  background: #d4edda;
  border: 1px solid #c3e6cb;
}
.cls-lock-tip {
  margin: 0.4rem 0 0;
  font-size: 0.78rem;
  color: #8a5a00;
  background: #fff8e6;
  border: 1px solid #f0d9a2;
  border-radius: 6px;
  padding: 0.35rem 0.55rem;
}
.cls-hint { margin: 0.6rem 0 0; font-size: 0.75rem; line-height: 1.5; color: #8a97a3; }
/* 批次1：右栏底部通用键（保存/导出/删除）＋常驻保存状态 */
.cls-actions { margin-top: 0.8rem; padding-top: 0.7rem; border-top: 1px solid #e4eaf0; display: flex; flex-direction: column; gap: 0.5rem; }
.cls-actions-row { display: flex; gap: 0.5rem; }
.cls-actions-row button { flex: 1 1 auto; }
.cls-save-status {
  padding: 0.35rem 0.5rem;
  border-radius: 4px;
  font-size: 0.76rem;
  line-height: 1.5;
}
.cls-save-status.ok { color: #155724; background: #d4edda; border: 1px solid #c3e6cb; }
.cls-save-status.diff { color: #8a5a00; background: #fff8e6; border: 1px solid #f0d9a2; }
.cls-save-time { display: inline-block; margin-left: 0.3rem; color: inherit; opacity: 0.75; font-size: 0.7rem; }
.cls-save-refresh { margin-left: 0.4rem; padding: 0.1rem 0.5rem; font-size: 0.72rem; }
.cls-classes-note { display: block; margin-top: 0.25rem; font-size: 0.78rem; color: #8a5a00; }
@media (max-width: 900px) {
  .cls-workspace { flex-direction: column; }
}

/* ============================================================
   批次4a：分类大模型审核 · 页内面板 —— 照 分类审核_demo_减法版.html「唯一增量」段实现；
   只作用于 .audit-panel / .toolbar-entry 内部，不影响检测/分割/OBB 与既有分类样式
   ============================================================ */
.toolbar-entry { background: #8e44ad; color: #fff; border: none; padding: 0.3rem 0.75rem; border-radius: 4px; cursor: pointer; font-size: 0.85rem; font-weight: normal; white-space: nowrap; }
.toolbar-entry:hover:not(:disabled) { background: #732d91; }
.toolbar-entry:disabled { background: #95a5a6; cursor: not-allowed; }
.audit-panel { margin-bottom: 0.75rem; background: #fff; border: 1px solid #d9c4e8; border-left: 4px solid #8e44ad; border-radius: 8px; padding: 0.9rem 1rem; box-shadow: 0 4px 12px rgba(142,68,173,.12); max-height: 62vh; overflow: auto; }
/* 检测区已有 .audit-head/.audit-title（AI 审核摘要卡），这里用 .audit-panel 前缀覆盖，仅限面板内 */
.audit-panel .audit-head { display: flex; align-items: center; justify-content: space-between; gap: 0.5rem; position: sticky; top: -0.9rem; z-index: 6; background: #fff; padding: 0.1rem 0 0.55rem; border-bottom: 1px solid #eee; margin-bottom: 0; }
.audit-panel .audit-title { font-size: 0.95rem; font-weight: 700; color: #8e44ad; }
.audit-panel .audit-close { background: #eef0f3; color: #5b6673; border: 1px solid #d0d3d8; padding: 0.1rem 0.5rem; font-size: 1.15rem; line-height: 1.2; border-radius: 4px; cursor: pointer; }
.audit-panel .audit-close:hover { background: #e2e5ea; color: #333; }
/* 教训⑥：mock 常驻横幅（面板顶部，四步全在） */
.audit-panel .audit-mock-banner { margin: 0.5rem 0 0; padding: 0.4rem 0.6rem; font-size: 0.82rem; font-weight: 600; color: #8a5a00; background: #fff3cd; border: 1px solid #f0d9a2; border-radius: 6px; }
.audit-panel .audit-steps { display: flex; gap: 0.4rem; margin: 0.6rem 0 0.8rem; font-size: 0.76rem; color: #95a5a6; flex-wrap: wrap; }
.audit-panel .audit-step { padding: 0.15rem 0.45rem; border-radius: 999px; background: #f4f6f8; }
.audit-panel .audit-step.on { background: #f2e8f8; color: #8e44ad; font-weight: 700; }
.audit-panel .narrow { max-width: 760px; margin: 0 auto; }
.audit-panel .wide { max-width: 1180px; margin: 0 auto; }
.audit-panel .flow-title { font-size: 1.05rem; color: #2c3e50; font-weight: 600; margin-bottom: 0.8rem; }
.audit-panel .flow-title .step-no { color: #8e44ad; margin-right: 0.35rem; }
.audit-panel .flow-sub { font-size: 0.78rem; color: #7f8c8d; margin-top: 0.4rem; }
.audit-panel .split-seg { display: flex; gap: 1.2rem; margin: 0.6rem 0 0.9rem; font-size: 0.9rem; color: #37424d; }
.audit-panel .split-seg label { cursor: pointer; }
.audit-panel .cat-list { display: grid; grid-template-columns: repeat(2, 1fr); gap: 0.45rem; }
.audit-panel .cat-row { display: flex; align-items: center; gap: 0.4rem; padding: 0.5rem 0.6rem; border: 1px solid #d0d3d8; border-radius: 6px; font-size: 0.88rem; cursor: pointer; }
.audit-panel .cat-row:hover { border-color: #8e44ad; }
.audit-panel .cat-row .cat-color { width: 10px; height: 10px; border-radius: 2px; }
.audit-panel .cat-row .cat-n { margin-left: auto; font-size: 0.75rem; color: #7f8c8d; }
.audit-panel .scope-foot { display: flex; align-items: center; gap: 1rem; margin-top: 1rem; }
.audit-panel .scope-foot .scope-sum { font-size: 0.85rem; color: #5b6673; }
/* demo 的 .ai-btn 规格（覆盖本页检测工具条的紧凑版 ai-btn，仅限面板内） */
.ai-btn.audit-ai-btn { background: #8e44ad; color: #fff; border: none; padding: 0.5rem 1.1rem; border-radius: 4px; cursor: pointer; white-space: nowrap; font-weight: bold; font-size: 0.95rem; box-shadow: 0 2px 4px rgba(142, 68, 173, 0.3); display: inline-flex; align-items: center; gap: 0.35rem; }
.ai-btn.audit-ai-btn:hover:not(:disabled) { background: #732d91; }
.ai-btn.audit-ai-btn:disabled { background: #95a5a6; box-shadow: none; cursor: not-allowed; }
.audit-panel .review-head { display: flex; align-items: center; gap: 1rem; margin-bottom: 0.5rem; }
.audit-panel .review-head .done-text { font-size: 0.9rem; color: #2c3e50; font-weight: 600; white-space: nowrap; }
.audit-panel .thin-bar { flex: 1; height: 4px; background: #e8ebef; border-radius: 2px; overflow: hidden; }
.audit-panel .thin-bar i { display: block; height: 100%; background: #8e44ad; }
.audit-panel .backup-hint { margin: 0 0 0.7rem; font-size: 0.78rem; color: #155724; }
.audit-panel .table-wrap { max-height: 42vh; overflow: auto; border: 1px solid #dfe3e8; border-radius: 6px; }
.audit-panel table.sug { width: 100%; border-collapse: collapse; font-size: 0.82rem; }
.audit-panel table.sug th { position: sticky; top: 0; z-index: 2; background: #f7f8fa; color: #5b6673; text-align: left; font-weight: 600; padding: 0.5rem 0.6rem; border-bottom: 1px solid #dfe3e8; white-space: nowrap; }
.audit-panel table.sug td { padding: 0.4rem 0.6rem; border-bottom: 1px solid #eef0f3; vertical-align: middle; }
.audit-panel table.sug tr.excluded { opacity: 0.55; }
.audit-panel table.sug tr:hover { background: #faf7fc; }
.audit-panel .cell-img { display: flex; align-items: center; gap: 0.45rem; }
.audit-panel .cell-img img { flex: 0 0 auto; width: 46px; height: 30px; object-fit: cover; border-radius: 3px; background: #22303a; }
.audit-panel .cell-img .fname { font-family: ui-monospace, Consolas, monospace; color: #5b6873; font-size: 0.78rem; white-space: nowrap; }
.audit-panel .exc-mark { display: inline-flex; align-items: center; justify-content: center; width: 14px; height: 14px; border-radius: 50%; background: #f0d9a2; color: #8a5a00; font-size: 0.65rem; font-weight: 700; cursor: help; }
.audit-panel .tag { display: inline-block; font-size: 0.74rem; padding: 0.1rem 0.4rem; border-radius: 8px; background: #eef0f3; color: #5b6673; white-space: nowrap; }
.audit-panel .tag.sug-tag { background: #f2e8f8; color: #8e44ad; font-weight: 600; }
.audit-panel .tag.conf-高 { background: #d4edda; color: #155724; }
.audit-panel .tag.conf-中 { background: #fff3cd; color: #856404; }
.audit-panel .tag.conf-低 { background: #f8d7da; color: #721c24; }
.audit-panel td.ck, .audit-panel td.sel { text-align: center; }
.audit-panel td.sel select { width: auto; min-width: 96px; padding: 0.25rem 0.4rem; font-size: 0.78rem; }
.audit-panel .list-foot { display: flex; align-items: center; gap: 1rem; margin-top: 0.9rem; }
.audit-panel .list-foot .foot-note { font-size: 0.85rem; color: #5b6673; }
.audit-panel .list-foot .ai-btn { margin-left: auto; }
.audit-panel .result-msg { font-size: 1.05rem; color: #155724; background: #d4edda; border: 1px solid #c3e6cb; border-radius: 6px; padding: 0.8rem 1rem; }
.audit-panel .result-actions { display: flex; align-items: center; gap: 1rem; margin-top: 1rem; }
.audit-panel .result-actions a, .audit-panel .back-link { color: #2c6ec5; font-size: 0.88rem; text-decoration: none; cursor: pointer; }
.audit-panel .result-actions a:hover, .audit-panel .back-link:hover { text-decoration: underline; }
.audit-panel .result-note { font-size: 0.78rem; color: #7f8c8d; margin-top: 0.8rem; }
.audit-panel .report-table { width: 100%; border-collapse: collapse; font-size: 0.82rem; }
.audit-panel .report-table th, .audit-panel .report-table td { padding: 0.45rem 0.6rem; border-bottom: 1px solid #eef0f3; text-align: left; }
.audit-panel .report-table th { background: #f7f8fa; color: #5b6673; }
.audit-panel .ok-text { color: #155724; }
/* 业务错误行内提示 / 空态 */
.audit-panel .audit-error { margin: 0 0 0.6rem; font-size: 0.82rem; color: #8a5a00; background: #fff8e6; border: 1px solid #f0d9a2; border-radius: 6px; padding: 0.4rem 0.6rem; }
.audit-panel .audit-empty { text-align: center; color: #8a97a3; padding: 1rem 0.6rem; }
/* 教训②复核方式一行小字（面板标题旁）；paused 横幅；需留意折叠区＋行内原因；教训③导出入口 */
.audit-panel .audit-verify-note { font-size: 0.74rem; color: #7f8c8d; margin-left: 0.6rem; margin-right: auto; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.audit-panel .audit-pause-banner { display: flex; align-items: center; gap: 0.8rem; margin: 0 0 0.6rem; font-size: 0.82rem; color: #8a5a00; background: #fff8e6; border: 1px solid #f0d9a2; border-radius: 6px; padding: 0.45rem 0.6rem; }
.audit-panel .audit-pause-banner .ai-btn { margin-left: auto; padding: 0.3rem 0.8rem; font-size: 0.82rem; }
.audit-panel .row-reason { font-size: 0.72rem; color: #8a97a3; margin-top: 0.15rem; max-width: 320px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.audit-panel .attention-fold { margin-top: 0.6rem; border: 1px solid #f0d9a2; border-radius: 6px; background: #fffdf5; }
.audit-panel .attention-fold > summary { cursor: pointer; padding: 0.45rem 0.6rem; font-size: 0.82rem; color: #8a5a00; user-select: none; }
.audit-panel .attention-fold .attention-wrap { border: none; border-top: 1px solid #f0d9a2; border-radius: 0; max-height: 30vh; }
.audit-panel .report-actions { display: flex; align-items: center; gap: 1rem; }
.audit-panel .audit-export-btn { margin-left: auto; background: #fff; color: #8e44ad; border: 1px solid #8e44ad; padding: 0.3rem 0.8rem; border-radius: 4px; cursor: pointer; font-size: 0.82rem; white-space: nowrap; }
.audit-panel .audit-export-btn:hover:not(:disabled) { background: #f2e8f8; }
.audit-panel .audit-export-btn:disabled { color: #95a5a6; border-color: #95a5a6; cursor: not-allowed; }
/* 批次4b：预分类参数与 top1/top5 展示（4a 模式不渲染这些节点） */
.audit-panel .pre-cfg { display: flex; flex-direction: column; gap: 0.45rem; margin-bottom: 0.8rem; padding: 0.6rem 0.75rem; background: #f4f8ff; border: 1px solid #cfe0f7; border-radius: 6px; }
.audit-panel .pre-row { display: flex; align-items: center; gap: 0.6rem; font-size: 0.84rem; color: #3f536b; }
.audit-panel .pre-row.inline { font-size: 0.82rem; }
.audit-panel .pre-row select { min-width: 260px; padding: 0.3rem 0.4rem; font-size: 0.82rem; }
.audit-panel td.pre-conf { min-width: 210px; }
.audit-panel .top5-list { margin-top: 0.2rem; font-size: 0.68rem; color: #7f8c8d; max-width: 260px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.cls-cfg-block.pre-cfg-block .pre-classes { flex-wrap: wrap; gap: 0.5rem; }
.cls-cfg-block.pre-cfg-block .pre-class-chip { display: inline-flex; align-items: center; gap: 0.2rem; font-size: 0.82rem; color: #3f536b; }
/* 批次4a：分类配置区（弹窗内高级折叠） */
.cls-cfg-advanced > summary { cursor: pointer; font-size: 13px; color: #333; user-select: none; }
.cls-cfg-advanced .hint { margin: 6px 0; }
</style>
