<template>
  <div class="classify-page">
    <!-- 顶部：数据集名 + 类型 + split 切换 + 只读提示 -->
    <header class="cls-head card">
      <div class="cls-head-main">
        <h2>{{ dsName }}</h2>
        <span class="cls-tag">分类</span>
        <span v-if="sealed" class="cls-tag locked">🔒 已封板</span>
        <span class="cls-id">{{ datasetId }}</span>
      </div>
      <div class="cls-head-side">
        <router-link class="cls-link" :to="'/datasets?focus=' + encodeURIComponent(datasetId)">查看数据集</router-link>
        <div v-if="availableSplits.length" class="split-tabs">
          <button
            v-for="s in availableSplits"
            :key="s"
            type="button"
            :class="['split-tab', { on: split === s }]"
            @click="setSplit(s)"
          >{{ s === 'train' ? 'train（训练）' : 'val（验证）' }}</button>
        </div>
      </div>
      <p v-if="sealed" class="cls-lock-tip">已封板，不可修改类别（train/val 划分已固定，改动会让验证集失效）</p>
    </header>

    <!-- 直接打开非分类数据集时给出明确出路，避免用户以为页面坏了 -->
    <div v-if="notClassify" class="card cls-notice">
      该数据集不是分类数据集（task = {{ rawTask || '未知' }}）。
      <router-link :to="'/annotate?dataset_id=' + encodeURIComponent(datasetId)">去标注页打开</router-link>
    </div>

    <div v-if="loading" class="loading-state">
      <div class="loading-spinner"></div>
      <p>正在加载数据集…</p>
    </div>

    <div v-else-if="loadError" class="card cls-notice error">
      加载失败：{{ loadError }}
      <button type="button" class="cls-retry" @click="load">重试</button>
    </div>

    <template v-else-if="!notClassify">
      <div class="cls-body">
        <!-- 左：类别列表（点击按类别筛选） -->
        <aside class="cls-classes card">
          <div class="cls-panel-head">
            <span>类别（{{ classNames.length }}）</span>
            <em class="dim">当前 {{ split }}</em>
          </div>
          <div v-if="!classNames.length" class="empty-state">当前 split 下没有类别目录</div>
          <ul v-else class="cls-list">
            <li
              v-for="c in classNames"
              :key="c"
              :class="['cls-item', { on: c === activeClass }]"
              :title="'全部 ' + totalOf(c) + ' 张（' + split + ' 下 ' + splitCount(c) + ' 张）'"
              @click="selectClass(c)"
            >
              <span class="cls-name">{{ c }}</span>
              <span class="cls-num">{{ splitCount(c) }} 张</span>
              <span v-if="sealed && totalOf(c) !== splitCount(c)" class="cls-total">全部 {{ totalOf(c) }}</span>
            </li>
          </ul>
          <p class="cls-foot dim">
            共 {{ imageTotal }} 张图（{{ split }}）
            <span v-if="activeDirTruncated">｜该类别超过后端目录树单层上限 300，仅列出前 300 张</span>
          </p>
        </aside>

        <!-- 右：大图 + 改类别 + 缩略图 -->
        <section class="cls-main card">
          <div class="cls-toolbar">
            <div class="cls-current">
              <span class="dim">当前类别：</span>
              <b>{{ activeClass || '—' }}</b>
            </div>
            <div class="cls-actions">
              <select
                ref="classSelectEl"
                class="cls-select"
                :value="activeClass"
                :disabled="sealed || moving || !activeFile || classNames.length < 2"
                :title="sealed ? '已封板，不可修改类别' : '把当前图片改到其它类别'"
                @change="onChangeClass"
              >
                <option v-for="c in classNames" :key="c" :value="c">{{ c }}</option>
              </select>
              <span v-if="moving" class="dim">移动中…</span>
              <span class="cls-pos dim" v-if="activeImages.length">第 {{ activeIndex + 1 }} / {{ activeImages.length }} 张</span>
            </div>
          </div>

          <div class="cls-stage">
            <template v-if="activeFile">
              <img
                v-if="!imgBroken"
                class="cls-big"
                :src="imgUrl(activeFile.path)"
                :alt="activeFile.name"
                @error="onImgError"
              />
              <div v-else class="cls-broken">
                <p>图片加载失败：{{ activeFile.name }}</p>
                <p class="dim">{{ imgUrl(activeFile.path) }}</p>
                <p class="dim">检查后端静态文件服务（/static）是否正常，或该文件是否已被移动</p>
              </div>
            </template>
            <div v-else class="empty-state">当前类别下没有图片</div>
          </div>

          <div class="cls-thumbs">
            <button
              v-for="(f, i) in activeImages"
              :key="f.path"
              type="button"
              :class="['cls-thumb', { on: i === activeIndex }]"
              :title="f.name"
              @click="selectImage(f.name)"
            >
              <img :src="imgUrl(f.path)" :alt="f.name" loading="lazy" />
              <span class="cls-thumb-name">{{ f.name }}</span>
            </button>
          </div>
        </section>
      </div>
    </template>
  </div>
</template>

<script setup lang="ts">
import { computed, onMounted, ref, watch } from 'vue'
import { useRoute } from 'vue-router'
import { getDataset, getDatasetTree, reclassifyClassifyImage } from '@/api/datasets'
import { normalizeDetail } from '@/api/axios'
import { dsTitle } from '@/utils/dsDisplay'
import { showToast } from '@/utils/toast'

// 后端 /datasets/{id}/tree 的节点：目录 {name,type:'dir',path,children,file_count,truncated?}
// 文件 {name,type:'file',path,ext,size}；path 已含文件名与扩展名（相对 DATA_DIR，posix 分隔）
interface TreeNode {
  name: string
  type: 'dir' | 'file'
  path: string
  children?: TreeNode[]
  ext?: string
  size?: number
  file_count?: number
  truncated?: boolean
}

const route = useRoute()

const datasetId = computed(() => (typeof route.query.dataset_id === 'string' ? route.query.dataset_id : ''))

const loading = ref(true)
const loadError = ref('')
const detail = ref<any>(null)
const tree = ref<any>(null)

const split = ref<'train' | 'val'>('train')
const classCounts = ref<Record<string, number>>({})
const selectedClass = ref('')
const selectedFile = ref('')
const moving = ref(false)
const imgBroken = ref(false)
const classSelectEl = ref<HTMLSelectElement | null>(null)

// —— 图片判断：ext 只用来判断「是不是图片」，绝不参与拼 URL ——
// 后端 tree 的 ext 带前导点（".jpg"），早先有人拿它拼路径得到 001.jpg..jpg / 乱码地址；
// 这里一律用 path（已含文件名+扩展名）拼 /prod-api/static/，ext 只在缺少时从 name 兜底。
const IMG_EXTS = ['jpg', 'jpeg', 'png', 'gif', 'webp', 'bmp']
const normalizeExt = (ext?: string) => (ext || '').replace(/^\./, '').toLowerCase()
const extOfName = (name: string) => {
  const i = (name || '').lastIndexOf('.')
  return i >= 0 ? name.slice(i + 1).toLowerCase() : ''
}
const isImgNode = (n: TreeNode) =>
  n.type === 'file' && IMG_EXTS.includes(normalizeExt(n.ext) || extOfName(n.name))
// 与标注页/数据集页同一口径：tree 的 path 相对 DATA_DIR，直接用 /static/ 访问
// （dev 下 /prod-api 已被 vite 代理剥前缀，生产由反代统一到 /prod-api/static）
const imgUrl = (p: string) => '/prod-api/static/' + String(p || '').replace(/\\/g, '/').replace(/^\//, '')

const rawTask = computed(() => String(detail.value?.task || '').trim().toLowerCase())
const notClassify = computed(() => !!detail.value && rawTask.value !== 'classify')
const dsName = computed(() => (detail.value ? dsTitle(detail.value) : datasetId.value))
const sealed = computed(() => {
  const d = detail.value
  if (!d) return false
  return !!d.sealed_at || String(d.stage || '') === 'sealed'
})

// 数据集根目录节点（tree 接口返回 {tree, dataset_id}）
const rootNode = computed<TreeNode | null>(() => (tree.value?.tree as TreeNode) || null)

const splitDirs = computed<Record<string, TreeNode>>(() => {
  const map: Record<string, TreeNode> = {}
  for (const c of rootNode.value?.children || []) {
    if (c.type === 'dir' && (c.name === 'train' || c.name === 'val')) map[c.name] = c
  }
  return map
})
// 未封板只有 train；封板后 train + val 都有
const availableSplits = computed(() => (['train', 'val'] as const).filter((s) => !!splitDirs.value[s]))

const classDirs = computed<TreeNode[]>(() => {
  const dir = splitDirs.value[split.value]
  return (dir?.children || []).filter((c) => c.type === 'dir')
})
const classNames = computed(() => classDirs.value.map((c) => c.name))

const activeClass = computed(() =>
  classNames.value.includes(selectedClass.value) ? selectedClass.value : (classNames.value[0] || '')
)
const activeClassDir = computed<TreeNode | null>(() => classDirs.value.find((c) => c.name === activeClass.value) || null)
const activeDirTruncated = computed(() => !!activeClassDir.value?.truncated)
const activeImages = computed<TreeNode[]>(() => (activeClassDir.value?.children || []).filter(isImgNode))
const activeIndex = computed(() => {
  const i = activeImages.value.findIndex((f) => f.name === selectedFile.value)
  return i >= 0 ? i : 0
})
const activeFile = computed<TreeNode | null>(() => activeImages.value[activeIndex.value] || null)

// 类别张数：优先用后端 class_counts（数据集级总量），再退回目录树统计
const totalOf = (name: string) => {
  const v = Number(classCounts.value?.[name])
  return Number.isFinite(v) ? v : 0
}
const splitCount = (name: string) => {
  const dir = classDirs.value.find((c) => c.name === name)
  if (!dir) return 0
  if (typeof dir.file_count === 'number') return dir.file_count
  return (dir.children || []).filter(isImgNode).length
}
const imageTotal = computed(() => classNames.value.reduce((sum, n) => sum + splitCount(n), 0))

// 换图/换类别后重置图片加载失败状态
watch(activeFile, () => { imgBroken.value = false })

const selectClass = (name: string) => {
  selectedClass.value = name
  selectedFile.value = ''
}
const selectImage = (name: string) => {
  selectedFile.value = name
}
// split 切换后类别/图片可能不存在，选中项交给 activeClass/activeIndex 的兜底计算
const setSplit = (s: 'train' | 'val') => {
  if (split.value === s) return
  split.value = s
  selectedClass.value = ''
  selectedFile.value = ''
}
const onImgError = () => { imgBroken.value = true }

const loadTree = async (id: string) => {
  const res: any = await getDatasetTree(id)
  tree.value = res
  // 当前 split 在刷新后消失（如目录被移走）就退回第一个可用 split
  if (!availableSplits.value.includes(split.value)) {
    split.value = availableSplits.value[0] || 'train'
  }
}

const load = async () => {
  const id = datasetId.value
  selectedClass.value = ''
  selectedFile.value = ''
  if (!id) {
    loading.value = false
    loadError.value = '缺少 dataset_id 参数（应为 /annotate/classify?dataset_id=xxx）'
    return
  }
  loading.value = true
  loadError.value = ''
  try {
    const d: any = await getDataset(id)
    detail.value = d
    classCounts.value = { ...(d?.class_counts || {}) }
    if (String(d?.task || '').trim().toLowerCase() !== 'classify') {
      // 非分类数据集：只展示提示，不去拉分类结构
      tree.value = null
      return
    }
    await loadTree(id)
  } catch (e: any) {
    loadError.value = normalizeDetail(e?.response?.data?.detail) || e?.message || '未知错误'
  } finally {
    loading.value = false
  }
}

// 把下拉框 DOM 值同步回「真实类别」：改类别失败/原地不动时 activeClass 不变，
// Vue 不会重写 value，用户看到的下拉会停在错误选项上，必须手动回滚。
const syncSelect = () => {
  if (classSelectEl.value) classSelectEl.value.value = activeClass.value
}

const onChangeClass = async (ev: Event) => {
  const target = ev.target as HTMLSelectElement
  const toClass = target.value
  const fromClass = activeClass.value
  const file = activeFile.value
  if (!file || !fromClass || toClass === fromClass || sealed.value || moving.value) {
    syncSelect()
    return
  }
  moving.value = true
  try {
    const res = await reclassifyClassifyImage(datasetId.value, {
      split: split.value,
      from_class: fromClass,
      filename: file.name,
      to_class: toClass,
    })
    if (res?.class_counts) classCounts.value = { ...res.class_counts }
    // 重新拉目录：图片已经不在原位，缩略图必须按磁盘真值重画
    await loadTree(datasetId.value)
    // 成功后把大图切到「移动后的位置」（同名冲突时后端会改名，以响应 to 为准）
    const parts = String(res?.to || '').split('/')
    const movedName = parts.pop() || file.name
    const movedClass = parts.pop() || toClass
    selectedClass.value = movedClass
    selectedFile.value = movedName
    showToast(`已改为「${movedClass}」：${movedName}`, 'success', 3000)
  } catch (e: any) {
    if (!e?.__toastShown) {
      showToast('改类别失败：' + (normalizeDetail(e?.response?.data?.detail) || e?.message || '未知错误'), 'error', 4500)
    }
    // 失败时目录没变，但可能和目标类别目录树不同步 → 仍重拉一次，保证看到的是磁盘真值
    try { await loadTree(datasetId.value) } catch { /* 忽略：下面 syncSelect 兜底 */ }
  } finally {
    moving.value = false
    syncSelect()
  }
}

onMounted(load)
// 同一路由换 dataset_id（例如从数据集页再点另一个）时重新加载
watch(datasetId, (id) => { if (id) load() })
</script>

<style scoped>
.classify-page { padding: 1rem 1.5rem 2rem; }

.cls-head { display: flex; align-items: center; flex-wrap: wrap; gap: .5rem 1rem; padding: 1rem 1.25rem; }
.cls-head-main { display: flex; align-items: center; gap: .6rem; min-width: 0; }
.cls-head-main h2 { margin: 0; color: #2c3e50; font-size: 1.15rem; }
.cls-head-side { display: flex; align-items: center; gap: 1rem; margin-left: auto; }
.cls-id { color: #8a97a3; font-size: .78rem; font-family: ui-monospace, Consolas, monospace; }
.cls-tag { font-size: .74rem; padding: .1rem .45rem; border-radius: 4px; background: #eaf3ff; color: #2c6ec5; border: 1px solid #cfe2fb; }
.cls-tag.locked { background: #f4f6f8; color: #6b7a88; border-color: #dde2e8; }
.cls-link { font-size: .85rem; color: #2c6ec5; text-decoration: none; }
.cls-link:hover { text-decoration: underline; }
.cls-lock-tip { flex-basis: 100%; margin: .25rem 0 0; font-size: .82rem; color: #8a5a00; background: #fff8e6; border: 1px solid #f0d9a2; border-radius: 6px; padding: .4rem .6rem; }

.split-tabs { display: inline-flex; border: 1px solid #d9e1ea; border-radius: 8px; overflow: hidden; }
.split-tab { border: 0; background: #fff; color: #4a5a6a; padding: .35rem .8rem; font-size: .82rem; cursor: pointer; border-radius: 0; }
.split-tab:hover { background: #f2f6fb; }
.split-tab.on { background: #2c6ec5; color: #fff; font-weight: 600; }

.cls-notice { padding: .9rem 1.1rem; color: #4a5a6a; }
.cls-notice.error { color: #c0392b; }
.cls-notice a { color: #2c6ec5; margin-left: .25rem; }
.cls-retry { margin-left: .6rem; padding: .15rem .5rem; font-size: .8rem; }

.cls-body { display: flex; gap: 1rem; align-items: flex-start; }

.cls-classes { width: 240px; flex: 0 0 240px; padding: .75rem .8rem; }
.cls-panel-head { display: flex; align-items: baseline; gap: .4rem; justify-content: space-between; font-size: .86rem; color: #2c3e50; font-weight: 600; margin-bottom: .5rem; }
.cls-list { list-style: none; max-height: 62vh; overflow: auto; }
.cls-item { display: flex; align-items: baseline; gap: .4rem; padding: .4rem .5rem; border-radius: 6px; cursor: pointer; font-size: .88rem; color: #37424d; }
.cls-item:hover { background: #f2f6fb; }
.cls-item.on { background: #eaf3ff; color: #2c6ec5; font-weight: 600; }
.cls-name { flex: 1 1 auto; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.cls-num { font-size: .78rem; color: #7f8c8d; }
.cls-item.on .cls-num { color: #2c6ec5; }
.cls-total { font-size: .72rem; color: #a3adb7; }
.cls-foot { margin: .5rem 0 0; font-size: .75rem; line-height: 1.5; }

.cls-main { flex: 1 1 auto; min-width: 0; padding: .75rem .9rem; }
.cls-toolbar { display: flex; align-items: center; gap: .75rem; flex-wrap: wrap; margin-bottom: .6rem; }
.cls-current { font-size: .9rem; color: #37424d; }
.cls-current b { color: #2c3e50; }
.cls-actions { display: flex; align-items: center; gap: .6rem; margin-left: auto; }
.cls-select { width: auto; min-width: 110px; padding: .3rem .5rem; font-size: .84rem; border: 1px solid #d9e1ea; border-radius: 6px; background: #fff; }
.cls-select:disabled { background: #f4f6f8; color: #95a5a6; cursor: not-allowed; }
.cls-pos { font-size: .78rem; }

.cls-stage { display: flex; align-items: center; justify-content: center; min-height: 46vh; background: #1f2429; border-radius: 8px; overflow: hidden; }
.cls-big { max-width: 100%; max-height: 60vh; object-fit: contain; image-rendering: auto; }
.cls-broken { color: #dfe6ec; text-align: center; font-size: .85rem; padding: 1rem; word-break: break-all; }
.cls-broken .dim { color: #9aa7b2; font-size: .78rem; margin-top: .3rem; }

.cls-thumbs { display: flex; flex-wrap: wrap; gap: .45rem; margin-top: .75rem; max-height: 26vh; overflow: auto; }
.cls-thumb { width: 96px; padding: 0; border: 2px solid transparent; border-radius: 6px; background: #f4f6f8; cursor: pointer; overflow: hidden; }
.cls-thumb img { display: block; width: 100%; height: 66px; object-fit: cover; }
.cls-thumb-name { display: block; font-size: .66rem; color: #5b6873; padding: .15rem .25rem .25rem; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; background: #fff; }
.cls-thumb.on { border-color: #2c6ec5; }
.cls-thumb.on .cls-thumb-name { color: #2c6ec5; font-weight: 600; }

.dim { color: #8a97a3; }

@media (max-width: 900px) {
  .cls-body { flex-direction: column; }
  .cls-classes { width: 100%; flex-basis: auto; }
}
</style>
