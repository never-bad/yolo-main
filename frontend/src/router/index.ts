import { createRouter, createWebHistory } from 'vue-router'
import type { RouteLocationNormalized } from 'vue-router'
import { getDataset } from '../api/datasets'

/**
 * /annotate?dataset_id=xxx 按数据集类型分发：
 * - task === 'classify' → 分类标注页（看图 + 改类别，没有画框）
 * - 其余（detect / segment / obb / 读不到）→ 原 DatasetAnnotate（一行都不改）
 *
 * 为什么用「守卫重定向」而不是在 /annotate 上套一层 AnnotateEntry 包装组件：
 * DatasetAnnotate 依赖 <KeepAlive> 的 onActivated/onDeactivated 挂/摘全局键盘监听并落盘
 * （DatasetAnnotate.vue:5699 / 5713），而 Vue 的 KeepAlive 只对**缓存根实例**调用这两个钩子
 * （见 node_modules/@vue/runtime-core/dist/runtime-core.esm-bundler.js 里
 *  sharedContext.activate / deactivate 只 invokeArrayFns(instance2.a / .da)）：
 * 端点组件一旦变成一层包装组件的子组件，deactivated 不再触发 → 在训练页按 S/C/G 会误触
 * 标注页快捷键（正是这套钩子当初修掉的 bug），dirty 也不会自动落盘。
 * 守卫方案让检测/分割/OBB 的路由组件、keep-alive 缓存键、钩子时序全部保持原样。
 */
const ANNOTATE_CLASSIFY_ROUTE = 'AnnotateClassify'

/** 拿到 dataset.task 才决定去哪个页面；拿不到（无 dataset_id / 网络失败 / 404）一律放行 → 原行为 */
const routeAnnotateByTask = async (to: RouteLocationNormalized) => {
  const dsId = typeof to.query?.dataset_id === 'string' ? to.query.dataset_id : ''
  if (!dsId) return true
  try {
    const ds: any = await getDataset(dsId)
    const task = String(ds?.task || '').trim().toLowerCase()
    if (task === 'classify') {
      // 覆盖式跳转（不留历史记录），刷新 /annotate/classify?dataset_id=xxx 也不会再回到守卫
      return { name: ANNOTATE_CLASSIFY_ROUTE, query: { dataset_id: dsId }, replace: true }
    }
  } catch {
    // 静默降级：分发失败绝不能让检测/分割的标注入口进不去
  }
  return true
}

const routes = [
  {
    path: '/',
    name: 'Dashboard',
    component: () => import('../pages/Dashboard.vue')
  },
  {
    path: '/datasets',
    name: 'DatasetUpload',
    component: () => import('../pages/DatasetUpload.vue')
  },
  {
    path: '/annotate',
    name: 'DatasetAnnotate',
    component: () => import('../pages/DatasetAnnotate.vue'),
    beforeEnter: routeAnnotateByTask
  },
  {
    // 分类数据集专用标注页（懒加载，检测路径不会被打进首屏）
    path: '/annotate/classify',
    name: ANNOTATE_CLASSIFY_ROUTE,
    component: () => import('../pages/AnnotateClassify.vue')
  },
  {
    path: '/train',
    name: 'Train',
    component: () => import('../pages/Train.vue')
  },
  {
    path: '/models',
    name: 'Models',
    component: () => import('../pages/Models.vue')
  },
  {
    path: '/models/:modelId',
    name: 'ModelDetail',
    component: () => import('../pages/ModelDetail.vue')
  }
]

const router = createRouter({
  history: createWebHistory(),
  routes
})

export default router
