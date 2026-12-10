import { createRouter, createWebHistory } from 'vue-router'

/**
 * 标注页只有一套流程：/annotate?dataset_id=xxx 对任何任务类型（detect / segment / obb /
 * classify）都进 DatasetAnnotate：先「创建标注任务」，任务建好后在下方逐张审阅。
 * 分类数据集只是在作业区把画布 / AI 工具条 / 分割工具条 / 标注动作区收起来
 * （只留类别索引 + 大图 + 改类别），不再有独立的分类标注页，也不再按任务类型重定向。
 */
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
    component: () => import('../pages/DatasetAnnotate.vue')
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
