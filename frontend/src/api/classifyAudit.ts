import api from './axios'

// ===== 分类数据集「大模型审核」（契约：分类审核_后端契约_20261210.md，前缀 /classify-audit）=====
// 只读接口：scope / status / suggestions / report。
// 唯一写动作：confirm（备份 → 移动 → 报告）。rollback 只在确认后可用。
// 业务错误 400 + 中文 detail、404 不存在，由页面 catch 按语义提示（axios 拦截器只兜网络/5xx）。

/** 开局面板数据源：类别目录、各 split 张数、封板状态、val 警告、类别别名解析 */
export const getClassifyAuditScope = async (datasetId: string) => {
  const { data } = await api.get(`/classify-audit/datasets/${encodeURIComponent(datasetId)}/scope`)
  return data
}

/** 启动审核批次（只读数据集，不移动任何文件）。
 *  classes 省略/空 = 全选；splits 省略 = ["train"]。 */
export const startClassifyAuditBatch = async (payload: {
  task_id: string
  dataset_id: string
  classes?: string[]
  splits?: string[]
  concurrency?: number
  only_advice?: boolean
}) => {
  const { data } = await api.post('/classify-audit/batches', payload)
  return data
}

/** 轻量进度与汇总：done/total/status/report_ready，用于「已审 N/M」与步骤切换 */
export const getClassifyAuditBatch = async (batchId: string) => {
  const { data } = await api.get(`/classify-audit/batches/${encodeURIComponent(batchId)}`)
  return data
}

/** 建议改动清单（limit=0 不分页，上限 20000）：一行一图 + 排除/改判所需全部字段 */
export const getClassifyAuditSuggestions = async (batchId: string, limit = 0, offset = 0) => {
  const { data } = await api.get(`/classify-audit/batches/${encodeURIComponent(batchId)}/suggestions`, {
    params: { limit, offset },
  })
  return data
}

/** 停止批次（只置标志，当前切片完成后生效；已完成结果保留） */
export const stopClassifyAuditBatch = async (batchId: string) => {
  const { data } = await api.post(`/classify-audit/batches/${encodeURIComponent(batchId)}/stop`)
  return data
}

/** 断点续跑：只重跑没有结果的图片，batch_id 不变 */
export const resumeClassifyAuditBatch = async (batchId: string) => {
  const { data } = await api.post(`/classify-audit/batches/${encodeURIComponent(batchId)}/resume`)
  return data
}

/** 唯一写盘动作：changes 省略/null = 默认改动清单；[] = 一张也不改。返回体即报告 JSON */
export const confirmClassifyAuditBatch = async (
  batchId: string,
  changes?: { image_id: string; to_class: string; human_edited: boolean }[]
) => {
  const { data } = await api.post(`/classify-audit/batches/${encodeURIComponent(batchId)}/confirm`, {
    changes: changes === undefined ? null : changes,
  })
  return data
}

/** 改动报告（确认时自动生成；未确认 404） */
export const getClassifyAuditReport = async (batchId: string) => {
  const { data } = await api.get(`/classify-audit/batches/${encodeURIComponent(batchId)}/report`)
  return data
}

/** 导出报告 CSV（后端生成，UTF-8 BOM）。返回 Blob 供前端触发下载 */
export const downloadClassifyAuditReportCsv = async (batchId: string) => {
  const { data } = await api.get(`/classify-audit/batches/${encodeURIComponent(batchId)}/report.csv`, {
    responseType: 'blob',
  })
  return data as Blob
}

/** 撤回本批次（imageId 省略 = 整批）/ 单张。目标存在不同文件时记 conflict，绝不覆盖 */
export const rollbackClassifyAuditBatch = async (batchId: string, imageId?: string) => {
  const { data } = await api.post(`/classify-audit/batches/${encodeURIComponent(batchId)}/rollback`, {
    image_id: imageId ?? null,
  })
  return data
}
