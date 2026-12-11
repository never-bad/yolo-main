// 分类「模型预分类」API 封装（契约：分类预分类_后端契约_P4b_20261211.md）
// 端点全部沿用 /classify-audit；4a（source=qwen）的请求封装仍留在 classifyAudit.ts，本文件零改动复用其读写语义。
// 字段逐项对齐契约：source / model_id / top1_threshold / with_top5 / top5_candidates / verify_mode 均不改名。
import api from './axios'
import {
  getClassifyAuditScope, getClassifyAuditBatch, getClassifyAuditSuggestions,
  confirmClassifyAuditBatch, getClassifyAuditReport, rollbackClassifyAuditBatch,
  resumeClassifyAuditBatch, downloadClassifyAuditReportCsv, stopClassifyAuditBatch,
} from './classifyAudit'

/** GET /classify-audit/classify-models · 只列 task=classify 且 weights/best.pt 存在的版本 */
export interface ClassifyPreModelVersion {
  model_id: string
  display_name: string
  version: string
  task: 'classify'
  classes: string[]
  status: string
  base_model: string
  weights_name: string
  size_mb: number
  created_at: string
}
export interface ClassifyPreModelsResponse {
  versions: ClassifyPreModelVersion[]
  total: number
  note: string
}
export const getClassifyPreModels = async (): Promise<ClassifyPreModelsResponse> => {
  const { data } = await api.get('/classify-audit/classify-models')
  return data
}

/** POST /classify-audit/batches · source 固定 local_classify；不传 only_advice（传 true 会被后端 400） */
export interface StartClassifyPrePayload {
  task_id: string
  dataset_id: string
  classes?: string[]
  splits?: string[]
  source: 'local_classify'
  model_id: string
  top1_threshold: number
  with_top5: boolean
}
export const startClassifyPreBatch = async (payload: StartClassifyPrePayload) => {
  const { data } = await api.post('/classify-audit/batches', payload)
  return data
}

/** 开局范围（4a 原样）：sealed / writable / classes / counts */
export const getPreScope = getClassifyAuditScope
/** 进度（4a 原样，响应新增 source / verify_mode 等字段） */
export const getPreBatch = getClassifyAuditBatch
/** 建议清单（同一张表，行含 top5_candidates / first_class / agree=null） */
export const getPreSuggestions = getClassifyAuditSuggestions
/** 唯一写动作（4a 原样）：changes 省略/null=默认清单，[]=一张不改 */
export const confirmPreBatch = confirmClassifyAuditBatch
/** 报告 / CSV / 撤回 / 停止 / 续跑（4a 原样复用） */
export const getPreReport = getClassifyAuditReport
export const downloadPreReportCsv = downloadClassifyAuditReportCsv
export const rollbackPreBatch = rollbackClassifyAuditBatch
export const stopPreBatch = stopClassifyAuditBatch
export const resumePreBatch = resumeClassifyAuditBatch
