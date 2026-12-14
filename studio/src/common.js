export const reasons = {
  success: '通过',
  collision: '碰撞',
  off_track: '越界',
  timeout: '超时',
  deviation: '偏离',
}
export const marks = { none: '未标记', keep: '保留', review: '待复核', exclude: '剔除' }
export const phases = {
  preparing: '准备数据',
  bc: '行为克隆',
  ppo: 'PPO 微调',
  validating: '离线验证',
  done: '已完成',
  stopped: '已停止',
  failed: '训练中断',
}
export const active = (job) => ['preparing', 'bc', 'ppo', 'validating'].includes(job.phase)
export const count = (n) => n.toLocaleString('zh-CN')
export const stamp = (date) => new Date(date).toLocaleString('zh-CN', { hour12: false })
export const metric = (row) => (row.gaps ? Math.min(...row.gaps.slice(1)) : Math.max(...row.lateral))
export const fixed = (n, d = 2) => (n == null ? '—' : n.toFixed(d))

export async function api(path, data) {
  const response = await fetch(
    '/api/' + path,
    data === undefined
      ? {}
      : {
          method: 'POST',
          headers: { 'Content-Type': 'application/json', 'X-CarRoute': 'studio' },
          body: JSON.stringify(data),
        },
  )
  if (!response.ok) {
    const body = await response.json().catch(() => ({}))
    throw Error(typeof body.detail === 'string' ? body.detail : '请求失败，请检查参数或本地服务')
  }
  return response.json()
}
