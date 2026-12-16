import { ref, computed, reactive } from 'vue'

export const state = ref(null)
const params = new URLSearchParams(location.search)
export const page = ref(
  ['profiles', 'train', 'models', 'evaluate'].includes(params.get('view')) ? params.get('view') : 'library',
)
export const profile = computed(() => state.value.profiles.find((p) => p.id === state.value.profile))
export const modeName = { front: '仅前轮转向', four: '四轮独立转向', reference: '前轮参考轨迹' }
export function switchProfile(id, view = 'library') {
  if (!id) return
  if (id === state.value.profile) return navigate(view)
  location.assign('/?' + new URLSearchParams({ profile: id, view }))
}
export const message = ref('')
export const error = ref('')
export const pending = ref(false)
export const version = ref('')
export const selectedModel = ref('')
export const review = ref(null)
export const plan = reactive({ mode: 'offline', pairs: 2, seed: 92000 })
export const job = computed(() => state.value?.job || { status: 'idle' })
export const running = computed(() => job.value.status === 'running')
export const labels = {
  running: '运行中',
  idle: '空闲',
  failed: '失败',
  done: '完成',
  cancelled: '已停止',
  interrupted: '中断',
}
export const statuses = {
  success: '通过',
  collision: '碰撞',
  off_course: '偏离出口',
  missing_history: '历史不足',
  timeout: '超时',
  ambiguous_entry: '入口不明',
}
export const time = (iso) =>
  iso
    ? new Date(iso).toLocaleString('zh-CN', {
        hour12: false,
        month: '2-digit',
        day: '2-digit',
        hour: '2-digit',
        minute: '2-digit',
      })
    : '随项目提供'
export const versionName = (id) => state.value.versionInfo[id]?.name || id
export const modelName = (id) => state.value.models.find((m) => m.id === id)?.name || id || '外部报告'
export const rate = (r) => ((100 * r.passed) / r.total).toFixed(1) + '%'
export function navigate(to) {
  page.value = to
  window.scrollTo(0, 0)
}
export function replay(id, failed = false) {
  review.value = { id, failed }
  navigate('library')
}
let clear
export function notify(text) {
  clearTimeout(clear)
  message.value = text
  clear = setTimeout(() => (message.value = ''), 4200)
}
export async function api(path, body, binary = false) {
  const scope = state.value?.profile || params.get('profile')
  const headers = scope ? { 'X-CarRoute-Profile': scope } : {}
  const res = await fetch(
    '/api/' + path,
    body === undefined
      ? { headers }
      : {
          method: 'POST',
          headers: {
            ...headers,
            'Content-Type': body instanceof File ? 'application/octet-stream' : 'application/json',
            'X-CarRoute': 'studio',
          },
          body: body instanceof File ? body : JSON.stringify(body),
        },
  )
  if (!res.ok) {
    const json = await res.json().catch(() => ({}))
    throw Error(
      Array.isArray(json.detail)
        ? '参数错误 · ' + json.detail[0].loc.slice(1).join('.') + ' · ' + json.detail[0].msg
        : typeof json.detail === 'string'
          ? json.detail
          : res.status === 422
            ? '请检查输入范围和必填项'
            : '请求失败，请检查本地服务',
    )
  }
  return binary ? res.blob() : res.json()
}
let revision = 0
export async function sync() {
  const id = ++revision
  const response = await api('state')
  if (id !== revision) return
  if (!response.profiles) throw Error('当前端口仍在运行旧版服务，请重启工作台。')
  const first = !state.value
  const wasRunning = state.value?.job?.status === 'running'
  state.value = response
  if (first) {
    selectedModel.value = response.models.some((m) => m.id === response.preferred)
      ? response.preferred
      : 'baseline'
    version.value =
      Object.keys(response.versions).sort((a, b) =>
        response.versionInfo[b].created.localeCompare(response.versionInfo[a].created),
      )[0] || ''
  }
  if (wasRunning && response.job.status !== 'running') {
    if (response.job.metrics) selectedModel.value = response.job.model
    if (response.job.error) error.value = response.job.error
    else notify('任务' + labels[response.job.status] + ' · ' + response.job.name)
  }
}
export async function act(fn) {
  if (pending.value) return
  error.value = ''
  pending.value = true
  try {
    await fn()
  } catch (e) {
    error.value = e.message
  } finally {
    pending.value = false
  }
}
export function startJob(path, body) {
  return act(async () => {
    const task = await api(path, body)
    await sync()
    if (task.trial) version.value = task.version
    notify('已启动 · ' + task.name)
  })
}
