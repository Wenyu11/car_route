// Invoked by tests.studio_browser --profiles against a temporary workspace.
import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import { chromium } from 'playwright'
const browser = await chromium.launch()
const page = await browser.newPage({ viewport: { width: 1440, height: 1000 } })
page.setDefaultTimeout(18000)
const errors = []
page.on('pageerror', (e) => errors.push(e.message))
const button = (name) => page.getByRole('button', { name, exact: true })
const click = (name) => button(name).click()
const input = (name) => page.getByLabel(name, { exact: true })
const fill = (name, value) => input(name).fill(String(value))
const shot = async (name) => {
  if (process.env.STUDIO_TEST_SHOTS)
    await page.screenshot({ path: '../artifacts/profile-' + name + '.png', fullPage: true })
}
const base = 'http://127.0.0.1:' + process.env.STUDIO_PORT
const current = async () => {
  const key = new URL(page.url()).searchParams.get('profile')
  const response = await page.request.get(base + '/api/state', { headers: { 'X-CarRoute-Profile': key } })
  return response.json()
}
async function run(name) {
  if (await page.getByLabel('数据划分').isVisible()) {
    await page.getByLabel('数据划分').selectOption({ index: 1 })
    await fill('示范行程数', 6)
  }
  await fill('模型名称', name)
  await fill('训练轮数', 1)
  await fill('测试对数', 1)
  const response = page.waitForResponse(
    (r) => r.url().includes('/api/train/') || r.url().endsWith('/api/trial'),
    { timeout: 90000 },
  )
  await click('开始训练并评估')
  const accepted = await response
  const value = await accepted.json()
  assert.equal(accepted.status(), 200, JSON.stringify(value))
  await page.waitForFunction(
    (id) =>
      document.body.innerText.includes(id) && document.querySelector('.panel .tag')?.innerText === '完成',
    value.run,
    { timeout: 120000 },
  )
  await button('评估回放').waitFor({ timeout: 120000 })
  const s = await current()
  assert.equal(s.job.run, value.run)
  assert.equal(s.job.status, 'done')
  const report = s.reports.at(-1)
  assert.equal(report.total, 2)
  console.log(name, s.job.metrics.network, report.left, report.right, report.min_gap, report.town)
  console.log('weights', s.job.sha256)
  return s
}
try {
  await page.goto(base)
  await click('车型与场景')
  await input('选择模板').selectOption('front')
  await click('检查左右弯')
  await page.locator('.profiles .danger').first().waitFor()
  await shot('front-tight')
  await input('选择模板').selectOption('wide')
  await click('检查左右弯')
  await page.locator('.profiles .tag.sim').nth(1).waitFor()
  await click('使用此方案训练')
  await button('快速试跑').waitFor()
  const front = await run('前轮宽场地')
  assert.equal(front.vehicle.front_only, true)
  await click('评估回放')
  await page
    .locator('section')
    .getByText(/左后 0.0°/)
    .waitFor()
  await click('车型与场景')
  await input('选择模板').selectOption({ label: '5380 · 四轮独立转向' })
  for (const [field, v] of Object.entries({
    新方案名称: '示例车 4900',
    车长: 4.9,
    车宽: 1.9,
    车高: 1.68,
    轴距: 2.9,
    前轮距: 1.62,
    后轮距: 1.61,
    后悬: 0.98,
    '入口长度 · 最小 (m)': 5.1,
    '入口长度 · 最大 (m)': 5.6,
    '走廊宽度 · 最小 (m)': 4.85,
    '走廊宽度 · 最大 (m)': 5.1,
  }))
    await fill(field, v)
  await click('检查左右弯')
  await page.locator('.profiles .tag.sim').nth(1).waitFor()
  await shot('custom')
  await click('另存并配置训练')
  await button('快速试跑').waitFor()
  await page.locator('summary').click()
  await page.getByLabel('优化器').selectOption('AdamW')
  await page.getByLabel('损失函数').selectOption('mse')
  await fill('批大小', 16)
  await fill('训练种子', 377)
  await page.getByLabel('评估环境').selectOption(process.env.STUDIO_MODE)
  const custom = await run('四轮新车')
  assert.equal(custom.vehicle.length, 4.9)
  assert.equal(custom.models.length, 2)
  assert.equal(custom.models[1].training.optimizer_name, 'AdamW')
  assert.equal(custom.models[1].training.objective, 'mse')
  if (process.env.STUDIO_MODE === 'carla') assert.ok(custom.reports.at(-1).town)
  const download = page.waitForEvent('download')
  await click('导出试跑配置')
  const f = await download
  const doc = JSON.parse(await readFile(await f.path(), 'utf8'))
  assert.equal(doc.profile.dimensions.length, 4.9)
  assert.equal(doc.trial.settings.seed, 377)
  if (process.env.STUDIO_TEST_SHOTS) await f.saveAs('../artifacts/4900-trial.json')
  await shot('trial')
  await click('查看模型')
  await click('继续微调')
  await page.getByLabel('评估环境').selectOption('offline')
  await fill('起始种子', 92001)
  const tune = await run('四轮微调')
  assert.equal(tune.models.at(-1).parent.id, custom.job.run)
  await page.reload()
  await click('模型库')
  assert.equal(await page.locator('tbody tr').count(), 3)
  await input('当前车型方案').selectOption('wide')
  await page.waitForURL(/profile=wide/)
  await button('评估所选模型').waitFor()
  assert.equal(await page.locator('tbody tr').count(), 2)
  await click('车型与场景')
  await input('选择模板').selectOption({ label: '示例车 4900' })
  await fill('新方案名称', '示例车 4900 · 短视距')
  await page.getByLabel('场景类型').selectOption('short_range_corner_v1')
  await click('检查左右弯')
  await page.locator('.profiles .tag.sim').nth(1).waitFor()
  await click('另存并配置训练')
  await button('快速试跑').waitFor()
  await page.getByLabel('模型架构').selectOption('pooled_mlp_v1')
  await page.locator('summary').click()
  await page.getByLabel('优化器').selectOption('AdamW')
  await page.getByLabel('损失函数').selectOption('mse')
  await fill('批大小', 16)
  await fill('训练种子', 377)
  const mlp = await run('短视距 MLP')
  assert.equal(mlp.scenario.kind, 'short_range_corner_v1')
  assert.equal(mlp.models.at(-1).architecture, 'pooled_mlp_v1')
  await shot('extension')
  await click('查看模型')
  await click('继续微调')
  assert.equal(await page.getByLabel('模型架构').inputValue(), 'pooled_mlp_v1')
  assert.ok(await page.getByLabel('模型架构').isDisabled())
  await fill('起始种子', 92001)
  const tunedMLP = await run('短视距微调')
  assert.equal(tunedMLP.models.at(-1).parent.sha256, mlp.job.sha256)
  assert.deepEqual(errors, [])
  console.log('Profile, training and isolation checks passed')
} catch (e) {
  console.log(errors, (await page.locator('body').innerText()).slice(-720))
  await shot('failure')
  throw e
} finally {
  await browser.close()
}
