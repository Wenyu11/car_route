// Run with python -m tests.studio_browser --recipe configs/examples/4900-four.json
import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import { chromium } from 'playwright'

const file = process.env.STUDIO_RECIPE
const { profile, trial } = JSON.parse(await readFile(file, 'utf8'))
if (trial.test.mode === 'carla' && process.env.STUDIO_MODE !== 'carla')
  throw Error('Pass --carla-port with this recipe')
const browser = await chromium.launch()
const page = await browser.newPage()
const base = 'http://127.0.0.1:' + process.env.STUDIO_PORT
try {
  await page.goto(base)
  await page.getByRole('button', { name: '车型与场景' }).click()
  await page.getByLabel('试跑配置文件').setInputFiles(file)
  await page.getByText(/已载入试跑参数/).waitFor()
  await page.locator('summary').click()
  assert.equal(await page.getByLabel('训练种子').inputValue(), String(trial.settings.seed))
  const accepted = page.waitForResponse((r) => r.url().endsWith('/api/trial'), { timeout: 120000 })
  await page.getByRole('button', { name: '开始训练并评估' }).click()
  const response = await accepted
  const job = await response.json()
  assert.equal(response.status(), 200, JSON.stringify(job))
  assert.deepEqual(job.trial, trial)
  const timeout = 180000 + trial.test.pairs * 30000 + trial.epochs * 30000
  await page.waitForFunction(
    (run) =>
      document.body.innerText.includes(run) &&
      ['完成', '失败', '已停止'].includes(document.querySelector('.panel .tag')?.innerText),
    job.run,
    { timeout },
  )
  const key = new URL(page.url()).searchParams.get('profile')
  const result = await page.request.get(base + '/api/state', { headers: { 'X-CarRoute-Profile': key } })
  const s = await result.json()
  assert.equal(s.job.run, job.run)
  assert.equal(s.job.status, 'done', s.job.error)
  await page.getByRole('button', { name: '评估回放', exact: true }).waitFor()
  assert.deepEqual(s.profiles.find((p) => p.id === key).form, profile)
  const report = s.reports.find((r) => r.id === job.run)
  assert.equal(report.total, 2 * trial.test.pairs)
  assert.equal(Boolean(report.town), trial.test.mode === 'carla')
  const metrics = s.job.metrics
  assert.equal(metrics.train_drives + metrics.validation_drives + metrics.test_drives, trial.count)
  assert.equal(Boolean(metrics.test), trial.three_way)
  assert.equal(metrics.history.length, trial.epochs)
  const chart = page.locator('.fit-scroll img')
  await chart.evaluate((img) => img.decode())
  assert.ok(await chart.evaluate((img) => img.naturalWidth > 0))
  for (const title of ['下载 SVG', '导出 CSV']) {
    const download = page.waitForEvent('download')
    await page.getByRole('link', { name: title }).click()
    const content = await readFile(await (await download).path(), 'utf8')
    assert.ok(content.includes(title.includes('CSV') ? 'validation_loss' : '拟合评估'))
  }
  if (process.env.STUDIO_TEST_SHOTS) {
    await page.locator('.toast').waitFor({ state: 'hidden' })
    await page.locator('.fit-panel').screenshot({ path: '../artifacts/fit-panel.png' })
  }
  if (process.env.STUDIO_VERIFY_RELEASE) {
    // 用同一批未参与训练的布局复测参考模型，验证可比性、导出和规则持久化。
    const button = (name) => page.getByRole('button', { name, exact: true })
    await button('闭环评估').click()
    await page.getByLabel('评估模型').selectOption('baseline')
    assert.equal(await page.getByLabel('布局组数').inputValue(), '30')
    await page.getByText(/每个环境 60 次，至少通过 54 次/).waitFor()
    await page.getByLabel('布局组数').fill(String(trial.test.pairs))
    await page.getByLabel('验收起始种子').fill(String(trial.test.seed))
    const started = page.waitForResponse((res) => res.url().endsWith('/api/release/baseline'))
    await button('开始正式验收').click()
    const release = await (await started).json()
    assert.equal(release.formal, true)
    await page.waitForFunction(
      (id) =>
        document.body.innerText.includes(id) && document.querySelector('.panel .tag')?.innerText === '完成',
      release.run,
      { timeout: 120000 },
    )
    await page.getByLabel('对照报告').selectOption(job.run)
    await page.getByText(/同条件比较/).waitFor()
    const panel = page.locator('.report-review')
    const data = await page.request.get(await panel.getByText('下载 JSON 摘要').evaluate((a) => a.href))
    const doc = await data.json()
    assert.equal(doc.run, release.run)
    assert.equal(doc.statistics.total, 2 * trial.test.pairs)
    assert.equal(doc.statistics.passed, doc.cases.filter((row) => row.reason === 'success').length)
    const csv = await page.request.get(await panel.getByText('导出场次 CSV').evaluate((a) => a.href))
    assert.equal((await csv.text()).trim().split('\n').length, doc.cases.length + 1)
    if (process.env.STUDIO_TEST_SHOTS) {
      await page.locator('.toast').waitFor({ state: 'hidden' })
      await panel.screenshot({ path: '../artifacts/paired-report.png' })
    }
    await page.reload()
    await button('闭环评估').click()
    assert.equal(await page.getByLabel('布局组数').inputValue(), String(trial.test.pairs))
    console.log('Acceptance controls, comparison and exports passed')
  }
  console.log('Studio replay', s.job.sha256, s.job.metrics.network, report)
} catch (e) {
  console.error((await page.locator('body').innerText()).slice(-500))
  throw e
} finally {
  await browser.close()
}
