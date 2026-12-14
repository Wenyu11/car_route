// Read-only browser tests against a running server using configs/square.yaml.
import assert from 'node:assert/strict'
import { chromium } from 'playwright'

const browser = await chromium.launch()
try {
  const errors = []
  const page = await browser.newPage({ viewport: { width: 1366, height: 768 } })
  page.on('pageerror', (e) => errors.push(e.message))
  page.on('request', (r) => {
    if (new URL(r.url()).hostname !== '127.0.0.1' || r.method() !== 'GET') errors.push(r.url())
  })
  const click = (name) => page.getByRole('button', { name, exact: true }).click()
  await page.goto('http://127.0.0.1:' + (process.env.STUDIO_PORT || 8765))
  await page.waitForSelector('.preview')
  await click('通过 73')
  await page.getByLabel('搜索轨迹编号').fill('31421')
  assert.equal(await page.locator('.entry').count(), 1)
  const checkbox = page.locator('.entry input')
  if (await checkbox.isEnabled()) {
    await checkbox.check()
    await click('保存训练集')
    assert.match(await page.locator('.dialog p').innerText(), /220 个样本/)
    await click('关闭')
    await checkbox.uncheck()
  }
  await click('播放')
  await page.waitForFunction(() => document.querySelector('input[type=range]').valueAsNumber > 65)
  await click('暂停')
  await page.locator('.gap').click()
  await page.getByText('净距 ≤ 0.1 m').waitFor()
  await page.getByLabel('搜索轨迹编号').fill('')
  await click('未通过 119')
  assert.equal(await page.locator('.entry').count(), 119)
  await page.getByLabel('曲线指标').selectOption('gaps')
  await page.locator('.chart').click({ position: { x: 100, y: 36 } })
  assert.ok(Number(await page.getByLabel('回放帧').inputValue()) < 10)
  await click('模型评估')
  await page.waitForSelector('.preview')
  assert.equal(await page.locator('.entry').count(), 64)
  assert.equal(await page.locator('.entry input').count(), 0)
  await page.locator('.source select').last().selectOption('released-bc')
  await page.getByText('对照轨迹', { exact: true }).waitFor()
  if (await page.locator('option[value="carla-0"]').count()) {
    await page.locator('.source select').first().selectOption('carla-0')
    await click('筛选和排序')
    await page.locator('.filters select').first().selectOption('right')
    await page.getByLabel('曲线指标').selectOption('speed')
  }
  await click('轨迹筛选')
  await page.setViewportSize({ width: 390, height: 844 })
  await page.waitForSelector('.preview')
  assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth))
  assert.deepEqual(errors, [])
  console.log('Trajectory review, selection, playback, comparison and mobile layout passed')
} finally {
  await browser.close()
}
