import assert from 'node:assert/strict'
import { chromium } from 'playwright'

const browser = await chromium.launch()
try {
  const page = await browser.newPage({ viewport: { width: 1410, height: 830 } })
  const errors = []
  page.on('pageerror', (e) => errors.push(e.message))
  await page.goto('http://127.0.0.1:' + (process.env.STUDIO_PORT || 8765))
  await page.waitForSelector('.plot')
  await page.getByRole('button', { name: '实车', exact: true }).click()
  await page.getByText(/未加载实车/).waitFor()
  await page.getByRole('button', { name: '仿真', exact: true }).click()
  await page.getByLabel('sim/1000').selectOption('train')
  await page.getByLabel('sim/1001').selectOption('validation')
  assert.ok(await page.getByRole('button', { name: '保存训练集' }).isEnabled())
  await page.getByLabel('搜索行程编号').fill('1001')
  assert.equal(await page.locator('.entry').count(), 1)
  await page.getByLabel('搜索行程编号').fill('')
  await page.waitForSelector('.plot')
  if (process.env.STUDIO_SCREEN) await page.screenshot({ path: process.env.STUDIO_SCREEN })
  assert.deepEqual(errors, [])
  console.log('Studio filters, split and playback passed')
} finally {
  await browser.close()
}
