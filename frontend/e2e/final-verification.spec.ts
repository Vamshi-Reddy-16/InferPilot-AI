import { expect, test } from '@playwright/test'

const pages = [
  ['Good morning, operator.', '/'],
  ['Inference Playground', '/playground'],
  ['Routing Intelligence', '/routing'],
  ['Model Registry', '/models'],
  ['Benchmark & ML Lab', '/lab'],
  ['Cache Intelligence', '/cache'],
  ['Request Explorer', '/requests'],
  ['Settings', '/settings'],
] as const

test('authenticated desktop Studio workflows use the running API', async ({ page }) => {
  await page.goto('/')
  await page.evaluate(() => window.sessionStorage.setItem('inferpilot_api_key', 'ipk_stale-browser-key'))
  await page.reload()
  await expect(page.getByText('Sign in to InferPilot Studio', { exact: true })).toBeVisible({ timeout: 10000 })
  await expect(page.getByText('Sign in to InferPilot Studio', { exact: true })).toBeVisible()
  const metricsRequest = page.waitForRequest((request) => request.url().includes('/v1/metrics/summary'))
  const metricsResponse = page.waitForResponse((response) => response.url().includes('/v1/metrics/summary'))
  await page.getByLabel('API key').fill(process.env.INFERPILOT_TEST_API_KEY ?? '')
  await page.getByRole('button', { name: 'Continue' }).click()
  const request = await metricsRequest
  const metricsResponseResult = await metricsResponse
  expect(request.headers()['x-api-key']).toMatch(/^ipk_/)
  expect(metricsResponseResult.status()).toBe(200)
  await expect(page.getByRole('heading', { name: 'Good morning, operator.' })).toBeVisible()

  for (const [label, path] of pages) {
    await page.goto(path)
    await expect(page).toHaveURL(new RegExp(`${path === '/' ? '/$' : path}$`))
    await expect(page.getByRole('heading', { name: label })).toBeVisible({ timeout: 10000 })
  }

  await page.goto('/')
  await expect(page.getByText('Total requests', { exact: true })).toBeVisible()
  await expect(page.getByText('Backend data unavailable', { exact: true })).toHaveCount(0)
  await expect(page.getByText('API error', { exact: false })).toHaveCount(0)
  const refreshedMetrics = page.waitForResponse((response) => response.url().includes('/v1/metrics/summary'))
  await page.reload()
  expect((await refreshedMetrics).status()).toBe(200)
  await expect(page.getByText('Total requests', { exact: true })).toBeVisible()

  await page.goto('/models')
  await expect(page.getByText('gemini-3.1-flash-lite', { exact: true })).toBeVisible()
  await expect(page.getByText('mock-small', { exact: true })).toBeVisible()

  await page.goto('/routing')
  await page.getByRole('button', { name: 'Evaluate route' }).click()
  await expect(page.getByText('Selected model')).toBeVisible()
  await expect(page.getByText('adaptive_objective')).toBeVisible()

  await page.goto('/lab')
  await expect(page.getByText('trained', { exact: false })).toBeVisible()
  await expect(page.getByText('Complexity', { exact: false })).toBeVisible()
  await expect(page.getByText(/expansion-v1\//).first()).toBeVisible()

  await page.goto('/cache')
  await page.getByPlaceholder('Admin token').fill('local-cache-admin')
  await page.getByRole('button', { name: 'Invalidate cache' }).click()
  await expect(page.getByText('Cache invalidated.')).toBeVisible()

  await page.goto('/playground')
  const chatResponse = page.waitForResponse((response) => response.url().includes('/v1/chat/completions'))
  await page.getByRole('textbox', { name: 'Prompt' }).fill('Reply with one short sentence.')
  await page.getByRole('button', { name: /Send/ }).click()
  const response = await chatResponse
  expect([200, 503, 422]).toContain(response.status())
  await expect(page.getByText(/Request failed:|assistant/)).toBeVisible({ timeout: 15000 })

  await page.goto('/requests')
  await expect(page.getByText('Tenant-scoped request history')).toBeVisible()
  await page.goto('/settings')
  await expect(page.getByText('Backend enforced')).toBeVisible()
  await page.getByRole('button', { name: 'Toggle theme' }).click()
  await expect(page.locator('.theme-light')).toBeVisible()
  await page.screenshot({ path: 'test-results/final-settings-desktop.png', fullPage: true })
})

test('primary workspaces remain usable on mobile', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 })
  await page.goto('/')
  if (await page.getByText('Sign in to InferPilot Studio', { exact: true }).isVisible()) {
    await page.getByLabel('API key').fill(process.env.INFERPILOT_TEST_API_KEY ?? '')
    await page.getByRole('button', { name: 'Continue' }).click()
    await expect(page.getByRole('heading', { name: 'Good morning, operator.' })).toBeVisible()
  }
  await expect(page.getByRole('heading', { name: 'Good morning, operator.' })).toBeVisible()
  for (const [, path] of pages.slice(1)) {
    await page.goto(path)
    await expect(page.locator('main')).toBeVisible()
  }
  await expect
    .poll(() => page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth))
    .toBe(true)
  await page.screenshot({ path: 'test-results/final-overview-mobile.png', fullPage: true })
})
