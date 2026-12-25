import { expect, test } from '@playwright/test';

test.describe('2D/3D Linear Algebra Graphics Engine E2E Smoke', () => {
  test('1. Loads 2D preset, triggers Rank Collapse, and verifies Rank 1 Singular UI', async ({ page }) => {
    const errors: string[] = [];
    page.on('console', (msg) => {
      if (msg.type() === 'error') errors.push(msg.text());
    });
    page.on('pageerror', (err) => errors.push(err.message));

    await page.goto('/');
    await expect(page.getByText('2D / 3D Linear Algebra Graphics Engine')).toBeVisible();

    await page.getByRole('button', { name: /Rank Collapse/i }).click();
    const badge = page.getByTestId('status-badge');
    await expect(badge).toContainText(/Singular/i);
    await expect(badge).toContainText(/1\/2/);

    expect(errors).toEqual([]);
  });

  test('2. Opens LU Factorization tab and renders P, L, U matrices and flop benchmark', async ({ page }) => {
    const errors: string[] = [];
    page.on('console', (msg) => {
      if (msg.type() === 'error') errors.push(msg.text());
    });
    page.on('pageerror', (err) => errors.push(err.message));

    await page.goto('/');
    await page.getByRole('button', { name: /LU Factorization/i }).click();

    await expect(page.getByText(/Permutation Matrix P/i)).toBeVisible();
    await expect(page.getByText(/Unit Lower-Triangular L/i)).toBeVisible();
    await expect(page.getByText(/Upper-Triangular U/i)).toBeVisible();
    await expect(page.getByRole('img', { name: /Multi-RHS Flop Race Chart/i })).toBeVisible();

    expect(errors).toEqual([]);
  });

  test('3. Switches to Rectangular mode (3x2 & 2x3) and verifies One-to-One vs Onto badges', async ({ page }) => {
    const errors: string[] = [];
    page.on('console', (msg) => {
      if (msg.type() === 'error') errors.push(msg.text());
    });
    page.on('pageerror', (err) => errors.push(err.message));

    await page.goto('/');
    await page.getByRole('button', { name: 'Rectangular', exact: true }).click();

    await expect(page.getByTestId('rect-one-to-one-badge')).toContainText('Yes');
    await expect(page.getByTestId('rect-onto-badge')).toContainText('No');

    await page.getByRole('button', { name: /2×3/i }).click();
    await expect(page.getByTestId('rect-one-to-one-badge')).toContainText('No');
    await expect(page.getByTestId('rect-onto-badge')).toContainText('Yes');

    expect(errors).toEqual([]);
  });

  test('4. Switches to 3D Perspective preset, adjusts camera distance d, and renders 2D Camera Screen', async ({ page }) => {
    const errors: string[] = [];
    page.on('console', (msg) => {
      if (msg.type() === 'error') errors.push(msg.text());
    });
    page.on('pageerror', (err) => errors.push(err.message));

    await page.goto('/');
    await page.getByRole('button', { name: /3D Perspective/i }).click();

    const cameraScreen = page.getByTestId('camera-screen-2d');
    await expect(cameraScreen).toBeVisible();

    const dSlider = page.locator('input[type="range"][min="3.5"][max="25"]');
    await dSlider.fill('12');
    await expect(cameraScreen).toContainText(/d = 12\.0/);

    expect(errors).toEqual([]);
  });
});
