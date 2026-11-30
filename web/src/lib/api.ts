export const API_BASE = String(
  (typeof window !== 'undefined' && (window as any).__RUNETERRARAG_API__) ||
    import.meta.env.PUBLIC_API_BASE ||
    'http://localhost:8001',
).replace(/\/$/, '');

type ParamValue = string | number | boolean | null | undefined;

export async function apiGet<T = unknown>(
  path: string,
  params?: Record<string, ParamValue>,
): Promise<T> {
  const url = new URL(`${API_BASE}${path}`);
  if (params) {
    for (const [key, value] of Object.entries(params)) {
      if (value !== undefined && value !== null && value !== '') {
        url.searchParams.set(key, String(value));
      }
    }
  }

  const controller = new AbortController();
  const timeout = window.setTimeout(() => controller.abort(), 6500);

  try {
    const response = await fetch(url.toString(), {
      signal: controller.signal,
      headers: { Accept: 'application/json' },
    });
    if (!response.ok) {
      throw new Error(`API ${response.status}: ${response.statusText}`);
    }
    return (await response.json()) as T;
  } finally {
    window.clearTimeout(timeout);
  }
}

export async function apiOnline(): Promise<boolean> {
  try {
    const controller = new AbortController();
    const timeout = window.setTimeout(() => controller.abort(), 2500);
    try {
      const response = await fetch(`${API_BASE}/health`, {
        signal: controller.signal,
        headers: { Accept: 'application/json' },
      });
      return response.ok;
    } finally {
      window.clearTimeout(timeout);
    }
  } catch {
    return false;
  }
}
