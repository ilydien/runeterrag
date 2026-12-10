const configuredBase =
  (typeof window !== 'undefined' && (window as any).__RUNETERRARAG_API__) ||
  import.meta.env.PUBLIC_API_BASE;

const devBase =
  typeof window !== 'undefined' && window.location.port === '4321'
    ? 'http://localhost:8000'
    : '/api';

export const API_BASE = String(configuredBase || devBase).replace(/\/$/, '');

type ParamValue = string | number | boolean | null | undefined;

function buildQuery(params?: Record<string, ParamValue>): string {
  if (!params) return '';
  const search = new URLSearchParams();
  for (const [key, value] of Object.entries(params)) {
    if (value !== undefined && value !== null && value !== '') {
      search.set(key, String(value));
    }
  }
  const query = search.toString();
  return query ? `?${query}` : '';
}

export async function apiGet<T = unknown>(
  path: string,
  params?: Record<string, ParamValue>,
): Promise<T> {
  const url = `${API_BASE}${path}${buildQuery(params)}`;
  const controller = new AbortController();
  const timeout = window.setTimeout(() => controller.abort(), 6500);

  try {
    const response = await fetch(url, {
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

export async function apiPost<T = unknown>(
  path: string,
  body: unknown,
  timeoutMs = 120000,
): Promise<T> {
  const controller = new AbortController();
  const timeout = window.setTimeout(() => controller.abort(), timeoutMs);

  try {
    const response = await fetch(`${API_BASE}${path}`, {
      method: 'POST',
      signal: controller.signal,
      headers: {
        Accept: 'application/json',
        'Content-Type': 'application/json',
      },
      body: JSON.stringify(body),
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

export interface ApiQueryCard {
  cardCode?: string;
  card_code?: string;
  name?: string;
  type?: string;
  supertype?: string;
  regions?: string[];
  keywords?: string[];
  cost?: number;
  attack?: number;
  health?: number;
  rarity?: string;
  set?: string;
  descriptionRaw?: string;
  levelupDescriptionRaw?: string;
  flavorText?: string;
  collectible?: boolean;
  formats?: string[];
  subtypes?: string[];
  associatedCardRefs?: string[];
  [key: string]: unknown;
}

import type { AnswerBlock } from './archive-engine';

export type RetrievalMode = 'vector' | 'graph' | 'hybrid';

export interface ApiQueryResponse {
  query: string;
  answer: string;
  answer_blocks?: AnswerBlock[];
  citations: string[];
  cards: ApiQueryCard[];
  evidence: Array<{
    card_code: string;
    name?: string;
    sources?: string[];
    fusion_score?: number;
    related?: unknown[];
  }>;
  filters: Record<string, unknown>;
  llm_used: boolean;
  answer_type: string;
  retrieval_mode?: RetrievalMode;
  response_status?: 'normal' | 'refusal' | 'fallback';
  context_count?: number;
  context_hash?: string;
  retrieval_meta?: Record<string, unknown>;
  generation_model?: string;
}

export function queryApi(
  query: string,
  topK = 10,
  filters?: Record<string, unknown>,
  retrievalMode: RetrievalMode = 'hybrid',
): Promise<ApiQueryResponse> {
  return apiPost<ApiQueryResponse>('/query', {
    query,
    top_k: topK,
    filters: filters ?? null,
    retrieval_mode: retrievalMode,
  });
}
