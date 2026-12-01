const KEY_STORAGE = 'wiki_openai_api_key';
const MODEL_STORAGE = 'wiki_openai_model';

export const DEFAULT_MODEL = 'gpt-4o-mini';

export const MODEL_OPTIONS = [
  { value: 'gpt-4o-mini', label: 'gpt-4o-mini (빠름 · 기본)' },
  { value: 'gpt-4.1-nano', label: 'gpt-4.1-nano (초경량 · 최저가)' },
  { value: 'gpt-4.1-mini', label: 'gpt-4.1-mini (균형 · 추천)' },
  { value: 'gpt-4o', label: 'gpt-4o (고성능 범용)' },
  { value: 'gpt-4.1', label: 'gpt-4.1 (고성능 · 긴 문맥)' },
  { value: 'gpt-5-mini', label: 'gpt-5-mini (차세대 경량 추론)' },
  { value: 'gpt-5', label: 'gpt-5 (차세대 플래그십)' },
  { value: 'o4-mini', label: 'o4-mini (추론 특화 · 빠름)' },
  { value: 'o3-mini', label: 'o3-mini (추론 특화)' },
];

export function getStoredApiKey(): string {
  try {
    return localStorage.getItem(KEY_STORAGE) ?? '';
  } catch {
    return '';
  }
}

export function setStoredApiKey(key: string): void {
  try {
    const trimmed = key.trim();
    if (trimmed) localStorage.setItem(KEY_STORAGE, trimmed);
    else localStorage.removeItem(KEY_STORAGE);
  } catch {
    // storage 접근 불가 환경 무시
  }
}

export function getStoredModel(): string {
  try {
    return localStorage.getItem(MODEL_STORAGE) || DEFAULT_MODEL;
  } catch {
    return DEFAULT_MODEL;
  }
}

export function setStoredModel(model: string): void {
  try {
    const trimmed = model.trim();
    if (trimmed) localStorage.setItem(MODEL_STORAGE, trimmed);
    else localStorage.removeItem(MODEL_STORAGE);
  } catch {
    // storage 접근 불가 환경 무시
  }
}

/** 개인 API 키가 저장되어 있으면 요청 헤더에 X-OpenAI-API-Key / X-OpenAI-Model을 첨부한다 */
export function apiAuthHeaders(): Record<string, string> {
  const headers: Record<string, string> = {};
  const key = getStoredApiKey().trim();
  const model = getStoredModel().trim();
  if (key) headers['X-OpenAI-API-Key'] = key;
  if (model) headers['X-OpenAI-Model'] = model;
  return headers;
}
