const BASE = '/api';

async function request(path, options = {}) {
  const res = await fetch(`${BASE}${path}`, {
    headers: { 'Content-Type': 'application/json', ...(options.headers || {}) },
    ...options,
  });
  const text = await res.text();
  const data = text ? JSON.parse(text) : null;
  if (!res.ok) {
    throw new Error(data?.detail || `Request failed (${res.status})`);
  }
  return data;
}

export const api = {
  getHealth: () => request('/health'),
  getCatalog: (provider) => request(provider ? `/pricing/catalog?provider=${provider}` : '/pricing/catalog'),
  refreshPrices: () => request('/pricing/refresh', { method: 'POST' }),
  getPresets: () => request('/workload/presets'),
  uploadWorkload: (filename, csvContent) =>
    request('/workload/upload', {
      method: 'POST',
      body: JSON.stringify({ filename, csv_content: csvContent }),
    }),
  optimize: (payload) =>
    request('/optimize', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  replay: (payload) =>
    request('/replay', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  analyzeRightsizing: (payload) =>
    request('/rightsizing/analyze', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  compareMultiCloud: (payload) =>
    request('/multicloud/compare', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
};
