import { createContext, useContext, useEffect, useState } from 'react';
import { api } from '../api/client';

const OptimizationContext = createContext(null);

const INITIAL_CONFIG = {
  trace_name: '',
  demand_series: null,
  timestamps: null,
  custom_label: null,
  model_type: 'lgbm',
  provider: 'aws',
  instance_type: 'm5.large',
  term: '1yr',
  cadence: 'weekly',
  lookback_days: 30,
  allow_spot: true,
  workload_tolerance: 'web_scalable',
  max_interruption_rate: 0.15,
  current_strategy: 'auto',
  current_commit_vcpu: '',
  current_weekly_spend_usd: '',
  enterprise_discount_pct: 0,
  current_cost_series: null,
  current_commit_series: null,
};

export function OptimizationProvider({ children }) {
  const [config, setConfig] = useState(INITIAL_CONFIG);
  const [presets, setPresets] = useState([]);
  const [catalog, setCatalog] = useState([]);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [refreshingPrices, setRefreshingPrices] = useState(false);
  const [error, setError] = useState(null);
  const [apiOnline, setApiOnline] = useState(true);

  const runOptimize = async (overrideConfig = null) => {
    const cfg = overrideConfig || config;
    if (!cfg.demand_series && !cfg.trace_name) {
      setError('Please select a preset workload or upload a CSV file first.');
      return null;
    }

    setLoading(true);
    setError(null);
    try {
      const payload = {
        trace_name: cfg.demand_series ? cfg.custom_label || 'custom_upload' : cfg.trace_name,
        demand_series: cfg.demand_series,
        timestamps: cfg.timestamps,
        model_type: cfg.model_type,
        provider: cfg.provider,
        instance_type: cfg.instance_type,
        term: cfg.term,
        cadence: cfg.cadence,
        lookback_days: Number(cfg.lookback_days),
        allow_spot: cfg.allow_spot,
        workload_tolerance: cfg.workload_tolerance,
        max_interruption_rate: Number(cfg.max_interruption_rate),
        include_portfolio_lp: true,
        include_multicloud: true,
        current_strategy: cfg.current_strategy || 'auto',
        current_commit_vcpu:
          cfg.current_commit_vcpu !== '' && cfg.current_commit_vcpu !== null
            ? Number(cfg.current_commit_vcpu)
            : null,
        current_weekly_spend_usd:
          cfg.current_weekly_spend_usd !== '' && cfg.current_weekly_spend_usd !== null
            ? Number(cfg.current_weekly_spend_usd)
            : null,
        enterprise_discount_pct: Number(cfg.enterprise_discount_pct || 0),
        current_cost_series: cfg.current_cost_series,
        current_commit_series: cfg.current_commit_series,
      };
      const data = await api.optimize(payload);
      setResult(data);
      setApiOnline(true);
      return data;
    } catch (err) {
      setError(err.message);
      return null;
    } finally {
      setLoading(false);
    }
  };

  const resetAll = () => {
    setConfig(INITIAL_CONFIG);
    setResult(null);
    setError(null);
  };

  const refreshLivePrices = async () => {
    setRefreshingPrices(true);
    setError(null);
    try {
      await api.refreshPrices();
      const updatedCatalog = await api.getCatalog();
      setCatalog(updatedCatalog);
      if (result) {
        await runOptimize();
      }
    } catch (err) {
      setError(err.message);
    } finally {
      setRefreshingPrices(false);
    }
  };

  useEffect(() => {
    let active = true;
    async function init() {
      try {
        const [presetList, skuList] = await Promise.all([api.getPresets(), api.getCatalog()]);
        if (!active) return;
        setPresets(presetList);
        setCatalog(skuList);
        setApiOnline(true);
      } catch {
        if (!active) return;
        setApiOnline(false);
        setError('Backend API is offline. Start FastAPI on port 8000 and refresh.');
      }
    }
    init();
    return () => {
      active = false;
    };
  }, []);

  return (
    <OptimizationContext.Provider
      value={{
        config,
        setConfig,
        presets,
        catalog,
        result,
        loading,
        refreshingPrices,
        error,
        setError,
        apiOnline,
        runOptimize,
        resetAll,
        refreshLivePrices,
      }}
    >
      {children}
    </OptimizationContext.Provider>
  );
}

export function useOptimization() {
  const ctx = useContext(OptimizationContext);
  if (!ctx) throw new Error('useOptimization must be used inside OptimizationProvider');
  return ctx;
}
