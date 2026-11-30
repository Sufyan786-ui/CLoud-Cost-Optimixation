import { useMemo, useRef, useState } from 'react';
import { Link } from 'react-router-dom';
import { ArrowRight, ChevronDown, ChevronUp, Play, RotateCcw, Upload } from 'lucide-react';
import { api } from '../api/client';
import ActionCard from '../components/ActionCard';
import { useOptimization } from '../context/OptimizationContext';

export default function OptimizePage() {
  const { config, setConfig, presets, catalog, result, loading, setError, runOptimize, resetAll } =
    useOptimization();
  const [uploadStatus, setUploadStatus] = useState(null);
  const [showBillingPanel, setShowBillingPanel] = useState(false);
  const fileInputRef = useRef(null);

  const providerInstances = useMemo(
    () => catalog.filter((item) => item.provider === config.provider),
    [catalog, config.provider]
  );

  const hasWorkload = Boolean(config.demand_series || config.trace_name);

  const handleProviderChange = (newProvider) => {
    const firstSku = catalog.find((item) => item.provider === newProvider)?.instance_type || '';
    setConfig((prev) => ({ ...prev, provider: newProvider, instance_type: firstSku }));
  };

  const handleCsvUpload = async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setError(null);
    try {
      const content = await file.text();
      const uploaded = await api.uploadWorkload(file.name, content);
      const hasBilling = Boolean(uploaded.has_billing_columns);
      const costSeries = hasBilling ? uploaded.points.map((p) => p.current_cost_usd) : null;
      const commitSeries = hasBilling ? uploaded.points.map((p) => p.current_commit_vcpu) : null;
      const nextCfg = {
        ...config,
        demand_series: uploaded.points.map((p) => p.demand_vcpu),
        timestamps: uploaded.points.map((p) => p.timestamp),
        custom_label: uploaded.trace_name,
        current_cost_series: costSeries && costSeries.every((v) => v !== null) ? costSeries : null,
        current_commit_series: commitSeries && commitSeries.every((v) => v !== null) ? commitSeries : null,
        current_strategy: hasBilling ? 'csv_billing' : config.current_strategy,
      };
      setConfig(nextCfg);
      const billingNote = uploaded.detected_weekly_cost_usd
        ? ` · Billing detected ($${uploaded.detected_weekly_cost_usd}/wk)`
        : '';
      setUploadStatus(`Loaded ${uploaded.trace_name} (${uploaded.hours} hrs${billingNote})`);
      if (hasBilling) setShowBillingPanel(true);
    } catch (err) {
      setError(err.message);
    }
  };

  const handlePresetSelect = (traceName) => {
    setUploadStatus(null);
    setError(null);
    setConfig((prev) => ({
      ...prev,
      trace_name: traceName,
      demand_series: null,
      timestamps: null,
      custom_label: null,
      current_cost_series: null,
      current_commit_series: null,
      current_strategy: prev.current_strategy === 'csv_billing' ? 'auto' : prev.current_strategy,
    }));
  };

  const handleReset = () => {
    setUploadStatus(null);
    if (fileInputRef.current) fileInputRef.current.value = '';
    resetAll();
  };

  const odRow = result?.policy_comparison?.find((r) => r.policy === 'All On-Demand');
  const nvRow = result?.policy_comparison?.find((r) => r.policy.includes('Newsvendor'));
  const lbRow = result?.policy_comparison?.find((r) => r.policy.includes('Lookback (30d'));
  const curSummary = result?.current_baseline_summary;
  const savingsVsOdUsd =
    odRow && nvRow ? Math.max(0, odRow.total_cost_usd - nvRow.total_cost_usd) : 0;
  const savingsVsLbUsd =
    lbRow && nvRow ? Math.max(0, lbRow.total_cost_usd - nvRow.total_cost_usd) : 0;

  return (
    <div className="space-y-8">
      {/* Configuration Panel */}
      <section className="bg-white rounded-xl border border-slate-200 p-6 shadow-xs">
        <div className="flex flex-wrap items-center justify-between gap-3 mb-6">
          <div>
            <h2 className="text-lg font-semibold text-slate-900">
              Configure Workload & Contract
            </h2>
            <p className="text-sm text-slate-500 mt-0.5">
              Start by selecting a preset trace or uploading your CSV, then click Predict &amp; Optimize.
            </p>
          </div>
          <div className="flex items-center gap-2.5">
            {(hasWorkload || result) && (
              <button
                type="button"
                onClick={handleReset}
                className="inline-flex items-center gap-1.5 px-3.5 py-2.5 rounded-lg border border-slate-300 bg-white text-slate-700 text-sm font-medium hover:bg-slate-50 cursor-pointer"
              >
                <RotateCcw className="h-4 w-4" />
                Reset
              </button>
            )}
            <button
              type="button"
              onClick={() => runOptimize()}
              disabled={loading || !hasWorkload}
              className="inline-flex items-center gap-2 px-5 py-2.5 rounded-lg bg-slate-900 text-white text-sm font-medium hover:bg-slate-800 disabled:opacity-40 cursor-pointer"
            >
              <Play className="h-4 w-4" />
              {loading ? 'Optimizing...' : 'Predict & Optimize'}
            </button>
          </div>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-3 gap-5 text-sm">
          {/* Step 1 */}
          <div className="rounded-xl border border-slate-200 p-4 bg-slate-50/70 space-y-3">
            <div className="text-xs font-semibold uppercase tracking-wide text-slate-500">
              1. Workload Data
            </div>
            <select
              value={config.demand_series ? '__custom__' : config.trace_name}
              onChange={(e) => {
                if (e.target.value !== '__custom__') handlePresetSelect(e.target.value);
              }}
              className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-800"
            >
              <option value="">-- Choose preset or upload CSV --</option>
              {presets.map((p) => (
                <option key={p.trace_name} value={p.trace_name}>
                  {p.trace_name} (mean {p.mean_vcpu} vCPUs)
                </option>
              ))}
              {config.demand_series && (
                <option value="__custom__">Uploaded: {config.custom_label}</option>
              )}
            </select>

            <div className="flex items-center justify-between gap-2 pt-1">
              <input
                ref={fileInputRef}
                type="file"
                accept=".csv"
                onChange={handleCsvUpload}
                className="hidden"
              />
              <button
                type="button"
                onClick={() => fileInputRef.current?.click()}
                className="inline-flex items-center gap-1.5 text-xs font-medium text-slate-700 hover:text-slate-900 underline cursor-pointer"
              >
                <Upload className="h-3.5 w-3.5" />
                Upload CSV (demand_vcpu)
              </button>
              {uploadStatus && <span className="text-xs text-emerald-700 font-medium">{uploadStatus}</span>}
            </div>
          </div>

          {/* Step 2 */}
          <div className="rounded-xl border border-slate-200 p-4 bg-slate-50/70 space-y-3">
            <div className="text-xs font-semibold uppercase tracking-wide text-slate-500">
              2. Cloud & Forecast Model
            </div>
            <div className="grid grid-cols-2 gap-2.5">
              <select
                value={config.provider}
                onChange={(e) => handleProviderChange(e.target.value)}
                className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm"
              >
                <option value="aws">AWS</option>
                <option value="azure">Azure</option>
                <option value="gcp">GCP</option>
              </select>
              <select
                value={config.instance_type}
                onChange={(e) => setConfig((prev) => ({ ...prev, instance_type: e.target.value }))}
                className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm"
              >
                {providerInstances.map((sku) => (
                  <option key={sku.instance_type} value={sku.instance_type}>
                    {sku.instance_type} ({sku.vcpu}c / {sku.memory_gb}G)
                  </option>
                ))}
              </select>
            </div>
            <div className="grid grid-cols-2 gap-2.5">
              <select
                value={config.term}
                onChange={(e) => setConfig((prev) => ({ ...prev, term: e.target.value }))}
                className="rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs"
              >
                <option value="1yr">1-Year Contract</option>
                <option value="3yr">3-Year Contract</option>
              </select>
              <select
                value={config.model_type}
                onChange={(e) => setConfig((prev) => ({ ...prev, model_type: e.target.value }))}
                className="rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs"
              >
                <option value="lgbm">LightGBM + SHAP</option>
                <option value="lstm">PyTorch LSTM</option>
              </select>
            </div>
          </div>

          {/* Step 3 */}
          <div className="rounded-xl border border-slate-200 p-4 bg-slate-50/70 space-y-3">
            <div className="text-xs font-semibold uppercase tracking-wide text-slate-500">
              3. Risk & Spot Preferences
            </div>
            <div className="grid grid-cols-2 gap-2.5">
              <select
                value={config.workload_tolerance}
                onChange={(e) =>
                  setConfig((prev) => ({ ...prev, workload_tolerance: e.target.value }))
                }
                className="rounded-lg border border-slate-300 bg-white px-2.5 py-2 text-xs"
              >
                <option value="web_scalable">Web Scalable</option>
                <option value="stateless_batch">Stateless Batch</option>
                <option value="stateful_critical">Stateful Critical</option>
              </select>
              <select
                value={config.cadence}
                onChange={(e) => setConfig((prev) => ({ ...prev, cadence: e.target.value }))}
                className="rounded-lg border border-slate-300 bg-white px-2.5 py-2 text-xs"
              >
                <option value="weekly">Weekly Lock-in</option>
                <option value="daily">Daily Rebalance</option>
              </select>
            </div>
            <label className="flex items-center justify-between text-xs text-slate-700 pt-1">
              <span>Allow Spot Overflow</span>
              <input
                type="checkbox"
                checked={config.allow_spot}
                onChange={(e) => setConfig((prev) => ({ ...prev, allow_spot: e.target.checked }))}
                className="h-4 w-4 rounded border-slate-300 accent-slate-900"
              />
            </label>
          </div>
        </div>

        {/* Collapsible Optional Current Billing / Enterprise Discount Panel */}
        <div className="mt-5 pt-4 border-t border-slate-100">
          <button
            type="button"
            onClick={() => setShowBillingPanel((prev) => !prev)}
            className="inline-flex items-center gap-1.5 text-xs font-medium text-slate-600 hover:text-slate-900 cursor-pointer"
          >
            {showBillingPanel ? (
              <ChevronUp className="h-3.5 w-3.5" />
            ) : (
              <ChevronDown className="h-3.5 w-3.5" />
            )}
            Optional: Add Your Organization&apos;s Current Spend, Active Contract, or Enterprise Discount
          </button>

          {showBillingPanel && (
            <div className="mt-3 grid grid-cols-1 md:grid-cols-3 gap-4 rounded-xl border border-slate-200 bg-slate-50/60 p-4 text-xs">
              <div>
                <label className="block font-medium text-slate-600 mb-1">
                  Current Purchasing Strategy
                </label>
                <select
                  value={config.current_strategy}
                  onChange={(e) =>
                    setConfig((prev) => ({ ...prev, current_strategy: e.target.value }))
                  }
                  className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-2 text-xs"
                >
                  <option value="auto">Auto (Compare vs On-Demand &amp; 30d Lookback)</option>
                  <option value="fixed_commit">I Already Have a Fixed Commit (vCPUs)</option>
                  <option value="manual_spend">I Know My Current Weekly Spend ($)</option>
                  {config.current_cost_series && (
                    <option value="csv_billing">From Uploaded CSV Billing Columns</option>
                  )}
                </select>
              </div>

              <div>
                {config.current_strategy === 'fixed_commit' ? (
                  <>
                    <label className="block font-medium text-slate-600 mb-1">
                      Current Active Commit (vCPUs)
                    </label>
                    <input
                      type="number"
                      min="0"
                      step="1"
                      placeholder="e.g. 90"
                      value={config.current_commit_vcpu}
                      onChange={(e) =>
                        setConfig((prev) => ({ ...prev, current_commit_vcpu: e.target.value }))
                      }
                      className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-2 text-xs"
                    />
                  </>
                ) : config.current_strategy === 'manual_spend' ? (
                  <>
                    <label className="block font-medium text-slate-600 mb-1">
                      Current Weekly Compute Spend ($)
                    </label>
                    <input
                      type="number"
                      min="0"
                      step="1"
                      placeholder="e.g. 650"
                      value={config.current_weekly_spend_usd}
                      onChange={(e) =>
                        setConfig((prev) => ({
                          ...prev,
                          current_weekly_spend_usd: e.target.value,
                        }))
                      }
                      className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-2 text-xs"
                    />
                  </>
                ) : (
                  <>
                    <label className="block font-medium text-slate-600 mb-1">
                      Detected / Baseline Info
                    </label>
                    <div className="rounded-lg border border-slate-200 bg-white px-2.5 py-2 text-slate-500">
                      {config.current_strategy === 'csv_billing' && config.current_cost_series
                        ? 'Using hourly costs from your uploaded CSV'
                        : 'Uses On-Demand & 30d Lookback automatically'}
                    </div>
                  </>
                )}
              </div>

              <div>
                <label className="block font-medium text-slate-600 mb-1">
                  Enterprise Discount % (EDP / EA)
                </label>
                <input
                  type="number"
                  min="0"
                  max="60"
                  step="1"
                  value={config.enterprise_discount_pct}
                  onChange={(e) =>
                    setConfig((prev) => ({ ...prev, enterprise_discount_pct: e.target.value }))
                  }
                  className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-2 text-xs"
                />
              </div>
            </div>
          )}
        </div>
      </section>

      {/* Clean Empty State Before Data Is Run */}
      {!result && !loading && (
        <section className="bg-white rounded-xl border border-dashed border-slate-300 p-8 text-center space-y-4">
          <h3 className="text-base font-semibold text-slate-900">
            No Workload Analyzed Yet
          </h3>
          <p className="text-sm text-slate-500 max-w-xl mx-auto">
            Upload your own hourly <code className="text-slate-700">demand_vcpu</code> CSV above or choose a preset workload, then click{' '}
            <strong>Predict &amp; Optimize</strong> to generate demand forecasts, optimal commitment sizing (C*), and cost savings recommendations.
          </p>
        </section>
      )}

      {result && (
        <>
          {/* KPI Summary Strip */}
          <section className="grid grid-cols-2 lg:grid-cols-5 gap-4">
            <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-xs">
              <div className="text-xs text-slate-500">
                {curSummary ? curSummary.label : 'All On-Demand Bill'}
              </div>
              <div className="text-2xl font-semibold text-slate-700 mt-1.5">
                ${curSummary ? curSummary.weekly_cost_usd.toFixed(2) : odRow ? odRow.total_cost_usd.toFixed(2) : '0.00'}
              </div>
              <div className="text-xs text-slate-500 mt-1.5">
                {curSummary
                  ? `Your current setup${curSummary.enterprise_discount_pct > 0 ? ` (${curSummary.enterprise_discount_pct}% EDP)` : ''}`
                  : 'Pay-as-you-go baseline (C = 0)'}
              </div>
            </div>

            <div className="bg-white rounded-xl border border-emerald-200 p-5 shadow-xs">
              <div className="text-xs text-emerald-700 font-medium">Optimized Weekly Bill</div>
              <div className="text-2xl font-semibold text-emerald-700 mt-1.5">
                ${nvRow?.total_cost_usd.toFixed(2)}
              </div>
              <div className="text-xs text-emerald-700 mt-1.5 font-medium">
                {curSummary
                  ? `Save $${curSummary.savings_vs_current_usd.toFixed(2)} (${curSummary.savings_vs_current_pct}%) vs Current`
                  : `Save $${savingsVsOdUsd.toFixed(2)} (${nvRow?.savings_vs_od_pct}%) vs On-Demand`}
              </div>
            </div>

            <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-xs">
              <div className="text-xs text-slate-500">Recommended Commit (C*)</div>
              <div className="text-2xl font-semibold text-slate-900 mt-1.5">
                {result.newsvendor_plan.commitment_mean_vcpu}{' '}
                <span className="text-sm font-normal text-slate-500">vCPUs</span>
              </div>
              <div className="text-xs text-slate-500 mt-1.5">
                Fractile p{(result.newsvendor_plan.critical_fractile * 100).toFixed(0)} · {nvRow?.waste_pct}% waste
              </div>
            </div>

            <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-xs">
              <div className="text-xs text-slate-500">Savings vs. 30d Lookback</div>
              <div className="text-2xl font-semibold text-slate-900 mt-1.5">
                ${savingsVsLbUsd.toFixed(2)}
              </div>
              <div className="text-xs text-slate-500 mt-1.5">
                {nvRow?.savings_vs_lookback_pct}% less than ${lbRow ? lbRow.total_cost_usd.toFixed(2) : '0.00'}
              </div>
            </div>

            <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-xs col-span-2 lg:col-span-1">
              <div className="text-xs text-slate-500">Cheapest Cloud Pick</div>
              <div className="text-2xl font-semibold text-slate-900 mt-1.5 uppercase">
                {result.multicloud_report?.cheapest_provider || config.provider}
              </div>
              <div className="text-xs text-slate-500 mt-1.5 truncate">
                {result.multicloud_report?.cheapest_instance || config.instance_type}
              </div>
            </div>
          </section>

          {/* Action Cards */}
          <section className="space-y-4">
            <div>
              <h2 className="text-lg font-semibold text-slate-900">
                Recommended Actions (&ldquo;Take This Instead of That&rdquo;)
              </h2>
              <p className="text-sm text-slate-500">
                Clear purchasing decisions tailored to your traffic pattern and live cloud rates.
              </p>
            </div>
            <div className="grid grid-cols-1 md:grid-cols-2 gap-5">
              {result.action_cards.map((card, idx) => (
                <ActionCard key={`${card.category}-${idx}`} card={card} />
              ))}
            </div>
          </section>

          {/* Calm Navigation Footer */}
          <section className="grid grid-cols-1 sm:grid-cols-2 gap-4">
            <Link
              to="/forecast"
              className="bg-white rounded-xl border border-slate-200 p-5 hover:border-slate-400 transition-colors flex items-center justify-between"
            >
              <div>
                <div className="text-sm font-semibold text-slate-900">
                  Inspect Demand Forecast &amp; AI Explanation
                </div>
                <div className="text-xs text-slate-500 mt-1">
                  See the p10-p90 fan chart, compare LightGBM vs. LSTM, and inspect SHAP drivers.
                </div>
              </div>
              <ArrowRight className="h-5 w-5 text-slate-400 shrink-0" />
            </Link>

            <Link
              to="/results"
              className="bg-white rounded-xl border border-slate-200 p-5 hover:border-slate-400 transition-colors flex items-center justify-between"
            >
              <div>
                <div className="text-sm font-semibold text-slate-900">
                  View Detailed Policy Cost Results
                </div>
                <div className="text-xs text-slate-500 mt-1">
                  Compare All On-Demand, Lookback, p50, Newsvendor, and Oracle side-by-side.
                </div>
              </div>
              <ArrowRight className="h-5 w-5 text-slate-400 shrink-0" />
            </Link>
          </section>
        </>
      )}
    </div>
  );
}
