import { useEffect, useMemo, useState } from 'react';
import { Link } from 'react-router-dom';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { api } from '../api/client';
import { useOptimization } from '../context/OptimizationContext';

export default function WhatIfPage() {
  const { config, catalog, result } = useOptimization();
  const [provider, setProvider] = useState(config.provider);
  const [instanceType, setInstanceType] = useState(config.instance_type);
  const [term, setTerm] = useState(config.term);
  const [commitVcpu, setCommitVcpu] = useState(75);
  const [spotVcpu, setSpotVcpu] = useState(0);
  const [replayData, setReplayData] = useState(null);
  const [loading, setLoading] = useState(false);

  const demandSeries = useMemo(
    () => (result?.forecast_points || []).map((p) => p.actual_demand),
    [result]
  );

  const maxSlider = useMemo(() => {
    if (!demandSeries.length) return 300;
    return Math.ceil(Math.max(...demandSeries) * 1.15);
  }, [demandSeries]);

  const providerInstances = useMemo(
    () => catalog.filter((item) => item.provider === provider),
    [catalog, provider]
  );

  useEffect(() => {
    if (result) {
      setProvider(config.provider);
      setInstanceType(config.instance_type);
      setTerm(config.term);
      setCommitVcpu(Math.round(result.newsvendor_plan.commitment_mean_vcpu));
      setSpotVcpu(Math.round(result.spot_plan.spot_mean_vcpu || 0));
    }
  }, [result, config.provider, config.instance_type, config.term]);

  useEffect(() => {
    if (!demandSeries.length || !instanceType) return;
    let active = true;
    const timer = setTimeout(async () => {
      setLoading(true);
      try {
        const res = await api.replay({
          demand_series: demandSeries,
          commitment_vcpu: Number(commitVcpu),
          spot_vcpu: Number(spotVcpu),
          provider,
          instance_type: instanceType,
          term,
          include_hourly: false,
        });
        if (active) setReplayData(res);
      } catch {
        // Ignore transient slider error
      } finally {
        if (active) setLoading(false);
      }
    }, 150);

    return () => {
      active = false;
      clearTimeout(timer);
    };
  }, [demandSeries, commitVcpu, spotVcpu, provider, instanceType, term]);

  if (!result) {
    return (
      <div className="bg-white rounded-xl border border-dashed border-slate-300 p-8 text-center space-y-3">
        <div className="text-base font-semibold text-slate-900">No Workload Loaded for What-If</div>
        <p className="text-sm text-slate-500">
          Add or select a workload on Page 1 first so you can test manual Commitment &amp; Spot sliders here.
        </p>
        <Link
          to="/"
          className="inline-block px-4 py-2 rounded-lg bg-slate-900 text-white text-xs font-medium hover:bg-slate-800"
        >
          Go to 1. Optimize
        </Link>
      </div>
    );
  }

  const sim = replayData?.result;
  const chartData = sim
    ? [
        {
          name: 'All On-Demand',
          Committed: 0,
          OnDemand: sim.ondemand_baseline_cost,
          Spot: 0,
          Penalty: 0,
        },
        {
          name: 'Your What-If Mix',
          Committed: sim.committed_cost,
          OnDemand: sim.ondemand_cost,
          Spot: sim.spot_cost,
          Penalty: sim.interruption_penalty_cost,
        },
      ]
    : [];

  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
      {/* Sliders Panel */}
      <section className="lg:col-span-5 bg-white rounded-xl border border-slate-200 p-5 shadow-xs space-y-5">
        <div>
          <h2 className="text-base font-semibold text-slate-900">What-If Cost Sliders</h2>
          <p className="text-xs text-slate-500">
            Adjust commitment, Spot capacity, or cloud SKU to see exact 168-hour billing impact.
          </p>
        </div>

        <div className="grid grid-cols-2 gap-3 text-sm">
          <div>
            <label className="block text-xs font-medium text-slate-600 mb-1">Provider</label>
            <select
              value={provider}
              onChange={(e) => {
                const nextProv = e.target.value;
                setProvider(nextProv);
                const first = catalog.find((c) => c.provider === nextProv)?.instance_type;
                if (first) setInstanceType(first);
              }}
              className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
            >
              <option value="aws">AWS</option>
              <option value="azure">Azure</option>
              <option value="gcp">GCP</option>
            </select>
          </div>

          <div>
            <label className="block text-xs font-medium text-slate-600 mb-1">Instance SKU</label>
            <select
              value={instanceType}
              onChange={(e) => setInstanceType(e.target.value)}
              className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
            >
              {providerInstances.map((sku) => (
                <option key={sku.instance_type} value={sku.instance_type}>
                  {sku.instance_type}
                </option>
              ))}
            </select>
          </div>
        </div>

        <div>
          <label className="block text-xs font-medium text-slate-600 mb-1">Contract Term</label>
          <div className="grid grid-cols-2 gap-2">
            {['1yr', '3yr'].map((t) => (
              <button
                key={t}
                type="button"
                onClick={() => setTerm(t)}
                className={`py-2 rounded-lg text-xs font-medium border cursor-pointer ${
                  term === t
                    ? 'bg-slate-900 text-white border-slate-900'
                    : 'bg-white text-slate-700 border-slate-300 hover:bg-slate-50'
                }`}
              >
                {t === '1yr' ? '1-Year Commit' : '3-Year Commit'}
              </button>
            ))}
          </div>
        </div>

        <div className="space-y-2">
          <div className="flex justify-between text-xs">
            <span className="font-medium text-slate-700">Pre-booked Commitment</span>
            <span className="font-semibold text-slate-900">{commitVcpu} vCPUs</span>
          </div>
          <input
            type="range"
            min={0}
            max={maxSlider}
            value={commitVcpu}
            onChange={(e) => setCommitVcpu(Number(e.target.value))}
            className="w-full accent-slate-900"
          />
          <button
            type="button"
            onClick={() => {
              setCommitVcpu(Math.round(result.newsvendor_plan.commitment_mean_vcpu));
              setSpotVcpu(Math.round(result.spot_plan.spot_mean_vcpu || 0));
            }}
            className="text-xs text-emerald-700 hover:underline cursor-pointer"
          >
            Reset to AI Recommended C* ({result.newsvendor_plan.commitment_mean_vcpu} vCPUs)
          </button>
        </div>

        <div className="space-y-2">
          <div className="flex justify-between text-xs">
            <span className="font-medium text-slate-700">Spot Overflow Cap</span>
            <span className="font-semibold text-slate-900">{spotVcpu} vCPUs</span>
          </div>
          <input
            type="range"
            min={0}
            max={Math.max(50, Math.round(maxSlider * 0.6))}
            value={spotVcpu}
            onChange={(e) => setSpotVcpu(Number(e.target.value))}
            className="w-full accent-slate-900"
          />
        </div>
      </section>

      {/* Live Output Panel */}
      <section className="lg:col-span-7 bg-white rounded-xl border border-slate-200 p-5 shadow-xs space-y-5">
        <div className="flex items-center justify-between">
          <h2 className="text-base font-semibold text-slate-900">Live Cost Breakdown</h2>
          {loading && <span className="text-xs text-slate-400">Calculating...</span>}
        </div>

        {sim && (
          <>
            <div className="grid grid-cols-2 sm:grid-cols-3 gap-3">
              <div className="rounded-lg bg-slate-50 border border-slate-100 p-3">
                <div className="text-xs text-slate-500">Total Bill</div>
                <div className="text-xl font-semibold text-slate-900">${sim.total_cost.toFixed(2)}</div>
              </div>
              <div className="rounded-lg bg-emerald-50 border border-emerald-100 p-3">
                <div className="text-xs text-emerald-700">Saved vs On-Demand</div>
                <div className="text-xl font-semibold text-emerald-700">
                  {sim.savings_vs_ondemand_pct}% (${sim.savings_vs_ondemand_usd.toFixed(2)})
                </div>
              </div>
              <div className="rounded-lg bg-amber-50 border border-amber-100 p-3">
                <div className="text-xs text-amber-800">Idle Commit Waste</div>
                <div className="text-xl font-semibold text-amber-800">
                  {sim.waste_pct}% (${sim.waste_cost.toFixed(2)})
                </div>
              </div>
            </div>

            <div className="h-64 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={chartData} margin={{ top: 10, right: 20, left: 0, bottom: 5 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis dataKey="name" tick={{ fontSize: 12, fill: '#334155' }} />
                  <YAxis tick={{ fontSize: 11, fill: '#475569' }} unit="$" />
                  <Tooltip formatter={(val) => `$${Number(val).toFixed(2)}`} />
                  <Legend wrapperStyle={{ fontSize: 12 }} />
                  <Bar dataKey="Committed" stackId="a" fill="#0f172a" />
                  <Bar dataKey="Spot" stackId="a" fill="#059669" />
                  <Bar dataKey="OnDemand" stackId="a" fill="#94a3b8" />
                  <Bar dataKey="Penalty" stackId="a" fill="#f59e0b" />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </>
        )}
      </section>
    </div>
  );
}
