import { Link } from 'react-router-dom';
import { ArrowRight, Play } from 'lucide-react';
import {
  Area,
  Bar,
  BarChart,
  CartesianGrid,
  ComposedChart,
  Line,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { useOptimization } from '../context/OptimizationContext';

export default function ForecastPage() {
  const { config, setConfig, result, loading, runOptimize } = useOptimization();

  if (loading && !result) {
    return <div className="text-sm text-slate-500">Loading demand predictions...</div>;
  }

  if (!result) {
    return (
      <div className="bg-white rounded-xl border border-dashed border-slate-300 p-8 text-center space-y-3">
        <div className="text-base font-semibold text-slate-900">No Forecast Generated Yet</div>
        <p className="text-sm text-slate-500">
          Add or choose a workload on Page 1 first, then come here to inspect predictions and SHAP drivers.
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

  const fanData = result.forecast_points.map((pt, idx) => ({
    ...pt,
    hour: idx + 1,
    band: [pt.p10, pt.p90],
  }));

  const cStar = result.newsvendor_plan.commitment_mean_vcpu;
  const fractilePct = (result.newsvendor_plan.critical_fractile * 100).toFixed(1);
  const metrics = result.forecast_metrics;
  const explanation = result.explanation;
  const pts = result.forecast_points;
  const dailyMeanActual = pts.length
    ? pts.reduce((acc, p) => acc + p.actual_demand, 0) / pts.length
    : 0;
  const dailyMeanPred = pts.length
    ? pts.reduce((acc, p) => acc + p.p50, 0) / pts.length
    : 0;

  const handleModelSwitch = async (modelType) => {
    const nextCfg = { ...config, model_type: modelType };
    setConfig(nextCfg);
    await runOptimize(nextCfg);
  };

  return (
    <div className="space-y-8">
      {/* Prediction Controls Bar */}
      <section className="bg-white rounded-xl border border-slate-200 p-6 shadow-xs flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="text-lg font-semibold text-slate-900">
            Demand Forecasting & Uncertainty Explanation
          </h2>
          <p className="text-sm text-slate-500 mt-0.5">
            Forecasting next 168 hours for <strong>{result.trace_name}</strong> — compare ML (LightGBM) vs. DL (PyTorch LSTM).
          </p>
        </div>

        <div className="flex items-center gap-2.5">
          <div className="inline-flex rounded-lg border border-slate-300 bg-slate-50 p-1 text-xs font-medium">
            <button
              type="button"
              onClick={() => handleModelSwitch('lgbm')}
              disabled={loading}
              className={`px-3 py-1.5 rounded-md cursor-pointer ${
                config.model_type === 'lgbm'
                  ? 'bg-slate-900 text-white'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              ML: LightGBM + SHAP
            </button>
            <button
              type="button"
              onClick={() => handleModelSwitch('lstm')}
              disabled={loading}
              className={`px-3 py-1.5 rounded-md cursor-pointer ${
                config.model_type === 'lstm'
                  ? 'bg-slate-900 text-white'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              DL: PyTorch LSTM
            </button>
          </div>

          <button
            type="button"
            onClick={() => runOptimize()}
            disabled={loading}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg bg-slate-900 text-white text-xs font-medium hover:bg-slate-800 disabled:opacity-50 cursor-pointer"
          >
            <Play className="h-3.5 w-3.5" />
            {loading ? 'Predicting...' : 'Re-Run Forecast'}
          </button>
        </div>
      </section>

      {/* Metrics Header */}
      <section className="grid grid-cols-2 sm:grid-cols-5 gap-4">
        <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-xs">
          <div className="text-xs text-slate-500">Active Predictor</div>
          <div className="text-xl font-semibold text-slate-900 mt-1 uppercase">
            {result.model_type === 'lgbm' ? 'LightGBM' : 'PyTorch LSTM'}
          </div>
          <div className="text-xs text-slate-500 mt-1">168h rolling horizon</div>
        </div>
        <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-xs">
          <div className="text-xs text-slate-500">Daily Mean Usage</div>
          <div className="text-xl font-semibold text-slate-900 mt-1">
            {dailyMeanActual.toFixed(1)} <span className="text-xs font-normal text-slate-500">vCPUs</span>
          </div>
          <div className="text-xs text-slate-500 mt-1">
            Pred mean: {dailyMeanPred.toFixed(1)} vCPUs/hr
          </div>
        </div>
        <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-xs">
          <div className="text-xs text-slate-500">Median Error (WAPE)</div>
          <div className="text-xl font-semibold text-slate-900 mt-1">
            {((metrics.median_wape || 0) * 100).toFixed(1)}%
          </div>
          <div className="text-xs text-slate-500 mt-1">
            MAE: {(metrics.median_mae || 0).toFixed(2)} vCPUs
          </div>
        </div>
        <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-xs">
          <div className="text-xs text-slate-500">Interval Coverage (p10-p90)</div>
          <div className="text-xl font-semibold text-slate-900 mt-1">
            {((metrics.picp_coverage || 0) * 100).toFixed(1)}%
          </div>
          <div className="text-xs text-slate-500 mt-1">Ideal calibration: 80%</div>
        </div>
        <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-xs">
          <div className="text-xs text-slate-500">Probabilistic CRPS</div>
          <div className="text-xl font-semibold text-slate-900 mt-1">
            {(metrics.crps || 0).toFixed(2)}
          </div>
          <div className="text-xs text-slate-500 mt-1">Measures distribution sharpness</div>
        </div>
      </section>

      {/* Fan Chart + How It Works Box */}
      <section className="bg-white rounded-xl border border-slate-200 p-6 shadow-xs space-y-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h3 className="text-base font-semibold text-slate-900">
              Predicted Demand Uncertainty Fan (p10 - p90) vs. Chosen Commitment C*
            </h3>
            <p className="text-xs text-slate-500 mt-0.5">
              Blue = actual demand · Black = predicted median (p50) · Gray band = p10-p90 uncertainty · Green line = optimal commitment ({cStar} vCPUs).
            </p>
          </div>
          <Link
            to="/forecast/details"
            className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg border border-slate-300 bg-slate-50 text-xs font-medium text-slate-800 hover:bg-slate-100 hover:border-slate-400"
          >
            View Full 24h Predictions &amp; Daily Averages
            <ArrowRight className="h-3.5 w-3.5" />
          </Link>
        </div>

        <div className="h-80 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <ComposedChart data={fanData} margin={{ top: 10, right: 20, left: 0, bottom: 10 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
              <XAxis dataKey="hour" tick={{ fontSize: 11, fill: '#475569' }} unit="h" />
              <YAxis tick={{ fontSize: 11, fill: '#475569' }} />
              <Tooltip />
              <Area
                type="monotone"
                dataKey="band"
                fill="#cbd5e1"
                stroke="none"
                fillOpacity={0.45}
                name="p10-p90 Uncertainty Band"
              />
              <Line
                type="monotone"
                dataKey="p50"
                stroke="#0f172a"
                strokeWidth={2}
                dot={false}
                name="Predicted Median (p50)"
              />
              <Line
                type="monotone"
                dataKey="actual_demand"
                stroke="#2563eb"
                strokeWidth={1.75}
                dot={false}
                name="Actual Demand"
              />
              <ReferenceLine
                y={cStar}
                stroke="#059669"
                strokeDasharray="6 4"
                strokeWidth={2}
                label={{
                  value: `Commit C* = ${cStar}`,
                  position: 'insideTopRight',
                  fill: '#059669',
                  fontSize: 11,
                }}
              />
            </ComposedChart>
          </ResponsiveContainer>
        </div>

        <div className="rounded-lg bg-emerald-50/70 border border-emerald-200 p-4 text-xs text-slate-700 leading-relaxed">
          <strong className="text-emerald-900">How this forecast becomes your commitment ({cStar} vCPUs):</strong>{' '}
          Instead of committing at the average or median (p50), the Newsvendor optimizer checks your provider discount ratio{' '}
          (<code>1 - r/o = {fractilePct}%</code>) and picks the <strong>p{fractilePct}</strong> level from this predicted distribution.
          That prevents paying for unused capacity during quiet night hours while covering steady baseline traffic.
        </div>
      </section>

      {/* SHAP Explainability */}
      <section className="bg-white rounded-xl border border-slate-200 p-6 shadow-xs space-y-4">
        <div>
          <h3 className="text-base font-semibold text-slate-900">
            Why the AI Predicted This Demand (TreeSHAP Feature Drivers)
          </h3>
          <p className="text-xs text-slate-500 mt-0.5">
            Breaks down how much recent trend, daily cycles, and volatility influenced the forecast.
          </p>
        </div>

        {explanation ? (
          <>
            <div className="rounded-lg bg-slate-50 border border-slate-200 p-4 text-sm text-slate-800">
              {explanation.narrative}
            </div>
            <div className="h-64 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  layout="vertical"
                  data={explanation.grouped_drivers}
                  margin={{ top: 5, right: 25, left: 155, bottom: 5 }}
                >
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis type="number" tick={{ fontSize: 11, fill: '#475569' }} />
                  <YAxis
                    type="category"
                    dataKey="category"
                    tick={{ fontSize: 11, fill: '#334155' }}
                    width={150}
                  />
                  <Tooltip formatter={(v) => [`${Number(v).toFixed(3)} vCPUs`, 'Mean |SHAP| Impact']} />
                  <Bar dataKey="mean_abs_shap" fill="#334155" radius={[0, 4, 4, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </>
        ) : (
          <div className="rounded-lg bg-amber-50 border border-amber-200 p-4 text-xs text-amber-800">
            TreeSHAP driver explanations are available when <strong>ML: LightGBM + SHAP</strong> is selected above.
          </div>
        )}
      </section>
    </div>
  );
}
