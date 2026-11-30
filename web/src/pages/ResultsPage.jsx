import { Link } from 'react-router-dom';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { useOptimization } from '../context/OptimizationContext';

export default function ResultsPage() {
  const { result, loading } = useOptimization();

  if (loading && !result) {
    return <div className="text-sm text-slate-500">Loading cost benchmark results...</div>;
  }

  if (!result) {
    return (
      <div className="bg-white rounded-xl border border-dashed border-slate-300 p-8 text-center space-y-3">
        <div className="text-base font-semibold text-slate-900">No Cost Results Yet</div>
        <p className="text-sm text-slate-500">
          Add or select a workload on Page 1 and run Predict &amp; Optimize to view the policy benchmark.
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

  const lp = result.portfolio_lp_plan;

  return (
    <div className="space-y-8">
      {/* Header Summary */}
      <section className="bg-white rounded-xl border border-slate-200 p-6 shadow-xs">
        <div className="mb-5">
          <h2 className="text-lg font-semibold text-slate-900">
            Policy Cost Benchmark (168-Hour Billing Replay)
          </h2>
          <p className="text-sm text-slate-500 mt-0.5">
            Side-by-side comparison for <strong>{result.trace_name}</strong> on{' '}
            <strong>
              {result.instance.provider.toUpperCase()} {result.instance.instance_type}
            </strong>{' '}
            using <strong>{result.model_type.toUpperCase()}</strong> forecasts.
          </p>
        </div>

        <div className="h-72 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart
              data={result.policy_comparison}
              margin={{ top: 10, right: 20, left: 10, bottom: 25 }}
            >
              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
              <XAxis
                dataKey="policy"
                tick={{ fontSize: 11, fill: '#475569' }}
                interval={0}
                angle={-8}
                textAnchor="end"
                height={55}
              />
              <YAxis tick={{ fontSize: 11, fill: '#475569' }} unit="$" />
              <Tooltip formatter={(v) => [`$${Number(v).toFixed(2)}`, 'Total Weekly Cost']} />
              <Bar dataKey="total_cost_usd" radius={[6, 6, 0, 0]}>
                {result.policy_comparison.map((entry) => {
                  const isOurs = entry.policy.includes('Newsvendor');
                  const isCurrent = entry.policy === 'Your Current Setup';
                  const isOracle = entry.policy.includes('Oracle');
                  const fill = isOurs ? '#059669' : isCurrent ? '#d97706' : isOracle ? '#475569' : '#94a3b8';
                  return <Cell key={entry.policy} fill={fill} />;
                })}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
      </section>

      {/* Full Table */}
      <section className="bg-white rounded-xl border border-slate-200 p-6 shadow-xs">
        <h3 className="text-base font-semibold text-slate-900 mb-4">
          Exact Dollar Breakdown by Buying Policy
        </h3>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs border-collapse">
            <thead>
              <tr className="border-b border-slate-200 text-slate-500">
                <th className="py-2.5 pr-4 font-medium">Policy</th>
                <th className="py-2.5 px-3 font-medium">Commit (vCPUs)</th>
                <th className="py-2.5 px-3 font-medium">Spot (vCPUs)</th>
                <th className="py-2.5 px-3 font-medium">Committed ($)</th>
                <th className="py-2.5 px-3 font-medium">On-Demand ($)</th>
                <th className="py-2.5 px-3 font-medium">Total Bill ($)</th>
                <th className="py-2.5 px-3 font-medium">Waste %</th>
                <th className="py-2.5 px-3 font-medium">vs On-Demand</th>
                <th className="py-2.5 px-3 font-medium">vs 30d Lookback</th>
                <th className="py-2.5 pl-3 font-medium">Oracle Regret</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {result.policy_comparison.map((row) => {
                const highlight = row.policy.includes('Newsvendor');
                const isCurrent = row.policy === 'Your Current Setup';
                return (
                  <tr
                    key={row.policy}
                    className={
                      highlight
                        ? 'bg-emerald-50/70 font-medium'
                        : isCurrent
                        ? 'bg-amber-50/70 font-medium'
                        : ''
                    }
                  >
                    <td className="py-3 pr-4 text-slate-900">{row.policy}</td>
                    <td className="py-3 px-3 text-slate-700">{row.commit_mean_vcpu}</td>
                    <td className="py-3 px-3 text-slate-700">{row.spot_mean_vcpu}</td>
                    <td className="py-3 px-3 text-slate-700">${row.committed_cost_usd.toFixed(2)}</td>
                    <td className="py-3 px-3 text-slate-700">${row.ondemand_cost_usd.toFixed(2)}</td>
                    <td className="py-3 px-3 text-slate-900 font-semibold">${row.total_cost_usd.toFixed(2)}</td>
                    <td className="py-3 px-3 text-slate-700">{row.waste_pct}%</td>
                    <td className="py-3 px-3 text-emerald-700">{row.savings_vs_od_pct}%</td>
                    <td className="py-3 px-3 text-slate-700">{row.savings_vs_lookback_pct}%</td>
                    <td className="py-3 pl-3 text-slate-700">{row.regret_vs_oracle_pct}%</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>

      {/* Multi-Tier LP Portfolio Summary */}
      {lp && (
        <section className="bg-white rounded-xl border border-slate-200 p-6 shadow-xs">
          <h3 className="text-base font-semibold text-slate-900 mb-1">
            Multi-Tier Portfolio LP Mix (3-Year + 1-Year + Spot)
          </h3>
          <p className="text-xs text-slate-500 mb-4">
            Optimal layered capacity blend computed via stochastic Linear Programming.
          </p>
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-4 text-sm">
            <div className="rounded-lg bg-slate-50 border border-slate-100 p-4">
              <div className="text-xs text-slate-500">3-Year Base Lock-in</div>
              <div className="text-xl font-semibold text-slate-900 mt-1">{lp.tier_3yr_vcpu} vCPUs</div>
            </div>
            <div className="rounded-lg bg-slate-50 border border-slate-100 p-4">
              <div className="text-xs text-slate-500">1-Year Flexible Layer</div>
              <div className="text-xl font-semibold text-slate-900 mt-1">{lp.tier_1yr_vcpu} vCPUs</div>
            </div>
            <div className="rounded-lg bg-emerald-50 border border-emerald-100 p-4">
              <div className="text-xs text-emerald-700">Expected Blended Weekly Cost</div>
              <div className="text-xl font-semibold text-emerald-800 mt-1">
                ${lp.expected_cost_usd.toFixed(2)}
              </div>
            </div>
          </div>
        </section>
      )}
    </div>
  );
}
