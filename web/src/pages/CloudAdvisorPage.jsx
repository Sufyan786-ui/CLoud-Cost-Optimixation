import { useRef, useState } from 'react';
import { Link } from 'react-router-dom';
import { Play, Upload } from 'lucide-react';
import { api } from '../api/client';
import ActionCard from '../components/ActionCard';
import { useOptimization } from '../context/OptimizationContext';

function parseCsvRows(csvText) {
  const lines = csvText.trim().split(/\r?\n/).filter(Boolean);
  if (lines.length < 2) throw new Error('Telemetry CSV must have a header and at least 1 row.');
  const headers = lines[0].split(',').map((h) => h.trim());
  return lines.slice(1).map((line) => {
    const vals = line.split(',').map((v) => v.trim());
    const obj = {};
    headers.forEach((h, i) => {
      const raw = vals[i] ?? '';
      const num = Number(raw);
      obj[h] = raw !== '' && !Number.isNaN(num) ? num : raw;
    });
    return obj;
  });
}

export default function CloudAdvisorPage() {
  const { config, result, setError } = useOptimization();
  const [rsSource, setRsSource] = useState('alibaba');
  const [rsInstance, setRsInstance] = useState('m5.xlarge');
  const [customRows, setCustomRows] = useState(null);
  const [customFileLabel, setCustomFileLabel] = useState(null);
  const [rsReport, setRsReport] = useState(null);
  const [rsLoading, setRsLoading] = useState(false);
  const fileRef = useRef(null);

  const runRightsizing = async (src = rsSource, sku = rsInstance, rows = customRows) => {
    setRsLoading(true);
    setError(null);
    try {
      const data = await api.analyzeRightsizing({
        source: src,
        provider: 'aws',
        instance_type: sku,
        target_headroom_pct: 70.0,
        underutilized_p95_cpu_pct: 45.0,
        max_resources: 25,
        telemetry_rows: src === 'custom' ? rows : null,
      });
      setRsReport(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setRsLoading(false);
    }
  };

  const handleFleetCsvUpload = async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    try {
      const text = await file.text();
      const rows = parseCsvRows(text);
      setCustomRows(rows);
      setCustomFileLabel(`${file.name} (${rows.length} rows)`);
      setRsSource('custom');
      await runRightsizing('custom', rsInstance, rows);
    } catch (err) {
      setError(err.message);
    }
  };

  const mc = result?.multicloud_report;

  return (
    <div className="space-y-8">
      {/* Multi-Cloud Comparison */}
      <section className="bg-white rounded-xl border border-slate-200 p-6 shadow-xs space-y-5">
        <div>
          <h2 className="text-lg font-semibold text-slate-900">
            Multi-Cloud Cost Comparison (AWS vs. Azure vs. GCP)
          </h2>
          <p className="text-sm text-slate-500 mt-0.5">
            Ranks equivalent instances by total optimized bill (Newsvendor commitment + Spot + On-Demand).
          </p>
        </div>

        {mc ? (
          <>
            <ActionCard card={mc.recommendation} />
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs border-collapse">
                <thead>
                  <tr className="border-b border-slate-200 text-slate-500">
                    <th className="py-2 pr-4 font-medium">Provider</th>
                    <th className="py-2 px-3 font-medium">Equivalent SKU</th>
                    <th className="py-2 px-3 font-medium">Specs</th>
                    <th className="py-2 px-3 font-medium">On-Demand</th>
                    <th className="py-2 px-3 font-medium">Optimized Total</th>
                    <th className="py-2 px-3 font-medium">Commit (vCPUs)</th>
                    <th className="py-2 px-3 font-medium">Spot Risk</th>
                    <th className="py-2 pl-3 font-medium">Savings %</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {mc.rankings.map((row, idx) => (
                    <tr
                      key={`${row.provider}-${row.instance_type}`}
                      className={idx === 0 ? 'bg-emerald-50/60 font-medium' : ''}
                    >
                      <td className="py-2.5 pr-4 uppercase text-slate-900">{row.provider}</td>
                      <td className="py-2.5 px-3 text-slate-800">{row.instance_type}</td>
                      <td className="py-2.5 px-3 text-slate-600">
                        {row.vcpu} vCPU / {row.memory_gb} GB
                      </td>
                      <td className="py-2.5 px-3 text-slate-500">${row.ondemand_baseline_usd.toFixed(2)}</td>
                      <td className="py-2.5 px-3 text-slate-900 font-semibold">
                        ${row.optimized_total_usd.toFixed(2)}
                      </td>
                      <td className="py-2.5 px-3 text-slate-700">{row.committed_vcpu}</td>
                      <td className="py-2.5 px-3 text-slate-700">
                        {(row.spot_interruption_rate * 100).toFixed(0)}%
                      </td>
                      <td className="py-2.5 pl-3 text-emerald-700">{row.savings_vs_ondemand_pct}%</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </>
        ) : (
          <div className="rounded-xl border border-dashed border-slate-300 p-6 text-center space-y-2.5">
            <div className="text-sm font-medium text-slate-800">
              No Workload Selected for Multi-Cloud Comparison
            </div>
            <p className="text-xs text-slate-500">
              Pick or upload a workload on Page 1 ({config.trace_name || 'none selected'}) and run Predict &amp; Optimize.
            </p>
            <Link
              to="/"
              className="inline-block px-4 py-2 rounded-lg bg-slate-900 text-white text-xs font-medium hover:bg-slate-800"
            >
              Go to 1. Optimize
            </Link>
          </div>
        )}
      </section>

      {/* Fleet Rightsizing */}
      <section className="bg-white rounded-xl border border-slate-200 p-6 shadow-xs space-y-5">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <h2 className="text-lg font-semibold text-slate-900">
              Pre-Commitment Fleet Rightsizing (&ldquo;Rightsize First, Commit Second&rdquo;)
            </h2>
            <p className="text-sm text-slate-500 mt-0.5">
              Upload a per-VM telemetry CSV or select a cluster dataset, then scan for oversized servers.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2.5 text-xs">
            <select
              value={rsSource}
              onChange={(e) => setRsSource(e.target.value)}
              className="rounded-lg border border-slate-300 px-3 py-2 bg-white"
            >
              <option value="alibaba">Alibaba Cluster (CPU + RAM)</option>
              <option value="azure">Azure VM Telemetry (CPU)</option>
              {customRows && <option value="custom">Uploaded: {customFileLabel}</option>}
            </select>

            <select
              value={rsInstance}
              onChange={(e) => setRsInstance(e.target.value)}
              className="rounded-lg border border-slate-300 px-3 py-2 bg-white"
            >
              <option value="m5.xlarge">Current Fleet: m5.xlarge</option>
              <option value="m5.2xlarge">Current Fleet: m5.2xlarge</option>
            </select>

            <input
              ref={fileRef}
              type="file"
              accept=".csv"
              onChange={handleFleetCsvUpload}
              className="hidden"
            />
            <button
              type="button"
              onClick={() => fileRef.current?.click()}
              className="inline-flex items-center gap-1.5 px-3 py-2 rounded-lg border border-slate-300 bg-white text-slate-700 hover:bg-slate-50 cursor-pointer"
            >
              <Upload className="h-3.5 w-3.5" />
              Upload Fleet CSV
            </button>

            <button
              type="button"
              onClick={() => runRightsizing()}
              disabled={rsLoading || (rsSource === 'custom' && !customRows)}
              className="inline-flex items-center gap-1.5 px-4 py-2 rounded-lg bg-slate-900 text-white font-medium hover:bg-slate-800 disabled:opacity-50 cursor-pointer"
            >
              <Play className="h-3.5 w-3.5" />
              {rsLoading ? 'Scanning...' : 'Scan Fleet'}
            </button>
          </div>
        </div>

        {!rsReport && !rsLoading && (
          <div className="rounded-xl border border-dashed border-slate-300 p-6 text-center text-xs text-slate-500">
            Select a telemetry dataset or upload{' '}
            <code className="text-slate-700">sample_rightsizing_fleet.csv</code>, then click{' '}
            <strong>Scan Fleet</strong> to inspect oversized VMs.
          </div>
        )}

        {rsReport && (
          <>
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-4 text-xs">
              <div className="rounded-lg bg-slate-50 border border-slate-100 p-4">
                <div className="text-slate-500">Resources Scanned</div>
                <div className="text-xl font-semibold text-slate-900 mt-1">
                  {rsReport.total_resources_analyzed}
                </div>
              </div>
              <div className="rounded-lg bg-slate-50 border border-slate-100 p-4">
                <div className="text-slate-500">Oversized Nodes</div>
                <div className="text-xl font-semibold text-amber-700 mt-1">
                  {rsReport.oversized_count}
                </div>
              </div>
              <div className="rounded-lg bg-emerald-50 border border-emerald-100 p-4">
                <div className="text-slate-500">Weekly Savings</div>
                <div className="text-xl font-semibold text-emerald-700 mt-1">
                  ${rsReport.total_weekly_savings_usd.toFixed(2)} ({rsReport.savings_pct}%)
                </div>
              </div>
              <div className="rounded-lg bg-slate-50 border border-slate-100 p-4">
                <div className="text-slate-500">Post-Rightsize Weekly</div>
                <div className="text-xl font-semibold text-slate-900 mt-1">
                  ${rsReport.recommended_weekly_od_cost_usd.toFixed(2)}
                </div>
              </div>
            </div>

            {rsReport.recommendations.length > 0 && (
              <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                {rsReport.recommendations.map((card, i) => (
                  <ActionCard key={i} card={card} />
                ))}
              </div>
            )}

            <div className="overflow-x-auto max-h-72 overflow-y-auto border border-slate-100 rounded-lg">
              <table className="w-full text-left text-xs border-collapse">
                <thead className="bg-slate-50 sticky top-0 text-slate-500">
                  <tr>
                    <th className="py-2 px-3 font-medium">Resource ID</th>
                    <th className="py-2 px-3 font-medium">P95 CPU</th>
                    <th className="py-2 px-3 font-medium">P95 RAM</th>
                    <th className="py-2 px-3 font-medium">Recommendation</th>
                    <th className="py-2 px-3 font-medium">Weekly Savings</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {rsReport.items.slice(0, 20).map((item) => (
                    <tr key={item.resource_id}>
                      <td className="py-2 px-3 font-mono text-slate-700">
                        {item.resource_id.slice(0, 14)}
                      </td>
                      <td className="py-2 px-3 text-slate-700">{item.p95_cpu_pct}%</td>
                      <td className="py-2 px-3 text-slate-700">
                        {item.p95_mem_pct !== null ? `${item.p95_mem_pct}%` : '—'}
                      </td>
                      <td className="py-2 px-3 text-slate-900">{item.action}</td>
                      <td className="py-2 px-3 text-emerald-700 font-medium">
                        {item.weekly_savings_usd > 0 ? `$${item.weekly_savings_usd.toFixed(2)}` : '—'}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </>
        )}
      </section>
    </div>
  );
}
