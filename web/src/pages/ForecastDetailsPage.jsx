import { useMemo, useState } from 'react';
import { Link } from 'react-router-dom';
import { ArrowLeft } from 'lucide-react';
import { useOptimization } from '../context/OptimizationContext';

export default function ForecastDetailsPage() {
  const { result } = useOptimization();
  const [selectedDay, setSelectedDay] = useState('0'); // '0' = Next 24h (Day 1), 'all' = All 168h

  const { dailyAverages, hourlyProfile24, overallMean, totalDays } = useMemo(() => {
    const pts = result?.forecast_points || [];
    if (!pts.length) {
      return { dailyAverages: [], hourlyProfile24: [], overallMean: 0, totalDays: 0 };
    }

    const days = [];
    for (let i = 0; i < pts.length; i += 24) {
      const slice = pts.slice(i, i + 24);
      const dayIdx = Math.floor(i / 24) + 1;
      const dateLabel = String(slice[0].timestamp).slice(0, 10);
      const n = slice.length;
      const avgActual = slice.reduce((acc, p) => acc + p.actual_demand, 0) / n;
      const avgP10 = slice.reduce((acc, p) => acc + p.p10, 0) / n;
      const avgP50 = slice.reduce((acc, p) => acc + p.p50, 0) / n;
      const avgP90 = slice.reduce((acc, p) => acc + p.p90, 0) / n;
      const minActual = Math.min(...slice.map((p) => p.actual_demand));
      const maxActual = Math.max(...slice.map((p) => p.actual_demand));

      days.push({
        dayIdx,
        dateLabel,
        hours: n,
        avgActual,
        avgP10,
        avgP50,
        avgP90,
        minActual,
        maxActual,
      });
    }

    // Average usage by hour of day (0..23) across all forecasted days
    const byHour = Array.from({ length: 24 }, (_, hr) => ({
      hourOfDay: `${String(hr).padStart(2, '0')}:00`,
      actuals: [],
      p50s: [],
    }));
    pts.forEach((pt, idx) => {
      const hr = idx % 24;
      byHour[hr].actuals.push(pt.actual_demand);
      byHour[hr].p50s.push(pt.p50);
    });
    const profile24 = byHour.map((b) => ({
      hourOfDay: b.hourOfDay,
      meanActual: b.actuals.reduce((a, v) => a + v, 0) / b.actuals.length,
      meanP50: b.p50s.reduce((a, v) => a + v, 0) / b.p50s.length,
    }));

    const meanAll = pts.reduce((acc, p) => acc + p.actual_demand, 0) / pts.length;
    return {
      dailyAverages: days,
      hourlyProfile24: profile24,
      overallMean: meanAll,
      totalDays: days.length,
    };
  }, [result]);

  if (!result) {
    return (
      <div className="bg-white rounded-xl border border-dashed border-slate-300 p-8 text-center space-y-3">
        <div className="text-base font-semibold text-slate-900">No Predictions Available Yet</div>
        <p className="text-sm text-slate-500">
          Add or select a workload on Page 1 first to inspect full 24-hour predictions and daily averages.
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

  const pts = result.forecast_points;
  const cStar = result.newsvendor_plan.commitment_mean_vcpu;

  const visibleRows =
    selectedDay === 'all'
      ? pts
      : pts.slice(Number(selectedDay) * 24, Number(selectedDay) * 24 + 24);

  return (
    <div className="space-y-8">
      {/* Header & Back Link */}
      <section className="bg-white rounded-xl border border-slate-200 p-6 shadow-xs flex flex-wrap items-center justify-between gap-4">
        <div>
          <Link
            to="/forecast"
            className="inline-flex items-center gap-1.5 text-xs font-medium text-slate-600 hover:text-slate-900 mb-2"
          >
            <ArrowLeft className="h-3.5 w-3.5" />
            Back to Forecast &amp; Explain
          </Link>
          <h2 className="text-lg font-semibold text-slate-900">
            Full 24-Hour Predictions &amp; Daily Average Usage
          </h2>
          <p className="text-sm text-slate-500 mt-0.5">
            Detailed hour-by-hour demand predictions (p10, p50, p90) and daily mean resource usage for{' '}
            <strong>{result.trace_name}</strong>.
          </p>
        </div>

        <div className="rounded-lg bg-slate-50 border border-slate-200 px-4 py-3 text-right">
          <div className="text-xs text-slate-500">Overall Daily Mean Usage</div>
          <div className="text-xl font-semibold text-slate-900">
            {overallMean.toFixed(2)} <span className="text-xs font-normal text-slate-500">vCPUs / hr</span>
          </div>
          <div className="text-xs text-emerald-700 font-medium">
            Commit C*: {cStar} vCPUs
          </div>
        </div>
      </section>

      {/* Section 1: Mean / Average Usage Per Day */}
      <section className="bg-white rounded-xl border border-slate-200 p-6 shadow-xs space-y-4">
        <div>
          <h3 className="text-base font-semibold text-slate-900">
            Average Resource Usage Per Day ({totalDays}-Day Forecast Window)
          </h3>
          <p className="text-xs text-slate-500 mt-0.5">
            Daily mean vCPU usage alongside predicted p10, p50, p90 averages and daily min/peak range.
          </p>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs border-collapse">
            <thead>
              <tr className="border-b border-slate-200 text-slate-500">
                <th className="py-2.5 pr-4 font-medium">Day</th>
                <th className="py-2.5 px-3 font-medium">Date</th>
                <th className="py-2.5 px-3 font-medium">Mean Actual Usage</th>
                <th className="py-2.5 px-3 font-medium">Mean Predicted (p50)</th>
                <th className="py-2.5 px-3 font-medium">Predicted Band (p10 - p90)</th>
                <th className="py-2.5 pl-3 font-medium">Min / Peak Hour</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {dailyAverages.map((d) => (
                <tr key={d.dayIdx} className="hover:bg-slate-50/70">
                  <td className="py-2.5 pr-4 font-medium text-slate-900">Day {d.dayIdx}</td>
                  <td className="py-2.5 px-3 text-slate-600">{d.dateLabel}</td>
                  <td className="py-2.5 px-3 font-semibold text-slate-900">
                    {d.avgActual.toFixed(2)} vCPUs
                  </td>
                  <td className="py-2.5 px-3 text-slate-800">{d.avgP50.toFixed(2)} vCPUs</td>
                  <td className="py-2.5 px-3 text-slate-600">
                    {d.avgP10.toFixed(1)} – {d.avgP90.toFixed(1)} vCPUs
                  </td>
                  <td className="py-2.5 pl-3 text-slate-600">
                    {d.minActual.toFixed(1)} – {d.maxActual.toFixed(1)} vCPUs
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {/* Section 2: Full 24-Hour Hourly Predictions */}
      <section className="bg-white rounded-xl border border-slate-200 p-6 shadow-xs space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h3 className="text-base font-semibold text-slate-900">
              Hourly Predictions Table ({selectedDay === 'all' ? `All ${pts.length} Hours` : `Day ${Number(selectedDay) + 1} — 24 Hours`})
            </h3>
            <p className="text-xs text-slate-500 mt-0.5">
              Inspect every hour&apos;s p10, p50, p90 prediction vs. actual demand and your {cStar} vCPU commitment.
            </p>
          </div>

          <select
            value={selectedDay}
            onChange={(e) => setSelectedDay(e.target.value)}
            className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs font-medium text-slate-800"
          >
            {dailyAverages.map((d, idx) => (
              <option key={d.dayIdx} value={String(idx)}>
                Day {d.dayIdx} ({d.dateLabel}) — 24 Hours
              </option>
            ))}
            <option value="all">All {pts.length} Hours</option>
          </select>
        </div>

        <div className="overflow-x-auto max-h-96 overflow-y-auto border border-slate-100 rounded-lg">
          <table className="w-full text-left text-xs border-collapse">
            <thead className="bg-slate-50 sticky top-0 text-slate-500">
              <tr>
                <th className="py-2.5 px-3 font-medium">Timestamp</th>
                <th className="py-2.5 px-3 font-medium">Horizon Step</th>
                <th className="py-2.5 px-3 font-medium">Low (p10)</th>
                <th className="py-2.5 px-3 font-medium">Predicted (p50)</th>
                <th className="py-2.5 px-3 font-medium">High (p90)</th>
                <th className="py-2.5 px-3 font-medium">Actual Demand</th>
                <th className="py-2.5 px-3 font-medium">vs. Commit ({cStar})</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {visibleRows.map((row, idx) => {
                const isOverflow = row.actual_demand > cStar;
                return (
                  <tr key={`${row.timestamp}-${idx}`} className="hover:bg-slate-50/70">
                    <td className="py-2 px-3 font-mono text-slate-700">{row.timestamp}</td>
                    <td className="py-2 px-3 text-slate-600">+{row.horizon_step}h</td>
                    <td className="py-2 px-3 text-slate-600">{row.p10.toFixed(2)}</td>
                    <td className="py-2 px-3 font-medium text-slate-900">{row.p50.toFixed(2)}</td>
                    <td className="py-2 px-3 text-slate-600">{row.p90.toFixed(2)}</td>
                    <td className="py-2 px-3 font-semibold text-blue-700">
                      {row.actual_demand.toFixed(2)}
                    </td>
                    <td className="py-2 px-3">
                      <span
                        className={`inline-block px-2 py-0.5 rounded-full text-[11px] font-medium ${
                          isOverflow
                            ? 'bg-amber-50 text-amber-800'
                            : 'bg-emerald-50 text-emerald-700'
                        }`}
                      >
                        {isOverflow
                          ? `+${(row.actual_demand - cStar).toFixed(1)} overflow`
                          : 'Covered'}
                      </span>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>

      {/* Section 3: Average Usage by Hour of Day (00:00 - 23:00) */}
      <section className="bg-white rounded-xl border border-slate-200 p-6 shadow-xs space-y-4">
        <div>
          <h3 className="text-base font-semibold text-slate-900">
            Average Usage by Hour of Day (24-Hour Daily Pattern)
          </h3>
          <p className="text-xs text-slate-500 mt-0.5">
            Mean resource usage for each hour of the day averaged across the {totalDays}-day forecast window.
          </p>
        </div>

        <div className="grid grid-cols-3 sm:grid-cols-6 md:grid-cols-8 gap-2.5 text-xs">
          {hourlyProfile24.map((h) => (
            <div
              key={h.hourOfDay}
              className="rounded-lg border border-slate-200 bg-slate-50/70 p-2.5 text-center"
            >
              <div className="font-mono text-slate-500">{h.hourOfDay}</div>
              <div className="font-semibold text-slate-900 mt-1">{h.meanActual.toFixed(1)}</div>
              <div className="text-[11px] text-slate-500">p50: {h.meanP50.toFixed(1)}</div>
            </div>
          ))}
        </div>
      </section>
    </div>
  );
}
