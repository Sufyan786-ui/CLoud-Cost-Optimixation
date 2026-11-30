import { NavLink } from 'react-router-dom';
import {
  BarChart3,
  Cloud,
  LineChart,
  PieChart,
  RefreshCw,
  Sliders,
} from 'lucide-react';
import { useOptimization } from '../context/OptimizationContext';

const NAV_ITEMS = [
  { to: '/', label: '1. Optimize', icon: BarChart3 },
  { to: '/forecast', label: '2. Forecast & Explain', icon: LineChart },
  { to: '/results', label: '3. Cost Results', icon: PieChart },
  { to: '/what-if', label: '4. What-If', icon: Sliders },
  { to: '/cloud-advisor', label: '5. Rightsizing & Clouds', icon: Cloud },
];

export default function Layout({ children }) {
  const { apiOnline, refreshingPrices, refreshLivePrices, error } = useOptimization();

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900 flex flex-col">
      <header className="bg-white border-b border-slate-200 sticky top-0 z-20">
        <div className="max-w-6xl mx-auto px-4 sm:px-8 h-16 flex items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <div className="h-9 w-9 rounded-lg bg-slate-900 text-white flex items-center justify-center font-semibold text-sm">
              CC
            </div>
            <div>
              <h1 className="text-base font-semibold text-slate-900 leading-tight">
                CloudCost AI
              </h1>
              <p className="text-xs text-slate-500">
                Uncertainty-Aware Cloud Cost Optimizer
              </p>
            </div>
          </div>

          <div className="flex items-center gap-3">
            <span
              className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs font-medium ${
                apiOnline
                  ? 'bg-emerald-50 text-emerald-700 border border-emerald-200'
                  : 'bg-rose-50 text-rose-700 border border-rose-200'
              }`}
            >
              <span
                className={`h-1.5 w-1.5 rounded-full ${
                  apiOnline ? 'bg-emerald-500' : 'bg-rose-500'
                }`}
              />
              {apiOnline ? 'API Connected' : 'API Offline'}
            </span>

            <button
              type="button"
              onClick={refreshLivePrices}
              disabled={refreshingPrices || !apiOnline}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-lg border border-slate-200 bg-white text-slate-700 hover:bg-slate-50 disabled:opacity-50 cursor-pointer"
            >
              <RefreshCw className={`h-3.5 w-3.5 ${refreshingPrices ? 'animate-spin' : ''}`} />
              {refreshingPrices ? 'Syncing Prices...' : 'Refresh Live Prices'}
            </button>
          </div>
        </div>

        <nav className="max-w-6xl mx-auto px-4 sm:px-8 flex gap-2 overflow-x-auto border-t border-slate-100">
          {NAV_ITEMS.map(({ to, label, icon: Icon }) => (
            <NavLink
              key={to}
              to={to}
              end={to === '/'}
              className={({ isActive }) =>
                `inline-flex items-center gap-2 px-4 py-3 text-sm font-medium border-b-2 whitespace-nowrap transition-colors ${
                  isActive
                    ? 'border-slate-900 text-slate-900'
                    : 'border-transparent text-slate-500 hover:text-slate-800 hover:border-slate-300'
                }`
              }
            >
              <Icon className="h-4 w-4" />
              {label}
            </NavLink>
          ))}
        </nav>
      </header>

      <main className="flex-1 max-w-6xl w-full mx-auto px-4 sm:px-8 py-8">
        {error && (
          <div className="mb-6 rounded-xl border border-rose-200 bg-rose-50 px-5 py-3.5 text-sm text-rose-800">
            {error}
          </div>
        )}
        {children}
      </main>
    </div>
  );
}
