import { ArrowRight } from 'lucide-react';

const CATEGORY_BADGES = {
  commitment: { label: 'Commitment Sizing', style: 'bg-blue-50 text-blue-700 border-blue-200' },
  spot: { label: 'Spot Strategy', style: 'bg-amber-50 text-amber-700 border-amber-200' },
  rightsizing: { label: 'Rightsizing', style: 'bg-emerald-50 text-emerald-700 border-emerald-200' },
  multi_cloud: { label: 'Multi-Cloud', style: 'bg-violet-50 text-violet-700 border-violet-200' },
};

const RISK_STYLES = {
  low: 'text-emerald-700 bg-emerald-50',
  medium: 'text-amber-700 bg-amber-50',
  high: 'text-rose-700 bg-rose-50',
};

export default function ActionCard({ card }) {
  const badge = CATEGORY_BADGES[card.category] || {
    label: card.category,
    style: 'bg-slate-100 text-slate-700 border-slate-200',
  };

  return (
    <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-xs flex flex-col justify-between gap-4">
      <div>
        <div className="flex items-center justify-between gap-2 mb-2.5">
          <span className={`text-xs font-medium px-2.5 py-0.5 rounded-full border ${badge.style}`}>
            {badge.label}
          </span>
          <span
            className={`text-xs font-medium px-2 py-0.5 rounded-md capitalize ${
              RISK_STYLES[card.risk_level] || 'bg-slate-100 text-slate-700'
            }`}
          >
            {card.risk_level} risk
          </span>
        </div>

        <h3 className="text-sm font-semibold text-slate-900 leading-snug mb-3">
          {card.headline}
        </h3>

        <div className="rounded-lg bg-slate-50 border border-slate-100 p-3 space-y-1.5 text-xs mb-3">
          <div className="text-slate-500">
            <span className="font-medium text-slate-600">Current:</span> {card.current_choice}
          </div>
          <div className="flex items-start gap-1.5 text-slate-900 font-medium">
            <ArrowRight className="h-3.5 w-3.5 text-emerald-600 mt-0.5 shrink-0" />
            <span>
              <span className="text-emerald-700">Take instead:</span> {card.recommended_choice}
            </span>
          </div>
        </div>

        <p className="text-xs text-slate-600 leading-relaxed">{card.reason}</p>
      </div>

      <div className="pt-3 border-t border-slate-100 flex items-center justify-between text-xs">
        <span className="text-slate-500">Estimated weekly impact</span>
        <span className="text-sm font-semibold text-emerald-700">
          {card.estimated_savings_usd > 0
            ? `Save ~$${card.estimated_savings_usd.toFixed(2)}/wk`
            : 'Risk Guardrail'}
        </span>
      </div>
    </div>
  );
}
