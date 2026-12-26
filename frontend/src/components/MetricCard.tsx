import type { LucideIcon } from "lucide-react";

export function MetricCard({ label, value, footnote, icon: Icon, tone = "blue" }: { label: string; value: string; footnote: string; icon: LucideIcon; tone?: "blue" | "green" | "red" | "amber" }) {
  return <article className="metric-card"><div className={`metric-icon tone-${tone}`}><Icon size={19} /></div><div className="metric-label">{label}</div><div className="metric-value">{value}</div><div className="metric-footnote">{footnote}</div></article>;
}
