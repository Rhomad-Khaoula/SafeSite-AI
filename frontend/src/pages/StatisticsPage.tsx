import { useEffect, useState } from "react";
import { AlertTriangle, ClipboardList, ShieldCheck, Users } from "lucide-react";
import { Cell, CartesianGrid, Line, LineChart, Pie, PieChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { MetricCard } from "../components/MetricCard";
import { PageHeading } from "../components/PageHeading";
import { api } from "../services/api";
import type { DashboardSummary } from "../types";

export function StatisticsPage() {
  const [data, setData] = useState<DashboardSummary | null>(null);
  const [error, setError] = useState("");
  useEffect(() => { api.dashboard().then(setData).catch((cause) => setError(cause.message)); }, []);
  const checks = data ? [
    { name: "Associations confirmées", value: data.verified_people, color: "#1a9b72" },
    { name: "À vérifier", value: data.people_to_check, color: "#e5a13b" },
  ] : [];
  return <><PageHeading eyebrow="SUIVI OPÉRATIONNEL" title="Statistiques" description="Synthèse des analyses et des vérifications EPI enregistrées dans PostgreSQL." />
    {error && <div className="inline-error">{error}</div>}
    {!data ? <div className="route-loading">Chargement…</div> : <>
      <div className="metric-grid">
        <MetricCard label="Analyses enregistrées" value={String(data.analysis_count)} footnote="Analyses conservées dans PostgreSQL" icon={ClipboardList} />
        <MetricCard label="Personnes suivies" value={String(data.observed_people)} footnote="Valeur cumulée depuis les analyses" icon={Users} tone="green" />
        <MetricCard label="Conformes" value={String(data.verified_people)} footnote="Association casque et gilet confirmée" icon={ShieldCheck} tone="green" />
        <MetricCard label="À vérifier" value={String(data.people_to_check)} footnote="Contrôle visuel recommandé" icon={AlertTriangle} tone="amber" />
      </div>
      <div className="dashboard-grid statistics-grid">
        <section className="panel chart-panel"><div className="panel-heading"><div><h2>Activité des analyses</h2><p>Nombre d’analyses enregistrées par jour, sur 7 jours</p></div></div>
          <ResponsiveContainer width="100%" height={300}><LineChart data={data.timeline} margin={{ top: 12, right: 12, bottom: 0, left: -18 }}><CartesianGrid vertical={false} stroke="#edf1f6" /><XAxis dataKey="date" axisLine={false} tickLine={false} tick={{ fill: "#8290a2", fontSize: 11 }} /><YAxis axisLine={false} tickLine={false} allowDecimals={false} tick={{ fill: "#8290a2", fontSize: 11 }} /><Tooltip /><Line type="monotone" dataKey="analyses" name="Analyses" stroke="#2878c8" strokeWidth={3} dot={{ r: 4 }} activeDot={{ r: 6 }} /></LineChart></ResponsiveContainer>
        </section>
        <section className="panel chart-panel"><div className="panel-heading"><div><h2>Évaluation des associations EPI</h2><p>Conformité confirmée uniquement si casque et gilet sont associés.</p></div></div>
          {data.observed_people ? <ResponsiveContainer width="100%" height={300}><PieChart><Pie data={checks} dataKey="value" nameKey="name" outerRadius={100} innerRadius={62} paddingAngle={2}>{checks.map((row) => <Cell key={row.name} fill={row.color} />)}</Pie><Tooltip /></PieChart></ResponsiveContainer> : <div className="empty-result"><strong>Aucune analyse enregistrée</strong><span>Les statistiques apparaîtront après un test réel.</span></div>}
        </section>
      </div>
    </>}
  </>;
}
