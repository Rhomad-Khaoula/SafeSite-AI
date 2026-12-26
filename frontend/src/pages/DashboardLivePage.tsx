import { useEffect, useState } from "react";
import { Activity, AlertTriangle, Building2, ClipboardList, Users } from "lucide-react";
import { Link } from "react-router-dom";
import { Line, LineChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { MetricCard } from "../components/MetricCard";
import { PageHeading } from "../components/PageHeading";
import { api } from "../services/api";
import type { DashboardSummary, SiteInfo } from "../types";

export function DashboardLivePage() {
  const [data, setData] = useState<DashboardSummary | null>(null);
  const [sites, setSites] = useState<SiteInfo[]>([]);
  const [error, setError] = useState("");
  useEffect(() => { Promise.all([api.dashboard(), api.sites()]).then(([summary, siteList]) => { setData(summary); setSites(siteList); }).catch((cause) => setError(cause.message)); }, []);
  const siteName = (id: number) => sites.find((site) => site.id === id)?.name || `Site #${id}`;
  return <>
    <PageHeading eyebrow="SUIVI DE LA SÉCURITÉ" title="Tableau de bord" description="Indicateurs calculés à partir des analyses et alertes réellement enregistrées dans PostgreSQL." action={<Link to="/image-detection" className="button button-primary"><Activity size={16} /> Nouvelle analyse</Link>} />
    {error && <div className="inline-error">{error}</div>}
    {!data ? <div className="route-loading">Chargement des statistiques…</div> : <>
      <div className="metric-grid">
        <MetricCard label="Analyses enregistrées" value={String(data.analysis_count)} footnote="Analyses conservées dans PostgreSQL" icon={ClipboardList} />
        <MetricCard label="Personnes suivies" value={String(data.observed_people)} footnote="Personnes détectées et IDs suivis par session" icon={Users} tone="green" />
        <MetricCard label="À vérifier" value={String(data.people_to_check)} footnote="Associations EPI incertaines à contrôler" icon={AlertTriangle} tone="amber" />
        <MetricCard label="Alertes ouvertes" value={String(data.pending_alerts)} footnote={`${data.active_sites} sites actifs`} icon={Building2} tone="red" />
      </div>
      <div className="dashboard-grid dashboard-grid-single">
        <section className="panel chart-panel"><div className="panel-heading"><div><h2>Activité des analyses</h2><p>Analyses enregistrées au cours des 7 derniers jours</p></div></div>
          <ResponsiveContainer width="100%" height={260}><LineChart data={data.timeline} margin={{ top: 12, right: 12, bottom: 0, left: -18 }}><CartesianGrid vertical={false} stroke="#edf1f6" /><XAxis dataKey="date" axisLine={false} tickLine={false} tick={{ fill: "#8290a2", fontSize: 11 }} /><YAxis axisLine={false} tickLine={false} allowDecimals={false} tick={{ fill: "#8290a2", fontSize: 11 }} /><Tooltip /><Line type="monotone" dataKey="analyses" name="Analyses" stroke="#1a9b72" strokeWidth={3} dot={{ r: 4 }} activeDot={{ r: 6 }} /></LineChart></ResponsiveContainer>
        </section>
      </div>
      <section className="panel recent-panel"><div className="panel-heading"><div><h2>Analyses récentes</h2><p>Dernières activités enregistrées</p></div><Link to="/history" className="text-link">Consulter l’historique</Link></div>
        <div className="table-scroll"><table className="data-table"><thead><tr><th>Analyse</th><th>Date</th><th>Site</th><th>Type</th><th>Personnes suivies</th><th>État</th></tr></thead><tbody>{data.recent_analyses.map((row) => <tr key={row.id}><td className="strong-cell"><Link to="/history">#{row.id} · {row.source_name}</Link></td><td>{row.created_at ? new Date(row.created_at).toLocaleString("fr-FR") : "—"}</td><td>{siteName(row.site_id)}</td><td>{row.media_type === "camera" ? "Webcam locale" : "Image"}</td><td>{row.unique_persons}</td><td><span className={`status-badge ${row.status === "running" ? "status-amber" : "status-green"}`}>{row.status === "running" ? "En cours" : "Terminée"}</span></td></tr>)}{!data.recent_analyses.length && <tr><td colSpan={6}>Aucune analyse enregistrée pour l’instant.</td></tr>}</tbody></table></div>
      </section>
    </>}
  </>;
}
