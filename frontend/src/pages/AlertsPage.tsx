import { useEffect, useState } from "react";
import { CheckCheck, ShieldAlert } from "lucide-react";
import { PageHeading } from "../components/PageHeading";
import { api } from "../services/api";
import type { AlertInfo } from "../types";

export function AlertsPage() {
  const [rows, setRows] = useState<AlertInfo[]>([]); const [filter, setFilter] = useState(""); const [error, setError] = useState("");
  async function refresh() { try { setRows(await api.alerts(filter ? `?status_filter=${filter}` : "")); setError(""); } catch (e) { setError(e instanceof Error ? e.message : "Alertes indisponibles."); } }
  useEffect(() => { void refresh(); }, [filter]);
  async function verify(id: number) { try { await api.verifyAlert(id); await refresh(); } catch (e) { setError(e instanceof Error ? e.message : "Mise a jour impossible."); } }
  return <><PageHeading eyebrow="SUIVI TERRAIN" title="Alertes" description="Situations a verifier issues des analyses reelles. Aucune classe d’absence d’EPI n’est predite." />
    <div className="history-filters"><label className="field-label">Statut<select value={filter} onChange={(e) => setFilter(e.target.value)}><option value="">Tous</option><option value="pending">Ouvertes</option><option value="verified">Verifiees</option></select></label><span>{rows.length} alerte(s)</span></div>
    {error && <div className="inline-error">{error}</div>}
    <section className="panel recent-panel"><div className="table-scroll"><table className="data-table"><thead><tr><th>Statut</th><th>Site</th><th>Motif</th><th>Analyse</th><th>Suivi</th><th>Date</th><th /></tr></thead><tbody>{rows.map((alert) => <tr key={alert.id}><td><span className={`status-badge ${alert.status === "pending" ? "status-amber" : "status-green"}`}>{alert.status === "pending" ? "\u00c0 v\u00e9rifier" : "Verifiee"}</span></td><td>{alert.site_name}</td><td><ShieldAlert size={15} /> {alert.reason}</td><td>#{alert.analysis_id}</td><td>{alert.track_id === null ? "Image" : `Personne #${alert.track_id}`}</td><td>{new Date(alert.created_at).toLocaleString("fr-FR")}</td><td>{alert.status === "pending" && <button className="button button-outline button-small" onClick={() => void verify(alert.id)}><CheckCheck size={15} /> Marquer verifiee</button>}</td></tr>)}{!rows.length && <tr><td colSpan={7}>Aucune alerte enregistree dans PostgreSQL.</td></tr>}</tbody></table></div></section>
  </>;
}