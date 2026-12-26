import { useEffect, useState } from "react";
import { Eye, Image as ImageIcon } from "lucide-react";
import { PageHeading } from "../components/PageHeading";
import { api } from "../services/api";
import type { AnalysisInfo, SiteInfo } from "../types";

export function HistoryPage() {
  const [rows, setRows] = useState<AnalysisInfo[]>([]); const [sites, setSites] = useState<SiteInfo[]>([]);
  const [siteId, setSiteId] = useState(""); const [mediaType, setMediaType] = useState(""); const [selected, setSelected] = useState<AnalysisInfo | null>(null);
  const [imageUrl, setImageUrl] = useState(""); const [error, setError] = useState(""); const [loading, setLoading] = useState(true);
  async function refresh() { setLoading(true); setError(""); try { const query = new URLSearchParams(); if (siteId) query.set("site_id", siteId); if (mediaType) query.set("media_type", mediaType); const [list, siteList] = await Promise.all([api.history(query.size ? `?${query}` : ""), api.sites(true)]); setRows(list); setSites(siteList); } catch (e) { setError(e instanceof Error ? e.message : "History unavailable."); } finally { setLoading(false); } }
  useEffect(() => { void refresh(); }, [siteId, mediaType]);
  useEffect(() => {
    let active = true; let objectUrl = "";
    if (selected?.annotated_path) api.annotated(selected.id).then((blob) => { if (active) { objectUrl = URL.createObjectURL(blob); setImageUrl(objectUrl); } }).catch((e) => setError(e.message));
    else setImageUrl("");
    return () => { active = false; if (objectUrl) URL.revokeObjectURL(objectUrl); };
  }, [selected]);
  const siteName = (id: number) => sites.find((site) => site.id === id)?.name || `Site #${id}`;
  const detections = selected?.result.detections || selected?.result.last_frame_detections || [];
  return <><PageHeading eyebrow="DONNÉES ENREGISTRÉES" title="Historique des analyses" description="Retrouvez les analyses d’images et les sessions de test webcam enregistrées." />
    <div className="history-filters"><label className="field-label">Site<select value={siteId} onChange={(e) => setSiteId(e.target.value)}><option value="">Tous les sites</option>{sites.map((site) => <option key={site.id} value={site.id}>{site.name}</option>)}</select></label><label className="field-label">Type<select value={mediaType} onChange={(e) => setMediaType(e.target.value)}><option value="">Tous les types</option><option value="image">Image</option><option value="camera">Webcam locale</option></select></label><span className="history-result-count">{rows.length} analyse(s)</span></div>
    {error && <div className="inline-error">{error}</div>}
    <section className="panel recent-panel history-panel"><div className="table-scroll"><table className="data-table history-table"><thead><tr><th>Analyse</th><th>Date</th><th>Site</th><th>Type</th><th>Personnes suivies</th><th>État</th><th aria-label="Actions" /></tr></thead><tbody>{rows.map((row) => <tr key={row.id}><td className="strong-cell">#{row.id} · {row.source_name}</td><td>{new Date(row.created_at).toLocaleString("fr-FR")}</td><td>{siteName(row.site_id)}</td><td>{row.media_type === "camera" ? "Webcam locale" : "Image"}</td><td>{row.unique_persons}</td><td><span className={`status-badge ${row.status === "running" ? "status-amber" : "status-green"}`}>{row.status === "running" ? "En cours" : "Terminée"}</span></td><td><button className="row-action" aria-label={`Détails de l’analyse ${row.id}`} onClick={() => setSelected(row)}><Eye size={16} /></button></td></tr>)}{!loading && !rows.length && <tr><td colSpan={7}>Aucune analyse enregistrée pour le moment. Les résultats apparaîtront ici après un test.</td></tr>}</tbody></table></div></section>
    {selected && <div className="modal-backdrop" role="presentation" onClick={() => setSelected(null)}><section className="panel detail-modal" role="dialog" aria-modal="true" aria-label={`Details analyse ${selected.id}`} onClick={(e) => e.stopPropagation()}><div className="panel-heading"><div><h2>Analyse #{selected.id}</h2><p>{siteName(selected.site_id)} · {new Date(selected.created_at).toLocaleString("fr-FR")}</p></div><button className="button button-outline" onClick={() => setSelected(null)}>Fermer</button></div>
      {imageUrl ? <img className="annotated-image" src={imageUrl} alt="Image d'analyse annotee" /> : selected.media_type === "camera" ? <div className="privacy-note"><ImageIcon size={16} /> Les frames webcam ne sont pas stockees ; seuls les agregats et alertes le sont.</div> : null}
      <div className="count-pills">{Object.entries(selected.counts_by_class).map(([name, count]) => <div key={name}><span>{name}</span><strong>{count}</strong></div>)}</div>
      <div className="table-scroll"><table className="data-table"><thead><tr><th>Classe</th><th>Confiance</th><th>Bounding box</th><th>Suivi</th></tr></thead><tbody>{detections.map((item: any, i: number) => <tr key={i}><td>{item.class_name}</td><td>{typeof item.confidence === "number" ? `${(item.confidence * 100).toFixed(1)}%` : "-"}</td><td>{item.bbox_xyxy?.join(", ") || "-"}</td><td>{item.track_id ?? "-"}</td></tr>)}{!detections.length && <tr><td colSpan={4}>Cette session ne conserve pas les images brutes frame par frame.</td></tr>}</tbody></table></div>
      {(selected.result.assessments || []).map((item: any, i: number) => <div className="assessment-row" key={i}><span className={`status-badge ${item.status === "conforme" ? "status-green" : "status-amber"}`}>{item.status === "conforme" ? "Conforme" : "\u00c0 v\u00e9rifier"}</span><span>{item.reason}</span></div>)}
    </section></div>}
  </>;
}
