import { useEffect, useState } from "react";
import { Download, FileSpreadsheet, FileText } from "lucide-react";
import { PageHeading } from "../components/PageHeading";
import { api } from "../services/api";
import type { SiteInfo } from "../types";

export function ReportsPage() {
  const [sites, setSites] = useState<SiteInfo[]>([]); const [siteId, setSiteId] = useState(""); const [count, setCount] = useState(0); const [error, setError] = useState(""); const [busy, setBusy] = useState("");
  useEffect(() => { Promise.all([api.sites(true), api.history()]).then(([siteList, history]) => { setSites(siteList); setCount(history.length); }).catch((e) => setError(e.message)); }, []);
  async function download(format: "csv" | "pdf") {
    setError(""); setBusy(format);
    try { const blob = await api.report(format, siteId ? Number(siteId) : undefined); const url = URL.createObjectURL(blob); const link = document.createElement("a"); link.href = url; link.download = `safesite-analyses.${format}`; link.click(); window.setTimeout(() => URL.revokeObjectURL(url), 1000); }
    catch (e) { setError(e instanceof Error ? e.message : "Generation impossible."); }
    finally { setBusy(""); }
  }
  return <><PageHeading eyebrow="EXPORTS" title="Rapports" description="Téléchargez un état CSV ou PDF construit depuis les analyses enregistrées." />
    <div className="history-filters"><label className="field-label">Filtrer par site<select value={siteId} onChange={(e) => setSiteId(e.target.value)}><option value="">Tous les sites</option>{sites.map((site) => <option key={site.id} value={site.id}>{site.name}</option>)}</select></label><span>{count} analyse(s) en base</span></div>
    {error && <div className="inline-error">{error}</div>}
    <div className="report-grid"><section className="panel report-card"><FileSpreadsheet size={28} /><h2>Export CSV</h2><p>Une ligne par analyse avec site, date, type, personnes observées et détections réelles par classe.</p><button className="button button-primary" disabled={!!busy} onClick={() => void download("csv")}><Download size={16} />{busy === "csv" ? "Création…" : "Télécharger CSV"}</button></section><section className="panel report-card"><FileText size={28} /><h2>Rapport PDF</h2><p>Rapport tabulaire téléchargeable, horodaté et filtrable par site.</p><button className="button button-primary" disabled={!!busy} onClick={() => void download("pdf")}><Download size={16} />{busy === "pdf" ? "Création…" : "Télécharger PDF"}</button></section></div>
  </>;
}