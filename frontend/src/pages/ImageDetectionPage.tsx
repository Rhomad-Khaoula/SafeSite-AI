import { useEffect, useRef, useState } from "react";
import { AlertCircle, Check, Download, ImagePlus, LoaderCircle, ScanSearch, Upload } from "lucide-react";
import { PageHeading } from "../components/PageHeading";
import { api } from "../services/api";
import type { ImageDetectionResult } from "../types";
import type { SiteInfo } from "../types";

function downloadAnnotated(result: ImageDetectionResult) {
  const binary = atob(result.annotated_image_base64);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
  const url = URL.createObjectURL(new Blob([bytes], { type: result.annotated_image_mime_type }));
  const link = document.createElement("a");
  link.href = url;
  link.download = `${result.filename.replace(/\.[^.]+$/, "")}_safesite.jpg`;
  link.click();
  URL.revokeObjectURL(url);
}

export function ImageDetectionPage() {
  const inputRef = useRef<HTMLInputElement>(null);
  const [file, setFile] = useState<File | null>(null);
  const [result, setResult] = useState<ImageDetectionResult | null>(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);
  const [preview, setPreview] = useState("");
  const [sites, setSites] = useState<SiteInfo[]>([]);
  const [siteId, setSiteId] = useState("");
  useEffect(() => { api.sites().then((rows) => { setSites(rows); if (rows[0]) setSiteId(String(rows[0].id)); }).catch((cause) => setError(cause.message)); }, []);

  function chooseFile(next: File | null) {
    setFile(next); setResult(null); setError("");
    setPreview(next ? URL.createObjectURL(next) : "");
  }

  async function analyze() {
    if (!file || !siteId) return;
    setLoading(true); setError("");
    try { setResult(await api.detectImage(file, 0.25, 416, Number(siteId))); }
    catch (cause) { setError(cause instanceof Error ? cause.message : "L'analyse a échoué."); }
    finally { setLoading(false); }
  }

  return <>
    <PageHeading eyebrow="AI VISION · IMAGE" title="Image Detection" description="Analysez une image avec les poids SafeVision YOLOv8 existants." />
    <div className="detection-layout">
      <section className="panel detection-controls"><div className="panel-heading"><div><h2>Source de l'image</h2><p>JPG, JPEG ou PNG · 10 Mo maximum</p></div><span className="step-chip">01</span></div>
        <button className={`drop-zone ${file ? "drop-zone-filled" : ""}`} onClick={() => inputRef.current?.click()} onDragOver={(e) => e.preventDefault()} onDrop={(e) => { e.preventDefault(); const dropped = e.dataTransfer.files[0]; if (dropped) chooseFile(dropped); }}>
          <span className="upload-icon"><ImagePlus size={22} /></span><strong>{file ? file.name : "Déposez une image ici"}</strong><span>{file ? `${(file.size / 1024 / 1024).toFixed(2)} Mo · Cliquer pour remplacer` : "ou parcourir les fichiers de votre ordinateur"}</span><span className="browse-button"><Upload size={15} /> Parcourir</span>
        </button>
        <input ref={inputRef} className="sr-only" type="file" accept="image/jpeg,image/png,.jpg,.jpeg,.png" onChange={(e) => chooseFile(e.target.files?.[0] || null)} />
        <div className="field-grid detection-site-grid"><label className="field-label">Site d’analyse<select value={siteId} onChange={(e) => setSiteId(e.target.value)} required><option value="">Choisir un site</option>{sites.map((site) => <option key={site.id} value={site.id}>{site.name}</option>)}</select></label></div>
        {!sites.length && <div className="privacy-note">Créez d’abord un site dans la page Sites avant de lancer une analyse.</div>}
        <button className="button button-primary analyze-button" disabled={!file || !siteId || loading} onClick={analyze}>{loading ? <><LoaderCircle size={17} className="spin" /> Analyse YOLO en cours…</> : <><ScanSearch size={17} /> Analyser l'image</>}</button>
        {error && <div className="inline-error"><AlertCircle size={17} />{error}</div>}
        <div className="privacy-note"><Check size={15} /> Image transmise à l'API locale pour l'inférence, sans sauvegarde côté serveur.</div>
      </section>
      <section className="panel result-panel"><div className="panel-heading"><div><h2>Résultat de détection</h2><p>Boîtes et classes retournées par le modèle</p></div>{result && <button className="button button-outline button-small" onClick={() => downloadAnnotated(result)}><Download size={15} /> Télécharger</button>}</div>
        {!result ? <div className="empty-result">{preview ? <img src={preview} alt="Aperçu de l'image importée" /> : <div className="empty-illustration"><ScanSearch size={34} /></div>}<strong>{preview ? "Image prête à analyser" : "Aucun résultat pour le moment"}</strong><span>{preview ? "Lancez l'analyse pour afficher les détections réelles." : "Importez une image pour commencer l'inspection."}</span></div> : <>
          <div className="result-summary"><div><strong>{result.detection_count}</strong><span>détections · analyse #{result.analysis_id}</span></div></div>
          <img className="annotated-image" src={`data:${result.annotated_image_mime_type};base64,${result.annotated_image_base64}`} alt="Résultat de détection annoté par YOLO" />
          <div className="count-pills">{Object.entries(result.counts_by_class).map(([name, count]) => <div key={name}><span>{name}</span><strong>{count}</strong></div>)}</div>
          {result.assessments.length > 0 && <div className="assessment-list"><h3>Association personne / EPI</h3>{result.assessments.map((item) => <div className="assessment-row" key={item.person_index}><span className={`status-badge ${item.status === "conforme" ? "status-green" : "status-amber"}`}>{item.status === "conforme" ? "Conforme" : "À vérifier"}</span><span>{item.reason}</span></div>)}</div>}
          {result.detections.length > 0 ? <div className="table-scroll"><table className="data-table compact-table"><thead><tr><th>Classe</th><th>Confiance</th><th>Bounding box (x1, y1, x2, y2)</th></tr></thead><tbody>{result.detections.map((d, i) => <tr key={`${d.class_id}-${i}`}><td className="strong-cell">{d.class_name}</td><td>{(d.confidence * 100).toFixed(1)}%</td><td className="mono-cell">{d.bbox_xyxy.join(", ")}</td></tr>)}</tbody></table></div> : <div className="empty-inline">Aucune détection n’a été retournée pour cette image.</div>}
        </>}
      </section>
    </div>
  </>;
}
