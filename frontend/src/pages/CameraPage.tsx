import { useEffect, useRef, useState } from "react";
import { Camera, CircleStop, Info, Play, ShieldCheck } from "lucide-react";
import { PageHeading } from "../components/PageHeading";
import { api } from "../services/api";
import type { CameraFrameResult, SiteInfo } from "../types";

export function CameraPage() {
  const videoRef = useRef<HTMLVideoElement>(null);
  const overlayRef = useRef<HTMLCanvasElement>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const sessionRef = useRef<number | null>(null);
  const runningRef = useRef(false);
  const busyRef = useRef(false);
  const timerRef = useRef<number | null>(null);
  const [sites, setSites] = useState<SiteInfo[]>([]);
  const [siteId, setSiteId] = useState("");
  const [running, setRunning] = useState(false);
  const [error, setError] = useState("");
  const [frame, setFrame] = useState<CameraFrameResult | null>(null);
  const [uniquePeople, setUniquePeople] = useState(0);
  const [sessionId, setSessionId] = useState<number | null>(null);

  useEffect(() => { api.sites().then((rows) => { setSites(rows); if (rows[0]) setSiteId(String(rows[0].id)); }).catch((cause) => setError(cause.message)); }, []);
  useEffect(() => {
    const canvas = overlayRef.current; const video = videoRef.current;
    if (!canvas || !video || !frame || !running) return;
    const rect = canvas.getBoundingClientRect(); const scale = window.devicePixelRatio || 1;
    canvas.width = Math.round(rect.width * scale); canvas.height = Math.round(rect.height * scale);
    const ctx = canvas.getContext("2d"); if (!ctx) return; ctx.scale(scale, scale); ctx.clearRect(0, 0, rect.width, rect.height);
    const sx = rect.width / Math.max(1, frame.frame_width); const sy = rect.height / Math.max(1, frame.frame_height);
    for (const item of frame.detections) {
      const [x1, y1, x2, y2] = item.bbox_xyxy; const x = x1 * sx; const y = y1 * sy; const w = (x2 - x1) * sx; const h = (y2 - y1) * sy;
      const color = item.class_name === "Person" ? "#39b980" : "#4aa4ff";
      ctx.strokeStyle = color; ctx.lineWidth = 2; ctx.strokeRect(x, y, w, h);
      const label = `${item.class_name}${item.track_id !== null ? ` #${item.track_id}` : ""} ${(item.confidence * 100).toFixed(0)}%`;
      ctx.font = "600 12px sans-serif"; const labelWidth = ctx.measureText(label).width + 12; ctx.fillStyle = color; ctx.fillRect(x, Math.max(0, y - 22), labelWidth, 20); ctx.fillStyle = "#071522"; ctx.fillText(label, x + 6, Math.max(14, y - 8));
    }
  }, [frame, running]);

  async function processFrames(id: number) {
    if (!runningRef.current || busyRef.current) return;
    const video = videoRef.current;
    if (video && video.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA && video.videoWidth > 0) {
      busyRef.current = true;
      try {
        const canvas = document.createElement("canvas");
        const width = Math.min(video.videoWidth, 640); const height = Math.round(video.videoHeight * width / video.videoWidth);
        canvas.width = width; canvas.height = height; canvas.getContext("2d")?.drawImage(video, 0, 0, width, height);
        const blob = await new Promise<Blob | null>((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.72));
        if (blob && runningRef.current) { const value = await api.cameraFrame(id, blob); setFrame(value); setUniquePeople(value.unique_persons); }
      } catch (cause) { setError(cause instanceof Error ? cause.message : "Erreur pendant l’analyse de la webcam."); }
      finally { busyRef.current = false; }
    }
    if (runningRef.current) timerRef.current = window.setTimeout(() => void processFrames(id), 350);
  }

  function stopLocal() {
    runningRef.current = false;
    if (timerRef.current !== null) window.clearTimeout(timerRef.current);
    timerRef.current = null;
    streamRef.current?.getTracks().forEach((track) => track.stop()); streamRef.current = null;
    if (videoRef.current) videoRef.current.srcObject = null;
    setRunning(false);
  }

  async function stopMonitoring() {
    const id = sessionRef.current; stopLocal(); sessionRef.current = null; setSessionId(null);
    if (id !== null) { try { const result = await api.stopCamera(id); setUniquePeople(result.unique_persons); } catch (cause) { setError(cause instanceof Error ? cause.message : "La session n’a pas pu être clôturée côté serveur."); } }
  }

  async function startMonitoring() {
    setError(""); setFrame(null); setUniquePeople(0);
    if (!siteId) { setError("Créez ou sélectionnez d’abord un site actif."); return; }
    if (!navigator.mediaDevices?.getUserMedia) { setError("La webcam nécessite un navigateur compatible et une origine locale sécurisée."); return; }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 640 }, height: { ideal: 480 } }, audio: false });
      streamRef.current = stream;
      const session = await api.startCamera(Number(siteId)); sessionRef.current = session.session_id; setSessionId(session.session_id);
      if (videoRef.current) { videoRef.current.srcObject = stream; await videoRef.current.play(); }
      runningRef.current = true; setRunning(true); void processFrames(session.session_id);
    } catch (cause) {
      stopLocal();
      const id = sessionRef.current; sessionRef.current = null; setSessionId(null); if (id !== null) void api.stopCamera(id);
      setError(cause instanceof Error ? cause.message : "Impossible de démarrer la webcam locale.");
    }
  }

  useEffect(() => () => {
    runningRef.current = false; streamRef.current?.getTracks().forEach((track) => track.stop());
    if (timerRef.current !== null) window.clearTimeout(timerRef.current);
    const id = sessionRef.current; if (id !== null) void api.stopCamera(id);
  }, []);

  return <>
    <PageHeading eyebrow="TEST LOCAL · WEBCAM" title="Caméra en direct" description="Analysez le flux de la webcam de cet ordinateur. Chaque frame passe au modèle local ; aucun flux vidéo n’est conservé." />
    <section className="panel camera-panel">
      <div className="panel-heading"><div><h2>Session de test webcam</h2><p>La permission caméra n’est demandée qu’après Démarrer. Microphone désactivé.</p></div><span className={`live-state ${running ? "live-active" : ""}`}><i />{running ? "Analyse active" : "Arrêtée"}</span></div>
      <div className="camera-toolbar"><label className="field-label">Site d’analyse<select value={siteId} onChange={(e) => setSiteId(e.target.value)} disabled={running}><option value="">Choisir un site</option>{sites.map((site) => <option value={site.id} key={site.id}>{site.name}</option>)}</select></label><div className="live-metric"><strong>{uniquePeople}</strong><span>personnes uniques suivies dans cette session</span></div>{sessionId && <span className="session-reference">Session #{sessionId}</span>}</div>
      {!sites.length && <div className="privacy-note">Ajoutez un site depuis la page Sites avant le test webcam.</div>}
      <div className={`camera-stage ${running ? "camera-stage-live" : ""}`}>
        <video ref={videoRef} autoPlay playsInline muted style={{ display: running ? "block" : "none" }} />
        <canvas ref={overlayRef} className="camera-overlay" style={{ display: running ? "block" : "none" }} />
        {!running && <div className="camera-placeholder"><span><Camera size={32} /></span><strong>Aucun flux actif</strong><small>Ce test utilise uniquement la webcam locale de l’ordinateur.</small></div>}
      </div>
      {error && <div className="inline-error"><Info size={16} />{error}</div>}
      <div className="camera-actions">{running ? <button className="button button-danger" onClick={() => void stopMonitoring()}><CircleStop size={17} /> Arrêter la surveillance</button> : <button className="button button-primary" disabled={!sites.length} onClick={() => void startMonitoring()}><Play size={16} /> Démarrer la surveillance</button>}<div className="privacy-note"><ShieldCheck size={15} /> Pas d’audio, pas de caméra IP/RTSP et pas de vidéo enregistrée.</div></div>
    </section>
    {frame && <section className="panel recent-panel"><div className="panel-heading"><div><h2>Dernière frame analysée</h2><p>{frame.detections.length} détection(s) affichée(s), IDs ByteTrack uniques depuis le démarrage.</p></div><span>{frame.alerts_created} alerte(s) À vérifier</span></div><div className="count-pills">{Object.entries(frame.counts_by_class).map(([name, count]) => <div key={name}><span>{name}</span><strong>{count}</strong></div>)}</div><div className="table-scroll"><table className="data-table"><thead><tr><th>Classe</th><th>ID de suivi</th><th>Confiance</th><th>Statut EPI</th><th>Raison</th></tr></thead><tbody>{frame.detections.map((item, index) => { const assessment = item.class_name === "Person" ? frame.assessments.find((candidate) => candidate.track_id === item.track_id) : undefined; return <tr key={`${item.class_id}-${item.track_id}-${index}`}><td>{item.class_name}</td><td>{item.track_id === null ? "?" : `#${item.track_id}`}</td><td>{(item.confidence * 100).toFixed(1)}%</td><td>{assessment ? assessment.status === "conforme" ? "Conforme" : "À vérifier" : "?"}</td><td>{assessment?.reason || "?"}</td></tr>; })}{!frame.detections.length && <tr><td colSpan={5}>Aucune détection sur la dernière frame.</td></tr>}</tbody></table></div></section>}
  </>;
}
