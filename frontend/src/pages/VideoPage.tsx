import { useState } from "react";
import { FileVideo2, Info, Upload } from "lucide-react";
import { DemoNotice } from "../components/DemoNotice";
import { PageHeading } from "../components/PageHeading";

export function VideoPage() {
  const [videoUrl, setVideoUrl] = useState("");
  return <>
    <PageHeading eyebrow="VIDEO · REVIEW" title="Analyse vidéo" description="Préparez un clip pour une analyse temporelle des équipements et des personnes." />
    <DemoNotice>Démonstration d'interface — l'analyse vidéo et le suivi des personnes seront connectés dans une phase ultérieure.</DemoNotice>
    <div className="two-column-page"><section className="panel"><div className="panel-heading"><div><h2>Importer une vidéo</h2><p>MP4, AVI ou MOV · cette page ne lance pas encore l'inférence vidéo</p></div><span className="step-chip">01</span></div><label className="file-picker"><FileVideo2 size={22} /><span><strong>Choisir un fichier vidéo</strong><small>Le fichier reste dans votre navigateur dans cet aperçu</small></span><Upload size={17} /><input type="file" accept="video/mp4,video/avi,video/quicktime,.mp4,.avi,.mov" onChange={(e) => { const f=e.target.files?.[0]; if(f){setVideoUrl(URL.createObjectURL(f));} }} /></label>{videoUrl && <video className="video-preview" src={videoUrl} controls />}</section><section className="panel info-panel"><div className="info-icon"><Info size={20} /></div><h2>Suivi vidéo en préparation</h2><p>Le backend expose pour l'instant la détection d'image. Le tracking ByteTrack, le comptage des personnes uniques et l'export de vidéo annotée seront activés avec les routes vidéo dédiées.</p><div className="feature-list"><span>Échantillonnage réglable</span><span>Identifiants de piste stables</span><span>Clip annoté exportable</span></div></section></div>
  </>;
}
