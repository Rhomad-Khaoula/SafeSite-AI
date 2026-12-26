import { Info } from "lucide-react";

export function DemoNotice({ children = "Données de démonstration — elles ne proviennent pas d'analyses enregistrées." }: { children?: string }) {
  return <div className="demo-notice"><Info size={17} /><span>{children}</span><span className="demo-tag">APERÇU</span></div>;
}
