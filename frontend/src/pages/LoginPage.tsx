import { FormEvent, useEffect, useState } from "react";
import { ArrowLeft, HardHat, LockKeyhole, Mail, ShieldCheck } from "lucide-react";
import { Link, useNavigate } from "react-router-dom";
import { api } from "../services/api";

export function LoginPage() {
  const [setup, setSetup] = useState<boolean | null>(null);
  const [email, setEmail] = useState("");
  const [displayName, setDisplayName] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const navigate = useNavigate();
  useEffect(() => { api.setupStatus().then((value) => setSetup(!value.admin_exists)).catch((cause) => setError(cause.message)); }, []);

  async function submit(event: FormEvent) {
    event.preventDefault(); setBusy(true); setError("");
    try {
      const response = setup
        ? await api.bootstrap({ email, password, display_name: displayName })
        : await api.login({ email, password });
      sessionStorage.setItem("safesite_token", response.access_token);
      navigate("/", { replace: true });
    } catch (cause) { setError(cause instanceof Error ? cause.message : "Connexion impossible."); }
    finally { setBusy(false); }
  }

  return <main className="login-screen"><Link to="/" className="login-back"><ArrowLeft size={16} /> Retour à SafeSite AI</Link><form className="login-card" onSubmit={submit}>
    <div className="login-brand-icon"><ShieldCheck size={31} /><HardHat size={15} /></div><div className="eyebrow">SAFESITE AI</div>
    <h1>{setup ? "Créer l’administrateur" : "Bienvenue"}</h1>
    <p>{setup ? "Initialisez le premier compte administrateur. Cette étape ne pourra plus être répétée." : "Connectez-vous pour consulter les analyses du chantier."}</p>
    {setup && <div className="demo-notice"><LockKeyhole size={16} /><span>Le mot de passe est chiffré côté serveur et ne peut pas être récupéré ensuite.</span></div>}
    {setup && <label className="login-label">Nom complet<div className="login-input"><input value={displayName} onChange={(e) => setDisplayName(e.target.value)} autoComplete="name" minLength={2} required /></div></label>}
    <label className="login-label">Adresse e-mail<div className="login-input"><Mail size={16} /><input type="email" value={email} onChange={(e) => setEmail(e.target.value)} autoComplete="email" required /></div></label>
    <label className="login-label">Mot de passe<div className="login-input"><LockKeyhole size={16} /><input type="password" value={password} onChange={(e) => setPassword(e.target.value)} autoComplete={setup ? "new-password" : "current-password"} minLength={10} required /></div></label>
    {error && <div className="inline-error">{error}</div>}
    <button className="button button-primary login-submit" disabled={busy || setup === null}>{busy ? "Veuillez patienter…" : setup ? "Créer le compte administrateur" : "Se connecter"}</button>
    <span className="login-footnote">Accès réservé aux équipes autorisées du chantier.</span>
  </form></main>;
}
