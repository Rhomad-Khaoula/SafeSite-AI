import { FormEvent, useEffect, useState } from "react";
import { UserPlus, UserRoundCog } from "lucide-react";
import { PageHeading } from "../components/PageHeading";
import { api } from "../services/api";
import type { UserInfo } from "../types";

export function UsersPage() {
  const [users, setUsers] = useState<UserInfo[]>([]); const [role, setRole] = useState<"admin" | "operator">("operator");
  const [email, setEmail] = useState(""); const [name, setName] = useState(""); const [password, setPassword] = useState("");
  const [error, setError] = useState(""); const [isAdmin, setIsAdmin] = useState(false);
  async function refresh() { try { const [rows, me] = await Promise.all([api.users(), api.me()]); setUsers(rows); setIsAdmin(me.role === "admin"); } catch (e) { setError(e instanceof Error ? e.message : "Utilisateurs indisponibles."); } }
  useEffect(() => { void refresh(); }, []);
  async function create(event: FormEvent) { event.preventDefault(); setError(""); try { await api.createUser({ email, display_name: name, password, role }); setEmail(""); setName(""); setPassword(""); await refresh(); } catch (e) { setError(e instanceof Error ? e.message : "Création impossible."); } }
  async function toggle(user: UserInfo) { try { await api.setUserActive(user.id, !user.active); await refresh(); } catch (e) { setError(e instanceof Error ? e.message : "Modification impossible."); } }
  return <><PageHeading eyebrow="CONTROLE D’ACCES" title="Utilisateurs" description="Comptes locaux avec les rôles administrateur et opérateur." />
    {error && <div className="inline-error">{error}</div>}{!isAdmin ? <div className="privacy-note">Cette page est réservée aux administrateurs.</div> : <>
      <form className="panel form-panel" onSubmit={create}><div className="panel-heading"><div><h2>Créer un compte</h2><p>Le mot de passe est haché avec Argon2 avant stockage.</p></div><UserPlus size={20} /></div><div className="form-grid"><label className="field-label">Nom<input value={name} onChange={(e) => setName(e.target.value)} minLength={2} required /></label><label className="field-label">E-mail<input type="email" value={email} onChange={(e) => setEmail(e.target.value)} required /></label><label className="field-label">Mot de passe temporaire<input type="password" value={password} onChange={(e) => setPassword(e.target.value)} minLength={10} required /></label><label className="field-label">Rôle<select value={role} onChange={(e) => setRole(e.target.value as "admin" | "operator")}><option value="operator">Opérateur</option><option value="admin">Administrateur</option></select></label></div><div className="form-actions"><button className="button button-primary" type="submit"><UserPlus size={16} /> Ajouter l’utilisateur</button></div></form>
      <section className="panel recent-panel"><div className="panel-heading"><div><h2>Comptes</h2><p>{users.length} compte(s) en base</p></div><UserRoundCog size={20} /></div><div className="table-scroll"><table className="data-table"><thead><tr><th>Nom</th><th>E-mail</th><th>Rôle</th><th>État</th><th /></tr></thead><tbody>{users.map((user) => <tr key={user.id}><td>{user.display_name}</td><td>{user.email}</td><td>{user.role === "admin" ? "Administrateur" : "Opérateur"}</td><td>{user.active ? "Actif" : "Désactivé"}</td><td><button className="button button-outline button-small" disabled={users.length === 1 && user.role === "admin"} onClick={() => void toggle(user)}>{user.active ? "Désactiver" : "Réactiver"}</button></td></tr>)}</tbody></table></div></section>
    </>}</>;
}