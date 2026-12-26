import { FormEvent, useEffect, useState } from "react";
import { Building2, Pencil, Plus, Power, Trash2 } from "lucide-react";
import { PageHeading } from "../components/PageHeading";
import { api } from "../services/api";
import type { SiteInfo, UserInfo } from "../types";

export function SitesPage() {
  const [sites, setSites] = useState<SiteInfo[]>([]);
  const [user, setUser] = useState<UserInfo | null>(null);
  const [editing, setEditing] = useState<SiteInfo | null>(null);
  const [name, setName] = useState(""); const [address, setAddress] = useState(""); const [description, setDescription] = useState("");
  const [error, setError] = useState(""); const [loading, setLoading] = useState(true);
  async function refresh() { setLoading(true); try { const [list, profile] = await Promise.all([api.sites(true), api.me()]); setSites(list); setUser(profile); } catch (e) { setError(e instanceof Error ? e.message : "Chargement impossible."); } finally { setLoading(false); } }
  useEffect(() => { void refresh(); }, []);
  function beginEdit(site?: SiteInfo) { setEditing(site || null); setName(site?.name || ""); setAddress(site?.address || ""); setDescription(site?.description || ""); setError(""); }
  async function save(event: FormEvent) { event.preventDefault(); setError(""); try { if (editing) await api.updateSite(editing.id, { name, address: address || null, description: description || null }); else await api.createSite({ name, address: address || null, description: description || null }); beginEdit(); await refresh(); } catch (e) { setError(e instanceof Error ? e.message : "Enregistrement impossible."); } }
  async function toggle(site: SiteInfo) { try { await api.updateSite(site.id, { active: !site.active }); await refresh(); } catch (e) { setError(e instanceof Error ? e.message : "Mise à jour impossible."); } }
  async function remove(site: SiteInfo) { if (!window.confirm(`Supprimer le site « ${site.name} » ? L’historique empêche la suppression.`)) return; try { await api.deleteSite(site.id); await refresh(); } catch (e) { setError(e instanceof Error ? e.message : "Suppression impossible."); } }
  return <><PageHeading eyebrow="ADMINISTRATION" title="Sites" description="Gérez les chantiers associés aux analyses et aux alertes." action={<span className="api-pill api-ok">{sites.length} site(s)</span>} />
    {error && <div className="inline-error">{error}</div>}
    {user?.role === "admin" && <form className="panel form-panel" onSubmit={save}><div className="panel-heading"><div><h2>{editing ? "Modifier le site" : "Nouveau site"}</h2><p>Les analyses sont conservées lorsqu’un site est désactivé.</p></div><Building2 size={20} /></div>
      <div className="form-grid"><label className="field-label">Nom du chantier<input value={name} onChange={(e) => setName(e.target.value)} minLength={2} maxLength={160} required /></label><label className="field-label">Adresse<input value={address} onChange={(e) => setAddress(e.target.value)} maxLength={255} /></label><label className="field-label form-wide">Description<textarea value={description} onChange={(e) => setDescription(e.target.value)} rows={2} maxLength={2000} /></label></div>
      <div className="form-actions"><button className="button button-primary" type="submit"><Plus size={16} />{editing ? "Enregistrer les modifications" : "Ajouter le site"}</button>{editing && <button className="button button-outline" type="button" onClick={() => beginEdit()}>Annuler</button>}</div>
    </form>}
    {user && user.role !== "admin" && <div className="privacy-note">Seul un administrateur peut ajouter ou modifier des sites.</div>}
    <section className="panel recent-panel"><div className="panel-heading"><div><h2>Chantiers enregistrés</h2><p>Liste chargée depuis PostgreSQL</p></div></div><div className="table-scroll"><table className="data-table"><thead><tr><th>Nom</th><th>Adresse</th><th>État</th><th>Créé le</th>{user?.role === "admin" && <th>Actions</th>}</tr></thead><tbody>{sites.map((site) => <tr key={site.id}><td className="strong-cell">{site.name}</td><td>{site.address || "—"}</td><td><span className={`status-badge ${site.active ? "status-green" : "status-amber"}`}>{site.active ? "Actif" : "Désactivé"}</span></td><td>{new Date(site.created_at).toLocaleDateString("fr-FR")}</td>{user?.role === "admin" && <td className="row-actions"><button className="row-action" aria-label={`Modifier ${site.name}`} onClick={() => beginEdit(site)}><Pencil size={15} /></button><button className="row-action" aria-label={`${site.active ? "Désactiver" : "Activer"} ${site.name}`} onClick={() => void toggle(site)}><Power size={15} /></button><button className="row-action" aria-label={`Supprimer ${site.name}`} onClick={() => void remove(site)}><Trash2 size={15} /></button></td>}</tr>)}{!loading && sites.length === 0 && <tr><td colSpan={5}>Aucun site pour le moment. Créez un chantier pour commencer.</td></tr>}</tbody></table></div></section>
  </>;
}
