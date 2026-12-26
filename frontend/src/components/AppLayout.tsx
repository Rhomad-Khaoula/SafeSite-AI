import { useEffect, useState } from "react";
import { Navigate, NavLink, Outlet, useLocation, useNavigate } from "react-router-dom";
import {
  Activity, Bell, ChartNoAxesCombined, ClipboardList, Building2, History,
  HardHat, Image, LayoutDashboard, LogOut, Menu, ShieldCheck, Users, X,
} from "lucide-react";
import { api } from "../services/api";
import type { UserInfo } from "../types";

const nav = [
  { to: "/", label: "Dashboard", icon: LayoutDashboard, end: true },
  { to: "/image-detection", label: "Image Detection", icon: Image },
  { to: "/sites", label: "Sites", icon: Building2 },
  { to: "/history", label: "Historique", icon: History },
  { to: "/statistics", label: "Statistiques", icon: ChartNoAxesCombined },
  { to: "/alerts", label: "Alertes", icon: Bell },
  { to: "/reports", label: "Rapports", icon: ClipboardList },
];

const pageNames: Record<string, string> = {
  "/": "Dashboard",
  "/image-detection": "Image Detection",
  "/sites": "Sites",
  "/history": "Historique",
  "/users": "Utilisateurs",
  "/statistics": "Statistiques",
  "/alerts": "Alertes",
  "/reports": "Rapports",
};

export function AppLayout() {
  const [apiOnline, setApiOnline] = useState<boolean | null>(null);
  const [user, setUser] = useState<UserInfo | null>(null);
  const [authChecked, setAuthChecked] = useState(false);
  const [menuOpen, setMenuOpen] = useState(false);
  const location = useLocation();
  const navigate = useNavigate();

  useEffect(() => {
    let alive = true;
    api.health().then((result) => alive && setApiOnline(result.status === "ok")).catch(() => alive && setApiOnline(false));
    if (!sessionStorage.getItem("safesite_token")) { setAuthChecked(true); return () => { alive = false; }; }
    api.me().then((profile) => alive && setUser(profile)).catch(() => {
      sessionStorage.removeItem("safesite_token"); if (alive) setUser(null);
    }).finally(() => alive && setAuthChecked(true));
    return () => { alive = false; };
  }, []);

  if (!authChecked) return <div className="route-loading">Vérification de la session…</div>;
  if (!user) return <Navigate to="/login" replace state={{ from: location.pathname }} />;
  const visibleNav = user.role === "admin" ? [...nav, { to: "/users", label: "Utilisateurs", icon: Users }] : nav;
  function logout() { sessionStorage.removeItem("safesite_token"); setUser(null); navigate("/login"); }

  return (
    <div className="app-shell">
      {menuOpen && <button className="mobile-scrim" aria-label="Fermer le menu" onClick={() => setMenuOpen(false)} />}
      <aside className={`sidebar ${menuOpen ? "sidebar-open" : ""}`}>
        <div className="brand-lockup">
          <div className="brand-mark"><ShieldCheck size={27} strokeWidth={2.3} /><HardHat className="brand-hardhat" size={14} /></div>
          <div><div className="brand-name">SafeSite <span>AI</span></div><div className="brand-caption">CONSTRUCTION SAFETY</div></div>
          <button className="mobile-close" onClick={() => setMenuOpen(false)} aria-label="Fermer"><X size={19} /></button>
        </div>
        <div className="workspace-label">WORKSPACE</div>
        <nav className="side-nav" aria-label="Navigation principale">
          {visibleNav.map(({ to, label, icon: Icon, end }) => (
            <NavLink key={to} to={to} end={end} className={({ isActive }) => `nav-link ${isActive ? "nav-active" : ""}`} onClick={() => setMenuOpen(false)}>
              <Icon size={18} strokeWidth={1.8} /><span>{label}</span>{label === "Alertes" && <span className="nav-dot" />}
            </NavLink>
          ))}
        </nav>
        <div className="sidebar-bottom">
          <NavLink to="/sites" className="site-card"><div className="site-icon"><HardHat size={18} /></div><div className="site-copy"><strong>Gestion des sites</strong><span>Données de votre compte</span></div></NavLink>
          <div className="profile-row"><div className="avatar">{user.display_name.slice(0, 2).toUpperCase()}</div><div className="profile-copy"><strong>{user.display_name}</strong><span>{user.role === "admin" ? "Administrateur" : "Opérateur"}</span></div><button className="row-action" aria-label="Se déconnecter" onClick={logout}><LogOut size={16} /></button></div>
        </div>
      </aside>

      <div className="main-shell">
        <header className="topbar">
          <button className="mobile-menu" aria-label="Ouvrir le menu" onClick={() => setMenuOpen(true)}><Menu size={21} /></button>
          <div className="crumb"><span>SafeSite AI</span><span className="crumb-slash">/</span><strong>{pageNames[location.pathname] || "Dashboard"}</strong></div>
          <div className="topbar-right">
            <div className={`api-pill ${apiOnline ? "api-ok" : apiOnline === false ? "api-offline" : "api-checking"}`}><span />{apiOnline ? "API connectée" : apiOnline === false ? "API hors ligne" : "Vérification API"}</div>
            <button className="icon-button" aria-label="Activité"><Activity size={18} /></button>
            <div className="top-avatar">SA</div>
          </div>
        </header>
        <main className="page-content"><Outlet /></main>
      </div>
    </div>
  );
}
