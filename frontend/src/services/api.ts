import type { AlertInfo, AnalysisInfo, AuthResponse, CameraFrameResult, DashboardSummary, ImageDetectionResult, ModelInfo, SiteInfo, UserInfo } from "../types";

const API_BASE = (import.meta.env.VITE_API_URL || "http://127.0.0.1:8000/api").replace(/\/$/, "");

async function parseResponse<T>(response: Response): Promise<T> {
  if (!response.ok) {
    let detail = `API error (${response.status})`;
    try {
      const body = await response.json();
      detail = body.detail || detail;
    } catch {
      // Keep the status-based message when the server did not send JSON.
    }
    throw new Error(detail);
  }
  return response.json() as Promise<T>;
}

function authHeaders(): HeadersInit {
  const token = sessionStorage.getItem("safesite_token");
  return token ? { Authorization: `Bearer ${token}` } : {};
}

async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  const headers = new Headers(init.headers);
  new Headers(authHeaders()).forEach((value, key) => headers.set(key, value));
  return parseResponse(await fetch(`${API_BASE}${path}`, { ...init, headers }));
}

export const api = {
  baseUrl: API_BASE,
  async health(): Promise<{ status: string; service: string }> {
    return parseResponse(await fetch(`${API_BASE}/health`));
  },
  async setupStatus(): Promise<{ admin_exists: boolean }> { return request("/auth/setup-status"); },
  async bootstrap(body: { email: string; password: string; display_name: string }): Promise<AuthResponse> {
    return request("/auth/bootstrap", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  },
  async login(body: { email: string; password: string }): Promise<AuthResponse> {
    return request("/auth/login", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  },
  async me(): Promise<UserInfo> { return request("/auth/me"); },
  async sites(includeInactive = false): Promise<SiteInfo[]> { return request(`/sites${includeInactive ? "?include_inactive=true" : ""}`); },
  async createSite(body: Pick<SiteInfo, "name" | "address" | "description">): Promise<SiteInfo> {
    return request("/sites", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  },
  async updateSite(id: number, body: Partial<Pick<SiteInfo, "name" | "address" | "description" | "active">>): Promise<SiteInfo> {
    return request(`/sites/${id}`, { method: "PATCH", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  },
  async deleteSite(id: number): Promise<void> { await request(`/sites/${id}`, { method: "DELETE" }); },
  async dashboard(): Promise<DashboardSummary> { return request("/dashboard/summary"); },
  async history(params = ""): Promise<AnalysisInfo[]> { return request(`/history${params}`); },
  async alerts(params = ""): Promise<AlertInfo[]> { return request(`/alerts${params}`); },
  async verifyAlert(id: number): Promise<AlertInfo> { return request(`/alerts/${id}/verify`, { method: "PATCH" }); },
  async createUser(body: { email: string; password: string; display_name: string; role: "admin" | "operator" }): Promise<UserInfo> {
    return request("/auth/users", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  },
  async users(): Promise<UserInfo[]> { return request("/auth/users"); },
  async setUserActive(id: number, active: boolean): Promise<UserInfo> { return request(`/auth/users/${id}/active?active=${active}`, { method: "PATCH" }); },
  async modelInfo(): Promise<ModelInfo> {
    return request("/model/info");
  },
  async detectImage(file: File, confidence: number, imageSize: number, siteId: number): Promise<ImageDetectionResult> {
    const form = new FormData();
    form.append("file", file);
    form.append("confidence", String(confidence));
    form.append("image_size", String(imageSize));
    form.append("site_id", String(siteId));
    return request("/detection/image", { method: "POST", body: form });
  },
  async startCamera(site_id: number, confidence = 0.25, image_size = 416): Promise<{ session_id: number; status: string; unique_persons: number }> {
    return request("/camera/sessions", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ site_id, confidence, image_size }) });
  },
  async cameraFrame(sessionId: number, frame: Blob): Promise<CameraFrameResult> {
    const form = new FormData(); form.append("file", frame, "webcam-frame.jpg");
    return request(`/camera/sessions/${sessionId}/frame`, { method: "POST", body: form });
  },
  async stopCamera(sessionId: number): Promise<{ session_id: number; status: string; unique_persons: number }> {
    return request(`/camera/sessions/${sessionId}/stop`, { method: "POST" });
  },
  async report(path: "csv" | "pdf", siteId?: number): Promise<Blob> {
    const query = siteId ? `?site_id=${siteId}` : "";
    const response = await fetch(`${API_BASE}/reports/analyses.${path}${query}`, { headers: authHeaders() });
    if (!response.ok) return parseResponse(response);
    return response.blob();
  },
  annotatedUrl(id: number): string { return `${API_BASE}/history/${id}/annotated`; },
  async annotated(id: number): Promise<Blob> {
    const response = await fetch(`${API_BASE}/history/${id}/annotated`, { headers: authHeaders() });
    if (!response.ok) return parseResponse(response);
    return response.blob();
  },
};
