export interface ModelInfo {
  status: string;
  model_name: string;
  task: string;
  weights_file: string;
  num_classes: number;
  classes: string[];
  device: string;
}

export interface DetectionItem {
  class_id: number;
  class_name: string;
  confidence: number;
  bbox_xyxy: number[];
}

export interface ImageDetectionResult {
  analysis_id: number;
  site_id: number;
  filename: string;
  image_width: number;
  image_height: number;
  inference_ms: number;
  detection_count: number;
  counts_by_class: Record<string, number>;
  detections: DetectionItem[];
  assessments: SafetyAssessment[];
  annotated_image_base64: string;
  annotated_image_mime_type: string;
}

export interface SafetyAssessment {
  person_index: number;
  person_confidence: number;
  bbox_xyxy: number[];
  equipment: { Hardhat: boolean; "Safety Vest": boolean };
  status: "conforme" | "a_verifier";
  reason: string;
  track_id?: number | null;
}

export interface UserInfo { id: number; email: string; display_name: string; role: "admin" | "operator"; active: boolean; }
export interface AuthResponse { access_token: string; token_type: string; user: UserInfo; }
export interface SiteInfo { id: number; name: string; address: string | null; description: string | null; active: boolean; created_at: string; }
export interface AnalysisInfo {
  id: number; site_id: number; user_id: number; source_name: string; media_type: "image" | "camera";
  status: string; total_detections: number; unique_persons: number; counts_by_class: Record<string, number>;
  result: Record<string, any>; annotated_path: string | null; created_at: string; ended_at: string | null;
}
export interface AlertInfo {
  id: number; site_id: number; site_name: string; analysis_id: number; track_id: number | null;
  reason: string; status: "pending" | "verified"; created_at: string; reviewed_at: string | null;
}
export interface DashboardSummary {
  analysis_count: number; detection_count: number; observed_people: number; verified_people: number;
  people_to_check: number; pending_alerts: number; active_sites: number; by_class: Record<string, number>;
  timeline: { date: string; analyses: number }[]; recent_analyses: AnalysisInfo[];
}
export interface CameraFrameResult {
  session_id: number; detections: (DetectionItem & { track_id: number | null })[];
  assessments: SafetyAssessment[]; counts_by_class: Record<string, number>; unique_persons: number;
  unique_track_ids: number[]; alerts_created: number; annotated_image_base64: string;
  frame_width: number; frame_height: number;
}
