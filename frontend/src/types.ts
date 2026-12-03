export interface BoundingBox {
  x: number;
  y: number;
  w: number;
  h: number;
}

export interface LatencyBreakdown {
  detection?: number | null;
  preprocessing?: number | null;
  inference?: number | null;
  postprocess?: number | null;
  total: number;
}

export interface DetectedFaceExpression {
  bounding_box: BoundingBox;
  predicted_expression: string;
  dominant_emotion: string;
  confidence: number;
  emoji: string;
  probabilities: Record<string, number>;
}

export interface PredictionResponse {
  success: boolean;
  disclaimer: string;
  faces_detected: number;
  predicted_expression: string | null;
  confidence: number | null;
  probabilities: Record<string, number>;
  faces: DetectedFaceExpression[];
  latency_breakdown_ms: LatencyBreakdown;
}

export interface HealthResponse {
  status: string;
  version: string;
  device: string;
  runtime: string;
  model_type: string;
  face_detector_backend: string;
  model_loaded: boolean;
  weights_path: string;
  target_latency_ms: number;
  sample_inference_ms?: number | null;
}
