export interface Detection {
  label: string;
  category: string;
  confidence: number;
  bbox: [number, number, number, number];
  /** Flat polygon [x0,y0, x1,y1, ...] in backend frame coords (640×480) */
  contour?: number[];
}

export interface ClipResult {
  label: string;
  confidence: number;
}

export interface FurnitureItem {
  label: string;
  original: string;
  position: string;
  zone: string;
  size: string;
  area_pct: number;
  confidence: number;
}

export interface SceneAnalysis {
  yolo: {
    detections: Detection[];
    counts: Record<string, number>;
    total: number;
    frame_w?: number;
    frame_h?: number;
  };
  clip: {
    scene_type:  ClipResult | null;
    weather:     ClipResult | null;
    time_of_day: ClipResult | null;
    lighting:    ClipResult | null;
  };
  scene: {
    religious_structures: ClipResult | null;
    building_type:        ClipResult | null;
    natural_features:     ClipResult | null;
    road_condition:       ClipResult | null;
    celestial:            ClipResult | null;
  };
  environment: {
    // Core
    scene_context: string;
    brightness: number;
    visibility: string;
    dominant_colors: string[];
    // Sky / atmosphere
    sky_color: string;
    sky_pct: number;
    cloud_coverage_pct: number;
    rain_likelihood: string;
    fog_density: string;
    snow_coverage_pct: number;
    // Celestial
    sun_visible: boolean;
    moon_visible: boolean;
    // Ground cover
    greenery_pct: number;
    water_body_pct: number;
    sand_rock_pct: number;
    // Built / density
    urban_density: string;
    crowd_density: string;
    traffic_density: string;
    road_condition: string;
    construction_detected: boolean;
    cleanliness_score: number;
  };
  spatial: {
    room_type: string;
    room_type_confidence: number;
    estimated_width_m: number;
    estimated_depth_m: number;
    estimated_height_m: number;
    floor_pct: number;
    wall_pct: number;
    ceiling_pct: number;
    horizon_y: number;
    perspective_lines: number;
    furniture: FurnitureItem[];
    spatial_summary: string;
    dominant_surface: string;
  };
  description: string;
  processing_ms: number;
  frame_number: number;
  rendered_frame_b64?: string;
  error?: string;
}
