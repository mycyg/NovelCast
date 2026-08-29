export type AdaptationMode = "audiobook" | "faithful" | "dramatic" | "custom";
export type ReviewMode = "automatic" | "key_gates" | "scene" | "custom";
export type JobStatus = "pending" | "running" | "waiting_review" | "succeeded" | "failed" | "cancelled" | "stale";

export interface ProviderConfig {
  id: string;
  kind: "llm" | "embedding" | "tts" | "music" | "sfx" | "asr" | "enhancement";
  adapter: string;
  model: string;
  base_url?: string;
  secret_ref?: string;
  enabled: boolean;
  options: Record<string, unknown>;
}

export interface ProjectConfig {
  title: string;
  author?: string;
  language: string;
  adaptation_mode: AdaptationMode;
  review_mode: ReviewMode;
  narration_ratio: number;
  compression_ratio: number;
  target_minutes?: number;
  dialogue_density: number;
  providers: ProviderConfig[];
}

export interface Project {
  id: string;
  config: ProjectConfig;
  created_at: string;
  updated_at: string;
  chapter_count: number;
  status: string;
}

export interface SourceRef {
  id: string;
  chapter_id: string;
  ordinal: number;
  text: string;
  source_file: string;
  start_offset: number;
  end_offset: number;
}

export interface Chapter {
  id: string;
  ordinal: number;
  title: string;
  source_text: string;
  summary?: string;
  status: string;
  content_revision: number;
  audio_revision: number;
  source_refs: SourceRef[];
}

export interface VoiceProfile {
  id: string;
  mode: "designed" | "preset" | "cloned";
  provider_id: string;
  model_revision: string;
  seed: number;
  reference_text?: string;
  reference_file_hash?: string;
  design_prompt_hash?: string;
  provenance?: string;
  preset_name?: string;
  performance_refs: Record<string, string>;
  approved: boolean;
}

export interface CharacterIdentity {
  id: string;
  name: string;
  aliases: string[];
  identity_type: "default" | "embodied" | "inner_self" | "cover" | "historical" | "transformation" | "other";
  description: string;
  presentation?: string;
  voice_direction?: string;
  active_from_chapter?: number;
  active_to_chapter?: number;
  revealed_in_chapter?: number;
  evidence_refs: string[];
  voice_profile?: VoiceProfile;
}

export interface Character {
  id: string;
  name: string;
  aliases: string[];
  role: string;
  age_impression?: string;
  vocal_range?: string;
  pace?: string;
  accent?: string;
  temperament?: string;
  forbidden_traits: string[];
  description: string;
  current_state: Record<string, unknown>;
  identities: CharacterIdentity[];
  voice_profile?: VoiceProfile;
  revision: number;
}

export interface DialogueLine {
  id: string;
  kind: "narration" | "dialogue" | "inner_voice" | "voiceover";
  speaker_id: string;
  speaker_name: string;
  identity_id: string;
  identity_name: string;
  text: string;
  performance: string;
  source_refs: string[];
  bridge: boolean;
  pause_after_ms: number;
}

export interface Scene {
  id: string;
  title: string;
  location: string;
  time_hint: string;
  dramatic_goal: string;
  lines: DialogueLine[];
  source_refs: string[];
}

export interface ChapterPlan {
  chapter_id: string;
  title: string;
  strategy: AdaptationMode;
  target_minutes: number;
  synopsis: string;
  scenes: Scene[];
  context_evidence: string[];
}

export interface RetrievalReceipt {
  chapter_id: string;
  strategy: string;
  plan: {
    goal: string;
    probes: Array<{ query: string; reason: string }>;
    semantic_query: string;
  };
  rounds: number;
  candidate_count: number;
  rejected_candidate_count: number;
  selected: Array<{
    source_ref: string;
    chapter_id: string;
    chapter_ordinal: number;
    chapter_title: string;
    excerpt: string;
    channels: Array<"grep" | "hybrid">;
    matched_probes: string[];
    score: number;
    reason: string;
  }>;
  stop_reason: string;
}

export interface AudioCue {
  id: string;
  scene_id: string;
  line_id?: string;
  kind: "narration" | "dialogue" | "inner_voice" | "voiceover" | "music" | "sfx" | "ambience";
  prompt: string;
  start_ms: number;
  duration_ms: number;
  clip_start_ms?: number;
  acoustic_onset_offset_ms?: number;
  first_word_offset_ms?: number;
  last_word_offset_ms?: number;
  pre_roll_ms: number;
  post_roll_ms: number;
  pause_after_ms: number;
  gain_db: number;
  fade_in_ms: number;
  fade_out_ms: number;
  duck_under_dialogue: boolean;
  seed: number;
  asset_id?: string;
  speaker_id?: string;
  speaker_name?: string;
  identity_id?: string;
  identity_name?: string;
}

export interface ScoreTake {
  id: string;
  asset_id: string;
  duration_ms: number;
  seed: number;
  sha256: string;
  role: "primary" | "continuation" | "variation" | "reprise";
  review_required: boolean;
}

export interface ScoreAssemblySegment {
  id: string;
  take_id: string;
  timeline_start_ms: number;
  timeline_end_ms: number;
  source_start_ms: number;
  source_end_ms: number;
  crossfade_in_ms: number;
  tempo_ratio: number;
  reused: boolean;
}

export interface ScoreReel {
  id: string;
  start_ms: number;
  end_ms: number;
  scene_ids: string[];
  theme_id: string;
  material_strategy: "new" | "variation" | "reuse" | "continue";
  take_target_ms: number;
  purpose: "establish" | "dialogue_bed" | "transition" | "theme" | "climax" | "outro";
  prompt: string;
  negative_prompt: string;
  lyrics: string;
  seed: number;
  fade_in_ms: number;
  fade_out_ms: number;
  asset_id?: string;
  takes: ScoreTake[];
  assembly: ScoreAssemblySegment[];
}

export interface ChapterScorePlan {
  chapter_id: string;
  duration_ms: number;
  theme_revision: string;
  reels: ScoreReel[];
}

export interface MusicCoverageReport {
  total_duration_ms: number;
  covered_duration_ms: number;
  coverage_ratio: number;
  max_gap_ms: number;
  gaps: Array<[number, number]>;
  passed: boolean;
}

export interface ChapterOutputs {
  plan?: ChapterPlan;
  cue_sheet?: {
    chapter_id: string;
    content_revision?: number;
    audio_revision?: number;
    cues: AudioCue[];
    target_lufs: number;
    true_peak_dbtp: number;
    master_path?: string;
    stem_paths?: string[];
    manifest_path?: string;
    score_plan?: ChapterScorePlan;
    music_coverage?: MusicCoverageReport;
  };
  continuity?: { passed: boolean; issues: Array<{ severity: string; code: string; message: string }> };
  memory_delta?: MemoryDelta;
  retrieval?: RetrievalReceipt;
}

export interface CharacterCardChange {
  action: "add" | "update";
  character_id: string;
  base_revision?: number;
  proposed_card: Character;
  evidence_refs: string[];
  reason: string;
}

export interface MemoryDelta {
  chapter_id: string;
  facts_added: Array<Record<string, unknown>>;
  facts_changed: Array<Record<string, unknown>>;
  timeline_events: Array<Record<string, unknown>>;
  threads_opened: Array<Record<string, unknown>>;
  threads_closed: string[];
  character_updates: Record<string, Record<string, unknown>>;
  character_card_changes: CharacterCardChange[];
}

export interface Job {
  id: string;
  project_id: string;
  kind: string;
  status: JobStatus;
  chapter_id?: string;
  progress: number;
  stage: string;
  detail?: {
    phase: string;
    message: string;
    current?: number;
    total?: number;
    elapsed_seconds?: number;
    eta_seconds?: number;
    retry?: number;
    heartbeat_at: string;
    metadata: Record<string, unknown>;
  };
  result?: Record<string, unknown>;
  error?: string;
  created_at: string;
  updated_at: string;
}

export interface ModelEntry {
  id: string;
  name: string;
  provider_kind: string;
  repository: string;
  revision: string;
  license: string;
  gated: boolean;
  community_backend?: boolean;
  estimated_download_gb: number;
  estimated_memory_gb: number;
  roles: string[];
  notes: string;
  installed: boolean;
  install_path?: string;
  license_accepted: boolean;
  state: string;
  download_source?: "modelscope" | "huggingface";
  error?: string;
}

export interface ServiceSession {
  baseUrl: string;
  token: string;
}
