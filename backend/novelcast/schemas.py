from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


def utc_now() -> datetime:
    return datetime.now(UTC)


class AdaptationMode(StrEnum):
    AUDIOBOOK = "audiobook"
    FAITHFUL = "faithful"
    DRAMATIC = "dramatic"
    CUSTOM = "custom"


class ReviewMode(StrEnum):
    AUTOMATIC = "automatic"
    KEY_GATES = "key_gates"
    SCENE = "scene"
    CUSTOM = "custom"


class JobStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    WAITING_REVIEW = "waiting_review"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"
    STALE = "stale"


class JobKind(StrEnum):
    ANALYZE_BOOK = "analyze_book"
    GENERATE_CHAPTER = "generate_chapter"
    GENERATE_SCENE = "generate_scene"
    CAST_VOICE = "cast_voice"
    EXPORT_PROJECT = "export_project"


class ProviderKind(StrEnum):
    LLM = "llm"
    EMBEDDING = "embedding"
    TTS = "tts"
    MUSIC = "music"
    SFX = "sfx"
    ASR = "asr"
    ENHANCEMENT = "enhancement"


class BaseSchema(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)


class ProviderConfig(BaseSchema):
    id: str
    kind: ProviderKind
    adapter: str
    model: str
    base_url: str | None = None
    secret_ref: str | None = None
    enabled: bool = True
    options: dict[str, Any] = Field(default_factory=dict)


class ProjectConfig(BaseSchema):
    title: str
    author: str | None = None
    language: str = "zh-CN"
    adaptation_mode: AdaptationMode = AdaptationMode.FAITHFUL
    review_mode: ReviewMode = ReviewMode.KEY_GATES
    narration_ratio: float = Field(default=0.28, ge=0, le=1)
    compression_ratio: float = Field(default=0.68, gt=0, le=1)
    target_minutes: int | None = Field(default=None, ge=1, le=240)
    dialogue_density: float = Field(default=0.62, ge=0, le=1)
    providers: list[ProviderConfig] = Field(default_factory=list)


class ProjectSummary(BaseSchema):
    id: str
    config: ProjectConfig
    created_at: datetime
    updated_at: datetime
    chapter_count: int = 0
    status: str = "ready"


class SourceRef(BaseSchema):
    id: str
    chapter_id: str
    ordinal: int
    text: str
    source_file: str
    start_offset: int
    end_offset: int


class Chapter(BaseSchema):
    id: str
    ordinal: int
    title: str
    source_text: str
    summary: str | None = None
    status: str = "imported"
    content_revision: int = 1
    audio_revision: int = 0
    source_refs: list[SourceRef] = Field(default_factory=list)


class VoiceProfile(BaseSchema):
    id: str
    mode: Literal["designed", "preset", "cloned"] = "designed"
    provider_id: str = "fake-tts"
    model_revision: str = "pending"
    seed: int = 0
    reference_text: str | None = None
    reference_file_hash: str | None = None
    design_prompt_hash: str | None = None
    provenance: str | None = None
    preset_name: str | None = None
    performance_refs: dict[str, str] = Field(default_factory=dict)
    approved: bool = False


class CharacterIdentity(BaseSchema):
    id: str
    name: str
    aliases: list[str] = Field(default_factory=list)
    identity_type: Literal[
        "default",
        "embodied",
        "inner_self",
        "cover",
        "historical",
        "transformation",
        "other",
    ] = "default"
    description: str = ""
    presentation: str | None = None
    voice_direction: str | None = None
    active_from_chapter: int | None = Field(default=None, ge=1)
    active_to_chapter: int | None = Field(default=None, ge=1)
    revealed_in_chapter: int | None = Field(default=None, ge=1)
    evidence_refs: list[str] = Field(default_factory=list)
    voice_profile: VoiceProfile | None = None


class CharacterCard(BaseSchema):
    id: str
    name: str
    aliases: list[str] = Field(default_factory=list)
    role: str = "supporting"
    age_impression: str | None = None
    vocal_range: str | None = None
    pace: str | None = None
    accent: str | None = None
    temperament: str | None = None
    forbidden_traits: list[str] = Field(default_factory=list)
    description: str = ""
    current_state: dict[str, Any] = Field(default_factory=dict)
    identities: list[CharacterIdentity] = Field(default_factory=list)
    voice_profile: VoiceProfile | None = None
    revision: int = 1


class DialogueLine(BaseSchema):
    id: str
    kind: Literal["narration", "dialogue", "inner_voice", "voiceover"]
    speaker_id: str
    speaker_name: str
    identity_id: str
    identity_name: str
    text: str
    performance: str = "neutral"
    source_refs: list[str] = Field(default_factory=list)
    bridge: bool = False
    pause_after_ms: int = Field(default=250, ge=0, le=10_000)

    @model_validator(mode="before")
    @classmethod
    def infer_legacy_kind(cls, value: Any) -> Any:
        """Read scripts created before line kind became an explicit field."""
        if not isinstance(value, dict):
            return value
        migrated = dict(value)
        speaker = str(migrated.get("speaker_id", migrated.get("speaker_name", ""))).casefold()
        narrator_tokens = {
            "narrator",
            "旁白",
            "env",
            "环境",
            "环境声",
            "ambience",
            "environment",
            "sfx",
            "音效",
        }
        migrated.setdefault("kind", "narration" if speaker in narrator_tokens else "dialogue")
        default_identity = (
            "narrator-default" if speaker in narrator_tokens else f"{speaker}:default"
        )
        migrated.setdefault("identity_id", default_identity)
        migrated.setdefault(
            "identity_name",
            "旁白" if speaker in narrator_tokens else str(migrated.get("speaker_name", "默认身份")),
        )
        return migrated

    @field_validator("source_refs")
    @classmethod
    def source_or_bridge(cls, value: list[str], info: Any) -> list[str]:
        if not value and not info.data.get("bridge", False):
            # The bridge field may be validated later because of field order; final
            # pipeline validation repeats this invariant before persistence.
            return value
        return value


class Scene(BaseSchema):
    id: str
    title: str
    location: str = ""
    time_hint: str = ""
    dramatic_goal: str = ""
    lines: list[DialogueLine] = Field(default_factory=list)
    source_refs: list[str] = Field(default_factory=list)


class ChapterPlan(BaseSchema):
    chapter_id: str
    title: str
    strategy: AdaptationMode
    target_minutes: int
    synopsis: str
    scenes: list[Scene]
    context_evidence: list[str] = Field(default_factory=list)


class SpeechTimingQa(BaseSchema):
    line_id: str
    raw_duration_ms: int = Field(ge=0)
    effective_speech_ms: int = Field(ge=0)
    raw_leading_silence_ms: int = Field(ge=0)
    raw_trailing_silence_ms: int = Field(ge=0)
    acoustic_onset_ms: int = Field(ge=0)
    first_word_ms: int = Field(ge=0)
    last_word_ms: int = Field(ge=0)
    normalized_acoustic_onset_ms: int = Field(ge=0)
    normalized_first_word_ms: int = Field(ge=0)
    normalized_last_word_ms: int = Field(ge=0)
    pre_roll_ms: int = Field(ge=0)
    post_roll_ms: int = Field(ge=0)
    trimmed_start_ms: int = Field(ge=0)
    trimmed_end_ms: int = Field(ge=0)
    padded_start_ms: int = Field(ge=0)
    padded_end_ms: int = Field(ge=0)
    threshold_dbfs: float
    confidence: float = Field(ge=0, le=1)
    action: Literal["unchanged", "padded", "trimmed", "trimmed_and_padded", "regenerated"]
    engine: str


class TtsGenerationResult(BaseSchema):
    line_id: str
    finish_reason: Literal[
        "eos",
        "premature_eos",
        "max_tokens",
        "first_token_timeout",
        "stall_timeout",
        "wall_timeout",
        "cancelled",
        "worker_crash",
        "audio_validation_failed",
    ] = "eos"
    attempt: int = Field(default=1, ge=1)
    seed: int = 0
    expected_duration_ms: int = Field(ge=0)
    max_audio_ms: int = Field(ge=0)
    raw_duration_ms: int = Field(ge=0)
    effective_speech_ms: int = Field(ge=0)
    max_tokens: int = Field(ge=1, le=384)
    eos_seen: bool = True
    model_revision: str = "unknown"
    retry_reason: str | None = None
    qa_override: bool = False
    qa_warning: str | None = None


class ScoreTake(BaseSchema):
    id: str
    asset_id: str
    duration_ms: int = Field(gt=0)
    seed: int = 0
    sha256: str
    role: Literal["primary", "continuation", "variation", "reprise"] = "primary"
    review_required: bool = False


class ScoreAssemblySegment(BaseSchema):
    id: str
    take_id: str
    timeline_start_ms: int = Field(ge=0)
    timeline_end_ms: int = Field(gt=0)
    source_start_ms: int = Field(default=0, ge=0)
    source_end_ms: int = Field(gt=0)
    crossfade_in_ms: int = Field(default=0, ge=0)
    tempo_ratio: float = Field(default=1.0, ge=0.5, le=2.0)
    reused: bool = False

    @model_validator(mode="after")
    def valid_intervals(self) -> ScoreAssemblySegment:
        if self.timeline_end_ms <= self.timeline_start_ms:
            raise ValueError("Score assembly segment timeline interval is invalid")
        if self.source_end_ms <= self.source_start_ms:
            raise ValueError("Score assembly segment source interval is invalid")
        return self


class ScoreReel(BaseSchema):
    id: str
    start_ms: int = Field(ge=0)
    end_ms: int = Field(gt=0)
    scene_ids: list[str] = Field(default_factory=list)
    theme_id: str = "chapter-main"
    material_strategy: Literal["new", "variation", "reuse", "continue"] = "new"
    take_target_ms: int = Field(default=42_000, ge=25_000, le=60_000)
    purpose: Literal[
        "establish",
        "dialogue_bed",
        "transition",
        "theme",
        "climax",
        "outro",
    ] = "dialogue_bed"
    prompt: str
    negative_prompt: str
    lyrics: str
    seed: int = 0
    fade_in_ms: int = Field(default=0, ge=0)
    fade_out_ms: int = Field(default=0, ge=0)
    asset_id: str | None = None
    takes: list[ScoreTake] = Field(default_factory=list)
    assembly: list[ScoreAssemblySegment] = Field(default_factory=list)

    @model_validator(mode="after")
    def valid_interval(self) -> ScoreReel:
        if self.end_ms <= self.start_ms:
            raise ValueError("Score reel end must follow its start")
        return self


class ChapterScorePlan(BaseSchema):
    chapter_id: str
    duration_ms: int = Field(gt=0)
    theme_revision: str
    reels: list[ScoreReel] = Field(default_factory=list)


class MusicCoverageReport(BaseSchema):
    total_duration_ms: int = Field(gt=0)
    covered_duration_ms: int = Field(ge=0)
    coverage_ratio: float = Field(ge=0, le=1)
    max_gap_ms: int = Field(ge=0)
    gaps: list[tuple[int, int]] = Field(default_factory=list)
    passed: bool


class GenerationProgressEvent(BaseSchema):
    phase: str
    message: str
    current: int | None = Field(default=None, ge=0)
    total: int | None = Field(default=None, ge=0)
    elapsed_seconds: float | None = Field(default=None, ge=0)
    eta_seconds: float | None = Field(default=None, ge=0)
    retry: int | None = Field(default=None, ge=0)
    heartbeat_at: datetime = Field(default_factory=utc_now)
    metadata: dict[str, Any] = Field(default_factory=dict)


class AudioCue(BaseSchema):
    id: str
    scene_id: str
    line_id: str | None = None
    kind: Literal[
        "narration",
        "dialogue",
        "inner_voice",
        "voiceover",
        "music",
        "sfx",
        "ambience",
    ]
    prompt: str
    start_ms: int = Field(ge=0)
    duration_ms: int = Field(gt=0)
    clip_start_ms: int | None = Field(default=None, ge=0)
    acoustic_onset_offset_ms: int | None = Field(default=None, ge=0)
    first_word_offset_ms: int | None = Field(default=None, ge=0)
    last_word_offset_ms: int | None = Field(default=None, ge=0)
    pre_roll_ms: int = Field(default=0, ge=0)
    post_roll_ms: int = Field(default=0, ge=0)
    pause_after_ms: int = Field(default=0, ge=0)
    gain_db: float = 0
    fade_in_ms: int = 0
    fade_out_ms: int = 0
    duck_under_dialogue: bool = False
    seed: int = 0
    asset_id: str | None = None
    speaker_id: str | None = None
    speaker_name: str | None = None
    identity_id: str | None = None
    identity_name: str | None = None


class CueSheet(BaseSchema):
    chapter_id: str
    content_revision: int | None = None
    audio_revision: int | None = None
    sample_rate: int = 48_000
    bit_depth: int = 24
    cues: list[AudioCue]
    target_lufs: float = -16
    true_peak_dbtp: float = -1
    master_path: str | None = None
    stem_paths: list[str] = Field(default_factory=list)
    manifest_path: str | None = None
    score_plan: ChapterScorePlan | None = None
    music_coverage: MusicCoverageReport | None = None


class CharacterCardChange(BaseSchema):
    action: Literal["add", "update"]
    character_id: str
    base_revision: int | None = Field(default=None, ge=1)
    proposed_card: CharacterCard
    evidence_refs: list[str] = Field(default_factory=list)
    reason: str = "本章原文补充角色档案"


class MemoryDelta(BaseSchema):
    chapter_id: str
    facts_added: list[dict[str, Any]] = Field(default_factory=list)
    facts_changed: list[dict[str, Any]] = Field(default_factory=list)
    timeline_events: list[dict[str, Any]] = Field(default_factory=list)
    threads_opened: list[dict[str, Any]] = Field(default_factory=list)
    threads_closed: list[str] = Field(default_factory=list)
    character_updates: dict[str, dict[str, Any]] = Field(default_factory=dict)
    character_card_changes: list[CharacterCardChange] = Field(default_factory=list)


class ContinuityIssue(BaseSchema):
    severity: Literal["warning", "error"]
    code: str
    message: str
    evidence_refs: list[str] = Field(default_factory=list)


class ContinuityReport(BaseSchema):
    chapter_id: str
    passed: bool
    checked_at: datetime = Field(default_factory=utc_now)
    issues: list[ContinuityIssue] = Field(default_factory=list)


class Artifact(BaseSchema):
    kind: str
    path: str
    sha256: str
    size_bytes: int


class ArtifactManifest(BaseSchema):
    project_id: str
    chapter_id: str | None = None
    generated_at: datetime = Field(default_factory=utc_now)
    application_version: str = "0.1.0"
    providers: list[dict[str, Any]] = Field(default_factory=list)
    artifacts: list[Artifact] = Field(default_factory=list)
    licenses: list[dict[str, str]] = Field(default_factory=list)


class Job(BaseSchema):
    id: str
    project_id: str
    kind: JobKind
    status: JobStatus
    chapter_id: str | None = None
    scene_id: str | None = None
    progress: float = Field(default=0, ge=0, le=1)
    stage: str = "queued"
    detail: GenerationProgressEvent | None = None
    input_hash: str
    payload: dict[str, Any] = Field(default_factory=dict)
    result: dict[str, Any] | None = None
    error: str | None = None
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)


class ImportRequest(BaseSchema):
    path: str
    config: ProjectConfig | None = None


class ImportResult(BaseSchema):
    project: ProjectSummary
    chapters: list[Chapter]
    warnings: list[str] = Field(default_factory=list)


class GenerateChapterRequest(BaseSchema):
    chapter_id: str
    force: bool = False
    scope: Literal["full", "script", "audio"] = "full"


class ApproveRequest(BaseSchema):
    revision_note: str = "Approved"


class CharacterPatch(BaseSchema):
    name: str | None = None
    aliases: list[str] | None = None
    role: str | None = None
    age_impression: str | None = None
    vocal_range: str | None = None
    pace: str | None = None
    accent: str | None = None
    temperament: str | None = None
    forbidden_traits: list[str] | None = None
    description: str | None = None
    current_state: dict[str, Any] | None = None
    identities: list[CharacterIdentity] | None = None
    voice_profile: VoiceProfile | None = None


class VoiceAuditionRequest(BaseSchema):
    identity_id: str | None = None
    description: str = Field(min_length=3, max_length=1000)
    reference_text: str = Field(min_length=1, max_length=500)
    candidates: int = Field(default=3, ge=1, le=6)


class DirectorChatRequest(BaseSchema):
    message: str


class DirectorToolCall(BaseSchema):
    name: str
    arguments: dict[str, Any]
    result: dict[str, Any] | None = None


class DirectorChatResponse(BaseSchema):
    message: str
    tool_calls: list[DirectorToolCall] = Field(default_factory=list)


class HealthReport(BaseSchema):
    status: Literal["ok", "degraded"]
    version: str
    database: bool
    ffmpeg: bool
    calibre: bool
    tesseract: bool
    platform: str
