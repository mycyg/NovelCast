from __future__ import annotations

import array
import hashlib
import math
import shutil
import struct
import subprocess
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

SAMPLE_RATE = 48_000


def _polyphase_resample(samples: np.ndarray, up: int, down: int) -> np.ndarray:
    from scipy.signal import resample_poly

    return np.asarray(resample_poly(samples, up, down), dtype=np.float64)


def ffmpeg_executable() -> str | None:
    system_ffmpeg = shutil.which("ffmpeg")
    if system_ffmpeg:
        return system_ffmpeg
    try:
        from imageio_ffmpeg import get_ffmpeg_exe

        bundled = Path(get_ffmpeg_exe())
        return str(bundled) if bundled.is_file() else None
    except (ImportError, RuntimeError, OSError):
        return None


@dataclass(slots=True)
class Clip:
    path: Path
    start_ms: int
    gain_db: float = 0
    fade_in_ms: int = 0
    fade_out_ms: int = 0
    source_start_ms: int = 0
    duration_ms: int | None = None


@dataclass(slots=True)
class MusicTakeSource:
    take_id: str
    path: Path
    seed: int
    role: str = "primary"


@dataclass(slots=True)
class AssembledMusicSegment:
    take_id: str
    timeline_start_ms: int
    timeline_end_ms: int
    source_start_ms: int
    source_end_ms: int
    crossfade_in_ms: int
    tempo_ratio: float
    reused: bool


@dataclass(slots=True)
class SpeechTiming:
    total_duration_ms: int
    acoustic_onset_ms: int
    acoustic_end_ms: int
    first_word_ms: int
    last_word_ms: int
    effective_speech_ms: int
    threshold_dbfs: float
    confidence: float
    silent: bool = False

    @property
    def leading_silence_ms(self) -> int:
        return self.first_word_ms

    @property
    def trailing_silence_ms(self) -> int:
        return max(0, self.total_duration_ms - self.last_word_ms)


@dataclass(slots=True)
class NormalizedSpeech:
    path: Path
    pre_roll_ms: int
    post_roll_ms: int
    trimmed_start_ms: int
    trimmed_end_ms: int
    padded_start_ms: int
    padded_end_ms: int
    acoustic_onset_offset_ms: int
    first_word_offset_ms: int
    last_word_offset_ms: int
    duration_ms: int
    engine: str


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def wav_duration_ms(path: Path) -> int:
    with wave.open(str(path), "rb") as audio:
        return round(audio.getnframes() / audio.getframerate() * 1000)


def inspect_wav(path: Path) -> dict[str, float | bool]:
    samples, _ = _read_wave_mono(path)
    if not samples:
        return {"silent": True, "clipped": False, "peak": 0.0, "rms": 0.0}
    peak = max(abs(sample) for sample in samples)
    rms = math.sqrt(sum(sample * sample for sample in samples) / len(samples))
    return {
        "silent": rms < 0.0001,
        "clipped": peak >= 0.999,
        "peak": peak,
        "rms": rms,
    }


def _timestamp_ms(value: Any) -> int | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number) or number < 0:
        return None
    return round(number * 1000)


def _transcript_bounds(transcript: dict[str, Any] | None) -> tuple[int | None, int | None]:
    if not transcript:
        return None, None
    candidates: list[dict[str, Any]] = []
    words = transcript.get("words")
    if isinstance(words, list):
        candidates.extend(item for item in words if isinstance(item, dict))
    segments = transcript.get("segments")
    if isinstance(segments, list):
        for segment in segments:
            if not isinstance(segment, dict):
                continue
            candidates.append(segment)
            segment_words = segment.get("words")
            if isinstance(segment_words, list):
                candidates.extend(item for item in segment_words if isinstance(item, dict))
    starts = [value for item in candidates if (value := _timestamp_ms(item.get("start"))) is not None]
    ends = [value for item in candidates if (value := _timestamp_ms(item.get("end"))) is not None]
    return (min(starts) if starts else None, max(ends) if ends else None)


def _first_sustained(values: np.ndarray, frames: int) -> int | None:
    run = 0
    for index, active in enumerate(values):
        run = run + 1 if bool(active) else 0
        if run >= frames:
            return index - frames + 1
    return None


def analyze_speech_timing(
    path: Path,
    transcript: dict[str, Any] | None = None,
    *,
    frame_ms: int = 20,
    sustained_ms: int = 80,
    threshold_margin_db: float = 12.0,
) -> SpeechTiming:
    """Locate stable acoustic and spoken-word bounds without a fixed noise threshold."""
    samples, rate = _read_wave_native(path)
    total_ms = round(len(samples) / max(1, rate) * 1000)
    if not len(samples):
        return SpeechTiming(0, 0, 0, 0, 0, 0, -50.0, 0.0, silent=True)

    frame_size = max(1, round(rate * frame_ms / 1000))
    frame_count = math.ceil(len(samples) / frame_size)
    padded = np.pad(samples, (0, frame_count * frame_size - len(samples)))
    framed = padded.reshape(frame_count, frame_size)
    rms = np.sqrt(np.mean(np.square(framed, dtype=np.float64), axis=1))
    frame_db = 20 * np.log10(np.maximum(rms, 1e-8))
    noise_floor = float(np.percentile(frame_db, 10))
    threshold = float(np.clip(noise_floor + threshold_margin_db, -50.0, -32.0))
    active = frame_db >= threshold
    sustained_frames = max(1, math.ceil(sustained_ms / frame_ms))
    first_frame = _first_sustained(active, sustained_frames)
    reverse_frame = _first_sustained(active[::-1], sustained_frames)
    if first_frame is None or reverse_frame is None:
        return SpeechTiming(
            total_ms,
            0,
            0,
            0,
            0,
            0,
            threshold,
            0.0,
            silent=True,
        )

    acoustic_onset = min(total_ms, first_frame * frame_ms)
    acoustic_end = min(total_ms, (len(active) - reverse_frame) * frame_ms)
    word_start, word_end = _transcript_bounds(transcript)
    start_agreement = (
        abs(word_start - acoustic_onset) if word_start is not None else None
    )
    end_agreement = abs(word_end - acoustic_end) if word_end is not None else None
    start_timestamp_trusted = start_agreement is not None and start_agreement <= 1_000
    end_timestamp_trusted = end_agreement is not None and end_agreement <= 1_000
    first_word = (
        min(total_ms, word_start)
        if word_start is not None and start_timestamp_trusted
        else acoustic_onset
    )
    last_word = (
        min(total_ms, word_end)
        if word_end is not None and end_timestamp_trusted
        else acoustic_end
    )
    if last_word <= first_word:
        first_word, last_word = acoustic_onset, acoustic_end
    timestamped = word_start is not None and word_end is not None
    if timestamped and start_timestamp_trusted and end_timestamp_trusted:
        confidence = 0.96 if max(start_agreement or 0, end_agreement or 0) <= 500 else 0.82
    elif timestamped and (start_timestamp_trusted or end_timestamp_trusted):
        confidence = 0.68
    elif timestamped:
        confidence = 0.52
    else:
        confidence = 0.74
    return SpeechTiming(
        total_duration_ms=total_ms,
        acoustic_onset_ms=acoustic_onset,
        acoustic_end_ms=acoustic_end,
        first_word_ms=first_word,
        last_word_ms=last_word,
        effective_speech_ms=max(0, last_word - first_word),
        threshold_dbfs=round(threshold, 2),
        confidence=confidence,
    )


def speech_preroll_ms(performance: str) -> int:
    lowered = performance.casefold()
    expressive = (
        "whisper",
        "fear",
        "sad",
        "hesitat",
        "cry",
        "sob",
        "breath",
        "低语",
        "迟疑",
        "哭",
        "吸气",
    )
    return 350 if any(token in lowered for token in expressive) else 120


def normalize_speech_clip(
    input_path: Path,
    output_path: Path,
    timing: SpeechTiming,
    *,
    performance: str = "neutral",
    post_roll_ms: int = 120,
    safety_ms: int = 40,
    ffmpeg_path: str | None = None,
) -> NormalizedSpeech:
    """Normalize model-owned silence while leaving dramatic pauses to the timeline."""
    if timing.silent or timing.last_word_ms <= timing.first_word_ms:
        raise ValueError("Cannot normalize audio without a stable speech region")
    pre_roll_ms = speech_preroll_ms(performance)
    target_lead_ms = pre_roll_ms + max(0, safety_ms)
    anchor_start = timing.first_word_ms
    anchor_end = timing.last_word_ms
    cut_start = max(0, anchor_start - target_lead_ms)
    cut_end = min(timing.total_duration_ms, anchor_end + post_roll_ms)
    existing_pre = anchor_start - cut_start
    existing_post = cut_end - anchor_end
    pad_start = max(0, target_lead_ms - existing_pre)
    pad_end = max(0, post_roll_ms - existing_post)
    output_duration = cut_end - cut_start + pad_start + pad_end
    output_path.parent.mkdir(parents=True, exist_ok=True)

    ffmpeg = ffmpeg_path or ffmpeg_executable()
    engine = "scipy-polyphase"
    if ffmpeg:
        filters = [
            f"atrim=start={cut_start / 1000:.6f}:end={cut_end / 1000:.6f}",
            "asetpts=PTS-STARTPTS",
            "aresample=48000:resampler=soxr:precision=28",
        ]
        if pad_start:
            filters.append(f"adelay=delays={pad_start}:all=1")
        if pad_end:
            filters.append(f"apad=pad_dur={pad_end / 1000:.6f}")
        filters.extend(
            [
                f"atrim=end={output_duration / 1000:.6f}",
                "afade=t=in:st=0:d=0.008",
                f"afade=t=out:st={max(0, output_duration - 12) / 1000:.6f}:d=0.012",
            ]
        )
        command = [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(input_path),
            "-af",
            ",".join(filters),
            "-ac",
            "1",
            "-ar",
            str(SAMPLE_RATE),
            "-c:a",
            "pcm_s24le",
            str(output_path),
        ]
        result = subprocess.run(command, capture_output=True, check=False)
        if result.returncode == 0 and output_path.is_file():
            engine = "ffmpeg-soxr"
        else:
            output_path.unlink(missing_ok=True)
            _normalize_speech_fallback(
                input_path,
                output_path,
                cut_start_ms=cut_start,
                cut_end_ms=cut_end,
                pad_start_ms=pad_start,
                pad_end_ms=pad_end,
            )
    else:
        _normalize_speech_fallback(
            input_path,
            output_path,
            cut_start_ms=cut_start,
            cut_end_ms=cut_end,
            pad_start_ms=pad_start,
            pad_end_ms=pad_end,
        )

    duration_ms = wav_duration_ms(output_path)
    return NormalizedSpeech(
        path=output_path,
        pre_roll_ms=pre_roll_ms,
        post_roll_ms=post_roll_ms,
        trimmed_start_ms=cut_start,
        trimmed_end_ms=max(0, timing.total_duration_ms - cut_end),
        padded_start_ms=pad_start,
        padded_end_ms=pad_end,
        acoustic_onset_offset_ms=max(0, timing.acoustic_onset_ms - cut_start + pad_start),
        first_word_offset_ms=max(0, timing.first_word_ms - cut_start + pad_start),
        last_word_offset_ms=max(0, timing.last_word_ms - cut_start + pad_start),
        duration_ms=duration_ms,
        engine=engine,
    )


def _normalize_speech_fallback(
    input_path: Path,
    output_path: Path,
    *,
    cut_start_ms: int,
    cut_end_ms: int,
    pad_start_ms: int,
    pad_end_ms: int,
) -> None:
    samples, rate = _read_wave_native(input_path)
    start = round(cut_start_ms * rate / 1000)
    end = round(cut_end_ms * rate / 1000)
    selected = samples[start:end]
    divisor = math.gcd(rate, SAMPLE_RATE)
    selected = _polyphase_resample(selected, SAMPLE_RATE // divisor, rate // divisor)
    selected = np.concatenate(
        [
            np.zeros(round(pad_start_ms * SAMPLE_RATE / 1000), dtype=np.float64),
            selected,
            np.zeros(round(pad_end_ms * SAMPLE_RATE / 1000), dtype=np.float64),
        ]
    )
    fade_in = min(len(selected), round(0.008 * SAMPLE_RATE))
    fade_out = min(len(selected), round(0.012 * SAMPLE_RATE))
    if fade_in:
        selected[:fade_in] *= np.linspace(0, 1, fade_in, endpoint=True)
    if fade_out:
        selected[-fade_out:] *= np.linspace(1, 0, fade_out, endpoint=True)
    _write_wave_mono24(output_path, selected)


def acoustic_fingerprint(path: Path, dimensions: int = 32) -> list[float]:
    """Low-cost fallback fingerprint; production workers return ECAPA vectors."""
    samples, _ = _read_wave_mono(path)
    if not samples:
        return [0.0] * dimensions
    window = samples[: min(len(samples), SAMPLE_RATE * 2)]
    chunk_size = max(1, len(window) // dimensions)
    features: list[float] = []
    for index in range(dimensions):
        chunk = window[index * chunk_size : (index + 1) * chunk_size]
        if not chunk:
            features.append(0.0)
            continue
        rms = math.sqrt(sum(sample * sample for sample in chunk) / len(chunk))
        crossings = sum(
            1 for left, right in zip(chunk, chunk[1:], strict=False) if (left < 0) != (right < 0)
        ) / max(1, len(chunk) - 1)
        features.append(rms * 0.35 + crossings * 0.65)
    norm = math.sqrt(sum(value * value for value in features)) or 1.0
    return [value / norm for value in features]


def estimate_voice_pitch_hz(path: Path) -> float | None:
    """Estimate median voiced F0 for a neutral voice-reference quality gate.

    This is intentionally conservative: it is not a speaker-gender classifier.  It
    only catches gross presentation mismatches (for example, a 110 Hz adult-male
    reference generated for an explicitly young-female identity).
    """
    samples, sample_rate = _read_wave_native(path)
    if samples.size < max(1, round(sample_rate * 0.2)):
        return None

    target_rate = 12_000
    if sample_rate != target_rate:
        divisor = math.gcd(sample_rate, target_rate)
        samples = _polyphase_resample(
            samples,
            target_rate // divisor,
            sample_rate // divisor,
        )
        sample_rate = target_rate

    # Reference reads are 10–15 seconds. Sampling at most 800 analysis frames keeps
    # this guard cheap while still covering the complete performance.
    frame_size = max(1, round(sample_rate * 0.04))
    hop_size = max(1, round(sample_rate * 0.01))
    starts = np.arange(0, max(1, samples.size - frame_size + 1), hop_size)
    if starts.size > 800:
        starts = starts[np.linspace(0, starts.size - 1, 800, dtype=np.int64)]
    frames = np.stack([samples[start : start + frame_size] for start in starts])
    frames = frames - np.mean(frames, axis=1, keepdims=True)
    rms = np.sqrt(np.mean(np.square(frames), axis=1))
    peak_rms = float(np.max(rms, initial=0.0))
    if peak_rms < 1e-5:
        return None
    energy_floor = max(peak_rms * 0.08, float(np.quantile(rms, 0.45)))

    minimum_lag = max(1, math.floor(sample_rate / 420))
    maximum_lag = min(frame_size - 2, math.ceil(sample_rate / 60))
    fft_size = 1 << math.ceil(math.log2(frame_size * 2 - 1))
    pitches: list[float] = []
    window = np.hanning(frame_size)
    for frame, frame_rms in zip(frames, rms, strict=True):
        if frame_rms < energy_floor:
            continue
        spectrum = np.fft.rfft(frame * window, n=fft_size)
        autocorrelation = np.fft.irfft(spectrum * np.conjugate(spectrum), n=fft_size)[
            :frame_size
        ]
        zero_lag = float(autocorrelation[0])
        if zero_lag <= 1e-10:
            continue
        normalized = autocorrelation[minimum_lag : maximum_lag + 1] / zero_lag
        lag_offset = int(np.argmax(normalized))
        confidence = float(normalized[lag_offset])
        if confidence < 0.3:
            continue
        lag = minimum_lag + lag_offset
        pitches.append(sample_rate / lag)

    if len(pitches) < 5:
        return None
    values = np.asarray(pitches, dtype=np.float64)
    lower, upper = np.quantile(values, [0.1, 0.9])
    trimmed = values[(values >= lower) & (values <= upper)]
    return round(float(np.median(trimmed if trimmed.size else values)), 2)


def _read_wave_native(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as source:
        channels = source.getnchannels()
        width = source.getsampwidth()
        rate = source.getframerate()
        frames = source.readframes(source.getnframes())
    if width == 2:
        raw = array.array("h")
        raw.frombytes(frames)
        if struct.pack("=h", 1) != struct.pack("<h", 1):
            raw.byteswap()
        values = [sample / 32768.0 for sample in raw]
    elif width == 3:
        values = []
        for index in range(0, len(frames), 3):
            sample = int.from_bytes(frames[index : index + 3], "little", signed=True)
            values.append(sample / 8_388_608.0)
    elif width == 4:
        raw32 = array.array("i")
        raw32.frombytes(frames)
        if struct.pack("=i", 1) != struct.pack("<i", 1):
            raw32.byteswap()
        values = [sample / 2_147_483_648.0 for sample in raw32]
    else:
        raise ValueError(f"Unsupported WAV sample width: {width}")
    if channels > 1:
        values = [
            sum(values[index : index + channels]) / channels
            for index in range(0, len(values), channels)
        ]
    return np.asarray(values, dtype=np.float64), rate


def _read_wave_mono(path: Path) -> tuple[list[float], int]:
    values, rate = _read_wave_native(path)
    if rate != SAMPLE_RATE and len(values):
        divisor = math.gcd(rate, SAMPLE_RATE)
        values = _polyphase_resample(values, SAMPLE_RATE // divisor, rate // divisor)
    return values.tolist(), SAMPLE_RATE


def _write_wave_mono24(path: Path, samples: np.ndarray) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(samples, -1.0, 1.0)
    integers = np.rint(clipped * 8_388_607).astype(np.int32)
    buffer = bytearray()
    for value in integers:
        buffer.extend(int(value).to_bytes(3, "little", signed=True))
    with wave.open(str(path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(3)
        output.setframerate(SAMPLE_RATE)
        output.writeframes(buffer)
    return path


def _write_wave_stereo24(path: Path, left: list[float], right: list[float]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as output:
        output.setnchannels(2)
        output.setsampwidth(3)
        output.setframerate(SAMPLE_RATE)
        buffer = bytearray()
        for left_sample, right_sample in zip(left, right, strict=True):
            for sample in (left_sample, right_sample):
                integer = max(-8_388_608, min(8_388_607, round(sample * 8_388_607)))
                buffer.extend(integer.to_bytes(3, "little", signed=True))
            if len(buffer) >= 1024 * 1024:
                output.writeframesraw(buffer)
                buffer.clear()
        if buffer:
            output.writeframesraw(buffer)
    return path


def assemble_bus(clips: list[Clip], output_path: Path, total_ms: int) -> Path:
    samples = [0.0] * max(1, round(total_ms * SAMPLE_RATE / 1000))
    for clip in clips:
        clip_samples, _ = _read_wave_mono(clip.path)
        source_start = max(0, round(clip.source_start_ms * SAMPLE_RATE / 1000))
        source_end = len(clip_samples)
        if clip.duration_ms is not None:
            source_end = min(
                source_end,
                source_start + round(clip.duration_ms * SAMPLE_RATE / 1000),
            )
        clip_samples = clip_samples[source_start:source_end]
        start = round(clip.start_ms * SAMPLE_RATE / 1000)
        gain = 10 ** (clip.gain_db / 20)
        fade_in_samples = round(clip.fade_in_ms * SAMPLE_RATE / 1000)
        fade_out_samples = round(clip.fade_out_ms * SAMPLE_RATE / 1000)
        for index, sample in enumerate(clip_samples):
            position = start + index
            if position >= len(samples):
                break
            envelope = 1.0
            if fade_in_samples and index < fade_in_samples:
                envelope *= math.sin((index / fade_in_samples) * math.pi / 2)
            remaining = len(clip_samples) - index - 1
            if fade_out_samples and remaining < fade_out_samples:
                envelope *= math.sin((remaining / fade_out_samples) * math.pi / 2)
            samples[position] += sample * gain * envelope
    peak = max((abs(value) for value in samples), default=0)
    if peak > 0.98:
        scale = 0.98 / peak
        samples = [sample * scale for sample in samples]
    return _write_wave_stereo24(output_path, samples, samples)


def _low_energy_music_boundary_ms(
    path: Path,
    *,
    source_start_ms: int,
    desired_duration_ms: int,
    maximum_duration_ms: int,
) -> int:
    """Choose a quiet musical seam close enough to permit transparent tempo correction."""
    if desired_duration_ms < 2_000:
        return min(maximum_duration_ms, source_start_ms + desired_duration_ms)
    samples, rate = _read_wave_native(path)
    desired = min(maximum_duration_ms, source_start_ms + desired_duration_ms)
    radius = min(3_000, max(500, round(desired_duration_ms * 0.025)))
    lower = max(source_start_ms + 500, desired - radius)
    upper = min(maximum_duration_ms, desired + radius)
    if upper <= lower:
        return desired
    frame_ms = 100
    frame_size = max(1, round(rate * frame_ms / 1000))
    window_size = max(frame_size, round(rate * 300 / 1000))
    candidates: list[tuple[float, int]] = []
    for candidate_ms in range(lower, upper + 1, frame_ms):
        center = round(candidate_ms * rate / 1000)
        left = max(0, center - window_size // 2)
        right = min(len(samples), left + window_size)
        window = samples[left:right]
        if not len(window):
            continue
        rms = float(np.sqrt(np.mean(np.square(window, dtype=np.float64))))
        distance = abs(candidate_ms - desired) / max(1, radius)
        candidates.append((rms * (1 + distance * 0.2), candidate_ms))
    return min(candidates)[1] if candidates else desired


def _plan_music_assembly(
    takes: list[MusicTakeSource],
    target_duration_ms: int,
    *,
    preferred_crossfade_ms: int = 8_000,
) -> list[AssembledMusicSegment]:
    if not takes:
        raise ValueError("At least one music take is required")
    durations = [wav_duration_ms(take.path) for take in takes]
    if any(duration <= 0 for duration in durations):
        raise ValueError("Music takes must contain audio")

    segments: list[AssembledMusicSegment] = []
    timeline_end = 0
    index = 0
    while timeline_end < target_duration_ms:
        take_index = index % len(takes)
        take = takes[take_index]
        source_duration = durations[take_index]
        reused = index >= len(takes)
        cycle = index // len(takes)
        source_start = 0
        if reused and source_duration >= 20_000:
            source_start = min(
                round(source_duration * (0.08 * (cycle % 3))),
                max(0, source_duration - 12_000),
            )
        available = source_duration - source_start
        if available < 4_000:
            source_start = 0
            available = source_duration

        crossfade = 0
        if segments:
            previous_duration = (
                segments[-1].timeline_end_ms - segments[-1].timeline_start_ms
            )
            crossfade = min(
                preferred_crossfade_ms,
                max(500, previous_duration // 4),
                max(500, available // 4),
            )
        timeline_start = max(0, timeline_end - crossfade)
        required_output = target_duration_ms - timeline_start
        selected_source_duration = available
        tempo_ratio = 1.0

        if available >= required_output:
            boundary = _low_energy_music_boundary_ms(
                take.path,
                source_start_ms=source_start,
                desired_duration_ms=required_output,
                maximum_duration_ms=source_duration,
            )
            candidate_duration = boundary - source_start
            candidate_ratio = candidate_duration / max(1, required_output)
            if 0.97 <= candidate_ratio <= 1.03:
                selected_source_duration = candidate_duration
                tempo_ratio = candidate_ratio
            else:
                selected_source_duration = required_output
        elif available >= required_output * 0.97:
            tempo_ratio = available / max(1, required_output)

        output_duration = max(1, round(selected_source_duration / tempo_ratio))
        timeline_end = min(target_duration_ms, timeline_start + output_duration)
        segments.append(
            AssembledMusicSegment(
                take_id=take.take_id,
                timeline_start_ms=timeline_start,
                timeline_end_ms=timeline_end,
                source_start_ms=source_start,
                source_end_ms=source_start + selected_source_duration,
                crossfade_in_ms=crossfade,
                tempo_ratio=tempo_ratio,
                reused=reused,
            )
        )
        index += 1
        if index > 128:
            raise RuntimeError("Music assembly could not reach the requested duration")
    return segments


def assemble_music_takes(
    takes: list[MusicTakeSource],
    output_path: Path,
    target_duration_ms: int,
    *,
    preferred_crossfade_ms: int = 8_000,
) -> list[AssembledMusicSegment]:
    """Build one exact-duration reel from stochastic model takes."""
    segments = _plan_music_assembly(
        takes,
        target_duration_ms,
        preferred_crossfade_ms=preferred_crossfade_ms,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = ffmpeg_executable()
    if ffmpeg:
        command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y"]
        take_by_id = {take.take_id: take for take in takes}
        for segment in segments:
            command.extend(["-i", str(take_by_id[segment.take_id].path)])
        filters: list[str] = []
        for index, segment in enumerate(segments):
            start = segment.source_start_ms / 1000
            end = segment.source_end_ms / 1000
            chain = (
                f"[{index}:a]atrim=start={start:.6f}:end={end:.6f},"
                "asetpts=PTS-STARTPTS"
            )
            if abs(segment.tempo_ratio - 1.0) > 0.0001:
                chain += f",atempo={segment.tempo_ratio:.8f}"
            filters.append(f"{chain},aresample={SAMPLE_RATE}[take{index}]")
        joined = "take0"
        for index, segment in enumerate(segments[1:], start=1):
            output_label = f"join{index}"
            duration = segment.crossfade_in_ms / 1000
            filters.append(
                f"[{joined}][take{index}]acrossfade=d={duration:.6f}:"
                f"c1=qsin:c2=qsin[{output_label}]"
            )
            joined = output_label
        target_seconds = target_duration_ms / 1000
        filters.append(
            f"[{joined}]apad=whole_dur={target_seconds:.6f},"
            f"atrim=duration={target_seconds:.6f}[out]"
        )
        command.extend(
            [
                "-filter_complex",
                ";".join(filters),
                "-map",
                "[out]",
                "-ar",
                str(SAMPLE_RATE),
                "-c:a",
                "pcm_s24le",
                str(output_path),
            ]
        )
        result = subprocess.run(command, capture_output=True, check=False)
        if result.returncode == 0 and output_path.is_file():
            return segments
        output_path.unlink(missing_ok=True)

    take_by_id = {take.take_id: take for take in takes}
    assemble_bus(
        [
            Clip(
                path=take_by_id[segment.take_id].path,
                start_ms=segment.timeline_start_ms,
                fade_in_ms=segment.crossfade_in_ms,
                fade_out_ms=(
                    segments[index + 1].crossfade_in_ms
                    if index + 1 < len(segments)
                    else 0
                ),
                source_start_ms=segment.source_start_ms,
                duration_ms=segment.source_end_ms - segment.source_start_ms,
            )
            for index, segment in enumerate(segments)
        ],
        output_path,
        target_duration_ms,
    )
    return segments


class AudioMixer:
    def __init__(self, ffmpeg_path: str | None = None):
        self.ffmpeg = ffmpeg_path or ffmpeg_executable()

    def mix(
        self,
        *,
        dialogue: Path,
        music: Path,
        sfx: Path,
        output_wav: Path,
        output_mp3: Path,
    ) -> dict[str, object]:
        if self.ffmpeg:
            return self._mix_ffmpeg(dialogue, music, sfx, output_wav, output_mp3)
        return self._mix_fallback(dialogue, music, sfx, output_wav)

    def _mix_ffmpeg(
        self,
        dialogue: Path,
        music: Path,
        sfx: Path,
        output_wav: Path,
        output_mp3: Path,
    ) -> dict[str, object]:
        output_wav.parent.mkdir(parents=True, exist_ok=True)
        filter_graph = (
            "[1:a][0:a]sidechaincompress=threshold=0.015:ratio=8:attack=20:release=350[ducked];"
            "[0:a][ducked][2:a]amix=inputs=3:normalize=0,"
            # A small inter-sample margin keeps independent true-peak scans at
            # or below the published -1 dBTP delivery ceiling.
            "loudnorm=I=-16:TP=-1.5:LRA=11[out]"
        )
        base = [
            self.ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(dialogue),
            "-i",
            str(music),
            "-i",
            str(sfx),
            "-filter_complex",
            filter_graph,
            "-map",
            "[out]",
        ]
        subprocess.run(
            [*base, "-ar", str(SAMPLE_RATE), "-c:a", "pcm_s24le", str(output_wav)],
            check=True,
            capture_output=True,
        )
        subprocess.run(
            [*base, "-ar", str(SAMPLE_RATE), "-b:a", "192k", str(output_mp3)],
            check=True,
            capture_output=True,
        )
        return {
            "engine": "ffmpeg",
            "target_lufs": -16,
            "true_peak_dbtp": -1,
            "mp3": True,
        }

    def _mix_fallback(
        self, dialogue: Path, music: Path, sfx: Path, output_wav: Path
    ) -> dict[str, object]:
        dialogue_samples, _ = _read_wave_mono(dialogue)
        music_samples, _ = _read_wave_mono(music)
        sfx_samples, _ = _read_wave_mono(sfx)
        length = max(len(dialogue_samples), len(music_samples), len(sfx_samples))
        dialogue_samples.extend([0.0] * (length - len(dialogue_samples)))
        music_samples.extend([0.0] * (length - len(music_samples)))
        sfx_samples.extend([0.0] * (length - len(sfx_samples)))
        mixed: list[float] = []
        duck = 1.0
        attack = 1 / (0.02 * SAMPLE_RATE)
        release = 1 / (0.35 * SAMPLE_RATE)
        for voice, score, effect in zip(dialogue_samples, music_samples, sfx_samples, strict=True):
            target = 0.22 if abs(voice) > 0.008 else 1.0
            coefficient = attack if target < duck else release
            duck += (target - duck) * coefficient
            mixed.append(voice + score * duck + effect)
        peak = max((abs(value) for value in mixed), default=0)
        ceiling = 10 ** (-1 / 20)
        scale = min(1.0, ceiling / peak) if peak else 1.0
        mixed = [sample * scale for sample in mixed]
        _write_wave_stereo24(output_wav, mixed, mixed)
        return {
            "engine": "stdlib-fallback",
            "target_lufs": None,
            "true_peak_dbtp": -1,
            "mp3": False,
            "warning": "Install the managed FFmpeg component for LUFS normalization and MP3 export.",
        }
