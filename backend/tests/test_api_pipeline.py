from __future__ import annotations

import time
from pathlib import Path

from fastapi.testclient import TestClient
from novelcast.api import create_app

NOVEL = """第1章 雨夜

雨落在窗外，走廊尽头传来脚步。李明说：“我们现在就走。”

陈雪问：“车还在吗？”李明推开门，风卷进房间。

第2章 车站

天亮以后，他们抵达车站。陈雪说：“那封信不见了。”

李明望向空荡的站台，没有回答。

第3章 回声

广播忽然响起。李明说：“有人知道我们的路线。”
"""


def wait_for_job(
    client: TestClient,
    headers: dict[str, str],
    project_id: str,
    job_id: str,
    expected: set[str],
    timeout: float = 10,
) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        response = client.get(f"/v1/projects/{project_id}/jobs/{job_id}", headers=headers)
        response.raise_for_status()
        job = response.json()
        if job["status"] in expected:
            return job
        time.sleep(0.02)
    raise AssertionError(f"job {job_id} did not reach {expected}")


def test_auth_and_end_to_end_review_flow(settings, auth_headers, tmp_path: Path) -> None:
    with TestClient(create_app(settings)) as client:
        assert client.get("/v1/health").status_code == 200
        assert client.get("/v1/projects").status_code == 401

        imported = client.post(
            "/v1/projects/import-text",
            headers=auth_headers,
            json={
                "title": "雨夜来信",
                "text": NOVEL,
                "config": {
                    "title": "雨夜来信",
                    "review_mode": "key_gates",
                    "providers": [],
                },
            },
        )
        assert imported.status_code == 200, imported.text
        project = imported.json()["project"]
        project_id = project["id"]
        chapters = imported.json()["chapters"]
        assert len(chapters) == 3

        evidence = client.post(
            f"/v1/projects/{project_id}/evidence/search",
            headers=auth_headers,
            json={"queries": ["李明"], "before_chapter": 2, "limit_per_query": 8},
        )
        assert evidence.status_code == 200, evidence.text
        assert evidence.json()
        assert all(hit["chapter_ordinal"] < 2 for hit in evidence.json())

        premature_generation = client.post(
            f"/v1/projects/{project_id}/generate",
            headers=auth_headers,
            json={"chapter_id": chapters[0]["id"], "scope": "full", "force": False},
        )
        assert premature_generation.status_code == 409

        analysis = client.post(f"/v1/projects/{project_id}/analyze", headers=auth_headers).json()
        analyzed = wait_for_job(
            client, auth_headers, project_id, analysis["id"], {"succeeded", "failed"}
        )
        assert analyzed["status"] == "succeeded", analyzed

        cached_analysis = client.post(
            f"/v1/projects/{project_id}/analyze", headers=auth_headers
        ).json()
        assert cached_analysis["id"] == analysis["id"]

        forced_analysis = client.post(
            f"/v1/projects/{project_id}/analyze?force=true", headers=auth_headers
        ).json()
        assert forced_analysis["id"] != analysis["id"]
        forced_analyzed = wait_for_job(
            client,
            auth_headers,
            project_id,
            forced_analysis["id"],
            {"succeeded", "failed"},
        )
        assert forced_analyzed["status"] == "succeeded", forced_analyzed

        characters = client.get(
            f"/v1/projects/{project_id}/characters", headers=auth_headers
        ).json()
        assert {character["name"] for character in characters} >= {"旁白"}

        generated_response = client.post(
            f"/v1/projects/{project_id}/generate",
            headers=auth_headers,
            json={"chapter_id": chapters[0]["id"], "scope": "full", "force": False},
        )
        assert generated_response.status_code == 200, generated_response.text
        generated = wait_for_job(
            client,
            auth_headers,
            project_id,
            generated_response.json()["id"],
            {"waiting_review", "failed"},
            timeout=60,
        )
        assert generated["status"] == "waiting_review", generated
        result = generated["result"]
        assert Path(result["master_wav"]).exists()
        assert len(result["stems"]) == 3
        assert Path(result["manifest"]).exists()
        assert result["music_coverage"]["passed"]
        assert result["music_coverage"]["coverage_ratio"] == 1

        approved = client.post(
            f"/v1/projects/{project_id}/jobs/{generated['id']}/approve",
            headers=auth_headers,
            json={"revision_note": "三章验收测试"},
        )
        assert approved.status_code == 200, approved.text
        assert approved.json()["result"]["memory_revision"] == 1

        detail = client.get(
            f"/v1/projects/{project_id}/chapters/{chapters[0]['id']}",
            headers=auth_headers,
        ).json()
        assert detail["chapter"]["status"] == "approved"
        assert detail["outputs"]["plan"]["scenes"]
        assert detail["outputs"]["continuity"]["passed"]
        assert detail["outputs"]["retrieval"]["strategy"].startswith("agent-probes")
        assert detail["outputs"]["plan"]["context_evidence"]
        lines = [line for scene in detail["outputs"]["plan"]["scenes"] for line in scene["lines"]]
        assert all(line["source_refs"] or line["bridge"] for line in lines)
        assert {line["kind"] for line in lines} <= {
            "narration",
            "dialogue",
            "inner_voice",
            "voiceover",
        }
        assert {line["kind"] for line in lines}
        assert all(
            (line["speaker_id"] == "narrator") == (line["kind"] == "narration") for line in lines
        )
        assert all(line["identity_id"] and line["identity_name"] for line in lines)
        voice_cues = [
            cue
            for cue in detail["outputs"]["cue_sheet"]["cues"]
            if cue["kind"] in {"narration", "dialogue", "inner_voice", "voiceover"}
        ]
        assert {cue["kind"] for cue in voice_cues} == {line["kind"] for line in lines}
        assert all(
            cue["speaker_id"]
            and cue["speaker_name"]
            and cue["identity_id"]
            and cue["identity_name"]
            for cue in voice_cues
        )
        assert all(cue["first_word_offset_ms"] in range(100, 181) for cue in voice_cues)
        assert all(cue["last_word_offset_ms"] > cue["first_word_offset_ms"] for cue in voice_cues)
        assert all(cue["pause_after_ms"] >= 250 for cue in voice_cues)
        assert detail["outputs"]["cue_sheet"]["music_coverage"]["passed"]
        music_cues = [
            cue for cue in detail["outputs"]["cue_sheet"]["cues"] if cue["kind"] == "music"
        ]
        assert music_cues[0]["start_ms"] == 0
        locked_characters = {
            character["id"]: character
            for character in client.get(
                f"/v1/projects/{project_id}/characters", headers=auth_headers
            ).json()
        }
        project_dir = Path(result["master_wav"]).parents[6]
        assert "revisions" in Path(result["master_wav"]).parts
        revision_dir = Path(result["master_wav"]).parent.parent
        assert list((revision_dir / "raw").glob("*.wav"))
        assert list((revision_dir / "clean").glob("*.wav"))
        assert list((revision_dir / "normalized").glob("*.wav"))
        assert (Path(result["master_wav"]).parent / "score-plan.json").is_file()
        assert (Path(result["master_wav"]).parent / "music-coverage.json").is_file()
        assert detail["outputs"]["cue_sheet"]["master_path"] == str(
            Path(result["master_wav"]).relative_to(project_dir)
        )
        for speaker_id in {line["speaker_id"] for line in lines}:
            profile = locked_characters[speaker_id]["voice_profile"]
            assert profile["reference_text"]
            assert profile["performance_refs"]["neutral"]
            assert (project_dir / profile["performance_refs"]["neutral"]).is_file()

        plan = detail["outputs"]["plan"]
        plan["synopsis"] += " 已人工修订。"
        edited = client.put(
            f"/v1/projects/{project_id}/chapters/{chapters[0]['id']}/script",
            headers=auth_headers,
            json=plan,
        )
        assert edited.status_code == 200
        later = client.get(f"/v1/projects/{project_id}/chapters", headers=auth_headers).json()
        assert [chapter["status"] for chapter in later[1:]] == ["stale", "stale"]

        export_job = client.post(f"/v1/projects/{project_id}/export", headers=auth_headers).json()
        exported = wait_for_job(
            client, auth_headers, project_id, export_job["id"], {"succeeded", "failed"}
        )
        assert exported["status"] == "succeeded", exported
        assert Path(exported["result"]["path"]).exists()
