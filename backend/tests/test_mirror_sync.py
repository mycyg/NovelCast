from __future__ import annotations

from fastapi.testclient import TestClient
from novelcast.api import create_app


def test_external_markdown_requires_preview_and_confirmation(settings, auth_headers) -> None:
    with TestClient(create_app(settings)) as client:
        imported = client.post(
            "/v1/projects/import-text",
            headers=auth_headers,
            json={
                "title": "镜像测试",
                "text": "第1章\n\n门外下着雨。",
                "config": {"title": "镜像测试", "providers": []},
            },
        ).json()
        project_id = imported["project"]["id"]
        mirror = settings.projects_dir / project_id / "mirror" / "故事圣经.md"
        content = mirror.read_text("utf-8")
        mirror.write_text(content.replace("待全书分析", "一场雨夜里的秘密会面。"), "utf-8")

        preview_response = client.post(
            f"/v1/projects/{project_id}/mirror/preview",
            headers=auth_headers,
            json={"path": "故事圣经.md"},
        )
        assert preview_response.status_code == 200
        preview = preview_response.json()
        assert preview["valid"]
        assert preview["changes"]

        rejected = client.post(
            f"/v1/projects/{project_id}/mirror/apply",
            headers=auth_headers,
            json={
                "path": "故事圣经.md",
                "expected_sha256": preview["sha256"],
                "confirmed": False,
            },
        )
        assert rejected.status_code == 409

        applied = client.post(
            f"/v1/projects/{project_id}/mirror/apply",
            headers=auth_headers,
            json={
                "path": "故事圣经.md",
                "expected_sha256": preview["sha256"],
                "confirmed": True,
            },
        )
        assert applied.status_code == 200, applied.text
        assert applied.json()["revision"] == 1
        memory = client.get(f"/v1/projects/{project_id}/memory", headers=auth_headers).json()
        assert memory["story_bible"]["premise"] == "一场雨夜里的秘密会面。"

        traversal = client.post(
            f"/v1/projects/{project_id}/mirror/preview",
            headers=auth_headers,
            json={"path": "../../project.sqlite3"},
        )
        assert traversal.status_code == 409
