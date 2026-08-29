from __future__ import annotations

import os
from typing import Any

import httpx
from mcp.server.fastmcp import FastMCP


def run_mcp(api_url: str) -> None:
    token = os.environ.get("NOVELCAST_AUTH_TOKEN", "")
    if not token:
        raise RuntimeError("NOVELCAST_AUTH_TOKEN is required for the MCP bridge")
    client = httpx.Client(
        base_url=api_url.rstrip("/"),
        headers={"Authorization": f"Bearer {token}"},
        timeout=120,
    )
    mcp = FastMCP("NovelCast")

    def call(method: str, path: str, json: dict[str, Any] | None = None) -> Any:
        response = client.request(method, path, json=json)
        response.raise_for_status()
        return response.json() if response.content else None

    @mcp.tool()
    def list_projects() -> Any:
        """List local NovelCast projects."""
        return call("GET", "/v1/projects")

    @mcp.tool()
    def analyze_book(project_id: str) -> Any:
        """Queue full-book structural analysis."""
        return call("POST", f"/v1/projects/{project_id}/analyze")

    @mcp.tool()
    def list_characters(project_id: str) -> Any:
        """List story characters and locked voice profiles."""
        return call("GET", f"/v1/projects/{project_id}/characters")

    @mcp.tool()
    def search_evidence(
        project_id: str,
        queries: list[str],
        before_chapter: int | None = None,
        limit_per_query: int = 6,
    ) -> Any:
        """Run bounded fixed-string probes over novel source text and return stable references."""
        return call(
            "POST",
            f"/v1/projects/{project_id}/evidence/search",
            {
                "queries": queries,
                "before_chapter": before_chapter,
                "limit_per_query": limit_per_query,
            },
        )

    @mcp.tool()
    def generate_chapter(project_id: str, chapter_id: str, force: bool = False) -> Any:
        """Queue one chapter for script, audio, mix, and QA generation."""
        return call(
            "POST",
            f"/v1/projects/{project_id}/generate",
            {"chapter_id": chapter_id, "force": force, "scope": "full"},
        )

    @mcp.tool()
    def list_jobs(project_id: str) -> Any:
        """List production jobs and review gates."""
        return call("GET", f"/v1/projects/{project_id}/jobs")

    @mcp.tool()
    def approve_job(project_id: str, job_id: str, note: str = "Approved via MCP") -> Any:
        """Approve a completed review gate and commit its memory delta."""
        return call(
            "POST",
            f"/v1/projects/{project_id}/jobs/{job_id}/approve",
            {"revision_note": note},
        )

    @mcp.tool()
    def export_project(project_id: str) -> Any:
        """Queue a portable production package export."""
        return call("POST", f"/v1/projects/{project_id}/export")

    mcp.run(transport="stdio")
