import { invoke } from "@tauri-apps/api/core";
import type { Chapter, ChapterOutputs, Character, Job, ModelEntry, Project, ProjectConfig, ServiceSession, VoiceProfile } from "../types";

let session: ServiceSession | undefined;
let sessionPromise: Promise<ServiceSession> | undefined;
let secretsUnlocked = false;
let secretsPromise: Promise<void> | undefined;

export async function connectService(): Promise<ServiceSession> {
  if (session) return session;
  if (!sessionPromise) {
    sessionPromise = window.__TAURI_INTERNALS__
      ? invoke<ServiceSession>("ensure_backend")
      : Promise.resolve({
          baseUrl: import.meta.env.VITE_API_URL ?? "http://127.0.0.1:8765",
          token: import.meta.env.VITE_API_TOKEN ?? "",
        });
  }
  try {
    session = await sessionPromise;
    return session;
  } finally {
    sessionPromise = undefined;
  }
}

async function unlockSavedSecrets(): Promise<void> {
  if (secretsUnlocked || !window.__TAURI_INTERNALS__) return;
  if (!secretsPromise) secretsPromise = invoke<void>("unlock_secrets");
  try {
    await secretsPromise;
    secretsUnlocked = true;
  } finally {
    secretsPromise = undefined;
  }
}

async function withSavedSecrets<T>(operation: () => Promise<T>): Promise<T> {
  await connectService();
  await unlockSavedSecrets();
  return operation();
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const active = await connectService();
  const response = await fetch(`${active.baseUrl}${path}`, {
    ...init,
    headers: {
      Authorization: `Bearer ${active.token}`,
      "Content-Type": "application/json",
      ...init?.headers,
    },
  });
  if (!response.ok) {
    const error = await response.json().catch(() => ({ detail: response.statusText }));
    throw new Error(error.detail ?? `HTTP ${response.status}`);
  }
  if (response.status === 204) return undefined as T;
  return response.json() as Promise<T>;
}

export const api = {
  health: () => fetch(`${session?.baseUrl ?? "http://127.0.0.1:8765"}/v1/health`).then((r) => r.json()),
  projects: () => request<Project[]>("/v1/projects"),
  importPath: (path: string) => request<{ project: Project }>("/v1/projects/import", { method: "POST", body: JSON.stringify({ path }) }),
  importText: (title: string, text: string) => request<{ project: Project }>("/v1/projects/import-text", { method: "POST", body: JSON.stringify({ title, text }) }),
  updateConfig: (projectId: string, config: ProjectConfig) => request<Project>(`/v1/projects/${projectId}/config`, { method: "PUT", body: JSON.stringify(config) }),
  chapters: (projectId: string) => request<Chapter[]>(`/v1/projects/${projectId}/chapters`),
  chapter: (projectId: string, chapterId: string) => request<{ chapter: Chapter; outputs: ChapterOutputs }>(`/v1/projects/${projectId}/chapters/${chapterId}`),
  saveScript: (projectId: string, chapterId: string, plan: unknown) => request(`/v1/projects/${projectId}/chapters/${chapterId}/script`, { method: "PUT", body: JSON.stringify(plan) }),
  characters: (projectId: string) => request<Character[]>(`/v1/projects/${projectId}/characters`),
  patchCharacter: (projectId: string, characterId: string, patch: Partial<Character>) => request<Character>(`/v1/projects/${projectId}/characters/${characterId}`, { method: "PATCH", body: JSON.stringify(patch) }),
  audition: (projectId: string, characterId: string, body: { identity_id?: string; description: string; reference_text: string; candidates: number }) => withSavedSecrets(() => request<Job>(`/v1/projects/${projectId}/characters/${characterId}/auditions`, { method: "POST", body: JSON.stringify(body) })),
  approveVoice: (projectId: string, characterId: string, profile: VoiceProfile, identityId?: string) => request<Character>(`/v1/projects/${projectId}/characters/${characterId}/voice${identityId ? `?identity_id=${encodeURIComponent(identityId)}` : ""}`, { method: "POST", body: JSON.stringify(profile) }),
  memory: (projectId: string) => request<{ story_bible: Record<string, unknown>; chapter_map: string[]; revisions: Array<Record<string, unknown>> }>(`/v1/projects/${projectId}/memory`),
  jobs: (projectId: string) => request<Job[]>(`/v1/projects/${projectId}/jobs`),
  analyze: (projectId: string, force = false) => withSavedSecrets(() => request<Job>(`/v1/projects/${projectId}/analyze${force ? "?force=true" : ""}`, { method: "POST" })),
  generate: (projectId: string, chapterId: string, force = false, scope = "full") => withSavedSecrets(() => request<Job>(`/v1/projects/${projectId}/generate`, { method: "POST", body: JSON.stringify({ chapter_id: chapterId, force, scope }) })),
  approve: (projectId: string, jobId: string) => request<Job>(`/v1/projects/${projectId}/jobs/${jobId}/approve`, { method: "POST", body: JSON.stringify({ revision_note: "桌面端审阅通过" }) }),
  cancel: (projectId: string, jobId: string) => request<Job>(`/v1/projects/${projectId}/jobs/${jobId}/cancel`, { method: "POST" }),
  exportProject: (projectId: string) => request<Job>(`/v1/projects/${projectId}/export`, { method: "POST" }),
  director: (projectId: string, message: string) => withSavedSecrets(() => request<{ message: string }>(`/v1/projects/${projectId}/director`, { method: "POST", body: JSON.stringify({ message }) })),
  models: () => request<ModelEntry[]>("/v1/models"),
  acceptModel: (modelId: string) => request<void>(`/v1/models/${modelId}/accept-license`, { method: "POST" }),
  installModel: (modelId: string) => withSavedSecrets(() => request(`/v1/models/${modelId}/install`, { method: "POST" })),
  setSecret: (secretRef: string, value: string) => request<void>("/v1/secrets", { method: "PUT", body: JSON.stringify({ secret_ref: secretRef, value }) }),
};

export async function artifactRequest(path: string): Promise<{ url: string; headers: Record<string, string> }> {
  const active = await connectService();
  return {
    url: `${active.baseUrl}${path}`,
    headers: { Authorization: `Bearer ${active.token}` },
  };
}
