import { create } from "zustand";

export type WorkspaceView = "overview" | "story" | "characters" | "casting" | "script" | "review" | "jobs" | "director" | "models";

interface WorkspaceState {
  view: WorkspaceView;
  selectedProjectId?: string;
  selectedChapterId?: string;
  sidebarCollapsed: boolean;
  setView: (view: WorkspaceView) => void;
  selectProject: (projectId?: string) => void;
  selectChapter: (chapterId?: string) => void;
  toggleSidebar: () => void;
}

export const useWorkspace = create<WorkspaceState>((set) => ({
  view: "overview",
  selectedProjectId: localStorage.getItem("novelcast.project") ?? undefined,
  selectedChapterId: undefined,
  sidebarCollapsed: false,
  setView: (view) => set({ view }),
  selectProject: (selectedProjectId) => {
    if (selectedProjectId) localStorage.setItem("novelcast.project", selectedProjectId);
    else localStorage.removeItem("novelcast.project");
    set({ selectedProjectId, selectedChapterId: undefined, view: "overview" });
  },
  selectChapter: (selectedChapterId) => set({ selectedChapterId }),
  toggleSidebar: () => set((state) => ({ sidebarCollapsed: !state.sidebarCollapsed })),
}));
