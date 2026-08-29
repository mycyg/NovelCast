import { beforeEach, describe, expect, it } from "vitest";
import { useWorkspace } from "./store";

describe("workspace store", () => {
  beforeEach(() => {
    localStorage.clear();
    useWorkspace.setState({ view: "overview", selectedProjectId: undefined, selectedChapterId: undefined, sidebarCollapsed: false });
  });

  it("switches project and clears chapter selection", () => {
    useWorkspace.getState().selectChapter("chapter-a");
    useWorkspace.getState().selectProject("project-b");
    expect(useWorkspace.getState().selectedProjectId).toBe("project-b");
    expect(useWorkspace.getState().selectedChapterId).toBeUndefined();
    expect(localStorage.getItem("novelcast.project")).toBe("project-b");
  });
});
