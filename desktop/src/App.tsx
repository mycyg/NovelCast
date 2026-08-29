import { useEffect, useRef, useState, type FormEvent, type ReactNode } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { invoke } from "@tauri-apps/api/core";
import {
  Activity,
  ArrowRight,
  AudioLines,
  BookOpen,
  Bot,
  Boxes,
  Check,
  ChevronDown,
  CircleAlert,
  CircleHelp,
  Clock3,
  Download,
  FileAudio,
  FileText,
  Gauge,
  Library,
  LoaderCircle,
  Menu,
  MessageSquareText,
  Mic2,
  Music2,
  Pause,
  Play,
  Plus,
  RefreshCw,
  Save,
  Search,
  SlidersHorizontal,
  Sparkles,
  Square,
  Upload,
  UsersRound,
  WandSparkles,
  X,
} from "lucide-react";
import WaveSurfer from "wavesurfer.js";
import { open } from "@tauri-apps/plugin-dialog";
import { api, artifactRequest, connectService } from "./lib/api";
import { useWorkspace, type WorkspaceView } from "./lib/store";
import type { ChapterPlan, Character, DialogueLine, Job, ModelEntry, Project, ProjectConfig, RetrievalReceipt, Scene, VoiceProfile } from "./types";

const nav: Array<{ id: WorkspaceView; label: string; icon: typeof BookOpen }> = [
  { id: "overview", label: "章节地图", icon: BookOpen },
  { id: "story", label: "故事圣经", icon: FileText },
  { id: "characters", label: "角色档案", icon: UsersRound },
  { id: "casting", label: "选角试听", icon: Mic2 },
  { id: "script", label: "改编台本", icon: MessageSquareText },
  { id: "review", label: "分轨审片", icon: AudioLines },
  { id: "jobs", label: "制作队列", icon: Activity },
  { id: "director", label: "导演对话", icon: Bot },
  { id: "models", label: "声音与模型", icon: Boxes },
];

const onboardingStorageKey = "novelcast.onboarding.complete";

function App() {
  const queryClient = useQueryClient();
  const workspace = useWorkspace();
  const [serviceError, setServiceError] = useState<string>();
  const [showImport, setShowImport] = useState(false);
  const [showOnboarding, setShowOnboarding] = useState(() => window.localStorage.getItem(onboardingStorageKey) !== "1");
  const [ready, setReady] = useState(false);

  function finishOnboarding(openImporter = false) {
    window.localStorage.setItem(onboardingStorageKey, "1");
    setShowOnboarding(false);
    if (openImporter) setShowImport(true);
  }

  useEffect(() => {
    connectService()
      .then(() => setReady(true))
      .catch((error: Error) => setServiceError(error.message));
  }, []);

  const projects = useQuery({
    queryKey: ["projects"],
    queryFn: api.projects,
    enabled: ready,
  });
  const selectedProject = projects.data?.find((item) => item.id === workspace.selectedProjectId);

  useEffect(() => {
    if (!workspace.selectedProjectId && projects.data?.length) {
      workspace.selectProject(projects.data[0].id);
    }
  }, [projects.data, workspace.selectedProjectId]);

  if (serviceError) {
    return <ConnectionFailure message={serviceError} />;
  }
  if (!ready || projects.isLoading) {
    return <LaunchScreen />;
  }
  if (projects.isError) {
    return <ConnectionFailure message={(projects.error as Error).message} />;
  }

  return (
    <div className={`app-shell ${workspace.sidebarCollapsed ? "is-collapsed" : ""}`}>
      <aside className="sidebar">
        <div className="brand-row">
          <div className="brand-mark"><AudioLines size={19} /></div>
          <div className="brand-copy"><strong>NovelCast</strong><span>AI 广播剧工作台</span></div>
          <button className="icon-button sidebar-toggle" onClick={workspace.toggleSidebar} aria-label="收起侧栏"><Menu size={17} /></button>
        </div>
        <div className="project-switcher">
          <label>当前作品</label>
          <button className="project-select" onClick={() => setShowImport(true)}>
            <span className="project-cover"><BookOpen size={16} /></span>
            <span className="project-name">{selectedProject?.config.title ?? "添加第一部作品"}</span>
            <ChevronDown size={15} />
          </button>
          {projects.data && projects.data.length > 1 && (
            <select
              value={workspace.selectedProjectId}
              onChange={(event) => workspace.selectProject(event.target.value)}
              aria-label="切换作品"
            >
              {projects.data.map((project) => <option key={project.id} value={project.id}>{project.config.title}</option>)}
            </select>
          )}
        </div>
        <nav className="main-nav">
          {nav.map((item) => {
            const Icon = item.icon;
            return (
              <button key={item.id} className={workspace.view === item.id ? "active" : ""} onClick={() => workspace.setView(item.id)} title={item.label}>
                <Icon size={17} /><span>{item.label}</span>
              </button>
            );
          })}
        </nav>
        <div className="sidebar-footer">
          <div className="local-badge"><span className="status-dot" /> 创作空间就绪</div>
          <span>MIT · v0.1.0</span>
        </div>
      </aside>

      <main className="workspace">
        <Topbar project={selectedProject} onImport={() => setShowImport(true)} onGuide={() => setShowOnboarding(true)} />
        {!selectedProject ? (
          <EmptyLibrary onImport={() => setShowImport(true)} />
        ) : (
          <ViewRouter project={selectedProject} />
        )}
      </main>

      {showOnboarding && <Onboarding onClose={() => finishOnboarding()} onImport={() => finishOnboarding(true)} />}

      {showImport && (
        <ImportDialog
          projects={projects.data ?? []}
          onClose={() => setShowImport(false)}
          onImported={(projectId) => {
            queryClient.invalidateQueries({ queryKey: ["projects"] });
            workspace.selectProject(projectId);
            setShowImport(false);
          }}
        />
      )}
    </div>
  );
}

function ViewRouter({ project }: { project: Project }) {
  const view = useWorkspace((state) => state.view);
  switch (view) {
    case "overview": return <Overview project={project} />;
    case "story": return <StoryBible project={project} />;
    case "characters": return <Characters project={project} />;
    case "casting": return <CastingStudio project={project} />;
    case "script": return <ScriptStudio project={project} />;
    case "review": return <ReviewRoom project={project} />;
    case "jobs": return <JobsView project={project} />;
    case "director": return <DirectorView project={project} />;
    case "models": return <ModelsView />;
  }
}

function Topbar({ project, onImport, onGuide }: { project?: Project; onImport: () => void; onGuide: () => void }) {
  const workspace = useWorkspace();
  const current = nav.find((item) => item.id === workspace.view);
  return (
    <header className="topbar">
      <div><span className="eyebrow">{project?.config.title ?? "作品书架"}</span><h1>{current?.label ?? "NovelCast"}</h1></div>
      <div className="top-actions">
        <button className="search-button"><Search size={15} /><span>搜索原文、角色与事件</span><kbd>⌘ K</kbd></button>
        <button className="icon-button guide-button" onClick={onGuide} title="使用指南" aria-label="使用指南"><CircleHelp size={17} /></button>
        <button className="secondary-button" onClick={onImport}><Plus size={15} /> 导入作品</button>
      </div>
    </header>
  );
}

function Overview({ project }: { project: Project }) {
  const queryClient = useQueryClient();
  const workspace = useWorkspace();
  const chapters = useQuery({ queryKey: ["chapters", project.id], queryFn: () => api.chapters(project.id) });
  const jobs = useQuery({ queryKey: ["jobs", project.id], queryFn: () => api.jobs(project.id), refetchInterval: 1_500 });
  const analysisExists = Boolean(chapters.data?.some((chapter) => chapter.summary));
  const analyze = useMutation({ mutationFn: () => api.analyze(project.id, analysisExists), onSuccess: () => queryClient.invalidateQueries({ queryKey: ["jobs", project.id] }) });
  const generate = useMutation({ mutationFn: (chapter: { id: string; status: string; audio_revision: number }) => api.generate(project.id, chapter.id, false, chapter.status === "approved" && chapter.audio_revision === 0 ? "audio" : "full"), onSuccess: () => queryClient.invalidateQueries({ queryKey: ["jobs", project.id] }) });
  const updateConfig = useMutation({ mutationFn: (config: ProjectConfig) => api.updateConfig(project.id, config), onSuccess: () => queryClient.invalidateQueries({ queryKey: ["projects"] }) });
  const active = jobs.data?.filter((job) => ["pending", "running", "waiting_review"].includes(job.status)).length ?? 0;
  const approved = chapters.data?.filter((chapter) => chapter.status === "approved").length ?? 0;

  return (
    <div className="page-stack">
      <section className="hero-panel">
        <div>
          <span className="pill"><Sparkles size={13} /> {modeLabel(project.config.adaptation_mode)}</span>
          <h2>从故事结构开始，逐章完成可审阅的声音制作</h2>
          <p>梳理故事脉络，确定角色声音，再把每一章制作成完整演出。</p>
        </div>
        <div className="hero-actions">
          <button className="primary-button" onClick={() => analyze.mutate()} disabled={analyze.isPending}><WandSparkles size={16} /> {analysisExists ? "重新分析全书" : "分析全书"}</button>
          <button className="secondary-button" onClick={() => workspace.setView("jobs")}><Activity size={16} /> 查看队列</button>
        </div>
      </section>

      <section className="metric-grid">
        <Metric icon={Library} label="章节" value={chapters.data?.length ?? project.chapter_count} note={`${approved} 章已批准`} />
        <Metric icon={Activity} label="进行中" value={active} note={active ? "正在制作" : "随时可以开始"} />
        <Metric icon={Gauge} label="旁白比例" value={`${Math.round(project.config.narration_ratio * 100)}%`} note={`对白密度 ${Math.round(project.config.dialogue_density * 100)}%`} />
        <Metric icon={Clock3} label="审阅策略" value={reviewLabel(project.config.review_mode)} note="按你的节奏确认" />
      </section>

      <div className="content-grid overview-grid">
        <section className="panel chapter-map-panel">
          <PanelHeading title="全书章节地图" subtitle="从第一章开始，逐步推进整部作品" action={<span className="count-label">{chapters.data?.length ?? 0} 章</span>} />
          <div className="chapter-list">
            {chapters.isLoading && <SkeletonRows />}
            {chapters.data?.map((chapter) => {
              const chapterJob = jobs.data?.find((job) => job.chapter_id === chapter.id && ["pending", "running", "waiting_review"].includes(job.status));
              const needsAnalysis = !chapter.summary;
              return (
                <article className="chapter-row" key={chapter.id}>
                  <div className={`chapter-index status-${chapter.status}`}>{String(chapter.ordinal).padStart(2, "0")}</div>
                  <div className="chapter-copy">
                    <div className="chapter-title-row"><strong>{chapter.title}</strong><StatusBadge value={chapterJob?.status ?? chapter.status} /></div>
                    <p>{chapter.summary || "尚未建立章节摘要"}</p>
                    {chapterJob && <Progress value={chapterJob.progress} label={chapterJob.stage} />}
                  </div>
                  <div className="chapter-actions">
                    <button className="icon-button" title="打开台本" onClick={() => { workspace.selectChapter(chapter.id); workspace.setView("script"); }}><FileText size={16} /></button>
                    <button className="small-button" title={needsAnalysis ? "先完成全书分析" : chapter.status === "approved" && chapter.audio_revision === 0 ? "生成本章声音" : "生成本章"} onClick={() => generate.mutate(chapter)} disabled={needsAnalysis || generate.isPending || Boolean(chapterJob)}><Play size={13} /> {chapter.status === "approved" && chapter.audio_revision === 0 ? "生成声音" : "生成"}</button>
                  </div>
                </article>
              );
            })}
          </div>
        </section>

        <section className="panel settings-panel">
          <PanelHeading title="本作制作参数" subtitle="选择适合这部作品的表达方式" />
          <label className="field-label">改编策略<select value={project.config.adaptation_mode} onChange={(event) => updateConfig.mutate({ ...project.config, adaptation_mode: event.target.value as ProjectConfig["adaptation_mode"] })}><option value="audiobook">轻改有声书</option><option value="faithful">忠实广播剧</option><option value="dramatic">强戏剧化</option><option value="custom">自定义</option></select></label>
          <label className="field-label">审阅策略<select value={project.config.review_mode} onChange={(event) => updateConfig.mutate({ ...project.config, review_mode: event.target.value as ProjectConfig["review_mode"] })}><option value="automatic">全自动</option><option value="key_gates">关键节点审阅</option><option value="scene">逐场精审</option><option value="custom">自定义</option></select></label>
          <RangeField label="旁白比例" value={project.config.narration_ratio} onCommit={(value) => updateConfig.mutate({ ...project.config, narration_ratio: value })} />
          <RangeField label="对白密度" value={project.config.dialogue_density} onCommit={(value) => updateConfig.mutate({ ...project.config, dialogue_density: value })} />
          <RangeField label="内容压缩率" value={project.config.compression_ratio} onCommit={(value) => updateConfig.mutate({ ...project.config, compression_ratio: value })} />
        </section>
      </div>
    </div>
  );
}

function StoryBible({ project }: { project: Project }) {
  const memory = useQuery({ queryKey: ["memory", project.id], queryFn: () => api.memory(project.id) });
  const bible = memory.data?.story_bible;
  return (
    <div className="content-grid story-grid">
      <section className="panel document-panel">
        <PanelHeading title="故事圣经" subtitle="人物、世界与情节脉络" />
        {!bible || Object.keys(bible).length === 0 ? <EmptyState icon={FileText} title="尚未分析全书" body="完成全书分析后，这里会出现故事概览、世界规则、故事弧与伏笔。" /> : (
          <div className="prose-document">
            <h2>故事概览</h2><p>{String(bible.premise ?? "")}</p>
            <DocumentList title="世界规则" values={bible.world_rules} />
            <DocumentList title="全局故事弧" values={bible.story_arcs} />
            <DocumentList title="伏笔清单" values={bible.foreshadowing} />
          </div>
        )}
      </section>
      <aside className="panel revision-panel">
        <PanelHeading title="故事进展" subtitle={`${memory.data?.revisions.length ?? 0} 条记录`} />
        <div className="timeline-list">
          {memory.data?.revisions.slice().reverse().map((item, index) => <div className="timeline-item" key={String(item.revision ?? index)}><span className="timeline-dot" /><div><strong>{index === 0 ? "最新进展" : "较早进展"}</strong><p>故事资料已更新</p></div></div>)}
          {!memory.data?.revisions.length && <p className="muted">确认首个章节后记录故事进展。</p>}
        </div>
      </aside>
    </div>
  );
}

function Characters({ project }: { project: Project }) {
  const queryClient = useQueryClient();
  const characters = useQuery({ queryKey: ["characters", project.id], queryFn: () => api.characters(project.id) });
  const [editing, setEditing] = useState<Character>();
  const save = useMutation({ mutationFn: (character: Character) => api.patchCharacter(project.id, character.id, { description: character.description, aliases: character.aliases, age_impression: character.age_impression, temperament: character.temperament, pace: character.pace, accent: character.accent }), onSuccess: () => { queryClient.invalidateQueries({ queryKey: ["characters", project.id] }); setEditing(undefined); } });
  return (
    <div className="page-stack">
      <section className="section-intro"><div><h2>角色档案</h2><p>整理人物身份、关系、性格与声音。</p></div><span className="pill"><UsersRound size={13} /> {characters.data?.length ?? 0} 个角色</span></section>
      {!characters.data?.length ? <section className="panel"><EmptyState icon={UsersRound} title="尚未识别角色" body="先运行全书分析，系统会合并别名并建立旁白与人物档案。" /></section> : (
        <div className="character-grid">
          {characters.data.map((character) => <button className="character-card" key={character.id} onClick={() => setEditing(character)}><Avatar name={character.name} /><div className="character-card-top"><span>{roleLabel(character.role)}</span><StatusBadge value={characterVoiceLocked(character) ? "voice_locked" : "voice_pending"} /></div><h3>{character.name}</h3><p>{character.description || "等待补充人物介绍。"}</p><div className="tag-row">{character.aliases.slice(0, 3).map((alias) => <span key={alias}>{alias}</span>)}{character.temperament && <span>{character.temperament}</span>}</div>{character.identities.length > 0 && <div className="identity-strip">{character.identities.slice(0, 3).map((identity) => <span key={identity.id}>{identity.name}<small>{identityTypeLabel(identity.identity_type)}</small></span>)}</div>}<div className="voice-line"><Mic2 size={14} /> {character.identities.length > 1 ? `${character.identities.length} 套身份声线` : character.voice_profile ? `${voiceMode(character.voice_profile.mode)} · 音色 ${character.voice_profile.seed}` : "待选角"}</div></button>)}
        </div>
      )}
      {editing && <Modal title={`编辑 · ${editing.name}`} onClose={() => setEditing(undefined)}><form className="form-stack" onSubmit={(event) => { event.preventDefault(); save.mutate(editing); }}><label className="field-label">角色描述<textarea value={editing.description} onChange={(event) => setEditing({ ...editing, description: event.target.value })} rows={5} /></label><div className="field-row"><label className="field-label">年龄感<input value={editing.age_impression ?? ""} onChange={(event) => setEditing({ ...editing, age_impression: event.target.value })} /></label><label className="field-label">气质<input value={editing.temperament ?? ""} onChange={(event) => setEditing({ ...editing, temperament: event.target.value })} /></label></div><label className="field-label">别名（用顿号分隔）<input value={editing.aliases.join("、")} onChange={(event) => setEditing({ ...editing, aliases: event.target.value.split(/[、,]/).map((item) => item.trim()).filter(Boolean) })} /></label>{editing.identities.length > 0 && <div className="identity-editor"><strong>身份与声线</strong>{editing.identities.map((identity) => <article key={identity.id}><div><b>{identity.name}</b><span>{identityTypeLabel(identity.identity_type)}</span></div><p>{identity.presentation || identity.description || "身份特征待补充"}</p><small>{identity.active_from_chapter ? `第 ${identity.active_from_chapter} 章起` : "起始章待确认"}{identity.active_to_chapter ? ` · 至第 ${identity.active_to_chapter} 章` : ""}</small></article>)}</div>}<div className="modal-actions"><button type="button" className="secondary-button" onClick={() => setEditing(undefined)}>取消</button><button className="primary-button" disabled={save.isPending}><Save size={15} /> 保存角色卡</button></div></form></Modal>}
    </div>
  );
}

function CastingStudio({ project }: { project: Project }) {
  const queryClient = useQueryClient();
  const characters = useQuery({ queryKey: ["characters", project.id], queryFn: () => api.characters(project.id) });
  const jobs = useQuery({ queryKey: ["jobs", project.id], queryFn: () => api.jobs(project.id), refetchInterval: 1_500 });
  const [selectedId, setSelectedId] = useState<string>();
  const [selectedIdentityId, setSelectedIdentityId] = useState<string>();
  const selected = characters.data?.find((item) => item.id === (selectedId ?? characters.data?.[0]?.id));
  const selectedIdentity = selected?.identities.find((item) => item.id === selectedIdentityId) ?? selected?.identities[0];
  const [description, setDescription] = useState("清晰、自然、克制，具有可靠的叙事感");
  const [referenceText, setReferenceText] = useState("雨停之后，街道像刚刚醒来一样安静。");
  const audition = useMutation({ mutationFn: () => selected ? api.audition(project.id, selected.id, { identity_id: selectedIdentity?.id, description, reference_text: referenceText, candidates: 3 }) : Promise.reject(new Error("请选择角色")), onSuccess: () => queryClient.invalidateQueries({ queryKey: ["jobs", project.id] }) });
  const auditionJob = jobs.data?.find((job) => job.kind === "cast_voice" && job.result?.character_id === selected?.id && job.result?.identity_id === selectedIdentity?.id) ?? jobs.data?.find((job) => job.kind === "cast_voice" && ["pending", "running"].includes(job.status));
  const candidates = (auditionJob?.result?.candidates ?? []) as Array<{ profile: VoiceProfile; path: string; qa: Record<string, unknown> }>;
  const approveVoice = useMutation({ mutationFn: (profile: VoiceProfile) => selected ? api.approveVoice(project.id, selected.id, profile, selectedIdentity?.id) : Promise.reject(), onSuccess: () => queryClient.invalidateQueries({ queryKey: ["characters", project.id] }) });
  return (
    <div className="casting-layout">
      <aside className="panel cast-list"><PanelHeading title="待选角色" subtitle="主角与旁白建议保留至少三个候选" />{characters.data?.map((character) => <button key={character.id} className={(selected?.id === character.id) ? "cast-person active" : "cast-person"} onClick={() => { setSelectedId(character.id); setSelectedIdentityId(character.identities[0]?.id); }}><Avatar name={character.name} small /><div><strong>{character.name}</strong><span>{characterVoiceLocked(character) ? "身份音色已锁定" : "等待试听"}</span></div></button>)}</aside>
      <section className="panel audition-stage">
        <PanelHeading title={selected ? `${selected.name}${selectedIdentity ? ` · ${selectedIdentity.name}` : ""} · 音色定妆` : "音色定妆"} subtitle="为每个身份阶段确定长期声音" />
        {!selected ? <EmptyState icon={Mic2} title="选择一个角色" body="角色分析完成后可生成试听候选。" /> : <>
          {selected.identities.length > 0 && <label className="field-label">身份声线<select value={selectedIdentity?.id ?? ""} onChange={(event) => setSelectedIdentityId(event.target.value)}>{selected.identities.map((identity) => <option key={identity.id} value={identity.id}>{identity.name} · {identityTypeLabel(identity.identity_type)}</option>)}</select></label>}<div className="field-row"><label className="field-label wide">声音描述<textarea rows={4} value={description} onChange={(event) => setDescription(event.target.value)} /></label><label className="field-label wide">试听文本<textarea rows={4} value={referenceText} onChange={(event) => setReferenceText(event.target.value)} /></label></div>
          <div className="notice"><CircleAlert size={16} /><p>仅使用你有权使用的真人声音素材。</p></div>
          <button className="primary-button" onClick={() => audition.mutate()} disabled={audition.isPending || auditionJob?.status === "running"}><Sparkles size={15} /> 生成 3 个候选</button>
          {auditionJob && ["pending", "running"].includes(auditionJob.status) && <div className="inline-progress"><LoaderCircle className="spin" size={16} /><div><strong>{auditionJob.stage}</strong><Progress value={auditionJob.progress} /></div></div>}
          {candidates.length > 0 && <div className="candidate-grid">{candidates.map((candidate, index) => <div className="candidate-card" key={candidate.profile.id}><div className="candidate-number">0{index + 1}</div><AudioPreview projectId={project.id} path={candidate.path} compact /><dl><div><dt>音色编号</dt><dd>{candidate.profile.seed}</dd></div><div><dt>声音质量</dt><dd>{candidate.qa.clipped ? "需重试" : "通过"}</dd></div></dl><button className="small-button" onClick={() => approveVoice.mutate(candidate.profile)}><Check size={13} /> 锁定音色</button></div>)}</div>}
        </>}
      </section>
    </div>
  );
}

function ScriptStudio({ project }: { project: Project }) {
  const queryClient = useQueryClient();
  const workspace = useWorkspace();
  const chapters = useQuery({ queryKey: ["chapters", project.id], queryFn: () => api.chapters(project.id) });
  const characters = useQuery({ queryKey: ["characters", project.id], queryFn: () => api.characters(project.id) });
  const jobs = useQuery({ queryKey: ["jobs", project.id], queryFn: () => api.jobs(project.id), refetchInterval: 1_500 });
  const chapterId = workspace.selectedChapterId ?? chapters.data?.[0]?.id;
  const latestChapterJob = jobs.data?.find((job) => job.chapter_id === chapterId);
  const chapterJob = jobs.data?.find((job) => job.chapter_id === chapterId && ["pending", "running"].includes(job.status));
  const chapter = useQuery({ queryKey: ["chapter", project.id, chapterId], queryFn: () => api.chapter(project.id, chapterId!), enabled: Boolean(chapterId) });
  const [plan, setPlan] = useState<ChapterPlan>();
  const [error, setError] = useState<string>();
  useEffect(() => { setPlan(chapter.data?.outputs.plan ? structuredClone(chapter.data.outputs.plan) : undefined); setError(undefined); }, [chapter.data]);
  useEffect(() => {
    if (!latestChapterJob || !["waiting_review", "succeeded", "failed"].includes(latestChapterJob.status)) return;
    queryClient.invalidateQueries({ queryKey: ["chapter", project.id, chapterId] });
    queryClient.invalidateQueries({ queryKey: ["chapters", project.id] });
  }, [chapterId, latestChapterJob?.id, latestChapterJob?.status, project.id, queryClient]);
  const generate = useMutation({ mutationFn: () => api.generate(project.id, chapterId!, true, "script"), onSuccess: () => queryClient.invalidateQueries({ queryKey: ["jobs", project.id] }) });
  const save = useMutation({ mutationFn: () => plan ? api.saveScript(project.id, chapterId!, plan) : Promise.reject(new Error("本章尚无台本")), onError: (reason: Error) => setError(reason.message), onSuccess: () => { setError(undefined); queryClient.invalidateQueries({ queryKey: ["chapter", project.id, chapterId] }); queryClient.invalidateQueries({ queryKey: ["chapters", project.id] }); } });
  const renderAudio = useMutation({ mutationFn: () => api.generate(project.id, chapterId!, false, "audio"), onSuccess: () => queryClient.invalidateQueries({ queryKey: ["jobs", project.id] }) });

  function updateScene(sceneIndex: number, patch: Partial<Scene>) {
    if (!plan) return;
    const scenes = plan.scenes.map((scene, index) => index === sceneIndex ? { ...scene, ...patch } : scene);
    setPlan({ ...plan, scenes });
  }

  function updateLine(sceneIndex: number, lineIndex: number, patch: Partial<DialogueLine>) {
    if (!plan) return;
    const scene = plan.scenes[sceneIndex];
    const lines = scene.lines.map((line, index) => index === lineIndex ? { ...line, ...patch } : line);
    updateScene(sceneIndex, { lines });
  }

  function addLine(sceneIndex: number) {
    if (!plan) return;
    const scene = plan.scenes[sceneIndex];
    updateScene(sceneIndex, { lines: [...scene.lines, { id: `bridge-${crypto.randomUUID()}`, kind: "narration", speaker_id: "narrator", speaker_name: "旁白", identity_id: "narrator-default", identity_name: "旁白", text: "", performance: "neutral", source_refs: [], bridge: true, pause_after_ms: 300 }] });
  }

  function addScene() {
    if (!plan) return;
    const scene: Scene = { id: `scene-${crypto.randomUUID()}`, title: `新场景 ${plan.scenes.length + 1}`, location: "", time_hint: "", dramatic_goal: "", lines: [], source_refs: [] };
    setPlan({ ...plan, scenes: [...plan.scenes, scene] });
  }

  const speakerOptions = [
    { id: "narrator", name: "旁白" },
    ...(characters.data ?? []).map((item) => ({ id: item.id, name: item.name })),
  ].filter((item, index, items) => items.findIndex((candidate) => candidate.id === item.id) === index);

  return (
    <div className="script-workspace">
      <div className="script-toolbar"><select value={chapterId ?? ""} onChange={(event) => workspace.selectChapter(event.target.value)}>{chapters.data?.map((item) => <option key={item.id} value={item.id}>{String(item.ordinal).padStart(2, "0")} · {item.title}</option>)}</select><div className="toolbar-spacer" /><StatusBadge value={latestChapterJob?.status ?? chapter.data?.chapter.status ?? "loading"} /><button className="secondary-button" onClick={() => generate.mutate()} disabled={!chapterId || generate.isPending || Boolean(chapterJob)}>{chapterJob ? <LoaderCircle className="spin" size={14} /> : <RefreshCw size={14} />} {chapterJob ? "正在重构" : "重构台本"}</button>{chapter.data?.chapter.status === "approved" && chapter.data.chapter.audio_revision === 0 && <button className="secondary-button" onClick={() => renderAudio.mutate()} disabled={renderAudio.isPending || Boolean(chapterJob)}><Play size={14} /> 生成声音</button>}<button className="primary-button" onClick={() => save.mutate()} disabled={!plan || save.isPending}><Save size={14} /> 保存修改</button></div>
      <div className="comparison-grid">
        <section className="source-pane"><div className="pane-heading"><div><span>原文章节</span><strong>{chapter.data?.chapter.title}</strong></div><span>{chapter.data?.chapter.source_refs.length ?? 0} 个段落</span></div><div className="source-scroll"><RetrievalReceiptPanel receipt={chapter.data?.outputs.retrieval} />{chapter.data?.chapter.source_refs.map((ref) => <p key={ref.id} id={ref.id}>{ref.text}</p>)}</div></section>
        <section className="editor-pane"><div className="pane-heading"><div><span>广播剧台本</span><strong>场景与对白</strong></div><span>{plan?.scenes.length ?? 0} 场</span></div>{plan ? <div className="script-editor-scroll">
          <label className="script-synopsis"><span>本章梗概</span><textarea rows={3} value={plan.synopsis} onChange={(event) => setPlan({ ...plan, synopsis: event.target.value })} /></label>
          {chapter.data?.outputs.continuity && !chapter.data.outputs.continuity.passed && <div className="script-warning"><CircleAlert size={15} /><div><strong>本章需要先修正连续性问题</strong>{chapter.data.outputs.continuity.issues.map((issue, index) => <p key={index}>{issue.message}</p>)}</div></div>}
          {Boolean(chapter.data?.outputs.memory_delta?.character_card_changes?.length) && <section className="character-change-panel"><header><UsersRound size={14} /><strong>角色档案变更</strong><span>批准本章后生效</span></header>{chapter.data?.outputs.memory_delta?.character_card_changes?.map((change) => <article className="character-change-item" key={change.character_id}><span>{change.action === "add" ? "新增" : "更新"}</span><div><strong>{change.proposed_card.name}</strong><p>{change.reason}</p><small>{change.proposed_card.identities.map((identity) => identity.name).join(" · ")} · {change.evidence_refs.length} 条原文依据</small></div></article>)}</section>}
          {plan.scenes.map((scene, sceneIndex) => <article className="scene-editor-card" key={scene.id}>
            <div className="scene-editor-heading"><span>{String(sceneIndex + 1).padStart(2, "0")}</span><input aria-label={`场景 ${sceneIndex + 1} 标题`} value={scene.title} onChange={(event) => updateScene(sceneIndex, { title: event.target.value })} /><button className="icon-button" title="删除场景" aria-label={`删除场景 ${sceneIndex + 1}`} onClick={() => setPlan({ ...plan, scenes: plan.scenes.filter((_, index) => index !== sceneIndex) })}><X size={14} /></button></div>
            <div className="scene-meta-row"><label>地点<input value={scene.location} onChange={(event) => updateScene(sceneIndex, { location: event.target.value })} /></label><label>时间<input value={scene.time_hint} onChange={(event) => updateScene(sceneIndex, { time_hint: event.target.value })} /></label></div>
            <label className="scene-goal">表演目标<input value={scene.dramatic_goal} onChange={(event) => updateScene(sceneIndex, { dramatic_goal: event.target.value })} /></label>
            <div className="dialogue-editor-list">{scene.lines.map((line, lineIndex) => {
              const availableSpeakers = speakerOptions.some((item) => item.id === line.speaker_id) ? speakerOptions : [...speakerOptions, { id: line.speaker_id, name: line.speaker_name }];
              const lineCharacter = characters.data?.find((item) => item.id === line.speaker_id);
              const identityOptions = lineCharacter?.identities ?? [];
              const availableIdentities = identityOptions.some((item) => item.id === line.identity_id) ? identityOptions : [...identityOptions, { id: line.identity_id, name: line.identity_name }];
              return <div className="dialogue-editor-row" key={line.id}>
                <div className="dialogue-controls"><select className={`line-kind-select ${line.kind}`} aria-label="句子类型" value={line.kind} onChange={(event) => { const kind = event.target.value as DialogueLine["kind"]; const targetCharacter = kind === "narration" ? characters.data?.find((item) => item.id === "narrator") : lineCharacter?.role !== "narrator" ? lineCharacter : characters.data?.find((item) => item.role !== "narrator"); const identity = preferredIdentity(targetCharacter, kind); updateLine(sceneIndex, lineIndex, { kind, speaker_id: targetCharacter?.id ?? "narrator", speaker_name: targetCharacter?.name ?? "旁白", identity_id: identity?.id ?? "narrator-default", identity_name: identity?.name ?? "旁白" }); }}><option value="narration">旁白</option><option value="dialogue">对白</option><option value="inner_voice">内心声</option><option value="voiceover">画外声</option></select><select aria-label="说话角色" value={line.speaker_id} onChange={(event) => { const speaker = availableSpeakers.find((item) => item.id === event.target.value); const targetCharacter = characters.data?.find((item) => item.id === event.target.value); const narration = event.target.value === "narrator"; const kind = narration ? "narration" : line.kind === "inner_voice" || line.kind === "voiceover" ? line.kind : "dialogue"; const identity = preferredIdentity(targetCharacter, kind); updateLine(sceneIndex, lineIndex, { kind, speaker_id: event.target.value, speaker_name: speaker?.name ?? line.speaker_name, identity_id: identity?.id ?? `${event.target.value}:default`, identity_name: identity?.name ?? speaker?.name ?? line.identity_name }); }}>{availableSpeakers.map((speaker) => <option key={speaker.id} value={speaker.id}>{speaker.name}</option>)}</select>{availableIdentities.length > 0 && <select aria-label="身份声线" value={line.identity_id} onChange={(event) => { const identity = availableIdentities.find((item) => item.id === event.target.value); updateLine(sceneIndex, lineIndex, { identity_id: event.target.value, identity_name: identity?.name ?? line.identity_name }); }}>{availableIdentities.map((identity) => <option key={identity.id} value={identity.id}>{identity.name}</option>)}</select>}<select aria-label="表演方式" value={line.performance} onChange={(event) => updateLine(sceneIndex, lineIndex, { performance: event.target.value })}><option value="neutral">自然</option><option value="restrained">克制</option><option value="happy">喜悦</option><option value="angry">愤怒</option><option value="sad">悲伤</option><option value="fear">惊惧</option><option value="whisper">低语</option>{!["neutral", "restrained", "happy", "angry", "sad", "fear", "whisper"].includes(line.performance) && <option value={line.performance}>{line.performance}</option>}</select></div>
                <textarea aria-label={line.kind === "narration" ? "旁白内容" : line.kind === "inner_voice" ? `${line.speaker_name}内心声` : line.kind === "voiceover" ? `${line.speaker_name}画外声` : `${line.speaker_name}对白`} rows={Math.max(2, Math.ceil(line.text.length / 34))} value={line.text} onChange={(event) => updateLine(sceneIndex, lineIndex, { text: event.target.value })} />
                <div className="dialogue-footer">{line.source_refs.length ? <button onClick={() => document.getElementById(line.source_refs[0])?.scrollIntoView({ behavior: "smooth", block: "center" })}><Search size={12} /> 原文依据 {line.source_refs.length}</button> : <span>过场补写</span>}<label><input type="checkbox" checked={line.bridge} onChange={(event) => updateLine(sceneIndex, lineIndex, { bridge: event.target.checked, source_refs: event.target.checked ? [] : line.source_refs })} /> 过场</label><button className="remove-line" aria-label="删除这句" onClick={() => updateScene(sceneIndex, { lines: scene.lines.filter((_, index) => index !== lineIndex) })}><X size={12} /></button></div>
              </div>;
            })}</div>
            <button className="add-line-button" onClick={() => addLine(sceneIndex)}><Plus size={13} /> 添加一句</button>
          </article>)}
          <button className="add-scene-button" onClick={addScene}><Plus size={14} /> 添加场景</button>
        </div> : <EmptyState icon={FileText} title="本章尚无台本" body="点击“重构台本”创建场景与对白。" />}{error && <div className="editor-error">{error}</div>}</section>
      </div>
    </div>
  );
}

function RetrievalReceiptPanel({ receipt }: { receipt?: RetrievalReceipt }) {
  if (!receipt) return null;
  return (
    <details className="retrieval-receipt">
      <summary><Search size={13} /><span>相关旧章</span><strong>{receipt.selected.length}</strong></summary>
      <div className="retrieval-content">
        <div className="retrieval-hits">
          {receipt.selected.map((hit) => <article key={hit.source_ref}><div><strong>第 {hit.chapter_ordinal} 章 · {hit.chapter_title}</strong></div><p>{hit.excerpt}</p><small>{hit.reason}</small></article>)}
          {!receipt.selected.length && <span className="muted">没有需要回顾的旧章。</span>}
        </div>
      </div>
    </details>
  );
}

function ReviewRoom({ project }: { project: Project }) {
  const workspace = useWorkspace();
  const chapters = useQuery({ queryKey: ["chapters", project.id], queryFn: () => api.chapters(project.id) });
  const chapterId = workspace.selectedChapterId ?? chapters.data?.find((item) => item.audio_revision > 0)?.id ?? chapters.data?.[0]?.id;
  const selected = chapters.data?.find((item) => item.id === chapterId);
  const detail = useQuery({ queryKey: ["chapter", project.id, chapterId], queryFn: () => api.chapter(project.id, chapterId!), enabled: Boolean(chapterId) });
  const outputPath = detail.data?.outputs.cue_sheet?.master_path
    ?? (selected ? `chapters/${String(selected.ordinal).padStart(4, "0")}/output/master.wav` : "");
  return (
    <div className="page-stack">
      <div className="review-header"><select value={chapterId ?? ""} onChange={(event) => workspace.selectChapter(event.target.value)}>{chapters.data?.map((chapter) => <option key={chapter.id} value={chapter.id}>{chapter.ordinal} · {chapter.title}</option>)}</select><div><h2>{selected?.title ?? "章节审片"}</h2><p>对白、配乐与音效独立总线 · 48kHz / 24-bit</p></div><button className="secondary-button" onClick={() => api.exportProject(project.id)}><Download size={15} /> 导出工程包</button></div>
      {!selected?.audio_revision ? <section className="panel"><EmptyState icon={FileAudio} title="本章尚无成片" body="完成章节声音生成后，可在这里审听波形与分轨。" /></section> : <>
        <section className="panel master-player"><div className="track-label"><span className="track-color master" /><div><strong>成片</strong><span>-16 LUFS · ≤ -1 dBTP</span></div></div><AudioPreview projectId={project.id} path={outputPath} /></section>
        <div className="review-grid"><section className="panel track-panel"><PanelHeading title="声音层" subtitle="人物声音出现时自动压低配乐" /><TrackRow color="narration" icon={Mic2} name="旁白" note="全书固定旁白音色" /><TrackRow color="dialogue" icon={MessageSquareText} name="人物对白" note="按角色与身份锁定音色" /><TrackRow color="inner-voice" icon={Bot} name="内心声" note="内在身份独立音色" /><TrackRow color="voiceover" icon={FileText} name="画外声" note="信件、记录与回忆中的角色声音" /><TrackRow color="music" icon={Music2} name="配乐" note="全章连续覆盖，随剧情换乐并自动闪避" /><TrackRow color="sfx" icon={AudioLines} name="音效与环境声" note="动作与空间氛围" /></section><section className="panel cue-panel"><PanelHeading title="声音时间线" subtitle={`${detail.data?.outputs.cue_sheet?.cues.length ?? 0} 条声音线索`} /><div className="cue-list">{detail.data?.outputs.cue_sheet?.cues.map((cue) => <div className="cue-row" key={cue.id}><span className={`cue-kind ${cue.kind}`}>{cueKindLabel(cue.kind)}</span><div><strong>{cue.speaker_name && <em>{cue.identity_name && cue.identity_name !== cue.speaker_name ? `${cue.speaker_name} · ${cue.identity_name}` : cue.speaker_name}</em>}{cue.prompt}</strong><span>{formatTime(cue.start_ms)} · {(cue.duration_ms / 1000).toFixed(1)}s · {cue.gain_db} dB{cue.pause_after_ms > 0 ? ` · 间隔 ${(cue.pause_after_ms / 1000).toFixed(2)}s` : ""}</span></div></div>)}</div></section></div>
      </>}
    </div>
  );
}

function JobsView({ project }: { project: Project }) {
  const queryClient = useQueryClient();
  const jobs = useQuery({ queryKey: ["jobs", project.id], queryFn: () => api.jobs(project.id), refetchInterval: 1_200 });
  const approve = useMutation({ mutationFn: (jobId: string) => api.approve(project.id, jobId), onSuccess: () => { queryClient.invalidateQueries({ queryKey: ["jobs", project.id] }); queryClient.invalidateQueries({ queryKey: ["chapters", project.id] }); queryClient.invalidateQueries({ queryKey: ["chapter", project.id] }); queryClient.invalidateQueries({ queryKey: ["characters", project.id] }); } });
  const cancel = useMutation({ mutationFn: (jobId: string) => api.cancel(project.id, jobId), onSuccess: () => queryClient.invalidateQueries({ queryKey: ["jobs", project.id] }) });
  return (
    <section className="panel jobs-panel"><PanelHeading title="制作队列" subtitle="查看正在进行与等待确认的任务" /><div className="jobs-table"><div className="jobs-head"><span>任务</span><span>当前步骤</span><span>进度</span><span>状态</span><span /></div>{jobs.data?.map((job) => <div className="job-row" key={job.id}><div className="job-name"><JobIcon kind={job.kind} /><div><strong>{jobLabel(job.kind)}</strong></div></div><JobStage job={job} /><Progress value={job.progress} label={job.status === "running" ? `${Math.round(job.progress * 100)}%` : undefined} /><StatusBadge value={job.status} /><div className="job-actions">{job.status === "waiting_review" && <button className="small-button success" onClick={() => approve.mutate(job.id)}><Check size={13} /> 批准</button>}{["pending", "running"].includes(job.status) && <button className="icon-button" onClick={() => cancel.mutate(job.id)} title="取消"><Square size={13} /></button>}{job.status === "failed" && <span className="error-dot" title={job.error}>!</span>}</div></div>)}</div>{!jobs.data?.length && <EmptyState icon={Activity} title="制作队列为空" body="分析全书或生成章节后，可以在这里查看进度。" />}</section>
  );
}

function DirectorView({ project }: { project: Project }) {
  const [messages, setMessages] = useState<Array<{ role: "director" | "user"; text: string }>>([{ role: "director", text: `《${project.config.title}》已经准备好。你可以让我梳理全书、查找相关情节、制作指定章节、查看进度或导出作品。` }]);
  const [value, setValue] = useState("");
  const send = useMutation({ mutationFn: (message: string) => api.director(project.id, message), onSuccess: (response) => setMessages((items) => [...items, { role: "director", text: response.message }]) });
  function submit(event: FormEvent) { event.preventDefault(); const text = value.trim(); if (!text) return; setMessages((items) => [...items, { role: "user", text }]); setValue(""); send.mutate(text); }
  return (
    <div className="director-layout"><section className="director-chat"><div className="director-identity"><div className="director-avatar"><Bot size={20} /></div><div><strong>声音导演</strong><span><i /> 准备就绪</span></div></div><div className="messages">{messages.map((message, index) => <div className={`message ${message.role}`} key={index}>{message.role === "director" && <Bot size={15} />}<p>{message.text}</p></div>)}{send.isPending && <div className="message director"><LoaderCircle className="spin" size={15} /><p>正在处理…</p></div>}</div><form className="chat-composer" onSubmit={submit}><input value={value} onChange={(event) => setValue(event.target.value)} placeholder="例如：回顾蓝色的信，或制作第 3 章" /><button className="primary-button" disabled={!value.trim() || send.isPending}>发送</button></form></section><aside className="panel director-tools"><PanelHeading title="常用指令" subtitle="你可以直接这样说" />{["分析整部小说", "整理角色与声音", "查找相关情节", "制作或重做指定章节", "查看制作进度", "导出可编辑工程包"].map((item) => <div className="allowed-tool" key={item}><Check size={14} />{item}</div>)}</aside></div>
  );
}

function ModelsView() {
  const queryClient = useQueryClient();
  const models = useQuery({ queryKey: ["models"], queryFn: api.models, refetchInterval: 3_000 });
  const accept = useMutation({ mutationFn: api.acceptModel, onSuccess: () => queryClient.invalidateQueries({ queryKey: ["models"] }) });
  const install = useMutation({ mutationFn: api.installModel, onSuccess: () => queryClient.invalidateQueries({ queryKey: ["models"] }) });
  const [deepseekKey, setDeepseekKey] = useState("");
  const [hfToken, setHfToken] = useState("");
  const [saved, setSaved] = useState<string>();
  async function saveSecret(ref: string, value: string) {
    if (!value) return;
    if (window.__TAURI_INTERNALS__) await invoke("store_secret", { secretRef: ref, value });
    await api.setSecret(ref, value);
    setSaved(ref); if (ref.includes("deepseek")) setDeepseekKey(""); else setHfToken("");
  }
  return (
    <div className="page-stack">
      <section className="panel credentials-panel"><PanelHeading title="服务连接" subtitle="添加改编与资源服务" /><div className="credential-grid"><SecretField label="DeepSeek 访问密钥" value={deepseekKey} onChange={setDeepseekKey} onSave={() => saveSecret("provider.deepseek.api_key", deepseekKey)} saved={saved === "provider.deepseek.api_key"} /><SecretField label="Hugging Face 访问密钥" value={hfToken} onChange={setHfToken} onSave={() => saveSecret("provider.huggingface.token", hfToken)} saved={saved === "provider.huggingface.token"} /></div></section>
      <section className="panel model-panel"><PanelHeading title="声音与理解资源" subtitle="选择本作需要的声音、音乐与理解能力" /><div className="model-list">{models.data?.map((model) => <ModelRow key={model.id} model={model} onAccept={() => accept.mutate(model.id)} onInstall={() => install.mutate(model.id)} />)}</div></section>
    </div>
  );
}

function ModelRow({ model, onAccept, onInstall }: { model: ModelEntry; onAccept: () => void; onInstall: () => void }) {
  const source = model.download_source === "modelscope" ? "ModelScope" : model.download_source === "huggingface" ? "官方源" : undefined;
  return <article className="model-row"><div className={`model-icon ${model.provider_kind}`}><ModelKindIcon kind={model.provider_kind} /></div><div className="model-copy"><div><strong>{model.name}</strong>{model.community_backend && <span className="warning-chip">社区后端</span>}{model.gated && <span className="gated-chip">需授权</span>}</div><p>{model.notes}</p><span>{model.repository} · {model.license}</span></div><dl className="model-stats"><div><dt>下载</dt><dd>{model.estimated_download_gb} GB</dd></div><div><dt>内存</dt><dd>约 {model.estimated_memory_gb} GB</dd></div></dl><div className="model-action">{model.installed ? <span className="installed"><Check size={14} /> 已安装{source ? ` · ${source}` : ""}</span> : model.state === "downloading" ? <span className="installing"><LoaderCircle className="spin" size={14} /> 下载中</span> : !model.license_accepted ? <button className="small-button" onClick={onAccept}>查看并接受</button> : <button className="small-button" onClick={onInstall}><Download size={13} /> 安装</button>}{model.error && <span className="model-error" title={model.error}>安装失败</span>}</div></article>;
}

function Onboarding({ onClose, onImport }: { onClose: () => void; onImport: () => void }) {
  const [step, setStep] = useState(0);
  return (
    <div className="modal-backdrop onboarding-backdrop">
      <div className="onboarding-dialog">
        <div className="onboarding-topbar">
          <div className="onboarding-progress" aria-label={`第 ${step + 1} 步，共 3 步`}>
            {[0, 1, 2].map((item) => <span key={item} className={item <= step ? "active" : ""} />)}
          </div>
          <button className="icon-button" onClick={onClose} aria-label="关闭使用指南"><X size={17} /></button>
        </div>

        {step === 0 && (
          <div className="onboarding-page welcome-page">
            <div className="onboarding-mark"><AudioLines size={30} /></div>
            <span className="eyebrow">欢迎来到 NovelCast</span>
            <h2>让小说成为一场声音演出</h2>
            <p>从文字出发，为每个角色找到合适的声音，让对白、配乐和环境共同推动故事。</p>
            <div className="welcome-points">
              <span><Check size={14} /> 人物拥有自己的声音</span>
              <span><Check size={14} /> 每章可以独立制作</span>
              <span><Check size={14} /> 成片可以继续精修</span>
            </div>
          </div>
        )}

        {step === 1 && (
          <div className="onboarding-page">
            <span className="eyebrow">创作旅程</span>
            <h2>一章广播剧，四步完成</h2>
            <div className="journey-grid">
              <article><span>01</span><BookOpen size={21} /><h3>整理故事</h3><p>找到章节、角色与关键情节</p></article>
              <article><span>02</span><Mic2 size={21} /><h3>确定声音</h3><p>试听并锁定旁白与人物音色</p></article>
              <article><span>03</span><MessageSquareText size={21} /><h3>制作章节</h3><p>改编场景、对白、配乐与环境声</p></article>
              <article><span>04</span><AudioLines size={21} /><h3>审听成片</h3><p>逐章确认，随时重做一句或一场</p></article>
            </div>
          </div>
        )}

        {step === 2 && (
          <div className="onboarding-page ready-page">
            <div className="ready-art"><BookOpen size={38} /></div>
            <span className="eyebrow">开始创作</span>
            <h2>准备好你的第一部作品</h2>
            <p>选择小说文件，确认章节后就可以梳理故事和角色。长篇作品也能按章推进。</p>
            <div className="format-row"><span>TXT</span><span>EPUB</span><span>DOCX</span><span>PDF</span><span>Markdown</span></div>
          </div>
        )}

        <div className="onboarding-actions">
          {step > 0 ? <button className="secondary-button" onClick={() => setStep((value) => value - 1)}>上一步</button> : <span />}
          {step < 2 ? <button className="primary-button" onClick={() => setStep((value) => value + 1)}>继续 <ArrowRight size={15} /></button> : <div><button className="secondary-button" onClick={onClose}>稍后看看</button><button className="primary-button" onClick={onImport}><Upload size={15} /> 选择小说</button></div>}
        </div>
      </div>
    </div>
  );
}

function ImportDialog({ projects, onClose, onImported }: { projects: Project[]; onClose: () => void; onImported: (id: string) => void }) {
  const [tab, setTab] = useState<"file" | "paste" | "library">(projects.length ? "library" : "file");
  const [title, setTitle] = useState("");
  const [text, setText] = useState("");
  const [error, setError] = useState<string>();
  const [busy, setBusy] = useState(false);
  const workspace = useWorkspace();
  async function chooseFile() {
    setError(undefined);
    try {
      const selected = await open({ multiple: false, directory: false, filters: [{ name: "小说与文稿", extensions: ["txt", "md", "epub", "docx", "pdf", "html", "rtf", "zip", "mobi", "azw3"] }] });
      if (!selected) return;
      setBusy(true); const result = await api.importPath(selected); onImported(result.project.id);
    } catch (reason) { setError((reason as Error).message); } finally { setBusy(false); }
  }
  async function pasteImport() { setBusy(true); setError(undefined); try { const result = await api.importText(title, text); onImported(result.project.id); } catch (reason) { setError((reason as Error).message); } finally { setBusy(false); } }
  return <div className="modal-backdrop" onMouseDown={(event) => event.target === event.currentTarget && onClose()}><div className="import-dialog"><div className="modal-title"><div><span className="eyebrow">作品书架</span><h2>导入小说</h2></div><button className="icon-button" onClick={onClose}><X size={17} /></button></div><div className="tab-row"><button className={tab === "file" ? "active" : ""} onClick={() => setTab("file")}>本地文件</button><button className={tab === "paste" ? "active" : ""} onClick={() => setTab("paste")}>粘贴文本</button>{projects.length > 0 && <button className={tab === "library" ? "active" : ""} onClick={() => setTab("library")}>已有作品</button>}</div>{tab === "file" && <div className="drop-zone"><Upload size={28} /><h3>选择小说文件或章节 ZIP</h3><p>TXT、Markdown、无 DRM EPUB、DOCX、文本型 PDF、HTML 与 RTF</p><button className="primary-button" onClick={chooseFile} disabled={busy}>{busy ? <LoaderCircle className="spin" size={15} /> : <Upload size={15} />} 选择文件</button><span>扫描 PDF 需要可选 Tesseract；MOBI/AZW3 需要 Calibre</span></div>}{tab === "paste" && <div className="form-stack import-paste"><label className="field-label">作品名<input value={title} onChange={(event) => setTitle(event.target.value)} placeholder="输入作品名" /></label><label className="field-label">小说正文<textarea rows={10} value={text} onChange={(event) => setText(event.target.value)} placeholder="粘贴一个或多个章节…" /></label><button className="primary-button" onClick={pasteImport} disabled={busy || !title.trim() || !text.trim()}>{busy ? <LoaderCircle className="spin" size={15} /> : <Plus size={15} />} 创建项目</button></div>}{tab === "library" && <div className="library-list">{projects.map((project) => <button key={project.id} onClick={() => { workspace.selectProject(project.id); onClose(); }}><span className="project-cover"><BookOpen size={17} /></span><div><strong>{project.config.title}</strong><span>{project.chapter_count} 章 · {new Date(project.updated_at).toLocaleDateString()}</span></div><ChevronDown className="rotate-negative" size={15} /></button>)}</div>}{error && <div className="dialog-error"><CircleAlert size={15} />{error}</div>}</div></div>;
}

function AudioPreview({ projectId, path, compact = false }: { projectId: string; path: string; compact?: boolean }) {
  const container = useRef<HTMLDivElement>(null);
  const wavesurfer = useRef<WaveSurfer | undefined>(undefined);
  const [playing, setPlaying] = useState(false);
  const [loaded, setLoaded] = useState(false);
  useEffect(() => {
    let disposed = false;
    artifactRequest(`/v1/projects/${projectId}/files?path=${encodeURIComponent(path)}`).then(({ url, headers }) => {
      if (disposed || !container.current) return;
      const instance = WaveSurfer.create({ container: container.current, height: compact ? 40 : 72, waveColor: "#6b6e76", progressColor: "#d6a96d", cursorColor: "#efe8db", barWidth: 2, barGap: 2, barRadius: 2, normalize: true, fetchParams: { headers } });
      instance.on("ready", () => setLoaded(true)); instance.on("finish", () => setPlaying(false)); instance.load(url); wavesurfer.current = instance;
    });
    return () => { disposed = true; wavesurfer.current?.destroy(); wavesurfer.current = undefined; };
  }, [projectId, path, compact]);
  return <div className={`audio-preview ${compact ? "compact" : ""}`}><button className="play-button" aria-label={playing ? "暂停" : "播放"} disabled={!loaded} onClick={() => { wavesurfer.current?.playPause(); setPlaying((value) => !value); }}>{playing ? <Pause size={15} /> : <Play size={15} />}</button><div className="waveform" ref={container} /></div>;
}

function Metric({ icon: Icon, label, value, note }: { icon: typeof Library; label: string; value: string | number; note: string }) { return <article className="metric-card"><div className="metric-icon"><Icon size={17} /></div><div><span>{label}</span><strong>{value}</strong><p>{note}</p></div></article>; }
function PanelHeading({ title, subtitle, action }: { title: string; subtitle?: string; action?: ReactNode }) { return <div className="panel-heading"><div><h3>{title}</h3>{subtitle && <p>{subtitle}</p>}</div>{action}</div>; }
function Progress({ value, label }: { value: number; label?: string }) { return <div className="progress-wrap"><div className="progress-track"><i style={{ width: `${Math.max(2, value * 100)}%` }} /></div>{label && <span>{label}</span>}</div>; }
function StatusBadge({ value }: { value: string }) { const labels: Record<string, string> = { imported: "已导入", analyzed: "已分析", scripted: "台本完成", rendered: "待审片", approved: "已批准", stale: "需重算", pending: "排队中", running: "生成中", waiting_review: "待审阅", succeeded: "已完成", failed: "失败", cancelled: "已取消", continuity_blocked: "连续性阻断", voice_locked: "音色已锁定", voice_pending: "待选角", loading: "载入中" }; return <span className={`status-badge is-${value}`}>{labels[value] ?? value}</span>; }
function RangeField({ label, value, onCommit }: { label: string; value: number; onCommit: (value: number) => void }) { const [local, setLocal] = useState(value); useEffect(() => setLocal(value), [value]); return <label className="range-field"><span>{label}<strong>{Math.round(local * 100)}%</strong></span><input type="range" min="0" max="1" step="0.01" value={local} onChange={(event) => setLocal(Number(event.target.value))} onPointerUp={() => onCommit(local)} /></label>; }
function EmptyState({ icon: Icon, title, body }: { icon: typeof FileText; title: string; body: string }) { return <div className="empty-state"><div><Icon size={22} /></div><h3>{title}</h3><p>{body}</p></div>; }
function SkeletonRows() { return <>{[1, 2, 3].map((item) => <div className="skeleton-row" key={item}><i /><span /></div>)}</>; }
function Avatar({ name, small = false }: { name: string; small?: boolean }) { return <div className={`avatar ${small ? "small" : ""}`}>{name.slice(0, 1)}</div>; }
function TrackRow({ color, icon: Icon, name, note }: { color: string; icon: typeof Mic2; name: string; note: string }) { return <div className="track-row"><span className={`track-color ${color}`} /><Icon size={15} /><div><strong>{name}</strong><span>{note}</span></div><SlidersHorizontal size={15} /></div>; }
function JobIcon({ kind }: { kind: string }) { const Icon = kind === "analyze_book" ? Sparkles : kind === "cast_voice" ? Mic2 : kind === "export_project" ? Download : AudioLines; return <div className="job-icon"><Icon size={15} /></div>; }
function JobStage({ job }: { job: Job }) {
  const detail = job.detail;
  const metadata = detail?.metadata ?? {};
  const worker = metadata.worker && typeof metadata.worker === "object"
    ? metadata.worker as { running?: boolean; state?: string }
    : undefined;
  const parts = [
    detail?.current != null && detail.total != null ? `${detail.current}/${detail.total}` : undefined,
    detail?.elapsed_seconds != null ? `已运行 ${formatDuration(detail.elapsed_seconds)}` : undefined,
    detail?.retry ? `重试 ${detail.retry}` : undefined,
    worker?.running ? "Music3 进程运行中" : undefined,
    typeof metadata.duration_ms === "number" ? `目标 ${(metadata.duration_ms / 1000).toFixed(1)} 秒` : undefined,
    typeof metadata.raw_leading_ms === "number" ? `前导空白 ${(metadata.raw_leading_ms / 1000).toFixed(2)} 秒` : undefined,
    typeof metadata.anchor_ms === "number" ? `锚点 ${formatTime(metadata.anchor_ms)}` : undefined,
  ].filter(Boolean);
  return <div className="job-stage"><strong>{stageLabel(detail?.message ?? job.stage)}</strong>{parts.length > 0 && <span>{parts.join(" · ")}</span>}</div>;
}
function ModelKindIcon({ kind }: { kind: string }) { const Icon = kind === "tts" || kind === "enhancement" ? Mic2 : kind === "music" ? Music2 : kind === "sfx" ? AudioLines : kind === "asr" ? FileAudio : kind === "embedding" ? Boxes : Bot; return <Icon size={17} />; }
function DocumentList({ title, values }: { title: string; values: unknown }) { const items = Array.isArray(values) ? values : []; return <><h2>{title}</h2>{items.length ? <ul>{items.map((item, index) => <li key={index}>{String(item)}</li>)}</ul> : <p className="muted">暂无条目</p>}</>; }
function Modal({ title, onClose, children }: { title: string; onClose: () => void; children: ReactNode }) { return <div className="modal-backdrop"><div className="modal-card"><div className="modal-title"><h2>{title}</h2><button className="icon-button" onClick={onClose}><X size={16} /></button></div>{children}</div></div>; }
function SecretField({ label, value, onChange, onSave, saved }: { label: string; value: string; onChange: (value: string) => void; onSave: () => void; saved: boolean }) { return <label className="field-label">{label}<div className="secret-input"><input type="password" autoComplete="off" value={value} onChange={(event) => onChange(event.target.value)} placeholder={saved ? "已安全保存" : "输入访问密钥"} /><button className="small-button" onClick={onSave} disabled={!value}>{saved ? <Check size={13} /> : <Save size={13} />}{saved ? "已保存" : "保存"}</button></div></label>; }
function EmptyLibrary({ onImport }: { onImport: () => void }) { return <div className="empty-library"><div className="empty-art"><BookOpen size={36} /></div><span className="eyebrow">AI 广播剧创作</span><h2>从一部小说开始</h2><p>先认识故事和人物，再按章节改编、配音、配乐、混音和审听。</p><button className="primary-button" onClick={onImport}><Upload size={15} /> 导入小说</button></div>; }
function LaunchScreen() { return <div className="launch-screen"><div className="brand-mark large"><AudioLines size={28} /></div><h1>NovelCast</h1><p>正在打开创作空间</p><LoaderCircle className="spin" size={18} /></div>; }
function ConnectionFailure({ message }: { message: string }) { return <div className="launch-screen error"><div className="brand-mark large"><CircleAlert size={28} /></div><h1>工作台暂时无法打开</h1><p>{message}</p><button className="secondary-button" onClick={() => window.location.reload()}><RefreshCw size={15} /> 重试</button></div>; }
function modeLabel(value: string) { return ({ audiobook: "轻改有声书", faithful: "忠实广播剧", dramatic: "强戏剧化", custom: "自定义改编" } as Record<string, string>)[value] ?? value; }
function reviewLabel(value: string) { return ({ automatic: "全自动", key_gates: "关键节点", scene: "逐场精审", custom: "自定义" } as Record<string, string>)[value] ?? value; }
function preferredIdentity(character: Character | undefined, kind: DialogueLine["kind"]) {
  if (!character) return undefined;
  const preferred = kind === "inner_voice" ? ["inner_self", "historical"] : kind === "voiceover" ? ["historical", "cover", "default", "embodied"] : kind === "narration" ? ["default"] : ["embodied", "cover", "transformation", "default"];
  return character.identities.find((identity) => preferred.includes(identity.identity_type)) ?? character.identities[0];
}

function characterVoiceLocked(character: Character) {
  if (character.identities.length > 0) return character.identities.every((identity) => identity.voice_profile?.approved);
  return Boolean(character.voice_profile?.approved);
}

function identityTypeLabel(value: string) { return ({ default: "常态", embodied: "当前身体", inner_self: "内在自我", cover: "公开身份", historical: "过往身份", transformation: "变身阶段", other: "其他身份" } as Record<string, string>)[value] ?? value; }

function roleLabel(value: string) { return ({ narrator: "旁白", protagonist: "主角", supporting: "配角", antagonist: "对立角色" } as Record<string, string>)[value] ?? value; }
function voiceMode(value: string) { return ({ designed: "设计音色", preset: "预置音色", cloned: "克隆音色" } as Record<string, string>)[value] ?? value; }
function jobLabel(value: string) { return ({ analyze_book: "全书分析", generate_chapter: "章节生成", generate_scene: "场景重跑", cast_voice: "选角试听", export_project: "工程包导出" } as Record<string, string>)[value] ?? value; }
function stageLabel(value: string) { return ({ queued: "等待开始", starting: "正在准备", approved: "已确认", complete: "已完成", cancelled: "已取消", interrupted: "等待恢复", recovered: "恢复中", superseded: "已被新版本替代", schema_upgraded: "需要按当前台本结构重算", failed: "未完成" } as Record<string, string>)[value] ?? value; }
function cueKindLabel(value: string) { return ({ narration: "旁白", dialogue: "对白", inner_voice: "内心声", voiceover: "画外声", music: "配乐", sfx: "音效", ambience: "环境" } as Record<string, string>)[value] ?? value; }
function formatTime(ms: number) { const seconds = Math.floor(ms / 1000); return `${String(Math.floor(seconds / 60)).padStart(2, "0")}:${String(seconds % 60).padStart(2, "0")}`; }
function formatDuration(seconds: number) { const value = Math.max(0, Math.floor(seconds)); return `${String(Math.floor(value / 60)).padStart(2, "0")}:${String(value % 60).padStart(2, "0")}`; }

export default App;
