use rand::distr::{Alphanumeric, SampleString};
use serde::{Deserialize, Serialize};
use std::os::unix::process::CommandExt;
use std::{
    io::{BufRead, BufReader},
    net::{SocketAddr, TcpStream},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::Mutex,
    time::{Duration, Instant},
};
use tauri::{AppHandle, Manager, RunEvent, State};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct ServiceSession {
    base_url: String,
    token: String,
}

struct BackendProcess {
    child: Child,
    workers: Vec<Child>,
    session: ServiceSession,
}

impl Drop for BackendProcess {
    fn drop(&mut self) {
        for worker in &mut self.workers {
            terminate_process_group(worker);
        }
        terminate_process_group(&mut self.child);
    }
}

fn managed_command(executable: &Path) -> Command {
    let mut command = Command::new(executable);
    command
        .process_group(0)
        .env("NOVELCAST_PARENT_PID", std::process::id().to_string());
    command
}

fn terminate_process_group(child: &mut Child) {
    let process_group = child.id() as i32;
    unsafe {
        libc::killpg(process_group, libc::SIGTERM);
    }
    for _ in 0..20 {
        if matches!(child.try_wait(), Ok(Some(_))) {
            return;
        }
        std::thread::sleep(std::time::Duration::from_millis(25));
    }
    unsafe {
        libc::killpg(process_group, libc::SIGKILL);
    }
    let _ = child.wait();
}

#[derive(Default)]
struct BackendState {
    process: Mutex<Option<BackendProcess>>,
    launch_gate: tokio::sync::Mutex<()>,
}

#[derive(Deserialize)]
struct Handshake {
    event: String,
    host: String,
    port: u16,
}

#[tauri::command]
async fn ensure_backend(
    app: AppHandle,
    state: State<'_, BackendState>,
) -> Result<ServiceSession, String> {
    let _launch_guard = state.launch_gate.lock().await;
    if let Some(process) = state
        .process
        .lock()
        .map_err(|_| "backend state poisoned")?
        .as_ref()
    {
        return Ok(process.session.clone());
    }

    let data_dir = app
        .path()
        .app_data_dir()
        .map_err(|error| format!("cannot resolve app data directory: {error}"))?;
    std::fs::create_dir_all(&data_dir)
        .map_err(|error| format!("cannot create app data directory: {error}"))?;
    let executable = resolve_backend_executable(&app)?;
    let uv = resolve_bundled_executable(&app, "uv");
    let catalog = if cfg!(debug_assertions) {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models/catalog.json")
    } else {
        app.path()
            .resource_dir()
            .map_err(|error| format!("cannot resolve resource directory: {error}"))?
            .join("models/catalog.json")
    };
    let token = Alphanumeric.sample_string(&mut rand::rng(), 48);
    let token_for_process = token.clone();
    let home_dir = app
        .path()
        .home_dir()
        .map_err(|error| format!("cannot resolve home directory: {error}"))?;
    let worker_executable = executable.clone();
    let worker_home_dir = home_dir.clone();
    let worker_data_dir = data_dir.clone();
    let process = tauri::async_runtime::spawn_blocking(move || {
        spawn_backend(
            &executable,
            uv.as_deref(),
            &data_dir,
            &catalog,
            &token_for_process,
        )
    })
    .await
    .map_err(|error| format!("backend launch task failed: {error}"))??;
    let session = process.session.clone();
    *state
        .process
        .lock()
        .map_err(|_| "backend state poisoned")? = Some(process);
    let worker_app = app.clone();
    tauri::async_runtime::spawn(async move {
        let workers = tauri::async_runtime::spawn_blocking(move || {
            spawn_available_model_workers(
                &worker_executable,
                &worker_home_dir,
                &worker_data_dir,
            )
        })
        .await
        .unwrap_or_default();
        if let Ok(mut backend) = worker_app.state::<BackendState>().process.lock() {
            if let Some(process) = backend.as_mut() {
                process.workers.extend(workers);
                return;
            }
        }
        for mut worker in workers {
            terminate_process_group(&mut worker);
        }
    });
    Ok(session)
}

#[tauri::command]
async fn unlock_secrets(state: State<'_, BackendState>) -> Result<(), String> {
    let session = state
        .process
        .lock()
        .map_err(|_| "backend state poisoned")?
        .as_ref()
        .map(|process| process.session.clone())
        .ok_or("local service is not running")?;
    hydrate_known_secrets(&session).await;
    Ok(())
}

#[tauri::command]
async fn store_secret(secret_ref: String, value: String) -> Result<(), String> {
    if secret_ref.len() < 3 || value.is_empty() {
        return Err("invalid secret".into());
    }
    let entry = keyring::Entry::new("app.novelcast.desktop", &secret_ref)
        .map_err(|error| format!("Keychain entry error: {error}"))?;
    entry
        .set_password(&value)
        .map_err(|error| format!("Keychain write failed: {error}"))
}

fn spawn_backend(
    executable: &Path,
    uv: Option<&Path>,
    data_dir: &Path,
    catalog: &Path,
    token: &str,
) -> Result<BackendProcess, String> {
    let mut child_command = managed_command(executable);
    if let Some(uv) = uv {
        child_command.env("NOVELCAST_UV_BIN", uv);
    }
    let mut child = child_command
        .arg("serve")
        .arg("--data-dir")
        .arg(data_dir)
        .env("NOVELCAST_AUTH_TOKEN", token)
        .env("NOVELCAST_MODEL_CATALOG", catalog)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|error| format!("cannot start local service at {}: {error}", executable.display()))?;
    let stdout = child.stdout.take().ok_or("local service stdout unavailable")?;
    let mut reader = BufReader::new(stdout);
    let mut first_line = String::new();
    reader
        .read_line(&mut first_line)
        .map_err(|error| format!("cannot read local service handshake: {error}"))?;
    let handshake: Handshake = serde_json::from_str(first_line.trim())
        .map_err(|error| format!("invalid local service handshake: {error}"))?;
    if handshake.event != "ready" || handshake.host != "127.0.0.1" {
        let _ = child.kill();
        return Err("local service refused loopback-only handshake".into());
    }
    std::thread::spawn(move || {
        for line in reader.lines() {
            if line.is_err() {
                break;
            }
        }
    });
    Ok(BackendProcess {
        child,
        workers: Vec::new(),
        session: ServiceSession {
            base_url: format!("http://127.0.0.1:{}", handshake.port),
            token: token.to_string(),
        },
    })
}

fn spawn_available_model_workers(
    executable: &Path,
    home_dir: &Path,
    data_dir: &Path,
) -> Vec<Child> {
    let hub = home_dir.join(".cache/huggingface/hub");
    let modelscope = home_dir.join(".cache/modelscope/models");
    let mut workers = Vec::new();
    // MLX Audio has the largest import graph. Let it finish unpacking before
    // starting the other one-file workers so first launch is deterministic.
    if let Ok(mut child) = spawn_worker(
        executable,
        &["worker-audio", "--port", "17831"],
        data_dir,
    ) {
        if wait_for_worker(&mut child, 17831, Duration::from_secs(45)) {
            workers.push(child);
        } else {
            terminate_process_group(&mut child);
        }
    }
    let llm_revision = "50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b";
    let llm_on_huggingface = hub
        .join("models--mlx-community--Qwen3-4B-Instruct-2507-4bit/snapshots")
        .join(llm_revision)
        .is_dir();
    let llm_on_modelscope = modelscope
        .join("mlx-community--Qwen3-4B-Instruct-2507-4bit/snapshots/master/model.safetensors")
        .is_file();
    if llm_on_huggingface || llm_on_modelscope {
        let llm_model = if llm_on_modelscope {
            modelscope
                .join("mlx-community--Qwen3-4B-Instruct-2507-4bit/snapshots/master")
                .to_string_lossy()
                .into_owned()
        } else {
            "mlx-community/Qwen3-4B-Instruct-2507-4bit".to_string()
        };
        if let Ok(child) = spawn_worker(
            executable,
            &[
                "worker-llm",
                "--model",
                &llm_model,
                "--port",
                "17829",
            ],
            data_dir,
        ) {
            workers.push(child);
        }
    }
    let embedding_revision = "407ad2329cd30702720aafe83f74a1ba30fdfbca";
    let embedding_on_huggingface = hub
        .join("models--mlx-community--Qwen3-Embedding-0.6B-8bit/snapshots")
        .join(embedding_revision)
        .is_dir();
    let embedding_on_modelscope = modelscope
        .join("mlx-community--Qwen3-Embedding-0.6B-8bit/snapshots/master/model.safetensors")
        .is_file();
    if embedding_on_huggingface || embedding_on_modelscope {
        let embedding_model = if embedding_on_modelscope {
            modelscope
                .join("mlx-community--Qwen3-Embedding-0.6B-8bit/snapshots/master")
                .to_string_lossy()
                .into_owned()
        } else {
            "mlx-community/Qwen3-Embedding-0.6B-8bit".to_string()
        };
        if let Ok(child) = spawn_worker(
            executable,
            &[
                "worker-embedding",
                "--model",
                &embedding_model,
                "--port",
                "17830",
            ],
            data_dir,
        ) {
            workers.push(child);
        }
    }
    let speaker_revision = "a9cb9321b07b4ee5b0ea47fdd25242d9cacd824a";
    let speaker_huggingface = hub
        .join("models--vedk00--ecapa-voxceleb-speaker-embedding-onnx/snapshots")
        .join(speaker_revision);
    let speaker_managed_marker = data_dir
        .join("models/ecapa-voxceleb")
        .join(speaker_revision)
        .join(".snapshot-path");
    let speaker_model = if speaker_huggingface
        .join("model/ecapa-speaker-v1.onnx")
        .is_file()
    {
        Some(speaker_huggingface)
    } else {
        std::fs::read_to_string(speaker_managed_marker)
            .ok()
            .map(|path| PathBuf::from(path.trim()))
            .filter(|path| path.join("model/ecapa-speaker-v1.onnx").is_file())
    };
    if let Some(speaker_model) = speaker_model {
        let speaker_argument = speaker_model.to_string_lossy().into_owned();
        if let Ok(child) = spawn_worker(
            executable,
            &[
                "worker-speaker",
                "--model",
                &speaker_argument,
                "--port",
                "17834",
            ],
            data_dir,
        ) {
            workers.push(child);
        }
    }
    let enhancement_revision = "dd04b1b736b9f49951433b7f051cd8d32eb024b6";
    let enhancement_huggingface = hub
        .join("models--starkdmi--MossFormer2-SE-fp16/snapshots")
        .join(enhancement_revision);
    let enhancement_marker = data_dir
        .join("models/clearer-voice-mlx")
        .join(enhancement_revision)
        .join(".snapshot-path");
    let enhancement_model = if enhancement_huggingface
        .join("model.safetensors")
        .is_file()
    {
        Some(enhancement_huggingface)
    } else {
        std::fs::read_to_string(enhancement_marker)
            .ok()
            .map(|path| PathBuf::from(path.trim()))
            .filter(|path| {
                path.join("config.json").is_file() && path.join("model.safetensors").is_file()
            })
    };
    if let Some(enhancement_model) = enhancement_model {
        let enhancement_argument = enhancement_model.to_string_lossy().into_owned();
        if let Ok(child) = spawn_worker(
            executable,
            &[
                "worker-enhancement",
                "--model",
                &enhancement_argument,
                "--port",
                "17835",
            ],
            data_dir,
        ) {
            workers.push(child);
        }
    }
    let music_revision = "10aa4ca578d04c6f5256c1bc22fc8405a09602b5";
    let music_modelscope = modelscope
        .join("mlx-community--MiniMax-Music3-8bit/snapshots/master");
    let music_huggingface = hub
        .join("models--mlx-community--MiniMax-Music3-8bit/snapshots")
        .join(music_revision);
    let music_files = [
        "config.json",
        "model-00001-of-00003.safetensors",
        "model-00002-of-00003.safetensors",
        "model-00003-of-00003.safetensors",
        "model.safetensors.index.json",
        "tokenizer/tokenizer.json",
    ];
    let music_path = if music_files
        .iter()
        .all(|filename| music_modelscope.join(filename).is_file())
    {
        Some(music_modelscope)
    } else if music_files
        .iter()
        .all(|filename| music_huggingface.join(filename).is_file())
    {
        Some(music_huggingface)
    } else {
        None
    };
    if let Some(music_path) = music_path {
        let music_argument = music_path.to_string_lossy().into_owned();
        if let Ok(child) = spawn_worker(
            executable,
            &[
                "worker-music3",
                "--model",
                &music_argument,
                "--port",
                "17832",
            ],
            data_dir,
        ) {
            workers.push(child);
        }
    }
    let stable_revision = "d070aac3a1e2c52c88eb7bd3bc6818a47e903fbd";
    let stable_directory = data_dir
        .join("models/stable-audio-3-small-sfx")
        .join(stable_revision);
    let runtime_marker = stable_directory.join(".runtime-path");
    let snapshot_marker = stable_directory.join(".snapshot-path");
    if let (Ok(runtime_text), Ok(snapshot_text)) = (
        std::fs::read_to_string(&runtime_marker),
        std::fs::read_to_string(&snapshot_marker),
    ) {
        let runtime = PathBuf::from(runtime_text.trim());
        let snapshot = PathBuf::from(snapshot_text.trim());
        let runtime_ready = runtime
            .join("optimized/mlx/.venv/bin/python")
            .is_file()
            && runtime
                .join("optimized/mlx/scripts/sa3_mlx.py")
                .is_file();
        let weights_ready = [
            "MLX/dit_sm-music_f16.npz",
            "MLX/dit_sm-sfx_f16.npz",
            "MLX/same_s_decoder_f32.npz",
            "MLX/same_s_encoder_f32.npz",
            "MLX/t5gemma_f16.npz",
        ]
        .iter()
        .all(|filename| snapshot.join(filename).is_file());
        if runtime_ready && weights_ready {
            let runtime_argument = runtime.to_string_lossy().into_owned();
            if let Ok(child) = spawn_worker(
                executable,
                &[
                    "worker-stable-audio",
                    "--runtime",
                    &runtime_argument,
                    "--port",
                    "17833",
                ],
                data_dir,
            ) {
                workers.push(child);
            }
        }
    }
    workers
}

fn wait_for_worker(child: &mut Child, port: u16, timeout: Duration) -> bool {
    let address = SocketAddr::from(([127, 0, 0, 1], port));
    let started = Instant::now();
    while started.elapsed() < timeout {
        if TcpStream::connect_timeout(&address, Duration::from_millis(200)).is_ok() {
            return true;
        }
        if matches!(child.try_wait(), Ok(Some(_))) {
            return false;
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    false
}

fn spawn_worker(executable: &Path, args: &[&str], working_dir: &Path) -> std::io::Result<Child> {
    managed_command(executable)
        .args(args)
        .current_dir(working_dir)
        // Model workers only consume snapshots that the model manager has already
        // verified. Keeping them offline prevents libraries from probing a hub or
        // silently completing a partial snapshot through the user's proxy.
        .env("HF_HUB_OFFLINE", "1")
        .env("TRANSFORMERS_OFFLINE", "1")
        .env("HF_HUB_DISABLE_TELEMETRY", "1")
        .env("ORT_DISABLE_TELEMETRY", "1")
        .env("DO_NOT_TRACK", "1")
        .env_remove("HTTP_PROXY")
        .env_remove("HTTPS_PROXY")
        .env_remove("ALL_PROXY")
        .env_remove("http_proxy")
        .env_remove("https_proxy")
        .env_remove("all_proxy")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
}

fn resolve_backend_executable(app: &AppHandle) -> Result<PathBuf, String> {
    if let Ok(explicit) = std::env::var("NOVELCAST_BACKEND_BIN") {
        let path = PathBuf::from(explicit);
        if path.is_file() {
            return Ok(path);
        }
    }
    if cfg!(debug_assertions) {
        let workspace = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .canonicalize()
            .map_err(|error| format!("cannot resolve workspace: {error}"))?;
        let candidate = workspace.join(".venv/bin/novelcast");
        if candidate.is_file() {
            return Ok(candidate);
        }
    }
    let resource_dir = app
        .path()
        .resource_dir()
        .map_err(|error| format!("cannot resolve resource directory: {error}"))?;
    let executable_dir = std::env::current_exe()
        .ok()
        .and_then(|path| path.parent().map(Path::to_path_buf));
    let candidates = [
        executable_dir.map(|path| path.join("novelcast-backend")),
        Some(resource_dir.join("novelcast-backend")),
        Some(resource_dir.join("binaries/novelcast-backend")),
    ];
    candidates
        .into_iter()
        .flatten()
        .find(|path| path.is_file())
        .ok_or_else(|| "NovelCast backend sidecar is missing".to_string())
}

fn resolve_bundled_executable(app: &AppHandle, name: &str) -> Option<PathBuf> {
    let resource_dir = app.path().resource_dir().ok();
    let executable_dir = std::env::current_exe()
        .ok()
        .and_then(|path| path.parent().map(Path::to_path_buf));
    [
        executable_dir.map(|path| path.join(name)),
        resource_dir.as_ref().map(|path| path.join(name)),
        resource_dir.map(|path| path.join("binaries").join(name)),
    ]
    .into_iter()
    .flatten()
    .find(|path| path.is_file())
}

async fn hydrate_known_secrets(session: &ServiceSession) {
    for secret_ref in ["provider.deepseek.api_key", "provider.huggingface.token"] {
        let Ok(entry) = keyring::Entry::new("app.novelcast.desktop", secret_ref) else {
            continue;
        };
        let Ok(value) = entry.get_password() else {
            continue;
        };
        let _ = reqwest::Client::new()
            .put(format!("{}/v1/secrets", session.base_url))
            .bearer_auth(&session.token)
            .json(&serde_json::json!({ "secret_ref": secret_ref, "value": value }))
            .send()
            .await;
    }
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let app = tauri::Builder::default()
        .manage(BackendState::default())
        .plugin(tauri_plugin_dialog::init())
        .invoke_handler(tauri::generate_handler![
            ensure_backend,
            unlock_secrets,
            store_secret
        ])
        .build(tauri::generate_context!())
        .expect("error while running NovelCast");
    app.run(|app_handle, event| {
        if matches!(event, RunEvent::Exit | RunEvent::ExitRequested { .. }) {
            if let Ok(mut backend) = app_handle.state::<BackendState>().process.lock() {
                backend.take();
            }
        }
    });
}
