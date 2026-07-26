//! 听觉：cpal 采集 → silero VAD 分段 → whisper 转写（对齐 Python `listen.py`）。
//!
//! 独立线程跑完整音频循环，产出文本经 tokio mpsc 发给 ui。
//! 关键参数照抄 Python 版，不要改：
//! - 16kHz 单声道，块 512 采样点；VAD 每块前拼上一块末尾 64 采样点上下文
//! - 语音阈值 0.5；45 块静音（≈1.5s）截断；470 块（≈15s）上限
//! - 每段录音触发时 reset VAD 状态；空转写不上报

use std::collections::VecDeque;
use std::path::PathBuf;

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};

const SAMPLE_RATE: u32 = 16000;
const CHUNK: usize = 512;
const VAD_CONTEXT: usize = 64; // 16kHz 时 silero v5 要求拼 64 采样点上下文
// 以下默认值均可被 config.toml 覆盖（VAD_THRESHOLD / SILENCE_SECS / MAX_RECORD_SECS）
const VAD_THRESHOLD: f32 = 0.5;
const MAX_SILENCE: usize = 45; // 连续静音块数上限（≈1.5s）
const MAX_CHUNKS: usize = 470; // 单段录音块数上限（≈15s）

const SILERO_ONNX: &[u8] = include_bytes!("../assets/silero_vad.onnx");

/// 听觉参数：config.toml 可覆盖，缺省与 Python 版一致。
struct ListenParams {
    vad_threshold: f32,
    silence_chunks: usize,
    max_chunks: usize,
}

fn load_listen_params() -> ListenParams {
    let mut p = ListenParams {
        vad_threshold: VAD_THRESHOLD,
        silence_chunks: MAX_SILENCE,
        max_chunks: MAX_CHUNKS,
    };
    if let Ok(text) = std::fs::read_to_string("config.toml") {
        if let Ok(v) = toml::from_str::<toml::Value>(&text) {
            if let Some(t) = v.get("VAD_THRESHOLD").and_then(|x| x.as_float()) {
                p.vad_threshold = t as f32;
            }
            if let Some(s) = v.get("SILENCE_SECS").and_then(|x| x.as_float()) {
                p.silence_chunks = (s * SAMPLE_RATE as f64 / CHUNK as f64) as usize;
            }
            if let Some(s) = v.get("MAX_RECORD_SECS").and_then(|x| x.as_float()) {
                p.max_chunks = (s * SAMPLE_RATE as f64 / CHUNK as f64) as usize;
            }
        }
    }
    p
}

/// config.toml 读取单个字符串键（WHISPER_MODEL / HF_ENDPOINT）。
fn config_str(key: &str) -> Option<String> {
    let text = std::fs::read_to_string("config.toml").ok()?;
    let v = toml::from_str::<toml::Value>(&text).ok()?;
    v.get(key)?.as_str().map(|s| s.to_string())
}

/// whisper 模型路径：config.toml 的 WHISPER_MODEL 优先，
/// 缺省 `$XDG_CACHE_HOME/uestc-df-rs/models/ggml-small.bin`（~/.cache/...）。
pub fn model_path() -> PathBuf {
    if let Some(p) = config_str("WHISPER_MODEL") {
        return PathBuf::from(p);
    }
    let base = std::env::var_os("XDG_CACHE_HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(std::env::var_os("HOME").expect("无 HOME")).join(".cache"));
    base.join("uestc-df-rs/models/ggml-small.bin")
}

/// 启动听觉线程（带监督）：转写文本经 tx 发出（生产者，绝不在此线程做 LLM 调用）。
/// 线程异常退出（含 panic）时自动重启，指数退避，最多 5 次后放弃（其他功能不受影响）。
pub fn spawn(tx: tokio::sync::mpsc::Sender<String>) {
    std::thread::Builder::new()
        .name("listen-supervisor".into())
        .spawn(move || {
            for retry in 0..=5 {
                let tx2 = tx.clone();
                let handle = std::thread::Builder::new()
                    .name("listen".into())
                    .spawn(move || audio_loop(tx2));
                let handle = match handle {
                    Ok(h) => h,
                    Err(e) => {
                        eprintln!("听觉线程启动失败：{e}");
                        return;
                    }
                };
                match handle.join() {
                    Ok(()) => eprintln!("听觉线程已退出"),
                    Err(_) => eprintln!("听觉线程异常（panic）"),
                }
                if retry == 5 {
                    eprintln!("听觉线程多次失败，不再重启（文字对话等其他功能不受影响）");
                    return;
                }
                let wait = 2u64.pow(retry);
                println!("{wait}s 后重启听觉线程（第 {} 次）…", retry + 1);
                std::thread::sleep(std::time::Duration::from_secs(wait));
            }
        })
        .expect("听觉监督线程启动失败");
}

/// M1 控制台验证：直接打印转写文本。
pub fn run_console() {
    let (tx, mut rx) = tokio::sync::mpsc::channel(20);
    spawn(tx);
    println!("听觉已启动，对着麦克风说话…（Ctrl+C 退出）");
    loop {
        match rx.blocking_recv() {
            Some(text) => println!("转写：{text}"),
            None => return,
        }
    }
}

// ---------------- silero VAD ----------------

struct SileroVad {
    session: ort::session::Session,
    state: Vec<f32>,   // (2,1,128)
    context: Vec<f32>, // (1,64)
}

impl SileroVad {
    fn new() -> ort::Result<Self> {
        let session = ort::session::Session::builder()?.commit_from_memory(SILERO_ONNX)?;
        Ok(Self {
            session,
            state: vec![0.0; 2 * 128],
            context: vec![0.0; VAD_CONTEXT],
        })
    }

    fn reset(&mut self) {
        self.state.fill(0.0);
        self.context.fill(0.0);
    }

    /// chunk 恰好 512 个 f32 采样点，返回语音概率。
    fn score(&mut self, chunk: &[f32]) -> ort::Result<f32> {
        debug_assert_eq!(chunk.len(), CHUNK);
        // 拼上下文：[context(64) | chunk(512)] → (1, 576)
        let mut x = Vec::with_capacity(VAD_CONTEXT + CHUNK);
        x.extend_from_slice(&self.context);
        x.extend_from_slice(chunk);
        let new_context = x[x.len() - VAD_CONTEXT..].to_vec();

        let outputs = self.session.run(ort::inputs! {
            "input" => ort::value::Tensor::from_array((vec![1i64, (VAD_CONTEXT + CHUNK) as i64], x))?,
            "state" => ort::value::Tensor::from_array((vec![2i64, 1, 128], self.state.clone()))?,
            "sr" => ort::value::Tensor::from_array((Vec::<i64>::new(), vec![SAMPLE_RATE as i64]))?,
        })?;

        let (_, prob) = outputs["output"].try_extract_tensor::<f32>()?;
        let prob = prob[0];
        let (_, new_state) = outputs["stateN"].try_extract_tensor::<f32>()?;
        self.state = new_state.to_vec();
        self.context = new_context;
        Ok(prob)
    }
}

// ---------------- 音频采集与分段 ----------------

fn audio_loop(tx: tokio::sync::mpsc::Sender<String>) {
    let params = load_listen_params();
    // 采样队列：cpal 回调生产，本循环消费
    let (sample_tx, sample_rx) = std::sync::mpsc::channel::<Vec<f32>>();
    let Some((_stream, actual_rate)) = start_capture(sample_tx) else {
        eprintln!("麦克风打不开（没有设备或被占用），听觉不可用，文字对话等其他功能不受影响");
        return;
    };
    println!("音频采集已启动（设备采样率 {actual_rate}Hz）");

    let mut vad = match SileroVad::new() {
        Ok(v) => v,
        Err(e) => {
            eprintln!("VAD 初始化失败：{e}");
            return;
        }
    };
    let model = model_path();
    if !model.exists() {
        if let Err(e) = download_model(&model) {
            eprintln!("whisper 模型下载失败：{e}");
            return;
        }
    }
    let whisper = match whisper_rs::WhisperContext::new_with_params(
        &model,
        whisper_rs::WhisperContextParameters::default(),
    ) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("whisper 模型加载失败（{}）：{e}", model.display());
            return;
        }
    };
    let mut wstate = match whisper.create_state() {
        Ok(s) => s,
        Err(e) => {
            eprintln!("whisper 初始化失败：{e}");
            return;
        }
    };
    println!("VAD 与 whisper 就绪");

    // 把回调送来的不定长采样攒成 512 的块
    let mut pending: VecDeque<f32> = VecDeque::new();
    let mut next_chunk = |buf: &mut [f32; CHUNK]| -> bool {
        while pending.len() < CHUNK {
            match sample_rx.recv() {
                Ok(samples) => pending.extend(samples),
                Err(_) => return false, // 采集流断开
            }
        }
        for b in buf.iter_mut() {
            *b = pending.pop_front().unwrap();
        }
        true
    };

    let mut chunk = [0.0f32; CHUNK];
    loop {
        if !next_chunk(&mut chunk) {
            return;
        }
        let score = match vad.score(&chunk) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("VAD 推理失败：{e}");
                return;
            }
        };
        if score < params.vad_threshold {
            continue;
        }
        println!("检测到声音，开始录音…");
        vad.reset(); // 每段录音前重置 VAD 状态

        let mut voice: Vec<f32> = Vec::with_capacity(CHUNK * 64);
        voice.extend_from_slice(&chunk);
        let mut silence = 0;
        while silence < params.silence_chunks && voice.len() / CHUNK < params.max_chunks {
            if !next_chunk(&mut chunk) {
                return;
            }
            let score = match vad.score(&chunk) {
                Ok(s) => s,
                Err(e) => {
                    eprintln!("VAD 推理失败：{e}");
                    return;
                }
            };
            if score < params.vad_threshold {
                silence += 1;
            } else {
                silence = 0;
            }
            voice.extend_from_slice(&chunk);
        }
        println!("录音结束（{} 块），正在转写…", voice.len() / CHUNK);

        if let Some(text) = transcribe(&mut wstate, &voice) {
            if tx.try_send(text).is_err() {
                println!("消息队列已满，丢弃这条消息。");
            }
        }
    }
}

fn transcribe(wstate: &mut whisper_rs::WhisperState, audio: &[f32]) -> Option<String> {
    let mut params = whisper_rs::FullParams::new(whisper_rs::SamplingStrategy::BeamSearch {
        beam_size: 5,
        patience: -1.0,
    });
    params.set_language(Some("zh"));
    params.set_print_special(false);
    params.set_print_progress(false);
    params.set_print_realtime(false);
    params.set_print_timestamps(false);
    // 只要文本不要时间戳；避免时间戳解析失败触发温度回退重解码（很慢）
    params.set_no_timestamps(true);
    params.set_suppress_blank(true);
    params.set_n_threads(8);

    let start = std::time::Instant::now();
    if let Err(e) = wstate.full(params, audio) {
        eprintln!("whisper 转写失败：{e}");
        return None;
    }
    let mut text = String::new();
    let mut all_no_speech = true;
    for i in 0..wstate.full_n_segments() {
        if let Some(seg) = wstate.get_segment(i) {
            // 噪音误触发时 whisper 会幻觉出文本，但 no_speech_prob 高（faster-whisper 阈值 0.6）
            if seg.no_speech_probability() <= 0.6 {
                all_no_speech = false;
            }
            text.push_str(&seg.to_str_lossy().unwrap_or_default());
        }
    }
    println!("转写耗时 {:.1?}", start.elapsed());
    let text = text.trim().to_string();
    if text.is_empty() || all_no_speech {
        if all_no_speech && !text.is_empty() {
            println!("幻觉转写（no_speech_prob 高），丢弃：{text}");
        }
        None // 空转写/噪音幻觉不上报
    } else {
        Some(text)
    }
}

/// 打开默认输入设备。优先 16kHz 单声道 f32；不支持则用设备默认配置，
/// 回调里线性重采样到 16kHz。返回 Some((stream, 实际采样率))，失败返回 None（M6 不 panic）。
fn start_capture(tx: std::sync::mpsc::Sender<Vec<f32>>) -> Option<(cpal::Stream, u32)> {
    let host = cpal::default_host();
    let device = host.default_input_device()?;

    let config: cpal::StreamConfig = device
        .supported_input_configs()
        .ok()
        .and_then(|mut it| {
            it.find(|c| c.channels() == 1
                && c.min_sample_rate() <= SAMPLE_RATE
                && c.max_sample_rate() >= SAMPLE_RATE)
                .map(|c| c.with_sample_rate(SAMPLE_RATE).config())
        })
        .or_else(|| {
            let c = device.default_input_config().ok()?;
            println!("设备不支持 16kHz 单声道，用默认配置 {c:?} 再重采样");
            Some(c.config())
        })?;
    let actual_rate = config.sample_rate;

    let ratio = actual_rate as f64 / SAMPLE_RATE as f64;
    let stream = device
        .build_input_stream(
            config,
            move |data: &[f32], _| {
                if (ratio - 1.0).abs() < f64::EPSILON {
                    let _ = tx.send(data.to_vec());
                } else {
                    let _ = tx.send(resample_linear(data, ratio));
                }
            },
            |e| eprintln!("音频采集错误：{e}"),
            None,
        )
        .ok()?;
    stream.play().ok()?;
    Some((stream, actual_rate))
}

/// 线性插值降采样（仅在设备不支持 16kHz 时用，whisper 对此足够鲁棒）。
fn resample_linear(data: &[f32], ratio: f64) -> Vec<f32> {
    if data.is_empty() {
        return Vec::new();
    }
    let out_len = (data.len() as f64 / ratio) as usize;
    (0..out_len)
        .map(|i| {
            let pos = i as f64 * ratio;
            let idx = pos as usize;
            let frac = (pos - idx as f64) as f32;
            let a = data[idx];
            let b = data.get(idx + 1).copied().unwrap_or(a);
            a + (b - a) * frac
        })
        .collect()
}

/// 模型缺失时自动下载（HF_ENDPOINT 可换镜像，默认 hf-mirror），带进度打印。
/// 先写 .part 临时文件再 rename，避免半截文件被当成完整模型。
fn download_model(path: &std::path::Path) -> Result<(), Box<dyn std::error::Error>> {
    use std::io::{Read, Write};

    let endpoint = config_str("HF_ENDPOINT")
        .or_else(|| std::env::var("HF_ENDPOINT").ok())
        .unwrap_or_else(|| "https://hf-mirror.com".to_string());
    let url = format!("{endpoint}/ggerganov/whisper.cpp/resolve/main/ggml-small.bin");
    println!("本地未找到 Whisper 模型，开始下载：{url}");

    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension("part");
    let mut resp = reqwest::blocking::get(&url)?.error_for_status()?;
    let total = resp.content_length().unwrap_or(0);
    let mut file = std::fs::File::create(&tmp)?;

    let mut downloaded = 0u64;
    let mut next_report = 50 * 1024 * 1024; // 每 50MB 打一次进度
    let mut buf = [0u8; 256 * 1024];
    loop {
        let n = resp.read(&mut buf)?;
        if n == 0 {
            break;
        }
        file.write_all(&buf[..n])?;
        downloaded += n as u64;
        if downloaded >= next_report {
            if total > 0 {
                println!("模型下载进度：{}%", downloaded * 100 / total);
            } else {
                println!("模型已下载 {downloaded} 字节");
            }
            next_report = downloaded + 50 * 1024 * 1024;
        }
    }
    file.flush()?;
    std::fs::rename(&tmp, path)?;
    println!("模型下载完成：{}", path.display());
    Ok(())
}
