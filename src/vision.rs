//! 视觉：ScreenCast Portal（ashpd）+ PipeWire 按需拉帧（对齐 Python `pw_capture.py`）。
//!
//! - 首次使用弹一次授权框；persist_mode=2 + restore_token 落盘 `pw_restore_token`，
//!   之后永久静默
//! - 惰性初始化：首次 grab 才走 portal 授权流程（授权等待有界 120s）
//! - 抓帧策略：常驻 (fd, node_id)，每次抓帧新建 PipeWire stream 拉一帧即断开，
//!   空闲零开销（等价 Python 版 PAUSED 管线的省电效果）
//! - 后端不可用（授权被拒/超时）时回退 gnome-screenshot（有闪光但保证可用）

use std::os::fd::OwnedFd;
use std::path::Path;
use std::sync::mpsc;
use std::time::Duration;

use ashpd::desktop::PersistMode;
use ashpd::desktop::screencast::{
    CursorMode, OpenPipeWireRemoteOptions, Screencast, SelectSourcesOptions, SourceType,
    StartCastOptions,
};
use pipewire as pw;
use pw::spa;
use pw::spa::pod::Pod;

const TOKEN_FILE: &str = "pw_restore_token";
/// 授权等待上限（Python: 120s watchdog）
const AUTH_TIMEOUT: Duration = Duration::from_secs(120);
/// 抓帧等待上限（Python: init_wait 3s / try_pull_sample 2s）
const GRAB_TIMEOUT: Duration = Duration::from_secs(3);

pub struct Vision {
    fd: Option<OwnedFd>,
    node_id: u32,
}

#[derive(Debug)]
pub enum VisionError {
    NotWayland,
    Portal(String),
    PipeWire(String),
    Timeout,
}

impl std::fmt::Display for VisionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NotWayland => write!(f, "非 Wayland 会话"),
            Self::Portal(e) => write!(f, "portal 错误：{e}"),
            Self::PipeWire(e) => write!(f, "pipewire 错误：{e}"),
            Self::Timeout => write!(f, "授权/抓帧超时"),
        }
    }
}
impl std::error::Error for VisionError {}

impl Vision {
    pub fn new() -> Self {
        Self { fd: None, node_id: 0 }
    }

    /// 惰性初始化：portal 授权 + 打开 PipeWire remote。幂等。
    pub async fn init(&mut self) -> Result<(), VisionError> {
        if self.fd.is_some() {
            return Ok(());
        }
        if std::env::var("XDG_SESSION_TYPE").unwrap_or_default().to_lowercase() != "wayland" {
            return Err(VisionError::NotWayland);
        }
        let (fd, node_id) = tokio::time::timeout(AUTH_TIMEOUT, portal_flow())
            .await
            .map_err(|_| {
                eprintln!("PipeWire 截屏授权超时");
                VisionError::Timeout
            })??;
        self.fd = Some(fd);
        self.node_id = node_id;
        println!("PipeWire 静默截屏已启用");
        Ok(())
    }

    /// 抓一帧屏幕，返回 RGB 图。未初始化或抓帧失败返回 None（上层跳过本次）。
    pub fn grab(&mut self) -> Option<image::RgbImage> {
        let fd = self.fd.as_ref()?;
        let node_id = self.node_id;
        // dup fd：connect_fd_rc 会拿走所有权，而 remote 要常驻复用
        let fd = fd.try_clone().ok()?;
        match grab_frame(fd, node_id) {
            Ok(img) => Some(img),
            Err(e) => {
                eprintln!("抓帧失败：{e}");
                None
            }
        }
    }
}

impl Default for Vision {
    fn default() -> Self {
        Self::new()
    }
}

/// 截一张全屏图。PipeWire 未就绪返回 None（跳过本次，绝不闪光）；
/// 后端确认不可用（授权被拒/超时/非 Wayland）才回退 gnome-screenshot。
pub async fn grab_screenshot(vision: &mut Vision) -> Option<image::RgbImage> {
    if let Err(e) = vision.init().await {
        match e {
            VisionError::Timeout => return None, // 多半在等授权，跳过本次
            _ => return gnome_screenshot(),
        }
    }
    vision.grab()
}

fn gnome_screenshot() -> Option<image::RgbImage> {
    let tmp = std::env::temp_dir().join(format!("df-shot-{}.png", std::process::id()));
    let ok = std::process::Command::new("gnome-screenshot")
        .args(["-f", tmp.to_str()?])
        .output()
        .ok()?
        .status
        .success();
    let img = ok.then(|| image::open(&tmp).ok().map(|i| i.into_rgb8()))?;
    let _ = std::fs::remove_file(&tmp);
    img
}

// ---------------- Portal 流程（ashpd） ----------------

async fn portal_flow() -> Result<(OwnedFd, u32), VisionError> {
    let err = |e: ashpd::Error| VisionError::Portal(e.to_string());
    let proxy = Screencast::new().await.map_err(err)?;
    let session = proxy
        .create_session(Default::default())
        .await
        .map_err(err)?;

    let mut options = SelectSourcesOptions::default()
        .set_sources(Some(SourceType::Monitor.into())) // 只共享显示器
        .set_multiple(false)
        .set_cursor_mode(CursorMode::Hidden)
        .set_persist_mode(PersistMode::ExplicitlyRevoked); // persist_mode=2：记住授权
    if let Some(token) = load_token() {
        options = options.set_restore_token(token.as_str());
    }
    proxy
        .select_sources(&session, options)
        .await
        .map_err(err)?
        .response()
        .map_err(err)?;

    let streams = proxy
        .start(&session, None, StartCastOptions::default())
        .await
        .map_err(err)?
        .response()
        .map_err(err)?;
    if let Some(token) = streams.restore_token() {
        save_token(token);
    }
    let node_id = streams
        .streams()
        .first()
        .ok_or_else(|| VisionError::Portal("portal 未返回任何流".into()))?
        .pipe_wire_node_id();

    let fd = proxy
        .open_pipe_wire_remote(&session, OpenPipeWireRemoteOptions::default())
        .await
        .map_err(err)?;
    Ok((fd, node_id))
}

fn load_token() -> Option<String> {
    std::fs::read_to_string(TOKEN_FILE)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

fn save_token(token: &str) {
    let _ = std::fs::write(TOKEN_FILE, format!("{token}\n"));
}

// ---------------- PipeWire 拉帧 ----------------

struct FrameData {
    format: spa::param::video::VideoInfoRaw,
}

struct Frame {
    pixels: Vec<u8>,
    width: u32,
    height: u32,
    stride: usize,
    format: spa::param::video::VideoFormat,
}

/// 建流 → 协商格式 → 拉一帧 → 退出。阻塞，整体有界（GRAB_TIMEOUT）。
fn grab_frame(fd: OwnedFd, node_id: u32) -> Result<image::RgbImage, VisionError> {
    pw::init();

    let (frame_tx, frame_rx) = mpsc::channel::<Frame>();
    let (done_tx, done_rx) = mpsc::channel::<Result<(), String>>();

    std::thread::spawn(move || {
        let result = pw_thread(fd, node_id, frame_tx);
        if let Err(e) = &result {
            let _ = done_tx.send(Err(e.to_string()));
        }
    });

    // 有界等一帧；超时则线程随进程清理（M3a 可接受）
    match frame_rx.recv_timeout(GRAB_TIMEOUT) {
        Ok(f) => to_rgb(&f),
        Err(_) => match done_rx.try_recv() {
            Ok(Err(e)) => Err(VisionError::PipeWire(e)),
            _ => Err(VisionError::Timeout),
        },
    }
}

fn pw_thread(
    fd: OwnedFd,
    node_id: u32,
    frame_tx: mpsc::Sender<Frame>,
) -> Result<(), pw::Error> {
    let mainloop = pw::main_loop::MainLoopRc::new(None)?;
    let context = pw::context::ContextRc::new(&mainloop, None)?;
    let core = context.connect_fd_rc(fd, None)?;

    let stream = pw::stream::StreamBox::new(
        &core,
        "df-shot",
        pw::properties::properties! {
            *pw::keys::MEDIA_TYPE => "Video",
            *pw::keys::MEDIA_CATEGORY => "Capture",
            *pw::keys::MEDIA_ROLE => "Screen",
        },
    )?;

    let loop_handle = mainloop.clone();
    let _listener = stream
        .add_local_listener_with_user_data(FrameData {
            format: Default::default(),
        })
        .param_changed(|_, user_data, id, param| {
            let Some(param) = param else { return };
            if id != spa::param::ParamType::Format.as_raw() {
                return;
            }
            let Ok((media_type, media_subtype)) = spa::param::format_utils::parse_format(param)
            else {
                return;
            };
            if media_type != spa::param::format::MediaType::Video
                || media_subtype != spa::param::format::MediaSubtype::Raw
            {
                return;
            }
            if user_data.format.parse(param).is_ok() {
                let size = user_data.format.size();
                println!("抓帧格式：{:?} {}x{}", user_data.format.format(), size.width, size.height);
            }
        })
        .process(move |stream, user_data| {
            let Some(mut buffer) = stream.dequeue_buffer() else {
                return;
            };
            let datas = buffer.datas_mut();
            if datas.is_empty() {
                return;
            }
            let chunk = datas[0].chunk();
            let (offset, size, stride) =
                (chunk.offset() as usize, chunk.size() as usize, chunk.stride().unsigned_abs() as usize);
            let Some(data) = datas[0].data() else { return };
            if size == 0 || offset + size > data.len() {
                return;
            }
            let size_rect = user_data.format.size();
            let _ = frame_tx.send(Frame {
                pixels: data[offset..offset + size].to_vec(),
                width: size_rect.width,
                height: size_rect.height,
                stride,
                format: user_data.format.format(),
            });
            loop_handle.quit();
        })
        .register()?;

    let obj = spa::pod::object!(
        spa::utils::SpaTypes::ObjectParamFormat,
        spa::param::ParamType::EnumFormat,
        spa::pod::property!(
            spa::param::format::FormatProperties::MediaType,
            Id,
            spa::param::format::MediaType::Video
        ),
        spa::pod::property!(
            spa::param::format::FormatProperties::MediaSubtype,
            Id,
            spa::param::format::MediaSubtype::Raw
        ),
        spa::pod::property!(
            spa::param::format::FormatProperties::VideoFormat,
            Choice,
            Enum,
            Id,
            spa::param::video::VideoFormat::BGRx,
            spa::param::video::VideoFormat::BGRx,
            spa::param::video::VideoFormat::BGRA,
            spa::param::video::VideoFormat::RGBx,
            spa::param::video::VideoFormat::RGBA,
            spa::param::video::VideoFormat::RGB,
            spa::param::video::VideoFormat::BGR,
        ),
        spa::pod::property!(
            spa::param::format::FormatProperties::VideoSize,
            Choice,
            Range,
            Rectangle,
            spa::utils::Rectangle { width: 1, height: 1 },
            spa::utils::Rectangle { width: 1, height: 1 },
            spa::utils::Rectangle { width: 8192, height: 8192 }
        ),
    );
    let values: Vec<u8> = spa::pod::serialize::PodSerializer::serialize(
        std::io::Cursor::new(Vec::new()),
        &spa::pod::Value::Object(obj),
    )
    .map_err(|_| pw::Error::CreationFailed)?
    .0
    .into_inner();
    let mut params = [Pod::from_bytes(&values).ok_or(pw::Error::CreationFailed)?];

    stream.connect(
        spa::utils::Direction::Input,
        Some(node_id),
        pw::stream::StreamFlags::AUTOCONNECT | pw::stream::StreamFlags::MAP_BUFFERS,
        &mut params,
    )?;

    mainloop.run();
    Ok(())
}

/// 按协商出的像素格式转 RGB（处理行对齐填充）。
fn to_rgb(frame: &Frame) -> Result<image::RgbImage, VisionError> {
    use spa::param::video::VideoFormat as F;
    let (w, h) = (frame.width as usize, frame.height as usize);
    if w == 0 || h == 0 {
        return Err(VisionError::PipeWire("帧尺寸为 0".into()));
    }
    let bpp = match frame.format {
        F::RGB | F::BGR => 3,
        F::RGBx | F::RGBA | F::BGRx | F::BGRA => 4,
        other => {
            return Err(VisionError::PipeWire(format!("不支持的像素格式：{other:?}")));
        }
    };
    let mut rgb = Vec::with_capacity(w * h * 3);
    for y in 0..h {
        let row = &frame.pixels[y * frame.stride..];
        for x in 0..w {
            let px = &row[x * bpp..x * bpp + bpp];
            let (r, g, b) = match frame.format {
                F::RGB | F::RGBx | F::RGBA => (px[0], px[1], px[2]),
                _ => (px[2], px[1], px[0]), // BGR 系
            };
            rgb.extend_from_slice(&[r, g, b]);
        }
    }
    image::RgbImage::from_vec(w as u32, h as u32, rgb)
        .ok_or_else(|| VisionError::PipeWire("RGB 缓冲尺寸不符".into()))
}

/// 图片 → PNG base64 data URL（M3b 用于拼 image_url 消息）。
pub fn to_data_url(img: &image::RgbImage) -> Option<String> {
    let mut buf = std::io::Cursor::new(Vec::new());
    img.write_to(&mut buf, image::ImageFormat::Png).ok()?;
    use base64::Engine;
    Some(format!(
        "data:image/png;base64,{}",
        base64::engine::general_purpose::STANDARD.encode(buf.into_inner())
    ))
}

/// M3a 控制台验证：抓一帧存 PNG。
pub async fn run_console_shot(path: &Path) {
    let mut vision = Vision::new();
    match grab_screenshot(&mut vision).await {
        Some(img) => {
            if let Err(e) = img.save(path) {
                eprintln!("截图保存失败（{}）：{e}", path.display());
                return;
            }
            println!("已保存截图：{}（{}x{}）", path.display(), img.width(), img.height());
        }
        None => eprintln!("抓帧失败或后端未就绪"),
    }
}
