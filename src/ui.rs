//! egui 窗口、气泡、动画、消息调度。
//!
//! 行为对齐 Python 版 `ui.py`：
//! - 无边框、透明背景、置顶窗口，显示糯糯贴图（宽 150）
//! - 拖动移动窗口；单击（位移 < 阈值）唤起/收起输入框
//! - 气泡白底红边圆角，10s 自动隐藏
//! - 整窗微动动画：待机呼吸 / 思考晃动 / 说话弹跳，25fps
//! - 消息队列（有界 20）→ 忙碌合并 → should_reply → do_response（tool calling 循环）
//!
//! egui 与 tokio 的桥接：ui 每帧 try_recv poll 通道；LLM 请求在 tokio task 中执行，
//! 结果经通道回传。Brain 由 Arc<Mutex> 共享，同一时刻只有一个消费任务（busy 自锁）。

use std::sync::Arc;
use std::time::{Duration, Instant};

use eframe::egui;
use serde_json::Value;

use crate::brain::{self, Brain};
use crate::vision::{self, Vision};

/// 贴图显示宽度（与 Python 版 scaledToWidth(150) 一致）
const PET_WIDTH: f32 = 150.0;
/// 气泡/输入框最大宽度
const BOX_MAX_WIDTH: f32 = 280.0;
/// 气泡自动隐藏时长
const BUBBLE_TIMEOUT: Duration = Duration::from_secs(10);
/// 「听到了，正在想…」气泡的超时（Python: 60s）
const THINKING_BUBBLE_TIMEOUT: Duration = Duration::from_secs(60);
/// 动画帧间隔（25fps）
const ANIM_TICK: Duration = Duration::from_millis(40);
/// 消息队列上限（Python asyncio.Queue(maxsize=20)）
const QUEUE_LIMIT: usize = 20;
/// 桌宠贴图（动图，内嵌保证单二进制；仅用于取尺寸，播放由 gif loader 负责）
const SPRITE_BYTES: &[u8] = include_bytes!("../assets/nuonuo.gif");

/// 动画状态（Python: idle / thinking / talking）
#[derive(PartialEq)]
enum AnimState {
    Idle,
    Thinking,
    Talking,
}

/// 后台对话任务回传给 UI 的结果
enum UiEvent {
    Reply(String),
    Hide,
}

pub fn run(rt: tokio::runtime::Runtime) -> eframe::Result<()> {
    let brain = Arc::new(tokio::sync::Mutex::new(
        Brain::new().expect("Brain 初始化失败（检查 config.toml）"),
    ));
    let vision = Arc::new(tokio::sync::Mutex::new(Vision::new()));
    // 听觉/输入框 → ui 的消息通道（有界，满则丢弃）
    let (msg_tx, msg_rx) = tokio::sync::mpsc::channel::<String>(QUEUE_LIMIT);
    // 后台对话任务 → ui 的结果通道
    let (resp_tx, resp_rx) = tokio::sync::mpsc::channel::<UiEvent>(4);

    crate::listen::spawn(msg_tx.clone());

    let rt_handle = rt.handle().clone();
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("糯糯")
            .with_decorations(false)
            .with_transparent(true)
            .with_window_level(egui::WindowLevel::AlwaysOnTop)
            .with_resizable(false)
            .with_inner_size([PET_WIDTH, 175.0]),
        // 桌宠需要自由移动窗口（呼吸动画/拖动），Wayland 不允许客户端定位窗口，
        // 且没有 always-on-top 协议，故强制走 X11（XWayland）。
        event_loop_builder: Some(Box::new(|builder| {
            use winit::platform::x11::EventLoopBuilderExtX11;
            builder.with_x11();
        })),
        ..Default::default()
    };
    eframe::run_native(
        "uestc-df-rs",
        options,
        Box::new(|cc| {
            Ok(Box::new(DeskFriendApp::new(
                cc, rt_handle, brain, vision, msg_tx, msg_rx, resp_tx, resp_rx,
            )))
        }),
    )
    // rt 在 run_native 返回后才 drop，保证 tokio task 有运行时
}

struct DeskFriendApp {
    pet_size: egui::Vec2,

    // 气泡
    bubble_text: String,
    bubble_until: Option<Instant>,

    // 输入框
    input_visible: bool,
    input_text: String,
    input_just_opened: bool,

    // 动画
    anim_state: AnimState,
    anim_phase: f32,
    base_pos: Option<egui::Pos2>,
    dragging: bool,
    recapture: u8,
    positioned: bool,

    // 失焦时重新断言置顶（见 ui() 内注释）
    was_focused: bool,

    // 消息调度（见模块文档）
    rt: tokio::runtime::Handle,
    brain: Arc<tokio::sync::Mutex<Brain>>,
    vision: Arc<tokio::sync::Mutex<Vision>>,
    msg_tx: tokio::sync::mpsc::Sender<String>,
    msg_rx: tokio::sync::mpsc::Receiver<String>,
    resp_tx: tokio::sync::mpsc::Sender<UiEvent>,
    resp_rx: tokio::sync::mpsc::Receiver<UiEvent>,
    queue: Vec<String>,
    busy: bool,
}

impl DeskFriendApp {
    #[allow(clippy::too_many_arguments)]
    fn new(
        cc: &eframe::CreationContext<'_>,
        rt: tokio::runtime::Handle,
        brain: Arc<tokio::sync::Mutex<Brain>>,
        vision: Arc<tokio::sync::Mutex<Vision>>,
        msg_tx: tokio::sync::mpsc::Sender<String>,
        msg_rx: tokio::sync::mpsc::Receiver<String>,
        resp_tx: tokio::sync::mpsc::Sender<UiEvent>,
        resp_rx: tokio::sync::mpsc::Receiver<UiEvent>,
    ) -> Self {
        install_cjk_font(&cc.egui_ctx);
        egui_extras::install_image_loaders(&cc.egui_ctx);

        // 贴图用动图 nuonuo.gif（egui_extras 的 gif loader 负责按帧播放），
        // 这里只解码首帧取尺寸用于布局
        let img = image::load_from_memory(SPRITE_BYTES)
            .expect("assets/nuonuo.gif 解码失败");
        let pet_size = egui::vec2(
            PET_WIDTH,
            PET_WIDTH * img.height() as f32 / img.width() as f32,
        );

        Self {
            pet_size,
            bubble_text: String::new(),
            bubble_until: None,
            input_visible: false,
            input_text: String::new(),
            input_just_opened: false,
            anim_state: AnimState::Idle,
            anim_phase: 0.0,
            base_pos: None,
            dragging: false,
            recapture: 0,
            positioned: false,
            was_focused: true,
            rt,
            brain,
            vision,
            msg_tx,
            msg_rx,
            resp_tx,
            resp_rx,
            queue: Vec::new(),
            busy: false,
        }
    }

    fn show_bubble(&mut self, text: String, timeout: Duration) {
        self.bubble_text = text;
        self.bubble_until = Some(Instant::now() + timeout);
    }

    fn hide_bubble(&mut self) {
        self.bubble_until = None;
        self.anim_state = AnimState::Idle;
    }

    fn on_message_received(&mut self, text: String) {
        if self.queue.len() >= QUEUE_LIMIT {
            println!("消息队列已满，丢弃这条消息。");
            return;
        }
        self.queue.push(text);
        self.show_bubble("听到了，正在想…".into(), THINKING_BUBBLE_TIMEOUT);
        self.anim_state = AnimState::Thinking;
    }

    fn toggle_input(&mut self) {
        self.input_visible = !self.input_visible;
        if self.input_visible {
            self.input_just_opened = true;
        }
    }
}

impl eframe::App for DeskFriendApp {
    fn clear_color(&self, _visuals: &egui::Visuals) -> [f32; 4] {
        egui::Color32::TRANSPARENT.to_normalized_gamma_f32()
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();

        // 修复：创建时 with_window_level(AlwaysOnTop) 在 mutter 上没有生效
        // （xprop 实测 _NET_WM_STATE 为空），其他窗口获得焦点后本窗口被压到下面，
        // 气泡看起来就像"点击别处会消失"。失焦瞬间重新断言置顶。
        let focused = ctx.input(|i| i.viewport().focused.unwrap_or(false));
        if self.was_focused && !focused {
            ctx.send_viewport_cmd(egui::ViewportCommand::WindowLevel(
                egui::WindowLevel::AlwaysOnTop,
            ));
        }
        self.was_focused = focused;

        // ---- 消息调度（对齐 Python 的消费者循环）----
        // 1. 收听觉/输入框消息：忙碌时也入队，等空闲后处理
        while let Ok(text) = self.msg_rx.try_recv() {
            println!("接收到听觉消息：{text}");
            self.on_message_received(text);
        }
        // 2. 空闲时取出队列，合并积压的连续片段，后台跑 should_reply → do_response
        if !self.busy && !self.queue.is_empty() {
            let pending = std::mem::take(&mut self.queue);
            let message = if pending.len() > 1 {
                println!("合并了 {} 条积压消息", pending.len());
                pending.join("\n")
            } else {
                pending.into_iter().next().unwrap()
            };
            self.busy = true;
            let brain = self.brain.clone();
            let vision = self.vision.clone();
            let tx = self.resp_tx.clone();
            self.rt.spawn(async move {
                let evt = process_message(brain, vision, message).await;
                let _ = tx.send(evt).await;
            });
        }
        // 3. 收后台结果
        while let Ok(evt) = self.resp_rx.try_recv() {
            self.busy = false;
            match evt {
                UiEvent::Reply(text) => {
                    self.anim_state = AnimState::Talking;
                    self.show_bubble(text, BUBBLE_TIMEOUT);
                }
                UiEvent::Hide => self.hide_bubble(),
            }
        }

        // 气泡到时自动隐藏
        if let Some(until) = self.bubble_until {
            if Instant::now() >= until {
                self.hide_bubble();
            }
        }

        egui::CentralPanel::no_frame().show(ui, |ui| {
            ui.with_layout(egui::Layout::top_down(egui::Align::Center), |ui| {
                    // 气泡：白底、红边、圆角、自动换行
                    if self.bubble_until.is_some() {
                        egui::Frame::default()
                            .fill(egui::Color32::from_white_alpha(230))
                            .stroke(egui::Stroke::new(
                                2.0,
                                egui::Color32::from_rgb(0xee, 0x88, 0x88),
                            ))
                            .corner_radius(egui::CornerRadius::same(10))
                            .inner_margin(egui::Margin::same(8))
                            .show(ui, |ui| {
                                ui.set_max_width(BOX_MAX_WIDTH);
                                ui.add(egui::Label::new(&self.bubble_text).wrap());
                            });
                        ui.add_space(4.0);
                    }

                    // 输入框：回车发送，Esc 收起
                    if self.input_visible {
                        let re = ui.add(
                            egui::TextEdit::singleline(&mut self.input_text)
                                .hint_text("和糯糯说点什么…")
                                .desired_width(BOX_MAX_WIDTH),
                        );
                        if self.input_just_opened {
                            re.request_focus();
                            self.input_just_opened = false;
                        }
                        if ui.input(|i| i.key_pressed(egui::Key::Escape)) {
                            self.input_visible = false;
                        } else if re.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter))
                        {
                            let text = std::mem::take(&mut self.input_text).trim().to_string();
                            self.input_visible = false;
                            if !text.is_empty() {
                                println!("接收到文字消息：{text}");
                                if self.msg_tx.try_send(text).is_err() {
                                    println!("消息队列已满，丢弃这条消息。");
                                }
                            }
                        }
                        ui.add_space(4.0);
                    }

                    // 贴图（动图）：拖动移动窗口，单击唤起/收起输入框
                    let response = ui.add(
                        egui::Image::new(egui::include_image!("../assets/nuonuo.gif"))
                            .fit_to_exact_size(self.pet_size)
                            .sense(egui::Sense::click_and_drag()),
                    );
                    if response.drag_started_by(egui::PointerButton::Primary) {
                        self.dragging = true;
                        // 交给窗口管理器拖动，egui 的 rect 里按住即为命中区
                        ctx.send_viewport_cmd(egui::ViewportCommand::StartDrag);
                    }
                    if self.dragging && ui.input(|i| i.pointer.primary_released()) {
                        self.dragging = false;
                        self.recapture = 10; // 等 ConfigureNotify 回收新基准
                    }
                    // 双击彩蛋（Python：入队「用户用鼠标触碰了你」）
                    if response.double_clicked_by(egui::PointerButton::Primary) {
                        println!("接收到鼠标双击事件");
                        if self
                            .msg_tx
                            .try_send("用户用鼠标触碰了你".to_string())
                            .is_err()
                        {
                            println!("消息队列已满，丢弃这条消息。");
                        }
                    } else if response.clicked_by(egui::PointerButton::Primary) {
                        self.toggle_input();
                    }
                });
            });

        // 首帧把窗口放到屏幕右下角；基准位置直接定为目标值，
        // 避免动画循环读到还未生效的旧 outer_rect 把窗口拽回去
        if !self.positioned {
            if let Some(monitor) = ctx.input(|i| i.viewport().monitor_size) {
                let size = egui::vec2(PET_WIDTH, 175.0);
                let pos = egui::pos2(monitor.x - size.x - 40.0, monitor.y - size.y - 60.0);
                ctx.send_viewport_cmd(egui::ViewportCommand::OuterPosition(pos));
                self.base_pos = Some(pos);
                self.positioned = true;
            }
        }

        // 整窗微动动画（对齐 Python _anim_tick）：思考快速晃动 / 说话弹跳 / 待机呼吸
        self.anim_phase += 0.12;
        let offset = match self.anim_state {
            AnimState::Thinking => egui::vec2(3.0 * (self.anim_phase * 4.0).sin(), 0.0),
            AnimState::Talking => egui::vec2(0.0, -(4.0 * (self.anim_phase * 2.0).sin()).abs()),
            AnimState::Idle => egui::vec2(0.0, 2.0 * self.anim_phase.sin()),
        };
        if !self.dragging {
            // 拖动结束后回收新基准：outer_rect 若明显偏离「基准+动画偏移」，
            // 说明是 WM 拖动了窗口（ConfigureNotify 可能晚到，故等几帧）
            if self.recapture > 0 {
                if let (Some(base), Some(outer)) =
                    (self.base_pos, ctx.input(|i| i.viewport().outer_rect))
                {
                    if (outer.min - (base + offset)).length() > 4.0 {
                        self.base_pos = Some(outer.min);
                        self.recapture = 0;
                    } else {
                        self.recapture -= 1;
                    }
                }
            }
            if let Some(base) = self.base_pos {
                ctx.send_viewport_cmd(egui::ViewportCommand::OuterPosition(base + offset));
            }
        }

        ctx.request_repaint_after(ANIM_TICK);
    }
}

/// egui 默认字体不含 CJK，从系统加载中文字体（fontconfig 查询，附常见路径兜底）。
fn install_cjk_font(ctx: &egui::Context) {
    let candidates = [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJKsc-Regular.otf",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
    ];
    let mut data = candidates
        .iter()
        .find_map(|p| std::fs::read(p).ok())
        .or_else(|| {
            let out = std::process::Command::new("fc-match")
                .args(["--format=%{file}", ":lang=zh"])
                .output()
                .ok()?;
            let path = String::from_utf8(out.stdout).ok()?;
            std::fs::read(path.trim()).ok()
        });
    if let Some(bytes) = data.take() {
        let mut fonts = egui::FontDefinitions::default();
        fonts
            .font_data
            .insert("cjk".into(), Arc::new(egui::FontData::from_owned(bytes)));
        fonts
            .families
            .entry(egui::FontFamily::Proportional)
            .or_default()
            .push("cjk".into());
        ctx.set_fonts(fonts);
    } else {
        eprintln!("警告：未找到中文字体，中文将显示为方块");
    }
}

/// 后台对话任务：should_reply → do_response（tool calling 循环），对齐 Python ui.py。
async fn process_message(
    brain: Arc<tokio::sync::Mutex<Brain>>,
    vision: Arc<tokio::sync::Mutex<Vision>>,
    message: String,
) -> UiEvent {
    println!("正在处理消息：{message}");
    let mut brain = brain.lock().await;

    if !brain.should_reply(&message).await {
        println!("判断不需要回复，跳过这条消息。");
        return UiEvent::Hide;
    }
    println!("判断需要回复，正在处理消息...");

    let mut resp = match brain.chat(vec![brain::pack_text("user", &message)]).await {
        Ok(m) => m,
        Err(e) => {
            eprintln!("处理消息时出错了：{e}");
            return UiEvent::Hide;
        }
    };

    // tool calling 循环：模型不再发起工具调用时结束
    while !resp["tool_calls"].as_array().is_none_or(|t| t.is_empty()) {
        let tool_call = resp["tool_calls"][0].clone();
        let name = tool_call["function"]["name"].as_str().unwrap_or("");
        println!("接收到军师指令，准备运行: {name}");
        let (result, extra_msg) = execute_tool(&vision, name).await;

        // tool 消息必须紧跟 assistant 的 tool_calls；截图等附加消息放其后，否则 API 返回 400
        let mut msgs = vec![brain::pack_tool_result(&tool_call, result)];
        if let Some(m) = extra_msg {
            msgs.push(m);
        }
        resp = match brain.chat(msgs).await {
            Ok(m) => m,
            Err(e) => {
                eprintln!("处理消息时出错了：{e}");
                return UiEvent::Hide;
            }
        };
    }

    let content = resp["content"].as_str().unwrap_or("").to_string();
    println!("{content}");
    UiEvent::Reply(content)
}

/// 工具分发（对齐 Python ui.py tool_executer / vision.py look_at_screen）。
/// 返回 (工具结果文本, 附加消息如图片)。
async fn execute_tool(
    vision: &Arc<tokio::sync::Mutex<Vision>>,
    name: &str,
) -> (String, Option<Value>) {
    match name {
        "look_at_screen" => {
            let img = {
                let mut v = vision.lock().await;
                vision::grab_screenshot(&mut v).await
            };
            let Some(img) = img else {
                // 后端未就绪（初始化中/等授权）：提示文本，不阻塞对话
                return (
                    "眼睛还没准备好（截屏后端初始化中），请稍后再让我看一次。".into(),
                    None,
                );
            };
            // 对齐 Python：缩到 224x224 再编码
            let img = image::imageops::resize(&img, 224, 224, image::imageops::FilterType::Triangle);
            match vision::to_data_url(&img) {
                // 成功：图片消息由 do_response 按序插入（tool 消息之后）
                Some(url) => (
                    "已查看屏幕并将图片信息加入上下文了哦".into(),
                    Some(brain::pack_image("user", url)),
                ),
                None => ("糟糕，我的眼睛出了点问题，看不清屏幕了。".into(), None),
            }
        }
        _ => (format!("未知工具：{name}"), None),
    }
}
