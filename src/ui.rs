//! egui 窗口、气泡、动画、消息调度（M0：仅 UI 骨架，不接 LLM/听觉）。
//!
//! 行为对齐 Python 版 `ui.py`：
//! - 无边框、透明背景、置顶窗口，显示糯糯贴图（宽 150）
//! - 拖动移动窗口；单击（位移 < 阈值）唤起/收起输入框
//! - 气泡白底红边圆角，10s 自动隐藏
//! - 待机呼吸动画：整窗 y = 2*sin(phase)，25fps

use std::sync::Arc;
use std::time::{Duration, Instant};

use eframe::egui;

/// 贴图显示宽度（与 Python 版 scaledToWidth(150) 一致）
const PET_WIDTH: f32 = 150.0;
/// 气泡/输入框最大宽度
const BOX_MAX_WIDTH: f32 = 280.0;
/// 气泡自动隐藏时长
const BUBBLE_TIMEOUT: Duration = Duration::from_secs(10);
/// 动画帧间隔（25fps）
const ANIM_TICK: Duration = Duration::from_millis(40);

pub fn run() -> eframe::Result<()> {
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
        Box::new(|cc| Ok(Box::new(DeskFriendApp::new(cc)))),
    )
}

struct DeskFriendApp {
    pet: egui::TextureHandle,
    pet_size: egui::Vec2,

    // 气泡
    bubble_text: String,
    bubble_until: Option<Instant>,

    // 输入框（M0 仅 UI：回车把文本回显到气泡，验证气泡显示/隐藏）
    input_visible: bool,
    input_text: String,
    input_just_opened: bool,

    // 呼吸动画
    anim_phase: f32,
    base_pos: Option<egui::Pos2>,
    dragging: bool,
    recapture: u8,
    positioned: bool,

    // 失焦时重新断言置顶（见 ui() 内注释）
    was_focused: bool,
}

impl DeskFriendApp {
    fn new(cc: &eframe::CreationContext<'_>) -> Self {
        install_cjk_font(&cc.egui_ctx);

        let bytes = include_bytes!("../assets/nuonuo.png");
        let img = image::load_from_memory(bytes)
            .expect("assets/nuonuo.png 解码失败")
            .into_rgba8();
        let (w, h) = (img.width() as usize, img.height() as usize);
        let color_image = egui::ColorImage::from_rgba_unmultiplied([w, h], &img);
        let pet = cc
            .egui_ctx
            .load_texture("nuonuo", color_image, egui::TextureOptions::LINEAR);
        let pet_size = egui::vec2(PET_WIDTH, PET_WIDTH * h as f32 / w as f32);

        Self {
            pet,
            pet_size,
            bubble_text: String::new(),
            bubble_until: None,
            input_visible: false,
            input_text: String::new(),
            input_just_opened: false,
            anim_phase: 0.0,
            base_pos: None,
            dragging: false,
            recapture: 0,
            positioned: false,
            was_focused: true,
        }
    }

    fn show_bubble(&mut self, text: String) {
        self.bubble_text = text;
        self.bubble_until = Some(Instant::now() + BUBBLE_TIMEOUT);
    }

    fn hide_bubble(&mut self) {
        self.bubble_until = None;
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
                                // M0 占位：不接线，仅回显验证气泡
                                println!("接收到文字消息：{text}");
                                self.show_bubble(text);
                            }
                        }
                        ui.add_space(4.0);
                    }

                    // 贴图：拖动移动窗口，单击唤起/收起输入框
                    let (rect, _) = ui.allocate_exact_size(self.pet_size, egui::Sense::hover());
                    ui.painter()
                        .image(self.pet.id(), rect, egui::Rect::from_min_max(
                            egui::pos2(0.0, 0.0),
                            egui::pos2(1.0, 1.0),
                        ), egui::Color32::WHITE);
                    let response =
                        ui.interact(rect, egui::Id::new("pet"), egui::Sense::click_and_drag());
                    if response.drag_started_by(egui::PointerButton::Primary) {
                        self.dragging = true;
                        // 交给窗口管理器拖动，egui 的 rect 里按住即为命中区
                        ctx.send_viewport_cmd(egui::ViewportCommand::StartDrag);
                    }
                    if self.dragging && ui.input(|i| i.pointer.primary_released()) {
                        self.dragging = false;
                        self.recapture = 10; // 等 ConfigureNotify 回收新基准
                    }
                    if response.clicked_by(egui::PointerButton::Primary) {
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

        // 待机呼吸动画：拖动中不动，避免和用户抢窗口位置
        self.anim_phase += 0.12;
        let offset = egui::vec2(0.0, 2.0 * self.anim_phase.sin());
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
