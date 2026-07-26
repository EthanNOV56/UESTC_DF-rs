# UESTC_DF-rs 开发文档

> UESTC_DeskFriend 的 Rust 重写版。目标形态：**单二进制 + 模型文件，下载即用**的桌面 AI 伙伴（糯糯）。
> 本文档是总设计与分阶段验收标准，开发过程严格对照执行。
> 行为参照：Python 版 `../UESTC_DeskFriend`（架构决策沿用，只换实现语言）。

## 1. 总设计

### 1.1 为什么重写

Python 版打包分发有三大包袱：

- 体积：Python 运行时 + PyQt5 + ctranslate2 + onnxruntime ≈ 300~500MB
- 打不进去的系统依赖：gi/GStreamer（PipeWire 截屏）、libportaudio2、libxcb-xinerama0
- 首启体验差：装系统包 + 下模型 + 点授权框

Rust 目标：30~50MB 单二进制 + Whisper 模型文件，零额外系统依赖（Wayland 系统自带 libpipewire）。

### 1.2 架构

```
                ┌──────────────────────────────────────┐
                │                 main                  │
                │  装配器官、启动 tokio + egui 双循环    │
                └──────────────────────────────────────┘
                     │            │            │
        ┌────────────┘            │            └────────────┐
        ▼                         ▼                         ▼
  ┌───────────┐           ┌─────────────┐           ┌────────────┐
  │  listen   │           │    brain    │           │   vision   │
  │ cpal 采集  │           │ LLM 客户端   │           │ portal+pw  │
  │ VAD 分段   │           │ tool calling│           │ 按需抓帧    │
  │ whisper   │           │ 上下文管理   │           │            │
  └─────┬─────┘           └──────▲──────┘           └─────▲──────┘
        │ 转写文本                │ 调用                     │ 截图
        ▼                         │                        │
  ┌──────────────────────────────┴────────────────────────┐
  │                    ui (egui)                           │
  │  消息队列(合并) → should_reply → do_response → 气泡     │
  │  贴图 / 输入框 / 状态动画 / 拖动                        │
  └────────────────────────────────────────────────────────┘
```

### 1.3 模块与通信

- **listen**（生产者）：独立线程跑音频循环（cpal 回调 → VAD → 录音缓冲 → whisper 转写），
  产出文本经 `tokio::sync::mpsc` 发给 ui。**不在此线程做任何 LLM 调用**。
- **ui**（消费者 + 调度中心）：egui 主循环；持有消息队列（有界），实现忙碌合并、
  `should_reply` 判定、`do_response`（含 tool calling 循环）、气泡/动画/输入框。
  egui 与 tokio 的桥接：ui 每帧 poll mpsc（try_recv），LLM 请求在 tokio task 中执行，
  结果经 channel 回传。
- **brain**：服务模块。config 加载、OpenAI 兼容客户端、上下文与记忆
  （pet.db 持久化 + 滚动摘要 + facts，见 M5）、工具定义与分发。
- **vision**：惰性初始化的截图后端。zbus 走 ScreenCast Portal（persist_mode=2 +
  restore_token 持久化），pipewire 抓帧，管线平时 PAUSED。

### 1.4 关键设计决策（从 Python 版继承，含踩坑记录）

1. **silero VAD v5 必须拼 64 采样点上下文**（上一块末尾），否则输出恒为 0.001
2. tool 消息必须紧跟 assistant 的 tool_calls；截图等附加消息放其后
3. assistant 响应存上下文时保留 tool_calls 字段，否则后续请求 400
4. 判定类调用（should_reply）不携带 tools
5. 录音策略：1.5s 静音截断、15s 上限、空转写不上报、每段录音前重置 VAD 状态
6. PipeWire 省电：管线平时 PAUSED，抓帧时 PLAYING 拉一帧再暂停
7. 消息队列：有界（20），忙碌时入队，消费时合并积压的连续片段
8. 人设提示词 config 可配（SYSTEM_PROMPT），默认糯糯人设；回复约束短句、无 markdown
9. Whisper 模型首次下载支持 HF_ENDPOINT 镜像（hf-mirror）；Rust 下载器直接 HTTP GET ggml 文件，不涉及 hf-hub/xet

### 1.7 已验证平台事实（2026-07，Ubuntu GNOME Wayland + XWayland，M0 实机验证）

**不要再试错以下事项：**

1. **窗口后端必须强制 X11（XWayland）**：原生 Wayland 客户端无法程序化定位窗口
   （无协议），也没有 always-on-top——桌宠的呼吸动画和拖动都依赖窗口移动。
   winit 0.30 **忽略** `WINIT_UNIX_BACKEND` 环境变量，必须用
   `EventLoopBuilderExtX11::with_x11()`（见 `src/ui.rs`）。
   mutter 对 X11 客户端的程序化移动（`ViewportCommand::OuterPosition`）是**放行的**，已实测。
2. **eframe 0.35 的 App trait 是 `fn ui(&mut self, ui: &mut Ui, frame: &mut Frame)`**，
   没有 `update(ctx, frame)`；`Context` 用 `ui.ctx()` 取。
   透明无边框窗口四件套：`with_transparent(true)` + `with_decorations(false)` +
   重写 `App::clear_color` 返回 `TRANSPARENT` + `CentralPanel::no_frame()`。
3. **egui 默认字体不含 CJK**，中文必须启动时从系统加载字体
   （先试常见路径，`fc-match --format='%{file}' :lang=zh` 兜底，见 `src/ui.rs`）。
4. **呼吸动画**：每帧（40ms）`OuterPosition(base + 2·sin(phase))`。
   拖动（`StartDrag`）结束后 `outer_rect` 有 1~2 帧滞后，基准位不能立即回收，
   用「outer_rect 偏离 基准+偏移 超阈值才采纳」的 recapture 逻辑（见 `src/ui.rs`）。
5. **单击/拖动区分**：egui 自带判定——`response.clicked()`（约 6px 容差）唤出输入框，
   `response.drag_started_by(Primary)` 时发 `ViewportCommand::StartDrag` 交给 WM 拖。
6. **验证截图**：GNOME 不支持 wlr-screencopy（grim/slurp 不可用），用 `gnome-screenshot -f`；
   查窗口位置用 `DISPLAY=:0 xwininfo -root -children`。
7. **贴图等资源用 `include_bytes!` 内嵌**，保证单二进制分发。
8. **置顶不能只在创建时设置**：`with_window_level(AlwaysOnTop)` 在 mutter 上不生效
   （`_NET_WM_STATE` 为空），其他窗口获焦后本窗口被压下去，表现为"点别处气泡消失"。
   需在失焦瞬间再发一次 `ViewportCommand::WindowLevel(AlwaysOnTop)`（见 `src/ui.rs`）。

### 1.5 技术选型（已核实，版本为 2026-07 crates.io 最新；锁版本以 Cargo.lock 为准）

| 模块 | Python 版 | Rust 版 | 备注 |
|------|-----------|---------|------|
| GUI | PyQt5 + qasync | eframe/egui 0.35 + winit 0.30 | 强制 X11 后端（见 §1.7）；eframe 0.35 不再 re-export winit，需直接依赖 |
| 异步 | asyncio | tokio 1 | |
| LLM | openai SDK | reqwest 0.13 + serde_json | `default-features=false, features=["rustls","webpki-roots","json"]`（0.13 起不再有 rustls-tls feature），避免 openssl 系统依赖 |
| 配置 | tomllib | toml 1 + serde | config.toml 格式与 Python 版兼容（API_KEY/BASE_URL/SYSTEM_PROMPT 三字段） |
| 音频采集 | sounddevice | cpal 0.18 | ALSA 后端。设备不支持 16kHz 时用默认采样率采集再线性重采样到 16k |
| VAD | onnxruntime | ort 2.0.0-rc.12 | 同一 assets/silero_vad.onnx（从 Python 版复制，MIT）；分发需附带 libonnxruntime.so（见 M4） |
| ASR | faster-whisper | whisper-rs 0.16 | 静态编译 whisper.cpp，单二进制友好；模型换 ggml-small.bin（HF: ggerganov/whisper.cpp） |
| 截屏 | GStreamer + Portal | ashpd 0.13 + pipewire 0.10 | ashpd 封装 portal 全流程（persist_mode/restore_token 现成）；pipewire-rs 只负责拉帧；libpipewire 由 Wayland 系统自带 |
| 图像 | PIL | image 0.25 + base64 0.23 | PNG 编码 → data URL，与 Python 版消息格式一致 |

### 1.6 目录规划

```
src/
  main.rs      # 装配与入口
  ui.rs        # egui 窗口、气泡、动画、消息调度
  brain.rs     # LLM 客户端、上下文、工具分发
  listen.rs    # 音频采集、VAD、whisper
  vision.rs    # portal + pipewire 截图
assets/        # 贴图 + silero_vad.onnx
config.toml    # 运行时配置（gitignore）
DEVELOPMENT.md # 本文档
```

## 2. 分 Phase 交付物与验收

> 每阶段开工前，先用最小代价验证本阶段"最可能卡住的点"（spike），再写主逻辑：
> M1 是 whisper-rs 编译 + ggml 模型下载，M3 是 PipeWire 抓帧。

### M0 — GUI 骨架 ✅（2026-07-26 完成）
**交付物**：`cargo run` 可运行的二进制。
**验收标准**：
- 无边框、透明背景、置顶窗口，显示糯糯贴图 ✅
- 鼠标可拖动；单击唤出输入框（仅 UI，不接线）；气泡可显示/隐藏 ✅
- 待机呼吸动画可见（xwininfo 实测窗口 y 坐标随 sin 波动）✅
- XWayland 下以上全部正常；窗口启动到显示 < 2s ✅

### M1 — 听觉
**交付物**：对着麦克风说话，终端打印转写文本。
**实现要点（照抄 Python `listen.py`，参数不要重新发明）**：
- VAD：silero_vad.onnx（从 Python 项目 assets/ 复制），块 512 采样点 @16kHz，
  每块前拼上一块末尾 64 采样点上下文，state shape (2,1,128)，阈值 0.5
- 录音策略：45 块静音（≈1.5s）截断、470 块（≈15s）上限、触发时 reset VAD、空转写不上报
- 转写：whisper-rs，ggml-small.bin，language="zh"（whisper.cpp 无 beam_size 参数时用默认 beam）
- int16 → f32 归一化：`x / 32768.0`

**实测调参（2026-07 已验证，勿回退）**：
- whisper 参数：`no_timestamps=true`（避免时间戳解析失败触发温度回退重解码，
  同段音频 4.8s→2.7s）、`suppress_blank=true`、`n_threads=8`、`beam_size=5`
- 幻觉过滤：所有段的 `no_speech_probability > 0.6` 时丢弃转写（faster-whisper 同阈值），
  否则环境噪音会被幻觉成文本上报
- 构建依赖：`libasound2-dev`（alsa-sys 用 pkg-config 找 alsa.pc，仅构建机需要）
- ort：VAD 的 `sr` 输入是 **0-d** int64 tensor（shape 为空 Vec，不是 [1]）
- whisper-rs 0.16 API：`create_state()`（非 new_state）、`get_segment(i).to_str_lossy()`、
  `seg.no_speech_probability()`
**验收标准**：
- cpal 采集 16kHz 单声道；VAD 正确分段（说话触发、1.5s 静音截断、15s 上限）
- whisper small 中文转写准确率与 Python 版相当（同一句话两边各测一次对比）
- 静音/噪音环境不误触发（空转写不上报）
- CPU 版推理，5s 语音转写耗时 < 3s

### M2 — 大脑与对话闭环
**交付物**：说话或输入文字 → 气泡给出糯糯人设回复。
**实现要点（照抄 Python `brain.py`/`ui.py`）**：
- 请求体与 Python 版逐字段对齐：`reasoning_split: true`（extra_body）、`tool_choice: "auto"`、
  模型 gemini-2.5-pro；assistant 消息存上下文时保留 tool_calls
- 人设提示词、should_reply 判定提示词原文照抄（Python `DEFAULT_SYSTEM_PROMPT`、
  `should_reply` 内的 system 文本）
**验收标准**：
- config.toml 读取 API_KEY/BASE_URL/SYSTEM_PROMPT（与 Python 版配置通用）
- should_reply：「看看我的屏幕」→ true，无意义碎片 → false
- 气泡显示回复，短句无 markdown；忙碌时消息入队合并
- 连续对话上下文连贯（deque 5 条）

### M3a — 视觉：静默抓帧 ✅（2026-07-26 完成）
**交付物**：`cargo run -- --shot <path.png>` 把当前屏幕抓成 PNG 落盘。
**实现要点（已验证，勿回退）**：
- portal 侧用 ashpd 0.13（`features = ["screencast"]`）：
  `create_session(Default::default())` → `select_sources`（SourceType::Monitor、
  multiple=false、persist_mode=ExplicitlyRevoked、set_restore_token）→
  `start(...).await?.response()?` → `open_pipe_wire_remote`
- ashpd 注意：`CreateSessionOptions` 不公开，用 `Default::default()` 让类型推断；
  `Request::response()` 是同步方法（外层 await 已等过 Response 信号）
- restore_token 存 `pw_restore_token`（**跨应用可复用**：host 应用 app-id 为空，
  直接复制 Python 版的 token 即免授权）；授权 watchdog 120s
- pipewire 0.10：spa 用 `pw::spa` 重导出（不要单独依赖 libspa 防版本错位）；
  每次抓帧新建 stream 拉一帧即退，空闲零开销；`connect_fd_rc` 会拿走 fd 所有权，
  常驻 fd 用 `OwnedFd::try_clone()` 再传
- 像素转换：协商 BGRx/BGRA/RGBx/RGBA/RGB/BGR，手动转 RGB，注意 chunk 的
  offset/stride（行对齐填充）；GNOME 实际给 BGRx
- 失败回退：子进程 `gnome-screenshot -f <tmp>`（授权被拒/超时/非 Wayland 时）
**验收结果**：
- 零弹窗（复用 Python 版 token）；无闪光、无弹窗 ✅
- 含进程启动+建会话全链路 1.2s（M3b 常驻会话后纯抓帧 < 0.5s）；空闲 CPU = 0 ✅
- 落盘 PNG 2880x1800 内容正确（BGRx→RGB 转换正确）✅

### M3b — 视觉：接入对话 ✅（2026-07-26 完成）
**交付物**：说"看看我的屏幕"→ 气泡描述屏幕内容。
**验收结果**：
- TTS 语音 → tool calling → 抓帧 → 气泡描述全链路实测通过 ✅
- tool calling 消息序列合法（tool 紧跟 tool_calls，图片消息在其后，API 无 400）✅
- 抓帧未就绪时返回提示文本，不阻塞对话 ✅
- 发送图片对齐 Python：resize 224x224 → PNG base64 data URL（image_url 消息）

### M6 — 发布鲁棒性 ✅（2026-07-26 完成）
**交付物**：任何单点故障不杀进程、有界自愈、报错对非技术用户友好。
**实现结果**：
1. 配置缺失/错误 → 应用降级运行，对话得到引导气泡（不 panic）✅
2. 听觉线程监督重启：指数退避（1/2/4/8/16s），最多 5 次放弃，mic 故障有友好日志 ✅
3. reqwest 连接 10s / 总 120s 超时；busy 自锁 180s 看门狗复位 ✅
4. SPRITE 损坏 → 回退内置贴图 ✅
5. release 去掉 panic=abort（任何单线程 panic 不杀进程）✅
6. LLM 请求失败 → 气泡显示友好提示（"大脑断线"），不暴露 URL/状态码 ✅
**故障注入验收**：无 config 启动不 panic、窗口正常；错误 API_KEY 0.36s 快速失败；
损坏 SPRITE 回退正常；cargo test 7 项全绿

### M5 — 记忆（对齐 Python Phase 5+6）✅（2026-07-26 完成）
**交付物**：重启后桌宠仍记得用户（滚动摘要 + 事实型长期记忆）。
**实现要点（照抄 Python `memory.py`/`brain.py`，参数不要重新发明）**：
- sqlite `pet.db`（工作目录，gitignore；rusqlite bundled 静态链接），四表：messages
  (turn_id, msg_json, summarized)、summaries(单行滚动摘要)、facts、meta(抽取游标)；
  base64 图片落库前替换为 `[image omitted]`
- 上下文不再用 deque(5)：内存 context = 未压缩消息，与 db 一一对应；
  未压缩轮次 > 30 时把最老轮次（保留最近 10 轮）经 LLM 并入 200 字滚动摘要
- 背景谈话（should_reply=false）只记不答：以 `[背景谈话，无需回应]` 标注入库，
  参与后续压缩与事实抽取
- 事实抽取：每次回复后批量处理自上次以来的轮次（上限 20），LLM 输出
  `{"operations": [{op: add/update/delete, id?, content}]}`，解析失败兜底空列表；
  拿到响应即推进游标（坏输出丢弃本批不重试）；facts > 50 时 LLM 合并压缩到 30
- 请求组装顺序：system 人设 → system facts（有则）→ system 摘要（有则）→ context
- 压缩/抽取都在回复展示之后做（UiEvent::Reply 先发，Done 最后解除忙碌），
  自身吞异常，绝不影响对话
- SPRITE 走 config.toml（运行时从路径加载，缺省回退内嵌 nuonuo.gif）

**踩坑记录（勿再犯）**：
1. **assistant 消息落库只存 role/content/tool_calls**：API 返回的 reasoning_content
   一并入上下文会浪费 token 且可能 400（对齐 Python 的字段白名单）
2. **rusqlite Connection 不 Sync**：Brain 要跨 tokio task（Arc<Mutex>）共享，
   Connection 需包 std Mutex；且 std Mutex 不可重入——guard 存活期间不得再调
   另一个加锁方法（turns_to_summarize 曾因此死锁，先 drop(stmt)+drop(conn)）
3. **`str::parse::<toml::Value>()` 解析的是单个值不是文档**！整份 config.toml
   必须用 `toml::from_str::<toml::Value>(&text)`，否则静默失败回退缺省
4. **eframe 默认 accesskit 与 ashpd 冲突**：ashpd 给 zbus 打开 tokio feature 后，
   accesskit 的 AT-SPI 线程（无 tokio reactor） panic。
   解法：`eframe = { default-features = false, features = ["default_fonts",
   "wayland", "wgpu", "x11"] }` 去掉 accesskit（还顺带砍掉 atspi 依赖链）
5. config.toml 可配项见 config.example.toml（MODEL/WHISPER_MODEL/HF_ENDPOINT/
   VAD_THRESHOLD/SILENCE_SECS/MAX_RECORD_SECS/PET_WIDTH/BUBBLE_TIMEOUT/
   MAX_CONTEXT_TURNS/KEEP_RECENT_TURNS/MAX_FACTS/MERGED_FACTS_TARGET）

**验收结果**：
- 7 个单元测试全过（memory 存取/压缩流转/facts 操作/解析兜底）✅
- 跨进程实测：说"我叫小明，是电子科技大学的学生"→ 新进程问"我叫什么"答对 ✅
- pet.db 完整记录轮次，facts 表抽取正确，游标推进 ✅

### M4 — 打磨与分发
**交付物**：release 单二进制 + 模型下载器 + 发布页。
**实现要点（2026-07 已验证）**：
- 模型下载：listen 线程检测缺失时自动 HTTP GET
  `{HF_ENDPOINT:-https://hf-mirror.com}/ggerganov/whisper.cpp/resolve/main/ggml-small.bin`，
  每 50MB 打进度，先写 `.part` 再 rename；silero_vad.onnx 已内嵌
- **ort 天然静态链接**（实测 NEEDED 无 onnxruntime），无需 load-dynamic 释放方案；
  运行时系统依赖仅 libstdc++/libpipewire/libasound/libc（Wayland 桌面全自带）
- release profile：lto=fat + codegen-units=1 + strip + panic=abort
- 双击彩蛋：egui `double_clicked` 与 `clicked` 互斥处理（双击入队「用户用鼠标触碰了你」，
  不触发输入框切换）
**验收结果**：
- 二进制 **48.0MB**（< 60MB）✅；冷启动到听觉就绪 **0.41s**（模型已缓存，mmap）✅
- 干净缓存目录下自动下载模型并可用（见提交记录）✅
- 双击彩蛋/文字输入/动画与 Python 版对齐 ✅
- 全新机器验收（无 Rust/Python）：理论满足——单二进制 + 首次运行自动下模型 +
  截屏授权一次；待真机抽查

## 3. 非目标

- Windows/macOS 支持（先 Linux Wayland）
- TTS 语音合成
- 本地知识库 / RAG（长期记忆已由 M5 的摘要 + facts 覆盖）
