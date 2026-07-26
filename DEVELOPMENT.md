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
- **brain**：无状态服务模块。config 加载、OpenAI 兼容客户端、上下文（deque，上限 5）、
  工具定义与分发。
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
9. Whisper 模型首次下载支持 HF_ENDPOINT 镜像（hf-mirror）+ 禁用 xet

### 1.5 技术选型

| 模块 | Python 版 | Rust 版 | 备注 |
|------|-----------|---------|------|
| GUI | PyQt5 + qasync | eframe/egui | 无边框透明置顶、气泡、输入框、动画；备选 slint |
| 异步 | asyncio | tokio | |
| LLM | openai SDK | reqwest + serde_json | OpenAI 兼容接口手写 |
| 配置 | tomllib | toml + serde | config.toml 格式与 Python 版兼容 |
| 音频采集 | sounddevice | cpal | 直走 ALSA/PipeWire |
| VAD | onnxruntime | ort | 同一 assets/silero_vad.onnx |
| ASR | faster-whisper | whisper-rs (whisper.cpp) | small 模型换 ggml 格式 |
| 截屏 | GStreamer + Portal | zbus + pipewire-rs | X11 支持初期不做 |
| 图像 | PIL | image | |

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

### M0 — GUI 骨架
**交付物**：`cargo run` 可运行的二进制。
**验收标准**：
- 无边框、透明背景、置顶窗口，显示糯糯贴图
- 鼠标可拖动；单击唤出输入框（仅 UI，不接线）；气泡可显示/隐藏
- 待机呼吸动画可见
- XWayland 下以上全部正常；窗口启动到显示 < 2s

### M1 — 听觉
**交付物**：对着麦克风说话，终端打印转写文本。
**验收标准**：
- cpal 采集 16kHz 单声道；VAD 正确分段（说话触发、1.5s 静音截断、15s 上限）
- whisper small 中文转写准确率与 Python 版相当（同一句话两边各测一次对比）
- 静音/噪音环境不误触发（空转写不上报）
- CPU 版推理，5s 语音转写耗时 < 3s

### M2 — 大脑与对话闭环
**交付物**：说话或输入文字 → 气泡给出糯糯人设回复。
**验收标准**：
- config.toml 读取 API_KEY/BASE_URL/SYSTEM_PROMPT（与 Python 版配置通用）
- should_reply：「看看我的屏幕」→ true，无意义碎片 → false
- 气泡显示回复，短句无 markdown；忙碌时消息入队合并
- 连续对话上下文连贯（deque 5 条）

### M3 — 视觉
**交付物**：说"看看我的屏幕"→ 气泡描述屏幕内容。
**验收标准**：
- 首次弹一次授权框，之后永久静默（restore_token 持久化）
- 截屏全链路无闪光、无弹窗；抓帧 < 0.5s；空闲 CPU ≈ 0
- tool calling 消息序列合法（tool 紧跟 tool_calls，图片消息在其后）

### M4 — 打磨与分发
**交付物**：release 单二进制 + 模型下载器 + 发布页。
**验收标准**：
- 全新 Wayland 机器（无 Rust、无 Python、无额外系统包）：下载 → 运行 → 授权一次 → 完整可用
- 二进制 < 60MB；冷启动到可对话 < 5s（模型已缓存时）
- 动画/文字输入/双击彩蛋等行为与 Python 版对齐

## 3. 非目标

- Windows/macOS 支持（先 Linux Wayland）
- TTS 语音合成
- 长期记忆 / 本地知识库
