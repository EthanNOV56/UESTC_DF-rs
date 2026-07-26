//! 大脑：config 加载、OpenAI 兼容客户端、上下文管理、工具定义。
//! 行为对齐 Python `brain.py`；提示词原文照抄，不要改。

use std::collections::VecDeque;

use serde::Deserialize;
use serde_json::{Value, json};

/// 默认人设：糯糯。可在 config.toml 用 SYSTEM_PROMPT 覆盖。
pub const DEFAULT_SYSTEM_PROMPT: &str = "你是糯糯，一只Q版弗洛洛毛绒玩偶形态的桌面AI伙伴，住在用户的电脑桌面上。用中文回复，语气软萌、自然、像朋友闲聊，回复要简短（一两句话），不要用 markdown、列表或标题，因为回复会显示在一个小气泡里。";

/// should_reply 判定提示词（Python ui.py 原文）。
pub const JUDGE_PROMPT: &str = "你是桌宠的消息过滤器，判断用户的话是否需要桌宠回应。规则：直接对桌宠说的提问、指令（如「看看我的屏幕」「今天天气怎么样」）一律回应 true；只有明显与桌宠无关的背景谈话、无意义碎片才回应 false。只输出 true 或 false。";

/// 上下文条数上限（Python deque(maxlen=5)）
const CONTEXT_LIMIT: usize = 5;

const MODEL: &str = "gemini-2.5-pro";

#[derive(Deserialize)]
struct Config {
    #[serde(rename = "API_KEY")]
    api_key: String,
    #[serde(rename = "BASE_URL")]
    base_url: String,
    #[serde(rename = "SYSTEM_PROMPT")]
    system_prompt: Option<String>,
}

pub struct Brain {
    client: reqwest::Client,
    api_key: String,
    base_url: String,
    system_prompt: String,
    context: VecDeque<Value>,
    tools: Value,
}

impl Brain {
    /// 从工作目录的 config.toml 加载（格式与 Python 版通用）。
    pub fn new() -> Result<Self, Box<dyn std::error::Error>> {
        let text = std::fs::read_to_string("config.toml")
            .map_err(|e| format!("读取 config.toml 失败（参考 Python 版 config.example.toml）：{e}"))?;
        let config: Config = toml::from_str(&text)?;
        Ok(Self {
            client: reqwest::Client::new(),
            api_key: config.api_key,
            base_url: config.base_url.trim_end_matches('/').to_string(),
            system_prompt: config
                .system_prompt
                .unwrap_or_else(|| DEFAULT_SYSTEM_PROMPT.into()),
            context: VecDeque::with_capacity(CONTEXT_LIMIT),
            tools: json!([{
                "type": "function",
                "function": {
                    "name": "look_at_screen",
                    "description": "look at the current screen",
                    "parameters": {"type": "object", "properties": {}},
                },
            }]),
        })
    }

    fn push_context(&mut self, msg: Value) {
        if self.context.len() >= CONTEXT_LIMIT {
            self.context.pop_front();
        }
        self.context.push_back(msg);
    }

    /// 普通对话调用：msgs 按序入上下文，带 tools 请求，assistant 响应（含 tool_calls）入上下文。
    /// 返回 assistant 消息（调用方检查 tool_calls 决定是否继续工具循环）。
    pub async fn chat(&mut self, msgs: Vec<Value>) -> Result<Value, Box<dyn std::error::Error>> {
        for m in msgs {
            self.push_context(m);
        }
        let resp = self.completion(true).await?;
        let msg = resp["choices"][0]["message"].clone();
        // tool_calls 必须保留，否则后续 tool 角色消息找不到对应调用，API 返回 400
        self.push_context(msg.clone());
        Ok(msg)
    }

    /// 用当前上下文发请求（system 提示词 + 上下文）。
    async fn completion(&self, use_tools: bool) -> Result<Value, Box<dyn std::error::Error>> {
        let mut messages = vec![json!({"role": "system", "content": self.system_prompt})];
        messages.extend(self.context.iter().cloned());
        self.request(messages, use_tools).await
    }

    /// 底层请求：reasoning_split 对齐 Python 版 extra_body。
    async fn request(
        &self,
        messages: Vec<Value>,
        use_tools: bool,
    ) -> Result<Value, Box<dyn std::error::Error>> {
        let mut body = json!({
            "model": MODEL,
            "messages": messages,
            "reasoning_split": true,
        });
        if use_tools {
            // 判定类调用（should_reply）不能带 tools：模型可能直接发起工具调用而不输出文本
            body["tools"] = self.tools.clone();
            body["tool_choice"] = json!("auto");
        }
        let resp = self
            .client
            .post(format!("{}/chat/completions", self.base_url))
            .bearer_auth(&self.api_key)
            .json(&body)
            .send()
            .await?
            .error_for_status()?;
        Ok(resp.json().await?)
    }

    /// 判断用户的话是否需要桌宠回应（不携带 tools，不使用对话上下文）。
    pub async fn should_reply(&self, message: &str) -> bool {
        let messages = vec![
            json!({"role": "system", "content": JUDGE_PROMPT}),
            json!({"role": "user", "content": format!("用户的消息是：{message}")}),
        ];
        match self.request(messages, false).await {
            Ok(resp) => {
                let content = resp["choices"][0]["message"]["content"]
                    .as_str()
                    .unwrap_or("")
                    .trim()
                    .to_lowercase();
                content == "true"
            }
            Err(e) => {
                eprintln!("判断是否回复时出错了：{e}");
                false
            }
        }
    }
}

/// 打包用户文本消息（对齐 Python pack_msg 的 text 分支）。
pub fn pack_text(role: &str, content: impl Into<String>) -> Value {
    json!({"role": role, "content": content.into()})
}

/// 打包图片消息（data URL，对齐 Python pack_msg 的 image_url 分支）。
pub fn pack_image(role: &str, data_url: impl Into<String>) -> Value {
    json!({"role": role, "content": [{
        "type": "image_url",
        "image_url": {"url": data_url.into()},
    }]})
}

/// 打包 tool 结果消息（对齐 Python pack_msg 的 tool 分支）。
pub fn pack_tool_result(tool_call: &Value, content: impl Into<String>) -> Value {
    json!({
        "role": "tool",
        "tool_call_id": tool_call["id"],
        "name": tool_call["function"]["name"],
        "content": content.into(),
    })
}
