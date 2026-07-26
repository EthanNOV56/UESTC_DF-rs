//! 大脑：config 加载、OpenAI 兼容客户端、上下文与记忆、工具定义。
//! 行为对齐 Python `brain.py`（Phase 5+6 记忆版）；提示词原文照抄，不要改。

use serde::Deserialize;
use serde_json::{Value, json};

use crate::memory::{self, MemoryStore};

/// 默认人设：糯糯。可在 config.toml 用 SYSTEM_PROMPT 覆盖。
pub const DEFAULT_SYSTEM_PROMPT: &str = "你是糯糯，一只Q版弗洛洛毛绒玩偶形态的桌面AI伙伴，住在用户的电脑桌面上。用中文回复，语气软萌、自然、像朋友闲聊，回复要简短（一两句话），不要用 markdown、列表或标题，因为回复会显示在一个小气泡里。";

/// should_reply 判定提示词（Python ui.py 原文）。
pub const JUDGE_PROMPT: &str = "你是桌宠的消息过滤器，判断用户的话是否需要桌宠回应。规则：直接对桌宠说的提问、指令（如「看看我的屏幕」「今天天气怎么样」）一律回应 true；只有明显与桌宠无关的背景谈话、无意义碎片才回应 false。只输出 true 或 false。";

/// 摘要压缩提示词：已有摘要 + 新对话 → 输出更新后的完整摘要（滚动更新）
const SUMMARY_SYSTEM_PROMPT: &str = "你是记忆整理助手。把桌宠与用户的对话压缩成一段持续更新的摘要，保留：用户透露的个人信息与偏好、重要约定、未完结的话题、关键事件。用中文，200 字以内，直接输出摘要正文，不要任何前缀或解释。";

/// 事实抽取：每次回复后处理自上次抽取以来的全部轮次（含背景谈话）
const FACT_EXTRACTION_MAX_TURNS: i64 = 20;
/// facts 条数上限，超过后由 LLM 合并压缩到 MERGED_FACTS_TARGET 条
const MAX_FACTS: usize = 50;
const MERGED_FACTS_TARGET: usize = 30;

const FACT_EXTRACTION_SYSTEM_PROMPT: &str = "你是桌宠的记忆提取助手。从对话中抽取值得长期记住的关于用户的事实（身份、学校、偏好、计划、重要事件、与别人提到的约定等，包括标注为背景谈话的内容）。规则：只记有长期价值的事实，不记寒暄和一次性内容；已存在的事实不要重复添加；内容变化时用 update 更新，失效时用 delete 删除；每条事实是一句简短中文陈述。输出纯 JSON：{\"operations\": [{\"op\": \"add\", \"content\": \"...\"}, {\"op\": \"update\", \"id\": 1, \"content\": \"...\"}, {\"op\": \"delete\", \"id\": 2}]}，没有要操作的内容时输出 {\"operations\": []}。不要输出任何其他文字。";

const FACT_MERGE_SYSTEM_PROMPT: &str = "你是记忆整理助手。把以下关于用户的事实列表合并压缩，去掉重复、合并相近条目，保留全部有效信息。输出纯 JSON 字符串数组，不要输出任何其他文字。";

const MODEL: &str = "gemini-2.5-pro";

/// 解析事实抽取 LLM 输出的 JSON 操作列表，任何异常都兜底为空列表。
pub fn parse_fact_ops(raw: &str) -> Vec<Value> {
    let text = raw.trim();
    let text = if text.starts_with("```") {
        // 去掉 markdown 代码围栏
        text.trim_matches('`')
            .strip_prefix("json")
            .unwrap_or_else(|| text.trim_matches('`'))
            .trim()
    } else {
        text
    };
    let Ok(data) = serde_json::from_str::<Value>(text) else {
        return Vec::new();
    };
    match data.get("operations").and_then(|o| o.as_array()) {
        Some(ops) => ops.iter().filter(|op| op.is_object()).cloned().collect(),
        None => Vec::new(),
    }
}

#[derive(Deserialize)]
struct Config {
    #[serde(rename = "API_KEY")]
    api_key: String,
    #[serde(rename = "BASE_URL")]
    base_url: String,
    #[serde(rename = "SYSTEM_PROMPT")]
    system_prompt: Option<String>,
    #[serde(rename = "MODEL")]
    model: Option<String>,
    #[serde(rename = "MAX_CONTEXT_TURNS")]
    max_context_turns: Option<i64>,
    #[serde(rename = "KEEP_RECENT_TURNS")]
    keep_recent_turns: Option<i64>,
    #[serde(rename = "MAX_FACTS")]
    max_facts: Option<usize>,
    #[serde(rename = "MERGED_FACTS_TARGET")]
    merged_facts_target: Option<usize>,
}

pub struct Brain {
    client: reqwest::Client,
    api_key: String,
    base_url: String,
    system_prompt: String,
    model: String,
    max_context_turns: i64,
    keep_recent_turns: i64,
    max_facts: usize,
    merged_facts_target: usize,
    memory: MemoryStore,
    summary: Option<String>,
    context: Vec<Value>,
    turn_id: i64,
    tools: Value,
}

impl Brain {
    /// 从工作目录的 config.toml 加载（格式与 Python 版通用），并从 pet.db 恢复记忆。
    pub fn new() -> Result<Self, Box<dyn std::error::Error>> {
        let text = std::fs::read_to_string("config.toml")
            .map_err(|e| format!("读取 config.toml 失败（参考 config.example.toml）：{e}"))?;
        let config: Config = toml::from_str(&text)?;
        let memory = MemoryStore::new(std::path::Path::new("pet.db"))?;
        let summary = memory.get_summary();
        let context = memory.load_unsummarized();
        let turn_id = memory.max_turn_id();
        // 必须有超时：网络故障只表现为本次回复失败，绝不永久挂起（M6）
        let client = reqwest::Client::builder()
            .connect_timeout(std::time::Duration::from_secs(10))
            .timeout(std::time::Duration::from_secs(120))
            .build()?;
        Ok(Self {
            client,
            api_key: config.api_key,
            base_url: config.base_url.trim_end_matches('/').to_string(),
            system_prompt: config
                .system_prompt
                .unwrap_or_else(|| DEFAULT_SYSTEM_PROMPT.into()),
            model: config.model.unwrap_or_else(|| MODEL.into()),
            max_context_turns: config
                .max_context_turns
                .unwrap_or(memory::MAX_CONTEXT_TURNS),
            keep_recent_turns: config
                .keep_recent_turns
                .unwrap_or(memory::KEEP_RECENT_TURNS),
            max_facts: config.max_facts.unwrap_or(MAX_FACTS),
            merged_facts_target: config
                .merged_facts_target
                .unwrap_or(MERGED_FACTS_TARGET),
            memory,
            summary,
            context,
            turn_id,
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

    /// 消息同时进内存 context 和 pet.db，两者保持一一对应、顺序一致。
    fn store(&mut self, msg: Value) {
        self.context.push(msg.clone());
        if let Err(e) = self.memory.add_message(self.turn_id, &msg) {
            eprintln!("记忆写入失败：{e}");
        }
    }

    fn build_messages(&self) -> Vec<Value> {
        let mut messages = vec![json!({"role": "system", "content": self.system_prompt})];
        let facts = self.memory.get_facts();
        if !facts.is_empty() {
            let lines = facts
                .iter()
                .enumerate()
                .map(|(i, (_, c))| format!("{}. {}", i + 1, c))
                .collect::<Vec<_>>()
                .join("\n");
            messages.push(json!({"role": "system", "content": format!("以下是你记住的关于用户的事情：\n{lines}")}));
        }
        if let Some(summary) = &self.summary {
            messages.push(json!({"role": "system", "content": format!("以下是你和用户此前对话的摘要：\n{summary}")}));
        }
        messages.extend(self.context.iter().cloned());
        messages
    }

    /// 判断为无需回复的听觉消息：只落记忆、不生成回复（背景谈话只记不答）。
    pub fn memorize(&mut self, message: &str) {
        self.turn_id = self.memory.next_turn_id();
        self.store(json!({"role": "user", "content": format!("[背景谈话，无需回应] {message}")}));
    }

    /// 用户文本消息对话（开启新一轮）。返回 assistant 消息（含 tool_calls 供工具循环）。
    pub async fn chat_user(
        &mut self,
        text: &str,
    ) -> Result<Value, Box<dyn std::error::Error + Send + Sync>> {
        self.turn_id = self.memory.next_turn_id();
        self.chat_msgs(vec![pack_text("user", text)]).await
    }

    /// 追加已打包消息（tool 结果等）继续对话，不开启新轮次。
    pub async fn chat_msgs(
        &mut self,
        msgs: Vec<Value>,
    ) -> Result<Value, Box<dyn std::error::Error + Send + Sync>> {
        for m in msgs {
            self.store(m);
        }
        let resp = self.completion(true).await?;
        let resp_msg = &resp["choices"][0]["message"];
        // 只存 role/content/tool_calls（对齐 Python）：reasoning_content 等字段不入上下文，
        // 否则浪费 token 且可能被 API 判非法
        let mut msg = json!({"role": resp_msg["role"], "content": resp_msg["content"]});
        // tool_calls 必须保留，否则后续 tool 角色消息找不到对应调用，API 返回 400
        if resp_msg["tool_calls"].as_array().is_some_and(|t| !t.is_empty()) {
            msg["tool_calls"] = resp_msg["tool_calls"].clone();
        }
        self.store(msg.clone());
        Ok(msg)
    }

    /// 未压缩轮次超限时，把最老轮次增量并入滚动摘要。自身吞掉异常，绝不影响对话。
    pub async fn maybe_compress(&mut self) {
        let result = async {
            if self.memory.unsummarized_turn_count() <= self.max_context_turns {
                return Ok(());
            }
            let (turn_ids, old_msgs) = self.memory.turns_to_summarize(self.keep_recent_turns);
            if turn_ids.is_empty() {
                return Ok(());
            }
            let context = vec![
                json!({"role": "system", "content": SUMMARY_SYSTEM_PROMPT}),
                json!({"role": "user", "content": format!(
                    "已有摘要：\n{}\n\n需要并入的新对话：\n{}\n\n请输出更新后的完整摘要。",
                    self.summary.as_deref().unwrap_or("（无）"),
                    memory::render_messages(&old_msgs),
                )}),
            ];
            let resp = self.request(context, false).await?;
            let new_summary = resp["choices"][0]["message"]["content"]
                .as_str()
                .unwrap_or("")
                .trim()
                .to_string();
            if new_summary.is_empty() {
                return Ok(());
            }
            self.memory.set_summary(&new_summary)?;
            self.memory.mark_summarized(&turn_ids)?;
            self.summary = Some(new_summary);
            // 内存 context 与未压缩消息一一对应，最前面的即被压缩的部分
            self.context.drain(..old_msgs.len().min(self.context.len()));
            println!("记忆压缩：{} 个旧轮次已并入摘要", turn_ids.len());
            Ok::<(), Box<dyn std::error::Error + Send + Sync>>(())
        };
        if let Err(e) = result.await {
            eprintln!("记忆压缩失败：{e}");
        }
    }

    /// 批量抽取自上次以来的事实（含攒下的背景谈话）。只在回复完成后调用。
    pub async fn maybe_extract_facts(&mut self) {
        let result = async {
            let last: i64 = self
                .memory
                .get_meta("last_extracted_turn", "0")
                .parse()
                .unwrap_or(0);
            let (turn_ids, msgs) = self
                .memory
                .get_turns_since(last, FACT_EXTRACTION_MAX_TURNS);
            if turn_ids.is_empty() {
                return Ok(());
            }
            let facts = self.memory.get_facts();
            let facts_text = facts
                .iter()
                .map(|(fid, c)| format!("{fid}. {c}"))
                .collect::<Vec<_>>()
                .join("\n");
            let context = vec![
                json!({"role": "system", "content": FACT_EXTRACTION_SYSTEM_PROMPT}),
                json!({"role": "user", "content": format!(
                    "已有事实：\n{}\n\n最近对话：\n{}\n\n请输出操作 JSON。",
                    if facts_text.is_empty() { "（无）" } else { &facts_text },
                    memory::render_messages(&msgs),
                )}),
            ];
            let resp = self.request(context, false).await?;
            // 已成功拿到响应即推进游标：坏输出丢弃本批，避免反复重试同一批轮次
            self.memory
                .set_meta("last_extracted_turn", &turn_ids.iter().max().unwrap().to_string())?;
            let ops = parse_fact_ops(resp["choices"][0]["message"]["content"].as_str().unwrap_or(""));
            if !ops.is_empty() {
                self.apply_fact_ops(&ops);
                println!("事实抽取：应用 {} 条操作", ops.len());
            }
            self.maybe_merge_facts().await;
            Ok::<(), Box<dyn std::error::Error + Send + Sync>>(())
        };
        if let Err(e) = result.await {
            eprintln!("事实抽取失败：{e}");
        }
    }

    fn apply_fact_ops(&mut self, ops: &[Value]) {
        let existing_ids: std::collections::HashSet<i64> =
            self.memory.get_facts().into_iter().map(|(id, _)| id).collect();
        for op in ops {
            let action = op["op"].as_str().unwrap_or("");
            let content = op["content"].as_str().unwrap_or("").trim();
            let fact_id = op["id"].as_i64();
            match action {
                "add" if !content.is_empty() => {
                    let _ = self.memory.add_fact(content);
                }
                "update" if fact_id.is_some_and(|id| existing_ids.contains(&id))
                    && !content.is_empty() =>
                {
                    let _ = self.memory.update_fact(fact_id.unwrap(), content);
                }
                "delete" if fact_id.is_some_and(|id| existing_ids.contains(&id)) => {
                    let _ = self.memory.delete_fact(fact_id.unwrap());
                }
                _ => {}
            }
        }
    }

    /// facts 超上限时让 LLM 合并压缩；坏输出不落库，原表不动。
    async fn maybe_merge_facts(&mut self) {
        let facts = self.memory.get_facts();
        if facts.len() <= self.max_facts {
            return;
        }
        let context = vec![
            json!({"role": "system", "content": FACT_MERGE_SYSTEM_PROMPT}),
            json!({"role": "user", "content": format!(
                "请把以下 {} 条事实合并到不超过 {} 条：\n{}",
                facts.len(),
                self.merged_facts_target,
                facts.iter().map(|(_, c)| c.as_str()).collect::<Vec<_>>().join("\n"),
            )}),
        ];
        let Ok(resp) = self.request(context, false).await else {
            return;
        };
        let raw = resp["choices"][0]["message"]["content"]
            .as_str()
            .unwrap_or("")
            .trim()
            .trim_matches('`');
        let raw = raw.strip_prefix("json").unwrap_or(raw).trim();
        let Ok(Value::Array(merged)) = serde_json::from_str::<Value>(raw) else {
            return;
        };
        let contents: Vec<String> = merged
            .iter()
            .filter_map(|c| c.as_str().map(|s| s.trim().to_string()))
            .filter(|c| !c.is_empty())
            .collect();
        if !contents.is_empty() {
            let _ = self.memory.replace_facts(&contents);
            println!("事实合并：{} 条压缩为 {} 条", facts.len(), contents.len());
        }
    }

    /// 用当前上下文发请求（system 提示词 + facts + 摘要 + context）。
    async fn completion(
        &self,
        use_tools: bool,
    ) -> Result<Value, Box<dyn std::error::Error + Send + Sync>> {
        self.request(self.build_messages(), use_tools).await
    }

    /// 底层请求：reasoning_split 对齐 Python 版 extra_body。
    async fn request(
        &self,
        messages: Vec<Value>,
        use_tools: bool,
    ) -> Result<Value, Box<dyn std::error::Error + Send + Sync>> {
        let mut body = json!({
            "model": self.model,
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_fact_ops_normal() {
        let raw = r#"{"operations": [{"op": "add", "content": "用户是成电学生"}, {"op": "delete", "id": 2}]}"#;
        let ops = parse_fact_ops(raw);
        assert_eq!(ops.len(), 2);
        assert_eq!(ops[0]["op"], "add");
    }

    #[test]
    fn parse_fact_ops_fenced() {
        let raw = "```json\n{\"operations\": [{\"op\": \"add\", \"content\": \"x\"}]}\n```";
        assert_eq!(parse_fact_ops(raw).len(), 1);
    }

    #[test]
    fn parse_fact_ops_garbage() {
        assert!(parse_fact_ops("抱歉我看不懂").is_empty());
        assert!(parse_fact_ops("").is_empty());
        assert!(parse_fact_ops("{\"operations\": null}").is_empty());
        assert!(parse_fact_ops("[1,2,3]").is_empty());
    }
}
