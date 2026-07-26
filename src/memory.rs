//! 记忆存储：sqlite `pet.db`（对齐 Python `memory.py`，参数不要改）。
//!
//! 四表：messages（完整消息历史）/ summaries（单行滚动摘要）/ facts（事实型长期记忆）/
//! meta（抽取游标等）。不变式：未压缩(summarized=0)的消息与 Brain 内存 context
//! 一一对应、顺序一致。

use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use rusqlite::{Connection, params};
use serde_json::Value;

/// 未压缩轮次超过该值时触发摘要压缩
pub const MAX_CONTEXT_TURNS: i64 = 30;
/// 压缩后保留的最近轮次数
pub const KEEP_RECENT_TURNS: i64 = 10;

fn now() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs_f64()
}

/// 消息的落库副本：base64 图片等大体积内容替换为占位符，避免 pet.db 膨胀。
pub fn sanitize_message(msg: &Value) -> Value {
    let mut m = msg.clone();
    if let Some(content) = m.get_mut("content").and_then(|c| c.as_array_mut()) {
        for part in content.iter_mut() {
            if part.get("type").and_then(|t| t.as_str()) == Some("image_url") {
                part["image_url"] = serde_json::json!({"url": "[image omitted]"});
            }
        }
    }
    m
}

/// 把消息列表渲染成纯文本，作为摘要/抽取 LLM 的输入。
pub fn render_messages(msgs: &[Value]) -> String {
    let mut lines = Vec::new();
    for m in msgs {
        let role = m["role"].as_str().unwrap_or("");
        let content = match &m["content"] {
            Value::String(s) => s.clone(),
            Value::Array(parts) => parts
                .iter()
                .map(|p| {
                    if p["type"].as_str() == Some("text") {
                        p["text"].as_str().unwrap_or("").to_string()
                    } else {
                        "[图片]".to_string()
                    }
                })
                .collect::<Vec<_>>()
                .join(" "),
            _ => String::new(),
        };
        match role {
            "user" => lines.push(format!("用户: {content}")),
            "assistant" if !content.is_empty() => lines.push(format!("糯糯: {content}")),
            "tool" => lines.push(format!("[工具 {}] {content}", m["name"].as_str().unwrap_or(""))),
            _ => {}
        }
    }
    lines.join("\n")
}

pub struct MemoryStore {
    // Mutex 使 MemoryStore 满足 Sync（Brain 需经 Arc<Mutex<Brain>> 跨 tokio task 共享）
    conn: std::sync::Mutex<Connection>,
}

impl MemoryStore {
    pub fn new(path: &Path) -> rusqlite::Result<Self> {
        let conn = Connection::open(path)?;
        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                turn_id INTEGER NOT NULL,
                role TEXT NOT NULL,
                msg_json TEXT NOT NULL,
                created_at REAL NOT NULL,
                summarized INTEGER NOT NULL DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS summaries (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                content TEXT NOT NULL,
                updated_at REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS facts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                content TEXT NOT NULL,
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );",
        )?;
        Ok(Self {
            conn: std::sync::Mutex::new(conn),
        })
    }

    fn db(&self) -> std::sync::MutexGuard<'_, Connection> {
        self.conn.lock().expect("db mutex poisoned")
    }

    pub fn max_turn_id(&self) -> i64 {
        self.db()
            .query_row("SELECT COALESCE(MAX(turn_id), 0) FROM messages", [], |r| {
                r.get(0)
            })
            .unwrap_or(0)
    }

    pub fn next_turn_id(&self) -> i64 {
        self.max_turn_id() + 1
    }

    pub fn add_message(&self, turn_id: i64, msg: &Value) -> rusqlite::Result<()> {
        let clean = sanitize_message(msg);
        self.db().execute(
            "INSERT INTO messages (turn_id, role, msg_json, created_at) VALUES (?, ?, ?, ?)",
            params![
                turn_id,
                clean["role"].as_str().unwrap_or(""),
                serde_json::to_string(&clean).unwrap_or_default(),
                now()
            ],
        )?;
        Ok(())
    }

    /// 加载全部未压缩消息（按写入顺序），用于启动时恢复上下文。
    pub fn load_unsummarized(&self) -> Vec<Value> {
        let conn = self.db();
        let mut stmt = match conn
            .prepare("SELECT msg_json FROM messages WHERE summarized = 0 ORDER BY id")
        {
            Ok(s) => s,
            Err(_) => return Vec::new(),
        };
        stmt.query_map([], |r| r.get::<_, String>(0))
            .map(|rows| {
                rows.flatten()
                    .filter_map(|s| serde_json::from_str(&s).ok())
                    .collect()
            })
            .unwrap_or_default()
    }

    pub fn unsummarized_turn_count(&self) -> i64 {
        self.db()
            .query_row(
                "SELECT COUNT(DISTINCT turn_id) FROM messages WHERE summarized = 0",
                [],
                |r| r.get(0),
            )
            .unwrap_or(0)
    }

    /// 应并入摘要的最老轮次 (turn_ids, msgs)，保留最近 keep_recent 轮不动。
    pub fn turns_to_summarize(&self, keep_recent: i64) -> (Vec<i64>, Vec<Value>) {
        let conn = self.db();
        let mut stmt = match conn.prepare(
            "SELECT DISTINCT turn_id FROM messages WHERE summarized = 0 ORDER BY turn_id",
        ) {
            Ok(s) => s,
            Err(_) => return (Vec::new(), Vec::new()),
        };
        let turn_ids: Vec<i64> = stmt
            .query_map([], |r| r.get(0))
            .map(|rows| rows.flatten().collect())
            .unwrap_or_default();
        if turn_ids.len() as i64 <= keep_recent {
            return (Vec::new(), Vec::new());
        }
        let turn_ids = turn_ids[..turn_ids.len() - keep_recent as usize].to_vec();
        drop(stmt); // stmt 借用 conn，先放
        drop(conn); // 释放锁后再调 messages_of_turns（std Mutex 不可重入）
        (turn_ids.clone(), self.messages_of_turns(&turn_ids))
    }

    fn messages_of_turns(&self, turn_ids: &[i64]) -> Vec<Value> {
        let placeholders = turn_ids.iter().map(|_| "?").collect::<Vec<_>>().join(",");
        let sql = format!(
            "SELECT msg_json FROM messages WHERE summarized = 0 AND turn_id IN ({placeholders}) ORDER BY id"
        );
        let conn = self.db();
        let mut stmt = match conn.prepare(&sql) {
            Ok(s) => s,
            Err(_) => return Vec::new(),
        };
        let params: Vec<&dyn rusqlite::ToSql> =
            turn_ids.iter().map(|t| t as &dyn rusqlite::ToSql).collect();
        stmt.query_map(params.as_slice(), |r| r.get::<_, String>(0))
            .map(|rows| {
                rows.flatten()
                    .filter_map(|s| serde_json::from_str(&s).ok())
                    .collect()
            })
            .unwrap_or_default()
    }

    pub fn mark_summarized(&self, turn_ids: &[i64]) -> rusqlite::Result<()> {
        let placeholders = turn_ids.iter().map(|_| "?").collect::<Vec<_>>().join(",");
        let sql = format!("UPDATE messages SET summarized = 1 WHERE turn_id IN ({placeholders})");
        let params: Vec<&dyn rusqlite::ToSql> =
            turn_ids.iter().map(|t| t as &dyn rusqlite::ToSql).collect();
        self.db().execute(&sql, params.as_slice())?;
        Ok(())
    }

    pub fn get_summary(&self) -> Option<String> {
        self.db()
            .query_row("SELECT content FROM summaries WHERE id = 1", [], |r| r.get(0))
            .ok()
    }

    pub fn set_summary(&self, content: &str) -> rusqlite::Result<()> {
        self.db().execute(
            "INSERT OR REPLACE INTO summaries (id, content, updated_at) VALUES (1, ?, ?)",
            params![content, now()],
        )?;
        Ok(())
    }

    // ---- 事实型长期记忆（facts）----

    /// 返回 [(id, content), ...]，按写入顺序。
    pub fn get_facts(&self) -> Vec<(i64, String)> {
        let conn = self.db();
        let mut stmt = match conn.prepare("SELECT id, content FROM facts ORDER BY id") {
            Ok(s) => s,
            Err(_) => return Vec::new(),
        };
        stmt.query_map([], |r| Ok((r.get(0)?, r.get(1)?)))
            .map(|rows| rows.flatten().collect())
            .unwrap_or_default()
    }

    pub fn add_fact(&self, content: &str) -> rusqlite::Result<()> {
        self.db().execute(
            "INSERT INTO facts (content, created_at, updated_at) VALUES (?, ?, ?)",
            params![content, now(), now()],
        )?;
        Ok(())
    }

    pub fn update_fact(&self, fact_id: i64, content: &str) -> rusqlite::Result<()> {
        self.db().execute(
            "UPDATE facts SET content = ?, updated_at = ? WHERE id = ?",
            params![content, now(), fact_id],
        )?;
        Ok(())
    }

    pub fn delete_fact(&self, fact_id: i64) -> rusqlite::Result<()> {
        self.db()
            .execute("DELETE FROM facts WHERE id = ?", params![fact_id])?;
        Ok(())
    }

    /// 整体替换 facts 表（超上限时的 LLM 合并压缩）。
    pub fn replace_facts(&self, contents: &[String]) -> rusqlite::Result<()> {
        let conn = self.db();
        conn.execute("DELETE FROM facts", [])?;
        let mut stmt = conn.prepare(
            "INSERT INTO facts (content, created_at, updated_at) VALUES (?, ?, ?)",
        )?;
        for c in contents {
            stmt.execute(params![c, now(), now()])?;
        }
        Ok(())
    }

    // ---- 抽取进度记录（meta）----

    pub fn get_meta(&self, key: &str, default: &str) -> String {
        self.db()
            .query_row("SELECT value FROM meta WHERE key = ?", params![key], |r| {
                r.get(0)
            })
            .unwrap_or_else(|_| default.to_string())
    }

    pub fn set_meta(&self, key: &str, value: &str) -> rusqlite::Result<()> {
        self.db().execute(
            "INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)",
            params![key, value],
        )?;
        Ok(())
    }

    /// turn_id 之后最近 limit 轮的 (turn_ids, msgs)，用于批量事实抽取。
    pub fn get_turns_since(&self, turn_id: i64, limit: i64) -> (Vec<i64>, Vec<Value>) {
        let conn = self.db();
        let mut stmt = match conn.prepare(
            "SELECT DISTINCT turn_id FROM messages WHERE turn_id > ? ORDER BY turn_id DESC LIMIT ?",
        ) {
            Ok(s) => s,
            Err(_) => return (Vec::new(), Vec::new()),
        };
        let mut turn_ids: Vec<i64> = stmt
            .query_map(params![turn_id, limit], |r| r.get(0))
            .map(|rows| rows.flatten().collect())
            .unwrap_or_default();
        turn_ids.sort_unstable();
        if turn_ids.is_empty() {
            return (Vec::new(), Vec::new());
        }
        // get_turns_since 不限 summarized（含全部轮次），直接按 id 取
        let placeholders = turn_ids.iter().map(|_| "?").collect::<Vec<_>>().join(",");
        let sql = format!(
            "SELECT msg_json FROM messages WHERE turn_id IN ({placeholders}) ORDER BY id"
        );
        let mut stmt = match conn.prepare(&sql) {
            Ok(s) => s,
            Err(_) => return (turn_ids, Vec::new()),
        };
        let params: Vec<&dyn rusqlite::ToSql> =
            turn_ids.iter().map(|t| t as &dyn rusqlite::ToSql).collect();
        let msgs = stmt
            .query_map(params.as_slice(), |r| r.get::<_, String>(0))
            .map(|rows| {
                rows.flatten()
                    .filter_map(|s| serde_json::from_str(&s).ok())
                    .collect()
            })
            .unwrap_or_default();
        (turn_ids, msgs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn temp_db() -> std::path::PathBuf {
        std::env::temp_dir().join(format!(
            "df-mem-test-{}-{}.db",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ))
    }

    #[test]
    fn sanitize_replaces_base64_image() {
        let msg = json!({"role": "user", "content": [
            {"type": "text", "text": "看"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
        ]});
        let clean = sanitize_message(&msg);
        assert_eq!(clean["content"][1]["image_url"]["url"], "[image omitted]");
        assert_eq!(clean["content"][0]["text"], "看");
    }

    #[test]
    fn render_mixed_messages() {
        let msgs = vec![
            json!({"role": "user", "content": "你好"}),
            json!({"role": "assistant", "content": "你好呀"}),
            json!({"role": "tool", "name": "look_at_screen", "content": "已查看"}),
            json!({"role": "user", "content": [
                {"type": "text", "text": "看到了啥"},
                {"type": "image_url", "image_url": {"url": "..."}},
            ]}),
        ];
        let text = render_messages(&msgs);
        assert_eq!(
            text,
            "用户: 你好\n糯糯: 你好呀\n[工具 look_at_screen] 已查看\n用户: 看到了啥 [图片]"
        );
    }

    #[test]
    fn store_roundtrip_and_compress_flow() {
        let path = temp_db();
        let store = MemoryStore::new(&path).unwrap();
        // 12 轮对话，每轮 user + assistant
        for t in 1..=12 {
            store
                .add_message(t, &json!({"role": "user", "content": format!("消息{t}")}))
                .unwrap();
            store
                .add_message(t, &json!({"role": "assistant", "content": format!("回复{t}")}))
                .unwrap();
        }
        assert_eq!(store.next_turn_id(), 13);
        assert_eq!(store.load_unsummarized().len(), 24);
        assert_eq!(store.unsummarized_turn_count(), 12);

        // 保留最近 10 轮 → 最老 2 轮并入摘要
        let (turn_ids, msgs) = store.turns_to_summarize(KEEP_RECENT_TURNS);
        assert_eq!(turn_ids, vec![1, 2]);
        assert_eq!(msgs.len(), 4);
        store.mark_summarized(&turn_ids).unwrap();
        store.set_summary("早期对话摘要").unwrap();
        assert_eq!(store.get_summary().as_deref(), Some("早期对话摘要"));
        assert_eq!(store.unsummarized_turn_count(), 10);
        assert_eq!(store.load_unsummarized()[0]["content"], "消息3");

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn facts_and_meta() {
        let path = temp_db();
        let store = MemoryStore::new(&path).unwrap();
        store.add_fact("用户是电子科技大学的学生").unwrap();
        store.add_fact("用户喜欢熬夜").unwrap();
        let facts = store.get_facts();
        assert_eq!(facts.len(), 2);
        store.update_fact(facts[1].0, "用户早睡早起").unwrap();
        store.delete_fact(facts[0].0).unwrap();
        let facts = store.get_facts();
        assert_eq!(facts.len(), 1);
        assert_eq!(facts[0].1, "用户早睡早起");

        store.replace_facts(&["甲".into(), "乙".into()]).unwrap();
        assert_eq!(store.get_facts().len(), 2);

        assert_eq!(store.get_meta("k", "0"), "0");
        store.set_meta("k", "42").unwrap();
        assert_eq!(store.get_meta("k", "0"), "42");

        // get_turns_since
        for t in 1..=3 {
            store
                .add_message(t, &json!({"role": "user", "content": format!("轮{t}")}))
                .unwrap();
        }
        let (ids, msgs) = store.get_turns_since(1, 20);
        assert_eq!(ids, vec![2, 3]);
        assert_eq!(msgs.len(), 2);

        let _ = std::fs::remove_file(&path);
    }
}
