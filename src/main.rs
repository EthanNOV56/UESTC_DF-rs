mod brain;
mod listen;
mod memory;
mod ui;
mod vision;

fn main() -> eframe::Result<()> {
    // M1 验证入口：cargo run -- --listen 直接跑听觉，终端打印转写
    if std::env::args().any(|a| a == "--listen") {
        listen::run_console();
        return Ok(());
    }
    // M2 验证入口：--judge "…" 只跑 should_reply；--chat "…" 跑单轮对话
    let args: Vec<String> = std::env::args().collect();
    if let Some(pos) = args.iter().position(|a| a == "--judge" || a == "--chat") {
        let judge = args[pos] == "--judge";
        let text = args.get(pos + 1).cloned().unwrap_or_default();
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async {
            let mut brain = match brain::Brain::new() {
                Ok(b) => b,
                Err(e) => {
                    eprintln!("初始化失败：{e}");
                    eprintln!("提示：请确认运行目录里有 config.toml，并填好 API_KEY 和 BASE_URL");
                    return;
                }
            };
            if judge {
                println!("should_reply({text:?}) = {}", brain.should_reply(&text).await);
            } else {
                match brain.chat_user(&text).await {
                    Ok(msg) => {
                        println!("{}", msg["content"].as_str().unwrap_or(""));
                        // 与 ui.do_response 一致：回复后做记忆压缩与事实抽取
                        brain.maybe_compress().await;
                        brain.maybe_extract_facts().await;
                    }
                    Err(e) => eprintln!("请求失败：{e}"),
                }
            }
        });
        return Ok(());
    }
    // M3a 验证入口：--shot <path.png> 抓一帧屏幕存 PNG
    if let Some(pos) = args.iter().position(|a| a == "--shot") {
        let path = args.get(pos + 1).cloned().unwrap_or_else(|| "/tmp/df-shot.png".into());
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(vision::run_console_shot(std::path::Path::new(&path)));
        return Ok(());
    }
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .expect("tokio 运行时创建失败");
    ui::run(rt)
}
