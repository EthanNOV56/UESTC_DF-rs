mod listen;
mod ui;

fn main() -> eframe::Result<()> {
    // M1 验证入口：cargo run -- --listen 直接跑听觉，终端打印转写
    if std::env::args().any(|a| a == "--listen") {
        listen::run_console();
        return Ok(());
    }
    ui::run()
}
