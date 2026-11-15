//! Verdantor 正式客户端入口，集成服务端通过连接供给世界事实。

mod application;
mod camera;
mod config;
mod runtime;
mod startup;

#[cfg(test)]
mod tests;

use std::{error::Error, process::ExitCode};

fn main() -> ExitCode {
    match launch() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("Verdantor 启动或运行失败：{error}");
            ExitCode::FAILURE
        }
    }
}

fn launch() -> Result<(), Box<dyn Error>> {
    let Some(options) = config::Options::parse(std::env::args_os().skip(1))? else {
        println!(
            "Verdantor\n\
             用法：verdantor [--pack <内容包目录>]... [--mesher <{}>] [--smoke-frames <正整数>]\n\
             默认内容包：content/verdantor.base，默认提取器：{:?}\n\
             切换提取器：{}。\n\
             冒烟：出现非空场景后计帧，完成本窗口 GPU 回读检查后退出，不保存截图。\n\
             操作：WASD 移动，Q/E 或空格升降，Shift 加速，按住鼠标右键转向，Esc 退出。\n\
             当前使用自然曲面形状检查材质，尚未接入内容纹理、编辑、保存或角色碰撞。",
            config::mesher_names(),
            mesh::NaturalMethod::default(),
            config::mesher_keys(),
        );
        return Ok(());
    };
    application::run(&options)
}
