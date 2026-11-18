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
             用法：verdantor [--pack <内容包目录>]... [--content <编译产物>] [--mesher <{}>] [--shading <{}>] [--smoke-frames <正整数>] [--view-distance <米数>]\n\
             --pack 与 --content 互斥，未指定时读取 content/verdantor.base。\n\
             默认显示模式：{:?}，默认着色：{:?}。\n\
             切换显示模式：{}。geometry 着色仅检查形状，content 着色读取冻结内容材料。\n\
             冒烟：出现非空场景后计帧，完成本窗口 GPU 回读检查后退出，不保存截图。\n\
             --view-distance 接受大于 0 且不超过 {} 的有限米数，向上覆盖整块，默认 {}m，不裁成球形。\n\
             操作：WASD 移动，Q/E 或空格升降，Shift 加速，按住鼠标右键转向，Esc 退出。\n\
             当前绘制不透明自然材料，尚未接入编辑、保存或角色碰撞。",
            config::mesher_names(),
            config::shading_names(),
            render::NaturalView::default(),
            render::ShadingMode::default(),
            config::mesher_keys(),
            config::MAX_VIEW_METERS,
            config::ViewDistance::default().meters(),
        );
        return Ok(());
    };
    application::run(&options)
}
