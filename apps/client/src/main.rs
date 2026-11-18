//! Verdantor 正式客户端入口，集成服务端通过连接供给世界事实。

mod application;
mod camera;
mod capture;
mod config;
mod diagnostics;
mod gpu_diagnostics;
mod runtime;
mod smoke;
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
             用法：verdantor [--pack <内容包目录>]... [--content <编译产物>] [--mesher <{}>] [--shading <{}>] [--smoke-frames <正整数>] [--smoke-image <输出.png>] [--smoke-scenario <stationary|fly-switch>] [--view-distance <米数>] [--diagnostics]\n\
             --pack 与 --content 互斥，未指定时读取 content/verdantor.base。\n\
             默认显示模式：{:?}，默认着色：{:?}。\n\
             切换显示模式：{}。geometry 着色仅检查形状，content 着色读取冻结内容材料。\n\
             冒烟：完整范围追平后计连续帧，再做本窗口 GPU 回读检查并退出，默认不保存截图。\n\
             --smoke-image 需要 --smoke-frames，检查通过后新建指定 PNG，再成功退出，不覆盖已有文件或创建父目录。\n\
             --smoke-scenario 需要 --smoke-frames，默认 stationary。fly-switch 在三种模式各按固定步飞行 96m，追平后切换，最后返回初始模式。\n\
             --view-distance 接受大于 0 且不超过 {} 的有限米数，向上覆盖整块，默认 {}m，不裁成球形。\n\
             --diagnostics 输出有界 CPU 墙钟窗口、提交逻辑字节、逻辑内存与 Bevy 命名渲染段 CPU/GPU 原始样本，缺失项为 N/A，不代表整帧 GPU 时间或 GPU 上传耗时，也不代表物理显存。\n\
             冒烟每阶段最多等待 120s，该终止边界不是性能目标，也不代表长期稳定。冒烟期间禁用手动相机与模式输入，Esc 仍可退出。\n\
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
