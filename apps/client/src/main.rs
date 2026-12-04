//! Verdantor 正式客户端入口，集成服务端通过连接供给世界事实。

mod application;
mod camera;
mod capture;
mod config;
mod connection;
mod control_config;
mod controls;
mod diagnostics;
mod edit_interaction;
mod edit_pick;
mod edit_preview;
mod edit_timing;
mod edit_tool;
mod error;
mod gpu_diagnostics;
mod input;
mod limits;
mod output;
mod persistent_close;
mod play_shell;
mod profiling;
mod recovery;
mod retirement;
mod runtime;
mod smoke;
mod startup;
mod walk;
mod world_owner;
mod world_storage;
mod world_switch;
mod world_switch_notice;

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
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    if profiling::print_contract(&args)? {
        return Ok(());
    }
    let Some(options) = config::Options::parse(args)? else {
        use player_controls::{Action, Bindings};

        let bindings = Bindings::default();
        let hint = |action| bindings.hint(action, true);
        let [attack, use_tool, menu, restart, confirm, jump] = [
            Action::Attack,
            Action::Use,
            Action::Menu,
            Action::Restart,
            Action::Confirm,
            Action::Jump,
        ]
        .map(hint);
        let movement = [
            Action::Forward,
            Action::StrafeLeft,
            Action::Backward,
            Action::StrafeRight,
        ]
        .map(hint)
        .join(" / ");
        println!(
            "Verdantor\n\
             用法：verdantor [--pack <内容包目录>]... [--content <编译产物>] [--world <存档目录>] [--walk] [--mesher <{}>] [--shading <{}>] [--smoke-frames <正整数>] [--smoke-image <输出.png>] [--smoke-scenario <stationary|fly-switch>] [--view-distance <米数>] [--diagnostics] [--diagnostics-report <输出.json>] [--debug-ui]\n\
             --profiling-contract 独立导出当前产物的剖析工具合同 JSON，不启动宿主或窗口。\n\
             --pack 与 --content 互斥，未指定时读取 content/verdantor.base。\n\
             --world 指定本地世界存档目录，未存在时自动创建 world.store，重开同目录恢复已保存修改；未指定时启动临时内存世界。\n\
             默认显示模式：{:?}，默认着色：{:?}。\n\
             geometry 着色仅检查形状，content 着色读取冻结内容材料。\n\
             冒烟：完整范围追平后计连续帧，再做本窗口 GPU 回读检查并退出，默认不保存截图。\n\
             --smoke-image 需要 --smoke-frames，检查通过后新建指定 PNG，再成功退出，不覆盖已有文件或创建父目录。\n\
             --smoke-scenario 需要 --smoke-frames，默认 stationary。fly-switch 在三种模式各按固定步飞行 96m，追平后切换，最后返回初始模式。\n\
             --view-distance 接受大于 0 且不超过 {} 的有限米数，向上覆盖整块，默认 {}m，不裁成球形。\n\
             --diagnostics 输出有界 CPU 墙钟窗口、提交逻辑字节、逻辑内存与 Bevy 命名渲染段 CPU/GPU 原始样本，缺失项为 N/A，不代表整帧 GPU 时间或 GPU 上传耗时，也不代表物理显存。\n\
             --diagnostics-report 正常退出时新建有界快照 JSON，CPU/GPU 分别保留最近 {} 帧，低频库存与流水线只保留最新观测，不是完整会话轨迹。关闭工作区仍采集，不覆盖文件或创建父目录，写入失败会使运行以错误结束。\n\
             --debug-ui 启动时打开可停靠开发工作区，默认关闭，F3 切换。Esc 先交给弹层或键盘焦点，再关闭工作区，最后退出游戏。Panels 菜单重开标签，Workspace 菜单重置布局。\n\
             调试工作区需要 devtools feature，默认构建已启用。冒烟模式不安装工作区，不能同时使用 --debug-ui，避免 UI 像素干扰网格回读验收。\n\
             冒烟每阶段最多等待 120s，该终止边界不是性能目标，也不代表长期稳定。冒烟期间禁用手动相机与模式输入，Esc 仍可退出。\n\
             默认操作：点击游戏画面接管鼠标，{movement} 移动，移动鼠标转向。{attack}攻击，{use_tool}使用；{menu} 打开游戏菜单。\n\
             默认以自由飞行开始，游戏菜单可切换行走与飞行。--walk 选择以行走开始，{jump} 跳跃；可与 --world 同用，不能与 --smoke-frames 同用。\n\
             {restart} 重开世界，{confirm} 确认，{menu} 取消。\n\
             当前支持单格及平滑地形工具与本地世界存档。",
            config::mesher_names(),
            config::shading_names(),
            terrain_display::NaturalView::default(),
            render::ShadingMode::default(),
            config::MAX_VIEW_METERS,
            config::ViewDistance::default().meters(),
            devtools::FRAME_HISTORY,
        );
        return Ok(());
    };
    application::run(&options)
}
