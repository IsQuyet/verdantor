use std::time::Instant;

use bevy_app::{App, Update};
use bevy_ecs::{
    prelude::{ResMut, Resource},
    schedule::{IntoScheduleConfigs, SystemSet},
};

use crate::{ClientError, ClientSession};

/// 客户端每帧明确的装配、采用与需求发送顺序。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, SystemSet)]
pub enum ClientSet {
    /// 接收有界控制与区域结果，只进入装配区。
    Receive,
    /// 应用层为完整候选准备配套交互状态并原子采用，不自动发布单条结果。
    Adopt,
    /// 按最新需求发送取消、重订阅与恢复请求，控制背压只保留有限期望事实。
    Send,
}

// 调度属于 App；会话资源可以随运行的切换而取出或接入。
#[derive(Resource)]
struct DriverInstalled;

/// 将连接接入客户端 App。首次调用安装收发系统，采用系统由应用装配。
///
/// 应用可以在调度边界移除旧 [`ClientSession`]，清理后再接入新会话。
/// 会话缺席的帧跳过收发；重新接入沿用已有系统及每帧工作预算。
///
/// # Errors
///
/// 已有会话时返回 [`ClientError::AlreadyInstalled`]，保留其确认状态。
pub fn install_client(app: &mut App, session: ClientSession) -> Result<(), ClientError> {
    if app.world().contains_resource::<ClientSession>() {
        return Err(ClientError::AlreadyInstalled);
    }
    if !app.world().contains_resource::<DriverInstalled>() {
        app.configure_sets(
            Update,
            (ClientSet::Receive, ClientSet::Adopt, ClientSet::Send).chain(),
        );
        app.add_systems(Update, receive.in_set(ClientSet::Receive));
        app.add_systems(Update, send.in_set(ClientSet::Send));
        app.insert_resource(DriverInstalled);
    }
    app.insert_resource(session);
    Ok(())
}

fn receive(session: Option<ResMut<'_, ClientSession>>) {
    if let Some(mut session) = session {
        session.receive(Instant::now());
    }
}

fn send(session: Option<ResMut<'_, ClientSession>>) {
    if let Some(mut session) = session {
        session.send();
    }
}
