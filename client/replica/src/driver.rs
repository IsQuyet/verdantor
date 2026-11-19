use std::time::Instant;

use bevy_app::{App, Update};
use bevy_ecs::{
    prelude::ResMut,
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

/// 将连接及其收发系统接入现有客户端 App，采用系统由应用按当前交互能力装配。
///
/// # Errors
///
/// 已有连接时拒绝，不覆盖确认状态或重复登记收发系统。
pub fn install_client(app: &mut App, session: ClientSession) -> Result<(), ClientError> {
    if app.world().contains_resource::<ClientSession>() {
        return Err(ClientError::AlreadyInstalled);
    }
    app.insert_resource(session);
    app.configure_sets(
        Update,
        (ClientSet::Receive, ClientSet::Adopt, ClientSet::Send).chain(),
    );
    app.add_systems(Update, receive.in_set(ClientSet::Receive));
    app.add_systems(Update, send.in_set(ClientSet::Send));
    Ok(())
}

fn receive(mut session: ResMut<'_, ClientSession>) {
    session.receive(Instant::now());
}

fn send(mut session: ResMut<'_, ClientSession>) {
    session.send();
}
