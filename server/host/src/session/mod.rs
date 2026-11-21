//! 连接生命周期、订阅交付与独立通道的有界公平仲裁。

mod delivery;
mod interest;
mod owner;
mod preparation;
mod scheduling;

#[cfg(test)]
mod tests;

pub(crate) use delivery::{Delivery, DeliveryItem};
pub(crate) use owner::Session;

#[cfg(test)]
pub(crate) use delivery::InitialMessage;
pub use owner::{ConnectionReport, ServerConnection};
