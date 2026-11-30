//! 从真实自然三角面减去编译硬实体闭盒并集，不生成封口或改变自然密度。

mod clip;
mod extract;
mod scratch;

#[cfg(test)]
mod tests;

pub use extract::contact_surface;
pub(crate) use extract::contact_surface_with_faces;
pub use scratch::ContactScratch;
