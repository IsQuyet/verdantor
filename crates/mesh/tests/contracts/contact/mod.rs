//! 真实 SN/MC 三角面与编译盒并集接触的覆盖、来源和预算验证。

#![expect(
    clippy::float_cmp,
    reason = "测试精确闭体边界、未变三角形与共享端点身份，不能用 epsilon 替代这些不变量"
)]

mod budget;
mod clipping;
mod coordinates;
mod interaction;
mod oracle;
mod scene;
mod sources;
