//! Template 盒并集边界、精确部分遮挡与冻结来源的黑盒验证。

#![expect(
    clippy::float_cmp,
    reason = "oracle 使用可精确表示的 1/8 格，面积与平面相等都是严格几何断言"
)]

mod air_proof;
mod budget;
mod fixtures;
mod gather;
mod occlusion;
mod oracle;
