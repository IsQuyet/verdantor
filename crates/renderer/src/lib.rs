//! Verdantor 独立 3D 渲染层：相机与渲染缩放、昼夜光照、统一材质 PBR 着色器、贴图数组、3D 环形光照体、流式网格同步与底层帧/GPU 计时原语。
//!
//! 本 crate 严格保持单向依赖（仅依赖 `voxel` / `mesher` / `world` / `bevy` / `image`），
//! 零引用 `client` 的菜单、设置、背包、编辑与自动冻结诊断逻辑。

pub mod arena;
pub mod arena_render;
pub mod camera;
pub mod config;
pub mod core_pack;
pub mod day_night;
pub mod light_volume;
pub mod material;
pub mod mesh_pack;
pub mod pbr_atlas;
pub mod telemetry;
pub mod world_sync;
