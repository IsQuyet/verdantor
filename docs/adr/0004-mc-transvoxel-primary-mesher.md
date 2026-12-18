# 采用 Marching Cubes + Transvoxel 作为唯一水密主构网器

旧版 `SurfaceNets + L8 裙边` 依赖在粗块边界沿 `-skirt_depth * normal` 向下挤出挂帘以掩盖 1:2 LOD 接缝裂缝（`hill_45` 等斜坡对偶缝合 `C2` 方案亦残留 `90–128` 条净开放边与最高 `0.66589` 格裂缝），会在真实地形边界留下挂帘伪影与跨尺度碰撞落差。经 [exp-a-watertight-mesher-report.md](../experiments/exp-a-watertight-mesher-report.md) 六轮独立数学与边界对抗审计验证，我们正式将 **`Marching Cubes + Transvoxel`（配 3 层稀疏剪枝过渡板条）** 晋升为引擎唯一主构网器，彻底退役 `SurfaceNets`、`L8` 裙边及实验性的 `sn_stitch`（C2）。

## Considered Options

- **继续使用 `SurfaceNets + L8 裙边（C0）`**：虽无细采样 `slab` 开销，但每个 1:2 过渡块额外产生 `256–456` 个裙边三角（`lod1_2_hills_cav` 共 `2,893` 顶点 / `5,530` 三角形，`100.2 KiB` GPU 几何估算），且仍无法形成真正水密共面拓扑。
- **转向无裙边 `SurfaceNets + 接缝缝合（C2）`**：在同等稀疏板条下 `hill_45` 残留 `90` 条净开放边（`0.66589` 格裂缝）、`cave_overhang` 残留 `128` 条净开放边、`quant_y_20_51` 残留 `92` 条净开放边，且 `lod1_2_hills_cav` 总耗时（`2,047.6 us`）和单面 scratch（`484.1 KiB`）均差于稀疏优化后的 `C1`。
- **仅保留单一 `MC + Transvoxel` 生产主线（C1）**：严格遵守单一构网主线铁律，消除双构网器共存税，并通过 `TransitionSpec`（`TransitionFaceMask`）+ 只读粗场 + 2D 覆盖域差集 + 受 `d_perp` 钳制的纯细面抬升盖帽实现真水密 1:2 接缝，同时与 `BlockMesh`、`ContactSurface` 及 `WorldCollider` 继续共享同一份 `SurfaceGeometry`。

## 实测数据与生产化收敛

以下基准引用自 [exp-a-watertight-mesher-report.md](../experiments/exp-a-watertight-mesher-report.md) 诚实 Release 对照（`SurfaceVertex = 48 B`，`gpu_est` 按 `mesh_pack` `24 B/vertex + index` 估算）：

- **L0 常规构网与内存**：自然山地 `hills_multi_mat` 端到端 `527.70 us`（较 C0 `748.30 us` 快 `29.5%`，Scratch `158.0 KiB` 降 `43.0%`）；混合建筑 `mixed_house` `973.30 us`（较 C0 `1,136.50 us` 快 `14.4%`，Scratch `534.0 KiB` 降 `18.1%`）；`cavity` `380.30 us` vs `389.90 us`。
- **1:2 LOD 过渡（`lod1_2_hills_cav` PosX 单面）**：稀疏 `TransitionSlab` 剪枝将采样点从 `23,805` 降至 `5,094`（`-78.6%`），`slab` 采样从 `656.40 us` 降至 `212.40 us`（`-67.6%`），总耗时 `1,836.90 us`（纯 `extract` 段 `606.00 us` 快于 C0 的 `620.90 us`），消除 `370` 个裙边三角后几何输出降为 `2,799` 顶点 / `5,160` 三角形（`95.8 KiB`，比 C0 低 `4.4%`）。
- **水密性与碰撞回归**：C1 在 `plane`、`hill_45`、`cave_overhang`、`quant_y_20_51`、7 粗围 1 细 Z 棱与八叉树角、双侧捏合角格 `mask = 1`、鞍点 `mask 60 vs 255`、纯细面 `mask = 56/343/341/10`、跨粗细重叠 `mask = 325`、2 面与 3 面共享棱角 3D 互穿反例、6 面 + 12 外棱全包裹（`56` 个 L0）上均达成 **0 净开放边 / 0.00000 格裂缝** 与 **0 3D 内部互穿**，并通过 `WorldCollider` 射线、Block 接触与 1:2 粗细斜坡胶囊平滑贴地行走测试。
- **单轨生产收敛与 2K 基线就绪**：生产退役 C2 后，`TransitionSlab` 从 5 层收缩为 MC+Transvoxel 所需的 3 层（`w ∈ 0..3`，界面 `w = 1`），6 面全激活 Scratch 峰值由 `627.5 KiB` 降至约 `460 KiB`（每面零堆分配）。基于 `SurfaceNets` 冻结二进制 `01f5eba` 的 `ISQ-5` 2K GPU 基线已就绪，待双盲审计通过后由维护者/协调者执行 `AB/BA` 配对实机帧率与显存回归验收。

## Consequences & Trade-offs

- **`contact_solid` 极端交界顶点膨胀**：在高频棋盘格硬块斜切自然坡的 `contact_solid` 极端场景下，MC 三角化使顶点增至 `6,101`（`+85.2%` vs C0 `3,294`）、三角形增至 `3,262`（`+45.0%` vs `2,250`）、`gpu_est` 增至 `162.1 KiB`（`+79.3%` vs `90.4 KiB`）、耗时 `1,026.00 us` vs `842.20 us`；真实混合建筑 `mixed_house` 仅增加 `+5.6%` 顶点数（`3,140` vs `2,974`），后续需结合 2K 世界实机显存与主通道顶点数持续观测。
- **动态 `TransitionFaceMask` 重构网与缓存隔离**：粗块（`level > 0`）必须维护严格 2:1 平衡八叉树并依据 6 邻域细块状态计算 `TransitionSpec { faces, neighbor_faces }`；当视野移动导致 `TransitionSpec` 变化时，受影响的粗边界块需触发异步重构网，且 `MeshLruCache` 必须将规范化后的 `TransitionSpec` 纳入缓存键，防止错掩码旧网格回放产生接缝。
- **角点相位对齐与跨尺度打包精度**：本晋升分支已将 `worldgen.rs` 与 `lod_overlay.rs` 的粗采样点统一对齐至与 L0 共享角点（`sample_offset = 0`, `half_voxel = 0.5`）以消除半格偏差；此外 `crates/client/src/mesh_pack.rs` 的 16-bit 局部坐标量化在 `2x` 粗细尺度跳变处存在约 `~0.267 mm` 舍入微差，目前远低于像素级可见阈值，暂维持现有打包格式并在 2K 实测中观察。
