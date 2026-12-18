# Verdantor 垂直切片工单总表（Tickets Index）

> 本目录依据 [m9-architecture-reorg-spec.md](../specs/m9-architecture-reorg-spec.md) 按 `/to-tickets` 垂直切片（Tracer Bullet）规范拆分，共 **34 张一票一文件工单**（`01`–`23` 原主线 + `24`–`28` 基准/冻结取证正式并线：`BM-01`、`FR-01`、`BM-02`、`BM-03`、`BM-04` + `29`–`34` 已登记待排期专项：`FR-02`、`FR-03`、`BM-05`–`BM-08`），每张均控制在单个全新 Agent 会话上下文内可端到端交付。
> **开工必读**：[AGENTS.md](../../AGENTS.md)、[GLOSSARY.md](../../GLOSSARY.md)、[m9-architecture-reorg-spec.md](../specs/m9-architecture-reorg-spec.md)、[docs/adr/](../adr/) 与 [AUDIT_BACKLOG.md](./AUDIT_BACKLOG.md)（历次双审沉淀的非阻塞观察项，关联工单可按需顺手收口）。

---

## 一、执行规则与提交约定

1. **按前沿并行推进（Frontier Dispatch）与波次错峰（Wave Staging）**：
   - **硬依赖（Blocked by）**：所有硬依赖已完成的工单在逻辑上均已解锁；新增的 `24 (BM-01)` 仅硬依赖 `01`/`02`，`25 (FR-01)` 仅硬依赖 `02`，`26 (BM-02)`/`27 (BM-03)`/`28 (BM-04)` 仅硬依赖 `24 (BM-01)`（不人为追加串行硬阻塞）。
   - **波次错峰与文件避让（非硬依赖）**：`06` 合入后 `24 (BM-01)` 随 `05`/`08` 推进；`07` 与 `24/26/27` 错开修改 `bench.rs`；`25 (FR-01)` 与 `28 (BM-04)` 涉 `world_sync.rs` 埋点错开 `05`。
   - **裁决前置**：工单 `10`（着色器硬切 A/B 裁决）实测前保证 `24 (BM-01)`、`26 (BM-02)`、`27 (BM-03)` 就绪；`11`–`13` 按相应证据需要消费 `24/26/27/28`。
   - **已登记待排期专项（`deferred`，不自动派发）**：`29 (FR-02)`、`30 (FR-03)`、`31 (BM-05)`、`32 (BM-06)`、`33 (BM-07)`、`34 (BM-08)` 已正式入表并标为 `deferred`（已登记待排期），**即使前置硬依赖完成也不自动派发**，不改变现有 Wave 3–6，也不对任何既有工单新增硬阻塞；后续按决策或专项调查需要另行排期。其中 `29 (FR-02)` 的 Perfetto 导出与 `23` 复用同一入口不重复建设，`FRZ-001` 根因调查保持独立。
2. **提交约定**：**每个工单至少产生 1 个原子 Git 提交**；涉及多模块或独立关注点时，可按逻辑拆分为多个小步原子提交（每步提交前均须通过全仓门禁）。
3. **统一硬门禁**：
   - 严守 4 Crate 上限、0 `unsafe`、测试代码比 `<= 0.7:1`、唯一生产主构网路线、渲染与碰撞共享几何；
   - 全通 `cargo fmt --all --check`、`cargo clippy --workspace --all-targets -- -D warnings`、`cargo test --workspace`；
   - 涉及性能或显存的工单须附带当前 HEAD 前台 2K Borderless 实测数据。
4. **实验分支纪律（11 / 12 / 13）**：架构实验分支须产出可复现的实测裁决报告，胜出后再单轨合入主干并补记对应 ADR，绝不在主干长期并存两套实现。

---

## 二、依赖有向无环图（DAG）

```mermaid
flowchart LR
    T01["01 诚实基准"]
    T02["02 现代观测底座"]
    T03["03 无锁选档与坏档可见"]
    T04["04 两段式保存退出"]
    T05["05 精准释放与流式清扫"]
    T06["06 设置收口与渲染解耦"]
    T07["07 命中直传与材质纠偏"]
    T08["08 局部碰撞就绪与拆L2"]

    T09["09 redb ACID持久化"]
    T10["10 着色器硬切A/B裁决"]
    T11["11 实验:无裂缝主构网"]
    T12["12 实验:VDB稀疏空间"]
    T13["13 实验:统一多尺度滤波"]

    T14["14 M9.1a 0.5m遮挡掩码"]
    T15["15 M9.1b GPU近景0.5m光照"]
    T16["16 M9.1c 两级Clipmap自适应"]
    T17["17 M9.2a 流体三态编辑与CA"]
    T18["18 M9.2b 连续水岸等值面渲染"]
    T19["19 M9.2c 浮力游泳与水下氛围"]
    T20["20 M9.3a GPU Hi-Z遮挡剔除"]
    T21["21 M9.3b 物理天空与阴影过渡"]
    T22["22 M9.3c 体素AO与构网精修"]
    T23["23 M10 统一Dev面板与模块化"]
    T24["24 BM-01 同路线与有效性"]
    T25["25 FR-01 自动冻结留证"]
    T26["26 BM-02 冷热配对裁决"]
    T27["27 BM-03 GPU分Pass耗时"]
    T28["28 BM-04 高速折返流式交付"]
    T29["29 FR-02 引擎停顿时间轴 (deferred)"]
    T30["30 FR-03 Windows专项 (deferred)"]
    T31["31 BM-05 编辑画面端点 (deferred)"]
    T32["32 BM-06 资源核算 (deferred)"]
    T33["33 BM-07 笔记本能效 (deferred)"]
    T34["34 BM-08 长跑耐力 (deferred)"]

    T03 --> T09
    T04 --> T09
    T01 --> T24
    T02 --> T24
    T02 --> T25
    T24 --> T26
    T24 --> T27
    T24 --> T28
    T25 --> T29
    T25 --> T30
    T24 --> T31
    T24 --> T32
    T26 --> T33
    T28 --> T34
    T32 --> T34
    T01 --> T10
    T02 --> T10
    T06 --> T10
    T24 -. 裁决前就绪 .-> T10
    T26 -. 裁决前就绪 .-> T10
    T27 -. 裁决前就绪 .-> T10
    T01 --> T11
    T02 --> T11
    T01 --> T12
    T02 --> T12
    T08 --> T12
    T12 --> T13

    T02 --> T14
    T12 --> T14
    T14 --> T15 --> T16

    T12 --> T17
    T11 --> T18
    T16 --> T18
    T17 --> T18
    T17 --> T19
    T18 --> T19

    T02 --> T20
    T13 --> T20
    T16 --> T21
    T11 --> T22
    T16 --> T22

    T02 --> T23
    T06 --> T23
```

---

## 三、34 张工单清单

| 编号 | 工单文件 | 阶段 / 归属 | Blocked by（硬依赖） | 状态 |
| --- | --- | --- | --- | --- |
| 01 | [01-honest-benchmark-calibration.md](./01-honest-benchmark-calibration.md) | Track 1 · 基准 | None | `done` |
| 02 | [02-three-tier-observability-base.md](./02-three-tier-observability-base.md) | Track 1 · 观测 | None | `done` |
| 03 | [03-lockfree-save-listing-and-fault-visibility.md](./03-lockfree-save-listing-and-fault-visibility.md) | Track 1 · 持久化 | None | `done` |
| 04 | [04-two-phase-save-and-title-exit.md](./04-two-phase-save-and-title-exit.md) | Track 1 · 会话 | None | `done` |
| 05 | [05-scoped-mesh-cleanup-and-streaming-debloat.md](./05-scoped-mesh-cleanup-and-streaming-debloat.md) | Track 1 · 流式 | None | `ready-for-agent` |
| 06 | [06-settings-single-authority-and-render-decoupling.md](./06-settings-single-authority-and-render-decoupling.md) | Track 1 · 设置/渲染 | None | `done` |
| 07 | [07-collision-hit-forwarding-and-material-fixes.md](./07-collision-hit-forwarding-and-material-fixes.md) | Track 1 · 交互/材质 | None | `ready-for-agent` |
| 08 | [08-local-collision-readiness-and-remove-near-l0-ring.md](./08-local-collision-readiness-and-remove-near-l0-ring.md) | Track 1 · 碰撞/LOD | None | `ready-for-agent` |
| 09 | [09-redb-acid-persistence-and-fault-chunk-isolation.md](./09-redb-acid-persistence-and-fault-chunk-isolation.md) | Track 1 · 持久化 | `03`, `04` | `ready-for-agent` |
| 10 | [10-shader-blend-and-triplanar-ab-verdict.md](./10-shader-blend-and-triplanar-ab-verdict.md) | Track 1 · 渲染实测 | `01`, `02`, `06` | `ready-for-agent` |
| 11 | [11-exp-watertight-primary-mesher.md](./11-exp-watertight-primary-mesher.md) | Track 2 · EXP-A | `01`, `02` | `ready-for-agent` |
| 12 | [12-exp-sparse-spatial-hierarchy-and-page-size.md](./12-exp-sparse-spatial-hierarchy-and-page-size.md) | Track 2 · EXP-B | `01`, `02`, `08` | `ready-for-agent` |
| 13 | [13-exp-unified-multiscale-lod-pyramid.md](./13-exp-unified-multiscale-lod-pyramid.md) | Track 2 · EXP-B | `12` | `ready-for-agent` |
| 14 | [14-m91a-half-meter-occlusion-mask-and-sky-summary.md](./14-m91a-half-meter-occlusion-mask-and-sky-summary.md) | Track 3 · M9.1a | `02`, `12` | `ready-for-agent` |
| 15 | [15-m91b-gpu-compute-near-half-meter-lighting.md](./15-m91b-gpu-compute-near-half-meter-lighting.md) | Track 3 · M9.1b | `14` | `ready-for-agent` |
| 16 | [16-m91c-two-level-light-clipmap-and-adaptive-budget.md](./16-m91c-two-level-light-clipmap-and-adaptive-budget.md) | Track 3 · M9.1c | `15` | `ready-for-agent` |
| 17 | [17-m92a-unified-fluid-editing-and-ca-simulation.md](./17-m92a-unified-fluid-editing-and-ca-simulation.md) | Track 3 · M9.2a | `12` | `ready-for-agent` |
| 18 | [18-m92b-smooth-water-surface-and-shoreline-blending.md](./18-m92b-smooth-water-surface-and-shoreline-blending.md) | Track 3 · M9.2b | `11`, `16`, `17` | `ready-for-agent` |
| 19 | [19-m92c-buoyancy-swimming-and-underwater-atmosphere.md](./19-m92c-buoyancy-swimming-and-underwater-atmosphere.md) | Track 3 · M9.2c | `17`, `18` | `ready-for-agent` |
| 20 | [20-m93a-gpu-hiz-occlusion-culling.md](./20-m93a-gpu-hiz-occlusion-culling.md) | Track 3 · M9.3a | `02`, `13` | `ready-for-agent` |
| 21 | [21-m93b-physical-sky-shadow-fade-and-handheld-shadow.md](./21-m93b-physical-sky-shadow-fade-and-handheld-shadow.md) | Track 3 · M9.3b | `16` | `ready-for-agent` |
| 22 | [22-m93c-voxel-ao-and-smooth-meshing-polish.md](./22-m93c-voxel-ao-and-smooth-meshing-polish.md) | Track 3 · M9.3c | `11`, `16` | `ready-for-agent` |
| 23 | [23-m10-dev-overlay-perfetto-load-preset-and-modules.md](./23-m10-dev-overlay-perfetto-load-preset-and-modules.md) | Track 4 · M10 | `02`, `06` | `ready-for-agent` |
| 24 | [24-bm01-valid-benchmark-run-and-fixed-route.md](./24-bm01-valid-benchmark-run-and-fixed-route.md) | Track 1 · 基准 (`BM-01`) | `01`, `02` | `ready-for-agent` |
| 25 | [25-fr01-auto-freeze-capture.md](./25-fr01-auto-freeze-capture.md) | Track 1 · 观测 (`FR-01`) | `02` | `ready-for-agent` |
| 26 | [26-bm02-paired-ab-verdict-and-thermal-calibration.md](./26-bm02-paired-ab-verdict-and-thermal-calibration.md) | Track 1 · 基准 (`BM-02`) | `24` | `ready-for-agent` |
| 27 | [27-bm03-gpu-pass-timing-attribution.md](./27-bm03-gpu-pass-timing-attribution.md) | Track 1 · 基准 (`BM-03`) | `24` | `ready-for-agent` |
| 28 | [28-bm04-streaming-delivery-turnaround-benchmark.md](./28-bm04-streaming-delivery-turnaround-benchmark.md) | Track 1 · 基准 (`BM-04`) | `24` | `ready-for-agent` |
| 29 | [29-fr02-engine-freeze-timeline.md](./29-fr02-engine-freeze-timeline.md) | 专项 · 观测 (`FR-02`) | `25` | `deferred`（已登记待排期） |
| 30 | [30-fr03-windows-wait-evidence.md](./30-fr03-windows-wait-evidence.md) | 专项 · 观测 (`FR-03`) | `25` | `deferred`（已登记待排期） |
| 31 | [31-bm05-edit-to-frame-latency.md](./31-bm05-edit-to-frame-latency.md) | 专项 · 基准 (`BM-05`) | `24` | `deferred`（已登记待排期） |
| 32 | [32-bm06-resource-accounting.md](./32-bm06-resource-accounting.md) | 专项 · 基准 (`BM-06`) | `24` | `deferred`（已登记待排期） |
| 33 | [33-bm07-power-efficiency-curve.md](./33-bm07-power-efficiency-curve.md) | 专项 · 基准 (`BM-07`) | `26` | `deferred`（已登记待排期） |
| 34 | [34-bm08-soak-and-endurance.md](./34-bm08-soak-and-endurance.md) | 专项 · 基准 (`BM-08`) | `28`, `32` | `deferred`（已登记待排期） |
