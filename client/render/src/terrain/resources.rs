use std::sync::{Arc, Weak};

use bevy_asset::Assets;
use bevy_ecs::prelude::Resource;
use bevy_image::Image;
use bevy_render::storage::ShaderBuffer;
use content::CompiledContent;

use crate::scene::release::GpuReleases;

use super::{
    ContentGpuAssets, ContentGpuLimits, ContentGpuPlan, ShadingMode, TerrainError, TerrainLayout,
};

/// 有界共享 GPU 内容所有者，冻结来源相同的显示结果复用同一组图像与描述表。
///
/// 场景的有效与退役资产组共同持有 `Arc`。只有没有任何组引用的版本才能释放。
/// 总容量暂时不足时至多保留一个受检 CPU 计划，不逐帧重新生成完整像素。
#[derive(Resource)]
pub struct TerrainResources {
    limits: ContentGpuLimits,
    layouts: Vec<Weak<TerrainLayout>>,
    contents: Vec<Arc<ContentGpuAssets>>,
    pending: Option<ContentGpuPlan>,
    gpu_releases: GpuReleases,
}

impl TerrainResources {
    /// 建立一个具有明确设备能力与总共享预算的资源所有者。
    #[must_use]
    pub fn new(limits: ContentGpuLimits) -> Self {
        Self {
            limits,
            layouts: Vec::new(),
            contents: Vec::new(),
            pending: None,
            gpu_releases: GpuReleases::default(),
        }
    }

    pub(crate) const fn gpu_releases(&self) -> &GpuReleases {
        &self.gpu_releases
    }

    /// 已注册共享内容的逻辑字节，不对每个 Chunk 重复计费。
    #[must_use]
    pub fn asset_bytes(&self) -> usize {
        self.contents
            .iter()
            .map(|assets| assets.asset_bytes())
            .sum()
    }

    /// 已注册且尚未回收的内容版本数。
    #[must_use]
    pub fn content_count(&self) -> usize {
        self.contents.len()
    }

    pub(crate) fn retain_pending(
        &mut self,
        keep: impl FnOnce(&Arc<CompiledContent>, ShadingMode) -> bool,
    ) {
        if self
            .pending
            .as_ref()
            .is_some_and(|plan| !keep(plan.content(), plan.layout().mode()))
        {
            self.pending = None;
        }
    }

    /// 为冻结内容和着色模式取得共享布局，缓存只弱持有布局以避免固定内容版本。
    pub(crate) fn layout_for(
        &mut self,
        content: &Arc<CompiledContent>,
        mode: ShadingMode,
    ) -> Result<Arc<TerrainLayout>, TerrainError> {
        self.layouts.retain(|layout| layout.strong_count() > 0);
        if let Some(layout) = self
            .layouts
            .iter()
            .filter_map(Weak::upgrade)
            .find(|layout| layout.matches(content, mode))
        {
            return Ok(layout);
        }
        let layout = Arc::new(TerrainLayout::new(Arc::clone(content), mode)?);
        self.layouts.push(Arc::downgrade(&layout));
        Ok(layout)
    }

    pub(crate) fn check_mesh_buffer(&self, bytes: usize) -> Result<(), TerrainError> {
        self.limits.check_buffer(bytes)
    }

    pub(crate) fn ensure_layout(
        &mut self,
        layout: &Arc<TerrainLayout>,
        images: &mut Assets<Image>,
        buffers: &mut Assets<ShaderBuffer>,
    ) -> Result<Option<Arc<ContentGpuAssets>>, TerrainError> {
        if let Some(existing) = self
            .contents
            .iter()
            .find(|assets| Arc::ptr_eq(assets.layout(), layout))
        {
            return Ok(Some(Arc::clone(existing)));
        }
        if !self.pending.as_ref().is_some_and(|plan| {
            plan.matches(layout.content(), layout.mode()) && Arc::ptr_eq(plan.layout(), layout)
        }) {
            self.pending = Some(ContentGpuAssets::plan_for_layout(
                Arc::clone(layout),
                &self.limits,
            )?);
        }
        self.collect_unused(images, buffers);
        let Some(plan) = self.pending.as_ref() else {
            return Ok(None);
        };
        let fits = self.contents.len() < self.limits.contents.get()
            && plan.asset_bytes() <= self.limits.asset_bytes.get() - self.asset_bytes();
        if !fits {
            return Ok(None);
        }
        let Some(plan) = self.pending.take() else {
            return Ok(None);
        };
        let assets = Arc::new(plan.install(images, buffers));
        self.contents.push(Arc::clone(&assets));
        Ok(Some(assets))
    }

    pub(crate) fn collect_unused(
        &mut self,
        images: &mut Assets<Image>,
        buffers: &mut Assets<ShaderBuffer>,
    ) {
        self.contents.retain(|assets| {
            if Arc::strong_count(assets) == 1 {
                self.gpu_releases.record(assets.remove(images, buffers));
                false
            } else {
                true
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;

    use bevy_render::render_resource::WgpuLimits;
    use content::{PackSource, compile};

    use super::*;

    fn content() -> Arc<CompiledContent> {
        let source = PackSource::parse(
            r#"{"format_version":4,"id":"test","dependencies":[]}"#,
            r#"[{"operation":"define","id":"test:rock","definition":{"kind":"natural"}}]"#,
        )
        .unwrap();
        Arc::new(compile(&[source]).unwrap())
    }

    // 同一冻结来源复用共享资源而旧版本被组引用时不覆盖它。
    #[test]
    fn shared_resources_reuse_frozen_sources_and_wait_for_referenced_versions() {
        let source = content();
        let other = content();
        assert_eq!(source.id(), other.id());
        let limits = ContentGpuLimits::new(
            NonZeroUsize::new(100_000).unwrap(),
            NonZeroUsize::MIN,
            &WgpuLimits::default(),
        )
        .unwrap();
        let mut resources = TerrainResources::new(limits);
        let mut images = Assets::<Image>::default();
        let mut buffers = Assets::<ShaderBuffer>::default();
        let layout = resources
            .layout_for(&source, ShadingMode::Geometry)
            .unwrap();
        let old = resources
            .ensure_layout(&layout, &mut images, &mut buffers)
            .unwrap()
            .unwrap();
        let shared_layout = resources
            .layout_for(&source, ShadingMode::Geometry)
            .unwrap();
        assert!(Arc::ptr_eq(&layout, &shared_layout));
        let content_layout = resources.layout_for(&source, ShadingMode::Content).unwrap();
        assert!(!Arc::ptr_eq(&layout, &content_layout));
        drop(content_layout);
        let again = resources
            .ensure_layout(&shared_layout, &mut images, &mut buffers)
            .unwrap()
            .unwrap();
        assert!(Arc::ptr_eq(old.layout(), &layout));
        assert!(Arc::ptr_eq(&old, &again));
        assert_eq!(
            (images.len(), buffers.len(), resources.content_count()),
            (1, 3, 1)
        );
        let old_image = old.image.clone();
        let other_layout = resources.layout_for(&other, ShadingMode::Geometry).unwrap();
        assert!(
            resources
                .ensure_layout(&other_layout, &mut images, &mut buffers)
                .unwrap()
                .is_none()
        );
        assert!(Arc::ptr_eq(
            resources.pending.as_ref().unwrap().layout(),
            &other_layout
        ));
        assert!(Arc::ptr_eq(old.content(), &source));
        drop(old);
        drop(again);
        let current = resources
            .ensure_layout(&other_layout, &mut images, &mut buffers)
            .unwrap()
            .unwrap();
        assert!(Arc::ptr_eq(current.content(), &other));
        assert!(images.get(&old_image).is_none());
        assert_eq!(
            (images.len(), buffers.len(), resources.content_count()),
            (1, 3, 1)
        );
        assert!(resources.pending.is_none());
        drop(current);
        resources.collect_unused(&mut images, &mut buffers);
        assert_eq!(
            (images.len(), buffers.len(), resources.asset_bytes()),
            (0, 0, 0)
        );
    }

    // 弱布局缓存不延长内容版本寿命，并在下次查找时清除失效项。
    #[test]
    fn layout_cache_releases_unused_content_versions() {
        let limits = ContentGpuLimits::new(
            NonZeroUsize::new(100_000).unwrap(),
            NonZeroUsize::MIN,
            &WgpuLimits::default(),
        )
        .unwrap();
        let mut resources = TerrainResources::new(limits);
        let source = content();
        let source_weak = Arc::downgrade(&source);
        let layout = resources
            .layout_for(&source, ShadingMode::Geometry)
            .unwrap();
        drop(layout);
        drop(source);
        assert!(source_weak.upgrade().is_none());
        assert_eq!(resources.layouts.len(), 1);
        assert_eq!(resources.layouts[0].strong_count(), 0);

        let next = content();
        let next_layout = resources.layout_for(&next, ShadingMode::Geometry).unwrap();
        assert_eq!(resources.layouts.len(), 1);
        assert!(Arc::ptr_eq(next_layout.content(), &next));
    }
}
