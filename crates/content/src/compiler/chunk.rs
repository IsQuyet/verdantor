use std::sync::Arc;

use voxel::{ChunkData, ChunkIndex};

use crate::ContentRuleError;

use super::CompiledContent;

/// 不可分地交接载荷与解释它的不可变内容快照。
#[derive(Debug, Clone)]
pub struct ContentChunk {
    content: Arc<CompiledContent>,
    data: ChunkData,
}
impl ContentChunk {
    /// 用明确快照校验并绑定 Chunk，不使用当前全局注册表重新解释编号。
    ///
    /// # Errors
    ///
    /// 任一采样不符合编号与共存规则时返回位置与原因。
    pub fn new(
        content: Arc<CompiledContent>,
        data: ChunkData,
    ) -> Result<Self, (ChunkIndex, ContentRuleError)> {
        #[cfg(feature = "profiling")]
        let span = tracing::info_span!(target: "verdantor::profiling", "content.chunk.validate", content_id = ?content.id());
        #[cfg(feature = "profiling")]
        let _entered = span.enter();

        let validation = data.validate_content(content.as_ref());
        #[cfg(feature = "profiling")]
        if validation.is_ok() {
            tracing::info!(target: "verdantor::profiling", outcome = "success", "content.chunk.validate.result");
        } else {
            tracing::info!(target: "verdantor::profiling", outcome = "failure", "content.chunk.validate.result");
        }
        validation?;
        Ok(Self { content, data })
    }

    /// 绑定的解释上下文。
    #[must_use]
    pub const fn content(&self) -> &Arc<CompiledContent> {
        &self.content
    }

    /// 在绑定快照中解释的三列载荷。
    #[must_use]
    pub const fn data(&self) -> &ChunkData {
        &self.data
    }
}

#[cfg(all(test, feature = "profiling"))]
mod tests {
    use std::sync::{Arc, Mutex};

    use super::*;
    use crate::{PackSource, compile};
    use tracing_subscriber::{layer::Context, prelude::*, registry::LookupSpan};
    use voxel::{BlockId, VoxelSample};

    #[derive(Clone)]
    struct ValidationRecords {
        spans: Arc<Mutex<Vec<&'static str>>>,
        outcomes: Arc<Mutex<Vec<String>>>,
    }

    #[derive(Default)]
    struct EventFields {
        message: Option<String>,
        outcome: Option<String>,
    }

    impl tracing::field::Visit for EventFields {
        fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
            let value = format!("{value:?}");
            match field.name() {
                "message" => self.message = Some(value.trim_matches('"').to_owned()),
                "outcome" => self.outcome = Some(value.trim_matches('"').to_owned()),
                _ => {}
            }
        }
    }

    impl<S> tracing_subscriber::Layer<S> for ValidationRecords
    where
        S: tracing::Subscriber + for<'span> LookupSpan<'span>,
    {
        fn on_enter(&self, id: &tracing::span::Id, context: Context<'_, S>) {
            let name = context.span(id).expect("进入中的 span 存在").name();
            self.spans.lock().unwrap().push(name);
        }

        fn on_event(&self, event: &tracing::Event<'_>, _context: Context<'_, S>) {
            if event.metadata().target() != "verdantor::profiling" {
                return;
            }
            let mut fields = EventFields::default();
            event.record(&mut fields);
            if fields.message.as_deref() == Some("content.chunk.validate.result")
                && let Some(outcome) = fields.outcome
            {
                self.outcomes.lock().unwrap().push(outcome);
            }
        }
    }

    // 内容 Chunk 成功绑定与校验失败均经过同一校验阶段，并保留原错误。
    #[test]
    fn content_chunk_validation_spans_success_and_failure() {
        let source = PackSource::parse(
            include_str!("../../../../content/verdantor.base/manifest.json"),
            include_str!("../../../../content/verdantor.base/definitions.json"),
        )
        .unwrap();
        let content = Arc::new(compile(&[source]).unwrap());
        let spans = Arc::new(Mutex::new(Vec::new()));
        let outcomes = Arc::new(Mutex::new(Vec::new()));
        let subscriber = tracing_subscriber::registry().with(ValidationRecords {
            spans: Arc::clone(&spans),
            outcomes: Arc::clone(&outcomes),
        });

        tracing::subscriber::with_default(subscriber, || {
            assert!(
                ContentChunk::new(Arc::clone(&content), ChunkData::uniform(VoxelSample::AIR))
                    .is_ok()
            );
            let error = ContentChunk::new(
                Arc::clone(&content),
                ChunkData::uniform(VoxelSample {
                    block: BlockId(u16::MAX),
                    ..VoxelSample::AIR
                }),
            )
            .unwrap_err();
            assert_eq!(
                error,
                (
                    ChunkIndex::new(0).unwrap(),
                    ContentRuleError::UnknownBlock(BlockId(u16::MAX))
                )
            );
        });

        assert_eq!(
            spans.lock().unwrap().as_slice(),
            &["content.chunk.validate", "content.chunk.validate"]
        );
        assert_eq!(outcomes.lock().unwrap().as_slice(), &["success", "failure"]);
    }
}
