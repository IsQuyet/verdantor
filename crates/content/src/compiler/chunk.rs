use std::sync::Arc;

use voxel::{ChunkData, ChunkIndex};

use crate::ContentRuleError;

use super::{CompiledContent, ContentId};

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

    /// 复用已检查的三列载荷，解释上下文由接收方另外持有。
    #[must_use]
    pub fn verified_payload(&self) -> VerifiedChunkPayload {
        VerifiedChunkPayload {
            content_id: self.content.id(),
            data: self.data.clone(),
        }
    }

    /// 转交已检查的三列载荷，释放本对象持有的解释上下文。
    #[must_use]
    pub fn into_verified_payload(self) -> VerifiedChunkPayload {
        VerifiedChunkPayload {
            content_id: self.content.id(),
            data: self.data,
        }
    }
}

/// 同一内容解释版本下已通过规则校验的不可变三列载荷。
///
/// 它只由受检的 `ContentChunk` 产生，不保留内容表的引用。接收方交回同一编译内容
/// 身份时，可直接恢复为 `ContentChunk`。位置、历史和传输目标不属于本证明。
#[derive(Debug, Clone)]
pub struct VerifiedChunkPayload {
    content_id: ContentId,
    data: ChunkData,
}

impl VerifiedChunkPayload {
    /// 借用实际载荷计算占用、身份或提取选中的 Brick。
    #[must_use]
    pub const fn data(&self) -> &ChunkData {
        &self.data
    }

    /// 与同一内容身份重新绑定，复用已有规则校验；内容身份不匹配时返回 `None`。
    #[must_use]
    pub fn bind(self, content: &Arc<CompiledContent>) -> Option<ContentChunk> {
        (self.content_id == content.id()).then(|| ContentChunk {
            content: Arc::clone(content),
            data: self.data,
        })
    }
}

#[cfg(test)]
mod payload_tests {
    use std::sync::Arc;

    use voxel::{ChunkData, VoxelSample};

    use super::ContentChunk;
    use crate::{PackSource, compile};

    #[test]
    fn verified_payload_rebinds_by_content_identity_without_retaining_the_context() {
        let source = PackSource::parse(
            r#"{"format_version":4,"id":"base","dependencies":[]}"#,
            r#"[{"operation":"define","id":"base:rock","definition":{"kind":"natural"}}]"#,
        )
        .unwrap();
        let original = Arc::new(compile(std::slice::from_ref(&source)).unwrap());
        let equivalent = Arc::new(compile(&[source]).unwrap());
        let other = Arc::new(compile(&[]).unwrap());
        assert_ne!(other.id(), equivalent.id());
        let old = Arc::downgrade(&original);
        let chunk = ContentChunk::new(original, ChunkData::uniform(VoxelSample::AIR)).unwrap();
        let borrowed = chunk.verified_payload();
        assert_eq!(old.strong_count(), 1);
        let moved = chunk.into_verified_payload();
        assert_eq!(old.strong_count(), 0);
        assert!(moved.clone().bind(&other).is_none());
        let rebound = moved.bind(&equivalent).unwrap();
        assert!(Arc::ptr_eq(rebound.content(), &equivalent));
        assert_eq!(rebound.data().differing_bricks(borrowed.data()), [0; 3]);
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
