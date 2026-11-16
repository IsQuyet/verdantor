use content::ContentLimits;

/// 单次源包读取与编译的容量，不作为常驻缓存或进程内存上限。
#[derive(Debug, Clone, Copy)]
pub struct LoadLimits {
    /// 纯内容编译的定义、解码像素、mip 和产物预算。
    pub content: ContentLimits,
    /// 可以同时参与编译的源包目录数。
    pub max_packs: usize,
    /// 单个清单或定义文件的 UTF-8 字节上限。
    pub max_source_file_bytes: usize,
    /// 单个 PNG 文件的编码字节上限，解码另受 content 预算约束。
    pub max_resource_file_bytes: usize,
    /// 本次实际读取的清单、定义与有效资源编码字节之和。
    pub max_total_input_bytes: usize,
}

impl Default for LoadLimits {
    fn default() -> Self {
        Self {
            content: ContentLimits::default(),
            max_packs: 256,
            max_source_file_bytes: 4 * 1024 * 1024,
            max_resource_file_bytes: 32 * 1024 * 1024,
            max_total_input_bytes: 128 * 1024 * 1024,
        }
    }
}
