//! 帮助与非法命令仍经正式二进制入口报告结果。

use std::path::Path;

use super::fixtures::run;

// 帮助成功写入 stdout，非法命令失败写入 stderr，二者均保留既有用法文本。
#[test]
fn help_and_invalid_arguments_preserve_output_channels_and_exit_codes() {
    let usage = "content-build build <content目录> <产物路径>\ncontent-build schema <输出目录>";
    for help in ["--help", "-h"] {
        let result = run(&[Path::new(help)]);
        assert!(result.status.success());
        assert_eq!(
            String::from_utf8(result.stdout).unwrap(),
            format!("{usage}\n")
        );
        assert!(result.stderr.is_empty());
    }
    for args in [Vec::new(), vec![Path::new("unknown")]] {
        let result = run(&args);
        assert!(!result.status.success());
        assert!(result.stdout.is_empty());
        assert_eq!(
            String::from_utf8(result.stderr).unwrap(),
            format!("内容构建失败：{usage}\n")
        );
    }
}
