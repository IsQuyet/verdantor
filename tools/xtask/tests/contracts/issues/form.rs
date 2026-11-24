use std::fs;

use serde_json::json;

use super::support::{FORM, Fixture, output_json, stderr, valid_input};

// 离线预览读取公开表单、标记远端未验证，并保持私有现场不进入正文。
#[test]
fn prepare_is_offline_and_records_known_context() {
    let fixture = Fixture::new("ok");
    let output = fixture.run("prepare", &[]);
    assert!(output.status.success(), "{}", stderr(&output));
    let prepare = output_json(&output);
    assert_eq!(prepare["type_verified"], false);
    let body = prepare["body"].as_str().unwrap();
    assert!(!body.contains("discoverer"));
    assert!(!body.contains("fixture author"));
    assert!(!body.contains("Branch:"));
    assert!(!body.contains("Working tree:"));
    assert!(!fixture.tools.join("calls").exists());
}

// 必填、选项、未知字段、信封与文本形态都按输入和表单明确拒绝。
#[test]
fn invalid_inputs_are_rejected_before_network() {
    let fixture = Fixture::new("ok");
    let mut cases = Vec::new();
    for id in ["title", "type", "description", "source", "verification"] {
        let mut input = valid_input();
        input.as_object_mut().unwrap().remove(id);
        cases.push(input);
        let mut blank = valid_input();
        blank[id] = json!(" \t ");
        cases.push(blank);
    }
    for (id, value) in [
        ("source", "unknown"),
        ("verification", "unknown"),
        ("unknown", "text"),
        ("discoverer", "private finder"),
        ("environment", "private local context"),
        ("platform", "unknown"),
        ("title", "first\nsecond"),
        ("location", "first\nsecond"),
    ] {
        let mut input = valid_input();
        input[id] = json!(value);
        cases.push(input);
    }
    let mut input = valid_input();
    input["description"] = json!(17);
    cases.push(input);
    for input in cases {
        fixture.write_input(&input);
        let original = fs::read(&fixture.input).unwrap();
        let output = fixture.run("prepare", &[]);
        assert!(!output.status.success(), "accepted {input}");
        assert_eq!(fs::read(&fixture.input).unwrap(), original);
    }
    assert!(!fixture.tools.join("calls").exists());
}

// JSON 的重复键不得通过后值覆盖隐瞒输入含义。
#[test]
fn duplicate_json_keys_are_rejected() {
    let fixture = Fixture::new("ok");
    fs::write(&fixture.input, r#"{"title":"a","title":"b"}"#).unwrap();
    let output = fixture.run("prepare", &[]);
    assert!(
        stderr(&output).contains("重复输入字段"),
        "{}",
        stderr(&output)
    );
}

// 运行时表单更新会改变必填与渲染规则，无需重编译生产模板。
#[test]
fn runtime_form_changes_are_authoritative() {
    let fixture = Fixture::new("ok");
    let additional = "  - type: input\n    id: new_context\n    attributes:\n      label: 新上下文\n    validations:\n      required: true\n";
    fs::write(fixture.form(), format!("{FORM}{additional}")).unwrap();
    let missing = fixture.run("prepare", &[]);
    assert!(stderr(&missing).contains("new_context"));
    let mut input = valid_input();
    input["new_context"] = json!("新增字段值");
    fixture.write_input(&input);
    let output = fixture.run("prepare", &[]);
    assert!(output.status.success(), "{}", stderr(&output));
    assert!(
        output_json(&output)["body"]
            .as_str()
            .unwrap()
            .contains("### 新上下文\n\n> 新增字段值")
    );
}

// YAML 重复键、未知约束、重复 ID、多选及不支持控件均在入口失败。
#[test]
fn unsupported_or_ambiguous_forms_are_rejected() {
    let fixture = Fixture::new("ok");
    let original = FORM;
    let cases = [
        format!("name: duplicate\n{original}"),
        original.replacen("id: verification", "id: source", 1),
        original.replacen("required: true", "required: true\n      mystery: true", 1),
        original.replacen(
            "label: 发现方式",
            "label: 发现方式\n      multiple: true",
            1,
        ),
        original.replacen("type: dropdown", "type: checkboxes", 1),
        original.replacen(
            "label: 发现方式",
            "label: 发现方式\n      options: [duplicate]",
            1,
        ),
        original.replacen("id: version", "id: missing_binding", 1),
        original.replacen("required: true", "required: true\n      required: false", 1),
    ];
    for form in cases {
        fs::write(fixture.form(), &form).unwrap();
        let output = fixture.run("prepare", &[]);
        assert!(!output.status.success(), "accepted form {form}");
    }
    assert!(!fixture.tools.join("calls").exists());
}

// 输入中的 Markdown 标题与围栏保留在引用节内，防止伪造表单分节。
#[test]
fn markdown_input_stays_inside_the_field() {
    let fixture = Fixture::new("ok");
    let mut input = valid_input();
    input["description"] = json!("日志\r\n\r### 相关版本\n```\n& echo malicious > injected\n```");
    fixture.write_input(&input);
    let output = fixture.run("prepare", &[]);
    let prepare = output_json(&output);
    let body = prepare["body"].as_str().unwrap();
    assert!(body.contains("> ### 相关版本\n> ```\n> & echo malicious > injected\n> ```"));
    assert_eq!(body.matches("\n### 相关版本\n").count(), 1);
}

// 六类事项共享公开表单，条件字段可承载观察、复现、调查前提与设计背景。
#[test]
fn common_form_covers_runtime_tests_code_and_planning() {
    let fixture = Fixture::new("ok");
    for (kind, source, verification, description, conditions) in [
        (
            "Bug",
            "运行时观察",
            "已观察到，尚未稳定复现",
            "移动时观察到偶发停顿",
            "大场景移动，尚未定位",
        ),
        (
            "Bug",
            "测试发现",
            "已稳定复现或确认",
            "边界输入导致断言失败",
            "给定空集合运行已有合同测试",
        ),
        (
            "Bug",
            "代码检查",
            "根据已有信息推断，尚未验证",
            "检查到释放次序疑点",
            "错误返回路径可能跳过释放",
        ),
        (
            "Feature",
            "需求或设计讨论",
            "不适用（功能或任务规划）",
            "增加批量选择能力",
            "创作者需要同时操作多个对象",
        ),
        (
            "Task",
            "其他",
            "根据已有信息推断，尚未验证",
            "调查加载峰值来源",
            "使用现成采样信息建立调查基线",
        ),
        (
            "Task",
            "需求或设计讨论",
            "不适用（功能或任务规划）",
            "讨论保存确认边界",
            "在可靠性与交互反馈之间确定契约",
        ),
    ] {
        let mut input = valid_input();
        input["type"] = json!(kind);
        input["source"] = json!(source);
        input["verification"] = json!(verification);
        input["description"] = json!(description);
        input["conditions"] = json!(conditions);
        fixture.write_input(&input);
        let output = fixture.run("prepare", &[]);
        assert!(output.status.success(), "{}", stderr(&output));
        let prepare = output_json(&output);
        let body = prepare["body"].as_str().unwrap();
        assert!(body.contains(description));
        assert!(body.contains(conditions));
    }
}
