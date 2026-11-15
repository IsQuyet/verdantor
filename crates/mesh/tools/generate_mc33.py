"""将固定版本 MC33 LUT 的字面量转换为静态 Rust 数组，不执行或导入下载文本。

从仓库根运行，例如：
python -I crates/mesh/tools/generate_mc33.py \
  --tables target/m5-mc33-source-Fgy58QDG/tables/source.py \
  --cython target/m5-mc33-source-Fgy58QDG/cython/source.pyx \
  --license target/m5-mc33-source-Fgy58QDG/license/LICENSE.txt \
  --out crates/mesh/src/marching_cubes

加 --check 只核对可重现输出，不写文件。原始源码必须放在脚本和输出目录之外。
"""
import argparse
import ast
import base64
import hashlib
from pathlib import Path

VERSION = "v0.25.2"
ROOT_URL = "https://raw.githubusercontent.com/scikit-image/scikit-image/v0.25.2/"
URLS = {
    "tables": ROOT_URL + "skimage/measure/_marching_cubes_lewiner_luts.py",
    "cython": ROOT_URL + "skimage/measure/_marching_cubes_lewiner_cy.pyx",
    "license": ROOT_URL + "LICENSE.txt",
}
# 固定输入字节，重跑时不能把不同源码误标为同一版本。
SHA256 = {
    "tables": "a6e6144e1725f60013aaa99eaf04ea01da6aa2839e328474a15e89fe0bcfe701",
    "cython": "2a8be3396533aa89db8b346755f39ef7bac6a271556406ebe2c19b0e7fcc87f3",
    "license": "611d3207504dcb4a808df209d2e7c9b4f2e89fe690f84735c0d548160966b527",
}
# 只保留 the_big_switch、test_face、test_internal 实际使用的表。
SHAPES = {
    "CASES": (256, 2),
    "TILING1": (16, 3), "TILING2": (24, 6),
    "TILING3_1": (24, 6), "TILING3_2": (24, 12),
    "TILING4_1": (8, 6), "TILING4_2": (8, 18),
    "TILING5": (48, 9),
    "TILING6_1_1": (48, 9), "TILING6_1_2": (48, 27), "TILING6_2": (48, 15),
    "TILING7_1": (16, 9), "TILING7_2": (16, 3, 15),
    "TILING7_3": (16, 3, 27), "TILING7_4_1": (16, 15), "TILING7_4_2": (16, 27),
    "TILING8": (6, 6), "TILING9": (8, 12),
    "TILING10_1_1": (6, 12), "TILING10_1_1_": (6, 12),
    "TILING10_1_2": (6, 24), "TILING10_2": (6, 24), "TILING10_2_": (6, 24),
    "TILING11": (12, 12),
    "TILING12_1_1": (24, 12), "TILING12_1_1_": (24, 12),
    "TILING12_1_2": (24, 24), "TILING12_2": (24, 24), "TILING12_2_": (24, 24),
    "TILING13_1": (2, 12), "TILING13_1_": (2, 12),
    "TILING13_2": (2, 6, 18), "TILING13_2_": (2, 6, 18),
    "TILING13_3": (2, 12, 30), "TILING13_3_": (2, 12, 30),
    "TILING13_4": (2, 4, 36), "TILING13_5_1": (2, 4, 18), "TILING13_5_2": (2, 4, 30),
    "TILING14": (12, 12),
    "TEST3": (24,), "TEST4": (8,), "TEST6": (48, 3), "TEST7": (16, 5),
    "TEST10": (6, 3), "TEST12": (24, 4), "TEST13": (2, 7), "SUBCONFIG13": (64,),
}


def rust_type(shape, scalar):
    result = scalar
    for size in reversed(shape):
        result = f"[{result}; {size}]"
    return result


def render(values, shape, depth=0):
    if len(shape) == 1:
        return "[" + ", ".join(str(v) for v in values) + "]"
    stride = 1
    for size in shape[1:]:
        stride *= size
    children = [render(values[i:i + stride], shape[1:], depth + 1)
                for i in range(0, len(values), stride)]
    indent = "    " * depth
    return "[\n" + "\n".join(indent + "    " + child + "," for child in children) + "\n" + indent + "]"


def load_literals(source):
    module = ast.parse(source.decode("utf-8"), mode="exec")
    literals = {}
    for statement in module.body:
        if not isinstance(statement, ast.Assign) or len(statement.targets) != 1:
            raise ValueError("LUT 源文件必须只有单目标字面量赋值")
        name_node = statement.targets[0]
        if not isinstance(name_node, ast.Name):
            raise ValueError("LUT 赋值目标必须是名字")
        name = name_node.id
        if name in literals:
            raise ValueError(f"重复 LUT {name}")
        literals[name] = ast.literal_eval(statement.value)
    return literals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in URLS:
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--check", action="store_true", help="仅比较可重现输出，不写文件")
    args = parser.parse_args()
    out = args.out.resolve()
    script_dir = Path(__file__).resolve().parent
    expected_out = script_dir.parent / "src" / "marching_cubes"
    if out != expected_out.resolve():
        raise ValueError("输出只允许位于 crates/mesh/src/marching_cubes")
    inputs = {}
    for key in URLS:
        path = getattr(args, key).resolve()
        if path.is_relative_to(script_dir) or path.is_relative_to(out):
            raise ValueError("下载输入必须与脚本目录、输出目录分离")
        # 原始字节仅用于 SHA256，除 LUT 的 AST 字面量以外不解释源文件。
        inputs[key] = path.read_bytes()
        if hashlib.sha256(inputs[key]).hexdigest() != SHA256[key]:
            raise ValueError(f"{key} SHA256 与固定输入不同")
    literals = load_literals(inputs["tables"])
    header = [
        "// 由 crates/mesh/tools/generate_mc33.py 生成。",
        "// 上游版本：scikit-image " + VERSION,
        "// Copyright: 2009-2022 the scikit-image team",
        "// SPDX-License-Identifier: BSD-3-Clause，完整条款见同目录 LICENSE.txt。",
        "// rustfmt::skip 仅用于静态表，保留生成器的规范布局，使格式化后仍可 --check。",
    ]
    for key, url in URLS.items():
        header += [f"// {key} URL: {url}", f"// {key} SHA256: {SHA256[key]}"]
    chunks = ["\n".join(header) + "\n"]
    total = 0
    for name, expected in SHAPES.items():
        shape, encoded = literals[name]
        if type(shape) is not tuple or shape != expected or type(encoded) is not str:
            raise ValueError(f"{name} 形状或载荷不符")
        raw = base64.b64decode("".join(encoded.split()), validate=True)
        count = 1
        for size in shape:
            count *= size
        if len(raw) != count:
            raise ValueError(f"{name} 长度不符")
        if name.startswith("TILING"):
            if any(v > 12 for v in raw) or shape[-1] % 3:
                raise ValueError(f"{name} 非法边编号或三角形长度")
            scalar, values = "u8", list(raw)
        else:
            scalar = "i8"
            values = [v if v < 128 else v - 256 for v in raw]
        chunks.append(f"#[rustfmt::skip]\npub(super) static {name}: {rust_type(shape, scalar)} = {render(values, shape)};\n")
        total += count
    generated = "\n".join(chunks)
    destination = out / "tables.rs"
    if args.check:
        if destination.read_text(encoding="utf-8") != generated:
            raise ValueError("tables.rs 与生成结果不同")
    else:
        destination.write_text(generated, encoding="utf-8", newline="\n")
    print(f"{len(SHAPES)} tables, {total} entries, reproducible={'checked' if args.check else 'generated'}")
    for key in URLS:
        print(key, SHA256[key])


if __name__ == "__main__":
    main()
