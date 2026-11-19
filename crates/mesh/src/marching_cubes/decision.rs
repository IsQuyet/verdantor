//! 量化密度的 MC33 拓扑判定与三角形边编号选择，不生成顶点位置。
//!
//! 移植 scikit-image v0.25.2 的 `the_big_switch` / `test_face` / `test_internal`。
//! 上游注明源于 Thomas Lewiner 的 2002 C++ 实现、Almar Klein 的 2012 Cython 移植。
//! Source: <https://raw.githubusercontent.com/scikit-image/scikit-image/v0.25.2/skimage/measure/_marching_cubes_lewiner_cy.pyx>
//! SHA256: 2a8be3396533aa89db8b346755f39ef7bac6a271556406ebe2c19b0e7fcc87f3
//! Copyright: 2009-2022 the scikit-image team
//! SPDX-License-Identifier: BSD-3-Clause，完整条件与免责声明见 LICENSE.txt。

use voxel::NaturalSample;

use super::conventions::SLICES;
use super::tables;

/// 拓扑判定失败，诊断细节不构成公共协议。
#[derive(Debug)]
pub(super) struct DecisionError {
    diagnostic: String,
}

impl std::fmt::Display for DecisionError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.diagnostic)
    }
}

impl std::error::Error for DecisionError {}

/// 选择三角形的上游边编号，普通边为 0..=11，辅助点为 12。
///
/// 输入已经按 `CORE_CORNERS` 对应的上游角序排列，内部不再重排。
/// `f = NaturalSample::SURFACE - density`，严格 `f > 0` 属于内部。
/// 每次先清空输出，出错也保持为空。
///
/// # Errors
/// 未知配置、非法查表索引或内部测试参考边不跨严格内外时明确报错。
pub(super) fn triangulate(
    densities: [u8; 8],
    output: &mut Vec<[u8; 3]>,
) -> Result<(), DecisionError> {
    output.clear();
    let f =
        densities.map(|density| i64::from(i16::from(NaturalSample::SURFACE) - i16::from(density)));
    let mut index = 0usize;
    for (corner, value) in f.iter().enumerate() {
        index |= usize::from(*value > 0) << corner;
    }
    let [case, config] = *table_entry(&tables::CASES, index)?;
    if case == 0 {
        return Ok(());
    }
    let tiling = select_tiling(&f, case, table_index(config)?)?;
    for triangle in tiling.chunks_exact(3) {
        output.push([triangle[0], triangle[1], triangle[2]]);
    }
    Ok(())
}

fn table_entry<T>(table: &[T], index: usize) -> Result<&T, DecisionError> {
    table.get(index).ok_or_else(|| DecisionError {
        diagnostic: format!("MC33 查表索引越界：index={index}, len={}", table.len()),
    })
}

fn table_index(index: i8) -> Result<usize, DecisionError> {
    usize::try_from(index).map_err(|_| DecisionError {
        diagnostic: format!("MC33 查表索引为负：index={index}"),
    })
}

fn tiling<const WIDTH: usize>(
    table: &'static [[u8; WIDTH]],
    config: usize,
) -> Result<&'static [u8], DecisionError> {
    const { assert!(WIDTH.is_multiple_of(3)) };
    Ok(table_entry(table, config)?.as_slice())
}

fn sub_tiling<const SUBS: usize, const WIDTH: usize>(
    table: &'static [[[u8; WIDTH]; SUBS]],
    config: usize,
    subconfig: usize,
) -> Result<&'static [u8], DecisionError> {
    const { assert!(WIDTH.is_multiple_of(3)) };
    Ok(table_entry(table_entry(table, config)?, subconfig)?.as_slice())
}

fn select_tiling(f: &[i64; 8], case: i8, config: usize) -> Result<&'static [u8], DecisionError> {
    // 每个分支返回完整的静态行，所有判定成功后才写 output。
    match case {
        1 => tiling(&tables::TILING1, config),
        2 => tiling(&tables::TILING2, config),
        3 => select_case3(f, config),
        4 => select_case4(f, config),
        5 => tiling(&tables::TILING5, config),
        6 => select_case6(f, config),
        7 => select_case7(f, config),
        8 => tiling(&tables::TILING8, config),
        9 => tiling(&tables::TILING9, config),
        10 => select_case10(f, config),
        11 => tiling(&tables::TILING11, config),
        12 => select_case12(f, config),
        13 => select_case13(f, config),
        14 => tiling(&tables::TILING14, config),
        _ => Err(DecisionError {
            diagnostic: format!("未知 MC33 配置：case={case}, config={config}"),
        }),
    }
}

fn select_case3(f: &[i64; 8], config: usize) -> Result<&'static [u8], DecisionError> {
    if test_face(f, *table_entry(&tables::TEST3, config)?)? {
        tiling(&tables::TILING3_2, config)
    } else {
        tiling(&tables::TILING3_1, config)
    }
}

fn select_case4(f: &[i64; 8], config: usize) -> Result<&'static [u8], DecisionError> {
    if test_internal(f, 4, config, 0, *table_entry(&tables::TEST4, config)?)? {
        tiling(&tables::TILING4_1, config)
    } else {
        tiling(&tables::TILING4_2, config)
    }
}

fn select_case6(f: &[i64; 8], config: usize) -> Result<&'static [u8], DecisionError> {
    let tests = table_entry(&tables::TEST6, config)?;
    if test_face(f, tests[0])? {
        tiling(&tables::TILING6_2, config)
    } else if test_internal(f, 6, config, 0, tests[1])? {
        tiling(&tables::TILING6_1_1, config)
    } else {
        tiling(&tables::TILING6_1_2, config)
    }
}

fn face_subconfig<const N: usize>(f: &[i64; 8], faces: [i8; N]) -> Result<usize, DecisionError> {
    const { assert!(N <= 6) };
    let mut subconfig = 0;
    for (bit, face) in faces.into_iter().enumerate() {
        subconfig |= usize::from(test_face(f, face)?) << bit;
    }
    Ok(subconfig)
}

fn select_case7(f: &[i64; 8], config: usize) -> Result<&'static [u8], DecisionError> {
    let tests = table_entry(&tables::TEST7, config)?;
    let subconfig = face_subconfig(f, [tests[0], tests[1], tests[2]])?;
    match subconfig {
        0 => tiling(&tables::TILING7_1, config),
        1 => sub_tiling(&tables::TILING7_2, config, 0),
        2 => sub_tiling(&tables::TILING7_2, config, 1),
        3 => sub_tiling(&tables::TILING7_3, config, 0),
        4 => sub_tiling(&tables::TILING7_2, config, 2),
        5 => sub_tiling(&tables::TILING7_3, config, 1),
        6 => sub_tiling(&tables::TILING7_3, config, 2),
        7 => {
            if test_internal(f, 7, config, subconfig, tests[3])? {
                tiling(&tables::TILING7_4_2, config)
            } else {
                tiling(&tables::TILING7_4_1, config)
            }
        }
        _ => Err(DecisionError {
            diagnostic: format!("未知 MC33 case7 子配置：config={config}, subconfig={subconfig}"),
        }),
    }
}

fn select_case10(f: &[i64; 8], config: usize) -> Result<&'static [u8], DecisionError> {
    let tests = table_entry(&tables::TEST10, config)?;
    if test_face(f, tests[0])? {
        if test_face(f, tests[1])? {
            tiling(&tables::TILING10_1_1_, config)
        } else {
            tiling(&tables::TILING10_2, config)
        }
    } else if test_face(f, tests[1])? {
        tiling(&tables::TILING10_2_, config)
    } else if test_internal(f, 10, config, 0, tests[2])? {
        tiling(&tables::TILING10_1_1, config)
    } else {
        tiling(&tables::TILING10_1_2, config)
    }
}

fn select_case12(f: &[i64; 8], config: usize) -> Result<&'static [u8], DecisionError> {
    let tests = table_entry(&tables::TEST12, config)?;
    if test_face(f, tests[0])? {
        if test_face(f, tests[1])? {
            tiling(&tables::TILING12_1_1_, config)
        } else {
            tiling(&tables::TILING12_2, config)
        }
    } else if test_face(f, tests[1])? {
        tiling(&tables::TILING12_2_, config)
    } else if test_internal(f, 12, config, 0, tests[2])? {
        tiling(&tables::TILING12_1_1, config)
    } else {
        tiling(&tables::TILING12_1_2, config)
    }
}

fn select_case13(f: &[i64; 8], config: usize) -> Result<&'static [u8], DecisionError> {
    let tests = table_entry(&tables::TEST13, config)?;
    let mask = face_subconfig(
        f,
        [tests[0], tests[1], tests[2], tests[3], tests[4], tests[5]],
    )?;
    let subconfig = *table_entry(&tables::SUBCONFIG13, mask)?;
    match subconfig {
        0 => tiling(&tables::TILING13_1, config),
        1..=6 => sub_tiling(&tables::TILING13_2, config, table_index(subconfig - 1)?),
        7..=18 => sub_tiling(&tables::TILING13_3, config, table_index(subconfig - 7)?),
        19..=22 => sub_tiling(&tables::TILING13_4, config, table_index(subconfig - 19)?),
        23..=26 => {
            let internal_subconfig = table_index(subconfig - 23)?;
            if test_internal(f, 13, config, internal_subconfig, tests[6])? {
                sub_tiling(&tables::TILING13_5_1, config, internal_subconfig)
            } else {
                sub_tiling(&tables::TILING13_5_2, config, internal_subconfig)
            }
        }
        27..=38 => sub_tiling(&tables::TILING13_3_, config, table_index(subconfig - 27)?),
        39..=44 => sub_tiling(&tables::TILING13_2_, config, table_index(subconfig - 39)?),
        45 => tiling(&tables::TILING13_1_, config),
        _ => Err(DecisionError {
            diagnostic: format!(
                "未知 MC33 case13 子配置：config={config}, mask={mask}, subconfig={subconfig}, f={f:?}"
            ),
        }),
    }
}

fn test_face(values: &[i64; 8], face: i8) -> Result<bool, DecisionError> {
    let corners = match face.unsigned_abs() {
        1 => [0, 4, 5, 1],
        2 => [1, 5, 6, 2],
        3 => [2, 6, 7, 3],
        4 => [3, 7, 4, 0],
        5 => [0, 3, 2, 1],
        6 => [4, 7, 6, 5],
        _ => {
            return Err(DecisionError {
                diagnostic: format!("未知 MC33 面编号：face={face}"),
            });
        }
    };
    let [a, b, c, d] = corners.map(|corner| values[corner]);
    let determinant = a * c - b * d;
    Ok(if determinant == 0 {
        face >= 0
    } else {
        i64::from(face) * a * determinant >= 0
    })
}

// 共同分母严格为正，每个切面值都用 x*d+(y-x)*n 的分子表示。
fn positive_denominator(mut n: i64, mut d: i64) -> (i64, i64) {
    if d < 0 {
        n = -n;
        d = -d;
    }
    (n, d)
}

fn interpolate_numerator(x: i64, y: i64, n: i64, d: i64) -> i64 {
    x * d + (y - x) * n
}

fn test_internal(
    f: &[i64; 8],
    case: i8,
    config: usize,
    subconfig: usize,
    s: i8,
) -> Result<bool, DecisionError> {
    let edge = match case {
        4 | 10 => return Ok(test_stationary(f, s)),
        6 => table_index(table_entry(&tables::TEST6, config)?[2])?,
        7 => table_index(table_entry(&tables::TEST7, config)?[4])?,
        12 => table_index(table_entry(&tables::TEST12, config)?[3])?,
        13 => usize::from(table_entry(table_entry(&tables::TILING13_5_1, config)?, subconfig)?[0]),
        _ => {
            return Err(DecisionError {
                diagnostic: format!("未知 MC33 内部测试：case={case}"),
            });
        }
    };
    Ok(internal_result(reference_slice(f, edge)?, s))
}

fn test_stationary(values: &[i64; 8], sign: i8) -> bool {
    // 密度与 SURFACE 均为 u8，统一取 |f|<=255、|Δf|<=255，不另定义阈值。
    // |a|<=2*255²=130050，|b|<=4*255²=260100，正分母 d<=260100。
    // 仅在 0<=n<=d 时插值，每个值分子的绝对值 <=255*d<=66325500。
    // |AtCt-BtDt|<=2*66325500² < 2^53，i64 足够。
    let quadratic = (values[4] - values[0]) * (values[6] - values[2])
        - (values[7] - values[3]) * (values[5] - values[1]);
    let linear = values[2] * (values[4] - values[0]) + values[0] * (values[6] - values[2])
        - values[1] * (values[7] - values[3])
        - values[3] * (values[5] - values[1]);
    let (numerator, denominator) = if quadratic == 0 {
        if linear != 0 {
            return sign > 0;
        }
        // a=b=0 沿上游极限选 t=0，不向分母加入 epsilon。
        (0, 1)
    } else {
        positive_denominator(-linear, 2 * quadratic)
    };
    if numerator < 0 || numerator > denominator {
        return sign > 0;
    }
    internal_result(
        [
            interpolate_numerator(values[0], values[4], numerator, denominator),
            interpolate_numerator(values[3], values[7], numerator, denominator),
            interpolate_numerator(values[2], values[6], numerator, denominator),
            interpolate_numerator(values[1], values[5], numerator, denominator),
        ],
        sign,
    )
}

fn reference_slice(f: &[i64; 8], edge: usize) -> Result<[i64; 4], DecisionError> {
    let slice = table_entry(&SLICES, edge)?;
    let [start, end] = slice[0].map(|corner| f[corner]);
    if (start > 0) == (end > 0) {
        return Err(DecisionError {
            diagnostic: format!("MC33 参考边不跨严格内外：edge={edge}, f={f:?}"),
        });
    }
    // 参考边 d<=255，插值分子的绝对值 <=255²=65025。
    // Q 的分子绝对值 <=2*65025²=8456501250，不会溢出 i64。
    let (n, d) = positive_denominator(start, start - end);
    Ok([
        0,
        interpolate_numerator(f[slice[1][0]], f[slice[1][1]], n, d),
        interpolate_numerator(f[slice[2][0]], f[slice[2][1]], n, d),
        interpolate_numerator(f[slice[3][0]], f[slice[3][1]], n, d),
    ])
}

fn internal_result([at, bt, ct, dt]: [i64; 4], s: i8) -> bool {
    let q = at * ct - bt * dt;
    match [at >= 0, bt >= 0, ct >= 0, dt >= 0] {
        // 上游掩码 0、1、2、3、4、6、8、9、12。
        [_, _, false, false]
        | [false, _, true, false]
        | [_, false, false, true]
        | [false, false, true, true] => s > 0,
        // 上游 test5/test10 条件不满足时隐式返回 false，这里明确表达。
        [true, false, true, false] => q <= 0 && s > 0,
        [false, true, false, true] => q > 0 && s > 0,
        // 上游掩码 7、11、13、14、15，穷尽其余五种布尔模式。
        [true, true, true, _]
        | [true, true, false, true]
        | [true, false, true, true]
        | [false, true, true, true] => s < 0,
    }
}

#[cfg(test)]
mod tests {
    use super::super::conventions::{CORE_CORNERS, EDGES};
    use super::{
        internal_result, interpolate_numerator, positive_denominator, select_tiling, test_face,
        test_internal, triangulate,
    };
    use voxel::NaturalSample;

    // 固定量化输入的黄金样本，不用于定义等值面的阈值。
    const DENSITIES: [u8; 5] = [0, 127, 128, 129, 255];

    fn validate(densities: [u8; 8], output: &mut Vec<[u8; 3]>) {
        if let Err(error) = triangulate(densities, output) {
            panic!("densities={densities:?}, output={output:?}, error={error}");
        }
        let mut used = [false; EDGES.len()];
        for triangle in output.iter() {
            for &edge in triangle {
                assert!(
                    edge <= 12,
                    "densities={densities:?}, output={output:?}, edge={edge}"
                );
                if edge < 12 {
                    let [a, b] = EDGES[usize::from(edge)];
                    assert_ne!(
                        densities[a] < NaturalSample::SURFACE,
                        densities[b] < NaturalSample::SURFACE,
                        "普通边不跨严格内外：edge={edge}, densities={densities:?}, output={output:?}"
                    );
                    used[usize::from(edge)] = true;
                }
            }
            assert!(
                triangle[0] != triangle[1]
                    && triangle[1] != triangle[2]
                    && triangle[2] != triangle[0],
                "三角形边编号重复：densities={densities:?}, output={output:?}"
            );
        }
        for (edge, [a, b]) in EDGES.iter().copied().enumerate() {
            assert_eq!(
                used[edge],
                (densities[a] < NaturalSample::SURFACE) != (densities[b] < NaturalSample::SURFACE),
                "遗漏跨边：edge={edge}, densities={densities:?}, output={output:?}"
            );
        }
    }

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            // 固定 SplitMix64，跨平台重跑，不依赖系统熵或外部库。
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        }

        fn density(&mut self) -> u8 {
            self.next().to_le_bytes()[0]
        }

        fn nonzero_density(&mut self, inside: bool) -> u8 {
            if inside {
                let value = self.next() % u64::from(NaturalSample::SURFACE);
                u8::try_from(value).expect("内部密度小于等值面阈值")
            } else {
                let outside = u8::MAX - NaturalSample::SURFACE;
                let value = self.next() % u64::from(outside);
                NaturalSample::SURFACE + 1 + u8::try_from(value).expect("外部密度不超过 u8 上界")
            }
        }
    }

    // 五值密度的全部八角组合均有合法边输出。
    #[test]
    fn all_eight_corner_combinations_of_five_densities_emit_valid_edges() {
        let mut output = vec![[255; 3]];
        let mut with_iso = 0usize;
        for mut index in 0..5usize.pow(8) {
            let densities = std::array::from_fn(|_| {
                let value = DENSITIES[index % 5];
                index /= 5;
                value
            });
            with_iso += usize::from(densities.contains(&NaturalSample::SURFACE));
            validate(densities, &mut output);
        }
        eprintln!(
            "五值穷举：总数={}，含 f=0={}，全部 f!=0={}",
            5usize.pow(8),
            with_iso,
            5usize.pow(8) - with_iso
        );
    }

    // 固定种子的一百万全范围密度输入均有合法边输出。
    #[test]
    fn one_million_seeded_full_range_density_inputs_emit_valid_edges() {
        let mut rng = Rng(0x4d43_3333_5f75_3838);
        let mut output = Vec::new();
        let mut with_iso = 0usize;
        for _ in 0..1_000_000 {
            let densities = std::array::from_fn(|_| rng.density());
            with_iso += usize::from(densities.contains(&NaturalSample::SURFACE));
            validate(densities, &mut output);
        }
        eprintln!("全范围随机：总数=1000000，seed=0x4d43_3333_5f75_3838，含 f=0={with_iso}");
    }

    // 空单元与非空单元每次调用均先清空输出。
    #[test]
    fn every_empty_or_nonempty_cell_clears_previous_output() {
        let mut output = vec![[255; 3]; 99];
        triangulate([NaturalSample::SURFACE; 8], &mut output).unwrap();
        assert!(output.is_empty());
        let densities = [0, 255, 255, 255, 255, 255, 255, 255];
        triangulate(densities, &mut output).unwrap();
        assert_eq!(output, [[0, 8, 3]]);
        triangulate([0; 8], &mut output).unwrap();
        assert!(output.is_empty());
    }

    #[derive(Clone, Copy, Debug)]
    struct Face {
        corners: [usize; 4],
        edges: [u8; 4],
    }

    fn face(axis: usize, side: usize) -> Face {
        let tangents: Vec<_> = (0..3).filter(|&other| other != axis).collect();
        let corners = [[0, 0], [1, 0], [1, 1], [0, 1]].map(|uv| {
            let local = (side << axis) | (uv[0] << tangents[0]) | (uv[1] << tangents[1]);
            CORE_CORNERS
                .iter()
                .position(|&corner| corner == local)
                .unwrap()
        });
        let edges = std::array::from_fn(|edge| {
            let a = corners[edge];
            let b = corners[(edge + 1) % 4];
            let index = EDGES
                .iter()
                .position(|&ends| ends == [a, b] || ends == [b, a])
                .unwrap();
            u8::try_from(index).expect("普通边编号不超过 11")
        });
        Face { corners, edges }
    }

    fn face_segments(triangles: &[[u8; 3]], face: Face, densities: [u8; 8]) -> Vec<[usize; 2]> {
        // 只比较共有面上的规范边交点连接，不比较单元内部三角细分。
        // 若面上相邻三角形共享一条对角线，该线出现两次，不属于面边界。
        let mut counts = [[0u8; 4]; 4];
        for triangle in triangles {
            for side in 0..3 {
                let a = face.edges.iter().position(|&edge| edge == triangle[side]);
                let b = face
                    .edges
                    .iter()
                    .position(|&edge| edge == triangle[(side + 1) % 3]);
                if let (Some(a), Some(b)) = (a, b) {
                    counts[a.min(b)][a.max(b)] += 1;
                }
            }
        }
        let mut segments = Vec::new();
        for (a, row) in counts.iter().enumerate() {
            for (b, &count) in row.iter().enumerate().skip(a + 1) {
                assert!(
                    count <= 2,
                    "非流形面：densities={densities:?}, triangles={triangles:?}, face={face:?}, counts={counts:?}"
                );
                if count == 1 {
                    segments.push([a, b]);
                }
            }
        }
        segments
    }

    fn compare_shared_face(
        axis: usize,
        shared: [u8; 4],
        mut left: [u8; 8],
        mut right: [u8; 8],
        left_output: &mut Vec<[u8; 3]>,
        right_output: &mut Vec<[u8; 3]>,
    ) {
        let left_face = face(axis, 1);
        let right_face = face(axis, 0);
        for corner in 0..4 {
            left[left_face.corners[corner]] = shared[corner];
            right[right_face.corners[corner]] = shared[corner];
        }
        validate(left, left_output);
        validate(right, right_output);
        let a = face_segments(left_output, left_face, left);
        let b = face_segments(right_output, right_face, right);
        assert_eq!(
            a, b,
            "共有面连接不一致：axis={axis}, shared={shared:?}, left={left:?}, right={right:?}, left_output={left_output:?}, right_output={right_output:?}"
        );
        let f = shared.map(|density| i64::from(NaturalSample::SURFACE) - i64::from(density));
        let q = f[0] * f[2] - f[1] * f[3];
        if q != 0 {
            let expected = if q > 0 {
                vec![[0, 1], [2, 3]]
            } else {
                vec![[0, 3], [1, 2]]
            };
            assert_eq!(
                a, expected,
                "双线性连接不符：axis={axis}, shared={shared:?}, q={q}, left={left:?}, right={right:?}, left_output={left_output:?}, right_output={right_output:?}"
            );
        }
    }

    // 三轴非零歧义面在小基值与全部外侧符号下保持连接一致。
    #[test]
    fn ambiguous_faces_match_across_axes_for_small_basis_and_all_outer_signs() {
        let mut left_output = Vec::new();
        let mut right_output = Vec::new();
        let magnitudes = [0u8, 127, 129, 255];
        let mut nonsingular = 0usize;
        let mut tied_q = 0usize;
        for axis in 0..3 {
            for mut code in 0..4usize.pow(4) {
                let shared: [u8; 4] = std::array::from_fn(|_| {
                    let density = magnitudes[code % 4];
                    code /= 4;
                    density
                });
                if (0..4).any(|corner| {
                    (shared[corner] < NaturalSample::SURFACE)
                        == (shared[(corner + 1) % 4] < NaturalSample::SURFACE)
                }) {
                    continue;
                }
                let f =
                    shared.map(|density| i64::from(NaturalSample::SURFACE) - i64::from(density));
                let q = f[0] * f[2] - f[1] * f[3];
                for signs in 0..256 {
                    let left_face = face(axis, 1);
                    let right_face = face(axis, 0);
                    let mut left = [NaturalSample::SURFACE; 8];
                    let mut right = [NaturalSample::SURFACE; 8];
                    let mut bit = 0;
                    for (cell, shared_face) in [(&mut left, left_face), (&mut right, right_face)] {
                        for (corner, value) in cell.iter_mut().enumerate() {
                            if !shared_face.corners.contains(&corner) {
                                *value = if signs & (1 << bit) != 0 { 127 } else { 129 };
                                bit += 1;
                            }
                        }
                    }
                    compare_shared_face(
                        axis,
                        shared,
                        left,
                        right,
                        &mut left_output,
                        &mut right_output,
                    );
                    nonsingular += usize::from(q != 0);
                    tied_q += usize::from(q == 0);
                }
            }
        }
        eprintln!("三轴小基值与全部外侧符号：Q!=0 对数={nonsingular}，Q=0 对数={tied_q}");
    }

    // 三轴固定种子的非零歧义面保持连接一致。
    #[test]
    fn seeded_nonzero_ambiguous_faces_match_across_axes() {
        let mut rng = Rng(0x6661_6365_5859_5a33);
        let mut left_output = Vec::new();
        let mut right_output = Vec::new();
        let mut nonsingular = [0usize; 3];
        let mut tied_q = [0usize; 3];
        for axis in 0..3 {
            for _ in 0..200_000 {
                let parity = rng.next() & 1 == 0;
                let shared: [u8; 4] = std::array::from_fn(|corner| {
                    rng.nonzero_density(corner.is_multiple_of(2) == parity)
                });
                let left = std::array::from_fn(|_| {
                    let inside = rng.next() & 1 == 0;
                    rng.nonzero_density(inside)
                });
                let right = std::array::from_fn(|_| {
                    let inside = rng.next() & 1 == 0;
                    rng.nonzero_density(inside)
                });
                compare_shared_face(
                    axis,
                    shared,
                    left,
                    right,
                    &mut left_output,
                    &mut right_output,
                );
                let f =
                    shared.map(|density| i64::from(NaturalSample::SURFACE) - i64::from(density));
                let q = f[0] * f[2] - f[1] * f[3];
                nonsingular[axis] += usize::from(q != 0);
                tied_q[axis] += usize::from(q == 0);
            }
        }
        eprintln!(
            "三轴随机歧义面：seed=0x6661_6365_5859_5a33，Q!=0 对数={nonsingular:?}，Q=0 对数={tied_q:?}"
        );
    }

    // 面判定保留零判别式约定与正负面方向。
    #[test]
    fn face_decisions_preserve_zero_discriminant_and_signed_orientation() {
        for face in 1i8..=6 {
            assert!(test_face(&[1; 8], face).unwrap());
            assert!(!test_face(&[1; 8], -face).unwrap());
        }
        let f = [2, -1, 0, 0, -1, 2, 0, 0];
        assert!(test_face(&f, 1).unwrap());
        assert!(!test_face(&f, -1).unwrap());
    }

    // 内部测试五和十保留等号及明确假分支。
    #[test]
    fn internal_cases_five_and_ten_preserve_equality_and_false_branches() {
        assert!(internal_result([1, -2, 1, -2], 1));
        assert!(!internal_result([1, -2, 1, -2], -1));
        assert!(internal_result([1, -1, 1, -1], 1));
        assert!(!internal_result([1, -1, 1, -1], -1));
        assert!(!internal_result([2, -1, 2, -1], 1));
        assert!(!internal_result([2, -1, 2, -1], -1));
        assert!(!internal_result([-1, 2, -1, 2], 1));
        assert!(!internal_result([-1, 2, -1, 2], -1));
        assert!(!internal_result([-1, 1, -1, 1], 1));
        assert!(!internal_result([-1, 1, -1, 1], -1));
        assert!(internal_result([-2, 1, -2, 1], 1));
        assert!(!internal_result([-2, 1, -2, 1], -1));
    }

    // 驻点测试区分无驻点与区间外参数。
    #[test]
    fn stationary_point_test_distinguishes_missing_and_out_of_range_points() {
        for case in [4, 10] {
            assert!(test_internal(&[1; 8], case, 0, 0, -1).unwrap());
            assert!(!test_internal(&[1; 8], case, 0, 0, 1).unwrap());
            // a=0,b=1，不存在驻点，返回 s>0。
            let f = [1, 0, 0, 0, 1, 0, 1, 0];
            assert!(test_internal(&f, case, 0, 0, 1).unwrap());
            assert!(!test_internal(&f, case, 0, 0, -1).unwrap());
            // a=1,b=1，t=-1/2，位于区间外。
            let f = [1, 0, 0, 0, 2, 0, 1, 0];
            assert!(test_internal(&f, case, 0, 0, 1).unwrap());
        }
    }

    // 有理数分子保留端点且分母归正。
    #[test]
    fn rational_numerators_preserve_endpoints_with_positive_denominators() {
        for (n, d, expected) in [
            (0, 255, (0, 255)),
            (-255, -255, (255, 255)),
            (-127, -255, (127, 255)),
        ] {
            assert_eq!(positive_denominator(n, d), expected);
        }
        let min = i64::from(NaturalSample::SURFACE) - i64::from(u8::MAX);
        let max = i64::from(NaturalSample::SURFACE);
        for (x, y) in [(min, max), (max, min), (0, max), (min, 0)] {
            let d = 260_100;
            assert_eq!(interpolate_numerator(x, y, 0, d), x * d);
            assert_eq!(interpolate_numerator(x, y, d, d), y * d);
        }
    }

    // 非法配置与不跨严格内外的参考边明确报错。
    #[test]
    fn invalid_configurations_and_noncrossing_reference_edges_return_errors() {
        for case in [6, 7, 12, 13] {
            for f in [[1; 8], [0; 8], [-1; 8]] {
                assert!(
                    test_internal(&f, case, 0, 0, 1).is_err(),
                    "case={case}, f={f:?}"
                );
            }
        }
        for case in 1..=14 {
            assert!(
                select_tiling(&[1; 8], case, usize::MAX).is_err(),
                "case={case}"
            );
        }
        assert!(select_tiling(&[1; 8], 15, 0).is_err());
    }
}
