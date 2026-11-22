use content::{SurfaceId, TexturePeriod};
use world_state::SourceManifest;

use crate::MeshError;

use super::{
    CubeFace, CubeMesh, CubeNeighborhood, CubeQuad, CubeScratch, conventions::CHUNK,
    scratch::row_slot,
};

#[derive(Clone, Copy, PartialEq, Eq)]
struct Draw {
    surface: SurfaceId,
    period: TexturePeriod,
}

/// 从真实 `BlockId` Cube 的有向边界构建同绘制语义的规范格面矩形。
///
/// 三轴 u64 占据行同时找出六向可见面，随后按固定面、深度、v、u 顺序贪心合并。
/// 只剔除 Cube 与 Cube 的共享内面，不按 `BlockId` 分裂相同表面与周期。
/// 合并不跨方向、平面、表面身份、精确周期或所属 Chunk。
/// 世界外按无方块开放边界，不对自然 `RawCubes` 或自然插值场作任何修改。
///
/// 每个矩形至少消耗一个尚未使用的单位面，故输出至多为 6 × 32³ 个矩形。
/// 全空气和全遮挡也返回保留来源的已知空结果。
///
/// # Errors
///
/// 合法面边带读取失败，或绑定内容不能解释某个非零方块时拒绝整个结果。
/// Template 不属于本算法的根块输出，也不作为整格遮挡。需要完整部分面遮挡时使用 `block_mesh`。
pub fn greedy_cubes(
    input: &CubeNeighborhood,
    scratch: &mut CubeScratch,
) -> Result<CubeMesh, MeshError> {
    #[cfg(feature = "profiling")]
    let _span =
        tracing::info_span!(target: "verdantor::profiling", "mesh.cubes", key = ?input.key())
            .entered();
    let mut quads = Vec::new();
    let mut sources = input.new_sources();
    visit_greedy_cubes(input, scratch, &mut sources, |quad| {
        quads.push(quad);
        Ok(())
    })?;
    Ok(CubeMesh::new(input.key(), quads, sources))
}

pub(crate) fn visit_greedy_cubes(
    input: &CubeNeighborhood,
    scratch: &mut CubeScratch,
    sources: &mut SourceManifest,
    mut visit: impl FnMut(CubeQuad) -> Result<(), MeshError>,
) -> Result<(), MeshError> {
    scratch.prepare(input, sources)?;
    for face in CubeFace::ALL {
        for depth in 0..CHUNK {
            merge_plane(input, scratch, face, depth, &mut visit)?;
        }
    }
    Ok(())
}

fn merge_plane(
    input: &CubeNeighborhood,
    scratch: &mut CubeScratch,
    face: CubeFace,
    depth: u8,
    visit: &mut impl FnMut(CubeQuad) -> Result<(), MeshError>,
) -> Result<(), MeshError> {
    for v in 0..CHUNK {
        let slot = row_slot(face, depth, v);
        while scratch.faces[slot] != 0 {
            #[expect(clippy::cast_possible_truncation, reason = "面行只有低 32 位")]
            let u = scratch.faces[slot].trailing_zeros() as u8;
            let semantics = draw(input, scratch, face, face.cell(depth, u, v))?;
            let run = (scratch.faces[slot] >> u).trailing_ones();
            let mut width = 1;
            while u32::from(width) < run
                && semantics == draw(input, scratch, face, face.cell(depth, u + width, v))?
            {
                width += 1;
            }
            let span = ((1_u64 << width) - 1) << u;
            let mut height = 1;
            while v + height < CHUNK {
                let next = row_slot(face, depth, v + height);
                if scratch.faces[next] & span != span {
                    break;
                }
                let mut same = true;
                for offset in 0..width {
                    if semantics
                        != draw(
                            input,
                            scratch,
                            face,
                            face.cell(depth, u + offset, v + height),
                        )?
                    {
                        same = false;
                        break;
                    }
                }
                if !same {
                    break;
                }
                height += 1;
            }
            for row in v..v + height {
                scratch.faces[row_slot(face, depth, row)] &= !span;
            }
            let mut origin = face.cell(depth, u, v);
            origin[face.axis()] += u8::from(face.positive());
            visit(CubeQuad {
                origin,
                face,
                size: [width, height],
                surface: semantics.surface,
                period: semantics.period,
            })?;
        }
    }
    Ok(())
}

fn draw(
    input: &CubeNeighborhood,
    scratch: &CubeScratch,
    face: CubeFace,
    cell: [u8; 3],
) -> Result<Draw, MeshError> {
    let block = scratch.block(cell);
    let cube = input
        .content()
        .cube(block)
        .ok_or(MeshError::UnsupportedBlock { block })?;
    Ok(Draw {
        surface: cube.faces()[face.slot()],
        period: cube.period(),
    })
}
