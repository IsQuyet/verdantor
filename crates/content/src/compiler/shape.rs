use std::collections::BTreeMap;

use crate::{ContentLimits, QuarterTurn, ShapeBox, ShapePatch, StableName, limits::check_usize};

use super::{
    CompileError,
    model::{CanonicalDefinition, CompiledShape, ShapeId},
};

pub(super) fn validate_boxes(name: &StableName, boxes: &[ShapeBox]) -> Result<(), CompileError> {
    if boxes.is_empty() {
        return Err(invalid(name, "形状必须至少包含一个正体积盒"));
    }
    if boxes.iter().any(|value| {
        (0..3).any(|axis| {
            !value.min[axis].is_finite()
                || !value.max[axis].is_finite()
                || value.min[axis] < 0.0
                || value.max[axis] > 1.0
                || value.min[axis] >= value.max[axis]
        })
    }) {
        return Err(invalid(name, "盒坐标必须有限、位于 0..=1 且每轴 min < max"));
    }
    Ok(())
}

fn invalid(name: &StableName, reason: &'static str) -> CompileError {
    CompileError::InvalidParameter {
        content: name.clone(),
        field: "boxes",
        reason,
    }
}

/// 源盒和产物盒使用同一预算，规范形状不保留作者分割顺序或隐藏的内部坐标面。
pub(super) fn canonicalize_shapes(
    definitions: &mut BTreeMap<StableName, CanonicalDefinition>,
    limits: ContentLimits,
) -> Result<(), CompileError> {
    let mut shapes = 0_usize;
    let mut source_boxes = 0_usize;
    for definition in definitions.values() {
        if let CanonicalDefinition::Shape { boxes } = definition {
            shapes = checked_add(shapes, 1)?;
            source_boxes = checked_add(source_boxes, boxes.len())?;
        }
    }
    check_usize("形状数量", shapes, limits.max_shapes)?;
    check_usize("形状盒总数", source_boxes, limits.max_shape_boxes)?;
    let mut canonical_boxes = 0_usize;
    for (name, definition) in definitions {
        if let CanonicalDefinition::Shape { boxes } = definition {
            let geometry = compile_shape(name, boxes, QuarterTurn::R0, limits)?;
            canonical_boxes = checked_add(canonical_boxes, geometry.boxes.len())?;
            check_usize("形状盒总数", canonical_boxes, limits.max_shape_boxes)?;
            *boxes = geometry.boxes;
        }
    }
    Ok(())
}

pub(super) fn checked_add(left: usize, right: usize) -> Result<usize, CompileError> {
    left.checked_add(right)
        .ok_or(CompileError::InvalidArtifact("形状资源计数溢出"))
}

type GeometryKey = Vec<[u64; 6]>;

pub(super) struct ShapeCompiler {
    limits: ContentLimits,
    inputs: BTreeMap<(GeometryKey, QuarterTurn), ShapeId>,
    ids: BTreeMap<GeometryKey, ShapeId>,
    shapes: Vec<CompiledShape>,
    boxes: usize,
    patches: usize,
}
impl ShapeCompiler {
    pub(super) fn new(limits: ContentLimits) -> Self {
        Self {
            limits,
            inputs: BTreeMap::new(),
            ids: BTreeMap::new(),
            shapes: Vec::new(),
            boxes: 0,
            patches: 0,
        }
    }

    pub(super) fn intern(
        &mut self,
        name: &StableName,
        boxes: &[ShapeBox],
        rotation: QuarterTurn,
    ) -> Result<ShapeId, CompileError> {
        let input_key = (box_key(boxes), rotation);
        if let Some(&id) = self.inputs.get(&input_key) {
            return Ok(id);
        }
        let shape = compile_shape(name, boxes, rotation, self.limits)?;
        let key = box_key(&shape.boxes);
        let id = if let Some(&id) = self.ids.get(&key) {
            id
        } else {
            check_usize(
                "形状数量",
                checked_add(self.shapes.len(), 1)?,
                self.limits.max_shapes,
            )?;
            let boxes = checked_add(self.boxes, shape.boxes.len())?;
            let patches = checked_add(self.patches, shape.patches.len())?;
            check_usize("形状盒总数", boxes, self.limits.max_shape_boxes)?;
            check_usize("形状外露面总数", patches, self.limits.max_shape_patches)?;
            let index = u32::try_from(self.shapes.len())
                .map_err(|_| CompileError::TooManyStates("形状"))?;
            let id = ShapeId(index);
            self.ids.insert(key, id);
            self.shapes.push(shape);
            self.boxes = boxes;
            self.patches = patches;
            id
        };
        self.inputs.insert(input_key, id);
        Ok(id)
    }

    pub(super) fn finish(self) -> Vec<CompiledShape> {
        self.shapes
    }
}

fn box_key(boxes: &[ShapeBox]) -> GeometryKey {
    boxes
        .iter()
        .map(|value| {
            [
                value.min[0].to_bits(),
                value.min[1].to_bits(),
                value.min[2].to_bits(),
                value.max[0].to_bits(),
                value.max[1].to_bits(),
                value.max[2].to_bits(),
            ]
        })
        .collect()
}

pub(super) fn compile_shape(
    name: &StableName,
    boxes: &[ShapeBox],
    rotation: QuarterTurn,
    limits: ContentLimits,
) -> Result<CompiledShape, CompileError> {
    check_usize("形状盒总数", boxes.len(), limits.max_shape_boxes)?;
    validate_boxes(name, boxes)?;
    let boxes = boxes
        .iter()
        .map(|value| rotate(value, rotation))
        .collect::<Vec<_>>();
    // 反射的 f64 舍入可能使极薄盒塌缩。拒绝该状态，不吸附、扩厚或丢弃组件。
    validate_boxes(name, &boxes)?;
    let grid = Grid::new(&boxes, limits)?.compressed();
    let patches = grid.surface_patches(limits)?;
    let boxes = grid.into_boxes(limits)?;
    Ok(CompiledShape { boxes, patches })
}

fn rotate(value: &ShapeBox, rotation: QuarterTurn) -> ShapeBox {
    let (min, max) = match rotation {
        QuarterTurn::R0 => (value.min, value.max),
        QuarterTurn::R90 => (
            [value.min[2], value.min[1], 1.0 - value.max[0]],
            [value.max[2], value.max[1], 1.0 - value.min[0]],
        ),
        QuarterTurn::R180 => (
            [1.0 - value.max[0], value.min[1], 1.0 - value.max[2]],
            [1.0 - value.min[0], value.max[1], 1.0 - value.min[2]],
        ),
        QuarterTurn::R270 => (
            [1.0 - value.max[2], value.min[1], value.min[0]],
            [1.0 - value.min[2], value.max[1], value.max[0]],
        ),
    };
    ShapeBox {
        min: min.map(canonical_zero),
        max: max.map(canonical_zero),
    }
}

fn canonical_zero(value: f64) -> f64 {
    if value == 0.0 { 0.0 } else { value }
}

struct Grid {
    coordinates: [Vec<f64>; 3],
    dimensions: [usize; 3],
    occupied: Vec<bool>,
}
impl Grid {
    fn new(boxes: &[ShapeBox], limits: ContentLimits) -> Result<Self, CompileError> {
        let mut coordinates: [Vec<f64>; 3] = std::array::from_fn(|_| Vec::new());
        for value in boxes {
            for (axis, values) in coordinates.iter_mut().enumerate() {
                values.push(value.min[axis]);
                values.push(value.max[axis]);
            }
        }
        for values in &mut coordinates {
            values.sort_by(f64::total_cmp);
            values.dedup();
        }
        // 每个已验证正体积盒都贡献两个不同端点，故每轴至少有一个单元。
        let dimensions = coordinates.each_ref().map(|values| values.len() - 1);
        let cells = dimensions.into_iter().try_fold(1_usize, |total, length| {
            total
                .checked_mul(length)
                .ok_or(CompileError::InvalidArtifact("形状分割单元数溢出"))
        })?;
        check_usize("形状分割单元数", cells, limits.max_shape_cells)?;
        let mut grid = Self {
            coordinates,
            dimensions,
            occupied: vec![false; cells],
        };
        for value in boxes {
            let mut starts = [0; 3];
            let mut ends = [0; 3];
            for axis in 0..3 {
                starts[axis] = grid.coordinate_index(axis, value.min[axis])?;
                ends[axis] = grid.coordinate_index(axis, value.max[axis])?;
            }
            for x in starts[0]..ends[0] {
                for y in starts[1]..ends[1] {
                    for z in starts[2]..ends[2] {
                        let index = grid.index([x, y, z]);
                        grid.occupied[index] = true;
                    }
                }
            }
        }
        Ok(grid)
    }

    fn coordinate_index(&self, axis: usize, value: f64) -> Result<usize, CompileError> {
        self.coordinates[axis]
            .binary_search_by(|candidate| candidate.total_cmp(&value))
            .map_err(|_| CompileError::InvalidArtifact("盒端点未进入形状坐标表"))
    }

    fn index(&self, point: [usize; 3]) -> usize {
        (point[0] * self.dimensions[1] + point[1]) * self.dimensions[2] + point[2]
    }

    fn at(&self, point: [usize; 3]) -> bool {
        self.occupied[self.index(point)]
    }

    fn compressed(self) -> Self {
        // 一个坐标面只有在两侧占用不同处才是并集的真实几何边界。
        // 去掉全截面无变化的分割，令冗余组件、重叠与作者切盒方式不影响几何身份。
        let retained: [Vec<usize>; 3] = std::array::from_fn(|axis| {
            let [u, v] = tangents(axis);
            let mut indices = vec![0];
            for plane in 1..self.dimensions[axis] {
                let changes = (0..self.dimensions[u]).any(|i| {
                    (0..self.dimensions[v]).any(|j| {
                        let mut low = [0; 3];
                        low[axis] = plane - 1;
                        low[u] = i;
                        low[v] = j;
                        let mut high = low;
                        high[axis] = plane;
                        self.at(low) != self.at(high)
                    })
                });
                if changes {
                    indices.push(plane);
                }
            }
            indices.push(self.dimensions[axis]);
            indices
        });
        let coordinates = std::array::from_fn(|axis| {
            retained[axis]
                .iter()
                .map(|&index| self.coordinates[axis][index])
                .collect()
        });
        let dimensions = retained.each_ref().map(|values| values.len() - 1);
        let mut occupied = Vec::new();
        for x in 0..dimensions[0] {
            for y in 0..dimensions[1] {
                for z in 0..dimensions[2] {
                    occupied.push(self.at([retained[0][x], retained[1][y], retained[2][z]]));
                }
            }
        }
        Self {
            coordinates,
            dimensions,
            occupied,
        }
    }

    fn into_boxes(mut self, limits: ContentLimits) -> Result<Vec<ShapeBox>, CompileError> {
        let mut boxes = Vec::new();
        for x in 0..self.dimensions[0] {
            for y in 0..self.dimensions[1] {
                for z in 0..self.dimensions[2] {
                    if !self.at([x, y, z]) {
                        continue;
                    }
                    let mut end = [x + 1, y + 1, z + 1];
                    while end[0] < self.dimensions[0] && self.at([end[0], y, z]) {
                        end[0] += 1;
                    }
                    while end[1] < self.dimensions[1]
                        && (x..end[0]).all(|i| self.at([i, end[1], z]))
                    {
                        end[1] += 1;
                    }
                    while end[2] < self.dimensions[2]
                        && (x..end[0]).all(|i| (y..end[1]).all(|j| self.at([i, j, end[2]])))
                    {
                        end[2] += 1;
                    }
                    check_usize(
                        "形状盒总数",
                        checked_add(boxes.len(), 1)?,
                        limits.max_shape_boxes,
                    )?;
                    boxes.push(ShapeBox {
                        min: [
                            self.coordinates[0][x],
                            self.coordinates[1][y],
                            self.coordinates[2][z],
                        ],
                        max: std::array::from_fn(|axis| self.coordinates[axis][end[axis]]),
                    });
                    for i in x..end[0] {
                        for j in y..end[1] {
                            for k in z..end[2] {
                                let index = self.index([i, j, k]);
                                self.occupied[index] = false;
                            }
                        }
                    }
                }
            }
        }
        Ok(boxes)
    }

    fn surface_patches(&self, limits: ContentLimits) -> Result<Vec<ShapePatch>, CompileError> {
        let mut patches = Vec::new();
        for axis in 0..3 {
            let [u, v] = tangents(axis);
            let width = self.dimensions[u];
            let height = self.dimensions[v];
            // 截面单元数不超过先前受检的三维单元数。
            let mut mask = vec![false; width * height];
            for positive in [false, true] {
                for plane in 0..=self.dimensions[axis] {
                    for i in 0..width {
                        for j in 0..height {
                            let mut point = [0; 3];
                            point[u] = i;
                            point[v] = j;
                            let low = if plane > 0 {
                                point[axis] = plane - 1;
                                self.at(point)
                            } else {
                                false
                            };
                            let high = if plane < self.dimensions[axis] {
                                point[axis] = plane;
                                self.at(point)
                            } else {
                                false
                            };
                            mask[i * height + j] =
                                if positive { low && !high } else { high && !low };
                        }
                    }
                    for i in 0..width {
                        for j in 0..height {
                            if !mask[i * height + j] {
                                continue;
                            }
                            let mut end_u = i + 1;
                            while end_u < width && mask[end_u * height + j] {
                                end_u += 1;
                            }
                            let mut end_v = j + 1;
                            while end_v < height && (i..end_u).all(|k| mask[k * height + end_v]) {
                                end_v += 1;
                            }
                            check_usize(
                                "形状外露面总数",
                                checked_add(patches.len(), 1)?,
                                limits.max_shape_patches,
                            )?;
                            let mut min = [0.0; 3];
                            let mut max = [0.0; 3];
                            min[axis] = self.coordinates[axis][plane];
                            max[axis] = min[axis];
                            min[u] = self.coordinates[u][i];
                            max[u] = self.coordinates[u][end_u];
                            min[v] = self.coordinates[v][j];
                            max[v] = self.coordinates[v][end_v];
                            patches.push(ShapePatch {
                                axis,
                                positive,
                                min,
                                max,
                            });
                            for k in i..end_u {
                                for l in j..end_v {
                                    mask[k * height + l] = false;
                                }
                            }
                        }
                    }
                }
            }
        }
        Ok(patches)
    }
}

const fn tangents(axis: usize) -> [usize; 2] {
    match axis {
        0 => [1, 2],
        1 => [0, 2],
        _ => [0, 1],
    }
}
