use glam::DVec3;
use query::{Contact, QueryError, QueryResult};
use space::ChunkKey;

use crate::{Controller, MoveError, MoveOutcome};

const MAX_SLIDES: usize = 5;
const MIN_REMAINDER: f64 = 1e-9;
const CONTACT_TOLERANCE: f64 = 1e-6;

struct Impact {
    fraction: f64,
    normal: DVec3,
}

impl Impact {
    fn before_contact(&self, motion: DVec3, clearance: f64) -> f64 {
        let normal_speed = -motion.dot(self.normal);
        // 正常进入面时沿法线留间隙；掠过边角时以位移长度作有界退让。
        let span = if normal_speed > MIN_REMAINDER {
            normal_speed
        } else {
            motion.length()
        };
        (self.fraction - clearance / span).max(0.0)
    }
}

struct Slide {
    center: DVec3,
    side_blocked: bool,
    hit_ceiling: bool,
}

struct Support {
    center: DVec3,
    normal: DVec3,
    distance: f64,
    contact_center_y: f64,
}

enum Stop {
    Query(QueryError),
    Missing(ChunkKey),
    Intersecting,
}

pub(crate) fn translate(
    controller: Controller,
    center: DVec3,
    desired: DVec3,
    cast: impl FnMut(DVec3, DVec3) -> Result<QueryResult, QueryError>,
) -> Result<(MoveOutcome, bool), MoveError> {
    let mut solver = Solver { controller, cast };
    match solver.translate(center, desired) {
        Ok(result) => Ok(result),
        Err(stop) => finish(Err(stop)).map(|outcome| (outcome, false)),
    }
}

pub(crate) fn landing(
    controller: Controller,
    center: DVec3,
    depth: f64,
    cast: impl FnMut(DVec3, DVec3) -> Result<QueryResult, QueryError>,
) -> Result<MoveOutcome, MoveError> {
    let mut solver = Solver { controller, cast };
    finish(solver.support(center, depth).map(|support| {
        support.map_or(
            MoveOutcome::Resolved {
                center: center.to_array(),
                ground_normal: None,
            },
            |support| MoveOutcome::Resolved {
                center: support.center.to_array(),
                ground_normal: Some(support.normal.to_array()),
            },
        )
    }))
}

fn finish(outcome: Result<MoveOutcome, Stop>) -> Result<MoveOutcome, MoveError> {
    match outcome {
        Ok(moved) => Ok(moved),
        Err(Stop::Missing(key)) => Ok(MoveOutcome::NotReady { key }),
        Err(Stop::Intersecting) => Ok(MoveOutcome::InitiallyIntersecting),
        Err(Stop::Query(error)) => Err(error.into()),
    }
}

struct Solver<F> {
    controller: Controller,
    cast: F,
}

impl<F> Solver<F>
where
    F: FnMut(DVec3, DVec3) -> Result<QueryResult, QueryError>,
{
    fn translate(&mut self, center: DVec3, desired: DVec3) -> Result<(MoveOutcome, bool), Stop> {
        let config = self.controller.config;
        let support_probe = self.controller.support_probe();
        let start_support = if desired.y <= 0.0 {
            self.support(center, support_probe)?
        } else {
            None
        };
        let slide = self.slide(center, desired)?;
        let mut end = slide.center;
        if let Some(start) = &start_support
            && slide.side_blocked
            && config.step_height > 0.0
        {
            let planar = desired.with_y(0.0);
            if planar.length() > MIN_REMAINDER {
                match self.step(center, planar) {
                    // 高度比较使用接触时的胶囊中心，避免将起点的间隙当作可跨高度。
                    Ok(Some(landing))
                        if landing.contact_center_y - start.contact_center_y
                            <= config.step_height + CONTACT_TOLERANCE
                            && (landing.center - end).dot(planar.normalize()) > MIN_REMAINDER =>
                    {
                        end = landing.center;
                    }
                    Ok(_) | Err(Stop::Intersecting) => {}
                    Err(stop) => return Err(stop),
                }
            }
        }
        let ground = if desired.y > 0.0 {
            None
        } else {
            let snap = if start_support.is_some() {
                config.snap_distance
            } else {
                0.0
            };
            self.support(end, support_probe + snap)?
                .and_then(|support| {
                    if snap > 0.0 && end.y - support.center.y <= snap {
                        end = support.center;
                        Some(support.normal.to_array())
                    } else {
                        (support.distance <= support_probe).then(|| support.normal.to_array())
                    }
                })
        };
        Ok((
            MoveOutcome::Resolved {
                center: end.to_array(),
                ground_normal: ground,
            },
            slide.hit_ceiling,
        ))
    }

    fn slide(&mut self, mut center: DVec3, mut remaining: DVec3) -> Result<Slide, Stop> {
        let mut side_blocked = false;
        let mut hit_ceiling = false;
        let slope = self.controller.min_ground_y;
        for _ in 0..MAX_SLIDES {
            if remaining.length() <= MIN_REMAINDER {
                break;
            }
            let Some(impact) = self.hit(center, remaining)? else {
                center += remaining;
                break;
            };
            let safe = impact.before_contact(remaining, self.controller.config.clearance);
            center += remaining * safe;
            let normal = impact.normal;
            let mut rest = remaining * (1.0 - safe);
            hit_ceiling |= remaining.y > 0.0 && normal.y < -CONTACT_TOLERANCE;
            side_blocked |= normal.y.abs() < slope && rest.with_y(0.0).dot(normal) < 0.0;
            if normal.y > 0.0 && normal.y < slope && rest.y <= 0.0 {
                // 陡坡只消除横向入坡分量，避免将步行输入沿坡面投影为上升。
                let across = normal.with_y(0.0).normalize();
                rest -= across * rest.dot(across).min(0.0);
            } else {
                rest -= normal * rest.dot(normal).min(0.0);
            }
            if safe == 0.0 && (rest - remaining).length() <= MIN_REMAINDER {
                break;
            }
            remaining = rest;
        }
        Ok(Slide {
            center,
            side_blocked,
            hit_ceiling,
        })
    }

    fn step(&mut self, center: DVec3, planar: DVec3) -> Result<Option<Support>, Stop> {
        let config = self.controller.config;
        let rise = DVec3::Y * config.step_height;
        if self.hit(center, rise)?.is_some() || self.hit(center + rise, planar)?.is_some() {
            return Ok(None);
        }
        self.support(
            center + rise + planar,
            config.step_height + config.snap_distance + 2.0 * config.clearance,
        )
    }

    fn support(&mut self, center: DVec3, distance: f64) -> Result<Option<Support>, Stop> {
        let down = DVec3::NEG_Y * distance;
        Ok(self.hit(center, down)?.and_then(|impact| {
            (impact.normal.y >= self.controller.min_ground_y).then(|| Support {
                center: center
                    + down * impact.before_contact(down, self.controller.config.clearance),
                normal: impact.normal,
                distance: distance * impact.fraction,
                contact_center_y: center.y - distance * impact.fraction,
            })
        }))
    }

    fn hit(&mut self, origin: DVec3, delta: DVec3) -> Result<Option<Impact>, Stop> {
        match (self.cast)(origin, delta).map_err(Stop::Query)? {
            QueryResult::Clear => Ok(None),
            QueryResult::NotReady { key } => Err(Stop::Missing(key)),
            QueryResult::Hit(hit) => match hit.contact {
                Contact::InitiallyIntersecting => Err(Stop::Intersecting),
                Contact::Boundary { normal, .. } => Ok(Some(Impact {
                    fraction: hit.fraction,
                    normal: normal.into(),
                })),
            },
        }
    }
}
