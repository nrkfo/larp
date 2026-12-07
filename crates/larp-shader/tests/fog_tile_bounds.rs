// Exercise the replacement's decoded bounds guard on a synthetic fog dispatch.
use larp_shader::gfx10::{self, Fields, Operand};

const GUARD: &[u32] = include!("../src/emit/by_hash/fog_tile_bounds.rs");

fn bounds_compares() -> [(usize, usize); 2] {
    // Stand in for the append and early-exit paths with distinct s_endpgms.
    let end = 0x7b4 - 0x750;
    let mut code = vec![0xbf81_0000_u32; end / 4 + 1];
    code[..GUARD.len()].copy_from_slice(GUARD);
    let bytes: Vec<_> = code.into_iter().flat_map(u32::to_le_bytes).collect();
    let ins = gfx10::decode(&bytes).unwrap();
    assert_eq!(ins.len(), 5);
    assert_eq!(ins[2].name(), Some("s_cbranch_execz"));
    assert_eq!(ins[3].offset, GUARD.len() * 4);
    assert_eq!(ins[4].offset, end);

    std::array::from_fn(|i| {
        assert_eq!(ins[i].name(), Some("v_cmpx_gt_u32"));
        let Fields::Valu(operands) = ins[i].fields(false) else {
            panic!("expected a vector compare");
        };
        let [Operand::Scalar { code, .. }, Operand::Vector { reg, .. }] = operands.src[..] else {
            panic!("expected a scalar dimension and a vector coordinate");
        };
        let dimension = match code {
            12 => 0, // width
            13 => 1, // height
            _ => panic!("unexpected dimension register s{code}"),
        };
        let coordinate = match reg {
            0 => 0, // x
            5 => 1, // y
            _ => panic!("unexpected coordinate register v{reg}"),
        };
        (dimension, coordinate)
    })
}

// An empty EXEC branches around the append. Partial groups fall through
// with the surviving lanes still active.
fn append_lanes(
    compares: [(usize, usize); 2],
    size: [usize; 2],
    tiles: [[usize; 2]; 4],
) -> Option<[bool; 4]> {
    let mut exec = [true; 4];
    for (dimension, coordinate) in compares {
        for (active, tile) in exec.iter_mut().zip(tiles) {
            *active &= size[dimension] > tile[coordinate];
        }
    }
    exec.contains(&true).then_some(exec)
}

#[test]
fn partial_fog_groups_only_reserve_visible_tiles() {
    const SIZES: [usize; 5] = [1, 2, 159, 160, 161];
    let compares = bounds_compares();
    for width in SIZES {
        for height in SIZES {
            let size = [width, height];
            // Move a synthetic straight class boundary past each edge of the grid.
            for axis in 0..2 {
                let n = size[axis];
                for split in [0, 1, 2, n.saturating_sub(1), n, n + 1] {
                    let mut lists = [Vec::new(), Vec::new()];
                    // Include one wholly padded group on each axis to hit the early exit.
                    for y in (0..height + 2).step_by(2) {
                        for x in (0..width + 2).step_by(2) {
                            let tiles = [[x, y], [x + 1, y], [x, y + 1], [x + 1, y + 1]];
                            let Some(exec) = append_lanes(compares, size, tiles) else {
                                continue;
                            };
                            for (active, tile) in exec.into_iter().zip(tiles) {
                                if active {
                                    let class = usize::from(tile[axis] < split);
                                    lists[class].push(tile);
                                }
                            }
                        }
                    }
                    assert_eq!(lists[1].len(), split.min(n) * size[1 - axis]);
                    let mut seen = vec![false; width * height];
                    for [x, y] in lists.into_iter().flatten() {
                        assert!(
                            x < width && y < height,
                            "tile ({x},{y}) outside {width}x{height}"
                        );
                        let slot = &mut seen[y * width + x];
                        assert!(!*slot, "duplicate tile ({x},{y}) in {width}x{height}");
                        *slot = true;
                    }
                    assert!(
                        seen.iter().all(|&present| present),
                        "missing tile in {width}x{height}"
                    );
                }
            }
        }
    }
}
