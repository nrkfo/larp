// Test the actual predicate from the replacement on a synthetic tile group.
use larp_shader::gfx10::{self, Fields, Operand};

const GUARD: &[u32] = include!("../src/emit/by_hash/fog_tile_bounds.rs");

#[test]
fn partial_fog_groups_only_reserve_visible_tiles() {
    // Isolate the guard at 0x750. One exit stands for the valid lanes'
    // append path and the other for the branch to the shader's s_endpgm.
    let end = 0x7b4 - 0x750;
    let mut code = vec![0xbf81_0000_u32; end / 4 + 1];
    code[..GUARD.len()].copy_from_slice(GUARD);
    let bytes: Vec<_> = code.into_iter().flat_map(u32::to_le_bytes).collect();
    let instructions = gfx10::decode(&bytes).unwrap();
    assert_eq!(instructions.len(), 5);
    assert_eq!(instructions[2].name(), Some("s_cbranch_execz"));
    assert_eq!(instructions[3].offset, GUARD.len() * 4);
    assert_eq!(instructions[4].offset, end);

    // The four lanes at (2, 4), (3, 4), (2, 5), (3, 5), in bit order.
    for (width, height, expected) in [
        (4, 6, 0b1111),
        (3, 6, 0b0101),
        (4, 5, 0b0011),
        (3, 5, 0b0001),
        (2, 5, 0),
    ] {
        let mut lanes = 0b1111;
        for ins in &instructions[..2] {
            assert_eq!(ins.name(), Some("v_cmpx_gt_u32"));
            let Fields::Valu(operands) = ins.fields(false) else {
                panic!("expected a vector compare")
            };
            let [Operand::Scalar { code, .. }, Operand::Vector { reg, .. }] = operands.src[..]
            else {
                panic!("expected a scalar dimension and a vector coordinate");
            };
            let limit = match code {
                12 => width,
                13 => height,
                _ => panic!("unexpected dimension"),
            };
            for lane in 0..4 {
                let tile = match reg {
                    0 => 2 + lane % 2,
                    5 => 4 + lane / 2,
                    _ => panic!("unexpected coordinate"),
                };
                if tile >= limit {
                    lanes &= !(1 << lane);
                }
            }
        }
        assert_eq!(lanes, expected, "grid {width}x{height}");
    }
}
