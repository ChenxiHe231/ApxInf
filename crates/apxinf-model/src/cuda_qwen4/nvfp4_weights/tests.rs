use super::*;

fn fixture(name: &str) -> Result<Tensor> {
    let down = name.contains("down_proj");
    let (rows, columns) = if down {
        (HIDDEN, INTERMEDIATE)
    } else {
        (INTERMEDIATE, HIDDEN)
    };
    if name.ends_with(".weight_scale_2") || name.ends_with(".input_scale") {
        return Tensor::from_f32(Vec::<usize>::new(), &[if down { 0.625 } else { 0.375 }]);
    }
    let scale = name.ends_with(".weight_scale");
    let columns = columns / if scale { 16 } else { 2 };
    let dtype = if scale {
        DType::F8E4M3
    } else {
        DType::E2M1Pair
    };
    let salt = if down {
        73
    } else if name.contains("gate_proj") {
        11
    } else {
        37
    };
    let data = (0..rows * columns)
        .map(|i| ((i * 17 + (i / columns) * 31 + salt) % if scale { 126 } else { 256 }) as u8)
        .collect();
    Tensor::from_raw(vec![rows, columns].into(), dtype, Device::Cpu, data)
}

#[test]
fn packing_preserves_every_quantized_byte_and_global_scale() {
    let p = "model.language_model.layers.0.mlp.experts.0";
    let packed = PackedExpert::take(&mut fixture, p).unwrap();
    assert_eq!(packed.fc1_alpha.to_bits(), 0.375f32.to_bits());
    assert_eq!(packed.input_scale.to_bits(), 0.375f32.to_bits());
    assert_eq!(packed.fc2_alpha.to_bits(), 0.625f32.to_bits());
    assert_eq!(packed.down_input_scale.to_bits(), 0.625f32.to_bits());
    let gate = fixture(&format!("{p}.gate_proj.weight")).unwrap();
    let up = fixture(&format!("{p}.up_proj.weight")).unwrap();
    let gate_s = fixture(&format!("{p}.gate_proj.weight_scale")).unwrap();
    let up_s = fixture(&format!("{p}.up_proj.weight_scale")).unwrap();
    // Independent inverse mapping: recover each canonical up/gate row from
    // the provider representation, including every nibble and scale byte.
    for (projection, weight, scales) in [(0, &up, &up_s), (1, &gate, &gate_s)] {
        for row in 0..INTERMEDIATE {
            let physical = row / 64 * 128 + projection * 64 + row % 64;
            assert_eq!(
                &packed.fc1_weight[physical * HIDDEN / 2..(physical + 1) * HIDDEN / 2],
                &bytes(weight).unwrap()[row * HIDDEN / 2..(row + 1) * HIDDEN / 2],
            );
            for col in 0..HIDDEN / 16 {
                assert_eq!(
                    packed.fc1_scales[scale_offset(physical, col, HIDDEN / 16)],
                    bytes(scales).unwrap()[row * HIDDEN / 16 + col]
                );
            }
        }
    }
    let down = fixture(&format!("{p}.down_proj.weight")).unwrap();
    assert_eq!(bytes(&packed.fc2_weight).unwrap(), bytes(&down).unwrap());
    let down_s = fixture(&format!("{p}.down_proj.weight_scale")).unwrap();
    for row in 0..HIDDEN {
        for col in 0..INTERMEDIATE / 16 {
            assert_eq!(
                packed.fc2_scales[scale_offset(row, col, INTERMEDIATE / 16)],
                bytes(&down_s).unwrap()[row * INTERMEDIATE / 16 + col]
            );
        }
    }
}

fn scale_offset(row: usize, column: usize, columns: usize) -> usize {
    let tile = (row / 128) * (columns / 4) + column / 4;
    tile * 512 + (row % 32) * 16 + (row % 128 / 32) * 4 + column % 4
}

#[test]
fn changed_shared_alpha_or_input_scale_is_rejected_without_rescaling() {
    for suffix in ["weight_scale_2", "input_scale"] {
        let mut take = |name: &str| {
            if name.ends_with(&format!("up_proj.{suffix}")) {
                Tensor::from_f32(Vec::<usize>::new(), &[0.37500003])
            } else {
                fixture(name)
            }
        };
        assert!(PackedExpert::take(&mut take, "experts.0")
            .err()
            .unwrap()
            .to_string()
            .contains("global scales differ"));
    }
}

#[test]
fn invalid_scalar_and_physical_shape_fail_before_upload() {
    for value in [0.0, -1.0, f32::INFINITY, f32::NAN] {
        let mut take = |name: &str| {
            if name.ends_with("down_proj.input_scale") {
                Tensor::from_f32(Vec::<usize>::new(), &[value])
            } else {
                fixture(name)
            }
        };
        assert!(PackedExpert::take(&mut take, "experts.0")
            .err()
            .unwrap()
            .to_string()
            .contains("finite and positive"));
    }
    let mut take = |name: &str| {
        let tensor = fixture(name)?;
        if name.ends_with("gate_proj.weight") {
            tensor.reshape(vec![HIDDEN, INTERMEDIATE / 2])
        } else {
            Ok(tensor)
        }
    };
    assert!(PackedExpert::take(&mut take, "experts.0").is_err());
}

#[test]
fn resident_layer_upload_preserves_first_last_experts_and_calibration() {
    use apxinf_cuda_new::transfers::{matrix_rows, to_cpu};
    use std::collections::HashSet;
    let ctx = CudaContext::new(0).unwrap();
    let source = |name: &str| -> Result<Tensor> {
        let tensor = fixture(name)?;
        if tensor.dtype() == DType::F32 {
            return Ok(tensor);
        }
        let expert = name
            .split(".experts.")
            .nth(1)
            .unwrap()
            .split('.')
            .next()
            .unwrap()
            .parse::<usize>()
            .unwrap();
        let mut data = bytes(&tensor)?.to_vec();
        data[0] = (expert
            % if tensor.dtype() == DType::F8E4M3 {
                126
            } else {
                256
            }) as u8;
        Tensor::from_raw(tensor.shape().clone(), tensor.dtype(), Device::Cpu, data)
    };
    let mut consumed = HashSet::new();
    let device = Nvfp4Experts::load_from(
        &ctx,
        &mut |name| {
            assert!(
                consumed.insert(name.to_owned()),
                "duplicate tensor read: {name}"
            );
            source(name)
        },
        0,
        false,
    )
    .unwrap();
    assert_eq!(consumed.len(), EXPERTS * 12);
    let weights = device.weights();
    for expert in [0, EXPERTS - 1] {
        let prefix = format!("model.language_model.layers.0.mlp.experts.{expert}");
        let expected = PackedExpert::take(&mut |name| source(name), &prefix).unwrap();
        for (tensor, expected_bytes) in [
            (weights.fc1_weight, expected.fc1_weight.as_slice()),
            (weights.fc1_scales, expected.fc1_scales.as_slice()),
            (weights.fc2_weight, bytes(&expected.fc2_weight).unwrap()),
            (weights.fc2_scales, expected.fc2_scales.as_slice()),
        ] {
            let rows = tensor
                .reshape(vec![EXPERTS, tensor.shape().numel() / EXPERTS])
                .unwrap();
            let view = matrix_rows(&ctx, &rows, expert, 1).unwrap();
            assert_eq!(
                to_cpu(&view).unwrap().storage().as_cpu().unwrap(),
                expected_bytes
            );
        }
    }
    for (tensor, expected) in [
        (weights.fc1_alpha, 0.375),
        (weights.input_global_scale, 0.375),
        (weights.fc2_alpha, 0.625),
        (weights.down_input_scale, 0.625),
    ] {
        assert_eq!(
            to_cpu(tensor).unwrap().as_f32().unwrap(),
            vec![expected; EXPERTS]
        );
    }
}
