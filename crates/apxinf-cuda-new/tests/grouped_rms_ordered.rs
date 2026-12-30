use apxinf_core::{DType, Device, Tensor};
use apxinf_cuda_new::transfers::{copy_cuda_to_cuda, to_cpu, to_cuda_on_stream};
use apxinf_cuda_new::{capture, grouped_mixer, CudaBuffer, CudaContext, GroupedMixerArgs};
use half::{bf16, f16};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
fn raw(t: &Tensor) -> Vec<u8> {
    to_cpu(t).unwrap().storage().as_cpu().unwrap().to_vec()
}
fn decode(v: &[u8], dt: DType) -> Vec<f64> {
    v.chunks_exact(2)
        .map(|b| {
            let z = u16::from_le_bytes(b.try_into().unwrap());
            if dt == DType::F16 {
                f16::from_bits(z).to_f64()
            } else {
                bf16::from_bits(z).to_f64()
            }
        })
        .collect()
}
fn bits(v: f64, dt: DType) -> u16 {
    if dt == DType::F16 {
        f16::from_f64(v).to_bits()
    } else {
        bf16::from_f64(v).to_bits()
    }
}
fn ordered(v: u16) -> i32 {
    if v & 0x8000 != 0 {
        -((v & 0x7fff) as i32)
    } else {
        v as i32
    }
}
fn run(ctx: &CudaContext, x: &Tensor, g: &Tensor, y: &Tensor, eps: f32) -> apxinf_core::Result<()> {
    grouped_mixer(
        ctx,
        GroupedMixerArgs::RmsNormOrdered {
            input: x,
            gamma: g,
            output: y,
            epsilon: eps,
        },
    )
}
fn tensor(ctx: &CudaContext, shape: Vec<usize>, dt: DType, b: Vec<u8>) -> Tensor {
    to_cuda_on_stream(
        ctx,
        Tensor::from_raw(shape.into(), dt, Device::Cpu, b).unwrap(),
    )
    .unwrap()
}
fn synthetic(dt: DType) -> (Vec<u8>, Vec<u8>) {
    let encode = |v: f32| {
        if dt == DType::F16 {
            f16::from_f32(v).to_bits()
        } else {
            bf16::from_f32(v).to_bits()
        }
    };
    let mut rows = Vec::new();
    for i in 0..4usize * 4 * 2048 {
        let row = i / (4 * 2048);
        let group = (i / 2048) % 4;
        let col = i % 2048;
        let hash = ((i as u64 + 20261216) * 1103515245 + 12345) & 0x7fffffff;
        let mut value = (((hash >> 12) % 8193) as i32 - 4096) as f32 / 1024.0;
        value *= [0.015625f32, 1.0, 32.0, 0.5][group];
        if row == 0 {
            value = 0.0;
        }
        if row == 1 {
            value = 0.5;
        }
        if row == 2 {
            value = if col % 2 == 0 { 64.0 } else { -64.0 };
        }
        rows.extend_from_slice(&encode(value).to_le_bytes());
    }
    let all = rows
        .iter()
        .copied()
        .cycle()
        .take(129 * 4 * 2048 * 2)
        .collect();
    let mut gamma = Vec::new();
    for i in 0..4usize * 2048 {
        let mut value = ((((i * 214013 + 2531011) >> 8) % 2049) as i32 - 1024) as f32 / 4096.0;
        if i == 0 {
            value = -1.0;
        }
        if i == 2049 {
            value = -0.999;
        }
        gamma.extend_from_slice(&encode(value).to_le_bytes());
    }
    (all, gamma)
}
#[test]
fn ordered_grouped_rms_reference_graph_and_contracts() -> Result<()> {
    let ctx = CudaContext::new_with_autotune(0, false)?;
    for (name, dt) in [("fp16", DType::F16), ("bf16", DType::BF16)] {
        let (all, gg) = synthetic(dt);
        let source = if dt == DType::F16 {
            include_bytes!("fixtures/grouped_rms_ordered/fp16.bin").as_slice()
        } else {
            include_bytes!("fixtures/grouped_rms_ordered/bf16.bin").as_slice()
        };
        let gold: Vec<u8> = source.iter().copied().cycle().take(all.len()).collect();
        for groups in [1, 2, 4, 8, 32] {
            for rows in if groups == 4 {
                vec![1, 2, 4, 29, 128, 129]
            } else {
                vec![1, 2, 4]
            } {
                let count = rows * groups * 2048;
                let xb = all[..count * 2].to_vec();
                let gb: Vec<u8> = gg.iter().copied().cycle().take(groups * 2048 * 2).collect();
                let x = tensor(&ctx, vec![rows, groups, 2048], dt, xb.clone());
                let g = tensor(&ctx, vec![groups, 2048], dt, gb.clone());
                let store = CudaBuffer::alloc(count * 2 + 256, 0)?;
                store.copy_from_host(&vec![0xa5; count * 2 + 256])?;
                let y = store
                    .view(128, count * 2)?
                    .as_tensor(vec![rows, groups, 2048].into(), dt)?;
                run(&ctx, &x, &g, &y, 1e-6)?;
                ctx.synchronize()?;
                let first = raw(&y);
                if groups == 4 {
                    assert_eq!(
                        first,
                        gold[..count * 2],
                        "{name}/{rows}: original source one-token group4 recipe"
                    );
                }
                let xf = decode(&xb, dt);
                let gf = decode(&gb, dt);
                let mut max_ulp = 0;
                let mut square = 0f64;
                let mut norm = 0f64;
                for row in 0..rows * groups {
                    let slice = &xf[row * 2048..(row + 1) * 2048];
                    let inv = (slice.iter().map(|v| v * v).sum::<f64>() / 2048. + 1e-6f32 as f64)
                        .sqrt()
                        .recip();
                    for c in 0..2048 {
                        let factor = (1f32 + gf[(row % groups) * 2048 + c] as f32) as f64;
                        let want = bits(slice[c] * inv * factor, dt);
                        let index = (row * 2048 + c) * 2;
                        let got = u16::from_le_bytes(first[index..index + 2].try_into().unwrap());
                        let ulp = (ordered(got) - ordered(want)).abs();
                        max_ulp = max_ulp.max(ulp);
                        let actual = decode(&first[index..index + 2], dt)[0];
                        assert!(actual.is_finite());
                        square += (actual - slice[c] * inv * factor).powi(2);
                        norm += (slice[c] * inv * factor).powi(2);
                    }
                }
                assert!(
                    max_ulp <= 1,
                    "{name}/{groups}/{rows}: independent FP64 rounded ULP {max_ulp}"
                );
                // Same numerical contract for batched and individually bound rows.
                let xs = CudaBuffer::from_tensor(&x)?;
                let ys = CudaBuffer::from_tensor(&y)?;
                for row in 0..rows {
                    let xv = xs
                        .view(row * groups * 2048 * 2, groups * 2048 * 2)?
                        .as_tensor(vec![1, groups, 2048].into(), dt)?;
                    let one = ctx.allocate_output(vec![1, groups, 2048].into(), dt)?;
                    run(&ctx, &xv, &g, &one, 1e-6)?;
                    let yv = ys
                        .view(row * groups * 2048 * 2, groups * 2048 * 2)?
                        .as_tensor(vec![1, groups, 2048].into(), dt)?;
                    assert_eq!(raw(&one), raw(&yv));
                }
                let graph = capture(&ctx, || run(&ctx, &x, &g, &y, 1e-6))?;
                for _ in 0..2 {
                    graph.replay()?;
                    ctx.synchronize()?;
                    assert_eq!(raw(&y), first);
                }
                assert_eq!(raw(&x), xb);
                assert_eq!(raw(&g), gb);
                let mut canary = vec![0; count * 2 + 256];
                store.copy_to_host(&mut canary)?;
                assert!(canary[..128]
                    .iter()
                    .chain(&canary[128 + count * 2..])
                    .all(|&b| b == 0xa5));
                for eps in [0., -1., f32::NAN, f32::INFINITY] {
                    assert!(run(&ctx, &x, &g, &y, eps).is_err());
                }
                assert!(run(&ctx, &x, &g, &x, 1e-6).is_err());
                let zeros = tensor(&ctx, vec![rows, groups, 2048], dt, vec![0; count * 2]);
                copy_cuda_to_cuda(&ctx, &zeros, &x)?;
                graph.replay()?;
                ctx.synchronize()?;
                assert!(decode(&raw(&y), dt).iter().all(|&v| v == 0.));
                assert_eq!(raw(&g), gb);
                println!("{name}/g{groups}/t{rows}: max_fp64_ulp={max_ulp} rel_l2={} source/batch/Graph/bounds pass", if norm==0.0 {0.0} else {(square/norm).sqrt()});
            }
        }
        let bad = tensor(&ctx, vec![1, 4, 1024], dt, vec![0; 4 * 1024 * 2]);
        let gamma = tensor(&ctx, vec![4, 1024], dt, vec![0; 4 * 1024 * 2]);
        let out = ctx.allocate_output(vec![1, 4, 1024].into(), dt)?;
        assert!(run(&ctx, &bad, &gamma, &out, 1e-6).is_err());
    }
    let cpu = Tensor::from_f32(vec![1, 4, 2048], &vec![0.0; 8192])?;
    let fg = Tensor::from_f32(vec![4, 2048], &vec![0.0; 8192])?;
    assert!(run(&ctx, &cpu, &fg, &cpu, 1e-6).is_err());
    let fx = to_cuda_on_stream(&ctx, cpu)?;
    let fgw = to_cuda_on_stream(&ctx, fg)?;
    let fy = ctx.allocate_output(vec![1, 4, 2048].into(), DType::F32)?;
    assert!(run(&ctx, &fx, &fgw, &fy, 1e-6).is_err());
    Ok(())
}
