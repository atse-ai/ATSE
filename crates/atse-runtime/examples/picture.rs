//! Rows the picture network makes of a picture file, as raw f32:  picture <model.atse> <picture> <out.f32>
use std::{path::Path, sync::Arc, time::Instant};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let model = Arc::new(atse_shards::ShardedModel::open(Path::new(&a[0]))?);
    let cfg = "atse.file/config.json";
    let cfg = String::from_utf8(model.shard_of(cfg).ok_or("no config.json")?.tensor_data(cfg)?.to_vec())?;
    let v = atse_runtime::vision::Vision::open(&model, Path::new(&a[0]), &cfg)?.ok_or("no picture network")?;
    let ctx = atse_cuda::Cuda::load()?.context(0)?;
    let img = atse_runtime::vision::decode(&std::fs::read(&a[1])?)?;
    for _ in 0..3 {
        let t = Instant::now();
        let e = v.embed(&ctx, &img)?;
        println!("{} x {} -> {} x {} rows, {:.0} ms", img.w, img.h, e.w, e.h, t.elapsed().as_secs_f64() * 1e3);
        std::fs::write(&a[2], e.rows.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())?;
    }
    Ok(())
}
