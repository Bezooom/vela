// Декодирует сырые блоки PTQ1_0 внешней реализацией и пишет float32 LE.
// usage: oracle_ptq1 BLOCKS.bin OUT.f32
use std::fs;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 3 {
        eprintln!("usage: oracle_ptq1 BLOCKS.bin OUT.f32");
        std::process::exit(2);
    }
    let bytes = fs::read(&args[1]).expect("read blocks");
    assert_eq!(bytes.len() % 28, 0, "blocks must be 28 bytes");
    let n = bytes.len() / 28 * 128;
    let out = rlx_gguf::ptq1_dequant::dequant_ptq1_0(&bytes, n).expect("dequant");
    let mut buf = Vec::with_capacity(out.len() * 4);
    for v in out {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    fs::write(&args[2], &buf).expect("write floats");
    println!("oracle: {} floats", n);
}
