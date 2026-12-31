//The network's weights as a file: valuenet's arrays one after another, little-endian.
//nnue/training/deep_weights.py turns it into the .npz the engine loads, and back.

use crate::valuenet::ValueNet;

pub fn read(path: &str) -> ValueNet {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    ValueNet::from_bytes(&bytes, false).unwrap_or_else(|e| panic!("{path}: {e}"))
}

#[cfg(feature = "train")]
pub fn write(path: &str, p: &[f32]) {
    use crate::train::LAYOUT;
    //full scale of each kind of parameter, and its size in bytes
    const SUM: f64 = 255.0;
    const LAYER: f64 = 255.0 * 255.0 / 512.0 * 64.0;
    const KINDS: [(f64, usize); 8] = [
        (SUM, 2), (SUM, 2), (64.0, 1), (LAYER, 4),
        (512.0, 2), (LAYER * 512.0, 4), (512.0, 2), (LAYER * 512.0, 4),
    ];
    let (mut bytes, mut from) = (Vec::new(), 0);
    for (to, (one, size)) in LAYOUT.into_iter().zip(KINDS) {
        for &w in &p[from..to] {
            let w = (w as f64 * one).round() as i32;
            bytes.extend(&w.to_le_bytes()[..size]);
        }
        from = to;
    }
    std::fs::write(path, bytes).unwrap();
}
