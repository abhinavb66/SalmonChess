//The network's weights as a file: valuenet's arrays one after another, little-endian.
//nnue/training/deep_weights.py turns it into the .npz the engine loads, and back.

use crate::valuenet::{ValueNet, HIDDEN, INPUTS, OUTPUTS};

const ONE: f32 = 255.0;
const OUTPUT_ONE: f32 = 512.0;
const UNIT: f64 = 255.0 * 255.0 * 256.0;

pub fn read(path: &str) -> ValueNet {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let shorts = (INPUTS + 1 + 2 * OUTPUTS) * HIDDEN;
    assert_eq!(bytes.len(), 2 * shorts + 8 * OUTPUTS, "{path} is not a weights file");
    let (small, large) = bytes.split_at(2 * shorts);
    let small: Vec<i16> =
        small.chunks_exact(2).map(|b| i16::from_le_bytes(b.try_into().unwrap())).collect();
    let large: Vec<i64> =
        large.chunks_exact(8).map(|b| i64::from_le_bytes(b.try_into().unwrap())).collect();
    let (inputs, rest) = small.split_at(INPUTS * HIDDEN);
    let (bias, outputs) = rest.split_at(HIDDEN);
    ValueNet::new(inputs, bias, outputs, &large, false).expect("weights in range")
}

//The parameters as the trainer holds them, less what rounding took away.
pub fn read_floats(path: &str) -> Vec<f32> {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let (small, large) = bytes.split_at(2 * (INPUTS + 1 + 2 * OUTPUTS) * HIDDEN);
    let mut floats: Vec<f32> = small
        .chunks_exact(2)
        .map(|b| i16::from_le_bytes(b.try_into().unwrap()) as f32)
        .collect();
    let (inputs, outputs) = floats.split_at_mut((INPUTS + 1) * HIDDEN);
    inputs.iter_mut().for_each(|w| *w /= ONE);
    outputs.iter_mut().for_each(|w| *w /= OUTPUT_ONE);
    floats.extend(large.chunks_exact(8)
        .map(|b| (i64::from_le_bytes(b.try_into().unwrap()) as f64 / UNIT) as f32));
    floats
}

pub fn write(path: &str, inputs: &[f32], bias: &[f32], outputs: &[f32], output_bias: &[f32]) {
    let mut bytes = Vec::new();
    for (weights, one) in [(inputs, ONE), (bias, ONE), (outputs, OUTPUT_ONE)] {
        bytes.extend(weights.iter().flat_map(|w| ((w * one).round() as i16).to_le_bytes()));
    }
    bytes.extend(output_bias.iter().flat_map(|&w| ((w as f64 * UNIT).round() as i64).to_le_bytes()));
    std::fs::write(path, bytes).unwrap();
}
