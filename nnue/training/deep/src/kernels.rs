//The trainer's inner loops, over whole vectors of 16 floats. Left to itself the
//compiler makes some of them many times slower. Lengths are multiples of 16.

#[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
mod vector {
    use std::arch::x86_64::*;

    //Safety, here and below: the build is for a processor with these instructions, and
    //the assertions keep every access inside its slice.

    //to = bias + the rows of `table`, each as long as `to`
    pub fn gather(table: &[f32], bias: &[f32], rows: &[usize], to: &mut [f32]) {
        const WIDE: usize = 12;             //vectors worked on at a time
        let n = to.len();
        assert!(bias.len() == n && n % 16 == 0 && rows.iter().all(|r| (r + 1) * n <= table.len()));
        let mut at = 0;
        while at < n {
            let count = WIDE.min((n - at) / 16);
            unsafe {
                let mut sums = [_mm512_setzero_ps(); WIDE];
                if count == WIDE {
                    for i in 0..WIDE {
                        sums[i] = _mm512_loadu_ps(bias.as_ptr().add(at + 16 * i));
                    }
                    for &row in rows {
                        let from = table.as_ptr().add(row * n + at);
                        for i in 0..WIDE {
                            sums[i] = _mm512_add_ps(sums[i], _mm512_loadu_ps(from.add(16 * i)));
                        }
                    }
                } else {
                    for i in 0..count {
                        sums[i] = _mm512_loadu_ps(bias.as_ptr().add(at + 16 * i));
                        for &row in rows {
                            let from = table.as_ptr().add(row * n + at + 16 * i);
                            sums[i] = _mm512_add_ps(sums[i], _mm512_loadu_ps(from));
                        }
                    }
                }
                for i in 0..count {
                    _mm512_storeu_ps(to.as_mut_ptr().add(at + 16 * i), sums[i]);
                }
            }
            at += 16 * count;
        }
    }

    //to += from
    pub fn add(to: &mut [f32], from: &[f32]) {
        assert!(to.len() == from.len() && to.len() % 16 == 0);
        for at in (0..to.len()).step_by(16) {
            unsafe {
                let p = to.as_mut_ptr().add(at);
                _mm512_storeu_ps(p, _mm512_add_ps(_mm512_loadu_ps(p), _mm512_loadu_ps(from.as_ptr().add(at))));
            }
        }
    }

    //to += k * from
    pub fn add_times(to: &mut [f32], k: f32, from: &[f32]) {
        assert!(to.len() == from.len() && to.len() % 16 == 0);
        for at in (0..to.len()).step_by(16) {
            unsafe {
                let p = to.as_mut_ptr().add(at);
                let from = _mm512_loadu_ps(from.as_ptr().add(at));
                _mm512_storeu_ps(p, _mm512_fmadd_ps(_mm512_set1_ps(k), from, _mm512_loadu_ps(p)));
            }
        }
    }

    pub fn dot(a: &[f32], b: &[f32]) -> f32 {
        assert!(a.len() == b.len() && a.len() % 16 == 0);
        unsafe {
            let mut sums = [_mm512_setzero_ps(); 4];
            for at in (0..a.len()).step_by(16) {
                let sum = &mut sums[at / 16 % 4];
                let load = |x: &[f32]| _mm512_loadu_ps(x.as_ptr().add(at));
                *sum = _mm512_fmadd_ps(load(a), load(b), *sum);
            }
            let [a, b, c, d] = sums;
            _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(a, b), _mm512_add_ps(c, d)))
        }
    }

    //The first half of `sums`, held between 0 and 1, times the second.
    pub fn pair(sums: &[f32], to: &mut [f32]) {
        let half = to.len();
        assert!(sums.len() == 2 * half && half % 16 == 0);
        unsafe {
            let (zero, one) = (_mm512_setzero_ps(), _mm512_set1_ps(1.0));
            let hold = |x| _mm512_min_ps(_mm512_max_ps(x, zero), one);
            for at in (0..half).step_by(16) {
                let load = |at| hold(_mm512_loadu_ps(sums.as_ptr().add(at)));
                _mm512_storeu_ps(to.as_mut_ptr().add(at), _mm512_mul_ps(load(at), load(half + at)));
            }
        }
    }

    //The slopes of the sums, from those of the pairs.
    pub fn pair_back(sums: &[f32], slopes: &[f32], to: &mut [f32]) {
        let half = slopes.len();
        assert!(sums.len() == 2 * half && to.len() == 2 * half && half % 16 == 0);
        unsafe {
            let (zero, one) = (_mm512_setzero_ps(), _mm512_set1_ps(1.0));
            let hold = |x| _mm512_min_ps(_mm512_max_ps(x, zero), one);
            let inside = |x| {
                _mm512_mask_cmp_ps_mask::<_CMP_LT_OQ>(_mm512_cmp_ps_mask::<_CMP_GT_OQ>(x, zero), x, one)
            };
            for at in (0..half).step_by(16) {
                let a = _mm512_loadu_ps(sums.as_ptr().add(at));
                let b = _mm512_loadu_ps(sums.as_ptr().add(half + at));
                let slope = _mm512_loadu_ps(slopes.as_ptr().add(at));
                let p = to.as_mut_ptr().add(at);
                _mm512_storeu_ps(p, _mm512_maskz_mul_ps(inside(a), slope, hold(b)));
                _mm512_storeu_ps(p.add(half), _mm512_maskz_mul_ps(inside(b), slope, hold(a)));
            }
        }
    }
}

//The same without them.
#[cfg_attr(all(target_arch = "x86_64", target_feature = "avx512f"), allow(dead_code))]
mod plain {
    pub fn gather(table: &[f32], bias: &[f32], rows: &[usize], to: &mut [f32]) {
        to.copy_from_slice(bias);
        for row in rows {
            add(to, &table[row * bias.len()..][..bias.len()]);
        }
    }

    pub fn add(to: &mut [f32], from: &[f32]) {
        to.iter_mut().zip(from).for_each(|(to, from)| *to += from);
    }

    pub fn add_times(to: &mut [f32], k: f32, from: &[f32]) {
        to.iter_mut().zip(from).for_each(|(to, from)| *to += k * from);
    }

    pub fn dot(a: &[f32], b: &[f32]) -> f32 {
        let mut lanes = [0f32; 16];
        for (a, b) in a.chunks_exact(16).zip(b.chunks_exact(16)) {
            for i in 0..16 {
                lanes[i] += a[i] * b[i];
            }
        }
        lanes.iter().sum()
    }

    pub fn pair(sums: &[f32], to: &mut [f32]) {
        let (a, b) = sums.split_at(to.len());
        for ((to, a), b) in to.iter_mut().zip(a).zip(b) {
            *to = a.clamp(0.0, 1.0) * b.clamp(0.0, 1.0);
        }
    }

    pub fn pair_back(sums: &[f32], slopes: &[f32], to: &mut [f32]) {
        let half = slopes.len();
        let slope = |own: f32, other: f32, slope: f32| {
            if own > 0.0 && own < 1.0 { slope * other.clamp(0.0, 1.0) } else { 0.0 }
        };
        for i in 0..half {
            to[i] = slope(sums[i], sums[half + i], slopes[i]);
            to[half + i] = slope(sums[half + i], sums[i], slopes[i]);
        }
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
pub use vector::*;
#[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f")))]
pub use plain::*;

#[cfg(all(test, target_arch = "x86_64", target_feature = "avx512f"))]
mod tests {
    use super::{plain, vector};

    #[test]
    fn vectors_match_plain_loops() {
        let mut rng = crate::data::Rng(5);
        let mut random = |n: usize| -> Vec<f32> {
            (0..n).map(|_| rng.below(4096) as f32 / 1024.0 - 1.5).collect()
        };
        let (table, bias, x, y) = (random(8 * 512), random(512), random(512), random(256));
        let run = |f: &dyn Fn(&mut Vec<f32>), g: &dyn Fn(&mut Vec<f32>), n: usize| {
            let (mut a, mut b) = (x[..n].to_vec(), x[..n].to_vec());
            f(&mut a);
            g(&mut b);
            assert!(a.iter().zip(&b).all(|(a, b)| (a - b).abs() < 1e-3));
        };
        let rows = [3, 0, 7, 3];
        run(&|to| vector::gather(&table, &bias, &rows, to), &|to| plain::gather(&table, &bias, &rows, to), 512);
        run(&|to| vector::add(to, &bias), &|to| plain::add(to, &bias), 512);
        run(&|to| vector::add_times(to, 0.7, &bias), &|to| plain::add_times(to, 0.7, &bias), 512);
        run(&|to| vector::pair(&bias, to), &|to| plain::pair(&bias, to), 256);
        run(&|to| vector::pair_back(&bias, &y, to), &|to| plain::pair_back(&bias, &y, to), 512);
        assert!((vector::dot(&x, &bias) - plain::dot(&x, &bias)).abs() < 1e-2);
    }
}
