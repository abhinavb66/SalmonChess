//The trainer's inner loops, over whole vectors of 16 floats. Left to itself the
//compiler makes some of them many times slower. Lengths are multiples of 16.

pub const STRIP: usize = 256;           //as many columns as 16 registers hold

#[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
mod vector {
    use std::arch::x86_64::*;

    //Safety, here and below: the build is for a processor with these instructions, and
    //the assertions keep every access inside its slice.

    //to += the given rows of `table`, all STRIP long
    pub fn add_rows(to: &mut [f32], table: &[f32], rows: &[u32]) {
        const N: usize = super::STRIP / 16;
        let last = rows.iter().max().map_or(0, |&row| row as usize);
        assert!(to.len() == 16 * N && (last + 1) * 16 * N <= table.len());
        unsafe {
            let mut sums = [_mm512_setzero_ps(); N];
            for i in 0..N {
                sums[i] = _mm512_loadu_ps(to.as_ptr().add(16 * i));
            }
            for &row in rows {
                let from = table.as_ptr().add(row as usize * 16 * N);
                for i in 0..N {
                    sums[i] = _mm512_add_ps(sums[i], _mm512_loadu_ps(from.add(16 * i)));
                }
            }
            for i in 0..N {
                _mm512_storeu_ps(to.as_mut_ptr().add(16 * i), sums[i]);
            }
        }
    }

    //The products of `a` with each quarter of `b`.
    pub fn dots(a: &[f32], b: &[f32]) -> [f32; 4] {
        let n = a.len();
        assert!(b.len() == 4 * n && n % 32 == 0);
        unsafe {
            let mut sums = [[_mm512_setzero_ps(); 2]; 4];
            for at in (0..n).step_by(32) {
                for half in 0..2 {
                    let x = _mm512_loadu_ps(a.as_ptr().add(at + 16 * half));
                    for k in 0..4 {
                        let y = _mm512_loadu_ps(b.as_ptr().add(k * n + at + 16 * half));
                        sums[k][half] = _mm512_fmadd_ps(x, y, sums[k][half]);
                    }
                }
            }
            sums.map(|[x, y]| _mm512_reduce_add_ps(_mm512_add_ps(x, y)))
        }
    }

    //For each quarter k of `x` and `back`: g += slopes[k] * x, back += slopes[k] * w
    pub fn spread(g: &mut [f32], w: &[f32], slopes: &[f32; 4], x: &[f32], back: &mut [f32]) {
        let n = g.len();
        assert!(w.len() == n && x.len() == 4 * n && back.len() == 4 * n && n % 16 == 0);
        unsafe {
            let slopes = slopes.map(|slope| _mm512_set1_ps(slope));
            for at in (0..n).step_by(16) {
                let w = _mm512_loadu_ps(w.as_ptr().add(at));
                let mut sum = _mm512_loadu_ps(g.as_ptr().add(at));
                for k in 0..4 {
                    sum = _mm512_fmadd_ps(slopes[k], _mm512_loadu_ps(x.as_ptr().add(k * n + at)), sum);
                    let p = back.as_mut_ptr().add(k * n + at);
                    _mm512_storeu_ps(p, _mm512_fmadd_ps(slopes[k], w, _mm512_loadu_ps(p)));
                }
                _mm512_storeu_ps(g.as_mut_ptr().add(at), sum);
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

    //The product of a and b, both held between 0 and 1.
    pub fn pair(a: &[f32], b: &[f32], to: &mut [f32]) {
        let n = to.len();
        assert!(a.len() == n && b.len() == n && n % 16 == 0);
        unsafe {
            let (zero, one) = (_mm512_setzero_ps(), _mm512_set1_ps(1.0));
            let hold = |x| _mm512_min_ps(_mm512_max_ps(x, zero), one);
            for at in (0..n).step_by(16) {
                let load = |x: &[f32]| hold(_mm512_loadu_ps(x.as_ptr().add(at)));
                _mm512_storeu_ps(to.as_mut_ptr().add(at), _mm512_mul_ps(load(a), load(b)));
            }
        }
    }

    //Puts the slopes of a and b in their place, from those of the product.
    pub fn pair_back(a: &mut [f32], b: &mut [f32], slopes: &[f32]) {
        let n = slopes.len();
        assert!(a.len() == n && b.len() == n && n % 16 == 0);
        unsafe {
            let (zero, one) = (_mm512_setzero_ps(), _mm512_set1_ps(1.0));
            let hold = |x| _mm512_min_ps(_mm512_max_ps(x, zero), one);
            let inside = |x| {
                _mm512_mask_cmp_ps_mask::<_CMP_LT_OQ>(_mm512_cmp_ps_mask::<_CMP_GT_OQ>(x, zero), x, one)
            };
            for at in (0..n).step_by(16) {
                let (to_a, to_b) = (a.as_mut_ptr().add(at), b.as_mut_ptr().add(at));
                let (a, b) = (_mm512_loadu_ps(to_a), _mm512_loadu_ps(to_b));
                let slope = _mm512_loadu_ps(slopes.as_ptr().add(at));
                _mm512_storeu_ps(to_a, _mm512_maskz_mul_ps(inside(a), slope, hold(b)));
                _mm512_storeu_ps(to_b, _mm512_maskz_mul_ps(inside(b), slope, hold(a)));
            }
        }
    }
}

//The same without them.
#[cfg_attr(all(target_arch = "x86_64", target_feature = "avx512f"), allow(dead_code))]
mod plain {
    pub fn add_rows(to: &mut [f32], table: &[f32], rows: &[u32]) {
        for &row in rows {
            let from = &table[row as usize * to.len()..][..to.len()];
            to.iter_mut().zip(from).for_each(|(to, from)| *to += from);
        }
    }

    pub fn dots(a: &[f32], b: &[f32]) -> [f32; 4] {
        std::array::from_fn(|k| dot(a, &b[k * a.len()..][..a.len()]))
    }

    pub fn spread(g: &mut [f32], w: &[f32], slopes: &[f32; 4], x: &[f32], back: &mut [f32]) {
        let n = g.len();
        for k in 0..4 {
            add_times(g, slopes[k], &x[k * n..][..n]);
            add_times(&mut back[k * n..][..n], slopes[k], w);
        }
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

    pub fn pair(a: &[f32], b: &[f32], to: &mut [f32]) {
        for ((to, a), b) in to.iter_mut().zip(a).zip(b) {
            *to = a.clamp(0.0, 1.0) * b.clamp(0.0, 1.0);
        }
    }

    pub fn pair_back(a: &mut [f32], b: &mut [f32], slopes: &[f32]) {
        let slope = |own: f32, other: f32, slope: f32| {
            if own > 0.0 && own < 1.0 { slope * other.clamp(0.0, 1.0) } else { 0.0 }
        };
        for ((a, b), &k) in a.iter_mut().zip(b).zip(slopes) {
            (*a, *b) = (slope(*a, *b, k), slope(*b, *a, k));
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
        let (table, x, y, z) = (random(8 * 512), random(512), random(512), random(4 * 512));
        let run = |f: &dyn Fn(&mut Vec<f32>), g: &dyn Fn(&mut Vec<f32>), n: usize| {
            let (mut a, mut b) = (table[..n].to_vec(), table[..n].to_vec());
            f(&mut a);
            g(&mut b);
            assert!(a.iter().zip(&b).all(|(a, b)| (a - b).abs() < 1e-3));
        };
        for rows in [&[3, 0, 15, 3][..], &[7, 7, 1], &[]] {
            run(&|to| vector::add_rows(to, &table, rows), &|to| plain::add_rows(to, &table, rows), super::STRIP);
        }
        run(&|to| vector::add_times(to, 0.7, &x), &|to| plain::add_times(to, 0.7, &x), 512);
        run(&|to| vector::pair(&x, &y, to), &|to| plain::pair(&x, &y, to), 512);
        run(&|to| { let (a, b) = to.split_at_mut(512); vector::pair_back(a, b, &y) },
            &|to| { let (a, b) = to.split_at_mut(512); plain::pair_back(a, b, &y) }, 1024);
        let slopes = [0.5, 0.0, -1.5, 2.0];
        run(&|to| { let (g, back) = to.split_at_mut(512); vector::spread(g, &x, &slopes, &z, back) },
            &|to| { let (g, back) = to.split_at_mut(512); plain::spread(g, &x, &slopes, &z, back) }, 5 * 512);
        let (a, b) = (vector::dots(&x, &z), plain::dots(&x, &z));
        assert!(a.iter().zip(&b).all(|(a, b)| (a - b).abs() < 1e-2));
        assert!((vector::dot(&x, &y) - plain::dot(&x, &y)).abs() < 1e-2);
    }
}
