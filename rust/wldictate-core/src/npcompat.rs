//! numpy-exact numerics, so energy decisions match the Python bit for bit.
//!
//! `np.mean` over a contiguous axis sums pairwise (numpy's
//! `pairwise_sum`: 8 accumulators up to 128 items, else split in halves on
//! a multiple of 8) in the array's own dtype, then divides by the count.
//! `np.percentile` (method "linear") interpolates with numpy's `_lerp`.

/// Float type numpy reduces in: f32 or f64.
pub trait NpFloat:
    Copy + PartialOrd + std::ops::Add<Output = Self> + std::ops::Sub<Output = Self>
{
    const NEG_ZERO: Self;
    fn from_usize(n: usize) -> Self;
    fn div(self, other: Self) -> Self;
}

impl NpFloat for f32 {
    const NEG_ZERO: Self = -0.0;
    fn from_usize(n: usize) -> Self {
        n as f32
    }
    fn div(self, other: Self) -> Self {
        self / other
    }
}

impl NpFloat for f64 {
    const NEG_ZERO: Self = -0.0;
    fn from_usize(n: usize) -> Self {
        n as f64
    }
    fn div(self, other: Self) -> Self {
        self / other
    }
}

const PW_BLOCKSIZE: usize = 128;

/// numpy's `pairwise_sum` over a contiguous run.
pub fn pairwise_sum<T: NpFloat>(a: &[T]) -> T {
    let n = a.len();
    if n < 8 {
        return a.iter().fold(T::NEG_ZERO, |r, &x| r + x);
    }
    if n <= PW_BLOCKSIZE {
        let mut r = [a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]];
        let full = n - n % 8;
        let mut i = 8;
        while i < full {
            for (k, acc) in r.iter_mut().enumerate() {
                *acc = *acc + a[i + k];
            }
            i += 8;
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for &x in &a[full..] {
            res = res + x;
        }
        return res;
    }
    let mut n2 = n / 2;
    n2 -= n2 % 8;
    pairwise_sum(&a[..n2]) + pairwise_sum(&a[n2..])
}

/// `np.mean(x)` of a contiguous run, in `T`.
pub fn mean<T: NpFloat>(a: &[T]) -> T {
    pairwise_sum(a).div(T::from_usize(a.len()))
}

/// `np.percentile(values, q)` (method "linear") of finite values.
/// Panics on an empty slice (numpy raises).
pub fn percentile(values: &[f64], q: f64) -> f64 {
    let n = values.len();
    assert!(n > 0, "percentile of an empty array");
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let virtual_index = (n - 1) as f64 * (q / 100.0);
    if virtual_index >= (n - 1) as f64 {
        return sorted[n - 1];
    }
    let previous = virtual_index.floor();
    let gamma = virtual_index - previous;
    let a = sorted[previous as usize];
    let b = sorted[previous as usize + 1];
    lerp(a, b, gamma)
}

/// numpy `_lerp`: the formula flips at t >= 0.5 for monotonicity.
fn lerp(a: f64, b: f64, t: f64) -> f64 {
    let diff = b - a;
    if t >= 0.5 {
        b - diff * (1.0 - t)
    } else {
        a + diff * t
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn small_sums_are_sequential() {
        assert_eq!(pairwise_sum::<f64>(&[]), -0.0);
        assert_eq!(pairwise_sum(&[1.0f64, 2.0, 3.0]), 6.0);
    }

    #[test]
    fn pairwise_differs_from_sequential() {
        // 1e8 + many 1.0s: sequential f32 sum never moves, pairwise does.
        let mut v = vec![1.0f32; 320];
        v[0] = 1e8;
        let seq = v.iter().fold(0.0f32, |r, &x| r + x);
        assert_eq!(seq, 1e8);
        assert!(pairwise_sum(&v) > 1e8);
    }

    #[test]
    fn percentile_linear() {
        assert_eq!(percentile(&[5.0], 10.0), 5.0);
        assert_eq!(percentile(&[1.0, 2.0], 10.0), 1.1);
        assert_eq!(percentile(&[3.0, 1.0, 2.0, 4.0], 50.0), 2.5);
    }
}
