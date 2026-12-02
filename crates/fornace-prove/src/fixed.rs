//! Fixed-point numbers and their rounding rules.
//!
//! A value `v` is the integer `round(v · 2^FRAC)`. Every operation of the
//! reference is on integers, and each division rounds to the nearest
//! integer, with a tie away from zero. So the reference gives the same
//! integers on any machine.

/// The number of fraction bits of an activation.
pub const FRAC: u32 = 16;

/// `2^FRAC`.
pub const ONE: i64 = 1 << FRAC;

/// `a / b`, rounded to the nearest integer, with a tie away from zero.
/// `b` must be positive.
pub fn round_div(a: i128, b: i128) -> i128 {
    debug_assert!(b > 0);
    let q = (2 * a.abs() + b) / (2 * b);
    if a < 0 { -q } else { q }
}

/// `a · 2^shift`, rounded as [`round_div`] if `shift` is negative.
pub fn shift_round(a: i128, shift: i32) -> i128 {
    if shift >= 0 {
        a << shift
    } else {
        round_div(a, 1i128 << (-shift))
    }
}

/// The largest integer `r` with `r · r <= n`.
pub fn isqrt(n: u128) -> u128 {
    if n < 2 {
        return n;
    }
    // Newton's method from a value above the root.
    let mut x = 1u128 << (128 - n.leading_zeros()).div_ceil(2);
    loop {
        let y = (x + n / x) / 2;
        if y >= x {
            return x;
        }
        x = y;
    }
}

/// `v · 2^FRAC`, rounded to the nearest integer, with a tie away from zero.
/// For a constant from a weight file or a table. An `f32` times `2^FRAC`
/// is exact in `f64`, so only the last step rounds.
pub fn to_fixed(v: f64) -> i64 {
    (v * ONE as f64).round() as i64
}

/// The value of a fixed-point integer, for reports.
pub fn to_f64(v: i64) -> f64 {
    v as f64 / ONE as f64
}

/// An IEEE 754 half-precision number as `mantissa · 2^exponent`, exactly.
/// Infinity and NaN return `None`.
pub fn f16_parts(bits: u16) -> Option<(i32, i32)> {
    let sign = if bits & 0x8000 != 0 { -1 } else { 1 };
    let exp = ((bits >> 10) & 0x1f) as i32;
    let frac = (bits & 0x3ff) as i32;
    match exp {
        0 => Some((sign * frac, -24)),
        31 => None,
        _ => Some((sign * (frac | 0x400), exp - 25)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_div_takes_the_nearest_integer_and_a_tie_away_from_zero() {
        assert_eq!(round_div(7, 2), 4);
        assert_eq!(round_div(-7, 2), -4);
        assert_eq!(round_div(5, 3), 2);
        assert_eq!(round_div(-5, 3), -2);
        assert_eq!(round_div(4, 3), 1);
        assert_eq!(round_div(0, 5), 0);
        assert_eq!(shift_round(3, 2), 12);
        assert_eq!(shift_round(6, -2), 2);
        assert_eq!(shift_round(-6, -2), -2);
    }

    #[test]
    fn isqrt_is_the_floor_of_the_root() {
        for n in 0u128..10_000 {
            let r = isqrt(n);
            assert!(r * r <= n && (r + 1) * (r + 1) > n, "{n}");
        }
        let big = (1u128 << 100) + 12345;
        let r = isqrt(big);
        assert!(r * r <= big && (r + 1) * (r + 1) > big);
    }

    #[test]
    fn f16_parts_are_exact() {
        // 1.0, -2.5, the smallest subnormal, and the largest normal.
        assert_eq!(f16_parts(0x3c00), Some((1024, -10)));
        assert_eq!(f16_parts(0xc100), Some((-1280, -9)));
        assert_eq!(f16_parts(0x0001), Some((1, -24)));
        assert_eq!(f16_parts(0x7bff), Some((2047, 5)));
        assert_eq!(f16_parts(0x7c00), None);
    }

    #[test]
    fn to_fixed_rounds_a_tie_away_from_zero() {
        assert_eq!(to_fixed(1.0), ONE);
        assert_eq!(to_fixed(0.5 / ONE as f64), 1);
        assert_eq!(to_fixed(-0.5 / ONE as f64), -1);
    }
}
