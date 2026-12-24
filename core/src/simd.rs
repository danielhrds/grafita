//! Four `f32` at a time: NEON on aarch64, SSE2 on x86_64. The elementary functions are
//! polynomials good to a few units in the last place, for finite arguments in the ranges they
//! state. A pixel gives the same result in any of the four places, so work can be cut anywhere.

use std::ops::{Add, Div, Mul, Neg, Sub};

pub const LANES: usize = 4;

#[cfg(target_arch = "aarch64")]
mod imp {
    use std::arch::aarch64::*;

    pub type F = float32x4_t;
    pub type I = int32x4_t;

    #[inline(always)]
    pub fn load(a: &[f32; 4]) -> F {
        // SAFETY: four values are readable at the array.
        unsafe { vld1q_f32(a.as_ptr()) }
    }
    #[inline(always)]
    pub fn store(v: F, a: &mut [f32; 4]) {
        // SAFETY: four values are writable at the array.
        unsafe { vst1q_f32(a.as_mut_ptr(), v) }
    }
    #[inline(always)]
    pub fn load3(a: &[f32; 12]) -> [F; 3] {
        // SAFETY: twelve values are readable at the array.
        let v = unsafe { vld3q_f32(a.as_ptr()) };
        [v.0, v.1, v.2]
    }
    #[inline(always)]
    pub fn store3(v: [F; 3], a: &mut [f32; 12]) {
        // SAFETY: twelve values are writable at the array.
        unsafe { vst3q_f32(a.as_mut_ptr(), float32x4x3_t(v[0], v[1], v[2])) }
    }

    macro_rules! ops {
        ($($name:ident($($a:ident: $t:ty),*) -> $r:ty = $e:expr;)*) => {
            $(#[inline(always)]
            pub fn $name($($a: $t),*) -> $r {
                // SAFETY: NEON is part of every aarch64 target this is built for.
                #[allow(unused_unsafe)]
                unsafe { $e }
            })*
        };
    }
    ops! {
        splat(v: f32) -> F = vdupq_n_f32(v);
        add(a: F, b: F) -> F = vaddq_f32(a, b);
        sub(a: F, b: F) -> F = vsubq_f32(a, b);
        mul(a: F, b: F) -> F = vmulq_f32(a, b);
        div(a: F, b: F) -> F = vdivq_f32(a, b);
        // a * b + c
        fma(a: F, b: F, c: F) -> F = vfmaq_f32(c, a, b);
        min(a: F, b: F) -> F = vminq_f32(a, b);
        max(a: F, b: F) -> F = vmaxq_f32(a, b);
        sqrt(a: F) -> F = vsqrtq_f32(a);
        le(a: F, b: F) -> I = vreinterpretq_s32_u32(vcleq_f32(a, b));
        lt(a: F, b: F) -> I = vreinterpretq_s32_u32(vcltq_f32(a, b));
        select(m: I, a: F, b: F) -> F = vbslq_f32(vreinterpretq_u32_s32(m), a, b);
        any(m: I) -> bool = vmaxvq_u32(vreinterpretq_u32_s32(m)) != 0;
        bits(a: F) -> I = vreinterpretq_s32_f32(a);
        from_bits(a: I) -> F = vreinterpretq_f32_s32(a);
        isplat(v: i32) -> I = vdupq_n_s32(v);
        iadd(a: I, b: I) -> I = vaddq_s32(a, b);
        isub(a: I, b: I) -> I = vsubq_s32(a, b);
        and(a: I, b: I) -> I = vandq_s32(a, b);
        or(a: I, b: I) -> I = vorrq_s32(a, b);
        shl23(a: I) -> I = vshlq_n_s32::<23>(a);
        sar23(a: I) -> I = vshrq_n_s32::<23>(a);
        to_float(a: I) -> F = vcvtq_f32_s32(a);
        to_int(a: F) -> I = vcvtq_s32_f32(a);
        ints(a: I) -> [i32; 4] = std::mem::transmute(a);
    }
}

#[cfg(target_arch = "x86_64")]
mod imp {
    use std::arch::x86_64::*;

    pub type F = __m128;
    pub type I = __m128i;

    #[inline(always)]
    pub fn load(a: &[f32; 4]) -> F {
        // SAFETY: four values are readable at the array.
        unsafe { _mm_loadu_ps(a.as_ptr()) }
    }
    #[inline(always)]
    pub fn store(v: F, a: &mut [f32; 4]) {
        // SAFETY: four values are writable at the array.
        unsafe { _mm_storeu_ps(a.as_mut_ptr(), v) }
    }
    #[inline(always)]
    pub fn load3(a: &[f32; 12]) -> [F; 3] {
        let at = |i: usize| load(a[i..i + 4].try_into().unwrap());
        let (p, q, r) = (at(0), at(4), at(8));
        // SAFETY: SSE2 is part of x86_64.
        #[allow(unused_unsafe)]
        unsafe {
            let u = _mm_shuffle_ps::<0b10_01_11_10>(q, r);
            let t = _mm_shuffle_ps::<0b01_00_10_01>(p, q);
            [
                _mm_shuffle_ps::<0b10_00_11_00>(p, u),
                _mm_shuffle_ps::<0b11_01_10_00>(t, u),
                _mm_shuffle_ps::<0b11_00_11_01>(t, r),
            ]
        }
    }
    #[inline(always)]
    pub fn store3(v: [F; 3], a: &mut [f32; 12]) {
        let mut c = [[0f32; 4]; 3];
        for (v, c) in v.into_iter().zip(&mut c) {
            store(v, c);
        }
        for i in 0..4 {
            for k in 0..3 {
                a[3 * i + k] = c[k][i];
            }
        }
    }

    macro_rules! ops {
        ($($name:ident($($a:ident: $t:ty),*) -> $r:ty = $e:expr;)*) => {
            $(#[inline(always)]
            pub fn $name($($a: $t),*) -> $r {
                // SAFETY: SSE2 is part of x86_64.
                #[allow(unused_unsafe)]
                unsafe { $e }
            })*
        };
    }
    ops! {
        splat(v: f32) -> F = _mm_set1_ps(v);
        add(a: F, b: F) -> F = _mm_add_ps(a, b);
        sub(a: F, b: F) -> F = _mm_sub_ps(a, b);
        mul(a: F, b: F) -> F = _mm_mul_ps(a, b);
        div(a: F, b: F) -> F = _mm_div_ps(a, b);
        fma(a: F, b: F, c: F) -> F = _mm_add_ps(_mm_mul_ps(a, b), c);
        min(a: F, b: F) -> F = _mm_min_ps(a, b);
        max(a: F, b: F) -> F = _mm_max_ps(a, b);
        sqrt(a: F) -> F = _mm_sqrt_ps(a);
        le(a: F, b: F) -> I = _mm_castps_si128(_mm_cmple_ps(a, b));
        lt(a: F, b: F) -> I = _mm_castps_si128(_mm_cmplt_ps(a, b));
        select(m: I, a: F, b: F) -> F = {
            let m = _mm_castsi128_ps(m);
            _mm_or_ps(_mm_and_ps(m, a), _mm_andnot_ps(m, b))
        };
        any(m: I) -> bool = _mm_movemask_epi8(m) != 0;
        bits(a: F) -> I = _mm_castps_si128(a);
        from_bits(a: I) -> F = _mm_castsi128_ps(a);
        isplat(v: i32) -> I = _mm_set1_epi32(v);
        iadd(a: I, b: I) -> I = _mm_add_epi32(a, b);
        isub(a: I, b: I) -> I = _mm_sub_epi32(a, b);
        and(a: I, b: I) -> I = _mm_and_si128(a, b);
        or(a: I, b: I) -> I = _mm_or_si128(a, b);
        shl23(a: I) -> I = _mm_slli_epi32::<23>(a);
        sar23(a: I) -> I = _mm_srai_epi32::<23>(a);
        to_float(a: I) -> F = _mm_cvtepi32_ps(a);
        to_int(a: F) -> I = _mm_cvttps_epi32(a);
        ints(a: I) -> [i32; 4] = std::mem::transmute(a);
    }
}

/// Four values.
#[derive(Clone, Copy)]
pub struct F4(imp::F);

/// Four truth values.
#[derive(Clone, Copy)]
pub struct Mask(imp::I);

macro_rules! op {
    ($($op:ident $f:ident;)*) => {$(
        impl $op for F4 {
            type Output = F4;
            #[inline(always)]
            fn $f(self, o: F4) -> F4 {
                F4(imp::$f(self.0, o.0))
            }
        }
        impl $op<f32> for F4 {
            type Output = F4;
            #[inline(always)]
            fn $f(self, o: f32) -> F4 {
                F4(imp::$f(self.0, imp::splat(o)))
            }
        }
        impl $op<F4> for f32 {
            type Output = F4;
            #[inline(always)]
            fn $f(self, o: F4) -> F4 {
                F4(imp::$f(imp::splat(self), o.0))
            }
        }
    )*};
}
op! { Add add; Sub sub; Mul mul; Div div; }

impl Neg for F4 {
    type Output = F4;
    #[inline(always)]
    fn neg(self) -> F4 {
        0.0 - self
    }
}

impl From<f32> for F4 {
    #[inline(always)]
    fn from(v: f32) -> F4 {
        F4(imp::splat(v))
    }
}

impl Mask {
    #[inline(always)]
    pub fn select(self, yes: impl Into<F4>, no: impl Into<F4>) -> F4 {
        F4(imp::select(self.0, yes.into().0, no.into().0))
    }

    #[inline(always)]
    pub fn and(self, o: Mask) -> Mask {
        Mask(imp::and(self.0, o.0))
    }

    #[inline(always)]
    pub fn any(self) -> bool {
        imp::any(self.0)
    }
}

impl F4 {
    #[inline(always)]
    pub fn load(a: &[f32; 4]) -> F4 {
        F4(imp::load(a))
    }

    /// Values `i..i + 4` of `s`; those past its end repeat the last.
    #[inline(always)]
    pub fn at(s: &[f32], i: usize) -> F4 {
        match s[i..].first_chunk::<4>() {
            Some(a) => F4::load(a),
            None => F4::load(&std::array::from_fn(|k| s[(i + k).min(s.len() - 1)])),
        }
    }

    /// The three channels of interleaved pixels `i..i + 4` of `s`; those past its end repeat the
    /// last.
    #[inline(always)]
    pub fn px_at(s: &[f32], i: usize) -> [F4; 3] {
        match s[3 * i..].first_chunk::<12>() {
            Some(a) => F4::px(a),
            None => {
                let last = s.len() / 3 - 1;
                F4::px(&std::array::from_fn(|k| {
                    s[(i + k / 3).min(last) * 3 + k % 3]
                }))
            }
        }
    }

    #[inline(always)]
    pub fn px(a: &[f32; 12]) -> [F4; 3] {
        // written out: `array::map` is not always inlined, and a call here costs more than the load
        let [r, g, b] = imp::load3(a);
        [F4(r), F4(g), F4(b)]
    }

    #[inline(always)]
    pub fn put_px(v: [F4; 3], a: &mut [f32; 12]) {
        imp::store3([v[0].0, v[1].0, v[2].0], a)
    }

    #[inline(always)]
    pub fn put(self, a: &mut [f32; 4]) {
        imp::store(self.0, a)
    }

    #[inline(always)]
    pub fn array(self) -> [f32; 4] {
        let mut a = [0.0; 4];
        imp::store(self.0, &mut a);
        a
    }

    /// `self * b + c`
    #[inline(always)]
    pub fn mul_add(self, b: impl Into<F4>, c: impl Into<F4>) -> F4 {
        F4(imp::fma(self.0, b.into().0, c.into().0))
    }

    #[inline(always)]
    pub fn min(self, o: impl Into<F4>) -> F4 {
        F4(imp::min(self.0, o.into().0))
    }

    #[inline(always)]
    pub fn max(self, o: impl Into<F4>) -> F4 {
        F4(imp::max(self.0, o.into().0))
    }

    #[inline(always)]
    pub fn clamp(self, lo: f32, hi: f32) -> F4 {
        self.max(lo).min(hi)
    }

    #[inline(always)]
    pub fn sqrt(self) -> F4 {
        F4(imp::sqrt(self.0))
    }

    #[inline(always)]
    pub fn abs(self) -> F4 {
        F4(imp::from_bits(imp::and(
            imp::bits(self.0),
            imp::isplat(i32::MAX),
        )))
    }

    #[inline(always)]
    pub fn copysign(self, sign: F4) -> F4 {
        let s = imp::and(imp::bits(sign.0), imp::isplat(i32::MIN));
        F4(imp::from_bits(imp::or(imp::bits(self.abs().0), s)))
    }

    #[inline(always)]
    pub fn le(self, o: impl Into<F4>) -> Mask {
        Mask(imp::le(self.0, o.into().0))
    }

    #[inline(always)]
    pub fn lt(self, o: impl Into<F4>) -> Mask {
        Mask(imp::lt(self.0, o.into().0))
    }

    /// Whole parts of values of 0 and up, as indices, and as values.
    #[inline(always)]
    pub fn floor_index(self) -> ([i32; 4], F4) {
        let i = imp::to_int(self.0);
        (imp::ints(i), F4(imp::to_float(i)))
    }

    /// log2 of positive normal values, within 5e-7.
    #[inline(always)]
    pub fn log2(self) -> F4 {
        let b = imp::bits(self.0);
        // the exponent that leaves a mantissa from sqrt(1/2) to sqrt(2)
        let e = imp::sar23(imp::isub(b, imp::isplat(0x3f35_04f3)));
        let m = F4(imp::from_bits(imp::isub(b, imp::shl23(e))));
        let s = (m - 1.0) / (m + 1.0);
        let z = s * s;
        // 2 / ln 2 atanh(s)
        let p = z
            .mul_add(0.320_598_9, 0.412_198_6)
            .mul_add(z, 0.577_078)
            .mul_add(z, 0.961_796_7)
            .mul_add(z, 2.885_39);
        s.mul_add(p, F4(imp::to_float(e)))
    }

    /// 2^x, within 2e-7 of its value; x is kept from -126 to 127.
    #[inline(always)]
    pub fn exp2(self) -> F4 {
        // adding this leaves the nearest whole number in the low bits
        const SHIFT: f32 = 12_582_912.0;
        let x = self.clamp(-126.0, 127.0);
        let t = x + SHIFT;
        let f = x - (t - SHIFT);
        let p = f
            .mul_add(1.525_273_4e-5, 1.540_353e-4)
            .mul_add(f, 1.333_355_8e-3)
            .mul_add(f, 9.618_129e-3)
            .mul_add(f, 5.550_411e-2)
            .mul_add(f, 0.240_226_5)
            .mul_add(f, std::f32::consts::LN_2)
            .mul_add(f, 1.0);
        F4(imp::from_bits(imp::iadd(
            imp::shl23(imp::bits(t.0)),
            imp::bits(p.0),
        )))
    }

    /// `self`^`e` for positive normal values.
    #[inline(always)]
    pub fn powf(self, e: impl Into<F4>) -> F4 {
        (self.log2() * e.into()).exp2()
    }

    /// Cube root, negatives included: a guess from the exponent and two Halley steps. Values
    /// under 1e-30 give 0.
    #[inline(always)]
    pub fn cbrt(self) -> F4 {
        let a = self.abs();
        let third = imp::to_int((F4(imp::to_float(imp::bits(a.0))) * (1.0 / 3.0)).0);
        let mut y = F4(imp::from_bits(imp::iadd(third, imp::isplat(709_921_077))));
        for _ in 0..2 {
            let y3 = y * y * y;
            y = y * ((y3 + a + a) / (y3 + y3 + a));
        }
        a.lt(1e-30).select(0.0, y).copysign(self)
    }

    /// Angle of the point (`x`, `self`), from -pi to pi, within 4e-7.
    #[inline(always)]
    pub fn atan2(self, x: F4) -> F4 {
        use std::f32::consts::{FRAC_PI_2, PI};
        let (ax, ay) = (x.abs(), self.abs());
        let a = ax.min(ay) / ax.max(ay).max(f32::MIN_POSITIVE);
        let z = a * a;
        // Abramowitz and Stegun 4.4.49
        let r = z
            .mul_add(0.002_866_225_7, -0.016_165_737)
            .mul_add(z, 0.042_909_614)
            .mul_add(z, -0.075_289_64)
            .mul_add(z, 0.106_562_64)
            .mul_add(z, -0.142_089)
            .mul_add(z, 0.199_935_51)
            .mul_add(z, -0.333_331_45)
            .mul_add(z, 1.0)
            * a;
        let r = ax.lt(ay).select(FRAC_PI_2 - r, r);
        x.lt(0.0).select(PI - r, r).copysign(self)
    }

    /// The angle less whole turns, from -pi to pi.
    #[inline(always)]
    pub fn wrap_angle(self) -> F4 {
        const SHIFT: f32 = 12_582_912.0;
        let n = self.mul_add(0.5 * std::f32::consts::FRAC_1_PI, SHIFT) - SHIFT;
        n.mul_add(-std::f32::consts::TAU, self)
    }

    /// sin and cos of angles up to a few turns.
    #[inline(always)]
    pub fn sin_cos(self) -> (F4, F4) {
        use std::f32::consts::{FRAC_1_PI, PI};
        // the nearest whole number of half-turns, whose parity is the sign
        const SHIFT: f32 = 12_582_912.0;
        let t = self.mul_add(FRAC_1_PI, SHIFT);
        let n = t - SHIFT;
        let r = n.mul_add(-PI, self);
        let r = n.mul_add(8.742_278e-8, r);
        let z = r * r;
        let s = z
            .mul_add(-2.505_076e-8, 2.755_731_4e-6)
            .mul_add(z, -1.984_127e-4)
            .mul_add(z, 8.333_333e-3)
            .mul_add(z, -0.166_666_67)
            .mul_add(z, 1.0)
            * r;
        let c = z
            .mul_add(2.087_675_7e-9, -2.755_732e-7)
            .mul_add(z, 2.480_158_7e-5)
            .mul_add(z, -1.388_888_9e-3)
            .mul_add(z, 4.166_666_8e-2)
            .mul_add(z, -0.5)
            .mul_add(z, 1.0);
        let odd = F4(imp::to_float(imp::and(imp::bits(t.0), imp::isplat(1))));
        let k = 1.0 - (odd + odd);
        (s * k, c * k)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn worst(
        range: (f32, f32),
        relative: bool,
        f: impl Fn(F4) -> F4,
        want: impl Fn(f64) -> f64,
    ) -> f64 {
        const STEPS: usize = 1 << 20;
        let x = |i: usize| range.0 + (range.1 - range.0) * i as f32 / STEPS as f32;
        (0..STEPS).step_by(4).fold(0.0, |m, i| {
            let v: [f32; 4] = std::array::from_fn(|k| x(i + k));
            let got = f(F4::load(&v)).array();
            (0..4).fold(m, |m: f64, k| {
                let w = want(v[k] as f64);
                m.max((got[k] as f64 - w).abs() / if relative { w.abs() } else { 1.0 })
            })
        })
    }

    #[test]
    fn functions_match_the_exact_ones() {
        assert!(worst((1e-3, 60.0), false, F4::log2, f64::log2) < 5e-7);
        assert!(worst((-20.0, 20.0), true, F4::exp2, f64::exp2) < 3e-7);
        assert!(worst((-3.0, 3.0), true, F4::cbrt, f64::cbrt) < 3e-7);
        assert!(worst((0.01, 1.0), true, |v| v.powf(2.4), |v| v.powf(2.4)) < 2e-6);
        assert!(worst((-13.0, 13.0), false, |v| v.sin_cos().0, f64::sin) < 1e-6);
        assert!(worst((-13.0, 13.0), false, |v| v.sin_cos().1, f64::cos) < 1e-6);
        for (c, s) in [(2.0, 0.0), (-3.0, 0.0), (0.0, 1.0), (0.0, -1.0), (0.0, 0.0)] {
            let got = F4::from(s).atan2(F4::from(c)).array()[0];
            assert!((got - f32::atan2(s, c)).abs() < 4e-7);
        }
        let turn = |v: F4| {
            let (s, c) = v.sin_cos();
            s.atan2(c)
        };
        assert!(worst((-3.1, 3.1), false, turn, |v| v) < 1.5e-6);
        assert!(worst((-3.1, 3.1), false, |v| (v + 12.566_371).wrap_angle(), |v| v) < 3e-6);
        assert_eq!(F4::from(0.0).cbrt().array(), [0.0; 4]);
    }

    #[test]
    fn pixels_load_and_store_by_channel() {
        let a: [f32; 12] = std::array::from_fn(|i| i as f32);
        let v = F4::px(&a);
        assert_eq!(
            v.map(F4::array),
            [0.0, 1.0, 2.0].map(|c| [c, c + 3.0, c + 6.0, c + 9.0])
        );
        let mut b = [0.0; 12];
        F4::put_px(v, &mut b);
        assert_eq!(a, b);
        assert_eq!(F4::at(&a, 10).array(), [10.0, 11.0, 11.0, 11.0]);
        assert_eq!(F4::px_at(&a, 3)[1].array(), [10.0; 4]);
    }
}
