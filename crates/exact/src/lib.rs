//! Matrix-vector products computed in integers from the stored bytes to one
//! final rounding.
//!
//! A floating-point product of the same weights and the same input differs
//! between machines: the order of a sum and the width of each step are the
//! hardware's. That is why a re-run on another device proves nothing about an
//! answer. Here no floating-point operation is used at all:
//!
//! 1. Every stored number is read as the exact integer pair it stands for:
//!    an IEEE `f32` or half is `mantissa * 2^exponent` with both integers, read
//!    from its bits ([`Dyadic`]). Nothing is rounded on reading.
//! 2. The input is scaled by one power of two onto the integers -127 to 127,
//!    each rounded to the nearest, ties to even, by integer shifts
//!    ([`quantise`]). This is the one approximation, and its bound is stated
//!    there.
//! 3. Each group's sum of products is taken by `uor-matmul`, an `i32` at most
//!    `32 * 8 * 127` (q4) or `128 * 127` (ternary) in magnitude.
//! 4. A row's groups are combined exactly in `uor-matmul`'s complete
//!    register (`Complete`): each sum times its scale's mantissa is placed at
//!    its scale's exponent less the input's, with every bit kept ([`Row`]).
//! 5. The row is rounded once to the nearest binary32, ties to even, by reading
//!    the register's leading bits and its sticky bit and building the binary32
//!    bit pattern ([`round_to_binary32`]).
//!
//! The crate has no floating-point type at all: it takes the input as binary32
//! bit patterns and returns the outputs as binary32 bit patterns, and works in
//! integers between. Every step has one stated result, so the output has the
//! same bits on every machine: natively and in the WebAssembly module the page
//! loads.
//!
//! The weight layouts are the engine's own, read with no repack:
//!
//! - q4: four-bit codes, weight `g` at bits `4 * (g % 2)` of byte `g / 2`, a
//!   weight being its code less eight, then one scale per 32 weights, `f32` or
//!   `f16`. This is ONNX's `MatMulNBits` at four bits, block 32, no zero point.
//! - ternary: a sign plane and a nonzero plane of one bit per weight (bit `g`
//!   least significant first, sign 1 meaning +1), then one `f32` scale per 128
//!   weights. This is Bonsai's layout.
//! - `MatMulNBits` at four bits ([`Q4Matrix`]): any block in [`Q4_BLOCKS`], the
//!   last block of a row padded, binary32 or half scales, and zero points
//!   absent (8) or packed four bits to a block.
//! - dense binary32, half and bfloat16 weights, as ONNX `MatMul` stores its
//!   second input ([`Dense`]).
//!
//! A format with no codec here is refused by name ([`ExactError::NoExactCodec`],
//! [`initializer_codec`], [`matmulnbits_codec`]), never run approximately.

#![forbid(unsafe_code)]
// R5: this crate fails only as `model/failures.toml` lists, and never by
// `unwrap`, `expect` or `panic!`. `audit-limits` checks these stay; `just lint`
// enforces them.
#![forbid(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use uor_matmul::codec::Offset;
use uor_matmul::core_types::{Bnd, Complete};
use uor_matmul::{dot_ref, Alphabet, Codec, Full, Grid};

/// One weight or input value: an `i8`, admitted whole.
type Value = Alphabet<i8, Full<i8>>;

/// The largest magnitude an input is scaled onto.
pub const INPUT_LIMIT: i8 = 127;

/// Weights in one q4 scale group.
pub const Q4_GROUP: usize = 32;

/// Weights in one ternary scale group.
pub const TERNARY_GROUP: usize = 128;

/// The lowest power of two a row's register holds. A row's terms are a group
/// sum (below `2^15`) times a scale's mantissa (below `2^24`), placed at the
/// scale's exponent (`-149` to `127`) less the input's power (`-121` to
/// `155`, from the largest and the smallest finite binary32 input). Every bit
/// of every term, and of their sum over fewer than `2^32` groups, therefore
/// lies between `2^-304` and `2^345`.
const ROW_MIN_EXP: i32 = -320;

/// The register's 64-bit limbs: 768 bits from `2^-320`, past `2^345`.
const ROW_LIMBS: usize = 12;

/// One row's exact value: `uor-matmul`'s complete register at the width above.
pub type Row = Complete<ROW_LIMBS, ROW_MIN_EXP>;

/// The four-bit codes 0 to 15 stand for -8 to 7.
const Q4_TABLE: [Value; 16] = [
    Value::of(-8),
    Value::of(-7),
    Value::of(-6),
    Value::of(-5),
    Value::of(-4),
    Value::of(-3),
    Value::of(-2),
    Value::of(-1),
    Value::of(0),
    Value::of(1),
    Value::of(2),
    Value::of(3),
    Value::of(4),
    Value::of(5),
    Value::of(6),
    Value::of(7),
];

/// A ternary weight's two bits as one code, `nonzero + 2 * sign`.
const TERNARY_TABLE: [Value; 4] = [Value::of(0), Value::of(-1), Value::of(0), Value::of(1)];

/// Why a product could not be taken.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExactError {
    /// `FL-50`: an input is not a finite number.
    InputNotFinite,
    /// `FL-51`: the row length is not a whole number of scale groups.
    GroupMisaligned,
    /// `FL-52`: a buffer is not the length the shape implies.
    LengthMismatch,
    /// `FL-53`: a stored scale or weight is not a finite number.
    ScaleNotFinite,
    /// `FL-54`: the stored format has no exact codec here, so it is refused
    /// rather than run approximately.
    NoExactCodec,
    /// : a config number is not a decimal decision 49 reads, is past
    /// its range, or is not the whole number it must be.
    DecimalRefused,
}

/// A number that is exactly `mantissa * 2^exponent`. Read from a float, the
/// mantissa is odd, or zero with exponent 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dyadic {
    /// The integer the power of two multiplies.
    pub mantissa: i128,
    /// The power of two.
    pub exponent: i32,
}

/// A float's sign, significand and exponent, as `width` describes it.
struct Format {
    fraction_bits: u32,
    exponent_bits: u32,
    bias: i32,
}

const BINARY32: Format = Format {
    fraction_bits: 23,
    exponent_bits: 8,
    bias: 127,
};

const BFLOAT16: Format = Format {
    fraction_bits: 7,
    exponent_bits: 8,
    bias: 127,
};

const BINARY16: Format = Format {
    fraction_bits: 10,
    exponent_bits: 5,
    bias: 15,
};

impl Format {
    /// The exact number `bits` stands for, or `None` for an infinity or NaN.
    fn read(&self, bits: u32) -> Option<Dyadic> {
        let fraction = bits & ((1 << self.fraction_bits) - 1);
        let biased = (bits >> self.fraction_bits) & ((1 << self.exponent_bits) - 1);
        let negative = (bits >> (self.fraction_bits + self.exponent_bits)) & 1 == 1;
        let lowest = 1 - self.bias - self.fraction_bits as i32;
        let (magnitude, exponent) = if biased == (1 << self.exponent_bits) - 1 {
            return None;
        } else if biased == 0 {
            // Subnormal: the fraction counts units of the smallest step.
            (fraction, lowest)
        } else {
            (
                fraction | (1 << self.fraction_bits),
                lowest + biased as i32 - 1,
            )
        };
        // Odd, or zero: a row's span is then counted from the bits each
        // scale really has, not from its stored width.
        let (magnitude, exponent) = if magnitude == 0 {
            (0, 0)
        } else {
            let zeros = magnitude.trailing_zeros();
            (magnitude >> zeros, exponent + zeros as i32)
        };
        let magnitude = i128::from(magnitude);
        Some(Dyadic {
            mantissa: if negative { -magnitude } else { magnitude },
            exponent,
        })
    }
}

/// `magnitude / 2^shift`, rounded to the nearest integer, ties to even.
fn shift_right_even(magnitude: u128, shift: u32) -> u128 {
    if shift == 0 {
        return magnitude;
    }
    if shift > 128 {
        return 0;
    }
    let kept = if shift == 128 { 0 } else { magnitude >> shift };
    let dropped = magnitude - if shift == 128 { 0 } else { kept << shift };
    let half = 1u128 << (shift - 1);
    if dropped > half || (dropped == half && kept & 1 == 1) {
        kept + 1
    } else {
        kept
    }
}

/// How many bits `magnitude` needs.
fn bits_of(magnitude: u128) -> u32 {
    128 - magnitude.leading_zeros()
}

impl Dyadic {
    /// Reads an IEEE binary32 bit pattern.
    #[must_use]
    pub fn from_binary32(bits: u32) -> Option<Self> {
        BINARY32.read(bits)
    }

    /// Reads an IEEE half bit pattern.
    #[must_use]
    pub fn from_binary16(bits: u16) -> Option<Self> {
        BINARY16.read(u32::from(bits))
    }

    /// Reads a bfloat16 bit pattern.
    #[must_use]
    pub fn from_bfloat16(bits: u16) -> Option<Self> {
        BFLOAT16.read(u32::from(bits))
    }
}

/// The binary32 bit pattern nearest a row's exact value, ties to even, with
/// infinity past the largest finite one and `+0` for zero.
///
/// The leading one fixes the exponent; the 24 bits from it (fewer below the
/// normal range, whose last bit stands for `2^-149`) are the significand; the
/// bit after them and whether any bit below that is set decide the one
/// rounding.
#[must_use]
pub fn round_to_binary32(row: &Row) -> u32 {
    const INFINITY: u32 = 0x7f80_0000;
    let Some(high) = row.magnitude_high_bit() else {
        return 0;
    };
    let sign = if row.is_negative() { 1u32 << 31 } else { 0 };
    // The value lies in [2^top, 2^(top + 1)).
    let top = ROW_MIN_EXP + high as i32;
    if top > 127 {
        return sign | INFINITY;
    }
    // The power of two the last significand bit stands for, and its bit.
    let unit = (top - 23).max(-149);
    let last = (unit - ROW_MIN_EXP) as u32;
    // A finite result's leading one is at most bit 447, inside the register's
    // twelve limbs, so the magnitude read once is the whole magnitude: the
    // significand is one window of it, where it was read a bit at a time
    // with the magnitude formed again for each
    // ([`round_to_binary32_reference`] in the tests).
    let magnitude = row.magnitude();
    // A value below the smallest subnormal has no bit at or above `last`.
    let mut significand = if last > high {
        0
    } else {
        magnitude.window(last, high - last + 1) as u32
    };
    // Below the register's floor nothing is set, so `last` is at least 1 here.
    let guard = last > 0 && magnitude.bit(last - 1);
    let sticky = last > 1 && magnitude.any_below(last - 1);
    if guard && (sticky || significand % 2 == 1) {
        significand += 1;
    }
    // A subnormal's bits are its significand (field 0). A normal significand
    // carries its leading 2^23, which adds one to the field, and one that
    // rounded up to 2^24 carries once more: both are this addition, and a
    // carry past the largest field is infinity.
    let bits = (((unit + 149) as u32) << 23) + significand;
    if bits >= INFINITY {
        return sign | INFINITY;
    }
    sign | bits
}

/// The register's rounding as it was first written, its significand read a
/// bit at a time: what [`round_to_binary32`] is checked equal to.
#[cfg(test)]
fn round_to_binary32_reference(row: &Row) -> u32 {
    const INFINITY: u32 = 0x7f80_0000;
    let Some(high) = row.magnitude_high_bit() else {
        return 0;
    };
    let sign = if row.is_negative() { 1u32 << 31 } else { 0 };
    // The value lies in [2^top, 2^(top + 1)).
    let top = ROW_MIN_EXP + high as i32;
    if top > 127 {
        return sign | INFINITY;
    }
    // The power of two the last significand bit stands for, and its bit.
    let unit = (top - 23).max(-149);
    let last = (unit - ROW_MIN_EXP) as u32;
    let mut significand = 0u32;
    for bit in (last..=high).rev() {
        significand = significand * 2 + u32::from(row.magnitude_bit(bit));
    }
    // Below the register's floor nothing is set, so `last` is at least 1 here.
    let guard = last > 0 && row.magnitude_bit(last - 1);
    let sticky = last > 1 && row.magnitude_any_below(last - 1);
    if guard && (sticky || significand % 2 == 1) {
        significand += 1;
    }
    // A subnormal's bits are its significand (field 0). A normal significand
    // carries its leading 2^23, which adds one to the field, and one that
    // rounded up to 2^24 carries once more: both are this addition, and a
    // carry past the largest field is infinity.
    let bits = (((unit + 149) as u32) << 23) + significand;
    if bits >= INFINITY {
        return sign | INFINITY;
    }
    sign | bits
}

/// A decimal's text as `Kernel.Config` reads it (decision 49): digits, an
/// optional fraction after `.`, an optional exponent after `e` or `E` with an
/// optional sign. The value is `mantissa * 10^up / 10^down`.
struct Decimal {
    mantissa: u64,
    up: u32,
    down: u32,
}

/// The longest text decision 49 reads.
pub const DECIMAL_TEXT: usize = 40;

/// Reads a decimal as the kernel's scan does, phase by phase: 0 the whole
/// digits, 1 the fraction, 2 just after the `e`, 3 the exponent's digits.
fn read_decimal(text: &[u8]) -> Result<Decimal, ExactError> {
    if text.is_empty() || text.len() > DECIMAL_TEXT {
        return Err(ExactError::DecimalRefused);
    }
    let (mut phase, mut mantissa, mut places, mut negative) = (0u8, 0u64, 0u32, false);
    let (mut exponent, mut digits, mut written) = (0u32, 0u32, 0u32);
    for &c in text {
        let digit = c.is_ascii_digit();
        if digit && phase <= 1 {
            if mantissa >= 922_337_203_685_477_580 {
                return Err(ExactError::DecimalRefused);
            }
            mantissa = mantissa * 10 + u64::from(c - b'0');
            places += u32::from(phase == 1);
            digits += 1;
        } else if c == b'.' && phase == 0 {
            phase = 1;
        } else if matches!(c, b'e' | b'E') && phase <= 1 && digits >= 1 {
            phase = 2;
        } else if matches!(c, b'+' | b'-') && phase == 2 {
            negative = c == b'-';
            phase = 3;
        } else if digit && (2..=3).contains(&phase) && exponent < 100 {
            exponent = exponent * 10 + u32::from(c - b'0');
            written += 1;
            phase = 3;
        } else {
            return Err(ExactError::DecimalRefused);
        }
    }
    if digits == 0 || phase == 2 || (phase == 3 && written == 0) {
        return Err(ExactError::DecimalRefused);
    }
    let (up, down) = if negative {
        (0, places + exponent)
    } else {
        (
            exponent.saturating_sub(places),
            places.saturating_sub(exponent),
        )
    };
    Ok(Decimal { mantissa, up, down })
}

impl Decimal {
    /// `mantissa * 10^up`, when it is below 2^63.
    fn fed(&self) -> Result<u64, ExactError> {
        if self.mantissa == 0 {
            return Ok(0);
        }
        10u64
            .checked_pow(self.up)
            .filter(|_| self.up <= 18)
            .and_then(|p| self.mantissa.checked_mul(p))
            .filter(|&v| v <= i64::MAX as u64)
            .ok_or(ExactError::DecimalRefused)
    }
}

/// The binary32 bits nearest a decimal's text, ties to even, as decision 49
/// confirms them: the text's mantissa, its bits fed one at a time from the
/// top and then zeros, passes through four long divisions by at most 10^18
/// each, chained bit by bit, until 53 quotient bits stand; a remainder or an
/// unread bit left over sets the bit below them, and the one rounding is
/// [`round_to_binary32`]'s. Nothing here is a float.
///
/// # Errors
///
/// [`ExactError::DecimalRefused`] for text that is not such a decimal, for a
/// mantissa of 19 digits or more, an exponent past 999, a value past 2^63,
/// or more than 72 places below the point.
pub fn decimal_binary32(text: &[u8]) -> Result<u32, ExactError> {
    let decimal = read_decimal(text)?;
    let fed = decimal.fed()?;
    if decimal.down > 72 {
        return Err(ExactError::DecimalRefused);
    }
    let stage = |skipped: u32| 10u64.pow(decimal.down.saturating_sub(skipped).min(18));
    let divisors = [stage(0), stage(18), stage(36), stage(54)];
    let mut left = [0u64; 4];
    let (mut quotient, mut step) = (0u64, 0u32);
    while step < 420 && quotient < 1 << 52 {
        let mut bit = if step < 64 {
            (fed >> (63 - step)) & 1
        } else {
            0
        };
        for (carried, divisor) in left.iter_mut().zip(divisors) {
            let t = 2 * *carried + bit;
            bit = u64::from(t >= divisor);
            *carried = if t >= divisor { t - divisor } else { t };
        }
        quotient = 2 * quotient + bit;
        step += 1;
    }
    let unread = match step {
        0 => fed != 0,
        1..=63 => fed & ((1u64 << (64 - step)) - 1) != 0,
        _ => false,
    };
    let sticky = left.iter().any(|&r| r != 0) || unread;
    // The value is (2 quotient + sticky) * 2^(63 - step); below 2^-246 it is
    // zero, as the kernel's rounding makes it.
    let exponent = 63 - step as i32;
    if exponent < -300 {
        return Ok(0);
    }
    let mut row = Row::ZERO;
    row.add_scaled(
        u128::from(2 * quotient + u64::from(sticky)),
        exponent,
        false,
    );
    Ok(round_to_binary32(&row))
}

/// The whole number a decimal's text names, as decision 49 confirms it: the
/// mantissa times a power of ten, or divided by one that divides it exactly.
///
/// # Errors
///
/// [`ExactError::DecimalRefused`] for text that is not a decimal, a value
/// past 2^63, or one that is not whole.
pub fn decimal_whole(text: &[u8]) -> Result<u64, ExactError> {
    let decimal = read_decimal(text)?;
    let fed = decimal.fed()?;
    if fed == 0 || decimal.down == 0 {
        return Ok(fed);
    }
    let divisor = 10u64
        .checked_pow(decimal.down)
        .filter(|_| decimal.down <= 18);
    match divisor {
        Some(d) if fed % d == 0 => Ok(fed / d),
        _ => Err(ExactError::DecimalRefused),
    }
}

/// An input vector on eight-bit integers: `codes[i] * 2^-exponent` stands for
/// the `i`-th input.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Quantised {
    codes: Vec<i8>,
    exponent: i32,
}

impl Quantised {
    /// The integer codes.
    #[must_use]
    pub fn codes(&self) -> &[i8] {
        &self.codes
    }

    /// The power of two the codes are scaled by: a code `c` stands for
    /// `c * 2^-exponent`.
    #[must_use]
    pub fn exponent(&self) -> i32 {
        self.exponent
    }
}

/// Whether `a` is larger in magnitude than `b`. Both are read from a binary32,
/// so each mantissa is below `2^24`.
fn larger(a: Dyadic, b: Dyadic) -> bool {
    let (ma, mb) = (a.mantissa.unsigned_abs(), b.mantissa.unsigned_abs());
    if mb == 0 {
        return ma != 0;
    }
    if ma == 0 {
        return false;
    }
    let (ta, tb) = (
        a.exponent + bits_of(ma) as i32,
        b.exponent + bits_of(mb) as i32,
    );
    if ta != tb {
        return ta > tb;
    }
    // Same leading power: their exponents differ by fewer than 24.
    let low = a.exponent.min(b.exponent);
    (ma << (a.exponent - low) as u32) > (mb << (b.exponent - low) as u32)
}

/// Scales `input` by one power of two onto the integers -127 to 127, each
/// rounded to the nearest, ties to even.
///
/// The power is the largest that keeps the largest input within 127, so each
/// input is off by at most half of `2^-exponent`, which is at most the largest
/// input divided by 127 (and by 254 when the largest input sets the power
/// exactly). An input of all zeros is all zero codes at exponent 0.
pub fn quantise(input: &[u32]) -> Result<Quantised, ExactError> {
    let read: Vec<Dyadic> = input
        .iter()
        .map(|&bits| Dyadic::from_binary32(bits).ok_or(ExactError::InputNotFinite))
        .collect::<Result<Vec<Dyadic>, ExactError>>()?;
    let zero = Dyadic {
        mantissa: 0,
        exponent: 0,
    };
    let largest = read
        .iter()
        .fold(zero, |m, &x| if larger(x, m) { x } else { m });
    let top = largest.mantissa.unsigned_abs();
    if top == 0 {
        return Ok(Quantised {
            codes: vec![0; input.len()],
            exponent: 0,
        });
    }
    // The largest `k` with `top * 2^k <= 127`: `top * 2^k` in [64, 128) at
    // `k = 7 - bits`, one step down if that is past 127.
    let mut k = 7 - bits_of(top) as i32;
    let past = if k >= 0 {
        top << k as u32 > 127
    } else {
        top > 127u128 << (-k) as u32
    };
    if past {
        k -= 1;
    }
    let exponent = k - largest.exponent;
    let codes = read
        .iter()
        .map(|x| {
            let magnitude = x.mantissa.unsigned_abs();
            let shift = x.exponent + exponent;
            let code = if magnitude == 0 {
                0
            } else if shift >= 0 {
                magnitude << shift as u32
            } else {
                shift_right_even(magnitude, (-shift) as u32)
            };
            // Within 127 by the choice of exponent; the bound is restated.
            let code = code.min(INPUT_LIMIT as u128) as i8;
            if x.mantissa < 0 {
                -code
            } else {
                code
            }
        })
        .collect();
    Ok(Quantised { codes, exponent })
}

/// How a q4 matrix stores its scales.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Q4Scales<'a> {
    /// One little-endian `f32` per group.
    F32(&'a [u8]),
    /// One little-endian IEEE half per group.
    F16(&'a [u8]),
}

impl Q4Scales<'_> {
    fn bytes_per_scale(self) -> usize {
        match self {
            Self::F32(_) => 4,
            Self::F16(_) => 2,
        }
    }

    fn len(self) -> usize {
        match self {
            Self::F32(bytes) | Self::F16(bytes) => bytes.len(),
        }
    }

    /// Group `group`'s scale, exactly. The caller has checked the length.
    fn at(self, group: usize) -> Result<Dyadic, ExactError> {
        let read = match self {
            Self::F32(bytes) => {
                let at = group * 4;
                let word = [bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]];
                Dyadic::from_binary32(u32::from_le_bytes(word))
            }
            Self::F16(bytes) => {
                let at = group * 2;
                Dyadic::from_binary16(u16::from_le_bytes([bytes[at], bytes[at + 1]]))
            }
        };
        read.ok_or(ExactError::ScaleNotFinite)
    }

    /// The scales of `whole.len()` groups from `first`, each as a whole number
    /// and a power of two it is worth: the value [`Self::at`] gives, with the
    /// whole number as the float stores it and not made odd, so the pass has
    /// no count of trailing zeros and no branch but the one refusal. The
    /// caller has checked the length.
    fn row_at(self, first: usize, whole: &mut [i32], power: &mut [i32]) -> Result<(), ExactError> {
        let (bytes, width, format) = match self {
            Self::F32(bytes) => (bytes, 4, &BINARY32),
            Self::F16(bytes) => (bytes, 2, &BINARY16),
        };
        let fraction_mask = (1u32 << format.fraction_bits) - 1;
        let exponent_mask = (1u32 << format.exponent_bits) - 1;
        let lowest = 1 - format.bias - format.fraction_bits as i32;
        let mut not_finite = false;
        for ((stored, whole), power) in bytes[first * width..]
            .chunks_exact(width)
            .zip(whole.iter_mut())
            .zip(power.iter_mut())
        {
            let bits = if width == 2 {
                u32::from(u16::from_le_bytes([stored[0], stored[1]]))
            } else {
                u32::from_le_bytes([stored[0], stored[1], stored[2], stored[3]])
            };
            let biased = (bits >> format.fraction_bits) & exponent_mask;
            not_finite |= biased == exponent_mask;
            let hidden = u32::from(biased != 0) << format.fraction_bits;
            let magnitude = ((bits & fraction_mask) | hidden) as i32;
            let sign = -((bits >> (format.fraction_bits + format.exponent_bits)) as i32 & 1);
            *whole = (magnitude ^ sign) - sign;
            *power = lowest + biased.max(1) as i32 - 1;
        }
        if not_finite {
            return Err(ExactError::ScaleNotFinite);
        }
        Ok(())
    }

    /// Group `group`'s scale as [`Self::at`] gives it, its whole number in an
    /// `i32`: a half's has at most 11 bits and a binary32's at most 24, so
    /// neither needs the `i128` a [`Dyadic`] carries. The caller has checked
    /// the length.
    fn narrow_at(self, group: usize) -> Result<(i32, i32), ExactError> {
        let (bits, format) = match self {
            Self::F32(bytes) => {
                let at = group * 4;
                let word = [bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]];
                (u32::from_le_bytes(word), &BINARY32)
            }
            Self::F16(bytes) => {
                let at = group * 2;
                (
                    u32::from(u16::from_le_bytes([bytes[at], bytes[at + 1]])),
                    &BINARY16,
                )
            }
        };
        let fraction = bits & ((1 << format.fraction_bits) - 1);
        let biased = (bits >> format.fraction_bits) & ((1 << format.exponent_bits) - 1);
        let negative = (bits >> (format.fraction_bits + format.exponent_bits)) & 1 == 1;
        let lowest = 1 - format.bias - format.fraction_bits as i32;
        if biased == (1 << format.exponent_bits) - 1 {
            return Err(ExactError::ScaleNotFinite);
        }
        let (magnitude, exponent) = if biased == 0 {
            (fraction, lowest)
        } else {
            (
                fraction | (1 << format.fraction_bits),
                lowest + biased as i32 - 1,
            )
        };
        if magnitude == 0 {
            return Ok((0, 0));
        }
        let zeros = magnitude.trailing_zeros();
        let whole = (magnitude >> zeros) as i32;
        Ok((
            if negative { -whole } else { whole },
            exponent + zeros as i32,
        ))
    }
}

/// The exact sum of products of each group of a q4 row with the input codes,
/// row after row, group after group.
pub fn q4_group_sums(
    input: &Quantised,
    codes: &[u8],
    rows: usize,
    columns: usize,
) -> Result<Vec<i64>, ExactError> {
    if !columns.is_multiple_of(Q4_GROUP) {
        return Err(ExactError::GroupMisaligned);
    }
    if input.codes.len() != columns || codes.len() != rows * columns / 2 {
        return Err(ExactError::LengthMismatch);
    }
    let grid = Grid::<'_, i8, Full<i8>, 16>::new(&Q4_TABLE);
    let activations = uor_matmul::as_alphabet_full(&input.codes);
    let mut weights = [Value::of(0); Q4_GROUP];
    let mut sums = Vec::with_capacity(rows * columns / Q4_GROUP);
    for row in 0..rows {
        for group in 0..columns / Q4_GROUP {
            let first = row * columns + group * Q4_GROUP;
            for (i, weight) in weights.iter_mut().enumerate() {
                let g = first + i;
                // Low nibble first, as `uor-matmul`'s `Packed` reads a byte.
                let nibble = (codes[g / 2] >> (4 * (g % 2))) & 0x0f;
                *weight = grid.decode_element(u16::from(nibble), 0);
            }
            let start = group * Q4_GROUP;
            let sum = dot_ref(&activations[start..start + Q4_GROUP], &weights);
            sums.push(sum as i64);
        }
    }
    Ok(sums)
}

/// The exact sum of products of each group of a ternary row with the input
/// codes, row after row, group after group.
pub fn ternary_group_sums(
    input: &Quantised,
    signs: &[u8],
    nonzeros: &[u8],
    rows: usize,
    columns: usize,
) -> Result<Vec<i64>, ExactError> {
    if !columns.is_multiple_of(TERNARY_GROUP) {
        return Err(ExactError::GroupMisaligned);
    }
    let plane = rows * columns / 8;
    if input.codes.len() != columns || signs.len() != plane || nonzeros.len() != plane {
        return Err(ExactError::LengthMismatch);
    }
    let grid = Grid::<'_, i8, Full<i8>, 4>::new(&TERNARY_TABLE);
    let activations = uor_matmul::as_alphabet_full(&input.codes);
    let mut weights = [Value::of(0); TERNARY_GROUP];
    let mut sums = Vec::with_capacity(rows * columns / TERNARY_GROUP);
    for row in 0..rows {
        for group in 0..columns / TERNARY_GROUP {
            let first = row * columns + group * TERNARY_GROUP;
            for (i, weight) in weights.iter_mut().enumerate() {
                let g = first + i;
                let bit = |plane: &[u8]| u16::from((plane[g / 8] >> (g % 8)) & 1);
                *weight = grid.decode_element(bit(nonzeros) + 2 * bit(signs), 0);
            }
            let start = group * TERNARY_GROUP;
            let sum = dot_ref(&activations[start..start + TERNARY_GROUP], &weights);
            sums.push(sum as i64);
        }
    }
    Ok(sums)
}

/// One row's exact value from its group sums and its groups' scales: the sum
/// of each group sum times its scale, times `2^-input_exponent`, held in the
/// complete register with every bit.
///
/// When every term, shifted to the row's smallest scale exponent, fits so that
/// their sum stays inside `i128`, the terms are added there and the total is
/// placed once; otherwise each term is placed on its own. The value is the
/// same either way.
#[must_use]
pub fn exact_row(sums: &[i64], scales: &[Dyadic], input_exponent: i32) -> Row {
    let terms: Vec<(i128, i32)> = sums
        .iter()
        .zip(scales)
        // A group sum is below 2^20 and a mantissa below 2^24: inside i128.
        .map(|(&sum, scale)| (i128::from(sum) * scale.mantissa, scale.exponent))
        .filter(|&(product, _)| product != 0)
        .collect();
    let mut row = Row::ZERO;
    let Some(lowest) = terms.iter().map(|&(_, e)| e).min() else {
        return row;
    };
    let carry = i64::from(bits_of(terms.len() as u128));
    let fits = terms.iter().all(|&(product, e)| {
        bits_of(product.unsigned_abs()) as i64 + i64::from(e - lowest) + carry <= 126
    });
    if fits {
        let total: i128 = terms
            .iter()
            .map(|&(product, e)| product << (e - lowest) as u32)
            .sum();
        row.add_scaled(total.unsigned_abs(), lowest - input_exponent, total < 0);
    } else {
        for &(product, e) in &terms {
            row.add_scaled(product.unsigned_abs(), e - input_exponent, product < 0);
        }
    }
    row
}

/// Each row's output from its exact group sums, rounded once to binary32.
fn rows_from(
    sums: &[i64],
    scale: impl Fn(usize) -> Result<Dyadic, ExactError>,
    groups: usize,
    exponent: i32,
) -> Result<Vec<u32>, ExactError> {
    sums.chunks(groups.max(1))
        .enumerate()
        .map(|(row, row_sums)| {
            let scales = (0..row_sums.len())
                .map(|group| scale(row * groups + group))
                .collect::<Result<Vec<Dyadic>, ExactError>>()?;
            Ok(round_to_binary32(&exact_row(row_sums, &scales, exponent)))
        })
        .collect()
}

/// A q4 matrix of `rows` by `columns` times `input`, both as binary32 bit
/// patterns: one output bit pattern per row.
pub fn q4_matvec(
    input: &[u32],
    codes: &[u8],
    scales: Q4Scales<'_>,
    rows: usize,
    columns: usize,
) -> Result<Vec<u32>, ExactError> {
    let quantised = quantise(input)?;
    let sums = q4_group_sums(&quantised, codes, rows, columns)?;
    let groups = columns / Q4_GROUP;
    if scales.len() != rows * groups * scales.bytes_per_scale() {
        return Err(ExactError::LengthMismatch);
    }
    rows_from(&sums, |g| scales.at(g), groups, quantised.exponent)
}

/// A ternary matrix of `rows` by `columns`, in its three planes, times
/// `input`, as binary32 bit patterns: one output bit pattern per row.
pub fn ternary_matvec(
    input: &[u32],
    signs: &[u8],
    nonzeros: &[u8],
    scales: &[u8],
    rows: usize,
    columns: usize,
) -> Result<Vec<u32>, ExactError> {
    let quantised = quantise(input)?;
    let sums = ternary_group_sums(&quantised, signs, nonzeros, rows, columns)?;
    let groups = columns / TERNARY_GROUP;
    if scales.len() != rows * groups * 4 {
        return Err(ExactError::LengthMismatch);
    }
    rows_from(
        &sums,
        |g| Q4Scales::F32(scales).at(g),
        groups,
        quantised.exponent,
    )
}

/// A four-bit code's unsigned value.
type Nibble = Alphabet<i8, Bnd<15>>;

/// The smallest and largest q4 block sizes with an exact codec here: the
/// powers of two `MatMulNBits` admits, up to the widest block whose sum of
/// 127 times 15 per weight stays far inside `i64`.
pub const Q4_BLOCKS: [usize; 5] = [16, 32, 64, 128, 256];

/// How a q4 matrix's zero points are stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Q4Zeros<'a> {
    /// None stored: every block's zero point is 8, as `MatMulNBits` defines.
    Eight,
    /// `MatMulNBits`' packed `uint8` zero points: per row, one four-bit zero
    /// point per block, two to a byte, low half first, a row padded to a whole
    /// byte.
    Packed(&'a [u8]),
}

/// A q4 matrix as `MatMulNBits` stores it at four bits: `rows` (its `N`) by
/// `columns` (its `K`), each row cut into blocks of `block` weights, the last
/// padded; the codes, two to a byte, low half first; one scale per block; and
/// the zero points.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Q4Matrix<'a> {
    /// The packed codes, `rows * blocks * block / 2` bytes.
    pub codes: &'a [u8],
    /// One scale per block, row after row.
    pub scales: Q4Scales<'a>,
    /// The zero points.
    pub zeros: Q4Zeros<'a>,
    /// Output rows (`N`).
    pub rows: usize,
    /// Inputs (`K`).
    pub columns: usize,
    /// Weights per block.
    pub block: usize,
}

impl Q4Matrix<'_> {
    /// Blocks in one row, the last padded.
    fn blocks(&self) -> usize {
        self.columns.div_ceil(self.block)
    }

    /// Every buffer the length the shape implies, and a block with a codec.
    fn check(&self, input: usize) -> Result<(), ExactError> {
        if !Q4_BLOCKS.contains(&self.block) {
            return Err(ExactError::NoExactCodec);
        }
        let blocks = self.blocks();
        let groups = self
            .rows
            .checked_mul(blocks)
            .ok_or(ExactError::LengthMismatch)?;
        let codes = groups
            .checked_mul(self.block / 2)
            .ok_or(ExactError::LengthMismatch)?;
        let zeros_fit = match self.zeros {
            Q4Zeros::Eight => true,
            Q4Zeros::Packed(bytes) => {
                Some(bytes.len()) == self.rows.checked_mul(blocks.div_ceil(2))
            }
        };
        if input != self.columns
            || self.codes.len() != codes
            || Some(self.scales.len()) != groups.checked_mul(self.scales.bytes_per_scale())
            || !zeros_fit
        {
            return Err(ExactError::LengthMismatch);
        }
        Ok(())
    }

    /// The zero point of block `group` of row `row`.
    fn zero(&self, row: usize, group: usize) -> i8 {
        match self.zeros {
            Q4Zeros::Eight => 8,
            Q4Zeros::Packed(bytes) => {
                let byte = bytes[row * self.blocks().div_ceil(2) + group / 2];
                ((byte >> (4 * (group % 2))) & 0x0f) as i8
            }
        }
    }
}

/// The exact sum of products of each block of a q4 matrix with the input
/// codes, row after row, block after block. Each weight is its code less its
/// block's zero point, decoded by `uor-matmul`'s `Offset` over a table of the
/// sixteen codes.
pub fn q4_block_sums(input: &Quantised, matrix: &Q4Matrix<'_>) -> Result<Vec<i64>, ExactError> {
    matrix.check(input.codes.len())?;
    // A q4 code as its unsigned value, 0 to 15, before the zero point is
    // taken. Each entry is within its bound, so no entry can be refused.
    let mut table = [Nibble::new(0).map_err(|_| ExactError::NoExactCodec)?; 16];
    for (code, entry) in (0i8..).zip(table.iter_mut()) {
        *entry = Nibble::new(code).map_err(|_| ExactError::NoExactCodec)?;
    }
    let grid = Grid::<'_, i8, Bnd<15>, 16>::new(&table);
    let activations = uor_matmul::as_alphabet_full(&input.codes);
    let blocks = matrix.blocks();
    let mut weights = vec![Value::of(0); matrix.block];
    let mut sums = Vec::with_capacity(matrix.rows * blocks);
    for row in 0..matrix.rows {
        for group in 0..blocks {
            let codec = Offset::<i8, Bnd<15>, Bnd<30>, _>::new(grid, matrix.zero(row, group))
                .ok_or(ExactError::NoExactCodec)?;
            let start = group * matrix.block;
            let used = matrix.block.min(matrix.columns - start);
            let first = (row * blocks + group) * matrix.block;
            for (i, weight) in weights.iter_mut().take(used).enumerate() {
                let g = first + i;
                let nibble = (matrix.codes[g / 2] >> (4 * (g % 2))) & 0x0f;
                *weight = Value::of(codec.decode_element(u16::from(nibble), 0).get());
            }
            let sum = dot_ref(&activations[start..start + used], &weights[..used]);
            sums.push(sum as i64);
        }
    }
    Ok(sums)
}

/// A q4 matrix times `input`, both as binary32 bit patterns: one output bit
/// pattern per row.
pub fn q4_product(input: &[u32], matrix: &Q4Matrix<'_>) -> Result<Vec<u32>, ExactError> {
    let quantised = quantise(input)?;
    let sums = q4_block_sums(&quantised, matrix)?;
    rows_from(
        &sums,
        |g| matrix.scales.at(g),
        matrix.blocks(),
        quantised.exponent,
    )
}

/// A dense weight matrix as ONNX `MatMul`'s second input stores it: `columns`
/// (its `K`) rows of `rows` (its `N`) values, row after row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dense<'a> {
    /// Little-endian binary32.
    F32(&'a [u8]),
    /// Little-endian IEEE half.
    F16(&'a [u8]),
    /// Little-endian bfloat16.
    Bf16(&'a [u8]),
}

impl Dense<'_> {
    fn bytes(self) -> (usize, usize) {
        match self {
            Self::F32(bytes) => (bytes.len(), 4),
            Self::F16(bytes) | Self::Bf16(bytes) => (bytes.len(), 2),
        }
    }

    /// Weight `at`, exactly.
    ///
    /// # Errors
    ///
    /// [`ExactError::ScaleNotFinite`] for an infinity or a NaN.
    pub fn at(self, at: usize) -> Result<Dyadic, ExactError> {
        let read = match self {
            Self::F32(bytes) => {
                let b = at * 4;
                Dyadic::from_binary32(u32::from_le_bytes([
                    bytes[b],
                    bytes[b + 1],
                    bytes[b + 2],
                    bytes[b + 3],
                ]))
            }
            Self::F16(bytes) => {
                Dyadic::from_binary16(u16::from_le_bytes([bytes[2 * at], bytes[2 * at + 1]]))
            }
            Self::Bf16(bytes) => {
                Dyadic::from_bfloat16(u16::from_le_bytes([bytes[2 * at], bytes[2 * at + 1]]))
            }
        };
        read.ok_or(ExactError::ScaleNotFinite)
    }
}

/// How a dense matrix's values lie in its bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DenseLayout {
    /// As ONNX `MatMul` stores its second input: `K` rows of `N`, so weight
    /// `(k, n)` is value `k * N + n`.
    InputMajor,
    /// `N` rows of `K`, as an embedding table is stored and as `MatMul` reads
    /// it through a `Transpose`: weight `(k, n)` is value `n * K + k`. Read in
    /// place, with no transposed copy.
    OutputMajor,
}

/// `input` times a dense weight matrix of `columns` (`K`) inputs and `rows`
/// (`N`) outputs: output `n` is the sum over `k` of input `k` times weight
/// `(k, n)`, each product an input code times the weight's exact value, held
/// in the complete register and rounded once.
pub fn dense_product(
    input: &[u32],
    weights: Dense<'_>,
    layout: DenseLayout,
    columns: usize,
    rows: usize,
) -> Result<Vec<u32>, ExactError> {
    let quantised = quantise(input)?;
    let (length, width) = weights.bytes();
    if input.len() != columns
        || Some(length) != columns.checked_mul(rows).and_then(|n| n.checked_mul(width))
    {
        return Err(ExactError::LengthMismatch);
    }
    let place = |n: usize, k: usize| match layout {
        DenseLayout::InputMajor => k * rows + n,
        DenseLayout::OutputMajor => n * columns + k,
    };
    (0..rows)
        .map(|n| {
            let row = match weights {
                Dense::F16(bytes) => half_row(
                    &quantised.codes,
                    bytes,
                    |k| place(n, k),
                    -quantised.exponent,
                )?,
                _ => {
                    let values = (0..columns)
                        .map(|k| weights.at(place(n, k)))
                        .collect::<Result<Vec<Dyadic>, ExactError>>()?;
                    wide_row(&quantised.codes, &values, -quantised.exponent)
                }
            };
            Ok(round_to_binary32(&row))
        })
        .collect()
}

/// The power of two a half's integer form counts: every finite half is an
/// integer times `2^-24`, of magnitude below `2^40`.
const HALF_UNIT: i32 = -24;

/// Products summed in `i64` before they join the `i128` total: each is below
/// `127 * 2^40 = 2^47`, so 4096 of them stay below `2^59`.
const HALF_CHUNK: usize = 4096;

/// A half as the integer it is in units of `2^-24`, or `None` for an infinity
/// or NaN. Exact for every finite half.
fn half_fixed(bits: u16) -> Option<i64> {
    let fraction = i64::from(bits & 0x3ff);
    let biased = (bits >> 10) & 0x1f;
    let magnitude = match biased {
        31 => return None,
        0 => fraction,
        _ => (fraction | 0x400) << (biased - 1),
    };
    Some(if bits & 0x8000 == 0 {
        magnitude
    } else {
        -magnitude
    })
}

/// A row of half weights times the input codes, exactly: each product summed
/// in integers in units of `2^-24`, then placed once in the register at that
/// unit times `2^shift`. The
/// value is the one each product placed on its own would give.
fn half_row(
    codes: &[i8],
    bytes: &[u8],
    at: impl Fn(usize) -> usize,
    shift: i32,
) -> Result<Row, ExactError> {
    let mut total: i128 = 0;
    for (chunk, start) in codes.chunks(HALF_CHUNK).zip((0..).step_by(HALF_CHUNK)) {
        let mut part: i64 = 0;
        for (offset, &code) in chunk.iter().enumerate() {
            let b = 2 * at(start + offset);
            let weight = half_fixed(u16::from_le_bytes([bytes[b], bytes[b + 1]]))
                .ok_or(ExactError::ScaleNotFinite)?;
            part += i64::from(code) * weight;
        }
        total += i128::from(part);
    }
    let mut row = Row::ZERO;
    row.add_scaled(total.unsigned_abs(), HALF_UNIT + shift, total < 0);
    Ok(row)
}

/// A row of weights read exactly times the input codes. When every weight,
/// shifted to the row's smallest exponent, fits in 62 bits, the products are
/// summed in `i128` and placed once; otherwise each product is placed in the
/// register on its own. Either way the value is exact and the same.
fn wide_row(codes: &[i8], values: &[Dyadic], shift: i32) -> Row {
    let lowest = values
        .iter()
        .filter(|v| v.mantissa != 0)
        .map(|v| v.exponent)
        .min()
        .unwrap_or(0);
    let fits = values.iter().all(|v| {
        v.mantissa == 0
            || bits_of(v.mantissa.unsigned_abs()) as i64 + i64::from(v.exponent - lowest) <= 62
    }) && codes.len() < 1 << 24;
    let mut row = Row::ZERO;
    if fits {
        // Each product below 2^69, fewer than 2^24 of them: below 2^93.
        let total: i128 = codes
            .iter()
            .zip(values)
            .map(|(&c, v)| i128::from(c) * (v.mantissa << (v.exponent - lowest) as u32))
            .sum();
        row.add_scaled(total.unsigned_abs(), lowest + shift, total < 0);
    } else {
        for (&code, v) in codes.iter().zip(values) {
            let product = i128::from(code) * v.mantissa;
            row.add_scaled(product.unsigned_abs(), v.exponent + shift, product < 0);
        }
    }
    row
}

/// How many bits an input code has.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Width {
    /// -127 to 127.
    Eight,
    /// -32,767 to 32,767.
    Sixteen,
}

impl Width {
    fn limit(self) -> u128 {
        match self {
            Self::Eight => 127,
            Self::Sixteen => 32_767,
        }
    }
}

/// Which inputs share one power of two.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Grouping {
    /// The whole vector, as [`quantise`] does.
    Vector,
    /// Each run of [`ACTIVATION_GROUP`] inputs, the last shorter if the vector
    /// is: one outlier then sets the step only for its own group.
    Groups,
}

/// Inputs in one activation group under [`Grouping::Groups`].
pub const ACTIVATION_GROUP: usize = 32;

/// How an input vector is put on integers: the one approximation in a
/// product, measured per model (brief step 3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Scheme {
    /// Bits per code.
    pub width: Width,
    /// Which inputs share a power of two.
    pub grouping: Grouping,
}

/// An input vector on integers under a [`Scheme`]: input `i` stands for
/// `codes[i] * 2^-exponents[i / group]`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Activations {
    codes: Vec<i16>,
    exponents: Vec<i32>,
    group: usize,
}

impl Activations {
    /// The integer codes.
    #[must_use]
    pub fn codes(&self) -> &[i16] {
        &self.codes
    }

    /// One power of two per group.
    #[must_use]
    pub fn exponents(&self) -> &[i32] {
        &self.exponents
    }

    /// Inputs per group: the vector's length under [`Grouping::Vector`].
    #[must_use]
    pub fn group(&self) -> usize {
        self.group
    }

    /// The power of two input `i` is scaled by.
    fn exponent_at(&self, i: usize) -> i32 {
        self.exponents[i / self.group.max(1)]
    }
}

/// Scales `read` by the largest power of two that keeps every value within
/// `limit`, each rounded to the nearest, ties to even: the codes and the
/// power. All zeros are zero codes at power 0.
fn scale_onto(read: &[Dyadic], limit: u128) -> (Vec<i16>, i32) {
    let zero = Dyadic {
        mantissa: 0,
        exponent: 0,
    };
    let largest = read
        .iter()
        .fold(zero, |m, &x| if larger(x, m) { x } else { m });
    let top = largest.mantissa.unsigned_abs();
    if top == 0 {
        return (vec![0; read.len()], 0);
    }
    // The largest `k` with `top * 2^k <= limit`: one step down from the `k`
    // that gives `top * 2^k` the bits of `limit`, if that is past it.
    let mut k = bits_of(limit) as i32 - bits_of(top) as i32;
    let past = if k >= 0 {
        top << k as u32 > limit
    } else {
        top > limit << (-k) as u32
    };
    if past {
        k -= 1;
    }
    let exponent = k - largest.exponent;
    let codes = read
        .iter()
        .map(|x| {
            let magnitude = x.mantissa.unsigned_abs();
            let shift = x.exponent + exponent;
            let code = if magnitude == 0 {
                0
            } else if shift >= 0 {
                magnitude << shift as u32
            } else {
                shift_right_even(magnitude, (-shift) as u32)
            };
            // Within the limit by the choice of exponent; restated.
            let code = code.min(limit) as i16;
            if x.mantissa < 0 {
                -code
            } else {
                code
            }
        })
        .collect();
    (codes, exponent)
}

/// Puts `input`, binary32 bit patterns, on integers under `scheme`: each group
/// scaled by the largest power of two that keeps it within the width's limit,
/// each value rounded to the nearest, ties to even. Each input is then off by
/// at most half its group's step, which is at most the group's largest input
/// divided by the limit.
pub fn quantise_with(input: &[u32], scheme: Scheme) -> Result<Activations, ExactError> {
    let read: Vec<Dyadic> = input
        .iter()
        .map(|&bits| Dyadic::from_binary32(bits).ok_or(ExactError::InputNotFinite))
        .collect::<Result<Vec<Dyadic>, ExactError>>()?;
    let group = match scheme.grouping {
        Grouping::Vector => read.len().max(1),
        Grouping::Groups => ACTIVATION_GROUP,
    };
    let mut codes = Vec::with_capacity(read.len());
    let mut exponents = Vec::with_capacity(read.len().div_ceil(group));
    for part in read.chunks(group) {
        let (part_codes, exponent) = scale_onto(part, scheme.width.limit());
        codes.extend(part_codes);
        exponents.push(exponent);
    }
    Ok(Activations {
        codes,
        exponents,
        group,
    })
}

/// A row's exact value from terms `(product, exponent)`, each `product *
/// 2^exponent`: summed in `i128` at the smallest exponent when every shifted
/// term fits with room for the carries, and placed once; placed term by term
/// otherwise. The value is the same either way.
fn place_terms(terms: &[(i128, i32)]) -> Row {
    let mut row = Row::ZERO;
    let Some(lowest) = terms
        .iter()
        .filter(|&&(p, _)| p != 0)
        .map(|&(_, e)| e)
        .min()
    else {
        return row;
    };
    let carry = i64::from(bits_of(terms.len() as u128));
    let fits = terms.iter().all(|&(p, e)| {
        p == 0 || bits_of(p.unsigned_abs()) as i64 + i64::from(e - lowest) + carry <= 126
    });
    if fits {
        let total: i128 = terms
            .iter()
            .filter(|&&(p, _)| p != 0)
            .map(|&(p, e)| p << (e - lowest) as u32)
            .sum();
        row.add_scaled(total.unsigned_abs(), lowest, total < 0);
    } else {
        for &(p, e) in terms {
            row.add_scaled(p.unsigned_abs(), e, p < 0);
        }
    }
    row
}

/// One wide input or weight value, admitted whole.
type Wide = Alphabet<i16, Full<i16>>;

/// An input's codes apart by place: those a byte's low half multiplies and
/// those its high half multiplies, so a unit's two halves are each multiplied
/// in one pass over its bytes.
struct Places {
    low: Vec<i16>,
    high: Vec<i16>,
    /// The sum of each unit's codes: at most 256 of sixteen bits, below 2^23.
    totals: Vec<i32>,
    /// Each unit's input power and the weight block it lies in: the same for
    /// every row, so found once for the matrix and not by a division at
    /// every unit of every row.
    powers: Vec<i32>,
    blocks: Vec<usize>,
    /// Each group of 32 codes as four vectors, for [`row_of_thirty_twos`].
    #[cfg(target_arch = "wasm32")]
    vectors: Vec<[core::arch::wasm32::v128; 4]>,
}

impl Places {
    fn of(input: &Activations, unit: usize, block: usize) -> Self {
        let unit = unit.max(1);
        let units = input.codes.len().div_ceil(unit);
        let low: Vec<i16> = input.codes.iter().step_by(2).copied().collect();
        let high: Vec<i16> = input.codes.iter().skip(1).step_by(2).copied().collect();
        Self {
            #[cfg(target_arch = "wasm32")]
            vectors: code_vectors(&low, &high),
            powers: (0..units).map(|u| input.exponent_at(u * unit)).collect(),
            blocks: (0..units).map(|u| u * unit / block.max(1)).collect(),
            low,
            high,
            totals: input
                .codes
                .chunks(unit)
                .map(|codes| codes.iter().map(|&code| i32::from(code)).sum())
                .collect(),
        }
    }
}

/// As many whole runs of sixteen bytes as `bytes`, `low` and `high` hold, each
/// byte's low half times its low code and high half times its high code,
/// added up: the sum, and how many bytes it took. The halves are the codes as
/// stored, 0 to 15; the zero point is taken off by the caller.
///
/// On WebAssembly the sixteen bytes are one vector: their halves are parted
/// by a mask and a shift, widened to sixteen bits, and each eight multiplied
/// and added in pairs by `i32x4.dot_i16x8_s`, whose pair sums are at most
/// 2 * 15 * 32768 and so exact; four such vectors a run, at most eight runs a
/// unit, stay below 2^27 a lane. The same integers as the loop that follows
/// it in [`unit_sums_row`], which takes what is left and every byte on other
/// targets.
#[cfg(target_arch = "wasm32")]
#[target_feature(enable = "simd128")]
fn sixteens(bytes: &[u8], low: &[i16], high: &[i16]) -> (i32, usize) {
    use core::arch::wasm32::{
        i16x8, i32x4_add, i32x4_dot_i16x8, i32x4_extract_lane, i32x4_splat,
        u16x8_extend_high_u8x16, u16x8_extend_low_u8x16, u8x16, u8x16_shr, u8x16_splat, v128_and,
    };
    let eight = |c: &[i16]| i16x8(c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]);
    let mask = u8x16_splat(15);
    let mut sum = i32x4_splat(0);
    let mut taken = 0;
    for ((b, l), h) in bytes
        .chunks_exact(16)
        .zip(low.chunks_exact(16))
        .zip(high.chunks_exact(16))
    {
        let run = u8x16(
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8], b[9], b[10], b[11], b[12], b[13],
            b[14], b[15],
        );
        let lows = v128_and(run, mask);
        let highs = u8x16_shr(run, 4);
        sum = i32x4_add(
            sum,
            i32x4_add(
                i32x4_add(
                    i32x4_dot_i16x8(u16x8_extend_low_u8x16(lows), eight(&l[..8])),
                    i32x4_dot_i16x8(u16x8_extend_high_u8x16(lows), eight(&l[8..])),
                ),
                i32x4_add(
                    i32x4_dot_i16x8(u16x8_extend_low_u8x16(highs), eight(&h[..8])),
                    i32x4_dot_i16x8(u16x8_extend_high_u8x16(highs), eight(&h[8..])),
                ),
            ),
        );
        taken += 16;
    }
    (
        i32x4_extract_lane::<0>(sum)
            + i32x4_extract_lane::<1>(sum)
            + i32x4_extract_lane::<2>(sum)
            + i32x4_extract_lane::<3>(sum),
        taken,
    )
}

/// Every whole group of 32 codes as four vectors of eight: the low places'
/// first and last eight, then the high places'.
#[cfg(target_arch = "wasm32")]
#[target_feature(enable = "simd128")]
fn code_vectors(low: &[i16], high: &[i16]) -> Vec<[core::arch::wasm32::v128; 4]> {
    use core::arch::wasm32::i16x8;
    let eight = |c: &[i16]| i16x8(c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]);
    low.chunks_exact(16)
        .zip(high.chunks_exact(16))
        .map(|(l, h)| {
            [
                eight(&l[..8]),
                eight(&l[8..]),
                eight(&h[..8]),
                eight(&h[8..]),
            ]
        })
        .collect()
}

/// A whole row of units of 32 with one zero point, the commonest shape: each
/// unit's sixteen bytes against its four code vectors, as [`sixteens`] takes
/// a run, with the zero point taken off by the unit's total. One call a row,
/// so the vectors stay in the machine's registers from unit to unit.
#[cfg(target_arch = "wasm32")]
#[target_feature(enable = "simd128")]
fn row_of_thirty_twos(
    bytes: &[u8],
    vectors: &[[core::arch::wasm32::v128; 4]],
    totals: &[i32],
    zero: i32,
    sums: &mut [i32],
) {
    use core::arch::wasm32::{
        i32x4_add, i32x4_dot_i16x8, i32x4_extract_lane, u16x8_extend_high_u8x16,
        u16x8_extend_low_u8x16, u8x16, u8x16_shr, u8x16_splat, v128_and,
    };
    let mask = u8x16_splat(15);
    for ((b, c), (sum, total)) in bytes
        .chunks_exact(16)
        .zip(vectors)
        .zip(sums.iter_mut().zip(totals))
    {
        let run = u8x16(
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8], b[9], b[10], b[11], b[12], b[13],
            b[14], b[15],
        );
        let lows = v128_and(run, mask);
        let highs = u8x16_shr(run, 4);
        let four = i32x4_add(
            i32x4_add(
                i32x4_dot_i16x8(u16x8_extend_low_u8x16(lows), c[0]),
                i32x4_dot_i16x8(u16x8_extend_high_u8x16(lows), c[1]),
            ),
            i32x4_add(
                i32x4_dot_i16x8(u16x8_extend_low_u8x16(highs), c[2]),
                i32x4_dot_i16x8(u16x8_extend_high_u8x16(highs), c[3]),
            ),
        );
        *sum = i32x4_extract_lane::<0>(four)
            + i32x4_extract_lane::<1>(four)
            + i32x4_extract_lane::<2>(four)
            + i32x4_extract_lane::<3>(four)
            - zero * *total;
    }
}

/// No run is taken as a vector on a target without WebAssembly's.
#[cfg(not(target_arch = "wasm32"))]
fn sixteens(_bytes: &[u8], _low: &[i16], _high: &[i16]) -> (i32, usize) {
    (0, 0)
}

/// One row's unit sums, each in an `i32`: a weight is its code less its
/// block's zero point, between -15 and 15, and a code is sixteen bits, so a
/// unit of at most 256 products stays below 2^27 in size and no lane can
/// overflow. An integer sum has one value however it is grouped, so these are
/// the sums `uor-matmul`'s `dot_ref` gives ([`q4_unit_sums_reference`] in the
/// tests), reached without a codec call per weight: each byte's low half
/// meets the code at its even place and its high half the code at the odd
/// place after it.
///
/// The caller has checked the matrix against the input's length.
fn unit_sums_row(
    input: &Activations,
    places: &Places,
    matrix: &Q4Matrix<'_>,
    row: usize,
    sums: &mut [i32],
) {
    let unit = matrix.block.min(input.group);
    let padded = matrix.blocks() * matrix.block;
    #[cfg(target_arch = "wasm32")]
    if unit == 32
        && matrix.columns.is_multiple_of(32)
        && matrix.zeros == Q4Zeros::Eight
        && places.vectors.len() == sums.len()
    {
        let first = row * padded / 2;
        row_of_thirty_twos(
            &matrix.codes[first..first + matrix.columns / 2],
            &places.vectors,
            &places.totals,
            8,
            sums,
        );
        return;
    }
    for (u, sum) in sums.iter_mut().enumerate() {
        let start = u * unit;
        let used = unit.min(matrix.columns - start);
        let zero = i32::from(matrix.zero(row, places.blocks[u]));
        let first = row * padded + start;
        *sum = if first.is_multiple_of(2) && start.is_multiple_of(2) {
            // The unit starts on a whole byte and an even place, as every
            // unit of a whole group does. A ragged unit's last byte has no
            // high half in use, and `high` is then one shorter.
            // The zero point leaves the sum: the sum of `(n - z) * c` is the
            // sum of `n * c` less `z` times the sum of `c`.
            let bytes = &matrix.codes[first / 2..first / 2 + used.div_ceil(2)];
            let low = &places.low[start / 2..start / 2 + used.div_ceil(2)];
            let high = &places.high[start / 2..start / 2 + used / 2];
            let (runs, taken) = sixteens(bytes, low, high);
            let lows: i32 = bytes[taken..]
                .iter()
                .zip(&low[taken..])
                .map(|(&byte, &code)| i32::from(byte & 0x0f) * i32::from(code))
                .sum();
            let highs: i32 = bytes[taken..]
                .iter()
                .zip(&high[taken.min(high.len())..])
                .map(|(&byte, &code)| i32::from(byte >> 4) * i32::from(code))
                .sum();
            runs + lows + highs - zero * places.totals[u]
        } else {
            // A short vector's odd unit starts mid-byte.
            (0..used)
                .map(|i| {
                    let g = first + i;
                    let nibble = (matrix.codes[g / 2] >> (4 * (g % 2))) & 0x0f;
                    (i32::from(nibble) - zero) * i32::from(input.codes[start + i])
                })
                .sum()
        };
    }
}

/// The exact sums of a q4 matrix's rows with `input`, one per unit: a unit is
/// the smaller of a weight block and an input group, so each unit has one
/// weight scale and one input power. Row after row, unit after unit.
pub fn q4_unit_sums(input: &Activations, matrix: &Q4Matrix<'_>) -> Result<Vec<i64>, ExactError> {
    matrix.check(input.codes.len())?;
    let unit = matrix.block.min(input.group);
    let units = matrix.columns.div_ceil(unit);
    let places = Places::of(input, unit, matrix.block);
    let mut row_sums = vec![0i32; units];
    let mut sums = Vec::with_capacity(matrix.rows * units);
    for row in 0..matrix.rows {
        unit_sums_row(input, &places, matrix, row, &mut row_sums);
        sums.extend(row_sums.iter().map(|&sum| i64::from(sum)));
    }
    Ok(sums)
}

/// The unit sums as they were first written, each weight decoded by
/// `uor-matmul`'s `Offset` codec and each unit summed by its `dot_ref`: what
/// [`q4_unit_sums`] is checked equal to.
#[cfg(test)]
fn q4_unit_sums_reference(
    input: &Activations,
    matrix: &Q4Matrix<'_>,
) -> Result<Vec<i64>, ExactError> {
    matrix.check(input.codes.len())?;
    let mut table = [Nibble::new(0).map_err(|_| ExactError::NoExactCodec)?; 16];
    for (code, entry) in (0i8..).zip(table.iter_mut()) {
        *entry = Nibble::new(code).map_err(|_| ExactError::NoExactCodec)?;
    }
    let grid = Grid::<'_, i8, Bnd<15>, 16>::new(&table);
    let activations = uor_matmul::as_alphabet_full(&input.codes);
    let unit = matrix.block.min(input.group);
    let blocks = matrix.blocks();
    let padded = blocks * matrix.block;
    let mut weights = vec![Wide::of(0); unit];
    let mut sums = Vec::with_capacity(matrix.rows * padded.div_ceil(unit));
    for row in 0..matrix.rows {
        for start in (0..matrix.columns).step_by(unit) {
            let group = start / matrix.block;
            let codec = Offset::<i8, Bnd<15>, Bnd<30>, _>::new(grid, matrix.zero(row, group))
                .ok_or(ExactError::NoExactCodec)?;
            let used = unit.min(matrix.columns - start);
            let first = row * padded + start;
            for (i, weight) in weights.iter_mut().take(used).enumerate() {
                let g = first + i;
                let nibble = (matrix.codes[g / 2] >> (4 * (g % 2))) & 0x0f;
                *weight = Wide::of(i16::from(codec.decode_element(u16::from(nibble), 0).get()));
            }
            let sum = dot_ref(&activations[start..start + used], &weights[..used]);
            sums.push(sum as i64);
        }
    }
    Ok(sums)
}

/// The bits a row's total may take in an `i64`, its sign aside, with one to
/// spare.
const NARROW_BITS: i64 = 62;

/// The bits a row's total may take in an `i128`, likewise: the bound
/// [`place_terms`] holds its own sum to.
const WHOLE_BITS: i64 = 126;

/// The binary32 bit pattern nearest `value * 2^power`, ties to even, as
/// [`round_to_binary32`] gives it for the same value placed in a [`Row`]: the
/// leading one found by one count of leading zeros and the 24 bits after it
/// taken by one shift, where the register is read a bit at a time.
fn round_whole(value: i128, power: i32) -> u32 {
    const INFINITY: u32 = 0x7f80_0000;
    if value == 0 {
        return 0;
    }
    let sign = if value < 0 { 1u32 << 31 } else { 0 };
    let magnitude = value.unsigned_abs();
    // The value lies in [2^top, 2^(top + 1)).
    let top = i64::from(power) + i64::from(bits_of(magnitude)) - 1;
    if top > 127 {
        return sign | INFINITY;
    }
    // The power of two the last significand bit stands for.
    let unit = (top - 23).max(-149);
    let drop = unit - i64::from(power);
    let significand = if drop <= 0 {
        // At most 24 bits after the shift, by the choice of `unit`.
        (magnitude << (-drop) as u32) as u32
    } else if drop >= 128 {
        // Wholly below half the smallest step.
        0
    } else {
        let kept = magnitude >> drop as u32;
        let dropped = magnitude - (kept << drop as u32);
        let half = 1u128 << (drop as u32 - 1);
        let up = dropped > half || (dropped == half && kept & 1 == 1);
        kept as u32 + u32::from(up)
    };
    let bits = (((unit + 149) as u32) << 23) + significand;
    if bits >= INFINITY {
        return sign | INFINITY;
    }
    sign | bits
}

/// A q4 matrix times `input` under `scheme`, both as binary32 bit patterns:
/// one output bit pattern per row.
///
/// A row is the sum over its units of `sum * scale * 2^-power`, exactly,
/// rounded once. Its terms are whole numbers times powers of two, so shifted
/// to the row's lowest power they are whole numbers, and their sum has one
/// value whatever holds it. Where every shifted term and the carries of adding
/// them fit an `i64`, the row is added there and rounded by [`round_whole`];
/// a row whose powers lie further apart is placed in the wide register as
/// before. The bits are the same either way
/// ([`q4_product_reference`] in the tests).
pub fn q4_product_with(
    input: &[u32],
    matrix: &Q4Matrix<'_>,
    scheme: Scheme,
) -> Result<Vec<u32>, ExactError> {
    let activations = quantise_with(input, scheme)?;
    matrix.check(activations.codes.len())?;
    let unit = matrix.block.min(activations.group);
    let units = matrix.columns.div_ceil(unit);
    let blocks = matrix.blocks();
    let carry = i64::from(bits_of(units as u128));
    let places = Places::of(&activations, unit, matrix.block);
    let mut sums = vec![0i32; units];
    // Per unit: its scale's whole number, then the power its term is worth.
    let (mut wholes, mut powers) = (vec![0i32; units], vec![0i32; units]);
    // A unit is a block when the blocks are no wider than the input's groups,
    // and a row's scales are then read in one pass.
    let unit_is_block = unit == matrix.block;
    // A row's products gathered by power, kept from row to row.
    let mut buckets: Vec<i64> = Vec::new();
    (0..matrix.rows)
        .map(|row| {
            unit_sums_row(&activations, &places, matrix, row, &mut sums);
            if unit_is_block {
                matrix
                    .scales
                    .row_at(row * blocks, &mut wholes, &mut powers)?;
            } else {
                for u in 0..units {
                    (wholes[u], powers[u]) =
                        matrix.scales.narrow_at(row * blocks + places.blocks[u])?;
                }
            }
            let (mut lowest, mut highest) = (i32::MAX, i32::MIN);
            for (power, input) in powers.iter_mut().zip(&places.powers) {
                *power -= *input;
                lowest = lowest.min(*power);
                highest = highest.max(*power);
            }
            if lowest == i32::MAX {
                return Ok(0);
            }
            // A unit's sum is below 2^27 in size and a scale's whole number
            // below 2^24, so a product is below 2^51, and the products of
            // fewer than 2^11 units that share a power stay below 2^62 in one
            // bucket. The buckets, highest first, are then folded by doubling:
            // in an `i64` while the total is below 2^61, in an `i128` after,
            // where a spread of at most 60 powers keeps it below 2^124.
            let spread = (highest - lowest) as usize;
            if spread <= 60 && carry <= 11 {
                buckets.clear();
                buckets.resize(spread + 1, 0);
                for ((&sum, &whole), &power) in sums.iter().zip(&wholes).zip(&powers) {
                    buckets[(power - lowest) as usize] += i64::from(sum) * i64::from(whole);
                }
                let mut narrow = 0i64;
                let mut wide: Option<i128> = None;
                for &bucket in buckets.iter().rev() {
                    match wide.as_mut() {
                        Some(total) => *total = *total + *total + i128::from(bucket),
                        None if narrow.unsigned_abs() >> (NARROW_BITS - 1) == 0
                            && bucket.unsigned_abs() >> NARROW_BITS == 0 =>
                        {
                            narrow = narrow + narrow + bucket;
                        }
                        None => {
                            let total = i128::from(narrow);
                            wide = Some(total + total + i128::from(bucket));
                        }
                    }
                }
                Ok(round_whole(wide.unwrap_or(i128::from(narrow)), lowest))
            } else {
                let terms: Vec<(i128, i32)> = sums
                    .iter()
                    .zip(&wholes)
                    .zip(&powers)
                    .map(|((&sum, &whole), &power)| (i128::from(sum) * i128::from(whole), power))
                    .collect();
                Ok(round_to_binary32(&place_terms(&terms)))
            }
        })
        .collect()
}

/// The q4 product as it was first written, every row through
/// [`place_terms`] and the wide register: what [`q4_product_with`] is checked
/// equal to.
#[cfg(test)]
fn q4_product_reference(
    input: &[u32],
    matrix: &Q4Matrix<'_>,
    scheme: Scheme,
) -> Result<Vec<u32>, ExactError> {
    let activations = quantise_with(input, scheme)?;
    let sums = q4_unit_sums_reference(&activations, matrix)?;
    let unit = matrix.block.min(activations.group);
    let units = matrix.columns.div_ceil(unit);
    let blocks = matrix.blocks();
    (0..matrix.rows)
        .map(|row| {
            let terms = (0..units)
                .map(|u| {
                    let scale = matrix.scales.at(row * blocks + u * unit / matrix.block)?;
                    let sum = i128::from(sums[row * units + u]);
                    Ok((
                        sum * scale.mantissa,
                        scale.exponent - activations.exponent_at(u * unit),
                    ))
                })
                .collect::<Result<Vec<(i128, i32)>, ExactError>>()?;
            Ok(round_to_binary32_reference(&place_terms(&terms)))
        })
        .collect()
}

/// A group of half weights times its input codes, exactly, in units of
/// `2^-24`: every finite half is a whole number of them below `2^40`, a code
/// is sixteen bits, and a group has at most 32, so the sum stays below `2^60`
/// in an `i64`. Each half is read without a branch: its hidden one is there
/// unless its exponent field is 0, and its sign is applied by the two's
/// complement identity. `None` when a half is an infinity or a NaN.
fn half_group(bytes: &[u8], codes: &[i16]) -> Option<i64> {
    let mut part: i64 = 0;
    let mut not_finite = false;
    for (pair, &code) in bytes.chunks_exact(2).zip(codes) {
        let bits = u16::from_le_bytes([pair[0], pair[1]]);
        let biased = (bits >> 10) & 0x1f;
        not_finite |= biased == 31;
        let hidden = i64::from(biased != 0) << 10;
        let magnitude = (i64::from(bits & 0x3ff) | hidden) << (biased.max(1) - 1);
        let sign = -i64::from(bits >> 15);
        part += i64::from(code) * ((magnitude ^ sign) - sign);
    }
    (!not_finite).then_some(part)
}

/// `input` times a dense weight matrix under `scheme`, as [`dense_product`]
/// with the input on the scheme's integers: each input group's products are
/// summed exactly and the groups placed at their own powers.
///
/// A row of halves stored output-major, as an embedding table is and as the
/// head reads it, is taken a group at a time by [`half_group`]; its group
/// sums, shifted to the row's lowest power, are whole numbers, added in one
/// `i128` when they and their carries fit it and rounded by
/// [`round_whole`]. A row whose powers lie further apart, and every other
/// format and layout, is placed in the wide register as before. The bits are
/// the same either way ([`dense_product_reference`] in the tests).
pub fn dense_product_with(
    input: &[u32],
    weights: Dense<'_>,
    layout: DenseLayout,
    columns: usize,
    rows: usize,
    scheme: Scheme,
) -> Result<Vec<u32>, ExactError> {
    let activations = quantise_with(input, scheme)?;
    let (length, width) = weights.bytes();
    if input.len() != columns
        || Some(length) != columns.checked_mul(rows).and_then(|n| n.checked_mul(width))
    {
        return Err(ExactError::LengthMismatch);
    }
    let place = |n: usize, k: usize| match layout {
        DenseLayout::InputMajor => k * rows + n,
        DenseLayout::OutputMajor => n * columns + k,
    };
    // Sixteen-bit codes times a half below 2^40 are below 2^55; 32 of them
    // stay below 2^60, inside i64.
    let chunk = ACTIVATION_GROUP.min(activations.group).max(1);
    let groups = columns.div_ceil(chunk);
    let carry = i64::from(bits_of(groups as u128));
    let mut sums = vec![(0i64, 0i32); groups];
    (0..rows)
        .map(|n| {
            if let (Dense::F16(bytes), DenseLayout::OutputMajor) = (weights, layout) {
                let row = &bytes[2 * n * columns..2 * (n + 1) * columns];
                // The lowest power among the groups that are not zero, and
                // the highest power any of their bits reaches.
                let mut lowest = i64::MAX;
                let mut highest = i64::MIN;
                for (g, sum) in sums.iter_mut().enumerate() {
                    let start = g * chunk;
                    let end = (start + chunk).min(columns);
                    let part = half_group(&row[2 * start..2 * end], &activations.codes[start..end])
                        .ok_or(ExactError::ScaleNotFinite)?;
                    let power = HALF_UNIT - activations.exponent_at(start);
                    *sum = (part, power);
                    if part != 0 {
                        let bits = i64::from(64 - part.unsigned_abs().leading_zeros());
                        lowest = lowest.min(i64::from(power));
                        highest = highest.max(i64::from(power) + bits);
                    }
                }
                if lowest == i64::MAX {
                    return Ok(0);
                }
                if highest - lowest + carry <= WHOLE_BITS {
                    let lowest = lowest as i32;
                    let total: i128 = sums
                        .iter()
                        .filter(|&&(part, _)| part != 0)
                        .map(|&(part, power)| i128::from(part) << (power - lowest) as u32)
                        .sum();
                    return Ok(round_whole(total, lowest));
                }
                let wide: Vec<(i128, i32)> = sums
                    .iter()
                    .map(|&(part, power)| (i128::from(part), power))
                    .collect();
                return Ok(round_to_binary32(&place_terms(&wide)));
            }
            let mut terms = Vec::with_capacity(groups);
            for start in (0..columns).step_by(chunk) {
                let shift = -activations.exponent_at(start);
                let end = (start + chunk).min(columns);
                match weights {
                    Dense::F16(bytes) => {
                        let mut part: i64 = 0;
                        for k in start..end {
                            let b = 2 * place(n, k);
                            let w = half_fixed(u16::from_le_bytes([bytes[b], bytes[b + 1]]))
                                .ok_or(ExactError::ScaleNotFinite)?;
                            part += i64::from(activations.codes[k]) * w;
                        }
                        terms.push((i128::from(part), HALF_UNIT + shift));
                    }
                    _ => {
                        for k in start..end {
                            let w = weights.at(place(n, k))?;
                            terms.push((
                                i128::from(activations.codes[k]) * w.mantissa,
                                w.exponent + shift,
                            ));
                        }
                    }
                }
            }
            Ok(round_to_binary32(&place_terms(&terms)))
        })
        .collect()
}

/// The dense product as it was first written, every row through
/// [`place_terms`] and the wide register: what [`dense_product_with`] is
/// checked equal to.
#[cfg(test)]
fn dense_product_reference(
    input: &[u32],
    weights: Dense<'_>,
    layout: DenseLayout,
    columns: usize,
    rows: usize,
    scheme: Scheme,
) -> Result<Vec<u32>, ExactError> {
    let activations = quantise_with(input, scheme)?;
    let (length, width) = weights.bytes();
    if input.len() != columns
        || Some(length) != columns.checked_mul(rows).and_then(|n| n.checked_mul(width))
    {
        return Err(ExactError::LengthMismatch);
    }
    let place = |n: usize, k: usize| match layout {
        DenseLayout::InputMajor => k * rows + n,
        DenseLayout::OutputMajor => n * columns + k,
    };
    // Sixteen-bit codes times a half below 2^40 are below 2^55; 32 of them
    // stay below 2^60, inside i64.
    let chunk = ACTIVATION_GROUP.min(activations.group);
    (0..rows)
        .map(|n| {
            let mut terms = Vec::with_capacity(columns.div_ceil(chunk));
            for start in (0..columns).step_by(chunk) {
                let shift = -activations.exponent_at(start);
                let end = (start + chunk).min(columns);
                match weights {
                    Dense::F16(bytes) => {
                        let mut part: i64 = 0;
                        for k in start..end {
                            let b = 2 * place(n, k);
                            let w = half_fixed(u16::from_le_bytes([bytes[b], bytes[b + 1]]))
                                .ok_or(ExactError::ScaleNotFinite)?;
                            part += i64::from(activations.codes[k]) * w;
                        }
                        terms.push((i128::from(part), HALF_UNIT + shift));
                    }
                    _ => {
                        for k in start..end {
                            let w = weights.at(place(n, k))?;
                            terms.push((
                                i128::from(activations.codes[k]) * w.mantissa,
                                w.exponent + shift,
                            ));
                        }
                    }
                }
            }
            Ok(round_to_binary32_reference(&place_terms(&terms)))
        })
        .collect()
}

/// A ternary matrix of `rows` by `columns`, in its three planes, times
/// `input` under `scheme`: one output bit pattern per row.
pub fn ternary_product_with(
    input: &[u32],
    signs: &[u8],
    nonzeros: &[u8],
    scales: &[u8],
    rows: usize,
    columns: usize,
    scheme: Scheme,
) -> Result<Vec<u32>, ExactError> {
    let activations = quantise_with(input, scheme)?;
    if !columns.is_multiple_of(TERNARY_GROUP) {
        return Err(ExactError::GroupMisaligned);
    }
    let plane = rows * columns / 8;
    if input.len() != columns
        || signs.len() != plane
        || nonzeros.len() != plane
        || scales.len() != rows * (columns / TERNARY_GROUP) * 4
    {
        return Err(ExactError::LengthMismatch);
    }
    let grid = Grid::<'_, i8, Full<i8>, 4>::new(&TERNARY_TABLE);
    let codes = uor_matmul::as_alphabet_full(&activations.codes);
    let unit = TERNARY_GROUP.min(activations.group);
    let mut weights = vec![Wide::of(0); unit];
    (0..rows)
        .map(|row| {
            let mut terms = Vec::with_capacity(columns / unit);
            for start in (0..columns).step_by(unit) {
                let used = unit.min(columns - start);
                for (i, weight) in weights.iter_mut().take(used).enumerate() {
                    let g = row * columns + start + i;
                    let bit = |plane: &[u8]| u16::from((plane[g / 8] >> (g % 8)) & 1);
                    *weight = Wide::of(i16::from(
                        grid.decode_element(bit(nonzeros) + 2 * bit(signs), 0).get(),
                    ));
                }
                let sum = dot_ref(&codes[start..start + used], &weights[..used]) as i64;
                let scale = Q4Scales::F32(scales)
                    .at(row * (columns / TERNARY_GROUP) + start / TERNARY_GROUP)?;
                terms.push((
                    i128::from(sum) * scale.mantissa,
                    scale.exponent - activations.exponent_at(start),
                ));
            }
            Ok(round_to_binary32(&place_terms(&terms)))
        })
        .collect()
}

/// One term of a row's exact recombination: a unit sum times a scale's
/// mantissa, at the scale's power less the input group's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RowTerm {
    /// The unit's exact sum of products.
    pub sum: i64,
    /// The scale's mantissa, odd or zero.
    pub mantissa: i128,
    /// The power of two the product stands at.
    pub exponent: i32,
}

/// Terms per link of decision 40.
pub const LINK_TERMS: usize = 6;

/// Bytes of one decision-40 request.
pub const LINK_BYTES: usize = 79;

/// Each row's terms for a q4 matrix times `input` under `scheme`: the terms
/// [`q4_product_with`] places, in the order it places them.
pub fn q4_row_terms(
    input: &[u32],
    matrix: &Q4Matrix<'_>,
    scheme: Scheme,
) -> Result<Vec<Vec<RowTerm>>, ExactError> {
    let activations = quantise_with(input, scheme)?;
    let sums = q4_unit_sums(&activations, matrix)?;
    let unit = matrix.block.min(activations.group);
    let units = matrix.columns.div_ceil(unit);
    let blocks = matrix.blocks();
    (0..matrix.rows)
        .map(|row| {
            (0..units)
                .map(|u| {
                    let scale = matrix.scales.at(row * blocks + u * unit / matrix.block)?;
                    Ok(RowTerm {
                        sum: sums[row * units + u],
                        mantissa: scale.mantissa,
                        exponent: scale.exponent - activations.exponent_at(u * unit),
                    })
                })
                .collect::<Result<Vec<RowTerm>, ExactError>>()
        })
        .collect()
}

/// One signed number as decision 40 reads it: a sign byte, then the
/// magnitude in `width` bytes, most significant first.
fn put_signed(out: &mut Vec<u8>, negative: bool, magnitude: u128, width: usize) {
    out.push(u8::from(negative));
    out.extend_from_slice(&magnitude.to_be_bytes()[16 - width..]);
}

/// A row's terms as decision 40's chain: the requests, each the partial so
/// far, up to [`LINK_TERMS`] terms and the partial after them, and the exact
/// row it reaches, as an integer and the power it stands at. `None` when a
/// term or a partial is too wide for the guest's 64-bit numbers: a partial at
/// or past `2^62`, or a term whose sum or mantissa reaches `2^24` or whose
/// value reaches `2^58` at the chain's lowest power.
#[must_use]
pub fn row_links(terms: &[RowTerm]) -> Option<(Vec<[u8; LINK_BYTES]>, i128, i32)> {
    let base = terms
        .iter()
        .filter(|t| t.sum != 0 && t.mantissa != 0)
        .map(|t| t.exponent)
        .min()
        .unwrap_or(0);
    let mut links = Vec::new();
    let mut partial: i128 = 0;
    for chunk in terms.chunks(LINK_TERMS) {
        let mut request = Vec::with_capacity(LINK_BYTES);
        request.push(40);
        let mut next = partial;
        let mut fields = Vec::with_capacity(10 * LINK_TERMS);
        for t in chunk {
            let (s, m) = (t.sum.unsigned_abs(), t.mantissa.unsigned_abs());
            let zero = s == 0 || m == 0;
            let shift = if zero {
                0
            } else {
                u32::try_from(t.exponent - base).ok()?
            };
            if s >= 1 << 24
                || m >= 1 << 24
                || shift > 58
                || u128::from(s) * m >= 1u128 << (58 - shift)
            {
                return None;
            }
            let value = (u128::from(s) * m) << shift;
            let negative = !zero && ((t.sum < 0) != (t.mantissa < 0));
            next += if negative {
                -(value as i128)
            } else {
                value as i128
            };
            fields.push(u8::from(negative));
            fields.extend_from_slice(&(s as u32).to_be_bytes());
            fields.extend_from_slice(&(m as u32).to_be_bytes());
            fields.push(shift as u8);
        }
        fields.resize(10 * LINK_TERMS, 0);
        if partial.unsigned_abs() >= 1 << 62 || next.unsigned_abs() >= 1 << 62 {
            return None;
        }
        put_signed(&mut request, partial < 0, partial.unsigned_abs(), 8);
        put_signed(&mut request, next < 0, next.unsigned_abs(), 8);
        request.extend_from_slice(&fields);
        links.push(request.try_into().ok()?);
        partial = next;
    }
    Some((links, partial, base))
}

/// The binary32 bit pattern nearest `value * 2^power`, ties to even: by
/// [`round_whole`], which gives the bits the register gives for the same
/// value ([`round_exact_reference`] in the tests).
#[must_use]
pub fn round_exact(value: i128, power: i32) -> u32 {
    round_whole(value, power)
}

/// The rounding as it was first written, through the wide register: what
/// [`round_whole`] and [`round_exact`] are checked equal to.
#[cfg(test)]
fn round_exact_reference(value: i128, power: i32) -> u32 {
    let mut row = Row::ZERO;
    row.add_scaled(value.unsigned_abs(), power, value < 0);
    round_to_binary32_reference(&row)
}

/// The bits a [`Sum`]'s total and a term may each take, shifted to their
/// common power, so that adding the two stays inside an `i128`.
const SUM_BITS: i64 = 125;

/// An exact sum of whole numbers times powers of two, for a stage that adds
/// a few such terms and rounds once: a score, a rotation, a residual add.
///
/// The terms' sum has one value whatever holds it. It is kept as one `i128`
/// at the lowest power seen while every term, shifted there, fits; the first
/// term that does not fit moves the sum to the wide register, where the rest
/// are added as they always were. [`Sum::round`] is then the register's
/// rounding of that value either way ([`round_exact_reference`] and the
/// register in the tests).
#[derive(Clone, Debug)]
pub struct Sum {
    total: i128,
    power: i32,
    wide: Option<Row>,
}

impl Default for Sum {
    fn default() -> Self {
        Self::new()
    }
}

impl Sum {
    /// The empty sum, zero.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            total: 0,
            power: 0,
            wide: None,
        }
    }

    /// Adds `product * 2^exponent`.
    pub fn add(&mut self, product: i128, exponent: i32) {
        if product == 0 {
            return;
        }
        if let Some(row) = self.wide.as_mut() {
            row.add_scaled(product.unsigned_abs(), exponent, product < 0);
            return;
        }
        if self.total == 0 {
            self.total = product;
            self.power = exponent;
            return;
        }
        let lowest = self.power.min(exponent);
        let held = i64::from(self.power) - i64::from(lowest);
        let added = i64::from(exponent) - i64::from(lowest);
        if i64::from(bits_of(self.total.unsigned_abs())) + held <= SUM_BITS
            && i64::from(bits_of(product.unsigned_abs())) + added <= SUM_BITS
        {
            self.total = (self.total << held as u32) + (product << added as u32);
            self.power = lowest;
        } else {
            let mut row = Row::ZERO;
            row.add_scaled(self.total.unsigned_abs(), self.power, self.total < 0);
            row.add_scaled(product.unsigned_abs(), exponent, product < 0);
            self.wide = Some(row);
        }
    }

    /// The binary32 bit pattern nearest the sum, ties to even.
    #[must_use]
    pub fn round(&self) -> u32 {
        match &self.wide {
            Some(row) => round_to_binary32(row),
            None => round_whole(self.total, self.power),
        }
    }
}

/// Bytes of one decision-41 request.
pub const REQUANT_BYTES: usize = 62;

/// Inputs per decision-41 request.
pub const REQUANT_INPUTS: usize = 5;

/// One input's magnitude as decision 41 reads it: its mantissa, whether its
/// group's power multiplies it up (1) or divides it down (0), and by how many
/// powers of two.
fn requant_place(value: Dyadic, exponent: i32) -> (u32, u8, u32) {
    let mantissa = value.mantissa.unsigned_abs() as u32;
    let shift = value.exponent + exponent;
    if shift >= 0 {
        (mantissa, 1, shift as u32)
    } else {
        (mantissa, 0, shift.unsigned_abs())
    }
}

/// Decision 41's requests for `input` put on sixteen-bit codes per group of
/// [`ACTIVATION_GROUP`]: each request names its group's largest input, then up
/// to [`REQUANT_INPUTS`] of the group's inputs, each with its quotient witness
/// (`2 * half + odd`, the input divided down and rounded toward zero) and its
/// code's magnitude. The codes are [`quantise_with`]'s.
pub fn requant_requests(input: &[u32]) -> Result<Vec<[u8; REQUANT_BYTES]>, ExactError> {
    let scheme = Scheme {
        width: Width::Sixteen,
        grouping: Grouping::Groups,
    };
    let activations = quantise_with(input, scheme)?;
    let read: Vec<Dyadic> = input
        .iter()
        .map(|&bits| Dyadic::from_binary32(bits).ok_or(ExactError::InputNotFinite))
        .collect::<Result<Vec<Dyadic>, ExactError>>()?;
    let zero = Dyadic {
        mantissa: 0,
        exponent: 0,
    };
    let mut requests = Vec::new();
    for (g, group) in read.chunks(ACTIVATION_GROUP).enumerate() {
        let exponent = activations.exponents[g];
        let largest = group
            .iter()
            .fold(zero, |m, &x| if larger(x, m) { x } else { m });
        let (lm, ld, ls) = requant_place(largest, exponent);
        let start = g * ACTIVATION_GROUP;
        for (c, chunk) in group.chunks(REQUANT_INPUTS).enumerate() {
            let mut request = Vec::with_capacity(REQUANT_BYTES);
            request.push(41);
            request.extend_from_slice(&lm.to_be_bytes());
            request.push(ld);
            request.push(u8::try_from(ls).unwrap_or(u8::MAX));
            for (i, &x) in chunk.iter().enumerate() {
                let (m, d, s) = requant_place(x, exponent);
                let code = activations.codes[start + c * REQUANT_INPUTS + i].unsigned_abs();
                let quotient = if d == 1 || s > 39 {
                    0
                } else {
                    u64::from(m) >> s
                };
                request.extend_from_slice(&m.to_be_bytes());
                request.push(d);
                request.push(u8::try_from(s).unwrap_or(u8::MAX));
                request.extend_from_slice(
                    &u16::try_from(quotient / 2)
                        .unwrap_or(u16::MAX)
                        .to_be_bytes(),
                );
                request.push((quotient % 2) as u8);
                request.extend_from_slice(&code.to_be_bytes());
            }
            // A short last request repeats nothing: its unused inputs are
            // zero, which decision 41 reads as code 0 for value 0.
            request.resize(REQUANT_BYTES, 0);
            requests.push(request.try_into().map_err(|_| ExactError::LengthMismatch)?);
        }
    }
    Ok(requests)
}

/// An ONNX initializer of `data_type` as dense weights, or
/// [`ExactError::NoExactCodec`]: binary32 (1), half (10) and bfloat16 (16) have
/// exact codecs; no other type does yet.
pub fn initializer_codec(data_type: i32, bytes: &[u8]) -> Result<Dense<'_>, ExactError> {
    match data_type {
        1 => Ok(Dense::F32(bytes)),
        10 => Ok(Dense::F16(bytes)),
        16 => Ok(Dense::Bf16(bytes)),
        _ => Err(ExactError::NoExactCodec),
    }
}

/// Whether a `MatMulNBits` node has an exact codec here: four bits, a block
/// in [`Q4_BLOCKS`], binary32 (1) or half (10) scales, and zero points absent
/// or packed `uint8` (2). Anything else is [`ExactError::NoExactCodec`].
pub fn matmulnbits_codec(
    bits: i64,
    block: i64,
    scales_type: i32,
    zeros_type: Option<i32>,
) -> Result<(), ExactError> {
    let block_ok = usize::try_from(block).is_ok_and(|b| Q4_BLOCKS.contains(&b));
    let zeros_ok = matches!(zeros_type, None | Some(2));
    if bits == 4 && block_ok && matches!(scales_type, 1 | 10) && zeros_ok {
        Ok(())
    } else {
        Err(ExactError::NoExactCodec)
    }
}

/// Which stored layout a request's tensor is in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    /// q4 codes, then `f32` scales.
    Q4F32,
    /// q4 codes, then IEEE-half scales.
    Q4F16,
    /// A sign plane, a nonzero plane, then `f32` scales.
    Ternary,
}

/// A product asked for as one buffer, the way the page's module is handed it:
/// the row count and the column count, four bytes each, least significant
/// first; the input, one little-endian `f32` per column; then the tensor's
/// bytes as the engine stores them. Every length is checked before any slice
/// is taken, so a short or misshapen buffer is a registered failure.
pub fn request_product(bytes: &[u8], layout: Layout) -> Result<Vec<u32>, ExactError> {
    let word = |at: usize| {
        bytes
            .get(at..at + 4)
            .map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]) as usize)
            .ok_or(ExactError::LengthMismatch)
    };
    let rows = word(0)?;
    let columns = word(4)?;
    let input_end = columns
        .checked_mul(4)
        .and_then(|n| n.checked_add(8))
        .ok_or(ExactError::LengthMismatch)?;
    let input: Vec<u32> = bytes
        .get(8..input_end)
        .ok_or(ExactError::LengthMismatch)?
        .chunks_exact(4)
        .map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]))
        .collect();
    let tensor = bytes.get(input_end..).ok_or(ExactError::LengthMismatch)?;
    let weights = rows
        .checked_mul(columns)
        .ok_or(ExactError::LengthMismatch)?;
    match layout {
        Layout::Q4F32 | Layout::Q4F16 => {
            let (codes, scales) = tensor
                .split_at_checked(weights / 2)
                .ok_or(ExactError::LengthMismatch)?;
            let scales = if layout == Layout::Q4F16 {
                Q4Scales::F16(scales)
            } else {
                Q4Scales::F32(scales)
            };
            q4_matvec(&input, codes, scales, rows, columns)
        }
        Layout::Ternary => {
            let plane = weights / 8;
            let (signs, rest) = tensor
                .split_at_checked(plane)
                .ok_or(ExactError::LengthMismatch)?;
            let (nonzeros, scales) = rest
                .split_at_checked(plane)
                .ok_or(ExactError::LengthMismatch)?;
            ternary_matvec(&input, signs, nonzeros, scales, rows, columns)
        }
    }
}

/// The fractional part of softmax's base-two exponent: entry `j` is the
/// integer nearest `2^(30 - j/256)`, so `2^30` at `j = 0`. Generated with
/// integers of any width; EN-43 certifies each entry exactly, as
/// `(2t - 1)^256 < 2^(7936 - j) < (2t + 1)^256`.
pub const EXP2_FRACTION: [u32; 256] = [
    1073741824, 1070838486, 1067942999, 1065055341, 1062175491, 1059303428, 1056439131, 1053582579,
    1050733751, 1047892626, 1045059183, 1042233401, 1039415261, 1036604740, 1033801819, 1031006477,
    1028218693, 1025438448, 1022665720, 1019900489, 1017142735, 1014392438, 1011649578, 1008914134,
    1006186087, 1003465416, 1000752102, 998046124, 995347464, 992656100, 989972014, 987295185,
    984625594, 981963222, 979308048, 976660054, 974019220, 971385527, 968758955, 966139485,
    963527098, 960921775, 958323496, 955732243, 953147997, 950570738, 948000448, 945437108,
    942880699, 940331203, 937788600, 935252872, 932724001, 930201967, 927686753, 925178340,
    922676710, 920181844, 917693724, 915212331, 912737649, 910269657, 907808339, 905353676,
    902905651, 900464244, 898029440, 895601218, 893179563, 890764456, 888355878, 885953814,
    883558244, 881169153, 878786521, 876410331, 874040567, 871677210, 869320244, 866969651,
    864625413, 862287515, 859955938, 857630665, 855311680, 852998965, 850692504, 848392279,
    846098274, 843810471, 841528855, 839253408, 836984114, 834720956, 832463917, 830212982,
    827968132, 825729353, 823496627, 821269938, 819049271, 816834607, 814625932, 812423229,
    810226483, 808035676, 805850792, 803671817, 801498734, 799331526, 797170178, 795014675,
    792865000, 790721137, 788583072, 786450787, 784324269, 782203500, 780088465, 777979150,
    775875538, 773777614, 771685363, 769598769, 767517817, 765442492, 763372778, 761308661,
    759250125, 757197155, 755149737, 753107854, 751071493, 749040637, 747015274, 744995386,
    742980960, 740971982, 738968435, 736970306, 734977579, 732990241, 731008277, 729031671,
    727060411, 725094480, 723133865, 721178552, 719228525, 717283772, 715344277, 713410026,
    711481005, 709557200, 707638598, 705725183, 703816941, 701913860, 700015924, 698123120,
    696235434, 694352853, 692475362, 690602947, 688735596, 686873293, 685016026, 683163781,
    681316545, 679474303, 677637043, 675804750, 673977412, 672155015, 670337545, 668524990,
    666717336, 664914570, 663116678, 661323648, 659535466, 657752119, 655973594, 654199878,
    652430958, 650666822, 648907455, 647152846, 645402981, 643657847, 641917433, 640181724,
    638450708, 636724373, 635002706, 633285695, 631573326, 629865587, 628162466, 626463950,
    624770026, 623080683, 621395908, 619715688, 618040012, 616368866, 614702239, 613040119,
    611382493, 609729349, 608080675, 606436459, 604796689, 603161352, 601530438, 599903933,
    598281827, 596664106, 595050760, 593441776, 591837143, 590236848, 588640881, 587049229,
    585461881, 583878825, 582300049, 580725543, 579155293, 577589290, 576027521, 574469975,
    572916640, 571367506, 569822560, 568281792, 566745190, 565212742, 563684439, 562160268,
    560640218, 559124278, 557612438, 556104685, 554601009, 553101399, 551605844, 550114332,
    548626854, 547143398, 545663953, 544188508, 542717053, 541249576, 539786068, 538326517,
];

/// `2^(30 - d/256)` for `d` in units of `2^-8`: the fractional entry of `d`,
/// shifted down by `d`'s whole part and rounded half to even, the one rounding
/// rule of this crate. Within one unit of the exact value (EN-43); 0 from
/// `d = 7936`, where the exact value is at most half a unit.
pub fn exp2_neg(d: u32) -> u32 {
    let entry = u64::from(EXP2_FRACTION[(d & 255) as usize]);
    let shift = d >> 8;
    if shift == 0 {
        return entry as u32;
    }
    if shift > 32 {
        return 0;
    }
    let quotient = entry >> shift;
    let rest = entry & ((1u64 << shift) - 1);
    let half = 1u64 << (shift - 1);
    let up = rest > half || (rest == half && quotient & 1 == 1);
    (quotient + u64::from(up)) as u32
}

/// Softmax in integers. `exponents` are scores already in units of `2^-8` of
/// a base-two exponent (the model's `log2(e)` and scale folded in by the
/// caller). Each output is `exp2_neg(top - x)` times `2^30`, over the exact sum
/// of those weights, rounded half to even: units of `2^-30`. The top score's
/// weight is `2^30`, so the sum is at least `2^30` and no output passes it
/// (EN-44). An empty row gives an empty row.
pub fn softmax_exp2(exponents: &[i64]) -> Vec<u32> {
    let Some(&top) = exponents.iter().max() else {
        return Vec::new();
    };
    let weights: Vec<u128> = exponents
        .iter()
        .map(|&x| {
            let d = u32::try_from(i128::from(top) - i128::from(x)).unwrap_or(u32::MAX);
            u128::from(exp2_neg(d))
        })
        .collect();
    let sum: u128 = weights.iter().sum();
    weights
        .iter()
        .map(|&e| {
            let scaled = e << 30;
            let (quotient, rest) = (scaled / sum, scaled % sum);
            let up = 2 * rest > sum || (2 * rest == sum && quotient & 1 == 1);
            (quotient + u128::from(up)) as u32
        })
        .collect()
}

/// Steps in a quarter turn of the sine table: entry `r` is the sine at
/// `r / 65536` of a turn, in units of `2^-30`.
pub const SINE_QUARTER: usize = 16384;

/// `a * b / 2^120`, cut down: the fixed point the sine table is generated in.
/// Both factors stay below `2^123`, so the result fits.
fn fixed_mul(a: u128, b: u128) -> u128 {
    let low_mask = u128::from(u64::MAX);
    let (a1, a0) = (a >> 64, a & low_mask);
    let (b1, b0) = (b >> 64, b & low_mask);
    let (middle, middle_carry) = (a1 * b0).overflowing_add(a0 * b1);
    let (low, low_carry) = (a0 * b0).overflowing_add(middle << 64);
    let high = a1 * b1 + (middle >> 64) + (u128::from(middle_carry) << 64) + u128::from(low_carry);
    (high << 8) | (low >> 120)
}

/// `2^120 atan(1 / m)`, cut down, by its alternating series.
fn atan_inverse(m: u128) -> u128 {
    let mut power = (1u128 << 120) / m;
    let (mut sum, mut k) = (0u128, 0u128);
    while power > 0 {
        let term = power / (2 * k + 1);
        sum = if k.is_multiple_of(2) {
            sum + term
        } else {
            sum - term
        };
        power /= m * m;
        k += 1;
    }
    sum
}

/// `2^30 sin(pi r / 32768)` for `r <= 16384`, rounded half to even: `pi` by
/// Machin's formula and the sine by its Taylor series, in integers over
/// `2^120`, so every machine generates the same table.
fn sine_entry(pi: u128, r: u128) -> u32 {
    let x = (pi >> 15) * r + (((pi & 0x7fff) * r) >> 15);
    let square = fixed_mul(x, x);
    let (mut sum, mut term, mut k) = (x, x, 1u128);
    loop {
        term = fixed_mul(term, square) / ((2 * k) * (2 * k + 1));
        if term == 0 {
            break;
        }
        sum = if k % 2 == 1 { sum - term } else { sum + term };
        k += 1;
    }
    let (quotient, rest, half) = (sum >> 90, sum & ((1u128 << 90) - 1), 1u128 << 89);
    let up = rest > half || (rest == half && quotient & 1 == 1);
    (quotient + u128::from(up)) as u32
}

/// The quarter-wave sine table: 16,385 entries, entry `r` the integer nearest
/// `2^30 sin(pi r / 32768)`, generated once by exact integer arithmetic.
pub fn sine_quarter() -> &'static [u32] {
    static TABLE: std::sync::OnceLock<Vec<u32>> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| {
        let pi = 16 * atan_inverse(5) - 4 * atan_inverse(239);
        (0..=SINE_QUARTER as u128)
            .map(|r| sine_entry(pi, r))
            .collect()
    })
}

/// The sine of `angle` units of `2^-32` of a turn, in units of `2^-30`: the
/// angle rounded half to even to a step of `2^-16` of a turn, read from the
/// quarter-wave table by quadrant.
pub fn sine_turn(angle: u32) -> i32 {
    let (whole, rest) = (angle >> 16, angle & 0xffff);
    let up = rest > 0x8000 || (rest == 0x8000 && whole & 1 == 1);
    let step = (whole + u32::from(up)) & 0xffff;
    let table = sine_quarter();
    let r = (step & 0x3fff) as usize;
    let quarter = SINE_QUARTER;
    match step >> 14 {
        0 => table[r] as i32,
        1 => table[quarter - r] as i32,
        2 => -(table[r] as i32),
        _ => -(table[quarter - r] as i32),
    }
}

/// The cosine of `angle` units of `2^-32` of a turn: the sine a quarter turn on.
pub fn cosine_turn(angle: u32) -> i32 {
    sine_turn(angle.wrapping_add(1 << 30))
}

/// The integer nearest `2^32 log2(e)`: SiLU's exponent `e^-x` is taken in base
/// two as `2^(-x log2(e))`, on EN-43's table.
pub const LOG2_E: u64 = 6_196_328_019;

/// SiLU's input and output unit: `2^-16`.
pub const SILU_FRACTION: u32 = 16;

/// `x / (1 + e^-x)` for `x` in units of `2^-16` below `2^47` in size, in the
/// same units: the exponent `|x| log2(e)` in units of `2^-8`, rounded half to
/// even, gives `w = exp2_neg`, and the quotient `x 2^30 / (2^30 + w)` (or
/// `x w / (2^30 + w)` below 0) is rounded half to even.
pub fn silu(x: i64) -> i64 {
    let scaled = u128::from(x.unsigned_abs()) * u128::from(LOG2_E);
    let (whole, rest, half) = (scaled >> 40, scaled & ((1u128 << 40) - 1), 1u128 << 39);
    let d = whole + u128::from(rest > half || (rest == half && whole & 1 == 1));
    let w = u128::from(exp2_neg(u32::try_from(d).unwrap_or(u32::MAX)));
    let denominator = (1u128 << 30) + w;
    let numerator = u128::from(x.unsigned_abs()) * if x >= 0 { 1u128 << 30 } else { w };
    let (quotient, rest) = (numerator / denominator, numerator % denominator);
    let up = 2 * rest > denominator || (2 * rest == denominator && quotient & 1 == 1);
    let magnitude = (quotient + u128::from(up)) as i64;
    if x >= 0 {
        magnitude
    } else {
        -magnitude
    }
}

/// `n / d` rounded half to even, for `d > 0`: the rule of every narrowing.
fn divide_even(n: u128, d: u128) -> u128 {
    let (quotient, rest) = (n / d, n % d);
    quotient + u128::from(2 * rest > d || (2 * rest == d && quotient & 1 == 1))
}

/// The integer square root, `r^2 <= value < (r + 1)^2`, as decision 43 decides it,
/// digit by digit.
pub fn integer_root(value: u128) -> u128 {
    let (mut rest, mut root, mut bit) = (value, 0u128, 1u128 << 126);
    while bit > value {
        bit >>= 2;
    }
    while bit != 0 {
        if rest >= root + bit {
            rest -= root + bit;
            root = (root >> 1) + bit;
        } else {
            root >>= 1;
        }
        bit >>= 2;
    }
    root
}

/// RMSNorm in integers. Values and weights are in units of `2^-16`, below
/// `2^31` in size, at most `2^16` of them; `epsilon` is in units of `2^-32`,
/// below `2^32`. The sum of squares plus `n epsilon` is exact; `r` is the
/// largest integer with `n r^2 <= (that sum) 2^32`; each output is `x g 2^16 / r` rounded half to even, in units of
/// `2^-16`. `None` for a row past the bounds or whose root is 0.
pub fn rms_norm(values: &[i64], weights: &[i64], epsilon: u64) -> Option<Vec<i64>> {
    let limit = 1u64 << 31;
    if values.is_empty()
        || values.len() > 1 << 16
        || values.len() != weights.len()
        || epsilon >= 1 << 32
        || values
            .iter()
            .chain(weights)
            .any(|v| v.unsigned_abs() >= limit)
    {
        return None;
    }
    let n = values.len() as u128;
    let squares: u128 = values
        .iter()
        .map(|&x| u128::from(x.unsigned_abs()).pow(2))
        .sum();
    // The floor root of the floored mean is the floor root of the mean: one narrowing.
    let r = integer_root(((squares + n * u128::from(epsilon)) << 32) / n);
    if r == 0 {
        return None;
    }
    Some(
        values
            .iter()
            .zip(weights)
            .map(|(&x, &g)| {
                let numerator = i128::from(x) * i128::from(g) * (1i128 << 16);
                let magnitude = divide_even(numerator.unsigned_abs(), r) as i64;
                if numerator < 0 {
                    -magnitude
                } else {
                    magnitude
                }
            })
            .collect(),
    )
}

/// One in the fixed point rotary frequencies are generated in: `2^-62`.
const ROPE_ONE: u128 = 1 << 62;

/// `log2(x)` for `x >= 1` in units of `2^-62`, `x` too: the whole part by
/// halving, then one bit per squaring, cut down at each step.
fn log2_fixed(x: u128) -> u128 {
    let (mut m, mut result) = (x, 0u128);
    while m >= 2 * ROPE_ONE {
        m >>= 1;
        result += ROPE_ONE;
    }
    for bit in (0..62).rev() {
        m = (m * m) >> 62;
        if m >= 2 * ROPE_ONE {
            m >>= 1;
            result |= 1 << bit;
        }
    }
    result
}

/// `2^e` for `e` in units of `2^-62`, `e` below `2^64` and `2^e` below
/// `2^64`: the fraction as a product of `2^(2^-j)`, each the integer square
/// root of the one before, then shifted by the whole part.
fn pow2_fixed(e: u128) -> Option<u64> {
    let (whole, fraction) = (e >> 62, e & (ROPE_ONE - 1));
    let (mut power, mut product) = (2 * ROPE_ONE, ROPE_ONE);
    for bit in (0..62).rev() {
        power = integer_root(power << 62);
        if (fraction >> bit) & 1 == 1 {
            product = (product * power) >> 62;
        }
    }
    let shifted = if whole >= 62 {
        product.checked_shl((whole - 62) as u32)?
    } else {
        product >> (62 - whole)
    };
    u64::try_from(shifted).ok()
}

/// How a model scales its rotary frequencies, as its config names it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RopeScaling {
    /// The frequencies as `theta` gives them.
    None,
    /// Llama 3's: kept above `high / original` turns per position, divided by
    /// `factor` below `low / original`, and blended linearly between.
    Llama3 {
        /// `factor`, a whole number.
        factor: u32,
        /// `low_freq_factor`, a whole number.
        low: u32,
        /// `high_freq_factor`, a whole number above `low`.
        high: u32,
        /// `original_max_position_embeddings`.
        original: u32,
    },
}

/// Llama 3's scaling of one frequency `f`, in units of `2^-64` of a turn per
/// position, rounded half to even where it divides.
fn llama3_scale(f: u64, factor: u32, low: u32, high: u32, original: u32) -> Option<u64> {
    let (f, factor) = (u128::from(f), u128::from(factor));
    let reach = f * u128::from(original);
    if reach > u128::from(high) << 64 {
        return u64::try_from(f).ok();
    }
    if reach < u128::from(low) << 64 {
        return u64::try_from(divide_even(f, factor)).ok();
    }
    // s = (original f - low 2^64) / ((high - low) 2^64), and
    // f' = f ((1 - s) / factor + s) = f (D - N + N factor) / (factor D).
    let numerator = reach - (u128::from(low) << 64);
    let denominator = u128::from(high - low) << 64;
    let blend = denominator.checked_add(numerator.checked_mul(factor - 1)?)?;
    let scaled = f.checked_mul(blend)?;
    u64::try_from(divide_even(scaled, factor.checked_mul(denominator)?)).ok()
}

/// The rotary frequency of each of a head's `head_dim / 2` pairs, in units of
/// `2^-64` of a turn per position: `theta^(-2i / head_dim) / (2 pi)`, generated
/// in integers over `2^62` (logarithms by squaring, powers by square roots,
/// `pi` by Machin's formula), then scaled as the config names. `None` for an
/// odd or zero head size, a `theta` below 2, or a scaling past its bounds.
pub fn rope_frequencies(head_dim: u32, theta: u64, scaling: RopeScaling) -> Option<Vec<u64>> {
    if head_dim == 0 || head_dim % 2 == 1 || head_dim > 1024 || theta < 2 {
        return None;
    }
    if let RopeScaling::Llama3 {
        factor,
        low,
        high,
        original,
    } = scaling
    {
        if factor == 0 || low == 0 || high <= low || original == 0 {
            return None;
        }
    }
    let pi = (16 * atan_inverse(5) - 4 * atan_inverse(239)) >> 58;
    let (log_theta, log_pi) = (log2_fixed(u128::from(theta) << 62), log2_fixed(pi));
    let half = u128::from(head_dim / 2);
    (0..half)
        .map(|i| {
            // 2^64 theta^(-i / half) / (2 pi) = 2^(63 - (i / half) log2 theta - log2 pi).
            let exponent = (63 * ROPE_ONE).checked_sub(i * log_theta / half + log_pi)?;
            let f = pow2_fixed(exponent)?;
            match scaling {
                RopeScaling::None => Some(f),
                RopeScaling::Llama3 {
                    factor,
                    low,
                    high,
                    original,
                } => llama3_scale(f, factor, low, high, original),
            }
        })
        .collect()
}

/// The rotary angle of `position` at frequency `frequency`, in units of
/// `2^-32` of a turn: `position * frequency` modulo a whole turn, rounded half
/// to even to `2^-32` of a turn, which EN-45's `sine_turn` and `cosine_turn` read.
pub fn rope_angle(position: u32, frequency: u64) -> u32 {
    let turns = (u128::from(position) * u128::from(frequency)) as u64;
    let (whole, rest) = (turns >> 32, turns & 0xffff_ffff);
    let up = rest > 1 << 31 || (rest == 1 << 31 && whole & 1 == 1);
    (whole + u64::from(up)) as u32
}

/// The tolerance a rotary cache entry is held to, in units of `2^-30`: `2^-9`,
/// about `1.95e-3`. Llama 3.2's f16 cache agrees with its own parameters
/// within about `2.4e-4` and with plain frequencies only to about 2.
pub const ROTARY_TOLERANCE: u32 = 1 << 21;

/// Whether the f16 `half` lies within `tolerance` of `reference`, both in
/// units of `2^-30`, as decision 50 confirms it: the half read exactly as an
/// integer times a power of two, compared in integers.
///
/// # Errors
///
/// [`ExactError::InputNotFinite`] for an infinity or a NaN.
pub fn rotary_agrees(half: u16, reference: i32, tolerance: u32) -> Result<bool, ExactError> {
    let d = Dyadic::from_binary16(half).ok_or(ExactError::InputNotFinite)?;
    // A half's exponent is at least -24, so the shift is at least 6.
    let value = d.mantissa << (d.exponent + 30);
    Ok((value - i128::from(reference)).unsigned_abs() <= u128::from(tolerance))
}

/// The first of `candidates` whose rotary angles the export's own f16 cos and
/// sin cache agree with, entry by entry, at each of `positions`: the engine's
/// own frequencies (EN-48), angles and quarter-wave table (EN-45), each entry
/// held to [`ROTARY_TOLERANCE`] by [`rotary_agrees`]. `width` is the cache's
/// row length, half the head size. `Ok(None)` when none agrees.
///
/// # Errors
///
/// [`ExactError::LengthMismatch`] for a cache shorter than a position asks or
/// a width other than half the head size, and [`ExactError::InputNotFinite`]
/// for an entry that is not a finite number.
pub fn rotary_confirm(
    cos: &[u16],
    sin: &[u16],
    width: usize,
    positions: &[u32],
    head_dim: u32,
    theta: u64,
    candidates: &[RopeScaling],
) -> Result<Option<usize>, ExactError> {
    if width * 2 != head_dim as usize {
        return Err(ExactError::LengthMismatch);
    }
    for (index, &scaling) in candidates.iter().enumerate() {
        let Some(frequencies) = rope_frequencies(head_dim, theta, scaling) else {
            continue;
        };
        let mut agrees = true;
        for &position in positions {
            let row = position as usize * width;
            let (Some(c), Some(s)) = (cos.get(row..row + width), sin.get(row..row + width)) else {
                return Err(ExactError::LengthMismatch);
            };
            for (i, &f) in frequencies.iter().enumerate() {
                let angle = rope_angle(position, f);
                agrees &= rotary_agrees(c[i], cosine_turn(angle), ROTARY_TOLERANCE)?
                    && rotary_agrees(s[i], sine_turn(angle), ROTARY_TOLERANCE)?;
            }
        }
        if agrees {
            return Ok(Some(index));
        }
    }
    Ok(None)
}

/// LayerNorm in integers. Values, weights and biases are in units of `2^-16`,
/// below `2^31` in size, at most `2^16` of them; `epsilon` is in units of
/// `2^-32`, below `2^32`. The centred values `n x - sum(x)` and the variance's
/// numerator `V = n sum(x^2) - sum(x)^2` are exact; `r` is the largest integer
/// with `n^2 r^2 <= (V + n^2 epsilon) 2^32`; each output is
/// `(n x - sum(x)) g 2^16 / (n r)` rounded half to even, plus `b`, in units of
/// `2^-16`. `None` for a row past the bounds or whose root is 0.
pub fn layer_norm(
    values: &[i64],
    weights: &[i64],
    biases: &[i64],
    epsilon: u64,
) -> Option<Vec<i64>> {
    let limit = 1u64 << 31;
    if values.is_empty()
        || values.len() > 1 << 16
        || values.len() != weights.len()
        || values.len() != biases.len()
        || epsilon >= 1 << 32
        || values
            .iter()
            .chain(weights)
            .chain(biases)
            .any(|v| v.unsigned_abs() >= limit)
    {
        return None;
    }
    let n = values.len() as i128;
    let sum: i128 = values.iter().map(|&x| i128::from(x)).sum();
    let squares: u128 = values
        .iter()
        .map(|&x| u128::from(x.unsigned_abs()).pow(2))
        .sum();
    // n sum(x^2) >= sum(x)^2 (Cauchy-Schwarz), so V is never negative.
    let v = (n as u128) * squares - sum.unsigned_abs().pow(2);
    let nn = (n * n) as u128;
    // The floor root of the floored quotient is the floor root of the quotient: one narrowing.
    let r = integer_root(((v + nn * u128::from(epsilon)) << 32) / nn);
    if r == 0 {
        return None;
    }
    let denominator = n as u128 * r;
    Some(
        values
            .iter()
            .zip(weights)
            .zip(biases)
            .map(|((&x, &g), &b)| {
                let numerator = (n * i128::from(x) - sum) * i128::from(g) * (1i128 << 16);
                let magnitude = divide_even(numerator.unsigned_abs(), denominator) as i64;
                b + if numerator < 0 { -magnitude } else { magnitude }
            })
            .collect(),
    )
}

/// The fraction GELU's series are carried in: `2^-40`.
const GELU_FRACTION: u32 = 40;

/// `sqrt(2 / pi)` in units of `2^-40`: the integer square root of
/// `2^121 / floor(2^40 pi)`, `pi` by Machin's formula.
fn gelu_constant() -> u128 {
    let pi = (16 * atan_inverse(5) - 4 * atan_inverse(239)) >> 80;
    integer_root((1u128 << 121) / pi)
}

/// GELU, `x Phi(x)`, for `x` in units of `2^-16`, in the same units. At or
/// above 8 it is `x` and at or below -8 it is 0, each within `2^-40` of the
/// true value. Between, with `X = |x|` and `Y = X^2`,
/// `erf(X / sqrt 2) = sqrt(2 / pi) X A / B` for the positive series
/// `A = sum Y^k / (2k+1)!!` and `B = e^(Y/2) = sum (Y/2)^k / k!`, every term cut
/// down to `2^-40`, so nothing cancels; the output `(x + X erf) / 2` is rounded
/// half to even once.
pub fn gelu(x: i64) -> i64 {
    let eight = 8i64 << SILU_FRACTION;
    if x >= eight {
        return x;
    }
    if x <= -eight {
        return 0;
    }
    let one = 1u128 << GELU_FRACTION;
    let magnitude = u128::from(x.unsigned_abs());
    // Y in units of 2^-32, below 2^38.
    let y = magnitude * magnitude;
    let (mut a, mut b) = (one, one);
    let (mut sum_a, mut sum_b) = (one, one);
    let mut k = 1u128;
    while a > 0 || b > 0 {
        a = a * y / ((2 * k + 1) << 32);
        b = b * y / (k << 33);
        sum_a += a;
        sum_b += b;
        k += 1;
    }
    let ratio = (sum_a << GELU_FRACTION) / sum_b;
    // erf(X / sqrt 2) in units of 2^-40.
    let erf = (gelu_constant() * magnitude * ratio) >> (GELU_FRACTION + SILU_FRACTION);
    // (x + X erf) / 2, in units of 2^-56 before the one narrowing.
    let doubled = (i128::from(x) << GELU_FRACTION) + (magnitude * erf) as i128;
    let rounded = divide_even(doubled.unsigned_abs(), 1u128 << (GELU_FRACTION + 1)) as i64;
    if doubled < 0 {
        -rounded
    } else {
        rounded
    }
}

/// The codes a head's screen holds per group, and the inputs that share a
/// power: the screen reads the input a group at a time.
const SCREEN_GROUP: usize = ACTIVATION_GROUP;

/// The bits a screened row's bounds may take in an `i64`, its sign aside,
/// with one to spare: a head and an input that would need more are not
/// screened, and every row is multiplied.
const SCREEN_BITS: i64 = 62;

/// The lowest upper bound a row may have and still hold the first largest
/// logit, given the best lower bound: below it by more than one part in
/// 2^22, a row's exact value is smaller by more than the one rounding can
/// close. It only rises with `best`.
fn screen_floor(best: i64) -> i64 {
    best - ((best.unsigned_abs() >> 22) as i64) - 1
}

/// What [`HeadScreen::part`] finds in a run of a head's rows: the power its
/// bounds are counted in, the best lower bound among the rows, and each row
/// whose upper bound reaches the floor that sets, with that bound.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScreenPart {
    /// The power one unit of a bound is worth, less 24.
    pub lowest: i32,
    /// The best lower bound among the run's rows.
    pub best: i64,
    /// The rows that may hold the largest logit, and their upper bounds.
    pub rows: Vec<(u32, i64)>,
}

impl ScreenPart {
    /// The part as bytes: the power, the best bound, the count, then each
    /// row and its bound, little-endian. A count of `u32::MAX` says there is
    /// no part.
    #[must_use]
    pub fn to_bytes(part: Option<&Self>) -> Vec<u8> {
        let mut out = Vec::new();
        match part {
            None => {
                out.extend_from_slice(&0i32.to_le_bytes());
                out.extend_from_slice(&0i64.to_le_bytes());
                out.extend_from_slice(&u32::MAX.to_le_bytes());
            }
            Some(part) => {
                out.extend_from_slice(&part.lowest.to_le_bytes());
                out.extend_from_slice(&part.best.to_le_bytes());
                out.extend_from_slice(&(part.rows.len() as u32).to_le_bytes());
                for &(row, upper) in &part.rows {
                    out.extend_from_slice(&row.to_le_bytes());
                    out.extend_from_slice(&upper.to_le_bytes());
                }
            }
        }
        out
    }

    /// The part [`Self::to_bytes`] wrote at the start of `bytes`: `None`
    /// where there is none, or the bytes do not hold all of it.
    #[must_use]
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        let word = |at: usize| bytes.get(at..at + 4).map(|w| [w[0], w[1], w[2], w[3]]);
        let lowest = i32::from_le_bytes(word(0)?);
        let best = i64::from_le_bytes(bytes.get(4..12)?.try_into().ok()?);
        let count = u32::from_le_bytes(word(12)?);
        if count == u32::MAX {
            return None;
        }
        let rows = (0..count as usize)
            .map(|i| {
                let at = 16 + 12 * i;
                Some((
                    u32::from_le_bytes(word(at)?),
                    i64::from_le_bytes(bytes.get(at + 4..at + 12)?.try_into().ok()?),
                ))
            })
            .collect::<Option<Vec<(u32, i64)>>>()?;
        Some(Self { lowest, best, rows })
    }
}

/// The rows that may hold the largest logit, in order, from the parts a head
/// was screened in: the rows of every part whose upper bound reaches the
/// floor the best lower bound of all of them sets. `None` where the parts do
/// not count in one power, the best bound is 0, or it lies below binary32's
/// normal range, where a step is not a part of the value, or the parts are
/// not runs of rows that follow one another in order: then every row is
/// multiplied.
#[must_use]
pub fn screen_finish(parts: &[ScreenPart]) -> Option<Vec<usize>> {
    let lowest = parts.first()?.lowest;
    if parts.iter().any(|part| part.lowest != lowest) {
        return None;
    }
    let best = parts.iter().map(|part| part.best).max()?;
    // Bit `b` of the bound is worth 2^(b - 24 - lowest).
    let top = i64::from(bits_of(u128::from(best.unsigned_abs()))) - 1 - 24 - i64::from(lowest);
    if best == 0 || top < -100 {
        return None;
    }
    let floor = screen_floor(best);
    // Each part is a run of rows in order and runs do not overlap, so the
    // parts in order of their first row give the rows in order. Ordering a
    // handful of parts, not sorting the rows, keeps a sort of row numbers out
    // of the page's module.
    let mut runs: Vec<&[(u32, i64)]> = parts
        .iter()
        .map(|part| part.rows.as_slice())
        .filter(|rows| !rows.is_empty())
        .collect();
    for at in 1..runs.len() {
        let mut j = at;
        while j > 0 && runs[j - 1][0].0 > runs[j][0].0 {
            runs.swap(j - 1, j);
            j -= 1;
        }
    }
    let rows: Vec<usize> = runs
        .iter()
        .flat_map(|run| run.iter())
        .filter(|&&(_, upper)| upper >= floor)
        .map(|&(row, _)| row as usize)
        .collect();
    if rows.windows(2).any(|pair| pair[0] >= pair[1]) {
        return None;
    }
    Some(rows)
}

/// One group of a screened row times its input codes. Thirty-two at a time
/// so the compiler vectorises it; an 8-bit code times a sixteen-bit one is
/// below 2^22, and thirty-two of them below 2^27.
fn screen_dot(weights: &[i8], codes: &[i16]) -> i32 {
    let (Ok(weights), Ok(codes)) = (
        <&[i8; SCREEN_GROUP]>::try_from(weights),
        <&[i16; SCREEN_GROUP]>::try_from(codes),
    ) else {
        return 0;
    };
    let mut sum = 0i32;
    for (&weight, &code) in weights.iter().zip(codes) {
        sum += i32::from(weight) * i32::from(code);
    }
    sum
}

/// A head of halves on 8-bit codes, for finding the largest logit without
/// every row's exact product: per row and group of 32, a shift `t` and codes
/// `q` with each half `h`, in units of `2^-24`, within half a step of its
/// code, `|h - q * 2^t| <= 2^(t - 1)`, and exactly its code when `t` is 0.
///
/// A row's exact value then lies between two whole numbers the screen gives
/// ([`HeadScreen::candidates`]), so a row whose upper bound is below another
/// row's lower bound cannot hold the largest logit, and only the rows left
/// need their exact product. Which row is largest is decided by those exact
/// products, never by the screen.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HeadScreen {
    codes: Vec<i8>,
    shifts: Vec<u8>,
    columns: usize,
    /// The largest shift of any group.
    shift_most: u8,
}

impl HeadScreen {
    /// The screen of `weights`, rows of `columns` halves; `None` for weights
    /// that are not halves, a width that is not whole groups of 32, or a half
    /// that is not finite, each of which the exact product reads as before.
    #[must_use]
    pub fn of(weights: Dense<'_>, columns: usize) -> Option<Self> {
        let Dense::F16(bytes) = weights else {
            return None;
        };
        if columns == 0
            || !columns.is_multiple_of(SCREEN_GROUP)
            || !bytes.len().is_multiple_of(2 * columns)
        {
            return None;
        }
        let mut codes = vec![0i8; bytes.len() / 2];
        let mut shifts = vec![0u8; bytes.len() / (2 * SCREEN_GROUP)];
        let mut units = [0i64; SCREEN_GROUP];
        for (g, group) in bytes.chunks_exact(2 * SCREEN_GROUP).enumerate() {
            let mut most = 0i64;
            for (unit, pair) in units.iter_mut().zip(group.chunks_exact(2)) {
                *unit = half_fixed(u16::from_le_bytes([pair[0], pair[1]]))?;
                most = most.max(unit.abs());
            }
            // Seven bits hold the largest size shifted down by `t`; rounding
            // to the nearest may carry it to 128, and then one shift more.
            let mut t = (i64::from(bits_of(most.unsigned_abs().into())) - 7).max(0);
            if t > 0 && (most + (1 << (t - 1))) >> t > 127 {
                t += 1;
            }
            shifts[g] = t as u8;
            for (code, &unit) in codes[g * SCREEN_GROUP..(g + 1) * SCREEN_GROUP]
                .iter_mut()
                .zip(&units)
            {
                *code = if t == 0 {
                    unit as i8
                } else {
                    ((unit + (1 << (t - 1))) >> t) as i8
                };
            }
        }
        let shift_most = shifts.iter().copied().max().unwrap_or(0);
        Some(Self {
            codes,
            shifts,
            columns,
            shift_most,
        })
    }

    /// How many rows the screen holds.
    #[must_use]
    pub fn rows(&self) -> usize {
        self.codes.len() / self.columns
    }

    /// The rows that may hold the largest logit of the head times `input`
    /// under `scheme`, in order, the row that does among them; `None` when
    /// the screen cannot say within its words, and every row's exact product
    /// decides as before.
    ///
    /// A row's exact value is the sum over its groups of the group's exact
    /// sum times `2^(-24 - power)`. The screen's sum for a group, times
    /// `2^t`, is within `2^(t - 1)` times the sum of the codes' sizes of the
    /// exact one, so the row lies between a lower and an upper whole number
    /// of the lowest power's units. A row is left out only when its upper
    /// bound is below the best lower bound by more than one part in `2^22` of
    /// it: its exact value is then smaller by more than the rounding can
    /// close, so its logit is strictly smaller and it is not the first
    /// largest.
    ///
    /// # Errors
    ///
    /// [`ExactError::InputNotFinite`], as the exact product gives it.
    pub fn candidates(
        &self,
        input: &[u32],
        scheme: Scheme,
    ) -> Result<Option<Vec<usize>>, ExactError> {
        Ok(self
            .part(input, scheme, 0)?
            .and_then(|part| screen_finish(&[part])))
    }

    /// What the screen finds in its rows, numbered from `first`: their
    /// best lower bound and every row whose upper bound reaches the floor
    /// that bound sets. A head screened in runs of rows, each in its own
    /// screen, gives [`screen_finish`] the candidates the whole head gives:
    /// the floor only rises with a higher best, so a row one run leaves out
    /// the whole head leaves out too. `None` where the screen cannot bound
    /// the row in an `i64`, and every row is multiplied.
    ///
    /// # Errors
    ///
    /// [`ExactError::InputNotFinite`], as the exact product gives it.
    pub fn part(
        &self,
        input: &[u32],
        scheme: Scheme,
        first: u32,
    ) -> Result<Option<ScreenPart>, ExactError> {
        let activations = quantise_with(input, scheme)?;
        if activations.group != SCREEN_GROUP || activations.codes.len() != self.columns {
            return Ok(None);
        }
        let groups = self.columns / SCREEN_GROUP;
        // The sum of each group's code sizes; a group of zeros adds nothing
        // and its power, which is no input's, is left out.
        let sizes: Vec<i64> = activations
            .codes
            .chunks_exact(SCREEN_GROUP)
            .map(|codes| codes.iter().map(|&code| i64::from(code).abs()).sum())
            .collect();
        let Some(lowest) = (0..groups)
            .filter(|&g| sizes[g] != 0)
            .map(|g| activations.exponents[g])
            .max()
        else {
            return Ok(None);
        };
        // The groups that add something, each with the shift that lifts it to
        // the lowest power.
        let active: Vec<(usize, u32)> = (0..groups)
            .filter(|&g| sizes[g] != 0)
            .map(|g| (g, (lowest - activations.exponents[g]) as u32))
            .collect();
        // A group's bounds before the lift: a screen sum below 2^27 at a shift
        // of at most `shift_most`, less and plus a slack below half of it, so
        // below 2^(28 + shift_most). Lifted and added over the groups, a row's
        // bound needs `need` bits, which must fit an `i64`.
        let lift_most = active.iter().map(|&(_, lift)| lift).max().unwrap_or(0);
        let need = 28
            + i64::from(self.shift_most)
            + i64::from(lift_most)
            + i64::from(bits_of(active.len() as u128));
        if need > SCREEN_BITS {
            return Ok(None);
        }
        let rows = self.rows();
        let mut upper = Vec::with_capacity(rows);
        let mut best = i64::MIN;
        for row in 0..rows {
            let codes = &self.codes[row * self.columns..(row + 1) * self.columns];
            let shifts = &self.shifts[row * groups..(row + 1) * groups];
            let (mut low, mut high) = (0i64, 0i64);
            for &(g, lift) in &active {
                let at = g * SCREEN_GROUP;
                let sum = screen_dot(
                    &codes[at..at + SCREEN_GROUP],
                    &activations.codes[at..at + SCREEN_GROUP],
                );
                let t = u32::from(shifts[g]);
                let value = i64::from(sum) << t;
                let slack = if t == 0 { 0 } else { sizes[g] << (t - 1) };
                low += (value - slack) << lift;
                high += (value + slack) << lift;
            }
            best = best.max(low);
            upper.push(high);
        }
        if rows == 0 {
            return Ok(None);
        }
        let floor = screen_floor(best);
        Ok(Some(ScreenPart {
            lowest,
            best,
            rows: (0..rows)
                .filter(|&row| upper[row] >= floor)
                .map(|row| (first + row as u32, upper[row]))
                .collect(),
        }))
    }
}

/// A binary32 bit pattern as a signed whole number and the power of two it is
/// worth: the significand as stored, with its hidden bit and not made odd, so
/// that values of one size share a power. `None` for an infinity or a NaN.
#[must_use]
pub fn binary32_parts(bits: u32) -> Option<(i64, i32)> {
    let biased = (bits >> 23) & 0xff;
    if biased == 0xff {
        return None;
    }
    let magnitude = i64::from((bits & 0x7f_ffff) | (u32::from(biased != 0) << 23));
    let power = biased.max(1) as i32 - 150;
    Some((
        if bits >> 31 == 1 {
            -magnitude
        } else {
            magnitude
        },
        power,
    ))
}

/// The most powers apart the products of [`sum_round`] may lie and be folded
/// in an `i128`: buckets below 2^83 doubled 40 times stay below 2^124.
const FOLD_SPREAD: i32 = 40;

/// The binary32 bit pattern nearest the exact sum of `products[i] *
/// 2^powers[i]`, ties to even: what [`Sum`] gives for the same terms.
///
/// Products of one power are added in one `i128` bucket, which fewer than
/// 2^20 products below 2^63 keep below 2^83, and the buckets are folded once,
/// highest first, by doubling: one add a product and one a power, where the
/// register and [`Sum`] shift every term. Terms whose powers lie more than
/// [`FOLD_SPREAD`] apart, or more of them, are added by [`Sum`]. `buckets` is
/// the caller's, kept from call to call.
pub fn sum_round(products: &[i64], powers: &[i32], buckets: &mut Vec<i128>) -> u32 {
    let (mut lowest, mut highest) = (i32::MAX, i32::MIN);
    for (&product, &power) in products.iter().zip(powers) {
        if product != 0 {
            lowest = lowest.min(power);
            highest = highest.max(power);
        }
    }
    if lowest == i32::MAX {
        return 0;
    }
    if highest - lowest > FOLD_SPREAD || products.len() >= 1 << 20 {
        let mut sum = Sum::new();
        for (&product, &power) in products.iter().zip(powers) {
            sum.add(i128::from(product), power);
        }
        return sum.round();
    }
    buckets.clear();
    buckets.resize((highest - lowest) as usize + 1, 0);
    for (&product, &power) in products.iter().zip(powers) {
        if product != 0 {
            buckets[(power - lowest) as usize] += i128::from(product);
        }
    }
    let mut total = 0i128;
    for &bucket in buckets.iter().rev() {
        total = total + total + bucket;
    }
    round_whole(total, lowest)
}

#[cfg(test)]
mod narrow_tests {
    //! The narrow q4 product against the product as it was first written: the
    //! same unit sums and the same bits for every row, on matrices of every
    //! block, with and without zero points, half and binary32 scales, whole
    //! and ragged widths, both groupings, and rows whose powers lie too far
    //! apart for the narrow form.
    use super::*;

    /// A fixed sequence of words: the cases are the same on every run.
    struct Words(u64);

    impl Words {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        fn below(&mut self, bound: u64) -> u64 {
            self.next() % bound
        }
    }

    /// A finite binary32 pattern with its exponent field within `spread` of
    /// `middle`.
    fn binary32(words: &mut Words, middle: u32, spread: u32) -> u32 {
        let low = middle.saturating_sub(spread);
        let exponent = low + words.below(2 * u64::from(spread) + 1) as u32;
        let sign = (words.below(2) as u32) << 31;
        sign | (exponent.min(254) << 23) | (words.next() as u32 & 0x7f_ffff)
    }

    /// A finite half pattern with its exponent field within `spread` of 15.
    fn half(words: &mut Words, spread: u32) -> u16 {
        let spread = spread.min(15);
        let exponent = 15 - spread + words.below(2 * u64::from(spread) + 1) as u32;
        let sign = (words.below(2) as u16) << 15;
        sign | ((exponent.min(30) as u16) << 10) | (words.next() as u16 & 0x3ff)
    }

    struct Case {
        codes: Vec<u8>,
        scales: Vec<u8>,
        zeros: Option<Vec<u8>>,
        halves: bool,
        rows: usize,
        columns: usize,
        block: usize,
        input: Vec<u32>,
    }

    impl Case {
        fn matrix(&self) -> Q4Matrix<'_> {
            Q4Matrix {
                codes: &self.codes,
                scales: if self.halves {
                    Q4Scales::F16(&self.scales)
                } else {
                    Q4Scales::F32(&self.scales)
                },
                zeros: match &self.zeros {
                    None => Q4Zeros::Eight,
                    Some(bytes) => Q4Zeros::Packed(bytes),
                },
                rows: self.rows,
                columns: self.columns,
                block: self.block,
            }
        }
    }

    /// A matrix and an input. `scale_spread` and `input_spread` are how far
    /// apart, in powers of two, the scales and the inputs may lie.
    fn case(words: &mut Words, scale_spread: u32, input_spread: u32) -> Case {
        let block = Q4_BLOCKS[words.below(Q4_BLOCKS.len() as u64) as usize];
        let rows = 1 + words.below(6) as usize;
        let columns = 1 + words.below(4 * block as u64 + 7) as usize;
        let blocks = columns.div_ceil(block);
        let halves = words.below(2) == 0;
        let codes = (0..rows * blocks * block / 2)
            .map(|_| words.next() as u8)
            .collect();
        let mut scales = Vec::new();
        for _ in 0..rows * blocks {
            if halves {
                scales.extend(half(words, scale_spread).to_le_bytes());
            } else {
                scales.extend(binary32(words, 120, scale_spread).to_le_bytes());
            }
        }
        let zeros = (words.below(2) == 0).then(|| {
            (0..rows * blocks.div_ceil(2))
                .map(|_| words.next() as u8)
                .collect()
        });
        let input = (0..columns)
            .map(|_| {
                if words.below(11) == 0 {
                    0
                } else {
                    binary32(words, 127, input_spread)
                }
            })
            .collect();
        Case {
            codes,
            scales,
            zeros,
            halves,
            rows,
            columns,
            block,
            input,
        }
    }

    const SCHEMES: [Scheme; 2] = [
        Scheme {
            width: Width::Sixteen,
            grouping: Grouping::Groups,
        },
        Scheme {
            width: Width::Sixteen,
            grouping: Grouping::Vector,
        },
    ];

    #[test]
    fn unit_sums_are_the_reference_sums() -> Result<(), ExactError> {
        let mut words = Words(0x9e37_79b9_7f4a_7c15);
        for _ in 0..400 {
            let case = case(&mut words, 3, 6);
            for scheme in SCHEMES {
                let activations = quantise_with(&case.input, scheme)?;
                assert_eq!(
                    q4_unit_sums(&activations, &case.matrix())?,
                    q4_unit_sums_reference(&activations, &case.matrix())?,
                    "block {} columns {}",
                    case.block,
                    case.columns
                );
            }
        }
        Ok(())
    }

    #[test]
    fn rows_are_the_reference_rows() -> Result<(), ExactError> {
        let mut words = Words(0x2545_f491_4f6c_dd1d);
        // Close powers, where every row is narrow; then powers far enough
        // apart that rows leave the narrow form; then the whole binary32 range,
        // where rows reach subnormals and infinity.
        for (scale_spread, input_spread, cases) in [(3, 6, 600), (15, 40, 600), (110, 120, 600)] {
            for _ in 0..cases {
                let case = case(&mut words, scale_spread, input_spread);
                for scheme in SCHEMES {
                    assert_eq!(
                        q4_product_with(&case.input, &case.matrix(), scheme)?,
                        q4_product_reference(&case.input, &case.matrix(), scheme)?,
                        "block {} columns {} spreads {scale_spread} {input_spread}",
                        case.block,
                        case.columns
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn narrow_rounding_is_the_register_rounding() {
        let mut words = Words(0x0123_4567_89ab_cdef);
        // Every power from below the smallest subnormal to past the largest
        // finite value, with values of every length, ties included.
        for power in -260..200 {
            for _ in 0..400 {
                let length = 1 + words.below(63) as u32;
                let mut value = (words.next() >> (64 - length)) as i64;
                if words.below(4) == 0 {
                    // A one above a run of low zeros: an exact tie somewhere.
                    let zeros = words.below(u64::from(length)) as u32;
                    value = ((value >> zeros) | 1) << zeros;
                }
                if words.below(2) == 0 {
                    value = -value;
                }
                assert_eq!(
                    round_whole(i128::from(value), power),
                    round_exact_reference(i128::from(value), power),
                    "{value} * 2^{power}"
                );
            }
        }
        assert_eq!(round_whole(0, 5), round_exact_reference(0, 5));
        assert_eq!(
            round_whole(i128::from(i64::MIN + 1), 0),
            round_exact_reference(i128::from(i64::MIN + 1), 0)
        );
    }

    /// Every half, and binary32 patterns across the range: the narrow read
    /// of a scale is the [`Dyadic`] read of it, or both refuse it.
    #[test]
    fn narrow_scales_are_the_dyadic_scales() {
        let mut words = Words(0xfeed_face_cafe_beef);
        for half in 0..=u16::MAX {
            let bytes = half.to_le_bytes();
            let scales = Q4Scales::F16(&bytes);
            assert_eq!(
                scales.narrow_at(0).map(|(m, e)| (i128::from(m), e)),
                scales.at(0).map(|d| (d.mantissa, d.exponent)),
                "half {half:#06x}"
            );
        }
        for _ in 0..2_000_000 {
            let word = words.next() as u32;
            let bytes = word.to_le_bytes();
            let scales = Q4Scales::F32(&bytes);
            assert_eq!(
                scales.narrow_at(0).map(|(m, e)| (i128::from(m), e)),
                scales.at(0).map(|d| (d.mantissa, d.exponent)),
                "binary32 {word:#010x}"
            );
        }
    }

    /// A row whose two units lie 80 powers of two apart, which no `i64`
    /// holds: it must take the wide form and still be the reference row.
    #[test]
    fn a_row_past_the_bound_is_the_reference_row() -> Result<(), ExactError> {
        let scales: Vec<u8> = [0x7000_0000u32, 0x4800_0000]
            .iter()
            .flat_map(|s| s.to_le_bytes())
            .collect();
        let matrix = Q4Matrix {
            codes: &[0xffu8; 32],
            scales: Q4Scales::F32(&scales),
            zeros: Q4Zeros::Eight,
            rows: 1,
            columns: 64,
            block: 32,
        };
        let input = vec![0x3f80_0000u32; 64];
        assert_eq!(
            q4_product_with(&input, &matrix, SCHEMES[0])?,
            q4_product_reference(&input, &matrix, SCHEMES[0])?
        );
        Ok(())
    }
}

#[cfg(test)]
mod dense_tests {
    //! The narrow dense product against the product as it was first written:
    //! the same bits for every row, in every format and both layouts, under
    //! both groupings, on close and far powers, and the same refusal of a
    //! weight that is not finite.
    use super::*;

    struct Words(u64);

    impl Words {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        fn below(&mut self, bound: u64) -> u64 {
            self.next() % bound
        }
    }

    /// A finite half with its exponent field within `spread` of 12, zeros
    /// and subnormals among them.
    fn half(words: &mut Words, spread: u32) -> u16 {
        if words.below(13) == 0 {
            return (words.below(2) as u16) << 15;
        }
        let spread = spread.min(12);
        let exponent = 12 - spread + words.below(2 * u64::from(spread) + 1) as u32;
        ((words.below(2) as u16) << 15)
            | ((exponent.min(30) as u16) << 10)
            | (words.next() as u16 & 0x3ff)
    }

    fn binary32(words: &mut Words, middle: u32, spread: u32) -> u32 {
        let exponent =
            middle.saturating_sub(spread) + words.below(2 * u64::from(spread) + 1) as u32;
        ((words.below(2) as u32) << 31)
            | (exponent.min(254) << 23)
            | (words.next() as u32 & 0x7f_ffff)
    }

    const SCHEMES: [Scheme; 2] = [
        Scheme {
            width: Width::Sixteen,
            grouping: Grouping::Groups,
        },
        Scheme {
            width: Width::Sixteen,
            grouping: Grouping::Vector,
        },
    ];

    #[test]
    fn dense_rows_are_the_reference_rows() {
        let mut words = Words(0x6a09_e667_f3bc_c908);
        for (weight_spread, input_spread, cases) in [(3, 5, 500), (12, 40, 500), (12, 120, 500)] {
            for _ in 0..cases {
                let columns = 1 + words.below(150) as usize;
                let rows = 1 + words.below(5) as usize;
                let format = words.below(3);
                let mut bytes = Vec::new();
                for _ in 0..rows * columns {
                    match format {
                        0 => bytes.extend(half(&mut words, weight_spread).to_le_bytes()),
                        1 => bytes.extend(binary32(&mut words, 120, weight_spread).to_le_bytes()),
                        _ => bytes.extend(
                            (binary32(&mut words, 120, weight_spread) >> 16).to_le_bytes()[..2]
                                .iter(),
                        ),
                    }
                }
                let weights = match format {
                    0 => Dense::F16(&bytes),
                    1 => Dense::F32(&bytes),
                    _ => Dense::Bf16(&bytes),
                };
                let input: Vec<u32> = (0..columns)
                    .map(|_| {
                        if words.below(9) == 0 {
                            0
                        } else {
                            binary32(&mut words, 127, input_spread)
                        }
                    })
                    .collect();
                for layout in [DenseLayout::OutputMajor, DenseLayout::InputMajor] {
                    for scheme in SCHEMES {
                        assert_eq!(
                            dense_product_with(&input, weights, layout, columns, rows, scheme),
                            dense_product_reference(&input, weights, layout, columns, rows, scheme),
                            "format {format} {layout:?} columns {columns} spreads {weight_spread} {input_spread}"
                        );
                    }
                }
            }
        }
    }

    /// Every half: the branchless read is `half_fixed`'s, and both refuse
    /// the same halves.
    #[test]
    fn a_group_reads_every_half_as_half_fixed() {
        for bits in 0..=u16::MAX {
            let bytes = bits.to_le_bytes();
            for code in [1i16, -1, 32767, -32767, 0] {
                assert_eq!(
                    half_group(&bytes, &[code]),
                    half_fixed(bits).map(|w| i64::from(code) * w),
                    "half {bits:#06x} code {code}"
                );
            }
        }
    }

    /// An infinity or a NaN among a row's halves is refused as before, in
    /// whichever group it lies.
    #[test]
    fn a_half_that_is_not_finite_is_refused() {
        let columns = 70;
        let input = vec![0x3f80_0000u32; columns];
        for at in [0, 31, 32, 69] {
            for bad in [0x7c00u16, 0xfc00, 0x7e01] {
                let mut bytes = vec![0u8; 2 * columns * 2];
                bytes[2 * (columns + at)..2 * (columns + at) + 2]
                    .copy_from_slice(&bad.to_le_bytes());
                for scheme in SCHEMES {
                    let got = dense_product_with(
                        &input,
                        Dense::F16(&bytes),
                        DenseLayout::OutputMajor,
                        columns,
                        2,
                        scheme,
                    );
                    assert_eq!(got, Err(ExactError::ScaleNotFinite));
                    assert_eq!(
                        got,
                        dense_product_reference(
                            &input,
                            Dense::F16(&bytes),
                            DenseLayout::OutputMajor,
                            columns,
                            2,
                            scheme
                        )
                    );
                }
            }
        }
    }

    /// The direct rounding on totals wider than an `i64`.
    #[test]
    fn whole_rounding_is_the_register_rounding() {
        let mut words = Words(0xbb67_ae85_84ca_a73b);
        for power in -280..120 {
            for _ in 0..200 {
                let length = 1 + words.below(126) as u32;
                let wide = (u128::from(words.next()) << 64) | u128::from(words.next());
                let mut value = (wide >> (128 - length)) as i128;
                if words.below(4) == 0 {
                    let zeros = words.below(u64::from(length)) as u32;
                    value = ((value >> zeros) | 1) << zeros;
                }
                if words.below(2) == 0 {
                    value = -value;
                }
                assert_eq!(
                    round_whole(value, power),
                    round_exact_reference(value, power),
                    "{value} * 2^{power}"
                );
            }
        }
    }
}

#[cfg(test)]
mod sum_tests {
    //! [`Sum`] against the wide register: the same bits for the same terms,
    //! whether the sum stays in its `i128` or moves to the register, with
    //! terms that cancel and terms far apart; and [`round_exact`] against the
    //! rounding it replaced.
    use super::*;

    struct Words(u64);

    impl Words {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        fn below(&mut self, bound: u64) -> u64 {
            self.next() % bound
        }
    }

    fn term(words: &mut Words, most_bits: u64, middle: i32, spread: u64) -> (i128, i32) {
        let length = 1 + words.below(most_bits) as u32;
        let wide = (u128::from(words.next()) << 64) | u128::from(words.next());
        let mut value = (wide >> (128 - length)) as i128;
        if words.below(2) == 0 {
            value = -value;
        }
        if words.below(17) == 0 {
            value = 0;
        }
        (
            value,
            middle - spread as i32 + words.below(2 * spread + 1) as i32,
        )
    }

    #[test]
    fn a_sum_rounds_as_the_register_does() {
        let mut words = Words(0x3c6e_f372_fe94_f82b);
        // Short terms close together (never wide), long terms close together,
        // and terms far enough apart to move to the register.
        for (most_bits, spread, cases) in [(50, 20, 4000), (120, 6, 4000), (60, 120, 4000)] {
            for _ in 0..cases {
                let middle = -180 + words.below(300) as i32;
                let count = 1 + words.below(40);
                let mut sum = Sum::new();
                let mut row = Row::ZERO;
                let mut last = (0i128, 0i32);
                for i in 0..count {
                    let mut t = term(&mut words, most_bits, middle, spread);
                    if i > 0 && words.below(9) == 0 {
                        // The term before, taken away again.
                        t = (-last.0, last.1);
                    }
                    sum.add(t.0, t.1);
                    row.add_scaled(t.0.unsigned_abs(), t.1, t.0 < 0);
                    last = t;
                }
                assert_eq!(
                    sum.round(),
                    round_to_binary32_reference(&row),
                    "bits {most_bits} spread {spread}"
                );
            }
        }
    }

    #[test]
    fn far_terms_move_to_the_register() {
        let mut sum = Sum::new();
        sum.add(3, 100);
        sum.add(5, -200);
        assert!(sum.wide.is_some(), "300 powers apart cannot share an i128");
        let mut row = Row::ZERO;
        row.add_scaled(3, 100, false);
        row.add_scaled(5, -200, false);
        assert_eq!(sum.round(), round_to_binary32_reference(&row));
        assert_eq!(Sum::new().round(), round_to_binary32_reference(&Row::ZERO));
    }

    #[test]
    fn round_exact_is_the_register_rounding() {
        let mut words = Words(0xa54f_f53a_5f1d_36f1);
        for power in -300..140 {
            for _ in 0..150 {
                let (value, _) = term(&mut words, 127, 0, 0);
                assert_eq!(
                    round_exact(value, power),
                    round_exact_reference(value, power),
                    "{value} * 2^{power}"
                );
            }
        }
    }
}

#[cfg(test)]
mod register_tests {
    //! The register's rounding, its magnitude read once, against the rounding
    //! as it was first written: every power from below the smallest
    //! subnormal to past infinity, sums of several terms, both signs.
    use super::*;

    #[test]
    fn the_register_rounds_as_it_did() {
        let mut state = 0x510e_527f_ade6_82d1u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for power in -300..330 {
            for _ in 0..120 {
                let mut row = Row::ZERO;
                for _ in 0..1 + next() % 4 {
                    let length = 1 + (next() % 120) as u32;
                    let wide = (u128::from(next()) << 64) | u128::from(next());
                    let mut magnitude = wide >> (128 - length);
                    if next() % 4 == 0 {
                        // A one above a run of low zeros: a tie somewhere.
                        let zeros = (next() % u64::from(length)) as u32;
                        magnitude = ((magnitude >> zeros) | 1) << zeros;
                    }
                    let lift = (next() % 9) as i32 - 4;
                    row.add_scaled(magnitude, power + lift, next() % 2 == 0);
                }
                assert_eq!(
                    round_to_binary32(&row),
                    round_to_binary32_reference(&row),
                    "near 2^{power}"
                );
            }
        }
        assert_eq!(
            round_to_binary32(&Row::ZERO),
            round_to_binary32_reference(&Row::ZERO)
        );
    }
}

#[cfg(test)]
mod screen_tests {
    //! The head's screen against the head's exact product: every code within
    //! half a step of its half, and the row that holds the first largest
    //! logit always among the rows the screen leaves, on rows that differ
    //! widely, rows that nearly tie, rows that tie exactly, and inputs whose
    //! powers lie far apart.
    use super::*;

    struct Words(u64);

    impl Words {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        fn below(&mut self, bound: u64) -> u64 {
            self.next() % bound
        }
    }

    const SCHEME: Scheme = Scheme {
        width: Width::Sixteen,
        grouping: Grouping::Groups,
    };

    fn half(words: &mut Words, spread: u32) -> u16 {
        if words.below(29) == 0 {
            return (words.below(2) as u16) << 15;
        }
        let exponent = 12 - spread.min(12) + words.below(2 * u64::from(spread.min(12)) + 1) as u32;
        ((words.below(2) as u16) << 15) | ((exponent as u16) << 10) | (words.next() as u16 & 0x3ff)
    }

    fn binary32(words: &mut Words, spread: u32) -> u32 {
        let exponent = 127 - spread + words.below(2 * u64::from(spread) + 1) as u32;
        ((words.below(2) as u32) << 31) | (exponent << 23) | (words.next() as u32 & 0x7f_ffff)
    }

    /// The first largest logit's row, as `cpu-decode` picks it.
    fn first_largest(logits: &[u32]) -> usize {
        let key = |bits: u32| {
            if bits >> 31 == 1 {
                -i64::from(bits & 0x7fff_ffff)
            } else {
                i64::from(bits)
            }
        };
        let mut best = 0;
        for (i, &bits) in logits.iter().enumerate() {
            if key(bits) > key(logits[best]) {
                best = i;
            }
        }
        best
    }

    #[test]
    fn every_code_is_within_half_a_step_of_its_half() {
        let mut words = Words(0x1f83_d9ab_fb41_bd6b);
        for spread in [0, 2, 6, 12] {
            let bytes: Vec<u8> = (0..64 * SCREEN_GROUP)
                .flat_map(|_| half(&mut words, spread).to_le_bytes())
                .collect();
            let screen =
                HeadScreen::of(Dense::F16(&bytes), SCREEN_GROUP).expect("halves in whole groups");
            for (i, pair) in bytes.chunks_exact(2).enumerate() {
                let unit = half_fixed(u16::from_le_bytes([pair[0], pair[1]])).expect("finite");
                let t = u32::from(screen.shifts[i / SCREEN_GROUP]);
                let off = (unit - (i64::from(screen.codes[i]) << t)).abs();
                let most = if t == 0 { 0 } else { 1i64 << (t - 1) };
                assert!(off <= most, "half {i}: {off} past {most} at shift {t}");
            }
        }
    }

    #[test]
    fn the_first_largest_row_is_always_a_candidate() -> Result<(), ExactError> {
        let mut words = Words(0x5be0_cd19_137e_2179);
        let (mut screened, mut kept, mut seen) = (0u64, 0u64, 0u64);
        // Rows that differ widely; rows drawn close together; inputs whose
        // groups lie far apart in power; and halves so small the screen
        // holds them exactly (a spread of 99 here), where rows one unit apart
        // have no slack between them and round to the same logit.
        for (weight_spread, input_spread, near, cases) in [
            (4, 3, false, 300),
            (1, 2, true, 300),
            (6, 30, false, 300),
            (99, 12, true, 4000),
            // Large halves and inputs whose powers lie far apart, on rows
            // that nearly tie: past what an `i64` holds, every row is
            // multiplied.
            (12, 40, true, 1000),
        ] {
            for _ in 0..cases {
                let columns = SCREEN_GROUP * (1 + words.below(4) as usize);
                let rows = 2 + words.below(40) as usize;
                let mut bytes: Vec<u8> = (0..rows * columns)
                    .flat_map(|_| {
                        if weight_spread == 99 {
                            // A subnormal below 128 units, either sign.
                            (((words.below(2) as u16) << 15) | (words.below(128) as u16))
                                .to_le_bytes()
                        } else {
                            half(&mut words, weight_spread).to_le_bytes()
                        }
                    })
                    .collect();
                if near {
                    // Later rows are an earlier row with one half moved by
                    // its last bit, or left as it is: near ties and ties.
                    for row in 1..rows {
                        if words.below(3) != 0 {
                            let from = words.below(row as u64) as usize;
                            let copy = bytes[2 * from * columns..2 * (from + 1) * columns].to_vec();
                            bytes[2 * row * columns..2 * (row + 1) * columns]
                                .copy_from_slice(&copy);
                            if words.below(2) == 0 {
                                bytes
                                    [2 * (row * columns + words.below(columns as u64) as usize)] ^=
                                    1;
                            }
                        }
                    }
                }
                let input: Vec<u32> = (0..columns)
                    .map(|_| {
                        if words.below(13) == 0 {
                            0
                        } else {
                            binary32(&mut words, input_spread)
                        }
                    })
                    .collect();
                let weights = Dense::F16(&bytes);
                let logits = dense_product_with(
                    &input,
                    weights,
                    DenseLayout::OutputMajor,
                    columns,
                    rows,
                    SCHEME,
                )?;
                let screen = HeadScreen::of(weights, columns).expect("halves in whole groups");
                assert_eq!(screen.rows(), rows);
                seen += 1;
                if let Some(candidates) = screen.candidates(&input, SCHEME)? {
                    screened += 1;
                    kept += candidates.len() as u64;
                    let best = first_largest(&logits);
                    assert!(
                        candidates.contains(&best),
                        "row {best} holds the first largest logit and was left out: {candidates:?}"
                    );
                    assert!(
                        candidates.windows(2).all(|pair| pair[0] < pair[1]),
                        "in order"
                    );
                    // The pick among the candidates' exact logits is the pick.
                    let among: Vec<u32> = candidates.iter().map(|&row| logits[row]).collect();
                    assert_eq!(candidates[first_largest(&among)], best);
                }
            }
        }
        assert!(
            screened * 2 > seen,
            "{screened} of {seen} heads were screened"
        );
        assert!(kept > screened, "some screens kept more than one row");
        Ok(())
    }

    #[test]
    fn what_cannot_be_screened_is_left_to_the_exact_product() -> Result<(), ExactError> {
        let halves = vec![0u8; 2 * 2 * SCREEN_GROUP];
        // Not halves, a ragged width, and a half that is not finite.
        assert_eq!(HeadScreen::of(Dense::F32(&halves), SCREEN_GROUP), None);
        assert_eq!(HeadScreen::of(Dense::F16(&halves), SCREEN_GROUP - 1), None);
        let mut bad = halves.clone();
        bad[1] = 0x7c;
        assert_eq!(HeadScreen::of(Dense::F16(&bad), SCREEN_GROUP), None);
        // Every input zero, and a grouping the screen does not read.
        let screen =
            HeadScreen::of(Dense::F16(&halves), SCREEN_GROUP).expect("halves in whole groups");
        assert_eq!(screen.candidates(&[0; SCREEN_GROUP], SCHEME)?, None);
        let by_vector = Scheme {
            width: Width::Sixteen,
            grouping: Grouping::Vector,
        };
        assert_eq!(
            screen.candidates(&[0x3f80_0000; SCREEN_GROUP], by_vector)?,
            None
        );
        // An input that is not finite is refused as the exact product refuses it.
        assert_eq!(
            screen.candidates(&[0x7f80_0000; SCREEN_GROUP], SCHEME),
            Err(ExactError::InputNotFinite)
        );
        Ok(())
    }
}

#[cfg(test)]
mod fold_tests {
    //! [`sum_round`] against the register as first written, and
    //! [`binary32_parts`] against [`Dyadic::from_binary32`].
    use super::*;

    struct Words(u64);

    impl Words {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        fn below(&mut self, bound: u64) -> u64 {
            self.next() % bound
        }
    }

    #[test]
    fn a_folded_sum_rounds_as_the_register_does() {
        let mut words = Words(0x0f6d_2b30_8a13_c977);
        let mut buckets = Vec::new();
        // Products as a dot of two binary32 rows makes them, powers close and
        // far, zeros among them, terms that cancel, and long rows.
        for (bits, spread, cases) in [
            (48, 12, 3000),
            (55, 30, 3000),
            (63, 80, 2000),
            (20, 4, 2000),
        ] {
            for _ in 0..cases {
                let count = 1 + words.below(if cases == 2000 && bits == 20 {
                    3000
                } else {
                    200
                }) as usize;
                let middle = -200 + words.below(300) as i32;
                let (mut products, mut powers): (Vec<i64>, Vec<i32>) = (Vec::new(), Vec::new());
                for i in 0..count {
                    let length = 1 + words.below(bits) as u32;
                    let mut product = (words.next() >> (64 - length)) as i64;
                    if length == 64 {
                        product >>= 1;
                    }
                    if words.below(2) == 0 {
                        product = -product;
                    }
                    if words.below(9) == 0 {
                        product = 0;
                    }
                    let mut power = middle - spread as i32 / 2 + words.below(spread + 1) as i32;
                    if i > 0 && words.below(11) == 0 {
                        product = -products[i - 1];
                        power = powers[i - 1];
                    }
                    products.push(product);
                    powers.push(power);
                }
                let mut row = Row::ZERO;
                for (&product, &power) in products.iter().zip(&powers) {
                    row.add_scaled(product.unsigned_abs().into(), power, product < 0);
                }
                assert_eq!(
                    sum_round(&products, &powers, &mut buckets),
                    round_to_binary32_reference(&row),
                    "{count} products, spread {spread}"
                );
            }
        }
        assert_eq!(sum_round(&[], &[], &mut buckets), 0);
        assert_eq!(sum_round(&[0, 0], &[5, -900], &mut buckets), 0);
    }

    #[test]
    fn parts_are_the_dyadic_value() {
        let mut words = Words(0x2b8e_1f4d_93c6_5a07);
        let specials = [
            0u32,
            0x8000_0000,
            1,
            0x8000_0001,
            0x007f_ffff,
            0x0080_0000,
            0x7f7f_ffff,
            0xff7f_ffff,
            0x7f80_0000,
            0xff80_0000,
            0x7fc0_0000,
        ];
        let drawn = (0..1_000_000).map(|_| words.next() as u32);
        for bits in specials.into_iter().chain(drawn) {
            let parts = binary32_parts(bits);
            let dyadic = Dyadic::from_binary32(bits);
            assert_eq!(parts.is_some(), dyadic.is_some(), "{bits:#010x}");
            if let (Some((whole, power)), Some(d)) = (parts, dyadic) {
                if d.mantissa == 0 {
                    assert_eq!(whole, 0, "{bits:#010x}");
                } else {
                    assert!(d.exponent >= power, "{bits:#010x}");
                    assert_eq!(
                        i128::from(whole),
                        d.mantissa << (d.exponent - power) as u32,
                        "{bits:#010x}"
                    );
                }
            }
        }
    }
}

#[cfg(test)]
mod part_tests {
    //! A head screened in runs of rows, each run in its own screen, gives the
    //! candidates the whole head gives, and a part survives its bytes.
    use super::*;

    struct Words(u64);

    impl Words {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        fn below(&mut self, bound: u64) -> u64 {
            self.next() % bound
        }
    }

    const SCHEME: Scheme = Scheme {
        width: Width::Sixteen,
        grouping: Grouping::Groups,
    };

    #[test]
    fn runs_of_rows_give_the_whole_head_candidates() -> Result<(), ExactError> {
        let mut words = Words(0x51a4_c8e2_0bd3_9f67);
        let mut compared = 0;
        for case in 0..1500 {
            let columns = SCREEN_GROUP * (1 + words.below(4) as usize);
            let rows = 2 + words.below(60) as usize;
            let mut bytes: Vec<u8> = (0..rows * columns)
                .flat_map(|_| {
                    let exponent = 8 + words.below(8) as u16;
                    ((((words.below(2)) as u16) << 15)
                        | (exponent << 10)
                        | (words.next() as u16 & 0x3ff))
                        .to_le_bytes()
                })
                .collect();
            // Near ties: rows copied from earlier rows, some moved by one bit.
            if case % 2 == 0 {
                for row in 1..rows {
                    if words.below(3) == 0 {
                        let from = words.below(row as u64) as usize;
                        let copy = bytes[2 * from * columns..2 * (from + 1) * columns].to_vec();
                        bytes[2 * row * columns..2 * (row + 1) * columns].copy_from_slice(&copy);
                        if words.below(2) == 0 {
                            bytes[2 * (row * columns + words.below(columns as u64) as usize)] ^= 1;
                        }
                    }
                }
            }
            let input: Vec<u32> = (0..columns)
                .map(|_| {
                    let exponent = 120 + words.below(14) as u32;
                    (((words.below(2)) as u32) << 31)
                        | (exponent << 23)
                        | (words.next() as u32 & 0x7f_ffff)
                })
                .collect();
            let whole =
                HeadScreen::of(Dense::F16(&bytes), columns).expect("halves in whole groups");
            let expected = whole.candidates(&input, SCHEME)?;
            // The head cut into runs, as helpers hold it: helper h of n holds
            // rows rows * h / n up to rows * (h + 1) / n.
            let n = 1 + words.below(8) as usize;
            let mut parts = Vec::new();
            let mut every = true;
            for h in 0..n {
                let (start, end) = (rows * h / n, rows * (h + 1) / n);
                if start == end {
                    continue;
                }
                let run = HeadScreen::of(
                    Dense::F16(&bytes[2 * start * columns..2 * end * columns]),
                    columns,
                )
                .expect("halves in whole groups");
                match run.part(&input, SCHEME, start as u32)? {
                    Some(part) => {
                        // Through its bytes, as a helper hands it over.
                        let again = ScreenPart::from_bytes(&ScreenPart::to_bytes(Some(&part)));
                        assert_eq!(again.as_ref(), Some(&part));
                        parts.push(part);
                    }
                    None => every = false,
                }
            }
            if expected.is_some() && every {
                assert_eq!(screen_finish(&parts), expected, "case {case}, {n} runs");
                // Helpers answer in any order: the merge is the same.
                parts.reverse();
                assert_eq!(
                    screen_finish(&parts),
                    expected,
                    "case {case}, {n} runs reversed"
                );
                compared += 1;
            }
        }
        assert!(compared > 1000, "{compared} heads were compared");
        assert_eq!(ScreenPart::from_bytes(&ScreenPart::to_bytes(None)), None);
        assert_eq!(screen_finish(&[]), None);
        // Rows out of order are not runs: every row is multiplied.
        let unordered = ScreenPart {
            lowest: 0,
            best: 1 << 40,
            rows: vec![(5, 1 << 40), (3, 1 << 40)],
        };
        assert_eq!(screen_finish(&[unordered]), None);
        Ok(())
    }
}
