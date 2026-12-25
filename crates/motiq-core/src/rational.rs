use std::fmt;
use std::str::FromStr;

use num_rational::Ratio;
use serde::{Deserialize, Serialize};

use crate::CoreError;

/// Exact rational frame rate (e.g. 24000/1001, 60/1) to avoid floating-point audio drift.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct RationalFps {
    num: u64,
    den: u64,
}

impl RationalFps {
    pub fn new(num: u64, den: u64) -> Result<Self, CoreError> {
        if den == 0 {
            return Err(CoreError::ZeroDenominator);
        }
        let reduced = Ratio::new(num, den);
        Ok(Self {
            num: *reduced.numer(),
            den: *reduced.denom(),
        })
    }

    pub const fn num(self) -> u64 {
        self.num
    }

    pub const fn den(self) -> u64 {
        self.den
    }

    pub fn as_ratio(self) -> Ratio<u64> {
        Ratio::new(self.num, self.den)
    }

    pub fn as_f64(self) -> f64 {
        self.num as f64 / self.den as f64
    }

    pub fn is_ntsc_fractional(self) -> bool {
        self.den == 1001 && self.num % 1000 == 0
    }

    /// Maps a nominal integer target FPS (e.g. 60) to Safe FPS matching NTSC 1000/1001 cadence
    /// when the source uses NTSC drop-frame timing (e.g. 24000/1001 -> 60000/1001).
    pub fn resolve_safe_target(self, target_nominal_fps: u32, safe_fps: bool) -> Result<Self, CoreError> {
        if safe_fps && self.is_ntsc_fractional() {
            Self::new(u64::from(target_nominal_fps) * 1000, 1001)
        } else {
            Self::new(u64::from(target_nominal_fps), 1)
        }
    }

    pub fn scale(self, multiplier_num: u64, multiplier_den: u64) -> Result<Self, CoreError> {
        if multiplier_den == 0 {
            return Err(CoreError::ZeroDenominator);
        }
        let ratio = self.as_ratio() * Ratio::new(multiplier_num, multiplier_den);
        Ok(Self {
            num: *ratio.numer(),
            den: *ratio.denom(),
        })
    }

    pub fn ffmpeg_string(self) -> String {
        if self.den == 1 {
            format!("{}", self.num)
        } else {
            format!("{}/{}", self.num, self.den)
        }
    }
}

impl fmt::Display for RationalFps {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.den == 1 {
            write!(f, "{} fps", self.num)
        } else {
            write!(f, "{}/{} ({:.3} fps)", self.num, self.den, self.as_f64())
        }
    }
}

impl FromStr for RationalFps {
    type Err = CoreError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let trimmed = s.trim();
        if let Some((n_str, d_str)) = trimmed.split_once('/') {
            let num: u64 = n_str
                .trim()
                .parse()
                .map_err(|_| CoreError::InvalidRational(s.to_string()))?;
            let den: u64 = d_str
                .trim()
                .parse()
                .map_err(|_| CoreError::InvalidRational(s.to_string()))?;
            return Self::new(num, den);
        }

        if let Ok(int_fps) = trimmed.parse::<u64>() {
            return Self::new(int_fps, 1);
        }

        let float_fps: f64 = trimmed
            .parse()
            .map_err(|_| CoreError::InvalidRational(s.to_string()))?;
        if !float_fps.is_finite() || float_fps <= 0.0 {
            return Err(CoreError::InvalidRational(s.to_string()));
        }
        let scaled = (float_fps * 1000.0).round() as u64;
        Self::new(scaled, 1000)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ntsc_safe_fps_preserves_1001_denominator() {
        let src: RationalFps = "24000/1001".parse().unwrap();
        assert!(src.is_ntsc_fractional());
        let dst = src.resolve_safe_target(60, true).unwrap();
        assert_eq!(dst.num(), 60000);
        assert_eq!(dst.den(), 1001);
        assert_eq!(dst.ffmpeg_string(), "60000/1001");
    }

    #[test]
    fn integer_fps_stays_integer() {
        let src: RationalFps = "60/1".parse().unwrap();
        assert!(!src.is_ntsc_fractional());
        let dst = src.resolve_safe_target(120, true).unwrap();
        assert_eq!(dst.num(), 120);
        assert_eq!(dst.den(), 1);
    }

    #[test]
    fn zero_denominator_is_rejected() {
        assert!(RationalFps::new(24, 0).is_err());
        assert!("0/0".parse::<RationalFps>().is_err());
    }
}
