use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ColorRange {
    #[default]
    Unknown,
    Limited,
    Full,
}

impl ColorRange {
    pub fn from_ffprobe(raw: Option<&str>) -> Self {
        match raw.map(|s| s.to_ascii_lowercase()).as_deref() {
            Some("tv" | "mpeg" | "limited") => Self::Limited,
            Some("pc" | "jpeg" | "full") => Self::Full,
            _ => Self::Unknown,
        }
    }

    pub fn ffmpeg_value(self) -> Option<&'static str> {
        match self {
            Self::Limited => Some("tv"),
            Self::Full => Some("pc"),
            Self::Unknown => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ColorMetadata {
    pub pixel_format: String,
    pub bit_depth: u8,
    pub color_space: Option<String>,
    pub color_transfer: Option<String>,
    pub color_primaries: Option<String>,
    pub color_range: ColorRange,
    pub mastering_display: Option<String>,
    pub content_light_level: Option<String>,
}

impl Default for ColorMetadata {
    fn default() -> Self {
        Self {
            pixel_format: "yuv420p".to_string(),
            bit_depth: 8,
            color_space: Some("bt709".to_string()),
            color_transfer: Some("bt709".to_string()),
            color_primaries: Some("bt709".to_string()),
            color_range: ColorRange::Limited,
            mastering_display: None,
            content_light_level: None,
        }
    }
}

impl ColorMetadata {
    pub fn is_hdr(&self) -> bool {
        let trc_hdr = matches!(
            self.color_transfer.as_deref(),
            Some("smpte2084" | "arib-std-b67")
        );
        let primaries_2020 = matches!(self.color_primaries.as_deref(), Some("bt2020"));
        trc_hdr || (primaries_2020 && self.bit_depth >= 10)
    }

    pub fn requires_high_bit_depth(&self) -> bool {
        self.bit_depth > 8 || self.is_hdr()
    }

    /// Emits explicit FFmpeg color signaling flags so encoders never drop BT.709/BT.2020 tags.
    pub fn to_ffmpeg_encode_args(&self) -> Vec<String> {
        let mut args = Vec::new();
        if let Some(cs) = &self.color_space {
            if cs != "unknown" {
                args.push("-colorspace".to_string());
                args.push(cs.clone());
            }
        }
        if let Some(trc) = &self.color_transfer {
            if trc != "unknown" {
                args.push("-color_trc".to_string());
                args.push(trc.clone());
            }
        }
        if let Some(prim) = &self.color_primaries {
            if prim != "unknown" {
                args.push("-color_primaries".to_string());
                args.push(prim.clone());
            }
        }
        if let Some(range) = self.color_range.ffmpeg_value() {
            args.push("-color_range".to_string());
            args.push(range.to_string());
        }
        args
    }

    /// Builds an FFmpeg `hevc_metadata` or `h264_metadata` bitstream filter with ITU-T H.273
    /// VUI codes. Hardware encoders like AMD `hevc_amf` often drop `-color_trc`/`-color_primaries`
    /// on 10-bit streams, causing players to misinterpret SDR BT.709 as HDR10 PQ.
    pub fn to_vui_metadata_bsf(&self, encoder: &str) -> Option<String> {
        let filter_name = if encoder.contains("hevc") || encoder.contains("x265") {
            "hevc_metadata"
        } else if encoder.contains("h264") || encoder.contains("x264") {
            "h264_metadata"
        } else {
            return None;
        };

        let primaries = match self.color_primaries.as_deref() {
            Some("bt709") => 1,
            Some("bt470bg") => 5,
            Some("smpte170m") => 6,
            Some("bt2020") => 9,
            _ if self.is_hdr() => 9,
            _ => 1,
        };

        let transfer = match self.color_transfer.as_deref() {
            Some("bt709") => 1,
            Some("smpte170m") => 6,
            Some("iec61966-2-1") => 13,
            Some("bt2020-10") => 14,
            Some("bt2020-12") => 15,
            Some("smpte2084") => 16,
            Some("arib-std-b67") => 18,
            _ => 1,
        };

        let matrix = match self.color_space.as_deref() {
            Some("bt709") => 1,
            Some("bt470bg") => 5,
            Some("smpte170m" | "fcc") => 6,
            Some("bt2020nc" | "bt2020ncl") => 9,
            Some("bt2020c") => 10,
            _ if self.is_hdr() => 9,
            _ => 1,
        };

        let full_range = match self.color_range {
            ColorRange::Full => 1,
            ColorRange::Limited | ColorRange::Unknown => 0,
        };

        Some(format!(
            "{filter_name}=colour_primaries={primaries}:transfer_characteristics={transfer}:matrix_coefficients={matrix}:video_full_range_flag={full_range}"
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_hdr10_metadata() {
        let meta = ColorMetadata {
            pixel_format: "yuv420p10le".to_string(),
            bit_depth: 10,
            color_space: Some("bt2020nc".to_string()),
            color_transfer: Some("smpte2084".to_string()),
            color_primaries: Some("bt2020".to_string()),
            color_range: ColorRange::Limited,
            mastering_display: None,
            content_light_level: None,
        };
        assert!(meta.is_hdr());
        assert!(meta.requires_high_bit_depth());
        let args = meta.to_ffmpeg_encode_args();
        assert!(args.contains(&"smpte2084".to_string()));
        assert!(args.contains(&"tv".to_string()));
        assert_eq!(
            meta.to_vui_metadata_bsf("hevc_amf").as_deref(),
            Some("hevc_metadata=colour_primaries=9:transfer_characteristics=16:matrix_coefficients=9:video_full_range_flag=0")
        );
    }

    #[test]
    fn builds_bt709_vui_filter_for_10bit_sdr_amf() {
        let meta = ColorMetadata::default();
        assert_eq!(
            meta.to_vui_metadata_bsf("hevc_amf").as_deref(),
            Some("hevc_metadata=colour_primaries=1:transfer_characteristics=1:matrix_coefficients=1:video_full_range_flag=0")
        );
        assert_eq!(
            meta.to_vui_metadata_bsf("h264_amf").as_deref(),
            Some("h264_metadata=colour_primaries=1:transfer_characteristics=1:matrix_coefficients=1:video_full_range_flag=0")
        );
        assert_eq!(meta.to_vui_metadata_bsf("libsvtav1"), None);
    }
}
