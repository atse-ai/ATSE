use thiserror::Error;

/// Errors produced while decoding or validating ATSE structures.
///
/// Every variant describes a *rejected* input: the format layer never
/// "repairs" a file. Callers must treat any error as "do not trust this file".
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum FormatError {
    #[error("not an ATSE file (bad magic)")]
    BadMagic,

    #[error("unsupported format version {major}.{minor} (this build supports major {supported})")]
    UnsupportedVersion { major: u16, minor: u16, supported: u16 },

    #[error("file requires unknown incompatible feature flags {0:#018x}")]
    UnknownIncompatibleFlags(u64),

    #[error("header checksum mismatch (stored {stored:#010x}, computed {computed:#010x})")]
    HeaderChecksum { stored: u32, computed: u32 },

    #[error("truncated data while reading {what}")]
    Truncated { what: &'static str },

    #[error("invalid {what}: {detail}")]
    Invalid { what: &'static str, detail: String },

    #[error("unknown {what} code {code}")]
    UnknownCode { what: &'static str, code: u8 },

    #[error("tensor '{tensor}': {detail}")]
    InvalidTensor { tensor: String, detail: String },

    #[error("blocks overlap: [{a_start}, {a_end}) and [{b_start}, {b_end})")]
    OverlappingBlocks { a_start: u64, a_end: u64, b_start: u64, b_end: u64 },
}

impl FormatError {
    pub(crate) fn invalid(what: &'static str, detail: impl Into<String>) -> Self {
        FormatError::Invalid { what, detail: detail.into() }
    }

    pub(crate) fn tensor(name: &str, detail: impl Into<String>) -> Self {
        FormatError::InvalidTensor { tensor: name.to_owned(), detail: detail.into() }
    }
}

pub type Result<T> = std::result::Result<T, FormatError>;
