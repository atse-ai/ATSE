//! Fixed-size 128-byte file header (FORMAT_SPEC.md §2).

use crate::error::{FormatError, Result};

/// `\x89 A T S E \r \n \x1a` — PNG-style magic: the high-bit byte catches 7-bit
/// transports, CR LF catches newline translation, 0x1A stops DOS `type`.
pub const MAGIC: [u8; 8] = [0x89, b'A', b'T', b'S', b'E', b'\r', b'\n', 0x1A];
pub const HEADER_SIZE: usize = 128;
pub const VERSION_MAJOR: u16 = 1;
pub const VERSION_MINOR: u16 = 3;

/// Largest permitted data alignment (1 MiB).
pub const MAX_ALIGNMENT: u32 = 1 << 20;

/// Feature flags. Bits 0..32 are *compatible* (a reader may ignore unknown
/// ones); bits 32..64 are *incompatible* (a reader must reject unknown ones).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Flags(pub u64);

impl Flags {
    /// Every block record carries a 32-byte BLAKE3 hash of its stored bytes.
    pub const BLOCK_HASHES: u64 = 1 << 0;

    const KNOWN_COMPAT: u64 = Self::BLOCK_HASHES;
    const KNOWN_INCOMPAT: u64 = 0;
    const INCOMPAT_MASK: u64 = 0xFFFF_FFFF_0000_0000;

    pub fn has(self, bit: u64) -> bool {
        self.0 & bit != 0
    }

    pub fn block_hashes(self) -> bool {
        self.has(Self::BLOCK_HASHES)
    }

    fn check_supported(self) -> Result<()> {
        let unknown_incompat = self.0 & Self::INCOMPAT_MASK & !Self::KNOWN_INCOMPAT;
        if unknown_incompat != 0 {
            return Err(FormatError::UnknownIncompatibleFlags(unknown_incompat));
        }
        let _ = Self::KNOWN_COMPAT; // unknown compatible bits are ignored by design
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Header {
    pub version_major: u16,
    pub version_minor: u16,
    pub flags: Flags,
    /// Alignment (bytes, power of two) of every block's start offset.
    pub alignment: u32,
    pub data_offset: u64,
    pub data_size: u64,
    pub index_offset: u64,
    pub index_size: u64,
    /// BLAKE3 hash of the `index_size` bytes at `index_offset`.
    pub index_hash: [u8; 32],
}

impl Header {
    pub fn encode(&self) -> [u8; HEADER_SIZE] {
        let mut b = [0u8; HEADER_SIZE];
        b[0..8].copy_from_slice(&MAGIC);
        b[8..10].copy_from_slice(&self.version_major.to_le_bytes());
        b[10..12].copy_from_slice(&self.version_minor.to_le_bytes());
        b[12..16].copy_from_slice(&(HEADER_SIZE as u32).to_le_bytes());
        b[16..24].copy_from_slice(&self.flags.0.to_le_bytes());
        b[24..28].copy_from_slice(&self.alignment.to_le_bytes());
        // 28..32 reserved (zero)
        b[32..40].copy_from_slice(&self.data_offset.to_le_bytes());
        b[40..48].copy_from_slice(&self.data_size.to_le_bytes());
        b[48..56].copy_from_slice(&self.index_offset.to_le_bytes());
        b[56..64].copy_from_slice(&self.index_size.to_le_bytes());
        b[64..96].copy_from_slice(&self.index_hash);
        // 96..124 reserved (zero)
        let crc = crc32fast::hash(&b[0..124]);
        b[124..128].copy_from_slice(&crc.to_le_bytes());
        b
    }

    /// Decode and check magic, checksum, version, flags and alignment.
    /// Region bounds are checked later by [`crate::validate`], which needs the
    /// file length.
    pub fn decode(buf: &[u8]) -> Result<Header> {
        if buf.len() < 8 || buf[0..8] != MAGIC {
            return Err(FormatError::BadMagic);
        }
        if buf.len() < HEADER_SIZE {
            return Err(FormatError::Truncated { what: "header" });
        }
        let b = &buf[..HEADER_SIZE];
        let u16_at = |o: usize| u16::from_le_bytes([b[o], b[o + 1]]);
        let u32_at = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
        let u64_at = |o: usize| u64::from_le_bytes(b[o..o + 8].try_into().unwrap());

        let version_major = u16_at(8);
        let version_minor = u16_at(10);
        // Check version before the checksum so a future format with a
        // different header layout reports "unsupported", not "corrupt".
        if version_major != VERSION_MAJOR {
            return Err(FormatError::UnsupportedVersion {
                major: version_major,
                minor: version_minor,
                supported: VERSION_MAJOR,
            });
        }
        let stored = u32_at(124);
        let computed = crc32fast::hash(&b[0..124]);
        if stored != computed {
            return Err(FormatError::HeaderChecksum { stored, computed });
        }
        let header_size = u32_at(12);
        if header_size as usize != HEADER_SIZE {
            return Err(FormatError::invalid("header", format!("header_size {header_size} != {HEADER_SIZE}")));
        }
        let flags = Flags(u64_at(16));
        flags.check_supported()?;
        let alignment = u32_at(24);
        if alignment == 0 || !alignment.is_power_of_two() || alignment > MAX_ALIGNMENT {
            return Err(FormatError::invalid("header", format!("alignment {alignment} must be a power of two <= {MAX_ALIGNMENT}")));
        }
        let mut index_hash = [0u8; 32];
        index_hash.copy_from_slice(&b[64..96]);
        Ok(Header {
            version_major,
            version_minor,
            flags,
            alignment,
            data_offset: u64_at(32),
            data_size: u64_at(40),
            index_offset: u64_at(48),
            index_size: u64_at(56),
            index_hash,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Header {
        Header {
            version_major: VERSION_MAJOR,
            version_minor: VERSION_MINOR,
            flags: Flags(Flags::BLOCK_HASHES),
            alignment: 4096,
            data_offset: 4096,
            data_size: 8192,
            index_offset: 12288,
            index_size: 300,
            index_hash: [7u8; 32],
        }
    }

    #[test]
    fn roundtrip() {
        let h = sample();
        assert_eq!(Header::decode(&h.encode()).unwrap(), h);
    }

    #[test]
    fn rejects_bad_magic_crc_version_flags() {
        let mut b = sample().encode();
        b[1] = b'X';
        assert_eq!(Header::decode(&b), Err(FormatError::BadMagic));

        let mut b = sample().encode();
        b[40] ^= 1;
        assert!(matches!(Header::decode(&b), Err(FormatError::HeaderChecksum { .. })));

        let mut h = sample();
        h.version_major = 2;
        assert!(matches!(Header::decode(&h.encode()), Err(FormatError::UnsupportedVersion { major: 2, .. })));

        let mut h = sample();
        h.flags = Flags(1 << 40);
        assert_eq!(Header::decode(&h.encode()), Err(FormatError::UnknownIncompatibleFlags(1 << 40)));

        // Unknown *compatible* flags are accepted.
        let mut h = sample();
        h.flags = Flags(1 << 5);
        assert!(Header::decode(&h.encode()).is_ok());

        let mut h = sample();
        h.alignment = 3000;
        assert!(Header::decode(&h.encode()).is_err());

        assert_eq!(Header::decode(&sample().encode()[..64]), Err(FormatError::Truncated { what: "header" }));
    }
}
