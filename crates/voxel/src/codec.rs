use std::io;

use crate::{BlockId, LiquidId, NaturalId, NaturalSample};

pub(crate) fn invalid_data(msg: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg)
}

pub(crate) trait BrickId: Copy + Eq + Default {
    fn to_u16(self) -> u16;
    fn from_u16(raw: u16) -> Self;
}

impl BrickId for NaturalId {
    #[inline]
    fn to_u16(self) -> u16 {
        self.0
    }

    #[inline]
    fn from_u16(raw: u16) -> Self {
        Self(raw)
    }
}

impl BrickId for BlockId {
    #[inline]
    fn to_u16(self) -> u16 {
        self.0
    }

    #[inline]
    fn from_u16(raw: u16) -> Self {
        Self(raw)
    }
}

impl BrickId for LiquidId {
    #[inline]
    fn to_u16(self) -> u16 {
        self.0
    }

    #[inline]
    fn from_u16(raw: u16) -> Self {
        Self(raw)
    }
}

#[inline]
pub(crate) fn write_u16(out: &mut Vec<u8>, value: u16) {
    out.extend_from_slice(&value.to_le_bytes());
}

#[inline]
pub(crate) fn write_u64(out: &mut Vec<u8>, value: u64) {
    out.extend_from_slice(&value.to_le_bytes());
}

#[inline]
pub(crate) fn write_natural_sample(out: &mut Vec<u8>, sample: NaturalSample) {
    write_u16(out, sample.material().0);
    out.push(sample.density());
}

pub(crate) struct ByteReader<'a> {
    bytes: &'a [u8],
}

impl<'a> ByteReader<'a> {
    #[inline]
    pub(crate) const fn new(bytes: &'a [u8]) -> Self {
        Self { bytes }
    }

    #[inline]
    pub(crate) const fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }

    #[inline]
    pub(crate) fn take(&mut self, len: usize) -> io::Result<&'a [u8]> {
        let Some((head, tail)) = self.bytes.split_at_checked(len) else {
            return Err(invalid_data("unexpected end of chunk payload"));
        };
        self.bytes = tail;
        Ok(head)
    }

    #[inline]
    pub(crate) fn read_u8(&mut self) -> io::Result<u8> {
        let Some((&first, tail)) = self.bytes.split_first() else {
            return Err(invalid_data("unexpected end of chunk payload"));
        };
        self.bytes = tail;
        Ok(first)
    }

    #[inline]
    pub(crate) fn read_u16(&mut self) -> io::Result<u16> {
        let bytes = self.take(2)?;
        Ok(u16::from_le_bytes([bytes[0], bytes[1]]))
    }

    #[inline]
    pub(crate) fn read_u64(&mut self) -> io::Result<u64> {
        let bytes = self.take(8)?;
        Ok(u64::from_le_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ]))
    }

    pub(crate) fn read_natural_sample(&mut self) -> io::Result<NaturalSample> {
        let mat = NaturalId(self.read_u16()?);
        let density = self.read_u8()?;
        NaturalSample::new(mat, density)
            .ok_or_else(|| invalid_data("invalid natural material/density invariant"))
    }
}
