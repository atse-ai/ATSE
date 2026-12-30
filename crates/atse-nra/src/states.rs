//! Symmetric state maps (MATHEMATICAL_SPEC §2.3): `φ` sorted ascending with
//! `φ[L-1-s] = -φ[s]`, defined by the LS16 codes of its positive half.

use crate::{invalid, ls16, tables, Result};

#[derive(Debug, Clone, PartialEq)]
pub struct StateMap {
    /// LS16 codes of the positive half, ascending (the stored / spec form).
    pub half_codes: Vec<u16>,
    /// All L values, ascending.
    pub values: Vec<f32>,
    /// L-1 decision thresholds (midpoints, f32).
    pub thresholds: Vec<f32>,
}

impl StateMap {
    pub fn from_half(codes: &[u16]) -> Result<StateMap> {
        if codes.is_empty() || !codes.windows(2).all(|w| w[0] <= w[1]) {
            return invalid("state table must be non-empty and ascending");
        }
        let pos: Vec<f32> = codes.iter().map(|&u| ls16::decode(u)).collect();
        let mut values: Vec<f32> = pos.iter().rev().map(|v| -v).collect();
        values.extend_from_slice(&pos);
        let thresholds = values.windows(2).map(|w| (w[0] + w[1]) / 2.0).collect();
        Ok(StateMap { half_codes: codes.to_vec(), values, thresholds })
    }

    /// Placeholder of the dot trellis (its codes are not indices into a table): NaN levels, so a reader that
    /// takes them for a table gives NaN instead of wrong weights.
    pub fn none(levels: usize) -> StateMap {
        StateMap { half_codes: Vec::new(), values: vec![f32::NAN; levels], thresholds: Vec::new() }
    }

    /// Spec table `table` (1 gauss, 2 laplace, 3 t4) with `levels` states.
    pub fn fixed(table: u8, levels: usize) -> Result<StateMap> {
        let t = tables::FIXED
            .iter()
            .find(|(f, l, _)| *f == table && *l as usize == levels)
            .ok_or_else(|| crate::NraError::Unsupported(format!("no fixed table {table} with {levels} levels")))?;
        StateMap::from_half(t.2)
    }

    pub fn levels(&self) -> usize {
        self.values.len()
    }

    /// Nearest state (ties to the lower index): the number of thresholds < z.
    #[inline]
    pub fn nearest(&self, z: f32) -> u8 {
        self.thresholds.partition_point(|&t| t < z) as u8
    }

    /// |φ| for the magnitude index m = 0..L/2 (positive half, ascending).
    #[inline]
    pub fn magnitude(&self, m: usize) -> f32 {
        self.values[self.levels() / 2 + m]
    }
}
