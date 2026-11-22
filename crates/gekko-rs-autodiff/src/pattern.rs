//! Compressed sparse row patterns with a stable entry order (spec §6.2).

/// A CSR sparsity pattern. Entry `k` (the "nnz index") is the stable handle that maps a graph
/// derivative to a solver matrix entry; value arrays are laid out in this order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CsrPattern {
    /// Number of rows.
    pub nrows: usize,
    /// Number of columns.
    pub ncols: usize,
    /// `row_ptr[i]..row_ptr[i+1]` are the entries of row `i` (length `nrows + 1`).
    pub row_ptr: Vec<usize>,
    /// Column index of each entry; strictly increasing within a row.
    pub col_idx: Vec<u32>,
}

impl CsrPattern {
    /// Build from per-row sorted, de-duplicated column lists.
    pub fn from_rows(ncols: usize, rows: &[Vec<u32>]) -> Self {
        let mut row_ptr = Vec::with_capacity(rows.len() + 1);
        let mut col_idx = Vec::new();
        row_ptr.push(0);
        for r in rows {
            debug_assert!(r.windows(2).all(|w| w[0] < w[1]));
            col_idx.extend_from_slice(r);
            row_ptr.push(col_idx.len());
        }
        Self {
            nrows: rows.len(),
            ncols,
            row_ptr,
            col_idx,
        }
    }

    /// Number of stored entries.
    pub fn nnz(&self) -> usize {
        self.col_idx.len()
    }

    /// Columns of row `i`.
    pub fn row(&self, i: usize) -> &[u32] {
        &self.col_idx[self.row_ptr[i]..self.row_ptr[i + 1]]
    }

    /// `(row, col)` of every entry in nnz order (coordinate form).
    pub fn coordinates(&self) -> (Vec<u32>, Vec<u32>) {
        let mut rows = Vec::with_capacity(self.nnz());
        for i in 0..self.nrows {
            rows.extend(std::iter::repeat(i as u32).take(self.row_ptr[i + 1] - self.row_ptr[i]));
        }
        (rows, self.col_idx.clone())
    }

    /// nnz index of `(i, j)`, if stored.
    pub fn find(&self, i: usize, j: u32) -> Option<usize> {
        let r = self.row(i);
        r.binary_search(&j).ok().map(|k| self.row_ptr[i] + k)
    }
}
