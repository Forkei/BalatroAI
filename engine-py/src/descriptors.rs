//! Static semantic descriptor tables (docs/DESCRIPTORS.md, docs/V4_DESIGN.md D10).
//!
//! Built lazily, once per process, by `balatro_engine::descriptors` (engine
//! probes + hand-reviewed flags); this module only reshapes them for numpy.
//!
//! * `desc_catalog()` -> `(float32 [CATALOG_SIZE + 1, D], column names)`:
//!   row `i` describes catalog id `i` (row 0 = padding zeros; the last row is
//!   the extra padding row the policy's `Embedding(CATALOG + 1)` has). Columns
//!   are class-disjoint blocks (`b:` base card, `j:` joker, `c:` consumable,
//!   `v:` voucher, `p:` booster pack, `m:` enhancement): a row is zero outside
//!   its own class block.
//! * `desc_blind()` -> `[N_BLINDS + 1, Db]` indexed by blind id (1-based, 0 = none).
//! * `desc_tag()` -> `[N_TAGS, Dt]` indexed by tag index (0-based).
//! * `desc_voucher()` -> `[N_VOUCHERS + 1, Dv]` indexed by the 1-based voucher
//!   index (0 = none).
//! * `desc_columns(table)` -> `[(name, group)]`, `desc_catalog_blocks()` ->
//!   `[(class, start, end)]`, `desc_deviations()` -> engine-vs-Lua deviations
//!   the probes exposed.

use balatro_engine::descriptors as d;
use numpy::ndarray::Array2;
use numpy::{IntoPyArray, PyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

fn to_array<'py>(
    py: Python<'py>,
    rows: &[Vec<f32>],
    n_rows: usize,
    dim: usize,
) -> Bound<'py, PyArray2<f32>> {
    let mut flat = vec![0.0f32; n_rows * dim];
    for (i, r) in rows.iter().enumerate().take(n_rows) {
        flat[i * dim..i * dim + dim].copy_from_slice(r);
    }
    let arr = Array2::from_shape_vec((n_rows, dim), flat).unwrap().into_pyarray(py);
    // The tables are static: hand out read-only arrays (a caller that needs to
    // mutate must copy). numpy's `ndarray.setflags(write=False)`.
    let kw = pyo3::types::PyDict::new(py);
    kw.set_item("write", false).expect("dict set");
    arr.call_method("setflags", (), Some(&kw)).expect("setflags(write=False)");
    arr
}

fn names(t: &d::DescTable) -> Vec<String> {
    t.cols.iter().map(|c| c.name.clone()).collect()
}

/// `[CATALOG_SIZE + 1, D]` descriptor of every catalog id, plus column names.
#[pyfunction]
pub fn desc_catalog(py: Python<'_>) -> PyResult<(Bound<'_, PyArray2<f32>>, Vec<String>)> {
    let t = py.allow_threads(d::catalog_table);
    let cat = crate::catalog::catalog();
    // The table's row order IS the catalog id order; check it.
    for (i, k) in t.keys.iter().enumerate() {
        if cat.keys.get(i).copied() != Some(*k) {
            return Err(PyValueError::new_err(format!(
                "descriptor row {i} is {k:?} but catalog id {i} is {:?}",
                cat.keys.get(i)
            )));
        }
    }
    Ok((to_array(py, &t.rows, cat.len() + 1, t.dim()), names(t)))
}

/// `[(class, start, end)]` column ranges of the class blocks of `desc_catalog`.
#[pyfunction]
pub fn desc_catalog_blocks() -> Vec<(String, usize, usize)> {
    let t = d::catalog_table();
    let mut out = Vec::new();
    for pre in d::CATALOG_CLASSES {
        let pat = format!("{pre}:");
        let idx: Vec<usize> = t
            .cols
            .iter()
            .enumerate()
            .filter(|(_, c)| c.name.starts_with(&pat))
            .map(|(i, _)| i)
            .collect();
        if let (Some(a), Some(b)) = (idx.first(), idx.last()) {
            out.push((pre.to_string(), *a, *b + 1));
        }
    }
    out
}

/// `[N_BLINDS + 1, Db]` descriptor of every blind (row 0 = no blind).
#[pyfunction]
pub fn desc_blind(py: Python<'_>) -> (Bound<'_, PyArray2<f32>>, Vec<String>) {
    let t = py.allow_threads(d::blind_table_padded);
    (to_array(py, &t.rows, t.rows.len(), t.dim()), names(&t))
}

/// `[N_TAGS, Dt]` descriptor of every tag (tag index, 0-based).
#[pyfunction]
pub fn desc_tag(py: Python<'_>) -> (Bound<'_, PyArray2<f32>>, Vec<String>) {
    let t = py.allow_threads(d::tag_table);
    (to_array(py, &t.rows, t.rows.len(), t.dim()), names(t))
}

/// `[N_VOUCHERS + 1, Dv]` descriptor of every voucher (1-based index, 0 = none).
#[pyfunction]
pub fn desc_voucher(py: Python<'_>) -> (Bound<'_, PyArray2<f32>>, Vec<String>) {
    let t = py.allow_threads(d::voucher_table);
    let n = t.rows.len() + 1;
    let mut rows: Vec<Vec<f32>> = vec![vec![0.0; t.dim()]];
    rows.extend(t.rows.iter().cloned());
    (to_array(py, &rows, n, t.dim()), names(t))
}

/// `(name, group)` of the columns of a table: `joker`, `consumable`,
/// `voucher`, `booster`, `enhancement`, `blind`, `tag` or `catalog`.
#[pyfunction]
pub fn desc_columns(table: &str) -> PyResult<Vec<(String, String)>> {
    let t = match table {
        "joker" => d::joker_table(),
        "consumable" => d::consumable_table(),
        "voucher" => d::voucher_table(),
        "booster" => d::booster_table(),
        "enhancement" => d::enhancement_table(),
        "blind" => d::blind_table(),
        "tag" => d::tag_table(),
        "catalog" => d::catalog_table(),
        _ => return Err(PyValueError::new_err(format!("unknown descriptor table {table:?}"))),
    };
    Ok(t.cols.iter().map(|c| (c.name.clone(), c.group.to_string())).collect())
}

/// Engine-vs-Lua deviations the descriptor probes exposed: `(key, description)`.
#[pyfunction]
pub fn desc_deviations() -> Vec<(String, String)> {
    d::jflags::ENGINE_DEVIATIONS
        .iter()
        .map(|(k, s)| (k.to_string(), s.to_string()))
        .collect()
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(desc_catalog, m)?)?;
    m.add_function(wrap_pyfunction!(desc_catalog_blocks, m)?)?;
    m.add_function(wrap_pyfunction!(desc_blind, m)?)?;
    m.add_function(wrap_pyfunction!(desc_tag, m)?)?;
    m.add_function(wrap_pyfunction!(desc_voucher, m)?)?;
    m.add_function(wrap_pyfunction!(desc_columns, m)?)?;
    m.add_function(wrap_pyfunction!(desc_deviations, m)?)?;
    Ok(())
}
