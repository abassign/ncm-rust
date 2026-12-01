//! Reader for PyTorch `torch.save` archives (`*.pt`) and pickled dicts.
//!
//! A torch archive is a zip file with `<prefix>/data.pkl` describing a nested
//! dict of tensors and `<prefix>/data/<key>` holding the raw storage bytes for
//! each tensor.  Tensors are materialized as contiguous f32 candle tensors:
//! the shipped NCM checkpoints are float32 (inference in the reference code
//! autocasts to bf16 only as an optimization).

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::Read;
use std::path::Path;

use anyhow::{bail, Context, Result};
use candle_core::{Device, Tensor};
use zip::ZipArchive;

use crate::pickle::{self, Value};

pub fn read_pickle_file(path: &Path) -> Result<Value> {
    let mut bytes = Vec::new();
    File::open(path)
        .with_context(|| format!("cannot open {}", path.display()))?
        .read_to_end(&mut bytes)?;
    pickle::loads(&bytes)
}

pub struct TensorFile {
    tensors: HashMap<String, Tensor>,
    used: RefCell<HashSet<String>>,
}

impl TensorFile {
    pub fn load(path: &Path, device: &Device) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("cannot open {}", path.display()))?;
        let mut zip = ZipArchive::new(file)
            .with_context(|| format!("{} is not a torch/zip archive", path.display()))?;

        let mut pkl_name = None;
        for i in 0..zip.len() {
            let archive_name = zip.by_index(i)?.name().to_string();
            if archive_name.ends_with("data.pkl") {
                pkl_name = Some(archive_name);
                break;
            }
        }
        let pkl_name =
            pkl_name.with_context(|| format!("no data.pkl inside {}", path.display()))?;
        let mut pkl = Vec::new();
        zip.by_name(&pkl_name)?.read_to_end(&mut pkl)?;
        let root = pickle::loads(&pkl)
            .with_context(|| format!("cannot parse {}:{pkl_name}", path.display()))?;
        let prefix = pkl_name
            .strip_suffix("data.pkl")
            .unwrap_or("")
            .trim_end_matches('/')
            .to_string();

        let mut leaves: Vec<(String, Value)> = Vec::new();
        flatten(&root, "", &mut leaves);

        let mut tensors = HashMap::new();
        let mut raw_cache: HashMap<String, Vec<u8>> = HashMap::new();
        for (name, value) in leaves {
            if let Some(tensor) = build_tensor(&value, &mut zip, &prefix, &mut raw_cache, device)
                .with_context(|| format!("tensor {name}"))?
            {
                tensors.insert(name, tensor);
            }
        }
        Ok(Self {
            tensors,
            used: RefCell::new(HashSet::new()),
        })
    }

    pub fn get(&self, name: &str) -> Result<&Tensor> {
        self.used.borrow_mut().insert(name.to_string());
        self.tensors
            .get(name)
            .with_context(|| format!("missing tensor {name} in checkpoint"))
    }

    /// Optional tensor: returns `None` when the checkpoint does not have it.
    pub fn optional(&self, name: &str) -> Option<&Tensor> {
        if self.tensors.contains_key(name) {
            self.used.borrow_mut().insert(name.to_string());
            self.tensors.get(name)
        } else {
            None
        }
    }

    /// Like [`Self::get`] but also checks the expected shape.
    pub fn get_shaped(&self, name: &str, shape: &[usize]) -> Result<&Tensor> {
        let t = self.get(name)?;
        let got = t.dims();
        if got != shape {
            bail!(
                "tensor {name} has shape {got:?}, expected {shape:?} (unsupported checkpoint variant?)"
            );
        }
        Ok(t)
    }

    pub fn names(&self) -> impl Iterator<Item = &String> {
        self.tensors.keys()
    }

    /// Fail when the checkpoint contains tensors the Rust port never touched:
    /// it means the checkpoint uses an architecture feature that is not
    /// implemented here, and silently ignoring it would produce garbage.
    pub fn ensure_consumed(&self, ignore_prefixes: &[&str]) -> Result<()> {
        let used = self.used.borrow();
        let mut leftovers: Vec<&String> = self
            .tensors
            .keys()
            .filter(|n| !used.contains(*n))
            .filter(|n| !ignore_prefixes.iter().any(|p| n.starts_with(p)))
            .collect();
        leftovers.sort();
        if !leftovers.is_empty() {
            bail!(
                "checkpoint has unimplemented/unused tensors: {:?}\n\
                 This NCM Rust port covers the released TinyStories-style architecture only.",
                leftovers
            );
        }
        Ok(())
    }
}

fn flatten(value: &Value, prefix: &str, out: &mut Vec<(String, Value)>) {
    match value {
        Value::Dict(items) => {
            for (k, v) in items {
                let key = match k {
                    Value::Str(s) => s.clone(),
                    Value::Int(i) => i.to_string(),
                    _ => continue,
                };
                if key.starts_with('_') {
                    continue;
                }
                let full = if prefix.is_empty() {
                    key
                } else {
                    format!("{prefix}.{key}")
                };
                flatten(v, &full, out);
            }
        }
        Value::Build { .. } => flatten(&pickle::normalize(value), prefix, out),
        Value::Call { .. } | Value::Storage { .. } => {
            if !prefix.is_empty() {
                out.push((prefix.to_string(), value.clone()));
            }
        }
        _ => {}
    }
}

fn build_tensor(
    value: &Value,
    zip: &mut ZipArchive<File>,
    prefix: &str,
    cache: &mut HashMap<String, Vec<u8>>,
    device: &Device,
) -> Result<Option<Tensor>> {
    let (module, name, args) = match value {
        Value::Call { module, name, args } => (module, name, args),
        _ => return Ok(None),
    };
    if !(module == "torch._utils" && name == "_rebuild_tensor_v2") {
        return Ok(None);
    }
    if args.len() < 4 {
        bail!("_rebuild_tensor_v2 with {} args", args.len());
    }
    let (dtype, key) = match &args[0] {
        Value::Storage { dtype, key, .. } => (dtype.clone(), key.clone()),
        other => bail!("tensor without storage handle: {other:?}"),
    };
    let offset = args[1].as_i64().context("tensor offset")? as usize;
    let size = args[2].as_int_vec().context("tensor size")?;
    let stride = args[3].as_int_vec().context("tensor stride")?;

    let entry = if prefix.is_empty() {
        format!("data/{key}")
    } else {
        format!("{prefix}/data/{key}")
    };
    if !cache.contains_key(&key) {
        let mut bytes = Vec::new();
        zip.by_name(&entry)
            .with_context(|| format!("missing storage {entry}"))?
            .read_to_end(&mut bytes)?;
        cache.insert(key.clone(), bytes);
    }
    let raw = cache.get(&key).unwrap();

    let elem_size = match dtype.as_str() {
        "FloatStorage" | "DoubleStorage" | "LongStorage" | "IntStorage" => {}
        _ => {}
    };
    let mut flat = Vec::with_capacity(size.iter().product::<i64>().max(1) as usize);
    let mut index = vec![0usize; size.len()];
    let total: usize = size.iter().map(|&s| s as usize).product();
    let total = total.max(1);
    for _ in 0..total {
        let mut storage_index = offset;
        for (d, idx) in index.iter().enumerate() {
            storage_index += idx * stride[d] as usize;
        }
        flat.push(read_element(raw, &dtype, storage_index)?);
        // advance multi-index (row-major over `size`)
        for d in (0..size.len()).rev() {
            index[d] += 1;
            if (index[d] as i64) < size[d] {
                break;
            }
            index[d] = 0;
        }
    }
    let _ = elem_size;

    let shape: Vec<usize> = if size.is_empty() {
        vec![1]
    } else {
        size.iter().map(|&s| s as usize).collect()
    };
    Ok(Some(Tensor::from_vec(flat, shape, device)?))
}

fn read_element(raw: &[u8], dtype: &str, index: usize) -> Result<f32> {
    Ok(match dtype {
        "FloatStorage" => {
            let b = raw
                .get(index * 4..index * 4 + 4)
                .context("storage out of bounds")?;
            f32::from_le_bytes(b.try_into().unwrap())
        }
        "DoubleStorage" => {
            let b = raw
                .get(index * 8..index * 8 + 8)
                .context("storage out of bounds")?;
            f64::from_le_bytes(b.try_into().unwrap()) as f32
        }
        "LongStorage" => {
            let b = raw
                .get(index * 8..index * 8 + 8)
                .context("storage out of bounds")?;
            i64::from_le_bytes(b.try_into().unwrap()) as f32
        }
        "IntStorage" => {
            let b = raw
                .get(index * 4..index * 4 + 4)
                .context("storage out of bounds")?;
            i32::from_le_bytes(b.try_into().unwrap()) as f32
        }
        "ByteStorage" | "BoolStorage" => *raw.get(index).context("storage out of bounds")? as f32,
        "HalfStorage" => {
            let b = raw
                .get(index * 2..index * 2 + 2)
                .context("storage out of bounds")?;
            f16_to_f32(u16::from_le_bytes(b.try_into().unwrap()))
        }
        "BFloat16Storage" => {
            let b = raw
                .get(index * 2..index * 2 + 2)
                .context("storage out of bounds")?;
            f32::from_bits((u16::from_le_bytes(b.try_into().unwrap()) as u32) << 16)
        }
        other => bail!("unsupported storage dtype {other}"),
    })
}

fn f16_to_f32(h: u16) -> f32 {
    let sign = (h >> 15) & 1;
    let exp = (h >> 10) & 0x1f;
    let mant = h & 0x3ff;
    let val = if exp == 0 {
        (mant as f32) * 2f32.powi(-24)
    } else if exp == 31 {
        if mant == 0 {
            f32::INFINITY
        } else {
            f32::NAN
        }
    } else {
        2f32.powi(exp as i32 - 15) * (1.0 + mant as f32 / 1024.0)
    };
    if sign == 1 {
        -val
    } else {
        val
    }
}
