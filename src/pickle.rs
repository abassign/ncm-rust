//! Minimal Python-pickle reader.
//!
//! Torch checkpoints (`*.pt`) and the BPE vocabulary files shipped with NCM are
//! plain Python pickles (the checkpoints are a zip archive that contains a
//! `data.pkl` plus one raw storage file per tensor).  We only need a tiny slice
//! of the pickle machine: scalars, strings, bytes, containers, class
//! references and persistent ids.  Everything else is rejected with a clear
//! error instead of silently mis-parsing.

// Several fields are parsed from the YAML config / pickle for validation and
// documentation purposes even when the inference path does not read them.
#![allow(dead_code)]

use std::collections::HashMap;

use anyhow::{bail, Context, Result};

#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    None,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    Bytes(Vec<u8>),
    List(Vec<Value>),
    Tuple(Vec<Value>),
    Dict(Vec<(Value, Value)>),
    Set(Vec<Value>),
    /// Reference to a module-level object (`module`, `name`).
    Global(String, String),
    /// A torch storage handle produced by `BINPERSID`.
    Storage {
        dtype: String,
        key: String,
        numel: i64,
    },
    /// Result of `REDUCE`: `module.name(*args)`.
    Call {
        module: String,
        name: String,
        args: Vec<Value>,
    },
    /// Result of `BUILD`: an object plus its state.
    Build {
        value: Box<Value>,
        state: Box<Value>,
    },
}

impl Value {
    pub fn get(&self, key: &str) -> Option<&Value> {
        match self {
            Value::Dict(items) => items
                .iter()
                .find(|(k, _)| matches!(k, Value::Str(s) if s == key))
                .map(|(_, v)| v),
            Value::Build { value, .. } => value.get(key),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::Str(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Value::Int(i) => Some(*i),
            Value::Bool(b) => Some(*b as i64),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Value::Float(f) => Some(*f),
            Value::Int(i) => Some(*i as f64),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Value::Bool(b) => Some(*b),
            _ => None,
        }
    }

    pub fn as_slice(&self) -> Option<&[Value]> {
        match self {
            Value::List(v) | Value::Tuple(v) | Value::Set(v) => Some(v),
            _ => None,
        }
    }

    /// Flatten a `torch.Size(...)` / tuple / list of ints.
    pub fn as_int_vec(&self) -> Option<Vec<i64>> {
        match self {
            Value::Call { name, args, .. } if name == "Size" => args
                .first()
                .and_then(|v| v.as_slice())?
                .iter()
                .map(|v| v.as_i64())
                .collect(),
            _ => self.as_slice()?.iter().map(|v| v.as_i64()).collect(),
        }
    }

    /// Resolve `Call(OrderedDict)` / `Build` wrappers down to a plain dict.
    pub fn as_dict(&self) -> Option<&Vec<(Value, Value)>> {
        match self {
            Value::Dict(items) => Some(items),
            _ => None,
        }
    }
}

/// Resolve the wrappers produced by `BUILD` / `REDUCE` used for containers.
pub fn normalize(value: &Value) -> Value {
    match value {
        Value::Build {
            value: inner,
            state,
        } => {
            let inner = normalize(inner);
            let state = normalize(state);
            match (&inner, &state) {
                // collections.OrderedDict / dict rebuilt from a state dict
                (Value::Call { name, .. }, Value::Dict(items))
                    if name == "OrderedDict" || name == "dict" =>
                {
                    Value::Dict(items.clone())
                }
                // plain dict: BUILD merges the state into the existing items
                (Value::Dict(current), Value::Dict(items)) => {
                    let mut merged = current.clone();
                    merged.extend(items.iter().cloned());
                    Value::Dict(merged)
                }
                (Value::Dict(current), Value::None) => Value::Dict(current.clone()),
                (Value::Call { name, .. }, Value::List(items)) if name == "OrderedDict" => {
                    Value::Dict(kv_pairs(items))
                }
                (Value::Call { name, .. }, Value::Tuple(items)) if name == "OrderedDict" => {
                    Value::Dict(kv_pairs(items))
                }
                (Value::List(current), Value::List(items)) => {
                    let mut merged = current.clone();
                    merged.extend(items.iter().cloned());
                    Value::List(merged)
                }
                (Value::Call { name, .. }, Value::None) if name == "OrderedDict" => {
                    Value::Dict(vec![])
                }
                (Value::Call { name, .. }, Value::None) if name == "dict" => Value::Dict(vec![]),
                (Value::Call { name, .. }, Value::None) if name == "set" => Value::Set(vec![]),
                _ => Value::Build {
                    value: Box::new(inner),
                    state: Box::new(state),
                },
            }
        }
        Value::Call { module, name, args } => {
            let args: Vec<Value> = args.iter().map(normalize).collect();
            match (module.as_str(), name.as_str()) {
                ("torch", "Size") => args
                    .first()
                    .and_then(|v| v.as_int_vec())
                    .map(|v| Value::Tuple(v.into_iter().map(Value::Int).collect()))
                    .unwrap_or(Value::Call {
                        module: module.clone(),
                        name: name.clone(),
                        args,
                    }),
                ("collections", "OrderedDict") => Value::Dict(vec![]),
                ("builtins", "set") => Value::Set(vec![]),
                _ => Value::Call {
                    module: module.clone(),
                    name: name.clone(),
                    args,
                },
            }
        }
        Value::List(items) => Value::List(items.iter().map(normalize).collect()),
        Value::Tuple(items) => Value::Tuple(items.iter().map(normalize).collect()),
        Value::Set(items) => Value::Set(items.iter().map(normalize).collect()),
        Value::Dict(items) => Value::Dict(
            items
                .iter()
                .map(|(k, v)| (normalize(k), normalize(v)))
                .collect(),
        ),
        other => other.clone(),
    }
}

fn kv_pairs(items: &[Value]) -> Vec<(Value, Value)> {
    items
        .chunks(2)
        .filter(|c| c.len() == 2)
        .map(|c| (c[0].clone(), c[1].clone()))
        .collect()
}

struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn u8(&mut self) -> Result<u8> {
        let b = *self
            .data
            .get(self.pos)
            .with_context(|| format!("pickle: unexpected end of data at {}", self.pos))?;
        self.pos += 1;
        Ok(b)
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self.pos.checked_add(n).context("pickle: length overflow")?;
        if end > self.data.len() {
            bail!(
                "pickle: truncated read of {} bytes at offset {} (len {})",
                n,
                self.pos,
                self.data.len()
            );
        }
        let out = &self.data[self.pos..end];
        self.pos = end;
        Ok(out)
    }

    fn u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }

    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }

    fn line(&mut self) -> Result<String> {
        let start = self.pos;
        while self.pos < self.data.len() && self.data[self.pos] != b'\n' {
            self.pos += 1;
        }
        if self.pos >= self.data.len() {
            bail!("pickle: unterminated line at offset {}", start);
        }
        let line = String::from_utf8(self.data[start..self.pos].to_vec())
            .with_context(|| format!("pickle: non-utf8 line at offset {start}"))?;
        self.pos += 1;
        Ok(line)
    }
}

/// In-place view of a container, also accepting the `OrderedDict()` wrapper.
fn as_dict_mut(v: &mut Value) -> Option<&mut Vec<(Value, Value)>> {
    match v {
        Value::Dict(items) => Some(items),
        Value::Call { name, args, .. } if name == "OrderedDict" => {
            args.clear();
            *v = Value::Dict(Vec::new());
            match v {
                Value::Dict(items) => Some(items),
                _ => unreachable!(),
            }
        }
        Value::Build { value, .. } => as_dict_mut(value),
        _ => None,
    }
}

fn as_list_mut(v: &mut Value) -> Option<&mut Vec<Value>> {
    match v {
        Value::List(items) => Some(items),
        Value::Call { name, args, .. } if name == "OrderedDict" => {
            args.clear();
            *v = Value::List(Vec::new());
            match v {
                Value::List(items) => Some(items),
                _ => unreachable!(),
            }
        }
        Value::Build { value, .. } => as_list_mut(value),
        _ => None,
    }
}

fn le_i64(bytes: &[u8]) -> i64 {
    if bytes.is_empty() {
        return 0;
    }
    let mut v: i128 = 0;
    for (i, b) in bytes.iter().enumerate() {
        v |= (*b as i128) << (8 * i);
    }
    let bits = (bytes.len() * 8) as u32;
    if bits < 128 && (v >> (bits - 1)) & 1 == 1 {
        v -= 1i128 << bits;
    }
    v as i64
}

/// Parse a single pickle from `data` and return the (normalized) top object.
pub fn loads(data: &[u8]) -> Result<Value> {
    let mut r = Reader { data, pos: 0 };
    let mut stack: Vec<Value> = Vec::new();
    let mut marks: Vec<usize> = Vec::new();
    let mut memo: HashMap<u64, Value> = HashMap::new();

    macro_rules! top {
        () => {
            stack.pop().context("pickle: stack underflow")?
        };
    }

    macro_rules! pop_mark {
        () => {{
            let start = marks.pop().context("pickle: missing MARK")?;
            stack.split_off(start)
        }};
    }

    loop {
        let op = r.u8()?;
        match op {
            b'.' => break, // STOP
            0x80 => {
                // PROTO
                r.u8()?;
            }
            0x95 => {
                // FRAME
                r.take(8)?;
            }
            b'(' => marks.push(stack.len()), // MARK
            b'0' => {
                // POP
                if stack.pop().is_none() {
                    bail!("pickle: POP on empty stack");
                }
            }
            b'1' => {
                // POP_MARK
                let _ = pop_mark!();
            }
            b'2' => {
                // DUP
                let v = stack
                    .last()
                    .cloned()
                    .context("pickle: DUP on empty stack")?;
                stack.push(v);
            }
            b'N' => stack.push(Value::None),
            0x88 => stack.push(Value::Bool(true)),
            0x89 => stack.push(Value::Bool(false)),
            b'J' => {
                // BININT
                let v = r.u32()? as i32 as i64;
                stack.push(Value::Int(v));
            }
            b'K' => stack.push(Value::Int(r.u8()? as i64)), // BININT1
            b'M' => stack.push(Value::Int(r.u16()? as i64)), // BININT2
            b'I' => {
                // INT (text)
                let l = r.line()?;
                let l = l.trim();
                let l = l.strip_suffix('L').unwrap_or(l);
                stack.push(Value::Int(
                    l.parse()
                        .with_context(|| format!("pickle: bad INT {l:?}"))?,
                ));
            }
            b'L' => {
                // LONG (text)
                let l = r.line()?;
                let l = l.trim();
                let l = l.strip_suffix('L').unwrap_or(l);
                stack.push(Value::Int(
                    l.parse()
                        .with_context(|| format!("pickle: bad LONG {l:?}"))?,
                ));
            }
            b'F' => {
                // FLOAT (text)
                let l = r.line()?;
                stack.push(Value::Float(l.trim().parse().context("pickle: bad FLOAT")?));
            }
            b'G' => {
                // BINFLOAT
                let b = r.take(8)?;
                stack.push(Value::Float(f64::from_be_bytes(b.try_into().unwrap())));
            }
            0x8a => {
                // LONG1
                let n = r.u8()? as usize;
                let b = r.take(n)?;
                stack.push(Value::Int(le_i64(b)));
            }
            0x8b => {
                // LONG4
                let n = r.u32()? as usize;
                let b = r.take(n)?;
                stack.push(Value::Int(le_i64(b)));
            }
            b'X' => {
                // BINUNICODE
                let n = r.u32()? as usize;
                let b = r.take(n)?;
                stack.push(Value::Str(
                    String::from_utf8(b.to_vec()).context("pickle: bad utf8")?,
                ));
            }
            0x8c => {
                // SHORT_BINUNICODE
                let n = r.u8()? as usize;
                let b = r.take(n)?;
                stack.push(Value::Str(
                    String::from_utf8(b.to_vec()).context("pickle: bad utf8")?,
                ));
            }
            0x8d => {
                // BINUNICODE8
                let n = r.u64()? as usize;
                let b = r.take(n)?;
                stack.push(Value::Str(
                    String::from_utf8(b.to_vec()).context("pickle: bad utf8")?,
                ));
            }
            b'V' => {
                // UNICODE (raw-unicode-escape)
                let l = r.line()?;
                stack.push(Value::Str(l));
            }
            b'B' => {
                // BINBYTES
                let n = r.u32()? as usize;
                stack.push(Value::Bytes(r.take(n)?.to_vec()));
            }
            b'C' => {
                // SHORT_BINBYTES
                let n = r.u8()? as usize;
                stack.push(Value::Bytes(r.take(n)?.to_vec()));
            }
            0x8e => {
                // BINBYTES8
                let n = r.u64()? as usize;
                stack.push(Value::Bytes(r.take(n)?.to_vec()));
            }
            0x96 => {
                // BYTEARRAY8
                let n = r.u64()? as usize;
                stack.push(Value::Bytes(r.take(n)?.to_vec()));
            }
            b'T' => {
                // BINSTRING (latin-1)
                let n = r.u32()? as usize;
                let b = r.take(n)?;
                stack.push(Value::Bytes(b.to_vec()));
            }
            b'U' => {
                // SHORT_BINSTRING
                let n = r.u8()? as usize;
                stack.push(Value::Bytes(r.take(n)?.to_vec()));
            }
            b'S' => {
                // STRING (repr of bytes)
                let l = r.line()?;
                let l = l.trim();
                let l = l.trim_start_matches('b');
                let l = l.trim_matches(|c| c == '\'' || c == '"');
                stack.push(Value::Bytes(l.as_bytes().to_vec()));
            }
            b')' => stack.push(Value::Tuple(vec![])),
            b't' => {
                // TUPLE
                let items = pop_mark!();
                stack.push(Value::Tuple(items));
            }
            0x85 | 0x86 | 0x87 => {
                // TUPLE1/2/3
                let n = (op - 0x84) as usize;
                let mut items = Vec::with_capacity(n);
                for _ in 0..n {
                    items.push(top!());
                }
                items.reverse();
                stack.push(Value::Tuple(items));
            }
            b']' => stack.push(Value::List(vec![])),
            b'l' => {
                // LIST
                let items = pop_mark!();
                stack.push(Value::List(items));
            }
            b'}' => stack.push(Value::Dict(vec![])),
            b'd' => {
                // DICT
                let items = pop_mark!();
                stack.push(Value::Dict(kv_pairs(&items)));
            }
            0x8f => stack.push(Value::Set(vec![])),
            b'a' => {
                // APPEND
                let v = top!();
                let target = stack.last_mut().context("pickle: APPEND without object")?;
                let items = as_list_mut(target).context("pickle: APPEND target is not a list")?;
                items.push(v);
            }
            b'e' => {
                // APPENDS
                let new_items = pop_mark!();
                let target = stack.last_mut().context("pickle: APPENDS without object")?;
                let items = as_list_mut(target).context("pickle: APPENDS target is not a list")?;
                items.extend(new_items);
            }
            b's' => {
                // SETITEM
                let v = top!();
                let k = top!();
                let target = stack.last_mut().context("pickle: SETITEM without object")?;
                let items = as_dict_mut(target).context("pickle: SETITEM target is not a dict")?;
                items.push((k, v));
            }
            b'u' => {
                // SETITEMS
                let new_items = pop_mark!();
                let target = stack
                    .last_mut()
                    .context("pickle: SETITEMS without object")?;
                let items = as_dict_mut(target).context("pickle: SETITEMS target is not a dict")?;
                items.extend(kv_pairs(&new_items));
            }
            0x90 => {
                // ADDITEMS
                let new_items = pop_mark!();
                match stack.last_mut() {
                    Some(Value::Set(s)) => s.extend(new_items),
                    other => bail!("pickle: ADDITEMS on {other:?}"),
                }
            }
            b'q' => {
                // BINPUT
                let n = r.u8()? as u64;
                memo.insert(
                    n,
                    stack
                        .last()
                        .cloned()
                        .context("pickle: BINPUT on empty stack")?,
                );
            }
            b'r' => {
                // LONG_BINPUT
                let n = r.u32()? as u64;
                memo.insert(
                    n,
                    stack
                        .last()
                        .cloned()
                        .context("pickle: LONG_BINPUT on empty stack")?,
                );
            }
            b'p' => {
                // PUT
                let n: u64 = r.line()?.trim().parse().context("pickle: bad PUT index")?;
                memo.insert(
                    n,
                    stack
                        .last()
                        .cloned()
                        .context("pickle: PUT on empty stack")?,
                );
            }
            b'h' => {
                // BINGET
                let n = r.u8()? as u64;
                stack.push(
                    memo.get(&n)
                        .cloned()
                        .with_context(|| format!("pickle: unknown BINGET {n}"))?,
                );
            }
            b'j' => {
                // LONG_BINGET
                let n = r.u32()? as u64;
                stack.push(
                    memo.get(&n)
                        .cloned()
                        .with_context(|| format!("pickle: unknown LONG_BINGET {n}"))?,
                );
            }
            b'g' => {
                // GET
                let n: u64 = r.line()?.trim().parse().context("pickle: bad GET index")?;
                stack.push(
                    memo.get(&n)
                        .cloned()
                        .with_context(|| format!("pickle: unknown GET {n}"))?,
                );
            }
            0x94 => {
                // MEMOIZE
                let n = memo.len() as u64;
                memo.insert(
                    n,
                    stack
                        .last()
                        .cloned()
                        .context("pickle: MEMOIZE on empty stack")?,
                );
            }
            b'c' => {
                // GLOBAL
                let module = r.line()?;
                let name = r.line()?;
                stack.push(Value::Global(module, name));
            }
            0x93 => {
                // STACK_GLOBAL
                let name = match top!() {
                    Value::Str(s) => s,
                    other => bail!("pickle: STACK_GLOBAL name {other:?}"),
                };
                let module = match top!() {
                    Value::Str(s) => s,
                    other => bail!("pickle: STACK_GLOBAL module {other:?}"),
                };
                stack.push(Value::Global(module, name));
            }
            b'R' => {
                // REDUCE
                let args = match top!() {
                    Value::Tuple(v) | Value::List(v) => v,
                    other => vec![other],
                };
                let func = top!();
                match func {
                    Value::Global(module, name) => stack.push(Value::Call { module, name, args }),
                    other => bail!("pickle: REDUCE on {other:?} at offset {}", r.pos),
                }
            }
            b'b' => {
                // BUILD
                let state = top!();
                let value = top!();
                stack.push(Value::Build {
                    value: Box::new(value),
                    state: Box::new(state),
                });
            }
            b'o' => {
                // OBJ
                let items = pop_mark!();
                let mut it = items.into_iter();
                let func = it.next().context("pickle: empty OBJ")?;
                let args: Vec<Value> = it.collect();
                match func {
                    Value::Global(module, name) => stack.push(Value::Call { module, name, args }),
                    other => bail!("pickle: OBJ on {other:?}"),
                }
            }
            0x81 => {
                // NEWOBJ
                let args = match top!() {
                    Value::Tuple(v) | Value::List(v) => v,
                    other => vec![other],
                };
                let cls = top!();
                match cls {
                    Value::Global(module, name) => stack.push(Value::Call { module, name, args }),
                    other => bail!("pickle: NEWOBJ on {other:?}"),
                }
            }
            b'Q' => {
                // BINPERSID
                let pid = top!();
                let parts = match &pid {
                    Value::Tuple(v) | Value::List(v) => v.clone(),
                    other => bail!("pickle: BINPERSID on {other:?}"),
                };
                let mut dtype = None;
                let mut key = None;
                let mut numel = 0i64;
                for part in parts.iter() {
                    match part {
                        Value::Global(_, name) => dtype = Some(name.clone()),
                        Value::Str(s)
                            if key.is_none() && s != "storage" && s != "cpu" && s != "cuda" =>
                        {
                            key = Some(s.clone())
                        }
                        Value::Int(i) => numel = *i,
                        _ => {}
                    }
                }
                if let (Some(dtype), Some(key)) = (dtype, key) {
                    stack.push(Value::Storage { dtype, key, numel });
                } else {
                    stack.push(pid);
                }
            }
            other => bail!(
                "pickle: unsupported opcode 0x{other:02x} at offset {}",
                r.pos - 1
            ),
        }
    }

    let value = stack.pop().context("pickle: empty stack at STOP")?;
    Ok(normalize(&value))
}
