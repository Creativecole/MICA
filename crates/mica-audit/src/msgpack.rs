//! Minimal, dependency-free MessagePack encoder and decoder for `NT_AMDGPU_METADATA` notes.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// A MessagePack value decoded from or encoded into AMDHSA `.note` metadata.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum MpValue {
    /// Nil value.
    Nil,
    /// Boolean value.
    Bool(bool),
    /// Signed 64-bit integer.
    Int(i64),
    /// Unsigned 64-bit integer.
    UInt(u64),
    /// UTF-8 string.
    Str(String),
    /// Ordered array.
    Array(Vec<MpValue>),
    /// String-keyed map.
    Map(BTreeMap<String, MpValue>),
}

impl MpValue {
    /// Looks up a key if this value is a map.
    pub fn get(&self, key: &str) -> Option<&MpValue> {
        match self {
            Self::Map(m) => m.get(key),
            _ => None,
        }
    }

    /// Returns this value as an unsigned integer when representable.
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Self::UInt(v) => Some(*v),
            Self::Int(v) if *v >= 0 => Some(*v as u64),
            _ => None,
        }
    }

    /// Returns this value as a string slice if it is `MpValue::Str`.
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }
}

const MAX_MSGPACK_DEPTH: usize = 64;

/// Decodes one MessagePack value from `bytes`.
pub fn decode_msgpack(bytes: &[u8]) -> Result<MpValue, String> {
    let mut pos = 0usize;
    let v = read_value(bytes, &mut pos, 0)?;
    Ok(v)
}

/// Encodes one [`MpValue`] into canonical MessagePack bytes.
pub fn encode_msgpack(val: &MpValue) -> Vec<u8> {
    let mut out = Vec::new();
    write_value(val, &mut out);
    out
}

fn take<'a>(b: &'a [u8], pos: &mut usize, n: usize) -> Result<&'a [u8], String> {
    let end = pos
        .checked_add(n)
        .ok_or_else(|| "msgpack offset overflow".to_owned())?;
    let slice = b
        .get(*pos..end)
        .ok_or_else(|| format!("truncated msgpack at byte {}", *pos))?;
    *pos = end;
    Ok(slice)
}

fn read_value(b: &[u8], pos: &mut usize, depth: usize) -> Result<MpValue, String> {
    if depth > MAX_MSGPACK_DEPTH {
        return Err("msgpack nesting depth exceeded".to_owned());
    }
    let tag = take(b, pos, 1)?[0];
    match tag {
        0x00..=0x7F => Ok(MpValue::UInt(u64::from(tag))),
        0xE0..=0xFF => Ok(MpValue::Int(i64::from(tag as i8))),
        0x80..=0x8F => read_map(b, pos, usize::from(tag & 0x0F), depth + 1),
        0x90..=0x9F => read_array(b, pos, usize::from(tag & 0x0F), depth + 1),
        0xA0..=0xBF => read_str(b, pos, usize::from(tag & 0x1F)),
        0xC0 => Ok(MpValue::Nil),
        0xC2 => Ok(MpValue::Bool(false)),
        0xC3 => Ok(MpValue::Bool(true)),
        0xC4 => {
            let len = usize::from(take(b, pos, 1)?[0]);
            let _ = take(b, pos, len)?;
            Ok(MpValue::Nil)
        }
        0xC5 => {
            let len = usize::from(u16::from_be_bytes(take(b, pos, 2)?.try_into().expect("2")));
            let _ = take(b, pos, len)?;
            Ok(MpValue::Nil)
        }
        0xC6 => {
            let len = u32::from_be_bytes(take(b, pos, 4)?.try_into().expect("4")) as usize;
            let _ = take(b, pos, len)?;
            Ok(MpValue::Nil)
        }
        0xCA => {
            let _ = take(b, pos, 4)?;
            Ok(MpValue::Nil)
        }
        0xCB => {
            let _ = take(b, pos, 8)?;
            Ok(MpValue::Nil)
        }
        0xCC => Ok(MpValue::UInt(u64::from(take(b, pos, 1)?[0]))),
        0xCD => Ok(MpValue::UInt(u64::from(u16::from_be_bytes(
            take(b, pos, 2)?.try_into().expect("2"),
        )))),
        0xCE => Ok(MpValue::UInt(u64::from(u32::from_be_bytes(
            take(b, pos, 4)?.try_into().expect("4"),
        )))),
        0xCF => Ok(MpValue::UInt(u64::from_be_bytes(
            take(b, pos, 8)?.try_into().expect("8"),
        ))),
        0xD0 => Ok(MpValue::Int(i64::from(take(b, pos, 1)?[0] as i8))),
        0xD1 => Ok(MpValue::Int(i64::from(i16::from_be_bytes(
            take(b, pos, 2)?.try_into().expect("2"),
        )))),
        0xD2 => Ok(MpValue::Int(i64::from(i32::from_be_bytes(
            take(b, pos, 4)?.try_into().expect("4"),
        )))),
        0xD3 => Ok(MpValue::Int(i64::from_be_bytes(
            take(b, pos, 8)?.try_into().expect("8"),
        ))),
        0xD9 => {
            let len = usize::from(take(b, pos, 1)?[0]);
            read_str(b, pos, len)
        }
        0xDA => {
            let len = usize::from(u16::from_be_bytes(take(b, pos, 2)?.try_into().expect("2")));
            read_str(b, pos, len)
        }
        0xDB => {
            let len = u32::from_be_bytes(take(b, pos, 4)?.try_into().expect("4")) as usize;
            read_str(b, pos, len)
        }
        0xDC => {
            let len = usize::from(u16::from_be_bytes(take(b, pos, 2)?.try_into().expect("2")));
            read_array(b, pos, len, depth + 1)
        }
        0xDD => {
            let len = u32::from_be_bytes(take(b, pos, 4)?.try_into().expect("4")) as usize;
            read_array(b, pos, len, depth + 1)
        }
        0xDE => {
            let len = usize::from(u16::from_be_bytes(take(b, pos, 2)?.try_into().expect("2")));
            read_map(b, pos, len, depth + 1)
        }
        0xDF => {
            let len = u32::from_be_bytes(take(b, pos, 4)?.try_into().expect("4")) as usize;
            read_map(b, pos, len, depth + 1)
        }
        other => Err(format!(
            "unsupported msgpack tag {other:#04x} at byte {}",
            *pos - 1
        )),
    }
}

fn read_str(b: &[u8], pos: &mut usize, len: usize) -> Result<MpValue, String> {
    let raw = take(b, pos, len)?;
    let s =
        std::str::from_utf8(raw).map_err(|e| format!("invalid UTF-8 in msgpack string: {e}"))?;
    Ok(MpValue::Str(s.to_owned()))
}

fn read_array(b: &[u8], pos: &mut usize, len: usize, depth: usize) -> Result<MpValue, String> {
    let mut out = Vec::with_capacity(len.min(256));
    for _ in 0..len {
        out.push(read_value(b, pos, depth)?);
    }
    Ok(MpValue::Array(out))
}

fn read_map(b: &[u8], pos: &mut usize, len: usize, depth: usize) -> Result<MpValue, String> {
    let mut map = BTreeMap::new();
    for _ in 0..len {
        let k = read_value(b, pos, depth)?;
        let v = read_value(b, pos, depth)?;
        let key = match k {
            MpValue::Str(s) => s,
            MpValue::UInt(u) => u.to_string(),
            MpValue::Int(i) => i.to_string(),
            other => format!("{other:?}"),
        };
        map.insert(key, v);
    }
    Ok(MpValue::Map(map))
}

fn write_value(val: &MpValue, out: &mut Vec<u8>) {
    match val {
        MpValue::Nil => out.push(0xC0),
        MpValue::Bool(false) => out.push(0xC2),
        MpValue::Bool(true) => out.push(0xC3),
        MpValue::UInt(v) => write_uint(*v, out),
        MpValue::Int(v) if *v >= 0 => write_uint(*v as u64, out),
        MpValue::Int(v) => {
            if *v >= -32 {
                out.push(*v as i8 as u8);
            } else if *v >= i64::from(i8::MIN) {
                out.push(0xD0);
                out.push(*v as i8 as u8);
            } else if *v >= i64::from(i16::MIN) {
                out.push(0xD1);
                out.extend_from_slice(&(*v as i16).to_be_bytes());
            } else if *v >= i64::from(i32::MIN) {
                out.push(0xD2);
                out.extend_from_slice(&(*v as i32).to_be_bytes());
            } else {
                out.push(0xD3);
                out.extend_from_slice(&v.to_be_bytes());
            }
        }
        MpValue::Str(s) => {
            let b = s.as_bytes();
            if b.len() <= 31 {
                out.push(0xA0 | (b.len() as u8));
            } else if b.len() <= 255 {
                out.push(0xD9);
                out.push(b.len() as u8);
            } else if b.len() <= 0xFFFF {
                out.push(0xDA);
                out.extend_from_slice(&(b.len() as u16).to_be_bytes());
            } else {
                out.push(0xDB);
                out.extend_from_slice(&(b.len() as u32).to_be_bytes());
            }
            out.extend_from_slice(b);
        }
        MpValue::Array(items) => {
            if items.len() <= 15 {
                out.push(0x90 | (items.len() as u8));
            } else if items.len() <= 0xFFFF {
                out.push(0xDC);
                out.extend_from_slice(&(items.len() as u16).to_be_bytes());
            } else {
                out.push(0xDD);
                out.extend_from_slice(&(items.len() as u32).to_be_bytes());
            }
            for item in items {
                write_value(item, out);
            }
        }
        MpValue::Map(map) => {
            if map.len() <= 15 {
                out.push(0x80 | (map.len() as u8));
            } else if map.len() <= 0xFFFF {
                out.push(0xDE);
                out.extend_from_slice(&(map.len() as u16).to_be_bytes());
            } else {
                out.push(0xDF);
                out.extend_from_slice(&(map.len() as u32).to_be_bytes());
            }
            for (k, v) in map {
                write_value(&MpValue::Str(k.clone()), out);
                write_value(v, out);
            }
        }
    }
}

fn write_uint(v: u64, out: &mut Vec<u8>) {
    if v <= 0x7F {
        out.push(v as u8);
    } else if v <= 0xFF {
        out.push(0xCC);
        out.push(v as u8);
    } else if v <= 0xFFFF {
        out.push(0xCD);
        out.extend_from_slice(&(v as u16).to_be_bytes());
    } else if v <= 0xFFFF_FFFF {
        out.push(0xCE);
        out.extend_from_slice(&(v as u32).to_be_bytes());
    } else {
        out.push(0xCF);
        out.extend_from_slice(&v.to_be_bytes());
    }
}
