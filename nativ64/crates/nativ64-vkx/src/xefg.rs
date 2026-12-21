//! Intel XeFG 2x Vulkan program inventory. The model DLL is distinct from
//! libxess.dll. No code is run when checking a provider or unpacking its data.
use crate::trust::{hex, sha256};
use std::collections::{BTreeMap, BTreeSet};

const DLL: &str = "ec5e0c65e075570c6ede72618bb666d0be0c2e10b2ea9762c0fe8cb8e375ab27";
const ARCHIVE: &str = "daee2cdffd826c2d6158c2104a49228e8e28d246cc1e9c0d7c5c06827da21963";
const PACKAGE: &str = "ae31d1d40ad47c017e7a61c94b40ee828475ebc544bf4a84711c70b7fa46db7c";
const COUNT: usize = 83;

#[derive(Debug)]
pub struct Program {
    pub id: u32,
    pub push_bytes: u32,
    /// (binding, VkDescriptorType), one descriptor per binding.
    pub bindings: Vec<(u32, u32)>,
    pub words: Vec<u32>,
}

pub type Programs = BTreeMap<String, Program>;

fn u32_at(data: &[u8], at: usize) -> Result<u32, &'static str> {
    let field = data.get(at..).and_then(|b| b.get(..4)).ok_or("short field")?;
    Ok(u32::from_le_bytes(field.try_into().unwrap()))
}

/// The verified package is read as bytes only. Do not load it as a module.
pub fn extract(data: &[u8]) -> Result<Vec<u8>, &'static str> {
    if hex(&sha256(data)) != PACKAGE { return Err("unrecognized XeFG package"); }
    let mut out = Vec::new();
    let mut offset = 0xa00298;
    for i in 0..COUNT {
        let at = 0x54da90 + i * 40;
        let address = u64::from_le_bytes(data[at..at + 8].try_into().unwrap());
        let hash = address.checked_sub(0x180001200).ok_or("bad program name")? as usize;
        let size = u32_at(data, at + 24)? as usize;
        let start = 0x54d300 + 4 * u32_at(data, at + 32)? as usize;
        let count = u32_at(data, at + 36)? as usize;
        out.extend_from_slice(data.get(hash..hash + 64).ok_or("bad program name")?);
        for field in [8, 24, 28, 36] {
            out.extend_from_slice(&u32_at(data, at + field)?.to_le_bytes());
        }
        out.extend_from_slice(data.get(start..start + count * 4).ok_or("bad descriptor table")?);
        out.extend_from_slice(data.get(offset..offset + size).ok_or("bad program range")?);
        offset = (offset + size).next_multiple_of(8);
    }
    if hex(&sha256(&out)) != ARCHIVE { return Err("XeFG program checksum mismatch"); }
    Ok(out)
}

fn typed(words: &mut Vec<u32>, hdr: bool, bindings: &BTreeSet<u32>) -> Result<(), &'static str> {
    if words.len() < 5 || words[0] != 0x07230203 { return Err("not SPIR-V"); }
    let mut declared = BTreeSet::new();
    let mut extended = false;
    let mut need_extended = false;
    let mut at = 5;
    while at < words.len() {
        let count = (words[at] >> 16) as usize;
        if count == 0 || count > words.len() - at { return Err("bad SPIR-V length"); }
        let op = &mut words[at..at + count];
        match op[0] & 65535 {
            17 if count == 2 && op[1] == 49 => extended = true,
            71 if count == 4 && op[2] == 33 => {
                if !declared.insert(op[3]) { return Err("duplicate SPIR-V binding"); }
            }
            25 if count >= 9 && op[7] == 2 => match op[8] {
                25 => op[8] = 27, // Rgba32i to R32i
                1 if hdr => { op[8] = 11; need_extended = true; } // Rgb10A2
                1 => op[8] = 4, // Rgba8
                _ => (),
            },
            _ => (),
        }
        at += count;
    }
    if &declared != bindings { return Err("descriptor table disagrees with SPIR-V"); }
    if need_extended && !extended { words.splice(5..5, [0x20011, 49]); }
    Ok(())
}

pub fn load(dll: &[u8], data: &[u8], hdr: bool) -> Result<Programs, &'static str> {
    if hex(&sha256(dll)) != DLL || hex(&sha256(data)) != ARCHIVE { return Err("unrecognized XeFG files"); }
    let mut programs = Programs::new();
    let mut at = 0;
    for i in 0..COUNT {
        let digest = data.get(at..at + 64).ok_or("missing kernel hash")?;
        if !digest.iter().all(u8::is_ascii_hexdigit) { return Err("invalid kernel hash"); }
        let hash = std::str::from_utf8(digest).unwrap().to_ascii_lowercase();
        let id = u32_at(data, at + 64)?;
        let size = u32_at(data, at + 68)? as usize;
        let push_bytes = u32_at(data, at + 72)?;
        let count = u32_at(data, at + 76)? as usize;
        if id != 7400 + i as u32 || count > 17 || size % 4 != 0 || push_bytes > 204 || push_bytes % 4 != 0 {
            return Err("bad XeFG kernel description");
        }
        at += 80;
        let mut bindings = Vec::with_capacity(count);
        let mut slots = BTreeSet::new();
        for _ in 0..count {
            let entry = u32_at(data, at)?;
            let slot = entry & 65535;
            let ty = *[7, 6, 2, 3, 0].get((entry >> 16) as usize).ok_or("invalid XeFG descriptor")?;
            if !slots.insert(slot) { return Err("duplicate XeFG descriptor"); }
            bindings.push((slot, ty));
            at += 4;
        }
        let mut words = data.get(at..at + size).ok_or("truncated XeFG program")?.chunks_exact(4)
            .map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect();
        typed(&mut words, hdr, &slots)?;
        if programs.insert(hash, Program { id, push_bytes, bindings, words }).is_some() {
            return Err("duplicate XeFG program");
        }
        at += size;
    }
    if at != data.len() { return Err("trailing XeFG bytes"); }
    Ok(programs)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn refuse_bad_files_and_instruction_lengths() {
        assert!(extract(b"unknown").is_err());
        assert!(load(b"unknown", b"unknown", false).is_err());
        for word in [0, 0xff0000] {
            assert!(typed(&mut vec![0x07230203,0,0,0,0,word], false, &BTreeSet::new()).is_err());
        }
    }

    #[test]
    #[ignore = "requires the verified local XeFG pair and spirv-val"]
    fn validate_sdr_and_hdr() {
        use std::io::Write;
        use std::process::{Command, Stdio};
        let read = |key| std::fs::read(std::env::var_os(key).unwrap()).unwrap();
        let dll = read("NATIV64_TEST_XEFG_DLL");
        let archive = extract(&read("NATIV64_TEST_XEFG_PACKAGE")).unwrap();
        for hdr in [false, true] {
            let programs = load(&dll, &archive, hdr).unwrap();
            assert_eq!(programs.len(), COUNT);
            for p in programs.values() {
                let mut cmd = Command::new("spirv-val").args(["--target-env", "vulkan1.3", "-"])
                    .stdin(Stdio::piped()).spawn().unwrap();
                let bytes: Vec<u8> = p.words.iter().flat_map(|x| x.to_le_bytes()).collect();
                cmd.stdin.take().unwrap().write_all(&bytes).unwrap();
                assert!(cmd.wait().unwrap().success(), "XeFG program {} hdr={hdr}", p.id);
            }
        }
    }
}
