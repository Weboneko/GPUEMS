//! Compact versioned binary `.gpuml` model blob codec (fp16/fp32 weights + JSON header + CRC32)
//! and `.gpuds` offline FDTD training dataset stream codec.

use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::generator::TandemGenerator;
use crate::nn::{Param, f16_to_f32, f32_to_f16};
use crate::physics::{COND_DIM, CopperGrid, SURR_OUT_DIM};
use crate::surrogate::SurrogateEnsemble;

pub const GPUML_MAGIC: &[u8; 8] = b"GPUML\0\0\0";
pub const GPUDS_MAGIC: &[u8; 8] = b"GPUDS\0\0\0";
pub const GPUML_SCHEMA_VERSION: u32 = 1;
pub const GPUDS_SCHEMA_VERSION_V1: u32 = 1;
pub const GPUDS_SCHEMA_VERSION: u32 = 2;

/// Per-sample label availability bitmask for `.gpuds` v2 (enables masked multi-task training
/// across external CST/HFSS S11-only datasets and native GPUEMS FDTD+NF2FF datasets).
pub const FLAG_HAS_S11: u32 = 1 << 0;
pub const FLAG_HAS_FARFIELD: u32 = 1 << 1;
pub const FLAG_IS_NATIVE_FDTD: u32 = 1 << 2;

/// Weight storage precision inside a `.gpuml` blob.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum BlobPrecision {
    Fp16,
    Fp32,
}

/// Self-describing JSON header stored at the front of every `.gpuml` generalized model blob.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelBlobHeader {
    pub schema_version: u32,
    pub name: String,
    pub grid_res: usize,
    pub ensemble_size: usize,
    pub width_mult: f32,
    pub precision: BlobPrecision,
    pub total_params: usize,
    pub trained_samples: usize,
    pub val_s11_mae_db: f32,
    pub val_gain_mae_dbi: f32,
    pub payload_crc32: u32,
}

/// Complete in-house ML model bundle (Surrogate Ensemble + Conditional Tandem Generator + metadata).
#[derive(Debug, Clone)]
pub struct AntennaMlModel {
    pub header: ModelBlobHeader,
    pub surrogate: SurrogateEnsemble,
    pub generator: TandemGenerator,
}

impl AntennaMlModel {
    /// Construct a fresh untrained model with the specified resolution, ensemble size, and width.
    pub fn new_fresh(
        name: impl Into<String>,
        grid_res: usize,
        ensemble_size: usize,
        width_mult: f32,
        seed: u64,
    ) -> Self {
        let surrogate = SurrogateEnsemble::new(ensemble_size, grid_res, width_mult, seed);
        let generator = TandemGenerator::new(
            grid_res,
            width_mult,
            seed.wrapping_add(0x517C_C1B7_2722_0A95),
        );
        let total_params = surrogate.param_count() + generator.param_count();
        let header = ModelBlobHeader {
            schema_version: GPUML_SCHEMA_VERSION,
            name: name.into(),
            grid_res,
            ensemble_size: surrogate.members.len(),
            width_mult: surrogate.width_mult(),
            precision: BlobPrecision::Fp16,
            total_params,
            trained_samples: 0,
            val_s11_mae_db: 0.0,
            val_gain_mae_dbi: 0.0,
            payload_crc32: 0,
        };
        Self {
            header,
            surrogate,
            generator,
        }
    }

    pub fn is_pretrained(&self) -> bool {
        self.header.trained_samples > 0
    }

    pub fn total_params(&self) -> usize {
        self.surrogate.param_count() + self.generator.param_count()
    }

    pub fn weights_bytes(&self) -> usize {
        self.surrogate.weights_bytes() + self.generator.weights_bytes()
    }

    pub fn optimizer_bytes(&self) -> usize {
        self.surrogate.optimizer_bytes() + self.generator.optimizer_bytes()
    }

    pub fn drop_optimizer_state(&mut self) {
        self.surrogate.drop_optimizer_state();
        self.generator.drop_optimizer_state();
    }

    fn collect_params_ref(&self) -> Vec<&Param> {
        let mut out = Vec::new();
        for m in &self.surrogate.members {
            m.visit_params_ref(&mut out);
        }
        self.generator.visit_params_ref(&mut out);
        out
    }

    fn collect_params_mut(&mut self) -> Vec<&mut Param> {
        let mut out = Vec::new();
        for m in &mut self.surrogate.members {
            m.visit_params(&mut out);
        }
        self.generator.visit_params(&mut out);
        out
    }

    /// Serialize to a compact binary `.gpuml` file (`fp16` or `fp32` payload with CRC32 verification).
    pub fn save_blob(&self, path: &Path, precision: BlobPrecision) -> Result<(), String> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(|e| format!("create_dir_all: {e}"))?;
        }
        let params = self.collect_params_ref();
        let total_params: usize = params.iter().map(|p| p.len()).sum();

        let mut payload = Vec::with_capacity(
            total_params
                * match precision {
                    BlobPrecision::Fp16 => 2,
                    BlobPrecision::Fp32 => 4,
                },
        );
        match precision {
            BlobPrecision::Fp16 => {
                for p in &params {
                    for &v in &p.data {
                        payload.extend_from_slice(&f32_to_f16(v).to_le_bytes());
                    }
                }
            }
            BlobPrecision::Fp32 => {
                for p in &params {
                    for &v in &p.data {
                        payload.extend_from_slice(&v.to_le_bytes());
                    }
                }
            }
        }

        let mut hdr = self.header.clone();
        hdr.schema_version = GPUML_SCHEMA_VERSION;
        hdr.grid_res = self.surrogate.res();
        hdr.ensemble_size = self.surrogate.members.len();
        hdr.width_mult = self.surrogate.width_mult();
        hdr.precision = precision;
        hdr.total_params = total_params;
        hdr.payload_crc32 = crc32(&payload);

        let hdr_bytes = serde_json::to_vec(&hdr).map_err(|e| format!("header json: {e}"))?;
        let file = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
        let mut w = BufWriter::new(file);
        w.write_all(GPUML_MAGIC).map_err(|e| e.to_string())?;
        w.write_all(&(hdr_bytes.len() as u32).to_le_bytes())
            .map_err(|e| e.to_string())?;
        w.write_all(&hdr_bytes).map_err(|e| e.to_string())?;
        w.write_all(&payload).map_err(|e| e.to_string())?;
        w.flush().map_err(|e| e.to_string())?;
        Ok(())
    }

    /// Load and verify a `.gpuml` model blob from disk.
    pub fn load_blob(path: &Path) -> Result<Self, String> {
        let file = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let mut r = BufReader::new(file);

        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)
            .map_err(|e| format!("read magic: {e}"))?;
        if &magic != GPUML_MAGIC {
            return Err("invalid .gpuml magic header".into());
        }
        let mut len_buf = [0u8; 4];
        r.read_exact(&mut len_buf)
            .map_err(|e| format!("read header len: {e}"))?;
        let hdr_len = u32::from_le_bytes(len_buf) as usize;
        if hdr_len > 1024 * 1024 {
            return Err(format!("corrupt header length: {hdr_len}"));
        }
        let mut hdr_bytes = vec![0u8; hdr_len];
        r.read_exact(&mut hdr_bytes)
            .map_err(|e| format!("read header: {e}"))?;
        let header: ModelBlobHeader =
            serde_json::from_slice(&hdr_bytes).map_err(|e| format!("parse header: {e}"))?;
        if header.schema_version != GPUML_SCHEMA_VERSION {
            return Err(format!(
                "unsupported .gpuml schema {} (expected {GPUML_SCHEMA_VERSION})",
                header.schema_version
            ));
        }

        let mut payload = Vec::new();
        r.read_to_end(&mut payload)
            .map_err(|e| format!("read payload: {e}"))?;
        let got_crc = crc32(&payload);
        if got_crc != header.payload_crc32 {
            return Err(format!(
                "CRC32 mismatch in {}: expected {:#010x}, got {:#010x}",
                path.display(),
                header.payload_crc32,
                got_crc
            ));
        }

        let mut model = Self::new_fresh(
            header.name.clone(),
            header.grid_res,
            header.ensemble_size,
            header.width_mult,
            1,
        );
        let expected_params = model.total_params();
        if expected_params != header.total_params {
            return Err(format!(
                "parameter count mismatch: blob has {}, model expects {expected_params}",
                header.total_params
            ));
        }

        let expected_bytes = expected_params
            * match header.precision {
                BlobPrecision::Fp16 => 2,
                BlobPrecision::Fp32 => 4,
            };
        if payload.len() != expected_bytes {
            return Err(format!(
                "payload byte mismatch: got {}, expected {expected_bytes}",
                payload.len()
            ));
        }

        let mut cursor = 0usize;
        for p in model.collect_params_mut() {
            match header.precision {
                BlobPrecision::Fp16 => {
                    for dst in &mut p.data {
                        let bits = u16::from_le_bytes([payload[cursor], payload[cursor + 1]]);
                        *dst = f16_to_f32(bits);
                        cursor += 2;
                    }
                }
                BlobPrecision::Fp32 => {
                    for dst in &mut p.data {
                        let bits = u32::from_le_bytes([
                            payload[cursor],
                            payload[cursor + 1],
                            payload[cursor + 2],
                            payload[cursor + 3],
                        ]);
                        *dst = f32::from_bits(bits);
                        cursor += 4;
                    }
                }
            }
        }
        model.header = header;
        Ok(model)
    }

    /// Search standard workspace/assets/app-data paths for a default pre-trained `.gpuml` blob.
    pub fn discover_default_blob_path(grid_res: usize) -> Option<PathBuf> {
        let fname = format!("antenna_{grid_res}x{grid_res}_v1.gpuml");
        let mut candidates = Vec::new();
        if let Ok(cwd) = std::env::current_dir() {
            candidates.push(cwd.join("assets").join("models").join(&fname));
            candidates.push(cwd.join(&fname));
        }
        if let Ok(exe) = std::env::current_exe() {
            let mut cur = exe.parent().map(Path::to_path_buf);
            for _ in 0..4 {
                if let Some(dir) = cur {
                    candidates.push(dir.join("assets").join("models").join(&fname));
                    cur = dir.parent().map(Path::to_path_buf);
                }
            }
        }
        if let Ok(local) = std::env::var("LOCALAPPDATA") {
            candidates.push(
                PathBuf::from(local)
                    .join("GPUEMS")
                    .join("models")
                    .join(&fname),
            );
        }
        if let Ok(home) = std::env::var("HOME") {
            candidates.push(
                PathBuf::from(home)
                    .join(".config")
                    .join("gpuems")
                    .join("models")
                    .join(&fname),
            );
        }
        candidates.into_iter().find(|p| p.is_file())
    }
}

/// One compact supervised FDTD/EM training sample stored in `.gpuds` datasets and the live replay buffer.
#[derive(Debug, Clone)]
pub struct FdtdSample {
    pub grid_res: usize,
    /// Bit-packed copper grid (`res*res / 8` bytes — only 128 bytes at 32x32!).
    pub copper_bits: Vec<u8>,
    pub cond: [f32; COND_DIM],
    pub target: [f32; SURR_OUT_DIM],
    /// Scalar RF fitness score recorded during simulation (used to select elite designs).
    pub fitness: f32,
    /// Label availability mask (`FLAG_HAS_S11 | FLAG_HAS_FARFIELD | FLAG_IS_NATIVE_FDTD`).
    pub label_flags: u32,
    /// Relative loss weight during training (default `1.0`).
    pub sample_weight: f32,
}

impl FdtdSample {
    pub fn new(
        copper: &CopperGrid,
        cond: [f32; COND_DIM],
        target: [f32; SURR_OUT_DIM],
        fitness: f32,
    ) -> Self {
        Self {
            grid_res: copper.res,
            copper_bits: copper.pack_bits(),
            cond,
            target,
            fitness,
            label_flags: FLAG_HAS_S11 | FLAG_HAS_FARFIELD | FLAG_IS_NATIVE_FDTD,
            sample_weight: 1.0,
        }
    }

    pub fn has_s11(&self) -> bool {
        (self.label_flags & FLAG_HAS_S11) != 0
    }

    pub fn has_farfield(&self) -> bool {
        (self.label_flags & FLAG_HAS_FARFIELD) != 0
    }

    pub fn is_native_fdtd(&self) -> bool {
        (self.label_flags & FLAG_IS_NATIVE_FDTD) != 0
    }

    pub fn unpack_copper_f32(&self) -> Vec<f32> {
        CopperGrid::unpack_bits(self.grid_res, &self.copper_bits).to_f32()
    }

    pub fn approx_bytes(&self) -> usize {
        self.copper_bits.len() + (COND_DIM + SURR_OUT_DIM + 4) * std::mem::size_of::<f32>()
    }
}

/// Streaming writer for compact binary `.gpuds` FDTD training datasets.
pub struct DatasetWriter {
    writer: BufWriter<File>,
    grid_res: usize,
    count: usize,
}

impl DatasetWriter {
    pub fn create(path: &Path, grid_res: usize) -> Result<Self, String> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(|e| format!("create_dir_all: {e}"))?;
        }
        let file = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
        let mut writer = BufWriter::new(file);
        writer.write_all(GPUDS_MAGIC).map_err(|e| e.to_string())?;
        writer
            .write_all(&GPUDS_SCHEMA_VERSION.to_le_bytes())
            .map_err(|e| e.to_string())?;
        writer
            .write_all(&(grid_res as u32).to_le_bytes())
            .map_err(|e| e.to_string())?;
        writer.flush().map_err(|e| e.to_string())?;
        Ok(Self {
            writer,
            grid_res,
            count: 0,
        })
    }

    pub fn append(&mut self, sample: &FdtdSample) -> Result<(), String> {
        if sample.grid_res != self.grid_res {
            return Err(format!(
                "dataset grid_res mismatch: expected {}, got {}",
                self.grid_res, sample.grid_res
            ));
        }
        let expected_bits = (self.grid_res * self.grid_res).div_ceil(8);
        if sample.copper_bits.len() != expected_bits {
            return Err("invalid copper_bits length".into());
        }
        self.writer
            .write_all(&sample.copper_bits)
            .map_err(|e| e.to_string())?;
        for &v in &sample.cond {
            self.writer
                .write_all(&v.to_le_bytes())
                .map_err(|e| e.to_string())?;
        }
        for &v in &sample.target {
            self.writer
                .write_all(&v.to_le_bytes())
                .map_err(|e| e.to_string())?;
        }
        self.writer
            .write_all(&sample.fitness.to_le_bytes())
            .map_err(|e| e.to_string())?;
        self.writer
            .write_all(&sample.label_flags.to_le_bytes())
            .map_err(|e| e.to_string())?;
        self.writer
            .write_all(&sample.sample_weight.to_le_bytes())
            .map_err(|e| e.to_string())?;
        self.count += 1;
        if self.count.is_multiple_of(16) {
            self.writer.flush().map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    pub fn flush(&mut self) -> Result<(), String> {
        self.writer.flush().map_err(|e| e.to_string())
    }

    pub fn count(&self) -> usize {
        self.count
    }
}

/// Load all samples from a `.gpuds` binary dataset file.
pub fn load_dataset(path: &Path) -> Result<(usize, Vec<FdtdSample>), String> {
    let file = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let mut r = BufReader::new(file);

    let mut magic = [0u8; 8];
    r.read_exact(&mut magic)
        .map_err(|e| format!("read magic: {e}"))?;
    if &magic != GPUDS_MAGIC {
        return Err("invalid .gpuds magic".into());
    }
    let mut u4 = [0u8; 4];
    r.read_exact(&mut u4).map_err(|e| e.to_string())?;
    let ver = u32::from_le_bytes(u4);
    if ver != GPUDS_SCHEMA_VERSION_V1 && ver != GPUDS_SCHEMA_VERSION {
        return Err(format!("unsupported .gpuds schema {ver}"));
    }
    r.read_exact(&mut u4).map_err(|e| e.to_string())?;
    let grid_res = u32::from_le_bytes(u4) as usize;
    let bit_bytes = (grid_res * grid_res).div_ceil(8);
    let extra_bytes = if ver >= GPUDS_SCHEMA_VERSION { 8 } else { 0 };
    let rec_bytes = bit_bytes + (COND_DIM + SURR_OUT_DIM + 1) * 4 + extra_bytes;

    let mut raw = Vec::new();
    r.read_to_end(&mut raw).map_err(|e| e.to_string())?;
    let n_samples = raw.len() / rec_bytes;
    let mut out = Vec::with_capacity(n_samples);

    for si in 0..n_samples {
        let base = si * rec_bytes;
        let copper_bits = raw[base..base + bit_bytes].to_vec();
        let mut cursor = base + bit_bytes;
        let mut cond = [0.0f32; COND_DIM];
        for c in &mut cond {
            *c = f32::from_le_bytes([
                raw[cursor],
                raw[cursor + 1],
                raw[cursor + 2],
                raw[cursor + 3],
            ]);
            cursor += 4;
        }
        let mut target = [0.0f32; SURR_OUT_DIM];
        for t in &mut target {
            *t = f32::from_le_bytes([
                raw[cursor],
                raw[cursor + 1],
                raw[cursor + 2],
                raw[cursor + 3],
            ]);
            cursor += 4;
        }
        let fitness = f32::from_le_bytes([
            raw[cursor],
            raw[cursor + 1],
            raw[cursor + 2],
            raw[cursor + 3],
        ]);
        cursor += 4;
        let (label_flags, sample_weight) = if ver >= GPUDS_SCHEMA_VERSION {
            let flags = u32::from_le_bytes([
                raw[cursor],
                raw[cursor + 1],
                raw[cursor + 2],
                raw[cursor + 3],
            ]);
            cursor += 4;
            let weight = f32::from_le_bytes([
                raw[cursor],
                raw[cursor + 1],
                raw[cursor + 2],
                raw[cursor + 3],
            ]);
            (
                flags,
                if weight.is_finite() && weight > 0.0 {
                    weight
                } else {
                    1.0
                },
            )
        } else {
            (FLAG_HAS_S11 | FLAG_HAS_FARFIELD | FLAG_IS_NATIVE_FDTD, 1.0)
        };
        out.push(FdtdSample {
            grid_res,
            copper_bits,
            cond,
            target,
            fitness,
            label_flags,
            sample_weight,
        });
    }
    Ok((grid_res, out))
}

/// Standard IEEE CRC-32 checksum (no external crate needed).
fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nn::MlRng;
    use crate::physics::PlanarAntennaSpec;

    #[test]
    fn gpuml_blob_fp16_and_fp32_roundtrip() {
        let mut model = AntennaMlModel::new_fresh("test_32x32", 32, 2, 0.5, 42);
        model.header.trained_samples = 512;
        model.header.val_s11_mae_db = 1.35;

        for prec in [BlobPrecision::Fp16, BlobPrecision::Fp32] {
            let path = std::env::temp_dir().join(format!("gpuems_blob_{prec:?}.gpuml"));
            model.save_blob(&path, prec).unwrap();
            let loaded = AntennaMlModel::load_blob(&path).unwrap();
            assert_eq!(loaded.header.grid_res, 32);
            assert_eq!(loaded.header.ensemble_size, 2);
            assert_eq!(loaded.header.trained_samples, 512);
            assert_eq!(loaded.total_params(), model.total_params());
            let _ = fs::remove_file(&path);
        }
    }

    #[test]
    fn gpuds_dataset_stream_roundtrip() {
        let spec = PlanarAntennaSpec::for_frequency(5.8, 3.0, 0.76);
        let mut rng = MlRng::from_seed(10);
        let path = std::env::temp_dir().join("gpuems_ds_test.gpuds");
        {
            let mut w = DatasetWriter::create(&path, 32).unwrap();
            for i in 0..5 {
                let g = CopperGrid::sample_physics_prior(&spec, &mut rng, i);
                let sample =
                    FdtdSample::new(&g, [0.25; COND_DIM], [-0.3; SURR_OUT_DIM], 12.5 + i as f32);
                w.append(&sample).unwrap();
            }
            w.flush().unwrap();
            assert_eq!(w.count(), 5);
        }
        let (res, loaded) = load_dataset(&path).unwrap();
        assert_eq!(res, 32);
        assert_eq!(loaded.len(), 5);
        assert!((loaded[3].fitness - 15.5).abs() < 1e-5);
        let _ = fs::remove_file(&path);
    }
}
