//! wgpu device/queue wrapper and the host↔device copy paths.
//!
//! [`Gpu`] owns the device, the queue and the adapter description. Uploads go
//! through [`Uploader`]'s ring of reused staging buffers; readbacks are
//! deliberately simple and blocking — every caller today wants the value
//! immediately, and the ring is what an async readback would grow out of.

use crate::error::{DiarizationError, Result};

pub struct Gpu {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub info: wgpu::AdapterInfo,
    pub limits: wgpu::Limits,
}

impl Gpu {
    pub fn new() -> Result<Self> {
        pollster::block_on(Self::new_async())
    }

    async fn new_async() -> Result<Self> {
        // Vulkan, Metal, DX12, GL — the same set qwen3-asr-wgpu uses, so one
        // binary covers NVIDIA, AMD, Intel and Apple GPUs.
        let backends = wgpu::Backends::all();
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        let mut adapters: Vec<wgpu::Adapter> = instance.enumerate_adapters(backends).await;
        if adapters.is_empty() {
            return Err(DiarizationError::Gpu("no wgpu adapters (Vulkan/GL)".into()));
        }
        adapters.sort_by_key(|a| match a.get_info().device_type {
            wgpu::DeviceType::DiscreteGpu => 0u8,
            wgpu::DeviceType::IntegratedGpu => 1,
            _ => 2,
        });
        let adapter = &adapters[0];
        let info = adapter.get_info();
        let limits = adapter.limits();
        let features = adapter.features();
        let ts = wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS;
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("nemotron3-diarization"),
                required_features: features & ts,
                required_limits: limits.clone(),
                ..Default::default()
            })
            .await
            .map_err(|e| DiarizationError::Gpu(format!("request_device: {e}")))?;
        device.on_uncaptured_error(std::sync::Arc::new(|e| {
            eprintln!("[wgpu uncaptured error] {e}");
        }));
        Ok(Self {
            device,
            queue,
            info,
            limits,
        })
    }

    pub fn describe(&self) -> String {
        format!(
            "{} ({:?}, {:?}) | {} | binding {} MiB, workgroup storage {} B",
            self.info.name,
            self.info.backend,
            self.info.device_type,
            self.info.driver,
            self.limits.max_storage_buffer_binding_size / (1024 * 1024),
            self.limits.max_compute_workgroup_storage_size,
        )
    }

    pub fn storage(&self, label: &str, bytes: u64) -> wgpu::Buffer {
        let size = (bytes + 15) & !15;
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: size.max(16),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        })
    }

    pub fn uniform(&self, label: &str) -> wgpu::Buffer {
        self.uniform_sized(label, 16)
    }

    /// A uniform buffer big enough for a struct other than [`U4`]. The strided GEMM
    /// needs 12 `u32` for its strides and bases.
    pub fn uniform_sized(&self, label: &str, size: u64) -> wgpu::Buffer {
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    pub fn upload(&self, buf: &wgpu::Buffer, data: &[u8]) {
        self.queue.write_buffer(buf, 0, data);
    }

    /// Record a `dst <- data` copy through a freshly mapped staging buffer.
    ///
    /// [`Queue::write_buffer`](wgpu::Queue::write_buffer) is fine for the one-off
    /// weight uploads, but on this box the per-window encoder input costs about 90 ms
    /// for 1.4 MB — ~25% of the whole offline run. A reused [`Uploader`] moves the
    /// bytes with a plain memcpy instead.
    pub fn stage_copy(
        &self,
        enc: &mut wgpu::CommandEncoder,
        dst: &wgpu::Buffer,
        data: &[f32],
    ) {
        let bytes = (data.len() * 4) as u64;
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("upload"),
            size: bytes.div_ceil(4).max(4) * 4,
            usage: wgpu::BufferUsages::MAP_WRITE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: true,
        });
        {
            let mut view = staging.slice(..).get_mapped_range_mut().expect("map upload staging");
            view.copy_from_slice(bytemuck::cast_slice(data));
        }
        staging.unmap();
        enc.copy_buffer_to_buffer(&staging, 0, dst, 0, bytes);
    }

    pub fn upload_f32(&self, buf: &wgpu::Buffer, data: &[f32]) {
        self.upload(buf, bytemuck::cast_slice(data));
    }

    pub fn readback(&self, buf: &wgpu::Buffer, bytes: u64) -> Result<Vec<u8>> {
        let size = (bytes + 3) & !3;
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size: size.max(4),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = self.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(buf, 0, &staging, 0, size.max(4));
        self.queue.submit([enc.finish()]);
        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| DiarizationError::Gpu(format!("poll: {e}")))?;
        rx.recv()
            .map_err(|e| DiarizationError::Gpu(format!("map callback: {e}")))?
            .map_err(|e| DiarizationError::Gpu(format!("map: {e}")))?;
        let data = slice
            .get_mapped_range()
            .map_err(|e| DiarizationError::Gpu(format!("mapped range: {e}")))?
            .to_vec();
        staging.unmap();
        let mut data = data;
        data.truncate(bytes as usize);
        Ok(data)
    }

    pub fn readback_f32(&self, buf: &wgpu::Buffer, n: usize) -> Result<Vec<f32>> {
        let bytes = self.readback(buf, (n * 4) as u64)?;
        Ok(bytemuck::cast_slice(&bytes).to_vec())
    }

    pub(crate) fn pipeline(&self, label: &str, wgsl: &str, entry: &str) -> Result<wgpu::ComputePipeline> {
        if std::env::var_os("DUMP_WGSL").is_some() {
            eprintln!("===== {label} =====\n{wgsl}");
        }
        let guard = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = self.device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(label),
            source: wgpu::ShaderSource::Wgsl(wgsl.into()),
        });
        let pipe = self.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(label),
            layout: None,
            module: &module,
            entry_point: Some(entry),
            compilation_options: Default::default(),
            cache: None,
        });
        if let Some(e) = pollster::block_on(guard.pop()) {
            return Err(DiarizationError::Gpu(format!("pipeline {label}: {e}")));
        }
        Ok(pipe)
    }
}

/// A small ring of staging buffers kept mapped and reused for host-to-device copies.
///
/// Allocating a mapped buffer per call is *slower* than the copy itself on this
/// driver, so buffers are created once and re-mapped between uses. The ring matters
/// because two copies recorded into the **same** command encoder would otherwise
/// share one staging buffer, and both would see whatever was written last — the
/// embedder uploads one mel chunk per pass. Re-mapping a slot is only safe because
/// every window ends in a `device.poll`, so earlier copies have retired.
pub struct Uploader {
    slots: Vec<(wgpu::Buffer, bool)>,
    bytes: u64,
    next: usize,
}

impl Uploader {
    pub fn new(gpu: &Gpu, bytes: u64, depth: usize) -> Self {
        let bytes = bytes.max(16);
        let slots = (0..depth.max(1))
            .map(|i| {
                let b = gpu.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(&format!("uploader{i}")),
                    size: bytes,
                    usage: wgpu::BufferUsages::MAP_WRITE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                });
                (b, false)
            })
            .collect();
        Self { slots, bytes, next: 0 }
    }

    /// `dst <- data`, recorded into `enc` so it is ordered before that encoder's
    /// compute pass.
    pub fn copy(
        &mut self,
        gpu: &Gpu,
        enc: &mut wgpu::CommandEncoder,
        dst: &wgpu::Buffer,
        data: &[f32],
    ) -> Result<()> {
        let bytes = (data.len() * 4) as u64;
        assert!(bytes <= self.bytes, "upload {bytes} > staging {}", self.bytes);
        let i = self.next % self.slots.len();
        self.next = self.next.wrapping_add(1);
        if !self.slots[i].1 {
            let (tx, rx) = std::sync::mpsc::channel();
            let buf = self.slots[i].0.clone();
            buf.slice(..).map_async(wgpu::MapMode::Write, move |r| {
                let _ = tx.send(r);
            });
            let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());
            rx.recv()
                .map_err(|e| DiarizationError::Gpu(format!("map callback: {e}")))?
                .map_err(|e| DiarizationError::Gpu(format!("map: {e}")))?;
            self.slots[i].1 = true;
        }
        {
            let mut view = self.slots[i]
                .0
                .slice(..bytes)
                .get_mapped_range_mut()
                .map_err(|e| DiarizationError::Gpu(format!("mapped range: {e}")))?;
            view.copy_from_slice(bytemuck::cast_slice(data));
        }
        self.slots[i].0.unmap();
        self.slots[i].1 = false;
        enc.copy_buffer_to_buffer(&self.slots[i].0, 0, dst, 0, bytes);
        Ok(())
    }
}
