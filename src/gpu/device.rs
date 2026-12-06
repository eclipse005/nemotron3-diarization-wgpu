//! wgpu device/queue wrapper: adapter selection, capability probing, the on-disk
//! pipeline cache, and the host↔device copy paths.
//!
//! [`Gpu`] owns the device, the queue, the adapter description and the limits it was
//! created with. Uploads go through [`Uploader`]'s ring of reused staging buffers;
//! readbacks are deliberately simple and blocking — every caller today wants the
//! value immediately, and the ring is what an async readback would grow out of.
//!
//! # Why the selection lives here
//!
//! The three things that decide whether a kernel can run at all are properties of the
//! *adapter*, not of this model: the workgroup-storage floor (WebGPU guarantees only
//! 16 KiB, while a desktop Vulkan adapter reports 32–64 KiB), whether subgroups exist
//! and at what width, and the binding-size cap. Those are probed once here and
//! consulted by `gemm_wgsl::select_*` and by `GpuEngine`'s buffer validation, instead
//! of being assumed from the one card the port was tuned on.

use std::path::PathBuf;

use crate::error::{DiarizationError, Result};

/// Which wgpu adapter to run on.
///
/// Parsed from the CLI `--device` value (and the `NEMOTRON_DEVICE` env var), and
/// matched against the same sorted adapter list [`Gpu::list_devices`] prints, so
/// `--device #2` and `--device vulkan:0` name the adapter the listing shows.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DeviceSelector {
    /// Best available GPU, falling back to a CPU adapter when there is none.
    Auto,
    /// CPU only: no GPU device is opened at all.
    Cpu,
    /// Best available GPU; an error when there is none.
    Gpu,
    /// Any Vulkan adapter, or the `n`-th one when indexed.
    Vulkan(Option<usize>),
    /// Any Metal adapter, or the `n`-th one when indexed.
    Metal(Option<usize>),
    /// Any DX12 adapter, or the `n`-th one when indexed.
    Dx12(Option<usize>),
    /// Any GL adapter, or the `n`-th one when indexed.
    Gl(Option<usize>),
    /// The `n`-th entry of the sorted adapter list (`#N`).
    Index(usize),
    /// Case-insensitive substring of the adapter name.
    Name(String),
}

impl DeviceSelector {
    /// Parse a `--device` spec. Keywords are case-insensitive; anything else is an
    /// adapter-name substring.
    pub fn parse(spec: &str) -> Result<Self> {
        let spec = spec.trim();
        if spec.is_empty() {
            return Err(DiarizationError::Gpu(
                "empty device spec (try auto, cpu, gpu, vulkan[:N], metal[:N], dx12[:N], gl[:N], #N or a name)"
                    .into(),
            ));
        }
        let lower = spec.to_ascii_lowercase();
        match lower.as_str() {
            "auto" => return Ok(Self::Auto),
            "cpu" => return Ok(Self::Cpu),
            "gpu" => return Ok(Self::Gpu),
            "vulkan" => return Ok(Self::Vulkan(None)),
            "metal" => return Ok(Self::Metal(None)),
            "dx12" => return Ok(Self::Dx12(None)),
            "gl" => return Ok(Self::Gl(None)),
            _ => {}
        }
        if let Some(rest) = lower.strip_prefix('#') {
            let n = rest.parse::<usize>().map_err(|_| {
                DiarizationError::Gpu(format!("bad device index `#{rest}`: expected a number"))
            })?;
            return Ok(Self::Index(n));
        }
        let backends: [(&str, fn(Option<usize>) -> Self); 4] = [
            ("vulkan", Self::Vulkan),
            ("metal", Self::Metal),
            ("dx12", Self::Dx12),
            ("gl", Self::Gl),
        ];
        for (name, ctor) in backends {
            if let Some(rest) = lower.strip_prefix(name) {
                if let Some(num) = rest.strip_prefix(':') {
                    let n = num.parse::<usize>().map_err(|_| {
                        DiarizationError::Gpu(format!(
                            "bad device index `{name}:{num}`: expected a number"
                        ))
                    })?;
                    return Ok(ctor(Some(n)));
                }
            }
        }
        Ok(Self::Name(spec.to_string()))
    }
}

/// Metal is the OS compute API of Apple platforms; everywhere else Vulkan is the
/// one with the widest driver coverage and the fullest feature set. This is the one
/// statement of that preference: [`api_rank`] and `primary_backends` both read it,
/// so the `--device` ordering and the probing order cannot drift apart.
const APPLE: bool = cfg!(any(target_os = "macos", target_os = "ios"));

/// Backend preference, `0` is best. Metal is the native path on Apple platforms;
/// elsewhere Vulkan is the one with the widest driver coverage and the fullest
/// feature set.
pub fn api_rank(backend: wgpu::Backend) -> u8 {
    let order: [wgpu::Backend; 4] = if APPLE {
        [
            wgpu::Backend::Metal,
            wgpu::Backend::Vulkan,
            wgpu::Backend::Dx12,
            wgpu::Backend::Gl,
        ]
    } else {
        [
            wgpu::Backend::Vulkan,
            wgpu::Backend::Metal,
            wgpu::Backend::Dx12,
            wgpu::Backend::Gl,
        ]
    };
    order
        .iter()
        .position(|b| *b == backend)
        .map_or(4, |i| i as u8)
}

/// Device-class preference, `0` is best: a discrete card before an iGPU before a
/// virtualised one before a software rasteriser.
pub fn device_class_rank(device_type: wgpu::DeviceType) -> u8 {
    match device_type {
        wgpu::DeviceType::DiscreteGpu => 0,
        wgpu::DeviceType::IntegratedGpu => 1,
        wgpu::DeviceType::VirtualGpu => 2,
        wgpu::DeviceType::Cpu => 3,
        _ => 4,
    }
}

/// A real GPU, as opposed to a software rasteriser or an unclassified adapter.
fn is_gpu(device_type: wgpu::DeviceType) -> bool {
    matches!(
        device_type,
        wgpu::DeviceType::DiscreteGpu
            | wgpu::DeviceType::IntegratedGpu
            | wgpu::DeviceType::VirtualGpu
    )
}

fn adapter_sort_key(info: &wgpu::AdapterInfo) -> (u8, u8, String) {
    (
        device_class_rank(info.device_type),
        api_rank(info.backend),
        info.name.clone(),
    )
}

/// The native compute backends of this OS, best first.
///
/// `Gl` is deliberately absent. On Windows the GL backend is WGL: creating its
/// `Instance` starts a hidden-window helper thread and loads `opengl32.dll` plus the
/// vendor's *OpenGL* ICD (Intel's `igxelpgicd64.dll`, for example) even when nothing
/// ever drives it. That load must not happen in a Vulkan run at all - an unused GL
/// instance outlives the probe (the device keeps the whole `wgpu_core::Global`, and
/// with it every initialized backend, alive for the process), and that OpenGL ICD
/// then faults while unloading itself inside `LdrShutdownProcess`. GL is still
/// offered, one tier down.
fn primary_backends() -> &'static [wgpu::Backend] {
    if APPLE {
        // Metal is the OS compute API there; Vulkan needs a portability layer.
        &[wgpu::Backend::Metal, wgpu::Backend::Vulkan]
    } else {
        &[wgpu::Backend::Vulkan, wgpu::Backend::Metal]
    }
}

/// The compatibility tier, probed only when the native backends expose nothing.
///
/// DX12 is where WARP and older WDDM drivers live, but enumerating it costs ~0.9 s on
/// this machine (WARP plus three Intel entries) against ~0.15 s for Vulkan, so it
/// must not be part of a run that Vulkan or Metal can serve. `wgpu`'s default
/// features are what make it available here.
fn compat_backends() -> &'static [wgpu::Backend] {
    if cfg!(target_os = "windows") {
        &[wgpu::Backend::Dx12]
    } else {
        &[]
    }
}

/// The last-resort tier, probed only when no higher tier exposed a usable adapter.
fn fallback_backends() -> &'static [wgpu::Backend] {
    &[wgpu::Backend::Gl]
}

/// One probing tier: the backends to try, in this order, each in its own
/// single-backend `wgpu::Instance`. A tier is only reached when the tiers above it
/// exposed nothing that could serve the request.
#[derive(Debug, Clone, PartialEq, Eq)]
struct BackendTier {
    backends: Vec<wgpu::Backend>,
}

/// Which backends to initialize for `selector`, best tier first.
///
/// A pinned `vulkan` / `metal` / `dx12` / `gl` plans exactly one backend, and nothing
/// else is ever initialized. Everything else - `auto`, `gpu`, `cpu`, `#N`, a name
/// substring, and the `--list-devices` walk - is unpinned: this OS's native compute
/// backends first, then the platform compatibility backend, and `Gl` only when none
/// of those exposed anything. Pure, so the tiering is testable without a GPU.
fn backend_plan(selector: Option<&DeviceSelector>) -> Vec<BackendTier> {
    let pinned = match selector {
        Some(DeviceSelector::Vulkan(_)) => Some(wgpu::Backend::Vulkan),
        Some(DeviceSelector::Metal(_)) => Some(wgpu::Backend::Metal),
        Some(DeviceSelector::Dx12(_)) => Some(wgpu::Backend::Dx12),
        Some(DeviceSelector::Gl(_)) => Some(wgpu::Backend::Gl),
        _ => None,
    };
    if let Some(backend) = pinned {
        return vec![BackendTier {
            backends: vec![backend],
        }];
    }
    [primary_backends(), compat_backends(), fallback_backends()]
        .into_iter()
        .filter(|tier| !tier.is_empty())
        .map(|tier| BackendTier {
            backends: tier.to_vec(),
        })
        .collect()
}

/// The plan's backends in probing order.
fn plan_backends(plan: &[BackendTier]) -> impl Iterator<Item = wgpu::Backend> + '_ {
    plan.iter().flat_map(|tier| tier.backends.iter().copied())
}

/// Enumerate one backend's adapters in an `Instance` that initializes that backend
/// and no other, sorted into `#N` order.
///
/// The instance is handed back with its adapters because `request_device` needs the
/// driver context the adapter was enumerated from. Returning it instead of keeping
/// it in a long-lived struct is what lets a losing backend be torn down before the
/// next one is initialized: an `Instance` owns the whole `wgpu_core::Global`, so
/// every backend still listed in it keeps its driver loaded for as long as the
/// device lives.
fn probe_backend(backend: wgpu::Backend) -> (wgpu::Instance, Vec<wgpu::Adapter>) {
    let backends = wgpu::Backends::from(backend);
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends,
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    let mut adapters = pollster::block_on(instance.enumerate_adapters(backends));
    // `#N` and `backend:N` are documented as indexes into *this* order, and
    // `--list-devices` prints it, so the sort has to be identical in both paths.
    adapters.sort_by_key(|a| adapter_sort_key(&a.get_info()));
    (instance, adapters)
}

/// Walk the plan and return the first backend that exposes an adapter.
///
/// Tiers are all-or-nothing: a lower tier is only initialized when every backend
/// above it reported no adapter at all. That is what keeps an out-of-range `#N`, or a
/// name substring that matches nothing, from silently taking the process through a
/// backend it never needed - such a miss is reported against the list that was found.
fn probe_plan(plan: &[BackendTier]) -> Option<(wgpu::Instance, Vec<wgpu::Adapter>)> {
    for backend in plan_backends(plan) {
        let (instance, adapters) = probe_backend(backend);
        if !adapters.is_empty() {
            return Some((instance, adapters));
        }
        // Nothing here: drop the instance (and its backend's driver state) before
        // the next backend is initialized.
        drop(instance);
    }
    None
}

/// Walk the plan and return the first backend that exposes a real GPU.
///
/// A backend whose only adapters are software rasterisers does not end the walk:
/// `auto`, the device listing and the `#N` indexes it prints should see a real GPU a
/// tier down rather than a CPU adapter here. Only when no backend in the plan has one
/// is the first software set returned, which is what lets `auto` fall back to the CPU
/// while `gpu` reports that there is no GPU.
fn probe_gpu_plan(plan: &[BackendTier]) -> Option<(wgpu::Instance, Vec<wgpu::Adapter>)> {
    let mut software = None;
    for backend in plan_backends(plan) {
        let (instance, adapters) = probe_backend(backend);
        if adapters.iter().any(|a| is_gpu(a.get_info().device_type)) {
            return Some((instance, adapters));
        }
        if software.is_none() && !adapters.is_empty() {
            // Keep the first software set - tiers are ordered by API rank - in case
            // no backend anywhere in the plan has a GPU.
            software = Some((instance, adapters));
            continue;
        }
        drop(instance);
    }
    software
}

/// Best non-CPU adapter in an already-sorted list, or the first adapter when `CPU`
/// is acceptable.
fn choose_best(adapters: &[wgpu::Adapter], allow_cpu: bool) -> Option<wgpu::Adapter> {
    let gpu = adapters
        .iter()
        .find(|a| a.get_info().device_type != wgpu::DeviceType::Cpu);
    gpu.cloned()
        .or_else(|| allow_cpu.then(|| adapters.first().cloned()).flatten())
}

/// No backend in the plan exposed a single adapter.
fn no_adapters() -> DiarizationError {
    DiarizationError::Gpu("no wgpu adapters found (Vulkan/Metal/DX12/GL)".into())
}

/// The adapter `selector` names, plus the single-backend `Instance` that probed it.
///
/// The instance comes back with the adapter because the `Device` opened from it
/// shares its `wgpu_core::Global`: holding the winning instance is what keeps that
/// global down to one backend. Every losing backend was already dropped inside the
/// probe walk, before the next one initialized its driver.
fn pick_adapter(selector: &DeviceSelector) -> Result<(wgpu::Instance, wgpu::Adapter)> {
    let plan = backend_plan(Some(selector));
    if matches!(selector, DeviceSelector::Cpu) {
        return cpu_adapter(&plan);
    }
    // `auto` / `gpu` take the first backend with a real GPU, whatever tier it is on,
    // so an iGPU that answers on the native backend never lets the process touch DX12
    // or GL. Everything else is answered from the first backend with any adapter.
    let probe = match selector {
        DeviceSelector::Auto | DeviceSelector::Gpu => probe_gpu_plan(&plan),
        _ => probe_plan(&plan),
    };
    let Some((instance, adapters)) = probe else {
        return Err(no_adapters());
    };
    let adapter = pick_from(&adapters, selector)?;
    Ok((instance, adapter))
}

/// The best `DeviceType::Cpu` adapter in the plan, with the instance that probed it.
///
/// A software rasteriser is per-backend - lavapipe is Vulkan, WARP is DX12, llvmpipe
/// is GL - so `cpu` is the one selector that has to look past the first backend that
/// answers. Tiers are walked in order and the first backend with a CPU adapter wins,
/// so a WARP-capable DX12 is reached without ever initializing GL.
fn cpu_adapter(plan: &[BackendTier]) -> Result<(wgpu::Instance, wgpu::Adapter)> {
    let mut any = false;
    for backend in plan_backends(plan) {
        let (instance, adapters) = probe_backend(backend);
        any |= !adapters.is_empty();
        if let Some(adapter) = adapters
            .into_iter()
            .find(|a| a.get_info().device_type == wgpu::DeviceType::Cpu)
        {
            return Ok((instance, adapter));
        }
        // No software adapter here: drop this backend's driver state before the next
        // one initializes its own.
        drop(instance);
    }
    if any {
        Err(DiarizationError::Gpu(
            "no CPU adapter (no software rasteriser installed); run without --device cpu".into(),
        ))
    } else {
        Err(no_adapters())
    }
}

/// Resolve `selector` inside one sorted probe list.
///
/// `auto` and `gpu` are resolved here too, against the list their walk picked for
/// them; every other selector names its entry by API, index or name. `cpu` normally
/// picks its adapter during the walk ([`cpu_adapter`]), so its arm here is the plain
/// in-list lookup.
fn pick_from(adapters: &[wgpu::Adapter], selector: &DeviceSelector) -> Result<wgpu::Adapter> {
    let infos: Vec<wgpu::AdapterInfo> = adapters.iter().map(|a| a.get_info()).collect();
    let pick = |i: usize| -> Result<wgpu::Adapter> {
        adapters.get(i).cloned().ok_or_else(|| {
            DiarizationError::Gpu(format!(
                "adapter #{i} does not exist; {} adapter(s) found (try --list-devices)",
                adapters.len()
            ))
        })
    };
    let by_backend = |backend: wgpu::Backend, ix: Option<usize>| -> Result<wgpu::Adapter> {
        let hits: Vec<usize> = infos
            .iter()
            .enumerate()
            .filter(|(_, i)| i.backend == backend)
            .map(|(n, _)| n)
            .collect();
        match ix {
            None => hits.first().copied().map(pick).unwrap_or_else(|| {
                Err(DiarizationError::Gpu(format!(
                    "no {backend:?} adapter; {} adapter(s) found (try --list-devices)",
                    adapters.len()
                )))
            }),
            Some(k) => hits.get(k).copied().map(pick).unwrap_or_else(|| {
                Err(DiarizationError::Gpu(format!(
                    "{backend:?} adapter {k} does not exist; {} {backend:?} adapter(s) found",
                    hits.len()
                )))
            }),
        }
    };
    let by_name = |needle: &str| -> Result<wgpu::Adapter> {
        let needle = needle.to_ascii_lowercase();
        infos
            .iter()
            .position(|i| i.name.to_ascii_lowercase().contains(&needle))
            .map_or_else(
                || {
                    Err(DiarizationError::Gpu(format!(
                        "no adapter name contains `{needle}`; {} adapter(s) found (try --list-devices)",
                        adapters.len()
                    )))
                },
                pick,
            )
    };
    let by_cpu = || -> Result<wgpu::Adapter> {
        infos
            .iter()
            .position(|i| i.device_type == wgpu::DeviceType::Cpu)
            .map_or_else(
                || {
                    Err(DiarizationError::Gpu(
                        "no CPU adapter (no software rasteriser installed); run without --device cpu"
                            .into(),
                    ))
                },
                pick,
            )
    };
    match selector {
        DeviceSelector::Auto | DeviceSelector::Gpu => {
            choose_best(adapters, matches!(selector, DeviceSelector::Auto)).ok_or_else(|| {
                DiarizationError::Gpu(
                    "no GPU adapter; use --device auto (falls back to CPU) or --device cpu".into(),
                )
            })
        }
        DeviceSelector::Cpu => by_cpu(),
        DeviceSelector::Vulkan(ix) => by_backend(wgpu::Backend::Vulkan, *ix),
        DeviceSelector::Metal(ix) => by_backend(wgpu::Backend::Metal, *ix),
        DeviceSelector::Dx12(ix) => by_backend(wgpu::Backend::Dx12, *ix),
        DeviceSelector::Gl(ix) => by_backend(wgpu::Backend::Gl, *ix),
        DeviceSelector::Index(n) => pick(*n),
        DeviceSelector::Name(needle) => by_name(needle),
    }
}

/// Subgroup width class of an adapter, for kernels that can specialise on it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SubgroupMode {
    /// 32-wide subgroups (NVIDIA, AMD RDNA, recent Intel).
    Warp32,
    /// 64-wide subgroups (AMD GCN/Vega, some ARM).
    Warp64,
    /// Subgroups exist but not at a width worth specialising on.
    Generic,
    /// No subgroup support.
    None,
}

/// Classify an adapter's subgroup support from `!(min == max == 32|64)`.
pub fn classify_subgroup_mode(has_subgroups: bool, min_size: u32, max_size: u32) -> SubgroupMode {
    if !has_subgroups {
        return SubgroupMode::None;
    }
    if min_size == 32 && max_size == 32 {
        SubgroupMode::Warp32
    } else if min_size == 64 && max_size == 64 {
        SubgroupMode::Warp64
    } else if min_size >= 8 && max_size >= 8 {
        SubgroupMode::Generic
    } else {
        SubgroupMode::None
    }
}

/// `min(max_storage_buffer_binding_size, max_buffer_size)`: the largest single
/// binding a kernel can be handed, which is what every scratch and weight buffer is
/// validated against before allocation.
pub fn effective_max_binding_for(max_storage_binding: u64, max_buffer: u64) -> u64 {
    max_storage_binding.min(max_buffer)
}

pub struct Gpu {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub info: wgpu::AdapterInfo,
    /// The limits the device was actually created with, not the adapter's ask.
    pub limits: wgpu::Limits,
    /// The features the device was actually created with.
    pub features: wgpu::Features,
    pipeline_cache: Option<wgpu::PipelineCache>,
    pipeline_cache_path: Option<PathBuf>,
    /// Bytes the cache was seeded with, so an unchanged cache is not rewritten.
    pipeline_cache_initial: Vec<u8>,
}

impl Gpu {
    /// Ask [`pick_adapter`] for the adapter `selector` names, then open it.
    pub fn new_with_selector(selector: &DeviceSelector) -> Result<Self> {
        pollster::block_on(Self::new_with_selector_async(selector))
    }

    async fn new_with_selector_async(selector: &DeviceSelector) -> Result<Self> {
        // One `wgpu::Instance` per probed backend, and only the backends the plan
        // needs: a losing backend's instance - and the driver it loaded - is dropped
        // while probing, so the device below is the only thing that keeps a backend
        // alive. `_probe` is that winning instance; the `Device` shares its
        // `wgpu_core::Global`, so the global holds one backend and stays loaded for
        // as long as the device does and no further.
        let (_probe, adapter) = pick_adapter(selector)?;
        let info = adapter.get_info();
        let limits = adapter.limits();
        let available = adapter.features();
        // Only what the kernels can use. Requesting the adapter's whole feature set
        // is how a device request fails on a driver that advertises a feature wgpu
        // can see but cannot enable.
        let wanted = wgpu::Features::TIMESTAMP_QUERY
            | wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS
            | wgpu::Features::PIPELINE_CACHE
            | wgpu::Features::SUBGROUP
            | wgpu::Features::SHADER_F16;
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("nemotron3-diarization"),
                required_features: available & wanted,
                required_limits: limits.clone(),
                ..Default::default()
            })
            .await
            .map_err(|e| DiarizationError::Gpu(format!("request_device: {e}")))?;
        device.on_uncaptured_error(std::sync::Arc::new(|e| {
            eprintln!("[wgpu uncaptured error] {e}");
        }));
        let features = device.features();
        let (pipeline_cache, pipeline_cache_path, pipeline_cache_initial) =
            Self::open_pipeline_cache(&device, features, &info);
        Ok(Self {
            device,
            queue,
            info,
            limits,
            features,
            pipeline_cache,
            pipeline_cache_path,
            pipeline_cache_initial,
        })
    }

    /// The sorted adapter list, indexable by `--device #N` / `--device vulkan:N`.
    ///
    /// Probed exactly like `auto` opens a device: the OS's native backends first,
    /// and a backend that only exposes software adapters is listed only when no
    /// backend on this machine has a real GPU. So the `#N` printed here is the list
    /// `auto` picks from, and nothing initializes DX12 or GL on a machine whose
    /// native backend answers. Empty when no backend exposes anything.
    pub fn list_devices() -> Result<Vec<wgpu::AdapterInfo>> {
        let plan = backend_plan(None);
        let adapters = probe_gpu_plan(&plan).map_or_else(Vec::new, |(_probe, adapters)| adapters);
        Ok(adapters.iter().map(|a| a.get_info()).collect())
    }

    pub fn describe(&self) -> String {
        format!(
            "{} ({}, {:?}) | {} | binding {} MiB ({} B) | workgroup storage {} B | \
             subgroup {}..{} ({:?}) | f16 {} | pipeline_cache {}",
            self.info.name,
            self.info.backend,
            self.info.device_type,
            self.info.driver,
            self.effective_max_binding() / (1024 * 1024),
            self.effective_max_binding(),
            self.limits.max_compute_workgroup_storage_size,
            self.info.subgroup_min_size,
            self.info.subgroup_max_size,
            self.subgroup_mode(),
            self.has_f16(),
            match &self.pipeline_cache_path {
                Some(p) => p.display().to_string(),
                None => "off".to_string(),
            },
        )
    }

    // ---- capability probes -------------------------------------------------

    pub fn effective_max_binding(&self) -> u64 {
        effective_max_binding_for(
            self.limits.max_storage_buffer_binding_size,
            self.limits.max_buffer_size,
        )
    }

    pub fn has_subgroups(&self) -> bool {
        self.features.contains(wgpu::Features::SUBGROUP)
    }

    /// `true` when a 32-lane-wide subgroup kernel is a supported specialisation.
    /// The width lives on [`wgpu::AdapterInfo`], never on the limits.
    pub fn has_subgroup_8(&self) -> bool {
        self.has_subgroups() && self.info.subgroup_min_size >= 8 && self.info.subgroup_max_size >= 8
    }

    pub fn subgroup_mode(&self) -> SubgroupMode {
        classify_subgroup_mode(
            self.has_subgroups(),
            self.info.subgroup_min_size,
            self.info.subgroup_max_size,
        )
    }

    pub fn has_f16(&self) -> bool {
        self.features.contains(wgpu::Features::SHADER_F16)
    }

    /// Should the f16 kernel variant be used?
    ///
    /// Off unless asked for explicitly: `NEMOTRON_F16_KERNEL=on|1|true` needs
    /// `has_f16()`, `off|0|false` forces it off, and `auto`/unset stays off because
    /// f16 changes numerics. `has_f16()` must never stand in for another capability.
    pub fn use_f16_kernel(&self) -> bool {
        match std::env::var("NEMOTRON_F16_KERNEL").ok().as_deref() {
            Some("on") | Some("1") | Some("true") => self.has_f16(),
            _ => false,
        }
    }

    // ---- pipeline cache ----------------------------------------------------

    fn open_pipeline_cache(
        device: &wgpu::Device,
        features: wgpu::Features,
        info: &wgpu::AdapterInfo,
    ) -> (Option<wgpu::PipelineCache>, Option<PathBuf>, Vec<u8>) {
        if !features.contains(wgpu::Features::PIPELINE_CACHE) {
            return (None, None, Vec::new());
        }
        let Some(path) = pipeline_cache_path(info) else {
            return (None, None, Vec::new());
        };
        let bytes = std::fs::read(&path).unwrap_or_default();
        // SAFETY: `bytes` came from a previous `PipelineCache::get_data` of the same
        // hardware key (the file name encodes backend/vendor/device/driver), and
        // `fallback: true` makes an incompatible blob a cold cache instead of UB.
        let cache = unsafe {
            device.create_pipeline_cache(&wgpu::PipelineCacheDescriptor {
                label: Some("nemotron3-pipeline-cache"),
                data: (!bytes.is_empty()).then_some(bytes.as_slice()),
                fallback: true,
            })
        };
        (Some(cache), Some(path), bytes)
    }

    /// Persist the pipeline cache, best-effort. A cache write must never fail
    /// inference: every error here is reported and swallowed.
    pub fn save_pipeline_cache(&self) {
        let (Some(cache), Some(path)) = (&self.pipeline_cache, &self.pipeline_cache_path) else {
            return;
        };
        let Some(data) = cache.get_data() else {
            return;
        };
        if data.is_empty() || data == self.pipeline_cache_initial {
            return;
        }
        let mut tmp = path.clone().into_os_string();
        tmp.push(format!(".tmp.{}", std::process::id()));
        let tmp = PathBuf::from(tmp);
        if let Some(dir) = path.parent() {
            if std::fs::create_dir_all(dir).is_err() {
                return;
            }
        }
        if std::fs::write(&tmp, &data).is_err() {
            let _ = std::fs::remove_file(&tmp);
            return;
        }
        // Rename last: a reader either sees the old cache or the complete new one.
        if std::fs::rename(&tmp, path).is_err() {
            let _ = std::fs::remove_file(&tmp);
        }
    }

    // ---- buffers -----------------------------------------------------------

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

    /// A uniform buffer big enough for a struct other than [`Gpu::uniform`]'s `U4`.
    /// The strided GEMM needs 16 `u32` for its strides and bases.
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

    pub fn upload_f32(&self, buf: &wgpu::Buffer, data: &[f32]) {
        self.upload(buf, bytemuck::cast_slice(data));
    }

    /// Upload many `(destination, destination byte offset, bytes)` copies at once.
    ///
    /// `Queue::write_buffer` per tensor costs ~0.5 s for the 400 MiB checkpoint: every
    /// call allocates its own staging buffer and flushes. This copies each chunk of the
    /// checkpoint into one mapped staging buffer and records the copies in a single
    /// command buffer, which is the difference between a 0.5 s and a ~0.15 s start.
    pub fn upload_many(&self, items: &[(wgpu::Buffer, u64, &[u8])]) {
        if items.is_empty() {
            return;
        }
        // Keep a staging buffer well under `max_buffer_size` (256 MiB on a min-spec
        // device) so the batch size adapts instead of failing allocation.
        let chunk_limit = self.limits.max_buffer_size.min(64 << 20).max(16);
        let mut enc = self.device.create_command_encoder(&Default::default());
        let mut i = 0;
        while i < items.len() {
            let start = i;
            let mut total = 0u64;
            while i < items.len() {
                let len = (items[i].2.len() as u64 + 3) & !3;
                if total > 0 && total + len > chunk_limit {
                    break;
                }
                total += len;
                i += 1;
            }
            let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("weight staging"),
                size: total.max(16),
                usage: wgpu::BufferUsages::MAP_WRITE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: true,
            });
            {
                let mut view = staging
                    .slice(..)
                    .get_mapped_range_mut()
                    .expect("map weight staging");
                let mut off = 0usize;
                for (_, _, data) in &items[start..i] {
                    if !data.is_empty() {
                        view.slice(off..off + data.len()).copy_from_slice(data);
                    }
                    off += (data.len() + 3) & !3;
                }
            }
            staging.unmap();
            let mut off = 0u64;
            for (buf, dst, data) in &items[start..i] {
                if !data.is_empty() {
                    enc.copy_buffer_to_buffer(&staging, off, buf, *dst, data.len() as u64);
                }
                off += ((data.len() as u64) + 3) & !3;
            }
        }
        self.queue.submit([enc.finish()]);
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
        self.map_read_blocking(&staging, size)
    }

    pub fn readback_f32(&self, buf: &wgpu::Buffer, n: usize) -> Result<Vec<f32>> {
        let bytes = self.readback(buf, (n * 4) as u64)?;
        Ok(bytemuck::cast_slice(&bytes).to_vec())
    }

    /// Read `n` floats back from a **persistent** staging buffer.
    ///
    /// The caller has already recorded the `copy_buffer_to_buffer` into an encoder it
    /// submitted, so this is one map + one poll: no staging allocation, no extra
    /// submit, no second `poll`. That is what lets a window end in exactly one submit.
    pub fn readback_from_staging_f32(&self, staging: &wgpu::Buffer, n: usize) -> Result<Vec<f32>> {
        let bytes = (n * 4) as u64;
        let data = self.map_read_blocking(staging, bytes)?;
        Ok(bytemuck::cast_slice(&data).to_vec())
    }

    fn map_read_blocking(&self, staging: &wgpu::Buffer, bytes: u64) -> Result<Vec<u8>> {
        let size = (bytes + 3) & !3;
        let slice = staging.slice(0..size.max(4));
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
        let data = {
            let view = slice
                .get_mapped_range()
                .map_err(|e| DiarizationError::Gpu(format!("mapped range: {e}")))?;
            let mut data = view.to_vec();
            data.truncate(bytes as usize);
            data
        };
        staging.unmap();
        Ok(data)
    }

    // ---- pipelines ---------------------------------------------------------

    pub(crate) fn pipeline(
        &self,
        label: &str,
        wgsl: &str,
        entry: &str,
    ) -> Result<wgpu::ComputePipeline> {
        self.pipeline_opts(
            label,
            wgsl,
            entry,
            wgpu::PipelineCompilationOptions::default(),
        )
    }

    /// A pipeline compiled with `zero_initialize_workgroup_memory: false`.
    ///
    /// Only safe for shaders that write every workgroup slot before reading it — the
    /// GEMM staging lane map is asserted to tile the whole shared tile, so it
    /// qualifies. It removes the per-dispatch shared-memory clear the spec otherwise
    /// requires.
    pub(crate) fn pipeline_no_zero(
        &self,
        label: &str,
        wgsl: &str,
        entry: &str,
    ) -> Result<wgpu::ComputePipeline> {
        self.pipeline_opts(
            label,
            wgsl,
            entry,
            wgpu::PipelineCompilationOptions {
                zero_initialize_workgroup_memory: false,
                ..Default::default()
            },
        )
    }

    /// A pipeline with `zero_initialize_workgroup_memory: false` **and** an explicit
    /// pipeline layout.
    ///
    /// The explicit layout is what lets one bind group drive every tile tier and
    /// every epilogue of the linear GEMM family: a bind group is exclusive to the
    /// `BindGroupLayout` it was created from, and two pipelines built from an auto
    /// layout each get their own, so `N` tiles x `M` epilogues would otherwise need
    /// `N*M` duplicate bind groups per layer.
    pub(crate) fn pipeline_layout_no_zero(
        &self,
        label: &str,
        wgsl: &str,
        entry: &str,
        layout: &wgpu::PipelineLayout,
    ) -> Result<wgpu::ComputePipeline> {
        self.pipeline_full(
            label,
            wgsl,
            entry,
            wgpu::PipelineCompilationOptions {
                zero_initialize_workgroup_memory: false,
                ..Default::default()
            },
            Some(layout),
        )
    }

    fn pipeline_opts(
        &self,
        label: &str,
        wgsl: &str,
        entry: &str,
        compilation_options: wgpu::PipelineCompilationOptions<'_>,
    ) -> Result<wgpu::ComputePipeline> {
        self.pipeline_full(label, wgsl, entry, compilation_options, None)
    }

    fn pipeline_full(
        &self,
        label: &str,
        wgsl: &str,
        entry: &str,
        compilation_options: wgpu::PipelineCompilationOptions<'_>,
        layout: Option<&wgpu::PipelineLayout>,
    ) -> Result<wgpu::ComputePipeline> {
        if std::env::var_os("DUMP_WGSL").is_some() {
            eprintln!("===== {label} =====\n{wgsl}");
        }
        let guard = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(wgsl.into()),
            });
        let pipe = self
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout,
                module: &module,
                entry_point: Some(entry),
                compilation_options,
                cache: self.pipeline_cache.as_ref(),
            });
        if let Some(e) = pollster::block_on(guard.pop()) {
            return Err(DiarizationError::Gpu(format!("pipeline {label}: {e}")));
        }
        Ok(pipe)
    }

    /// Put `prelude` and any leading `enable …;` directives at the top of `body`.
    ///
    /// WGSL requires the `enable` directives to precede every declaration, and a
    /// prelude such as `enable f16;` (Stage 3) has to land there too. `enable
    /// subgroups;` is deliberately dropped: wgpu 30's Naga rejects it, and the
    /// subgroup path is expressed through `@builtin(subgroup_size)` and the feature
    /// bits instead.
    pub fn assemble_wgsl(prelude: &str, body: &str) -> String {
        let mut directives: Vec<String> = Vec::new();
        let mut prelude_other: Vec<String> = Vec::new();
        for line in prelude.lines() {
            let t = line.trim();
            if t.is_empty() {
                continue;
            }
            let squeezed: String = t.chars().filter(|c| !c.is_whitespace()).collect();
            if squeezed == "enablesubgroups;" {
                continue;
            }
            if t.starts_with("enable") && t.ends_with(';') {
                if !directives.iter().any(|d| {
                    d.chars().filter(|c| !c.is_whitespace()).collect::<String>() == squeezed
                }) {
                    directives.push(t.to_string());
                }
            } else {
                prelude_other.push(line.to_string());
            }
        }
        let mut rest: Vec<&str> = Vec::new();
        let mut in_body = false;
        for line in body.lines() {
            let t = line.trim();
            if !in_body && t.starts_with("enable") && t.ends_with(';') {
                let squeezed: String = t.chars().filter(|c| !c.is_whitespace()).collect();
                let already = directives.iter().any(|d| {
                    d.chars().filter(|c| !c.is_whitespace()).collect::<String>() == squeezed
                });
                if squeezed != "enablesubgroups;" && !already {
                    directives.push(t.to_string());
                }
                continue;
            }
            if !in_body && (t.is_empty() || t.starts_with("//")) {
                rest.push(line);
                continue;
            }
            in_body = true;
            rest.push(line);
        }
        let mut out = String::new();
        for d in &directives {
            out.push_str(d);
            out.push('\n');
        }
        for p in &prelude_other {
            out.push_str(p);
            out.push('\n');
        }
        out.push_str(&rest.join("\n"));
        out.push('\n');
        debug_assert!(
            !out.lines()
                .map(|l| l.chars().filter(|c| !c.is_whitespace()).collect::<String>())
                .any(|s| s == "enablesubgroups;"),
            "assemble_wgsl must never emit `enable subgroups;`"
        );
        out
    }
}

/// The pipeline-cache file for this adapter, or `None` when caching is disabled.
///
/// The name is keyed on backend/vendor/device/driver so a cache written on one GPU is
/// never fed to another; the directory is always outside the repository.
fn pipeline_cache_path(info: &wgpu::AdapterInfo) -> Option<PathBuf> {
    let key = format!(
        "{}_{}_{}_{}",
        sanitize(&format!("{:?}", info.backend)),
        info.vendor,
        info.device,
        sanitize(&info.driver),
    );
    let file = format!("{key}.pipeline_cache");
    match std::env::var_os("NEMOTRON_PIPELINE_CACHE") {
        Some(v) => {
            let s = v.to_string_lossy().to_string();
            let t = s.trim();
            if t.eq_ignore_ascii_case("off") || t == "0" {
                return None;
            }
            let p = PathBuf::from(t);
            if p.is_dir() || t.ends_with('/') || t.ends_with('\\') {
                Some(p.join(file))
            } else {
                Some(p)
            }
        }
        None => Some(
            default_cache_dir()
                .join("nemotron3-diarization-wgpu")
                .join(file),
        ),
    }
}

/// OS cache directory. Never the current working directory: a cache file inside the
/// repository is exactly the stray artefact `.gitignore` should not have to know about.
fn default_cache_dir() -> PathBuf {
    #[cfg(windows)]
    {
        if let Some(v) = std::env::var_os("LOCALAPPDATA") {
            if !v.is_empty() {
                return PathBuf::from(v);
            }
        }
    }
    if let Some(v) = std::env::var_os("XDG_CACHE_HOME") {
        if !v.is_empty() {
            return PathBuf::from(v);
        }
    }
    if let Some(v) = std::env::var_os("HOME") {
        if !v.is_empty() {
            return PathBuf::from(v).join(".cache");
        }
    }
    std::env::temp_dir()
}

fn sanitize(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        if c.is_ascii_alphanumeric() || c == '-' || c == '.' {
            out.push(c.to_ascii_lowercase());
        } else if !out.ends_with('_') {
            out.push('_');
        }
    }
    out.trim_matches('_').to_string()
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
        Self {
            slots,
            bytes,
            next: 0,
        }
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
        assert!(
            bytes <= self.bytes,
            "upload {bytes} > staging {}",
            self.bytes
        );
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selector_parses_every_documented_form() {
        assert_eq!(DeviceSelector::parse("auto").unwrap(), DeviceSelector::Auto);
        assert_eq!(
            DeviceSelector::parse("  AUTO ").unwrap(),
            DeviceSelector::Auto
        );
        assert_eq!(DeviceSelector::parse("gpu").unwrap(), DeviceSelector::Gpu);
        assert_eq!(DeviceSelector::parse("Cpu").unwrap(), DeviceSelector::Cpu);
        assert_eq!(
            DeviceSelector::parse("vulkan").unwrap(),
            DeviceSelector::Vulkan(None)
        );
        assert_eq!(
            DeviceSelector::parse("vulkan:3").unwrap(),
            DeviceSelector::Vulkan(Some(3))
        );
        assert_eq!(
            DeviceSelector::parse("Metal").unwrap(),
            DeviceSelector::Metal(None)
        );
        assert_eq!(
            DeviceSelector::parse("metal:0").unwrap(),
            DeviceSelector::Metal(Some(0))
        );
        assert_eq!(
            DeviceSelector::parse("dx12:1").unwrap(),
            DeviceSelector::Dx12(Some(1))
        );
        assert_eq!(
            DeviceSelector::parse("gl").unwrap(),
            DeviceSelector::Gl(None)
        );
        assert_eq!(
            DeviceSelector::parse("#2").unwrap(),
            DeviceSelector::Index(2)
        );
        assert_eq!(
            DeviceSelector::parse("NVIDIA GeForce").unwrap(),
            DeviceSelector::Name("NVIDIA GeForce".into())
        );
    }

    #[test]
    fn selector_rejects_bad_specs() {
        assert!(DeviceSelector::parse("").is_err());
        assert!(DeviceSelector::parse("   ").is_err());
        assert!(DeviceSelector::parse("#abc").is_err());
        assert!(DeviceSelector::parse("vulkan:xyz").is_err());
        assert!(DeviceSelector::parse("dx12:").is_err());
    }

    #[test]
    fn api_rank_puts_the_native_backend_first() {
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        {
            assert_eq!(api_rank(wgpu::Backend::Metal), 0);
            assert_eq!(api_rank(wgpu::Backend::Vulkan), 1);
        }
        #[cfg(not(any(target_os = "macos", target_os = "ios")))]
        {
            assert_eq!(api_rank(wgpu::Backend::Vulkan), 0);
            assert_eq!(api_rank(wgpu::Backend::Metal), 1);
        }
        assert_eq!(api_rank(wgpu::Backend::Dx12), 2);
        assert_eq!(api_rank(wgpu::Backend::Gl), 3);
        assert_eq!(api_rank(wgpu::Backend::BrowserWebGpu), 4);
        for b in [
            wgpu::Backend::Vulkan,
            wgpu::Backend::Metal,
            wgpu::Backend::Dx12,
            wgpu::Backend::Gl,
        ] {
            assert!(api_rank(b) <= 3);
        }
    }

    #[test]
    fn device_class_rank_orders_by_speed() {
        assert_eq!(device_class_rank(wgpu::DeviceType::DiscreteGpu), 0);
        assert_eq!(device_class_rank(wgpu::DeviceType::IntegratedGpu), 1);
        assert_eq!(device_class_rank(wgpu::DeviceType::VirtualGpu), 2);
        assert_eq!(device_class_rank(wgpu::DeviceType::Cpu), 3);
        assert_eq!(device_class_rank(wgpu::DeviceType::Other), 4);
    }

    // -----------------------------------------------------------------------
    // Backend probing plan
    //
    // Which backends get a `wgpu::Instance` is pure policy, and the policy is what
    // keeps an unused OpenGL instance (and its vendor ICD) from being loaded and
    // pinned for the life of the process. Nothing below touches a GPU.
    // -----------------------------------------------------------------------

    /// The plan as `[backends per tier]`, for readable assertions.
    fn tiers(plan: &[BackendTier]) -> Vec<Vec<wgpu::Backend>> {
        plan.iter().map(|tier| tier.backends.clone()).collect()
    }

    #[test]
    fn explicit_api_plans_init_that_backend_alone() {
        for (spec, backend) in [
            ("vulkan", wgpu::Backend::Vulkan),
            ("vulkan:1", wgpu::Backend::Vulkan),
            ("metal", wgpu::Backend::Metal),
            ("Metal:0", wgpu::Backend::Metal),
            ("dx12", wgpu::Backend::Dx12),
            ("dx12:2", wgpu::Backend::Dx12),
            ("gl", wgpu::Backend::Gl),
            ("gl:0", wgpu::Backend::Gl),
        ] {
            let selector = DeviceSelector::parse(spec).unwrap();
            let plan = backend_plan(Some(&selector));
            assert_eq!(tiers(&plan), vec![vec![backend]], "{spec}: {plan:?}");
        }
    }

    #[test]
    fn unpinned_selectors_share_the_native_first_plan() {
        let mut expected = vec![primary_backends().to_vec()];
        if !compat_backends().is_empty() {
            expected.push(compat_backends().to_vec());
        }
        expected.push(fallback_backends().to_vec());
        assert!(!expected.is_empty(), "an unpinned plan probes something");

        // `None` is the `--list-devices` walk; the rest are the unpinned spellings.
        assert_eq!(tiers(&backend_plan(None)), expected, "--list-devices");
        for spec in ["auto", "gpu", "cpu", "#2", "NVIDIA GeForce"] {
            let selector = DeviceSelector::parse(spec).unwrap();
            assert_eq!(tiers(&backend_plan(Some(&selector))), expected, "{spec}");
        }
    }

    #[test]
    fn native_tier_is_os_ordered_and_excludes_gl() {
        let expected: &[wgpu::Backend] = if APPLE {
            &[wgpu::Backend::Metal, wgpu::Backend::Vulkan]
        } else {
            &[wgpu::Backend::Vulkan, wgpu::Backend::Metal]
        };
        assert_eq!(primary_backends(), expected);
        assert!(!primary_backends().contains(&wgpu::Backend::Gl));
        // Tier order has to agree with the `--device` ranking, or the adapter `auto`
        // picks would not be the one `#0` names.
        let ranks: Vec<u8> = primary_backends().iter().copied().map(api_rank).collect();
        assert!(ranks.windows(2).all(|pair| pair[0] <= pair[1]), "{ranks:?}");
        assert!(api_rank(primary_backends()[0]) < api_rank(wgpu::Backend::Gl));
    }

    #[test]
    fn compat_tier_is_dx12_on_windows_and_empty_elsewhere() {
        if cfg!(target_os = "windows") {
            assert_eq!(compat_backends(), &[wgpu::Backend::Dx12]);
        } else {
            assert!(compat_backends().is_empty(), "only Windows lists DX12 here");
            let dx12_probed = backend_plan(None)
                .iter()
                .any(|tier| tier.backends.contains(&wgpu::Backend::Dx12));
            assert!(!dx12_probed);
        }
    }

    #[test]
    fn gl_is_the_last_tier_and_probed_once() {
        assert_eq!(fallback_backends(), &[wgpu::Backend::Gl]);
        let plan = backend_plan(None);
        let last = plan.last().expect("an unpinned plan is never empty");
        assert_eq!(last.backends, fallback_backends().to_vec());
        let before_last: Vec<wgpu::Backend> = plan[..plan.len() - 1]
            .iter()
            .flat_map(|tier| tier.backends.iter().copied())
            .collect();
        assert!(!before_last.contains(&wgpu::Backend::Gl), "{before_last:?}");
    }

    #[test]
    fn every_tier_is_ranked_and_no_backend_repeats() {
        let mut plans = vec![backend_plan(None)];
        for spec in [
            "auto",
            "gpu",
            "cpu",
            "#2",
            "NVIDIA GeForce",
            "vulkan",
            "metal",
            "dx12",
            "gl",
        ] {
            plans.push(backend_plan(Some(&DeviceSelector::parse(spec).unwrap())));
        }
        for plan in &plans {
            assert!(
                !plan.is_empty(),
                "every selector plans at least one backend"
            );
            // The order the backends are probed in is the order `--device` ranks
            // them, so the first adapter found is the highest-ranked one.
            let ranks: Vec<u8> = plan_backends(plan).map(api_rank).collect();
            assert!(
                ranks.windows(2).all(|pair| pair[0] <= pair[1]),
                "tier order disagrees with api_rank: {ranks:?}"
            );
            let mut seen: Vec<wgpu::Backend> = Vec::new();
            for tier in plan {
                assert!(!tier.backends.is_empty(), "an empty tier probes nothing");
                for backend in &tier.backends {
                    assert!(
                        !seen.contains(backend),
                        "{backend:?} probed twice: {plan:?}"
                    );
                    seen.push(*backend);
                }
            }
        }
    }

    #[test]
    fn only_a_real_gpu_ends_a_gpu_walk() {
        for gpu in [
            wgpu::DeviceType::DiscreteGpu,
            wgpu::DeviceType::IntegratedGpu,
            wgpu::DeviceType::VirtualGpu,
        ] {
            assert!(is_gpu(gpu), "{gpu:?} is a GPU");
        }
        for other in [wgpu::DeviceType::Cpu, wgpu::DeviceType::Other] {
            assert!(!is_gpu(other), "{other:?} must not stop the walk");
        }
    }

    #[test]
    fn subgroup_mode_classification() {
        assert_eq!(classify_subgroup_mode(false, 32, 32), SubgroupMode::None);
        assert_eq!(classify_subgroup_mode(true, 32, 32), SubgroupMode::Warp32);
        assert_eq!(classify_subgroup_mode(true, 64, 64), SubgroupMode::Warp64);
        assert_eq!(classify_subgroup_mode(true, 8, 128), SubgroupMode::Generic);
        assert_eq!(classify_subgroup_mode(true, 4, 4), SubgroupMode::None);
    }

    #[test]
    fn effective_binding_is_the_minimum() {
        assert_eq!(effective_max_binding_for(1 << 30, 1 << 28), 1 << 28);
        assert_eq!(effective_max_binding_for(1 << 20, 1 << 28), 1 << 20);
    }

    #[test]
    fn assemble_wgsl_hoists_enables_and_drops_subgroups() {
        let out = Gpu::assemble_wgsl(
            "",
            "// header\nenable f16;\nenable subgroups;\nstruct S { x: f32 }\n",
        );
        assert!(
            out.find("enable f16;") < out.find("struct S"),
            "the enable must precede the declaration: {out}"
        );
        assert!(!out.contains("enable subgroups;"), "naga rejects it: {out}");
        assert_eq!(out.matches("enable f16;").count(), 1);

        // A prelude lands at the top, and a directive it already carries is not
        // duplicated; `enable subgroups;` is dropped even if passed in the prelude.
        let out = Gpu::assemble_wgsl(
            "enable f16;\nenable subgroups;\n",
            "enable f16;\nfn f() {}\n",
        );
        assert_eq!(out.matches("enable f16;").count(), 1);
        assert!(!out.contains("enable subgroups;"));
        assert!(out.find("enable f16;") < out.find("fn f"));
    }
}
