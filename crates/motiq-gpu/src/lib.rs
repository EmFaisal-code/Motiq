pub mod warper;

pub use warper::GpuWarper;

use serde::{Deserialize, Serialize};
use wgpu::{Backends, DeviceType, Instance, InstanceDescriptor};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpuAdapterInfo {
    pub name: String,
    pub vendor_id: u32,
    pub vendor_name: String,
    pub device_id: u32,
    pub device_type: String,
    pub backend: String,
    pub driver: String,
    pub driver_info: String,
    pub max_texture_dimension_2d: u32,
    pub max_buffer_size_mb: u64,
}

fn vendor_id_to_name(vendor_id: u32) -> &'static str {
    match vendor_id {
        0x1002 => "AMD",
        0x10DE => "NVIDIA",
        0x8086 => "Intel",
        0x1414 => "Microsoft Basic Render",
        0x106B => "Apple",
        _ => "Other",
    }
}

fn device_type_label(dt: DeviceType) -> &'static str {
    match dt {
        DeviceType::DiscreteGpu => "Discrete GPU",
        DeviceType::IntegratedGpu => "Integrated GPU",
        DeviceType::VirtualGpu => "Virtual GPU",
        DeviceType::Cpu => "Software / CPU",
        DeviceType::Other => "Other",
    }
}

/// Enumerates DX12 and Vulkan GPU adapters available to wgpu for GPU pre/post-processing shaders.
pub fn probe_gpu_adapters() -> Vec<GpuAdapterInfo> {
    let mut desc = InstanceDescriptor::new_without_display_handle();
    desc.backends = Backends::DX12 | Backends::VULKAN;
    let instance = Instance::new(desc);

    let adapters = pollster::block_on(instance.enumerate_adapters(Backends::DX12 | Backends::VULKAN));
    adapters
        .into_iter()
        .map(|adapter| {
            let info = adapter.get_info();
            let limits = adapter.limits();
            GpuAdapterInfo {
                name: info.name,
                vendor_id: info.vendor,
                vendor_name: vendor_id_to_name(info.vendor).to_string(),
                device_id: info.device,
                device_type: device_type_label(info.device_type).to_string(),
                backend: format!("{:?}", info.backend),
                driver: info.driver,
                driver_info: info.driver_info,
                max_texture_dimension_2d: limits.max_texture_dimension_2d,
                max_buffer_size_mb: limits.max_buffer_size / (1024 * 1024),
            }
        })
        .collect()
}

pub fn primary_gpu_vendor(adapters: &[GpuAdapterInfo]) -> Option<String> {
    adapters
        .iter()
        .find(|a| a.device_type == "Discrete GPU")
        .or_else(|| adapters.iter().find(|a| a.device_type == "Integrated GPU"))
        .map(|a| format!("{} ({})", a.name, a.vendor_name))
}
