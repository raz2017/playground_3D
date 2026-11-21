use ash::{
    Device, Entry, Instance,
    ext::debug_utils,
    khr::{surface, swapchain},
    vk,
};
use sdl3::video::Window;
use std::{
    error::Error,
    ffi::{CStr, CString, c_void},
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};
use vk_mem::Alloc;
mod scene_gpu;
use crate::{camera::Camera, resources::Scene};
use scene_gpu::SceneGpu;

pub type Result<T> = std::result::Result<T, Box<dyn Error>>;
const API_VERSION: u32 = vk::API_VERSION_1_3;
const FRAMES_IN_FLIGHT: usize = 2;
const DEPTH_FORMAT: vk::Format = vk::Format::D32_SFLOAT;
static VALIDATION_ERRORS: AtomicUsize = AtomicUsize::new(0);

pub fn validation_errors() -> usize {
    VALIDATION_ERRORS.load(Ordering::Relaxed)
}

unsafe extern "system" fn debug_callback(
    severity: vk::DebugUtilsMessageSeverityFlagsEXT,
    _types: vk::DebugUtilsMessageTypeFlagsEXT,
    data: *const vk::DebugUtilsMessengerCallbackDataEXT<'_>,
    _user: *mut c_void,
) -> vk::Bool32 {
    if severity.contains(vk::DebugUtilsMessageSeverityFlagsEXT::ERROR) {
        VALIDATION_ERRORS.fetch_add(1, Ordering::Relaxed);
    }
    if !data.is_null() {
        let message = unsafe { (*data).p_message };
        if !message.is_null() {
            eprintln!(
                "Vulkan {severity:?}: {}",
                unsafe { CStr::from_ptr(message) }.to_string_lossy()
            );
        }
    }
    vk::FALSE
}

fn debug_info() -> vk::DebugUtilsMessengerCreateInfoEXT<'static> {
    vk::DebugUtilsMessengerCreateInfoEXT::default()
        .message_severity(
            vk::DebugUtilsMessageSeverityFlagsEXT::WARNING
                | vk::DebugUtilsMessageSeverityFlagsEXT::ERROR,
        )
        .message_type(
            vk::DebugUtilsMessageTypeFlagsEXT::GENERAL
                | vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION
                | vk::DebugUtilsMessageTypeFlagsEXT::PERFORMANCE,
        )
        .pfn_user_callback(Some(debug_callback))
}

struct Context {
    _entry: Entry,
    instance: Instance,
    debug: Option<debug_utils::Instance>,
    messenger: vk::DebugUtilsMessengerEXT,
    surface_api: surface::Instance,
    surface: vk::SurfaceKHR,
    physical: vk::PhysicalDevice,
    device: Option<Device>,
    queue_family: u32,
    queue: vk::Queue,
    allocator: Option<Arc<vk_mem::Allocator>>,
}

impl Context {
    fn new(window: &Window, validation: bool) -> Result<Self> {
        VALIDATION_ERRORS.store(0, Ordering::Relaxed);
        let (entry, instance) = Self::create_vulkan_instance(window, validation)?;
        let surface_api = surface::Instance::new(&entry, &instance);
        let mut context = Self {
            _entry: entry,
            instance,
            surface_api,
            debug: None,
            messenger: vk::DebugUtilsMessengerEXT::null(),
            surface: vk::SurfaceKHR::null(),
            physical: vk::PhysicalDevice::null(),
            device: None,
            queue_family: 0,
            queue: vk::Queue::null(),
            allocator: None,
        };
        unsafe {
            if validation {
                let debug = debug_utils::Instance::new(&context._entry, &context.instance);
                context.messenger = debug.create_debug_utils_messenger(&debug_info(), None)?;
                context.debug = Some(debug);
            }
        }
        context.create_surface(window)?;
        (context.physical, context.queue_family) = context.find_physical_device()?;
        println!("Vulkan 1.3; validation: {validation}");
        context.create_device()?;
        context.initialize_vma()?;
        Ok(context)
    }

    fn create_vulkan_instance(window: &Window, validation: bool) -> Result<(Entry, Instance)> {
        unsafe {
            let entry = Entry::load()?;
            if entry
                .try_enumerate_instance_version()?
                .unwrap_or(vk::API_VERSION_1_0)
                < API_VERSION
            {
                return Err("Vulkan 1.3 or newer is required".into());
            }
            let mut extensions: Vec<CString> = window
                .vulkan_instance_extensions()?
                .into_iter()
                .map(CString::new)
                .collect::<std::result::Result<_, _>>()?;
            let layers = [c"VK_LAYER_KHRONOS_validation".as_ptr()];
            if validation {
                let available = entry.enumerate_instance_layer_properties()?;
                if !available.iter().any(|layer| {
                    CStr::from_ptr(layer.layer_name.as_ptr()) == c"VK_LAYER_KHRONOS_validation"
                }) {
                    return Err(
                        "Validation layer missing. Install the Vulkan SDK or use --no-validation."
                            .into(),
                    );
                }
                extensions.push(debug_utils::NAME.to_owned());
                extensions.push(ash::ext::validation_features::NAME.to_owned());
            }
            let extension_names: Vec<_> = extensions.iter().map(|name| name.as_ptr()).collect();
            let app_info = vk::ApplicationInfo::default()
                .application_name(c"Modern Vulkan - Rust")
                .api_version(API_VERSION);
            let enabled = [vk::ValidationFeatureEnableEXT::SYNCHRONIZATION_VALIDATION];
            let mut validation_info =
                vk::ValidationFeaturesEXT::default().enabled_validation_features(&enabled);
            let mut debug_create = debug_info();
            let mut create = vk::InstanceCreateInfo::default()
                .application_info(&app_info)
                .enabled_extension_names(&extension_names);
            if validation {
                create = create
                    .enabled_layer_names(&layers)
                    .push_next(&mut debug_create)
                    .push_next(&mut validation_info);
            }
            let instance = entry.create_instance(&create, None)?;
            Ok((entry, instance))
        }
    }

    fn create_surface(&mut self, window: &Window) -> Result<()> {
        self.surface = unsafe { window.vulkan_create_surface(self.instance.handle())? };
        Ok(())
    }

    fn find_physical_device(&self) -> Result<(vk::PhysicalDevice, u32)> {
        unsafe {
            let mut candidates = Vec::new();
            for physical in self.instance.enumerate_physical_devices()? {
                let props = self.instance.get_physical_device_properties(physical);
                if props.api_version < API_VERSION {
                    continue;
                }
                let device_exts = self
                    .instance
                    .enumerate_device_extension_properties(physical)?;
                if !device_exts
                    .iter()
                    .any(|ext| CStr::from_ptr(ext.extension_name.as_ptr()) == swapchain::NAME)
                {
                    continue;
                }
                let mut features12 = vk::PhysicalDeviceVulkan12Features::default();
                let mut features13 = vk::PhysicalDeviceVulkan13Features::default();
                let mut features = vk::PhysicalDeviceFeatures2::default()
                    .push_next(&mut features12)
                    .push_next(&mut features13);
                self.instance
                    .get_physical_device_features2(physical, &mut features);
                let core_features = features.features;
                if features12.timeline_semaphore == vk::FALSE
                    || features12.buffer_device_address == vk::FALSE
                    || features12.scalar_block_layout == vk::FALSE
                    || features12.runtime_descriptor_array == vk::FALSE
                    || features12.shader_sampled_image_array_non_uniform_indexing == vk::FALSE
                    || features12.descriptor_binding_sampled_image_update_after_bind == vk::FALSE
                    || features12.descriptor_binding_partially_bound == vk::FALSE
                    || core_features.shader_int64 == vk::FALSE
                    || core_features.multi_draw_indirect == vk::FALSE
                    || core_features.draw_indirect_first_instance == vk::FALSE
                    || features13.dynamic_rendering == vk::FALSE
                    || features13.synchronization2 == vk::FALSE
                {
                    continue;
                }
                let depth_props = self
                    .instance
                    .get_physical_device_format_properties(physical, DEPTH_FORMAT);
                if !depth_props
                    .optimal_tiling_features
                    .contains(vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT)
                {
                    continue;
                }
                if self
                    .surface_api
                    .get_physical_device_surface_formats(physical, self.surface)?
                    .is_empty()
                    || self
                        .surface_api
                        .get_physical_device_surface_present_modes(physical, self.surface)?
                        .is_empty()
                {
                    continue;
                }
                for (index, family) in self
                    .instance
                    .get_physical_device_queue_family_properties(physical)
                    .iter()
                    .enumerate()
                {
                    if family.queue_flags.contains(vk::QueueFlags::GRAPHICS)
                        && self.surface_api.get_physical_device_surface_support(
                            physical,
                            index as u32,
                            self.surface,
                        )?
                    {
                        candidates.push((
                            props.device_type == vk::PhysicalDeviceType::DISCRETE_GPU,
                            physical,
                            index as u32,
                        ));
                        break;
                    }
                }
            }
            candidates.sort_by_key(|candidate| candidate.0);
            let (_, physical, queue_family) = candidates.pop().ok_or("No suitable GPU supports: Vulkan 1.3, dynamic rendering, synchronization2, timeline semaphores, buffer device addresses, scalar layout, texture descriptor indexing, shaderInt64, multiDrawIndirect, drawIndirectFirstInstance, and presentation")?;
            let props = self.instance.get_physical_device_properties(physical);
            println!(
                "GPU: {}",
                CStr::from_ptr(props.device_name.as_ptr()).to_string_lossy()
            );
            Ok((physical, queue_family))
        }
    }

    fn create_device(&mut self) -> Result<()> {
        unsafe {
            let priorities = [1.0];
            let queues = [vk::DeviceQueueCreateInfo::default()
                .queue_family_index(self.queue_family)
                .queue_priorities(&priorities)];
            let device_extensions = [swapchain::NAME.as_ptr()];
            let mut features12 = vk::PhysicalDeviceVulkan12Features::default()
                .timeline_semaphore(true)
                .buffer_device_address(true)
                .scalar_block_layout(true)
                .runtime_descriptor_array(true)
                .shader_sampled_image_array_non_uniform_indexing(true)
                .descriptor_binding_sampled_image_update_after_bind(true)
                .descriptor_binding_partially_bound(true);
            let features = vk::PhysicalDeviceFeatures::default()
                .shader_int64(true)
                .multi_draw_indirect(true)
                .draw_indirect_first_instance(true);
            let mut features13 = vk::PhysicalDeviceVulkan13Features::default()
                .dynamic_rendering(true)
                .synchronization2(true);
            let create = vk::DeviceCreateInfo::default()
                .enabled_features(&features)
                .queue_create_infos(&queues)
                .enabled_extension_names(&device_extensions)
                .push_next(&mut features12)
                .push_next(&mut features13);
            self.device = Some(self.instance.create_device(self.physical, &create, None)?);
            self.queue = self.device().get_device_queue(self.queue_family, 0);
            Ok(())
        }
    }

    fn initialize_vma(&mut self) -> Result<()> {
        unsafe {
            let mut allocator_info =
                vk_mem::AllocatorCreateInfo::new(&self.instance, self.device(), self.physical);
            allocator_info.vulkan_api_version = API_VERSION;
            allocator_info.flags = vk_mem::AllocatorCreateFlags::BUFFER_DEVICE_ADDRESS;
            self.allocator = Some(Arc::new(vk_mem::Allocator::new(allocator_info)?));
            Ok(())
        }
    }
    fn device(&self) -> &Device {
        self.device.as_ref().expect("device initialized")
    }
    fn allocator(&self) -> &Arc<vk_mem::Allocator> {
        self.allocator.as_ref().expect("allocator initialized")
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        unsafe {
            self.allocator.take();
            if let Some(device) = self.device.take() {
                device.destroy_device(None);
            }
            if self.surface != vk::SurfaceKHR::null() {
                self.surface_api.destroy_surface(self.surface, None);
            }
            if let Some(debug) = &self.debug {
                debug.destroy_debug_utils_messenger(self.messenger, None);
            }
            self.instance.destroy_instance(None);
        }
    }
}

#[derive(Default)]
struct Frame {
    pool: vk::CommandPool,
    command: vk::CommandBuffer,
    acquired: vk::Semaphore,
    completed_value: u64,
}

struct DepthImage {
    image: vk::Image,
    allocation: vk_mem::Allocation,
    view: vk::ImageView,
}

struct SwapchainResources {
    device: Device,
    allocator: Arc<vk_mem::Allocator>,
    api: swapchain::Device,
    handle: vk::SwapchainKHR,
    extent: vk::Extent2D,
    format: vk::Format,
    images: Vec<vk::Image>,
    views: Vec<vk::ImageView>,
    presented: Vec<vk::Semaphore>,
    depths: Vec<DepthImage>,
}

fn image_range(aspect: vk::ImageAspectFlags) -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange::default()
        .aspect_mask(aspect)
        .level_count(1)
        .layer_count(1)
}

impl SwapchainResources {
    fn new(context: &Context, width: u32, height: u32) -> Result<Option<Self>> {
        unsafe {
            let caps = context
                .surface_api
                .get_physical_device_surface_capabilities(context.physical, context.surface)?;
            let extent = if caps.current_extent.width != u32::MAX {
                caps.current_extent
            } else {
                vk::Extent2D {
                    width: width.clamp(caps.min_image_extent.width, caps.max_image_extent.width),
                    height: height
                        .clamp(caps.min_image_extent.height, caps.max_image_extent.height),
                }
            };
            if extent.width == 0 || extent.height == 0 {
                return Ok(None);
            }
            if !caps
                .supported_usage_flags
                .contains(vk::ImageUsageFlags::COLOR_ATTACHMENT)
            {
                return Err("Surface does not support color attachments".into());
            }
            let formats = context
                .surface_api
                .get_physical_device_surface_formats(context.physical, context.surface)?;
            let preferred = vk::SurfaceFormatKHR {
                format: vk::Format::B8G8R8A8_SRGB,
                color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
            };
            let format = if formats.len() == 1 && formats[0].format == vk::Format::UNDEFINED {
                preferred
            } else {
                *formats
                    .iter()
                    .find(|format| **format == preferred)
                    .unwrap_or(&formats[0])
            };
            let mut count = caps.min_image_count.saturating_add(1);
            if caps.max_image_count != 0 {
                count = count.min(caps.max_image_count);
            }
            let alpha = [
                vk::CompositeAlphaFlagsKHR::OPAQUE,
                vk::CompositeAlphaFlagsKHR::PRE_MULTIPLIED,
                vk::CompositeAlphaFlagsKHR::POST_MULTIPLIED,
                vk::CompositeAlphaFlagsKHR::INHERIT,
            ]
            .into_iter()
            .find(|alpha| caps.supported_composite_alpha.contains(*alpha))
            .ok_or("No supported composite alpha mode")?;
            let api = swapchain::Device::new(&context.instance, context.device());
            let create = vk::SwapchainCreateInfoKHR::default()
                .surface(context.surface)
                .min_image_count(count)
                .image_format(format.format)
                .image_color_space(format.color_space)
                .image_extent(extent)
                .image_array_layers(1)
                .image_usage(vk::ImageUsageFlags::COLOR_ATTACHMENT)
                .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
                .pre_transform(caps.current_transform)
                .composite_alpha(alpha)
                .present_mode(vk::PresentModeKHR::FIFO)
                .clipped(true);
            let handle = api.create_swapchain(&create, None)?;
            let mut resources = Self {
                device: context.device().clone(),
                allocator: Arc::clone(context.allocator()),
                api,
                handle,
                extent,
                format: format.format,
                images: Vec::new(),
                views: Vec::new(),
                presented: Vec::new(),
                depths: Vec::new(),
            };
            resources.images = resources.api.get_swapchain_images(handle)?;
            for image in &resources.images {
                let create = vk::ImageViewCreateInfo::default()
                    .image(*image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(format.format)
                    .subresource_range(image_range(vk::ImageAspectFlags::COLOR));
                resources
                    .views
                    .push(resources.device.create_image_view(&create, None)?);
                resources.presented.push(
                    resources
                        .device
                        .create_semaphore(&vk::SemaphoreCreateInfo::default(), None)?,
                );
            }
            for _ in 0..FRAMES_IN_FLIGHT {
                let image_info = vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(DEPTH_FORMAT)
                    .extent(vk::Extent3D {
                        width: extent.width,
                        height: extent.height,
                        depth: 1,
                    })
                    .mip_levels(1)
                    .array_layers(1)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE)
                    .initial_layout(vk::ImageLayout::UNDEFINED);
                let alloc_info = vk_mem::AllocationCreateInfo {
                    usage: vk_mem::MemoryUsage::Auto,
                    flags: vk_mem::AllocationCreateFlags::DEDICATED_MEMORY,
                    ..Default::default()
                };
                let (image, allocation) =
                    resources.allocator.create_image(&image_info, &alloc_info)?;
                resources.depths.push(DepthImage {
                    image,
                    allocation,
                    view: vk::ImageView::null(),
                });
                let view = vk::ImageViewCreateInfo::default()
                    .image(image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(DEPTH_FORMAT)
                    .subresource_range(image_range(vk::ImageAspectFlags::DEPTH));
                resources.depths.last_mut().unwrap().view =
                    resources.device.create_image_view(&view, None)?;
            }
            Ok(Some(resources))
        }
    }
}

impl Drop for SwapchainResources {
    fn drop(&mut self) {
        unsafe {
            for depth in &mut self.depths {
                if depth.view != vk::ImageView::null() {
                    self.device.destroy_image_view(depth.view, None);
                }
                self.allocator
                    .destroy_image(depth.image, &mut depth.allocation);
            }
            for semaphore in &self.presented {
                self.device.destroy_semaphore(*semaphore, None);
            }
            for view in &self.views {
                self.device.destroy_image_view(*view, None);
            }
            self.api.destroy_swapchain(self.handle, None);
        }
    }
}

pub struct Renderer {
    context: Context,
    scene: Option<SceneGpu>,
    swapchain: Option<SwapchainResources>,
    frames: Vec<Frame>,
    timeline: vk::Semaphore,
    pipeline_layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    pipeline_format: vk::Format,
    submitted: u64,
    resize: bool,
    recreations: u64,
}

impl Renderer {
    pub fn new(window: &Window, validation: bool, scene: Scene) -> Result<Self> {
        let context = Context::new(window, validation)?;
        let mut renderer = Self {
            context,
            scene: None,
            swapchain: None,
            frames: Vec::new(),
            timeline: vk::Semaphore::null(),
            pipeline_layout: vk::PipelineLayout::null(),
            pipeline: vk::Pipeline::null(),
            pipeline_format: vk::Format::UNDEFINED,
            submitted: 0,
            resize: true,
            recreations: 0,
        };
        renderer.scene = Some(SceneGpu::new(&renderer.context, scene)?);
        renderer.create_sync_resources()?;
        renderer.create_pipeline_layout()?;
        renderer.create_command_buffers()?;
        let (width, height) = window.size_in_pixels();
        if width != 0 && height != 0 {
            renderer.recreate_swapchain(width, height)?;
        }
        Ok(renderer)
    }
    fn create_sync_resources(&mut self) -> Result<()> {
        unsafe {
            let device = self.context.device();
            let mut kind = vk::SemaphoreTypeCreateInfo::default()
                .semaphore_type(vk::SemaphoreType::TIMELINE)
                .initial_value(0);
            self.timeline = device.create_semaphore(
                &vk::SemaphoreCreateInfo::default().push_next(&mut kind),
                None,
            )?;
        }
        Ok(())
    }

    fn create_pipeline_layout(&mut self) -> Result<()> {
        unsafe {
            let device = self.context.device();
            let layouts = [self.scene.as_ref().unwrap().layout];
            let constants = [vk::PushConstantRange::default()
                .stage_flags(vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT)
                .size(56)];
            self.pipeline_layout = device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&layouts)
                    .push_constant_ranges(&constants),
                None,
            )?;
        }
        Ok(())
    }

    fn create_command_buffers(&mut self) -> Result<()> {
        unsafe {
            let device = self.context.device();
            for _ in 0..FRAMES_IN_FLIGHT {
                self.frames.push(Frame::default());
                let frame = self.frames.last_mut().unwrap();
                frame.acquired =
                    device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None)?;
                frame.pool = device.create_command_pool(
                    &vk::CommandPoolCreateInfo::default()
                        .queue_family_index(self.context.queue_family),
                    None,
                )?;
                frame.command = device.allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(frame.pool)
                        .level(vk::CommandBufferLevel::PRIMARY)
                        .command_buffer_count(1),
                )?[0];
            }
        }
        Ok(())
    }

    pub fn request_resize(&mut self) {
        self.resize = true;
    }
    pub fn submitted_frames(&self) -> u64 {
        self.submitted
    }
    pub fn swapchain_creations(&self) -> u64 {
        self.recreations
    }

    fn recreate_swapchain(&mut self, width: u32, height: u32) -> Result<()> {
        unsafe {
            self.context.device().device_wait_idle()?;
        }
        self.swapchain.take();
        self.swapchain = SwapchainResources::new(&self.context, width, height)?;
        if let Some(swapchain) = &self.swapchain {
            let format = swapchain.format;
            let extent = swapchain.extent;
            if format != self.pipeline_format {
                let pipeline = self.create_graphics_pipeline(format)?;
                unsafe {
                    if self.pipeline != vk::Pipeline::null() {
                        self.context.device().destroy_pipeline(self.pipeline, None);
                    }
                }
                self.pipeline = pipeline;
                self.pipeline_format = format;
            }
            self.resize = false;
            self.recreations += 1;
            println!("Swapchain: {} x {}", extent.width, extent.height);
        }
        Ok(())
    }

    fn create_shader_module(
        &self,
        source: &str,
        name: &str,
        kind: shaderc::ShaderKind,
    ) -> Result<vk::ShaderModule> {
        let compiler = shaderc::Compiler::new()?;
        let mut options = shaderc::CompileOptions::new()?;
        options.set_target_env(
            shaderc::TargetEnv::Vulkan,
            shaderc::EnvVersion::Vulkan1_3 as u32,
        );
        options.set_target_spirv(shaderc::SpirvVersion::V1_6);
        options.set_optimization_level(shaderc::OptimizationLevel::Performance);
        let binary = compiler.compile_into_spirv(source, kind, name, "main", Some(&options))?;
        unsafe {
            Ok(self.context.device().create_shader_module(
                &vk::ShaderModuleCreateInfo::default().code(binary.as_binary()),
                None,
            )?)
        }
    }

    fn create_graphics_pipeline(&self, format: vk::Format) -> Result<vk::Pipeline> {
        self.create_pipeline_sources(
            format,
            include_str!("shaders/shader.vert"),
            include_str!("shaders/shader.frag"),
        )
    }

    fn create_shaders(
        &self,
        vertex_source: &str,
        fragment_source: &str,
    ) -> Result<(vk::ShaderModule, vk::ShaderModule)> {
        let vertex =
            self.create_shader_module(vertex_source, "shader.vert", shaderc::ShaderKind::Vertex)?;
        let fragment = match self.create_shader_module(
            fragment_source,
            "shader.frag",
            shaderc::ShaderKind::Fragment,
        ) {
            Ok(shader) => shader,
            Err(error) => {
                unsafe {
                    self.context.device().destroy_shader_module(vertex, None);
                }
                return Err(error);
            }
        };
        Ok((vertex, fragment))
    }

    fn create_pipeline_sources(
        &self,
        format: vk::Format,
        vertex_source: &str,
        fragment_source: &str,
    ) -> Result<vk::Pipeline> {
        let (vertex, fragment) = self.create_shaders(vertex_source, fragment_source)?;
        unsafe {
            let device = self.context.device();
            let stages = [
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::VERTEX)
                    .module(vertex)
                    .name(c"main"),
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::FRAGMENT)
                    .module(fragment)
                    .name(c"main"),
            ];
            let vertex_input = vk::PipelineVertexInputStateCreateInfo::default();
            let assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
                .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
            let viewport = vk::PipelineViewportStateCreateInfo::default()
                .viewport_count(1)
                .scissor_count(1);
            let raster = vk::PipelineRasterizationStateCreateInfo::default()
                .polygon_mode(vk::PolygonMode::FILL)
                .cull_mode(vk::CullModeFlags::BACK)
                .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
                .line_width(1.0);
            let samples = vk::PipelineMultisampleStateCreateInfo::default()
                .rasterization_samples(vk::SampleCountFlags::TYPE_1);
            let depth = vk::PipelineDepthStencilStateCreateInfo::default()
                .depth_test_enable(true)
                .depth_write_enable(true)
                .depth_compare_op(vk::CompareOp::LESS);
            let attachments = [vk::PipelineColorBlendAttachmentState::default()
                .blend_enable(false)
                .color_write_mask(vk::ColorComponentFlags::RGBA)];
            let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&attachments);
            let states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
            let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&states);
            let formats = [format];
            let mut rendering = vk::PipelineRenderingCreateInfo::default()
                .color_attachment_formats(&formats)
                .depth_attachment_format(DEPTH_FORMAT);
            let create = vk::GraphicsPipelineCreateInfo::default()
                .stages(&stages)
                .vertex_input_state(&vertex_input)
                .input_assembly_state(&assembly)
                .viewport_state(&viewport)
                .rasterization_state(&raster)
                .multisample_state(&samples)
                .depth_stencil_state(&depth)
                .color_blend_state(&blend)
                .dynamic_state(&dynamic)
                .layout(self.pipeline_layout)
                .push_next(&mut rendering);
            let result =
                device.create_graphics_pipelines(vk::PipelineCache::null(), &[create], None);
            device.destroy_shader_module(fragment, None);
            device.destroy_shader_module(vertex, None);
            match result {
                Ok(pipelines) => Ok(pipelines[0]),
                Err((partial, error)) => {
                    for pipeline in partial {
                        device.destroy_pipeline(pipeline, None);
                    }
                    Err(error.into())
                }
            }
        }
    }

    pub fn reload_shaders(&mut self) -> Result<()> {
        let (vertex, fragment) = crate::utils::read_shader_sources()?;
        let pipeline = self.create_pipeline_sources(self.pipeline_format, &vertex, &fragment)?;
        unsafe {
            if let Err(error) = self.context.device().device_wait_idle() {
                self.context.device().destroy_pipeline(pipeline, None);
                return Err(error.into());
            }
            self.context.device().destroy_pipeline(self.pipeline, None);
        }
        self.pipeline = pipeline;
        Ok(())
    }

    pub fn toggle_flashlight(&mut self) {
        if let Some(scene) = &mut self.scene {
            scene.flashlight_on = !scene.flashlight_on;
        }
    }

    pub fn render(
        &mut self,
        width: u32,
        height: u32,
        diagnostics: Option<&str>,
        camera: &Camera,
    ) -> Result<()> {
        if width == 0 || height == 0 {
            return Ok(());
        }
        if self.resize {
            self.recreate_swapchain(width, height)?;
        }
        let Some(swap) = &self.swapchain else {
            return Ok(());
        };
        let frame_index = self.submitted as usize % FRAMES_IN_FLIGHT;
        let frame = &mut self.frames[frame_index];
        let device = self.context.device();
        unsafe {
            if frame.completed_value != 0 {
                let semaphores = [self.timeline];
                let values = [frame.completed_value];
                device.wait_semaphores(
                    &vk::SemaphoreWaitInfo::default()
                        .semaphores(&semaphores)
                        .values(&values),
                    u64::MAX,
                )?;
            }
            self.scene
                .as_mut()
                .unwrap()
                .prepare(frame_index, camera, swap.extent)?;
            let (image_index, suboptimal) = match swap.api.acquire_next_image(
                swap.handle,
                u64::MAX,
                frame.acquired,
                vk::Fence::null(),
            ) {
                Ok(acquired) => acquired,
                Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                    self.resize = true;
                    return Ok(());
                }
                Err(error) => return Err(error.into()),
            };
            self.resize |= suboptimal;
            device.reset_command_pool(frame.pool, vk::CommandPoolResetFlags::empty())?;
            let command = frame.command;
            device.begin_command_buffer(
                command,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
            let image = swap.images[image_index as usize];
            let depth = &swap.depths[frame_index];
            let depth_stages = vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS;
            let barriers = [
                vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                    .dst_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                    .dst_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
                    .old_layout(vk::ImageLayout::UNDEFINED)
                    .new_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .image(image)
                    .subresource_range(image_range(vk::ImageAspectFlags::COLOR)),
                vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(depth_stages)
                    .src_access_mask(vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE)
                    .dst_stage_mask(depth_stages)
                    .dst_access_mask(
                        vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ
                            | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE,
                    )
                    .old_layout(vk::ImageLayout::UNDEFINED)
                    .new_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .image(depth.image)
                    .subresource_range(image_range(vk::ImageAspectFlags::DEPTH)),
            ];
            device.cmd_pipeline_barrier2(
                command,
                &vk::DependencyInfo::default().image_memory_barriers(&barriers),
            );
            let color = [vk::RenderingAttachmentInfo::default()
                .image_view(swap.views[image_index as usize])
                .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::STORE)
                .clear_value(vk::ClearValue {
                    color: vk::ClearColorValue {
                        float32: [0.15, 0.15, 1.0, 1.0],
                    },
                })];
            let depth_attach = vk::RenderingAttachmentInfo::default()
                .image_view(depth.view)
                .image_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::DONT_CARE)
                .clear_value(vk::ClearValue {
                    depth_stencil: vk::ClearDepthStencilValue {
                        depth: 1.0,
                        stencil: 0,
                    },
                });
            let area = vk::Rect2D {
                offset: vk::Offset2D::default(),
                extent: swap.extent,
            };
            device.cmd_begin_rendering(
                command,
                &vk::RenderingInfo::default()
                    .render_area(area)
                    .layer_count(1)
                    .color_attachments(&color)
                    .depth_attachment(&depth_attach),
            );
            let viewport = vk::Viewport {
                x: 0.0,
                y: swap.extent.height as f32,
                width: swap.extent.width as f32,
                height: -(swap.extent.height as f32),
                min_depth: 0.0,
                max_depth: 1.0,
            };
            device.cmd_set_viewport(command, 0, &[viewport]);
            device.cmd_set_scissor(command, 0, &[area]);
            device.cmd_bind_pipeline(command, vk::PipelineBindPoint::GRAPHICS, self.pipeline);
            self.scene
                .as_ref()
                .unwrap()
                .draw(command, self.pipeline_layout, frame_index);
            if let Some(label) = diagnostics {
                crate::diagnostics::draw(device, command, swap.extent, label);
            }
            device.cmd_end_rendering(command);
            let present_barrier = [vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                .src_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::NONE)
                .old_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .new_layout(vk::ImageLayout::PRESENT_SRC_KHR)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(image)
                .subresource_range(image_range(vk::ImageAspectFlags::COLOR))];
            device.cmd_pipeline_barrier2(
                command,
                &vk::DependencyInfo::default().image_memory_barriers(&present_barrier),
            );
            device.end_command_buffer(command)?;
            let signal_value = self.submitted + 1;
            let wait = [vk::SemaphoreSubmitInfo::default()
                .semaphore(frame.acquired)
                .stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)];
            let signals = [
                vk::SemaphoreSubmitInfo::default()
                    .semaphore(swap.presented[image_index as usize])
                    .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS),
                vk::SemaphoreSubmitInfo::default()
                    .semaphore(self.timeline)
                    .value(signal_value)
                    .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS),
            ];
            let commands = [vk::CommandBufferSubmitInfo::default().command_buffer(command)];
            let submit = [vk::SubmitInfo2::default()
                .wait_semaphore_infos(&wait)
                .command_buffer_infos(&commands)
                .signal_semaphore_infos(&signals)];
            device.queue_submit2(self.context.queue, &submit, vk::Fence::null())?;
            frame.completed_value = signal_value;
            self.submitted += 1;
            let semaphores = [swap.presented[image_index as usize]];
            let handles = [swap.handle];
            let indices = [image_index];
            let present = vk::PresentInfoKHR::default()
                .wait_semaphores(&semaphores)
                .swapchains(&handles)
                .image_indices(&indices);
            match swap.api.queue_present(self.context.queue, &present) {
                Ok(suboptimal) => self.resize |= suboptimal,
                Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => self.resize = true,
                Err(error) => return Err(error.into()),
            }
        }
        Ok(())
    }
}

impl Drop for Renderer {
    fn drop(&mut self) {
        unsafe {
            let device = self.context.device();
            let _ = device.device_wait_idle();
            if self.pipeline != vk::Pipeline::null() {
                device.destroy_pipeline(self.pipeline, None);
            }
            if self.pipeline_layout != vk::PipelineLayout::null() {
                device.destroy_pipeline_layout(self.pipeline_layout, None);
            }
            self.swapchain.take();
            self.scene.take();
            for frame in &self.frames {
                if frame.pool != vk::CommandPool::null() {
                    device.destroy_command_pool(frame.pool, None);
                }
                if frame.acquired != vk::Semaphore::null() {
                    device.destroy_semaphore(frame.acquired, None);
                }
            }
            if self.timeline != vk::Semaphore::null() {
                device.destroy_semaphore(self.timeline, None);
            }
        }
    }
}
