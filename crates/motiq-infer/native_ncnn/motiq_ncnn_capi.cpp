// Motiq in-memory Vulkan FP16 RIFE C ABI bridge over Tencent ncnn (MIT License)
// Supports concurrent multi-queue Vulkan inference from Rust worker threads,
// both full-resolution GPU warping (flow_scale = 1.0) and flow-head extraction
// (flow_scale = 0.5 / 0.25) for razor-sharp full-resolution warping in Rust.

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

#include "gpu.h"
#include "mat.h"
#include "net.h"

#include "rife_ops.h"
#include "rife_postproc.comp.hex.h"
#include "rife_preproc.comp.hex.h"
#include "rife_v4_timestep.comp.hex.h"

#define MOTIQ_API extern "C" __declspec(dllexport)

DEFINE_LAYER_CREATOR(Warp)

namespace {

std::mutex g_vk_mutex;
bool g_vk_initialized = false;
std::atomic<int> g_live_contexts{0};

void ensure_vk_instance() {
    std::lock_guard<std::mutex> lock(g_vk_mutex);
    if (!g_vk_initialized) {
        ncnn::create_gpu_instance();
        g_vk_initialized = true;
    }
}

void write_err(char* err_buf, int err_len, const char* msg) {
    if (!err_buf || err_len <= 0) return;
    std::snprintf(err_buf, static_cast<size_t>(err_len), "%s", msg ? msg : "unknown error");
}

struct FlowBlobNames {
    std::string flow0;
    std::string flow1;
    std::string mask;
    bool valid = false;
};

FlowBlobNames parse_flow_blobs_from_param(const std::wstring& param_path) {
    FlowBlobNames out;
    FILE* fp = _wfopen(param_path.c_str(), L"rb");
    if (!fp) return out;

    std::vector<char> raw;
    char chunk[4096];
    while (size_t n = std::fread(chunk, 1, sizeof(chunk), fp)) {
        raw.insert(raw.end(), chunk, chunk + n);
    }
    std::fclose(fp);

    std::string content(raw.begin(), raw.end());
    std::istringstream iss(content);
    std::string line;

    std::vector<std::pair<std::string, std::string>> warps; // (img_blob, flow_blob)
    std::string last_sigmoid_top;

    while (std::getline(iss, line)) {
        if (line.empty()) continue;
        std::istringstream ls(line);
        std::string layer_type, layer_name;
        int bottom_count = 0, top_count = 0;
        if (!(ls >> layer_type >> layer_name >> bottom_count >> top_count)) continue;

        std::vector<std::string> bottoms(std::max(0, bottom_count));
        std::vector<std::string> tops(std::max(0, top_count));
        for (int i = 0; i < bottom_count; ++i) ls >> bottoms[i];
        for (int i = 0; i < top_count; ++i) ls >> tops[i];

        if (layer_type == "rife.Warp" && bottom_count >= 2) {
            warps.emplace_back(bottoms[0], bottoms[1]);
        } else if (layer_type == "Sigmoid" && top_count >= 1) {
            last_sigmoid_top = tops[0];
        }
    }

    if (warps.size() >= 2 && !last_sigmoid_top.empty()) {
        const auto& w_a = warps[warps.size() - 2];
        const auto& w_b = warps[warps.size() - 1];
        // Determine which warp warps in0 vs in1:
        // In v4.25/v4.26: in0_splitncnn_0 vs in1_splitncnn_0
        // In v4.6: blob "2" (from in0) vs blob "8" (from in1)
        if (w_a.first.find("in0") != std::string::npos || w_b.first.find("in1") != std::string::npos) {
            out.flow0 = w_a.second;
            out.flow1 = w_b.second;
        } else if (w_b.first.find("in0") != std::string::npos || w_a.first.find("in1") != std::string::npos) {
            out.flow0 = w_b.second;
            out.flow1 = w_a.second;
        } else {
            // In rife-v4.6, warp_6 warps blob 8 (in1) with 336, warp_7 warps blob 2 (in0) with 339
            out.flow1 = w_a.second;
            out.flow0 = w_b.second;
        }
        out.mask = last_sigmoid_top;
        out.valid = true;
    }

    return out;
}

static int normalize_and_copy_planar(
    const ncnn::Mat& raw,
    int expected_channels,
    int sw,
    int sh,
    float* dst,
    const ncnn::Option& cpu_opt
) {
    ncnn::Mat unpacked = raw;
    if (raw.elempack != 1) {
        ncnn::convert_packing(raw, unpacked, 1, cpu_opt);
    }
    ncnn::Mat fp32 = unpacked;
    if (unpacked.elemsize == 2) {
        ncnn::cast_float16_to_float32(unpacked, fp32, cpu_opt);
    }
    if (fp32.empty() || fp32.elemsize != sizeof(float) || fp32.elempack != 1 ||
        fp32.c < expected_channels || fp32.w < sw || fp32.h < sh) {
        return -2;
    }
    for (int c = 0; c < expected_channels; ++c) {
        const ncnn::Mat ch = fp32.channel(c);
        float* dst_ch = dst + static_cast<size_t>(c) * sw * sh;
        for (int y = 0; y < sh; ++y) {
            const float* src_row = ch.row(y);
            std::memcpy(
                dst_ch + static_cast<size_t>(y) * sw,
                src_row,
                static_cast<size_t>(sw) * sizeof(float)
            );
        }
    }
    return 0;
}

} // namespace

struct MotiqNcnnRife {
    ncnn::VulkanDevice* vkdev = nullptr;
    ncnn::Net flownet;
    ncnn::Pipeline* rife_preproc = nullptr;
    ncnn::Pipeline* rife_postproc = nullptr;
    ncnn::Pipeline* rife_v4_timestep = nullptr;
    int padding = 64;
    FlowBlobNames blobs;

    ~MotiqNcnnRife() {
        delete rife_preproc;
        delete rife_postproc;
        delete rife_v4_timestep;
        flownet.clear();
    }
};

MOTIQ_API void motiq_ncnn_shutdown() {
    std::lock_guard<std::mutex> lock(g_vk_mutex);
    if (g_vk_initialized && g_live_contexts.load() == 0) {
        ncnn::destroy_gpu_instance();
        g_vk_initialized = false;
    }
}

MOTIQ_API int motiq_ncnn_gpu_count() {
    ensure_vk_instance();
    return ncnn::get_gpu_count();
}

MOTIQ_API int motiq_ncnn_default_gpu() {
    ensure_vk_instance();
    if (ncnn::get_gpu_count() <= 0) return -1;
    return ncnn::get_default_gpu_index();
}

MOTIQ_API int motiq_ncnn_gpu_name(int gpuid, char* out_buf, int buf_len) {
    ensure_vk_instance();
    int count = ncnn::get_gpu_count();
    if (gpuid < 0 || gpuid >= count || !out_buf || buf_len <= 0) return -1;
    const char* name = ncnn::get_gpu_info(gpuid).device_name();
    std::snprintf(out_buf, static_cast<size_t>(buf_len), "%s", name ? name : "Vulkan GPU");
    return 0;
}

MOTIQ_API MotiqNcnnRife* motiq_ncnn_rife_create(
    const wchar_t* model_dir,
    int gpuid,
    int num_threads,
    int padding,
    int fp16_arith,
    char* err_buf,
    int err_len
) {
    if (!model_dir) {
        write_err(err_buf, err_len, "model_dir is null");
        return nullptr;
    }

    ensure_vk_instance();
    int gpu_count = ncnn::get_gpu_count();
    if (gpu_count <= 0) {
        write_err(err_buf, err_len, "no Vulkan-capable GPU detected by ncnn");
        return nullptr;
    }

    int chosen_gpu = gpuid >= 0 && gpuid < gpu_count ? gpuid : ncnn::get_default_gpu_index();
    ncnn::VulkanDevice* vkdev = ncnn::get_gpu_device(chosen_gpu);
    if (!vkdev) {
        write_err(err_buf, err_len, "failed to acquire ncnn VulkanDevice");
        return nullptr;
    }

    std::wstring dir(model_dir);
    std::wstring param_path = dir + L"\\flownet.param";
    std::wstring bin_path = dir + L"\\flownet.bin";

    auto* ctx = new MotiqNcnnRife();
    ctx->vkdev = vkdev;
    ctx->padding = std::max(32, padding);
    ctx->blobs = parse_flow_blobs_from_param(param_path);

    const ncnn::GpuInfo& info = ncnn::get_gpu_info(chosen_gpu);
    ncnn::Option opt;
    opt.num_threads = num_threads > 0 ? num_threads : 4;
    opt.use_vulkan_compute = true;
    opt.use_fp16_packed = info.support_fp16_packed();
    opt.use_fp16_storage = info.support_fp16_storage();
    opt.use_fp16_arithmetic = (fp16_arith != 0) && info.support_fp16_arithmetic();
    opt.use_fp16_uniform = opt.use_fp16_arithmetic;
    // AMD RDNA2 proprietary shader compiler hits a ~57x slowdown and VRAM exhaustion
    // when ncnn-2026's cooperative_matrix convolution path is enabled.
    opt.use_cooperative_matrix = false;
    opt.use_subgroup_ops = true;
    opt.use_int8_storage = false;

    ctx->flownet.opt = opt;
    ctx->flownet.set_vulkan_device(vkdev);
    ctx->flownet.register_custom_layer("rife.Warp", Warp_layer_creator);

    FILE* fp_param = _wfopen(param_path.c_str(), L"rb");
    if (!fp_param) {
        write_err(err_buf, err_len, "failed to open flownet.param");
        delete ctx;
        return nullptr;
    }
    int rp = ctx->flownet.load_param(fp_param);
    std::fclose(fp_param);
    if (rp != 0) {
        write_err(err_buf, err_len, "ncnn failed to parse flownet.param");
        delete ctx;
        return nullptr;
    }

    FILE* fp_bin = _wfopen(bin_path.c_str(), L"rb");
    if (!fp_bin) {
        write_err(err_buf, err_len, "failed to open flownet.bin");
        delete ctx;
        return nullptr;
    }
    int rb = ctx->flownet.load_model(fp_bin);
    std::fclose(fp_bin);
    if (rb != 0) {
        write_err(err_buf, err_len, "ncnn failed to load flownet.bin weights");
        delete ctx;
        return nullptr;
    }

    // bgr = 0 because Motiq always feeds standard RGB24 buffers
    std::vector<ncnn::vk_specialization_type> rgb_spec(1);
    rgb_spec[0].i = 0;

    {
        std::vector<uint32_t> spirv;
        ncnn::compile_spirv_module(rife_preproc_comp_data, sizeof(rife_preproc_comp_data), opt, spirv);
        ctx->rife_preproc = new ncnn::Pipeline(vkdev);
        ctx->rife_preproc->set_optimal_local_size_xyz(8, 8, 3);
        ctx->rife_preproc->create(spirv.data(), spirv.size() * 4, rgb_spec);
    }
    {
        std::vector<uint32_t> spirv;
        ncnn::compile_spirv_module(rife_postproc_comp_data, sizeof(rife_postproc_comp_data), opt, spirv);
        ctx->rife_postproc = new ncnn::Pipeline(vkdev);
        ctx->rife_postproc->set_optimal_local_size_xyz(8, 8, 3);
        ctx->rife_postproc->create(spirv.data(), spirv.size() * 4, rgb_spec);
    }
    {
        std::vector<uint32_t> spirv;
        std::vector<ncnn::vk_specialization_type> empty_spec;
        ncnn::compile_spirv_module(rife_v4_timestep_comp_data, sizeof(rife_v4_timestep_comp_data), opt, spirv);
        ctx->rife_v4_timestep = new ncnn::Pipeline(vkdev);
        ctx->rife_v4_timestep->set_optimal_local_size_xyz(8, 8, 1);
        ctx->rife_v4_timestep->create(spirv.data(), spirv.size() * 4, empty_spec);
    }

    g_live_contexts.fetch_add(1);
    return ctx;
}

MOTIQ_API void motiq_ncnn_rife_destroy(MotiqNcnnRife* ctx) {
    if (!ctx) return;
    delete ctx;
    g_live_contexts.fetch_sub(1);
}

MOTIQ_API int motiq_ncnn_rife_supports_flow_head(const MotiqNcnnRife* ctx) {
    return (ctx && ctx->blobs.valid) ? 1 : 0;
}

MOTIQ_API int motiq_ncnn_rife_interpolate_rgb8(
    const MotiqNcnnRife* ctx,
    const uint8_t* src0_rgb,
    const uint8_t* src1_rgb,
    uint8_t* dst_rgb,
    int w,
    int h,
    float timestep
) {
    if (!ctx || !src0_rgb || !src1_rgb || !dst_rgb || w <= 0 || h <= 0) return -1;

    ncnn::VkAllocator* blob_vk = ctx->vkdev->acquire_blob_allocator();
    ncnn::VkAllocator* staging_vk = ctx->vkdev->acquire_staging_allocator();

    ncnn::Option opt = ctx->flownet.opt;
    opt.blob_vkallocator = blob_vk;
    opt.workspace_vkallocator = blob_vk;
    opt.staging_vkallocator = staging_vk;

    const int pad = ctx->padding;
    const int w_padded = ((w + pad - 1) / pad) * pad;
    const int h_padded = ((h + pad - 1) / pad) * pad;
    const size_t tile_elemsize = opt.use_fp16_storage ? 2u : 4u;

    ncnn::Mat in0 = ncnn::Mat::from_pixels(src0_rgb, ncnn::Mat::PIXEL_RGB, w, h);
    ncnn::Mat in1 = ncnn::Mat::from_pixels(src1_rgb, ncnn::Mat::PIXEL_RGB, w, h);

    ncnn::VkCompute cmd(ctx->vkdev);

    ncnn::VkMat in0_gpu, in1_gpu;
    cmd.record_clone(in0, in0_gpu, opt);
    cmd.record_clone(in1, in1_gpu, opt);

    ncnn::VkMat in0_gpu_padded(w_padded, h_padded, 3, tile_elemsize, 1, blob_vk);
    {
        std::vector<ncnn::VkMat> bindings = {in0_gpu, in0_gpu_padded};
        std::vector<ncnn::vk_constant_type> constants(6);
        constants[0].i = in0_gpu.w;
        constants[1].i = in0_gpu.h;
        constants[2].i = in0_gpu.cstep;
        constants[3].i = in0_gpu_padded.w;
        constants[4].i = in0_gpu_padded.h;
        constants[5].i = in0_gpu_padded.cstep;
        cmd.record_pipeline(ctx->rife_preproc, bindings, constants, in0_gpu_padded);
    }

    ncnn::VkMat in1_gpu_padded(w_padded, h_padded, 3, tile_elemsize, 1, blob_vk);
    {
        std::vector<ncnn::VkMat> bindings = {in1_gpu, in1_gpu_padded};
        std::vector<ncnn::vk_constant_type> constants(6);
        constants[0].i = in1_gpu.w;
        constants[1].i = in1_gpu.h;
        constants[2].i = in1_gpu.cstep;
        constants[3].i = in1_gpu_padded.w;
        constants[4].i = in1_gpu_padded.h;
        constants[5].i = in1_gpu_padded.cstep;
        cmd.record_pipeline(ctx->rife_preproc, bindings, constants, in1_gpu_padded);
    }

    ncnn::VkMat timestep_gpu_padded(w_padded, h_padded, 1, tile_elemsize, 1, blob_vk);
    {
        std::vector<ncnn::VkMat> bindings = {timestep_gpu_padded};
        std::vector<ncnn::vk_constant_type> constants(4);
        constants[0].i = timestep_gpu_padded.w;
        constants[1].i = timestep_gpu_padded.h;
        constants[2].i = timestep_gpu_padded.cstep;
        constants[3].f = timestep;
        cmd.record_pipeline(ctx->rife_v4_timestep, bindings, constants, timestep_gpu_padded);
    }

    ncnn::VkMat out_gpu_padded;
    {
        ncnn::Extractor ex = ctx->flownet.create_extractor();
        ex.set_blob_vkallocator(blob_vk);
        ex.set_workspace_vkallocator(blob_vk);
        ex.set_staging_vkallocator(staging_vk);

        ex.input("in0", in0_gpu_padded);
        ex.input("in1", in1_gpu_padded);
        ex.input("in2", timestep_gpu_padded);
        ex.extract("out0", out_gpu_padded, cmd);
    }

    ncnn::VkMat out_gpu(w, h, 3, sizeof(float), 1, blob_vk);
    {
        std::vector<ncnn::VkMat> bindings = {out_gpu_padded, out_gpu};
        std::vector<ncnn::vk_constant_type> constants(6);
        constants[0].i = out_gpu_padded.w;
        constants[1].i = out_gpu_padded.h;
        constants[2].i = out_gpu_padded.cstep;
        constants[3].i = out_gpu.w;
        constants[4].i = out_gpu.h;
        constants[5].i = out_gpu.cstep;
        cmd.record_pipeline(ctx->rife_postproc, bindings, constants, out_gpu);
    }

    ncnn::Mat out_cpu;
    cmd.record_clone(out_gpu, out_cpu, opt);
    int ret = cmd.submit_and_wait();

    if (ret == 0) {
        out_cpu.to_pixels(dst_rgb, ncnn::Mat::PIXEL_RGB);
    }

    ctx->vkdev->reclaim_blob_allocator(blob_vk);
    ctx->vkdev->reclaim_staging_allocator(staging_vk);
    return ret;
}

MOTIQ_API int motiq_ncnn_rife_estimate_flow_rgb8(
    const MotiqNcnnRife* ctx,
    const uint8_t* src0_scaled_rgb,
    const uint8_t* src1_scaled_rgb,
    int sw,
    int sh,
    float timestep,
    float* out_flow0_xy,
    float* out_flow1_xy,
    float* out_mask
) {
    if (!ctx || !ctx->blobs.valid || !src0_scaled_rgb || !src1_scaled_rgb ||
        !out_flow0_xy || !out_flow1_xy || !out_mask || sw <= 0 || sh <= 0) {
        return -1;
    }

    ncnn::VkAllocator* blob_vk = ctx->vkdev->acquire_blob_allocator();
    ncnn::VkAllocator* staging_vk = ctx->vkdev->acquire_staging_allocator();

    ncnn::Option opt = ctx->flownet.opt;
    opt.blob_vkallocator = blob_vk;
    opt.workspace_vkallocator = blob_vk;
    opt.staging_vkallocator = staging_vk;

    const int pad = ctx->padding;
    const int w_padded = ((sw + pad - 1) / pad) * pad;
    const int h_padded = ((sh + pad - 1) / pad) * pad;
    const size_t tile_elemsize = opt.use_fp16_storage ? 2u : 4u;

    ncnn::Mat in0 = ncnn::Mat::from_pixels(src0_scaled_rgb, ncnn::Mat::PIXEL_RGB, sw, sh);
    ncnn::Mat in1 = ncnn::Mat::from_pixels(src1_scaled_rgb, ncnn::Mat::PIXEL_RGB, sw, sh);

    ncnn::VkCompute cmd(ctx->vkdev);

    ncnn::VkMat in0_gpu, in1_gpu;
    cmd.record_clone(in0, in0_gpu, opt);
    cmd.record_clone(in1, in1_gpu, opt);

    ncnn::VkMat in0_gpu_padded(w_padded, h_padded, 3, tile_elemsize, 1, blob_vk);
    {
        std::vector<ncnn::VkMat> bindings = {in0_gpu, in0_gpu_padded};
        std::vector<ncnn::vk_constant_type> constants(6);
        constants[0].i = in0_gpu.w;
        constants[1].i = in0_gpu.h;
        constants[2].i = in0_gpu.cstep;
        constants[3].i = in0_gpu_padded.w;
        constants[4].i = in0_gpu_padded.h;
        constants[5].i = in0_gpu_padded.cstep;
        cmd.record_pipeline(ctx->rife_preproc, bindings, constants, in0_gpu_padded);
    }

    ncnn::VkMat in1_gpu_padded(w_padded, h_padded, 3, tile_elemsize, 1, blob_vk);
    {
        std::vector<ncnn::VkMat> bindings = {in1_gpu, in1_gpu_padded};
        std::vector<ncnn::vk_constant_type> constants(6);
        constants[0].i = in1_gpu.w;
        constants[1].i = in1_gpu.h;
        constants[2].i = in1_gpu.cstep;
        constants[3].i = in1_gpu_padded.w;
        constants[4].i = in1_gpu_padded.h;
        constants[5].i = in1_gpu_padded.cstep;
        cmd.record_pipeline(ctx->rife_preproc, bindings, constants, in1_gpu_padded);
    }

    ncnn::VkMat timestep_gpu_padded(w_padded, h_padded, 1, tile_elemsize, 1, blob_vk);
    {
        std::vector<ncnn::VkMat> bindings = {timestep_gpu_padded};
        std::vector<ncnn::vk_constant_type> constants(4);
        constants[0].i = timestep_gpu_padded.w;
        constants[1].i = timestep_gpu_padded.h;
        constants[2].i = timestep_gpu_padded.cstep;
        constants[3].f = timestep;
        cmd.record_pipeline(ctx->rife_v4_timestep, bindings, constants, timestep_gpu_padded);
    }

    ncnn::VkMat flow0_gpu, flow1_gpu, mask_gpu;
    {
        ncnn::Extractor ex = ctx->flownet.create_extractor();
        ex.set_light_mode(false);
        ex.set_blob_vkallocator(blob_vk);
        ex.set_workspace_vkallocator(blob_vk);
        ex.set_staging_vkallocator(staging_vk);

        ex.input("in0", in0_gpu_padded);
        ex.input("in1", in1_gpu_padded);
        ex.input("in2", timestep_gpu_padded);
        ex.extract(ctx->blobs.flow0.c_str(), flow0_gpu, cmd);
        ex.extract(ctx->blobs.flow1.c_str(), flow1_gpu, cmd);
        ex.extract(ctx->blobs.mask.c_str(), mask_gpu, cmd);
    }

    ncnn::Mat flow0_raw, flow1_raw, mask_raw;
    cmd.record_clone(flow0_gpu, flow0_raw, opt);
    cmd.record_clone(flow1_gpu, flow1_raw, opt);
    cmd.record_clone(mask_gpu, mask_raw, opt);
    int ret = cmd.submit_and_wait();

    if (ret == 0) {
        ncnn::Option cpu_opt;
        cpu_opt.num_threads = 2;

        if (normalize_and_copy_planar(flow0_raw, 2, sw, sh, out_flow0_xy, cpu_opt) != 0 ||
            normalize_and_copy_planar(flow1_raw, 2, sw, sh, out_flow1_xy, cpu_opt) != 0 ||
            normalize_and_copy_planar(mask_raw, 1, sw, sh, out_mask, cpu_opt) != 0) {
            ret = -2;
        }
    }

    ctx->vkdev->reclaim_blob_allocator(blob_vk);
    ctx->vkdev->reclaim_staging_allocator(staging_vk);
    return ret;
}
