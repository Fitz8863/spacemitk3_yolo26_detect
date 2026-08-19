#include "opencl_preprocess.h"

#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

extern "C" {
#include <libavutil/frame.h>
#include <libavutil/hwcontext_drm.h>
#include <libavutil/pixdesc.h>
}
#include <drm/drm_fourcc.h>

#ifndef CL_IMPORT_TYPE_ARM
#define CL_IMPORT_TYPE_ARM 0x40B2
#define CL_IMPORT_TYPE_DMA_BUF_ARM 0x40B4
typedef intptr_t cl_import_properties_arm;
#endif

typedef cl_mem (CL_API_CALL *clImportMemoryARM_fn)(cl_context, cl_mem_flags,
        const cl_import_properties_arm*, void*, size_t, cl_int*);
typedef cl_int (CL_API_CALL *clEnqueueAcquireExternalMemObjectsKHR_fn)(
        cl_command_queue, cl_uint, const cl_mem*, cl_uint, const cl_event*, cl_event*);
typedef cl_int (CL_API_CALL *clEnqueueReleaseExternalMemObjectsKHR_fn)(
        cl_command_queue, cl_uint, const cl_mem*, cl_uint, const cl_event*, cl_event*);

namespace {
const char* kKernel = R"CLC(
__constant sampler_t smp = CLK_NORMALIZED_COORDS_FALSE |
    CLK_ADDRESS_CLAMP_TO_EDGE | CLK_FILTER_LINEAR;
__kernel void yuv420_to_yolo(read_only image2d_t yimg, read_only image2d_t uimg,
                             read_only image2d_t vimg, __global float *out,
                             int in_w, int in_h, int out_w, int out_h,
                             float scale, int pad_x, int pad_y) {
    int x = get_global_id(0), y = get_global_id(1);
    if (x >= out_w || y >= out_h) return;
    float sx = (((float)x + 0.5f - (float)pad_x) * scale) - 0.5f;
    float sy = (((float)y + 0.5f - (float)pad_y) * scale) - 0.5f;
    float r, g, b;
    if (sx < -0.5f || sy < -0.5f || sx > (float)in_w - 0.5f || sy > (float)in_h - 0.5f) {
        r = g = b = 114.0f / 255.0f;
    } else {
        float yy = read_imagef(yimg, smp, (float2)(sx + 0.5f, sy + 0.5f)).x * 255.0f;
        float u = read_imagef(uimg, smp, (float2)(sx * 0.5f + 0.5f, sy * 0.5f + 0.5f)).x * 255.0f;
        float v = read_imagef(vimg, smp, (float2)(sx * 0.5f + 0.5f, sy * 0.5f + 0.5f)).x * 255.0f;
        float c = yy - 16.0f, d = u - 128.0f, e = v - 128.0f;
        r = clamp((1.16438356f*c + 1.79274107f*e) / 255.0f, 0.0f, 1.0f);
        g = clamp((1.16438356f*c - 0.21324861f*d - 0.53290933f*e) / 255.0f, 0.0f, 1.0f);
        b = clamp((1.16438356f*c + 2.11240179f*d) / 255.0f, 0.0f, 1.0f);
    }
    int plane = out_w * out_h, i = y * out_w + x;
    out[i] = r; out[i + plane] = g; out[i + 2 * plane] = b;
}
)CLC";

struct CachedInput {
    std::vector<cl_mem> objects;
    cl_mem y = nullptr;
    cl_mem u = nullptr;
    cl_mem v = nullptr;
    cl_mem y_sub = nullptr;
    cl_mem u_sub = nullptr;
    cl_mem v_sub = nullptr;
    int w = 0, h = 0;
    uint64_t signature = 0;
    std::vector<int> fds;
};

uint64_t frameSignature(const AVDRMFrameDescriptor& desc, int w, int h) {
    // The descriptor layout is stable, but the VPU rotates a finite pool of
    // dma-buf objects. Include fd and size in the cache key so each buffer is
    // imported once and then reused on subsequent frames.
    uint64_t v = 1469598103934665603ULL;
    auto add = [&](uint64_t x) { v ^= x; v *= 1099511628211ULL; };
    add(static_cast<uint64_t>(w)); add(static_cast<uint64_t>(h));
    add(desc.nb_objects); add(desc.nb_layers);
    for (int i = 0; i < desc.nb_objects; ++i) {
        add(static_cast<uint64_t>(static_cast<int64_t>(desc.objects[i].fd)));
        add(static_cast<uint64_t>(desc.objects[i].size));
    }
    for (int l = 0; l < desc.nb_layers; ++l) {
        add(desc.layers[l].format); add(desc.layers[l].nb_planes);
        for (int p = 0; p < desc.layers[l].nb_planes; ++p) {
            add(desc.layers[l].planes[p].object_index);
            add(static_cast<uint64_t>(desc.layers[l].planes[p].offset));
            add(static_cast<uint64_t>(desc.layers[l].planes[p].pitch));
        }
    }
    return v;
}
}

struct OpenClPreprocessor::Impl {
    cl_platform_id platform = nullptr;
    cl_device_id device = nullptr;
    cl_context context = nullptr;
    cl_command_queue queue = nullptr;
    cl_program program = nullptr;
    cl_kernel kernel = nullptr;
    clImportMemoryARM_fn import_memory = nullptr;
    clEnqueueAcquireExternalMemObjectsKHR_fn acquire = nullptr;
    clEnqueueReleaseExternalMemObjectsKHR_fn release = nullptr;
    std::unordered_map<uint64_t, CachedInput> cache;
    uint64_t last_layout_signature = 0;
    int out_w = 640, out_h = 640;

    ~Impl() {
        for (auto& kv : cache) {
            auto& c = kv.second;
            if (c.y) clReleaseMemObject(c.y);
            if (c.u) clReleaseMemObject(c.u);
            if (c.v) clReleaseMemObject(c.v);
            if (c.y_sub) clReleaseMemObject(c.y_sub);
            if (c.u_sub) clReleaseMemObject(c.u_sub);
            if (c.v_sub) clReleaseMemObject(c.v_sub);
            for (cl_mem m : c.objects) clReleaseMemObject(m);
        }
        if (kernel) clReleaseKernel(kernel);
        if (program) clReleaseProgram(program);
        if (queue) clReleaseCommandQueue(queue);
        if (context) clReleaseContext(context);
    }

    static void check(cl_int e, const char* what) {
        if (e != CL_SUCCESS) throw std::runtime_error(std::string(what) + ": " + std::to_string(e));
    }

    cl_mem import_dmabuf(int fd, size_t bytes) {
        const cl_import_properties_arm props[] = {
            static_cast<cl_import_properties_arm>(CL_IMPORT_TYPE_ARM),
            static_cast<cl_import_properties_arm>(CL_IMPORT_TYPE_DMA_BUF_ARM), 0};
        cl_int e = CL_SUCCESS;
        cl_mem m = import_memory(context, CL_MEM_READ_WRITE, props, &fd, bytes, &e);
        check(e, "clImportMemoryARM");
        if (!m) throw std::runtime_error("clImportMemoryARM returned null");
        return m;
    }

    void init() {
        cl_int e = clGetPlatformIDs(1, &platform, nullptr); check(e, "clGetPlatformIDs");
        e = clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, &device, nullptr); check(e, "clGetDeviceIDs GPU");
        char name[256] = {}; clGetDeviceInfo(device, CL_DEVICE_NAME, sizeof(name), name, nullptr);
        std::cout << "OpenCL GPU: " << name << "\n";
        context = clCreateContext(nullptr, 1, &device, nullptr, nullptr, &e); check(e, "clCreateContext");
        queue = clCreateCommandQueue(context, device, 0, &e); check(e, "clCreateCommandQueue");
        import_memory = reinterpret_cast<clImportMemoryARM_fn>(clGetExtensionFunctionAddressForPlatform(platform, "clImportMemoryARM"));
        acquire = reinterpret_cast<clEnqueueAcquireExternalMemObjectsKHR_fn>(clGetExtensionFunctionAddressForPlatform(platform, "clEnqueueAcquireExternalMemObjectsKHR"));
        release = reinterpret_cast<clEnqueueReleaseExternalMemObjectsKHR_fn>(clGetExtensionFunctionAddressForPlatform(platform, "clEnqueueReleaseExternalMemObjectsKHR"));
        if (!import_memory || !acquire || !release) throw std::runtime_error("OpenCL DMA-BUF import/external-memory extension unavailable");
        size_t len = std::strlen(kKernel);
        program = clCreateProgramWithSource(context, 1, &kKernel, &len, &e); check(e, "clCreateProgramWithSource");
        e = clBuildProgram(program, 1, &device, "-cl-fast-relaxed-math", nullptr, nullptr);
        if (e != CL_SUCCESS) {
            size_t n = 0; clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, 0, nullptr, &n);
            std::string log(n, '\0'); clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, n, log.data(), nullptr);
            throw std::runtime_error("clBuildProgram: " + std::to_string(e) + "\n" + log);
        }
        kernel = clCreateKernel(program, "yuv420_to_yolo", &e); check(e, "clCreateKernel");
    }

    CachedInput& input(const AVFrame* frame) {
        if (!frame || frame->format != AV_PIX_FMT_DRM_PRIME || !frame->data[0])
            throw std::runtime_error("OpenCL input requires AV_PIX_FMT_DRM_PRIME");
        const auto* desc = reinterpret_cast<const AVDRMFrameDescriptor*>(frame->data[0]);
        if (desc->nb_layers < 1 || desc->nb_objects < 1) throw std::runtime_error("invalid DRM PRIME descriptor");
        const auto& layer = desc->layers[0];
        const bool yuv420 = layer.format == DRM_FORMAT_YUV420 || layer.format == DRM_FORMAT_YVU420;
        if (!yuv420 || layer.nb_planes < 3)
            throw std::runtime_error("K3 decoder output is not linear YUV420 DRM PRIME");
        const auto& yp = layer.planes[0];
        const auto& up = layer.planes[layer.format == DRM_FORMAT_YVU420 ? 2 : 1];
        const auto& vp = layer.planes[layer.format == DRM_FORMAT_YVU420 ? 1 : 2];
        if (yp.object_index >= desc->nb_objects || up.object_index >= desc->nb_objects ||
            vp.object_index >= desc->nb_objects)
            throw std::runtime_error("DRM PRIME plane object index out of range");
        const uint64_t sig = frameSignature(*desc, frame->width, frame->height);
        auto it = cache.find(sig);
        if (it != cache.end()) return it->second;

        CachedInput c;
        c.w = frame->width; c.h = frame->height; c.signature = sig;
        for (int i = 0; i < desc->nb_objects; ++i) c.fds.push_back(desc->objects[i].fd);
        const uint64_t layout_sig = frameSignature(*desc, frame->width, frame->height);
        if (last_layout_signature == 0) {
            std::cerr << "OpenCL DRM PRIME YUV420: objects=" << desc->nb_objects
                      << " layers=" << desc->nb_layers << " planes=" << layer.nb_planes << "\n";
            last_layout_signature = layout_sig;
        }
        for (int i = 0; i < desc->nb_objects; ++i)
            c.objects.push_back(import_dmabuf(desc->objects[i].fd, desc->objects[i].size));
        cl_int e = CL_SUCCESS;
        const auto make_plane = [&](const AVDRMPlaneDescriptor& plane, int width, int height,
                                    cl_image_format format, cl_mem& sub, cl_mem& image, const char* name) {
            cl_mem object = c.objects[plane.object_index];
            const size_t object_size = desc->objects[plane.object_index].size;
            const auto offset = static_cast<size_t>(plane.offset);
            const auto pitch = static_cast<size_t>(plane.pitch);
            if (plane.offset < 0 || offset >= object_size || pitch == 0)
                throw std::runtime_error(std::string("invalid ") + name + " plane descriptor");
            cl_buffer_region region{offset, object_size - offset};
            sub = clCreateSubBuffer(object, CL_MEM_READ_ONLY, CL_BUFFER_CREATE_TYPE_REGION, &region, &e);
            check(e, (std::string("clCreateSubBuffer ") + name).c_str());
            cl_image_desc id{};
            id.image_type = CL_MEM_OBJECT_IMAGE2D;
            id.image_width = static_cast<size_t>(width);
            id.image_height = static_cast<size_t>(height);
            id.image_row_pitch = pitch;
            id.buffer = sub;
            image = clCreateImage(context, CL_MEM_READ_ONLY, &format, &id, nullptr, &e);
            check(e, (std::string("clCreateImage ") + name).c_str());
        };
        make_plane(yp, frame->width, frame->height, {CL_R, CL_UNORM_INT8}, c.y_sub, c.y, "Y");
        make_plane(up, frame->width / 2, frame->height / 2, {CL_R, CL_UNORM_INT8}, c.u_sub, c.u, "U");
        make_plane(vp, frame->width / 2, frame->height / 2, {CL_R, CL_UNORM_INT8}, c.v_sub, c.v, "V");
        return cache.emplace(sig, std::move(c)).first->second;
    }
};

OpenClPreprocessor::OpenClPreprocessor() = default;
OpenClPreprocessor::~OpenClPreprocessor() = default;

bool OpenClPreprocessor::init(int out_width, int out_height) {
    try {
        impl_ = std::make_unique<Impl>();
        impl_->out_w = out_width; impl_->out_h = out_height; impl_->init();
        char name[256] = {}; clGetDeviceInfo(impl_->device, CL_DEVICE_NAME, sizeof(name), name, nullptr); device_name_ = name;
        return true;
    } catch (const std::exception& e) {
        std::cerr << "OpenCL init failed: " << e.what() << "\n"; impl_.reset(); return false;
    }
}

OpenClPreprocessor::Result OpenClPreprocessor::preprocess(const AVFrame* frame) {
    if (!impl_) throw std::runtime_error("OpenCL preprocessor not initialized");
    const auto t0 = std::chrono::steady_clock::now();
    auto& in = impl_->input(frame);
    const int width = frame->width, height = frame->height;
    const float scale = std::max(width / static_cast<float>(impl_->out_w), height / static_cast<float>(impl_->out_h));
    const int rw = static_cast<int>(std::round(width / scale)), rh = static_cast<int>(std::round(height / scale));
    const int pad_x = (impl_->out_w - rw) / 2, pad_y = (impl_->out_h - rh) / 2;
    auto output = std::make_shared<std::vector<float>>(3 * impl_->out_w * impl_->out_h);
    cl_int e = CL_SUCCESS;
    cl_mem out = clCreateBuffer(impl_->context, CL_MEM_WRITE_ONLY | CL_MEM_USE_HOST_PTR,
                                output->size() * sizeof(float), output->data(), &e);
    Impl::check(e, "clCreateBuffer output");
    e = CL_SUCCESS;
    e |= clSetKernelArg(impl_->kernel, 0, sizeof(cl_mem), &in.y);
    e |= clSetKernelArg(impl_->kernel, 1, sizeof(cl_mem), &in.u);
    e |= clSetKernelArg(impl_->kernel, 2, sizeof(cl_mem), &in.v);
    e |= clSetKernelArg(impl_->kernel, 3, sizeof(cl_mem), &out);
    e |= clSetKernelArg(impl_->kernel, 4, sizeof(int), &width);
    e |= clSetKernelArg(impl_->kernel, 5, sizeof(int), &height);
    e |= clSetKernelArg(impl_->kernel, 6, sizeof(int), &impl_->out_w);
    e |= clSetKernelArg(impl_->kernel, 7, sizeof(int), &impl_->out_h);
    e |= clSetKernelArg(impl_->kernel, 8, sizeof(float), &scale);
    e |= clSetKernelArg(impl_->kernel, 9, sizeof(int), &pad_x);
    e |= clSetKernelArg(impl_->kernel, 10, sizeof(int), &pad_y);
    Impl::check(e, "clSetKernelArg");
    const cl_mem* mems = in.objects.data();
    Impl::check(impl_->acquire(impl_->queue, static_cast<cl_uint>(in.objects.size()), mems, 0, nullptr, nullptr), "acquire external memory");
    const size_t global[] = {static_cast<size_t>(impl_->out_w), static_cast<size_t>(impl_->out_h)};
    e = clEnqueueNDRangeKernel(impl_->queue, impl_->kernel, 2, nullptr, global, nullptr, 0, nullptr, nullptr);
    if (e == CL_SUCCESS) e = impl_->release(impl_->queue, static_cast<cl_uint>(in.objects.size()), mems, 0, nullptr, nullptr);
    if (e == CL_SUCCESS) e = clFinish(impl_->queue);
    // CL_MEM_USE_HOST_PTR is not a contract that the device writes are
    // immediately visible in the original host pointer on every K3 driver.
    // Read the completed tensor back explicitly; otherwise the host vector
    // can remain all-zero and the detector will appear to produce no boxes.
    if (e == CL_SUCCESS) {
        e = clEnqueueReadBuffer(impl_->queue, out, CL_TRUE, 0,
                                output->size() * sizeof(float), output->data(),
                                0, nullptr, nullptr);
    }
    clReleaseMemObject(out);
    Impl::check(e, "OpenCL preprocess");
    Result result;
    result.data = std::move(output); result.scale = scale; result.pad_x = pad_x; result.pad_y = pad_y;
    result.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return result;
}
