#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#define ORT_API_MANUAL_INIT
#include <windows.h>
#include <d3d12.h>
#include <dml_provider_factory.h>
#include <onnxruntime_cxx_api.h>
#include <wrl/client.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>
#include "crop_shader.h"

using Microsoft::WRL::ComPtr;
namespace {
void check(HRESULT result, const char* action) {
    if (FAILED(result)) {
        char msg[180];
        std::snprintf(msg, sizeof(msg), "%s (HRESULT 0x%08lx)", action, unsigned long(result));
        throw std::runtime_error(msg);
    }
}

struct Buffer {
    ComPtr<ID3D12Resource> resource;
    uint64_t bytes = 0;
    uint8_t* mapped = nullptr;
};

struct Commands {
    ComPtr<ID3D12CommandAllocator> allocator;
    ComPtr<ID3D12GraphicsCommandList> list;
    void init(ID3D12Device* device) {
        check(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&allocator)), "command allocator");
        check(device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, allocator.Get(), nullptr, IID_PPV_ARGS(&list)), "command list");
    }
    void reset() {
        check(allocator->Reset(), "reset allocator");
        check(list->Reset(allocator.Get(), nullptr), "reset list");
    }
};

void transition(ID3D12GraphicsCommandList* list, Buffer& buf, D3D12_RESOURCE_STATES from, D3D12_RESOURCE_STATES to) {
    D3D12_RESOURCE_BARRIER barrier{};
    barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    barrier.Transition = {buf.resource.Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, from, to};
    list->ResourceBarrier(1, &barrier);
}

struct Tensor {
    const OrtDmlApi* api;
    Buffer buffer;
    void* allocation = nullptr;
    Ort::Value value{nullptr};
    explicit Tensor(const OrtDmlApi* api) : api(api) {}
    ~Tensor() {
        value = Ort::Value{nullptr};
        if (allocation) {
            Ort::Status status(api->FreeGPUAllocation(allocation));
        }
    }
};

struct Model {
    Ort::Session session{nullptr};
    std::unique_ptr<Tensor> input;
    std::vector<std::unique_ptr<Tensor>> outputs;
    Ort::IoBinding binding{nullptr};
    Commands download;
    Buffer readback;
    int width = 0, height = 0;
};

struct PixelRect {
    int left=0, top=0, right=0, bottom=0;
    int width() const { return right-left; }
    int height() const { return bottom-top; }
    bool contains(const PixelRect& r) const {
        return r.left>=left && r.top>=top && r.right<=right && r.bottom<=bottom;
    }
};

// Only source pixels touched by this affine map need to cross the PCIe bus.
// Keep the original image coordinates for all floating-point sampler math.
PixelRect required_pixels(const float* m, int out_w, int out_h, int w, int h) {
    auto bounds = [&](const float* a, int limit) {
        std::array<float,4> corners{{a[2], a[0]*(out_w-1)+a[2], a[1]*(out_h-1)+a[2],
                                     (a[0]*(out_w-1)+a[1]*(out_h-1))+a[2]}};
        for (float v : corners) if (!std::isfinite(v)) return std::array<int,2>{0,limit};
        auto range = std::minmax_element(corners.begin(),corners.end());
        auto pixel = [&](float x) { return int(std::clamp(x,0.f,float(limit-1))); };
        return std::array<int,2>{std::max(0,pixel(*range.first)-1),
                                 std::min(limit,pixel(*range.second)+3)};
    };
    auto x=bounds(m,w), y=bounds(m+3,h);
    return {x[0],y[0],x[1],y[1]};
}

struct TrackingDevice {
    ComPtr<ID3D12Device> device;
    ComPtr<IDMLDevice> dml;
    ComPtr<ID3D12CommandQueue> queue;
    ComPtr<ID3D12Fence> fence;
    ComPtr<ID3D12RootSignature> root;
    ComPtr<ID3D12PipelineState> shader;
    Commands compute;
    Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "epic-mono"};
    Ort::MemoryInfo memory{"DML", OrtDeviceAllocator, 0, OrtMemTypeDefault};
    Ort::RunOptions run;
    const OrtDmlApi* api = nullptr;
    Buffer upload, source;
    std::array<Model,2> models;
    HANDLE event = nullptr;
    uint64_t serial = 0;
    int active = -1;
    PixelRect uploaded;

    void init(HMODULE directml) {
        check(D3D12CreateDevice(nullptr, D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&device)), "D3D12 device");
        D3D12_COMMAND_QUEUE_DESC desc{};
        check(device->CreateCommandQueue(&desc, IID_PPV_ARGS(&queue)), "DirectML queue");
        auto create = reinterpret_cast<decltype(&DMLCreateDevice)>(GetProcAddress(directml, "DMLCreateDevice"));
        if (!create) throw std::runtime_error("DirectML.dll has no DMLCreateDevice");
        check(create(device.Get(), DML_CREATE_DEVICE_FLAG_NONE, IID_PPV_ARGS(&dml)), "DirectML device");
        Ort::ThrowOnError(Ort::GetApi().GetExecutionProviderApi("DML", ORT_API_VERSION, reinterpret_cast<const void**>(&api)));
        run.AddConfigEntry("disable_synchronize_execution_providers", "1");
        check(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)), "fence");
        event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        if (!event) throw std::runtime_error("Could not create the D3D12 fence event");
        compute.init(device.Get());
        check(compute.list->Close(), "initialize commands");
        D3D12_ROOT_PARAMETER params[3]{};
        params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
        params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
        params[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
        params[2].Constants = {0, 0, 15};
        D3D12_ROOT_SIGNATURE_DESC layout{3, params, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE};
        ComPtr<ID3DBlob> bytes, error;
        check(D3D12SerializeRootSignature(&layout, D3D_ROOT_SIGNATURE_VERSION_1, &bytes, &error), "root signature");
        check(device->CreateRootSignature(0, bytes->GetBufferPointer(), bytes->GetBufferSize(), IID_PPV_ARGS(&root)), "create root signature");
        D3D12_COMPUTE_PIPELINE_STATE_DESC pso{};
        pso.pRootSignature = root.Get();
        pso.CS = {compiled_crop, sizeof(compiled_crop)};
        check(device->CreateComputePipelineState(&pso, IID_PPV_ARGS(&shader)), "crop pipeline");
    }
    void wait() {
        if (fence->GetCompletedValue() < serial) {
            check(fence->SetEventOnCompletion(serial,event), "wait for the GPU");
            if (WaitForSingleObject(event, INFINITE) != WAIT_OBJECT_0) throw std::runtime_error("Failed GPU wait");
        }
        check(device->GetDeviceRemovedReason(), "GPU execution");
    }
    ~TrackingDevice() {
        if (event) {
            if (queue && fence && SUCCEEDED(queue->Signal(fence.Get(), ++serial))) {
                try { wait(); } catch (...) {}
            }
            CloseHandle(event);
        }
    }
    Buffer buffer(uint64_t bytes, D3D12_HEAP_TYPE heap, D3D12_RESOURCE_STATES state, bool uav=false) {
        D3D12_HEAP_PROPERTIES props{};
        props.Type = heap;
        props.CreationNodeMask = props.VisibleNodeMask = 1;
        D3D12_RESOURCE_DESC desc{};
        desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        desc.Width = bytes; desc.Height = desc.DepthOrArraySize = desc.MipLevels = 1;
        desc.SampleDesc.Count = 1;
        desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        desc.Flags = uav ? D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS : D3D12_RESOURCE_FLAG_NONE;
        Buffer b; b.bytes = bytes;
        check(device->CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc, state, nullptr, IID_PPV_ARGS(&b.resource)), "create buffer");
        if (heap != D3D12_HEAP_TYPE_DEFAULT) {
            D3D12_RANGE range{0, heap == D3D12_HEAP_TYPE_READBACK ? SIZE_T(bytes) : 0};
            check(b.resource->Map(0, &range, reinterpret_cast<void**>(&b.mapped)), "map buffer");
        }
        return b;
    }
    std::unique_ptr<Tensor> tensor(const std::vector<int64_t>& shape) {
        uint64_t size = sizeof(float);
        for (auto dim : shape) {
            if (dim < 1 || dim > 1000000) throw std::runtime_error("Unsupported model tensor shape");
            size *= dim;
        }
        auto t = std::make_unique<Tensor>(api);
        t->buffer = buffer(size, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, true);
        Ort::ThrowOnError(api->CreateGPUAllocationFromD3DResource(t->buffer.resource.Get(), &t->allocation));
        t->value = Ort::Value::CreateTensor(memory, t->allocation, size, shape.data(),shape.size(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
        return t;
    }
    void load(int index, const void* bytes, size_t count, bool graph) {
        auto& m = models.at(index);
        Ort::SessionOptions options;
        options.SetIntraOpNumThreads(2).SetInterOpNumThreads(1).DisableMemPattern().SetExecutionMode(ORT_SEQUENTIAL);
        if (graph) options.AddConfigEntry("ep.dml.enable_graph_capture","1");
        Ort::ThrowOnError(api->SessionOptionsAppendExecutionProvider_DML1(options, dml.Get(), queue.Get()));
        m.session = Ort::Session(env, bytes, count, options);
        m.binding = Ort::IoBinding(m.session);
        auto input_shape = m.session.GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
        if (input_shape.size()!=4 || input_shape[0]!=1 || input_shape[1]!=3) throw std::runtime_error("Unexpected model input");
        m.height = int(input_shape[2]); m.width = int(input_shape[3]);
        m.input = tensor(input_shape);
        m.binding.BindInput("input", m.input->value);
        Ort::AllocatorWithDefaultOptions allocator;
        uint64_t total = 0;
        const char* expected_names[] = {"landmarks", "score", "head_pose", "joints"};
        if (m.session.GetOutputCount() != (index == 0 ? 4 : 1))
            throw std::runtime_error("Unexpected ONNX output count");
        for (size_t i=0; i<m.session.GetOutputCount(); ++i) {
            auto name = m.session.GetOutputNameAllocated(i, allocator);
            if (std::strcmp(name.get(), index == 0 ? expected_names[i] : "controls") != 0)
                throw std::runtime_error("Unexpected ONNX output name");
            auto info = m.session.GetOutputTypeInfo(i);
            auto shape = info.GetTensorTypeAndShapeInfo();
            if (shape.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT)
                throw std::runtime_error("Unexpected ONNX output type");
            auto y = tensor(shape.GetShape());
            m.binding.BindOutput(name.get(), y->value);
            total += y->buffer.bytes;
            m.outputs.push_back(std::move(y));
        }
        m.readback = buffer(total, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
        m.download.init(device.Get());
        auto list = m.download.list.Get();
        uint64_t offset = 0;
        for (auto& y : m.outputs) {
            transition(list, y->buffer, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
            list->CopyBufferRegion(m.readback.resource.Get(),offset,y->buffer.resource.Get(),0,y->buffer.bytes);
            transition(list, y->buffer, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            offset += y->buffer.bytes;
        }
        check(list->Close(), "record output download");
    }
    void begin(int index, const uint8_t* image, int w, int h, const float* matrix) {
        auto& m = models.at(index);
        if (active != -1) throw std::runtime_error("Previous model output has not been read");
        compute.reset();
        auto list = compute.list.Get();
        if (!image || w<1 || h<1 || uint64_t(w)*h*3 > UINT32_MAX-8) throw std::runtime_error("Unsupported source image");
        auto rect = required_pixels(matrix,m.width,m.height,w,h);
        if (index == 0 || !uploaded.contains(rect)) {
            if (index == 0) {
                // The next, taller expression crop usually fits inside this margin.
                int dx=rect.width()/8, dy=rect.height()/5;
                rect={std::max(0,rect.left-dx),std::max(0,rect.top-dy),std::min(w,rect.right+dx),std::min(h,rect.bottom+dy)};
            }
            const size_t pitch = size_t(rect.width())*3;
            const uint64_t n = pitch*rect.height();
            const uint64_t padded = (n+7)&~uint64_t(3);
            if (upload.bytes < padded) {
                // Allocate in larger increments to reuse storage as the face moves.
                uint64_t capacity = (padded+262143)&~uint64_t(262143);
                upload = buffer(capacity, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
                source = buffer(capacity, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            }
            uploaded = rect;
            const uint8_t* first = image + 3*(size_t(w)*rect.top + rect.left);
            if (rect.width() == w)
                std::memcpy(upload.mapped, first, size_t(n));
            else for (int row=0; row<rect.height(); ++row)
                std::memcpy(upload.mapped+row*pitch, first+size_t(row)*w*3, pitch);
            std::memset(upload.mapped+n, 0, size_t(padded-n));
            transition(list,source,D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,D3D12_RESOURCE_STATE_COPY_DEST);
            list->CopyBufferRegion(source.resource.Get(),0,upload.resource.Get(),0,padded);
            transition(list,source,D3D12_RESOURCE_STATE_COPY_DEST,D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        }
        struct { unsigned w,h,ow,oh; float m[6],gain,bias; unsigned x,y,pitch; } params{
            unsigned(w),unsigned(h),unsigned(m.width),unsigned(m.height),{},std::sqrt(2.f)/255.f,-std::sqrt(2.f)/2.f,
            unsigned(uploaded.left),unsigned(uploaded.top),unsigned(uploaded.width())};
        std::memcpy(params.m,matrix,sizeof(params.m));
        list->SetPipelineState(shader.Get());
        list->SetComputeRootSignature(root.Get());
        list->SetComputeRootShaderResourceView(0,source.resource->GetGPUVirtualAddress());
        list->SetComputeRootUnorderedAccessView(1,m.input->buffer.resource->GetGPUVirtualAddress());
        list->SetComputeRoot32BitConstants(2,15,&params,0);
        list->Dispatch((m.width+15)/16,(m.height+15)/16,1);
        D3D12_RESOURCE_BARRIER barrier{};
        barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
        barrier.UAV.pResource = m.input->buffer.resource.Get();
        list->ResourceBarrier(1,&barrier);
        check(list->Close(), "record crop");
        ID3D12CommandList* crop[] = {list};
        queue->ExecuteCommandLists(1,crop);
        m.session.Run(run,m.binding);
        ID3D12CommandList* copy[] = {m.download.list.Get()};
        queue->ExecuteCommandLists(1,copy);
        check(queue->Signal(fence.Get(), ++serial), "signal output ready");
        active = index;
    }
    void finish(float* out, size_t size) {
        if (active < 0) throw std::runtime_error("No pending model");
        auto& m = models.at(active);
        if (size != m.readback.bytes) throw std::runtime_error("Unexpected model output size");
        wait();
        std::memcpy(out,m.readback.mapped,size);
        active = -1;
    }
};

thread_local std::string error;
template<class Fn> int attempt(Fn fn) {
    try { fn(); return 1; } catch (const std::exception& e) { error=e.what(); return 0; }
}
}

#define EXPORT extern "C" __declspec(dllexport)
EXPORT const char* gpu_error() { return error.c_str(); }
EXPORT int gpu_create(HMODULE runtime, HMODULE directml, TrackingDevice** out) {
    return attempt([&] {
        static std::once_flag once;
        std::call_once(once, [&] {
            auto get = reinterpret_cast<decltype(&OrtGetApiBase)>(GetProcAddress(runtime,"OrtGetApiBase"));
            auto api = get ? get()->GetApi(ORT_API_VERSION) : nullptr;
            if (!api) throw std::runtime_error("Incompatible ONNX Runtime version");
            Ort::InitApi(api);
        });
        auto gpu = std::make_unique<TrackingDevice>(); gpu->init(directml); *out=gpu.release();
    });
}
EXPORT int gpu_load(TrackingDevice* g, int model, const void* data, size_t length, int graph) {
    return attempt([&] { g->load(model,data,length,graph!=0); });
}
EXPORT int gpu_begin(TrackingDevice* g, int model, const uint8_t* image, int w, int h, const float* matrix) {
    return attempt([&] { g->begin(model,image,w,h,matrix); });
}
EXPORT int gpu_finish(TrackingDevice* g, float* out, size_t bytes) {
    return attempt([&] { g->finish(out,bytes); });
}
EXPORT void gpu_destroy(TrackingDevice* g) { delete g; }
