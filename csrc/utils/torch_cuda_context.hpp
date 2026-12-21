#pragma once

#include <c10/cuda/CUDAStream.h>

#ifdef DG_TORCH_CUDA_SDK
// The CUDA-facing Torch build pulls cuSPARSE and a second definition of
// __half into CUDAContext.h. Use only the exported host ABI required here.
#include <ATen/Context.h>
#include <cuda_runtime_api.h>

struct cublasLtContext;
namespace at::cuda {
TORCH_CUDA_CPP_API cudaDeviceProp* getCurrentDeviceProperties();
TORCH_CUDA_CPP_API cudaDeviceProp* getDeviceProperties(c10::DeviceIndex device);
TORCH_CUDA_CPP_API cublasLtContext* getCurrentCUDABlasLtHandle();
}  // namespace at::cuda
#else
#include <ATen/cuda/CUDAContext.h>
#endif
