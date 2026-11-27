"""Bridge Torch's CUDA C++ metadata interfaces to the native PPU build."""

import hashlib
import json
import os
import runpy
import sys
from pathlib import Path

import torch
import torch.utils.cpp_extension as extension


root = Path('/mimo/validation-022')
compat = root / 'native-build-compat'
headers = compat / 'ATen/cuda'
headers.mkdir(parents=True, exist_ok=True)
(headers / 'CUDAContext.h').write_text('''#pragma once
#include <ATen/cuda/CUDAContextLight.h>
''')
# Preserve Torch's actual stream class and exported symbol signatures. BLAS
# handles are opaque pointers; apply the same explicit ABI conversion used by
# DeepGEMM's current_stream() bridge, without defining an alternate Torch symbol.
(headers / 'CUDAContextLight.h').write_text('''#pragma once
#include <ATen/Context.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime_api.h>
#include <acblasLt.h>
struct cublasLtContext;
namespace at::cuda {
TORCH_CUDA_CPP_API cudaDeviceProp* getCurrentDeviceProperties();
TORCH_CUDA_CPP_API cudaDeviceProp* getDeviceProperties(c10::DeviceIndex device);
TORCH_CUDA_CPP_API cublasLtContext* getCurrentCUDABlasLtHandle();
inline acblasLtHandle_t getCurrentNativeBlasLtHandle() {
  return reinterpret_cast<acblasLtHandle_t>(getCurrentCUDABlasLtHandle());
}
}
#define getCurrentCUDABlasLtHandle getCurrentNativeBlasLtHandle
''')

original = Path(torch.__file__).parent / 'include/ATen/cuda/CUDADataType.h'
text = original.read_text()
native = text
for before, after in [('<cuda.h>', '<hggc.h>'),
                      ('<library_types.h>', '<hggc_library_types.h>'),
                      ('cudaDataType', 'hggcDataType'),
                      ('CUDA_R_', 'HGGC_R_'), ('CUDA_C_', 'HGGC_C_'),
                      ('CUDA_VERSION', 'HGGC_VERSION')]:
    native = native.replace(before, after)
(headers / 'CUDADataType.h').write_text(native)

original_extension = extension.CppExtension


def native_extension(*args, **kwargs):
    kwargs['include_dirs'] = [str(compat), '/usr/local/PPU_SDK/CUDA_SDK/include',
                              *kwargs.get('include_dirs', [])]
    return original_extension(*args, **kwargs)


extension.CppExtension = native_extension
receipt = {'torch': torch.__version__, 'source_commit': __import__('subprocess').check_output(['git','rev-parse','HEAD'],text=True).strip(),
           'device_kernel_source_changes': True,
           'sdk_cuda_header_directory': '/usr/local/PPU_SDK/CUDA_SDK/include',
           'original_torch_dtype_header_sha256': hashlib.sha256(original.read_bytes()).hexdigest(),
           'shim_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in headers.glob('*.h')}}
(root / 'deepgemm-host-build-bridge.json').write_text(json.dumps(receipt, indent=2)+'\n')
os.chdir('/mimo/DeepGEMM-small-m-20261127')
sys.path.insert(0, os.getcwd())
sys.argv[0] = str(Path.cwd() / 'setup.py')
runpy.run_path(sys.argv[0], run_name='__main__')
