//=====================================================================
// Copyright (c) 2020-2024    Advanced Micro Devices, Inc. All rights reserved.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files(the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and / or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions :
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.
//
//=====================================================================

#ifndef H_COMPUTE_OPENCL
#define H_COMPUTE_OPENCL

#define __CL_ENABLE_EXCEPTIONS

#include <cl/opencl.h>

#include "common_def.h"  // Updated at run time by COpenCL

#include "compute_base.h"
#include "common_kerneldef.h"
#include "cpu_timing.h"
#include "textureio.h"
#include "crc32.h"
#include "cmp_fileio.h"
#include "cmp_math_common.h"

#include <map>
#include <mutex>
#include <string>

#define MAX_PLATFORMS 4

using namespace CMP_Compute_Base;

#define NUM_THREADS 1  // Number of threads per work group.(can have upto 64 Threads)
// #define USE_CRC32                        // Use source file checking first to update .cmp files at run time. (slows compute loading time)
// Disable this definition to use .cmp files first and then try src if not found

struct OpenCLBinary_Header
{
    unsigned int version;
    unsigned int crc32;
};

class COpenCL : public ComputeBase
{
public:
    COpenCL();
    ~COpenCL();

    CMP_ERROR   Compress(KernelOptions* Options, MipSet& SrcTexture, MipSet& destTexture, CMP_Feedback_Proc pFeedback, ComputeOptions* CLOptions);
    void        SetComputeOptions(ComputeOptions* CLOptions);
    float       GetProcessElapsedTimeMS();
    float       GetMTxPerSec();
    int         GetBlockSize();
    const char* GetDeviceName();
    const char* GetVersion();
    int         GetMaxUCores();

private:
    void init_opencl();

    cl_program compile_program(const std::string& path, bool force_rebuild = false);
    cl_command_queue get_command_queue()
    {
        std::lock_guard<std::mutex> lock(_command_queues_mutex);
        
        if (_command_queues.size() != 0)
        {
            cl_command_queue queue = _command_queues.back();
            _command_queues.pop_back();
            return queue;
        }

        const cl_queue_properties queue_props[] = {0};
        cl_int result = CL_SUCCESS;
        cl_command_queue command_queue = clCreateCommandQueueWithProperties(_opencl_context, _device_id, queue_props, &result);

        return command_queue;
    }
    void release_command_queue(cl_command_queue queue)
    {
        std::lock_guard<std::mutex> lock(_command_queues_mutex);
        _command_queues.push_back(queue);
    }

    std::string binary_cache_file_path(const std::string& path) const
    {
        CRC32 device_details_crc;
        device_details_crc.ProcessBuffer(_device_name.c_str(), static_cast<int>(_device_name.size()), 1);
        device_details_crc.ProcessBuffer(_device_vendor.c_str(), static_cast<int>(_device_vendor.size()), 1);
        device_details_crc.ProcessBuffer(_opencl_version.c_str(), static_cast<int>(_opencl_version.size()), 1);
        device_details_crc.ProcessBuffer(_driver_version.c_str(), static_cast<int>(_driver_version.size()), 1);

        unsigned int crc = device_details_crc.GetCRC();

        return CMP_GetShaderCacheFilePath(path, "." + std::to_string(crc) + ".cmp");
    }

    cl_device_id _device_id;
    cl_context   _opencl_context;

    std::string _device_name;
    std::string _device_vendor;
    std::string _opencl_version;
    std::string _driver_version;
    cl_uint _num_compute_units;

    std::map<std::string, cl_program> _program_cache;
    std::mutex _program_cache_mutex;
    std::vector<cl_command_queue> _command_queues;
    std::mutex _command_queues_mutex;
};

#endif
