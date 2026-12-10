//=============================================================================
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
//==============================================================================

#include "copencl.h"
#include "cmp_fileio.h"

#include <cctype>
#include <cstring>
#include <new>
#include <string>

#ifdef USE_CPU_PERFORMANCE_COUNTERS
#include "cpu_timing.h"  // can use CPU timing but pref is to use GPU counters
#endif

#ifdef _M_X64
//#define ENABLE_SVM //- disable for now, causing build issue in 64bit release
#endif

#ifdef cl_amd_fp64
#pragma OPENCL EXTENSION cl_amd_fp64 : enable
#define fp64_supported 1
#elif defined(cl_khr_fp64)
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
#define fp64_supported 1
#else
// "Double precision floating point not supported by OpenCL implementation."
#define fp64_supported 0
#endif

#ifdef ENABLE_SVM
extern bool SVMInitCodec(KernelOptions* options);
#endif

extern CMIPS* GPU_CLMips;

#define LOG_BUFFER_SIZE 102400
#define KERNEL_ARG_SOURCE 0
#define KERNEL_ARG_DESTINATION 1
#define KERNEL_ARG_SOURCEINFO 2
#define KERNEL_ARG_ENCODE 3

static bool is64Bit()
{
    return (sizeof(int*) == 8);
}

void PrintCL(const char* Format, ...)
{
    // define a pointer to save argument list
    va_list args;
    char    buff[1024];
    // process the arguments into our debug buffer
    va_start(args, Format);
    vsprintf_s(buff, Format, args);
    va_end(args);

    if (GPU_CLMips)
    {
        GPU_CLMips->Print(buff);
    }
    else
    {
        OutputDebugStringA(buff);
        //printf(buff);
    }
}

void PrintOCLError(cl_int error)
{
    switch (error)
    {
    case CL_DEVICE_NOT_FOUND:
        PrintCL("Error: CL_DEVICE_NOT_FOUND\n");
        break;
    case CL_DEVICE_NOT_AVAILABLE:
        PrintCL("Error: CL_DEVICE_NOT_AVAILABLE\n");
        break;
    case CL_COMPILER_NOT_AVAILABLE:
        PrintCL("Error: CL_COMPILER_NOT_AVAILABLE\n");
        break;
    case CL_MEM_OBJECT_ALLOCATION_FAILURE:
        PrintCL("Error: CL_MEM_OBJECT_ALLOCATION_FAILURE\n");
        break;
    case CL_OUT_OF_RESOURCES:
        PrintCL("Error: CL_OUT_OF_RESOURCES\n");
        break;
    case CL_OUT_OF_HOST_MEMORY:
        PrintCL("Error: CL_OUT_OF_HOST_MEMORY\n");
        break;
    case CL_PROFILING_INFO_NOT_AVAILABLE:
        PrintCL("Error: CL_PROFILING_INFO_NOT_AVAILABLE\n");
        break;
    case CL_MEM_COPY_OVERLAP:
        PrintCL("Error: CL_MEM_COPY_OVERLAP\n");
        break;
    case CL_IMAGE_FORMAT_MISMATCH:
        PrintCL("Error: CL_IMAGE_FORMAT_MISMATCH\n");
        break;
    case CL_IMAGE_FORMAT_NOT_SUPPORTED:
        PrintCL("Error: CL_IMAGE_FORMAT_NOT_SUPPORTED\n");
        break;
    case CL_BUILD_PROGRAM_FAILURE:
        PrintCL("Error: CL_BUILD_PROGRAM_FAILURE\n");
        break;
    case CL_MAP_FAILURE:
        PrintCL("Error: CL_MAP_FAILURE\n");
        break;
    case CL_MISALIGNED_SUB_BUFFER_OFFSET:
        PrintCL("Error: CL_MISALIGNED_SUB_BUFFER_OFFSET\n");
        break;
    case CL_EXEC_STATUS_ERROR_FOR_EVENTS_IN_WAIT_LIST:
        PrintCL("Error: CL_EXEC_STATUS_ERROR_FOR_EVENTS_IN_WAIT_LIST\n");
        break;
    case CL_COMPILE_PROGRAM_FAILURE:
        PrintCL("Error: CL_COMPILE_PROGRAM_FAILURE\n");
        break;
    case CL_LINKER_NOT_AVAILABLE:
        PrintCL("Error: CL_LINKER_NOT_AVAILABLE\n");
        break;
    case CL_LINK_PROGRAM_FAILURE:
        PrintCL("Error: CL_LINK_PROGRAM_FAILURE\n");
        break;
    case CL_DEVICE_PARTITION_FAILED:
        PrintCL("Error: CL_DEVICE_PARTITION_FAILED\n");
        break;
    case CL_KERNEL_ARG_INFO_NOT_AVAILABLE:
        PrintCL("Error: CL_KERNEL_ARG_INFO_NOT_AVAILABLE\n");
        break;
    case CL_INVALID_VALUE:
        PrintCL("Error: CL_INVALID_VALUE\n");
        break;
    case CL_INVALID_DEVICE_TYPE:
        PrintCL("Error: CL_INVALID_DEVICE_TYPE\n");
        break;
    case CL_INVALID_PLATFORM:
        PrintCL("Error: CL_INVALID_PLATFORM\n");
        break;
    case CL_INVALID_DEVICE:
        PrintCL("Error: CL_INVALID_DEVICE\n");
        break;
    case CL_INVALID_CONTEXT:
        PrintCL("Error: CL_INVALID_CONTEXT\n");
        break;
    case CL_INVALID_QUEUE_PROPERTIES:
        PrintCL("Error: CL_INVALID_QUEUE_PROPERTIES\n");
        break;
    case CL_INVALID_COMMAND_QUEUE:
        PrintCL("Error: CL_INVALID_COMMAND_QUEUE\n");
        break;
    case CL_INVALID_HOST_PTR:
        PrintCL("Error: CL_INVALID_HOST_PTR\n");
        break;
    case CL_INVALID_MEM_OBJECT:
        PrintCL("Error: CL_INVALID_MEM_OBJECT\n");
        break;
    case CL_INVALID_IMAGE_FORMAT_DESCRIPTOR:
        PrintCL("Error: CL_INVALID_IMAGE_FORMAT_DESCRIPTOR\n");
        break;
    case CL_INVALID_IMAGE_SIZE:
        PrintCL("Error: CL_INVALID_IMAGE_SIZE\n");
        break;
    case CL_INVALID_SAMPLER:
        PrintCL("Error: CL_INVALID_SAMPLER\n");
        break;
    case CL_INVALID_BINARY:
        PrintCL("Error: CL_INVALID_BINARY\n");
        break;
    case CL_INVALID_BUILD_OPTIONS:
        PrintCL("Error: CL_INVALID_BUILD_OPTIONS\n");
        break;
    case CL_INVALID_PROGRAM:
        PrintCL("Error: CL_INVALID_PROGRAM\n");
        break;
    case CL_INVALID_PROGRAM_EXECUTABLE:
        PrintCL("Error: CL_INVALID_PROGRAM_EXECUTABLE\n");
        break;
    case CL_INVALID_KERNEL_NAME:
        PrintCL("Error: CL_INVALID_KERNEL_NAME\n");
        break;
    case CL_INVALID_KERNEL_DEFINITION:
        PrintCL("Error: CL_INVALID_KERNEL_DEFINITION\n");
        break;
    case CL_INVALID_KERNEL:
        PrintCL("Error: CL_INVALID_KERNEL\n");
        break;
    case CL_INVALID_ARG_INDEX:
        PrintCL("Error: CL_INVALID_ARG_INDEX\n");
        break;
    case CL_INVALID_ARG_VALUE:
        PrintCL("Error: CL_INVALID_ARG_VALUE\n");
        break;
    case CL_INVALID_ARG_SIZE:
        PrintCL("Error: CL_INVALID_ARG_SIZE\n");
        break;
    case CL_INVALID_KERNEL_ARGS:
        PrintCL("Error: CL_INVALID_KERNEL_ARGS\n");
        break;
    case CL_INVALID_WORK_DIMENSION:
        PrintCL("Error: CL_INVALID_WORK_DIMENSION\n");
        break;
    case CL_INVALID_WORK_GROUP_SIZE:
        PrintCL("Error: CL_INVALID_WORK_GROUP_SIZE\n");
        break;
    case CL_INVALID_WORK_ITEM_SIZE:
        PrintCL("Error: CL_INVALID_WORK_ITEM_SIZE\n");
        break;
    case CL_INVALID_GLOBAL_OFFSET:
        PrintCL("Error: CL_INVALID_GLOBAL_OFFSET\n");
        break;
    case CL_INVALID_EVENT_WAIT_LIST:
        PrintCL("Error: CL_INVALID_EVENT_WAIT_LIST\n");
        break;
    case CL_INVALID_EVENT:
        PrintCL("Error: CL_INVALID_EVENT\n");
        break;
    case CL_INVALID_OPERATION:
        PrintCL("Error: CL_INVALID_OPERATION\n");
        break;
    case CL_INVALID_GL_OBJECT:
        PrintCL("Error: CL_INVALID_GL_OBJECT\n");
        break;
    case CL_INVALID_BUFFER_SIZE:
        PrintCL("Error: CL_INVALID_BUFFER_SIZE\n");
        break;
    case CL_INVALID_MIP_LEVEL:
        PrintCL("Error: CL_INVALID_MIP_LEVEL\n");
        break;
    case CL_INVALID_GLOBAL_WORK_SIZE:
        PrintCL("Error: CL_INVALID_GLOBAL_WORK_SIZE\n");
        break;
    case CL_INVALID_PROPERTY:
        PrintCL("Error: CL_INVALID_PROPERTY\n");
        break;
    case CL_INVALID_IMAGE_DESCRIPTOR:
        PrintCL("Error: CL_INVALID_IMAGE_DESCRIPTOR\n");
        break;
    case CL_INVALID_COMPILER_OPTIONS:
        PrintCL("Error: CL_INVALID_COMPILER_OPTIONS\n");
        break;
    case CL_INVALID_LINKER_OPTIONS:
        PrintCL("Error: CL_INVALID_LINKER_OPTIONS\n");
        break;
    case CL_INVALID_DEVICE_PARTITION_COUNT:
        PrintCL("Error: CL_INVALID_DEVICE_PARTITION_COUNT\n");
        break;
    case CL_INVALID_PIPE_SIZE:
        PrintCL("Error: CL_INVALID_PIPE_SIZE\n");
        break;
    case CL_INVALID_DEVICE_QUEUE:
        PrintCL("Error: CL_INVALID_DEVICE_QUEUE\n");
        break;
    default:
        PrintCL("Error: UKNOWN 0x%X\n", error);
        break;
    }
}

//====================================== Framework Common Interfaces : OpenCL Compute  ==========================================

COpenCL::COpenCL()
{
    _device_id = nullptr;

    init_opencl();
}

COpenCL::~COpenCL()
{
    for (auto& program : _program_cache)
    {
        clReleaseProgram(program.second);
    }
    _program_cache.clear();

    for (cl_command_queue queue : _command_queues)
    {
        clReleaseCommandQueue(queue);
    }
    _command_queues.clear();

    clReleaseContext(_opencl_context);
    _opencl_context = nullptr;

    clReleaseDevice(_device_id);
    _device_id = nullptr;
}

void CL_CALLBACK opencl_context_error(const char* errinfo, const void* private_info, size_t cb, void* user_data)
{
    OutputDebugStringA(errinfo);
}

void COpenCL::init_opencl()
{
    cl_int result = CL_SUCCESS;

    cl_platform_id platforms[MAX_PLATFORMS]{};
    cl_uint        num_platforms = 0;

    result = clGetPlatformIDs(MAX_PLATFORMS, platforms, &num_platforms);

    for (cl_uint i = 0; i < num_platforms; i++)
    {
        cl_device_id device = nullptr;

        result = clGetDeviceIDs(platforms[i], CL_DEVICE_TYPE_GPU, 1, &device, nullptr);
        if (result == CL_SUCCESS)
        {
            _device_id = device;
            break;
        }

    }

    char device_name[256]{};
    char device_vendor[256]{};
    char opencl_version[256]{};
    char driver_version[256]{};
    
    if (clGetDeviceInfo(_device_id, CL_DEVICE_NAME, sizeof(device_name), &device_name, nullptr) == CL_SUCCESS)
        _device_name = device_name;
    
    if (clGetDeviceInfo(_device_id, CL_DEVICE_VENDOR, sizeof(device_vendor), &device_vendor, nullptr) == CL_SUCCESS)
        _device_vendor = device_vendor;
    
    if (clGetDeviceInfo(_device_id, CL_DEVICE_OPENCL_C_VERSION, sizeof(opencl_version), &opencl_version, nullptr) == CL_SUCCESS)
        _opencl_version = opencl_version;
    
    if (clGetDeviceInfo(_device_id, CL_DRIVER_VERSION, sizeof(driver_version), &driver_version, nullptr) == CL_SUCCESS)
        _driver_version = driver_version;

    cl_uint device_compute_units = 0;

    if (clGetDeviceInfo(_device_id, CL_DEVICE_MAX_COMPUTE_UNITS, sizeof(device_compute_units), &device_compute_units, nullptr) == CL_SUCCESS)
        _num_compute_units = device_compute_units;

    _opencl_context = clCreateContext(nullptr, 1, &_device_id, &opencl_context_error, nullptr, &result);
}

float COpenCL::GetProcessElapsedTimeMS()
{
    return 0;
}

float COpenCL::GetMTxPerSec()
{
    return 0;
}

int COpenCL::GetBlockSize()
{
    return 0;
}

int COpenCL::GetMaxUCores()
{
    return 0;
}

const char* COpenCL::GetDeviceName()
{
    return "";
}

const char* COpenCL::GetVersion()
{
    return "";
}

long get_file_size(FILE* file)
{
    long tell = ftell(file);
    if (fseek(file, 0, SEEK_END) != 0)
        return 0;
    long size = ftell(file);
    fseek(file, tell, SEEK_SET);

    return size;
}

cl_program COpenCL::compile_program(const std::string& path, bool force_rebuild)
{
    std::lock_guard<std::mutex> lock(_program_cache_mutex);

    if (!force_rebuild && _program_cache.count(path) != 0)
        return _program_cache[path];

    std::string compile_options = "-cl-denorms-are-zero -I \"" + CMP_ResolveInstallPath("./compressonator/plugins/compute") + "\"";

    std::string cached_path = binary_cache_file_path(path);

    force_rebuild = force_rebuild || cmp_recompile_shader(path, cached_path);
    
    cl_int     result          = CL_SUCCESS;
    cl_program created_program = nullptr;

    std::string source_file;
    FILE* source_file_handle = fopen(path.c_str(), "rb");
    if (!source_file_handle)
    {
        return nullptr;
    }
    source_file.resize(get_file_size(source_file_handle));

    if (fread(&source_file[0], 1, source_file.size(), source_file_handle) != source_file.size())
    {
        return nullptr;
    }
    fclose(source_file_handle);
    source_file_handle = nullptr;

    FILE* binary_file = fopen(cached_path.c_str(), "rb");
    if (!force_rebuild && binary_file)
    {
        OpenCLBinary_Header header;
        if (fread(&header, sizeof(OpenCLBinary_Header), 1, binary_file) != 1 || header.version != 1)
        {
            fclose(binary_file);
            binary_file = nullptr;
        }
        else
        {
            const long cached_size = get_file_size(binary_file) - sizeof(OpenCLBinary_Header);

            if (cached_size > 0)
            {
                std::vector<char> cached_file;
                cached_file.resize(cached_size);

                fseek(binary_file, sizeof(OpenCLBinary_Header), SEEK_SET);

                if (fread(cached_file.data(), cached_size, 1, binary_file) == 1)
                {

                    CRC32 crc;
                    crc.ProcessBuffer(cached_file.data(), static_cast<int>(cached_file.size()), 1);
                    crc.ProcessBuffer(source_file.data(), static_cast<int>(source_file.size()), 1);

                    if (header.crc32 == crc.GetCRC())
                    {
                        // LOAD OPENCL BINARY

                        size_t         size          = cached_file.size();
                        const unsigned char* cached_data   = reinterpret_cast<unsigned char*>(cached_file.data());
                        cl_int         binary_status = CL_SUCCESS;

                        created_program = clCreateProgramWithBinary(_opencl_context, 1, &_device_id, &size, &cached_data, &binary_status, &result);

                        result = clBuildProgram(created_program, 1, &_device_id, nullptr, nullptr, nullptr);
                    }
                
                }
            }
        }
    }
    if (binary_file)
    {
        fclose(binary_file);
        binary_file = nullptr;
    }

    if (!created_program)
    {
        // compile from source and save

        const char* source = source_file.data();
        const size_t source_size = source_file.size();
        created_program = clCreateProgramWithSource(_opencl_context, 1, &source, &source_size, &result);

        if (result != CL_SUCCESS)
        {
            return nullptr;
        }

        result = clBuildProgram(created_program, 1, &_device_id, compile_options.c_str(), nullptr, nullptr);

        if (result != CL_SUCCESS)
        {

            char message[4096]{};
            result = clGetProgramBuildInfo(created_program, _device_id, CL_PROGRAM_BUILD_LOG, sizeof(message), message, nullptr);
            if (result == CL_SUCCESS)
            {
                PrintCL(message);
            }

            return nullptr;
        }

        size_t compiled_size = 0;
        std::vector<char> compiled_shader;
        result = clGetProgramInfo(created_program, CL_PROGRAM_BINARY_SIZES, sizeof(compiled_size), &compiled_size, nullptr);
        compiled_shader.resize(compiled_size);
        char* data = compiled_shader.data();
        result = clGetProgramInfo(created_program, CL_PROGRAM_BINARIES, sizeof(char*), &data, nullptr);

        binary_file = fopen(cached_path.c_str(), "wb");
        if (binary_file)
        {
            CRC32 crc;
            crc.ProcessBuffer(compiled_shader.data(), compiled_shader.size(), 1);
            crc.ProcessBuffer(source_file.data(), source_file.size(), 1);

            OpenCLBinary_Header header{};
            header.version = 1;
            header.crc32 = crc.GetCRC();

            fwrite(&header, sizeof(OpenCLBinary_Header), 1, binary_file);
            fwrite(compiled_shader.data(), compiled_shader.size(), 1, binary_file);
            fclose(binary_file);
            binary_file = nullptr;
        }


    }

    if (created_program)
    {
        if (_program_cache.count(path) != 0)
        {
            clReleaseProgram(_program_cache[path]);
        }

        _program_cache[path] = created_program;
    }

    return created_program;


}

CMP_ERROR COpenCL::Compress(KernelOptions* kernelOptions, MipSet& srcTexture, MipSet& destTexture, CMP_Feedback_Proc pFeedback, ComputeOptions* CLOptions)
{
    Source_Info source_info{};

    cl_uint width_in_blocks = 0;
    cl_uint height_in_blocks = 0;

    if (destTexture.m_nBlockWidth > 0)
    {
        width_in_blocks = (cl_uint)srcTexture.dwWidth / destTexture.m_nBlockWidth;
    }
    else
    {
        return CMP_ERR_GENERIC;
    }
    if (destTexture.m_nBlockHeight > 0)
    {
        height_in_blocks = (cl_uint)srcTexture.dwHeight / destTexture.m_nBlockHeight;
    }
    else
    {
        return CMP_ERR_GENERIC;
    }
    source_info.m_src_height       = srcTexture.dwHeight;
    source_info.m_src_width        = srcTexture.dwWidth;
    source_info.m_width_in_blocks  = width_in_blocks;
    source_info.m_height_in_blocks = height_in_blocks;
    source_info.m_fquality         = kernelOptions->fquality;


    cl_program program = compile_program(kernelOptions->srcfile, CLOptions->force_rebuild);
    cl_context context = _opencl_context;
    cl_int result = CL_SUCCESS;

    cl_mem device_source_buffer = clCreateBuffer(context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, srcTexture.dwDataSize, srcTexture.pData, &result);
    cl_mem source_info_buffer   = clCreateBuffer(context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof(Source_Info), &source_info, &result);
    cl_mem destination_buffer   = clCreateBuffer(context, CL_MEM_WRITE_ONLY, destTexture.dwDataSize, nullptr, &result);

    cl_kernel kernel = clCreateKernel(program, "CMP_GPUEncoder", &result);

    result = clSetKernelArg(kernel, KERNEL_ARG_SOURCE, sizeof(device_source_buffer), &device_source_buffer);
    result = clSetKernelArg(kernel, KERNEL_ARG_DESTINATION, sizeof(destination_buffer), &destination_buffer);
    result = clSetKernelArg(kernel, KERNEL_ARG_SOURCEINFO, sizeof(source_info_buffer), &source_info_buffer);

    cl_command_queue command_queue = get_command_queue();

    cl_mem encoder_buffer = clCreateBuffer(context, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, kernelOptions->size, kernelOptions->data, &result);

    result = clSetKernelArg(kernel, KERNEL_ARG_ENCODE, sizeof(encoder_buffer), &encoder_buffer);

    size_t local_work_size[]  = {8, 8};
    size_t global_work_size[] = {8, 8};

    // Check for images < 64x64
    if (width_in_blocks >= 8)
    {
        global_work_size[0] = ((width_in_blocks + local_work_size[0] - 1) / local_work_size[0]) * local_work_size[0];
    }
    else
    {
        local_work_size[0]  = 1;
        global_work_size[0] = width_in_blocks;
    }
    if (height_in_blocks >= 8)
    {
        global_work_size[1] = ((height_in_blocks + local_work_size[1] - 1) / local_work_size[1]) * local_work_size[1];
    }
    else
    {
        local_work_size[1]  = 1;
        global_work_size[1] = height_in_blocks;
    }

    result = clEnqueueNDRangeKernel(command_queue, kernel, 2, nullptr, global_work_size, local_work_size, 0, nullptr, nullptr);
    result = clEnqueueReadBuffer(command_queue, destination_buffer, CL_FALSE, 0, destTexture.dwDataSize, destTexture.pData, 0, nullptr, nullptr);
    result = clFinish(command_queue);


    release_command_queue(command_queue);

    clReleaseKernel(kernel);

    clReleaseMemObject(device_source_buffer);
    clReleaseMemObject(source_info_buffer);
    clReleaseMemObject(destination_buffer);
    clReleaseMemObject(encoder_buffer);

    return CMP_OK;
}
