#include <iostream>
#include <cuda_runtime.h>

int main()
{
    int count = 0;
    cudaError_t err;

    err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess)
    {
        std::cerr << "cudaGetDeviceCount err code: " << static_cast<int>(err) << std::endl;
        const char *msg = cudaGetErrorString(err);
        if (msg)
            std::cerr << "cudaGetDeviceCount err message: " << msg << std::endl;
        else
            std::cerr << "cudaGetDeviceCount err message: (null)" << std::endl;
        return 1;
    }

    std::cout << "CUDA devices found: " << count << std::endl;

    for (int i = 0; i < count; i++)
    {
        cudaDeviceProp prop;
        cudaGetDeviceProperties(&prop, i);

        std::cout << "\n==== Device " << i << " ====\n";
        std::cout << "Name: " << prop.name << std::endl;

        std::cout << "UUID: ";
        for (int j = 0; j < 16; j++)
            printf("%02x", prop.uuid.bytes[j]);
        std::cout << std::endl;

        std::cout << "Total global memory: "
                  << static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0)
                  << " GB" << std::endl;

        std::cout << "Total constant memory: "
                  << prop.totalConstMem / 1024 << " KB" << std::endl;

        std::cout << "Warp size: " << prop.warpSize << " threads" << std::endl;
        std::cout << "Shared memory per block: "
                  << prop.sharedMemPerBlock / 1024 << " KB" << std::endl;
        std::cout << "Registers per block: " << prop.regsPerBlock << std::endl;

        std::cout << "Max threads per block: " << prop.maxThreadsPerBlock << std::endl;
        std::cout << "Max block dimensions: ["
                  << prop.maxThreadsDim[0] << ", "
                  << prop.maxThreadsDim[1] << ", "
                  << prop.maxThreadsDim[2] << "]" << std::endl;

        std::cout << "Max grid size: ["
                  << prop.maxGridSize[0] << ", "
                  << prop.maxGridSize[1] << ", "
                  << prop.maxGridSize[2] << "]" << std::endl;

        std::cout << "Multiprocessor count: " << prop.multiProcessorCount << std::endl;
        std::cout << "Max threads per multiprocessor: " << prop.maxThreadsPerMultiProcessor << std::endl;

        std::cout << "Compute capability: " << prop.major << "." << prop.minor << std::endl;
        std::cout << "ECC enabled: " << (prop.ECCEnabled ? "Yes" : "No") << std::endl;
        std::cout << "Unified addressing: " << (prop.unifiedAddressing ? "Yes" : "No") << std::endl;
        std::cout << "Managed memory supported: " << (prop.managedMemory ? "Yes" : "No") << std::endl;

        std::cout << "PCI Bus ID: " << prop.pciBusID
                  << ", Device ID: " << prop.pciDeviceID
                  << ", Domain ID: " << prop.pciDomainID << std::endl;

        std::cout << "Memory bus width: " << prop.memoryBusWidth << " bits" << std::endl;
        std::cout << "L2 cache size: " << prop.l2CacheSize / 1024 << " KB" << std::endl;

        std::cout << "Concurrent kernels: " << (prop.concurrentKernels ? "Yes" : "No") << std::endl;
        std::cout << "Stream priorities supported: " << (prop.streamPrioritiesSupported ? "Yes" : "No") << std::endl;
        std::cout << "Can map host memory: " << (prop.canMapHostMemory ? "Yes" : "No") << std::endl;
        std::cout << "Integrated GPU: " << (prop.integrated ? "Yes" : "No") << std::endl;
        std::cout << "Async engine count: " << prop.asyncEngineCount << std::endl;

        std::cout << "========================================\n";
    }

    return 0;
}
