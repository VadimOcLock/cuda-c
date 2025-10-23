#include <iostream>
#include <cuda_runtime.h>

#define imin(a, b) (a < b ? a : b)
#define sum_squares(x) (x * (x + 1) * (2 * x + 1) / 6)

const int N = 33 * 1024;
const int threadsPerBlock = 256;
const int blocksPerGrid = imin(32, (N + threadsPerBlock - 1) / threadsPerBlock);

void wrap(cudaError_t err, const char *msg = nullptr)
{
    if (err != cudaSuccess)
    {
        std::cerr << "CUDA error";
        if (msg)
            std::cerr << " (" << msg << ")";
        std::cerr << ": " << cudaGetErrorString(err) << std::endl;
    }
}

__global__ void dot(float *a, float *b, float *c)
{
    __shared__ float cache[threadsPerBlock];
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    int cacheIndex = threadIdx.x;

    float temp = 0;
    while (tid < N)
    {
        temp += a[tid] * b[tid];
        tid += blockDim.x * gridDim.x;
    }

    cache[cacheIndex] = temp;
    __syncthreads();

    int i = blockDim.x / 2;
    while (i != 0)
    {
        if (cacheIndex < i)
        {
            cache[cacheIndex] += cache[cacheIndex + i];
        }
        __syncthreads();
        i /= 2;
    }

    if (cacheIndex == 0)
    {
        c[blockIdx.x] = cache[0];
    }
}

int main()
{
    float *a, *b, c, *partial_c;
    float *dev_a, *dev_b, *dev_partial_c;

    a = (float *)malloc(N * sizeof(float));
    b = (float *)malloc(N * sizeof(float));
    partial_c = (float *)malloc(blocksPerGrid * sizeof(float));

    wrap(cudaMalloc((void **)&dev_a, N * sizeof(float)), "cuda malloc dev_a");
    wrap(cudaMalloc((void **)&dev_b, N * sizeof(float)), "cuda malloc dev_b");
    wrap(cudaMalloc((void **)&dev_partial_c, blocksPerGrid * sizeof(float)), "cuda malloc dev_partial_c");

    printf("success cudaMalloc\n");

    for (int i = 0; i < N; i++)
    {
        a[i] = i;
        b[i] = i * 2;
    }

    wrap(cudaMemcpy(dev_a, a, N * sizeof(float), cudaMemcpyHostToDevice), "cudaMemcpy dev_a");
    wrap(cudaMemcpy(dev_b, b, N * sizeof(float), cudaMemcpyHostToDevice), "cudaMemcpy dev_b");

    printf("success cudaMemcpy\n");

    dot<<<blocksPerGrid, threadsPerBlock>>>(dev_a, dev_b, dev_partial_c);
    wrap(cudaGetLastError(), "kernel launch");
    wrap(cudaDeviceSynchronize(), "kernel execution");

    printf("success dot func\n");

    wrap(cudaMemcpy(partial_c, dev_partial_c, blocksPerGrid * sizeof(float), cudaMemcpyDeviceToHost), "cuda memcpy dev_partial_c");

    printf("success cudaMemcpy partial_c\n");

    c = 0;
    for (int i = 0; i < blocksPerGrid; i++)
    {
        c += partial_c[i];
    }

    printf("success CPU calculate\n");

    printf("GPU value: %.6g = %.6g\n", c, 2 * sum_squares((float)(N - 1)));

    cudaFree(dev_a);
    cudaFree(dev_b);
    cudaFree(dev_partial_c);

    free(a);
    free(b);
    free(partial_c);

    printf("success memory free\n");

    return 0;
}