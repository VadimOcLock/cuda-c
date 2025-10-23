#include <iostream>
#include <cuda_runtime.h>

#define N 10

__global__ void add(int *a, int *b, int *c)
{
    int tId = blockIdx.x;
    if (tId < N)
    {
        c[tId] = a[tId] + b[tId];
    }
}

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

int main()
{
    int a[N], b[N], c[N];
    int *dev_a, *dev_b, *dev_c;

    wrap(cudaMalloc((void **)&dev_a, N * sizeof(int)), "cudaMalloc dev_a");
    wrap(cudaMalloc((void **)&dev_b, N * sizeof(int)), "cudaMalloc dev_b");
    wrap(cudaMalloc((void **)&dev_c, N * sizeof(int)), "cudaMalloc dev_c");

    for (int i = 0; i < N; i++)
    {
        a[i] = -i;
        b[i] = i * i;
    }

    wrap(cudaMemcpy(dev_a, a, N * sizeof(int), cudaMemcpyHostToDevice), "cudaMemcpy a->dev_a");
    wrap(cudaMemcpy(dev_b, b, N * sizeof(int), cudaMemcpyHostToDevice), "cudaMemcpy b->dev_b");

    add<<<N, 1>>>(dev_a, dev_b, dev_c);
    wrap(cudaGetLastError(), "kernel launch");
    wrap(cudaDeviceSynchronize(), "kernel sync");

    wrap(cudaMemcpy(c, dev_c, N * sizeof(int), cudaMemcpyDeviceToHost), "cudaMemcpy dev_c->c");

    for (int i = 0; i < N; i++)
    {
        printf("c[%d] = %d + %d = %d\n", i, a[i], b[i], c[i]);
    }

    wrap(cudaFree(dev_a), "cudaFree dev_a");
    wrap(cudaFree(dev_b), "cudaFree dev_b");
    wrap(cudaFree(dev_c), "cudaFree dev_c");

    return 0;
}
