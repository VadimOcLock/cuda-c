#include <iostream>
#include <cuda.h>
#include <cmath>
#include <cstdlib>
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

#define DIM 1024
#define rnd(x) (x * rand() / RAND_MAX)
#define INF 2e10f
#define SPHERES 40

// Обёртка для проверки ошибок CUDA
void wrap(cudaError_t err, const char *msg = nullptr)
{
    if (err != cudaSuccess)
    {
        std::cerr << "CUDA error";
        if (msg)
            std::cerr << " (" << msg << ")";
        std::cerr << ": " << cudaGetErrorString(err) << std::endl;
        exit(1);
    }
}

// Структура сферы
struct Sphere
{
    float r, g, b;
    float radius;
    float x, y, z;

    __device__ float hit(float ox, float oy, float *n)
    {
        float dx = ox - x;
        float dy = oy - y;
        if (dx * dx + dy * dy < radius * radius)
        {
            float dz = sqrtf(radius * radius - dx * dx - dy * dy);
            *n = dz / radius;
            return dz + z;
        }
        return -INF;
    }
};

// Константная память на устройстве
__constant__ Sphere s[SPHERES];
__constant__ float3 backgroundColor;

// Основное ядро CUDA
__global__ void kernel(unsigned char *ptr)
{
    int x = threadIdx.x + blockIdx.x * blockDim.x;
    int y = threadIdx.y + blockIdx.y * blockDim.y;
    int offset = (x + y * blockDim.x * gridDim.x) * 4;

    float ox = (x - DIM / 2);
    float oy = (y - DIM / 2);

    float r = backgroundColor.x;
    float g = backgroundColor.y;
    float b = backgroundColor.z;
    float maxz = -INF;

    for (int i = 0; i < SPHERES; i++)
    {
        float n;
        float t = s[i].hit(ox, oy, &n);
        if (t > maxz)
        {
            float fscale = n;
            r = s[i].r * fscale;
            g = s[i].g * fscale;
            b = s[i].b * fscale;
            maxz = t;
        }
    }

    ptr[offset + 0] = (int)(r * 255);
    ptr[offset + 1] = (int)(g * 255);
    ptr[offset + 2] = (int)(b * 255);
    ptr[offset + 3] = 255;
}

int main()
{
    // srand(1234);
    srand(time(NULL));

    float R = 255, G = 255, B = 255; 
    float3 h_background = make_float3(R / 255.0f, G / 255.0f, B / 255.0f);

    unsigned char *dev_bitmap;
    unsigned char *bitmap = (unsigned char *)malloc(DIM * DIM * 4);

    cudaEvent_t start, stop;
    wrap(cudaEventCreate(&start), "create start");
    wrap(cudaEventCreate(&stop), "create stop");
    wrap(cudaEventRecord(start, 0), "record start");

    wrap(cudaMalloc((void **)&dev_bitmap, DIM * DIM * 4), "cudaMalloc dev_bitmap");
    wrap(cudaMemcpyToSymbol(backgroundColor, &h_background, sizeof(float3)), "copy background color");

    // Генерация сфер
    Sphere *temp_s = (Sphere *)malloc(sizeof(Sphere) * SPHERES);
    for (int i = 0; i < SPHERES; i++)
    {
        temp_s[i].r = rnd(1.0f);
        temp_s[i].g = rnd(1.0f);
        temp_s[i].b = rnd(1.0f);
        temp_s[i].x = rnd(1000.0f) - 500;
        temp_s[i].y = rnd(1000.0f) - 500;
        temp_s[i].z = rnd(1000.0f) - 500;
        temp_s[i].radius = rnd(100.0f) + 20;
    }
    wrap(cudaMemcpyToSymbol(s, temp_s, sizeof(Sphere) * SPHERES), "copy spheres");
    free(temp_s);

    dim3 grids(DIM / 16, DIM / 16);
    dim3 threads(16, 16);
    kernel<<<grids, threads>>>(dev_bitmap);
    wrap(cudaGetLastError(), "kernel launch");

    wrap(cudaMemcpy(bitmap, dev_bitmap, DIM * DIM * 4, cudaMemcpyDeviceToHost), "copy bitmap");

    wrap(cudaEventRecord(stop, 0), "record stop");
    wrap(cudaEventSynchronize(stop), "sync stop");
    float elapsedTime;
    wrap(cudaEventElapsedTime(&elapsedTime, start, stop), "elapsed time");
    printf("Render time: %.1f ms\n", elapsedTime);

    const char *filename = "raytrace_colored_bg.png";
    if (stbi_write_png(filename, DIM, DIM, 4, bitmap, DIM * 4))
        printf("Saved image as %s\n", filename);
    else
        printf("Failed to save PNG image!\n");

    wrap(cudaEventDestroy(start), "destroy start");
    wrap(cudaEventDestroy(stop), "destroy stop");
    wrap(cudaFree(dev_bitmap), "cudaFree");
    free(bitmap);

    printf("Done.\n");
    return 0;
}
