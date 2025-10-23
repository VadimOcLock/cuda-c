// heat_modern.cu
// Современная реализация примера "теплообмен" (альтернатива примерам из книги).
// Использует cudaTextureObject_t вместо устаревших texture<> и cudaBindTexture.
// Сохраняет результат как PNG (stb_image_write).

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <iostream>
#include <cstring>
#include <cuda_runtime.h>

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

#define DIM 1024
#define MAX_TEMP 1.0f
#define MIN_TEMP 0.0001f
#define SPEED 0.25f

// Обёртка для проверки ошибок CUDA — используй её для всех вызовов API
void wrap(cudaError_t err, const char *msg = nullptr)
{
    if (err != cudaSuccess)
    {
        std::cerr << "CUDA error";
        if (msg) std::cerr << " (" << msg << ")";
        std::cerr << ": " << cudaGetErrorString(err) << std::endl;
        exit(1);
    }
}

// -----------------------------
// Функция создания texture object для линейного буфера float
// devPtr: указатель на device-память
// sizeInBytes: размер в байтах
// -----------------------------
cudaTextureObject_t makeTextureObjectFromLinear(float *devPtr, size_t sizeInBytes)
{
    cudaResourceDesc resDesc;
    std::memset(&resDesc, 0, sizeof(resDesc));
    resDesc.resType = cudaResourceTypeLinear;
    resDesc.res.linear.devPtr = devPtr;
    resDesc.res.linear.desc = cudaCreateChannelDesc<float>(); // формат элементов
    resDesc.res.linear.sizeInBytes = sizeInBytes;

    cudaTextureDesc texDesc;
    std::memset(&texDesc, 0, sizeof(texDesc));
    texDesc.addressMode[0] = cudaAddressModeClamp; // граничные условия: clamp
    texDesc.filterMode = cudaFilterModePoint;      // точечная выборка
    texDesc.readMode = cudaReadModeElementType;    // читаем элемента типа float
    texDesc.normalizedCoords = 0;                  // не нормализованные координаты

    cudaTextureObject_t tex = 0;
    wrap(cudaCreateTextureObject(&tex, &resDesc, &texDesc, nullptr), "createTextureObject");

    return tex;
}

// -----------------------------
// Кернел: копирует "постоянные" значения (источники) из texture constSrc в iptr
// Если значение константы != 0, то оно перезаписывает iptr[offset]
// Эта логика повторяет поведение copy_const_kernel из книги.
// -----------------------------
__global__ void copy_const_kernel(float *iptr, cudaTextureObject_t texConst)
{
    int x = threadIdx.x + blockIdx.x * blockDim.x;
    int y = threadIdx.y + blockIdx.y * blockDim.y;
    if (x >= DIM || y >= DIM) return;
    int offset = x + y * DIM;

    float c = tex1Dfetch<float>(texConst, offset);
    if (c != 0.0f)
        iptr[offset] = c;
}

// -----------------------------
// Кернел: один шаг диффузии (blend)
// Читает соседей из переданного texture object srcTex (1D fetch по индексу)
// Пишет результат в dst (обычная global memory)
// -----------------------------
__global__ void blend_kernel(float *dst, cudaTextureObject_t srcTex)
{
    int x = threadIdx.x + blockIdx.x * blockDim.x;
    int y = threadIdx.y + blockIdx.y * blockDim.y;
    if (x >= DIM || y >= DIM) return;
    int offset = x + y * DIM;

    int left = (x == 0) ? offset : offset - 1;
    int right = (x == DIM - 1) ? offset : offset + 1;
    int top = (y == 0) ? offset : offset - DIM;
    int bottom = (y == DIM - 1) ? offset : offset + DIM;

    // читаем значения (через tex1Dfetch читаем float элемент)
    float t = tex1Dfetch<float>(srcTex, top);
    float l = tex1Dfetch<float>(srcTex, left);
    float c = tex1Dfetch<float>(srcTex, offset);
    float r = tex1Dfetch<float>(srcTex, right);
    float b = tex1Dfetch<float>(srcTex, bottom);

    dst[offset] = c + SPEED * (t + b + r + l - 4.0f * c);
}

// -----------------------------
// Кернел: преобразует массив float (температуры) в RGB изображение (uint8)
// Здесь используем 3 канала (RGB). Цветовая схема: от синего к красному.
// -----------------------------
__global__ void float_to_color(unsigned char *bitmap, float *src)
{
    int x = threadIdx.x + blockIdx.x * blockDim.x;
    int y = threadIdx.y + blockIdx.y * blockDim.y;
    if (x >= DIM || y >= DIM) return;
    int offset = x + y * DIM;

    float v = src[offset];
    // ограничиваем значение
    v = fminf(fmaxf(v, MIN_TEMP), MAX_TEMP);
    // нормализация к 0..1
    float n = (v - MIN_TEMP) / (MAX_TEMP - MIN_TEMP);
    int c = (int)(255.0f * n);
    // Для визуализации: красный увеличивается с n, синий уменьшается
    bitmap[offset * 3 + 0] = (unsigned char)c;           // R
    bitmap[offset * 3 + 1] = 0;                         // G
    bitmap[offset * 3 + 2] = (unsigned char)(255 - c);  // B
}

// -----------------------------
// main — готовит данные, запускает итерации, сохраняет PNG
// -----------------------------
int main()
{
    // Параметры памяти
    size_t floats = (size_t)DIM * (size_t)DIM;
    size_t sizeBytes = floats * sizeof(float);
    size_t imageBytes = (size_t)DIM * (size_t)DIM * 3; // RGB

    // Выделяем device-буферы (in, out, const)
    float *dev_in = nullptr;
    float *dev_out = nullptr;
    float *dev_const = nullptr;

    wrap(cudaMalloc((void **)&dev_in, sizeBytes), "cudaMalloc dev_in");
    wrap(cudaMalloc((void **)&dev_out, sizeBytes), "cudaMalloc dev_out");
    wrap(cudaMalloc((void **)&dev_const, sizeBytes), "cudaMalloc dev_const");

    // Подготовим host-буфер с начальными условиями (как в книге)
    float *h_temp = (float *)malloc(sizeBytes);
    if (!h_temp) { std::cerr << "malloc failed\n"; return 1; }

    // Инициализация: по умолчанию 0
    for (size_t i = 0; i < floats; ++i) h_temp[i] = 0.0f;

    // Пример: прямоугольник горячих точек
    for (int y = 300; y < 600; ++y)
        for (int x = 300; x < 601; ++x)
            h_temp[x + y * DIM] = MAX_TEMP;

    // Некоторое количество отдельных "источников" / холодных точек (как в книге)
    h_temp[DIM * 100 + 100] = (MAX_TEMP + MIN_TEMP) / 2.0f;
    h_temp[DIM * 700 + 100] = MIN_TEMP;
    h_temp[DIM * 300 + 300] = MIN_TEMP;
    h_temp[DIM * 200 + 700] = MIN_TEMP;
    for (int y = 800; y < 900; ++y)
        for (int x = 400; x < 500; ++x)
            h_temp[x + y * DIM] = MIN_TEMP;

    // Копируем константы (источники) на dev_const
    wrap(cudaMemcpy(dev_const, h_temp, sizeBytes, cudaMemcpyHostToDevice), "memcpy dev_const");

    // Инициализируем dev_in — стартовое поле (в примере книги некоторые участки установлены в MAX_TEMP)
    // Для простоты скопируем тот же h_temp
    wrap(cudaMemcpy(dev_in, h_temp, sizeBytes, cudaMemcpyHostToDevice), "memcpy dev_in");

    // dev_out можно заполнить нулями
    wrap(cudaMemset(dev_out, 0, sizeBytes), "memset dev_out");

    // Создаём texture object для const (он не меняется — можно создать один раз)
    cudaTextureObject_t texConst = makeTextureObjectFromLinear(dev_const, sizeBytes);

    // Параметры запуска
    dim3 threads(16, 16);
    dim3 blocks( (DIM + threads.x - 1) / threads.x, (DIM + threads.y - 1) / threads.y );

    // Итерации (количество шагов диффузии)
    const int iterations = 200; // можешь изменить
    bool flip = true; // будем чередовать in/out (двойной буфер)

    for (int it = 0; it < iterations; ++it)
    {
        // Выбираем входной и выходной буферы
        float *inPtr = flip ? dev_in : dev_out;
        float *outPtr = flip ? dev_out : dev_in;

        // 1) создаём texture object для входного массива (для чтения соседей)
        //    (создаём каждый шаг — это рабочий, простейший путь)
        cudaTextureObject_t texIn = makeTextureObjectFromLinear(inPtr, sizeBytes);

        // 2) копируем константные источники в inPtr (перезаписываем точки, которые фиксированы)
        //    kernel читает texConst (dev_const) и записывает в inPtr
        copy_const_kernel<<<blocks, threads>>>(inPtr, texConst);
        wrap(cudaGetLastError(), "copy_const_kernel launch");

        // 3) основной шаг диффузии: читаем через texIn и записываем в outPtr
        blend_kernel<<<blocks, threads>>>(outPtr, texIn);
        wrap(cudaGetLastError(), "blend_kernel launch");

        // Подождать завершения, проверить ошибки
        wrap(cudaDeviceSynchronize(), "iteration sync");

        // 4) уничтожаем созданный texture object для inPtr
        wrap(cudaDestroyTextureObject(texIn), "destroy texIn");

        // 5) поменяем буферы местами
        flip = !flip;
    }

    // После итераций: итоговое поле в dev_in или dev_out в зависимости от flip
    float *dev_result = flip ? dev_in : dev_out;

    // Выделяем буфер для выходного изображения (RGB)
    unsigned char *dev_bitmap = nullptr;
    unsigned char *host_bitmap = (unsigned char *)malloc(imageBytes);
    wrap(cudaMalloc((void **)&dev_bitmap, imageBytes), "cudaMalloc dev_bitmap");

    // Запускаем kernel преобразования float -> RGB
    float_to_color<<<blocks, threads>>>(dev_bitmap, dev_result);
    wrap(cudaGetLastError(), "float_to_color launch");
    wrap(cudaDeviceSynchronize(), "float_to_color sync");

    // Копируем картинку на хост
    wrap(cudaMemcpy(host_bitmap, dev_bitmap, imageBytes, cudaMemcpyDeviceToHost), "memcpy bitmap to host");

    // Сохраняем PNG
    if (!stbi_write_png("heatmap.png", DIM, DIM, 3, host_bitmap, DIM * 3))
    {
        std::cerr << "Failed to write PNG file\n";
    }
    else
    {
        std::cout << "Saved heatmap.png\n";
    }

    // Очистка
    wrap(cudaDestroyTextureObject(texConst), "destroy texConst");
    wrap(cudaFree(dev_in), "free dev_in");
    wrap(cudaFree(dev_out), "free dev_out");
    wrap(cudaFree(dev_const), "free dev_const");
    wrap(cudaFree(dev_bitmap), "free dev_bitmap");
    free(h_temp);
    free(host_bitmap);

    return 0;
}
