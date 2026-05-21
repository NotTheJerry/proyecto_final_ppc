#include <iostream>
#include <vector>
#include <complex>
#include <chrono>
#include <omp.h>

const int WIDTH = 7680;
const int HEIGHT = 4320;
const int MAX_ITER = 1000;

struct alignas(64) PaddedData {
    long long pixels_processed;
};

void generateMandelbrotOMP(std::vector<int>& image) {
    int max_threads = omp_get_max_threads();
    std::vector<PaddedData> thread_stats(max_threads, {0});

    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        long long local_count = 0;

        #pragma omp for schedule(dynamic, 16)
        for (int y = 0; y < HEIGHT; ++y) {
            for (int x = 0; x < WIDTH; ++x) {
                std::complex<float> point((float)x/WIDTH * 3.5f - 2.5f, (float)y/HEIGHT * 2.0f - 1.0f);
                std::complex<float> z(0, 0);
                int iter = 0;
                while (std::abs(z) < 2.0f && iter < MAX_ITER) {
                    z = z * z + point;
                    iter++;
                }
                image[y * WIDTH + x] = iter;
                local_count++;
            }
        }
        thread_stats[tid].pixels_processed = local_count;
    }
}

void applyGaussianBlurSPMD(const std::vector<int>& input, std::vector<int>& output) {
    float kernel[5][5] = {
        {1/256.f, 4/256.f,  6/256.f,  4/256.f,  1/256.f},
        {4/256.f, 16/256.f, 24/256.f, 16/256.f, 4/256.f},
        {6/256.f, 24/256.f, 36/256.f, 24/256.f, 6/256.f},
        {4/256.f, 16/256.f, 24/256.f, 16/256.f, 4/256.f},
        {1/256.f, 4/256.f,  6/256.f,  4/256.f,  1/256.f}
    };
    
    // Estructura SPMD
    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        int num_threads = omp_get_num_threads();
        
        int rows_per_thread = (HEIGHT - 4) / num_threads;
        int start_y = 2 + tid * rows_per_thread;
        int end_y = (tid == num_threads - 1) ? (HEIGHT - 2) : (start_y + rows_per_thread);
        
        for (int y = start_y; y < end_y; ++y) {
            for (int x = 2; x < WIDTH - 2; ++x) {
                float sum = 0.0f;
                
                // Vectorización explícita sobre memoria alineada
                #pragma omp simd reduction(+:sum) aligned(input: 64)
                for (int ky = -2; ky <= 2; ++ky) {
                    for (int kx = -2; kx <= 2; ++kx) {
                        sum += input[(y + ky) * WIDTH + (x + kx)] * kernel[ky+2][kx+2];
                    }
                }
                output[y * WIDTH + x] = static_cast<int>(sum);
            }
        }
    }
}

std::vector<int> calculateHistogram(const std::vector<int>& image) {
    std::vector<int> global_histogram(MAX_ITER + 1, 0);
    #pragma omp parallel
    {
        std::vector<int> local_hist(MAX_ITER + 1, 0);
        #pragma omp for schedule(static) nowait
        for (int i = 0; i < WIDTH * HEIGHT; ++i) {
            local_hist[image[i]]++;
        }
        #pragma omp critical
        {
            for(int i = 0; i <= MAX_ITER; ++i) {
                global_histogram[i] += local_hist[i];
            }
        }
    }
    return global_histogram;
}

int main() {
    std::vector<int> image(WIDTH * HEIGHT);
    std::vector<int> blurredImage(WIDTH * HEIGHT);
    
    auto start = std::chrono::high_resolution_clock::now();
    
    generateMandelbrotOMP(image);
    applyGaussianBlurSPMD(image, blurredImage); // Ahora usando la SPMD
    std::vector<int> hist = calculateHistogram(image);
    
    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> diff = end - start;
    std::cout << "Tiempo de ejecución SPMD + Vectorización: " << diff.count() << " segundos\n";
    
    return 0;
}