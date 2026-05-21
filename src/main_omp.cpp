#include <iostream>
#include <vector>
#include <complex>
#include <chrono>
#include <omp.h>

const int WIDTH = 7680;
const int HEIGHT = 4320;
const int MAX_ITER = 1000;

void generateMandelbrotOMP(std::vector<int>& image) {
    #pragma omp parallel for schedule(dynamic, 16)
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
        }
    }
}

void applyGaussianBlurOMP(const std::vector<int>& input, std::vector<int>& output) {
    float kernel[5][5] = {
        {1/256.f, 4/256.f,  6/256.f,  4/256.f,  1/256.f},
        {4/256.f, 16/256.f, 24/256.f, 16/256.f, 4/256.f},
        {6/256.f, 24/256.f, 36/256.f, 24/256.f, 6/256.f},
        {4/256.f, 16/256.f, 24/256.f, 16/256.f, 4/256.f},
        {1/256.f, 4/256.f,  6/256.f,  4/256.f,  1/256.f}
    };
    
    #pragma omp parallel for
    for (int y = 2; y < HEIGHT - 2; ++y) {
        for (int x = 2; x < WIDTH - 2; ++x) {
            float sum = 0.0f;
            for (int ky = -2; ky <= 2; ++ky) {
                for (int kx = -2; kx <= 2; ++kx) {
                    sum += input[(y + ky) * WIDTH + (x + kx)] * kernel[ky+2][kx+2];
                }
            }
            output[y * WIDTH + x] = static_cast<int>(sum);
        }
    }
}

int main() {
    std::vector<int> image(WIDTH * HEIGHT);
    std::vector<int> blurredImage(WIDTH * HEIGHT);
    
    std::cout << "Iniciando procesamiento paralelo básico...\n";
    auto start = std::chrono::high_resolution_clock::now();
    
    generateMandelbrotOMP(image);
    applyGaussianBlurOMP(image, blurredImage);
    
    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> diff = end - start;
    std::cout << "Tiempo paralelo inicial: " << diff.count() << " segundos\n";
    
    return 0;
}