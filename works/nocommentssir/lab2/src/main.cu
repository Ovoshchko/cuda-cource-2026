#include <getopt.h>

#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>

#include "kernel.cuh"

enum ExitCode { EXIT_OK = 0, EXIT_RUNTIME_ERR = 1, EXIT_BAD_ARGS = 2 };

struct Config {
  std::string input_path;
  std::string output_path;
  std::string work_mode = "tiled";
  int tile_dim = 32;
};

bool ReadMatrix(std::ifstream &in, float *data, size_t size, const char *name) {
  for (size_t i = 0; i < size; ++i) {
    if (!(in >> data[i])) {
      std::cerr << "Error: incomplete data for matrix " << name << '\n';
      return false;
    }
  }

  return true;
}

void FreeMatrices(float *&h_a, float *&h_b) {
  delete[] h_a;
  delete[] h_b;

  h_a = nullptr;
  h_b = nullptr;
}

bool GetData(const std::string &path, int &m, int &k, int &n, float *&h_a,
             float *&h_b) {
  h_a = nullptr;
  h_b = nullptr;

  std::ifstream in(path);

  if (!in.is_open()) {
    std::cerr << "Error: cannot open input file '" << path << "'\n";
    return false;
  }

  if (!(in >> m >> k >> n) || n <= 0 || k <= 0 || m <= 0) {
    std::cerr << "Error: invalid input header\n";
    return false;
  }

  const size_t size_a = static_cast<size_t>(m) * k;
  const size_t size_b = static_cast<size_t>(k) * n;

  h_a = new float[size_a];
  h_b = new float[size_b];

  if (!ReadMatrix(in, h_a, size_a, "A") || !ReadMatrix(in, h_b, size_b, "B")) {
    FreeMatrices(h_a, h_b);
    return false;
  }

  in >> std::ws;

  if (!in.eof()) {
    std::cerr << "Error: unexpected data after input matrices\n";
    FreeMatrices(h_a, h_b);
    return false;
  }

  return true;
}

bool SaveData(const std::string &path, float *h_c, int m, int n) {
  std::ofstream out(path);

  if (!out.is_open()) {
    std::cerr << "Error: cannot open output file '" << path << "'\n";
    return false;
  }

  out << std::setprecision(9);
  out << m << " " << n << "\n";
  if (!out.good()) {
    std::cerr << "Error: write failed\n";
    return false;
  }

  for (int i = 0; i < m; i++) {
    for (int j = 0; j < n; j++) {
      out << h_c[i * n + j] << (j + 1 < n ? " " : "");
    }
    out << "\n";

    if (!out.good()) {
      std::cerr << "Error: write failed\n";
      return false;
    }
  }

  out.close();

  if (!out) {
    std::cerr << "Error: failed to close output file\n";
    return false;
  }

  return true;
}

void PrintHelp(const char *program_name) {
  std::cout << "Usage: " << program_name << " [options]\n"
            << "Options:\n"
            << "  --input, -i <file>   Input file path\n"
            << "  --output, -o <file>  Output file path\n"
            << "  --mode, -m <mode>  Work mode: naive or tiled "
               "(default: tiled)\n"
            << "  --tile, -t <N>   Tile dim value (default: 32)\n"
            << "  --help, -h       Show this help message\n";
}

bool ValidateConfig(const Config &config) {
  if (config.input_path.empty() || config.output_path.empty()) {
    std::cerr << "Error: both --input and --output are required\n";
    return false;
  }

  if (config.work_mode != "naive" && config.work_mode != "tiled") {
    std::cerr << "Error: mode must be 'naive' or 'tiled'\n";
    return false;
  }

  if (config.tile_dim < 1) {
    std::cerr << "Error: tile_dim must be >= 1\n";
    return false;
  }

  return true;
}

int ParseCommandLine(int argc, char *argv[], Config &config) {
  static const struct option long_options[] = {
      {"input", required_argument, nullptr, 'i'},
      {"output", required_argument, nullptr, 'o'},
      {"mode", required_argument, nullptr, 'm'},
      {"tile", required_argument, nullptr, 't'},
      {"help", no_argument, nullptr, 'h'},
      {nullptr, 0, nullptr, 0}};

  opterr = 0;
  optind = 1;
  int opt;

  while ((opt = getopt_long(argc, argv, "i:o:m:t:h", long_options, nullptr)) !=
         -1) {
    switch (opt) {
      case 'i':
        config.input_path = optarg;
        break;
      case 'o':
        config.output_path = optarg;
        break;
      case 'm':
        config.work_mode = optarg;
        break;
      case 't': {
        try {
          size_t pos = 0;
          int value = std::stoi(optarg, &pos);

          if (pos != std::string(optarg).size() || value < 1) {
            std::cerr << "Error: invalid tile dim\n";
            return 2;
          }
          config.tile_dim = value;
        } catch (const std::exception &) {
          std::cerr << "Error: invalid tile dim\n";
          return 2;
        }
        break;
      }
      case 'h':
        PrintHelp(argv[0]);
        return 0;
      default:
        std::cerr << "Error: invalid command-line argument\n";
        return 2;
    }
  }
  if (optind < argc) {
    std::cerr << "Error: unexpected positional argumen!t\n";
    return 2;
  }
  return ValidateConfig(config) ? 1 : 2;
}

void ExecuteKernels(const Config &config, int m, int k, int n, float *d_a,
                    float *d_b, float *d_c, float *h_c) {
  int tile_size = config.tile_dim;
  dim3 block, grid;
  size_t bytes = m * n * sizeof(float);

  if (config.work_mode == "tiled") {
    block = dim3(tile_size, tile_size);
    grid =
        dim3((n + tile_size - 1) / tile_size, (m + tile_size - 1) / tile_size);
  } else {
    block = dim3(32, 8);
    grid = dim3((n + 32 - 1) / 32, (m + 8 - 1) / 8);
  }

  if (config.work_mode == "tiled") {
    MatMulTiled<32><<<grid, block>>>(d_a, d_b, d_c, m, k, n);
    Check(cudaGetLastError());
    Check(cudaMemcpy(h_c, d_c, bytes, cudaMemcpyDeviceToHost));
  } else {
    MatMulNaive<<<grid, block>>>(d_a, d_b, d_c, m, k, n);
    Check(cudaGetLastError());
    Check(cudaMemcpy(h_c, d_c, bytes, cudaMemcpyDeviceToHost));
  }
  Check(cudaDeviceSynchronize());
}

void CleanupMemory(float *h_a, float *h_b, float *h_c, float *d_a, float *d_b,
                   float *d_c) {
  delete[] h_a;
  delete[] h_b;
  delete[] h_c;
  cudaFree(d_a);
  cudaFree(d_b);
  cudaFree(d_c);
}

int main(int argc, char *argv[]) {
  Config config;
  int parse_result = ParseCommandLine(argc, argv, config);

  if (parse_result == 0) {
    return EXIT_OK;
  }

  if (parse_result == 2) {
    return EXIT_BAD_ARGS;
  }

  int n = 0;
  int m = 0;
  int k = 0;
  float *h_a = nullptr;
  float *h_b = nullptr;

  if (!GetData(config.input_path, m, k, n, h_a, h_b)) {
    return EXIT_BAD_ARGS;
  }

  size_t size_a = static_cast<size_t>(m) * k;
  size_t size_c = static_cast<size_t>(m) * n;
  size_t size_b = static_cast<size_t>(n) * k;

  float *h_c = new float[size_c]();

  float *d_a = nullptr;
  float *d_b = nullptr;
  float *d_c = nullptr;
  size_t bytes_a = size_a * sizeof(float);
  size_t bytes_b = size_b * sizeof(float);
  size_t bytes_c = size_c * sizeof(float);

  Check(cudaMalloc(&d_a, bytes_a));
  Check(cudaMalloc(&d_b, bytes_b));
  Check(cudaMalloc(&d_c, bytes_c));

  Check(cudaMemcpy(d_a, h_a, bytes_a, cudaMemcpyHostToDevice));
  Check(cudaMemcpy(d_b, h_b, bytes_b, cudaMemcpyHostToDevice));

  ExecuteKernels(config, m, k, n, d_a, d_b, d_c, h_c);

  bool is_saved = SaveData(config.output_path, h_c, m, n);
  CleanupMemory(h_a, h_b, h_c, d_a, d_b, d_c);

  return is_saved ? EXIT_OK : EXIT_RUNTIME_ERR;
}
