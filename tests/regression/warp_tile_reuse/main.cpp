#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <iostream>
#include <unistd.h>
#include <vector>
#include <vortex.h>
#include "common.h"

#define RT_CHECK(_expr)                                         \
  do {                                                          \
    int _ret = _expr;                                           \
    if (0 == _ret)                                              \
      break;                                                    \
    printf("Error: '%s' returned %d!\n", #_expr, (int)_ret);    \
    cleanup();                                                  \
    exit(-1);                                                   \
  } while (false)

const char* kernel_file = "kernel.vxbin";
uint32_t tile_words = 512;
uint32_t reuse = 64;
uint32_t epochs = 8;

vx_device_h device = nullptr;
vx_buffer_h src_buffer = nullptr;
vx_buffer_h dst_buffer = nullptr;
vx_buffer_h krnl_buffer = nullptr;
vx_buffer_h args_buffer = nullptr;
kernel_arg_t kernel_arg = {};

static void show_usage() {
  std::cout << "Vortex warp-tile-reuse test.\n";
  std::cout << "Usage: [-k kernel] [-n tile_words] [-r reuse] [-e epochs] [-h]\n";
}

static void parse_args(int argc, char** argv) {
  int c;
  while ((c = getopt(argc, argv, "n:r:e:k:h")) != -1) {
    switch (c) {
    case 'n':
      tile_words = atoi(optarg);
      break;
    case 'r':
      reuse = atoi(optarg);
      break;
    case 'e':
      epochs = atoi(optarg);
      break;
    case 'k':
      kernel_file = optarg;
      break;
    case 'h':
      show_usage();
      exit(0);
    default:
      show_usage();
      exit(-1);
    }
  }
}

void cleanup() {
  if (device) {
    vx_mem_free(src_buffer);
    vx_mem_free(dst_buffer);
    vx_mem_free(krnl_buffer);
    vx_mem_free(args_buffer);
    vx_dev_close(device);
  }
}

static inline uint32_t wrap_index(uint32_t index, uint32_t delta, uint32_t words) {
  return (index + delta) % words;
}

static inline uint32_t mix(uint32_t acc, uint32_t x, uint32_t salt) {
  acc ^= x + salt + (acc << 6) + (acc >> 2);
  acc = acc * 1664525u + 1013904223u;
  return acc;
}

static uint32_t init_word(uint32_t index) {
  uint32_t x = 0x9e3779b9u * (index + 1);
  x ^= x >> 16;
  x *= 0x85ebca6bu;
  x ^= x >> 13;
  x *= 0xc2b2ae35u;
  x ^= x >> 16;
  return x;
}

static uint32_t compute_reference(const std::vector<uint32_t>& src,
                                  uint32_t warp_id,
                                  uint32_t lane_id,
                                  uint32_t lanes_per_warp,
                                  uint32_t words_per_tile,
                                  uint32_t reuse_count,
                                  uint32_t epoch_count) {
  const uint32_t base = warp_id * words_per_tile;

  uint32_t acc0 = 0x12345678u ^ warp_id ^ lane_id;
  uint32_t acc1 = 0x87654321u ^ (warp_id << 1) ^ lane_id;
  uint32_t acc2 = 0x13579bdfu ^ (warp_id << 2) ^ lane_id;
  uint32_t acc3 = 0xfdb97531u ^ (warp_id << 3) ^ lane_id;

  for (uint32_t epoch = 0; epoch < epoch_count; ++epoch) {
    for (uint32_t rep = 0; rep < reuse_count; ++rep) {
      for (uint32_t i = lane_id; i < words_per_tile; i += lanes_per_warp) {
        uint32_t x0 = src[base + i];
        uint32_t x1 = src[base + wrap_index(i, 17, words_per_tile)];
        uint32_t x2 = src[base + wrap_index(i, 33, words_per_tile)];
        uint32_t x3 = src[base + wrap_index(i, 49, words_per_tile)];

        acc0 = mix(acc0, x0, 0x9e3779b9u + epoch);
        acc1 = mix(acc1, x1, 0x85ebca6bu + rep);
        acc2 = mix(acc2, x2, 0xc2b2ae35u + epoch + rep);
        acc3 = mix(acc3, x3, 0x27d4eb2fu + i);
      }
    }
  }

  return acc0 ^ acc1 ^ acc2 ^ acc3;
}

int main(int argc, char* argv[]) {
  parse_args(argc, argv);

  if (tile_words == 0 || reuse == 0 || epochs == 0) {
    std::cout << "Error: tile_words, reuse, and epochs must be non-zero.\n";
    return -1;
  }

  std::cout << "open device connection" << std::endl;
  RT_CHECK(vx_dev_open(&device));

  uint64_t num_cores = 0;
  uint64_t num_warps = 0;
  uint64_t num_threads = 0;
  RT_CHECK(vx_dev_caps(device, VX_CAPS_NUM_CORES, &num_cores));
  RT_CHECK(vx_dev_caps(device, VX_CAPS_NUM_WARPS, &num_warps));
  RT_CHECK(vx_dev_caps(device, VX_CAPS_NUM_THREADS, &num_threads));

  if (num_threads != NUM_THREADS) {
    std::cout << "Error: device warp size (" << num_threads
              << ") must match NUM_THREADS=" << NUM_THREADS << "!\n";
    cleanup();
    return -1;
  }

  if (tile_words < num_threads) {
    std::cout << "Error: tile_words must be at least NUM_THREADS ("
              << num_threads << ").\n";
    cleanup();
    return -1;
  }

  uint32_t blocks_per_grid = num_cores * num_warps;
  uint32_t threads_per_block = num_threads;
  uint32_t total_threads = blocks_per_grid * threads_per_block;
  uint32_t src_words = blocks_per_grid * tile_words;
  uint32_t dst_words = total_threads;
  uint32_t src_buf_size = src_words * sizeof(uint32_t);
  uint32_t dst_buf_size = dst_words * sizeof(uint32_t);

  kernel_arg.grid_dim[0] = blocks_per_grid;
  kernel_arg.block_dim[0] = threads_per_block;
  kernel_arg.tile_words = tile_words;
  kernel_arg.reuse = reuse;
  kernel_arg.epochs = epochs;

  std::cout << "cores: " << num_cores << std::endl;
  std::cout << "warps per core: " << num_warps << std::endl;
  std::cout << "threads per warp: " << num_threads << std::endl;
  std::cout << "logical warp tiles: " << blocks_per_grid << std::endl;
  std::cout << "tile words: " << tile_words << std::endl;
  std::cout << "tile bytes: " << (tile_words * sizeof(uint32_t)) << std::endl;
  std::cout << "reuse: " << reuse << std::endl;
  std::cout << "epochs: " << epochs << std::endl;
  std::cout << "source working set: " << src_buf_size << " bytes" << std::endl;
  std::cout << "output buffer size: " << dst_buf_size << " bytes" << std::endl;

  std::cout << "allocate device memory" << std::endl;
  RT_CHECK(vx_mem_alloc(device, src_buf_size, VX_MEM_READ, &src_buffer));
  RT_CHECK(vx_mem_address(src_buffer, &kernel_arg.src_addr));
  RT_CHECK(vx_mem_alloc(device, dst_buf_size, VX_MEM_WRITE, &dst_buffer));
  RT_CHECK(vx_mem_address(dst_buffer, &kernel_arg.dst_addr));

  std::cout << "dev_src=0x" << std::hex << kernel_arg.src_addr << std::endl;
  std::cout << "dev_dst=0x" << std::hex << kernel_arg.dst_addr << std::endl;

  std::cout << "allocate host buffers" << std::endl;
  std::vector<uint32_t> h_src(src_words);
  std::vector<uint32_t> h_dst(dst_words);
  for (uint32_t i = 0; i < src_words; ++i) {
    h_src[i] = init_word(i);
  }

  std::cout << "upload source buffer" << std::endl;
  RT_CHECK(vx_copy_to_dev(src_buffer, h_src.data(), 0, src_buf_size));

  std::cout << "Upload kernel binary" << std::endl;
  RT_CHECK(vx_upload_kernel_file(device, kernel_file, &krnl_buffer));

  std::cout << "upload kernel argument" << std::endl;
  RT_CHECK(vx_upload_bytes(device, &kernel_arg, sizeof(kernel_arg_t), &args_buffer));

  std::cout << "start device" << std::endl;
  RT_CHECK(vx_start(device, krnl_buffer, args_buffer));

  std::cout << "wait for completion" << std::endl;
  RT_CHECK(vx_ready_wait(device, VX_MAX_TIMEOUT));

  std::cout << "download destination buffer" << std::endl;
  RT_CHECK(vx_copy_from_dev(h_dst.data(), dst_buffer, 0, dst_buf_size));

  std::cout << "verify result" << std::endl;
  int errors = 0;
  for (uint32_t warp_id = 0; warp_id < blocks_per_grid; ++warp_id) {
    for (uint32_t lane_id = 0; lane_id < threads_per_block; ++lane_id) {
      uint32_t index = warp_id * threads_per_block + lane_id;
      uint32_t ref = compute_reference(
          h_src, warp_id, lane_id, threads_per_block, tile_words, reuse, epochs);
      uint32_t cur = h_dst[index];
      if (cur != ref) {
        if (errors < 20) {
          std::cout << "*** error[" << index << "]: expected=0x" << std::hex << ref
                    << ", actual=0x" << cur << std::dec << std::endl;
        }
        ++errors;
      }
    }
  }

  std::cout << "cleanup" << std::endl;
  cleanup();

  if (errors != 0) {
    std::cout << "Found " << errors << " errors!" << std::endl;
    std::cout << "FAILED!" << std::endl;
    return 1;
  }

  std::cout << "PASSED!" << std::endl;
  return 0;
}
