#include <vx_spawn.h>
#include "common.h"

static inline uint32_t wrap_index(uint32_t index, uint32_t delta, uint32_t tile_words) {
  return (index + delta) % tile_words;
}

static inline uint32_t mix(uint32_t acc, uint32_t x, uint32_t salt) {
  acc ^= x + salt + (acc << 6) + (acc >> 2);
  acc = acc * 1664525u + 1013904223u;
  return acc;
}

void kernel_body(kernel_arg_t* __UNIFORM__ arg) {
  auto src = reinterpret_cast<const uint32_t*>(arg->src_addr);
  auto dst = reinterpret_cast<uint32_t*>(arg->dst_addr);

  const uint32_t warp_id = blockIdx.x;
  const uint32_t lane_id = threadIdx.x;
  const uint32_t lanes_per_warp = blockDim.x;
  const uint32_t tile_words = arg->tile_words;
  const uint32_t base = warp_id * tile_words;

  uint32_t acc0 = 0x12345678u ^ warp_id ^ lane_id;
  uint32_t acc1 = 0x87654321u ^ (warp_id << 1) ^ lane_id;
  uint32_t acc2 = 0x13579bdfu ^ (warp_id << 2) ^ lane_id;
  uint32_t acc3 = 0xfdb97531u ^ (warp_id << 3) ^ lane_id;

  for (uint32_t epoch = 0; epoch < arg->epochs; ++epoch) {
    for (uint32_t rep = 0; rep < arg->reuse; ++rep) {
      for (uint32_t i = lane_id; i < tile_words; i += lanes_per_warp) {
        uint32_t x0 = src[base + i];
        uint32_t x1 = src[base + wrap_index(i, 17, tile_words)];
        uint32_t x2 = src[base + wrap_index(i, 33, tile_words)];
        uint32_t x3 = src[base + wrap_index(i, 49, tile_words)];

        acc0 = mix(acc0, x0, 0x9e3779b9u + epoch);
        acc1 = mix(acc1, x1, 0x85ebca6bu + rep);
        acc2 = mix(acc2, x2, 0xc2b2ae35u + epoch + rep);
        acc3 = mix(acc3, x3, 0x27d4eb2fu + i);
      }
    }
  }

  const uint32_t gid = warp_id * lanes_per_warp + lane_id;
  dst[gid] = acc0 ^ acc1 ^ acc2 ^ acc3;
}

int main() {
  auto arg = (kernel_arg_t*)csr_read(VX_CSR_MSCRATCH);
  return vx_spawn_threads(1, arg->grid_dim, arg->block_dim, (vx_kernel_func_cb)kernel_body, arg);
}
