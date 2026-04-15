#ifndef _COMMON_H_
#define _COMMON_H_

typedef struct {
  uint32_t grid_dim[1];
  uint32_t block_dim[1];
  uint32_t tile_words;
  uint32_t reuse;
  uint32_t epochs;
  uint64_t src_addr;
  uint64_t dst_addr;
} kernel_arg_t;

#endif
