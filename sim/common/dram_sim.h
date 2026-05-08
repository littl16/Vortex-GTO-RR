// Copyright © 2019-2023
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include <stdint.h>

namespace vortex {

class DramSim {
public:
  typedef bool (*ResponseCallback)(void *arg);

  DramSim(uint32_t num_channels, uint32_t channel_size, float clock_ratio);
  ~DramSim();

  void reset();

  void tick();

  // addr: per-channel block address
  void send_request(uint64_t addr, bool is_write, ResponseCallback response_cb, void* arg);

  // [DVFS Plan A]
  // Dynamically rescale DRAM tick rate to model "core frequency boost".
  //   boost_ratio = f_core_current / f_core_base
  //   - boost > 1 → DRAM appears slower from core's view (core is faster)
  //   - boost < 1 → DRAM appears faster (core is slower)
  // Internally we recompute scaled_dram_cycles_ = clock_ratio_base * boost * 1000.
  // The base clock_ratio passed in the constructor is preserved as the reference;
  // calling this function again with a new boost overwrites only the boost factor.
  void set_boost_ratio(float boost_ratio);

private:
	class Impl;
	Impl* impl_;
};

}