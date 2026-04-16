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

#pragma once

#include <vector>
#include <list>
#ifdef EXT_DXA_ENABLE
#include <memory>
#endif
#include <simobject.h>
#include "types.h"
#include "emulator.h"
#include "cache_sim.h"
#include "local_mem.h"
#include "scoreboard.h"

#ifdef EXT_V_ENABLE
#include "voperands.h"
#include "vec_unit.h"
#else
#include "operands.h"
#endif

#include "dispatcher.h"
#include "func_unit.h"
#include "mem_coalescer.h"
#include "VX_config.h"
#ifdef EXT_DXA_ENABLE
#include "dxa_engine.h"
#endif

namespace vortex {

class Socket;
class Arch;
class DCRS;

class Core : public SimObject<Core> {
public:
  struct PerfStats {
    uint64_t cycles = 0;
    uint64_t instrs = 0;
    uint64_t sched_idle = 0;
    uint64_t active_warps = 0;
    uint64_t stalled_warps = 0;
    uint64_t issued_warps = 0;
    uint64_t issued_threads = 0;
    uint64_t fetch_stalls = 0;
    uint64_t ibuf_stalls = 0;
    uint64_t scrb_stalls = 0;
    uint64_t opds_stalls = 0;
    uint64_t alu_stalls = 0;
    uint64_t fpu_stalls = 0;
    uint64_t lsu_stalls = 0;
    uint64_t sfu_stalls = 0;
  #ifdef EXT_V_ENABLE
    uint64_t vinstrs = 0;
    uint64_t vpu_stalls = 0;
  #endif
  #ifdef EXT_TCU_ENABLE
    uint64_t tcu_stalls = 0;
  #endif
    uint64_t branches   = 0;
    uint64_t divergence = 0;
    uint64_t alu_instrs = 0;
    uint64_t fpu_instrs = 0;
    uint64_t lsu_instrs = 0;
    uint64_t sfu_instrs = 0;
  #ifdef EXT_TCU_ENABLE
    uint64_t tcu_instrs = 0;
  #endif
  #ifdef EXT_V_ENABLE
    uint64_t vpu_instrs = 0;
  #endif
    uint64_t ifetches = 0;
    uint64_t loads = 0;
    uint64_t stores = 0;
    uint64_t ifetch_latency = 0;
    uint64_t load_latency = 0;
  };

  std::vector<SimChannel<MemReq>> icache_req_out;
  std::vector<SimChannel<MemRsp>> icache_rsp_in;

  std::vector<SimChannel<MemReq>> dcache_req_out;
  std::vector<SimChannel<MemRsp>> dcache_rsp_in;

  Core(const SimContext& ctx,
       const char* name,
       uint32_t core_id,
       Socket* socket,
       const Arch &arch,
       const DCRS &dcrs
  );

  ~Core();

  void reset();

  void tick();

  void attach_ram(RAM* ram);
#ifdef VM_ENABLE
  void set_satp(uint64_t satp);
#endif

  bool running() const;

  void resume(uint32_t wid);

  bool has_pending_instrs(uint32_t wid) const;

  void barrier_arrive(uint32_t bar_id, uint32_t count, uint32_t wid, bool is_sync_bar);

  bool barrier_wait(uint32_t bar_id, uint32_t phase, uint32_t wid);

  void global_barrier_resume(uint32_t bar_id);

  void barrier_event_attach(uint32_t bar_id);

  void barrier_event_release(uint32_t bar_id);

  bool wspawn(uint32_t num_warps, Word nextPC);

  bool setTmask(uint32_t wid, const ThreadMask& tmask);

  uint32_t id() const {
    return core_id_;
  }

  const Arch& arch() const {
    return arch_;
  }

  Socket* socket() const {
    return socket_;
  }

  const LocalMem::Ptr& local_mem() const {
    return local_mem_;
  }

  const MemCoalescer::Ptr& mem_coalescer(uint32_t idx) const {
    return mem_coalescers_.at(idx);
  }

  void dcache_read(void* data, uint64_t addr, uint32_t size) {
    return emulator_.dcache_read(data, addr, size);
  }

  void dcache_write(const void* data, uint64_t addr, uint32_t size) {
    return emulator_.dcache_write(data, addr, size);
  }

#ifdef EXT_DXA_ENABLE
  bool dxa_issue(uint32_t desc_slot,
                 uint32_t smem_addr,
                 const uint32_t coords[5],
                 uint32_t bar_id);

  bool dxa_estimate(uint32_t desc_slot, uint32_t* total_elems, uint32_t* elem_bytes);

  bool dxa_copy(uint32_t desc_slot, uint32_t smem_addr, const uint32_t coords[5], uint32_t* bytes_copied);
#endif

#ifdef EXT_TCU_ENABLE
  TensorUnit::Ptr& tensor_unit() {
    return tensor_unit_;
  }
#endif

#ifdef EXT_V_ENABLE
  VecUnit::Ptr& vec_unit() {
    return vec_unit_;
  }
#endif

  auto& trace_pool() {
    return trace_pool_;
  }

  const PerfStats& perf_stats() const;
  PerfStats& perf_stats();

  int get_exitcode() const;

private:

  //Following are added for DVFS

  enum class DvfsInstrClass {
    Neutral,
    Memory,
    IntCompute,
    FloatCompute,
  };

  enum class DvfsFreqState {
    Low,
    Base,
    High,
  };

  struct DvfsMixStats {
    uint64_t memory = 0;
    uint64_t int_compute = 0;
    uint64_t float_compute = 0;
  };
  //=============================

  void schedule();
  void fetch();
  void decode();
  void issue();
  void execute();
  void commit();

  //Following are added for DVFS
  void dvfs_reset();    
  void dvfs_update_epoch();     // finish current epoch and start next one.
  void dvfs_log_epoch(const DvfsMixStats& ibuffer_snapshot) const; // write a epoch of in to a log
  void dvfs_record_ibuffer_enqueue(instr_trace_t* trace); // update counter when new instr push into i buffer. 
  void dvfs_record_ibuffer_dequeue(instr_trace_t* trace); // decrement the counter when instr is issued. 
  void dvfs_record_issue(instr_trace_t* trace); // recorde amount of instr issued this epoch
  void dvfs_record_commit(instr_trace_t* trace);  // recorde amount of instr commited this epoch
  DvfsMixStats dvfs_ibuffer_snapshot() const;  // total instr for different kind in the core, for entire core. 
  static void dvfs_apply_mix_delta(DvfsMixStats* stats, DvfsInstrClass instr_class, int64_t delta); //  a function to update DvfsMixStats 
  static DvfsInstrClass dvfs_classify_instr(instr_trace_t* trace);  // classify instructions
  static DvfsFreqState dvfs_predict_freq(const DvfsMixStats& ibuffer_snapshot);   //use current i buffer status to predict freq. 
  static const char* dvfs_freq_to_string(DvfsFreqState state);   // conver the enum type to stinrg, fpr log.
  static bool dvfs_is_transition_lsu_candidate(instr_trace_t* trace);  // distinguish the instruction is LSU or not. 

  // 新增这一行声明：
  static uint32_t dvfs_transition_cost(DvfsFreqState from, DvfsFreqState to); // added for look up table/ 
  //============================= 

  uint32_t core_id_;
  Socket* socket_;
  const Arch& arch_;
#ifdef EXT_DXA_ENABLE
  const DCRS& dcrs_;
#endif

#ifdef EXT_TCU_ENABLE
  TensorUnit::Ptr tensor_unit_;
#endif

#ifdef EXT_V_ENABLE
  VecUnit::Ptr vec_unit_;
#endif

  Emulator emulator_;

  std::vector<TFifo<instr_trace_t*>::Ptr> ibuffers_;
  Scoreboard scoreboard_;
  std::vector<Operands::Ptr> operands_;
  std::vector<Dispatcher::Ptr> dispatchers_;
  std::vector<FuncUnit::Ptr> func_units_;
  LocalMem::Ptr local_mem_;
  std::vector<LocalMemSwitch::Ptr> lmem_switch_;
  std::vector<MemCoalescer::Ptr> mem_coalescers_;

  TFifo<instr_trace_t*> fetch_latch_;
  TFifo<instr_trace_t*> decode_latch_;
  instr_trace_t* trace_to_schedule_;

  HashTable<instr_trace_t*> pending_icache_;
  std::list<instr_trace_t*, PoolAllocator<instr_trace_t*, 64>> pending_instrs_;

  uint64_t pending_ifetches_;

  //Following are added for DVFS
  uint64_t dvfs_epoch_cycles_;
  // uint32_t dvfs_boost_transition_cycles_; // no need anymore since switch to look up table for better performance model. 
  uint64_t dvfs_epoch_start_cycle_;
  DvfsFreqState dvfs_epoch_freq_state_;
  uint32_t dvfs_boost_transition_remaining_;
  bool dvfs_epoch_transition_active_;
  std::vector<DvfsMixStats> dvfs_ibuffer_mix_;
  DvfsMixStats dvfs_epoch_issued_mix_;
  DvfsMixStats dvfs_epoch_committed_mix_;
  //=============================

  mutable PerfStats perf_stats_;

  std::vector<TraceArbiter::Ptr> commit_arbs_;

  uint32_t commit_exe_;
  std::vector<Arbiter> ibuffer_arbs_;

#ifdef EXT_DXA_ENABLE
  std::unique_ptr<DxaEngine> dxa_engine_;
#endif

  PoolAllocator<instr_trace_t, 64> trace_pool_;

  friend class LsuUnit;
  friend class AluUnit;
  friend class FpuUnit;
  friend class SfuUnit;
};

} // namespace vortex
