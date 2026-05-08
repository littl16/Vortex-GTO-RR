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

    // 新增 1：FSM 状态 for DVFS V2
  enum class DvfsFsmState {
    Stable,          // S0 / S1 合并：稳态（Low/Base/High 由 freq_state 区分）
    TransitionUp,    // S2：升频中，LSU 优先
    PostBoost,       // S3：升频刚完成，FP 优先 200 cycle
    TransitionDown,  // S4：降频中，LSU 优先
    Defer            // S5：延迟降频观察期，LSU 优先 100 cycle
  };

  // 新增 2：issue 策略（让 issue() 根据状态选）
  enum class DvfsIssuePolicy {
    Normal,     // 默认 GTO 选所有 ready
    LsuFirst,   // S2/S4/S5 用
    FpFirst     // S3 用（优先发 FPU，filled with ALU/其它）
  };
  //=============================

  // ------------------------------------------------------------------
  // [DVFS V4 Scoreboard-Aware] stall 原因分类
  //   预测器现在不仅看 ibuffer 的成分，还要回答："为什么没在 issue?"
  //   - NoWork: 真的没工作 → 触发 force-down，治 over-stay
  //   - ComputeHazard: 算力被卡住（RAW hazard）→ 阻止 downgrade，治 kDownToLow 误降
  //   - MemoryWait: 等 mem 回来 → 频率不影响 latency，HIGH 时允许降到 BASE 省能量
  //   - Mixed/NoStall: 走原 predictor 决策
  // ------------------------------------------------------------------
  enum class DvfsStallReason : uint8_t {
    NoStall,        // 本 epoch 有 issue 活动，不算 stall
    NoWork,         // ibuf 空 + scoreboard 空 → 真空闲
    MemoryWait,     // scoreboard 主要是 LSU pending
    ComputeHazard,  // scoreboard 主要是 FPU/ALU pending
    Mixed           // 各占一半，信号不清
  };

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
  // [DVFS V3 P1+P2 / V4 P4] 新签名:多传 issued_mix + current_freq
  //   - P1:空 ibuffer guard(total < kMinSampleSize)
  //   - P2:双阈值滞回
  //   - P4 (BFS fix): 当 ibuffer 样本不足,fallback 用本 epoch 的 issued_mix 作 signature
  //          这样 issue rate = fetch rate 的 workload(BFS)不会因为 ibuf 永远空而卡在 LOW
  static DvfsFreqState dvfs_predict_freq(const DvfsMixStats& ibuffer_snapshot,
                                         const DvfsMixStats& issued_mix,
                                         DvfsFreqState current_freq);
  static const char* dvfs_freq_to_string(DvfsFreqState state);   // conver the enum type to stinrg, fpr log.
  static bool dvfs_is_transition_lsu_candidate(instr_trace_t* trace);  // distinguish the instruction is LSU or not. 


  static uint32_t dvfs_transition_cost(DvfsFreqState from, DvfsFreqState to); // added for look up table/

  // ------------------------------------------------------------------
  // [DVFS Plan A]  Core-frequency boost via DRAM clock-ratio retune
  //   We don't actually run the core pipeline N× faster. Instead we slow
  //   the DRAM tick relative to the simulator's base clock so that, from
  //   the core's view, mem latency stretches by N× — physically equivalent
  //   to a core that is N× faster than DRAM.
  //
  //   ALL OTHER TIMING (epoch_cycles_, transition cost, post_boost,
  //   defer, cooldown) STAYS ON BASE CLOCK — those represent absolute
  //   physical time (PLL/VRM) or controller sampling, neither of which
  //   should scale with core frequency.
  //
  //   dvfs_freq_to_boost_ratio  : map Low/Base/High → boost factor
  //   dvfs_apply_boost_ratio_to_memsim : push current freq_state to MemSim
  // ------------------------------------------------------------------
  static float dvfs_freq_to_boost_ratio(DvfsFreqState state);
  void dvfs_apply_boost_ratio_to_memsim();

  // for DVFS V2
  // M4 相关
  void dvfs_record_inflight_enter(instr_trace_t* trace);  // issue 成功时 +1
  void dvfs_record_inflight_exit(instr_trace_t* trace);   // commit eop 时 -1

  // M3/M5/FSM 相关
  void dvfs_fsm_tick();                // 每 cycle 调用，推进倒计时 / 状态切换
  DvfsIssuePolicy dvfs_current_policy() const;  // issue() 查询当前策略
  bool dvfs_safe_to_downscale() const;          // M4：in-flight FP 是否已排空
  static const char* dvfs_state_to_string(DvfsFsmState state);  // 日志用
  //=============================

  // [DVFS V4 Scoreboard-Aware] 分类 stall 原因（每 epoch 调一次）
  //   issued_total: 本 epoch 发射出去的总指令数，>0 直接判 NoStall
  DvfsStallReason dvfs_classify_stall(uint64_t issued_total) const;
  static const char* dvfs_stall_to_string(DvfsStallReason r);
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

  // For DVFS V2
  // M4 相关
  // --- M3/M5 FSM 相关 ---
  DvfsFsmState dvfs_state_;                // 当前 FSM 状态
  DvfsFreqState dvfs_target_freq_;         // S2/S4 的目标频率
  uint32_t dvfs_post_boost_remaining_;     // M3：post-boost 倒计时（200 cycle）
  uint32_t dvfs_defer_remaining_;          // M5：defer 倒计时（100 cycle）
  uint32_t dvfs_defer_count_;              // M5：当前 downscale 决策已连续 defer 多少轮
                                          //     超过阈值（比如 3）强制 abort 回 S1

  // --- M4：in-flight 计数器（全 core 聚合，不按 warp 分）---
  uint64_t dvfs_inflight_fp_;              // 只有 inflight_fp 影响 defer 决策
  uint64_t dvfs_inflight_int_;             // 记录备用（log 用 / 未来扩展）
  uint64_t dvfs_inflight_mem_;             // 同上
  //=============================

  // [DVFS V3 P3] cooldown 计数器(单位:epoch 数)
  //   每次启动一次 transition 后会被设成 kCooldownEpochs;
  //   每个 epoch 递减 1;cooldown > 0 时常规切换被阻止,差 2 档的紧急切换放行。
  uint64_t dvfs_cooldown_remaining_;

  // ------------------------------------------------------------------
  // [DVFS V4 Scoreboard-Aware] 状态变量
  //   dvfs_last_stall_reason_: 上一 epoch 分类结果，存起来供 log 用
  //   dvfs_idle_epoch_count_:  连续 NoWork epoch 计数，到阈值触发 force-down
  //                            治 over-stay 问题
  // ------------------------------------------------------------------
  DvfsStallReason dvfs_last_stall_reason_;
  uint32_t        dvfs_idle_epoch_count_;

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
