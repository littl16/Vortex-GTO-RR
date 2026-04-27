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

#include <iostream>
#include <iomanip>
#include <string.h>
#include <assert.h>
#ifdef EXT_DXA_ENABLE
#include <algorithm>
#endif
#include <util.h>
#include "types.h"
#include "arch.h"
#include "mem.h"
#include "core.h"
#ifdef EXT_DXA_ENABLE
#include "dcrs.h"
#endif
#include "debug.h"
#include "constants.h"

// added for log issed warp id.
#include <fstream>


using namespace vortex;

Core::Core(const SimContext& ctx,
           const char* name,
           uint32_t core_id,
           Socket* socket,
           const Arch &arch,
           const DCRS &dcrs
           )
  : SimObject(ctx, name)
  , icache_req_out(1, this)
  , icache_rsp_in(1, this)
  , dcache_req_out(DCACHE_NUM_REQS, this)
  , dcache_rsp_in(DCACHE_NUM_REQS, this)
  , core_id_(core_id)
  , socket_(socket)
  , arch_(arch)
#ifdef EXT_DXA_ENABLE
  , dcrs_(dcrs)
#endif
  , emulator_(arch, dcrs, this)
  , ibuffers_(arch.num_warps())
  , scoreboard_(arch_)
  , operands_(ISSUE_WIDTH)
  , dispatchers_((uint32_t)FUType::Count)
  , func_units_((uint32_t)FUType::Count)
  , lmem_switch_(NUM_LSU_BLOCKS)
  , mem_coalescers_(NUM_LSU_BLOCKS)
  , fetch_latch_(ctx, "fetch_latch", 1, 2)
  , decode_latch_(ctx, "decode_latch", 1, 2)
  , pending_icache_(arch_.num_warps())

  // added for DVFS
  , dvfs_epoch_cycles_(1000)
  // , dvfs_boost_transition_cycles_(8)
  , dvfs_epoch_start_cycle_(0)
  , dvfs_epoch_freq_state_(DvfsFreqState::Base)
  , dvfs_boost_transition_remaining_(0)
  , dvfs_epoch_transition_active_(false)
  , dvfs_ibuffer_mix_(arch.num_warps())
  , dvfs_epoch_issued_mix_()
  , dvfs_epoch_committed_mix_()


  , dvfs_state_(DvfsFsmState::Stable)
  , dvfs_target_freq_(DvfsFreqState::Base)
  , dvfs_post_boost_remaining_(0)
  , dvfs_defer_remaining_(0)
  , dvfs_defer_count_(0)
  , dvfs_inflight_fp_(0)
  , dvfs_inflight_int_(0)
  , dvfs_inflight_mem_(0)
  , dvfs_cooldown_remaining_(0)     // [DVFS V3 P3] cooldown 初始化为 0
  , dvfs_last_stall_reason_(DvfsStallReason::NoStall)  // [V4] 初始化无 stall
  , dvfs_idle_epoch_count_(0)                          // [V4] idle 计数器从 0 起
  //=======================================


  , commit_arbs_(ISSUE_WIDTH)
  // , ibuffer_arbs_(ISSUE_WIDTH, {ArbiterType::RoundRobin, PER_ISSUE_WARPS})
  , ibuffer_arbs_(ISSUE_WIDTH, {ArbiterType::GTO, PER_ISSUE_WARPS}) 
  // , ibuffer_arbs_(ISSUE_WIDTH, {ArbiterType::GTOPatient, PER_ISSUE_WARPS})
  // , ibuffer_arbs_(ISSUE_WIDTH, {ArbiterType::GTOSoft, PER_ISSUE_WARPS})
  // , ibuffer_arbs_(ISSUE_WIDTH, {ArbiterType::GTORoundRobin, PER_ISSUE_WARPS})
{
  char sname[100];

#ifdef EXT_TCU_ENABLE
  snprintf(sname, 100, "%s-tcu", name);
  tensor_unit_ = TensorUnit::Create(sname, arch, this);
#endif
#ifdef EXT_V_ENABLE
  snprintf(sname, 100, "%s-vpu", name);
  vec_unit_ = VecUnit::Create(sname, arch, this);
#endif

  // create operands
  for (uint32_t iw = 0; iw < ISSUE_WIDTH; ++iw) {
    snprintf(sname, 100, "%s-operand%d", name, iw);
    operands_.at(iw) = Operands::Create(sname, this);
  }

  // create ibuffers
  for (uint32_t i = 0; i < ibuffers_.size(); ++i) {
    snprintf(sname, 100, "%s-ibuffer%d", name, i);
    ibuffers_.at(i) = TFifo<instr_trace_t*>::Create(sname, 1, IBUF_SIZE);
  }

  // create the memory coalescer
  for (uint32_t b = 0; b < NUM_LSU_BLOCKS; ++b) {
    snprintf(sname, 100, "%s-coalescer%d", name, b);
    mem_coalescers_.at(b) = MemCoalescer::Create(sname, LSU_CHANNELS, DCACHE_CHANNELS, DCACHE_WORD_SIZE, LSUQ_OUT_SIZE, 1);
  }

  // create local memory
  snprintf(sname, 100, "%s-lmem", name);
  local_mem_ = LocalMem::Create(sname, LocalMem::Config{
    (1 << LMEM_LOG_SIZE),
    LSU_WORD_SIZE,
    LSU_CHANNELS,
    log2ceil(LMEM_NUM_BANKS),
    false
  });

  // create lmem switch
  for (uint32_t b = 0; b < NUM_LSU_BLOCKS; ++b) {
    snprintf(sname, 100, "%s-lmem_switch%d", name, b);
    lmem_switch_.at(b) = LocalMemSwitch::Create(sname, 1);
  }

  // create dcache adapter
  std::vector<LsuMemAdapter::Ptr> lsu_dcache_adapter(NUM_LSU_BLOCKS);
  for (uint32_t b = 0; b < NUM_LSU_BLOCKS; ++b) {
    snprintf(sname, 100, "%s-lsu_dcache_adapter%d", name, b);
    lsu_dcache_adapter.at(b) = LsuMemAdapter::Create(sname, DCACHE_CHANNELS, 1);
  }

  // create lmem arbiter
  snprintf(sname, 100, "%s-lmem_arb", name);
  auto lmem_arb = LsuArbiter::Create(sname, ArbiterType::RoundRobin, NUM_LSU_BLOCKS, 1);

  // create lmem adapter
  snprintf(sname, 100, "%s-lsu_lmem_adapter", name);
  auto lsu_lmem_adapter = LsuMemAdapter::Create(sname, LSU_CHANNELS, 1);

  // connect lmem switch
  for (uint32_t b = 0; b < NUM_LSU_BLOCKS; ++b) {
    lmem_switch_.at(b)->ReqOutLmem.bind(&lmem_arb->ReqIn.at(b));
    lmem_arb->RspOut.at(b).bind(&lmem_switch_.at(b)->RspInLmem);
  }

  // connect lmem arbiter
  lmem_arb->ReqOut.at(0).bind(&lsu_lmem_adapter->ReqIn);
  lsu_lmem_adapter->RspOut.bind(&lmem_arb->RspIn.at(0));

  // connect lmem adapter
  for (uint32_t c = 0; c < LSU_CHANNELS; ++c) {
    lsu_lmem_adapter->ReqOut.at(c).bind(&local_mem_->Inputs.at(c));
    local_mem_->Outputs.at(c).bind(&lsu_lmem_adapter->RspIn.at(c));
  }

  if ((NUM_LSU_LANES > 1) && (DCACHE_WORD_SIZE > LSU_WORD_SIZE)) {
    // connect memory coalescer
    for (uint32_t b = 0; b < NUM_LSU_BLOCKS; ++b) {
      lmem_switch_.at(b)->ReqOutDC.bind(&mem_coalescers_.at(b)->ReqIn);
      mem_coalescers_.at(b)->RspOut.bind(&lmem_switch_.at(b)->RspInDC);

      mem_coalescers_.at(b)->ReqOut.bind(&lsu_dcache_adapter.at(b)->ReqIn);
      lsu_dcache_adapter.at(b)->RspOut.bind(&mem_coalescers_.at(b)->RspIn);
    }
  } else {
    // bypass memory coalescer
    for (uint32_t b = 0; b < NUM_LSU_BLOCKS; ++b) {
      lmem_switch_.at(b)->ReqOutDC.bind(&lsu_dcache_adapter.at(b)->ReqIn);
      lsu_dcache_adapter.at(b)->RspOut.bind(&lmem_switch_.at(b)->RspInDC);
    }
  }

  // connect dcache adapter
  for (uint32_t b = 0; b < NUM_LSU_BLOCKS; ++b) {
    for (uint32_t c = 0; c < DCACHE_CHANNELS; ++c) {
      uint32_t p = b * DCACHE_CHANNELS + c;
      lsu_dcache_adapter.at(b)->ReqOut.at(c).bind(&this->dcache_req_out.at(p));
      this->dcache_rsp_in.at(p).bind(&lsu_dcache_adapter.at(b)->RspIn.at(c));
    }
  }

  // initialize dispatchers
  dispatchers_.at((int)FUType::ALU) = SimPlatform::instance().create_object<Dispatcher>(name, this, 2, NUM_ALU_BLOCKS, NUM_ALU_LANES);
  dispatchers_.at((int)FUType::FPU) = SimPlatform::instance().create_object<Dispatcher>(name, this, 2, NUM_FPU_BLOCKS, NUM_FPU_LANES);
  dispatchers_.at((int)FUType::LSU) = SimPlatform::instance().create_object<Dispatcher>(name, this, 2, NUM_LSU_BLOCKS, NUM_LSU_LANES);
  dispatchers_.at((int)FUType::SFU) = SimPlatform::instance().create_object<Dispatcher>(name, this, 2, NUM_SFU_BLOCKS, NUM_SFU_LANES);
#ifdef EXT_V_ENABLE
  dispatchers_.at((int)FUType::VPU) = SimPlatform::instance().create_object<Dispatcher>(name, this, 2, NUM_VPU_BLOCKS, NUM_VPU_LANES);
#endif
#ifdef EXT_TCU_ENABLE
  dispatchers_.at((int)FUType::TCU) = SimPlatform::instance().create_object<Dispatcher>(name, this, 2, NUM_TCU_BLOCKS, NUM_TCU_LANES);
#endif

  // initialize execute units
  snprintf(sname, 100, "%s-alu", name);
  func_units_.at((int)FUType::ALU) = SimPlatform::instance().create_object<AluUnit>(sname, this);
  snprintf(sname, 100, "%s-fpu", name);
  func_units_.at((int)FUType::FPU) = SimPlatform::instance().create_object<FpuUnit>(sname, this);
  snprintf(sname, 100, "%s-lsu", name);
  func_units_.at((int)FUType::LSU) = SimPlatform::instance().create_object<LsuUnit>(sname, this);
  snprintf(sname, 100, "%s-sfu", name);
  func_units_.at((int)FUType::SFU) = SimPlatform::instance().create_object<SfuUnit>(sname, this);
#ifdef EXT_V_ENABLE
  snprintf(sname, 100, "%s-vpu", name);
  func_units_.at((int)FUType::VPU) = SimPlatform::instance().create_object<VpuUnit>(sname, this);
#endif
#ifdef EXT_TCU_ENABLE
  snprintf(sname, 100, "%s-tcu", name);
  func_units_.at((int)FUType::TCU) = SimPlatform::instance().create_object<TcuUnit>(sname, this);
#endif

  // bind commit arbiters
  for (uint32_t iw = 0; iw < ISSUE_WIDTH; ++iw) {
    snprintf(sname, 100, "%s-commit-arb%d", name, iw);
    auto arbiter = TraceArbiter::Create(sname, ArbiterType::RoundRobin, (uint32_t)FUType::Count, 1);
    for (uint32_t fu = 0; fu < (uint32_t)FUType::Count; ++fu) {
      func_units_.at(fu)->Outputs.at(iw).bind(&arbiter->Inputs.at(fu));
    }
    commit_arbs_.at(iw) = arbiter;
  }

#ifdef EXT_DXA_ENABLE
  dxa_engine_ = std::make_unique<DxaEngine>(this);
#endif

  this->reset();
}

Core::~Core() {
  //--
}

void Core::reset() {

  emulator_.reset();

  trace_to_schedule_ = nullptr;

  scoreboard_.reset();

  for (auto& arb : ibuffer_arbs_) {
    arb.reset();
  }

  pending_instrs_.clear();
  pending_ifetches_ = 0;

#ifdef EXT_DXA_ENABLE
  if (dxa_engine_) {
    dxa_engine_->reset();
  }
#endif

  perf_stats_ = PerfStats();

  // also reset DVFS.
  this->dvfs_reset();
}

void Core::tick() {
#ifdef EXT_DXA_ENABLE
  if (dxa_engine_) {
    dxa_engine_->tick();
  }
#endif

  this->commit();
  this->execute();
  this->issue();
  this->decode();
  this->fetch();
  this->schedule();


  // if (dvfs_boost_transition_remaining_ != 0) {
  //   dvfs_epoch_transition_active_ = true;
  //   --dvfs_boost_transition_remaining_;
  // }
  // added for DVFS V2
  this->dvfs_fsm_tick();   // ★ 替换原来的单计数器逻辑

  ++perf_stats_.cycles;
  if ((perf_stats_.cycles - dvfs_epoch_start_cycle_) >= dvfs_epoch_cycles_) {
    this->dvfs_update_epoch();
  }

  // ++perf_stats_.cycles; // duplicated 
  DPN(2, std::flush);
}

void Core::schedule() {
  // profiling
  perf_stats_.active_warps += emulator_.active_warps().count();
  perf_stats_.stalled_warps += emulator_.stalled_warps().count();

  // get next instruction to schedule
  auto trace = trace_to_schedule_;
  if (trace == nullptr) {
    trace = emulator_.step();
    if (trace == nullptr) {
      ++perf_stats_.sched_idle;
      return;
    }
    trace_to_schedule_ = trace;
  }

  // advance to fetch stage
  if (fetch_latch_.try_push(trace)) {
    DT(3, this->name() << "-pipeline schedule: " << *trace);
    // suspend warp until decode
    emulator_.suspend(trace->wid);
    // clear schedule trace
    trace_to_schedule_ = nullptr;
    // track pending instructions
    pending_instrs_.push_back(trace);
    // profiling
    perf_stats_.issued_warps += 1;
    perf_stats_.issued_threads += trace->tmask.count();
  }
}

void Core::fetch() {
  perf_stats_.ifetch_latency += pending_ifetches_;

  // handle icache response
  auto& icache_rsp = icache_rsp_in.at(0);
  if (!icache_rsp.empty()){
    auto& mem_rsp = icache_rsp.peek();
    auto trace = pending_icache_.at(mem_rsp.tag);
    if (decode_latch_.try_push(trace)) {
      DT(3, this->name() << " icache-rsp: addr=0x" << std::hex << trace->PC << ", tag=0x" << mem_rsp.tag << std::dec << ", " << *trace);
      pending_icache_.release(mem_rsp.tag);
      icache_rsp.pop();
      --pending_ifetches_;
    }
  }

  // send icache request
  if (fetch_latch_.empty())
    return;
  auto trace = fetch_latch_.peek();

  // Avoid leaking icache tags when the request port back-pressures.
  if (pending_icache_.full()) {
    ++perf_stats_.fetch_stalls;
    return;
  }

  MemReq mem_req;
  mem_req.addr  = trace->PC;
  mem_req.write = false;
  uint32_t tag = pending_icache_.allocate(trace);
  mem_req.tag   = tag;
  mem_req.cid   = trace->cid;
  mem_req.uuid  = trace->uuid;
  if (this->icache_req_out.at(0).try_send(mem_req)) {
    DT(3, this->name() << " icache-req: addr=0x" << std::hex << mem_req.addr << ", tag=0x" << mem_req.tag << std::dec << ", " << *trace);
    fetch_latch_.pop();
    ++perf_stats_.ifetches;
    ++pending_ifetches_;
  } else {
    pending_icache_.release(tag);
    ++perf_stats_.fetch_stalls;
  }
}

void Core::decode() {
  if (decode_latch_.empty())
    return;

  auto trace = decode_latch_.peek();

  // check ibuffer capacity
  auto& ibuffer = ibuffers_.at(trace->wid);
  if (ibuffer->full()) {
    if (!trace->log_once(true)) {
      DT(4, this->name() << " ibuffer-stall: " << *trace);
    }
    ++perf_stats_.ibuf_stalls;
    return;
  } else {
    trace->log_once(false);
  }

  // release warp
  if (!trace->fetch_stall) {
    emulator_.resume(trace->wid);
  }

  DT(3, this->name() << "-pipeline decode: " << *trace);

  // insert to ibuffer
  ibuffer->push(trace);

  // added for DVFS, count what type of instr going into ibuffer.
  this->dvfs_record_ibuffer_enqueue(trace);

  decode_latch_.pop();
}

void Core::issue() {
  // dispatch operands
  for (uint32_t iw = 0; iw < ISSUE_WIDTH; ++iw) {
    auto& operand = operands_.at(iw);
    if (operand->Output.empty())
      continue;
    auto trace = operand->Output.peek();
    if (dispatchers_.at((int)trace->fu_type)->Inputs.at(iw).try_send(trace)) {
      operand->Output.pop();
    }
  }

  // issue ibuffer instructions
  for (uint32_t iw = 0; iw < ISSUE_WIDTH; ++iw) {
    bool has_instrs = false;
    BitVector<> ready_set(PER_ISSUE_WARPS);
    for (uint32_t w = 0; w < PER_ISSUE_WARPS; ++w) {
      uint32_t wid = w * ISSUE_WIDTH + iw;
      auto& ibuffer = ibuffers_.at(wid);
      if (ibuffer->empty())
        continue;
      // check scoreboard
      has_instrs = true;
      auto trace = ibuffer->peek();
      if (scoreboard_.in_use(trace)) {
        auto uses = scoreboard_.get_uses(trace);
        if (!trace->log_once(true)) {
          DTH(4, "*** scoreboard-stall: dependents={");
          for (uint32_t j = 0, n = uses.size(); j < n; ++j) {
            auto& use = uses.at(j);
            __unused (use);
            if (j) DTN(4, ", ");
            DTN(4, use.reg_type << use.reg_id << " (#" << use.uuid << ")");
          }
          DTN(4, "}, " << *trace << std::endl);
        }
        ++perf_stats_.scrb_stalls;
      } else {
        trace->log_once(false);
        ready_set.set(w); // mark instruction as ready
      }
    }

    if (ready_set.any()) {
      // // added for DVFS
      // BitVector<> selected_ready_set = ready_set;

      // if (dvfs_boost_transition_remaining_ != 0) {
      //   // 升频和降频都优先发射 LSU 指令
      //   // 原因：
      //   //   升频时 → 把 compute 留在 ibuffer，等频率升上去再发，效益最大
      //   //   降频时 → LSU 内存延迟长（几十~几百 cycle），足以掩盖 transition 代价
      //   //             pipeline gate 期间内存请求仍在路上，不浪费
      //   BitVector<> memory_ready_set(PER_ISSUE_WARPS);
      //   for (uint32_t w = 0; w < PER_ISSUE_WARPS; ++w) {
      //     if (!ready_set.test(w))
      //       continue;
      //     uint32_t wid = w * ISSUE_WIDTH + iw;
      //     auto trace = ibuffers_.at(wid)->peek();
      //     if (dvfs_is_transition_lsu_candidate(trace)) {
      //       memory_ready_set.set(w);
      //     }
      //   }
      //   // 如果有 LSU 指令就优先；如果没有则 fallback 到完整 ready_set，避免饿死
      //   if (memory_ready_set.any()) {
      //     selected_ready_set = memory_ready_set;
      //   }
      // }

      BitVector<> selected_ready_set = ready_set;

      auto policy = dvfs_current_policy();    // ★ 新增：问 FSM

      if (policy == DvfsIssuePolicy::LsuFirst) {
        // S2 / S4 / S5 都走这条路（原 M2 逻辑原封不动搬进来）
        BitVector<> memory_ready_set(PER_ISSUE_WARPS);
        for (uint32_t w = 0; w < PER_ISSUE_WARPS; ++w) {
          if (!ready_set.test(w)) continue;
          uint32_t wid = w * ISSUE_WIDTH + iw;
          auto trace = ibuffers_.at(wid)->peek();
          if (dvfs_is_transition_lsu_candidate(trace)) {
            memory_ready_set.set(w);
          }
        }
        if (memory_ready_set.any()) {
          selected_ready_set = memory_ready_set;
        }
      } else if (policy == DvfsIssuePolicy::FpFirst) {
        // ★ M3 新增：S3 post-boost 窗口，优先发 FPU
        BitVector<> fp_ready_set(PER_ISSUE_WARPS);
        for (uint32_t w = 0; w < PER_ISSUE_WARPS; ++w) {
          if (!ready_set.test(w)) continue;
          uint32_t wid = w * ISSUE_WIDTH + iw;
          auto trace = ibuffers_.at(wid)->peek();
          if (dvfs_classify_instr(trace) == DvfsInstrClass::FloatCompute) {
            fp_ready_set.set(w);
          }
        }
        if (fp_ready_set.any()) {
          selected_ready_set = fp_ready_set;
        }
      }


      // select one instruction from ready set
      // auto w = ibuffer_arbs_.at(iw).grant(ready_set);
      auto w = ibuffer_arbs_.at(iw).grant(selected_ready_set);
      uint32_t wid = w * ISSUE_WIDTH + iw;

      //====================================
      // //create a vector that store multiple previouse issued warp id 
      // static std::vector<uint32_t> last_issued_wid(ISSUE_WIDTH, 0xFFFFFFFF);
      // bool is_greedy = (wid == last_issued_wid[iw]);
      // last_issued_wid[iw] = wid; // update

      // // get the depth, of ibuffer, which is how many instr left in ibuff.
      // auto& ibuffer = ibuffers_.at(wid);
      // uint32_t current_ibuf_size = ibuffer->size();

      // // write to log
      // // static ensure only open once for simulation
      // // app means append, means append later simulation history 
      // // static std::ofstream issue_logger("issue_history.log", std::ios::app);
      // static std::ofstream issue_logger("issue_history.log");

      // // for logging warp greedy history
      // if (issue_logger.is_open()) {
      //     issue_logger << "Cycle: " << perf_stats_.cycles 
      //                  << " | Core: " << this->name() 
      //                  << " | Issue Slot: " << iw 
      //                  << " | Ready Mask: " << ready_set 
      //                  << " | Granted Local ID: " << w 
      //                  << " | Global Warp ID: " << wid 
      //                  << " | I-Buf Size: " << current_ibuf_size;
          
      //     // add greedy tag when happens.
      //     if (is_greedy) {
      //         issue_logger << " | *** GREEDY MATCH! ***";
      //     }
      //     issue_logger << "\n"; // \n faster than std::endl 
      // }
      //====================================

      auto& ibuffer = ibuffers_.at(wid); // removed this because used for log already 
      auto trace = ibuffer->peek();
      // to operand stage
      if (operands_.at(iw)->Input.try_send(trace)) {
        DT(3, this->name() << "-pipeline ibuffer: " << *trace);
        if (trace->wb) {
          // update scoreboard
          scoreboard_.reserve(trace);
        }
        //added for DVFS.
        this->dvfs_record_issue(trace);
        this->dvfs_record_inflight_enter(trace);   // ★ M4 新增：进入执行阶段 +1
        this->dvfs_record_ibuffer_dequeue(trace);
        ibuffer->pop();
      }
    }

    // track scoreboard stalls
    if (has_instrs && !ready_set.any()) {
      ++perf_stats_.scrb_stalls;
    }
  }
}

void Core::execute() {
  for (uint32_t fu = 0; fu < (uint32_t)FUType::Count; ++fu) {
    auto& dispatch = dispatchers_.at(fu);
    auto& func_unit = func_units_.at(fu);
    for (uint32_t iw = 0; iw < ISSUE_WIDTH; ++iw) {
      if (dispatch->Outputs.at(iw).empty())
        continue;
      auto trace = dispatch->Outputs.at(iw).peek();
      if (func_unit->Inputs.at(iw).try_send(trace)) {
        dispatch->Outputs.at(iw).pop();
      } else {
        // track functional unit stalls
        switch ((FUType)fu) {
        case FUType::ALU: ++perf_stats_.alu_stalls; break;
        case FUType::FPU: ++perf_stats_.fpu_stalls; break;
        case FUType::LSU: ++perf_stats_.lsu_stalls; break;
        case FUType::SFU: ++perf_stats_.sfu_stalls; break;
      #ifdef EXT_TCU_ENABLE
        case FUType::TCU: ++perf_stats_.tcu_stalls; break;
      #endif
      #ifdef EXT_V_ENABLE
        case FUType::VPU: ++perf_stats_.vpu_stalls; break;
      #endif
        default: assert(false);
        }
      }
    }
  }
}

void Core::commit() {
  // process completed instructions
  for (uint32_t iw = 0; iw < ISSUE_WIDTH; ++iw) {
    auto& commit_arb = commit_arbs_.at(iw);
    if (commit_arb->Outputs.at(0).empty())
      continue;
    auto trace = commit_arb->Outputs.at(0).peek().data;

    // advance to commit stage
    DT(3, this->name() << "-pipeline commit: " << *trace);
    assert(trace->cid == core_id_);

    // update scoreboard
    if (trace->eop) {
      if (trace->wb) {
        operands_.at(iw)->writeback(trace);
        scoreboard_.release(trace);
      }

      // instruction mix profiling
      switch (trace->fu_type) {
      case FUType::ALU: ++perf_stats_.alu_instrs; break;
      case FUType::FPU: ++perf_stats_.fpu_instrs; break;
      case FUType::LSU: ++perf_stats_.lsu_instrs; break;
      case FUType::SFU: ++perf_stats_.sfu_instrs; break;
    #ifdef EXT_TCU_ENABLE
      case FUType::TCU: ++perf_stats_.tcu_instrs; break;
    #endif
    #ifdef EXT_V_ENABLE
      case FUType::VPU: ++perf_stats_.vpu_instrs; break;
    #endif
      default: assert(false);
      }
      // added for DVFS
      this->dvfs_record_commit(trace);
      this->dvfs_record_inflight_exit(trace);      // ★ M4 新增：真正完成了，-1
      // track committed instructions
      perf_stats_.instrs += 1;
    #ifdef EXT_V_ENABLE
      if (std::get_if<VsetType>(&trace->op_type)
        || std::get_if<VlsType>(&trace->op_type)
        || std::get_if<VopType>(&trace->op_type)) {
        perf_stats_.vinstrs += 1;
      }
    #endif
      // instruction completed
      pending_instrs_.remove(trace);
    }

    // delete the trace
    trace_pool_.deallocate(trace, 1);

    commit_arb->Outputs.at(0).pop();
  }
}

int Core::get_exitcode() const {
  return emulator_.get_exitcode();
}

bool Core::running() const {
  if (emulator_.running() || !pending_instrs_.empty()) {
    return true;
  }
  return false;
}

bool Core::has_pending_instrs(uint32_t wid) const {
  uint32_t count = 0;
  for (auto trace : pending_instrs_) {
    if (trace->wid == wid)
      ++count;
  }
  return count > 1; // more than 1 because the current instruction is also counted
}

void Core::resume(uint32_t wid) {
  emulator_.resume(wid);
}

void Core::barrier_arrive(uint32_t bar_id, uint32_t count, uint32_t wid, bool is_sync_bar) {
  emulator_.barrier_arrive(bar_id, count, wid, is_sync_bar);
}

bool Core::barrier_wait(uint32_t bar_id, uint32_t phase, uint32_t wid) {
  return emulator_.barrier_wait(bar_id, phase, wid);
}

void Core::global_barrier_resume(uint32_t bar_id) {
  emulator_.global_barrier_resume(bar_id);
}

void Core::barrier_event_attach(uint32_t bar_id) {
  emulator_.barrier_event_attach(bar_id);
}

void Core::barrier_event_release(uint32_t bar_id) {
  emulator_.barrier_event_release(bar_id);
}

#ifdef EXT_DXA_ENABLE
bool Core::dxa_issue(uint32_t desc_slot,
                     uint32_t smem_addr,
                     const uint32_t coords[5],
                     uint32_t bar_id) {
  if (!dxa_engine_) {
    return false;
  }
  return dxa_engine_->issue(desc_slot, smem_addr, coords, bar_id);
}

static inline uint32_t dxa_elem_bytes(uint32_t meta) {
  uint32_t enc = (meta >> VX_DXA_DESC_META_ELEMSZ_LSB) & ((1u << VX_DXA_DESC_META_ELEMSZ_BITS) - 1u);
  return 1u << enc;
}

static inline uint32_t dxa_rank(uint32_t meta) {
  uint32_t rank = (meta >> VX_DXA_DESC_META_DIM_LSB) & ((1u << VX_DXA_DESC_META_DIM_BITS) - 1u);
  if (rank == 0)
    return 1;
  if (rank > 5)
    return 5;
  return rank;
}

struct dxa_copy_cfg_t {
  bool is_s2g;
  uint32_t rank;
  uint32_t elem_bytes;
  uint32_t tile0;
  uint32_t tile1;
};

static inline bool dxa_build_copy_cfg(const DxaDCRS::Descriptor& desc, dxa_copy_cfg_t* cfg) {
  uint32_t rank = dxa_rank(desc.meta);
  if (rank > 2) {
    // Current reboot phase supports rank-1 and rank-2 copy path only.
    return false;
  }

  cfg->is_s2g = false;  // Always g2s; s2g removed with flags
  cfg->rank = rank;
  cfg->elem_bytes = dxa_elem_bytes(desc.meta);
  cfg->tile0 = std::max<uint32_t>(1, desc.tile_sizes[0]);
  cfg->tile1 = (rank >= 2) ? std::max<uint32_t>(1, desc.tile_sizes[1]) : 1u;
  return true;
}

static inline bool dxa_in_bounds(const DxaDCRS::Descriptor& desc, const dxa_copy_cfg_t& cfg, uint32_t i0, uint32_t i1) {
  bool ok0 = (i0 < desc.sizes[0]);
  bool ok1 = (cfg.rank < 2) || (i1 < desc.sizes[1]);
  return ok0 && ok1;
}

static inline uint64_t dxa_global_addr(const DxaDCRS::Descriptor& desc, const dxa_copy_cfg_t& cfg, uint32_t i0, uint32_t i1) {
  uint64_t addr = desc.base_addr + uint64_t(i0) * cfg.elem_bytes;
  if (cfg.rank >= 2) {
    addr += uint64_t(i1) * uint64_t(desc.strides[0]);
  }
  return addr;
}

static inline uint64_t dxa_shared_addr(const dxa_copy_cfg_t& cfg, uint32_t smem_addr, uint32_t x, uint32_t y) {
  return uint64_t(smem_addr) + (uint64_t(y) * cfg.tile0 + x) * cfg.elem_bytes;
}

bool Core::dxa_estimate(uint32_t desc_slot, uint32_t* total_elems, uint32_t* elem_bytes) {
  if (desc_slot >= VX_DCR_DXA_DESC_COUNT)
    return false;

  auto desc = dcrs_.dxa_dcrs.read_descriptor(desc_slot);
  dxa_copy_cfg_t cfg;
  if (!dxa_build_copy_cfg(desc, &cfg)) {
    return false;
  }

  if (total_elems) {
    *total_elems = cfg.tile0 * cfg.tile1;
  }
  if (elem_bytes) {
    *elem_bytes = cfg.elem_bytes;
  }
  return true;
}

bool Core::dxa_copy(uint32_t desc_slot, uint32_t smem_addr, const uint32_t coords[5], uint32_t* bytes_copied) {
  if (desc_slot >= VX_DCR_DXA_DESC_COUNT)
    return false;

  auto desc = dcrs_.dxa_dcrs.read_descriptor(desc_slot);
  dxa_copy_cfg_t cfg;
  if (!dxa_build_copy_cfg(desc, &cfg)) {
    return false;
  }

  uint64_t copied = 0;
  for (uint32_t y = 0; y < cfg.tile1; ++y) {
    for (uint32_t x = 0; x < cfg.tile0; ++x) {
      uint32_t i0 = coords[0] + x;
      uint32_t i1 = coords[1] + y;
      uint64_t saddr = dxa_shared_addr(cfg, smem_addr, x, y);
      if (dxa_in_bounds(desc, cfg, i0, i1)) {
        uint64_t gaddr = dxa_global_addr(desc, cfg, i0, i1);
        uint64_t value = 0;
        if (cfg.is_s2g) {
          this->dcache_read(&value, saddr, cfg.elem_bytes);
          this->dcache_write(&value, gaddr, cfg.elem_bytes);
        } else {
          this->dcache_read(&value, gaddr, cfg.elem_bytes);
          this->dcache_write(&value, saddr, cfg.elem_bytes);
        }
      } else {
        if (!cfg.is_s2g) {
          uint64_t fill = desc.cfill;
          this->dcache_write(&fill, saddr, cfg.elem_bytes);
        }
      }
      copied += cfg.elem_bytes;
    }
  }

  if (bytes_copied) {
    *bytes_copied = uint32_t(copied);
  }
  return true;
}
#endif

bool Core::wspawn(uint32_t num_warps, Word nextPC) {
  return emulator_.wspawn(num_warps, nextPC);
}

bool Core::setTmask(uint32_t wid, const ThreadMask& tmask) {
  return emulator_.setTmask(wid, tmask);
}

void Core::attach_ram(RAM* ram) {
  emulator_.attach_ram(ram);
}

Core::PerfStats& Core::perf_stats() {
  perf_stats_.opds_stalls = 0;
  for (uint32_t iw = 0; iw < ISSUE_WIDTH; ++iw) {
    perf_stats_.opds_stalls += operands_.at(iw)->total_stalls();
  }
  return perf_stats_;
}

const Core::PerfStats& Core::perf_stats() const {
  perf_stats_.opds_stalls = 0;
  for (uint32_t iw = 0; iw < ISSUE_WIDTH; ++iw) {
    perf_stats_.opds_stalls += operands_.at(iw)->total_stalls();
  }
  return perf_stats_;
}

#ifdef VM_ENABLE
void Core::set_satp(uint64_t satp) {
  emulator_.set_satp(satp); //JAEWON wit, tid???
  // emulator_.set_csr(VX_CSR_SATP,satp,0,0); //JAEWON wit, tid???
}
#endif



// Below are added fucntion for DVFS. 

void Core::dvfs_apply_mix_delta(DvfsMixStats* stats, DvfsInstrClass instr_class, int64_t delta) {
  if (nullptr == stats || DvfsInstrClass::Neutral == instr_class || 0 == delta) {
    return;
  }

  auto apply_delta = [delta](uint64_t* value) {
    assert(value != nullptr);
    if (delta > 0) {
      *value += uint64_t(delta);
    } else {
      uint64_t amount = uint64_t(-delta);
      assert(*value >= amount);
      *value -= amount;
    }
  };

  switch (instr_class) {
  case DvfsInstrClass::Memory:
    apply_delta(&stats->memory);
    break;
  case DvfsInstrClass::IntCompute:
    apply_delta(&stats->int_compute);
    break;
  case DvfsInstrClass::FloatCompute:
    apply_delta(&stats->float_compute);
    break;
  case DvfsInstrClass::Neutral:
    break;
  default:
    assert(false);
  }
}

Core::DvfsInstrClass Core::dvfs_classify_instr(instr_trace_t* trace) {
  assert(trace != nullptr);

  if (std::get_if<AluType>(&trace->op_type)
   || std::get_if<MdvType>(&trace->op_type)
   || std::get_if<VoteType>(&trace->op_type)
   || std::get_if<ShflType>(&trace->op_type)) {
    return DvfsInstrClass::IntCompute;
  }

  if (std::get_if<FpuType>(&trace->op_type)) {
    return DvfsInstrClass::FloatCompute;
  }

  if (auto lsu_type = std::get_if<LsuType>(&trace->op_type)) {
    return (*lsu_type == LsuType::FENCE) ? DvfsInstrClass::Neutral : DvfsInstrClass::Memory;
  }

  if (std::get_if<AmoType>(&trace->op_type)) {
    return DvfsInstrClass::Memory;
  }

  if (std::get_if<BrType>(&trace->op_type)
   || std::get_if<CsrType>(&trace->op_type)
   || std::get_if<WctlType>(&trace->op_type)) {
    return DvfsInstrClass::Neutral;
  }

#ifdef EXT_V_ENABLE
  if (std::get_if<VlsType>(&trace->op_type)) {
    return DvfsInstrClass::Memory;
  }
  if (std::get_if<VopType>(&trace->op_type)) {
    return DvfsInstrClass::FloatCompute;
  }
  if (std::get_if<VsetType>(&trace->op_type)) {
    return DvfsInstrClass::Neutral;
  }
#endif

#ifdef EXT_TCU_ENABLE
  if (std::get_if<TcuType>(&trace->op_type)) {
    return DvfsInstrClass::FloatCompute;
  }
#endif

#ifdef EXT_DXA_ENABLE
  if (std::get_if<DxaType>(&trace->op_type)) {
    return DvfsInstrClass::Neutral;
  }
#endif

  return DvfsInstrClass::Neutral;
}

// ============================================================
// [DVFS V3 + V4] 升级版预测器
//   P1 —— 空 ibuffer guard:样本太少就保持当前频率,不做预测
//          (修掉 total=0 时 score=0 → 误判 LOW 的 bug)
//   P2 —— 双阈值滞回:升档阈值严格、降档阈值宽松,中间死区不切
//   P4 —— issued_mix fallback (BFS fix):
//          当 ibuffer 总数 < kMinSampleSize 时,不直接放弃,而是回退到
//          用本 epoch 的 issued_mix 作为 signature。原因:BFS 这种 tight
//          pipeline 的 workload,issue rate ≈ fetch rate,ibuffer 每次
//          snapshot 都是空的,但 issued_mix 每 epoch 仍有几十条有效指令,
//          足够当 workload signature 用。没这个 fallback,BFS 会在中段
//          stuck 在 LOW 数百个 epoch(见 V4 BFS 日志 epoch 55-477)。
// ============================================================
Core::DvfsFreqState Core::dvfs_predict_freq(const DvfsMixStats& ibuffer_snapshot,
                                            const DvfsMixStats& issued_mix,
                                            DvfsFreqState current_freq) {
  const uint64_t kMinSampleSize = 4;

  uint64_t ibuf_total = ibuffer_snapshot.memory
                      + ibuffer_snapshot.int_compute
                      + ibuffer_snapshot.float_compute;

  // ---- [P1 + P4] 样本源选择:优先 ibuffer(lookahead),不足时 fallback 到 issued ----
  //   优先级理由:ibuffer 是"接下来要跑的",比 issued("刚才跑的")更前瞻。
  //   只有当 ibuffer 样本不够时,才用 issued 垫底。
  const DvfsMixStats* signature = &ibuffer_snapshot;
  uint64_t total = ibuf_total;

  if (ibuf_total < kMinSampleSize) {
    uint64_t issued_total = issued_mix.memory
                          + issued_mix.int_compute
                          + issued_mix.float_compute;
    if (issued_total >= kMinSampleSize) {
      // Fallback 成立:用本 epoch 实际发射的成分代替
      signature = &issued_mix;
      total     = issued_total;
    } else {
      // ibuffer 和 issued 都没数据 → 真的没信号,保持当前频率
      return current_freq;
    }
  }

  // score 公式不变:FP 权重=2,INT 权重=1,MEM 权重=0;范围 [0, 2]
  // 只是 signature 可能是 ibuffer 或 issued
  double score = (1.0 * double(signature->int_compute)
               + 2.0 * double(signature->float_compute))
               / double(std::max<uint64_t>(1, total));

  // ---- [P2] 双阈值滞回 ----
  // 原单阈值:LOW/BASE 边界=0.35,BASE/HIGH 边界=0.80
  // 现双阈值:在每条边界两侧 ±0.05 开出一个 0.10 宽的"死区",死区内保持当前档
  //
  //              LOW                BASE                   HIGH
  //        |---------0.30--[死区]--0.40---------0.75--[死区]--0.85---------|
  //                  ↑              ↑             ↑             ↑
  //             BASE→LOW      LOW→BASE     HIGH→BASE      BASE→HIGH
  //              (降)           (升)         (降)            (升)
  const double kUpToBase   = 0.40;   // 升档触发:LOW → BASE
  const double kUpToHigh   = 0.85;   // 升档触发:BASE/LOW → HIGH
  const double kDownToBase = 0.75;   // 降档触发:HIGH → BASE
  const double kDownToLow  = 0.30;   // 降档触发:BASE/HIGH → LOW

  switch (current_freq) {
    case DvfsFreqState::Low:
      // 当前 LOW,只考虑升档(越级升到 HIGH 也允许)
      if (score >= kUpToHigh) return DvfsFreqState::High;
      if (score >= kUpToBase) return DvfsFreqState::Base;
      return DvfsFreqState::Low;

    case DvfsFreqState::Base:
      // 当前 BASE,上下都要判
      if (score >= kUpToHigh)  return DvfsFreqState::High;
      if (score <  kDownToLow) return DvfsFreqState::Low;
      return DvfsFreqState::Base;

    case DvfsFreqState::High:
      // 当前 HIGH,只考虑降档(越级降到 LOW 也允许)
      if (score <  kDownToLow)  return DvfsFreqState::Low;
      if (score <  kDownToBase) return DvfsFreqState::Base;
      return DvfsFreqState::High;
  }
  return current_freq;   // 防御性:理论不可达
}

const char* Core::dvfs_freq_to_string(DvfsFreqState state) {
  switch (state) {
  case DvfsFreqState::Low:
    return "LOW";
  case DvfsFreqState::Base:
    return "BASE";
  case DvfsFreqState::High:
    return "HIGH";
  default:
    assert(false);
    return "UNKNOWN";
  }
}

// added for DVFS V2.
const char* Core::dvfs_state_to_string(DvfsFsmState state) {
  switch (state) {
    case DvfsFsmState::Stable:         return "STABLE";
    case DvfsFsmState::TransitionUp:   return "TRANS_UP";
    case DvfsFsmState::PostBoost:      return "POST_BOOST";
    case DvfsFsmState::TransitionDown: return "TRANS_DOWN";
    case DvfsFsmState::Defer:          return "DEFER";
    default:
      assert(false);
      return "UNKNOWN";
  }
}

// ============================================================
// [DVFS V4 Scoreboard-Aware] stall 原因分类
//
// 设计思路：
//   ibuffer 的成分（int/fp/mem）只能告诉 DVFS "接下来想跑什么"，
//   但回答不了 "为什么没在跑"。后者要看 scoreboard。
//
//   - 有 issue 活动                          → NoStall（信任原 predictor）
//   - ibuf 空 + scoreboard 空                → NoWork（真闲，要降频省能量）
//   - scoreboard 主导是 LSU                  → MemoryWait（频率不影响 latency）
//   - scoreboard 主导是 FPU/ALU              → ComputeHazard（算力卡住，不能降）
//   - 其它                                   → Mixed（信号不清，照原决策走）
// ============================================================
Core::DvfsStallReason Core::dvfs_classify_stall(uint64_t issued_total) const {
  if (issued_total > 0) {
    return DvfsStallReason::NoStall;
  }

  // ibuf 总条数（已 fetched & decoded、等 issue 的指令）
  uint64_t ibuf_total = 0;
  for (const auto& w : dvfs_ibuffer_mix_) {
    ibuf_total += w.memory + w.int_compute + w.float_compute;
  }

  // scoreboard 里挂着的 in-flight 写回指令分类
  auto sb = scoreboard_.pending_summary();

  // 真空闲：前端、scoreboard 都空
  if (ibuf_total == 0 && sb.total == 0) {
    return DvfsStallReason::NoWork;
  }

  // 把 FP/ALU 合并成"compute pending"，对比 LSU
  uint32_t compute_pending = sb.alu + sb.fpu;
  if (sb.lsu > compute_pending) {
    return DvfsStallReason::MemoryWait;
  }
  if (compute_pending > sb.lsu) {
    return DvfsStallReason::ComputeHazard;
  }
  return DvfsStallReason::Mixed;
}

const char* Core::dvfs_stall_to_string(DvfsStallReason r) {
  switch (r) {
    case DvfsStallReason::NoStall:       return "NO_STALL";
    case DvfsStallReason::NoWork:        return "NO_WORK";
    case DvfsStallReason::MemoryWait:    return "MEM_WAIT";
    case DvfsStallReason::ComputeHazard: return "COMPUTE_HZ";
    case DvfsStallReason::Mixed:         return "MIXED";
    default:
      assert(false);
      return "UNKNOWN";
  }
}

bool Core::dvfs_is_transition_lsu_candidate(instr_trace_t* trace) {
  if (nullptr == trace) {
    return false;
  }

  if (auto lsu_type = std::get_if<LsuType>(&trace->op_type)) {
    return (*lsu_type == LsuType::LOAD) || (*lsu_type == LsuType::STORE);
  }

#ifdef EXT_V_ENABLE
  if (std::get_if<VlsType>(&trace->op_type)) {
    return true;
  }
#endif

  return false;
}

Core::DvfsMixStats Core::dvfs_ibuffer_snapshot() const {
  DvfsMixStats snapshot;
  for (const auto& per_warp : dvfs_ibuffer_mix_) {
    snapshot.memory += per_warp.memory;
    snapshot.int_compute += per_warp.int_compute;
    snapshot.float_compute += per_warp.float_compute;
  }
  return snapshot;
}


void Core::dvfs_log_epoch(const DvfsMixStats& ibuffer_snapshot) const {
  static std::ofstream dvfs_pretty_log;
  static std::ofstream dvfs_csv_log;
  static bool pretty_header_written = false;
  static bool csv_header_written = false;

  auto write_mix = [](std::ostream& os, const char* label, const DvfsMixStats& stats) {
    os << label
       << "(mem=" << stats.memory
       << ", int=" << stats.int_compute
       << ", float=" << stats.float_compute
       << ')';
  };

  if (!dvfs_pretty_log.is_open()) {
    dvfs_pretty_log.open("simx_dvfs_epoch.log", std::ios::out);
  }

  if (!dvfs_csv_log.is_open()) {
    dvfs_csv_log.open("simx_dvfs_epoch.csv", std::ios::out);
  }

  if (!dvfs_pretty_log.is_open() && !dvfs_csv_log.is_open()) {
    return;
  }

  // if (dvfs_pretty_log.is_open() && !pretty_header_written) {
  //   dvfs_pretty_log << "# DVFS epoch log (human-readable)\n"
  //                   << "# Fields: epoch, cycles, core, freq, transition_active | "
  //                   << "ibuf(mem/int/float) | issued(mem/int/float) | committed(mem/int/float)\n";
  //   pretty_header_written = true;
  // }
  // updated for DVFS V2.
  if (dvfs_pretty_log.is_open() && !pretty_header_written) {
    dvfs_pretty_log << "# DVFS epoch log (human-readable)\n"
                    << "# Fields: epoch, cycles, core, freq, state, defer_cnt, pb_rem, "
                    << "transition_active | ibuf(mem/int/float) | issued(mem/int/float) | "
                    << "committed(mem/int/float) | inflight(fp/int/mem) | "
                    << "stall_reason, idle_cnt\n";    // ★ V4 新增
    pretty_header_written = true;
  }

  if (dvfs_csv_log.is_open() && !csv_header_written) {
    dvfs_csv_log << "cycle_start,cycle_end,core,predicted_freq,"
                 << "ibuf_mem,ibuf_int,ibuf_float,"
                 << "issued_mem,issued_int,issued_float,"
                 << "committed_mem,committed_int,committed_float,"
                 << "transition_active,"
                 // added for DVFS V2.
                 << "fsm_state,defer_count,post_boost_remaining,"        // ★ 新增
                 << "inflight_fp,inflight_int,inflight_mem,"             // ★ 新增
                 // [DVFS V4 Scoreboard-Aware]
                 << "stall_reason,idle_epoch_count\n";                    // ★ V4 新增
    csv_header_written = true;
  }

  uint64_t epoch_idx = dvfs_epoch_start_cycle_ / std::max<uint64_t>(1, dvfs_epoch_cycles_);
  uint64_t epoch_end_cycle = perf_stats_.cycles - 1;

  if (dvfs_pretty_log.is_open()) {
    dvfs_pretty_log << "epoch=" << epoch_idx
                    << " cycles=" << dvfs_epoch_start_cycle_ << '-' << epoch_end_cycle
                    << " core=" << this->id()
                    << " freq=" << dvfs_freq_to_string(dvfs_epoch_freq_state_)
                    << " state=" << dvfs_state_to_string(dvfs_state_)         // ★ 新增
                    << " defer_cnt=" << dvfs_defer_count_                     // ★ 新增
                    << " pb_rem=" << dvfs_post_boost_remaining_               // ★ 新增
                    << " transition_active=" << (dvfs_epoch_transition_active_ ? "yes" : "no")
                    << " | ";
    write_mix(dvfs_pretty_log, "ibuf", ibuffer_snapshot);
    dvfs_pretty_log << " | ";
    write_mix(dvfs_pretty_log, "issued", dvfs_epoch_issued_mix_);
    dvfs_pretty_log << " | ";
    write_mix(dvfs_pretty_log, "committed", dvfs_epoch_committed_mix_);
    dvfs_pretty_log << " | inflight(fp=" << dvfs_inflight_fp_                 // ★ 新增
                    << ", int=" << dvfs_inflight_int_
                    << ", mem=" << dvfs_inflight_mem_ << ')';
    // [DVFS V4 Scoreboard-Aware]
    dvfs_pretty_log << " | stall=" << dvfs_stall_to_string(dvfs_last_stall_reason_)
                    << " idle_cnt=" << dvfs_idle_epoch_count_;
    dvfs_pretty_log << '\n';
    dvfs_pretty_log.flush();
  }

  if (dvfs_csv_log.is_open()) {
    dvfs_csv_log << dvfs_epoch_start_cycle_
                 << ',' << epoch_end_cycle
                 << ',' << this->id()
                 << ',' << dvfs_freq_to_string(dvfs_epoch_freq_state_)
                 << ',' << ibuffer_snapshot.memory
                 << ',' << ibuffer_snapshot.int_compute
                 << ',' << ibuffer_snapshot.float_compute
                 << ',' << dvfs_epoch_issued_mix_.memory
                 << ',' << dvfs_epoch_issued_mix_.int_compute
                 << ',' << dvfs_epoch_issued_mix_.float_compute
                 << ',' << dvfs_epoch_committed_mix_.memory
                 << ',' << dvfs_epoch_committed_mix_.int_compute
                 << ',' << dvfs_epoch_committed_mix_.float_compute
                 << ',' << (dvfs_epoch_transition_active_ ? 1 : 0)
                 // added for DVFS V2.
                 << ',' << dvfs_state_to_string(dvfs_state_)       // ★ 新增
                 << ',' << dvfs_defer_count_                       // ★ 新增
                 << ',' << dvfs_post_boost_remaining_              // ★ 新增
                 << ',' << dvfs_inflight_fp_                       // ★ 新增
                 << ',' << dvfs_inflight_int_                      // ★ 新增
                 << ',' << dvfs_inflight_mem_                      // ★ 新增
                 // [DVFS V4 Scoreboard-Aware]
                 << ',' << dvfs_stall_to_string(dvfs_last_stall_reason_)
                 << ',' << dvfs_idle_epoch_count_
                 << '\n';
    dvfs_csv_log.flush();
  }
}


void Core::dvfs_reset() {
  dvfs_epoch_cycles_ = 1000;
  // dvfs_boost_transition_cycles_ = 8; // removed since using look up table now
  dvfs_epoch_start_cycle_ = 0;
  dvfs_epoch_freq_state_ = DvfsFreqState::Base;
  dvfs_boost_transition_remaining_ = 0;
  dvfs_epoch_transition_active_ = false;
  dvfs_ibuffer_mix_.assign(arch_.num_warps(), DvfsMixStats{});
  dvfs_epoch_issued_mix_ = DvfsMixStats{};
  dvfs_epoch_committed_mix_ = DvfsMixStats{};

  // for DVFS V2.
  // ===== 下面是新加的（和你在 Step 1.3 加的成员一一对应）=====
  dvfs_state_                = DvfsFsmState::Stable;    // FSM 起点是 Stable
  dvfs_target_freq_          = DvfsFreqState::Base;     // 初始没有目标频率
  dvfs_post_boost_remaining_ = 0;                       // M3 倒计时清零
  dvfs_defer_remaining_      = 0;                       // M5 倒计时清零
  dvfs_defer_count_          = 0;                       // defer 轮数清零

  dvfs_inflight_fp_  = 0;                               // M4 计数器清零
  dvfs_inflight_int_ = 0;
  dvfs_inflight_mem_ = 0;

  // [DVFS V3 P3] cooldown 清零,保证 reset 之后第一个 epoch 可以自由切换
  dvfs_cooldown_remaining_ = 0;

  // [DVFS V4 Scoreboard-Aware] 复位 stall 分类相关状态
  dvfs_last_stall_reason_ = DvfsStallReason::NoStall;
  dvfs_idle_epoch_count_  = 0;
}

void Core::dvfs_record_ibuffer_enqueue(instr_trace_t* trace) {
  assert(trace != nullptr);
  assert(trace->wid < dvfs_ibuffer_mix_.size());
  dvfs_apply_mix_delta(&dvfs_ibuffer_mix_.at(trace->wid), dvfs_classify_instr(trace), 1);
}

void Core::dvfs_record_ibuffer_dequeue(instr_trace_t* trace) {
  assert(trace != nullptr);
  assert(trace->wid < dvfs_ibuffer_mix_.size());
  dvfs_apply_mix_delta(&dvfs_ibuffer_mix_.at(trace->wid), dvfs_classify_instr(trace), -1);
}

void Core::dvfs_record_issue(instr_trace_t* trace) {
  assert(trace != nullptr);
  dvfs_apply_mix_delta(&dvfs_epoch_issued_mix_, dvfs_classify_instr(trace), 1);
}

void Core::dvfs_record_commit(instr_trace_t* trace) {
  assert(trace != nullptr);
  dvfs_apply_mix_delta(&dvfs_epoch_committed_mix_, dvfs_classify_instr(trace), 1);
}



// // finishe current opoch and start a new one. 

// void Core::dvfs_update_epoch() {
//   auto ibuffer_snapshot = dvfs_ibuffer_snapshot();
//   dvfs_log_epoch(ibuffer_snapshot);

//   auto next_freq_state = dvfs_predict_freq(ibuffer_snapshot);
//   bool start_boost_transition = (next_freq_state == DvfsFreqState::High)
//                              && (dvfs_epoch_freq_state_ != DvfsFreqState::High);

//   dvfs_epoch_start_cycle_ = perf_stats_.cycles;
//   dvfs_epoch_freq_state_ = next_freq_state;
//   dvfs_epoch_transition_active_ = false;
//   dvfs_epoch_issued_mix_ = DvfsMixStats{};
//   dvfs_epoch_committed_mix_ = DvfsMixStats{};

//   if (start_boost_transition) {
//     dvfs_boost_transition_remaining_ = dvfs_boost_transition_cycles_;
//   } else if (next_freq_state != DvfsFreqState::High) {
//     dvfs_boost_transition_remaining_ = 0;
//   }
// }
// void Core::dvfs_update_epoch() {
//   auto ibuffer_snapshot = dvfs_ibuffer_snapshot();
//   dvfs_log_epoch(ibuffer_snapshot);

//   auto next_freq_state = dvfs_predict_freq(ibuffer_snapshot);

//   // 查表获取 transition 代价（所有方向，状态相同时返回 0）
//   uint32_t cost = dvfs_transition_cost(dvfs_epoch_freq_state_, next_freq_state);

//   dvfs_epoch_start_cycle_ = perf_stats_.cycles;
//   dvfs_epoch_freq_state_  = next_freq_state;
//   dvfs_epoch_transition_active_ = false;
//   dvfs_epoch_issued_mix_    = DvfsMixStats{};
//   dvfs_epoch_committed_mix_ = DvfsMixStats{};

//   // 统一设置 remaining，cost=0（不切换/相同状态）时 transition 自动不触发
//   dvfs_boost_transition_remaining_ = cost;
// }

void Core::dvfs_update_epoch() {
  auto ibuffer_snapshot = dvfs_ibuffer_snapshot();

  // [DVFS V4 Scoreboard-Aware] 先分类 stall 原因,然后驱动后续决策
  //   注意：必须用 reset 之前的 issued_mix 才能判断本 epoch 是否有 issue 活动
  uint64_t issued_total = dvfs_epoch_issued_mix_.memory
                        + dvfs_epoch_issued_mix_.int_compute
                        + dvfs_epoch_issued_mix_.float_compute;
  auto stall_reason = dvfs_classify_stall(issued_total);
  dvfs_last_stall_reason_ = stall_reason;

  // 维护 idle epoch 计数器（治 over-stay 用）
  if (stall_reason == DvfsStallReason::NoWork) {
    ++dvfs_idle_epoch_count_;
  } else {
    dvfs_idle_epoch_count_ = 0;
  }

  dvfs_log_epoch(ibuffer_snapshot);

  // [DVFS V3 P1+P2 / V4 P4] 把 issued_mix 也传进去
  //   predictor 内部会先试 ibuffer(lookahead),不够再 fallback 到 issued
  //   注意:必须在 dvfs_epoch_issued_mix_ 被 reset 之前调用(下面才 reset)
  auto predicted_freq = dvfs_predict_freq(ibuffer_snapshot,
                                          dvfs_epoch_issued_mix_,
                                          dvfs_epoch_freq_state_);

  // epoch 边界：重置 per-epoch 统计，不管 FSM 状态都要做
  dvfs_epoch_start_cycle_    = perf_stats_.cycles;
  dvfs_epoch_issued_mix_     = DvfsMixStats{};
  dvfs_epoch_committed_mix_  = DvfsMixStats{};

  // [DVFS V3 P3] 每个 epoch 都递减 cooldown(不论 FSM 状态)
  //              FSM transition 期间也会消耗 cooldown,让冷却时间覆盖整个切换过程
  if (dvfs_cooldown_remaining_ > 0) {
    --dvfs_cooldown_remaining_;
  }

  // ★ 关键守卫：FSM 不在稳态（正在 transition/defer/post-boost）就忽略本次决策
  //            避免中途打断 FSM
  if (dvfs_state_ != DvfsFsmState::Stable) {
    return;
  }

  // ============================================================
  // [DVFS V4 Scoreboard-Aware] 用 stall_reason 修正 predicted_freq
  // ============================================================
  // (1) ComputeHazard：算力被 RAW hazard 卡住，不能降频
  //     原 predictor 看到 "score 低 + issued 少" 会错判 LOW
  //     scoreboard 告诉我们 FP/ALU 还在排队，降频只会拖更慢
  if (stall_reason == DvfsStallReason::ComputeHazard
      && static_cast<int>(predicted_freq) < static_cast<int>(dvfs_epoch_freq_state_)) {
    predicted_freq = dvfs_epoch_freq_state_;   // 阻止任何降频
  }

  // (2) MemoryWait：等 mem latency，频率帮不上忙
  //     当前 HIGH 而 predictor 仍想保持 HIGH，强制降到 BASE 省能
  //     不直接降到 LOW，因为下条计算指令一回来还是要算
  if (stall_reason == DvfsStallReason::MemoryWait
      && dvfs_epoch_freq_state_ == DvfsFreqState::High
      && predicted_freq == DvfsFreqState::High) {
    predicted_freq = DvfsFreqState::Base;
  }

  // (3) NoWork：连续 N epoch 真空闲，强制降到 LOW
  //     这是 over-stay 的根治方案：HIGH→LOW 差 2 档会自动走紧急通道
  //     绕过 cooldown，立刻生效
  static constexpr uint32_t kIdleForceDownThreshold = 3;
  if (stall_reason == DvfsStallReason::NoWork
      && dvfs_idle_epoch_count_ >= kIdleForceDownThreshold
      && static_cast<int>(dvfs_epoch_freq_state_) > static_cast<int>(DvfsFreqState::Low)) {
    predicted_freq = DvfsFreqState::Low;
    dvfs_idle_epoch_count_ = 0;   // 触发后归零，避免 cooldown 期内反复触发
  }
  // ============================================================

  // 稳态下：频率没变就什么也不做
  if (predicted_freq == dvfs_epoch_freq_state_) {
    return;
  }

  // [DVFS V3 P3] cooldown 检查 + 紧急通道
  //   - 常规切换(差 1 档,如 BASE↔HIGH 或 BASE↔LOW):受 cooldown 约束
  //   - 紧急切换(差 2 档,如 LOW↔HIGH):说明 workload 剧变,立刻放行,不等 cooldown
  int freq_diff = static_cast<int>(predicted_freq) - static_cast<int>(dvfs_epoch_freq_state_);
  if (freq_diff < 0) freq_diff = -freq_diff;
  bool is_emergency = (freq_diff >= 2);
  if (dvfs_cooldown_remaining_ > 0 && !is_emergency) {
    return;   // 冷却期内,按兵不动
  }

  dvfs_target_freq_ = predicted_freq;

  bool is_upscale = (static_cast<int>(predicted_freq)
                   > static_cast<int>(dvfs_epoch_freq_state_));

  if (is_upscale) {
    // ---- 升频：立刻进 S2，不需要 defer ----
    dvfs_state_ = DvfsFsmState::TransitionUp;
    dvfs_boost_transition_remaining_ =
        dvfs_transition_cost(dvfs_epoch_freq_state_, predicted_freq);
  } else {
    // ---- 降频：先看 in-flight FP ----
    if (dvfs_safe_to_downscale()) {
      // 没有 FP 残留 → 直接 S4 降
      dvfs_state_ = DvfsFsmState::TransitionDown;
      dvfs_boost_transition_remaining_ =
          dvfs_transition_cost(dvfs_epoch_freq_state_, predicted_freq);
    } else {
      // ★ 有 FP 残留 → 进 S5 defer 等它 drain
      dvfs_state_           = DvfsFsmState::Defer;
      dvfs_defer_remaining_ = 100;
      dvfs_defer_count_     = 0;
    }
  }

  // [DVFS V3 P3] 刚启动一次 transition,设置 cooldown
  //              接下来 kCooldownEpochs 个 epoch 内,常规切换会被阻止(紧急切换仍放行)
  //              调大 → 更稳但响应慢;调小 → 更快但可能抖动
  const uint64_t kCooldownEpochs = 5;
  dvfs_cooldown_remaining_ = kCooldownEpochs;
}



// added for look up table
uint32_t Core::dvfs_transition_cost(DvfsFreqState from, DvfsFreqState to) {
    //
    // 3×3 查找表，单位：cycle
    // 行 = 当前频率（from），列 = 目标频率（to）
    // Low=0, Base=1, High=2
    //
    //                  To:Low   To:Base   To:High
    // From: Low     [    0,      15,       30   ]
    // From: Base    [    4,       0,       12   ]
    // From: High    [    8,       5,        0   ]
    //
    // 设计原则：
    //   升频（右上三角）代价大 → 需要先升电压，再 PLL 重锁
    //   降频（左下三角）代价小 → 可以直接降频，电压慢慢跟上
    //   Low→High 最贵，跨越两个电压级别
    //   对角线 = 0，不切换就没有代价
    //
    static constexpr uint32_t kCostTable[3][3] = {
        {  0,  15,  30 },   // from Low
        {  4,   0,  12 },   // from Base
        {  8,   5,   0 },   // from High
    };
    uint32_t f = static_cast<uint32_t>(from);
    uint32_t t = static_cast<uint32_t>(to);
    assert(f < 3 && t < 3);
    return kCostTable[f][t];
}

void Core::dvfs_record_inflight_enter(instr_trace_t* trace) {
  assert(trace != nullptr);
  switch (dvfs_classify_instr(trace)) {
    case DvfsInstrClass::FloatCompute:
      ++dvfs_inflight_fp_;
      break;
    case DvfsInstrClass::IntCompute:
      ++dvfs_inflight_int_;
      break;
    case DvfsInstrClass::Memory:
      ++dvfs_inflight_mem_;
      break;
    case DvfsInstrClass::Neutral:
      break;  // branch/csr/fence 等不计 in-flight
  }
}

void Core::dvfs_record_inflight_exit(instr_trace_t* trace) {
  assert(trace != nullptr);
  switch (dvfs_classify_instr(trace)) {
    case DvfsInstrClass::FloatCompute:
      assert(dvfs_inflight_fp_ > 0);
      --dvfs_inflight_fp_;
      break;
    case DvfsInstrClass::IntCompute:
      assert(dvfs_inflight_int_ > 0);
      --dvfs_inflight_int_;
      break;
    case DvfsInstrClass::Memory:
      assert(dvfs_inflight_mem_ > 0);
      --dvfs_inflight_mem_;
      break;
    case DvfsInstrClass::Neutral:
      break;
  }
}

bool Core::dvfs_safe_to_downscale() const {
  // 只判断 FP：
  //   - FP 指令在 high-freq 时延迟最短，降频伤害最大
  //   - Mem 本身就是几十~几百 cycle，降频无所谓
  //   - INT 各频率下差别很小
  return dvfs_inflight_fp_ == 0;
}


void Core::dvfs_fsm_tick() {
  switch (dvfs_state_) {

    //-------------------- S2：升频中 --------------------
    case DvfsFsmState::TransitionUp:
      if (dvfs_boost_transition_remaining_ > 0) {
        --dvfs_boost_transition_remaining_;
      }
      if (dvfs_boost_transition_remaining_ == 0) {
        // 升频完成 → 真正切到 target 频率，进入 S3 post-boost
        dvfs_epoch_freq_state_      = dvfs_target_freq_;
        dvfs_state_                 = DvfsFsmState::PostBoost;
        dvfs_post_boost_remaining_  = 200;   // M3 窗口
      }
      break;

    //-------------------- S3：post-boost FP 优先窗口 --------------------
    case DvfsFsmState::PostBoost:
      if (dvfs_post_boost_remaining_ > 0) {
        --dvfs_post_boost_remaining_;
      }
      if (dvfs_post_boost_remaining_ == 0) {
        dvfs_state_ = DvfsFsmState::Stable;   // 窗口结束 → 回 S1 稳态
      }
      break;

    //-------------------- S4：降频中 --------------------
    case DvfsFsmState::TransitionDown:
      if (dvfs_boost_transition_remaining_ > 0) {
        --dvfs_boost_transition_remaining_;
      }
      if (dvfs_boost_transition_remaining_ == 0) {
        dvfs_epoch_freq_state_ = dvfs_target_freq_;
        dvfs_state_            = DvfsFsmState::Stable;
      }
      break;

    //-------------------- S5：Defer 延迟降频 --------------------
    case DvfsFsmState::Defer:
      if (dvfs_defer_remaining_ > 0) {
        --dvfs_defer_remaining_;
      }
      if (dvfs_defer_remaining_ == 0) {
        // defer 窗口到期，重新判断
        if (dvfs_safe_to_downscale()) {
          // in-flight FP 已经排空 → 可以安全降频了
          dvfs_state_ = DvfsFsmState::TransitionDown;
          dvfs_boost_transition_remaining_ =
              dvfs_transition_cost(dvfs_epoch_freq_state_, dvfs_target_freq_);
          dvfs_defer_count_ = 0;
        } else if (dvfs_defer_count_ + 1 >= 3) {
          // ★ 自我纠错：连续 defer 3 轮还降不了
          // 说明负载其实还是 FP-heavy → 放弃降频，保留 high-freq
          dvfs_state_       = DvfsFsmState::Stable;
          dvfs_target_freq_ = dvfs_epoch_freq_state_;  // 维持原频率
          dvfs_defer_count_ = 0;
        } else {
          // 再 defer 一轮
          ++dvfs_defer_count_;
          dvfs_defer_remaining_ = 100;
        }
      }
      break;

    //-------------------- S0/S1：稳态 --------------------
    case DvfsFsmState::Stable:
    default:
      break;
  }

  // 更新老的 flag，兼容 log 输出
  dvfs_epoch_transition_active_ = (dvfs_state_ != DvfsFsmState::Stable);
}

Core::DvfsIssuePolicy Core::dvfs_current_policy() const {
  switch (dvfs_state_) {
    case DvfsFsmState::TransitionUp:    // S2
    case DvfsFsmState::TransitionDown:  // S4
    case DvfsFsmState::Defer:           // S5
      return DvfsIssuePolicy::LsuFirst;
    case DvfsFsmState::PostBoost:       // S3
      return DvfsIssuePolicy::FpFirst;
    case DvfsFsmState::Stable:
    default:
      return DvfsIssuePolicy::Normal;
  }
}