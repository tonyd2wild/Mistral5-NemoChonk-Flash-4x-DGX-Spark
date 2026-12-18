// Pure C++ libibverbs backend for 1-shot 4-node RoCE TP4 All-Reduce.
// Compiled offline into libroce_1shot_verbs.so; CUDA maps ShmRegion via cudaHostRegister.

#include <arpa/inet.h>
#include <infiniband/verbs.h>
#include <sys/mman.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>

namespace {

constexpr int WORLD = 4;
constexpr int SLOTS = 8;
constexpr size_t MAX_BYTES = 524288;  // 512 KiB

struct alignas(64) ShmRegion {
  alignas(64) volatile uint64_t gpu_go_seq;
  alignas(64) volatile uint64_t cpu_ready_seq;
  alignas(64) volatile uint32_t slot_nbytes[SLOTS];
  alignas(64) uint8_t send_buf[SLOTS][MAX_BYTES];
  alignas(64) uint8_t recv_buf[SLOTS][WORLD][MAX_BYTES];
};

struct RoceArHandle {
  int my_rank = 0;
  int gid_index = 3;
  uint8_t port_num = 1;
  ibv_mtu path_mtu = IBV_MTU_4096;

  ibv_context* ctx = nullptr;
  ibv_pd* pd = nullptr;
  ibv_cq* send_cq = nullptr;
  ibv_cq* recv_cq = nullptr;
  ibv_qp* qps[WORLD] = {nullptr, nullptr, nullptr, nullptr};
  ibv_mr* mr = nullptr;

  ShmRegion* region = nullptr;
  union ibv_gid local_gid {};

  uint64_t remote_addrs[WORLD] = {0, 0, 0, 0};
  uint32_t remote_rkeys[WORLD] = {0, 0, 0, 0};

  std::atomic<bool> stop_flag{false};
  std::thread poller;
};

int post_empty_recv(RoceArHandle* h, int peer) {
  ibv_recv_wr wr{};
  wr.wr_id = static_cast<uint64_t>(peer);
  wr.sg_list = nullptr;
  wr.num_sge = 0;
  wr.next = nullptr;
  ibv_recv_wr* bad_wr = nullptr;
  return ibv_post_recv(h->qps[peer], &wr, &bad_wr);
}

void poller_loop(RoceArHandle* h) {
  const int my_rank = h->my_rank;
  const uint32_t full_mask = 0xFu ^ (1u << my_rank);
  uint64_t sent_seq = 0;
  uint64_t ready_seq = 0;
  uint32_t arrived_mask[SLOTS] = {0};
  int idle_iters = 0;

  ibv_wc swc[16];
  ibv_wc rwc[16];

  while (!h->stop_flag.load(std::memory_order_relaxed)) {
    bool did_work = false;

    // 1) Check GPU trigger
    uint64_t go = __atomic_load_n(&h->region->gpu_go_seq, __ATOMIC_ACQUIRE);
    while (sent_seq < go) {
      ++sent_seq;
      const int slot = static_cast<int>(sent_seq & (SLOTS - 1));
      const uint32_t nbytes = __atomic_load_n(&h->region->slot_nbytes[slot], __ATOMIC_RELAXED);
      const bool signaled = ((sent_seq & 3) == 0);
      const uint32_t imm = htonl((static_cast<uint32_t>(my_rank) << 28) |
                                 (static_cast<uint32_t>(sent_seq) & 0x0FFFFFFFu));

      for (int p = 0; p < WORLD; ++p) {
        if (p == my_rank) continue;
        ibv_sge sge{};
        sge.addr = reinterpret_cast<uint64_t>(&h->region->send_buf[slot][0]);
        sge.length = nbytes;
        sge.lkey = h->mr->lkey;

        ibv_send_wr wr{};
        wr.wr_id = sent_seq;
        wr.sg_list = &sge;
        wr.num_sge = 1;
        wr.opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
        wr.imm_data = imm;
        wr.send_flags = (signaled ? static_cast<unsigned>(IBV_SEND_SIGNALED) : 0u) |
                        (nbytes <= 256 ? static_cast<unsigned>(IBV_SEND_INLINE) : 0u);
        wr.wr.rdma.remote_addr =
            h->remote_addrs[p] + offsetof(ShmRegion, recv_buf) +
            (static_cast<size_t>(slot) * WORLD + static_cast<size_t>(my_rank)) * MAX_BYTES;
        wr.wr.rdma.rkey = h->remote_rkeys[p];

        ibv_send_wr* bad_wr = nullptr;
        int rc = ibv_post_send(h->qps[p], &wr, &bad_wr);
        if (rc != 0) {
          std::fprintf(stderr, "[roce_1shot rank %d] ibv_post_send peer %d failed: %s\n",
                       my_rank, p, std::strerror(rc));
        }
      }
      did_work = true;
    }

    // 2) Drain send CQ to keep SQ clean
    int sn = ibv_poll_cq(h->send_cq, 16, swc);
    if (sn > 0) {
      did_work = true;
      for (int i = 0; i < sn; ++i) {
        if (swc[i].status != IBV_WC_SUCCESS) {
          std::fprintf(stderr, "[roce_1shot rank %d] send WC error status=%d (%s)\n",
                       my_rank, swc[i].status, ibv_wc_status_str(swc[i].status));
        }
      }
    }

    // 3) Poll Recv CQ for peer RDMA writes
    int rn = ibv_poll_cq(h->recv_cq, 16, rwc);
    if (rn > 0) {
      did_work = true;
      for (int i = 0; i < rn; ++i) {
        if (rwc[i].status != IBV_WC_SUCCESS) {
          std::fprintf(stderr, "[roce_1shot rank %d] recv WC error status=%d (%s)\n",
                       my_rank, rwc[i].status, ibv_wc_status_str(rwc[i].status));
          continue;
        }
        uint32_t imm = ntohl(rwc[i].imm_data);
        int src = static_cast<int>(imm >> 28);
        uint32_t seq_lo = imm & 0x0FFFFFFFu;
        int rslot = static_cast<int>(seq_lo & (SLOTS - 1));
        if (src >= 0 && src < WORLD && src != my_rank) {
          post_empty_recv(h, src);
          arrived_mask[rslot] |= (1u << src);
        }
      }
    }

    // 4) Publish ready_seq when both local send and all 3 peer arrivals complete
    while (sent_seq > ready_seq) {
      uint64_t next_ready = ready_seq + 1;
      int cslot = static_cast<int>(next_ready & (SLOTS - 1));
      if (arrived_mask[cslot] != full_mask) break;
      arrived_mask[cslot] = 0;
      ready_seq = next_ready;
      __atomic_store_n(&h->region->cpu_ready_seq, ready_seq, __ATOMIC_RELEASE);
      did_work = true;
    }

    if (did_work) {
      idle_iters = 0;
    } else {
      if (++idle_iters > 200000) {
        usleep(50);
      } else {
#if defined(__aarch64__)
        asm volatile("yield");
#endif
      }
    }
  }
}

}  // namespace

extern "C" {

void* roce_ar_create(int my_rank, const char* dev_name, int gid_index) {
  if (my_rank < 0 || my_rank >= WORLD) {
    std::fprintf(stderr, "[roce_1shot] invalid rank %d\n", my_rank);
    return nullptr;
  }
  auto* h = new RoceArHandle();
  h->my_rank = my_rank;
  h->gid_index = gid_index;

  int num_devs = 0;
  ibv_device** dev_list = ibv_get_device_list(&num_devs);
  if (!dev_list || num_devs == 0) {
    std::fprintf(stderr, "[roce_1shot] no IB devices found\n");
    delete h;
    return nullptr;
  }
  ibv_device* target = nullptr;
  for (int i = 0; i < num_devs; ++i) {
    if (std::strcmp(ibv_get_device_name(dev_list[i]), dev_name) == 0) {
      target = dev_list[i];
      break;
    }
  }
  if (!target) {
    std::fprintf(stderr, "[roce_1shot] device %s not found\n", dev_name);
    ibv_free_device_list(dev_list);
    delete h;
    return nullptr;
  }
  h->ctx = ibv_open_device(target);
  ibv_free_device_list(dev_list);
  if (!h->ctx) {
    std::perror("[roce_1shot] ibv_open_device");
    delete h;
    return nullptr;
  }

  ibv_port_attr pattr{};
  if (ibv_query_port(h->ctx, h->port_num, &pattr) != 0) {
    std::perror("[roce_1shot] ibv_query_port");
    delete h;
    return nullptr;
  }
  h->path_mtu = (pattr.active_mtu < IBV_MTU_4096) ? pattr.active_mtu : IBV_MTU_4096;
  if (ibv_query_gid(h->ctx, h->port_num, gid_index, &h->local_gid) != 0) {
    std::perror("[roce_1shot] ibv_query_gid");
    delete h;
    return nullptr;
  }

  h->pd = ibv_alloc_pd(h->ctx);
  h->send_cq = ibv_create_cq(h->ctx, 256, nullptr, nullptr, 0);
  h->recv_cq = ibv_create_cq(h->ctx, 256, nullptr, nullptr, 0);
  if (!h->pd || !h->send_cq || !h->recv_cq) {
    std::perror("[roce_1shot] alloc_pd/create_cq");
    delete h;
    return nullptr;
  }

  void* raw = nullptr;
  if (posix_memalign(&raw, 4096, sizeof(ShmRegion)) != 0 || !raw) {
    std::perror("[roce_1shot] posix_memalign ShmRegion");
    delete h;
    return nullptr;
  }
  std::memset(raw, 0, sizeof(ShmRegion));
  if (mlock(raw, sizeof(ShmRegion)) != 0) {
    std::fprintf(stderr, "[roce_1shot] mlock warning: %s (continuing; ibv_reg_mr pins)\n",
                 std::strerror(errno));
  }
  h->region = static_cast<ShmRegion*>(raw);
  h->mr = ibv_reg_mr(h->pd, h->region, sizeof(ShmRegion),
                     IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
  if (!h->mr) {
    std::perror("[roce_1shot] ibv_reg_mr");
    delete h;
    return nullptr;
  }

  for (int p = 0; p < WORLD; ++p) {
    if (p == my_rank) continue;
    ibv_qp_init_attr qia{};
    qia.send_cq = h->send_cq;
    qia.recv_cq = h->recv_cq;
    qia.qp_type = IBV_QPT_RC;
    qia.cap.max_send_wr = 128;
    qia.cap.max_recv_wr = 128;
    qia.cap.max_send_sge = 1;
    qia.cap.max_recv_sge = 1;
    qia.cap.max_inline_data = 256;
    h->qps[p] = ibv_create_qp(h->pd, &qia);
    if (!h->qps[p]) {
      std::perror("[roce_1shot] ibv_create_qp");
      delete h;
      return nullptr;
    }

    ibv_qp_attr attr{};
    attr.qp_state = IBV_QPS_INIT;
    attr.pkey_index = 0;
    attr.port_num = h->port_num;
    attr.qp_access_flags = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE;
    if (ibv_modify_qp(h->qps[p], &attr,
                      IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT |
                          IBV_QP_ACCESS_FLAGS) != 0) {
      std::perror("[roce_1shot] modify_qp INIT");
      delete h;
      return nullptr;
    }
  }
  return h;
}

void roce_ar_get_local_info(void* handle, uint64_t* base_addr, uint32_t* rkey,
                            uint32_t qpns[4], uint8_t gid[16]) {
  auto* h = static_cast<RoceArHandle*>(handle);
  *base_addr = reinterpret_cast<uint64_t>(h->region);
  *rkey = h->mr->rkey;
  for (int p = 0; p < WORLD; ++p) {
    qpns[p] = h->qps[p] ? h->qps[p]->qp_num : 0u;
  }
  std::memcpy(gid, h->local_gid.raw, 16);
}

void roce_ar_get_region_ptrs(void* handle, void** base_ptr, size_t* total_bytes,
                             size_t* off_gpu_go, size_t* off_cpu_ready,
                             size_t* off_slot_nbytes, size_t* off_send_buf,
                             size_t* off_recv_buf) {
  auto* h = static_cast<RoceArHandle*>(handle);
  *base_ptr = h->region;
  *total_bytes = sizeof(ShmRegion);
  *off_gpu_go = offsetof(ShmRegion, gpu_go_seq);
  *off_cpu_ready = offsetof(ShmRegion, cpu_ready_seq);
  *off_slot_nbytes = offsetof(ShmRegion, slot_nbytes);
  *off_send_buf = offsetof(ShmRegion, send_buf);
  *off_recv_buf = offsetof(ShmRegion, recv_buf);
}

int roce_ar_connect_and_start(void* handle, const uint64_t remote_addrs[4],
                              const uint32_t remote_rkeys[4],
                              const uint32_t remote_qpns[4],
                              const uint8_t remote_gids[4][16]) {
  auto* h = static_cast<RoceArHandle*>(handle);
  for (int p = 0; p < WORLD; ++p) {
    h->remote_addrs[p] = remote_addrs[p];
    h->remote_rkeys[p] = remote_rkeys[p];
    if (p == h->my_rank) continue;

    ibv_qp_attr rtr{};
    rtr.qp_state = IBV_QPS_RTR;
    rtr.path_mtu = h->path_mtu;
    rtr.dest_qp_num = remote_qpns[p];
    rtr.rq_psn = 0;
    rtr.max_dest_rd_atomic = 0;
    rtr.min_rnr_timer = 12;
    rtr.ah_attr.is_global = 1;
    std::memcpy(rtr.ah_attr.grh.dgid.raw, remote_gids[p], 16);
    rtr.ah_attr.grh.sgid_index = static_cast<uint8_t>(h->gid_index);
    rtr.ah_attr.grh.hop_limit = 64;
    rtr.ah_attr.grh.traffic_class = 0;
    rtr.ah_attr.port_num = h->port_num;

    if (ibv_modify_qp(h->qps[p], &rtr,
                      IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU |
                          IBV_QP_DEST_QPN | IBV_QP_RQ_PSN |
                          IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER) != 0) {
      std::perror("[roce_1shot] modify_qp RTR");
      return -1;
    }

    ibv_qp_attr rts{};
    rts.qp_state = IBV_QPS_RTS;
    rts.timeout = 14;
    rts.retry_cnt = 7;
    rts.rnr_retry = 7;
    rts.sq_psn = 0;
    rts.max_rd_atomic = 0;
    if (ibv_modify_qp(h->qps[p], &rts,
                      IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT |
                          IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN |
                          IBV_QP_MAX_QP_RD_ATOMIC) != 0) {
      std::perror("[roce_1shot] modify_qp RTS");
      return -2;
    }

    for (int k = 0; k < 64; ++k) {
      if (post_empty_recv(h, p) != 0) {
        std::perror("[roce_1shot] initial post_recv");
        return -3;
      }
    }
  }

  h->stop_flag.store(false, std::memory_order_relaxed);
  h->poller = std::thread(poller_loop, h);
  return 0;
}

void roce_ar_destroy(void* handle) {
  auto* h = static_cast<RoceArHandle*>(handle);
  if (!h) return;
  h->stop_flag.store(true, std::memory_order_relaxed);
  if (h->poller.joinable()) h->poller.join();
  for (int p = 0; p < WORLD; ++p) {
    if (h->qps[p]) ibv_destroy_qp(h->qps[p]);
  }
  if (h->send_cq) ibv_destroy_cq(h->send_cq);
  if (h->recv_cq) ibv_destroy_cq(h->recv_cq);
  if (h->mr) ibv_dereg_mr(h->mr);
  if (h->region) {
    munlock(h->region, sizeof(ShmRegion));
    std::free(h->region);
  }
  if (h->pd) ibv_dealloc_pd(h->pd);
  if (h->ctx) ibv_close_device(h->ctx);
  delete h;
}

}  // extern "C"
