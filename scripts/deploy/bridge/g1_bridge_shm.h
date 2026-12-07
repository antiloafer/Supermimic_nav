// Shared-memory / socket protocol between g1_bridge (C++, unitree_sdk2 DDS I/O) and the Python runner
// (scripts/deploy/g1_runner.py, via the ctypes client libg1bridge_client.so built from g1_bridge_client.cpp).
//
//   bridge -> runner : POSIX shm /dev/shm/<name>, layout G1BShm below.
//                      snap     : latest CRC-good rt/lowstate (seqlock, written by the DDS listener thread)
//                      ring     : per-sample (t, tick, mode_machine, remote keys) of every accepted lowstate, so the runner
//                                 runs its button debouncer / mode_machine check on every sample as before
//                      status   : counters of the lowcmd publisher / watchdog / rt/lowcmd watch (single atomics)
//                      foot_imu : optional 1 kHz left/right dorsal-foot 6-axis MEMS IMU latest seqlock slots
//                                 PLUS 64-slot per-foot lock-free ring buffer (fed by bounded non-blocking UDP
//                                 listener when --foot-imu-port is enabled) so 50 Hz readers lose zero frames.
//   runner -> bridge : unix datagram socket <sock>, one G1BCmd per datagram (latest wins).
//
// All times are CLOCK_MONOTONIC seconds (= Python time.monotonic() on Linux).
#pragma once
#include <stdint.h>

#define G1B_MAGIC 0x47314231u           // "G1B1"
#define G1B_FOOT_IMU_MAGIC 0x47314649u  // "G1FI"
#define G1B_VERSION 2u
#define G1B_NM 35                       // motors in unitree_hg LowState_/LowCmd_
#define G1B_RING 256                    // power of two
#define G1B_NUM_FEET 2                  // 0 = left dorsal foot, 1 = right dorsal foot
#define G1B_FOOT_IMU_RING 64            // power of two (64 ms per foot at 1 kHz; >3x a 50 Hz tick)
#define G1B_FOOT_IMU_MAX_PKTS_PER_TICK 64  // UDP drain bound per rt/lowcmd tick against packet storms

// ---------------------------------------------------------------------------------------- bridge -> runner
typedef struct {
  double t_rx;           // receive time of this sample
  double t_tick_change;  // last time lowstate.tick changed
  uint64_t n_rx;         // accepted samples so far
  uint64_t n_crc_bad;    // dropped (bad CRC) samples so far
  uint32_t tick;
  uint32_t tick_moving;  // 1 once tick has changed at least once
  uint32_t mode_machine;
  uint32_t mode_pr;
  double q[G1B_NM];
  double dq[G1B_NM];
  double tau[G1B_NM];
  double temp[G1B_NM][2];
  uint32_t motorstate[G1B_NM];
  uint32_t _pad0;
  double quat[4];  // w x y z
  double gyro[3];
  double acc[3];
  double rpy[3];
  uint8_t wireless_remote[40];
} G1BSnap;

typedef struct {
  uint64_t idx;  // sample index (= n_rx - 1 at write time)
  double t;
  uint32_t tick;
  uint32_t mode_machine;
  uint32_t keys;  // wireless_remote[2] | wireless_remote[3] << 8
  uint32_t _pad;
} G1BRingEntry;

typedef struct {
  double t_hb;            // publisher thread heartbeat (every loop)
  uint64_t n_pub;         // rt/lowcmd Write() calls
  uint64_t n_pub_fail;    // Write() returned false
  uint64_t fail_consec;   // consecutive failed writes
  uint64_t n_cmd_rx;      // G1BCmd datagrams received from the runner
  double t_last_cmd;      // receive time of the last G1BCmd
  uint64_t lc_count;      // rt/lowcmd samples seen by the watch reader (all publishers, incl. our own if delivered)
  double lc_t;            // time of lc_count
  uint32_t ready;         // 1 once readers + socket are up
  uint32_t pub_started;   // 1 once the rt/lowcmd stream runs (first G1BCmd)
  uint32_t wd_fired;      // latched: runner silent > watchdog (or gone) -> bridge publishes damping itself
  uint32_t quit;          // 1 after a QUIT command (no more rt/lowcmd from the bridge)
  uint32_t bridge_pid;
  uint32_t _pad;
  double wd_s;            // watchdog limit
  double pub_gap_max;     // largest interval between consecutive rt/lowcmd writes since the stream started [s]
  uint64_t n_gap_late;    // intervals > 2 periods
  double pub_write_max;   // slowest Write() call [s]
} G1BStatus;

// 1 kHz dorsal-foot 6-axis MEMS IMU slot in shared memory (0 = left, 1 = right; 80 bytes, 8-byte aligned).
typedef struct {
  uint64_t seq;           // preserved sender sequence number (strictly increasing per foot; 0 = never received)
  uint64_t timestamp_ns;  // sensor/bridge CLOCK_MONOTONIC timestamp [ns]
  double t_rx;            // bridge CLOCK_MONOTONIC receive time [s]
  double gyro[3];         // angular velocity [rad/s] in ankle_roll_link frame (sanitized to 0 if valid==0 & NaN)
  double acc[3];          // proper acceleration [m/s^2] in ankle_roll_link frame (sanitized to 0 if valid==0 & NaN)
  uint32_t valid;         // 1 if sensor valid, 0 otherwise
  uint32_t _pad;
} G1BFootImu;

// Per-sample lock-free ring buffer entry for 1 kHz dorsal-foot IMU streams (88 bytes, 8-byte aligned).
typedef struct {
  uint64_t idx;           // monotonic ring write index (~0ull while writer updates slot)
  G1BFootImu sample;
} G1BFootImuRingEntry;

// Wire UDP datagram for --foot-imu-port (little-endian, 56 bytes, 8-byte aligned).
typedef struct {
  uint32_t magic;         // G1B_FOOT_IMU_MAGIC (0x47314649u)
  uint8_t foot_id;        // 0 = left foot, 1 = right foot
  uint8_t valid;          // 1 = healthy, 0 = fault/invalid
  uint16_t flags;         // reserved (0)
  uint64_t seq;           // sender sequence number
  uint64_t timestamp_ns;  // sensor timestamp [ns] (if 0, bridge fills mono()*1e9)
  float gyro[3];          // [rad/s] IEEE-754 float32
  float acc[3];           // [m/s^2] IEEE-754 float32
  uint32_t crc32;         // optional CRC32 (0 = skip CRC check, else Crc32Core over preceding 12 uint32 words)
  uint32_t _pad;
} G1BFootImuPkt;

typedef struct {
  uint32_t magic;
  uint32_t version;
  uint64_t snap_seq;   // seqlock: odd while the listener writes snap
  G1BSnap snap;
  uint64_t ring_head;  // next sample index to be written
  G1BRingEntry ring[G1B_RING];
  G1BStatus status;
  uint64_t foot_imu_seq[G1B_NUM_FEET];  // per-foot seqlock: odd while writing latest foot_imu[f]
  G1BFootImu foot_imu[G1B_NUM_FEET];    // [0] = left dorsal foot, [1] = right dorsal foot (latest)
  uint64_t foot_imu_ring_head[G1B_NUM_FEET];                           // next ring index to write (atomic)
  G1BFootImuRingEntry foot_imu_ring[G1B_NUM_FEET][G1B_FOOT_IMU_RING];  // per-foot 64-slot ring buffer
  uint64_t foot_imu_rx_ok;              // accepted UDP foot-IMU datagrams (incl. explicit valid==0 faults)
  uint64_t foot_imu_rx_bad;             // dropped UDP foot-IMU datagrams (malformed, CRC, OOO/dup, valid NaN)
  uint64_t foot_imu_rx_ooo;             // subset of dropped datagrams rejected as out-of-order or duplicate
} G1BShm;

// ---------------------------------------------------------------------------------------- runner -> bridge
#define G1B_CMD_NOW 1u          // publish right away (policy step, DAMP) in addition to the fixed-rate stream
#define G1B_CMD_Q_MEASURED 2u   // q = latest measured lowstate q (PASSIVE / DAMP)
#define G1B_CMD_QUIT 4u         // stop publishing and exit

typedef struct {
  uint32_t magic;
  uint32_t flags;
  uint64_t seq;
  uint32_t mode_machine;
  uint32_t _pad;
  uint8_t mode[G1B_NM];
  uint8_t _pad2[5];
  double q[G1B_NM];
  double kp[G1B_NM];
  double kd[G1B_NM];
} G1BCmd;  // 904 bytes

// ---------------------------------------------------------------------------------------- lock-free readers / writers
// Seqlock read of the latest snapshot. Returns 0 on success, -1 if no consistent copy within `tries`.
static inline int g1b_snap_read(const G1BShm* s, G1BSnap* out, int tries) {
  for (int k = 0; k < tries; k++) {
    uint64_t a = __atomic_load_n(&s->snap_seq, __ATOMIC_ACQUIRE);
    if (a & 1u) continue;
    __builtin_memcpy(out, (const void*)&s->snap, sizeof(G1BSnap));
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
    uint64_t b = __atomic_load_n(&s->snap_seq, __ATOMIC_RELAXED);
    if (a == b) return 0;
  }
  return -1;
}

// Copy ring entries with idx in [*from, head) (at most the newest G1B_RING, at most `max`). Advances *from past the
// entries returned; entries overwritten while being read are skipped (*n_lost counts every skipped index).
static inline int g1b_ring_read(const G1BShm* s, uint64_t* from, G1BRingEntry* out, int max, uint64_t* n_lost) {
  uint64_t head = __atomic_load_n(&s->ring_head, __ATOMIC_ACQUIRE);
  uint64_t i = *from;
  if (head > i + G1B_RING) { *n_lost += head - G1B_RING - i; i = head - G1B_RING; }
  int n = 0;
  for (; i < head && n < max; i++) {
    const G1BRingEntry* e = &s->ring[i & (G1B_RING - 1)];
    uint64_t a = __atomic_load_n(&e->idx, __ATOMIC_ACQUIRE);
    G1BRingEntry c;
    __builtin_memcpy(&c, (const void*)e, sizeof c);
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
    uint64_t b = __atomic_load_n(&e->idx, __ATOMIC_RELAXED);
    if (a != i || b != i) { (*n_lost)++; continue; }
    out[n++] = c;
  }
  *from = i;
  return n;
}

// Single-writer lock-free publish of one dorsal-foot IMU sample into BOTH the per-foot ring buffer
// and the latest-sample seqlock slot (foot in {0, 1}).
static inline void g1b_foot_imu_write(G1BShm* s, int foot, const G1BFootImu* in) {
  if (foot < 0 || foot >= G1B_NUM_FEET) return;
  // 1. Append to 64-slot lock-free ring buffer (invalidate idx -> copy -> publish idx -> advance head)
  uint64_t idx = __atomic_load_n(&s->foot_imu_ring_head[foot], __ATOMIC_RELAXED);
  G1BFootImuRingEntry* e = &s->foot_imu_ring[foot][idx & (G1B_FOOT_IMU_RING - 1)];
  __atomic_store_n(&e->idx, ~0ull, __ATOMIC_RELAXED);
  __atomic_thread_fence(__ATOMIC_RELEASE);
  __builtin_memcpy(&e->sample, in, sizeof(G1BFootImu));
  __atomic_store_n(&e->idx, idx, __ATOMIC_RELEASE);
  __atomic_store_n(&s->foot_imu_ring_head[foot], idx + 1u, __ATOMIC_RELEASE);

  // 2. Mirror to latest-sample seqlock slot for zero-copy single-snapshot readers
  uint64_t seq0 = __atomic_load_n(&s->foot_imu_seq[foot], __ATOMIC_RELAXED);
  __atomic_store_n(&s->foot_imu_seq[foot], seq0 + 1u, __ATOMIC_RELAXED);
  __atomic_thread_fence(__ATOMIC_RELEASE);
  __builtin_memcpy(&s->foot_imu[foot], in, sizeof(G1BFootImu));
  __atomic_store_n(&s->foot_imu_seq[foot], seq0 + 2u, __ATOMIC_RELEASE);
}

// Lock-free read of dorsal-foot IMU ring entries with idx in [*from, head) (at most G1B_FOOT_IMU_RING,
// at most `max`). Advances *from past returned samples; overwritten slots increment *n_lost.
static inline int g1b_foot_imu_ring_read(
    const G1BShm* s, int foot, uint64_t* from, G1BFootImu* out, int max, uint64_t* n_lost) {
  if (foot < 0 || foot >= G1B_NUM_FEET || max <= 0) return 0;
  uint64_t head = __atomic_load_n(&s->foot_imu_ring_head[foot], __ATOMIC_ACQUIRE);
  uint64_t i = *from;
  if (head > i + G1B_FOOT_IMU_RING) {
    if (n_lost) *n_lost += head - G1B_FOOT_IMU_RING - i;
    i = head - G1B_FOOT_IMU_RING;
  }
  int n = 0;
  for (; i < head && n < max; i++) {
    const G1BFootImuRingEntry* e = &s->foot_imu_ring[foot][i & (G1B_FOOT_IMU_RING - 1)];
    uint64_t a = __atomic_load_n(&e->idx, __ATOMIC_ACQUIRE);
    G1BFootImu c;
    __builtin_memcpy(&c, (const void*)&e->sample, sizeof(G1BFootImu));
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
    uint64_t b = __atomic_load_n(&e->idx, __ATOMIC_RELAXED);
    if (a != i || b != i) {
      if (n_lost) (*n_lost)++;
      continue;
    }
    out[n++] = c;
  }
  *from = i;
  return n;
}

// Lock-free seqlock read of the latest dorsal-foot IMU sample for `foot` (0 = left, 1 = right).
static inline int g1b_foot_imu_read(const G1BShm* s, int foot, G1BFootImu* out, int tries) {
  if (foot < 0 || foot >= G1B_NUM_FEET) return -1;
  for (int k = 0; k < tries; k++) {
    uint64_t a = __atomic_load_n(&s->foot_imu_seq[foot], __ATOMIC_ACQUIRE);
    if (a & 1u) continue;
    __builtin_memcpy(out, (const void*)&s->foot_imu[foot], sizeof(G1BFootImu));
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
    uint64_t b = __atomic_load_n(&s->foot_imu_seq[foot], __ATOMIC_RELAXED);
    if (a == b) return 0;
  }
  return -1;
}
