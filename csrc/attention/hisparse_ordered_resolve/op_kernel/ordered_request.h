// SPDX-License-Identifier: Apache-2.0
// One AIV owns all four verification rows and their persistent Hot state.
#pragma once

#include "kernel_operator.h"
#include "simt_api/asc_simt.h"

namespace {
constexpr int kThreads = 512;
constexpr int kWidth = 4;
constexpr int kTopK = 2048;
constexpr int kSlots = kWidth * kTopK;
constexpr int kTileCount = kSlots / 32;
constexpr int kTag = 1 << 30;
constexpr int kKeyBase = 0x40000000;
constexpr int kBitmapLimit = 1 << 18;
constexpr int kTotal = kThreads / 32;
// Word offsets. Merge src/dst occupy 128 KiB until deduplication finishes.
// Then those banks hold unique, owner, LRU partition, bitmap and word bases.
constexpr int kMerged = 2 * kSlots;
constexpr int kRoute = 4 * kSlots;
constexpr int kNewOrder = 5 * kSlots / 2;  // Reuses the bitmap after lookup.
constexpr int kOldOrder = 5 * kSlots;
constexpr int kClassification = kOldOrder + kSlots / 2;
constexpr int kScan = kClassification + kSlots / 2;
constexpr int kHotPages = kScan + 3 * kTileCount + 32;
constexpr int kTies = kHotPages + 64;
constexpr int kRowInfo = kTies + kTileCount;
constexpr int kHeader = 64;  // Parameter area, measured in 64-bit entries.
static_assert((kHeader * 2 + kRowInfo + 8) * sizeof(int) <= 198 * 1024);

enum Field {
  Logical,
  Starts,
  States,
  Source,
  Resident,
  Hot,
  ValidRows,
  Lengths,
  Writes,
  RequestIds,
  Tags,
  Shadow,
  Lru,
  Physical,
  Attention,
  SwapHost,
  SwapDevice,
  SwapCounts,
  Stats,
  Totals,
  Rows,
  NumStates,
  SourceCols,
  ResidentCols,
  LogicalStride,
  SourceStride,
  ResidentStride,
  HotStride,
  AttentionStride,
  HostRows,
  HotRows,
  AttentionBlockStride,
  Requests,
  Slots64,
  HasWrites,
  First,
  End,
  State,
  References
};
static_assert(References < kHeader);
using Params = __ubuf__ uint64_t*;
using Local = __ubuf__ int*;
using Global = __gm__ int*;

__simt_callee__ inline int smaller(int a, int b) { return a < b ? a : b; }

__simt_callee__ inline int lookup(Global pages, int cols, int token, int minPage = 1) {
  const unsigned col = unsigned(token) >> 7;
  const int block = col < unsigned(cols) ? pages[col] : -1;
  return block >= minPage && block <= 0xffffff ? (block << 7) + (token & 127) : -1;
}

__simt_callee__ inline int mapped(Local pages, int token, int minimum) {
  if (token < 0) return -1;
  const int block = pages[token >> 7];
  return block >= minimum && block <= 0xffffff ? (block << 7) + (token & 127) : -1;
}

__simt_callee__ inline int cached_lookup(Local pages, Global backing, int columns, int token, int capacity) {
  if (unsigned(token) >> 7 >= unsigned(columns)) return -1;
  if (columns <= capacity) return mapped(pages, token, 1);
  return lookup(backing, columns, token);
}

// Exclusive prefix of 256 warp counts. The upper and lower 16 bits can
// represent two independent counts, since a full group has only 8192 items.
__simt_callee__ inline void scan(Local counts, Local sums, int tid) {
  const int lane = tid & 31;
  const int warp = tid >> 5;
  int n = tid < kTileCount ? counts[tid] : 0;
  int value = n;
  for (int stride = 1; stride < 32; stride <<= 1) {
    int prev = asc_shfl_up(value, stride, 32);
    if (lane >= stride) value += prev;
  }
  if (lane == 31) sums[warp] = value;
  asc_syncthreads();
  if (warp == 0) {
    int total = lane < kTotal ? sums[lane] : 0;
    for (int stride = 1; stride < 32; stride <<= 1) {
      int prev = asc_shfl_up(total, stride, 32);
      if (lane >= stride) total += prev;
    }
    if (lane < kTotal) sums[lane] = total;
    if (lane == kTotal - 1) sums[kTotal] = total;
  }
  asc_syncthreads();
  if (tid < kTileCount) counts[tid] = value - n + (warp ? sums[warp - 1] : 0);
  asc_syncthreads();
}

__simt_callee__ inline int below(unsigned mask, int i) { return __popc(mask & ((1U << (i & 31)) - 1)); }

__simt_callee__ inline void clear_rows(Params d, int first, int end) {
  for (int row = first; row < end; ++row) {
    if (threadIdx.x == 0) ((Global)d[SwapCounts])[row] = 0;
    for (int col = threadIdx.x; col < kTopK; col += kThreads) {
      const int offset = row * kTopK + col;
      ((Global)d[SwapHost])[offset] = -1;
      ((Global)d[SwapDevice])[offset] = -1;
      ((Global)d[Physical])[offset] = -1;
      ((Global)d[Attention])[row * d[AttentionStride] + col] = -1;
    }
  }
}

// QLI guarantees ascending logical positions after removing bit 30. Keep
// Resident and live entries in the sorted runs with a non-participating
// payload. This avoids four prefix scans and preserves order across holes.
__simt_vf__ __aicore__ LAUNCH_BOUND(kThreads) inline void prepare(Params d, Local local, int req) {
  const int tid = threadIdx.x;
  const int rows = int(d[Rows]);
  const int limit = smaller(rows, int(*((Global)d[ValidRows])));
  if (req == int(d[Requests])) {
    clear_rows(d, limit > 0 ? limit : 0, rows);
    if (!tid) d[State] = uint64_t(-1);
    return;
  }
  if (!tid) {
    ((Global)d[Totals])[2 * req] = 0;
    ((Global)d[Totals])[2 * req + 1] = 0;
  }
  const int first = ((Global)d[Starts])[req];
  const int end = smaller(((Global)d[Starts])[req + 1], limit);
  const int state = ((Global)d[States])[req];
  if (first < 0 || first >= end || end - first > kWidth || unsigned(state) >= d[NumStates]) {
    if (first >= 0 && first < end) clear_rows(d, first, end);
    if (!tid) d[State] = uint64_t(-1);
    return;
  }
  Global source = (Global)d[Source] + req * d[SourceStride];
  Global resident = (Global)d[Resident] + state * d[ResidentStride];
  const bool current = d[HasWrites] != 0;
  const int base = current ? ((Global)d[Lengths])[req] - (end - first) : 0;
  // Cache both page tables once. The classification bank is not live yet.
  Local table = local + kClassification;
  if (d[SourceCols] <= 2048)
    for (int i = tid; i < d[SourceCols]; i += kThreads) table[i] = source[i];
  if (d[ResidentCols] <= 2048)
    for (int i = tid; i < d[ResidentCols]; i += kThreads) table[2048 + i] = resident[i];
  if (tid < 64) local[kHotPages + tid] = ((Global)d[Hot])[req * d[HotStride] + tid];
  // Resolve the four row IDs and live write slots once per group. Across
  // 8192 selections these values are identical for all columns of a row.
  if (tid < kWidth) {
    const int r = first + tid;
    local[kRowInfo + tid] = r < end && ((Global)d[RequestIds])[r] == req;
    int64_t write = -1;
    if (current && r < end) write = d[Slots64] ? ((__gm__ int64_t*)d[Writes])[r] : ((Global)d[Writes])[r];
    local[kRowInfo + kWidth + tid] = write >= 128 && write < 0x7fffffff ? int(write) : -1;
  }
  asc_syncthreads();
  int refs = 0;
  for (int i = tid; i < kSlots; i += kThreads) {
    const int row = first + i / kTopK;
    const int col = i % kTopK;
    const int raw = local[kRowInfo + i / kTopK] ? ((Global)d[Logical])[row * d[LogicalStride] + col] : -1;
    const int token = raw >= 0 ? raw & (kTag - 1) : -1;
    const unsigned tie = asc_ballot(int(raw >= kTag));
    if (!(tid & 31)) local[kTies + (i >> 5)] = tie;
    const bool live = current && token >= 0 && token >= base;
    int device = cached_lookup(table + 2048, resident, d[ResidentCols], token, 2048);
    if (live) {
      const int delta = token - base;
      device = unsigned(delta) <= unsigned(row - first) ? local[kRowInfo + kWidth + delta] : -1;
    }
    const int host = cached_lookup(table, source, d[SourceCols], token, 2048);
    const bool take = !live && device < 0 && unsigned(host) < d[HostRows];
    refs += int(take);
    local[kRoute + i] = device;
    // Bit-cast descending positive FP32 keys, without a conversion:
    // subtraction is exact in the integer representation for all 20-bit
    // token IDs. Padding has the smallest key in every sorted list.
    local[2 * i] = token >= 0 ? kKeyBase - token : 0;
    local[2 * i + 1] = take ? i : ~i;
  }
  auto sums = local + kScan;
  for (int step = 16; step; step >>= 1) refs += asc_shfl_down(refs, step, 32);
  if (!(tid & 31)) sums[tid >> 5] = refs;
  asc_syncthreads();
  if (!tid) {
    int total = 0;
    for (int j = 0; j < kTotal; ++j) total += sums[j];
    d[References] = total;
    ((Global)d[Totals])[2 * req] = total;
    d[First] = first;
    d[End] = end;
    d[State] = state;
  }
}

__simt_callee__ inline int deduplicate(Local local, int tid) {
  auto records = local + kMerged;
  auto masks = (__ubuf__ unsigned*)(local + kScan);
  auto offsets = local + kScan + kTileCount;
  auto sums = offsets + kTileCount;
  for (int i = tid; i < kSlots; i += kThreads) {
    const bool head = records[2 * i + 1] >= 0 && (i == 0 || records[2 * i] != records[2 * i - 2]);
    const unsigned mask = asc_ballot(int(head));
    if (!(tid & 31)) {
      masks[i >> 5] = mask;
      offsets[i >> 5] = __popc(mask);
    }
  }
  asc_syncthreads();
  scan(offsets, sums, tid);
  const int n = sums[kTotal];
  for (int i = tid; i < kSlots; i += kThreads) {
    const int pos = records[2 * i + 1];
    if (pos < 0) continue;
    const unsigned mask = masks[i >> 5];
    const int head = (mask >> (i & 31)) & 1U;
    const int uid = offsets[i >> 5] + below(mask, i) + head - 1;
    if (head) local[uid] = kKeyBase - records[2 * i];
    local[kRoute + pos] = -2 - uid;
  }
  asc_syncthreads();
  return n;
}

// A word stores the UID of its first set bit. Use a binary search for
// requests whose actual selections extend beyond the on-chip bitmap.
__simt_callee__ inline int find_uid(Local unique, int n, int token, bool indexed) {
  if (token < 0 || n == 0) return -1;
  if (indexed) {
    if (token >= kBitmapLimit) return -1;
    auto bitmap = (__ubuf__ unsigned*)(unique + 5 * kSlots / 2);
    auto base = (__ubuf__ uint16_t*)(unique + 7 * kSlots / 2);
    const unsigned word = bitmap[token >> 5];
    const unsigned bit = 1U << (token & 31);
    return (word & bit) ? int(base[token >> 5]) + __popc(word & (bit - 1)) : -1;
  }
  // For longer contexts, each selected 128-token page records its exact
  // half-open UID interval. A lookup never has to search the full union.
  if (token >= (1 << 20)) return -1;
  const unsigned bounds = unsigned(unique[5 * kSlots / 2 + (token >> 7)]);
  int lo = int(bounds & 65535), hi = int(bounds >> 16);
  if (lo == hi) return -1;
  const int limit = hi;
  while (lo < hi) {
    int mid = (lo + hi) / 2;
    if (unique[mid] < token)
      lo = mid + 1;
    else
      hi = mid;
  }
  return lo < limit && unique[lo] == token ? lo : -1;
}

__simt_callee__ inline void index_union(Local local, int n, bool indexed, int tid) {
  auto owner = local + kSlots;
  auto bitmap = (__ubuf__ unsigned*)(local + 5 * kSlots / 2);
  auto base = (__ubuf__ uint16_t*)(local + 7 * kSlots / 2);
  for (int i = tid; i < kSlots; i += kThreads) {
    owner[i] = -1;
    bitmap[i] = 0;
  }
  asc_syncthreads();
  if (indexed) {
    for (int i = tid; i < n; i += kThreads) {
      const int token = local[i];
      asc_atomic_or(bitmap + (token >> 5), 1U << (token & 31));
      if (!i || (local[i - 1] >> 5) != (token >> 5)) base[token >> 5] = uint16_t(i);
    }
  } else {
    for (int i = tid; i < n; i += kThreads) {
      const unsigned page = unsigned(local[i]) >> 7;
      if (page >= kSlots) continue;
      const bool first = i == 0 || (unsigned(local[i - 1]) >> 7) != page;
      const bool last = i + 1 == n || (unsigned(local[i + 1]) >> 7) != page;
      if (first || last) asc_atomic_or(bitmap + page, (first ? unsigned(i) : 0U) | (last ? unsigned(i + 1) << 16 : 0U));
    }
  }
  asc_syncthreads();
}

__simt_callee__ inline void classify(Params d, Local local, int req, int n, int tid) {
  const bool indexed = n && local[n - 1] < kBitmapLimit;
  // Reuse the sorted packet for hot lookup, retaining source pages in
  // the future LRU partition until all old tags have been validated.
  Local table = local + 2 * kSlots;
  if (d[SourceCols] <= 2048)
    for (int i = tid; i < d[SourceCols]; i += kThreads) table[i] = local[kClassification + i];
  index_union(local, n, indexed, tid);
  auto order = (__ubuf__ int16_t*)(local + kOldOrder);
  auto uid = (__ubuf__ int16_t*)(local + kClassification);
  auto owner = local + kSlots;
  auto source = (Global)d[Source] + req * d[SourceStride];
  auto shadow = (Global)d[Shadow] + d[State] * kSlots;
  auto tags = (Global)d[Tags] + d[State] * kSlots;
  // Read GM by physical slot; only the UB array is read in LRU order.
  for (int slot = tid; slot < kSlots; slot += kThreads) {
    const int token = shadow[slot];
    const int tag = tags[slot];
    const bool valid = tag >= 0 && cached_lookup(table, source, d[SourceCols], token, 2048) == tag;
    uid[slot] = valid ? int16_t(find_uid(local, n, token, indexed)) : int16_t(-2);
  }
  asc_syncthreads();
  if (d[SourceCols] <= 2048)
    for (int i = tid; i < d[SourceCols]; i += kThreads) local[3 * kSlots + i] = table[i];
  auto hits = (__ubuf__ unsigned*)(local + kScan);
  for (int rank = tid; rank < kSlots; rank += kThreads) {
    const int u = uid[order[rank]];
    const unsigned h = asc_ballot(int(u >= 0));
    if (!(tid & 31)) hits[rank >> 5] = h;
    // All duplicate hits stay protected. Only the last in LRU order owns the UID.
    if (u >= 0) asc_atomic_max(owner + u, rank);
  }
  asc_syncthreads();
}

// Stable partition, with misses assigned in ascending logical token order.
// When duplicate hits leave too few victims, reclaim only the earliest
// redundant copies, appending them after all ordinary victims.
__simt_callee__ inline int partition_slots(Local local, int n, int tid) {
  auto owner = local + kSlots;
  auto uid = (__ubuf__ int16_t*)(local + kClassification);
  auto partition = (__ubuf__ int16_t*)(local + 2 * kSlots);
  auto order = (__ubuf__ int16_t*)(local + kOldOrder);
  auto hit = (__ubuf__ unsigned*)(local + kScan);
  auto miss = hit + kTileCount;
  auto offsets = local + kScan + 2 * kTileCount;
  auto sums = offsets + kTileCount;
  for (int i = tid; i < kSlots; i += kThreads) {
    const unsigned m = asc_ballot(int(i < n && owner[i] < 0));
    if (!(tid & 31)) {
      miss[i >> 5] = m;
      offsets[i >> 5] = (__popc(hit[i >> 5]) << 16) + __popc(m);
    }
  }
  asc_syncthreads();
  scan(offsets, sums, tid);
  const int victims = kSlots - (sums[kTotal] >> 16);
  const int missing = sums[kTotal] & 65535;
  for (int i = tid; i < kSlots; i += kThreads) {
    const int prior = (offsets[i >> 5] >> 16) + below(hit[i >> 5], i);
    partition[((hit[i >> 5] >> (i & 31)) & 1U) ? victims + prior : i - prior] = int16_t(i);
    if (i < n && owner[i] < 0) {
      const int index = (offsets[i >> 5] & 65535) + below(miss[i >> 5], i);
      owner[i] = -1 - index;
    }
  }
  asc_syncthreads();
  if (missing > victims) {
    const int deficit = missing - victims;
    for (int i = tid; i < kSlots; i += kThreads) {
      const int u = uid[order[i]];
      const unsigned dup = asc_ballot(int(u >= 0 && owner[u] != i));
      if (!(tid & 31)) {
        miss[i >> 5] = dup;
        offsets[i >> 5] = (__popc(hit[i >> 5]) << 16) + __popc(dup);
      }
    }
    asc_syncthreads();
    scan(offsets, sums, tid);
    for (int i = tid; i < kSlots; i += kThreads) {
      if (uid[order[i]] < 0) continue;
      const int off = offsets[i >> 5];
      const int before = (off & 65535) + below(miss[i >> 5], i);
      const int prior = (off >> 16) + below(hit[i >> 5], i);
      const bool reuse = owner[uid[order[i]]] != i && before < deficit;
      const int dst = reuse ? victims + before : missing + prior - smaller(before, deficit);
      partition[dst] = int16_t(i);
    }
    asc_syncthreads();
  }
  return missing;
}

__simt_callee__ inline void commit(Params d, Local local, int req, int n, int missing, int tid) {
  auto order = (__ubuf__ int16_t*)(local + kOldOrder);
  auto uid = (__ubuf__ int16_t*)(local + kClassification);
  auto partition = (__ubuf__ int16_t*)(local + 2 * kSlots);
  auto owner = local + kSlots;
  auto shadow = (Global)d[Shadow] + d[State] * kSlots;
  auto tags = (Global)d[Tags] + d[State] * kSlots;
  auto lru = (__ubuf__ int16_t*)(local + kNewOrder);
  auto source = (Global)d[Source] + req * d[SourceStride];
  const int victims = kSlots - (local[kScan + 3 * kTileCount + kTotal] >> 16);
  const int rotate = missing < victims ? missing : 0;
  const int first = d[First];
  const int rows = int(d[End]) - first;
  if (tid < rows) {
    const int remaining = missing - tid * kTopK;
    ((Global)d[SwapCounts])[first + tid] = remaining > 0 ? smaller(kTopK, remaining) : 0;
  }
  for (int i = tid; i < kSlots; i += kThreads) {
    const int rank = partition[i];
    const int slot = order[rank];
    const int dst = i < rotate ? i + victims - rotate : (i < victims ? i - rotate : i);
    lru[dst] = int16_t(slot);
    if (i >= missing && uid[slot] == -2) {
      shadow[slot] = -1;
      tags[slot] = -1;
    }
    if (i >= missing && i < rows * kTopK) {
      ((Global)d[SwapHost])[first * kTopK + i] = -1;
      ((Global)d[SwapDevice])[first * kTopK + i] = -1;
    }
    if (i < n && owner[i] < 0) {
      const int j = -1 - owner[i];
      const int selected = partition[j];
      const int target = order[selected];
      const int token = local[i];
      const int host = cached_lookup(local + 3 * kSlots, source, d[SourceCols], token, 2048);
      owner[i] = selected;
      shadow[target] = token;
      tags[target] = host;
      ((Global)d[SwapHost])[first * kTopK + j] = host;
      ((Global)d[SwapDevice])[first * kTopK + j] = mapped(local + kHotPages, target, 0);
    }
  }
  asc_syncthreads();
}

// The packed scan restores native QLI's GT/EQ order independently in each
// row. Keep the original column order in physical; SFA sees no inner holes.
__simt_callee__ inline void publish(Params d, Local local, int tid) {
  auto route = local + kRoute;
  auto order = (__ubuf__ int16_t*)(local + kOldOrder);
  auto owner = local + kSlots;
  auto strong = (__ubuf__ unsigned*)(local + kScan);
  auto ties = strong + kTileCount;
  auto offsets = local + kScan + 2 * kTileCount;
  auto sums = offsets + kTileCount;
  const int first = d[First];
  for (int i = tid; i < kSlots; i += kThreads) {
    const int path = route[i];
    int physical = path < -1 ? mapped(local + kHotPages, order[owner[-2 - path]], 0) : path;
    if (unsigned(physical) >= d[HotRows]) physical = -1;
    route[i] = physical;
    const unsigned valid = asc_ballot(int(physical >= 0));
    if (!(tid & 31)) {
      const unsigned tie = unsigned(local[kTies + (i >> 5)]);
      const unsigned g = valid & ~tie;
      const unsigned e = valid & tie;
      strong[i >> 5] = g;
      ties[i >> 5] = e;
      offsets[i >> 5] = (__popc(g) << 16) + __popc(e);
    }
  }
  asc_syncthreads();
  scan(offsets, sums, tid);
  constexpr int tiles = kTopK / 32;
  for (int i = tid; i < kSlots; i += kThreads) {
    const int lane = i / kTopK;
    const int row = first + lane;
    if (row >= d[End]) continue;
    const int physical = route[i];
    const int tile = i >> 5;
    const int begin = offsets[lane * tiles];
    const int end = lane == 3 ? sums[kTotal] : offsets[(lane + 1) * tiles];
    const int prior = offsets[tile] - begin;
    const int gt = (prior >> 16) + below(strong[tile], i);
    const int eq = (prior & 65535) + below(ties[tile], i);
    const bool tie = (ties[tile] >> (i & 31)) & 1U;
    const int pos = physical < 0 ? kTopK - 1 - (i % kTopK) + gt + eq : (tie ? ((end - begin) >> 16) + eq : gt);
    local[lane * kTopK + pos] = physical < 0 ? -1 : (physical >> 7) * int(d[AttentionBlockStride]) + (physical & 127);
  }
}

// The leading pair is a cheap rejection for warm state. A single empty
// slot never proves the cache empty; check both arrays before bypassing LRU.
__simt_callee__ inline bool empty_state(Params d, Local local, int tid) {
  auto tags = (Global)d[Tags] + d[State] * kSlots;
  auto shadow = (Global)d[Shadow] + d[State] * kSlots;
  if (tags[0] >= 0 || shadow[0] >= 0) return false;
  auto sums = local + kScan;
  if (!tid) sums[0] = 0;
  int used = 0;
  for (int i = tid; i < kSlots; i += kThreads) used |= (tags[i] != -1 || shadow[i] != -1);
  asc_syncthreads();
  if (used) asc_atomic_or(sums, 1);
  asc_syncthreads();
  const int result = sums[0];
  asc_syncthreads();
  return !result;
}

__simt_callee__ inline void fill_empty(Params d, Local local, int req, int n, int tid) {
  auto old = (__ubuf__ int16_t*)(local + kOldOrder);
  auto next = (__ubuf__ int16_t*)(local + kNewOrder);
  auto owner = local + kSlots;
  auto shadow = (Global)d[Shadow] + d[State] * kSlots;
  auto tags = (Global)d[Tags] + d[State] * kSlots;
  auto source = (Global)d[Source] + req * d[SourceStride];
  const int first = d[First];
  const int rows = int(d[End]) - first;
  if (tid < rows) {
    const int remaining = n - tid * kTopK;
    ((Global)d[SwapCounts])[first + tid] = remaining > 0 ? smaller(kTopK, remaining) : 0;
  }
  for (int i = tid; i < kSlots; i += kThreads) {
    next[i] = old[(i + n) & (kSlots - 1)];
    if (i >= rows * kTopK) continue;
    int target = -1;
    int host = -1;
    if (i < n) {
      const int slot = old[i];
      const int token = local[i];
      host = cached_lookup(local + kClassification, source, d[SourceCols], token, 2048);
      target = mapped(local + kHotPages, slot, 0);
      tags[slot] = host;
      shadow[slot] = token;
      owner[i] = i;
    }
    ((Global)d[SwapHost])[first * kTopK + i] = host;
    ((Global)d[SwapDevice])[first * kTopK + i] = target;
  }
  asc_syncthreads();
}

__simt_vf__ __aicore__ LAUNCH_BOUND(kThreads) inline void finish(Params d, Local local, int req) {
  const int tid = threadIdx.x;
  const int n = d[References] ? deduplicate(local, tid) : 0;
  int missing = n;
  if (empty_state(d, local, tid)) {
    fill_empty(d, local, req, n, tid);
  } else {
    classify(d, local, req, n, tid);
    missing = partition_slots(local, n, tid);
    commit(d, local, req, n, missing, tid);
  }
  if (!tid) {
    ((Global)d[Totals])[2 * req + 1] = missing;
    auto stats = (__gm__ int64_t*)d[Stats];
    asc_atomic_add(stats, int64_t(d[References]) - missing);
    asc_atomic_add(stats + 1, int64_t(missing));
  }
  publish(d, local, tid);
}
}  // namespace
