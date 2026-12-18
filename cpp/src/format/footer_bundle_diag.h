// Copyright 2023 Zilliz
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#pragma once

#include <atomic>
#include <cstdint>
#include <string>

#include <fmt/format.h>

#include "milvus-storage/common/log.h"

namespace milvus_storage::footer_bundle {

struct DiagCounters {
  std::atomic<uint64_t> metadata_load_calls{0};
  std::atomic<uint64_t> metadata_cache_hit{0};
  std::atomic<uint64_t> metadata_cache_disabled{0};
  std::atomic<uint64_t> metadata_distinct_miss{0};

  std::atomic<uint64_t> bundle_shard_read{0};
  std::atomic<uint64_t> bundle_shard_read_ok{0};
  std::atomic<uint64_t> bundle_shard_read_err{0};
  std::atomic<uint64_t> bundle_shard_read_bytes{0};
  std::atomic<uint64_t> bundle_shard_read_talon{0};

  std::atomic<uint64_t> bundle_decode_success{0};
  std::atomic<uint64_t> bundle_failure_fallback{0};
  std::atomic<uint64_t> bundle_skip_empty{0};
  std::atomic<uint64_t> bundle_skip_disabled{0};
  std::atomic<uint64_t> bundle_skip_nomatch{0};

  std::atomic<uint64_t> native_metadata_load{0};
  std::atomic<uint64_t> native_footer_hint_read{0};
  std::atomic<uint64_t> native_footer_read_bytes{0};

  std::atomic<uint64_t> key_retriever_present{0};
  std::atomic<uint64_t> create_from_metadata_calls{0};
  std::atomic<uint64_t> create_from_metadata_reused_footer{0};
  std::atomic<uint64_t> create_from_metadata_reread_footer{0};

  static DiagCounters& Instance() {
    static DiagCounters instance;
    return instance;
  }

  static bool IsMilestone(uint64_t n) {
    return n == 1 || n == 2 || n == 5 || n == 10 || n == 20 || n == 50 || (n > 0 && n % 100 == 0);
  }

  std::string Snapshot() const {
    return fmt::format(
        "calls={} cache_hit={} cache_disabled={} distinct_miss={} "
        "bundle_shard_read={} bundle_shard_ok={} bundle_shard_err={} bundle_shard_bytes={} bundle_shard_talon={} "
        "bundle_decode_success={} bundle_failure_fallback={} "
        "skip_empty={} skip_disabled={} skip_nomatch={} "
        "native_metadata_load={} native_hint_read={} native_footer_bytes={} "
        "key_retriever_present={} create_from_meta={} reused_footer={} reread_footer={}",
        metadata_load_calls.load(std::memory_order_relaxed),
        metadata_cache_hit.load(std::memory_order_relaxed),
        metadata_cache_disabled.load(std::memory_order_relaxed),
        metadata_distinct_miss.load(std::memory_order_relaxed),
        bundle_shard_read.load(std::memory_order_relaxed),
        bundle_shard_read_ok.load(std::memory_order_relaxed),
        bundle_shard_read_err.load(std::memory_order_relaxed),
        bundle_shard_read_bytes.load(std::memory_order_relaxed),
        bundle_shard_read_talon.load(std::memory_order_relaxed),
        bundle_decode_success.load(std::memory_order_relaxed),
        bundle_failure_fallback.load(std::memory_order_relaxed),
        bundle_skip_empty.load(std::memory_order_relaxed),
        bundle_skip_disabled.load(std::memory_order_relaxed),
        bundle_skip_nomatch.load(std::memory_order_relaxed),
        native_metadata_load.load(std::memory_order_relaxed),
        native_footer_hint_read.load(std::memory_order_relaxed),
        native_footer_read_bytes.load(std::memory_order_relaxed),
        key_retriever_present.load(std::memory_order_relaxed),
        create_from_metadata_calls.load(std::memory_order_relaxed),
        create_from_metadata_reused_footer.load(std::memory_order_relaxed),
        create_from_metadata_reread_footer.load(std::memory_order_relaxed));
  }

  void LogMilestone(const char* event, uint64_t count) const {
    if (IsMilestone(count)) {
      LOG_STORAGE_WARNING_ << "[FB_DIAG][" << event << " count=" << count << "] " << Snapshot();
    }
  }
};

}  // namespace milvus_storage::footer_bundle
