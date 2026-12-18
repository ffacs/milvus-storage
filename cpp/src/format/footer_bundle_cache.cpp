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

#include "footer_bundle_internal.h"
#include "footer_bundle_diag.h"

#include <algorithm>
#include <chrono>
#include <arrow/api.h>
#include <arrow/io/memory.h>
#include <folly/executors/InlineExecutor.h>
#include <folly/futures/Promise.h>
#include <parquet/arrow/reader.h>

#include "milvus-storage/filesystem/async_random_access_file.h"
#include "milvus-storage/filesystem/fs.h"
#include "milvus-storage/filesystem/talon/talon_file_system.h"
#include "milvus-storage/format/format_reader_cache.h"

namespace milvus_storage {

struct FooterBundleShard {
  std::mutex mutex;
  std::unordered_map<std::string, FooterBytes> entries;

  arrow::Result<FooterBytes> take(const std::string& path) {
    std::lock_guard lock(mutex);
    auto entry = entries.extract(path);
    if (entry.empty()) {
      return arrow::Status::KeyError("Footer bundle has no entry for ", path);
    }
    return std::move(entry.mapped());
  }
};

class FooterBundleCache : public detail::SingleFlightCache<std::shared_ptr<FooterBundleShard>> {};

MetadataCache::MetadataCache(bool enabled) : enabled_(enabled) {
  if (enabled) {
    state_->footer_bundles = std::make_shared<FooterBundleCache>();
  }
}

namespace {
using ShardResult = arrow::Result<std::shared_ptr<FooterBundleShard>>;

arrow::Result<std::shared_ptr<arrow::io::RandomAccessFile>> open_shard_file(
    const api::FooterBundleInfo& bundle, const std::shared_ptr<const api::Properties>& properties) {
  ARROW_ASSIGN_OR_RAISE(auto fs, FilesystemCache::getInstance().get(properties, bundle.path));
  ARROW_ASSIGN_OR_RAISE(auto uri, StorageUri::Parse(bundle.path));
  arrow::fs::FileInfo info(uri.key, arrow::fs::FileType::File);
  info.set_size(bundle.file_size);
  return fs->OpenInputFile(info);
}

ShardResult parse_shard(const std::shared_ptr<arrow::Buffer>& bytes, int64_t expected_size) {
  if (!bytes || bytes->size() != expected_size) {
    return arrow::Status::IOError("Short footer bundle read");
  }
  std::unique_ptr<::parquet::arrow::FileReader> reader;
  ARROW_RETURN_NOT_OK(::parquet::arrow::OpenFile(std::make_shared<arrow::io::BufferReader>(bytes),
                                                 arrow::default_memory_pool(), &reader));
  auto kv = reader->parquet_reader()->metadata()->key_value_metadata();
  if (!kv || kv->Get(footer_bundle::kVersionKey).ValueOr("") != "1" ||
      kv->Get(footer_bundle::kEncodingKey).ValueOr("") != footer_bundle::kEncoding) {
    return arrow::Status::Invalid("Unsupported footer bundle version or encoding");
  }
  std::shared_ptr<arrow::Schema> schema;
  ARROW_RETURN_NOT_OK(reader->GetSchema(&schema));
  if (!schema->Equals(*footer_bundle::schema())) {
    return arrow::Status::Invalid("Unexpected footer bundle schema");
  }
  auto shard = std::make_shared<FooterBundleShard>();
  std::unique_ptr<arrow::RecordBatchReader> batches;
  ARROW_RETURN_NOT_OK(reader->GetRecordBatchReader(&batches));
  for (auto maybe_batch : *batches) {
    ARROW_ASSIGN_OR_RAISE(auto batch, std::move(maybe_batch));
    for (const auto& column : batch->columns()) {
      if (column->null_count()) {
        return arrow::Status::Invalid("Null footer bundle entry");
      }
    }
    const auto& paths = static_cast<const arrow::StringArray&>(*batch->column(0));
    const auto& sizes = static_cast<const arrow::UInt64Array&>(*batch->column(1));
    const auto& tails = static_cast<const arrow::BinaryArray&>(*batch->column(2));
    for (int64_t i = 0; i < batch->num_rows(); ++i) {
      if (!shard->entries.emplace(paths.GetString(i), FooterBytes{sizes.Value(i), tails.GetString(i)}).second) {
        return arrow::Status::Invalid("Duplicate footer bundle path");
      }
    }
  }
  return shard;
}

ShardResult read_shard(const api::FooterBundleInfo& bundle, const std::shared_ptr<const api::Properties>& properties) {
  auto& diag = footer_bundle::DiagCounters::Instance();
  const auto read_n = diag.bundle_shard_read.fetch_add(1, std::memory_order_relaxed) + 1;
  const auto t0 = std::chrono::steady_clock::now();
  auto finish_log = [&](const ShardResult& res, bool used_talon) {
    const auto elapsed_us =
        std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count();
    if (res.ok()) {
      diag.bundle_shard_read_ok.fetch_add(1, std::memory_order_relaxed);
      diag.bundle_shard_read_bytes.fetch_add(static_cast<uint64_t>(bundle.file_size), std::memory_order_relaxed);
      LOG_STORAGE_WARNING_ << "[FB_DIAG][SHARD_SYNC #" << read_n << "] ok path=" << bundle.path
                           << " size=" << bundle.file_size << " entries=" << (*res)->entries.size()
                           << " talon=" << (used_talon ? "true" : "false") << " elapsed_us=" << elapsed_us << " | "
                           << diag.Snapshot();
    } else {
      diag.bundle_shard_read_err.fetch_add(1, std::memory_order_relaxed);
      LOG_STORAGE_WARNING_ << "[FB_DIAG][SHARD_SYNC #" << read_n << "] err path=" << bundle.path
                           << " size=" << bundle.file_size << " talon=" << (used_talon ? "true" : "false")
                           << " elapsed_us=" << elapsed_us << " status=" << res.status().ToString() << " | "
                           << diag.Snapshot();
    }
  };
  auto input_res = open_shard_file(bundle, properties);
  if (!input_res.ok()) {
    ShardResult err(input_res.status());
    finish_log(err, false);
    return err;
  }
  auto input = std::move(input_res).ValueUnsafe();
  auto* talon_file = dynamic_cast<talon::internal::TalonInputFile*>(input.get());
  const bool used_talon = talon_file != nullptr;
  if (used_talon) {
    diag.bundle_shard_read_talon.fetch_add(1, std::memory_order_relaxed);
  }
  auto bytes = talon_file ? talon_file->ReadExact(0, bundle.file_size) : input->ReadAt(0, bundle.file_size);
  auto close_status = input->Close();
  if (!bytes.ok()) {
    ShardResult err(bytes.status());
    finish_log(err, used_talon);
    return err;
  }
  if (!close_status.ok()) {
    ShardResult err(close_status);
    finish_log(err, used_talon);
    return err;
  }
  auto parsed = parse_shard(*bytes, bundle.file_size);
  finish_log(parsed, used_talon);
  return parsed;
}

template <typename T>
struct AsyncReadCompletion {
  std::shared_ptr<arrow::io::RandomAccessFile> file;
  std::shared_ptr<arrow::ResizableBuffer> buf;
  arrow::Result<T> result;
};

folly::SemiFuture<ShardResult> read_shard_async(const api::FooterBundleInfo& bundle,
                                                const std::shared_ptr<const api::Properties>& properties) {
  return folly::makeSemiFuture().deferExValue(
      [bundle, properties](folly::Executor::KeepAlive<> executor, folly::Unit) -> folly::SemiFuture<ShardResult> {
        auto& diag = footer_bundle::DiagCounters::Instance();
        const auto read_n = diag.bundle_shard_read.fetch_add(1, std::memory_order_relaxed) + 1;
        const auto t0 = std::chrono::steady_clock::now();
        auto finish_log = [bundle, read_n, t0](const ShardResult& res, bool used_talon) {
          auto& d = footer_bundle::DiagCounters::Instance();
          const auto elapsed_us =
              std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count();
          if (res.ok()) {
            d.bundle_shard_read_ok.fetch_add(1, std::memory_order_relaxed);
            d.bundle_shard_read_bytes.fetch_add(static_cast<uint64_t>(bundle.file_size), std::memory_order_relaxed);
            LOG_STORAGE_WARNING_ << "[FB_DIAG][SHARD_ASYNC #" << read_n << "] ok path=" << bundle.path
                                 << " size=" << bundle.file_size << " entries=" << (*res)->entries.size()
                                 << " talon=" << (used_talon ? "true" : "false") << " elapsed_us=" << elapsed_us
                                 << " | " << d.Snapshot();
          } else {
            d.bundle_shard_read_err.fetch_add(1, std::memory_order_relaxed);
            LOG_STORAGE_WARNING_ << "[FB_DIAG][SHARD_ASYNC #" << read_n << "] err path=" << bundle.path
                                 << " size=" << bundle.file_size << " talon=" << (used_talon ? "true" : "false")
                                 << " elapsed_us=" << elapsed_us << " status=" << res.status().ToString() << " | "
                                 << d.Snapshot();
          }
        };
        if (!executor || dynamic_cast<folly::InlineLikeExecutor*>(executor.get()) != nullptr) {
          ShardResult err(arrow::Status::Invalid("Footer bundle async reads require a non-inline Folly executor"));
          finish_log(err, false);
          return folly::makeSemiFuture(std::move(err));
        }
        auto input = open_shard_file(bundle, properties);
        if (!input.ok()) {
          ShardResult err(input.status());
          finish_log(err, false);
          return folly::makeSemiFuture(std::move(err));
        }
        auto file = std::move(input).ValueUnsafe();
        if (auto* async_file = dynamic_cast<NonBlockingRandomAccessFile*>(file.get())) {
          auto maybe_buf = arrow::AllocateResizableBuffer(bundle.file_size, file->io_context().pool());
          if (!maybe_buf.ok()) {
            (void)file->Close();
            ShardResult err(maybe_buf.status());
            finish_log(err, false);
            return folly::makeSemiFuture(std::move(err));
          }
          auto buf = std::shared_ptr<arrow::ResizableBuffer>(std::move(maybe_buf).ValueUnsafe());
          auto* talon_file = dynamic_cast<talon::internal::TalonInputFile*>(async_file);
          const bool used_talon = talon_file != nullptr;
          if (used_talon) {
            diag.bundle_shard_read_talon.fetch_add(1, std::memory_order_relaxed);
          }
          auto read_future = talon_file ? talon_file->ReadExactAtAsync(0, bundle.file_size, buf->mutable_data())
                                        : async_file->ReadAtAsyncInto(0, bundle.file_size, buf->mutable_data());
          using Completion = AsyncReadCompletion<int64_t>;
          folly::Promise<Completion> promise;
          auto future = promise.getSemiFuture();
          read_future.AddCallback([promise = std::move(promise), file = std::move(file), buf = std::move(buf),
                                   executor = std::move(executor)](const arrow::Result<int64_t>& result) mutable {
            auto* exec = executor.get();
            exec->add([promise = std::move(promise), file = std::move(file), buf = std::move(buf), result,
                       keep_alive = std::move(executor)]() mutable {
              promise.setValue(Completion{std::move(file), std::move(buf), std::move(result)});
            });
          });
          return std::move(future).deferValue(
              [expected_size = bundle.file_size, finish_log, used_talon](Completion completion) mutable -> ShardResult {
                auto close_status = completion.file->Close();
                if (!completion.result.ok()) {
                  ShardResult err(completion.result.status());
                  finish_log(err, used_talon);
                  return err;
                }
                if (!close_status.ok()) {
                  ShardResult err(close_status);
                  finish_log(err, used_talon);
                  return err;
                }
                if (*completion.result != expected_size) {
                  ShardResult err(arrow::Status::IOError("Short footer bundle read"));
                  finish_log(err, used_talon);
                  return err;
                }
                auto parsed = parse_shard(completion.buf, expected_size);
                finish_log(parsed, used_talon);
                return parsed;
              });
        }
        using Completion = AsyncReadCompletion<std::shared_ptr<arrow::Buffer>>;
        folly::Promise<Completion> promise;
        auto future = promise.getSemiFuture();
        auto read_future = file->ReadAsync(file->io_context(), 0, bundle.file_size);
        read_future.AddCallback([promise = std::move(promise), file = std::move(file), executor = std::move(executor)](
                                    const arrow::Result<std::shared_ptr<arrow::Buffer>>& result) mutable {
          auto* exec = executor.get();
          exec->add([promise = std::move(promise), file = std::move(file), result,
                     keep_alive = std::move(executor)]() mutable {
            promise.setValue(Completion{std::move(file), nullptr, std::move(result)});
          });
        });
        return std::move(future).deferValue(
            [expected_size = bundle.file_size, finish_log](Completion completion) mutable -> ShardResult {
              auto close_status = completion.file->Close();
              if (!completion.result.ok()) {
                ShardResult err(completion.result.status());
                finish_log(err, false);
                return err;
              }
              if (!close_status.ok()) {
                ShardResult err(close_status);
                finish_log(err, false);
                return err;
              }
              auto parsed = parse_shard(*completion.result, expected_size);
              finish_log(parsed, false);
              return parsed;
            });
      });
}

arrow::Result<std::string> shard_key(const api::FooterBundleInfo& bundle,
                                     const std::shared_ptr<const api::Properties>& properties) {
  ARROW_ASSIGN_OR_RAISE(auto config, FilesystemCache::resolve_config(properties, bundle.path));
  return fmt::format("{}:{}:{}", config.GetCacheKey(), bundle.file_size, bundle.path);
}

}  // namespace

std::vector<api::FooterBundleInfo> MetadataCache::matching_bundles(
    const std::vector<api::FooterBundleInfo>& bundles,
    const std::string& path,
    const std::shared_ptr<const api::Properties>& properties) {
  std::vector<api::FooterBundleInfo> result;
  if (bundles.empty() || !properties || !api::GetValueNoError<bool>(properties, PROPERTY_READER_FOOTER_BUNDLE_ENABLE)) {
    return result;
  }
  auto it = std::ranges::upper_bound(bundles, path, {}, &api::FooterBundleInfo::min_path);
  while (it != bundles.begin()) {
    --it;
    if (!it->path.empty() && !it->min_path.empty() && path <= it->max_path && it->file_size > 0 &&
        it->file_size <= footer_bundle::kMaxFullReadBytes) {
      result.push_back(*it);
    }
  }
  return result;
}

arrow::Result<FooterBytes> MetadataCache::take_footer(const api::FooterBundleInfo& bundle,
                                                      const std::string& path,
                                                      const std::shared_ptr<const api::Properties>& properties) const {
  ARROW_ASSIGN_OR_RAISE(auto key, shard_key(bundle, properties));
  ARROW_ASSIGN_OR_RAISE(auto shard,
                        state_->footer_bundles->get_or_open(key, [&] { return read_shard(bundle, properties); }));
  return shard->take(path);
}

folly::SemiFuture<arrow::Result<FooterBytes>> MetadataCache::take_footer_async(
    const api::FooterBundleInfo& bundle,
    const std::string& path,
    const std::shared_ptr<const api::Properties>& properties) const {
  auto key = shard_key(bundle, properties);
  if (!key.ok()) {
    return folly::makeSemiFuture(arrow::Result<FooterBytes>(key.status()));
  }
  return state_->footer_bundles
      ->get_or_open_async(*key, [bundle, properties] { return read_shard_async(bundle, properties); })
      .deferValue([path](ShardResult shard) -> arrow::Result<FooterBytes> {
        ARROW_RETURN_NOT_OK(shard.status());
        return (*shard)->take(path);
      });
}
}  // namespace milvus_storage
