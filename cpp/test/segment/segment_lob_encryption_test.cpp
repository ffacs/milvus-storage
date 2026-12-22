// Copyright 2026 Zilliz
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

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <latch>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include <arrow/array.h>
#include <arrow/array/builder_binary.h>
#include <arrow/array/builder_primitive.h>
#include <arrow/filesystem/localfs.h>
#include <arrow/record_batch.h>
#include <arrow/table.h>
#include <arrow/type.h>
#include <arrow/util/base64.h>
#include <arrow/util/io_util.h>
#include <arrow/util/key_value_metadata.h>
#include <folly/executors/CPUThreadPoolExecutor.h>
#include <parquet/exception.h>

#include "ffi/segment_config.h"
#include "milvus-storage/common/constants.h"
#include "milvus-storage/common/fiu_local.h"
#include "milvus-storage/format/vortex/vortex_format_reader.h"
#include "milvus-storage/lob_column/lob_column_manager.h"
#include "milvus-storage/lob_column/lob_column_reader.h"
#include "milvus-storage/lob_column/lob_column_writer.h"
#include "milvus-storage/lob_column/lob_reference.h"
#include "milvus-storage/properties.h"
#include "milvus-storage/segment/segment_reader.h"
#include "milvus-storage/segment/segment_writer.h"
#include "milvus-storage/transaction/transaction.h"
#include "test_env.h"

namespace milvus_storage::segment {
namespace {

class SegmentLobEncryptionTest : public ::testing::Test {
  protected:
  void SetUp() override {
    ASSERT_AND_ASSIGN(dir_, arrow::internal::TemporaryDir::Make("seg-lob-cmek-test-"));
    root_ = dir_->path().ToString();
    fs_ = std::make_shared<arrow::fs::LocalFileSystem>();
    schema_ = arrow::schema({
        arrow::field("id", arrow::int64(), false, arrow::key_value_metadata({ARROW_FIELD_ID_KEY}, {"100"})),
        arrow::field("content", arrow::utf8(), true, arrow::key_value_metadata({ARROW_FIELD_ID_KEY}, {"101"})),
        arrow::field("blob", arrow::binary(), true, arrow::key_value_metadata({ARROW_FIELD_ID_KEY}, {"102"})),
    });
  }

  api::Properties MakeBaseProps(const std::string& format = LOON_FORMAT_VORTEX,
                                const std::string& parquet_backend = "") {
    api::Properties props;
    EXPECT_EQ(api::SetValue(props, PROPERTY_FS_STORAGE_TYPE, "local"), std::nullopt);
    EXPECT_EQ(api::SetValue(props, PROPERTY_FS_ROOT_PATH, root_.c_str()), std::nullopt);
    props[PROPERTY_WRITER_POLICY] = std::string(LOON_COLUMN_GROUP_POLICY_SINGLE);
    props[PROPERTY_WRITER_FORMAT] = format;
    if (!parquet_backend.empty()) {
      props[PROPERTY_WRITER_PARQUET_BACKEND] = parquet_backend;
      props[PROPERTY_READER_PARQUET_BACKEND] = parquet_backend;
    }
    return props;
  }

  lob_column::LobColumnConfig MakeLobConfig(int64_t field_id,
                                            lob_column::LobDataType dtype,
                                            const std::string& sub_dir,
                                            std::shared_ptr<const api::Properties> props = nullptr) {
    lob_column::LobColumnConfig cfg;
    cfg.field_id = field_id;
    cfg.data_type = dtype;
    cfg.lob_base_path = root_ + "/" + sub_dir + "/lobs/" + std::to_string(field_id);
    cfg.inline_threshold = 20;
    cfg.max_lob_file_bytes = 1024 * 1024;
    cfg.flush_threshold_bytes = 64 * 1024;
    cfg.properties = std::move(props);
    return cfg;
  }

  arrow::Result<std::shared_ptr<arrow::RecordBatch>> MakeTextBinaryBatch(int64_t start_id,
                                                                         int64_t count,
                                                                         const std::string& tag = "v") {
    arrow::Int64Builder id_b;
    arrow::StringBuilder text_b;
    arrow::BinaryBuilder bin_b;
    for (int64_t i = 0; i < count; ++i) {
      ARROW_RETURN_NOT_OK(id_b.Append(start_id + i));
      if (i % 4 == 0) {
        ARROW_RETURN_NOT_OK(text_b.Append("short_" + tag + "_" + std::to_string(i)));
        std::string bval = "bin";
        bval.push_back('\0');
        bval.push_back(static_cast<char>(0xff));
        ARROW_RETURN_NOT_OK(bin_b.Append(bval));
      } else if (i % 4 == 1) {
        ARROW_RETURN_NOT_OK(text_b.AppendNull());
        ARROW_RETURN_NOT_OK(bin_b.AppendNull());
      } else {
        ARROW_RETURN_NOT_OK(text_b.Append(std::string(64, 'A' + static_cast<char>(i % 26)) + "_" + tag));
        std::string large_bin(64, static_cast<char>(0xfe));
        large_bin[0] = '\0';
        large_bin[31] = static_cast<char>(0xff);  // deliberately invalid UTF-8 bytes allowed in BINARY
        ARROW_RETURN_NOT_OK(bin_b.Append(large_bin));
      }
    }
    ARROW_ASSIGN_OR_RAISE(auto ids, id_b.Finish());
    ARROW_ASSIGN_OR_RAISE(auto texts, text_b.Finish());
    ARROW_ASSIGN_OR_RAISE(auto bins, bin_b.Finish());
    return arrow::RecordBatch::Make(schema_, count, {ids, texts, bins});
  }

  std::unique_ptr<arrow::internal::TemporaryDir> dir_;
  std::string root_;
  std::shared_ptr<arrow::fs::FileSystem> fs_;
  std::shared_ptr<arrow::Schema> schema_;
};

TEST_F(SegmentLobEncryptionTest, LobColumnDirectFactoryPrechecks) {
  // 1. Direct factory parameter checks.
  auto base_cfg = MakeLobConfig(101, lob_column::LobDataType::kText, "direct_precheck");
  EXPECT_FALSE(lob_column::CreateLobColumnWriter(nullptr, base_cfg).ok());
  EXPECT_FALSE(lob_column::CreateLobColumnReader(nullptr, base_cfg).ok());

  auto empty_path_cfg = base_cfg;
  empty_path_cfg.lob_base_path.clear();
  EXPECT_FALSE(lob_column::CreateLobColumnWriter(fs_, empty_path_cfg).ok());
  EXPECT_FALSE(lob_column::CreateLobColumnReader(fs_, empty_path_cfg).ok());

  auto bad_thresh_cfg = base_cfg;
  bad_thresh_cfg.inline_threshold = 0;
  EXPECT_FALSE(lob_column::CreateLobColumnWriter(fs_, bad_thresh_cfg).ok());

  // nullptr properties normalized cleanly to plaintext.
  ASSERT_AND_ASSIGN(auto plain_w, lob_column::CreateLobColumnWriter(fs_, base_cfg));
  ASSERT_STATUS_OK(plain_w->Close().status());
  ASSERT_AND_ASSIGN(auto plain_r, lob_column::CreateLobColumnReader(fs_, base_cfg));
  ASSERT_STATUS_OK(plain_r->Close());
}

TEST_F(SegmentLobEncryptionTest, LobColumnReaderReferenceValidationSyncDedupConcurrencyAndAsyncLifetime) {
  auto w_cfg = MakeLobConfig(101, lob_column::LobDataType::kText, "lob_reader_suite",
                             std::make_shared<const api::Properties>(MakeBaseProps()));

  ASSERT_AND_ASSIGN(auto writer, lob_column::CreateLobColumnWriter(fs_, w_cfg));
  const std::vector<std::string> values{
      std::string(64, 'a'),
      "inline_val",
      std::string(80, 'b'),
      std::string(96, 'c'),
  };
  ASSERT_AND_ASSIGN(auto encoded, writer->WriteBatch(values));
  ASSERT_AND_ASSIGN(auto lob_results, writer->Close());
  ASSERT_EQ(lob_results.size(), 1u);
  auto r_cfg = MakeLobConfig(101, lob_column::LobDataType::kText, "lob_reader_suite",
                             std::make_shared<const api::Properties>(MakeBaseProps()));
  ASSERT_AND_ASSIGN(auto reader, lob_column::CreateLobColumnReader(fs_, r_cfg));

  // 1. Existing null/empty contracts + new invalid reference rejections.
  EXPECT_TRUE(reader->ReadData(nullptr, 0).status().IsInvalid());
  {
    std::vector<lob_column::EncodedRef> null_batch{{nullptr, 0}};
    ASSERT_AND_ASSIGN(auto res, reader->ReadBatch(null_batch));
    ASSERT_EQ(res.size(), 1u);
    EXPECT_TRUE(res[0].empty());
  }
  {
    uint8_t dummy = 0;
    std::vector<lob_column::EncodedRef> non_null_zero{{&dummy, 0}};
    EXPECT_TRUE(reader->ReadBatchData(non_null_zero).status().IsInvalid());

    uint8_t bad_flag[24]{};
    bad_flag[0] = 0x7f;
    EXPECT_TRUE(reader->ReadData(bad_flag, sizeof(bad_flag)).status().IsInvalid());
    EXPECT_TRUE(reader->ReadBatchData({{bad_flag, sizeof(bad_flag)}}).status().IsInvalid());

    uint8_t short_lob[10]{};
    short_lob[0] = 0x01;
    EXPECT_TRUE(reader->ReadBatchData({{short_lob, sizeof(short_lob)}}).status().IsInvalid());

    uint8_t neg_offset[24]{};
    neg_offset[0] = 0x01;
    int32_t neg = -1;
    std::memcpy(neg_offset + 20, &neg, sizeof(neg));
    EXPECT_TRUE(reader->ReadBatchData({{neg_offset, sizeof(neg_offset)}}).status().IsInvalid());
  }
  auto dec0 = lob_column::DecodeLOBReference(encoded[0].data());
  auto dec2 = lob_column::DecodeLOBReference(encoded[2].data());
  EXPECT_TRUE(reader->TakeData(dec0.file_id, {}).status().IsInvalid());

  // 2. Sync duplicate + out-of-order row_offsets deduplication and backfill (no vortex-mask panic!).
  std::vector<lob_column::EncodedRef> dup_refs{
      {encoded[3].data(), encoded[3].size()}, {encoded[0].data(), encoded[0].size()},
      {encoded[3].data(), encoded[3].size()}, {encoded[1].data(), encoded[1].size()},
      {encoded[0].data(), encoded[0].size()},
  };
  ASSERT_AND_ASSIGN(auto dup_out, reader->ReadBatch(dup_refs));
  EXPECT_EQ(dup_out, (std::vector<std::string>{values[3], values[0], values[3], values[1], values[0]}));

  // Sync ReadArrowArray with duplicate + out-of-order refs.
  arrow::BinaryBuilder ref_b;
  for (const auto& er : dup_refs) {
    ASSERT_STATUS_OK(ref_b.Append(er.data, static_cast<int32_t>(er.size)));
  }
  ASSERT_AND_ASSIGN(auto ref_arr, ref_b.Finish());
  ASSERT_AND_ASSIGN(auto resolved_arr, reader->ReadArrowArray(std::static_pointer_cast<arrow::BinaryArray>(ref_arr)));
  ASSERT_EQ(resolved_arr->length(), 5);
  EXPECT_EQ(resolved_arr->GetString(0), values[3]);
  EXPECT_EQ(resolved_arr->GetString(2), values[3]);
  EXPECT_EQ(resolved_arr->GetString(4), values[0]);

  // Sync TakeData with duplicate + out-of-order indices.
  ASSERT_AND_ASSIGN(auto taken, reader->Take(dec0.file_id, {dec2.row_offset, dec0.row_offset, dec2.row_offset}));
  EXPECT_EQ(taken, (std::vector<std::string>{values[2], values[0], values[2]}));

  reader->ClearCache();
  constexpr int kThreads = 4;
  std::latch start_latch(kThreads);
  std::vector<std::thread> threads;
  std::atomic<int> failures{0};
  for (int t = 0; t < kThreads; ++t) {
    threads.emplace_back([&]() {
      start_latch.arrive_and_wait();
      auto res = reader->ReadBatch(dup_refs);
      if (!res.ok() || *res != (std::vector<std::string>{values[3], values[0], values[3], values[1], values[0]})) {
        failures.fetch_add(1);
      }
    });
  }
  for (auto& th : threads) th.join();
  EXPECT_EQ(failures.load(), 0);

  // Async future survives Close() and reader destruction before execution on caller executor.
  reader->ClearCache();
  auto pending = reader->ReadBatchAsync(dup_refs);
  ASSERT_STATUS_OK(reader->Close());
  reader.reset();
  folly::CPUThreadPoolExecutor exec(2);
  ASSERT_AND_ASSIGN(auto async_out, std::move(pending).via(&exec).get());
  EXPECT_EQ(async_out, (std::vector<std::string>{values[3], values[0], values[3], values[1], values[0]}));
}

TEST_F(SegmentLobEncryptionTest, NumericNamesOnlyMatchConfiguredLobIds) {
  auto schema = arrow::schema({arrow::field("1", arrow::int64(), false), arrow::field("01", arrow::utf8()),
                               arrow::field("002", arrow::binary())});
  auto props = std::make_shared<const api::Properties>(MakeBaseProps());
  ASSERT_AND_ASSIGN(auto input, MakeTextBinaryBatch(0, 4));
  auto batch = arrow::RecordBatch::Make(schema, input->num_rows(), input->columns());
  for (bool with_lob : {false, true}) {
    SegmentWriterConfig writer_cfg;
    const std::string dir = with_lob ? "numeric_lob" : "numeric_plain";
    writer_cfg.segment_path = root_ + "/" + dir;
    writer_cfg.properties = props;
    if (with_lob) {
      writer_cfg.lob_columns[2] = MakeLobConfig(2, lob_column::LobDataType::kBinary, dir, props);
    }
    ASSERT_AND_ASSIGN(auto writer, SegmentWriter::Create(fs_, schema, writer_cfg));
    ASSERT_STATUS_OK(writer->Write(batch));
    ASSERT_AND_ASSIGN(auto out, writer->Close());
    EXPECT_EQ(out.lob_files.empty(), !with_lob);

    SegmentReaderConfig reader_cfg;
    reader_cfg.properties = props;
    reader_cfg.lob_columns = writer_cfg.lob_columns;
    ASSERT_AND_ASSIGN(auto reader, SegmentReader::Create(fs_, out.column_groups, schema, {"01", "002"}, reader_cfg));
    std::shared_ptr<arrow::RecordBatch> rb;
    ASSERT_STATUS_OK(reader->ReadNext(&rb));
    ASSERT_NE(rb, nullptr);
    ASSERT_EQ(rb->num_columns(), 2);
    EXPECT_TRUE(rb->column(0)->Equals(batch->column(1)));
    EXPECT_TRUE(rb->column(1)->Equals(batch->column(2)));

    // Projection must not hide the ambiguity of a configured ID.
    reader_cfg.lob_columns[1] = MakeLobConfig(1, lob_column::LobDataType::kText, dir, props);
    auto ambiguous = SegmentReader::Create(fs_, out.column_groups, schema, {"01"}, reader_cfg);
    ASSERT_TRUE(ambiguous.status().IsInvalid());
    EXPECT_NE(ambiguous.status().message().find("duplicate field_id"), std::string::npos);
  }

  LoonLobColumnConfig column{};
  for (bool for_write : {false, true}) {
    SegmentWriterConfig cfg;
    ASSERT_STATUS_OK(ConvertLobColumns(*schema, nullptr, 0, for_write, props, cfg.lob_columns));
    column.field_id = 2;
    ASSERT_STATUS_OK(ConvertLobColumns(*schema, &column, 1, for_write, props, cfg.lob_columns));
    EXPECT_EQ(cfg.lob_columns.at(2).data_type, lob_column::LobDataType::kBinary);
    cfg.lob_columns.clear();
    column.field_id = 1;
    EXPECT_TRUE(ConvertLobColumns(*schema, &column, 1, for_write, props, cfg.lob_columns).IsInvalid());
  }

  auto mixed = arrow::schema({
      arrow::field("x", arrow::utf8(), true, arrow::key_value_metadata({ARROW_FIELD_ID_KEY}, {"1"})),
      arrow::field("01", arrow::utf8()),
  });
  SegmentWriterConfig cfg;
  cfg.segment_path = root_ + "/numeric_mixed";
  cfg.properties = props;
  ASSERT_AND_ASSIGN(auto writer, SegmentWriter::Create(fs_, mixed, cfg));
  ASSERT_STATUS_OK(writer->Abort());
  cfg.lob_columns[1] = MakeLobConfig(1, lob_column::LobDataType::kText, "numeric_mixed", props);
  EXPECT_TRUE(SegmentWriter::Create(fs_, mixed, cfg).status().IsInvalid());
}

TEST_F(SegmentLobEncryptionTest, TypeLimitsAndPropertiesNormalization) {
  // 1. Reject LARGE_STRING / LARGE_BINARY and LobDataType mismatch.
  {
    auto large_schema = arrow::schema({
        arrow::field("id", arrow::int64(), false, arrow::key_value_metadata({ARROW_FIELD_ID_KEY}, {"100"})),
        arrow::field("big_txt", arrow::large_utf8(), true, arrow::key_value_metadata({ARROW_FIELD_ID_KEY}, {"101"})),
    });
    SegmentWriterConfig cfg;
    cfg.segment_path = root_ + "/seg_large";
    cfg.properties = std::make_shared<const api::Properties>(MakeBaseProps(LOON_FORMAT_VORTEX));
    cfg.lob_columns[101] = MakeLobConfig(101, lob_column::LobDataType::kText, "seg_large");
    EXPECT_TRUE(SegmentWriter::Create(fs_, large_schema, cfg).status().IsInvalid());

    auto large_bin_schema = arrow::schema({
        arrow::field("id", arrow::int64(), false, arrow::key_value_metadata({ARROW_FIELD_ID_KEY}, {"100"})),
        arrow::field("big_bin", arrow::large_binary(), true, arrow::key_value_metadata({ARROW_FIELD_ID_KEY}, {"101"})),
    });
    cfg.lob_columns[101] = MakeLobConfig(101, lob_column::LobDataType::kBinary, "seg_large_bin");
    EXPECT_TRUE(SegmentWriter::Create(fs_, large_bin_schema, cfg).status().IsInvalid());

    // Mismatch: STRING schema with LobDataType::kBinary.
    SegmentWriterConfig mismatch_cfg;
    mismatch_cfg.segment_path = root_ + "/seg_mismatch";
    mismatch_cfg.properties = std::make_shared<const api::Properties>(MakeBaseProps(LOON_FORMAT_VORTEX));
    mismatch_cfg.lob_columns[101] = MakeLobConfig(101, lob_column::LobDataType::kBinary, "seg_mismatch");
    EXPECT_TRUE(SegmentWriter::Create(fs_, schema_, mismatch_cfg).status().IsInvalid());
  }

  // 2. Duplicate/malformed field_id, negative field_id, map_key != field_id, redundant lob_columns, null properties.
  {
    SegmentWriterConfig cfg;
    cfg.segment_path = root_ + "/seg_bad_cfg";
    cfg.properties = nullptr;
    EXPECT_TRUE(SegmentWriter::Create(fs_, schema_, cfg).status().IsInvalid());

    cfg.properties = std::make_shared<const api::Properties>(MakeBaseProps(LOON_FORMAT_VORTEX));
    auto bad_key_cfg = MakeLobConfig(101, lob_column::LobDataType::kText, "seg_bad_cfg");
    bad_key_cfg.field_id = 999;
    cfg.lob_columns[101] = bad_key_cfg;
    EXPECT_TRUE(SegmentWriter::Create(fs_, schema_, cfg).status().IsInvalid());

    cfg.lob_columns.clear();
    cfg.lob_columns[777] = MakeLobConfig(777, lob_column::LobDataType::kText, "seg_bad_cfg");  // not in schema
    EXPECT_TRUE(SegmentWriter::Create(fs_, schema_, cfg).status().IsInvalid());

    auto bad_meta_schema = arrow::schema({
        arrow::field("id", arrow::int64(), false, arrow::key_value_metadata({ARROW_FIELD_ID_KEY}, {"12abc"})),
    });
    cfg.lob_columns.clear();
    EXPECT_TRUE(SegmentWriter::Create(fs_, bad_meta_schema, cfg).status().IsInvalid());

    auto dup_id_schema = arrow::schema({
        arrow::field("a", arrow::int64(), false, arrow::key_value_metadata({ARROW_FIELD_ID_KEY}, {"100"})),
        arrow::field("b", arrow::int64(), false, arrow::key_value_metadata({ARROW_FIELD_ID_KEY}, {"100"})),
    });
    EXPECT_TRUE(SegmentWriter::Create(fs_, dup_id_schema, cfg).status().IsInvalid());
  }
}

#ifdef BUILD_WITH_FIU
TEST_F(SegmentLobEncryptionTest, FlushAndCloseFailuresPersistAfterFaultClears) {
  auto props = MakeBaseProps();
  ASSERT_AND_ASSIGN(auto batch, MakeTextBinaryBatch(0, 4));
  for (bool fail_close : {false, true}) {
    const char* fault_key = fail_close ? FIUKEY_WRITER_CLOSE_FAIL : FIUKEY_WRITER_FLUSH_FAIL;
    SCOPED_TRACE(fault_key);
    SegmentWriterConfig cfg;
    cfg.segment_path = root_ + "/" + fault_key;
    cfg.properties = std::make_shared<const api::Properties>(props);
    cfg.lob_columns[101] = MakeLobConfig(101, lob_column::LobDataType::kText, fault_key);
    ASSERT_AND_ASSIGN(auto writer, SegmentWriter::Create(fs_, schema_, cfg));
    ASSERT_STATUS_OK(writer->Write(batch));

    arrow::Status failure;
    {
      ScopedFiuFault fault(fault_key);
      ASSERT_EQ(fault.enable_result(), 0);
      failure = fail_close ? writer->Close().status() : writer->Flush();
    }
    ASSERT_NE(failure.ToString().find(fault_key), std::string::npos) << failure;
    EXPECT_FALSE(writer->IsClosed());
    EXPECT_EQ(writer->Write(batch), failure);
    EXPECT_EQ(writer->Flush(), failure);
    EXPECT_EQ(writer->Close().status(), failure);
    ASSERT_STATUS_OK(writer->Abort());
    EXPECT_TRUE(writer->IsClosed());
  }
}
#endif

TEST_F(SegmentLobEncryptionTest, RegexFailurePoisonsWriterAndNumericOverflowColumnNameIsAllowed) {
  // Plaintext schema_based writer throwing std::regex_error mid-Write latches poison_status_
  //    so Close() cannot succeed with orphaned LOB files.
  {
    auto props = MakeBaseProps(LOON_FORMAT_VORTEX);
    ASSERT_EQ(api::SetValue(props, PROPERTY_WRITER_POLICY, LOON_COLUMN_GROUP_POLICY_SCHEMA_BASED), std::nullopt);
    ASSERT_EQ(api::SetValue(props, PROPERTY_WRITER_SCHEMA_BASE_PATTERNS, "["), std::nullopt);
    auto shared_props = std::make_shared<const api::Properties>(props);

    SegmentWriterConfig cfg;
    cfg.segment_path = root_ + "/seg_bad_regex_plain";
    cfg.properties = shared_props;
    cfg.lob_columns[101] = MakeLobConfig(101, lob_column::LobDataType::kText, "seg_bad_regex_plain", shared_props);
    cfg.lob_columns[102] = MakeLobConfig(102, lob_column::LobDataType::kBinary, "seg_bad_regex_plain", shared_props);

    ASSERT_AND_ASSIGN(auto writer, SegmentWriter::Create(fs_, schema_, cfg));
    ASSERT_AND_ASSIGN(auto batch, MakeTextBinaryBatch(0, 4, "regex"));
    auto write_st = writer->Write(batch);
    ASSERT_FALSE(write_st.ok());
    auto close_res = writer->Close();
    ASSERT_FALSE(close_res.ok());
    EXPECT_EQ(close_res.status().message(), write_st.message());
    ASSERT_STATUS_OK(writer->Abort());
  }

  // A non-metadata column whose numeric name overflows int64_t is ignored as non-ID,
  //    whereas an explicit PARQUET:field_id overflow is still rejected.
  {
    auto overflow_schema = arrow::schema({
        arrow::field("id", arrow::int64(), false, arrow::key_value_metadata({ARROW_FIELD_ID_KEY}, {"100"})),
        arrow::field("99999999999999999999", arrow::int64(), false),
        arrow::field("text_col", arrow::utf8(), true, arrow::key_value_metadata({ARROW_FIELD_ID_KEY}, {"101"})),
    });
    auto props = MakeBaseProps(LOON_FORMAT_VORTEX);
    auto shared_props = std::make_shared<const api::Properties>(props);
    SegmentWriterConfig cfg;
    cfg.segment_path = root_ + "/seg_overflow_col_name";
    cfg.properties = shared_props;
    cfg.lob_columns[101] = MakeLobConfig(101, lob_column::LobDataType::kText, "seg_overflow_col_name", shared_props);

    ASSERT_AND_ASSIGN(auto writer, SegmentWriter::Create(fs_, overflow_schema, cfg));
    arrow::Int64Builder id_b;
    arrow::Int64Builder big_b;
    arrow::StringBuilder txt_b;
    ASSERT_STATUS_OK(id_b.Append(1));
    ASSERT_STATUS_OK(big_b.Append(42));
    ASSERT_STATUS_OK(txt_b.Append("hello"));
    std::shared_ptr<arrow::Array> id_a, big_a, txt_a;
    ASSERT_STATUS_OK(id_b.Finish(&id_a));
    ASSERT_STATUS_OK(big_b.Finish(&big_a));
    ASSERT_STATUS_OK(txt_b.Finish(&txt_a));
    auto batch = arrow::RecordBatch::Make(overflow_schema, 1, {id_a, big_a, txt_a});
    ASSERT_STATUS_OK(writer->Write(batch));
    ASSERT_AND_ASSIGN(auto out, writer->Close());
    EXPECT_EQ(out.rows_written, 1);

    SegmentReaderConfig r_cfg;
    r_cfg.properties = shared_props;
    r_cfg.lob_columns[101] = MakeLobConfig(101, lob_column::LobDataType::kText, "seg_overflow_col_name", shared_props);
    ASSERT_AND_ASSIGN(auto reader, SegmentReader::Create(fs_, out.column_groups, overflow_schema, {}, r_cfg));
    std::shared_ptr<arrow::RecordBatch> rb;
    ASSERT_STATUS_OK(reader->ReadNext(&rb));
    ASSERT_NE(rb, nullptr);
    EXPECT_EQ(rb->num_rows(), 1);

    auto explicit_overflow_schema = arrow::schema({
        arrow::field("id", arrow::int64(), false, arrow::key_value_metadata({ARROW_FIELD_ID_KEY}, {"100"})),
        arrow::field("bad", arrow::int64(), false,
                     arrow::key_value_metadata({ARROW_FIELD_ID_KEY}, {"99999999999999999999"})),
    });
    SegmentWriterConfig bad_cfg;
    bad_cfg.segment_path = root_ + "/seg_explicit_overflow";
    bad_cfg.properties = shared_props;
    auto bad_res = SegmentWriter::Create(fs_, explicit_overflow_schema, bad_cfg);
    ASSERT_FALSE(bad_res.ok());
    EXPECT_TRUE(bad_res.status().IsInvalid()) << bad_res.status();
  }

  // Non-nullable LOB column containing nulls is rejected before mutating LOB writers.
  {
    auto non_null_schema = arrow::schema({
        arrow::field("id", arrow::int64(), false, arrow::key_value_metadata({ARROW_FIELD_ID_KEY}, {"100"})),
        arrow::field("content", arrow::utf8(), /*nullable=*/false,
                     arrow::key_value_metadata({ARROW_FIELD_ID_KEY}, {"101"})),
    });
    auto props = MakeBaseProps(LOON_FORMAT_VORTEX);
    auto shared_props = std::make_shared<const api::Properties>(props);
    SegmentWriterConfig cfg;
    cfg.segment_path = root_ + "/seg_nonnull_lob_null";
    cfg.properties = shared_props;
    cfg.lob_columns[101] = MakeLobConfig(101, lob_column::LobDataType::kText, "seg_nonnull_lob_null", shared_props);
    ASSERT_AND_ASSIGN(auto writer, SegmentWriter::Create(fs_, non_null_schema, cfg));

    arrow::Int64Builder id_b;
    arrow::StringBuilder txt_b;
    ASSERT_STATUS_OK(id_b.Append(1));
    ASSERT_STATUS_OK(txt_b.AppendNull());
    std::shared_ptr<arrow::Array> id_a, txt_a;
    ASSERT_STATUS_OK(id_b.Finish(&id_a));
    ASSERT_STATUS_OK(txt_b.Finish(&txt_a));
    auto bad_batch = arrow::RecordBatch::Make(non_null_schema, 1, {id_a, txt_a});
    auto st = writer->Write(bad_batch);
    ASSERT_FALSE(st.ok());
    EXPECT_TRUE(st.IsInvalid()) << st;
    ASSERT_STATUS_OK(writer->Abort());
  }
}

}  // namespace
}  // namespace milvus_storage::segment
