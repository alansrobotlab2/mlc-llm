/*!
 * \file support/disk_table.h
 * \brief Embedding tables that stay on disk and are read a few rows at a time.
 *
 * A hashed n-gram table (Qwen4: 160M rows x 128, 20B values) is touched at 16 rows per token.
 * Loaded as a model parameter it costs its full size in device memory; kept as a file mapping
 * it costs the pages a conversation actually reads, and those stay evictable page cache.
 *
 * The compiled model calls `vm.builtin.mlc_disk_table_gather(rows, key, out)`; the runtime
 * must have opened a table under that key first, which `OpenDiskTablesForModel` does from the
 * model directory's `mlc-disk-tables.json`.
 */
#ifndef MLC_LLM_SUPPORT_DISK_TABLE_H_
#define MLC_LLM_SUPPORT_DISK_TABLE_H_

#include <string>

namespace mlc {
namespace llm {

/*! \brief Name of the manifest listing a model directory's on-disk tables. */
constexpr const char* kDiskTableManifest = "mlc-disk-tables.json";

/*!
 * \brief Open every table listed in `<model_path>/mlc-disk-tables.json`.
 * A model directory without the manifest has no on-disk tables; that is not an error.
 * \return The number of tables opened.
 */
int OpenDiskTablesForModel(const std::string& model_path);

}  // namespace llm
}  // namespace mlc

#endif  // MLC_LLM_SUPPORT_DISK_TABLE_H_
