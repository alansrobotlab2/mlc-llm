/*!
 *  Copyright (c) 2023-2025 by Contributors
 * \file serve/model.h
 * \brief The header for runtime module of LLM functions (prefill/decode/etc.)
 */

#ifndef MLC_LLM_SERVE_MODEL_H_
#define MLC_LLM_SERVE_MODEL_H_

#include <tvm/ffi/extra/json.h>
#include <tvm/ffi/string.h>
#include <tvm/runtime/tensor.h>

#include "../base.h"
#include "../support/result.h"
#include "config.h"
#include "draft_token_workspace_manager.h"
#include "event_trace_recorder.h"
#include "function_table.h"
#include "logit_processor.h"
#include "sampler/sampler.h"

namespace mlc {
namespace llm {
namespace serve {

using tvm::Device;
using namespace tvm::runtime;

// Declare the sampler class for `Model::CreateSampler`.
class Sampler;

/*!
 * \brief The workspace tensors that may be shared across different
 * calls to Model. For example, the prefill action use the `embeddings`
 * workspace for the concatenated embeddings of different sequences.
 * The workspace tensor is created by Model but owned by engine.
 */
struct ModelWorkspace {
  /*!
   * \brief The embedding tensor. It can be either an Tensor when tensor
   * model parallelism is not enabled, or a DRef when using tensor model parallelism.
   */
  ObjectRef embeddings{nullptr};
  /*!
   * \brief The hidden_states tensor for the current batch. It can be either an Tensor when tensor
   * model parallelism is not enabled, or a DRef when using tensor model parallelism.
   */
  ObjectRef hidden_states{nullptr};

  /*!
   * \brief The draft token probabilities tensor for the current batch.
   */
  Tensor draft_probs{nullptr};

  /*!
   * \brief The hidden_states tensor storing the hidden_states of draft tokens of all requests.
   */
  ObjectRef draft_hidden_states_storage{nullptr};

  /*!
   * \brief The draft token probabilities tensor storing the probabilities of draft tokens of all
   * requests.
   */
  Tensor draft_probs_storage{nullptr};
};

/*!
 * \brief The model module for LLM functions.
 * It runs an LLM, and has an internal KV cache that maintains
 * the history KV values of all processed tokens.
 *
 * It contains the following functions:
 *
 * Model related:
 * - "token_embed": take token ids as input and return the embeddings,
 * - "batch_prefill": take embedding of a single sequence
 * as input, forward the embedding through LLM and return the logits,
 * - "decode": take the embeddings of the last-committed token of an
 * entire batch as input, forward through LLM and return the logits
 * for all sequences in the batch,
 * - "softmax_with_temperature": take logits and temperatures, return
 * probabilities.
 *
 * KV cache related:
 * - "create_kv_cache": create the KV cache for this module,
 * - "add_new_sequence": add (declare) a new sequence in the KV cache,
 * - "remove_sequence": remove a sequence from KV cache.
 *
 * ... and some other auxiliary functions.
 */
class ModelObj : public Object {
 public:
  /*********************** Model Computation  ***********************/

  /*!
   * \brief Compute embeddings for the input token ids.
   * When the input destination pointer is defined, it in-place writes the
   * embedding into the input destination array at the given offset.
   * Otherwise, the embeddings will be directly returned back.
   * \param token_ids The token ids to compute embedding for.
   * \param dst The destination array of the embedding lookup.
   * \param offset The token offset where the computed embeddings will be written
   * into the destination array.
   * \return The updated destination embedding array or the computed embeddings.
   * \note When `dst` is undefined, we require `offset` to be 0.
   */
  virtual ObjectRef TokenEmbed(IntTuple batch_token_ids, ObjectRef* dst = nullptr,
                               int offset = 0) = 0;

  /*!
   * \brief Compute embeddings for the input image.
   * \param image The image to compute embedding for. Takes the whole `ImageData`
   *        rather than a bare tensor because the two families of vision model need
   *        different arguments: fixed-resolution models (llava, phi3v) need raw
   *        pixels plus resize/crop shapes derived here, while dynamic-resolution
   *        models (Qwen3-VL) need the four tensors their preprocessor produced.
   *        See `ImageDataNode` for the distinction.
   * \return The computed embeddings.
   */
  virtual ObjectRef ImageEmbed(const ImageData& image, ObjectRef* dst = nullptr,
                               int offset = 0) = 0;

  /*!
   * \brief Fuse the embeddings and hidden_states.
   * \param embeddings The embedding of the input to be prefilled.
   * \param previous_hidden_states The hidden_states from previous base model.
   * \param batch_size Batch size.
   * \param seq_len Sequence length.
   * \return The fused hidden_states.
   */
  virtual ObjectRef FuseEmbedHidden(const ObjectRef& embeddings,
                                    const ObjectRef& previous_hidden_states, int batch_size,
                                    int seq_len) = 0;

  /*!
   * \brief Return if the model has lm_head so that we can get logits.
   */
  virtual bool CanGetLogits() = 0;

  /*!
   * \brief Compute logits for last hidden_states.
   * \param last_hidden_states The last hidden_states to compute logits for.
   * \return The computed logits.
   */
  virtual Tensor GetLogits(const ObjectRef& last_hidden_states) = 0;

  virtual Array<Tensor> GetMultiStepLogits(const ObjectRef& last_hidden_states) = 0;

  /*!
   * \brief Batch prefill function. Embedding in, logits out.
   * The embedding order of sequences in `embedding_arr` follows
   * the order of `seq_ids`.
   * \param embeddings The embedding of the input to be prefilled.
   * \param seq_id The id of the sequence in the KV cache.
   * \param lengths The length of each sequence to prefill.
   * \param cache_prefill If true, drive the prefill through the history-bearing
   *   forward (`batch_prefill_with_history`) so per-position GDN state is
   *   scattered into RNNState history slots. The radix prefix cache can then
   *   roll the recurrent state back to any intermediate position via PopN on
   *   a later cache hit. Requires the model lib to expose the
   *   `..._with_history` variant; falls back to the standard prefill (with a
   *   warning) if not. No-op for non-hybrid models. The flag must be matched
   *   by `IsCachePrefillSupported()` to avoid silent fallback in production.
   * \param position_ids mRoPE positions for this batch, shape `(3, total_length)` int32
   *   on the host, laid out in `seq_ids` order. Required exactly when
   *   `RequiresMRoPEPositions()` is true; ignored otherwise.
   * \return The logits for the next token.
   */
  virtual Tensor BatchPrefill(const ObjectRef& embeddings, const std::vector<int64_t>& seq_ids,
                              const std::vector<int>& lengths, bool cache_prefill = false,
                              const Optional<Tensor>& position_ids = std::nullopt) = 0;

  /*!
   * \brief Batch prefill function. Input hidden_states are computed from
   * input embeddings and previous hidden_states, output last hidden_states.
   * \param hidden_states The hidden_states of the input to be prefilled.
   * \param seq_id The id of the sequence in the KV cache.
   * \param lengths The length of each sequence to prefill.
   * \param cache_prefill See BatchPrefill above; same semantics for the
   *   to-last-hidden path used by spec decoding's draft prefill.
   * \return The hidden_states for the next token.
   */
  virtual ObjectRef BatchPrefillToLastHidden(const ObjectRef& hidden_states,
                                             const std::vector<int64_t>& seq_ids,
                                             const std::vector<int>& lengths,
                                             bool cache_prefill = false) = 0;

  /*!
   * \brief Whether this model supports the prefix-cacheable prefill path.
   * True only on hybrid GDN models whose lib was compiled with the
   * `batch_prefill_with_history` and `batch_prefill_to_last_hidden_states_with_history`
   * functions exposed. Pure-attention models report false (the radix prefix
   * cache there has always worked and doesn't need this path).
   */
  virtual bool IsCachePrefillSupported() const = 0;

  /*!
   * \brief Whether this model's compiled entry points take mRoPE positions explicitly.
   *
   * True for a dynamic-resolution vision model (Qwen3-VL), which compiles with
   * `rope_mode = NONE`: the KV cache does not rotate K, so positions cannot be inferred
   * from sequence length and must be handed in. Gated on the same predicate the Python
   * admission path uses (`vision_config` and `mrope_section` both present in the model
   * config), which is what made the exporter put `position_ids` in the spec — so the two
   * sides cannot disagree about which libs need it.
   */
  virtual bool RequiresMRoPEPositions() const = 0;

  /*!
   * \brief Batch decode function. Embedding in, logits out.
   * The embedding order of sequences in `embeddings` follows
   * the order of `seq_ids`.
   * \param embeddings The embedding of last generated token in the entire batch.
   * \param seq_id The id of the sequence in the KV cache.
   * \param mrope_deltas Per-sequence mRoPE deltas, shape `(batch, 1)` int32 on the host,
   *   in `seq_ids` order. Decode has one token at one position, so the three mRoPE axes
   *   collapse to `cache_position + delta` and the model rebuilds them itself. Required
   *   exactly when `RequiresMRoPEPositions()` is true; ignored otherwise.
   * \return The logits for the next token for each sequence in the batch.
   */
  virtual Tensor BatchDecode(const ObjectRef& embeddings, const std::vector<int64_t>& seq_ids,
                             const Optional<Tensor>& mrope_deltas = std::nullopt) = 0;

  virtual Tensor BatchTreeDecode(const ObjectRef& embeddings, const std::vector<int64_t>& seq_ids,
                                 const std::vector<int>& lengths,
                                 const std::vector<int64_t>& token_tree_parent_ptr) = 0;

  /*!
   * \brief Batch decode function. Input hidden_states are computed from
   * input embeddings and previous hidden_states, output last hidden_states.
   * \param hidden_states The hidden_states of last generated token in the entire batch.
   * \param seq_id The id of the sequence in the KV cache.
   * \return The hidden_states for the next token for each sequence in the batch.
   */
  virtual ObjectRef BatchDecodeToLastHidden(const ObjectRef& hidden_states,
                                            const std::vector<int64_t>& seq_ids) = 0;

  /*!
   * \brief Batch verify function. Embedding in, logits out.
   * \param embeddings The embedding of the input to be verified.
   * \param seq_id The id of the sequence in the KV cache.
   * \param lengths The length of each sequence to verify.
   * \param token_tree_parent_ptr The parent pointers of the token tree.
   * It's size is the sum of "lengths". It contains a batch of independent trees,
   * one for each sequence. Parent being "-1" means the node is a root.
   * \return The logits for the draft token for each sequence in the batch.
   * \note The function runs for **every** sequence in the batch.
   * That is to say, it does not accept "running a verify step for a subset
   * of the full batch".
   */
  virtual Tensor BatchVerify(const ObjectRef& embeddings, const std::vector<int64_t>& seq_ids,
                             const std::vector<int>& lengths,
                             const std::vector<int64_t>& token_tree_parent_ptr) = 0;

  /*!
   * \brief Batch verify function. Input hidden_states are computed from
   * input embeddings and previous hidden_states, output last hidden_states.
   * \param hidden_states The hidden_states of the input to be verified.
   * \param seq_id The id of the sequence in the KV cache.
   * \param lengths The length of each sequence to verify.
   * \param token_tree_parent_ptr The parent pointers of the token tree.
   * It's size is the sum of "lengths". It contains a batch of independent trees,
   * one for each sequence. Parent being "-1" means the node is a root.
   * \return The hidden_states for the draft token for each sequence in the batch.
   * \note The function runs for **every** sequence in the batch.
   * That is to say, it does not accept "running a verify step for a subset
   * of the full batch".
   */
  virtual ObjectRef BatchVerifyToLastHidden(const ObjectRef& hidden_states,
                                            const std::vector<int64_t>& seq_ids,
                                            const std::vector<int>& lengths,
                                            const std::vector<int64_t>& token_tree_parent_ptr) = 0;

  /*********************** KV Cache Management  ***********************/

  /*!
   * \brief Create the KV cache inside the model with regard to the input config.
   * \param page_size The number of consecutive tokens handled in each page in paged KV cache.
   * \param max_num_sequence The maximum number of sequences that are allowed to be
   * processed by the KV cache at any time.
   * \param max_total_sequence_length The maximum length allowed for a single sequence
   * in the engine.
   * \param prefill_chunk_size The maximum total number of tokens whose KV data
   * are allowed to exist in the KV cache at any time.
   * \param max_history_size The maximum history size for RNN state to roll back.
   * The KV cache does not need this.
   * \param prefix_cache_max_num_recycling_seqs The maximum number of recycling
   * sequences kept by prefix cache. For hybrid models, the RNN state needs
   * extra slots beyond max_num_sequence to hold these recycling sequences
   * simultaneously with active sequences.
   */
  virtual void CreateKVCache(int page_size, int max_num_sequence, int64_t max_total_sequence_length,
                             int64_t prefill_chunk_size, int max_history_size,
                             int prefix_cache_max_num_recycling_seqs = 0) = 0;

  /*! \brief Add a new sequence with the given sequence id to the KV cache. */
  virtual void AddNewSequence(int64_t seq_id) = 0;

  /*! \brief Fork a sequence from a given parent sequence. */
  virtual void ForkSequence(int64_t parent_seq_id, int64_t child_seq_id, int64_t fork_pos = -1) = 0;

  /*! \brief Remove the given sequence from the KV cache in the model. */
  virtual void RemoveSequence(int64_t seq_id) = 0;

  /*! \brief Pop out N pages from KV cache. */
  virtual void PopNFromKVCache(int64_t seq_id, int num_tokens) = 0;

  /*!
   * \brief Commit the accepted token tree nodes to KV cache.
   * The unaccepted token tree node will be removed from KV cache.
   * This is usually used in the verification stage of speculative decoding.
   */
  virtual void CommitAcceptedTokenTreeNodesToKVCache(
      const std::vector<int64_t>& seq_ids, const std::vector<int64_t>& accepted_leaf_indices) = 0;

  /*!
   * \brief Roll back the most recent multi-token RNN-state append (verify step) for the
   * given sequence, restoring the recurrent state pointer to its pre-verify slot.
   * The accompanying paged KV cache rollback is the caller's responsibility.
   * \return True if the rollback was applied (hybrid model with rnn_state); false if the
   *   model has no rnn_state component (kKVCache only) and the call is a no-op.
   */
  virtual bool RollbackRNNStateVerifyAppend(int64_t seq_id, int64_t append_length) = 0;

  /*!
   * \brief Pop the last `num_tokens` slots from the recurrent state ONLY (paged KV cache
   * is left untouched). Used after `CommitAcceptedTokenTreeNodesToKVCache` on partial
   * accept in hybrid + spec decode to roll the rnn_state back from H+(γ+1) to
   * H+(accept_length). Requires the verify forward to have stored per-position state via
   * `set_use_history_mode(true)`. No-op for non-hybrid models.
   */
  virtual void PopNFromRNNStateOnly(int64_t seq_id, int num_tokens) = 0;

  /*!
   * \brief Return the maximum number of tokens that PopN-on-rnn_state can roll back for
   * the given sequence. Used by the engine's prefix-cache fork path to filter out fork
   * candidates whose `(parent_seq_length - matched_offset)` would exceed the ring buffer.
   * Returns INT64_MAX for non-hybrid models (always feasible).
   */
  virtual int64_t GetRNNStateAvailableHistory(int64_t seq_id) = 0;

  /*!
   * \brief Arm the rnn_state so the *next* BeginForward is treated as history-bearing
   * (EndForward advances `available_history_num` by `seq_len`). Must be called before
   * the verify forward when `set_with_history` is used. The flag self-clears on consumption.
   * No-op for non-hybrid models.
   */
  virtual void SetRNNStateUseHistoryMode(bool use_history) = 0;

  /*!
   * \brief Enabling sliding window for the given sequence.
   * It is a no-op if the model does not support sliding window.
   * \note Given this operation is tied with the underlying KV cache,
   * we add the function in Model interface to expose this for Engine.
   * This may be optimized with decoupling KV cache and Model in the future.
   */
  virtual void EnableSlidingWindowForSeq(int64_t seq_id) = 0;

  /*! \brief Prepare for the disaggregation KV data receive for the specified sequence and length.*/
  virtual IntTuple DisaggPrepareKVRecv(int64_t seq_id, int length) = 0;

  /*! \brief Prepare for the disaggregation KV data send for the specified sequence and length.*/
  virtual void DisaggMarkKVSend(int64_t seq_id, int begin_pos,
                                IntTuple compressed_kv_append_metadata, int dst_group_offset) = 0;

  /************** Raw Info Query **************/

  /*! \brief Return the metadata JSON object of the model. */
  virtual ModelMetadata GetMetadata() const = 0;

  /*! \brief Get the number of available pages in KV cache. */
  virtual int GetNumAvailablePages() const = 0;

  /*! \brief Get the current total sequence length in the KV cache. */
  virtual int GetCurrentTotalSequenceLength() const = 0;

  /*********************** Utilities  ***********************/

  /*! \brief Load the model's weight parameters, which is not loaded at construction time. */
  virtual void LoadParams() = 0;

  /*!
   * \brief Set the maximum number of sequences to be processed for the model,
   * which is not initialized at construction time.
   */
  virtual void SetMaxNumSequence(int max_num_sequence) = 0;

  /*!
   * \brief Set the prefill chunk size for the model,
   * which is not initialized at construction time.
   */
  virtual void SetPrefillChunkSize(int prefill_chunk_size) = 0;

  /*! \brief Create a logit processor from this model. */
  virtual LogitProcessor CreateLogitProcessor(int max_num_token,
                                              Optional<EventTraceRecorder> trace_recorder) = 0;

  /*! \brief Create a sampler from this model. */
  virtual Sampler CreateSampler(int max_num_sample, int num_models,
                                Optional<EventTraceRecorder> trace_recorder) = 0;

  /*!
   * \brief Estimate number of CPU units required to drive the model
   * executing during TP.
   * \note This normally equals to the number of TP shards (or 0 if
   * the model does not use TP) and can be used to hint runtime to
   * avoid overuse cores in other places.
   */
  virtual int EstimateHostCPURequirement() const = 0;

  /*! \brief Get the sliding window size of the model. "-1" means sliding window is not enabled. */
  virtual int GetSlidingWindowSize() const = 0;

  /*! \brief Get the attention sink size of the model. */
  virtual int GetAttentionSinkSize() const = 0;

  /*! \brief Allocate an embedding tensor with the prefill chunk size. */
  virtual ObjectRef AllocEmbeddingTensor() = 0;

  /*! \brief Allocate an hidden_states tensor with the prefill chunk size. */
  virtual ObjectRef AllocHiddenStatesTensor() = 0;

  /*! \brief Reset the model KV cache and other metrics. */
  virtual void Reset() = 0;

  /*********************** Utilities for speculative decoding. ***********************/

  virtual DraftTokenWorkspaceManager CreateDraftTokenWorkspaceManager(int max_num_token) = 0;

  /*! \brief Gather the hidden_states of the given indices and in-place update the dst tensor. */
  virtual ObjectRef GatherHiddenStates(const ObjectRef& input, const std::vector<int>& indices,
                                       ObjectRef* dst) = 0;

  /*! \brief Scatter the hidden_states of the given indices to the dst tensor. */
  virtual void ScatterHiddenStates(const ObjectRef& input, const std::vector<int>& indices,
                                   ObjectRef* dst) = 0;

  /*! \brief Gather the draft token probabilities of the given indices and in-place update the dst
   * tensor. */
  virtual Tensor GatherDraftProbs(const Tensor& input, const std::vector<int>& indices,
                                  Tensor* dst) = 0;

  /*! \brief Scatter the draft token probabilities of the given indices to the dst tensor. */
  virtual void ScatterDraftProbs(const Tensor& input, const std::vector<int>& indices,
                                 Tensor* dst) = 0;

  /************** Debug/Profile **************/

  /*! \brief Call the given global function on all workers. Only for debug purpose. */
  virtual void DebugCallFuncOnAllAllWorker(const String& func_name, Optional<String> func_args) = 0;

  static void RegisterReflection() {
    namespace refl = tvm::ffi::reflection;
    refl::ObjectDef<ModelObj>();
  }

  static constexpr const bool _type_has_method_sequal_reduce = false;
  static constexpr const bool _type_has_method_shash_reduce = false;
  static constexpr const bool _type_mutable = true;
  TVM_FFI_DECLARE_OBJECT_INFO("mlc.serve.Model", ModelObj, Object);
};

class Model : public ObjectRef {
 public:
  /*!
   * \brief Create the runtime module for LLM functions.
   * \param reload_lib_path The model library path.
   * \param model_path The path to the model weight parameters.
   * \param model_config The model config json object.
   * \param device The device to run the model on.
   * \param session The session to run the model on.
   * \param num_shards The number of tensor parallel shards of the model.
   * \param num_stages The number of pipeline parallel stages of the model.
   * \param trace_enabled A boolean indicating whether tracing is enabled.
   * \return The created runtime module.
   */
  static Model Create(String reload_lib_path, String model_path,
                      const tvm::ffi::json::Object& model_config, DLDevice device,
                      const Optional<Session>& session, int num_shards, int num_stages,
                      bool trace_enabled);

  /*!
   * Load the model config from the given model path.
   * \param model_path The path to the model weight parameters.
   * \return The model config json object.
   */
  static Result<tvm::ffi::json::Object> LoadModelConfig(const String& model_path);

  TVM_FFI_DEFINE_OBJECT_REF_METHODS_NULLABLE(Model, ObjectRef, ModelObj);
};

}  // namespace serve
}  // namespace llm
}  // namespace mlc

#endif  // MLC_LLM_SERVE_MODEL_H_
