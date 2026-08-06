/*!
 *  Copyright (c) 2023-2025 by Contributors
 * \file serve/request.h
 * \brief Implementation of llm chat.
 */
#ifndef MLC_LLM_SERVE_REQUEST_H_
#define MLC_LLM_SERVE_REQUEST_H_

#include <tvm/ffi/container/array.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ffi/string.h>
#include <tvm/runtime/object.h>

#include "../tokenizers/tokenizers.h"
#include "config.h"
#include "data.h"

namespace mlc {
namespace llm {
namespace serve {

using namespace tvm::runtime;

/****************** Request ******************/

/*!
 * \brief The user submitted text-generation request, which contains
 * a unique request id, a list of multi-modal inputs, a set of
 * generation configuration parameters.
 * \note Request is immutable and can be re-dispatched to another
 * node and restart the request handling on the new one.
 */
class RequestNode : public Object {
 public:
  /*!
   * \brief The unique identifier of the request.
   * Different requests should have different ids.
   */
  String id;
  /*!
   * \brief The user inputs of a request. Input may have multi-modality.
   * \sa data.h
   */
  Array<Data> inputs;
  /*!
   * \brief The equivalent input sequence length of the request.
   * "-1" means the input length is unknown due to the existence
   * of untokenized text data.
   */
  int prompt_tokens = -1;
  /*!
   * \brief The sampling configuration which may contain temperature,
   * top_p, repetition_penalty, max_gen_len, etc.
   */
  GenerationConfig generation_cfg;
  /*!
   * \brief mRoPE positions for the whole prompt, shape `(3, prompt_tokens)` int32.
   *
   * Set only for dynamic-resolution vision models (Qwen3-VL), whose compiled spec
   * takes `position_ids (3, 1, seq_len)` on every prefill entry. Undefined for text
   * models, where the KV cache rotates K itself and no positions cross the boundary.
   *
   * Computed once at admission by `mlc_llm.op.mrope.get_mrope_position_ids`, which is
   * verified against HF's `get_rope_index` exactly (tests/multimodal/
   * test_mrope_position_ids_vs_hf.py). Carried whole rather than derived
   * incrementally so that chunked prefill is correct by construction: a chunk covering
   * `[offset, offset+len)` slices the same columns, and an image span split across
   * chunks needs no special case.
   */
  Optional<Tensor> mrope_position_ids;
  /*!
   * \brief The per-sequence mRoPE delta, i.e. `max(position) + 1 - prompt_tokens`.
   *
   * Decode has one token at one position, so the three rows collapse to
   * `cache_position + delta`; see `_build_decode_position_ids` in the model. Zero for
   * a text-only prompt, which is what makes a VL lib serve text requests unchanged.
   */
  int mrope_delta = 0;
  /*! \brief Backward reference to the request state. */
  Object* rstate = nullptr;

  static void RegisterReflection() {
    namespace refl = tvm::ffi::reflection;
    refl::ObjectDef<RequestNode>();
  }

  static constexpr const bool _type_has_method_sequal_reduce = false;
  static constexpr const bool _type_has_method_shash_reduce = false;
  static constexpr const bool _type_mutable = true;
  TVM_FFI_DECLARE_OBJECT_INFO("mlc.serve.Request", RequestNode, Object);
};

class Request : public ObjectRef {
 public:
  explicit Request(String id, Array<Data> inputs, GenerationConfig generation_cfg,
                   Optional<Tensor> mrope_position_ids = std::nullopt, int mrope_delta = 0);

  /*!
   * \brief Return a request object with all text data tokenized,
   * and the request ID kept the same as the input one.
   * \param request The request to be tokenized.
   * \param tokenizer The tokenizer to tokenize the input data of the given request.
   * \return The request object whose data are tokenized.
   */
  static Request FromUntokenized(const Request& request, const Tokenizer& tokenizer);

  TVM_FFI_DEFINE_OBJECT_REF_METHODS_NULLABLE(Request, ObjectRef, RequestNode);
};

/*!
 * \brief Build a Request from the packed arguments of an engine's "create_request" FFI.
 * \param args `(id, inputs, generation_cfg_json_str)`, optionally followed by
 * `(mrope_position_ids, mrope_delta)` for a dynamic-resolution vision model.
 * \param default_generation_cfg The engine default to fill the unspecified config fields from.
 * \note The mRoPE pair is trailing and optional rather than required so that every text-only
 * caller keeps working unchanged — including `SyncMLCEngine.create_request`, which is a public
 * Python API. tvm-ffi's typed unpacking is strict on arity, so accepting both shapes means
 * taking the arguments packed.
 */
Request RequestFromPackedArgs(ffi::PackedArgs args, const GenerationConfig& default_generation_cfg);

}  // namespace serve
}  // namespace llm
}  // namespace mlc

#endif  // MLC_LLM_SERVE_REQUEST_H_
