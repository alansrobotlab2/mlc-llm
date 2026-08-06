/*!
 *  Copyright (c) 2023-2025 by Contributors
 * \file serve/request.cc
 */

#include "request.h"

#include <tvm/ffi/function.h>
#include <tvm/ffi/reflection/registry.h>

#include "../support/json_parser.h"
#include "../support/result.h"
#include "data.h"

namespace mlc {
namespace llm {
namespace serve {

/****************** Request ******************/

TVM_FFI_STATIC_INIT_BLOCK() { RequestNode::RegisterReflection(); }

Request::Request(String id, Array<Data> inputs, GenerationConfig generation_cfg,
                 Optional<Tensor> mrope_position_ids, int mrope_delta) {
  if (generation_cfg->debug_config.special_request == SpecialRequestKind::kNone) {
    TVM_FFI_ICHECK(!inputs.empty()) << "No input data is given.";
  }
  // Compute the total input length, or fall back to "-1" which means
  // unknown due to the existence of untokenized data.
  int prompt_tokens = 0;
  for (Data input : inputs) {
    if (const auto* token_data = input.as<TokenDataNode>()) {
      prompt_tokens += token_data->token_ids.size();
    } else if (const auto* image_data = input.as<ImageDataNode>()) {
      prompt_tokens += image_data->GetLength();
    } else {
      prompt_tokens = -1;
      break;
    }
  }

  ObjectPtr<RequestNode> n = tvm::ffi::make_object<RequestNode>();
  n->id = std::move(id);
  n->inputs = std::move(inputs);
  n->prompt_tokens = prompt_tokens;
  n->generation_cfg = std::move(generation_cfg);
  n->mrope_position_ids = std::move(mrope_position_ids);
  n->mrope_delta = mrope_delta;
  data_ = std::move(n);
}

Request Request::FromUntokenized(const Request& request, const Tokenizer& tokenizer) {
  bool has_untokenized_input = false;
  Array<Data> inputs;
  inputs.reserve(request->inputs.size());
  // Tokenize all text inputs.
  for (Data input : request->inputs) {
    if (const auto* text_data = input.as<TextDataNode>()) {
      has_untokenized_input = true;
      std::vector<int> token_ids = tokenizer->Encode(text_data->text);
      inputs.push_back(TokenData(token_ids));
    } else {
      inputs.push_back(input);
    }
  }

  // If there is no untokenized input, we don't need to create a new request.
  if (!has_untokenized_input) {
    TVM_FFI_ICHECK_NE(request->prompt_tokens, -1);
    return request;
  } else {
    return Request(request->id, std::move(inputs), request->generation_cfg,
                   request->mrope_position_ids, request->mrope_delta);
  }
}

Request RequestFromPackedArgs(ffi::PackedArgs args,
                              const GenerationConfig& default_generation_cfg) {
  TVM_FFI_ICHECK(args.size() == 3 || args.size() == 5)
      << "create_request expects (id, inputs, generation_cfg_json_str), optionally followed by "
         "(mrope_position_ids, mrope_delta), but got "
      << args.size() << " arguments";

  Optional<Tensor> mrope_position_ids = std::nullopt;
  int mrope_delta = 0;
  if (args.size() == 5) {
    mrope_position_ids = args[3].cast<Optional<Tensor>>();
    mrope_delta = args[4].cast<int>();
  }

  json::Object config = json::ParseToJSONObject(args[2].cast<String>());
  Result<GenerationConfig> gen_config = GenerationConfig::FromJSON(config, default_generation_cfg);
  TVM_FFI_ICHECK(gen_config.IsOk()) << gen_config.UnwrapErr();
  return Request(args[0].cast<String>(), args[1].cast<Array<Data>>(), gen_config.Unwrap(),
                 std::move(mrope_position_ids), mrope_delta);
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef()
      .def("mlc.serve.RequestGetInputs", [](Request request) { return request->inputs; })
      .def("mlc.serve.RequestGetGenerationConfigJSON", [](Request request) {
        return tvm::ffi::json::Stringify(request->generation_cfg->AsJSON());
      });
}

}  // namespace serve
}  // namespace llm
}  // namespace mlc
