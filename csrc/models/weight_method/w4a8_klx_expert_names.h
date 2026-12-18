/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#pragma once

#include <regex>
#include <string>

namespace ksana_llm {

// Name-level rules for the W4A8_KLX routed experts. Header-only and free of device, context or tensor dependencies,
// so both the V4 loader and a host-side unit test can use the same implementation.

// True for routed-expert tensor names, both per-expert (`mlp.experts.<id>.<proj>.`) and stacked
// (`mlp.experts.<up_gate_proj|down_proj>.`). Shared experts are excluded.
inline bool IsW4A8KlxRoutedExpertName(const std::string& weight_name) {
  static const std::regex expert_pattern(R"(\.mlp\.experts\.(\d+\.)?(gate_proj|up_proj|down_proj|up_gate_proj)\.)");
  return std::regex_search(weight_name, expert_pattern);
}

// The two dequant divisors the Kunlun W4A8_KLX kernels apply, and the factor the loader must therefore multiply the
// stored scale by. They differ by an order of magnitude, so naming them keeps the pairing in one place: getting the
// wrong one silently scales a whole weight family by ~18x.
//
// Routed experts are INT4 packed into INT8 (K halved), and the kernel divides by 7 -- the INT4 max-abs magnitude.
constexpr float kW4A8KlxRoutedExpertDivisor = 7.0f;
// Every other W4A8_KLX weight is true INT8, and the kernel divides by 127 -- the INT8 max-abs magnitude.
constexpr float kW4A8KlxDenseDivisor = 127.0f;

// Multiplier applied to the stored dequant scale before the Kunlun kernel, so the kernel's own division lands back on
// the checkpoint's dequant scale.
inline float W4A8KlxScaleFactor(const std::string& weight_name) {
  return IsW4A8KlxRoutedExpertName(weight_name) ? kW4A8KlxRoutedExpertDivisor : kW4A8KlxDenseDivisor;
}

// How one checkpoint tensor of a routed expert is stacked into the loader's per-layer slots.
struct W4A8KlxExpertSlot {
  bool is_weight = false;   // INT4-packed weight (".weight", not the scale)
  bool is_scale = false;    // per-row fp32 dequant scale (".weight_scale_inv")
  bool is_up_gate = false;  // gate_proj or up_proj: stacked along the output rows into up_gate_proj
  bool is_gate = false;     // gate_proj: first half of up_gate_proj; up_proj is the second half
  bool is_down = false;     // down_proj
};

// Classifies a checkpoint tensor name. Only names containing ".experts." (leading dot, so "shared_experts." does not
// match) are routed. The scale name also contains ".weight", so the scale is tested first: the marker is
// ".weight_scale" rather than the full ".weight_scale_inv", so a scale that arrives without the "_inv" suffix is
// still classified as a scale. Such a name exists in checkpoints (the V4.1 one reaches the loader only after
// python/weight_map/deepseek_v41_weight_map.json rewrites `.scale` to `weight_scale_inv`), and treating it as a
// weight would silently place dequant scales into the INT4 weight slot.
inline W4A8KlxExpertSlot ClassifyW4A8KlxExpertTensor(const std::string& tensor_name) {
  W4A8KlxExpertSlot slot;
  if (tensor_name.find(".experts.") == std::string::npos) {
    return slot;
  }
  slot.is_scale = tensor_name.find(".weight_scale") != std::string::npos;
  slot.is_weight = !slot.is_scale && tensor_name.find(".weight") != std::string::npos;
  slot.is_gate = tensor_name.find(".gate_proj.") != std::string::npos;
  slot.is_up_gate = slot.is_gate || tensor_name.find(".up_proj.") != std::string::npos;
  slot.is_down = tensor_name.find(".down_proj.") != std::string::npos;
  return slot;
}

}  // namespace ksana_llm
