/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "layers/attention_layer.h"

#include "layers/create_attention_layer.h"

// CreateAttentionLayer is a header-only template (no call sites in-tree).
// This TU pairs with attention_layer.h and also pulls in the factory header so
// the definition is not only reachable via the hot attention_layer.h include path.
