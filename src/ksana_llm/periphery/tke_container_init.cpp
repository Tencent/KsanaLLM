/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#include <cstdio>
#include <cstdlib>

#include "ksana_llm/periphery/tke_container_init.h"

namespace ksana_llm {
extern const char* ContainerIP;
extern const char* ContainerName;

namespace {
char container_name[129];

constexpr const char kClusterIdEnvName[] = "CLUSTER_ID";
constexpr const char kPodNamespaceEnvName[] = "POD_NAMESPACE";
constexpr const char kPodNameEnvName[] = "POD_NAME";
constexpr const char kNodeIPEnvName[] = "NODE_IP";
}  // namespace

void InitTKEEnv() {
  // TKE环境支持通过环境变量获取pod相关信息
  // 将pod所在node的ip，作为自身ip上报
  // 将cluster，namespace，pod组合后上报，以便确认唯一pod
  const char* cluster_id = getenv(kClusterIdEnvName);
  const char* pod_namespace = getenv(kPodNamespaceEnvName);
  const char* pod_name = getenv(kPodNameEnvName);
  const char* node_ip = getenv(kNodeIPEnvName);
  if (cluster_id == nullptr || pod_namespace == nullptr || pod_name == nullptr || node_ip == nullptr) {
    return;
  }
  ContainerIP = node_ip;
  snprintf(container_name, sizeof(container_name), "%s/%s/%s", cluster_id, pod_namespace, pod_name);
  ContainerName = container_name;
}

}  // namespace ksana_llm
