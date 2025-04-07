/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include "ksana_llm/batch_scheduler/strategy/base_strategy.h"
#include "ksana_llm/utils/status.h"

namespace ksana_llm {

// The auto-prefix-caching continuous batching implementation.
class ContinuousBatchingStrategy : public BaseScheduleStrategy {
 public:
  ContinuousBatchingStrategy(const BatchSchedulerConfig &batch_scheduler_config, int tp_num,
                             std::shared_ptr<BatchState> batch_state);

  virtual ~ContinuousBatchingStrategy() {}

  virtual void Schedule(std::vector<std::shared_ptr<InferRequest>> &waiting_reqs) override;

 private:
  // True if request timeout.
  inline bool CheckRequestTimeout(const std::shared_ptr<InferRequest> req);

  // True if request finished, that is, arrive max output len or encounter eos.
  inline bool CheckRequestFinish(const std::shared_ptr<InferRequest> req);

  // When the request is in a non-generation state, perform a jump-forward using a constant string.
  void JumpForwardRequest(std::shared_ptr<InferRequest> req);

  // When the request is in a generation state, determine if it can transition to the next state and perform a
  // jump-forward.
  void ProcessStructuredOutput(std::shared_ptr<InferRequest> req);

  // Determine the number of draft_tokens to generate in the current step based on the scheduling status.
  void DetermineDraftNum(std::shared_ptr<InferRequest> req);

  // Expand structured output with a constant string (dependent on the execution of Retokenizationr by Tokenizer).
  void ExtendTokensWithRetokenization(std::shared_ptr<InferRequest> req);

  // Expand structured output with a constant string (independent of Retokenizationr execution by Tokenizer).
  void ExtendTokensWithoutRetokenization(std::shared_ptr<InferRequest> req);

  // Reset the req and cache status, destroy swap or finish req
  // If terminated is true, the request is terminated, and will notify to stop this request.
  // If is_swap_req is true, the request is a swap request, otherwise it is a normal request.
  void ResetRequest(std::shared_ptr<InferRequest> req, Status req_status, bool is_swap_req, bool terminated);

  // Destroy the request and add it to the begining of waiting queue to recompute.
  std::vector<std::shared_ptr<InferRequest>>::iterator RecomputeRequest(
      std::vector<std::shared_ptr<InferRequest>>::iterator &it, bool is_swap_req = false);

  // Set the finish status of the request to finished, timeout or aborted.
  void StopRequest(std::shared_ptr<InferRequest> req, Status req_status, bool is_swap_req);

  // Check the running queue to determine whether it exceeds the max_step_tokens.
  // return [step_token_with_kv_cache, step_token_without_kv_cache]
  std::pair<size_t, size_t> CheckRunningQueueStepTokens();

  // Update cache manager, process finished and timeout requests.
  void UpdateRunningRequests(size_t &total_needed_block_num);

  // Try to allocate request blocks. If failed, try the allocation again after all swapout finished.
  Status AllocateRequestBlocksWithRetry(std::shared_ptr<InferRequest> req, size_t &total_needed_block_num,
                                        size_t &step_block_num, bool &allocate_block_succ, bool &skip_swapout_check);

  /**
   * Processes a request to determine the appropriate number of tokens to split or fuse based on the current
   * batching strategy configuration. This function adjusts the number of output tokens in the request to match
   * the calculated split or fuse token count, and updates the shared and unique block counts accordingly.
   *
   * The function aims to optimize the processing of requests by dynamically adjusting the number of tokens
   * to be processed together, based on the configured thresholds and the current state of the request and
   * batch scheduler.
   */
  bool ProcessSplitFuseToken(std::shared_ptr<InferRequest> req, size_t &shared_block_num, size_t &unique_block_num,
                             size_t &shared_token_num, const size_t step_token_without_kv_cache_num,
                             const size_t decode_request_num);

  // Schedule the running/swapped/waiting queue.
  void ProcessRunningQueue();
  void ProcessSwappedQueue();
  void ProcessWaitingQueue();

 private:
  // Wait pending swap out/in requests done, and merge these requests.
  // If blocking is false, the function will return immediately even no request finished.
  // If early_stop is false, the function return until all requests finished.
  Status MergePendingSwapinRequests(bool blocking, bool early_stop);
  Status MergePendingSwapoutRequests(bool blocking, bool early_stop);

  friend class ContinuousBatchingStrategyTest;  // for test
};

}  // namespace ksana_llm
