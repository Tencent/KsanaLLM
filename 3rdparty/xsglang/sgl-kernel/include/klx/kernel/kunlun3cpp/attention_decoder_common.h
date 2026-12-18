/*
 * 版权声明:
 *本文件是XFA项目的一部分，受版权保护。
 *未经昆仑芯公司明确许可，任何单位或个人不得以任何形式复制、修改、分发或出版本文件的任何内容。
 *版权所有者保留对本文件的所有权利。
 *
 *本软件可能包含第三方库或框架，其使用可能受各自的许可协议约束
 *请在使用前仔细阅读相关许可协议，确保您的使用符合规定。
 *
 *备注:
 *如有任何疑问或需要进一步的许可信息，请联系P-klx@kunlunxin.com。
 */

#pragma once
#include "./flash_attention_xpu.h"
#include "flash_attention.h"

template <typename TID>
__device__ inline void check_block_id(TID& block_id, int64_t batch_id) {
    if (block_id < 0) {
        printf("flash_attention_infer_decoder kernel error! block_id must be non-negtive! block_id: %d, \
                batch_id: %d\n",
                static_cast<int>(block_id),
                static_cast<int>(batch_id));
        assert_device(block_id >= 0);
        block_id = 0;
    }
}

template <typename TID>
class ContextLenManager {
private:
    TID* const context_len_;
    TID* const valid_batch_;
    bool* const is_finished_;
    _global_ptr_ const TID* gm_context_len_ptr_;
    _global_ptr_ const TID* gm_valid_batch_ptr_;
    _global_ptr_ const bool* gm_is_finished_ptr_;
    const int buf_size_;
    int start_batch_;

public:
    __device__ ContextLenManager(_global_ptr_ const TID* gm_context_len_ptr,
            _global_ptr_ const TID* gm_valid_batch_ptr,
            _global_ptr_ const bool* gm_is_finished_ptr,
            TID* lm_context_len_ptr,
            TID* lm_valid_batch_ptr,
            bool* lm_is_finished_ptr,
            int buf_size) :
      context_len_(lm_context_len_ptr),
      valid_batch_(lm_valid_batch_ptr), is_finished_(lm_is_finished_ptr), buf_size_(buf_size),
      gm_context_len_ptr_(gm_context_len_ptr), gm_valid_batch_ptr_(gm_valid_batch_ptr),
      gm_is_finished_ptr_(gm_is_finished_ptr), start_batch_(0) {}
    __device__ inline void load(int load_start, int load_num) {
        mfence_lm();
        if (gm_valid_batch_ptr_ != nullptr) {
            GM2LM_ASYNC(gm_valid_batch_ptr_ + load_start, valid_batch_, load_num * sizeof(TID));
        }
        if (gm_is_finished_ptr_ != nullptr) {
            GM2LM_ASYNC(gm_is_finished_ptr_ + load_start, is_finished_, load_num * sizeof(bool));
        }
        GM2LM(gm_context_len_ptr_ + load_start, context_len_, load_num * sizeof(TID));
        start_batch_ = load_start;
    }
    __device__ inline TID get_context_len(int batch_id, int batch_num) {
        if (batch_id >= start_batch_ + buf_size_) {
            load(batch_id, min(buf_size_, batch_num - start_batch_));
        }
        return context_len_[batch_id - start_batch_];
    }
    __device__ inline TID get_real_batch(int batch_id, int batch_num) {
        if (gm_valid_batch_ptr_ != nullptr) {
            return valid_batch_[batch_id - start_batch_];
        } else {
            return batch_id;
        }
    }
    __device__ inline bool is_finished(int batch_id, int batch_num) {
        bool finished = false;
        finished |= (context_len_[batch_id - start_batch_] == 0);
        if (gm_is_finished_ptr_ != nullptr) {
            finished |= is_finished_[batch_id - start_batch_];
        }
        return finished;
    }
    __device__ inline int buf_size() {
        return buf_size_;
    }
};

template <typename TKV, typename TID, bool is_paged, bool table_on_unisram>
class dmai_load_kv {
private:
    TID* table_buffer_;
    int table_size_;
    int batch_id_;
    int kv_start_;
    int kv_end_;
    // for table on unisram
    int uni_block_table_addr_;
    int max_blocks_per_seq_;

public:
    __device__ dmai_load_kv(TID* block_buffer, int table_size, int uni_block_table_addr, int64_t max_blocks_per_seq) :
      table_buffer_(block_buffer), table_size_(table_size), uni_block_table_addr_(uni_block_table_addr),
      max_blocks_per_seq_(max_blocks_per_seq), batch_id_(-1), kv_start_(-1), kv_end_(-1) {}
    __device__ inline void load_table_async(_global_ptr_ const TID* block_table,
            int batch_id,
            int max_seqlen,
            int block_size,
            int max_blocks_per_seq,
            int load_start) {
        if (!is_paged || table_on_unisram) {
            return;
        }
        bool need_load_table = (batch_id != batch_id_ || batch_id_ < 0 || kv_start_ < 0 || kv_end_ < 0 ||
                load_start >= kv_end_ || load_start < kv_start_);
        if (need_load_table) {
            mfence_lm();
            int batch_inner_offset = load_start / block_size;
            batch_id_ = batch_id;
            kv_start_ = batch_inner_offset * block_size;
            kv_end_ = min(max_seqlen, kv_start_ + table_size_ * block_size);
            int load_num = min(table_size_, (max_seqlen - kv_start_ + block_size - 1) / block_size);
            GM2LM_ASYNC(block_table + batch_id * max_blocks_per_seq + batch_inner_offset,
                    table_buffer_,
                    load_num * sizeof(TID));
        }
    }
    template <typename TGEMM>
    __device__ void inline load_kv(_global_ptr_ const TID* block_table,
            _global_ptr_ const TKV* base_addr,
            int uni_kv_addr,
            int batch_id,
            int max_seqlen,
            int head_id,
            int head_dim,
            int block_size,
            int max_blocks_per_seq,
            int load_start,
            int load_kv_len,
            int64_t kvcache_batch_stride,
            int64_t cache_dim_stride,
            int64_t cache_head_stride,
            int64_t cache_block_stride,
            float max_value) {
        if constexpr(!is_paged) {
            _global_ptr_ const TKV* base_cache = base_addr + batch_id * kvcache_batch_stride;
            dma_in_driver<TKV, TGEMM>::run(base_cache + head_id * max_seqlen * head_dim + load_start * head_dim,
                    head_dim,
                    uni_kv_addr,
                    head_dim,
                    load_kv_len,
                    head_dim,
                    max_value);
        } else {
            bool need_load_table = (batch_id != batch_id_ || batch_id_ < 0 || kv_start_ < 0 || kv_end_ < 0 ||
                    load_start >= kv_end_ || load_start + load_kv_len > kv_end_);
            int64_t offset_in_block = head_id * cache_head_stride;
            int start_offset = load_start % block_size;
            int unaligned_size = start_offset > 0 ? block_size - start_offset : 0;
            if (!table_on_unisram && need_load_table) {
                mfence_lm();
                int batch_inner_offset = load_start / block_size;
                batch_id_ = batch_id;
                kv_start_ = batch_inner_offset * block_size;
                kv_end_ = min(max_seqlen, kv_start_ + table_size_ * block_size);
                int load_num = min(table_size_, (max_seqlen - kv_start_ + block_size - 1) / block_size);
                GM2LM(block_table + batch_id * max_blocks_per_seq + batch_inner_offset,
                        table_buffer_,
                        load_num * sizeof(TID));
            }
            _shared_ptr_ TID* uni_block_table = reinterpret_cast<_shared_ptr_ int*>(
                    uni_block_table_addr_ + batch_id * max_blocks_per_seq_ * sizeof(TID));
            int length = element_len<TKV>(head_dim);
            int dst_stride = element_len<TGEMM>(head_dim);
            int src_stride = element_len<TKV>(cache_dim_stride);
            float header = dma_quant_scale<TKV, TGEMM>(max_value);
            if (!xpu_std::is_same<TKV, bfloat16>::value) {
                sdnn_lock(DMAIN, 0);
                dma_cfg_datatype(dma_dst_type_trait<TGEMM>::value, dma_src_type_trait<TKV>::value, header);
                dma_cfg_direction(DMA_SRAM, DMA_GM);
            }
            if (start_offset > 0) {
                // load unalign tockens
                TID block_id = table_on_unisram ? uni_block_table[load_start / block_size]
                                                : table_buffer_[(load_start - kv_start_) / block_size];
                check_block_id<TID>(block_id, batch_id);
                int64_t offset = block_id * cache_block_stride + offset_in_block +
                        (load_start % block_size) * cache_dim_stride;
                int load_len = min(unaligned_size, load_kv_len);
                int uni_dst_addr = uni_kv_addr;
                _global_ptr_ const TKV* gm_addr = base_addr + offset;
                if (!xpu_std::is_same<TKV, bfloat16>::value) {
                    dma_cfg_high_addr(0, highptr(gm_addr));
                    dma_cfg_low_addr(uni_dst_addr, lowptr(gm_addr), length);
                    dma_cfg_2d(load_len, dst_stride, src_stride);
                    dma_run();
                } else {
                    dma_in_driver<TKV, float>::run(gm_addr, cache_dim_stride, uni_dst_addr, head_dim,
                            load_len, head_dim, 1.0f);
                }
            }
            for (int i = unaligned_size; i < load_kv_len; i += block_size) {
                TID block_id = table_on_unisram ? uni_block_table[(i + load_start) / block_size]
                                                : table_buffer_[(i + load_start - kv_start_) / block_size];
                check_block_id<TID>(block_id, batch_id);
                int64_t offset = block_id * cache_block_stride + offset_in_block;
                int load_len = min(block_size, load_kv_len - i);
                int uni_dst_addr = uni_kv_addr + i * head_dim * sizeof(TGEMM);
                _global_ptr_ const TKV* gm_addr = base_addr + offset;
                if (!xpu_std::is_same<TKV, bfloat16>::value) {
                    dma_cfg_high_addr(0, highptr(gm_addr));
                    dma_cfg_low_addr(uni_dst_addr, lowptr(gm_addr), length);
                    dma_cfg_2d(load_len, dst_stride, src_stride);
                    dma_run();
                } else {
                    uni_dst_addr = uni_kv_addr + i * roundup(head_dim * sizeof(TGEMM), 128);
                    dma_in_driver<TKV, float>::run(gm_addr, cache_dim_stride, uni_dst_addr, head_dim,
                            load_len, head_dim, 1.0f);
                }
            }
            if (!xpu_std::is_same<TKV, bfloat16>::value) {
                sdnn_unlock(DMAIN);
            }
        }
    }
    template <typename TGEMM>
    __device__ void inline load_v_int4(_global_ptr_ const TID* block_table,
            _global_ptr_ const TKV* base_addr,
            int uni_kv_addr,
            int batch_id,
            int max_seqlen,
            int head_id,
            int head_dim,
            int kv_head_num,
            int block_size,
            int max_blocks_per_seq,
            int load_start,
            int load_kv_len,
            int64_t kvcache_batch_stride,
            float max_value) {
        if constexpr(!is_paged) {
            _global_ptr_ const TKV* base_cache = base_addr + batch_id * kvcache_batch_stride;
            int64_t kv_offset = head_id * max_seqlen / 2 * head_dim + (load_start / 2) * head_dim;
            int64_t load_kv_len = (load_kv_len + 1) / 2;
            dma_in_driver<TKV, TGEMM>::run(
                    base_cache + kv_offset, head_dim, uni_kv_addr, head_dim, load_kv_len, head_dim, max_value);
        } else {
            bool need_load_table = (batch_id != batch_id_ || batch_id_ < 0 || kv_start_ < 0 || kv_end_ < 0 ||
                    load_start >= kv_end_ || load_start + load_kv_len > kv_end_);
            int64_t per_block_size = block_size * kv_head_num * head_dim / 2;
            int offset_in_block = head_id * block_size * head_dim / 2;
            int start_offset = load_start % block_size;
            int unaligned_size = start_offset > 0 ? block_size - start_offset : 0;
            if (!table_on_unisram && need_load_table) {
                mfence_lm();
                int batch_inner_offset = load_start / block_size;
                batch_id_ = batch_id;
                kv_start_ = batch_inner_offset * block_size;
                kv_end_ = min(max_seqlen, kv_start_ + table_size_ * block_size);
                int load_num = min(table_size_, (max_seqlen - kv_start_ + block_size - 1) / block_size);
                GM2LM(block_table + batch_id * max_blocks_per_seq + batch_inner_offset,
                        table_buffer_,
                        load_num * sizeof(TID));
            }
            _shared_ptr_ TID* uni_block_table = reinterpret_cast<_shared_ptr_ int*>(
                    uni_block_table_addr_ + batch_id * max_blocks_per_seq_ * sizeof(TID));
            int length = element_len<TKV>(head_dim);
            int dst_stride = element_len<TGEMM>(head_dim);
            int src_stride = element_len<TKV>(head_dim);
            float header = dma_quant_scale<TKV, TGEMM>(max_value);
            sdnn_lock(DMAIN, 0);
            dma_cfg_datatype(dma_dst_type_trait<TGEMM>::value, dma_src_type_trait<TKV>::value, header);
            dma_cfg_direction(DMA_SRAM, DMA_GM);
            if (start_offset > 0) {
                // load unalign tockens
                TID block_id = table_on_unisram ? uni_block_table[load_start / block_size]
                                                : table_buffer_[(load_start - kv_start_) / block_size];
                check_block_id<TID>(block_id, batch_id);
                int64_t offset = block_id * per_block_size + offset_in_block + (load_start % block_size) * head_dim / 2;
                int load_len = (min(unaligned_size, load_kv_len) + 1) / 2;
                int uni_dst_addr = uni_kv_addr;
                _global_ptr_ const TKV* gm_addr = base_addr + offset;
                dma_cfg_high_addr(0, highptr(gm_addr));
                dma_cfg_low_addr(uni_dst_addr, lowptr(gm_addr), length);
                dma_cfg_2d(load_len, dst_stride, src_stride);
                dma_run();
            }
            for (int i = unaligned_size; i < load_kv_len; i += block_size) {
                TID block_id = table_on_unisram ? uni_block_table[(i + load_start) / block_size]
                                                : table_buffer_[(i + load_start - kv_start_) / block_size];
                check_block_id<TID>(block_id, batch_id);
                int64_t offset = block_id * per_block_size + offset_in_block;
                int load_len = (min(block_size, load_kv_len - i) + 1) / 2;
                int uni_dst_addr = uni_kv_addr + i * head_dim * sizeof(TGEMM) / 2;
                _global_ptr_ const TKV* gm_addr = base_addr + offset;
                dma_cfg_high_addr(0, highptr(gm_addr));
                dma_cfg_low_addr(uni_dst_addr, lowptr(gm_addr), length);
                dma_cfg_2d(load_len, dst_stride, src_stride);
                dma_run();
            }
            sdnn_unlock(DMAIN);
        }
    }
    template <typename TGEMM>
    __device__ void inline load_kv_multi_head(_global_ptr_ const TID* block_table,
            _global_ptr_ const TKV* base_addr,
            int uni_kv_addr,
            int batch_id,
            int max_seqlen,
            int start_head,
            int load_head_num,
            int head_dim,
            int block_size,
            int max_blocks_per_seq,
            int load_start,
            int load_kv_len,
            int64_t dst_kv_stride,
            int64_t kvcache_batch_stride,
            int64_t cache_dim_stride,
            int64_t cache_head_stride,
            int64_t cache_block_stride) {
        if constexpr(!is_paged) {
            _global_ptr_ const TKV* base_cache = base_addr + batch_id * kvcache_batch_stride;
            dma_in_driver<TKV, TGEMM>::run(base_cache + start_head * max_seqlen * head_dim + load_start * head_dim,
                    max_seqlen * head_dim,
                    uni_kv_addr,
                    dst_kv_stride * head_dim,
                    load_head_num,
                    load_kv_len * head_dim,
                    1.0f);
        } else {
            int offset_in_block = start_head * cache_head_stride;
            _shared_ptr_ TID* uni_block_table = reinterpret_cast<_shared_ptr_ int*>(
                    uni_block_table_addr_ + batch_id * max_blocks_per_seq_ * sizeof(TID));
            bool need_load_table = (batch_id != batch_id_ || batch_id_ < 0 || kv_start_ < 0 || kv_end_ < 0 ||
                    load_start >= kv_end_ || load_start < kv_start_);
            if (!table_on_unisram && need_load_table) {
                mfence_lm();
                int batch_inner_offset = load_start / block_size;
                batch_id_ = batch_id;
                kv_start_ = batch_inner_offset * block_size;
                kv_end_ = min(max_seqlen, kv_start_ + table_size_ * block_size);
                int load_num = min(table_size_, (max_seqlen - kv_start_ + block_size - 1) / block_size);
                GM2LM(block_table + batch_id * max_blocks_per_seq + batch_inner_offset,
                        table_buffer_,
                        load_num * sizeof(TID));
            }
            int length = element_len<TKV>(load_kv_len * head_dim);
            int dst_stride = element_len<TGEMM>(dst_kv_stride * head_dim);
            int src_stride = element_len<TKV>(block_size * cache_dim_stride);
            float header = dma_quant_scale<TKV, TGEMM>(1.0f);
            TID block_id = table_on_unisram ? uni_block_table[load_start / block_size]
                                            : table_buffer_[(load_start - kv_start_) / block_size];
            ;
            check_block_id<TID>(block_id, batch_id);
            int64_t gm_offset = block_id * cache_block_stride + offset_in_block;
            int load_len = load_head_num;
            int uni_dst_addr = uni_kv_addr;
            _global_ptr_ const TKV* gm_addr = base_addr + gm_offset;
            sdnn_lock(DMAIN, 0);
            dma_cfg_datatype(dma_dst_type_trait<TGEMM>::value, dma_src_type_trait<TKV>::value, header);
            dma_cfg_direction(DMA_SRAM, DMA_GM);
            dma_cfg_high_addr(0, highptr(gm_addr));
            dma_cfg_low_addr(uni_dst_addr, lowptr(gm_addr), length);
            dma_cfg_2d(load_len, dst_stride, src_stride);
            dma_run();
            sdnn_unlock(DMAIN);
        }
    }
    template <typename TGEMM>
    __device__ void inline load_transed_v(_global_ptr_ const TID* block_table,
            _global_ptr_ const TKV* base_addr,
            int uni_kv_addr,
            int batch_id,
            int max_seqlen,
            int head_id,
            int head_dim,
            int block_size,
            int max_blocks_per_seq,
            int load_start,
            int load_kv_len,
            int64_t kvcache_batch_stride,
            int64_t cache_dim_stride,
            int64_t cache_head_stride,
            int64_t cache_block_stride,
            float max_value) {
        if constexpr(!is_paged) {
            block_size = (block_size > 0) ? block_size : max_seqlen;
            for (int i = 0; i < load_kv_len; i += block_size) {
                int aligned_pos = rounddown(load_start + i, block_size);
                int load_len = min(block_size, load_kv_len - i);
                int cur_pos = (load_start + i) % block_size;
                _global_ptr_ const TKV* gm_addr = base_addr + batch_id * kvcache_batch_stride +
                        head_id * max_seqlen * head_dim + aligned_pos * head_dim + cur_pos;
                int uni_addr = uni_kv_addr + i * sizeof(TGEMM);
                dma_in_driver<TKV, TGEMM>::run(gm_addr, block_size, uni_addr, load_kv_len,
                        head_dim, load_len, max_value);
            }
        } else {
            bool need_load_table = (batch_id != batch_id_ || batch_id_ < 0 || kv_start_ < 0 || kv_end_ < 0 ||
                    load_start >= kv_end_ || load_start + load_kv_len > kv_end_);
            int offset_in_block = head_id * cache_head_stride;
            int start_offset = load_start % block_size;
            int unaligned_size = start_offset > 0 ? block_size - start_offset : 0;
            if (!table_on_unisram && need_load_table) {
                mfence_lm();
                int batch_inner_offset = load_start / block_size;
                batch_id_ = batch_id;
                kv_start_ = batch_inner_offset * block_size;
                kv_end_ = min(max_seqlen, kv_start_ + table_size_ * block_size);
                int load_num = min(table_size_, (max_seqlen - kv_start_ + block_size - 1) / block_size);
                GM2LM(block_table + batch_id * max_blocks_per_seq + batch_inner_offset,
                        table_buffer_,
                        load_num * sizeof(TID));
            }
            _shared_ptr_ TID* uni_block_table = reinterpret_cast<_shared_ptr_ int*>(
                    uni_block_table_addr_ + batch_id * max_blocks_per_seq_ * sizeof(TID));
            int length = element_len<TKV>(unaligned_size);
            int dst_stride = element_len<TGEMM>(load_kv_len);
            int src_stride = element_len<TKV>(block_size);
            float header = dma_quant_scale<TKV, TGEMM>(max_value);
            if (!xpu_std::is_same<TKV, bfloat16>::value) {
                sdnn_lock(DMAIN, 0);
                dma_cfg_datatype(dma_dst_type_trait<TGEMM>::value, dma_src_type_trait<TKV>::value, header);
                dma_cfg_direction(DMA_SRAM, DMA_GM);
            }
            if (start_offset > 0) {
                // load unalign tockens
                TID block_id = table_on_unisram ? uni_block_table[load_start / block_size]
                                                : table_buffer_[(load_start - kv_start_) / block_size];
                check_block_id<TID>(block_id, batch_id);
                int64_t offset = block_id * cache_block_stride + offset_in_block + load_start % block_size;
                int load_len = head_dim;
                int uni_dst_addr = uni_kv_addr;
                _global_ptr_ const TKV* gm_addr = base_addr + offset;
                if (!xpu_std::is_same<TKV, bfloat16>::value) {
                    dma_cfg_high_addr(0, highptr(gm_addr));
                    dma_cfg_low_addr(uni_dst_addr, lowptr(gm_addr), length);
                    dma_cfg_2d(load_len, dst_stride, src_stride);
                    dma_run();
                } else {
                    dma_in_driver<TKV, float>::run(
                            gm_addr, block_size, uni_dst_addr, load_kv_len, load_len, unaligned_size, 1.0f);
                }
            }
            length = element_len<TKV>(block_size);
            for (int i = unaligned_size; i < load_kv_len; i += block_size) {
                TID block_id = table_on_unisram ? uni_block_table[(i + load_start) / block_size]
                                                : table_buffer_[(i + load_start - kv_start_) / block_size];
                check_block_id<TID>(block_id, batch_id);
                int64_t offset = block_id * cache_block_stride + offset_in_block;
                int load_len = head_dim;
                int uni_dst_addr = uni_kv_addr + i * sizeof(TGEMM);
                _global_ptr_ const TKV* gm_addr = base_addr + offset;
                if (!xpu_std::is_same<TKV, bfloat16>::value) {
                    dma_cfg_high_addr(0, highptr(gm_addr));
                    dma_cfg_low_addr(uni_dst_addr, lowptr(gm_addr), length);
                    dma_cfg_2d(load_len, dst_stride, src_stride);
                    dma_run();
                } else {
                    uni_dst_addr = uni_kv_addr + i * roundup(head_dim * sizeof(TGEMM), 128);
                    dma_in_driver<TKV, float>::run(
                            gm_addr, block_size, uni_dst_addr, load_kv_len, load_len, block_size, 1.0f);
                }
            }
            if (!xpu_std::is_same<TKV, bfloat16>::value) {
                sdnn_unlock(DMAIN);
            }
        }
    }
    template <typename TEW>
    __device__ void inline load_k_pertoken_max(_global_ptr_ const TID* block_table,
            _global_ptr_ const float* k_cache_max_base_addr,
            int uni_k_max_addr,
            int batch_id,
            int max_seqlen,
            int head_id,
            int block_size,
            int max_blocks_per_seq,
            int load_start,
            int load_kv_len,
            int64_t k_cache_max_batch_stride,
            int64_t k_cache_max_head_stride,
            int64_t k_cache_max_block_stride) {
        if constexpr(!is_paged) {
            _global_ptr_ const float* base_max = k_cache_max_base_addr + batch_id * k_cache_max_batch_stride +
                    head_id * max_seqlen + load_start;
            dma_in_driver<float, TEW>::run(base_max, load_kv_len, uni_k_max_addr, load_kv_len, 1,
                    load_kv_len, 1.0f);
        } else {
            bool need_load_table = (batch_id != batch_id_ || batch_id_ < 0 || kv_start_ < 0 || kv_end_ < 0 ||
                    load_start >= kv_end_ || load_start + load_kv_len > kv_end_);
            int64_t offset_in_block = head_id * k_cache_max_head_stride;
            int start_offset = load_start % block_size;
            int unaligned_size = start_offset > 0 ? block_size - start_offset : 0;
            if (!table_on_unisram && need_load_table) {
                mfence_lm();
                int batch_inner_offset = load_start / block_size;
                batch_id_ = batch_id;
                kv_start_ = batch_inner_offset * block_size;
                kv_end_ = min(max_seqlen, kv_start_ + table_size_ * block_size);
                int load_num = min(table_size_, (max_seqlen - kv_start_ + block_size - 1) / block_size);
                GM2LM(block_table + batch_id * max_blocks_per_seq + batch_inner_offset,
                        table_buffer_,
                        load_num * sizeof(TID));
            }
            _shared_ptr_ TID* uni_block_table = reinterpret_cast<_shared_ptr_ int*>(
                    uni_block_table_addr_ + batch_id * max_blocks_per_seq_ * sizeof(TID));
            int dst_stride = element_len<TEW>(block_size);
            int src_stride = element_len<float>(block_size);
            float header = dma_quant_scale<float, TEW>(1.0f);
            sdnn_lock(DMAIN, 0);
            dma_cfg_datatype(dma_dst_type_trait<TEW>::value, dma_src_type_trait<float>::value, header);
            dma_cfg_direction(DMA_SRAM, DMA_GM);
            dma_cfg_2d(1, dst_stride, src_stride);
            if (start_offset > 0) {
                // load unalign tockens
                TID block_id = table_on_unisram ? uni_block_table[load_start / block_size]
                                                : table_buffer_[(load_start - kv_start_) / block_size];
                check_block_id<TID>(block_id, batch_id);
                int64_t offset = block_id * k_cache_max_block_stride + offset_in_block + (load_start % block_size);
                int load_len = min(unaligned_size, load_kv_len);
                int uni_dst_addr = uni_k_max_addr;
                _global_ptr_ const float* gm_addr = k_cache_max_base_addr + offset;
                dma_cfg_high_addr(0, highptr(gm_addr));
                dma_cfg_low_addr(uni_dst_addr, lowptr(gm_addr), load_len * sizeof(float));
                dma_run();
            }
            for (int i = unaligned_size; i < load_kv_len; i += block_size) {
                TID block_id = table_on_unisram ? uni_block_table[(i + load_start) / block_size]
                                                : table_buffer_[(i + load_start - kv_start_) / block_size];
                check_block_id<TID>(block_id, batch_id);
                int64_t offset = block_id * k_cache_max_block_stride + offset_in_block;
                int load_len = min(block_size, load_kv_len - i);
                int uni_dst_addr = uni_k_max_addr + i * sizeof(TEW);
                _global_ptr_ const float* gm_addr = k_cache_max_base_addr + offset;
                dma_cfg_high_addr(0, highptr(gm_addr));
                dma_cfg_low_addr(uni_dst_addr, lowptr(gm_addr), load_len * sizeof(float));
                dma_run();
            }
            sdnn_unlock(DMAIN);
        }
    }
};

template<int cid, int cur_id>
__device__ inline void xdnn_signal(int event_id) {
    if constexpr(cid == cur_id) {
        xdnn_signal(event_id);
    }
}
template<int cid, int cur_id>
__device__ inline void xdnn_wait(int event_id) {
    if constexpr(cid == cur_id) {
        xdnn_wait(event_id);
    }
}
template<int cid, int cur_id>
__device__ inline void xdnn_wait(int event_id, int& count) {
    if constexpr(cid == cur_id) {
        xdnn_wait(event_id, count);
    }
}
