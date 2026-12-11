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

#ifndef BAIDU_XPU_API_SRC_KERNEL_KUNLUN3CPP_FLASH_ATTENTION_XPU_H
#define BAIDU_XPU_API_SRC_KERNEL_KUNLUN3CPP_FLASH_ATTENTION_XPU_H
#include "xpu/kernel/sdnn.h"
#include "./flash_attention_driver.h"

template <typename T_IN, typename T_OUT>
static __device__ void assign_sm_lm(_shared_ptr_ T_IN& input, T_OUT& output) {
    output = input;
}
template <>
__device__ void assign_sm_lm(_shared_ptr_ float& input, float16& output) {
    asm("float2hfloat.rn %0, %1" : "=&r"(output.val_) : "r"(input));
}
template <>
__device__ void assign_sm_lm(_shared_ptr_ float16& input, float& output) {
    asm("hfloat2float.rn %0, %1" : "=&r"(output) : "r"(input.val_));
}
template <>
__device__ void assign_sm_lm(_shared_ptr_ float& input, bfloat16& output) {
    float tmp_fp32 = input;
    uint32_t tmp = *(reinterpret_cast<uint32_t*>(&tmp_fp32));
    output.val_ = tmp >> 16;
}
template <>
__device__ void assign_sm_lm(_shared_ptr_ bfloat16& input, float& output) {
    uint32_t tmp = ((uint32_t)(input.val_)) << 16;
    output = *(reinterpret_cast<float*>(&tmp));
}

template <typename T>
static __device__ void gen_attention_mask(const int attention_mask_offset) {
    __shared_ptr__ T* attention_mask_ptr = (__shared_ptr__ T*)(attention_mask_offset);
    int base_size = 128 / sizeof(T);
    int row_per_core = base_size / core_num();
    float zero_tmp = 0.0f;
    float mask_tmp = negative_infinity<T>();
    for (int row = row_per_core * core_id(); row < row_per_core * core_id() + row_per_core; row++) {
        for (int col = 0; col < row; col++) {
            int index = row * base_size + col;
            assign_lm_sm(mask_tmp, attention_mask_ptr[index]);
        }
        for (int col = row; col < base_size; col++) {
            int index = row * base_size + col;
            assign_lm_sm(zero_tmp, attention_mask_ptr[index]);
        }
    }
    mfence();
    sync_all();
}

/**
 *  @brief    printf dropout data, dropout data requires matching with mha grad
 *  @param    [in] dropout_data_addr    : address for dropout data matrix
 *  @param    [in] cluster_idx          : which cluster to chose to printf dropout data
 *  @param    [in] row                  : row for random data matrix
 *  @param    [in] col                  : col for random data matrix
 *
 *  @return   T
 *
 *  @author   zhangjingyu<zhangjingyu06@baidu.com>
 *  @date     2023.06.10
 **/
template <typename T>
static __device__ void printf_unisram_data(typename ndarray_trait<UNISRAM_2D, T>::TV* dropout_data_addr,
        int cluster_idx,
        int row) {
    sdnn_xfence();
    if (cluster_id() == cluster_idx) {
        __shared_ptr__ T* debug_dropout_data = (_shared_ptr_ T*)(int)dropout_data_addr;
        printf("cluster_id: %d, row: %d\n", cluster_id(), row);
        int num_oneline = 128 / sizeof(T);
        for (int i = 0; i < row; i++) {
            printf("row=%d\n", i);
            for (int j = i * num_oneline; j < num_oneline * i + num_oneline; j++) {
                float tmp_float = 0.0f;
                assign_sm_lm(debug_dropout_data[j], tmp_float);
                printf("%f ", tmp_float);
            }
            printf("\n");
        }
    }
}

template <typename T>
static __device__ void printf_unisram_data(T* dropout_data_addr, int cluster_idx, int row) {
    sdnn_xfence();
    if (cluster_id() == cluster_idx) {
        __shared_ptr__ T* debug_dropout_data = (_shared_ptr_ T*)(int)dropout_data_addr;
        printf("cluster_id: %d, core_id: %d, addr: 0x%p, row: %d\n",
                cluster_id(),
                core_id(),
                (void*)dropout_data_addr,
                row);
        int num_oneline = 128 / sizeof(T);
        for (int i = 0; i < row; i++) {
            printf("row=%d\n", i);
            for (int j = i * num_oneline; j < num_oneline * i + num_oneline; j++) {
                float tmp_float = 0.0f;
                assign_sm_lm(debug_dropout_data[j], tmp_float);
                printf("%f ", tmp_float);
            }
            printf("\n");
        }
    }
}

template <typename T>
struct tmha_type_trait {};
template <>
struct tmha_type_trait<float> {
    typedef float vector_type[NBANKS_FP32];
    typedef float data_type;
};
template <>
struct tmha_type_trait<float16> {
    typedef float16 vector_type[NBANKS_FP16];
    typedef float16 data_type;
};

enum SYNC_MODE {
    CORE = 0,
    EVENT = 1,
};
/****************************************************************************************/

/************************************** EW SELECT ***************************************/
enum EW_SELECT_MODE {
    EW_SRC0_GE_SELECT_MIN = 8,
    EW_SRC0_LE_SELECT_MAX = 24,
    EW_SRC0_GE_SELECT_MIN_AND_LE_SELECT_MAX = 40,
    EW_SRC0_GE_SELECT_MIN_OR_LE_SELECT_MAX = 56,
    EW_SRC0_GE_COEFF2 = 72,
    EW_SRC0_LE_COEFF2 = 88,
    EW_SRC0_GE_SRC1 = 114,
    EW_SRC0_LE_SRC1 = 120,
};
/****************************************************************************************/

/**
 *  @brief    this func cal address of buffer[idx] in multi buffer situation
 *  @param    [in] idx                  : the buffer idx
 *  @param    [in] block_num            : total buffer num
 *  @param    [in] common_block_size    : the size of each buffer
 *  @param    [in] base                 : the base address of those buffers
 *  @param    [out] address             : the address of buffer[idx]
 *
 *  @return   T*
 *
 *  @author   lijinghai<lijinghai@baidu.com>
 *  @date     2023.05.31
 **/
template <typename T>
static __device__ T* sram_block_addr(int idx, int block_num, int common_block_size, int base = 0) {
    return (T*)(base + ((idx % block_num) * common_block_size));
}

/**
 *  @brief    this function generate dropout mask for each batch
 *  @param    [in] initial_seed         : initial seed value
 *  @param    [in] bid                  : each batch id
 *  @param    [out] mha_batch_seed      : dropout mask seed for each batch
 *
 *  @return   int64_t
 *
 *  @author   zhangjingyu<zhangjingyu06@baidu.com>
 *  @date     2023.06.10
 **/
static __device__ int64_t generate_mha_batch_seed(int64_t initial_seed, int bid) {
    int64_t mha_batch_seed = initial_seed + bid;
    return mha_batch_seed;
}

/**
 *  @brief    this function use dmao to generate 2D random data
 *  @param    [in] mm                   : row for random data matrix
 *  @param    [in] nn                   : col for random data matrix
 *  @param    [in] ldn                  : the leading dimension of col
 *  @param    [in] random_seed          : random seed
 *  @param    [in] max_val              : max_val for quantization
 *  @param    [out] dst                 : destination for random data matrix
 *
 *  @return   TO
 *
 *  @author   zhangjingyu<zhangjingyu06@baidu.com>
 *  @date     2023.06.10
 **/
template <typename TO, int lock_semantic = 0>
static __device__ void dmao_2d_random(typename ndarray_trait<UNISRAM_2D, TO>::TV* dst,
        int mm,
        int nn,
        int ldn,
        int64_t random_seed = 0,
        float max_val = 1.0f) {
#ifdef __XPU3__
    float header = dma_quant_scale<int16_t, TO>(max_val);
#else
    float header = dma_quant_scale<int8_t, TO>(max_val);
#endif
    int random_seed_low = random_seed;
    int random_seed_high = random_seed >> 32;
    scheduler_lock<lock_semantic>(DMAOUT);
#ifdef __XPU3__
    dma_cfg_datatype(dma_dst_type_trait<TO>::value, DMA_INT16, header);
    dma_cfg_random(random_seed_low, random_seed_high, RANDOM_ENABLE);
    dma_cfg_low_addr(dst, 0, nn * sizeof(int16_t));
#else
    dma_cfg_datatype(dma_dst_type_trait<TO>::value, DMA_INT8, header);
    dma_cfg_random(random_seed_low, random_seed_high, RANDOM_ENABLE);
    dma_cfg_low_addr(dst, 0, nn * sizeof(int8_t));
#endif
    dma_cfg_high_addr(0, 0);
    dma_cfg_direction(UNISRAM_2D, DMA_DUMMY);
    dma_cfg_2d(mm, ldn * sizeof(TO), 0);
    dma_run();
    scheduler_unlock<lock_semantic>(DMAOUT);
}

template <typename TO, int lock_semantic = 0>
static __device__ void dmao_2d_block_random(typename ndarray_trait<UNISRAM_2D, TO>::TV* dst,
        int mm,
        int nn,
        int ldn,
        int block_m,
        int block_n,
        int seqlen,
        int64_t random_seed = 0,
        float max_val = 1.0f) {
// max ramdom -32768, quant_scale 32767
#ifdef __XPU3__
    float header = dma_quant_scale<int16_t, TO>(127.0f / 128.0f);
#else
    float header = dma_quant_scale<int8_t, TO>(32767.0f / 32768.0f);
#endif
    // k block
    int large_block_m = roundup_div(mm, block_m);
    // q block
    int large_block_n = roundup_div(nn, block_n);
    //
    int ld_block_col = roundup_div(seqlen, block_m);
    constexpr int nbanks = unisram_2d_cfg<TO>::nbanks;

    scheduler_lock<lock_semantic>(DMAOUT);
    // 先列(k)，后行(q)
    for (int i = 0; i < large_block_n; i++) {
        int64_t col_seed_start = random_seed + i * ld_block_col;
        // todo: roundup to bank
        TO* cur_dst = (TO*)dst + i * roundup(mm, nbanks) * nbanks;
        for (int j = 0; j < large_block_m; j++) {
            // 原矩阵中, n是行: nn * mm
            int random_seed_low = col_seed_start;
            int random_seed_high = col_seed_start >> 32;
#ifdef __XPU3__
            dma_cfg_datatype(dma_dst_type_trait<TO>::value, DMA_INT16, header);
            dma_cfg_random(random_seed_low, random_seed_high, RANDOM_ENABLE);
            // dma_cfg_low_addr(dst, 0, nn * sizeof(int16_t));
            dma_cfg_low_addr(cur_dst + j * block_m * block_n, 0, block_n * sizeof(int16_t));
#else
            dma_cfg_datatype(dma_dst_type_trait<TO>::value, DMA_INT8, header);
            dma_cfg_random(random_seed_low, random_seed_high, RANDOM_ENABLE);
            // dma_cfg_low_addr(dst, 0, nn * sizeof(int16_t));
            dma_cfg_low_addr(cur_dst + j * block_m * block_n, 0, block_n * sizeof(int8_t));
#endif

            // printf("blcok seed: %d, dst: %ld\n\n", (int)col_seed_start, (int)(uint64_t)(cur_dst + j * block_m *
            // block_n) - (int)(uint64_t)(dst));
            dma_cfg_high_addr(0, 0);
            dma_cfg_direction(UNISRAM_2D, DMA_DUMMY);
            dma_cfg_2d(block_m, roundup(block_n, nbanks) * sizeof(TO), 0);
            dma_run();

            col_seed_start++;
        }
    }
    scheduler_unlock<lock_semantic>(DMAOUT);
}

/**
 *  @brief    this function use ew to dropout src1 data
 *  @param    [in] src0                 : source address for random data
 *  @param    [in] src0                 : source address for input data ready for dropout
 *  @param    [in] m                    : row for data
 *  @param    [in] n                    : col for data
 *  @param    [in] coeff0               : coeff0 scalar value
 *  @param    [in] coeff1               : coeff1 scalar value
 *  @param    [in] coeff2               : coeff2 scalar value
 *  @param    [in] select_min           : min value for selection range
 *  @param    [in] select_max           : max value for selection range
 *  @param    [out] dst                 : destination address for dropout data
 *
 *  @return   T
 *
 *  @author   zhangjingyu<zhangjingyu06@baidu.com>
 *  @date     2023.06.07
 **/
template <typename T, int lock_semantic = 0>
static inline __device__ void ew_dropout(typename ndarray_trait<UNISRAM_2D, T>::TV* dst,
        typename ndarray_trait<UNISRAM_2D, T>::TV* src0,
        typename ndarray_trait<UNISRAM_2D, T>::TV* src1,
        int m,
        int n,
        T coeff0,
        T coeff1,
        T coeff2,
        T select_min,
        T select_max) {
    scheduler_lock<lock_semantic>(EW);
    ew_cfg_datatype(ew_type_trait<T>::datatype_cfg);
    ew_cfg_act_type(EW_NOACT);
    ew_cfg_stream_size(m);
    ew_cfg_col_size(n);
    ew_cfg_select_range(select_min, select_max);
    ew_cfg_coeff_s(coeff0, coeff1, coeff2);
    // data0 来自 src1(qk_data)向量; data1 来自输入coeff0, 条件: src0 >= select_min
    ew_dsselect(dst, src0, src1, EW_SRC0_GE_SELECT_MIN);
    scheduler_unlock<lock_semantic>(EW);
}

/**
 *  @brief    this func cal address of batch[task_idx] inside unisram when load multi batch at the same time
 *  @param    [in] l1                   : the base address of l1d/l1w
 *  @param    [in] k                    : dimension to reduce
 *  @param    [in] n                    : dimension to keep
 *  @param    [in] id                   : batch index
 *  @param    [out] address             : address of batch[task_idx] inside l1d/l1w
 *
 *  @return   T*
 *
 *  @author   lijinghai<lijinghai@baidu.com>
 *  @date     2023.06.04
 **/
template <typename T>
static inline __device__ char* inner_l1dw(char* l1, int k, int n, int id) {
    int bytes = sizeof(T);
    if (xpu_std::is_same<T, int>::value) { // special config for int31,  int8 -> 1, int16 -> 2, int31 ->2, float -> 4
        bytes /= 2;
    }
    int block_size = roundup(k * bytes, 64) * roundup16(n);
    if (xpu_std::is_same<T, int>::value) { // special config for float->int31
        block_size *= 2;
    }
    return l1 + id * block_size;
}

/**
 *  @brief    this func transpose mask matrix of attention from unisram1d to another unisram2d.
 *            for example, max_qseqlen(or 1 if blx == 0, it means reduced) * max_kseqlen -----> [max_kseqlen,
 *maxqseqlen]
 *  @param    [in] src_addr             : source unisram1d address
 *  @param    [in] dst_addr             : dst unisram2d address
 *  @param    [in] max_seqlen           : max seqlen of mask. also rows of data in unisram
 *  @param    [in] nbanks               : cols of data in unisram
 *  @param    [in] blkx                 : num of ele between two row on UNISRAM_1D
 *  @param    [in] nbanks               : banks of unisram2d. 32 for float, 64 for float16
 *
 *  @return   void
 *
 *  @author   lijinghai<lijinghai@baidu.com>
 *  @date     2023.06.21
 **/
template <int lock_semantic = 0>
static __device__ void ds_shuffle_mask(float* src_addr,
        typename ndarray_trait<UNISRAM_2D, float>::TV* dst_addr,
        int max_seqlen,
        int blkx = 0,
        int nbanks = 32,
        bool row2col = true) {
    SDNN_DEVICE dev = SDNN_DEVICE::DS;
    constexpr int datatype_cfg = ds_type_trait<float>::datatype_cfg;
    scheduler_lock<lock_semantic>(dev);
    ds_shuffle_cfg_datatype(datatype_cfg);
    ds_shuffle_cfg_blkx(blkx);
    ds_shuffle_cfg_bank_num(nbanks);
    ds_cfg_dst_addr_stride(max_seqlen);
    if (row2col) {
        intrinstic_ds_shuffle_batch(dst_addr, src_addr, max_seqlen, DS_UNISRAM_2D);
    } else {
        intrinstic_ds_shuffle_coa(max_seqlen, dst_addr, src_addr, DS_UNISRAM_2D);
    }
    scheduler_unlock<lock_semantic>(dev);
}

/**
 *  @brief    this func transpose matrix (from count_start to count_end) to L1D/W or UNISRAM
 *            [count_start : count_end, col]   ------>  [col, count_start : count_end]
 *  @param    [in] uni_addr             : address we ds data from
 *  @param    [in] l1                       : dst address
 *  @param    [in] count_start              : start row
 *  @param    [in] count_end                : end row
 *  @param    [in] dim                      : col
 *  @param    [in] blkx                     : num of ele between two row on UNISRAM_1D
 *  @param    [in] dst_addr_stride          : the element between two continuous block on L1D/W
 *
 *  @return   void
 *
 *  @author   lijinghai<lijinghai@baidu.com>
 *  @date     2023.05.16
 **/
template <SDNN_SRAM DST, typename T, int lock_semantic = 0>
static __device__ void ds_shuffle_2d(typename ndarray_trait<UNISRAM_1D, T>::TV* uni_addr,
        typename ndarray_trait<DST, T>::TV* l1,
        int count_start,
        int count_end,
        int dim,
        int blkx,
        int dst_addr_stride = -1) {
    SDNN_DEVICE dev = SDNN_DEVICE::DS;
    constexpr int datatype_cfg = ds_type_trait<T>::datatype_cfg;
    constexpr int pos_cfg = ds_sram_trait<DST>::pos_cfg;
    dst_addr_stride = (dst_addr_stride = -1 ? dim : dst_addr_stride);
    int count = count_end - count_start;
    scheduler_lock<lock_semantic>(dev);
    ds_shuffle_cfg_datatype(datatype_cfg);
    ds_shuffle_cfg_blkx(blkx);
    ds_shuffle_cfg_bank_num(count);
    // using TL1 = typename ds_type_trait<DST, T>::TDST;
    using TL1 = typename ndarray_trait<DST, T>::TV;
    if (pos_cfg == DS_L1D || pos_cfg == DS_L1W) {
#if defined(__XPU3__)
        if (xpu_std::is_same<T, int>::value) { // special config for float->int31
            dst_addr_stride = roundup(dst_addr_stride, l1dw_cfg<int16_t>::bank_width_cnt);
            int dst_offset = rounddown(count_start, 16) * dst_addr_stride * sizeof(int16_t) * 2;
            TL1* l1_tmp = (TL1*)(((char*)l1) + dst_offset +
                    (count_start -
                            rounddown(count_start,
                                    16)) *
                            sizeof(int16_t)); // 64 = 64B of l1 per bank
            int src_offset = roundup(count * blkx * sizeof(int16_t), DMA_I31_ALIGN) / sizeof(int);
            ds_cfg_dst_addr_stride(dst_addr_stride * 2);
            intrinstic_ds_shuffle_batch(l1_tmp, uni_addr, dim, pos_cfg);
            intrinstic_ds_shuffle_batch(&((v16i16*)l1_tmp)[dst_addr_stride], &uni_addr[src_offset], dim, pos_cfg);
        } else {
#endif
            dst_addr_stride = roundup(dst_addr_stride, l1dw_cfg<T>::bank_width_cnt);
            int offset = rounddown(count_start, 16) * dst_addr_stride * sizeof(T);
            TL1* l1_tmp = (TL1*)(((char*)l1) + offset +
                    (count_start -
                            rounddown(count_start,
                                    16)) *
                            sizeof(T)); // 64 = 64B of l1 per bank
            ds_cfg_dst_addr_stride(dst_addr_stride);
            intrinstic_ds_shuffle_batch(l1_tmp, uni_addr, dim, pos_cfg);
#if defined(__XPU3__)
        }
#endif
    }
    if (pos_cfg == DS_UNISRAM_2D) {
        ds_cfg_dst_addr_stride(dst_addr_stride);
        int offset = rounddown(count_start, unisram_2d_cfg<T>::nbanks) * dst_addr_stride * sizeof(T);
        TL1* l1_tmp = (TL1*)(((char*)l1) + offset +
                (count_start -
                        rounddown(count_start,
                                unisram_2d_cfg<T>::nbanks)) *
                        sizeof(T)); // 64 = 64B of l1 per bank
        intrinstic_ds_shuffle_batch(l1_tmp, uni_addr, dim, pos_cfg);
    }
    scheduler_unlock<lock_semantic>(dev);
}

/**
 *  @brief    this func copy matrix (from dim_start to dim_end) to L1D/W or UNISRAM
 *            [dim_start : dim_end, col]   ------>  [dim_start : dim_end, col]
 *  @param    [in] uni_addr             : address we ds data from
 *  @param    [in] l1                       : dst address
 *  @param    [in] dim_start                : row start
 *  @param    [in] dim_end                  : row end
 *  @param    [in] count                    : col
 *  @param    [in] nn                       : num of ele between two row on UNISRAM_1D
 *  @param    [in] dst_addr_stride          : the element between two continuous block on L1D/W
 *
 *  @return   void
 *
 *  @author   lijinghai<lijinghai@baidu.com>
 *  @date     2023.05.31
 **/
template <SDNN_SRAM DST, typename T, int lock_semantic = 0>
static __device__ void ds_shuffle_coa_func(T* uni_addr,
        typename ndarray_trait<DST, T>::TV* l1,
        int dim_start,
        int dim_end,
        int count,
        int nn,
        int dst_addr_stride) {
    SDNN_DEVICE dev = SDNN_DEVICE::DS;
    constexpr int datatype_cfg = ds_type_trait<T>::datatype_cfg;
    constexpr int pos_cfg = ds_sram_trait<DST>::pos_cfg;
    scheduler_lock<lock_semantic>(dev);
    ds_shuffle_cfg_datatype(datatype_cfg);
    ds_shuffle_cfg_blkx(nn);
    ds_shuffle_cfg_bank_num(count);
    int dim = dim_end - dim_start;
    dst_addr_stride = dst_addr_stride == -1 ? (dim) : dst_addr_stride;
    using LT1 = typename ndarray_trait<DST, T>::TV;
    if (pos_cfg == DS_L1D || pos_cfg == DS_L1W) {
#if defined(__XPU3__)
        if (xpu_std::is_same<T, int>::value) { // special config for float->int31
            l1 = (LT1*)(&((v16i16*)l1)[dim_start]);
            int src_offset = roundup64(nn * dim * sizeof(int16_t)) / sizeof(int);
            ds_cfg_dst_addr_stride(roundup32(dst_addr_stride) * 2);
            intrinstic_ds_shuffle_coa(dim, l1, uni_addr, pos_cfg);
            intrinstic_ds_shuffle_coa(dim, &((v16i16*)l1)[roundup32(dst_addr_stride)], &uni_addr[src_offset], pos_cfg);
        } else {
#endif
            l1 = &l1[dim_start];
            ds_cfg_dst_addr_stride(roundup(dst_addr_stride, 64 / sizeof(T)));
            intrinstic_ds_shuffle_coa(dim, l1, uni_addr, pos_cfg);
#if defined(__XPU3__)
        }
#endif
    }
    if (pos_cfg == DS_UNISRAM_2D) {
        ds_cfg_dst_addr_stride(dst_addr_stride);
        l1 = &l1[dim_start];
        intrinstic_ds_shuffle_coa(dim, l1, uni_addr, pos_cfg);
    }
    scheduler_unlock<lock_semantic>(dev);
}

/**
 *  @brief    this load row * col matrix with ld from x_ptr to L2DW, the final dest is L1DW.
 *            we use unisram as buffer, when data is larger than unisram size, we reload it
 *            based on event
 *  @param    [in] x_ptr                : address we load data from
 *  @param    [in] row                  : rows we load
 *  @param    [in] col                  : cols we load
 *  @param    [in] ld                   : leading dimention of matrix we need to load
 *  @param    [in] max_val              : max value of data, needed when doing quant
 *  @param    [in] uni_idx          : the index to cal unisram address
 *  @param    [in] uni_buf_size        : the buffer size of each unisram buffer
 *  @param    [in] block_count          : the total block of unisram
 *  @param    [in] base                 : the base address of unisram
 *  @param    [in] WAIT_EVENT           : event to wait before dma working
 *  @param    [in] SIGNAL_EVENT         : event to signal after dma is done
 *
 *  @return   void
 *
 *  @author   lijinghai<lijinghai@baidu.com>
 *  @date     2023.05.31
 **/
template <typename TI, typename TO, int lock_semantic = 0>
static __device__ void dmai2d_to_L1DW_with_ld(const _global_ptr_ TI* x_ptr,
        int row_start,
        int row_end,
        int col,
        int ld,
        float max_val,
        int& uni_idx,
        int uni_buf_size,
        int block_count,
        int base,
        int WAIT_EVENT,
        int SIGNAL_EVENT) {

    using L2IN_T = typename ndarray_trait<UNISRAM_1D, TO>::TV;
    int rows_per_loop = uni_buf_size / roundup128(col * sizeof(TO));

    int rows_per_loop_rd16 = rounddown16(rows_per_loop);
    rows_per_loop = rows_per_loop_rd16 < 16 ? rows_per_loop : rows_per_loop_rd16;
    for (int row_start_local = row_start; row_start_local < row_end; row_start_local += rows_per_loop) {
        int cur_loads = min(rows_per_loop, row_end - row_start_local);
        int uni_addr = base + (uni_idx % block_count) * uni_buf_size;
        if (cur_loads > 0) {
            sdnn_xwait_event(WAIT_EVENT);
            dma_in_driver<TI, TO>::run(x_ptr + row_start_local * ld, ld, uni_addr, col, cur_loads, col, max_val);
            // {
            //     using T_PRINTF = float;
            //     T_PRINTF * _addr = sram_block_addr<T_PRINTF>(uni_idx, block_count, uni_buf_size, base);
            //     printf_unisram_data<T_PRINTF>(_addr, 0, 85);
            // }

            // dmai_2d<TI, TO, lock_semantic>(
            //         x_ptr, uni_addr, row_start_local, row_start_local + cur_loads, 0, col, ld, max_val);
            sdnn_xsignal_event(SIGNAL_EVENT);
            uni_idx++;
        }
    }
}

template <typename T, int lock_semantic = 0>
static __device__ void ew_scale(int row,
        int col,
        float alpha,
        int& uni_idx,
        int uni_buf_size,
        int block_count,
        int base,
        int WAIT_EVENT,
        int SIGNAL_EVENT) {
    using L2IN_T = typename ndarray_trait<UNISRAM_2D, T>::TV;
    // int rows_per_loop = rounddown16(uni_buf_size / roundup128(col * sizeof(T)));
    int rows_per_loop = uni_buf_size / roundup128(col * sizeof(T));
    int rows_per_loop_rd16 = rounddown16(rows_per_loop);
    rows_per_loop = rows_per_loop_rd16 < 16 ? rows_per_loop : rows_per_loop_rd16;
    for (int row_start = 0; row_start < row; row_start += rows_per_loop) {
        int cur_loads = min(rows_per_loop, row - row_start);
        L2IN_T* uni_addr = sram_block_addr<L2IN_T>(uni_idx, block_count, uni_buf_size, base);
        if (cur_loads > 0) {
            sdnn_xwait_event(WAIT_EVENT);
            ew_scale<T, lock_semantic>(
                    uni_addr, uni_addr, cur_loads * roundup_div(col * sizeof(T), 128), 128 / sizeof(T), (T)alpha);
            sdnn_xsignal_event(SIGNAL_EVENT);
            uni_idx++;
        }
    }
}

/**
 *  @brief    this load row * col matrix with ld from x_ptr to L2DW, the final dest is UNISRAM.
 *            we use unisram as buffer, when data is larger than unisram size, we reload it
 *            based on event
 *  @param    [in] x_ptr                : address we load data from
 *  @param    [in] row                  : rows we load
 *  @param    [in] col                  : cols we load
 *  @param    [in] ld                   : leading dimention of matrix we need to load
 *  @param    [in] max_val              : max value of data, needed when doing quant
 *  @param    [in] uni_idx          : the index to cal unisram address
 *  @param    [in] uni_buf_size        : the buffer size of each unisram buffer
 *  @param    [in] block_count          : the total block of unisram
 *  @param    [in] base                 : the base address of unisram
 *  @param    [in] WAIT_EVENT           : event to wait before dma working
 *  @param    [in] SIGNAL_EVENT         : event to signal after dma is done
 *
 *  @return   void
 *
 *  @author   lijinghai<lijinghai@baidu.com>
 *  @date     2023.05.31
 **/
template <typename TZ, int lock_semantic = 0>
static __device__ void dmai2d_to_UNISRAM_with_ld(_global_ptr_ const TZ* z_ptr,
        int& uni_idx,
        int q_start,
        int q_end,
        int max_seqlen,
        bool is_reduce,
        int ldz,
        int uni_buf_size,
        int block_count,
        int base,
        int WAIT_EVENT,
        int SIGNAL_EVENT) {
    ldz = (ldz == -1 ? max_seqlen : ldz);
    if (is_reduce) { // then q_end - q_start == 1
        float* uni_addr = sram_block_addr<float>(uni_idx, block_count, uni_buf_size, base);
        sdnn_xwait_event(WAIT_EVENT);
        _global_ptr_ const TZ* cur_z_ptr = is_reduce ? (z_ptr) : (z_ptr + q_start * ldz);
        dmai_2d<TZ, float, lock_semantic>(cur_z_ptr, uni_addr, 0, 1, 0, max_seqlen, ldz);
        sdnn_xsignal_event(SIGNAL_EVENT);
        uni_idx++;
    } else {
        int row = q_end - q_start;
        int col = max_seqlen;
        int rows_per_loop = rounddown2(uni_buf_size / roundup128(col * sizeof(float)));
        for (int row_start = 0; row_start < row; row_start += rows_per_loop) {
            int cur_loads = min(rows_per_loop, row - row_start);
            int cur_end = row_start + cur_loads;
            float* uni_addr = sram_block_addr<float>(uni_idx, block_count, uni_buf_size, base);
            if (cur_loads > 0) {
                sdnn_xwait_event(WAIT_EVENT);
                _global_ptr_ const TZ* cur_z_ptr = is_reduce ? (z_ptr) : (z_ptr + (q_start + row_start) * ldz);
                dmai_2d<TZ, float, lock_semantic>(cur_z_ptr, uni_addr, 0, cur_loads, 0, max_seqlen, ldz);
                sdnn_xsignal_event(SIGNAL_EVENT);
                uni_idx++;
            }
        }
    }
}

/**
 *  @brief    this load multi heads Q/K/V/QK matrix with ld from x_ptr to L2DW, the final dest is L1D/W.
 *            we use unisram as buffer, when data is larger than unisram size, we reload it
 *            no sync code inside this func
 *            make suce all heads can be stored on l2dw_block, because no loop inside this func
 *  @param    [in] x_ptr                : address we load data from
 *  @param    [in] heads                : heads we load
 *  @param    [in] seqlen               : cols we load
 *  @param    [in] ld                   : leading dimention of matrix we need to load
 *  @param    [in] max_val              : max value of data, needed when doing quant
 *  @param    [in] uni_idx          : the index to cal unisram address
 *  @param    [in] uni_buf_size        : the buffer size of each unisram buffer
 *  @param    [in] uni_buf_num  : the total block of unisram
 *  @param    [in] uni_base         : the base address of unisram
 *
 *  @return   void
 *
 *  @author   lijinghai<lijinghai@baidu.com>
 *  @date     2023.05.31
 **/
template <typename TI, typename TO, int lock_semantic = 0>
static __device__ inline void dmai2d_multiheads(const _global_ptr_ TI* x_ptr,
        int heads,
        int seqlen,
        int head_dim,
        int ld,
        float max_val,
        int& uni_idx,
        int uni_buf_size,
        int uni_buf_num,
        int uni_base) {
    TO* uni_addr = sram_block_addr<TO>(uni_idx, uni_buf_num, uni_buf_size, uni_base);
    if (heads > 0) {
        dmai_2d<TI, TO, lock_semantic>(x_ptr, uni_addr, 0, seqlen, 0, head_dim * heads, ld, max_val);
    }
    uni_idx++;
}

/**
 *  @brief    this function ds the matrix from L1E to l1dw in multiple times,
 *            each time ds coa 32 bank float data.
 *            row * row   ------>  col * row, in another world, we transpose it
 *            we use unisram as buffer, when data is larger than unisram size, we re_ds it.
 *            based on event, only wait dmai inside this func, please wait mac or ew outside this func
 *  @param    [in] row                  : rows of matrix
 *  @param    [in] col                  : cols of matrix
 *  @param    [in] uni_idx          : the index to cal unisram address
 *  @param    [in] l1dw_idx             : the index to cal L1D/L1W address
 *  @param    [in] uni_buf_size        : the buffer size of each unisram buffer
 *  @param    [in] uni_buf_num  : the total block of unisram
 *  @param    [in] uni_base         : the base add ress of unisram
 *  @param    [in] l1dw_block           : the buffer size of each L1D/L1W buffer
 *  @param    [in] l1dw_block_count     : the total block of L1D/L1W
 *  @param    [in] l1dw_base            : the base address of l1dw
 *  @param    [in] WAIT_EVENT           : event to wait before ds working
 *  @param    [in] SIGNAL_EVENT         : event to signal after ds is done
 *
 *  @return   void
 *
 *  @author   lijinghai<lijinghai@baidu.com>
 *  @date     2023.05.31
 **/
template <SDNN_SRAM DST, typename T, int lock_semantic = 0>
static __device__ void ds_shuffle_coa_loop(int src_uniaddr, typename ndarray_trait<DST, T>::TV* l1d, int m, int n) {
    int unisram_bank_num = unisram_2d_cfg<T>::nbanks;
    int l1_bank_num = l1dw_cfg<T>::nbanks;
    SDNN_DEVICE dev = SDNN_DEVICE::DS;
    constexpr int datatype_cfg = ds_type_trait<T>::datatype_cfg;
    constexpr int pos_cfg = ds_sram_trait<DST>::pos_cfg;
    scheduler_lock<lock_semantic>(dev);
    ds_shuffle_cfg_datatype(datatype_cfg);
    ds_shuffle_cfg_blkx(unisram_bank_num);
    ds_shuffle_cfg_bank_num(unisram_bank_num);
    const int loop = roundup_div(n, unisram_bank_num);
    const int dst_stride = roundup(m, 64 / sizeof(T));
    // only for fp 32
    for (int i = 0; i < loop; i++) {
        int mod = n % unisram_bank_num;
        if (i == loop - 1 && mod > 0) {
            ds_shuffle_cfg_bank_num(mod);
        }
        ds_cfg_dst_addr_stride(dst_stride);
        intrinstic_ds_shuffle_coa(m,
                &l1d[i * unisram_bank_num / l1_bank_num * dst_stride],
                ((T*)src_uniaddr) + i * m * unisram_bank_num,
                pos_cfg);
    }
    scheduler_unlock<lock_semantic>(dev);
}

/**
 *  @brief    this ds row * col matrix with ld from address indicated by l2dw_idx to L1DW
 *            row * col   ------>  col * row,
 *            we use unisram as buffer, when data is larger than unisram size, we re_ds it.
 *            based on event, only wait dmai inside this func, please wait mac or ew outside this func
 *            pay attnention, default target is L1D
 *  @param    [in] row                  : rows of matrix
 *  @param    [in] col                  : cols of matrix
 *  @param    [in] uni_idx          : the index to cal unisram address
 *  @param    [in] l1dw_idx             : the index to cal L1D/L1W address
 *  @param    [in] uni_buf_size        : the buffer size of each unisram buffer
 *  @param    [in] uni_buf_num  : the total block of unisram
 *  @param    [in] uni_base         : the base add ress of unisram
 *  @param    [in] l1dw_block           : the buffer size of each L1D/L1W buffer
 *  @param    [in] l1dw_block_count     : the total block of L1D/L1W
 *  @param    [in] l1dw_base            : the base address of l1dw
 *  @param    [in] WAIT_EVENT           : event to wait before ds working
 *  @param    [in] SIGNAL_EVENT         : event to signal after ds is done
 *
 *  @return   void
 *
 *  @author   zhangjingyu06<zhangjingyu06@baidu.com>
 *  @date     2023.06.10
 **/
template <SDNN_SRAM DST, typename TI, typename T, int lock_semantic = 0>
static __device__ void ds_row_2_col_to_L1DW(int total_row,
        int row_start,
        int row_end,
        int col,
        int& uni_idx,
        int& l1dw_idx,
        int uni_buf_size,
        int uni_buf_num,
        int uni_base,
        int l1dw_block,
        int l1dw_block_count,
        int l1dw_base,
        int WAIT_EVENT,
        int SIGNAL_EVENT) {
    int l1dw_addr = l1dw_base + ((l1dw_idx % l1dw_block_count) * l1dw_block);
    int rows_per_loop = uni_buf_size / roundup128(col * sizeof(T));
    int rows_per_loop_rd16 = rounddown16(rows_per_loop);
    rows_per_loop = rows_per_loop_rd16 < 16 ? rows_per_loop : rows_per_loop_rd16;
    for (int row_start_local = row_start; row_start_local < row_end; row_start_local += rows_per_loop) {
        int cur_loads = min(rows_per_loop, row_end - row_start_local);
        int cur_end = row_start_local + cur_loads;
        int uni_addr = uni_base + ((uni_idx % uni_buf_num) * uni_buf_size);
        if (cur_loads > 0) {
            sdnn_xwait_event(WAIT_EVENT);
            // {
            //     using T_PRINTF = float;
            //     T_PRINTF * _addr = sram_block_addr<T_PRINTF>(uni_idx, uni_buf_num, uni_buf_size, uni_base);
            //     printf_unisram_data<T_PRINTF>((T_PRINTF *)uni_addr, 0, 32);
            // }
            if (xpu_std::is_same<TI, bfloat16>::value) {
                ds_driver<T, false, UNISRAM_2D, DST>::run(
                        row_end - row_start, col, uni_addr, col, total_row, col, row_start, 0, l1dw_addr);
            } else {
                ds_driver<T, false, UNISRAM_1D, DST>::run(
                        row_end - row_start, col, uni_addr, col, total_row, col, row_start, 0, l1dw_addr);
            }

            // ds_shuffle_2d<DST, T, lock_semantic>(uni_addr, l1dw_addr, row_start_local, cur_end, col, col);

            // {
            //     printf("ds l1dw_addr=%p\n", (void*)l1dw_addr);
            //     using T_PRINTF = float;
            //     print_sdnn_2d<DST, float>((void*)(l1dw_addr), total_row, col, 1);
            // }
            sdnn_xsignal_event(SIGNAL_EVENT);
            uni_idx++;
        }
    }
}
/**
 *  @brief    this ds row * col matrix with ld from address indicated by l2dw_idx to L1DW
 *            row * col   ------>  row * col
 *            we use unisram as buffer, when data is larger than unisram size, we re_ds it.
 *            based on event, only wait dmai inside this func, please wait mac or ew outside this func
 *            pay attnention, default target is L1D
 *  @param    [in] row                  : rows of matrix
 *  @param    [in] col                  : cols of matrix
 *  @param    [in] uni_idx          : the index to cal unisram address
 *  @param    [in] l1dw_idx             : the index to cal L1D/L1W address
 *  @param    [in] uni_buf_size        : the buffer size of each unisram buffer
 *  @param    [in] uni_buf_num  : the total block of unisram
 *  @param    [in] uni_base         : the base add ress of unisram
 *  @param    [in] l1dw_block           : the buffer size of each L1D/L1W buffer
 *  @param    [in] l1dw_block_count     : the total block of L1D/L1W
 *  @param    [in] l1dw_base            : the base address of l1dw
 *  @param    [in] WAIT_EVENT           : event to wait before ds working
 *  @param    [in] SIGNAL_EVENT         : event to signal after ds is done
 *
 *  @return   void
 *
 *  @author   lijinghai<lijinghai@baidu.com>
 *  @date     2023.05.31
 **/
template <SDNN_SRAM DST, typename TI, typename T, int lock_semantic = 0>
static __device__ void ds_row_2_row_to_L1DW(int total_row,
        int row_start,
        int row_end,
        int col,
        int& uni_idx,
        int& l1dw_idx,
        int uni_buf_size,
        int uni_buf_num,
        int uni_base,
        int l1dw_block,
        int l1dw_block_count,
        int l1dw_base,
        int WAIT_EVENT,
        int SIGNAL_EVENT) {
    typedef T TL1[16];
    int l1dw_addr = l1dw_base + ((l1dw_idx % l1dw_block_count) * l1dw_block);
    int rows_per_loop = uni_buf_size / roundup128(col * sizeof(T));
    int rows_per_loop_rd16 = rounddown16(rows_per_loop);
    rows_per_loop = rows_per_loop_rd16 < 16 ? rows_per_loop : rows_per_loop_rd16;
    for (int row_start_local = row_start; row_start_local < row_end; row_start_local += rows_per_loop) {
        int cur_loads = min(rows_per_loop, row_end - row_start_local);
        int cur_end = row_start_local + cur_loads;
        int uni_addr = uni_base + ((uni_idx % uni_buf_num) * uni_buf_size);
        if (cur_loads > 0) {
            sdnn_xwait_event(WAIT_EVENT);
            // ds_shuffle_coa_func<DST, T, lock_semantic>(uni_addr, l1dw_addr, row_start_local, cur_end, col, col,
            // total_row);

            if (xpu_std::is_same<TI, bfloat16>::value) {
                ds_driver<T, true, UNISRAM_2D, DST>::run(
                        row_end - row_start, col, uni_addr, col, total_row, col, row_start, 0, l1dw_addr);
            } else {
                ds_driver<T, true, UNISRAM_1D, DST>::run(
                        row_end - row_start, col, uni_addr, col, total_row, col, row_start, 0, l1dw_addr);
            }
            sdnn_xsignal_event(SIGNAL_EVENT);
            uni_idx++;
        }
    }
}

/**
 *  @brief    this ds row * col matrix with ld from address indicated by l2dw_idx to UNISRAM
 *            row * col   ------>  row * col
 *            we use unisram as buffer, when data is larger than unisram size, we re_ds it.
 *            based on event, only wait dmai inside this func, please wait mac or ew outside this func
 *  @param    [in] row                      : rows of matrix
 *  @param    [in] col                      : cols of matrix
 *  @param    [in] is_reduce                : whether dimention of row is reduced, if reduced, it means ds will do
 *broadcast
 *  @param    [in] src_idx                  : the index to cal src_unisram address
 *  @param    [in] dst_idx                  : the index to cal dst_unisram address
 *  @param    [in] src_unisram_block        : the buffer size of each src_unisram buffer
 *  @param    [in] src_unisram_block_count  : the total block of src_unisram
 *  @param    [in] src_unisram_base         : the base address of src_unisram
 *  @param    [in] dst_unisram_block        : the buffer size of each dst_unisram
 *  @param    [in] dst_unisram_block_count  : the total block of dst_unisram
 *  @param    [in] dst_unisram_base         : the base address of dst_unisram
 *  @param    [in] WAIT_EVENT               : event to wait before ds working
 *  @param    [in] SIGNAL_EVENT             : event to signal after ds is done
 *
 *  @return   void
 *
 *  @author   lijinghai<lijinghai@baidu.com>
 *  @date     2023.06.21
 **/
template <typename T, int lock_semantic = 0>
static __device__ void ds_row_2_row_to_UNISRAM(int& src_idx,
        int& dst_idx,
        int row,
        int col,
        bool is_reduce,
        int src_unisram_block,
        int src_unisram_block_count,
        int src_unisram_base,
        int dst_unisram_block,
        int dst_unisram_block_count,
        int dst_unisram_base,
        int WAIT_EVENT,
        int SIGNAL_EVENT) {
    using VTMASK = typename tmha_type_trait<float>::vector_type;
    if (is_reduce) {
        float* src_addr = sram_block_addr<float>(src_idx, src_unisram_block_count, src_unisram_block, src_unisram_base);
        VTMASK* dst_addr =
                sram_block_addr<VTMASK>(dst_idx, dst_unisram_block_count, dst_unisram_block, dst_unisram_base);
        sdnn_xwait_event(WAIT_EVENT);
        if (row > 0 && col > 0) {
            ds_shuffle_mask<lock_semantic>(src_addr, dst_addr, row, 0, col, false);
        }
        sdnn_xsignal_event(SIGNAL_EVENT);
        src_idx++;
        dst_idx++;
    } else {
        int rows_per_loop = rounddown2(src_unisram_block / roundup128(col * sizeof(float)));
        VTMASK* dst_addr =
                sram_block_addr<VTMASK>(dst_idx, dst_unisram_block_count, dst_unisram_block, dst_unisram_base);
        for (int row_start = 0; row_start < row; row_start += rows_per_loop) {
            int cur_loads = min(rows_per_loop, row - row_start);
            int cur_end = row_start + cur_loads;
            int blkx = col;
            float* src_addr =
                    sram_block_addr<float>(src_idx, src_unisram_block_count, src_unisram_block, src_unisram_base);
            sdnn_xwait_event(WAIT_EVENT);
            if (cur_loads > 0 && col > 0) {
                ds_shuffle_coa_func<UNISRAM_2D, T, lock_semantic>(
                        src_addr, dst_addr, row_start, cur_end, col, col, row);
            }
            sdnn_xsignal_event(SIGNAL_EVENT);
            src_idx++;
        }
        dst_idx++;
    }
}

// 详见 https://ku.baidu-int.com/knowledge/HFVrC7hq1Q/BeQck0ZK7s/rzl8IRqH37/pG8KBcfZYK4iGa
template <typename T, int lock_semantic = 0>
static __device__ void ds_row_2_col_to_UNISRAM(int& src_idx,
        int& dst_idx,
        int row,
        int col,
        bool is_reduce,
        int src_unisram_block,
        int src_unisram_block_count,
        int src_unisram_base,
        int dst_unisram_block,
        int dst_unisram_block_count,
        int dst_unisram_base,
        int WAIT_EVENT,
        int SIGNAL_EVENT) {
    using TV = typename ndarray_trait<UNISRAM_1D, T>::TV;
    constexpr int nbanks = unisram_2d_cfg<T>::nbanks;
    int rows_per_loop = src_unisram_block / roundup128(col * sizeof(T));
    int rows_per_loop_rd16 = rounddown16(rows_per_loop);
    rows_per_loop = rows_per_loop_rd16 < 16 ? rows_per_loop : rows_per_loop_rd16;
    TV* dst_addr = sram_block_addr<TV>(dst_idx, dst_unisram_block_count, dst_unisram_block, dst_unisram_base);
    // printf("\n==> src_unisram_block: %d, row: %d, rows_per_loop: %d\n", src_unisram_block, row, rows_per_loop);
    for (int row_start = 0; row_start < row; row_start += rows_per_loop) {
        int cur_loads = min(rows_per_loop, row - row_start);
        T* src_addr = sram_block_addr<T>(src_idx, src_unisram_block_count, src_unisram_block, src_unisram_base);
        sdnn_xwait_event(WAIT_EVENT);
        if (cur_loads > 0 && col > 0) {
            for (int i = 0; i < cur_loads; i += nbanks) {
                int inner_rows_per_loop = min(nbanks, cur_loads - i);
                int src_offset = i * col;
                int dst_offset = rounddown(row_start + i, nbanks) * col + (row_start + i) % nbanks;
                scheduler_lock<lock_semantic>(DS);
                // bank_num, dst_addr_stride, blkx)
                ds_shuffle_config<UNISRAM_1D, T, NO_LOCK>(col, nbanks, col);
                // src, dst, len, dst_addr_stride, blkx, src_offset = -1
                ds_shuffle_coa_run<UNISRAM_1D, T, NO_LOCK>(
                        src_addr + src_offset, dst_addr + dst_offset, inner_rows_per_loop, 0, col);
                scheduler_unlock<lock_semantic>(DS);
            }
        }
        sdnn_xsignal_event(SIGNAL_EVENT);
        src_idx++;
    }
    // dst_idx++;
}

/**
 *  @brief    do mac with 32 bank unisram_stride in mm_cfg_stride_fp32
 *  @param    [in] l1d                      : source address of matrix we deal with
 *  @param    [in] l1w                      : tmp address used during softmax, to store max/sum of each col
 *  @param    [in] us                       : dst address of matrix we deal with
 *  @param    [in] m                        : rows of matrix
 *  @param    [in] n                        : cols of matrix
 *  @param    [in] k                        : pack id of table in ew lut, indicates how we process loaded table
 *
 *  @return   void
 *
 *  @author   lijinghai<lijinghai@baidu.com>
 *  @date     2023.05.31
 **/
template <typename TI, typename TO, int lock_semantic = 0>
static __device__ void mac_mm_impl_direct(typename ndarray_trait<L1D, TI>::TV* l1d,
        typename ndarray_trait<L1W, TI>::TV* l1w,
        typename ndarray_trait<UNISRAM_2D, TO>::TV* us,
        int m,
        int n,
        int k,
        int total_k) {
    constexpr int out_type_cfg = mac_out_type_trait<TO>::datatype_cfg;
    constexpr int in_type_cfg = mac_in_type_trait<TI>::datatype_cfg;
    int roundup_k = roundup(total_k, 64 / sizeof(TI));
    int n_div64 = div64(n);
    int n_mod64 = mod64(n);
    int unisram_stride = roundup_div(n * sizeof(TO), 128);
    scheduler_lock<lock_semantic>(MAC);
    // mm_cfg_stride_fp32(unisram_stride, 1);
    mm_cfg_l1w_stride_fp32(roundup_div(total_k * sizeof(TI), 64), unisram_stride, 1);
    mm_cfg_basic(k, m, 64);
    int dst_size = sizeof(TO) / 2;
    for (int i = 0; i < n_div64; ++i) {
        _mm(&us[i * dst_size], l1d, &l1w[i * roundup_k * 4], in_type_cfg | out_type_cfg);

        // scheduler_unlock<lock_semantic>(MAC);
        // sdnn_xfence();
        // print_sdnn_2d<L1W, TI>((void*)(&l1w[i * roundup_k * 4]), 85, 64/2, 1);
        // print_sdnn_2d<L1D, TI>((void*)(l1d), 85, m / 2, 1);
        // scheduler_lock<lock_semantic>(MAC);

        // printf_unisram_data<TO>((TO*)(&us[i * dst_size]), 0, 6);
    }
    if (n_mod64 > 0) {
        mm_cfg_basic(k, m, n_mod64);
        _mm(&us[n_div64 * dst_size], l1d, &l1w[n_div64 * roundup_k * 4], in_type_cfg | out_type_cfg);

        // scheduler_unlock<lock_semantic>(MAC);
        // sdnn_xfence();
        // print_sdnn_2d<L1W, TI>((void*)(&l1w[n_div64 * roundup_k * 4]), 2, n_mod64/2, 1);
        // printf("2 %p\n", (void*)(l1d));
        // print_sdnn_2d<L1D, TI>((void*)(l1d), 2, m / 2, 1);
        // scheduler_lock<lock_semantic>(MAC);

        // printf_unisram_data<TO>((TO*)(&us[0 * dst_size]), 0, 6);
    }
    scheduler_unlock<lock_semantic>(MAC);
}
/**
 *  @brief    C = A * B (+ C). A from L1D, B from L1W, input C from L1E, store output C in same address of input C
 *  @param    [in] l1d_addr                 : source address of A on L1D
 *  @param    [in] l1w_addr                 : source address of B on L1W
 *  @param    [in] uni_addr             : src/dst address of C on unisram
 *  @param    [in] m                        : keep dimention of A
 *  @param    [in] n                        : keep dimention of B
 *  @param    [in] k                        : reduce dimention
 *  @param    [in] dequant_h                : dequant scalar, xpu related
 *  @param    [in] dequant_l                : dequant scalar, xpu related
 *  @param    [in] do_acc                   : whether add C
 *  @param    [in] alpha                    : mul alpha on C before mac
 *
 *  @author   lijinghai<lijinghai@baidu.com>
 *  @date     2023.06.14
 **/
template <typename TI, typename TO, int lock_semantic = 0>
static __device__ void do_mac_or_mac_acc(typename ndarray_trait<L1D, TI>::TV* l1d_addr,
        typename ndarray_trait<L1W, TI>::TV* l1w_addr,
        typename ndarray_trait<UNISRAM_2D, TO>::TV* uni_addr,
        int m,
        int n,
        int k,
        float dequant_h,
        float dequant_l,
        bool do_acc,
        float alpha = 1.0f) {
    if (do_acc) {
        mac_mm_acc<TI, TO, lock_semantic>(l1d_addr, l1w_addr, uni_addr, m, n, k, dequant_h, dequant_l);
    } else {
        mac_mm<TI, TO, lock_semantic>(l1d_addr, l1w_addr, uni_addr, m, n, k, dequant_h, dequant_l);
    }
}

/**
 *  @brief    do softmax on row dimension.
 *  @param    [in] src_addr                 : source address of matrix we deal with
 *  @param    [in] tmp_addr                 : tmp address used during softmax, to store max/sum of each col
 *  @param    [in] dst_addr                 : dst address of matrix we deal with
 *  @param    [in] row                      : rows of matrix
 *  @param    [in] col                      : cols of matrix
 *  @param    [in] packed_id                : pack id of table in ew lut, indicates how we process loaded table
 *  @param    [in] alpha                    : mul before doing softmax
 *  @param    [in] normalize_type           : reserved, not used
 *
 *  @return   void
 *
 *  @author   lijinghai<lijinghai@baidu.com>
 *  @date     2023.05.31
 **/
template <typename T, int lock_semantic = 0, int FINDMAX = 1>
static __device__ void do_softmax(typename ndarray_trait<UNISRAM_2D, T>::TV* src_addr,
        typename ndarray_trait<UNISRAM_2D, T>::TV* tmp_addr,
        typename ndarray_trait<UNISRAM_2D, T>::TV* dst_addr,
        int row,
        int col,
        int packed_id,
        float alpha = 1.0f,
        int normalize_type = 0) {
    constexpr int nbanks = unisram_2d_cfg<T>::nbanks;
    // step.1 max_ret = max-pooling(dim)
    // step.2 val = exp(val - max_ret)
    // step.3 sum_ret = sum(dim)
    // step.4 val = val / sum_ret
    EW_LUT_MODE table_mode = unpack_ew_table_mode(packed_id);
    EW_ACTIVATION_TYPE act_type = unpack_ew_act_type(packed_id);
    int loop = roundup_div(col, nbanks);
    scheduler_lock<lock_semantic>(SDNN_DEVICE::EW);
    ew_disable_findmax<NO_LOCK>();
    // step 1 hp version， get max
    ew_reduce<T, EW_REDUCE_MAX, NO_LOCK>(src_addr, tmp_addr, row, col);
    // step 2, 3, hp version, minus max
    ew_cfg_vld_col(0, nbanks - 1);
    for (int i = 0; i < loop; i++) {
        int mod = col % nbanks;
        if (i == loop - 1 && mod > 0) {
            ew_cfg_vld_col(0, mod - 1);
        }
        ew_cfg_coeff0_v_neg((void*)&tmp_addr[i], 0.f, 0.f);
        ew_hp_ssadd(&src_addr[i * row], &src_addr[i * row]);
    }
    int tmp_l1e_offset = src_addr - tmp_addr;
    ew_cfg_lut_act_fusion_pos(1);
    ew_cfg_act_type(act_type);
    ew_cfg_inter_res_out(1, tmp_l1e_offset);
    ew_cfg_vld_col(0, col - 1);
    ew_ssreduce(tmp_addr, src_addr, EW_REDUCE_SUM);
    // step 4 hp version, exp and get sum
    if (FINDMAX == 1) {
        ew_enable_findmax<NO_LOCK>();
    }
    ew_cfg_act_type(EW_NOACT);
    ew_cfg_inter_res_out(0, 0);
    ew_cfg_vld_col(0, nbanks - 1);
    ew_cfg_coeff<T>(tmp_addr, (T)(0.f), (T)(0.f)); // static config for coeff1 coef2f
    for (int i = 0; i < loop; i++) {
        int mod = col % nbanks;
        if (i == loop - 1 && mod > 0) {
            ew_cfg_vld_col(0, mod - 1);
        }
        ew_cfg_coeff_nlf_v((const void*)&tmp_addr[i], 0); // coeff0 = 1 / l1e_tmp
        auto curr_src = &src_addr[i * row];
        auto curr_dst = &dst_addr[i * row];
        ew_hp_ssmul(curr_dst, curr_src);
    }
    if (FINDMAX == 1) {
        ew_disable_findmax<NO_LOCK>();
    }
    scheduler_unlock<lock_semantic>(SDNN_DEVICE::EW);
}

/**
 *  @brief    this function use dmao to find max value
 *  @param    [in] max                      : reference max of external input
 *  @param    [out] max                     : DMAO calculates real-time max value
 *
 *  @return   float&
 *
 *  @author   zhangjingyu<zhangjingyu06@baidu.com>
 *  @date     2023.06.10
 **/
static __device__ void dmao_ldmax(float& max) {
    uint32_t u = sdnn_ld_sd(DMAOUT, 0);
    max = *(float*)&u;
}

/**
 *  @brief    store [m_start : m_end, n_start : n_end] matrix to HBM, find max of stored matrix
 *            find max value of this store(current_max_vallue), and return max(pre_max_value, current_max_value)
 *            row = dimension0, col = dimension1
 *  @param    [in] src_addr                 : source address of matrix we deal with
 *  @param    [in] matrix_mn                : tmp address used during softmax, to store max/sum of each col
 *  @param    [in] m_start                  : start row of matrix
 *  @param    [in] m_end                    : end row of matrix
 *  @param    [in] n_start                  : start col of matrix
 *  @param    [in] n_end                    : end col of matrix
 *  @param    [in] ldn                      : the leading dimension of col
 *  @param    [in] max_val                  : max_value used when dequanting, not used, make me 1.0f if output if
 *float/float16
 *  @param    [in] src_stride               : the element between two row. default -1.
 *  @param    [in] pre_max_val              : initial max value before this store process.
 *  @param    [out] local max value         : max(pre_max_value, current_max_value)
 *
 *  @return   float
 *
 *  @author   lijinghai<lijinghai@baidu.com>
 *  @date     2023.05.31
 **/
template <SDNN_SRAM SRC, SDNN_SRAM DST, typename SRC_TYPE, typename DST_TYPE, int lock_semantic = 0>
static __device__ float dmao_2d_withmax(typename ndarray_trait<SRC, SRC_TYPE>::TV* src_addr,
        _global_ptr_ DST_TYPE* matrix_mn,
        int m_start,
        int m_end,
        int n_start,
        int n_end,
        int ldn,
        float max_val = 1.0f,
        int src_stride = -1,
        float pre_max_val = 0.0f) {
    float max_local = 0.0f;
    src_stride = (src_stride == -1) ? n_end - n_start : src_stride;
    src_stride = roundup(src_stride, sram_cfg<SRC, SRC_TYPE>::nbanks);
    scheduler_lock<lock_semantic>(DMAOUT);
    float header = dma_quant_scale<SRC_TYPE, DST_TYPE>(max_val);
    dma_cfg_findmax(pre_max_val, DMA_FINDMAX_LOCAL);
    dma_cfg_datatype(dma_dst_type_trait<DST_TYPE>::value, dma_src_type_trait<SRC_TYPE>::value, header);
    dma_cfg_direction(dmao_sram_trait<DST>::cfg, dmao_sram_trait<SRC>::cfg);
    dma_cfg_high_addr(highptr(matrix_mn), 0);
    dma_cfg_low_addr(lowptr(matrix_mn) + m_start * ldn + n_start, src_addr, (n_end - n_start) * sizeof(SRC_TYPE));
    dma_cfg_2d(m_end - m_start, ldn * sizeof(DST_TYPE), src_stride * sizeof(SRC_TYPE));
    dma_run();
    sdnn_xflush();
    dmao_ldmax(max_local);
    dma_cfg_findmax(0.0f, DMA_FINDMAX_DISABLE);
    scheduler_unlock<lock_semantic>(DMAOUT);
    return max_local;
}

/**
 *  @brief    store [m_start : m_end, n_start : n_end, k_start : k_end] matrix to HBM,
 *            find max value of this store(current_max_vallue), and return max(pre_max_value, current_max_value)
 *            row = dimension0, col = dimension1, depth = dimension2
 *  @param    [in] src_addr                 : source address of matrix we deal with
 *  @param    [in] matrix_mn                : tmp address used during softmax, to store max/sum of each col
 *  @param    [in] m_start                  : start row of matrix
 *  @param    [in] m_end                    : end row of matrix
 *  @param    [in] n_start                  : start col of matrix
 *  @param    [in] n_end                    : end col of matrix
 *  @param    [in] k_start                  : start depth of matrix
 *  @param    [in] k_end                    : end depth of matrix
 *  @param    [in] ldn                      : the leading dimension of col
 *  @param    [in] ldn                      : the leading dimension of depth
 *  @param    [in] max_val                  : max_value used when dequanting, not used, make me 1.0f if output if
 *float/float16
 *  @param    [in] pre_max_val              : initial max value before this store process.
 *  @param    [out] local max value         : max(pre_max_value, current_max_value)
 *
 *  @return   float
 *
 *  @author   lijinghai<lijinghai@baidu.com>
 *  @date     2023.05.31
 **/
template <SDNN_SRAM SRC, SDNN_SRAM DST, typename SRC_TYPE, typename DST_TYPE, int lock_semantic = 0>
static __device__ float do_dmao_3d_withmax(typename ndarray_trait<SRC, SRC_TYPE>::TV* src,
        _global_ptr_ DST_TYPE* matrix_mnk,
        int m_start,
        int m_end,
        int n_start,
        int n_end,
        int k_start,
        int k_end,
        int ldn,
        int ldk,
        float max_val = 1.0f,
        float pre_max_val = 0.0f) {
    // case that hardware does not optimize
    // dmao_2d here will be optimized to dmao_1d by hardware if (k_end - k_start == ldk)
    float max_local = 0.0f;
    if (n_end - n_start == ldn) {
        return dmao_2d_withmax<SRC, DST, SRC_TYPE, DST_TYPE, lock_semantic>(
                src, matrix_mnk, m_start * ldn, m_end * ldn, k_start, k_end, ldk, max_val, -1, pre_max_val);
    }
    int k_stride = roundup(k_end - k_start, sram_cfg<SRC, SRC_TYPE>::nbanks);
    scheduler_lock<lock_semantic>(DMAOUT);
    float header = dma_quant_scale<SRC_TYPE, DST_TYPE>(max_val);
    dma_cfg_findmax(pre_max_val, DMA_FINDMAX_LOCAL);
    dma_cfg_datatype(dma_dst_type_trait<DST_TYPE>::value, dma_src_type_trait<SRC_TYPE>::value, header);
    dma_cfg_direction(dmao_sram_trait<DST>::cfg, dmao_sram_trait<SRC>::cfg);
    dma_cfg_high_addr(highptr(matrix_mnk), 0);
    dma_cfg_low_addr(lowptr(matrix_mnk) + m_start * ldn * ldk + n_start * ldk + k_start,
            src,
            (k_end - k_start) * sizeof(SRC_TYPE));
    dma_cfg_2d(n_end - n_start, ldk * sizeof(DST_TYPE), k_stride * sizeof(SRC_TYPE));
    dma_cfg_3d(m_end - m_start, ldn * ldk * sizeof(DST_TYPE), (n_end - n_start) * k_stride * sizeof(SRC_TYPE));
    dma_run();
    sdnn_xflush();
    dmao_ldmax(max_local);
    dma_cfg_findmax(0.0f, DMA_FINDMAX_DISABLE);
    dma_cfg_3d(1, 0, 0);
    scheduler_unlock<lock_semantic>(DMAOUT);
    return max_local;
}

#endif
