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

#define FP16_MAX 65504.0f
#define EW_EXP_RANGE_LIMIT 32.0f

// clang-format off
#define _PRINT_GLOBAL_PTR_INFO                                      \
printf("XFA ERR: dmai/dmao exception, L3/GM ptr_high: %x ptr_low: %x \
    row:%d col:%d ld:%d\n", ptr_high, ptr_low, row, col, ld)

template <typename matrix_type>
inline __device__ void check_global_ptr(
        _global_ptr_ const matrix_type **ptr,
        int row, int col, int ld) {
    // start_addr
    unsigned int ptr_high = (((unsigned long long) (*ptr)) >> 32);
    unsigned int ptr_low = ((unsigned long long) (*ptr));
    if (ptr_high == 0) {
        // L3: [0x90000000, 0x95FFFFFF]
        if (ptr_low < 0x90000000 || ptr_low > 0x95FFFFFF){
            _PRINT_GLOBAL_PTR_INFO;
            *ptr = (_global_ptr_ const matrix_type* )0x90000000;
        }
    } else {
        unsigned int ptr_high_filtered = ptr_high;
        // GM: [0x4000000000, 0x7FFFFFFFFF]
        ptr_high_filtered = (ptr_high & 0x7f);     // address: 0~38bit
        if (ptr_high_filtered < 0x40 || ptr_high_filtered >= 0x80) {
            _PRINT_GLOBAL_PTR_INFO;
            *ptr = (_global_ptr_ const matrix_type* )0x4000000000;
        }
    }

    // end_addr
    unsigned long long end_addr = (unsigned long long)(*ptr) + ((row - 1) * ld + col - 1) * sizeof(matrix_type);
    unsigned int end_ptr_high = (end_addr >> 32);
    unsigned int end_ptr_low = end_addr;
    if (end_ptr_high == 0) {
        // L3: [0x90000000, 0x95FFFFFF]
        if (end_ptr_low < 0x90000000 || end_ptr_low > 0x95FFFFFF){
            _PRINT_GLOBAL_PTR_INFO;
            *ptr = (_global_ptr_ const matrix_type* )0x90000000;
        }
    } else {
        unsigned int end_ptr_high_filtered = end_ptr_high;
        // GM: [0x4000000000, 0x7FFFFFFFFF]
        end_ptr_high_filtered = (end_ptr_high & 0x7f);     // address: 0~38bit
        if (end_ptr_high_filtered < 0x40 || end_ptr_high_filtered >= 0x80) {
            _PRINT_GLOBAL_PTR_INFO;
            *ptr = (_global_ptr_ const matrix_type* )0x4000000000;
        }
    }
}
#undef _PRINT_GLOBAL_PTR_INFO
// clang-format on
template <typename matrix_type, typename mac_type>
struct dma_in_driver {
    static __device__ inline void run(_global_ptr_ const matrix_type *matrix_addr,
            int matrix_ld,
            int l2_sram_addr,
            int l2_sram_ld,
            int block_row,
            int block_col,
            float max_val) {
        check_global_ptr(&matrix_addr, block_row, block_col, matrix_ld);
        int length = element_len<matrix_type>(block_col);
        int dst_stride = element_len<mac_type>(l2_sram_ld);
        int src_stride = element_len<matrix_type>(matrix_ld);
        sdnn_lock(DMAIN, 0);
        float header = dma_quant_scale<matrix_type, mac_type>(max_val);
        dma_cfg_datatype(dma_dst_type_trait<mac_type>::value, dma_src_type_trait<matrix_type>::value, header);
        dma_cfg_direction(DMA_SRAM, DMA_GM);
        dma_cfg_high_addr(0, highptr(matrix_addr));
        dma_cfg_low_addr(l2_sram_addr, lowptr(matrix_addr), length);
        dma_cfg_2d(block_row, dst_stride, src_stride);
        dma_run();
        sdnn_unlock(DMAIN);
    }
    static __device__ inline void run_3d(_global_ptr_ const matrix_type *matrix_addr,
            int matrix_2d_stride,
            int matrix_3d_stride,
            int l2_sram_addr,
            int l2_sram_2d_stride,
            int l2_sram_3d_stride,
            int m,
            int n,
            int k,
            float max_val) {
        // check_global_ptr(&matrix_addr, block_row, block_col, matrix_ld);
        int length = element_len<matrix_type>(k);
        int dst_ldk = element_len<mac_type>(l2_sram_2d_stride);
        int dst_ldn = element_len<mac_type>(l2_sram_3d_stride);
        int src_ldk = element_len<matrix_type>(matrix_2d_stride);
        int src_ldn = element_len<matrix_type>(matrix_3d_stride);

        sdnn_lock(DMAIN, 0);
        float header = dma_quant_scale<matrix_type, mac_type>(max_val);
        dma_cfg_datatype(dma_dst_type_trait<mac_type>::value, dma_src_type_trait<matrix_type>::value, header);
        dma_cfg_direction(DMA_SRAM, DMA_GM);
        dma_cfg_high_addr(0, highptr(matrix_addr));
        dma_cfg_low_addr(l2_sram_addr, lowptr(matrix_addr), length);
        dma_cfg_2d(n, dst_ldk, src_ldk);
        dma_cfg_3d(m, dst_ldn, src_ldn);
        dma_run();
        dma_cfg_3d(1, 0, 0);
        sdnn_unlock(DMAIN);
    }

    static __device__ inline void load_to_unisram_2d(_global_ptr_ const matrix_type *matrix_addr,
            int matrix_ld,
            int l2_sram_addr,
            int block_row,
            int block_col,
            float max_val) {
        check_global_ptr(&matrix_addr, block_row, block_col, matrix_ld);
        constexpr int nbanks = unisram_2d_cfg<mac_type>::nbanks;
        int length = element_len<matrix_type>(nbanks);
        int loop_3d = block_row;
        int loop_2d = roundup_div(block_col, nbanks);
        int src_stride_2d = length;
        int src_stride_3d = element_len<matrix_type>(matrix_ld);
        int dst_stride_2d = block_row * 128;
        int dst_stride_3d = 128;
        int unalign_len = element_len<matrix_type>(block_col % nbanks);

        sdnn_lock(DMAIN, 0);
        float header = dma_quant_scale<matrix_type, mac_type>(max_val);
        dma_cfg_datatype(dma_dst_type_trait<mac_type>::value, dma_src_type_trait<matrix_type>::value, header);
        dma_cfg_direction(DMA_SRAM, DMA_GM);
        dma_cfg_high_addr(0, highptr(matrix_addr));
        dma_cfg_low_addr(l2_sram_addr, lowptr(matrix_addr), length);
        dma_cfg_2d(loop_2d, dst_stride_2d, src_stride_2d);
        dma_cfg_3d(loop_3d, dst_stride_3d, src_stride_3d);
        dma_cfg_unalign(unalign_len);
        dma_run();
        dma_cfg_unalign(0);
        dma_cfg_3d(1, 0, 0);
        sdnn_unlock(DMAIN);
    }
};

template <typename mac_type>
struct dma_in_driver<bfloat16, mac_type> {
    static __device__ inline void run(_global_ptr_ const bfloat16 *matrix_addr,
            int matrix_ld,
            int l2_sram_addr,
            int l2_sram_ld,
            int block_row,
            int block_col,
            float max_val) {
        check_global_ptr(&matrix_addr, block_row, block_col, matrix_ld);
        int length = element_len<bfloat16>((block_col > 32) ? 32 : block_col);
        // 3d dma config
        int loop_3d = block_row;
        int loop_2d = roundup_div(block_col, 32);
        int dst_stride_3d = roundup_div(l2_sram_ld, 32) * 32 * sizeof(float);
        int dst_stride_2d = element_len<float>(32);
        int src_stride_3d = element_len<bfloat16>(matrix_ld);
        int src_stride_2d = element_len<bfloat16>((matrix_ld > 32) ? 32 : matrix_ld);
        int high_byte_offset = 64;
        int unalign_len = element_len<bfloat16>(block_col % 32);
        sdnn_lock(DMAIN, 0);
        float header = dma_quant_scale<bfloat16, mac_type>(max_val);
        dma_cfg_datatype(dma_dst_type_trait<float16>::value,
                dma_src_type_trait<float16>::value,
                header); // don't convert in DMAi, handle as float16
        dma_cfg_direction(DMA_SRAM, DMA_GM);
        dma_cfg_high_addr(0, highptr(matrix_addr));
        dma_cfg_3d(loop_3d, dst_stride_3d, src_stride_3d);
        dma_cfg_2d(loop_2d, dst_stride_2d, src_stride_2d);
        dma_cfg_unalign(unalign_len);
        dma_cfg_low_addr(l2_sram_addr + high_byte_offset, lowptr(matrix_addr), length);
        dma_run();
        dma_cfg_unalign(0);
        dma_cfg_3d(1, 0, 0);
        sdnn_unlock(DMAIN);
    }
    static __device__ inline void load_to_unisram_2d(_global_ptr_ const bfloat16 *matrix_addr,
            int matrix_ld,
            int l2_sram_addr,
            int block_row,
            int block_col,
            float max_val) {
        check_global_ptr(&matrix_addr, block_row, block_col, matrix_ld);
        int length = element_len<bfloat16>((block_col > 32) ? 32 : block_col);
        int loop_3d = block_row;
        int loop_2d = roundup_div(block_col, 32);
        int src_stride_2d = length;
        int src_stride_3d = element_len<bfloat16>(matrix_ld);
        int dst_stride_2d = block_row * 128;
        int dst_stride_3d = 128;
        int high_byte_offset = 64;
        int unalign_len = element_len<bfloat16>(block_col % 32);
        sdnn_lock(DMAIN, 0);
        float header = dma_quant_scale<bfloat16, mac_type>(max_val);
        dma_cfg_datatype(dma_dst_type_trait<float16>::value, dma_src_type_trait<float16>::value, header);
        dma_cfg_direction(DMA_SRAM, DMA_GM);
        dma_cfg_high_addr(0, highptr(matrix_addr));
        dma_cfg_low_addr(l2_sram_addr + high_byte_offset, lowptr(matrix_addr), length);
        dma_cfg_2d(loop_2d, dst_stride_2d, src_stride_2d);
        dma_cfg_3d(loop_3d, dst_stride_3d, src_stride_3d);
        dma_cfg_unalign(unalign_len);
        dma_run();
        dma_cfg_unalign(0);
        dma_cfg_3d(1, 0, 0);
        sdnn_unlock(DMAIN);
    }
};

template <typename data_type, bool coa_enable, SDNN_SRAM src_sram, SDNN_SRAM dst_sram>
struct ds_driver {
    static __device__ inline void run(int sub_block_row,
            int sub_block_col,
            int l2_sram_addr,
            int l2_sram_ld,
            int block_row,
            int block_col,
            int sub_offset_row,
            int sub_offset_col,
            int l1_sram_base_addr);
    static __device__ inline void run_loop(int l2_sram_addr, int block_row, int block_col, int l1_base_addr);
    static __device__ inline void col_broadcast(int src_addr, int dst_addr, int src_len, int broadcast_num);
};
template <typename data_type, SDNN_SRAM src_sram, SDNN_SRAM dst_sram>
struct ds_driver<data_type, true, src_sram, dst_sram> {
    // L1D, L1W [k, mn]
    // static __device__ inline DS_DST_SRAM DS_SRAM(SDNN_SRAM SRAM) {
    static __device__ constexpr DS_DST_SRAM DS_SRAM(SDNN_SRAM SRAM) {
        DS_DST_SRAM ret = DS_L1D;
        if (L1D == SRAM) {
            ret = DS_L1D;
        } else if (L1W == SRAM) {
            ret = DS_L1W;
        } else if (UNISRAM_1D == SRAM) {
            ret = DS_UNISRAM_1D;
        } else if (UNISRAM_2D == SRAM) {
            ret = DS_UNISRAM_2D;
        } else {
        }
        return ret;
    }
    static __device__ inline void run(int sub_block_row,
            int sub_block_col,
            int l2_sram_addr,
            int l2_sram_ld,
            int block_row,
            int block_col,
            int sub_offset_row,
            int sub_offset_col,
            int l1_sram_base_addr) {
        int aligned_k = l1dw<data_type>::aligned_k(block_row);
        int l1_sram_addr = l1_sram_base_addr + l1dw_offset<data_type>(aligned_k, sub_offset_col, sub_offset_row);

        int input_ld = l2_sram_ld;
        if (UNISRAM_2D == src_sram) {
            input_ld = roundup128(l2_sram_ld * sizeof(data_type)) / sizeof(data_type);
        }
        sdnn_lock(DS, 0);
        ds_shuffle_cfg_datatype(ds_cfg<data_type>::data_type);
        ds_shuffle_cfg_blkx(input_ld);
        ds_cfg_dst_addr_stride(aligned_k);
        ds_shuffle_cfg_bank_num(sub_block_col);
        intrinstic_ds_shuffle_coa(
                sub_block_row, (void *)l1_sram_addr, (void *)l2_sram_addr, dst_sram == L1D ? DS_L1D : DS_L1W);
        sdnn_unlock(DS);
    }
    static __device__ inline void run_loop(int l2_sram_addr, int block_row, int block_col, int l1_sram_addr) {
        int aligned_k = l1dw<data_type>::aligned_k(block_row);
        int nbanks = unisram_2d_cfg<data_type>::nbanks;
        int l1_sram_offset = aligned_k * element_len<data_type>(nbanks);
        int l2_sram_offset = block_row * element_len<data_type>(nbanks);
        int full_num = block_col / nbanks;
        int part_num = block_col % nbanks;
        sdnn_lock(DS, 0);
        ds_shuffle_cfg_datatype(ds_cfg<data_type>::data_type);
        ds_shuffle_cfg_blkx(nbanks);
        ds_cfg_dst_addr_stride(aligned_k);
        ds_shuffle_cfg_bank_num(nbanks);
        for (int i = 0; i < full_num; i++) {
            intrinstic_ds_shuffle_coa(block_row, (void *)l1_sram_addr, (void *)l2_sram_addr, DS_SRAM(dst_sram));
            l1_sram_addr += l1_sram_offset;
            l2_sram_addr += l2_sram_offset;
        }
        if (part_num > 0) {
            ds_shuffle_cfg_bank_num(part_num);
            intrinstic_ds_shuffle_coa(block_row, (void *)l1_sram_addr, (void *)l2_sram_addr, DS_SRAM(dst_sram));
        }
        sdnn_unlock(DS);
    }
    static __device__ inline void run_loop(int l2_sram_addr,
            int block_row,
            int block_col,
            int l1_sram_addr,
            int total_row) {
        int aligned_k = l1dw<data_type>::aligned_k(total_row);
        int nbanks = unisram_2d_cfg<data_type>::nbanks;
        int l1_sram_offset = aligned_k * element_len<data_type>(nbanks);
        int l2_sram_offset = block_row * element_len<data_type>(nbanks);
        int full_num = block_col / nbanks;
        int part_num = block_col % nbanks;
        sdnn_lock(DS, 0);
        ds_shuffle_cfg_datatype(ds_cfg<data_type>::data_type);
        ds_shuffle_cfg_blkx(nbanks);
        ds_cfg_dst_addr_stride(aligned_k);
        ds_shuffle_cfg_bank_num(nbanks);
        for (int i = 0; i < full_num; i++) {
            intrinstic_ds_shuffle_coa(block_row, (void *)l1_sram_addr, (void *)l2_sram_addr, DS_SRAM(dst_sram));
            l1_sram_addr += l1_sram_offset;
            l2_sram_addr += l2_sram_offset;
        }
        if (part_num > 0) {
            ds_shuffle_cfg_bank_num(part_num);
            intrinstic_ds_shuffle_coa(block_row, (void *)l1_sram_addr, (void *)l2_sram_addr, DS_SRAM(dst_sram));
        }
        sdnn_unlock(DS);
    }
};
template <typename data_type>
struct ds_driver<data_type, true, UNISRAM_1D, UNISRAM_1D> {
    // transpose UNISRAM_1D{m, n} -> UNISRAM_1D to {n, m}
    static __device__ inline void run(int uni_src_addr,
            int uni_dst_addr,
            int m,
            int n) {
        using TV = typename ndarray_trait<UNISRAM_1D, data_type>::TV;
        data_type* src = (data_type*)uni_src_addr;
        TV* dst = (TV*)uni_dst_addr;
        sdnn_lock(DS, 0);
        ds_shuffle_config<UNISRAM_1D, data_type, NO_LOCK>(n, m, n);
        ds_shuffle_coa_run<UNISRAM_1D, data_type, NO_LOCK>(src, dst, m, m * n, n);
        sdnn_unlock(DS);
    }
};
template <typename data_type, SDNN_SRAM src_sram, SDNN_SRAM dst_sram>
struct ds_driver<data_type, false, src_sram, dst_sram> { // L1D, L1W [mn, k]
    static __device__ inline void run(int sub_block_row,
            int sub_block_col,
            int l2_sram_addr,
            int l2_sram_ld,
            int block_row,
            int block_col,
            int sub_offset_row,
            int sub_offset_col,
            int l1_sram_base_addr) {
        int aligned_k = l1dw<data_type>::aligned_k(block_col);
        int l1_sram_addr = l1_sram_base_addr + l1dw_offset<data_type>(aligned_k, sub_offset_row, sub_offset_col);

        int input_ld = l2_sram_ld;
        if (UNISRAM_2D == src_sram) {
            input_ld = roundup128(l2_sram_ld * sizeof(data_type)) / sizeof(data_type);
        }
        sdnn_lock(DS, 0);
        ds_shuffle_cfg_datatype(ds_cfg<data_type>::data_type);
        ds_shuffle_cfg_blkx(input_ld);
        ds_cfg_dst_addr_stride(aligned_k);
        ds_shuffle_cfg_bank_num(sub_block_row);
        intrinstic_ds_shuffle_batch(
                (void *)l1_sram_addr, (void *)l2_sram_addr, sub_block_col, dst_sram == L1D ? DS_L1D : DS_L1W);
        sdnn_unlock(DS);
    }

    static __device__ inline void run_loop(int l2_sram_addr, int block_row, int block_col, int l1_sram_addr) {
        int aligned_k = l1dw<data_type>::aligned_k(block_col);
        int nbanks = unisram_2d_cfg<data_type>::nbanks;
        int l1_sram_offset = 16 * element_len<data_type>(nbanks);
        int l2_sram_offset = block_row * element_len<data_type>(nbanks);
        int full_num = block_col / nbanks;
        int part_num = block_col % nbanks;
        sdnn_lock(DS, 0);
        ds_shuffle_cfg_datatype(ds_cfg<data_type>::data_type);
        ds_shuffle_cfg_blkx(nbanks);
        ds_cfg_dst_addr_stride(aligned_k);
        ds_shuffle_cfg_bank_num(block_row);
        for (int i = 0; i < full_num; i++) {
            intrinstic_ds_shuffle_batch(
                    (void *)l1_sram_addr, (void *)l2_sram_addr, nbanks, dst_sram == L1D ? DS_L1D : DS_L1W);
            l1_sram_addr += l1_sram_offset;
            l2_sram_addr += l2_sram_offset;
        }
        if (part_num > 0) {
            intrinstic_ds_shuffle_batch(
                    (void *)l1_sram_addr, (void *)l2_sram_addr, part_num, dst_sram == L1D ? DS_L1D : DS_L1W);
        }
        sdnn_unlock(DS);
    }

    static __device__ inline void run_loop_src_ldm(
            int l2_sram_addr, int block_row, int block_col, int l1_sram_addr, int src_ldm) {
        int aligned_k = l1dw<data_type>::aligned_k(block_col);
        int nbanks = unisram_2d_cfg<data_type>::nbanks;
        int l1_sram_offset = 16 * element_len<data_type>(nbanks);
        int l2_sram_offset = src_ldm * element_len<data_type>(nbanks);
        int full_num = block_col / nbanks;
        int part_num = block_col % nbanks;
        sdnn_lock(DS, 0);
        ds_shuffle_cfg_datatype(ds_cfg<data_type>::data_type);
        ds_shuffle_cfg_blkx(nbanks);
        ds_cfg_dst_addr_stride(aligned_k);
        ds_shuffle_cfg_bank_num(block_row);
        for (int i = 0; i < full_num; i++) {
            intrinstic_ds_shuffle_batch(
                    (void *)l1_sram_addr, (void *)l2_sram_addr, nbanks, dst_sram == L1D ? DS_L1D : DS_L1W);
            l1_sram_addr += l1_sram_offset;
            l2_sram_addr += l2_sram_offset;
        }
        if (part_num > 0) {
            intrinstic_ds_shuffle_batch(
                    (void *)l1_sram_addr, (void *)l2_sram_addr, part_num, dst_sram == L1D ? DS_L1D : DS_L1W);
        }
        sdnn_unlock(DS);
    }
};

template <typename data_type>
struct ds_driver<data_type, false, UNISRAM_1D, UNISRAM_2D> {
    static __device__ inline void run(int uni_src_addr,
            int uni_dst_addr,
            int uni_src_row,
            int uni_src_col,
            int uni_src_ld,
            int uni_dst_row,
            int uni_dst_col) {
        sdnn_lock(DS, 0);
        ds_shuffle_cfg_datatype(ds_cfg<data_type>::data_type);
        ds_shuffle_cfg_blkx(uni_src_ld);
        ds_cfg_dst_addr_stride(uni_src_col);
        ds_shuffle_cfg_bank_num(uni_dst_col);
        intrinstic_ds_shuffle_batch((void *)uni_dst_addr, (void *)uni_src_addr, uni_src_col, DS_UNISRAM_2D);
        sdnn_unlock(DS);
    }

    // broadcast from [1, n] to [n, m] on UNISRAM_2D
    static __device__ inline void col_broadcast(int uni_src_addr,
            int uni_dst_addr,
            int src_len,
            int broadcast_num) {
        using TV = typename ndarray_trait<UNISRAM_2D, data_type>::TV;
        const int nbanks = unisram_2d_cfg<data_type>::nbanks;
        const int blkx = 0;
        const int dst_addr_stride = src_len;
        sdnn_lock(DS, 0);
        ds_shuffle_cfg_datatype(ds_cfg<data_type>::data_type);
        ds_shuffle_cfg_blkx(blkx);
        ds_cfg_dst_addr_stride(dst_addr_stride);
        data_type* src = (data_type*)uni_src_addr;
        TV* dst = (TV*)uni_dst_addr;
        ds_shuffle_cfg_bank_num(broadcast_num);
        ds_shuffle_batch_run<UNISRAM_2D, data_type, NO_LOCK>(src, dst, 1, src_len, dst_addr_stride, blkx);
        sdnn_unlock(DS);
    }
};

// template <SDNN_SRAM src_sram, SDNN_SRAM dst_sram>
// struct ds_driver<bfloat16, false, dst_sram> {
//     // L1D, L1W [mn, k]
//     static __device__ inline void run(
//         int sub_block_row, int sub_block_col,
//         int l2_sram_addr, int l2_sram_ld,
//         int block_row, int block_col,
//         int sub_offset_row, int sub_offset_col,
//         int l1_sram_base_addr) {
//         int aligned_k = l1dw<float>::aligned_k(block_col);
//         int l1_sram_addr = l1_sram_base_addr + l1dw_offset<float>(aligned_k, sub_offset_row, sub_offset_col);
//         int aligned_col = roundup32(l2_sram_ld);
//         sdnn_lock(DS, 0);
//         ds_shuffle_cfg_datatype(ds_cfg<float>::data_type);
//         ds_shuffle_cfg_blkx(aligned_col);
//         ds_cfg_dst_addr_stride(aligned_k);
//         ds_shuffle_cfg_bank_num(sub_block_row);
//         intrinstic_ds_shuffle_batch((void *)l1_sram_addr, (void *)l2_sram_addr, sub_block_col, dst_sram == L1D ?
//         DS_L1D : DS_L1W); sdnn_unlock(DS);
//     }
// };

template <typename mac_type, typename uni_type, bool acc>
__device__ inline void do_mac_mm(int l1e_addr, int l1d_addr, int l1w_addr);
template <>
__device__ inline void do_mac_mm<int8_t, float, false>(int l1e_addr, int l1d_addr, int l1w_addr) {
    mm_int8((void *)l1e_addr, (void *)l1d_addr, (void *)l1w_addr, MAC_FP32);
}
template <>
__device__ inline void do_mac_mm<int8_t, float16, false>(int l1e_addr, int l1d_addr, int l1w_addr) {
    mm_int8((void *)l1e_addr, (void *)l1d_addr, (void *)l1w_addr, MAC_FP16);
}
#if defined(__XPU3__)
template <>
__device__ inline void do_mac_mm<int16_t, float, false>(int l1e_addr, int l1d_addr, int l1w_addr) {
    mm_int16((void *)l1e_addr, (void *)l1d_addr, (void *)l1w_addr, MAC_FP32);
}
template <>
__device__ inline void do_mac_mm<int16_t, float16, false>(int l1e_addr, int l1d_addr, int l1w_addr) {
    mm_int16((void *)l1e_addr, (void *)l1d_addr, (void *)l1w_addr, MAC_FP16);
}
template <>
__device__ inline void do_mac_mm<int8_t, xbfloat16, false>(int l1e_addr, int l1d_addr, int l1w_addr) {
    mm_int8((void *)l1e_addr, (void *)l1d_addr, (void *)l1w_addr, MAC_XBF16);
}
template <>
__device__ inline void do_mac_mm<int4_wo_int8, float, false>(int l1e_addr, int l1d_addr, int l1w_addr) {
    mm_int4((void *)l1e_addr, (void *)l1d_addr, (void *)l1w_addr, MAC_FP32, MAC_INT8_D8W4);
}
template <>
__device__ inline void do_mac_mm<int4_wo_int8, float16, false>(int l1e_addr, int l1d_addr, int l1w_addr) {
    mm_int4((void *)l1e_addr, (void *)l1d_addr, (void *)l1w_addr, MAC_FP16, MAC_INT8_D8W4);
}
#endif
template <>
__device__ inline void do_mac_mm<float16, float, false>(int l1e_addr, int l1d_addr, int l1w_addr) {
    mm_fp16((void *)l1e_addr, (void *)l1d_addr, (void *)l1w_addr, MAC_FP32);
}
template <>
__device__ inline void do_mac_mm<xbfloat16, float, false>(int l1e_addr, int l1d_addr, int l1w_addr) {
    mm_xbf16((void *)l1e_addr, (void *)l1d_addr, (void *)l1w_addr, MAC_FP32);
}
template <>
__device__ inline void do_mac_mm<float16, float16, false>(int l1e_addr, int l1d_addr, int l1w_addr) {
    mm_fp16((void *)l1e_addr, (void *)l1d_addr, (void *)l1w_addr, MAC_FP16);
}
template <>
__device__ inline void do_mac_mm<xbfloat16, xbfloat16, false>(int l1e_addr, int l1d_addr, int l1w_addr) {
    mm_xbf16((void *)l1e_addr, (void *)l1d_addr, (void *)l1w_addr, MAC_XBF16);
}
template <>
__device__ inline void do_mac_mm<xbfloat16, float16, false>(int l1e_addr, int l1d_addr, int l1w_addr) {
    mm_xbf16((void *)l1e_addr, (void *)l1d_addr, (void *)l1w_addr, MAC_FP16);
}
template <>
__device__ inline void do_mac_mm<float, float, false>(int l1e_addr, int l1d_addr, int l1w_addr) {
    mm_fp32((void *)l1e_addr, (void *)l1d_addr, (void *)l1w_addr, MAC_FP32);
}
template <>
__device__ inline void do_mac_mm<tfloat32, float, false>(int l1e_addr, int l1d_addr, int l1w_addr) {
    mm_tf32((void *)l1e_addr, (void *)l1d_addr, (void *)l1w_addr, MAC_FP32);
}
template <>
__device__ inline void do_mac_mm<tfloat32, float16, false>(int l1e_addr, int l1d_addr, int l1w_addr) {
    mm_tf32((void *)l1e_addr, (void *)l1d_addr, (void *)l1w_addr, MAC_FP16);
}
template <>
__device__ inline void do_mac_mm<float, float16, false>(int l1e_addr, int l1d_addr, int l1w_addr) {
    mm_fp32((void *)l1e_addr, (void *)l1d_addr, (void *)l1w_addr, MAC_FP16);
}
template <>
__device__ inline void do_mac_mm<int8_t, float, true>(int l1e_addr, int l1d_addr, int l1w_addr) {
    mm_acc_int8((void *)l1e_addr, (void *)l1d_addr, (void *)l1w_addr, MAC_FP32);
}
template <>
__device__ inline void do_mac_mm<int8_t, float16, true>(int l1e_addr, int l1d_addr, int l1w_addr) {
    mm_acc_int8((void *)l1e_addr, (void *)l1d_addr, (void *)l1w_addr, MAC_FP16);
}
#if defined(__XPU3__)
template <>
__device__ inline void do_mac_mm<int16_t, float, true>(int l1e_addr, int l1d_addr, int l1w_addr) {
    mm_acc_int16((void *)l1e_addr, (void *)l1d_addr, (void *)l1w_addr, MAC_FP32);
}
template <>
__device__ inline void do_mac_mm<int16_t, float16, true>(int l1e_addr, int l1d_addr, int l1w_addr) {
    mm_acc_int16((void *)l1e_addr, (void *)l1d_addr, (void *)l1w_addr, MAC_FP16);
}
template <>
__device__ inline void do_mac_mm<int8_t, xbfloat16, true>(int l1e_addr, int l1d_addr, int l1w_addr) {
    mm_acc_int8((void *)l1e_addr, (void *)l1d_addr, (void *)l1w_addr, MAC_XBF16);
}
template <>
__device__ inline void do_mac_mm<int4_wo_int8, float, true>(int l1e_addr, int l1d_addr, int l1w_addr) {
    mm_acc_int4((void *)l1e_addr, (void *)l1d_addr, (void *)l1w_addr, MAC_FP32, MAC_INT8_D8W4);
}
template <>
__device__ inline void do_mac_mm<int4_wo_int8, float16, true>(int l1e_addr, int l1d_addr, int l1w_addr) {
    mm_acc_int4((void *)l1e_addr, (void *)l1d_addr, (void *)l1w_addr, MAC_FP16, MAC_INT8_D8W4);
}
#endif
template <>
__device__ inline void do_mac_mm<float16, float, true>(int l1e_addr, int l1d_addr, int l1w_addr) {
    mm_acc_fp16((void *)l1e_addr, (void *)l1d_addr, (void *)l1w_addr, MAC_FP32);
}
template <>
__device__ inline void do_mac_mm<xbfloat16, float, true>(int l1e_addr, int l1d_addr, int l1w_addr) {
    mm_acc_xbf16((void *)l1e_addr, (void *)l1d_addr, (void *)l1w_addr, MAC_FP32);
}
template <>
__device__ inline void do_mac_mm<float16, float16, true>(int l1e_addr, int l1d_addr, int l1w_addr) {
    mm_acc_fp16((void *)l1e_addr, (void *)l1d_addr, (void *)l1w_addr, MAC_FP16);
}
template <>
__device__ inline void do_mac_mm<xbfloat16, xbfloat16, true>(int l1e_addr, int l1d_addr, int l1w_addr) {
    mm_acc_xbf16((void *)l1e_addr, (void *)l1d_addr, (void *)l1w_addr, MAC_XBF16);
}
template <>
__device__ inline void do_mac_mm<xbfloat16, float16, true>(int l1e_addr, int l1d_addr, int l1w_addr) {
    mm_acc_xbf16((void *)l1e_addr, (void *)l1d_addr, (void *)l1w_addr, MAC_FP16);
}
template <>
__device__ inline void do_mac_mm<float, float, true>(int l1e_addr, int l1d_addr, int l1w_addr) {
    mm_acc_fp32((void *)l1e_addr, (void *)l1d_addr, (void *)l1w_addr, MAC_FP32);
}
template <>
__device__ inline void do_mac_mm<tfloat32, float, true>(int l1e_addr, int l1d_addr, int l1w_addr) {
    mm_acc_tf32((void *)l1e_addr, (void *)l1d_addr, (void *)l1w_addr, MAC_FP32);
}
template <>
__device__ inline void do_mac_mm<tfloat32, float16, true>(int l1e_addr, int l1d_addr, int l1w_addr) {
    mm_acc_tf32((void *)l1e_addr, (void *)l1d_addr, (void *)l1w_addr, MAC_FP16);
}
template <>
__device__ inline void do_mac_mm<float, float16, true>(int l1e_addr, int l1d_addr, int l1w_addr) {
    mm_acc_fp32((void *)l1e_addr, (void *)l1d_addr, (void *)l1w_addr, MAC_FP16);
}

template <typename mac_in_type, typename mac_type, typename uni_type, bool acc>
struct mac_driver {
    static __device__ inline void run(int l1d_addr, int l1w_addr, int l1e_addr, int m, int n, int k, float *dequant) {
        if (m < 1) {
            return;
        }
        int l1w_offset = l1dw_aligned_k_byte<mac_in_type>(k) << 6;
#if defined(__XPU3__)
        if (xpu_std::is_same<mac_type, int4_wo_int8>::value == true) {
            l1w_offset = l1dw_aligned_k_byte<mac_in_type>((k + 1) / 2) << 6;
        }
#endif
        int l1e_offset = l1e_block_size<uni_type>(m, 64); // mac_n_align_recommend::value = 64
        int full_num = div64(n);                          // n / mac_n_align_recommend();
        int part_num = mod64(n);                          // n % mac_n_align_recommend();

        sdnn_lock(MAC, 0);
        mm_cfg_stride_fp32(1, m);
        mm_cfg_dequant_scale(*dequant);
        mm_cfg_basic(k, m, 64);
        for (int i = 0; i < full_num; ++i) {
            do_mac_mm<mac_type, uni_type, acc>(l1e_addr, l1d_addr, l1w_addr);
            l1w_addr += l1w_offset;
            l1e_addr += l1e_offset;
        }
        if (part_num > 0) {
            mm_cfg_basic(k, m, part_num);
            do_mac_mm<mac_type, uni_type, acc>(l1e_addr, l1d_addr, l1w_addr);
        }
        sdnn_unlock(MAC);
    }

    static __device__ inline void run_pair(int l1d_addr0,
            int l1w_addr0,
            int l1e_addr0,
            int l1d_addr1,
            int l1w_addr1,
            int l1e_addr1,
            int n,
            int k,
            float *dequant) {
        if (n < 1) {
            return;
        }
        int l1w_offset = l1dw_aligned_k_byte<mac_in_type>(k) << 6;
#if defined(__XPU3__)
        if (xpu_std::is_same<mac_type, int4_wo_int8>::value == true) {
            l1w_offset = l1dw_aligned_k_byte<mac_in_type>((k + 1) / 2) << 6;
        }
#endif
        int l1e_offset = l1e_block_size<uni_type>(1, 64);
        int full_num = div64(n);
        int part_num = mod64(n);

        sdnn_lock(MAC, 0);
        mm_cfg_stride_fp32(1, 1);
        mm_cfg_dequant_scale(*dequant);
        mm_cfg_basic(k, 1, 64);
        for (int i = 0; i < full_num; ++i) {
            do_mac_mm<mac_type, uni_type, acc>(l1e_addr0, l1d_addr0, l1w_addr0);
            do_mac_mm<mac_type, uni_type, acc>(l1e_addr1, l1d_addr1, l1w_addr1);
            l1w_addr0 += l1w_offset;
            l1w_addr1 += l1w_offset;
            l1e_addr0 += l1e_offset;
            l1e_addr1 += l1e_offset;
        }
        if (part_num > 0) {
            mm_cfg_basic(k, 1, part_num);
            do_mac_mm<mac_type, uni_type, acc>(l1e_addr0, l1d_addr0, l1w_addr0);
            do_mac_mm<mac_type, uni_type, acc>(l1e_addr1, l1d_addr1, l1w_addr1);
        }
        sdnn_unlock(MAC);
    }

    static __device__ inline void run_with_stride_m(int l1d_addr,
            int l1w_addr,
            int l1e_addr,
            int m,
            int n,
            int k,
            int stride_m,
            float *dequant) {
        if (m < 1) {
            return;
        }
        int l1w_offset = l1dw_aligned_k_byte<mac_in_type>(k) << 6;
#if defined(__XPU3__)
        if (xpu_std::is_same<mac_type, int4_wo_int8>::value == true) {
            l1w_offset = l1dw_aligned_k_byte<mac_in_type>((k + 1) / 2) << 6;
        }
#endif
        int l1e_offset = l1e_block_size<uni_type>(stride_m, 64); // mac_n_align_recommend::value = 64
        int full_num = div64(n);                                 // n / mac_n_align_recommend();
        int part_num = mod64(n);                                 // n % mac_n_align_recommend();

        sdnn_lock(MAC, 0);
        mm_cfg_stride_fp32(1, stride_m);
        mm_cfg_dequant_scale(*dequant);
        mm_cfg_basic(k, m, 64);
        for (int i = 0; i < full_num; ++i) {
            do_mac_mm<mac_type, uni_type, acc>(l1e_addr, l1d_addr, l1w_addr);
            l1w_addr += l1w_offset;
            l1e_addr += l1e_offset;
        }
        if (part_num > 0) {
            mm_cfg_basic(k, m, part_num);
            do_mac_mm<mac_type, uni_type, acc>(l1e_addr, l1d_addr, l1w_addr);
        }
        sdnn_unlock(MAC);
    }
    static __device__ inline void run_with_stride_k(int l1d_addr,
            int l1w_addr,
            int l1e_addr,
            int m,
            int n,
            int k,
            int stride_k,
            float *dequant,
            int weight = 0) {
        if (m < 1) {
            return;
        }
        constexpr int nbanks = unisram_2d_cfg<uni_type>::nbanks;
        int l1w_offset = l1dw_aligned_k_byte<mac_in_type>(stride_k) << 6;
        int l1e_offset = l1e_block_size<uni_type>(m, 64); // mac_n_align_recommend::value = 64
        int full_num = div64(n);                          // n / mac_n_align_recommend();
        int part_num = mod64(n);                          // n % mac_n_align_recommend();
        int full_m = div16(m);
        int part_m = mod16(m);

        sdnn_lock(MAC, weight);
        mm_cfg_l1w_stride_fp32(roundup_div(stride_k * sizeof(mac_in_type), 64), 1, m);
        mm_cfg_dequant_scale(*dequant);
        for (int mi = 0; mi < full_m; ++mi) {
            int l1w_tmp_addr = l1w_addr;
            int l1d_tmp_addr = l1d_addr + mi * 16 * roundup64(stride_k * sizeof(mac_in_type));
            int l1e_tmp_addr = l1e_addr + mi * 16 * nbanks * sizeof(uni_type);
            mm_cfg_basic(k, 16, 64);
            for (int i = 0; i < full_num; ++i) {
                do_mac_mm<mac_type, uni_type, acc>(l1e_tmp_addr, l1d_tmp_addr, l1w_tmp_addr);
                l1w_tmp_addr += l1w_offset;
                l1e_tmp_addr += l1e_offset;
            }
            if (part_num > 0) {
                mm_cfg_basic(k, 16, part_num);
                do_mac_mm<mac_type, uni_type, acc>(l1e_tmp_addr, l1d_tmp_addr, l1w_tmp_addr);
            }
        }
        if (part_m > 0) {
            int l1w_tmp_addr = l1w_addr;
            int l1d_tmp_addr = l1d_addr + full_m * 16 * roundup64(stride_k * sizeof(mac_in_type));
            int l1e_tmp_addr = l1e_addr + full_m * 16 * nbanks * sizeof(uni_type);
            mm_cfg_basic(k, part_m, 64);
            for (int i = 0; i < full_num; ++i) {
                do_mac_mm<mac_type, uni_type, acc>(l1e_tmp_addr, l1d_tmp_addr, l1w_tmp_addr);
                l1w_tmp_addr += l1w_offset;
                l1e_tmp_addr += l1e_offset;
            }
            if (part_num > 0) {
                mm_cfg_basic(k, part_m, part_num);
                do_mac_mm<mac_type, uni_type, acc>(l1e_tmp_addr, l1d_tmp_addr, l1w_tmp_addr);
            }
        }
        sdnn_unlock(MAC);
    }
};

template <typename data_type>
struct ew_driver {
    static __device__ inline void vv_add(int src0_addr,
            int src1_addr,
            int dst_addr,
            int m,
            int n,
            int src0_ldm,
            int src1_ldm) {
        sdnn_lock(EW, 0);
        ew_cfg_datatype(ew_type_trait<data_type>::datatype_cfg);
        ew_cfg_act_type(EW_NOACT);
        ew_cfg_stream_size(m);
        ew_cfg_vld_col(0, n - 1);
        ew_cfg_coeff_s((data_type)1.0f, (data_type)1.0f, (data_type)0.0f);
        ew_cfg_addr_offset(src0_ldm, src0_ldm, src1_ldm);
        ew_dsmadd((void *)dst_addr, (void *)src0_addr, (void *)src1_addr, EW_SRC1_VECTOR);
        ew_cfg_addr_offset(0, 0, 0);
        sdnn_unlock(EW);
    }
    static __device__ inline void vv_add(int src0_addr,
            int src1_addr,
            int dst_addr,
            int m,
            int n,
            bool enable_findmax = false) {
        sdnn_lock(EW, 0);
        ew_cfg_datatype(ew_type_trait<data_type>::datatype_cfg);
        ew_cfg_act_type(EW_NOACT);
        ew_cfg_do_findmax(enable_findmax);
        ew_cfg_stream_size(m);
        ew_cfg_vld_col(0, n - 1);
        ew_cfg_coeff_s((data_type)1.0f, (data_type)1.0f, (data_type)0.0f);
        ew_dsmadd((void *)dst_addr, (void *)src0_addr, (void *)src1_addr, EW_SRC1_VECTOR);
        ew_cfg_do_findmax(0);
        sdnn_unlock(EW);
    }
    static __device__ inline void vv_scalar_add(int src0_addr,
            int src1_addr,
            int dst_addr,
            int m,
            int n,
            data_type alpha = (data_type)1.0f,
            data_type beta = (data_type)1.0f,
            bool enable_findmax = false) {
        sdnn_lock(EW, 0);
        ew_cfg_datatype(ew_type_trait<data_type>::datatype_cfg);
        ew_cfg_act_type(EW_NOACT);
        ew_cfg_do_findmax(enable_findmax);
        ew_cfg_stream_size(m);
        ew_cfg_vld_col(0, n - 1);
        ew_cfg_coeff_s((data_type)alpha, (data_type)beta, (data_type)0.0f);
        ew_dsmadd((void *)dst_addr, (void *)src0_addr, (void *)src1_addr, EW_SRC1_VECTOR);
        ew_cfg_do_findmax(0);
        sdnn_unlock(EW);
    }
    static __device__ inline void vv_vector_add(int src0_addr,
            int src1_addr,
            int dst_addr,
            int m,
            int n,
            int vec0_addr = 0,
            int vec1_addr = 0,
            bool enable_findmax = false) {
        constexpr int nbanks = unisram_2d_cfg<data_type>::nbanks;
        int scale_offset = element_len<data_type>(nbanks);
        int vector_offset = scale_offset * m;
        int full_num = n / nbanks;
        int part_num = n % nbanks;
        sdnn_lock(EW, 0);
        ew_cfg_datatype(ew_type_trait<data_type>::datatype_cfg);
        ew_cfg_act_type(EW_NOACT);
        ew_cfg_do_findmax(enable_findmax);
        ew_cfg_stream_size(m);
        ew_cfg_vld_col(0, nbanks - 1);
        for (int i = 0; i < full_num; i++) {
            ew_cfg_coeff((void *)vec0_addr, (void *)vec1_addr, (data_type)0.0f);
            ew_dsmadd(dst_addr, src0_addr, src1_addr, EW_SRC1_VECTOR);
            src0_addr += vector_offset;
            src1_addr += vector_offset;
            dst_addr += vector_offset;
            vec0_addr += scale_offset;
            vec1_addr += scale_offset;
        }
        if (part_num > 0) {
            ew_cfg_vld_col(0, part_num - 1);
            ew_cfg_coeff((void *)vec0_addr, (void *)vec1_addr, (data_type)0.0f);
            ew_dsmadd(dst_addr, src0_addr, src1_addr, EW_SRC1_VECTOR);
        }
        ew_cfg_do_findmax(0);
        sdnn_unlock(EW);
    }
    static __device__ inline void vv_mul(int src0_addr,
            int src1_addr,
            int dst_addr,
            int m,
            int n,
            int src0_ldm,
            int src1_ldm) {
        sdnn_lock(EW, 0);
        ew_cfg_datatype(ew_type_trait<data_type>::datatype_cfg);
        ew_cfg_act_type(EW_NOACT);
        ew_cfg_stream_size(m);
        ew_cfg_vld_col(0, n - 1);
        ew_cfg_coeff_s((data_type)0.0f, (data_type)0.0f, (data_type)1.0f);
        ew_cfg_addr_offset(src0_ldm, src0_ldm, src1_ldm);
        ew_dsmul((void *)dst_addr, (void *)src0_addr, (void *)src1_addr, EW_SRC1_VECTOR);
        ew_cfg_addr_offset(0, 0, 0);
        sdnn_unlock(EW);
    }

    static __device__ inline void vv_mul_with_ldm(int src0_addr,
            int src1_addr,
            int dst_addr,
            int m,
            int n,
            int src0_ldm,
            int src1_ldm = 0,
            bool enable_findmax = false,
            float scale = 1.0f) {
        sdnn_lock(EW, 0);
        ew_cfg_datatype(ew_type_trait<data_type>::datatype_cfg);
        ew_cfg_act_type(EW_NOACT);
        ew_cfg_do_findmax(enable_findmax);
        ew_cfg_stream_size(m);
        ew_cfg_vld_col(0, n - 1);
        ew_cfg_coeff_s((data_type)0.0f, (data_type)0.0f, (data_type)scale);
        ew_cfg_addr_offset(0, src0_ldm, src1_ldm);
        ew_dsmul((void *)dst_addr, (void *)src0_addr, (void *)src1_addr, EW_SRC1_VECTOR);
        ew_cfg_addr_offset(0, 0, 0);
        ew_cfg_do_findmax(0);
        sdnn_unlock(EW);
    }

    static __device__ inline void vv_mul(int src0_addr,
            int src1_addr,
            int dst_addr,
            int m,
            int n,
            bool enable_findmax = false,
            float scale = 1.0f) {
        sdnn_lock(EW, 0);
        ew_cfg_datatype(ew_type_trait<data_type>::datatype_cfg);
        ew_cfg_act_type(EW_NOACT);
        ew_cfg_do_findmax(enable_findmax);
        ew_cfg_stream_size(m);
        ew_cfg_vld_col(0, n - 1);
        ew_cfg_coeff_s((data_type)0.0f, (data_type)0.0f, (data_type)scale);
        ew_dsmul((void *)dst_addr, (void *)src0_addr, (void *)src1_addr, EW_SRC1_VECTOR);
        ew_cfg_do_findmax(0);
        sdnn_unlock(EW);
    }
    static __device__ inline void vv_sub(int src0_addr,
            int src1_addr,
            int dst_addr,
            int m,
            int n,
            bool enable_findmax = false) {
        sdnn_lock(EW, 0);
        ew_cfg_datatype(ew_type_trait<data_type>::datatype_cfg);
        ew_cfg_act_type(EW_NOACT);
        ew_cfg_do_findmax(enable_findmax);
        ew_cfg_stream_size(m);
        ew_cfg_vld_col(0, n - 1);
        ew_cfg_coeff_s((data_type)1.0f, (data_type)-1.0f, (data_type)0.0f);
        ew_dsmadd((void *)dst_addr, (void *)src0_addr, (void *)src1_addr, EW_SRC1_VECTOR);
        ew_cfg_do_findmax(0);
        sdnn_unlock(EW);
    }
    static __device__ inline void v_add(float bias, int src_addr, int dst_addr, int m, int n) {
        sdnn_lock(EW, 0);
        ew_cfg_datatype(ew_type_trait<data_type>::datatype_cfg);
        ew_cfg_act_type(EW_NOACT);
        ew_cfg_stream_size(m);
        ew_cfg_vld_col(0, n - 1);
        ew_cfg_coeff_s((data_type)bias, (data_type)0.0f, (data_type)0.0f);
        ew_hp_ssadd((void *)dst_addr, (void *)src_addr);
        sdnn_unlock(EW);
    }
    static __device__ inline void v_mul(float scale, int src_addr, int dst_addr, int m, int n,
            bool enable_findmax = false) {
        sdnn_lock(EW, 0);
        ew_cfg_datatype(ew_type_trait<data_type>::datatype_cfg);
        ew_cfg_act_type(EW_NOACT);
        ew_cfg_do_findmax(enable_findmax);
        ew_cfg_stream_size(m);
        ew_cfg_vld_col(0, n - 1);
        ew_cfg_coeff_s((data_type)scale, (data_type)0.0f, (data_type)0.0f);
        ew_hp_ssmul((void *)dst_addr, (void *)src_addr);
        ew_cfg_do_findmax(0);
        sdnn_unlock(EW);
    }
    static __device__ inline void sv_mul(int src0_addr, int src1_addr, int dst_addr, int m, int n, bool enable_findmax = false) {
        constexpr int nbanks = unisram_2d_cfg<data_type>::nbanks;
        int scale_offset = element_len<data_type>(nbanks);
        int vector_offset = scale_offset * m;
        int full_num = n / nbanks;
        int part_num = n % nbanks;
        sdnn_lock(EW, 0);
        ew_cfg_datatype(ew_type_trait<data_type>::datatype_cfg);
        ew_cfg_act_type(EW_NOACT);
        ew_cfg_stream_size(m);
        ew_cfg_vld_col(0, nbanks - 1);
        ew_cfg_do_findmax(enable_findmax);
        for (int i = 0; i < full_num; i++) {
            ew_cfg_coeff((data_type *)src0_addr, (data_type)0.0f, (data_type)0.0f);
            // ew_dsmadd((void *)dst_addr, (void *)src1_addr, (void *)src1_addr, EW_SRC1_VECTOR);
            ew_hp_ssmul(dst_addr, src1_addr);
            src0_addr += scale_offset;
            src1_addr += vector_offset;
            dst_addr += vector_offset;
        }
        if (part_num > 0) {
            ew_cfg_vld_col(0, part_num - 1);
            ew_cfg_coeff((data_type *)src0_addr, (data_type)0.0f, (data_type)0.0f);
            // ew_dsmadd((void *)dst_addr, (void *)src1_addr, (void *)src1_addr, EW_SRC1_VECTOR);
            ew_hp_ssmul(dst_addr, src1_addr);
        }
        ew_cfg_do_findmax(0);
        sdnn_unlock(EW);
    }
    static __device__ inline void sv_mul_with_scalar_stride(int src0_addr,
            int src1_addr,
            int dst_addr,
            int m,
            int n,
            int src0_ldm,
            bool enable_findmax = false) {
        constexpr int nbanks = unisram_2d_cfg<data_type>::nbanks;
        int scale_offset = element_len<data_type>(nbanks);
        int scalar_offset = scale_offset * src0_ldm;
        int vector_offset = scale_offset * m;
        int full_num = n / nbanks;
        int part_num = n % nbanks;
        sdnn_lock(EW, 0);
        ew_cfg_datatype(ew_type_trait<data_type>::datatype_cfg);
        ew_cfg_act_type(EW_NOACT);
        ew_cfg_stream_size(m);
        ew_cfg_vld_col(0, nbanks - 1);
        ew_cfg_do_findmax(enable_findmax);
        for (int i = 0; i < full_num; i++) {
            ew_cfg_coeff((data_type *)src0_addr, (data_type)0.0f, (data_type)0.0f);
            ew_hp_ssmul(dst_addr, src1_addr);
            src0_addr += scalar_offset;
            src1_addr += vector_offset;
            dst_addr += vector_offset;
        }
        if (part_num > 0) {
            ew_cfg_vld_col(0, part_num - 1);
            ew_cfg_coeff((data_type *)src0_addr, (data_type)0.0f, (data_type)0.0f);
            ew_hp_ssmul(dst_addr, src1_addr);
        }
        ew_cfg_do_findmax(0);
        sdnn_unlock(EW);
    }
    static __device__ inline void sv_mul_with_stride_m(int src0_addr,
            int src1_addr,
            int dst_addr,
            int m,
            int n,
            int src1_ldm,
            bool enable_findmax = false) {
        constexpr int nbanks = unisram_2d_cfg<data_type>::nbanks;
        int scale_offset = element_len<data_type>(nbanks);
        int vector_offset = scale_offset * src1_ldm;
        int full_num = n / nbanks;
        int part_num = n % nbanks;
        sdnn_lock(EW, 0);
        ew_cfg_datatype(ew_type_trait<data_type>::datatype_cfg);
        ew_cfg_act_type(EW_NOACT);
        ew_cfg_stream_size(m);
        ew_cfg_vld_col(0, nbanks - 1);
        ew_cfg_do_findmax(enable_findmax);
        for (int i = 0; i < full_num; i++) {
            ew_cfg_coeff((data_type *)src0_addr, (data_type)0.0f, (data_type)0.0f);
            ew_hp_ssmul(dst_addr, src1_addr);
            src0_addr += scale_offset;
            dst_addr += vector_offset;
            src1_addr += vector_offset;
        }
        if (part_num > 0) {
            ew_cfg_vld_col(0, part_num - 1);
            ew_cfg_coeff((data_type *)src0_addr, (data_type)0.0f, (data_type)0.0f);
            ew_hp_ssmul(dst_addr, src1_addr);
        }
        ew_cfg_do_findmax(0);
        sdnn_unlock(EW);
    }
    static __device__ inline void sv_add_with_stride_m(int src0_addr,
            int src1_addr,
            int dst_addr,
            int m,
            int n,
            int src1_ldm) {
        constexpr int nbanks = unisram_2d_cfg<data_type>::nbanks;
        int scale_offset = element_len<data_type>(nbanks);
        int vector_offset = scale_offset * src1_ldm;
        int full_num = n / nbanks;
        int part_num = n % nbanks;
        sdnn_lock(EW, 0);
        ew_cfg_datatype(ew_type_trait<data_type>::datatype_cfg);
        ew_cfg_act_type(EW_NOACT);
        ew_cfg_stream_size(m);
        ew_cfg_vld_col(0, nbanks - 1);
        for (int i = 0; i < full_num; i++) {
            ew_cfg_coeff((data_type *)src0_addr, (data_type)0.0f, (data_type)0.0f);
            ew_hp_ssadd((void*)dst_addr, (void*)src1_addr);
            src0_addr += scale_offset;
            dst_addr += vector_offset;
            src1_addr += vector_offset;
        }
        if (part_num > 0) {
            ew_cfg_vld_col(0, part_num - 1);
            ew_cfg_coeff((data_type *)src0_addr, (data_type)0.0f, (data_type)0.0f);
            ew_hp_ssadd((void*)dst_addr, (void*)src1_addr);
        }
        sdnn_unlock(EW);
    }
    static __device__ inline void sv_div_findmax(int src0_addr,
            int src1_addr,
            int dst_addr,
            int m,
            int n,
            bool enable_findmax = true) {
        constexpr int nbanks = unisram_2d_cfg<data_type>::nbanks;
        int scale_offset = element_len<data_type>(nbanks);
        int vector_offset = scale_offset * m;
        int full_num = n / nbanks;
        int part_num = n % nbanks;
        sdnn_lock(EW, 0);
        ew_cfg_datatype(ew_type_trait<data_type>::datatype_cfg);
        ew_cfg_do_findmax(enable_findmax);
        ew_cfg_act_type(EW_NOACT);
        ew_cfg_stream_size(m);
        ew_cfg_vld_col(0, nbanks - 1);
        for (int i = 0; i < full_num; i++) {
            ew_cfg_coeff_nlf_v((void*)src0_addr, 0);
            ew_hp_ssmul(dst_addr, src1_addr);
            src0_addr += scale_offset;
            src1_addr += vector_offset;
            dst_addr += vector_offset;
        }
        if (part_num > 0) {
            ew_cfg_vld_col(0, part_num - 1);
            ew_cfg_coeff_nlf_v((void*)src0_addr, 0);
            ew_hp_ssmul(dst_addr, src1_addr);
        }
        ew_cfg_do_findmax(0);
        sdnn_unlock(EW);
    }
    static __device__ inline void vs_div_findmax(int src_addr,
            int scalar_addr,
            int dst_addr,
            int m,
            int n,
            int src_ldm,
            int dst_ldm,
            int scalar_offset = -1) {
        constexpr int nbanks = unisram_2d_cfg<data_type>::nbanks;
        int row_offset = element_len<data_type>(nbanks);
        scalar_offset = (scalar_offset == -1) ? row_offset : scalar_offset;
        int src_offset = src_ldm * row_offset;
        int dst_offset = dst_ldm * row_offset;
        int full_num = n / nbanks;
        int part_num = n % nbanks;
        sdnn_lock(EW, 0);
        ew_cfg_datatype(ew_type_trait<data_type>::datatype_cfg);
        ew_cfg_do_findmax(1);
        ew_cfg_act_type(EW_NOACT);
        ew_cfg_stream_size(m);
        ew_cfg_vld_col(0, nbanks - 1);
        for (int i = 0; i < full_num; i++) {
            ew_cfg_coeff_nlf_v((void*)scalar_addr, 0);
            ew_hp_ssmul(dst_addr, src_addr);
            src_addr += src_offset;
            scalar_addr += scalar_offset;
            dst_addr += dst_offset;
        }
        if (part_num > 0) {
            ew_cfg_vld_col(0, part_num - 1);
            ew_cfg_coeff_nlf_v((void*)scalar_addr, 0);
            ew_hp_ssmul(dst_addr, src_addr);
        }
        ew_cfg_do_findmax(0);
        sdnn_unlock(EW);
    }

    static __device__ inline void vv_max(int src0_addr, int src1_addr, int dst_addr, int m, int n) {
        sdnn_lock(EW, 0);
        ew_cfg_datatype(ew_type_trait<data_type>::datatype_cfg);
        ew_cfg_act_type(EW_NOACT);
        ew_cfg_stream_size(m);
        ew_cfg_vld_col(0, n - 1);
        ew_dscmpnsel((void *)dst_addr, (void *)src0_addr, (void *)src1_addr, EW_CMPNSEL_MAX_VV);
        sdnn_unlock(EW);
    }

    // get max from scalar vs vector
    static __device__ inline void sv_max(float scalar, int src_addr, int dst_addr, int m, int n) {
        sdnn_lock(EW, 0);
        ew_cfg_datatype(ew_type_trait<data_type>::datatype_cfg);
        ew_cfg_act_type(EW_NOACT);
        ew_cfg_stream_size(m);
        ew_cfg_vld_col(0, n - 1);
        ew_cfg_coeff_s((data_type)scalar, (data_type)0.0f, (data_type)0.0f);
        ew_dscmpnsel((void *)dst_addr, (void *)src_addr, (void *)src_addr, EW_CMPNSEL_MAX_SV);
        sdnn_unlock(EW);
    }

    static __device__ inline void reduce_max(int src_addr, int dst_addr, int m, int n) {
        sdnn_lock(EW, 0);
        ew_cfg_datatype(ew_type_trait<data_type>::datatype_cfg);
        ew_cfg_act_type(EW_NOACT);
        ew_cfg_stream_size(m);
        ew_cfg_vld_col(0, n - 1);
        if (m == 1) {
            ew_cfg_coeff_s((data_type)0.0f, (data_type)0.0f, (data_type)0.0f);
            ew_hp_ssadd((void *)dst_addr, (void *)src_addr);
        } else {
            ew_hp_ssreduce((void *)dst_addr, (void *)src_addr, EW_REDUCE_MAX);
        }
        sdnn_unlock(EW);
    }

    static __device__ inline void reduce_sum(int src_addr, int dst_addr, int m, int n, int ldm = 0) {
        sdnn_lock(EW, 0);
        ew_cfg_datatype(ew_type_trait<data_type>::datatype_cfg);
        ew_cfg_act_type(EW_NOACT);
        ew_cfg_stream_size(m);
        ew_cfg_vld_col(0, n - 1);
        ew_cfg_addr_offset(0, ldm, 0);
        if (m == 1) {
            ew_cfg_coeff_s((data_type)0.0f, (data_type)0.0f, (data_type)0.0f);
            ew_hp_ssadd((void *)dst_addr, (void *)src_addr);
        } else {
            ew_ssreduce((void *)dst_addr, (void *)src_addr, EW_REDUCE_SUM);
        }
        ew_cfg_addr_offset(0, 0, 0);
        sdnn_unlock(EW);
    }

    static __device__ inline void reduce_sum_with_dst_stride(
            int src_addr, int dst_addr, int m, int n, int dst_ldm, int src_ldm = 0) {
        sdnn_lock(EW, 0);
        ew_cfg_datatype(ew_type_trait<data_type>::datatype_cfg);
        ew_cfg_act_type(EW_NOACT);
        ew_cfg_stream_size(m);
        ew_cfg_vld_col(0, n - 1);
        ew_cfg_addr_offset(dst_ldm, src_ldm, 0);
        if (m == 1) {
            ew_cfg_coeff_s((data_type)0.0f, (data_type)0.0f, (data_type)0.0f);
            ew_hp_ssadd((void *)dst_addr, (void *)src_addr);
        } else {
            ew_ssreduce((void *)dst_addr, (void *)src_addr, EW_REDUCE_SUM);
        }
        ew_cfg_addr_offset(0, 0, 0);
        sdnn_unlock(EW);
    }

    static __device__ inline void vv_sub_exp(int src0_addr,
            int src1_addr,
            int dst_addr,
            int m,
            int n,
            EW_ACTIVATION_TYPE act_type,
            float alpha = 1.0f,
            float beta = 1.0f) {
        sdnn_lock(EW, 0);
        ew_cfg_datatype(ew_type_trait<data_type>::datatype_cfg);
        ew_cfg_act_type(act_type);
        ew_cfg_stream_size(m);
        ew_cfg_vld_col(0, n - 1);
        ew_cfg_coeff_s((data_type)(alpha), (data_type)(-beta), (data_type)0.0f);
        ew_dsmadd((void *)dst_addr, (void *)src0_addr, (void *)src1_addr, EW_SRC1_VECTOR);
        sdnn_unlock(EW);
    }

    static __device__ inline void vv_sub_exp_offset(int src0_addr,
            int src1_addr,
            int dst_addr,
            int m,
            int n,
            EW_ACTIVATION_TYPE act_type,
            float alpha = 1.0f,
            float beta = 1.0f,
            int src0_offset = 0,
            int src1_offset = 0,
            int dst_offset = 0) {
        sdnn_lock(EW, 0);
        ew_cfg_datatype(ew_type_trait<data_type>::datatype_cfg);
        ew_cfg_act_type(act_type);
        ew_cfg_stream_size(m);
        ew_cfg_addr_offset(dst_offset, src0_offset, src1_offset);
        ew_cfg_vld_col(0, n - 1);
        ew_cfg_coeff_s((data_type)(alpha), (data_type)(-beta), (data_type)0.0f);
        ew_dsmadd((void *)dst_addr, (void *)src0_addr, (void *)src1_addr, EW_SRC1_VECTOR);
        ew_cfg_addr_offset(0, 0, 0);
        sdnn_unlock(EW);
    }


    static __device__ inline void vs_sub_exp(int src0_addr,
            int src1_addr,
            int dst_addr,
            int m,
            int n,
            EW_ACTIVATION_TYPE act_type,
            float alpha = 1.0f,
            float beta = 1.0f,
            float gamma = 0.0f) {
        sdnn_lock(EW, 0);
        ew_cfg_datatype(ew_type_trait<data_type>::datatype_cfg);
        ew_cfg_act_type(act_type);
        ew_cfg_stream_size(m);
        ew_cfg_vld_col(0, n - 1);
        ew_cfg_coeff_s((data_type)alpha, (data_type)(-beta), (data_type)gamma);
        ew_dsmadd((void *)dst_addr, (void *)src0_addr, (void *)src1_addr, EW_SRC1_SCALAR);
        sdnn_unlock(EW);
    }

    static __device__ inline void vs_sub_exp_with_scalar_ldm(int src0_addr,
            int src1_addr,
            int dst_addr,
            int m,
            int n,
            int src1_ldm,
            EW_ACTIVATION_TYPE act_type,
            float alpha = 1.0f,
            float beta = 1.0f) {
        constexpr int nbanks = unisram_2d_cfg<data_type>::nbanks;
        int scale_offset = element_len<data_type>(nbanks);
        int scalar_offset = scale_offset * src1_ldm;
        int vector_offset = scale_offset * m;
        int full_num = n / nbanks;
        int part_num = n % nbanks;
        sdnn_lock(EW, 0);
        ew_cfg_datatype(ew_type_trait<data_type>::datatype_cfg);
        ew_cfg_act_type(act_type);
        ew_cfg_stream_size(m);
        ew_cfg_vld_col(0, nbanks - 1);
        ew_cfg_coeff_s((data_type)alpha, (data_type)(-beta), (data_type)0.0f);
        for (int i = 0; i < full_num; i++) {
            ew_dsmadd((void *)dst_addr, (void *)src0_addr, (void *)src1_addr, EW_SRC1_SCALAR);
            src0_addr += vector_offset;
            src1_addr += scalar_offset;
            dst_addr += vector_offset;
        }
        if (part_num > 0) {
            ew_cfg_vld_col(0, part_num - 1);
            ew_dsmadd((void *)dst_addr, (void *)src0_addr, (void *)src1_addr, EW_SRC1_SCALAR);
        }
        sdnn_unlock(EW);
    }

    // dst{m, n} = relu(src1{m, n} - src0{1, n})
    static __device__ inline void vs_sub_relu(int src0_addr,
            int src1_addr,
            int dst_addr,
            int m,
            int n,
            EW_ACTIVATION_TYPE act_type) {
        constexpr int nbanks = unisram_2d_cfg<data_type>::nbanks;
        int scale_offset = element_len<data_type>(nbanks);
        int vector_offset = scale_offset * m;
        int full_num = n / nbanks;
        int part_num = n % nbanks;
        int src0_temp_addr = src0_addr;
        sdnn_lock(EW, 0);
        ew_cfg_datatype(ew_type_trait<data_type>::datatype_cfg);

        ew_cfg_act_type(EW_NOACT);
        ew_cfg_stream_size(1);
        ew_cfg_vld_col(0, n - 1);
        ew_cfg_coeff_s((data_type)-1.0f, (data_type)0.0f, (data_type)0.0f);
        ew_hp_ssmul((void *)src0_temp_addr, (void *)src0_addr);

        ew_cfg_act_type(act_type);
        ew_cfg_stream_size(m);
        ew_cfg_vld_col(0, nbanks - 1);
        for (int i = 0; i < full_num; i++) {
            ew_cfg_coeff((data_type *)src0_addr, (data_type)0.0f, (data_type)0.0f);
            ew_hp_ssadd((void*)dst_addr, (void*)src1_addr);
            src0_addr += scale_offset;
            dst_addr += vector_offset;
            src1_addr += vector_offset;
        }
        if (part_num > 0) {
            ew_cfg_vld_col(0, part_num - 1);
            ew_cfg_coeff((data_type *)src0_addr, (data_type)0.0f, (data_type)0.0f);
            ew_hp_ssadd((void*)dst_addr, (void*)src1_addr);
        }
        ew_cfg_stream_size(1);
        ew_cfg_vld_col(0, n - 1);
        ew_cfg_act_type(EW_NOACT);
        ew_cfg_coeff_s((data_type)-1.0f, (data_type)0.0f, (data_type)0.0f);
        ew_hp_ssmul((void *)src0_temp_addr, (void *)src0_temp_addr);

        sdnn_unlock(EW);
    }
    static __device__ inline void v_sub_exp(int src_addr,
            int dst_addr,
            int m,
            int n,
            EW_ACTIVATION_TYPE act_type,
            float bias,
            float alpha = 1.0f) {
        sdnn_lock(EW, 0);
        ew_cfg_datatype(ew_type_trait<data_type>::datatype_cfg);
        ew_cfg_act_type(act_type);
        ew_cfg_stream_size(m);
        ew_cfg_vld_col(0, n - 1);
        ew_cfg_coeff_s((data_type)alpha, (data_type)0.0f, (data_type)(-alpha * bias));
        ew_dsmadd((void *)dst_addr, (void *)src_addr, (void *)src_addr, 0);
        sdnn_unlock(EW);
    }
    static __device__ inline void sv_sub_exp(int src_addr,
            int dst_addr,
            int m,
            int n,
            EW_ACTIVATION_TYPE act_type,
            float bias,
            float alpha = 1.0f) {
        sdnn_lock(EW, 0);
        ew_cfg_datatype(ew_type_trait<data_type>::datatype_cfg);
        ew_cfg_act_type(act_type);
        ew_cfg_stream_size(m);
        ew_cfg_vld_col(0, n - 1);
        ew_cfg_coeff_s((data_type)(-alpha), (data_type)0.0f, (data_type)(bias));
        ew_dsmadd((void *)dst_addr, (void *)src_addr, (void *)src_addr, 0);
        sdnn_unlock(EW);
    }
    static __device__ inline void vs_sub_exp_and_reduce_sum(int vector_src_addr,
            int scalar_src_addr,
            int vector_dst_addr,
            int scalar_dst_addr,
            int m,
            int n,
            EW_ACTIVATION_TYPE act_type) {
        constexpr int nbanks = unisram_2d_cfg<data_type>::nbanks;
        int scale_offset = element_len<data_type>(nbanks);
        int vector_offset = scale_offset * m;
        int full_num = n / nbanks;
        int part_num = n % nbanks;
        int vector_dst_temp = vector_dst_addr;

        sdnn_lock(EW, 0);
        ew_cfg_datatype(ew_type_trait<data_type>::datatype_cfg);
        ew_cfg_act_type(EW_NOACT);
        ew_cfg_stream_size(m);
        ew_cfg_vld_col(0, nbanks - 1);
        for (int i = 0; i < full_num; i++) {
            ew_cfg_coeff0_v_neg((void *)scalar_src_addr, 0.f, 0.f);
            ew_hp_ssadd((void *)vector_dst_temp, (void *)vector_src_addr);
            scalar_src_addr += scale_offset;
            vector_src_addr += vector_offset;
            vector_dst_temp += vector_offset;
        }
        if (part_num > 0) {
            ew_cfg_vld_col(0, part_num - 1);
            ew_cfg_coeff0_v_neg((void *)scalar_src_addr, 0.f, 0.f);
            ew_hp_ssadd((void *)vector_dst_temp, (void *)vector_src_addr);
        }

        ew_cfg_vld_col(0, n - 1);
        ew_cfg_act_type(act_type);
        if (m == 1) {
            ew_cfg_coeff_s((data_type)1.0f, (data_type)0.0f, (data_type)0.0f);
            ew_dsmadd((void *)vector_dst_addr, (void *)vector_dst_addr, (void *)vector_dst_addr, EW_SRC1_VECTOR);
            ew_cfg_act_type(EW_NOACT);
            ew_cfg_coeff_s((data_type)0.0f, (data_type)0.0f, (data_type)0.0f);
            ew_hp_ssadd((void *)scalar_dst_addr, (void *)vector_dst_addr);
        } else {
            int output_offset = (vector_dst_addr - scalar_dst_addr) / 128;
            ew_cfg_lut_act_fusion_pos(1);
            ew_cfg_inter_res_out(1, output_offset);
            ew_ssreduce((void *)scalar_dst_addr, (void *)vector_dst_addr, EW_REDUCE_SUM);
            ew_cfg_lut_act_fusion_pos(0);
            ew_cfg_inter_res_out(0, 0);
        }
        sdnn_unlock(EW);
    }

    static __device__ inline void vs_sub_exp_and_reduce_sum_al_be(int vector_src_addr,
            int scalar_src_addr,
            int vector_dst_addr,
            int scalar_dst_addr,
            int m,
            int n,
            EW_ACTIVATION_TYPE act_type,
            float alpha = 1.0f,
            float beta = 1.0f) {
        constexpr int nbanks = unisram_2d_cfg<data_type>::nbanks;
        int scale_offset = element_len<data_type>(nbanks);
        int vector_offset = scale_offset * m;
        int full_num = n / nbanks;
        int part_num = n % nbanks;
        int vector_dst_temp = vector_dst_addr;

        sdnn_lock(EW, 0);
        ew_cfg_datatype(ew_type_trait<data_type>::datatype_cfg);
        ew_cfg_act_type(EW_NOACT);
        ew_cfg_stream_size(m);
        ew_cfg_vld_col(0, nbanks - 1);
        for (int i = 0; i < full_num; i++) {
            ew_cfg_coeff_s((data_type)alpha, (data_type)(-beta), (data_type)0.0f);
            ew_dsmadd((void *)vector_dst_temp, (void *)vector_src_addr, (void *)scalar_src_addr, EW_SRC1_SCALAR);
            scalar_src_addr += scale_offset;
            vector_src_addr += vector_offset;
            vector_dst_temp += vector_offset;
        }
        if (part_num > 0) {
            ew_cfg_vld_col(0, part_num - 1);
            ew_cfg_coeff_s((data_type)alpha, (data_type)(-beta), (data_type)0.0f);
            ew_dsmadd((void *)vector_dst_temp, (void *)vector_src_addr, (void *)scalar_src_addr, EW_SRC1_SCALAR);
        }

        ew_cfg_vld_col(0, n - 1);
        ew_cfg_act_type(act_type);
        if (m == 1) {
            ew_cfg_coeff_s((data_type)1.0f, (data_type)0.0f, (data_type)0.0f);
            ew_dsmadd((void *)vector_dst_addr, (void *)vector_dst_addr, (void *)vector_dst_addr, EW_SRC1_VECTOR);
            ew_cfg_act_type(EW_NOACT);
            ew_cfg_coeff_s((data_type)0.0f, (data_type)0.0f, (data_type)0.0f);
            ew_hp_ssadd((void *)scalar_dst_addr, (void *)vector_dst_addr);
        } else {
            int output_offset = (vector_dst_addr - scalar_dst_addr) / 128;
            ew_cfg_lut_act_fusion_pos(1);
            ew_cfg_inter_res_out(1, output_offset);
            ew_ssreduce((void *)scalar_dst_addr, (void *)vector_dst_addr, EW_REDUCE_SUM);
            ew_cfg_lut_act_fusion_pos(0);
            ew_cfg_inter_res_out(0, 0);
        }
        sdnn_unlock(EW);
    }

    static __device__ inline void selt(int src0_addr, int src1_addr, int dst_addr, int m, int n, float dropout_ratio) {
        // float real_dropout_ratio = dropout_ratio * 2.0f - 1.0f - 1e-4;
        float real_dropout_ratio = dropout_ratio * 2.0f - 1.0f;
        float select_min = real_dropout_ratio;
        float negative_infinity = 0.0f;

        sdnn_lock(EW, 0);
        ew_cfg_datatype(ew_type_trait<data_type>::datatype_cfg);
        ew_cfg_act_type(EW_NOACT);
        ew_cfg_stream_size(m);
        ew_cfg_col_size(n);
        ew_cfg_select_range((data_type)(select_min), (data_type)(0.0f));
        ew_cfg_coeff_s((data_type)(negative_infinity), (data_type)(0.0f), (data_type)(0.0f));
        // if 满足条件[i]则 dst[i] = data0[i], 否则 dst[i] = data1[i]
        // data0 来自 src1(qk_softmax)向量; data1 来自输入coeff0,
        // 条件[i]: src0[i](随机数) >= select_min
        ew_dsselect((void *)dst_addr, (void *)src0_addr, (void *)src1_addr, 8);
        sdnn_unlock(EW);
    }

    static __device__ inline void select_lut(int src0_addr,
            int src1_addr,
            int dst_addr,
            int row_num,
            int col_num,
            data_type coffe0,
            data_type coffe1,
            data_type coffe2,
            data_type select_min,
            data_type select_max,
            int mode,
            bool enable_findmax = false,
            int act_type = 0) {
        sdnn_lock(EW, 0);
        ew_cfg_datatype(ew_type_trait<data_type>::datatype_cfg);
        // ew_cfg_act_type(act_type);
        ew_cfg_stream_size(row_num);
        ew_cfg_col_size(col_num);
        ew_cfg_select_range((data_type)(select_min), (data_type)(select_max));
        ew_cfg_coeff_s((data_type)(coffe0), (data_type)(coffe1), (data_type)(coffe2));
        ew_dsselect((void *)dst_addr, (void *)src0_addr, (void *)src1_addr, mode);
        sdnn_unlock(EW);
    }
    static __device__ inline void copy(int src_addr, int dst_addr, int m, int n) {
        sdnn_lock(EW, 0);
        ew_cfg_datatype(ew_type_trait<data_type>::datatype_cfg);
        ew_cfg_act_type(EW_NOACT);
        ew_cfg_stream_size(m);
        ew_cfg_vld_col(0, n - 1);
        ew_cfg_coeff_s((data_type)0.0f, (data_type)0.0f, (data_type)0.0f);
        ew_hp_ssadd((void *)dst_addr, (void *)src_addr);
        sdnn_unlock(EW);
    }
    static __device__ inline void copy_mat_n_row(int src_mat_addr,
            int dst_mat_addr,
            int src_row,
            int src_col,
            int src_start_row_id,
            int dst_row) {
        constexpr int nbanks = unisram_2d_cfg<data_type>::nbanks;
        int src_mat_start_addr = src_mat_addr + src_start_row_id * nbanks * sizeof(data_type);

        sdnn_lock(EW, 0);
        ew_cfg_datatype(ew_type_trait<data_type>::datatype_cfg);
        ew_cfg_act_type(EW_NOACT);
        ew_cfg_stream_size(1);
        ew_cfg_vld_col(0, src_col - 1);
        ew_cfg_coeff_s((data_type)0.0f, (data_type)0.0f, (data_type)0.0f);
        ew_cfg_addr_offset(dst_row, src_row, 0);
        ew_hp_ssadd((void *)dst_mat_addr, (void *)src_mat_start_addr);
        ew_cfg_addr_offset(0, 0, 0);
        sdnn_unlock(EW);
    }

    static __device__ inline void copy_mat(int src_mat_addr,
            int dst_mat_addr,
            int src_row,
            int src_col,
            int src_start_row_id,
            int dst_row,
            float alpha = 1.0f) {
        constexpr int nbanks = unisram_2d_cfg<data_type>::nbanks;
        int src_offset = src_row;
        int dst_offset = dst_row;
        int src_mat_start_addr = src_mat_addr + src_start_row_id * nbanks * sizeof(data_type);

        sdnn_lock(EW, 0);
        ew_cfg_datatype(ew_type_trait<data_type>::datatype_cfg);
        ew_cfg_act_type(EW_NOACT);
        ew_cfg_stream_size(1);
        ew_cfg_vld_col(0, src_col - 1);
        ew_cfg_addr_offset(dst_row, src_row, 0);
        ew_cfg_coeff_s((data_type)(alpha), (data_type)0.0f, (data_type)0.0f);
        ew_hp_ssmul((void *)dst_mat_addr, (void *)src_mat_start_addr);
        ew_cfg_addr_offset(0, 0, 0);
        sdnn_unlock(EW);
    }

    static __device__ inline void generate_causal_mask(int src_addr,
            int dst_addr,
            int vec_addr,
            int m,
            int n,
            float mask_tmp) {
        constexpr int nbanks = unisram_2d_cfg<data_type>::nbanks;
        int scale_offset = element_len<data_type>(nbanks);
        int vector_offset = scale_offset * m;
        int full_num = n / nbanks;
        int part_num = n % nbanks;
        sdnn_lock(EW, 0);
        ew_cfg_act_type(EW_NOACT);
        ew_cfg_datatype(ew_type_trait<data_type>::datatype_cfg);
        ew_cfg_stream_size(m);
        ew_cfg_vld_col(0, n - 1);
        ew_cfg_coeff_s((data_type)1.0f, (data_type)1.0f, (data_type)0.0f);
        ew_ssaux((void*)src_addr, 2);
        ew_cfg_coeff((data_type)0.0f, (data_type)mask_tmp, (void *)vec_addr);
        ew_dsselect((void*)dst_addr, (void*)src_addr, (void*)src_addr, 80);
        sdnn_unlock(EW);
    }
    static __device__ inline void generate_range(float start, float step, int dst_addr, int m, int n) {
        sdnn_lock(EW, 0);
        ew_cfg_datatype(ew_type_trait<data_type>::datatype_cfg);
        ew_cfg_act_type(EW_NOACT);
        ew_cfg_stream_size(m);
        ew_cfg_vld_col(0, n - 1);
        ew_cfg_coeff_s((data_type)start, (data_type)step, (data_type)0.0f);
        ew_ssaux((void *)dst_addr, 2);
        sdnn_unlock(EW);
    }
    static __device__ inline void add_scalar_mul_vector(int src0_addr,
            int vec1_addr,
            float scalar,
            int dst_addr,
            int m,
            int n,
            int src0_ldm) {
        sdnn_lock(EW, 0);
        ew_cfg_datatype(ew_type_trait<data_type>::datatype_cfg);
        ew_cfg_act_type(EW_NOACT);
        ew_cfg_stream_size(m);
        ew_cfg_vld_col(0, n - 1);
        ew_cfg_coeff_s((data_type)scalar, (data_type)0.0f, (data_type)1.0f);
        ew_cfg_addr_offset(m, src0_ldm, 0);
        ew_dsmul((void *)dst_addr, (void *)src0_addr, (void *)vec1_addr, EW_SRC1_SCALAR);
        ew_cfg_addr_offset(0, 0, 0);
        sdnn_unlock(EW);
    }
    static __device__ inline void config_init_max(float init_max_value) {
        sdnn_lock(EW, 0);
        ew_cfg_max_init(init_max_value);
        sdnn_unlock(EW);
    }
    static __device__ inline float get_findmax_result() {
        sdnn_lock(EW, 0);
        float ret = ew_ld_max<data_type>();
        sdnn_unlock(EW);
        return ret;
    }
    static __device__ inline void xpa_hp(int src_addr, int dst_addr, int m, int n, float alpha = 1.0f) {
        sdnn_lock(EW, 0);
        ew_cfg_datatype(ew_type_trait<data_type>::datatype_cfg);
        ew_cfg_act_type(EW_NOACT);
        ew_cfg_stream_size(m);
        ew_cfg_vld_col(0, n - 1);
        ew_cfg_coeff_s((data_type)alpha, (data_type)0.0f, (data_type)0.0f);
        ew_hp_ssadd((void *)dst_addr, (void *)src_addr);
        sdnn_unlock(EW);
    }
    static __device__ inline void axpb(int src_addr,
            int dst_addr,
            int m,
            int n,
            EW_ACTIVATION_TYPE act_type,
            float alpha = 1.0f,
            float beta = 1.0f) {
        sdnn_lock(EW, 0);
        ew_cfg_datatype(ew_type_trait<data_type>::datatype_cfg);
        ew_cfg_act_type(act_type);
        ew_cfg_stream_size(m);
        ew_cfg_vld_col(0, n - 1);
        ew_cfg_coeff_s((data_type)alpha, (data_type)0.0f, (data_type)beta);
        ew_dsmadd((void *)dst_addr, (void *)src_addr, (void *)src_addr, EW_SRC1_VECTOR);
        sdnn_unlock(EW);
    }
    // dst = alpha * src0 - src1
    static __device__ inline void axsy(int src0_addr,
            int src1_addr,
            int dst_addr,
            int m,
            int n,
            EW_ACTIVATION_TYPE act_type,
            float alpha = 1.0f) {
        sdnn_lock(EW, 0);
        ew_cfg_datatype(ew_type_trait<data_type>::datatype_cfg);
        ew_cfg_act_type(act_type);
        ew_cfg_stream_size(m);
        ew_cfg_vld_col(0, n - 1);
        ew_cfg_coeff_s((data_type)alpha, (data_type)-1.0f, (data_type)0.0f);
        ew_dsmadd((void *)dst_addr, (void *)src0_addr, (void *)src1_addr, EW_SRC1_VECTOR);
        sdnn_unlock(EW);
    }
    // dst = scalar0_addr * src0 + scalar1_addr * src1
    static __device__ inline void axpby(int src0_addr,
            int scalar0_addr,
            int src1_addr,
            int scalar1_addr,
            int dst_addr,
            int m,
            int n) {
        constexpr int nbanks = unisram_2d_cfg<data_type>::nbanks;
        int scale_offset = element_len<data_type>(nbanks);
        int vector_offset = scale_offset * m;
        int full_num = n / nbanks;
        int part_num = n % nbanks;
        sdnn_lock(EW, 0);
        ew_cfg_datatype(ew_type_trait<data_type>::datatype_cfg);
        ew_cfg_act_type(EW_NOACT);
        ew_cfg_stream_size(m);
        ew_cfg_vld_col(0, nbanks - 1);
        for (int i = 0; i < full_num; i++) {
            ew_cfg_coeff((void*)scalar0_addr, (void*)scalar1_addr, (data_type)0.0f);
            ew_dsmadd((void *)dst_addr, (void *)src0_addr, (void *)src1_addr, EW_SRC1_VECTOR);
            scalar0_addr += scale_offset;
            scalar1_addr += scale_offset;
            src0_addr += vector_offset;
            src1_addr += vector_offset;
            dst_addr += vector_offset;
        }
        if (part_num > 0) {
            ew_cfg_vld_col(0, part_num - 1);
            ew_cfg_coeff((void*)scalar0_addr, (void*)scalar1_addr, (data_type)0.0f);
            ew_dsmadd((void *)dst_addr, (void *)src0_addr, (void *)src1_addr, EW_SRC1_VECTOR);
        }
        sdnn_unlock(EW);
    }
    // dst = src0 + coeff * src1
    static __device__ inline void vv_mac(int src0_addr,
            int src1_addr,
            int coeff_addr,
            int dst_addr,
            int m,
            int n,
            EW_ACTIVATION_TYPE act_type = EW_NOACT) {
        constexpr int nbanks = unisram_2d_cfg<data_type>::nbanks;
        int scale_offset = element_len<data_type>(nbanks);
        int vector_offset = scale_offset * m;
        int full_num = n / nbanks;
        int part_num = n % nbanks;
        sdnn_lock(EW, 0);
        ew_cfg_datatype(ew_type_trait<data_type>::datatype_cfg);
        ew_cfg_act_type(act_type);
        ew_cfg_stream_size(m);
        ew_cfg_vld_col(0, nbanks - 1);
        for (int i = 0; i < full_num; i++) {
            ew_cfg_coeff((data_type)1.0f, (void *)coeff_addr, (data_type)0.0f);
            ew_dsmadd((void *)dst_addr, (void *)src0_addr, (void *)src1_addr, EW_SRC1_VECTOR);
            coeff_addr += scale_offset;
            dst_addr += vector_offset;
            src0_addr += vector_offset;
            src1_addr += vector_offset;
        }
        if (part_num > 0) {
            ew_cfg_vld_col(0, part_num - 1);
            ew_cfg_coeff((data_type)1.0f, (void *)coeff_addr, (data_type)0.0f);
            ew_dsmadd((void *)dst_addr, (void *)src0_addr, (void *)src1_addr, EW_SRC1_VECTOR);
        }
        sdnn_unlock(EW);
    }
    static __device__ inline void generate_arithmetic_sequence(int a0_addr, int da_addr, int dst_addr, int m, int n) {
        sdnn_lock(EW, 0);
        ew_cfg_datatype(ew_type_trait<data_type>::datatype_cfg);
        ew_cfg_act_type(EW_NOACT);
        ew_cfg_stream_size(m);
        ew_cfg_vld_col(0, n - 1);
        ew_cfg_addr_offset(m, 0, 0);
        ew_cfg_coeff((data_type *)a0_addr, (data_type *)da_addr, (data_type)0.0f);
        ew_ssaux((void *)dst_addr, 2);
        ew_cfg_addr_offset(0, 0, 0);
        sdnn_unlock(EW);
    }
    static __device__ inline void ew_relu(int src_addr, int dst_addr, int m, int n, float scale=1.0f) {
        sdnn_lock(EW, 0);
        ew_cfg_datatype(ew_type_trait<data_type>::datatype_cfg);
        ew_cfg_act_type(EW_ACTIVATION_TYPE::EW_RELU);
        ew_cfg_stream_size(m);
        ew_cfg_vld_col(0, n - 1);
        ew_cfg_coeff_s((data_type)scale, (data_type)0.0f, (data_type)0.0f);
        ew_hp_ssmul((void *)dst_addr, (void *)src_addr);
        ew_cfg_act_type(EW_NOACT);
        sdnn_unlock(EW);
    }
};

template <typename data_type, RS_MODE rs_mode>
struct rs_driver {
    static __device__ inline void run_src_with_offset(int src_base_addr,
            int dst_addr,
            int src_sub_block_row,
            int src_sub_block_col,
            int src_block_row,
            int src_block_col,
            int src_row_offset,
            int src_col_offset);
    static __device__ inline void run_dst_with_offset(int src_addr,
            int dst_base_addr,
            int src_sub_block_row,
            int src_sub_block_col,
            int src_block_row,
            int src_block_col,
            int src_row_offset,
            int src_col_offset);
    static __device__ inline void run_rs_row(int src_addr,
            int dst_addr,
            int m,
            int n);
};
template <typename data_type>
struct rs_driver<data_type, RS_MODE_0> {
    static __device__ inline void run_src_with_offset(int src_base_addr,
            int dst_addr,
            int src_sub_block_row,
            int src_sub_block_col,
            int src_block_row,
            int src_block_col,
            int src_row_offset,
            int src_col_offset) {
        // assert src_col_offset % nbanks == 0
        constexpr int nbanks = unisram_2d_cfg<data_type>::nbanks;
        int src_addr = src_base_addr + ((src_col_offset / nbanks) * src_block_row + src_row_offset) * 128;

        sdnn_lock(RS, 0);
        rs_col_cfg_stride(src_block_row, roundup_div(src_sub_block_row, nbanks));
        rs_col_cfg_loop(src_sub_block_row);
        rs_col((void *)dst_addr,
                (void *)src_addr,
                src_sub_block_col,
                RS_MODE_0 | rs_data_type<data_type>::type);
        sdnn_unlock(RS);
    }
    static __device__ inline void run_dst_with_offset(int src_addr,
            int dst_base_addr,
            int src_sub_block_row,
            int src_sub_block_col,
            int src_block_row,
            int src_block_col,
            int src_row_offset,
            int src_col_offset) {
        // assert src_row_offset % nbanks == 0
        // assert src_col_offset % nbanks == 0
        constexpr int nbanks = unisram_2d_cfg<data_type>::nbanks;
        int dst_addr = dst_base_addr + src_col_offset * roundup_div(src_block_row, nbanks) * 128 +
                element_len<data_type>(src_row_offset);

        sdnn_lock(RS, 0);
        rs_col_cfg_stride(src_sub_block_row, roundup_div(src_block_row, nbanks));
        rs_col_cfg_loop(src_sub_block_row);
        rs_col((void *)dst_addr,
                (void *)src_addr,
                src_sub_block_col,
                RS_MODE_0 | rs_data_type<data_type>::type);
        sdnn_unlock(RS);
    }
    static __device__ inline void run_rs_row(int src_addr,
            int dst_addr,
            int m,
            int n) {
        constexpr int nbanks = unisram_2d_cfg<data_type>::nbanks;
        sdnn_lock(RS, 0);
        rs_row_cfg_stride(m, roundup_div(n, nbanks));
        rs_row_cfg_loop(m);
        rs_row((void *)dst_addr,
                (void *)src_addr,
                n,
                rs_data_type<data_type>::type);
        sdnn_unlock(RS);
    }
};
template <typename data_type>
struct rs_driver<data_type, RS_MODE_1> {
    static __device__ inline void run_src_with_offset(int src_base_addr,
            int dst_addr,
            int src_sub_block_row,
            int src_sub_block_col,
            int src_block_row,
            int src_block_col,
            int src_row_offset,
            int src_col_offset) {
        // assert src_col_offset % nbanks == 0
        constexpr int nbanks = unisram_2d_cfg<data_type>::nbanks;
        int src_addr = src_base_addr + ((src_col_offset / nbanks) * src_block_row + src_row_offset) * 128;

        sdnn_lock(RS, 0);
        rs_col_cfg_stride(src_block_row, src_sub_block_col);
        rs_col_cfg_loop(src_sub_block_row);
        rs_col((void *)dst_addr,
                (void *)src_addr,
                src_sub_block_col,
                RS_MODE_1 | rs_data_type<data_type>::type);
        sdnn_unlock(RS);
    }
    static __device__ inline void run_dst_with_offset(int src_addr,
            int dst_base_addr,
            int src_sub_block_row,
            int src_sub_block_col,
            int src_block_row,
            int src_block_col,
            int src_row_offset,
            int src_col_offset) {
        // assert src_row_offset % nbanks == 0
        // assert src_col_offset % nbanks == 0
        constexpr int nbanks = unisram_2d_cfg<data_type>::nbanks;
        int dst_addr = dst_base_addr + ((src_row_offset / nbanks) * src_block_col + src_col_offset) * 128;

        sdnn_lock(RS, 0);
        rs_col_cfg_stride(src_sub_block_row, src_block_col);
        rs_col_cfg_loop(src_sub_block_row);
        rs_col((void *)dst_addr,
                (void *)src_addr,
                src_sub_block_col,
                RS_MODE_1 | rs_data_type<data_type>::type);
        sdnn_unlock(RS);
    }
    static __device__ inline void run_rs_row(int src_addr,
            int dst_addr,
            int m,
            int n) {
        constexpr int nbanks = unisram_2d_cfg<data_type>::nbanks;
        sdnn_lock(RS, 0);
        rs_row_cfg_stride(m, roundup_div(n, nbanks));
        rs_row_cfg_loop(m);
        rs_row((void *)dst_addr,
                (void *)src_addr,
                n,
                rs_data_type<data_type>::type);
        sdnn_unlock(RS);
    }
};

static __device__ void _dmao_ldmax(float &max) {
    uint32_t u = sdnn_ld_sd(DMAOUT, 0);
    max = *(float *)&u;
}

// only float/float16 output needs to find max
template <typename l1e_type, typename matrix_type>
struct dma_out_withfindmax_driver {
    static __device__ inline void run(int l2r_addr,
            int l2r_ld,
            _global_ptr_ matrix_type *matrix_addr,
            int matrix_ld,
            int row,
            int col,
            float &res_max) {
        float max_local = 0.0f;
        int length = element_len<l1e_type>(col);
        int dst_stride = element_len<matrix_type>(matrix_ld);
        int src_stride = element_len<l1e_type>(l2r_ld);
        sdnn_lock(DMAOUT, 0);
        float header = dma_quant_scale<l1e_type, matrix_type>(1.0f);
        dma_cfg_findmax(res_max, DMA_FINDMAX_LOCAL);
        dma_cfg_datatype(dma_dst_type_trait<matrix_type>::value, dma_src_type_trait<l1e_type>::value, header);
        dma_cfg_direction(DMA_GM, DMA_SRAM);
        dma_cfg_high_addr(highptr(matrix_addr), 0);
        dma_cfg_low_addr(lowptr(matrix_addr), (void *)l2r_addr, length);
        dma_cfg_2d(row, dst_stride, src_stride);
        dma_run();
        _dmao_ldmax(max_local);
        dma_cfg_findmax(0.0f, DMA_FINDMAX_DISABLE);
        sdnn_unlock(DMAOUT);
        res_max = max_local;
    }
};

template <typename uni_type, typename matrix_type>
struct dma_out_driver {
    static __device__ inline void run(int uni_addr,
            int uni_ld,
            _global_ptr_ matrix_type *matrix_addr,
            int matrix_ld,
            int m,
            int n,
            float max_val) {
        int length = element_len<uni_type>(n);
        int dst_stride = element_len<matrix_type>(matrix_ld);
        int src_stride = element_len<uni_type>(uni_ld);
        sdnn_lock(DMAOUT, 0);
        float header = dma_quant_scale<uni_type, matrix_type>(max_val);
        dma_cfg_findmax(0, DMA_FINDMAX_DISABLE); // disable findmax
        dma_cfg_datatype(dma_dst_type_trait<matrix_type>::value, dma_src_type_trait<uni_type>::value, header);
        dma_cfg_direction(DMA_GM, DMA_SRAM);
        dma_cfg_high_addr(highptr(matrix_addr), 0);
        dma_cfg_low_addr(lowptr(matrix_addr), (void *)uni_addr, length);
        dma_cfg_2d(m, dst_stride, src_stride);
        dma_run();
        sdnn_unlock(DMAOUT);
    }

    static __device__ inline void store_from_unisram_2d(int l2_sram_addr,
            _global_ptr_ const matrix_type *matrix_addr,
            int matrix_ld,
            int block_row,
            int block_col,
            float max_val) {
        check_global_ptr(&matrix_addr, block_row, block_col, matrix_ld);
        constexpr int nbanks = unisram_2d_cfg<uni_type>::nbanks;
        int length = element_len<uni_type>(nbanks);
        int loop_3d = block_row;
        int loop_2d = roundup_div(block_col, nbanks);
        int dst_stride_2d = element_len<matrix_type>(nbanks);
        int dst_stride_3d = element_len<matrix_type>(matrix_ld);
        int src_stride_2d = block_row * 128;
        int src_stride_3d = 128;
        int unalign_len = element_len<uni_type>(block_col % nbanks);
        float header = dma_quant_scale<uni_type, matrix_type>(max_val);

        sdnn_lock(DMAOUT, 0);
        dma_cfg_findmax(0, DMA_FINDMAX_DISABLE);
        dma_cfg_datatype(dma_dst_type_trait<matrix_type>::value, dma_src_type_trait<uni_type>::value, header);
        dma_cfg_direction(DMA_GM, DMA_SRAM);
        dma_cfg_high_addr(highptr(matrix_addr), 0);
        dma_cfg_low_addr(lowptr(matrix_addr), l2_sram_addr, length);
        dma_cfg_2d(loop_2d, dst_stride_2d, src_stride_2d);
        dma_cfg_3d(loop_3d, dst_stride_3d, src_stride_3d);
        dma_cfg_unalign(unalign_len);
        dma_run();
        dma_cfg_unalign(0);
        dma_cfg_3d(1, 0, 0);
        sdnn_unlock(DMAOUT);
    }

    static __device__ inline void random(int random_data_addr,
            int m,
            int n,
            int block_m,
            int block_n,
            int seqlen,
            int64_t random_seed = 0,
            float max_val = 1.0f) {
#ifdef __XPU3__
        float header = dma_quant_scale<int16_t, uni_type>(32767.0f / 32768.0f);
#else
        float header = dma_quant_scale<int8_t, uni_type>(127.0f / 128.0f);
#endif
        // k block
        int large_block_m = roundup_div(m, block_m);
        // q block
        int large_block_n = roundup_div(n, block_n);
        int ld_block_col = roundup_div(seqlen, block_m);
        constexpr int nbanks = unisram_2d_cfg<uni_type>::nbanks;

        sdnn_lock(DMAOUT, 0);
        // 先列(k)，后行(q)
        for (int i = 0; i < large_block_n; i++) {
            int64_t col_seed_start = random_seed + i * ld_block_col;
            uni_type *cur_dst = (uni_type *)random_data_addr + i * m * nbanks;
            for (int j = 0; j < large_block_m; j++) {
                // 原矩阵中, n是行: nn * mm
                int random_seed_low = col_seed_start;
                int random_seed_high = col_seed_start >> 32;
#ifdef __XPU3__
                dma_cfg_datatype(dma_dst_type_trait<uni_type>::value, DMA_INT16, header);
                dma_cfg_random(random_seed_low, random_seed_high, RANDOM_ENABLE);
                dma_cfg_low_addr(cur_dst + j * block_m * block_n, 0, block_n * sizeof(int16_t));
#else
                dma_cfg_datatype(dma_dst_type_trait<uni_type>::value, DMA_INT8, header);
                dma_cfg_random(random_seed_low, random_seed_high, RANDOM_ENABLE);
                dma_cfg_low_addr(cur_dst + j * block_m * block_n, 0, block_n * sizeof(int8_t));
#endif
                // printf("blcok seed: %d, dst: %ld\n\n", (int)col_seed_start, (int)(uint64_t)(cur_dst + j * block_m *
                // block_n) - (int)(uint64_t)(dst));
                dma_cfg_high_addr(0, 0);
                dma_cfg_direction(UNISRAM_2D, DMA_DUMMY);
                dma_cfg_2d(block_m, roundup(block_n, nbanks) * sizeof(uni_type), 0);
                dma_run();

                col_seed_start++;
            }
        }
        // disable random cfg to avoid impacting other functions
        dma_cfg_random(0, 0, 0);
        sdnn_unlock(DMAOUT);
    }
    static __device__ inline void round(int src_addr, int dst_addr, int m, int n) {}
    static __device__ inline void round(int src_addr, int dst_addr, int m, int n, int src_stride) {}
    static __device__ inline void cast(int src_addr, int dst_addr, int m, int n, float max_val) {}
    static __device__ inline void constant(int constant_data_addr,
            int m,
            int n,
            int ldn,
            uni_type constant,
            float max_val = 1.0f);
};
template <typename uni_type>
struct dma_out_driver<uni_type, bfloat16> {
    static __device__ inline void run(int uni_addr,
            int uni_ld,
            _global_ptr_ bfloat16 *matrix_addr,
            int matrix_ld,
            int row,
            int col,
            float max_val) {
        int uni_addr_highbits_offset = element_len<bfloat16>(32);
        float header = dma_quant_scale<uni_type, bfloat16>(max_val);
        int length = element_len<bfloat16>((col > 32) ? 32 : col);
        int dst_stride_2d = element_len<bfloat16>((matrix_ld > 32) ? 32 : matrix_ld);
        int src_stride_2d = element_len<uni_type>(32);
        int dst_stride_3d = element_len<bfloat16>(matrix_ld);
        int src_stride_3d = element_len<uni_type>(roundup(col, 32));
        int loop_2d = roundup_div(col * 2, 64);            // dma 2d控制未对齐的部分
        int loop_3d = row;                                 // dma 3d控制行
        int unalign_len = element_len<bfloat16>(col % 32); // 最后一次2d dma的长度
        sdnn_lock(DMAOUT, 0);
        dma_cfg_findmax(0, DMA_FINDMAX_DISABLE); // disable findmax
        dma_cfg_datatype(dma_dst_type_trait<bfloat16>::value, dma_src_type_trait<bfloat16>::value, header);
        dma_cfg_direction(DMA_GM, DMA_SRAM);
        dma_cfg_high_addr(highptr(matrix_addr), 0);
        dma_cfg_low_addr(lowptr(matrix_addr), (void *)(uni_addr + uni_addr_highbits_offset), length);
        dma_cfg_unalign(unalign_len);
        dma_cfg_2d(loop_2d, dst_stride_2d, src_stride_2d);
        dma_cfg_3d(loop_3d, dst_stride_3d, src_stride_3d);
        dma_run();
        dma_cfg_unalign(0);
        dma_cfg_3d(1, 0, 0);
        sdnn_unlock(DMAOUT);
    }

    static __device__ inline void store_from_unisram_2d(int uni_addr,
            _global_ptr_ const bfloat16 *matrix_addr,
            int matrix_ld,
            int row,
            int col,
            float max_val) {
        int uni_addr_highbits_offset = element_len<bfloat16>(32);
        float header = dma_quant_scale<uni_type, bfloat16>(max_val);
        int length = element_len<bfloat16>((col > 32) ? 32 : col);
        int dst_stride_2d = element_len<bfloat16>((matrix_ld > 32) ? 32 : matrix_ld);
        int dst_stride_3d = element_len<bfloat16>(matrix_ld);
        int src_stride_2d = row * 128;
        int src_stride_3d = 128;
        int loop_2d = roundup_div(col * 2, 64);
        int loop_3d = row;
        int unalign_len = element_len<bfloat16>(col % 32);
        sdnn_lock(DMAOUT, 0);
        dma_cfg_findmax(0, DMA_FINDMAX_DISABLE);
        dma_cfg_datatype(dma_dst_type_trait<bfloat16>::value, dma_src_type_trait<bfloat16>::value, header);
        dma_cfg_direction(DMA_GM, DMA_SRAM);
        dma_cfg_high_addr(highptr(matrix_addr), 0);
        dma_cfg_low_addr(lowptr(matrix_addr), (void *)(uni_addr + uni_addr_highbits_offset), length);
        dma_cfg_unalign(unalign_len);
        dma_cfg_2d(loop_2d, dst_stride_2d, src_stride_2d);
        dma_cfg_3d(loop_3d, dst_stride_3d, src_stride_3d);
        dma_run();
        dma_cfg_unalign(0);
        dma_cfg_3d(1, 0, 0);
        sdnn_unlock(DMAOUT);
    }
};

template <>
__device__ inline void dma_out_driver<float, float>::constant(int constant_data_addr,
        int m,
        int n,
        int ldn,
        float constant,
        float max_val) {
    int length = element_len<float>(n);
    int dst_stride = element_len<float>(ldn);
    sdnn_lock(DMAOUT, 0);
    dma_cfg_random(0, 0, 0);
    float header = dma_quant_scale<float, float>(max_val);
    // disable findmax
    dma_cfg_findmax(0, DMA_FINDMAX_DISABLE);
    dma_cfg_datatype(dma_dst_type_trait<float>::value, dma_src_type_trait<float>::value, header);
    for (int i = 0; i < 32; ++i) {
        dma_cfg_dummy(i, constant);
    }
    dma_cfg_direction(DMA_SRAM, DMA_DUMMY);
    dma_cfg_high_addr(0, 0);
    dma_cfg_low_addr((void *)constant_data_addr, 0, length);
    dma_cfg_2d(m, dst_stride, 0);
    dma_run();
    sdnn_unlock(DMAOUT);
}
template <>
__device__ inline void dma_out_driver<float16, float16>::constant(int constant_data_addr,
        int m,
        int n,
        int ldn,
        float16 constant,
        float max_val) {
    int length = element_len<float16>(n);
    int dst_stride = element_len<float16>(ldn);
    sdnn_lock(DMAOUT, 0);
    dma_cfg_random(0, 0, 0);
    float header = dma_quant_scale<float16, float16>(max_val);
    // disable findmax
    dma_cfg_findmax(0, DMA_FINDMAX_DISABLE);
    dma_cfg_datatype(dma_dst_type_trait<float16>::value, dma_src_type_trait<float16>::value, header);
    uint16_t bit16_val = *reinterpret_cast<uint16_t *>(&constant);
    uint32_t bit32_val = bit16_val;
    bit32_val |= (bit32_val << 16);
    for (int i = 0; i < 32; ++i) {
        dma_cfg_dummy(i, bit32_val);
    }
    dma_cfg_direction(DMA_SRAM, DMA_DUMMY);
    dma_cfg_high_addr(0, 0);
    dma_cfg_low_addr((void *)constant_data_addr, 0, length);
    dma_cfg_2d(m, dst_stride, 0);
    dma_run();
    sdnn_unlock(DMAOUT);
}

#ifdef __XPU3__
template <>
__device__ inline void dma_out_driver<xbfloat16, xbfloat16>::constant(int constant_data_addr,
        int m,
        int n,
        int ldn,
        xbfloat16 constant,
        float max_val) {
    int length = element_len<xbfloat16>(n);
    int dst_stride = element_len<xbfloat16>(ldn);
    sdnn_lock(DMAOUT, 0);
    dma_cfg_random(0, 0, 0);
    float header = dma_quant_scale<xbfloat16, xbfloat16>(max_val);
    // disable findmax
    dma_cfg_findmax(0, DMA_FINDMAX_DISABLE);
    dma_cfg_datatype(dma_dst_type_trait<xbfloat16>::value, dma_src_type_trait<xbfloat16>::value, header);
    uint16_t bit16_val = *reinterpret_cast<uint16_t *>(&constant);
    uint32_t bit32_val = bit16_val;
    bit32_val |= (bit32_val << 16);
    for (int i = 0; i < 32; ++i) {
        dma_cfg_dummy(i, bit32_val);
    }
    dma_cfg_direction(DMA_SRAM, DMA_DUMMY);
    dma_cfg_high_addr(0, 0);
    dma_cfg_low_addr((void *)constant_data_addr, 0, length);
    dma_cfg_2d(m, dst_stride, 0);
    dma_run();
    sdnn_unlock(DMAOUT);
}
#endif

// Not currently required, just for template instantiation.
template <>
__device__ inline void dma_out_driver<int8_t, int8_t>::constant(int constant_data_addr,
        int m,
        int n,
        int ldn,
        int8_t constant,
        float max_val) {
    int length = element_len<int8_t>(n);
    int dst_stride = element_len<int8_t>(ldn);
    sdnn_lock(DMAOUT, 0);
    dma_cfg_random(0, 0, 0);
    float header = dma_quant_scale<int8_t, int8_t>(max_val);
    // disable findmax
    dma_cfg_findmax(0, DMA_FINDMAX_DISABLE);
    dma_cfg_datatype(dma_dst_type_trait<int8_t>::value, dma_src_type_trait<int8_t>::value, header);
    uint8_t bit8_val = *reinterpret_cast<uint8_t *>(&constant);
    uint32_t bit32_val = bit8_val;
    bit32_val |= (bit32_val << 8);
    bit32_val |= (bit32_val << 16);
    for (int i = 0; i < 32; ++i) {
        dma_cfg_dummy(i, bit32_val);
    }
    dma_cfg_direction(DMA_SRAM, DMA_DUMMY);
    dma_cfg_high_addr(0, 0);
    dma_cfg_low_addr((void *)constant_data_addr, 0, length);
    dma_cfg_2d(m, dst_stride, 0);
    dma_run();
    sdnn_unlock(DMAOUT);
}

template <>
__device__ inline void dma_out_driver<float, float16>::cast(int src_addr, int dst_addr, int m, int n, float max_val) {
    constexpr int nbank_size = unisram_2d_cfg<float>::nbanks * 4;
    int src_sub_n = unisram_2d_cfg<float>::nbanks;
    int dst_sub_n = unisram_2d_cfg<float16>::nbanks;
    sdnn_lock(DMAOUT, 0);
    float header = dma_quant_scale<float, float16>(max_val);
    dma_cfg_findmax(0, DMA_FINDMAX_DISABLE); // disable findmax
    dma_cfg_datatype(dma_dst_type_trait<float16>::value, dma_src_type_trait<float>::value, header);
    dma_cfg_direction(DMA_SRAM, DMA_SRAM);
    dma_cfg_high_addr(0, 0);
    for (int i = 0; i < roundup_div(n, dst_sub_n); i++) {
        dma_cfg_low_addr((void *)(dst_addr + i * m * nbank_size),
                (void *)(src_addr + i * m * nbank_size * 2),
                src_sub_n * sizeof(float));
        dma_cfg_2d(m, nbank_size, src_sub_n * sizeof(float));
        dma_cfg_3d(2, nbank_size / 2, m * src_sub_n * sizeof(float));
        dma_run();
        dma_cfg_3d(1, 0, 0);
    }
    sdnn_unlock(DMAOUT);
}
#ifdef __XPU3__
template <>
__device__ inline void dma_out_driver<float, xbfloat16>::cast(int src_addr, int dst_addr, int m, int n, float max_val) {
    constexpr int nbank_size = unisram_2d_cfg<float>::nbanks * 4;
    int src_sub_n = unisram_2d_cfg<float>::nbanks;
    int dst_sub_n = unisram_2d_cfg<xbfloat16>::nbanks;
    sdnn_lock(DMAOUT, 0);
    float header = dma_quant_scale<float, xbfloat16>(max_val);
    dma_cfg_findmax(0, DMA_FINDMAX_DISABLE); // disable findmax
    dma_cfg_datatype(dma_dst_type_trait<xbfloat16>::value, dma_src_type_trait<float>::value, header);
    dma_cfg_direction(DMA_SRAM, DMA_SRAM);
    dma_cfg_high_addr(0, 0);
    for (int i = 0; i < roundup_div(n, dst_sub_n); i++) {
        dma_cfg_low_addr((void *)(dst_addr + i * m * nbank_size),
                (void *)(src_addr + i * m * nbank_size * 2),
                src_sub_n * sizeof(float));
        dma_cfg_2d(m, nbank_size, src_sub_n * sizeof(float));
        dma_cfg_3d(2, nbank_size / 2, m * src_sub_n * sizeof(float));
        dma_run();
        dma_cfg_3d(1, 0, 0);
    }
    sdnn_unlock(DMAOUT);
}
#endif

// TODO(pengyuanchi): Current implementation contains a bug - casting operation may exceed allocated SRAM bounds
template <>
__device__ inline void dma_out_driver<float16, float>::cast(int src_addr, int dst_addr, int m, int n, float max_val) {
    constexpr int nbank_size = unisram_2d_cfg<float16>::nbanks * 2;
    int src_sub_n = unisram_2d_cfg<float16>::nbanks;
    int dst_sub_n = unisram_2d_cfg<float>::nbanks;
    sdnn_lock(DMAOUT, 0);
    float header = dma_quant_scale<float16, float>(max_val);
    dma_cfg_findmax(0, DMA_FINDMAX_DISABLE); // disable findmax
    dma_cfg_datatype(dma_dst_type_trait<float>::value, dma_src_type_trait<float16>::value, header);
    dma_cfg_direction(DMA_SRAM, DMA_SRAM);
    dma_cfg_high_addr(0, 0);
    for (int i = 0; i < roundup_div(n, dst_sub_n); i++) {
        dma_cfg_low_addr((void *)(dst_addr + i * m * nbank_size * 2),
                (void *)(src_addr + i * m * nbank_size),
                src_sub_n / 2 * sizeof(float16));
        dma_cfg_2d(m, nbank_size, nbank_size);
        dma_cfg_3d(2, m * nbank_size, nbank_size / 2);
        dma_run();
        dma_cfg_3d(1, 0, 0);
    }
    sdnn_unlock(DMAOUT);
}
#ifdef __XPU3__
template <>
__device__ inline void dma_out_driver<xbfloat16, float>::cast(int src_addr, int dst_addr, int m, int n, float max_val) {
    constexpr int nbank_size = unisram_2d_cfg<xbfloat16>::nbanks * 2;
    int src_sub_n = unisram_2d_cfg<xbfloat16>::nbanks;
    int dst_sub_n = unisram_2d_cfg<float>::nbanks;
    sdnn_lock(DMAOUT, 0);
    float header = dma_quant_scale<xbfloat16, float>(max_val);
    dma_cfg_findmax(0, DMA_FINDMAX_DISABLE); // disable findmax
    dma_cfg_datatype(dma_dst_type_trait<float>::value, dma_src_type_trait<xbfloat16>::value, header);
    dma_cfg_direction(DMA_SRAM, DMA_SRAM);
    dma_cfg_high_addr(0, 0);
    for (int i = 0; i < roundup_div(n, dst_sub_n); i++) {
        dma_cfg_low_addr((void *)(dst_addr + i * m * nbank_size * 2),
                (void *)(src_addr + i * m * nbank_size),
                src_sub_n / 2 * sizeof(xbfloat16));
        dma_cfg_2d(m, nbank_size, nbank_size);
        dma_cfg_3d(2, m * nbank_size, nbank_size / 2);
        dma_run();
        dma_cfg_3d(1, 0, 0);
    }
    sdnn_unlock(DMAOUT);
}
#endif

template <>
__device__ inline void dma_out_driver<float16, int8_t>::cast(int src_addr, int dst_addr, int m, int n, float max_val) {
    constexpr int nbank_size = unisram_2d_cfg<float>::nbanks * 4;
    int src_sub_n = unisram_2d_cfg<float16>::nbanks;
    int dst_sub_n = unisram_2d_cfg<int8_t>::nbanks;
    float header = dma_quant_scale<float16, int8_t>(max_val);

    sdnn_lock(DMAOUT, 0);
    dma_cfg_datatype(dma_dst_type_trait<int8_t>::value, dma_src_type_trait<float16>::value, header);
    dma_cfg_findmax(0, DMA_FINDMAX_DISABLE);
    dma_cfg_direction(DMA_SRAM, DMA_SRAM);
    dma_cfg_high_addr(0, 0);
    for (int i = 0; i < n / dst_sub_n; i++) {
        dma_cfg_low_addr((void *)(dst_addr + i * m * nbank_size),
                (void *)(src_addr + i * m * nbank_size * 2),
                src_sub_n * sizeof(float16));
        dma_cfg_2d(m, nbank_size, src_sub_n * sizeof(float16));
        dma_cfg_3d(2, nbank_size / 2, m * src_sub_n * sizeof(float16));
        dma_run();
        dma_cfg_3d(1, 0, 0);
    }
    sdnn_unlock(DMAOUT);
}

template <>
__device__ inline void dma_out_driver<float, float>::round(int src_addr, int dst_addr, int m, int n) {
    int n_banks = unisram_2d_cfg<float>::nbanks;
    int dst_stride = element_len<float>(roundup(n, n_banks));
    int src_stride = element_len<float>(roundup(n, n_banks));
    // high bit of fp32
    int length = element_len<float16>(n_banks);
    int col_banks = roundup_div(n, n_banks);
    sdnn_lock(DMAOUT, 0);
    dma_cfg_findmax(0, DMA_FINDMAX_DISABLE); // disable findmax
    dma_cfg_datatype(dma_dst_type_trait<float16>::value, dma_src_type_trait<float16>::value, 0.f);
    dma_cfg_direction(DMA_SRAM, DMA_SRAM);
    dma_cfg_high_addr(0, 0);
    dma_cfg_low_addr((void *)(dst_addr + 64), (void *)(src_addr + 64), length);
    dma_cfg_2d(col_banks, n_banks * sizeof(float), n_banks * sizeof(float));
    dma_cfg_3d(m, dst_stride, src_stride);
    dma_run();
    dma_cfg_3d(1, 0, 0);
    sdnn_unlock(DMAOUT);
}

template <>
__device__ inline void dma_out_driver<float, float>::round(int src_addr, int dst_addr, int m, int n, int offset_m) {
    int n_banks = unisram_2d_cfg<float>::nbanks;
    // high bit of fp32
    int length = element_len<float16>(n_banks);
    int col_banks = roundup_div(n, n_banks);
    int src_stride_2d = n_banks * sizeof(float) * offset_m;
    int dst_stride_2d = n_banks * sizeof(float) * m;
    int src_stride_3d = n_banks * sizeof(float);
    int dst_stride_3d = n_banks * sizeof(float);

    sdnn_lock(DMAOUT, 0);
    dma_cfg_findmax(0, DMA_FINDMAX_DISABLE); // disable findmax
    dma_cfg_datatype(dma_dst_type_trait<float16>::value, dma_src_type_trait<float16>::value, 0.f);
    dma_cfg_direction(DMA_SRAM, DMA_SRAM);
    dma_cfg_high_addr(0, 0);
    dma_cfg_low_addr((void *)(dst_addr + 64), (void *)(src_addr + 64), length);
    dma_cfg_2d(col_banks, dst_stride_2d, src_stride_2d);
    dma_cfg_3d(m, dst_stride_3d, src_stride_3d);
    dma_run();
    dma_cfg_3d(1, 0, 0);
    sdnn_unlock(DMAOUT);
}


template <typename src_type, typename dst_type, bool inplace, int lock_prior = 0>
struct type_convert_driver {
    static __device__ inline void run(int src_addr,
            int dst_addr,
            int m,
            int n,
            int src_stride,
            int dst_stride,
            float max_val = 1.0f);
};

template <typename src_type, typename dst_type, int lock_prior>
struct type_convert_driver<src_type, dst_type, true, lock_prior> {
    static __device__ inline void run(int src_addr,
            int dst_addr,
            int m,
            int n,
            int src_stride,
            int dst_stride,
            float max_val = 1.0f) {
        float header = dma_quant_scale<src_type, dst_type>(max_val);
        constexpr int src_nbanks = unisram_2d_cfg<src_type>::nbanks;
        constexpr int dst_nbanks = unisram_2d_cfg<dst_type>::nbanks;
        int col_tile = min(src_nbanks, dst_nbanks);
        int one_loop_size_src = m * src_nbanks * sizeof(src_type);
        sdnn_lock(DMAOUT, lock_prior);
        dma_cfg_findmax(0, DMA_FINDMAX_DISABLE); // disable findmax
        dma_cfg_datatype(dma_dst_type_trait<dst_type>::value, dma_src_type_trait<src_type>::value, header);
        dma_cfg_direction(DMA_SRAM, DMA_SRAM);
        dma_cfg_high_addr(0, 0);
        for (int col = 0; col < n; col += col_tile) {
            int dst_addr_tmp =
                    dst_addr + (col / dst_nbanks) * one_loop_size_src + (col % dst_nbanks) * sizeof(dst_type);
            int src_addr_tmp =
                    src_addr + (col / src_nbanks) * one_loop_size_src + (col % src_nbanks) * sizeof(src_type);
            int n_tile = min(col_tile, n - col);
            dma_cfg_2d(m, dst_stride * sizeof(dst_type), src_stride * sizeof(src_type));
            dma_cfg_low_addr(dst_addr_tmp, src_addr_tmp, n_tile * sizeof(src_type));
            dma_run();
        }
        sdnn_unlock(DMAOUT);
    }
};

template <typename src_type, typename dst_type, int lock_prior>
struct type_convert_driver<src_type, dst_type, false, lock_prior> {
    static __device__ inline void run(int src_addr,
            int dst_addr,
            int m,
            int n,
            int src_stride,
            int dst_stride,
            float max_val = 1.0f) {
        float header = dma_quant_scale<src_type, dst_type>(max_val);
        int len = n;
        sdnn_lock(DMAOUT, lock_prior);
        dma_cfg_findmax(0, DMA_FINDMAX_DISABLE); // disable findmax
        dma_cfg_datatype(dma_dst_type_trait<dst_type>::value, dma_src_type_trait<src_type>::value, header);
        dma_cfg_direction(DMA_SRAM, DMA_SRAM);
        dma_cfg_high_addr(0, 0);
        dma_cfg_2d(m, dst_stride * sizeof(dst_type), src_stride * sizeof(src_type));
        dma_cfg_low_addr(dst_addr, src_addr, len * sizeof(src_type));
        dma_run();
        sdnn_unlock(DMAOUT);
    }
};

template <typename data_type>
struct little_core_driver {
#if defined(__XPU3__)
    static __device__ inline void log_add(_shared_ptr_ const data_type *src0,
            _shared_ptr_ const data_type *src1,
            _shared_ptr_ data_type *dst,
            int len,
            float alpha = 1.0f) {
        float32x16_t vec_0;
        float32x16_t vec_1;
        float32x16_t vec_2;
        float32x16_t vec_3;
        float32x16_t vec_4;
        float32x16_t vec_5;
        float32x16_t vec_6;
        float32x16_t vec_7;
        __simd__ float lm_tmp[64];
        mfence_sm();
        sdnn_xfence();
        for (int i = 0; i < len; i += 64) {
            vload2_sm(src0 + i, vec_0, vec_1);
            vload2_sm(src0 + i + 32, vec_2, vec_3);
            vstore2_lm(lm_tmp, vec_0, vec_1);
            vstore2_lm(lm_tmp + 32, vec_2, vec_3);
            mfence_lm();
            int remain_len = min(64, len - i);
            for (int j = 0; j < remain_len; j += 8) {
                float tmp0 = lm_tmp[j];
                float tmp1 = lm_tmp[j + 1];
                float tmp2 = lm_tmp[j + 2];
                float tmp3 = lm_tmp[j + 3];
                float tmp4 = lm_tmp[j + 4];
                float tmp5 = lm_tmp[j + 5];
                float tmp6 = lm_tmp[j + 6];
                float tmp7 = lm_tmp[j + 7];
                tmp0 = log(tmp0);
                tmp1 = log(tmp1);
                tmp2 = log(tmp2);
                tmp3 = log(tmp3);
                tmp4 = log(tmp4);
                tmp5 = log(tmp5);
                tmp6 = log(tmp6);
                tmp7 = log(tmp7);
                lm_tmp[j] = tmp0;
                lm_tmp[j + 1] = tmp1;
                lm_tmp[j + 2] = tmp2;
                lm_tmp[j + 3] = tmp3;
                lm_tmp[j + 4] = tmp4;
                lm_tmp[j + 5] = tmp5;
                lm_tmp[j + 6] = tmp6;
                lm_tmp[j + 7] = tmp7;
            }
            mfence_lm();
            vload2_sm(src1 + i, vec_0, vec_1);
            vload2_sm(src1 + i + 32, vec_2, vec_3);
            vload2_lm(lm_tmp, vec_4, vec_5);
            vload2_lm(lm_tmp + 32, vec_6, vec_7);
            vec_0 = svmac_float32x16(alpha, vec_0, vec_4);
            vec_1 = svmac_float32x16(alpha, vec_1, vec_5);
            vec_2 = svmac_float32x16(alpha, vec_2, vec_6);
            vec_3 = svmac_float32x16(alpha, vec_3, vec_7);
            vstore2_sm(dst + i, vec_0, vec_1);
            vstore2_sm(dst + i + 32, vec_2, vec_3);
        }
        mfence_sm();
    }

    static __device__ inline void logal_addbm(_shared_ptr_ const data_type *src0,
            _shared_ptr_ const data_type *src1,
            _shared_ptr_ data_type *dst,
            int len,
            float alpha = 1.0f,
            float beta = 1.0f) {
        float32x16_t vec_0;
        float32x16_t vec_1;
        float32x16_t vec_2;
        float32x16_t vec_3;
        float32x16_t vec_4;
        float32x16_t vec_5;
        float32x16_t vec_6;
        float32x16_t vec_7;
        __simd__ float lm_tmp[64];
        mfence_sm();
        sdnn_xfence();
        for (int i = 0; i < len; i += 64) {
            vload2_sm(src0 + i, vec_0, vec_1);
            vload2_sm(src0 + i + 32, vec_2, vec_3);
            vstore2_lm(lm_tmp, vec_0, vec_1);
            vstore2_lm(lm_tmp + 32, vec_2, vec_3);
            mfence_lm();
            int remain_len = min(64, len - i);
            for (int j = 0; j < remain_len; j += 8) {
                float tmp0 = lm_tmp[j];
                float tmp1 = lm_tmp[j + 1];
                float tmp2 = lm_tmp[j + 2];
                float tmp3 = lm_tmp[j + 3];
                float tmp4 = lm_tmp[j + 4];
                float tmp5 = lm_tmp[j + 5];
                float tmp6 = lm_tmp[j + 6];
                float tmp7 = lm_tmp[j + 7];
                tmp0 = log(tmp0 * beta);
                tmp1 = log(tmp1 * beta);
                tmp2 = log(tmp2 * beta);
                tmp3 = log(tmp3 * beta);
                tmp4 = log(tmp4 * beta);
                tmp5 = log(tmp5 * beta);
                tmp6 = log(tmp6 * beta);
                tmp7 = log(tmp7 * beta);
                lm_tmp[j] = tmp0;
                lm_tmp[j + 1] = tmp1;
                lm_tmp[j + 2] = tmp2;
                lm_tmp[j + 3] = tmp3;
                lm_tmp[j + 4] = tmp4;
                lm_tmp[j + 5] = tmp5;
                lm_tmp[j + 6] = tmp6;
                lm_tmp[j + 7] = tmp7;
            }
            mfence_lm();
            vload2_sm(src1 + i, vec_0, vec_1);
            vload2_sm(src1 + i + 32, vec_2, vec_3);
            vload2_lm(lm_tmp, vec_4, vec_5);
            vload2_lm(lm_tmp + 32, vec_6, vec_7);
            vec_0 = svmac_float32x16(alpha, vec_0, vec_4);
            vec_1 = svmac_float32x16(alpha, vec_1, vec_5);
            vec_2 = svmac_float32x16(alpha, vec_2, vec_6);
            vec_3 = svmac_float32x16(alpha, vec_3, vec_7);
            vstore2_sm(dst + i, vec_0, vec_1);
            vstore2_sm(dst + i + 32, vec_2, vec_3);
        }
        mfence_sm();
    }

    static __device__ inline void gen_one_row_sequence(const int sequence_addr,
            const int row_len,
            const float start,
            const float step) {
        __shared_ptr__ data_type *sequence_ptr = (__shared_ptr__ data_type *)(sequence_addr);
        for (int i = 0; i < row_len; ++i) {
            float val = start + i * step;
            assign_lm_sm(val, sequence_ptr[i]);
        }
        mfence();
    }
#else
    template <typename T_IN, typename T_OUT>
    static __device__ void assign_lm_sm(T_IN &input, _shared_ptr_ T_OUT &output) {
        output = input;
    }
    template <>
    __device__ void assign_lm_sm(float &input, _shared_ptr_ float16 &output) {
        asm("float2hfloat.rn %0, %1" : "=&r"(output.val_) : "r"(input));
    }
    template <>
    __device__ void assign_lm_sm(float16 &input, _shared_ptr_ float &output) {
        asm("hfloat2float.rn %0, %1" : "=&r"(output) : "r"(input.val_));
    }

    template <typename T_IN, typename T_OUT>
    static __device__ void assign_sm_lm(_shared_ptr_ const T_IN &input, T_OUT &output) {
        output = input;
    }
    template <>
    __device__ void assign_sm_lm(_shared_ptr_ const float &input, float16 &output) {
        asm("float2hfloat.rn %0, %1" : "=&r"(output.val_) : "r"(input));
    }
    template <>
    __device__ void assign_sm_lm(_shared_ptr_ const float16 &input, float &output) {
        asm("hfloat2float.rn %0, %1" : "=&r"(output) : "r"(input.val_));
    }
    static __device__ inline void log_add(_shared_ptr_ const data_type *src0,
            _shared_ptr_ const data_type *src1,
            _shared_ptr_ data_type *dst,
            int len,
            float alpha = 1.0f) {
        float tmp_l[8];
        float tmp_m[8];
        float tmp_res[8];
        mfence_sm();
        sdnn_xfence();
        for (int i = 0; i < len; i += 8) {
            assign_sm_lm(src0[i + 0], tmp_l[0]);
            assign_sm_lm(src0[i + 1], tmp_l[1]);
            assign_sm_lm(src0[i + 2], tmp_l[2]);
            assign_sm_lm(src0[i + 3], tmp_l[3]);
            assign_sm_lm(src0[i + 4], tmp_l[4]);
            assign_sm_lm(src0[i + 5], tmp_l[5]);
            assign_sm_lm(src0[i + 6], tmp_l[6]);
            assign_sm_lm(src0[i + 7], tmp_l[7]);
            tmp_l[0] = log(tmp_l[0]);
            tmp_l[1] = log(tmp_l[1]);
            tmp_l[2] = log(tmp_l[2]);
            tmp_l[3] = log(tmp_l[3]);
            tmp_l[4] = log(tmp_l[4]);
            tmp_l[5] = log(tmp_l[5]);
            tmp_l[6] = log(tmp_l[6]);
            tmp_l[7] = log(tmp_l[7]);
            assign_sm_lm(src1[i + 0], tmp_m[0]);
            assign_sm_lm(src1[i + 1], tmp_m[1]);
            assign_sm_lm(src1[i + 2], tmp_m[2]);
            assign_sm_lm(src1[i + 3], tmp_m[3]);
            assign_sm_lm(src1[i + 4], tmp_m[4]);
            assign_sm_lm(src1[i + 5], tmp_m[5]);
            assign_sm_lm(src1[i + 6], tmp_m[6]);
            assign_sm_lm(src1[i + 7], tmp_m[7]);
            tmp_m[0] = alpha * (tmp_m[0]);
            tmp_m[1] = alpha * (tmp_m[1]);
            tmp_m[2] = alpha * (tmp_m[2]);
            tmp_m[3] = alpha * (tmp_m[3]);
            tmp_m[4] = alpha * (tmp_m[4]);
            tmp_m[5] = alpha * (tmp_m[5]);
            tmp_m[6] = alpha * (tmp_m[6]);
            tmp_m[7] = alpha * (tmp_m[7]);

            tmp_res[0] = tmp_m[0] + tmp_l[0];
            tmp_res[1] = tmp_m[1] + tmp_l[1];
            tmp_res[2] = tmp_m[2] + tmp_l[2];
            tmp_res[3] = tmp_m[3] + tmp_l[3];
            tmp_res[4] = tmp_m[4] + tmp_l[4];
            tmp_res[5] = tmp_m[5] + tmp_l[5];
            tmp_res[6] = tmp_m[6] + tmp_l[6];
            tmp_res[7] = tmp_m[7] + tmp_l[7];
            assign_lm_sm(tmp_res[0], dst[i + 0]);
            assign_lm_sm(tmp_res[1], dst[i + 1]);
            assign_lm_sm(tmp_res[2], dst[i + 2]);
            assign_lm_sm(tmp_res[3], dst[i + 3]);
            assign_lm_sm(tmp_res[4], dst[i + 4]);
            assign_lm_sm(tmp_res[5], dst[i + 5]);
            assign_lm_sm(tmp_res[6], dst[i + 6]);
            assign_lm_sm(tmp_res[7], dst[i + 7]);
        }
        mfence_sm();
    }

    static __device__ inline void logal_addbm(_shared_ptr_ const data_type *src0,
            _shared_ptr_ const data_type *src1,
            _shared_ptr_ data_type *dst,
            int len,
            float alpha = 1.0f,
            float beta = 1.0f) {
        float tmp_l[8];
        float tmp_m[8];
        float tmp_res[8];
        mfence_sm();
        sdnn_xfence();
        for (int i = 0; i < len; i += 8) {
            assign_sm_lm(src0[i + 0], tmp_l[0]);
            assign_sm_lm(src0[i + 1], tmp_l[1]);
            assign_sm_lm(src0[i + 2], tmp_l[2]);
            assign_sm_lm(src0[i + 3], tmp_l[3]);
            assign_sm_lm(src0[i + 4], tmp_l[4]);
            assign_sm_lm(src0[i + 5], tmp_l[5]);
            assign_sm_lm(src0[i + 6], tmp_l[6]);
            assign_sm_lm(src0[i + 7], tmp_l[7]);
            tmp_l[0] = log(tmp_l[0] * beta);
            tmp_l[1] = log(tmp_l[1] * beta);
            tmp_l[2] = log(tmp_l[2] * beta);
            tmp_l[3] = log(tmp_l[3] * beta);
            tmp_l[4] = log(tmp_l[4] * beta);
            tmp_l[5] = log(tmp_l[5] * beta);
            tmp_l[6] = log(tmp_l[6] * beta);
            tmp_l[7] = log(tmp_l[7] * beta);
            assign_sm_lm(src1[i + 0], tmp_m[0]);
            assign_sm_lm(src1[i + 1], tmp_m[1]);
            assign_sm_lm(src1[i + 2], tmp_m[2]);
            assign_sm_lm(src1[i + 3], tmp_m[3]);
            assign_sm_lm(src1[i + 4], tmp_m[4]);
            assign_sm_lm(src1[i + 5], tmp_m[5]);
            assign_sm_lm(src1[i + 6], tmp_m[6]);
            assign_sm_lm(src1[i + 7], tmp_m[7]);
            tmp_m[0] = alpha * (tmp_m[0]);
            tmp_m[1] = alpha * (tmp_m[1]);
            tmp_m[2] = alpha * (tmp_m[2]);
            tmp_m[3] = alpha * (tmp_m[3]);
            tmp_m[4] = alpha * (tmp_m[4]);
            tmp_m[5] = alpha * (tmp_m[5]);
            tmp_m[6] = alpha * (tmp_m[6]);
            tmp_m[7] = alpha * (tmp_m[7]);

            tmp_res[0] = tmp_m[0] + tmp_l[0];
            tmp_res[1] = tmp_m[1] + tmp_l[1];
            tmp_res[2] = tmp_m[2] + tmp_l[2];
            tmp_res[3] = tmp_m[3] + tmp_l[3];
            tmp_res[4] = tmp_m[4] + tmp_l[4];
            tmp_res[5] = tmp_m[5] + tmp_l[5];
            tmp_res[6] = tmp_m[6] + tmp_l[6];
            tmp_res[7] = tmp_m[7] + tmp_l[7];
            assign_lm_sm(tmp_res[0], dst[i + 0]);
            assign_lm_sm(tmp_res[1], dst[i + 1]);
            assign_lm_sm(tmp_res[2], dst[i + 2]);
            assign_lm_sm(tmp_res[3], dst[i + 3]);
            assign_lm_sm(tmp_res[4], dst[i + 4]);
            assign_lm_sm(tmp_res[5], dst[i + 5]);
            assign_lm_sm(tmp_res[6], dst[i + 6]);
            assign_lm_sm(tmp_res[7], dst[i + 7]);
        }
        mfence_sm();
        sdnn_xfence();
    }

    static __device__ inline void gen_one_row_sequence(const int sequence_addr,
            const int row_len,
            const float start,
            const float step) {
        __shared_ptr__ data_type *sequence_ptr = (__shared_ptr__ data_type *)(sequence_addr);
        for (int i = 0; i < row_len; ++i) {
            float val = start + i * step;
            assign_lm_sm(val, sequence_ptr[i]);
        }
        mfence();
    }
#endif
};

#if defined(__XPU3__)
template <class data_type>
__device__ inline void logal_addm_byo(_shared_ptr_ const data_type *src0,
        _shared_ptr_ const data_type *src1,
        _shared_ptr_ data_type *dst,
        int len,
        int row_num,
        float alpha = 1.0f,
        float beta = 1.0f) {}

template <>
__device__ inline void logal_addm_byo(_shared_ptr_ const float *src0,
        _shared_ptr_ const float *src1,
        _shared_ptr_ float *dst,
        int len,
        int row_num,
        float alpha,
        float beta) {
    float32x16_t vec_0;
    float32x16_t vec_1;
    float32x16_t vec_2;
    float32x16_t vec_3;
    __simd__ float lm_tmp[32];
    mfence_sm();
    for (int i = 0; i < len; i += 32) {
        vload2_sm(src0 + row_num * i, vec_0, vec_1);
        vstore2_lm(lm_tmp, vec_0, vec_1);
        mfence_lm();
        int remain_len = min(32, len - i);
        for (int j = 0; j < remain_len; j += 8) {
            float tmp0 = lm_tmp[j];
            float tmp1 = lm_tmp[j + 1];
            float tmp2 = lm_tmp[j + 2];
            float tmp3 = lm_tmp[j + 3];
            float tmp4 = lm_tmp[j + 4];
            float tmp5 = lm_tmp[j + 5];
            float tmp6 = lm_tmp[j + 6];
            float tmp7 = lm_tmp[j + 7];
            tmp0 = log(tmp0 * beta);
            tmp1 = log(tmp1 * beta);
            tmp2 = log(tmp2 * beta);
            tmp3 = log(tmp3 * beta);
            tmp4 = log(tmp4 * beta);
            tmp5 = log(tmp5 * beta);
            tmp6 = log(tmp6 * beta);
            tmp7 = log(tmp7 * beta);
            lm_tmp[j] = tmp0;
            lm_tmp[j + 1] = tmp1;
            lm_tmp[j + 2] = tmp2;
            lm_tmp[j + 3] = tmp3;
            lm_tmp[j + 4] = tmp4;
            lm_tmp[j + 5] = tmp5;
            lm_tmp[j + 6] = tmp6;
            lm_tmp[j + 7] = tmp7;
        }
        mfence_lm();
        vload2_sm(src1 + i, vec_0, vec_1);
        vload2_lm(lm_tmp, vec_2, vec_3);
        vec_0 = svmac_float32x16(alpha, vec_0, vec_2);
        vec_1 = svmac_float32x16(alpha, vec_1, vec_3);
        vstore2_sm(dst + i, vec_0, vec_1);
    }
    mfence_sm();
}

template <>
__device__ inline void logal_addm_byo(_shared_ptr_ const float16 *src0,
        _shared_ptr_ const float16 *src1,
        _shared_ptr_ float16 *dst,
        int len,
        int row_num,
        float alpha,
        float beta) {
    float32x16_t vec_0;
    float32x16_t vec_1;
    float32x16_t vec_2;
    float32x16_t vec_3;
    float32x16_t vec_4;
    float32x16_t vec_5;
    float32x16_t vec_6;
    float32x16_t vec_7;
    __simd__ float lm_tmp[64];
    mfence_sm();
    for (int i = 0; i < len; i += 64) {
        vload2_sm(src0 + row_num * i, vec_0, vec_1);
        vload2_sm(src0 + row_num * i + 32, vec_2, vec_3);
        vstore2_lm(lm_tmp, vec_0, vec_1);
        vstore2_lm(lm_tmp + 32, vec_2, vec_3);
        mfence_lm();
        int remain_len = min(64, len - i);
        for (int j = 0; j < remain_len; j += 8) {
            float tmp0 = lm_tmp[j];
            float tmp1 = lm_tmp[j + 1];
            float tmp2 = lm_tmp[j + 2];
            float tmp3 = lm_tmp[j + 3];
            float tmp4 = lm_tmp[j + 4];
            float tmp5 = lm_tmp[j + 5];
            float tmp6 = lm_tmp[j + 6];
            float tmp7 = lm_tmp[j + 7];
            tmp0 = log(tmp0 * beta);
            tmp1 = log(tmp1 * beta);
            tmp2 = log(tmp2 * beta);
            tmp3 = log(tmp3 * beta);
            tmp4 = log(tmp4 * beta);
            tmp5 = log(tmp5 * beta);
            tmp6 = log(tmp6 * beta);
            tmp7 = log(tmp7 * beta);
            lm_tmp[j] = tmp0;
            lm_tmp[j + 1] = tmp1;
            lm_tmp[j + 2] = tmp2;
            lm_tmp[j + 3] = tmp3;
            lm_tmp[j + 4] = tmp4;
            lm_tmp[j + 5] = tmp5;
            lm_tmp[j + 6] = tmp6;
            lm_tmp[j + 7] = tmp7;
        }
        mfence_lm();
        vload2_sm(src1 + i, vec_0, vec_1);
        vload2_sm(src1 + i + 32, vec_2, vec_3);
        vload2_lm(lm_tmp, vec_4, vec_5);
        vload2_lm(lm_tmp + 32, vec_6, vec_7);
        vec_0 = svmac_float32x16(alpha, vec_0, vec_4);
        vec_1 = svmac_float32x16(alpha, vec_1, vec_5);
        vec_2 = svmac_float32x16(alpha, vec_2, vec_6);
        vec_3 = svmac_float32x16(alpha, vec_3, vec_7);
        vstore2_sm(dst + i, vec_0, vec_1);
        vstore2_sm(dst + i + 32, vec_2, vec_3);
    }
    mfence_sm();
}

#else

#endif
