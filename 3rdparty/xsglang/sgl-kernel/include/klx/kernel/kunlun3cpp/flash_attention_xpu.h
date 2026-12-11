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

#include "xpu/kernel/sdnn.h"
#ifdef __XPU3__
#include "xpu/kernel/sdnn3_debug.h"
#endif

template <typename T>
static __device__ inline float negative_infinity() {
    return float(-1.7005809656952787e+38f);
}
template <>
__device__ inline float negative_infinity<float16>() {
    return float(-10000.0f);
}
template <>
__device__ inline float negative_infinity<xbfloat16>() {
    return float(-30000.0f);
}

// caculata unisram addr
#define ADDR_AND_NUM_INTER(block_name)                                                                                 \
    __device__ inline int block_name##_addr(int block_idx) {                                                           \
        return _##block_name##_addr + (block_idx % _##block_name##_block_num) * _##block_name##_block_size;            \
    }                                                                                                                  \
    __device__ inline int block_name##_block_size() { return _##block_name##_block_size; }                             \
    __device__ inline int block_name##_block_num() { return _##block_name##_block_num; }                               \
    __device__ inline int block_name##_signal_num() { return _##block_name##_signal_num; }

// #define SIGNAL_WAIT_DEBUG

/***************************signal_wait*****************************/
#define SYNC_ALL 0
#define SYNC_LOAD_TABLE 1

template <typename T>
struct mac_in_type {
    typedef T GEMM_IN_T;
};
template <>
struct mac_in_type<tfloat32> {
    typedef float GEMM_IN_T;
};

template <typename data_type>
struct size_of {
    static const int byte_num = 1;
    static const int shift_num = 0;
};
template <>
struct size_of<int8_t> {
    static const int byte_num = 1;
    static const int shift_num = 0;
};
template <>
struct size_of<int16_t> {
    static const int byte_num = 2;
    static const int shift_num = 1;
};
template <>
struct size_of<float16> {
    static const int byte_num = 2;
    static const int shift_num = 1;
};
template <>
struct size_of<xbfloat16> {
    static const int byte_num = 2;
    static const int shift_num = 1;
};
template <>
struct size_of<bfloat16> {
    static const int byte_num = 2;
    static const int shift_num = 1;
};
template <>
struct size_of<float> {
    static const int byte_num = 4;
    static const int shift_num = 2;
};
template <>
struct size_of<tfloat32> {
    static const int byte_num = 4;
    static const int shift_num = 2;
};

template <typename data_type>
__device__ inline int element_num(int element_len) {
    return element_len >> size_of<data_type>::shift_num;
}
template <typename data_type>
__device__ inline int element_len(int element_num) {
    return element_num << size_of<data_type>::shift_num;
}

template <typename data_type>
struct l1dw {
    static __device__ inline int aligned_k(int k) {
        return roundup32(k);
    };
};

template <>
struct l1dw<int8_t> {
    static __device__ inline int aligned_k(int k) {
        return roundup64(k);
    }
};
template <>
struct l1dw<int16_t> {
    static __device__ inline int aligned_k(int k) {
        return roundup32(k);
    }
};
template <>
struct l1dw<float16> {
    static __device__ inline int aligned_k(int k) {
        return roundup32(k);
    }
};
template <>
struct l1dw<xbfloat16> {
    static __device__ inline int aligned_k(int k) {
        return roundup32(k);
    }
};
template <>
struct l1dw<float> {
    static __device__ inline int aligned_k(int k) {
        return roundup16(k);
    }
};
#ifdef __XPU3__
template <>
struct l1dw<int8_wo_t> {
    static __device__ inline int aligned_k(int k) {
        return roundup64(k);
    }
};
#endif
template <>
struct l1dw<tfloat32> {
    static __device__ inline int aligned_k(int k) {
        return roundup16(k);
    }
};

template <typename data_type>
struct rs_data_type {
    static const RS_DATA_TYPE type = RS_FP32;
};

template <>
struct rs_data_type<float16> {
    static const RS_DATA_TYPE type = RS_FP16;
};
template <>
struct rs_data_type<xbfloat16> {
    static const RS_DATA_TYPE type = RS_DATA_TYPE(5);
};

template <typename data_type>
__device__ int l1dw_offset(int aligned_k, int offset_mn, int offset_k) {
    int full_bank_cnt = div16(offset_mn);
    int part_bank_num = mod16(offset_mn);
    return element_len<data_type>(((full_bank_cnt * aligned_k + offset_k) << 4) + part_bank_num);
}

template <typename data_type>
__device__ inline int l1dw_aligned_k_byte(int k) {
    return roundup64(element_len<data_type>(k));
}

template <typename data_type>
__device__ inline int l1e_aligned_col_byte(int col) {
    return roundup128(element_len<data_type>(col));
}

template <typename data_type>
__device__ inline int l1e_block_size(int row, int col) {
    return row * l1e_aligned_col_byte<data_type>(col);
}

__device__ inline void xdnn_signal(int dst_core_idx) {
#ifdef SIGNAL_WAIT_DEBUG
    printf("core(%d) signal core(%d)\n", core_id(), dst_core_idx);
#endif
    sdnn_xsignal_event(dst_core_idx);
}

__device__ inline void xdnn_wait(int src_core_idx) {
#ifdef SIGNAL_WAIT_DEBUG
    printf("core(%d) wait core(%d)\n", core_id(), src_core_idx);
#endif
    sdnn_xwait_event(src_core_idx);
}
__device__ inline void xdnn_wait(int src_core_idx, int& init_signal_cnt) {
#ifdef SIGNAL_WAIT_DEBUG
    printf("core(%d) wait core(%d)\n", core_id(), src_core_idx);
#endif
    if (init_signal_cnt > 0) {
        init_signal_cnt--;
    } else {
        sdnn_xwait_event(src_core_idx);
    }
}

__device__ inline void xdnn_wait(int event_id,
        int& init_signal_cnt,
        int& wait_cnt,
        const int max_wait_cnt,
        bool need_wait) {
    if (init_signal_cnt > 0) {
        init_signal_cnt--;
    } else {
        if (need_wait) {
            for (int i = 0; i < wait_cnt + 1; i++) { // clear wait cnt
                sdnn_xwait_event(event_id);
            }
            wait_cnt = 0;
        } else if (wait_cnt > max_wait_cnt) {
            sdnn_xwait_event(event_id);
        } else {
            wait_cnt++;
        }
    }
}

/***************************args*****************************/
class BlockArgs {
private:
    int _q_block_size;
    int _kv_block_size;

public:
    __device__ inline int q_block_size() {
        return _q_block_size;
    }
    __device__ inline int kv_block_size() {
        return _kv_block_size;
    }
    __device__ inline void printf_self() {
        printf("BlockArgs in kernel:\n");
        printf("q_block_size=%d\n", _q_block_size);
        printf("kv_block_size=%d\n", _kv_block_size);
    }
};

class LoadStoreConfig {
private:
    int _load_qkv_row;
    int _store_o_row;

public:
    __device__ inline int load_qkv_row() {
        return _load_qkv_row;
    }
    __device__ inline int store_o_row() {
        return _store_o_row;
    }
    __device__ inline void printf_self() {
        printf("LoadStoreConfig in kernel:\n");
        printf("load_qkv_row=%d\n", _load_qkv_row);
        printf("store_o_row=%d\n", _store_o_row);
    }
};

enum SDNN_CORE {
    DMAI_CORE = 0,
    DS_CORE = 1,
    MAC_QK_CORE = 2,
    EW_CORE = 3,
    DS_QK_CORE = 4,
    MAC_QK_V_CORE = 5,
    RS_CORE = 6,
    DMAO_CORE = 7,
};

__device__ inline float load_max(_global_ptr_ const float* max_gm_ptr) {
    if (max_gm_ptr == nullptr) {
        return 0.0f;
    }
    __local__ float max_lm_ptr[16];
    GM2LM(max_gm_ptr, max_lm_ptr, 12 * sizeof(float));
    float tmp0 = fmax(max_lm_ptr[0], max_lm_ptr[1]);
    float tmp1 = fmax(max_lm_ptr[2], max_lm_ptr[3]);
    float tmp2 = fmax(max_lm_ptr[4], max_lm_ptr[5]);
    float tmp3 = fmax(max_lm_ptr[6], max_lm_ptr[7]);
    float tmp4 = fmax(max_lm_ptr[8], max_lm_ptr[9]);
    float tmp5 = fmax(max_lm_ptr[10], max_lm_ptr[11]);
    float abs_max_val0 = fmax(tmp0, fmax(tmp1, tmp2));
    float abs_max_val1 = fmax(tmp3, fmax(tmp4, tmp5));
    return fmax(abs_max_val0, abs_max_val1);
}

template <typename mac_type>
struct dequant {
    static __device__ inline float scale(float max_a, float max_b) {
        return 0.0f;
    }
};

template <>
struct dequant<int16_t> {
    static __device__ inline float scale(float max_a, float max_b) {
        float magic_number = 0;
        *(int*)(&magic_number) = 0x30800200; // 1/(2^15-1)^2
        return max_a * max_b * magic_number;
    }
};

template <>
struct dequant<int8_t> {
    static __device__ inline float scale(float max_a, float max_b) {
        float magic_number = 0;
        *(int*)(&magic_number) = 0x38820610; // 1/(2^7-1)^2
        return max_a * max_b * magic_number;
    }
};

#if defined(__XPU3__)
template <>
struct dequant<int4_wo_int8> {
    static __device__ inline float scale(float max_a, float max_b) {
        float magic_number = 0;
        *(int*)(&magic_number) = 0x3a937005; // 1/((2^7-1)*(2^3-1))
        return max_a * max_b * magic_number;
    }
};
#endif

class DMAINArgs {
private:
    float _max_q;
    float _max_k;
    float _max_v;
    float _max_k_cache = 1.f;
    float _max_v_cache = 1.f;

public:
    __device__ inline float max_q() {
        return _max_q;
    }
    __device__ inline float max_k() {
        return _max_k;
    }
    __device__ inline float max_v() {
        return _max_v;
    }
    __device__ inline float max_k_cache() {
        return _max_k_cache;
    }
    __device__ inline float max_v_cache() {
        return _max_v_cache;
    }
    __device__ DMAINArgs(_global_ptr_ const float* max_q_ptr,
            _global_ptr_ const float* max_k_ptr,
            _global_ptr_ const float* max_v_ptr,
            _global_ptr_ const float* max_k_cache_ptr = nullptr,
            _global_ptr_ const float* max_v_cache_ptr = nullptr) {
        _max_q = load_max(max_q_ptr);
        _max_k = load_max(max_k_ptr);
        _max_v = load_max(max_v_ptr);
        _max_k_cache = load_max(max_k_cache_ptr);
        _max_v_cache = load_max(max_v_cache_ptr);
    }

    __device__ void print() {
        printf("max_q(%f) max_k(%f) max_v(%f) max_k_cache(%f) max_v_cache(%f)\n",
                max_q(),
                max_k(),
                max_v(),
                max_k_cache(),
                max_v_cache());
    }
};

template <typename mac_type>
class MACArgs {
private:
    float _dequant_scale[3];

public:
    __device__ float* dequant_scale() {
        return _dequant_scale;
    }

    __device__ MACArgs(_global_ptr_ const float* max_a_ptr, _global_ptr_ const float* max_b_ptr) {
        float max_a = load_max(max_a_ptr);
        float max_b = load_max(max_b_ptr);
        _dequant_scale[0] = dequant<mac_type>::scale(max_a, max_b);
    }

    __device__ void print() {
        printf("dequant_scale(%f:%x)\n", _dequant_scale[0], *reinterpret_cast<int*>(_dequant_scale));
    }
};

__device__ inline void store_max(_global_ptr_ float* max_res_gm_ptr) {
    if (max_res_gm_ptr != nullptr) {
        __local__ float max_res_lm_ptr[8];
        sdnn_lock(EW, 0);
        max_res_lm_ptr[0] = ew_ld_max<float>();
        sdnn_unlock(EW);
        mfence_lm();
        for (int idx = cluster_id(); idx < 12; idx += cluster_num()) {
            LM2GM(max_res_lm_ptr, max_res_gm_ptr + idx, 1 * sizeof(float));
        }
    }
}

template <typename ew_type>
class EWArgs {
private:
    long long _max_res_ptr;

public:
    __device__ _global_ptr_ float* max_res_ptr() {
        return (_global_ptr_ float*)_max_res_ptr;
    }

    __device__ EWArgs(_global_ptr_ float* max_res_ptr) {
        _max_res_ptr = (long long)max_res_ptr;
        sdnn_lock(EW, 0);
        ew_cfg_max_init(0.0f);
        ew_cfg_raw_hazard_check(1);
        ew_cfg_datatype(ew_cfg<ew_type>::data_type);
        sdnn_unlock(EW);
    }

    __device__ ~EWArgs() {
        sdnn_lock(EW, 0);
        ew_cfg_raw_hazard_check(0);
        sdnn_unlock(EW);
        store_max(max_res_ptr());
    }
};

template <typename T>
static __device__ void load_1_ewtable_event_base(_global_ptr_ const float* ewtable, int packed_id) {
    if (!need_table(packed_id)) {
        return;
    }

    if (core_id() == 0) { // only use core-0
        T* dma_table_buf = (T*)(0);
        typedef typename ndarray_trait<UNISRAM_2D, T>::TV us_2d_t;
        us_2d_t* ds_table_buf = (us_2d_t*)(roundup(sizeof(T) * (k_lens + b_lens), 128));

        constexpr LOCK_SEMANTIC lock = PURE_LOCK;
        dmai_load_1_ewtable<float, T, lock>(ewtable, dma_table_buf);
        // wait for dmai done
        sdnn_xsignal_event(SYNC_LOAD_TABLE);
        sdnn_xwait_event(SYNC_LOAD_TABLE);

        ds_load_1_ewtable<T, lock>(dma_table_buf, ds_table_buf);
        // wait for ds done
        sdnn_xsignal_event(SYNC_LOAD_TABLE);
        sdnn_xwait_event(SYNC_LOAD_TABLE);
#if 1
        int table_id = unpack_ew_table_id(packed_id);
        EW_LUT_MODE lut_mode = unpack_ew_lut_mode(packed_id);
        T lut_min = (T)unpack_ew_lut_min(ewtable, packed_id);
        EW_LUT_RANGE lut_range = unpack_ew_lut_range(packed_id);
        int split_full_mode = unpack_ew_split_full_mode(packed_id);
        int inter_mode = unpack_ew_inter_mode(packed_id);
        scheduler_lock<lock>(EW);
        ew_cfg_datatype(ew_type_trait<T>::datatype_cfg);
        // set to EW_NOACT before change ewtable_mode
        // otherwise activation_type may conflict with ewtable_mode
        ew_cfg_act_type(EW_NOACT);
        ew_cfg_lut_mode0(split_full_mode, inter_mode, table_id);
        ew_cfg_lut_mode1(0, 0, lut_mode);

        ew_cfg_lut_range(lut_min, lut_range, (T)0.f /*useless in kb mode*/);
        if (inter_mode) {
            ew_cfg_lut_overflow((T)0.0f, (T)0.0f);
        }
        ew_cfg_lut_k(ds_table_buf);          // first k_lens row belongs to table-k
        ew_cfg_lut_b(&ds_table_buf[k_lens]); // next b_lens row belongs to table-b
        scheduler_unlock<lock>(EW);
#else
        ew_load_1_ewtable<float, T, lock>(ds_table_buf, ewtable, packed_id);
#endif
    }
    // event sync all
    sdnn_xsignal_event(SYNC_ALL);
    for (int i = 0; i < core_num(); i++) {
        sdnn_xwait_event(SYNC_ALL);
    }
}

__device__ inline void init_dmao_dummy_reg() {
    float value = -20000.0f;
    sdnn_lock(DMAOUT, 0);
    for (int i = 0; i < 32; i++) {
        dma_cfg_dummy(i, value);
    }
    sdnn_unlock(DMAOUT);
}

/***************************print_sram_2d_l1e*****************************/
template <typename T>
__device__ void print_l1e_sram_2d(int unisram_l1e_addr, int row, int col, float scale = 1.0f) {}
template <>
__device__ void print_l1e_sram_2d<float>(int unisram_l1e_addr, int row, int col, float scale) {
    sdnn_xfence();
    constexpr int nbanks = unisram_2d_cfg<float>::nbanks;
    _shared_ptr_ float* tmp = (_shared_ptr_ float*)unisram_l1e_addr;
    for (int i = 0; i < row; i++) {
        for (int j = 0; j < col; j++) {
            printf("%0.7f ",
                    static_cast<float>((*(tmp + row * nbanks * (j / nbanks) + i * nbanks + j % nbanks))) * scale);
        }
        printf("\n");
    }
    sdnn_xfence();
}

template <>
__device__ void print_l1e_sram_2d<float16>(int unisram_l1e_addr, int row, int col, float scale) {
    sdnn_xfence();
    constexpr int nbanks = unisram_2d_cfg<float16>::nbanks;
    _shared_ptr_ float16* tmp = (_shared_ptr_ float16*)unisram_l1e_addr;
    for (int i = 0; i < row; i++) {
        for (int j = 0; j < col; j++) {
            printf("%0.7f ", float162float(*(tmp + row * nbanks * (j / nbanks) + i * nbanks + j % nbanks)) * scale);
        }
        printf("\n");
    }
    sdnn_xfence();
}
/***************************print_sram*****************************/

template <typename T>
__device__ inline void print_value(const __shared__ T value) {
    printf("%d ", static_cast<int>(value));
    return;
}
template <>
__device__ inline void print_value<float>(const __shared__ float value) {
    printf("%0.3f ", value);
    return;
}
template <>
__device__ inline void print_value<float16>(const __shared__ float16 value) {
    printf("%0.3f ", float162float(value));
    return;
}

template <typename T>
__device__ void print_sram_1d(int unisram_l1d_addr, int len) {
    sdnn_xfence();
    _shared_ptr_ T* tmp = (_shared_ptr_ T*)unisram_l1d_addr;
    for (int i = 0; i < len; i++) {
        print_value(tmp[i]);
    }
    printf("\n");
    sdnn_xfence();
}

template __device__ void print_sram_1d<float>(int, int);
template __device__ void print_sram_1d<float16>(int, int);
template __device__ void print_sram_1d<int>(int, int);
template __device__ void print_sram_1d<int16_t>(int, int);
template __device__ void print_sram_1d<int8_t>(int, int);

template <typename T>
__device__ void print_sram_2d(int unisram_addr, int row, int col, int ld = -1) {
    sdnn_xfence();
    _shared_ptr_ T* tmp = (_shared_ptr_ T*)unisram_addr;
    ld = ld == -1 ? col : ld;
    for (int i = 0; i < row; ++i) {
        int offset = i * ld;
        for (int j = 0; j < col; ++j) {
            print_value(tmp[offset + j]);
        }
        printf("\n");
    }
    printf("\n");
    sdnn_xfence();
}

template __device__ void print_sram_2d<float>(int, int, int, int);
template __device__ void print_sram_2d<float16>(int, int, int, int);
template __device__ void print_sram_2d<int>(int, int, int, int);
template __device__ void print_sram_2d<int16_t>(int, int, int, int);

/***************************gen_casual_mask*****************************/
#if defined(__XPU3__)
static __device__ __attribute__((noinline)) void memset_sm_float(_shared_ptr_ float* smptr,
        int size,
        float val = 0.0f) {
    float32x16_t vec0;
    __asm__("vxor.f.mz vr1{mr0}, vr1, vr1\t\n"
            "vor.f.mz %0{mr0}, %1, vr1\t\n"
            : "=&v"(vec0)
            : "r"(val)
            : "vr1");
    int len16 = rounddown16(size);
    for (int __i = 0; __i < len16; __i += 16) {
        vstore_sm_float32x16(smptr + __i, vec0);
    }
    mfence_sm();
    for (int _j = len16; _j < size; _j++) {
        smptr[_j] = val;
    }
}
static __device__ __attribute__((noinline)) void memset_sm_float16(_shared_ptr_ int16_t* smptr, int size, int16_t val) {
    int16x32_t vec0;
    __asm__("vxor.f.mz vr1{mr0}, vr1, vr1\t\n"
            "vor.hf.mz %0{mr0}, %1, vr1\t\n"
            : "=&v"(vec0)
            : "r"(val)
            : "vr1");
    int len32 = rounddown32(size);
    for (int __i = 0; __i < len32; __i += 32) {
        vstore_sm_int16x32(smptr + __i, vec0);
    }
    for (int _j = len32; _j < size; _j++) {
        smptr[_j] = val;
    }
}
#else
static __device__ __attribute__((noinline)) void memset_sm_float(_shared_ptr_ float* smptr,
        int size,
        float val = 0.0f) {
    for (int _j = 0; _j < size; _j++) {
        smptr[_j] = val;
    }
}
static __device__ __attribute__((noinline)) void memset_sm_float16(_shared_ptr_ int16_t* smptr, int size, int16_t val) {
    for (int _j = 0; _j < size; _j++) {
        smptr[_j] = val;
    }
}
#endif

template <typename T>
__device__ void gen_casual_mask(_shared_ptr_ T* base_casual_mask_ptr, int row, int col) {}

template <>
__device__ void gen_casual_mask<float>(_shared_ptr_ float* base_casual_mask_ptr, int row, int col) {
    constexpr int nbanks = unisram_2d_cfg<float>::nbanks;
    _shared_ptr_ float* casual_mask_ptr = base_casual_mask_ptr + row * nbanks * core_id();
    float zero_tmp = 0.f;
    float mask_tmp = negative_infinity<float>();

    int col_loop = roundup_div(col, nbanks);
    int col_loop_start = 0;
    int col_loop_end = 0;

    partition(core_id(), core_num(), col_loop, 1, &col_loop_start, &col_loop_end);
    for (int col_loop_idx = col_loop_start; col_loop_idx < col_loop_end; col_loop_idx++) {
        for (int row_id = 0; row_id < row; row_id++) {
            memset_sm_float(casual_mask_ptr + row_id * nbanks, nbanks, zero_tmp);
        }
        for (int row_id = nbanks * col_loop_idx; row_id < nbanks * (col_loop_idx + 1); row_id++) {
            for (int col_id = nbanks * col_loop_idx; col_id < row_id; col_id++) {
                casual_mask_ptr[row_id * nbanks + col_id - nbanks * col_loop_idx] = mask_tmp;
            }
            for (int col_id = row_id; col_id < nbanks * (col_loop_idx + 1); col_id++) {
                casual_mask_ptr[row_id * nbanks + col_id - nbanks * col_loop_idx] = zero_tmp;
            }
        }
        for (int row_id = nbanks * (col_loop_idx + 1); row_id < row; row_id++) {
            memset_sm_float(casual_mask_ptr + row_id * nbanks, nbanks, mask_tmp);
        }
    }
    mfence();
    sync_all();
}

template <>
__device__ void gen_casual_mask<float16>(_shared_ptr_ float16* base_casual_mask_ptr, int row, int col) {
    constexpr int nbanks = unisram_2d_cfg<float16>::nbanks;
    _shared_ptr_ int16_t* casual_mask_ptr =
            reinterpret_cast<_shared_ptr_ int16_t*>(base_casual_mask_ptr) + row * nbanks * core_id();
    int16_t zero_tmp = 0x0000;
    int16_t mask_tmp = 0xf4e2;

    int col_loop = roundup_div(col, nbanks);
    int col_loop_start = 0;
    int col_loop_end = 0;

    partition(core_id(), core_num(), col_loop, 1, &col_loop_start, &col_loop_end);
    for (int col_loop_idx = col_loop_start; col_loop_idx < col_loop_end; col_loop_idx++) {
        for (int row_id = 0; row_id < row; row_id++) {
            memset_sm_float16(casual_mask_ptr + row_id * nbanks, nbanks, zero_tmp);
        }
        for (int row_id = nbanks * col_loop_idx; row_id < nbanks * (col_loop_idx + 1); row_id++) {
            for (int col_id = nbanks * col_loop_idx; col_id < row_id; col_id++) {
                casual_mask_ptr[row_id * nbanks + col_id - nbanks * col_loop_idx] = mask_tmp;
            }
            for (int col_id = row_id; col_id < nbanks * (col_loop_idx + 1); col_id++) {
                casual_mask_ptr[row_id * nbanks + col_id - nbanks * col_loop_idx] = zero_tmp;
            }
        }
        for (int row_id = nbanks * (col_loop_idx + 1); row_id < row; row_id++) {
            memset_sm_float16(casual_mask_ptr + row_id * nbanks, nbanks, mask_tmp);
        }
    }
    mfence();
    sync_all();
}

template <typename T_IN, typename T_OUT>
__device__ void assign_lm_sm(T_IN& input, _shared_ptr_ T_OUT& output) {
    output = input;
}
template <>
__device__ void assign_lm_sm(float& input, _shared_ptr_ float16& output) {
    asm("float2hfloat.rn %0, %1" : "=&r"(output.val_) : "r"(input));
}
template <>
__device__ void assign_lm_sm(float16& input, _shared_ptr_ float& output) {
    asm("hfloat2float.rn %0, %1" : "=&r"(output) : "r"(input.val_));
}

template <typename T>
static __device__ void gen_nbanks_x_nbanks_casual_mask(const int attention_mask_offset) {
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

template <typename T>
static __device__ void gen_nbanks_vector(const int nbanks_vector_addr) {
    __shared_ptr__ T* nbanks_vector_ptr = (__shared_ptr__ T*)(nbanks_vector_addr);
    constexpr int nbanks = unisram_2d_cfg<T>::nbanks;
    float nbanks_tmp = 1.0f;
    for (int row = 0; row < nbanks; row++) {
        assign_lm_sm(nbanks_tmp, nbanks_vector_ptr[row]);
        nbanks_tmp += 1.0f;
    }
    mfence();
}
