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

template <typename T_IN, typename T_OUT>
static __device__ void assign_sm_lm_print(_shared_ptr_ T_IN& input, T_OUT& output) {
    output = input;
}
template <>
__device__ void assign_sm_lm_print(_shared_ptr_ float& input, float16& output) {
    asm("float2hfloat.rn %0, %1" : "=&r"(output.val_) : "r"(input));
}
template <>
__device__ void assign_sm_lm_print(_shared_ptr_ float16& input, float& output) {
    asm("hfloat2float.rn %0, %1" : "=&r"(output) : "r"(input.val_));
}
template <>
__device__ void assign_sm_lm_print(_shared_ptr_ float& input, bfloat16& output) {
    float tmp_fp32 = input;
    uint32_t tmp = *(reinterpret_cast<uint32_t*>(&tmp_fp32));
    output.val_ = tmp >> 16;
}
template <>
__device__ void assign_sm_lm_print(_shared_ptr_ bfloat16& input, float& output) {
    uint32_t tmp = ((uint32_t)(input.val_)) << 16;
    output = *(reinterpret_cast<float*>(&tmp));
}

template <typename DATA_TYPE>
static __device__ inline void fa_print_value(int addr);

template <> __device__ inline void fa_print_value<float>(int addr) {
    float data_fp32;
    assign_sm_lm_print(reinterpret_cast<_shared_ptr_ float*>(addr)[0], data_fp32);
    printf("%10.6f ", data_fp32);
}

template <> __device__ inline void fa_print_value<float16>(int addr) {
    float data_fp32;
    assign_sm_lm_print(reinterpret_cast<_shared_ptr_ float16*>(addr)[0], data_fp32);
    printf("%10.6f ", data_fp32);
}

template <> __device__ inline void fa_print_value<xbfloat16>(int addr) {
    float data_fp32;
    assign_sm_lm_print(reinterpret_cast<_shared_ptr_ xbfloat16*>(addr)[0], data_fp32);
    printf("%10.6f ", data_fp32);
}

template <> __device__ inline void fa_print_value<int>(int addr) {
    int data_int;
    assign_sm_lm_print(reinterpret_cast<_shared_ptr_ int*>(addr)[0], data_int);
    printf("%6d ", data_int);
}

template <> __device__ inline void fa_print_value<int16_t>(int addr) {
    int data_int;
    assign_sm_lm_print(reinterpret_cast<_shared_ptr_ int16_t*>(addr)[0], data_int);
    printf("%6d ", data_int);
}

template <> __device__ inline void fa_print_value<int8_t>(int addr) {
    int data_int;
    assign_sm_lm_print(reinterpret_cast<_shared_ptr_ int8_t*>(addr)[0], data_int);
    printf("%4d ", data_int);
}

template <typename DATA_TYPE>
static __device__ inline void fa_print_value(uint32_t data, int offset_in_word);

template <> __device__ inline void fa_print_value<float>(uint32_t data, int offset_in_word) {
    printf("%10.6f ", reinterpret_cast<float*>(&data)[0]);
}

template <> __device__ inline void fa_print_value<float16>(uint32_t data, int offset_in_word) {
    uint16_t data_tmp;
    data_tmp = (data >> (offset_in_word * 16)) & 0xFFFF;
    printf("%10.6f ", static_cast<float>(reinterpret_cast<float16*>(&data_tmp)[0]));
}
template <> __device__ inline void fa_print_value<xbfloat16>(uint32_t data, int offset_in_word) {
    uint16_t data_tmp;
    data_tmp = (data >> (offset_in_word * 16)) & 0xFFFF;
    printf("%10.6f ", static_cast<float>(reinterpret_cast<xbfloat16*>(&data_tmp)[0]));
}

template <> __device__ inline void fa_print_value<int>(uint32_t data, int offset_in_word) {
    printf("%6d ", reinterpret_cast<int*>(&data)[0]);
}

template <> __device__ inline void fa_print_value<int16_t>(uint32_t data, int offset_in_word) {
    uint16_t data_tmp;
    data_tmp = (data >> (offset_in_word * 16)) & 0xFFFF;
    printf("%6d ", static_cast<int>(reinterpret_cast<int16_t*>(&data_tmp)[0]));
}

template <> __device__ inline void fa_print_value<int8_t>(uint32_t data, int offset_in_word) {
    uint8_t data_tmp;
    data_tmp = (data >> (offset_in_word * 8)) & 0xFF;
    printf("%4d ", static_cast<int>(reinterpret_cast<int8_t*>(&data_tmp)[0]));
}

template <SDNN_SRAM sram, typename T, bool transed = false>
__device__ inline void fa_print_2d(int sram_addr, int m, int n, int stride = -1, int m_start = -1, int n_start = -1,
        int m_end = -1, int n_end = -1) {
    constexpr int nbanks = unisram_2d_cfg<T>::nbanks;
    constexpr int elements_in_word = 4 / sizeof(T);
    constexpr int k_elements_in_block = 64 / sizeof(T);
    sdnn_xfence();
    stride = (stride == -1) ? n : stride;
    if constexpr(sram == UNISRAM_L2R) {
        stride = roundup(n, nbanks);
    }
    m_start = (m_start == -1) ? 0 : m_start;
    n_start = (n_start == -1) ? 0 : n_start;
    m_end = (m_end == -1) ? m : m_end;
    n_end = (n_end == -1) ? n : n_end;
    int rows = transed ? n_end - n_start: m_end - m_start;
    int cols = transed ? m_end - m_start: n_end - n_start;
    if constexpr(sram == L1D || sram == L1W) {
        sdnn_lock(MAC, 0);
        for (int i = 0; i < rows; i++) {
            for (int j = 0; j < cols; j++) {
                int offset = 0;
                int offset_in_word = 0;
                if constexpr(transed) {
                    offset = (i + n_start) / 16 * 1024 * roundup_div(m, k_elements_in_block) +
                            (j + m_start) / elements_in_word * 64 + ((i + n_start) % 16) * 4;
                    offset_in_word = (j + m_start) % elements_in_word;
                } else {
                    offset = (j + n_start) / 16 * 1024 * roundup_div(m, k_elements_in_block) +
                            (i + m_start) / elements_in_word * 64 + ((j + n_start) % 16) * 4;
                    offset_in_word = (i + m_start) % elements_in_word;
                }
                uint32_t ret = sdnn_ld_sd_sram(sdnn_sram_to_ld_sd_sram(sram), sram_addr + offset);
                fa_print_value<T>(ret, offset_in_word);
            }
            printf("\n");
        }
        printf("\n");
        sdnn_unlock(MAC);
    } else {
        for (int i = 0; i < rows; i++) {
            for (int j = 0; j < cols; j++) {
                int offset = 0;
                if constexpr(sram == UNISRAM_2D) {
                    if constexpr(transed) {
                        offset = (i + n_start) / nbanks * m * nbanks + (j + m_start) * nbanks + (i + n_start) % nbanks;
                    } else {
                        offset = (j + n_start) / nbanks * m * nbanks + (i + m_start) * nbanks + (j + n_start) % nbanks;
                    }
                } else {
                    offset = transed ? (j + m_start) * stride + (i + n_start) : (i + m_start) * stride + (j + n_start);
                }
                fa_print_value<T>(sram_addr + offset * sizeof(T));
            }
            printf("\n");
        }
        printf("\n");
    }
}
