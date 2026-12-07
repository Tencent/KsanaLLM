/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <cstddef>
#include <cstdint>

namespace ksana_llm {

/**
 * @brief 计算连续内存区域的 CRC32C（Castagnoli 多项式 0x1EDC6F41）校验值。
 *
 * 运行时按 CPU 特性自动派发：x86_64 支持 SSE4.2 时走单线程 3 路指令级并行
 * crc32q/crc32b（循环内 3 个独立累加器同时在飞，分块边界用 GF(2) 移位查表合并，
 * 结果与单路 CRC32C 逐字节等价），ARMv8 CRC32 特性开启时走 __crc32cd/__crc32cb，
 * 否则回落到 slice-by-8 软件查表实现。支持任意对齐与任意长度（含非 8 整除尾部）。
 *
 * @param data 待校验内存起始指针
 * @param len 字节长度
 * @param init_crc 初始 CRC 值（用于分段增量计算，默认 0）
 * @return 32 位 CRC32C 校验值
 */
uint32_t Crc32c(const void* data, size_t len, uint32_t init_crc = 0);

/**
 * @brief 单路硬件 CRC32C 实现（不支持硬件指令时回落软件），用于单测逐字节等价对照与基准测试。
 *
 * @param data 待校验内存起始指针
 * @param len 字节长度
 * @param init_crc 初始 CRC 值（默认 0）
 * @return 32 位 CRC32C 校验值
 */
uint32_t Crc32cSingleWay(const void* data, size_t len, uint32_t init_crc = 0);

/**
 * @brief 纯软件 slice-by-8 CRC32C 实现，用作无硬件指令平台兜底与单测比对基准。
 *
 * @param data 待校验内存起始指针
 * @param len 字节长度
 * @param init_crc 初始 CRC 值（默认 0）
 * @return 32 位 CRC32C 校验值
 */
uint32_t Crc32cSoftware(const void* data, size_t len, uint32_t init_crc = 0);

/**
 * @brief 返回当前进程是否命中硬件 CRC32C 加速路径（结果在首次调用时缓存）。
 *
 * @return 命中硬件加速路径返回 true
 */
bool Crc32cHasHardwareSupport();

}  // namespace ksana_llm
