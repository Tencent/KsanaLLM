# GEMM算法搜索使用指南

1. 使用NVTX和nsight system将推理过程中常见的gemm mnk的值记录下来。

2. 编译源码后使用./bin/best_gemm_algo_search搜索出最佳配置。

3. 将最佳配置放到模型目录下。

## 实例

1. 通过NVTX和nsight system我们可以得出llama2-13b_gemm_mnk_stats_summary.xlsx。

2. 通过统计得知以下信息
  - batchsize=1。
  - m的范围是[1, 4057]。
  - n不需要范围，他肯定是7680，5120、6912、16001其中一个。
  - k不需要范围，他肯定是2560，5120、6912其中一个。
  - 由于模型和计算过程都是fp16。
  - weight都没有transpose过。

3. 所以我们可以执行以下命令得到最优配置。
```
# 清理配置
rm gemm_algo_map.yaml && echo "" > gemm_algo_map.yaml
./bin/search_best_gemm_algo --batch_size 1 --max_m 4057 --n 7680 --k 2560 --output_file gemm_algo_map.yaml
./bin/search_best_gemm_algo --batch_size 1 --max_m 4057 --n 7680 --k 5120 --output_file gemm_algo_map.yaml
./bin/search_best_gemm_algo --batch_size 1 --max_m 4057 --n 7680 --k 6912 --output_file gemm_algo_map.yaml
./bin/search_best_gemm_algo --batch_size 1 --max_m 4057 --n 5120 --k 2560 --output_file gemm_algo_map.yaml
./bin/search_best_gemm_algo --batch_size 1 --max_m 4057 --n 5120 --k 5120 --output_file gemm_algo_map.yaml
./bin/search_best_gemm_algo --batch_size 1 --max_m 4057 --n 5120 --k 6912 --output_file gemm_algo_map.yaml
./bin/search_best_gemm_algo --batch_size 1 --max_m 4057 --n 6912 --k 2560 --output_file gemm_algo_map.yaml
./bin/search_best_gemm_algo --batch_size 1 --max_m 4057 --n 6912 --k 5120 --output_file gemm_algo_map.yaml
./bin/search_best_gemm_algo --batch_size 1 --max_m 4057 --n 6912 --k 6912 --output_file gemm_algo_map.yaml
./bin/search_best_gemm_algo --batch_size 1 --max_m 4057 --n 16001 --k 2560 --output_file gemm_algo_map.yaml
./bin/search_best_gemm_algo --batch_size 1 --max_m 4057 --n 16001 --k 5120 --output_file gemm_algo_map.yaml
./bin/search_best_gemm_algo --batch_size 1 --max_m 4057 --n 16001 --k 6912 --output_file gemm_algo_map.yaml
```