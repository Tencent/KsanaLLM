# GEMM Algorithm Search User Guide

1. Use NVTX and nsight system to record the common values of gemm mnk during inference.

2. After compiling the source code, use `./bin/best_gemm_algo_search` to find the best configuration.

3. Place the best configuration in the model directory.

## Example

1. Using NVTX and nsight system, we can obtain `llama2-13b_gemm_mnk_stats_summary.xlsx`.

2. From the statistics, we know the following information:
   - `batchsize=1`.
   - The range of `m` is [1, 4057].
   - `n` does not need a range; it must be one of 7680, 5120, 6912, or 16001.
   - `k` does not need a range; it must be one of 2560, 5120, or 6912.
   - The model and computation process are both `fp16`.
   - The weights are not transposed.

3. Therefore, we can execute the following commands to get the optimal configuration.
```bash
# Clear configuration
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