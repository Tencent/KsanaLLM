# Copyright 2024 Tencent Inc.  All rights reserved.
#
# ==============================================================================

import argparse
import csv
import os
import logging

logging.basicConfig(
    level=logging.INFO,  # 设置日志级别
    format="%(asctime)s - %(levelname)s - %(message)s",  # 设置日志格式
)


# Define a function to parse command line arguments
def args_config():
    parser = argparse.ArgumentParser()
    parser.add_argument('--generator_bin_path',
                        type=str,
                        default="../../../../build/bin/search_best_gemm_algo",
                        help='The gemm algo searcher binary file path')
    parser.add_argument('--input_file',
                        type=str,
                        default="gemm_problem_space_template.csv",
                        help='GEMM problem space')
    parser.add_argument('--output_file',
                        type=str,
                        default="gemm_algo_map.yaml",
                        help='profile result')
    args = parser.parse_args()
    return args


if __name__ == "__main__":
    args = args_config()
    csv_file_path = args.input_file

    def read_csv_file(file_path):
        data = []
        with open(file_path, mode='r', newline='',
                  encoding='utf-8') as csvfile:
            csv_reader = csv.DictReader(csvfile)
            for row in csv_reader:
                data.append(row)
        return data

    csv_data = read_csv_file(csv_file_path)
    for row in csv_data:
        batch_size = row['batch_size']
        m = row['m']
        n = row['n']
        k = row['k']
        input_dtype = row['input_dtype']
        output_dtype = row['output_dtype']
        inner_compute_dtype = row['inner_compute_dtype']
        input_a_transop = row['input_a_transop']
        input_b_transop = row['input_b_transop']

        cmd_raw_item = [args.generator_bin_path]
        for metric_key in row:
            cmd_raw_item += ["--%s" % metric_key, row[metric_key]]
        cmd_str = " ".join(cmd_raw_item)
        logging.info(f"Run command: {cmd_str}")
        os.system(cmd_str)
