BloodTorch 0.5.0 at revision `3d888d4a239c4359d64b7914d3d30c0075c36421` (clean checkout: True), Blood `blood 0.0.25 (#02fef4fd, store vintage #e480e909)`, PyTorch `2.16.0+cu132` with CUDA 13.2, Python 3.14.6.
AMD Ryzen 7 5700X 8-Core Processor, 8 cores and 16 logical, PyTorch default threads 8. GPU: NVIDIA GeForce RTX 3090, 621.14, 24576 MiB, 707 MiB, 8.6, 210 MHz, 2130 MHz, 21.17 W, 34.50. Rounds: 3, windows per round: 2 warmup and 5 sample.

Time per call, median of the sample windows of all rounds. Ratio is BloodTorch divided by PyTorch: below 1, BloodTorch takes less time. Threads: `1` is one thread on both sides, `all` the default of each side (see the protocol), `device` the GPU.

| Case | Threads | BloodTorch | PyTorch | BloodTorch median | PyTorch median | Ratio | Verdict | Note |
| --- | --- | --- | --- | ---: | ---: | ---: | --- | --- |
| add_column_l | 1 | library | library | 7.35 ms | 1.95 ms | 3.769 | slower |  |
| add_column_l | all | library | library | 7.34 ms | 1.76 ms | 4.16 | slower |  |
| add_column_s | 1 | library | library | 228.1 us | 21.6 us | 10.537 | slower |  |
| add_column_s | all | library | library | 226.7 us | 11.5 us | 19.708 | slower |  |
| add_contiguous_l | 1 | library | library | 8.26 ms | 2.82 ms | 2.923 | slower |  |
| add_contiguous_l | all | library | library | 8.23 ms | 3.01 ms | 2.731 | slower |  |
| add_contiguous_s | 1 | library | library | 242.5 us | 28.6 us | 8.481 | slower |  |
| add_contiguous_s | all | library | library | 235.7 us | 14.4 us | 16.351 | slower |  |
| add_row_l | 1 | library | library | 7.51 ms | 2.09 ms | 3.597 | slower |  |
| add_row_l | all | library | library | 7.54 ms | 1.76 ms | 4.288 | slower |  |
| add_row_s | 1 | library | library | 242.3 us | 23.8 us | 10.194 | slower |  |
| add_row_s | all | library | library | 238.4 us | 13.6 us | 17.595 | slower |  |
| matmul_nn_l | 1 | library | library | 27.50 ms | 3.86 ms | 7.123 | slower |  |
| matmul_nn_l | all | library | library | 27.31 ms | 1.21 ms | 22.664 | slower |  |
| matmul_nn_s | 1 | library | library | 467.6 us | 67.7 us | 6.907 | slower |  |
| matmul_nn_s | all | library | library | 470.8 us | 29.0 us | 16.228 | slower |  |
| matmul_nt_l | 1 | library | library | 29.82 ms | 3.88 ms | 7.683 | slower |  |
| matmul_nt_l | all | library | library | 30.14 ms | 1.24 ms | 24.23 | slower |  |
| matmul_nt_s | 1 | library | library | 473.3 us | 69.8 us | 6.779 | slower |  |
| matmul_nt_s | all | library | library | 470.4 us | 29.1 us | 16.144 | slower |  |
| matmul_tn_l | 1 | library | library | 27.46 ms | 4.02 ms | 6.83 | slower |  |
| matmul_tn_l | all | library | library | 27.12 ms | 1.18 ms | 22.923 | slower |  |
| matmul_tn_s | 1 | library | library | 467.9 us | 73.7 us | 6.347 | slower |  |
| matmul_tn_s | all | library | library | 472.4 us | 33.1 us | 14.289 | slower |  |
| matmul_tt_l | 1 | library | library | 397.63 ms | 4.04 ms | 98.412 | slower |  |
| matmul_tt_l | all | library | library | 402.74 ms | 1.23 ms | 326.632 | slower |  |
| matmul_tt_s | 1 | library | library | 4.28 ms | 75.0 us | 57.067 | slower |  |
| matmul_tt_s | all | library | library | 4.28 ms | 36.5 us | 117.154 | slower |  |
| mul_column_l | 1 | library | library | 7.39 ms | 1.94 ms | 3.806 | slower |  |
| mul_column_l | all | library | library | 7.32 ms | 1.75 ms | 4.188 | slower |  |
| mul_column_s | 1 | library | library | 229.8 us | 23.1 us | 9.949 | slower |  |
| mul_column_s | all | library | library | 228.1 us | 12.3 us | 18.58 | slower |  |
| mul_contiguous_l | 1 | library | library | 8.22 ms | 2.84 ms | 2.895 | slower |  |
| mul_contiguous_l | all | library | library | 8.12 ms | 2.98 ms | 2.724 | slower |  |
| mul_contiguous_s | 1 | library | library | 235.5 us | 28.9 us | 8.136 | slower |  |
| mul_contiguous_s | all | library | library | 243.9 us | 14.9 us | 16.32 | slower |  |
| mul_row_l | 1 | library | library | 7.56 ms | 1.98 ms | 3.813 | slower |  |
| mul_row_l | all | library | library | 7.55 ms | 1.72 ms | 4.382 | slower |  |
| mul_row_s | 1 | library | library | 240.6 us | 21.9 us | 10.985 | slower |  |
| mul_row_s | all | library | library | 234.2 us | 12.0 us | 19.534 | slower |  |
| sum_axis0_l | 1 | library | library | 7.54 ms | 3.09 ms | 2.442 | slower |  |
| sum_axis0_l | all | library | library | 7.56 ms | 601.5 us | 12.574 | slower |  |
| sum_axis0_s | 1 | library | library | 200.7 us | 33.8 us | 5.945 | slower |  |
| sum_axis0_s | all | library | library | 185.8 us | 13.3 us | 13.941 | slower |  |
| sum_axis1_l | 1 | library | library | 5.56 ms | 1.12 ms | 4.969 | slower |  |
| sum_axis1_l | all | library | library | 5.55 ms | 227.5 us | 24.4 | slower |  |
| sum_axis1_s | 1 | library | library | 172.4 us | 33.9 us | 5.09 | slower |  |
| sum_axis1_s | all | library | library | 172.6 us | 12.4 us | 13.914 | slower |  |
| gpt_l2w64_r16_c128 | 1 | composed | compiled | 186.97 ms | 73.64 ms | 2.539 | slower |  |
| gpt_l2w64_r16_c128 | 1 | composed | eager | 186.97 ms | 35.12 ms | 5.323 | slower |  |
| gpt_l2w64_r16_c128 | 1 | specialized | compiled | 133.81 ms | 73.64 ms | 1.817 | slower |  |
| gpt_l2w64_r16_c128 | 1 | specialized | eager | 133.81 ms | 35.12 ms | 3.81 | slower |  |
| gpt_l2w64_r16_c128 | all | composed | compiled | 187.88 ms | 29.12 ms | 6.451 | slower |  |
| gpt_l2w64_r16_c128 | all | composed | eager | 187.88 ms | 18.60 ms | 10.101 | slower |  |
| gpt_l2w64_r16_c128 | all | specialized | compiled | 32.10 ms | 29.12 ms | 1.102 | slower |  |
| gpt_l2w64_r16_c128 | all | specialized | eager | 32.10 ms | 18.60 ms | 1.726 | slower |  |
| gpt_l2w64_r16_c32 | 1 | composed | compiled | 40.97 ms | 17.25 ms | 2.375 | slower |  |
| gpt_l2w64_r16_c32 | 1 | composed | eager | 40.97 ms | 9.96 ms | 4.111 | slower |  |
| gpt_l2w64_r16_c32 | 1 | specialized | compiled | 30.52 ms | 17.25 ms | 1.77 | slower |  |
| gpt_l2w64_r16_c32 | 1 | specialized | eager | 30.52 ms | 9.96 ms | 3.063 | slower |  |
| gpt_l2w64_r16_c32 | all | composed | compiled | 39.24 ms | 8.64 ms | 4.54 | slower |  |
| gpt_l2w64_r16_c32 | all | composed | eager | 39.24 ms | 8.69 ms | 4.519 | slower |  |
| gpt_l2w64_r16_c32 | all | specialized | compiled | 8.49 ms | 8.64 ms | 0.982 | equal |  |
| gpt_l2w64_r16_c32 | all | specialized | eager | 8.49 ms | 8.69 ms | 0.977 | equal |  |
| gpt_l2w64_r4_c512 | 1 | composed | compiled | 299.48 ms | 98.44 ms | 3.042 | slower |  |
| gpt_l2w64_r4_c512 | 1 | composed | eager | 299.48 ms | 57.09 ms | 5.246 | slower |  |
| gpt_l2w64_r4_c512 | 1 | specialized | compiled | 183.62 ms | 98.44 ms | 1.865 | slower |  |
| gpt_l2w64_r4_c512 | 1 | specialized | eager | 183.62 ms | 57.09 ms | 3.216 | slower |  |
| gpt_l2w64_r4_c512 | all | composed | compiled | 298.92 ms | 39.88 ms | 7.495 | slower |  |
| gpt_l2w64_r4_c512 | all | composed | eager | 298.92 ms | 24.91 ms | 12.002 | slower |  |
| gpt_l2w64_r4_c512 | all | specialized | compiled | 68.34 ms | 39.88 ms | 1.714 | slower |  |
| gpt_l2w64_r4_c512 | all | specialized | eager | 68.34 ms | 24.91 ms | 2.744 | slower |  |
| gpt_l4w128_r8_c128 | 1 | composed | compiled | 496.70 ms | 159.22 ms | 3.12 | slower |  |
| gpt_l4w128_r8_c128 | 1 | composed | eager | 496.70 ms | 82.82 ms | 5.998 | slower |  |
| gpt_l4w128_r8_c128 | 1 | specialized | compiled | 399.49 ms | 159.22 ms | 2.509 | slower |  |
| gpt_l4w128_r8_c128 | 1 | specialized | eager | 399.49 ms | 82.82 ms | 4.824 | slower |  |
| gpt_l4w128_r8_c128 | all | composed | compiled | 500.21 ms | 60.04 ms | 8.332 | slower |  |
| gpt_l4w128_r8_c128 | all | composed | eager | 500.21 ms | 40.47 ms | 12.359 | slower |  |
| gpt_l4w128_r8_c128 | all | specialized | compiled | 94.28 ms | 60.04 ms | 1.57 | slower |  |
| gpt_l4w128_r8_c128 | all | specialized | eager | 94.28 ms | 40.47 ms | 2.33 | slower |  |
| cuda_large_add_bcast | device | library | library | 29.1 us | 20.1 us | 1.446 | slower | ranges overlap |
| cuda_large_backward | device | library | compiled | 3.65 ms | 604.4 us | 6.042 | slower |  |
| cuda_large_backward | device | library | library | 3.65 ms | 587.6 us | 6.215 | slower |  |
| cuda_large_forward | device | library | compiled | 2.00 ms | 499.2 us | 4.009 | slower |  |
| cuda_large_forward | device | library | library | 2.00 ms | 477.3 us | 4.193 | slower |  |
| cuda_large_matmul | device | library | library | 65.5 us | 48.2 us | 1.359 | slower | ranges overlap |
| cuda_large_mul | device | library | library | 28.1 us | 20.0 us | 1.405 | slower | ranges overlap |
| cuda_large_sum_axis0 | device | library | library | 41.5 us | 22.1 us | 1.877 | slower |  |
| cuda_small_add_bcast | device | library | library | 21.5 us | 12.7 us | 1.699 | slower |  |
| cuda_small_backward | device | library | compiled | 454.0 us | 333.3 us | 1.362 | slower |  |
| cuda_small_backward | device | library | library | 454.0 us | 356.8 us | 1.272 | slower | ranges overlap |
| cuda_small_forward | device | library | compiled | 162.3 us | 221.2 us | 0.734 | faster |  |
| cuda_small_forward | device | library | library | 162.3 us | 202.4 us | 0.802 | faster | ranges overlap |
| cuda_small_matmul | device | library | library | 28.2 us | 27.7 us | 1.016 | equal |  |
| cuda_small_mul | device | library | library | 21.8 us | 12.1 us | 1.803 | slower |  |
| cuda_small_sum_axis0 | device | library | library | 25.9 us | 16.5 us | 1.568 | slower |  |

| Threads | Faster | Equal | Slower | Unavailable |
| --- | ---: | ---: | ---: | ---: |
| 1 | 0 | 0 | 40 | 0 |
| all | 0 | 2 | 38 | 0 |
| device | 2 | 1 | 13 | 0 |
