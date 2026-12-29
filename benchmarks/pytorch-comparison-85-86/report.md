BloodTorch 0.5.0 at revision `e31ca81facd2072d3c5a82fa061c49bd1f11b6b0` (clean checkout: True), Blood `blood 0.0.25 (#02fef4fd, store vintage #e480e909)`, PyTorch `2.16.0+cu132` with CUDA 13.2, Python 3.14.6.
AMD Ryzen 7 5700X 8-Core Processor, 8 cores and 16 logical, PyTorch default threads 8. GPU: NVIDIA GeForce RTX 3090, 621.14, 24576 MiB, 708 MiB, 8.6, 210 MHz, 2130 MHz, 21.15 W, 32.09. Rounds: 3, windows per round: 2 warmup and 5 sample.

Time per call, median of the sample windows of all rounds. Ratio is BloodTorch divided by PyTorch: below 1, BloodTorch takes less time. Threads: `1` is one thread on both sides, `all` the default of each side (see the protocol), `device` the GPU.

| Case | Threads | BloodTorch | PyTorch | BloodTorch median | PyTorch median | Ratio | Verdict | Note |
| --- | --- | --- | --- | ---: | ---: | ---: | --- | --- |
| add_column_l | 1 | library | library | 7.26 ms | 1.92 ms | 3.771 | slower |  |
| add_column_l | all | library | library | 7.17 ms | 1.72 ms | 4.177 | slower |  |
| add_column_s | 1 | library | library | 204.9 us | 21.9 us | 9.359 | slower |  |
| add_column_s | all | library | library | 203.5 us | 9.1 us | 22.43 | slower |  |
| add_contiguous_l | 1 | library | library | 8.11 ms | 2.83 ms | 2.865 | slower |  |
| add_contiguous_l | all | library | library | 8.02 ms | 2.91 ms | 2.76 | slower |  |
| add_contiguous_s | 1 | library | library | 213.3 us | 30.5 us | 6.991 | slower |  |
| add_contiguous_s | all | library | library | 209.0 us | 17.3 us | 12.065 | slower |  |
| add_row_l | 1 | library | library | 7.25 ms | 2.00 ms | 3.618 | slower |  |
| add_row_l | all | library | library | 7.28 ms | 1.77 ms | 4.112 | slower |  |
| add_row_s | 1 | library | library | 208.6 us | 21.5 us | 9.689 | slower |  |
| add_row_s | all | library | library | 202.5 us | 12.6 us | 16.102 | slower |  |
| matmul_nn_l | 1 | library | library | 21.75 ms | 3.88 ms | 5.606 | slower |  |
| matmul_nn_l | all | library | library | 21.71 ms | 1.24 ms | 17.463 | slower |  |
| matmul_nn_s | 1 | library | library | 354.5 us | 67.7 us | 5.236 | slower |  |
| matmul_nn_s | all | library | library | 370.1 us | 29.6 us | 12.494 | slower |  |
| matmul_nt_l | 1 | library | library | 29.76 ms | 3.96 ms | 7.513 | slower |  |
| matmul_nt_l | all | library | library | 29.82 ms | 1.32 ms | 22.615 | slower |  |
| matmul_nt_s | 1 | library | library | 473.3 us | 69.6 us | 6.797 | slower |  |
| matmul_nt_s | all | library | library | 458.0 us | 33.0 us | 13.866 | slower |  |
| matmul_tn_l | 1 | library | library | 21.83 ms | 4.07 ms | 5.363 | slower |  |
| matmul_tn_l | all | library | library | 22.08 ms | 1.24 ms | 17.809 | slower |  |
| matmul_tn_s | 1 | library | library | 361.8 us | 73.3 us | 4.938 | slower |  |
| matmul_tn_s | all | library | library | 377.5 us | 35.0 us | 10.782 | slower |  |
| matmul_tt_l | 1 | library | library | 23.35 ms | 4.04 ms | 5.78 | slower |  |
| matmul_tt_l | all | library | library | 23.23 ms | 1.25 ms | 18.592 | slower |  |
| matmul_tt_s | 1 | library | library | 420.0 us | 75.0 us | 5.601 | slower |  |
| matmul_tt_s | all | library | library | 418.8 us | 37.7 us | 11.104 | slower |  |
| mul_column_l | 1 | library | library | 7.25 ms | 1.96 ms | 3.707 | slower |  |
| mul_column_l | all | library | library | 7.20 ms | 1.75 ms | 4.125 | slower |  |
| mul_column_s | 1 | library | library | 204.6 us | 21.7 us | 9.414 | slower |  |
| mul_column_s | all | library | library | 209.6 us | 12.0 us | 17.501 | slower |  |
| mul_contiguous_l | 1 | library | library | 8.10 ms | 2.84 ms | 2.852 | slower |  |
| mul_contiguous_l | all | library | library | 8.66 ms | 2.91 ms | 2.981 | slower |  |
| mul_contiguous_s | 1 | library | library | 209.6 us | 30.8 us | 6.809 | slower |  |
| mul_contiguous_s | all | library | library | 212.7 us | 15.7 us | 13.527 | slower |  |
| mul_row_l | 1 | library | library | 7.27 ms | 1.99 ms | 3.661 | slower |  |
| mul_row_l | all | library | library | 7.35 ms | 1.77 ms | 4.162 | slower |  |
| mul_row_s | 1 | library | library | 201.1 us | 22.1 us | 9.105 | slower |  |
| mul_row_s | all | library | library | 208.3 us | 11.5 us | 18.066 | slower |  |
| sum_axis0_l | 1 | library | library | 1.98 ms | 3.09 ms | 0.64 | faster |  |
| sum_axis0_l | all | library | library | 2.31 ms | 684.5 us | 3.381 | slower |  |
| sum_axis0_s | 1 | library | library | 44.6 us | 32.6 us | 1.366 | slower |  |
| sum_axis0_s | all | library | library | 37.4 us | 15.1 us | 2.48 | slower |  |
| sum_axis1_l | 1 | library | library | 1.54 ms | 1.19 ms | 1.296 | slower |  |
| sum_axis1_l | all | library | library | 1.50 ms | 278.4 us | 5.372 | slower |  |
| sum_axis1_s | 1 | library | library | 44.8 us | 33.9 us | 1.321 | slower |  |
| sum_axis1_s | all | library | library | 44.6 us | 12.3 us | 3.617 | slower |  |
| gpt_l2w64_r16_c128 | 1 | composed | compiled | 178.89 ms | 73.92 ms | 2.42 | slower |  |
| gpt_l2w64_r16_c128 | 1 | composed | eager | 178.89 ms | 35.49 ms | 5.04 | slower |  |
| gpt_l2w64_r16_c128 | 1 | specialized | compiled | 133.76 ms | 73.92 ms | 1.809 | slower |  |
| gpt_l2w64_r16_c128 | 1 | specialized | eager | 133.76 ms | 35.49 ms | 3.769 | slower |  |
| gpt_l2w64_r16_c128 | all | composed | compiled | 187.40 ms | 29.78 ms | 6.293 | slower |  |
| gpt_l2w64_r16_c128 | all | composed | eager | 187.40 ms | 19.09 ms | 9.814 | slower |  |
| gpt_l2w64_r16_c128 | all | specialized | compiled | 32.05 ms | 29.78 ms | 1.076 | slower | ranges overlap |
| gpt_l2w64_r16_c128 | all | specialized | eager | 32.05 ms | 19.09 ms | 1.679 | slower |  |
| gpt_l2w64_r16_c32 | 1 | composed | compiled | 38.12 ms | 17.08 ms | 2.231 | slower |  |
| gpt_l2w64_r16_c32 | 1 | composed | eager | 38.12 ms | 9.94 ms | 3.833 | slower |  |
| gpt_l2w64_r16_c32 | 1 | specialized | compiled | 30.81 ms | 17.08 ms | 1.803 | slower |  |
| gpt_l2w64_r16_c32 | 1 | specialized | eager | 30.81 ms | 9.94 ms | 3.098 | slower |  |
| gpt_l2w64_r16_c32 | all | composed | compiled | 36.35 ms | 8.60 ms | 4.228 | slower |  |
| gpt_l2w64_r16_c32 | all | composed | eager | 36.35 ms | 8.38 ms | 4.337 | slower |  |
| gpt_l2w64_r16_c32 | all | specialized | compiled | 8.34 ms | 8.60 ms | 0.97 | equal |  |
| gpt_l2w64_r16_c32 | all | specialized | eager | 8.34 ms | 8.38 ms | 0.995 | equal |  |
| gpt_l2w64_r4_c512 | 1 | composed | compiled | 280.47 ms | 97.68 ms | 2.871 | slower |  |
| gpt_l2w64_r4_c512 | 1 | composed | eager | 280.47 ms | 57.13 ms | 4.909 | slower |  |
| gpt_l2w64_r4_c512 | 1 | specialized | compiled | 184.09 ms | 97.68 ms | 1.885 | slower |  |
| gpt_l2w64_r4_c512 | 1 | specialized | eager | 184.09 ms | 57.13 ms | 3.222 | slower |  |
| gpt_l2w64_r4_c512 | all | composed | compiled | 277.77 ms | 39.53 ms | 7.027 | slower |  |
| gpt_l2w64_r4_c512 | all | composed | eager | 277.77 ms | 24.71 ms | 11.24 | slower |  |
| gpt_l2w64_r4_c512 | all | specialized | compiled | 70.53 ms | 39.53 ms | 1.784 | slower |  |
| gpt_l2w64_r4_c512 | all | specialized | eager | 70.53 ms | 24.71 ms | 2.854 | slower |  |
| gpt_l4w128_r8_c128 | 1 | composed | compiled | 455.37 ms | 160.78 ms | 2.832 | slower |  |
| gpt_l4w128_r8_c128 | 1 | composed | eager | 455.37 ms | 83.99 ms | 5.422 | slower |  |
| gpt_l4w128_r8_c128 | 1 | specialized | compiled | 396.60 ms | 160.78 ms | 2.467 | slower |  |
| gpt_l4w128_r8_c128 | 1 | specialized | eager | 396.60 ms | 83.99 ms | 4.722 | slower |  |
| gpt_l4w128_r8_c128 | all | composed | compiled | 458.48 ms | 60.29 ms | 7.604 | slower |  |
| gpt_l4w128_r8_c128 | all | composed | eager | 458.48 ms | 39.98 ms | 11.468 | slower |  |
| gpt_l4w128_r8_c128 | all | specialized | compiled | 94.80 ms | 60.29 ms | 1.572 | slower |  |
| gpt_l4w128_r8_c128 | all | specialized | eager | 94.80 ms | 39.98 ms | 2.371 | slower |  |
| cuda_large_add_bcast | device | library | library | 30.4 us | 19.6 us | 1.551 | slower |  |
| cuda_large_backward | device | library | compiled | 3.62 ms | 588.9 us | 6.144 | slower |  |
| cuda_large_backward | device | library | library | 3.62 ms | 573.2 us | 6.312 | slower |  |
| cuda_large_forward | device | library | compiled | 1.90 ms | 503.0 us | 3.786 | slower |  |
| cuda_large_forward | device | library | library | 1.90 ms | 478.7 us | 3.978 | slower |  |
| cuda_large_matmul | device | library | library | 64.9 us | 47.9 us | 1.354 | slower |  |
| cuda_large_mul | device | library | library | 30.0 us | 18.4 us | 1.633 | slower |  |
| cuda_large_sum_axis0 | device | library | library | 42.0 us | 20.7 us | 2.027 | slower |  |
| cuda_small_add_bcast | device | library | library | 22.5 us | 13.2 us | 1.701 | slower |  |
| cuda_small_backward | device | library | compiled | 450.5 us | 321.4 us | 1.402 | slower |  |
| cuda_small_backward | device | library | library | 450.5 us | 348.7 us | 1.292 | slower |  |
| cuda_small_forward | device | library | compiled | 160.7 us | 222.5 us | 0.722 | faster |  |
| cuda_small_forward | device | library | library | 160.7 us | 204.5 us | 0.786 | faster |  |
| cuda_small_matmul | device | library | library | 27.7 us | 25.7 us | 1.079 | slower | ranges overlap |
| cuda_small_mul | device | library | library | 22.9 us | 11.9 us | 1.93 | slower |  |
| cuda_small_sum_axis0 | device | library | library | 26.5 us | 15.8 us | 1.672 | slower |  |

| Threads | Faster | Equal | Slower | Unavailable |
| --- | ---: | ---: | ---: | ---: |
| 1 | 1 | 0 | 39 | 0 |
| all | 0 | 2 | 38 | 0 |
| device | 2 | 0 | 14 | 0 |
