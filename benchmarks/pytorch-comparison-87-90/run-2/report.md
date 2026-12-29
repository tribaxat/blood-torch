Protocol version 2.

BloodTorch 0.5.0 at revision `a488aa8399107b341180b286a24156ea59e2c9b2` (clean checkout: True), Blood `blood 0.0.25 (#02fef4fd, store vintage #e480e909)`, PyTorch `2.16.0+cu132` with CUDA 13.2, Python 3.14.6.
AMD Ryzen 7 5700X 8-Core Processor, 8 cores and 16 logical, PyTorch default threads 8. GPU: NVIDIA GeForce RTX 3090, 621.14, 24576 MiB, 887 MiB, 8.6, 210 MHz, 2130 MHz, 22.43 W, 45.53. Rounds: 3, windows per round: 2 warmup and 5 sample.

Time per call, median of the sample windows of all rounds. Ratio is BloodTorch divided by PyTorch: below 1, BloodTorch takes less time. BloodTorch `parallel` (threads `all`) is the `_parallel` operator with one worker per physical core. BloodTorch `into` writes into a result allocated before the windows and times only the call, while PyTorch allocates inside the window, so `into` rows are not like for like (protocol version 2). Threads: `1` is one thread on both sides, `all` the default of each side (see the protocol), `device` the GPU.

| Case | Threads | BloodTorch | PyTorch | BloodTorch median | PyTorch median | Ratio | Verdict | Note |
| --- | --- | --- | --- | ---: | ---: | ---: | --- | --- |
| add_column_l | 1 | into | library | 2.37 ms | 1.93 ms | 1.229 | slower | ranges overlap; result allocated outside the window |
| add_column_l | 1 | library | library | 7.19 ms | 1.93 ms | 3.735 | slower |  |
| add_column_l | all | into | library | 2.37 ms | 1.86 ms | 1.274 | slower | ranges overlap; result allocated outside the window |
| add_column_l | all | library | library | 7.20 ms | 1.86 ms | 3.864 | slower |  |
| add_column_l | all | parallel | library | 7.05 ms | 1.86 ms | 3.786 | slower |  |
| add_column_s | 1 | into | library | 29.9 us | 21.2 us | 1.41 | slower | result allocated outside the window |
| add_column_s | 1 | library | library | 203.0 us | 21.2 us | 9.564 | slower |  |
| add_column_s | all | into | library | 30.5 us | 11.5 us | 2.643 | slower | result allocated outside the window |
| add_column_s | all | library | library | 202.7 us | 11.5 us | 17.56 | slower |  |
| add_column_s | all | parallel | library | 211.7 us | 11.5 us | 18.34 | slower |  |
| add_contiguous_l | 1 | into | library | 3.17 ms | 2.88 ms | 1.101 | slower | ranges overlap; result allocated outside the window |
| add_contiguous_l | 1 | library | library | 8.05 ms | 2.88 ms | 2.794 | slower |  |
| add_contiguous_l | all | into | library | 3.24 ms | 3.05 ms | 1.064 | slower | ranges overlap; result allocated outside the window |
| add_contiguous_l | all | library | library | 8.02 ms | 3.05 ms | 2.633 | slower |  |
| add_contiguous_l | all | parallel | library | 8.22 ms | 3.05 ms | 2.697 | slower |  |
| add_contiguous_s | 1 | into | library | 39.0 us | 28.4 us | 1.373 | slower | result allocated outside the window |
| add_contiguous_s | 1 | library | library | 209.2 us | 28.4 us | 7.365 | slower |  |
| add_contiguous_s | all | into | library | 39.3 us | 12.1 us | 3.234 | slower | result allocated outside the window |
| add_contiguous_s | all | library | library | 206.4 us | 12.1 us | 16.992 | slower |  |
| add_contiguous_s | all | parallel | library | 207.7 us | 12.1 us | 17.093 | slower |  |
| add_row_l | 1 | into | library | 2.46 ms | 1.96 ms | 1.255 | slower | ranges overlap; result allocated outside the window |
| add_row_l | 1 | library | library | 7.24 ms | 1.96 ms | 3.699 | slower |  |
| add_row_l | all | into | library | 2.52 ms | 1.91 ms | 1.324 | slower | ranges overlap; result allocated outside the window |
| add_row_l | all | library | library | 7.25 ms | 1.91 ms | 3.802 | slower |  |
| add_row_l | all | parallel | library | 6.97 ms | 1.91 ms | 3.657 | slower |  |
| add_row_s | 1 | into | library | 35.3 us | 22.7 us | 1.554 | slower | result allocated outside the window |
| add_row_s | 1 | library | library | 207.6 us | 22.7 us | 9.136 | slower |  |
| add_row_s | all | into | library | 36.1 us | 10.4 us | 3.468 | slower | result allocated outside the window |
| add_row_s | all | library | library | 202.5 us | 10.4 us | 19.475 | slower |  |
| add_row_s | all | parallel | library | 205.5 us | 10.4 us | 19.763 | slower |  |
| matmul_nn_l | 1 | library | library | 21.27 ms | 3.84 ms | 5.537 | slower |  |
| matmul_nn_l | all | library | library | 21.60 ms | 790.3 us | 27.328 | slower |  |
| matmul_nn_l | all | parallel | library | 5.87 ms | 790.3 us | 7.429 | slower |  |
| matmul_nn_s | 1 | library | library | 367.7 us | 67.5 us | 5.446 | slower |  |
| matmul_nn_s | all | library | library | 344.0 us | 18.4 us | 18.693 | slower |  |
| matmul_nn_s | all | parallel | library | 85.8 us | 18.4 us | 4.662 | slower |  |
| matmul_nt_l | 1 | library | library | 29.60 ms | 3.87 ms | 7.64 | slower |  |
| matmul_nt_l | all | library | library | 30.16 ms | 895.9 us | 33.67 | slower |  |
| matmul_nt_l | all | parallel | library | 7.57 ms | 895.9 us | 8.447 | slower |  |
| matmul_nt_s | 1 | library | library | 453.3 us | 69.6 us | 6.512 | slower |  |
| matmul_nt_s | all | library | library | 461.6 us | 19.6 us | 23.489 | slower |  |
| matmul_nt_s | all | parallel | library | 102.3 us | 19.6 us | 5.206 | slower |  |
| matmul_tn_l | 1 | library | library | 21.52 ms | 3.98 ms | 5.411 | slower |  |
| matmul_tn_l | all | library | library | 21.74 ms | 1.17 ms | 18.588 | slower |  |
| matmul_tn_l | all | parallel | library | 5.42 ms | 1.17 ms | 4.633 | slower |  |
| matmul_tn_s | 1 | library | library | 373.9 us | 73.1 us | 5.113 | slower |  |
| matmul_tn_s | all | library | library | 371.1 us | 29.6 us | 12.535 | slower |  |
| matmul_tn_s | all | parallel | library | 93.5 us | 29.6 us | 3.159 | slower |  |
| matmul_tt_l | 1 | library | library | 23.18 ms | 4.02 ms | 5.762 | slower |  |
| matmul_tt_l | all | library | library | 23.16 ms | 862.4 us | 26.86 | slower |  |
| matmul_tt_l | all | parallel | library | 16.23 ms | 862.4 us | 18.824 | slower |  |
| matmul_tt_s | 1 | library | library | 426.8 us | 74.4 us | 5.734 | slower |  |
| matmul_tt_s | all | library | library | 401.6 us | 23.3 us | 17.238 | slower |  |
| matmul_tt_s | all | parallel | library | 298.6 us | 23.3 us | 12.817 | slower |  |
| mul_column_l | 1 | into | library | 2.45 ms | 1.91 ms | 1.284 | slower | ranges overlap; result allocated outside the window |
| mul_column_l | 1 | library | library | 7.39 ms | 1.91 ms | 3.865 | slower |  |
| mul_column_l | all | into | library | 2.43 ms | 1.82 ms | 1.337 | slower | ranges overlap; result allocated outside the window |
| mul_column_l | all | library | library | 7.17 ms | 1.82 ms | 3.938 | slower |  |
| mul_column_l | all | parallel | library | 7.04 ms | 1.82 ms | 3.869 | slower |  |
| mul_column_s | 1 | into | library | 30.1 us | 21.4 us | 1.408 | slower | result allocated outside the window |
| mul_column_s | 1 | library | library | 202.5 us | 21.4 us | 9.483 | slower |  |
| mul_column_s | all | into | library | 31.1 us | 10.5 us | 2.964 | slower | result allocated outside the window |
| mul_column_s | all | library | library | 203.2 us | 10.5 us | 19.345 | slower |  |
| mul_column_s | all | parallel | library | 211.5 us | 10.5 us | 20.136 | slower |  |
| mul_contiguous_l | 1 | into | library | 3.23 ms | 2.91 ms | 1.11 | slower | ranges overlap; result allocated outside the window |
| mul_contiguous_l | 1 | library | library | 8.04 ms | 2.91 ms | 2.757 | slower |  |
| mul_contiguous_l | all | into | library | 3.26 ms | 3.08 ms | 1.057 | slower | ranges overlap; result allocated outside the window |
| mul_contiguous_l | all | library | library | 8.05 ms | 3.08 ms | 2.611 | slower |  |
| mul_contiguous_l | all | parallel | library | 8.24 ms | 3.08 ms | 2.673 | slower |  |
| mul_contiguous_s | 1 | into | library | 40.1 us | 28.5 us | 1.407 | slower | result allocated outside the window |
| mul_contiguous_s | 1 | library | library | 212.3 us | 28.5 us | 7.455 | slower |  |
| mul_contiguous_s | all | into | library | 39.3 us | 12.3 us | 3.183 | slower | result allocated outside the window |
| mul_contiguous_s | all | library | library | 206.0 us | 12.3 us | 16.705 | slower |  |
| mul_contiguous_s | all | parallel | library | 209.9 us | 12.3 us | 17.023 | slower |  |
| mul_row_l | 1 | into | library | 2.49 ms | 1.94 ms | 1.281 | slower | result allocated outside the window |
| mul_row_l | 1 | library | library | 7.29 ms | 1.94 ms | 3.753 | slower |  |
| mul_row_l | all | into | library | 2.54 ms | 1.89 ms | 1.349 | slower | ranges overlap; result allocated outside the window |
| mul_row_l | all | library | library | 7.36 ms | 1.89 ms | 3.904 | slower |  |
| mul_row_l | all | parallel | library | 7.11 ms | 1.89 ms | 3.77 | slower |  |
| mul_row_s | 1 | into | library | 35.6 us | 22.3 us | 1.592 | slower | result allocated outside the window |
| mul_row_s | 1 | library | library | 203.3 us | 22.3 us | 9.103 | slower |  |
| mul_row_s | all | into | library | 36.0 us | 8.8 us | 4.096 | slower | result allocated outside the window |
| mul_row_s | all | library | library | 203.3 us | 8.8 us | 23.121 | slower |  |
| mul_row_s | all | parallel | library | 205.2 us | 8.8 us | 23.345 | slower |  |
| sum_axis0_l | 1 | into | library | 2.17 ms | 3.15 ms | 0.691 | faster | result allocated outside the window |
| sum_axis0_l | 1 | library | library | 2.41 ms | 3.15 ms | 0.765 | faster |  |
| sum_axis0_l | all | into | library | 3.12 ms | 542.7 us | 5.755 | slower | result allocated outside the window |
| sum_axis0_l | all | library | library | 3.41 ms | 542.7 us | 6.285 | slower |  |
| sum_axis0_l | all | parallel | library | 685.0 us | 542.7 us | 1.262 | slower | ranges overlap |
| sum_axis0_s | 1 | into | library | 41.8 us | 33.6 us | 1.246 | slower | result allocated outside the window |
| sum_axis0_s | 1 | library | library | 37.3 us | 33.6 us | 1.11 | slower |  |
| sum_axis0_s | all | into | library | 54.4 us | 12.5 us | 4.343 | slower | result allocated outside the window |
| sum_axis0_s | all | library | library | 48.5 us | 12.5 us | 3.866 | slower |  |
| sum_axis0_s | all | parallel | library | 21.7 us | 12.5 us | 1.731 | slower |  |
| sum_axis1_l | 1 | into | library | 1.52 ms | 1.13 ms | 1.345 | slower | result allocated outside the window |
| sum_axis1_l | 1 | library | library | 1.52 ms | 1.13 ms | 1.345 | slower |  |
| sum_axis1_l | all | into | library | 2.48 ms | 242.9 us | 10.21 | slower | result allocated outside the window |
| sum_axis1_l | all | library | library | 2.18 ms | 242.9 us | 8.967 | slower |  |
| sum_axis1_l | all | parallel | library | 458.1 us | 242.9 us | 1.885 | slower |  |
| sum_axis1_s | 1 | into | library | 44.6 us | 33.8 us | 1.318 | slower | result allocated outside the window |
| sum_axis1_s | 1 | library | library | 44.6 us | 33.8 us | 1.319 | slower |  |
| sum_axis1_s | all | into | library | 44.6 us | 10.0 us | 4.453 | slower | result allocated outside the window |
| sum_axis1_s | all | library | library | 44.6 us | 10.0 us | 4.456 | slower |  |
| sum_axis1_s | all | parallel | library | 18.2 us | 10.0 us | 1.818 | slower |  |
| gpt_l2w64_r16_c128 | 1 | composed | compiled | 128.16 ms | 73.85 ms | 1.736 | slower |  |
| gpt_l2w64_r16_c128 | 1 | composed | eager | 128.16 ms | 34.93 ms | 3.669 | slower |  |
| gpt_l2w64_r16_c128 | 1 | specialized | compiled | 132.91 ms | 73.85 ms | 1.8 | slower |  |
| gpt_l2w64_r16_c128 | 1 | specialized | eager | 132.91 ms | 34.93 ms | 3.805 | slower |  |
| gpt_l2w64_r16_c128 | all | composed | compiled | 128.26 ms | 29.55 ms | 4.34 | slower |  |
| gpt_l2w64_r16_c128 | all | composed | eager | 128.26 ms | 18.99 ms | 6.754 | slower |  |
| gpt_l2w64_r16_c128 | all | specialized | compiled | 24.97 ms | 29.55 ms | 0.845 | faster |  |
| gpt_l2w64_r16_c128 | all | specialized | eager | 24.97 ms | 18.99 ms | 1.315 | slower |  |
| gpt_l2w64_r16_c32 | 1 | composed | compiled | 30.15 ms | 16.96 ms | 1.778 | slower |  |
| gpt_l2w64_r16_c32 | 1 | composed | eager | 30.15 ms | 9.80 ms | 3.077 | slower |  |
| gpt_l2w64_r16_c32 | 1 | specialized | compiled | 30.54 ms | 16.96 ms | 1.801 | slower |  |
| gpt_l2w64_r16_c32 | 1 | specialized | eager | 30.54 ms | 9.80 ms | 3.118 | slower |  |
| gpt_l2w64_r16_c32 | all | composed | compiled | 27.75 ms | 8.63 ms | 3.217 | slower |  |
| gpt_l2w64_r16_c32 | all | composed | eager | 27.75 ms | 7.87 ms | 3.528 | slower |  |
| gpt_l2w64_r16_c32 | all | specialized | compiled | 6.47 ms | 8.63 ms | 0.75 | faster |  |
| gpt_l2w64_r16_c32 | all | specialized | eager | 6.47 ms | 7.87 ms | 0.823 | faster | ranges overlap |
| gpt_l2w64_r4_c512 | 1 | composed | compiled | 172.77 ms | 97.92 ms | 1.764 | slower |  |
| gpt_l2w64_r4_c512 | 1 | composed | eager | 172.77 ms | 56.87 ms | 3.038 | slower |  |
| gpt_l2w64_r4_c512 | 1 | specialized | compiled | 182.85 ms | 97.92 ms | 1.867 | slower |  |
| gpt_l2w64_r4_c512 | 1 | specialized | eager | 182.85 ms | 56.87 ms | 3.215 | slower |  |
| gpt_l2w64_r4_c512 | all | composed | compiled | 172.54 ms | 40.37 ms | 4.273 | slower |  |
| gpt_l2w64_r4_c512 | all | composed | eager | 172.54 ms | 25.10 ms | 6.874 | slower |  |
| gpt_l2w64_r4_c512 | all | specialized | compiled | 52.02 ms | 40.37 ms | 1.289 | slower |  |
| gpt_l2w64_r4_c512 | all | specialized | eager | 52.02 ms | 25.10 ms | 2.073 | slower |  |
| gpt_l4w128_r8_c128 | 1 | composed | compiled | 361.27 ms | 158.92 ms | 2.273 | slower |  |
| gpt_l4w128_r8_c128 | 1 | composed | eager | 361.27 ms | 82.46 ms | 4.381 | slower |  |
| gpt_l4w128_r8_c128 | 1 | specialized | compiled | 393.92 ms | 158.92 ms | 2.479 | slower |  |
| gpt_l4w128_r8_c128 | 1 | specialized | eager | 393.92 ms | 82.46 ms | 4.777 | slower |  |
| gpt_l4w128_r8_c128 | all | composed | compiled | 359.29 ms | 60.06 ms | 5.982 | slower |  |
| gpt_l4w128_r8_c128 | all | composed | eager | 359.29 ms | 37.64 ms | 9.544 | slower |  |
| gpt_l4w128_r8_c128 | all | specialized | compiled | 75.74 ms | 60.06 ms | 1.261 | slower |  |
| gpt_l4w128_r8_c128 | all | specialized | eager | 75.74 ms | 37.64 ms | 2.012 | slower |  |
| cuda_large_add_bcast | device | library | library | 23.4 us | 24.2 us | 0.968 | equal |  |
| cuda_large_backward | device | library | compiled | 863.9 us | 548.8 us | 1.574 | slower |  |
| cuda_large_backward | device | library | library | 863.9 us | 552.8 us | 1.563 | slower |  |
| cuda_large_forward | device | library | compiled | 706.0 us | 524.3 us | 1.347 | slower |  |
| cuda_large_forward | device | library | library | 706.0 us | 492.2 us | 1.434 | slower |  |
| cuda_large_matmul | device | library | library | 52.5 us | 47.0 us | 1.117 | slower |  |
| cuda_large_mul | device | library | library | 23.0 us | 21.9 us | 1.047 | equal |  |
| cuda_large_sum_axis0 | device | library | library | 29.3 us | 17.4 us | 1.685 | slower | ranges overlap |
| cuda_small_add_bcast | device | library | library | 18.9 us | 13.2 us | 1.429 | slower | ranges overlap |
| cuda_small_backward | device | library | compiled | 169.5 us | 326.1 us | 0.52 | faster |  |
| cuda_small_backward | device | library | library | 169.5 us | 429.6 us | 0.395 | faster |  |
| cuda_small_forward | device | library | compiled | 114.2 us | 190.5 us | 0.6 | faster |  |
| cuda_small_forward | device | library | library | 114.2 us | 180.4 us | 0.633 | faster |  |
| cuda_small_matmul | device | library | library | 19.1 us | 24.4 us | 0.782 | faster | ranges overlap |
| cuda_small_mul | device | library | library | 17.8 us | 13.1 us | 1.353 | slower |  |
| cuda_small_sum_axis0 | device | library | library | 19.1 us | 14.6 us | 1.314 | slower | ranges overlap |

| Threads | Faster | Equal | Slower | Unavailable |
| --- | ---: | ---: | ---: | ---: |
| 1 | 2 | 0 | 54 | 0 |
| all | 3 | 0 | 77 | 0 |
| device | 5 | 2 | 9 | 0 |
