Protocol version 3. Notes flag a largest-to-smallest round median ratio above 1.6 on either side. All windows remain in the record.
GPU activity during timed processes is in gpu-activity.csv (12167 samples).

BloodTorch 0.5.0 at revision `d5e579f2b4dbed140e53bdda714eeceea067b26b` (clean checkout: True), Blood `blood 0.0.25 (#02fef4fd, store vintage #e480e909)`, PyTorch `2.16.0+cu132` with CUDA 13.2, Python 3.14.6.
AMD Ryzen 7 5700X 8-Core Processor, 8 cores and 16 logical, PyTorch default threads 8. GPU: NVIDIA GeForce RTX 3090, 621.14, 24576 MiB, 948 MiB, 8.6, 210 MHz, 2130 MHz, 22.08 W, 46.84. Rounds: 3, windows per round: 2 warmup and 5 sample.

Time per call, median of the sample windows of all rounds. Ratio is BloodTorch divided by PyTorch: below 1, BloodTorch takes less time. BloodTorch `parallel` (threads `all`) is the `_parallel` operator with one worker per physical core. BloodTorch `into` writes into a result allocated before the windows and times only the call, while PyTorch allocates inside the window, so `into` rows are not like for like (protocol version 2). Threads: `1` is one thread on both sides, `all` the default of each side (see the protocol), `device` the GPU.

| Case | Threads | BloodTorch | PyTorch | BloodTorch median | PyTorch median | Ratio | Verdict | Note |
| --- | --- | --- | --- | ---: | ---: | ---: | --- | --- |
| add_column_l | 1 | into | library | 2.37 ms | 1.96 ms | 1.213 | slower | ranges overlap; result allocated outside the window |
| add_column_l | 1 | library | library | 7.14 ms | 1.96 ms | 3.648 | slower |  |
| add_column_l | all | into | library | 2.39 ms | 1.84 ms | 1.298 | slower | ranges overlap; result allocated outside the window |
| add_column_l | all | library | library | 7.19 ms | 1.84 ms | 3.91 | slower |  |
| add_column_l | all | parallel | library | 6.47 ms | 1.84 ms | 3.52 | slower |  |
| add_column_s | 1 | into | library | 31.2 us | 21.3 us | 1.461 | slower | ranges overlap; result allocated outside the window |
| add_column_s | 1 | library | library | 202.1 us | 21.3 us | 9.474 | slower |  |
| add_column_s | all | into | library | 30.1 us | 10.9 us | 2.769 | slower | result allocated outside the window; PyTorch round spread >1.6x |
| add_column_s | all | library | library | 196.2 us | 10.9 us | 18.037 | slower | PyTorch round spread >1.6x |
| add_column_s | all | parallel | library | 204.6 us | 10.9 us | 18.809 | slower | PyTorch round spread >1.6x |
| add_contiguous_l | 1 | into | library | 3.22 ms | 2.95 ms | 1.093 | slower | ranges overlap; result allocated outside the window |
| add_contiguous_l | 1 | library | library | 8.03 ms | 2.95 ms | 2.721 | slower |  |
| add_contiguous_l | all | into | library | 3.25 ms | 3.20 ms | 1.013 | equal | result allocated outside the window |
| add_contiguous_l | all | library | library | 8.03 ms | 3.20 ms | 2.505 | slower |  |
| add_contiguous_l | all | parallel | library | 7.57 ms | 3.20 ms | 2.362 | slower |  |
| add_contiguous_s | 1 | into | library | 39.3 us | 28.3 us | 1.385 | slower | result allocated outside the window |
| add_contiguous_s | 1 | library | library | 205.2 us | 28.3 us | 7.241 | slower |  |
| add_contiguous_s | all | into | library | 39.2 us | 12.0 us | 3.269 | slower | result allocated outside the window; PyTorch round spread >1.6x |
| add_contiguous_s | all | library | library | 208.8 us | 12.0 us | 17.416 | slower | PyTorch round spread >1.6x |
| add_contiguous_s | all | parallel | library | 209.5 us | 12.0 us | 17.473 | slower | PyTorch round spread >1.6x |
| add_row_l | 1 | into | library | 2.48 ms | 2.00 ms | 1.241 | slower | ranges overlap; result allocated outside the window |
| add_row_l | 1 | library | library | 7.27 ms | 2.00 ms | 3.64 | slower |  |
| add_row_l | all | into | library | 2.49 ms | 1.79 ms | 1.388 | slower | ranges overlap; result allocated outside the window |
| add_row_l | all | library | library | 7.32 ms | 1.79 ms | 4.083 | slower |  |
| add_row_l | all | parallel | library | 6.46 ms | 1.79 ms | 3.606 | slower |  |
| add_row_s | 1 | into | library | 34.5 us | 23.3 us | 1.483 | slower | result allocated outside the window |
| add_row_s | 1 | library | library | 202.2 us | 23.3 us | 8.684 | slower |  |
| add_row_s | all | into | library | 35.2 us | 6.8 us | 5.162 | slower | result allocated outside the window |
| add_row_s | all | library | library | 208.7 us | 6.8 us | 30.598 | slower |  |
| add_row_s | all | parallel | library | 208.9 us | 6.8 us | 30.621 | slower |  |
| matmul_nn_l | 1 | library | library | 11.75 ms | 3.84 ms | 3.06 | slower |  |
| matmul_nn_l | all | library | library | 11.71 ms | 1.19 ms | 9.834 | slower | PyTorch round spread >1.6x |
| matmul_nn_l | all | parallel | library | 2.56 ms | 1.19 ms | 2.15 | slower | PyTorch round spread >1.6x |
| matmul_nn_s | 1 | library | library | 187.0 us | 67.1 us | 2.789 | slower |  |
| matmul_nn_s | all | library | library | 172.2 us | 17.9 us | 9.633 | slower |  |
| matmul_nn_s | all | parallel | library | 67.4 us | 17.9 us | 3.768 | slower |  |
| matmul_nt_l | 1 | library | library | 14.16 ms | 3.88 ms | 3.653 | slower |  |
| matmul_nt_l | all | library | library | 14.35 ms | 810.0 us | 17.722 | slower |  |
| matmul_nt_l | all | parallel | library | 4.14 ms | 810.0 us | 5.11 | slower |  |
| matmul_nt_s | 1 | library | library | 244.3 us | 69.3 us | 3.524 | slower |  |
| matmul_nt_s | all | library | library | 243.1 us | 26.0 us | 9.335 | slower |  |
| matmul_nt_s | all | parallel | library | 74.9 us | 26.0 us | 2.877 | slower |  |
| matmul_tn_l | 1 | library | library | 11.63 ms | 3.99 ms | 2.916 | slower |  |
| matmul_tn_l | all | library | library | 11.68 ms | 1.13 ms | 10.372 | slower |  |
| matmul_tn_l | all | parallel | library | 2.91 ms | 1.13 ms | 2.582 | slower |  |
| matmul_tn_s | 1 | library | library | 187.6 us | 73.6 us | 2.55 | slower |  |
| matmul_tn_s | all | library | library | 168.3 us | 28.6 us | 5.879 | slower |  |
| matmul_tn_s | all | parallel | library | 54.9 us | 28.6 us | 1.916 | slower |  |
| matmul_tt_l | 1 | library | library | 13.07 ms | 4.02 ms | 3.252 | slower |  |
| matmul_tt_l | all | library | library | 12.96 ms | 1.20 ms | 10.82 | slower |  |
| matmul_tt_l | all | parallel | library | 4.27 ms | 1.20 ms | 3.563 | slower |  |
| matmul_tt_s | 1 | library | library | 245.0 us | 74.5 us | 3.289 | slower |  |
| matmul_tt_s | all | library | library | 241.5 us | 31.7 us | 7.621 | slower |  |
| matmul_tt_s | all | parallel | library | 135.6 us | 31.7 us | 4.277 | slower |  |
| mul_column_l | 1 | into | library | 2.45 ms | 1.99 ms | 1.231 | slower | ranges overlap; result allocated outside the window |
| mul_column_l | 1 | library | library | 7.28 ms | 1.99 ms | 3.664 | slower |  |
| mul_column_l | all | into | library | 2.46 ms | 1.77 ms | 1.389 | slower | ranges overlap; result allocated outside the window |
| mul_column_l | all | library | library | 7.20 ms | 1.77 ms | 4.062 | slower |  |
| mul_column_l | all | parallel | library | 6.47 ms | 1.77 ms | 3.649 | slower |  |
| mul_column_s | 1 | into | library | 30.8 us | 21.4 us | 1.44 | slower | result allocated outside the window |
| mul_column_s | 1 | library | library | 196.3 us | 21.4 us | 9.187 | slower |  |
| mul_column_s | all | into | library | 30.8 us | 8.3 us | 3.715 | slower | result allocated outside the window; PyTorch round spread >1.6x |
| mul_column_s | all | library | library | 201.2 us | 8.3 us | 24.302 | slower | PyTorch round spread >1.6x |
| mul_column_s | all | parallel | library | 210.0 us | 8.3 us | 25.368 | slower | PyTorch round spread >1.6x |
| mul_contiguous_l | 1 | into | library | 3.20 ms | 2.84 ms | 1.124 | slower | ranges overlap; result allocated outside the window |
| mul_contiguous_l | 1 | library | library | 8.01 ms | 2.84 ms | 2.818 | slower |  |
| mul_contiguous_l | all | into | library | 3.29 ms | 3.09 ms | 1.066 | slower | ranges overlap; result allocated outside the window |
| mul_contiguous_l | all | library | library | 8.07 ms | 3.09 ms | 2.616 | slower |  |
| mul_contiguous_l | all | parallel | library | 7.63 ms | 3.09 ms | 2.471 | slower |  |
| mul_contiguous_s | 1 | into | library | 41.3 us | 29.6 us | 1.398 | slower | result allocated outside the window |
| mul_contiguous_s | 1 | library | library | 213.5 us | 29.6 us | 7.218 | slower |  |
| mul_contiguous_s | all | into | library | 39.6 us | 13.7 us | 2.897 | slower | result allocated outside the window |
| mul_contiguous_s | all | library | library | 205.0 us | 13.7 us | 14.992 | slower |  |
| mul_contiguous_s | all | parallel | library | 208.4 us | 13.7 us | 15.238 | slower |  |
| mul_row_l | 1 | into | library | 2.51 ms | 1.99 ms | 1.261 | slower | ranges overlap; result allocated outside the window |
| mul_row_l | 1 | library | library | 7.37 ms | 1.99 ms | 3.695 | slower |  |
| mul_row_l | all | into | library | 2.59 ms | 1.96 ms | 1.32 | slower | ranges overlap; result allocated outside the window |
| mul_row_l | all | library | library | 7.37 ms | 1.96 ms | 3.76 | slower |  |
| mul_row_l | all | parallel | library | 6.47 ms | 1.96 ms | 3.301 | slower |  |
| mul_row_s | 1 | into | library | 36.5 us | 21.7 us | 1.682 | slower | result allocated outside the window |
| mul_row_s | 1 | library | library | 208.5 us | 21.7 us | 9.607 | slower |  |
| mul_row_s | all | into | library | 35.9 us | 9.0 us | 4.007 | slower | result allocated outside the window |
| mul_row_s | all | library | library | 208.7 us | 9.0 us | 23.288 | slower |  |
| mul_row_s | all | parallel | library | 213.3 us | 9.0 us | 23.794 | slower |  |
| sum_axis0_l | 1 | into | library | 2.50 ms | 3.18 ms | 0.787 | faster | result allocated outside the window |
| sum_axis0_l | 1 | library | library | 2.33 ms | 3.18 ms | 0.733 | faster |  |
| sum_axis0_l | all | into | library | 3.30 ms | 610.2 us | 5.402 | slower | result allocated outside the window |
| sum_axis0_l | all | library | library | 2.91 ms | 610.2 us | 4.769 | slower |  |
| sum_axis0_l | all | parallel | library | 700.9 us | 610.2 us | 1.148 | slower | ranges overlap |
| sum_axis0_s | 1 | into | library | 42.0 us | 31.9 us | 1.317 | slower | result allocated outside the window |
| sum_axis0_s | 1 | library | library | 37.6 us | 31.9 us | 1.18 | slower |  |
| sum_axis0_s | all | into | library | 50.6 us | 12.6 us | 4.005 | slower | result allocated outside the window |
| sum_axis0_s | all | library | library | 45.0 us | 12.6 us | 3.562 | slower |  |
| sum_axis0_s | all | parallel | library | 22.4 us | 12.6 us | 1.77 | slower |  |
| sum_axis1_l | 1 | into | library | 1.53 ms | 1.17 ms | 1.31 | slower | result allocated outside the window |
| sum_axis1_l | 1 | library | library | 1.55 ms | 1.17 ms | 1.323 | slower |  |
| sum_axis1_l | all | into | library | 2.71 ms | 222.6 us | 12.162 | slower | result allocated outside the window |
| sum_axis1_l | all | library | library | 2.11 ms | 222.6 us | 9.477 | slower |  |
| sum_axis1_l | all | parallel | library | 433.1 us | 222.6 us | 1.946 | slower |  |
| sum_axis1_s | 1 | into | library | 44.5 us | 33.8 us | 1.315 | slower | result allocated outside the window |
| sum_axis1_s | 1 | library | library | 44.8 us | 33.8 us | 1.323 | slower |  |
| sum_axis1_s | all | into | library | 44.6 us | 9.7 us | 4.592 | slower | result allocated outside the window |
| sum_axis1_s | all | library | library | 44.5 us | 9.7 us | 4.585 | slower |  |
| sum_axis1_s | all | parallel | library | 19.8 us | 9.7 us | 2.042 | slower |  |
| gpt_l2w64_r16_c128 | 1 | composed | compiled | 91.50 ms | 73.45 ms | 1.246 | slower |  |
| gpt_l2w64_r16_c128 | 1 | composed | eager | 91.50 ms | 35.10 ms | 2.607 | slower |  |
| gpt_l2w64_r16_c128 | 1 | specialized | compiled | 96.56 ms | 73.45 ms | 1.315 | slower |  |
| gpt_l2w64_r16_c128 | 1 | specialized | eager | 96.56 ms | 35.10 ms | 2.751 | slower |  |
| gpt_l2w64_r16_c128 | all | composed | compiled | 90.64 ms | 29.45 ms | 3.077 | slower |  |
| gpt_l2w64_r16_c128 | all | composed | eager | 90.64 ms | 18.69 ms | 4.849 | slower |  |
| gpt_l2w64_r16_c128 | all | specialized | compiled | 19.26 ms | 29.45 ms | 0.654 | faster |  |
| gpt_l2w64_r16_c128 | all | specialized | eager | 19.26 ms | 18.69 ms | 1.03 | equal |  |
| gpt_l2w64_r16_c32 | 1 | composed | compiled | 20.84 ms | 16.97 ms | 1.228 | slower |  |
| gpt_l2w64_r16_c32 | 1 | composed | eager | 20.84 ms | 9.84 ms | 2.117 | slower |  |
| gpt_l2w64_r16_c32 | 1 | specialized | compiled | 21.73 ms | 16.97 ms | 1.281 | slower |  |
| gpt_l2w64_r16_c32 | 1 | specialized | eager | 21.73 ms | 9.84 ms | 2.207 | slower |  |
| gpt_l2w64_r16_c32 | all | composed | compiled | 19.26 ms | 8.59 ms | 2.241 | slower |  |
| gpt_l2w64_r16_c32 | all | composed | eager | 19.26 ms | 7.89 ms | 2.442 | slower |  |
| gpt_l2w64_r16_c32 | all | specialized | compiled | 4.62 ms | 8.59 ms | 0.538 | faster |  |
| gpt_l2w64_r16_c32 | all | specialized | eager | 4.62 ms | 7.89 ms | 0.586 | faster |  |
| gpt_l2w64_r4_c512 | 1 | composed | compiled | 135.35 ms | 97.86 ms | 1.383 | slower |  |
| gpt_l2w64_r4_c512 | 1 | composed | eager | 135.35 ms | 56.76 ms | 2.385 | slower |  |
| gpt_l2w64_r4_c512 | 1 | specialized | compiled | 146.11 ms | 97.86 ms | 1.493 | slower |  |
| gpt_l2w64_r4_c512 | 1 | specialized | eager | 146.11 ms | 56.76 ms | 2.574 | slower |  |
| gpt_l2w64_r4_c512 | all | composed | compiled | 136.49 ms | 39.46 ms | 3.459 | slower |  |
| gpt_l2w64_r4_c512 | all | composed | eager | 136.49 ms | 24.75 ms | 5.516 | slower |  |
| gpt_l2w64_r4_c512 | all | specialized | compiled | 40.90 ms | 39.46 ms | 1.037 | equal |  |
| gpt_l2w64_r4_c512 | all | specialized | eager | 40.90 ms | 24.75 ms | 1.653 | slower |  |
| gpt_l4w128_r8_c128 | 1 | composed | compiled | 237.53 ms | 160.01 ms | 1.485 | slower |  |
| gpt_l4w128_r8_c128 | 1 | composed | eager | 237.53 ms | 83.86 ms | 2.833 | slower |  |
| gpt_l4w128_r8_c128 | 1 | specialized | compiled | 270.42 ms | 160.01 ms | 1.69 | slower |  |
| gpt_l4w128_r8_c128 | 1 | specialized | eager | 270.42 ms | 83.86 ms | 3.225 | slower |  |
| gpt_l4w128_r8_c128 | all | composed | compiled | 236.78 ms | 59.47 ms | 3.982 | slower |  |
| gpt_l4w128_r8_c128 | all | composed | eager | 236.78 ms | 38.73 ms | 6.113 | slower |  |
| gpt_l4w128_r8_c128 | all | specialized | compiled | 52.97 ms | 59.47 ms | 0.891 | faster |  |
| gpt_l4w128_r8_c128 | all | specialized | eager | 52.97 ms | 38.73 ms | 1.368 | slower |  |
| cuda_large_add_bcast | device | library | library | 24.2 us | 21.1 us | 1.146 | slower | ranges overlap |
| cuda_large_backward | device | library | compiled | 925.2 us | 524.1 us | 1.765 | slower |  |
| cuda_large_backward | device | library | library | 925.2 us | 577.1 us | 1.603 | slower |  |
| cuda_large_forward | device | library | compiled | 587.4 us | 610.2 us | 0.963 | equal |  |
| cuda_large_forward | device | library | library | 587.4 us | 656.7 us | 0.894 | faster | ranges overlap |
| cuda_large_matmul | device | library | library | 52.0 us | 46.7 us | 1.114 | slower |  |
| cuda_large_mul | device | library | library | 21.9 us | 19.6 us | 1.12 | slower | ranges overlap |
| cuda_large_sum_axis0 | device | library | library | 31.7 us | 18.2 us | 1.74 | slower |  |
| cuda_small_add_bcast | device | library | library | 18.2 us | 13.3 us | 1.374 | slower |  |
| cuda_small_backward | device | library | compiled | 171.6 us | 337.5 us | 0.508 | faster | ranges overlap; BloodTorch round spread >1.6x |
| cuda_small_backward | device | library | library | 171.6 us | 420.8 us | 0.408 | faster | ranges overlap; BloodTorch round spread >1.6x |
| cuda_small_forward | device | library | compiled | 116.6 us | 193.5 us | 0.602 | faster |  |
| cuda_small_forward | device | library | library | 116.6 us | 179.2 us | 0.651 | faster |  |
| cuda_small_matmul | device | library | library | 21.1 us | 26.0 us | 0.811 | faster | ranges overlap; BloodTorch round spread >1.6x; PyTorch round spread >1.6x |
| cuda_small_mul | device | library | library | 18.1 us | 14.1 us | 1.282 | slower |  |
| cuda_small_sum_axis0 | device | library | library | 19.3 us | 14.7 us | 1.314 | slower |  |

| Threads | Faster | Equal | Slower | Unavailable |
| --- | ---: | ---: | ---: | ---: |
| 1 | 2 | 0 | 54 | 0 |
| all | 4 | 3 | 73 | 0 |
| device | 6 | 1 | 9 | 0 |
