Protocol version 4. Notes flag a largest-to-smallest round median ratio above 1.6 on either side. All windows remain in the record.
GPU activity during timed processes is in gpu-activity.csv (12838 samples).

BloodTorch 0.6.2 at revision `714ffeeeb4618a77153f64ad75a2c0bf8e043062` (clean checkout: True), Blood `blood 0.0.25 (#02fef4fd, store vintage #e480e909)`, PyTorch `2.16.0+cu132` with CUDA 13.2, Python 3.14.6.
AMD Ryzen 7 5700X 8-Core Processor, 8 cores and 16 logical, PyTorch default threads 8. GPU: NVIDIA GeForce RTX 3090, 621.14, 24576 MiB, 1165 MiB, 8.6, 210 MHz, 2130 MHz, 22.82 W, 40.59. Rounds: 3, windows per round: 2 warmup and 5 sample.

Time per call, median of the sample windows of all rounds. Ratio is BloodTorch divided by PyTorch: below 1, BloodTorch takes less time. BloodTorch `parallel` (threads `all`) is the `_parallel` operator with one worker per physical core. BloodTorch `into` writes into a result allocated before the windows and times only the call, while PyTorch allocates inside the window, so `into` rows are not like for like (protocol version 2). BloodTorch `composed_groups` (threads `all`) is the composed GPT through `GptTape.parallel_backward` over the same task groups as `specialized` (protocol version 4). Threads: `1` is one thread on both sides, `all` the default of each side (see the protocol), `device` the GPU.

| Case | Threads | BloodTorch | PyTorch | BloodTorch median | PyTorch median | Ratio | Verdict | Note |
| --- | --- | --- | --- | ---: | ---: | ---: | --- | --- |
| add_column_l | 1 | into | library | 2.35 ms | 1.94 ms | 1.212 | slower | result allocated outside the window |
| add_column_l | 1 | library | library | 7.22 ms | 1.94 ms | 3.727 | slower |  |
| add_column_l | all | into | library | 2.44 ms | 1.79 ms | 1.363 | slower | ranges overlap; result allocated outside the window |
| add_column_l | all | library | library | 7.21 ms | 1.79 ms | 4.033 | slower |  |
| add_column_l | all | parallel | library | 6.48 ms | 1.79 ms | 3.626 | slower |  |
| add_column_s | 1 | into | library | 30.2 us | 21.4 us | 1.412 | slower | result allocated outside the window |
| add_column_s | 1 | library | library | 203.4 us | 21.4 us | 9.503 | slower |  |
| add_column_s | all | into | library | 32.1 us | 8.3 us | 3.876 | slower | result allocated outside the window |
| add_column_s | all | library | library | 202.6 us | 8.3 us | 24.426 | slower |  |
| add_column_s | all | parallel | library | 212.5 us | 8.3 us | 25.625 | slower |  |
| add_contiguous_l | 1 | into | library | 3.23 ms | 2.89 ms | 1.118 | slower | ranges overlap; result allocated outside the window |
| add_contiguous_l | 1 | library | library | 8.08 ms | 2.89 ms | 2.793 | slower |  |
| add_contiguous_l | all | into | library | 3.29 ms | 3.07 ms | 1.071 | slower | ranges overlap; result allocated outside the window |
| add_contiguous_l | all | library | library | 8.14 ms | 3.07 ms | 2.651 | slower |  |
| add_contiguous_l | all | parallel | library | 7.66 ms | 3.07 ms | 2.495 | slower |  |
| add_contiguous_s | 1 | into | library | 40.8 us | 28.5 us | 1.429 | slower | result allocated outside the window |
| add_contiguous_s | 1 | library | library | 215.9 us | 28.5 us | 7.574 | slower |  |
| add_contiguous_s | all | into | library | 39.5 us | 15.4 us | 2.564 | slower | result allocated outside the window; PyTorch round spread >1.6x |
| add_contiguous_s | all | library | library | 214.1 us | 15.4 us | 13.886 | slower | PyTorch round spread >1.6x |
| add_contiguous_s | all | parallel | library | 216.9 us | 15.4 us | 14.07 | slower | PyTorch round spread >1.6x |
| add_row_l | 1 | into | library | 2.50 ms | 1.99 ms | 1.255 | slower | ranges overlap; result allocated outside the window |
| add_row_l | 1 | library | library | 7.39 ms | 1.99 ms | 3.709 | slower |  |
| add_row_l | all | into | library | 2.55 ms | 1.86 ms | 1.369 | slower | ranges overlap; result allocated outside the window |
| add_row_l | all | library | library | 7.36 ms | 1.86 ms | 3.956 | slower |  |
| add_row_l | all | parallel | library | 6.51 ms | 1.86 ms | 3.499 | slower |  |
| add_row_s | 1 | into | library | 36.2 us | 22.5 us | 1.613 | slower | result allocated outside the window |
| add_row_s | 1 | library | library | 201.8 us | 22.5 us | 8.985 | slower |  |
| add_row_s | all | into | library | 36.5 us | 8.4 us | 4.353 | slower | result allocated outside the window |
| add_row_s | all | library | library | 201.2 us | 8.4 us | 24.005 | slower |  |
| add_row_s | all | parallel | library | 202.5 us | 8.4 us | 24.154 | slower |  |
| matmul_nn_l | 1 | library | library | 11.79 ms | 3.85 ms | 3.061 | slower |  |
| matmul_nn_l | all | library | library | 11.79 ms | 1.23 ms | 9.586 | slower | PyTorch round spread >1.6x |
| matmul_nn_l | all | parallel | library | 2.63 ms | 1.23 ms | 2.14 | slower | PyTorch round spread >1.6x |
| matmul_nn_s | 1 | library | library | 168.2 us | 67.4 us | 2.497 | slower |  |
| matmul_nn_s | all | library | library | 185.9 us | 18.0 us | 10.317 | slower |  |
| matmul_nn_s | all | parallel | library | 68.4 us | 18.0 us | 3.799 | slower |  |
| matmul_nt_l | 1 | library | library | 14.20 ms | 3.89 ms | 3.652 | slower |  |
| matmul_nt_l | all | library | library | 14.21 ms | 795.1 us | 17.872 | slower |  |
| matmul_nt_l | all | parallel | library | 3.77 ms | 795.1 us | 4.746 | slower |  |
| matmul_nt_s | 1 | library | library | 248.5 us | 69.6 us | 3.569 | slower |  |
| matmul_nt_s | all | library | library | 223.9 us | 20.2 us | 11.083 | slower |  |
| matmul_nt_s | all | parallel | library | 62.9 us | 20.2 us | 3.115 | slower |  |
| matmul_tn_l | 1 | library | library | 11.61 ms | 4.00 ms | 2.899 | slower |  |
| matmul_tn_l | all | library | library | 11.58 ms | 1.16 ms | 9.975 | slower |  |
| matmul_tn_l | all | parallel | library | 2.61 ms | 1.16 ms | 2.252 | slower |  |
| matmul_tn_s | 1 | library | library | 172.5 us | 73.7 us | 2.342 | slower |  |
| matmul_tn_s | all | library | library | 183.6 us | 29.5 us | 6.216 | slower |  |
| matmul_tn_s | all | parallel | library | 69.4 us | 29.5 us | 2.349 | slower |  |
| matmul_tt_l | 1 | library | library | 13.09 ms | 4.02 ms | 3.256 | slower |  |
| matmul_tt_l | all | library | library | 12.96 ms | 858.4 us | 15.095 | slower | PyTorch round spread >1.6x |
| matmul_tt_l | all | parallel | library | 4.23 ms | 858.4 us | 4.93 | slower | PyTorch round spread >1.6x |
| matmul_tt_s | 1 | library | library | 244.7 us | 74.5 us | 3.286 | slower |  |
| matmul_tt_s | all | library | library | 246.1 us | 29.2 us | 8.427 | slower |  |
| matmul_tt_s | all | parallel | library | 132.7 us | 29.2 us | 4.544 | slower |  |
| mul_column_l | 1 | into | library | 2.38 ms | 1.94 ms | 1.226 | slower | result allocated outside the window |
| mul_column_l | 1 | library | library | 7.27 ms | 1.94 ms | 3.745 | slower |  |
| mul_column_l | all | into | library | 2.46 ms | 1.73 ms | 1.42 | slower | ranges overlap; result allocated outside the window |
| mul_column_l | all | library | library | 7.28 ms | 1.73 ms | 4.212 | slower |  |
| mul_column_l | all | parallel | library | 6.48 ms | 1.73 ms | 3.745 | slower |  |
| mul_column_s | 1 | into | library | 31.7 us | 21.3 us | 1.485 | slower | result allocated outside the window |
| mul_column_s | 1 | library | library | 198.4 us | 21.3 us | 9.294 | slower |  |
| mul_column_s | all | into | library | 31.4 us | 11.1 us | 2.84 | slower | result allocated outside the window |
| mul_column_s | all | library | library | 204.0 us | 11.1 us | 18.454 | slower |  |
| mul_column_s | all | parallel | library | 211.4 us | 11.1 us | 19.12 | slower |  |
| mul_contiguous_l | 1 | into | library | 3.22 ms | 2.87 ms | 1.124 | slower | ranges overlap; result allocated outside the window |
| mul_contiguous_l | 1 | library | library | 8.10 ms | 2.87 ms | 2.822 | slower |  |
| mul_contiguous_l | all | into | library | 3.26 ms | 3.11 ms | 1.049 | equal | result allocated outside the window |
| mul_contiguous_l | all | library | library | 8.10 ms | 3.11 ms | 2.609 | slower |  |
| mul_contiguous_l | all | parallel | library | 7.58 ms | 3.11 ms | 2.441 | slower |  |
| mul_contiguous_s | 1 | into | library | 40.9 us | 28.6 us | 1.431 | slower | result allocated outside the window |
| mul_contiguous_s | 1 | library | library | 213.0 us | 28.6 us | 7.447 | slower |  |
| mul_contiguous_s | all | into | library | 40.7 us | 14.5 us | 2.801 | slower | result allocated outside the window; PyTorch round spread >1.6x |
| mul_contiguous_s | all | library | library | 213.9 us | 14.5 us | 14.712 | slower | PyTorch round spread >1.6x |
| mul_contiguous_s | all | parallel | library | 214.8 us | 14.5 us | 14.777 | slower | PyTorch round spread >1.6x |
| mul_row_l | 1 | into | library | 2.50 ms | 2.08 ms | 1.2 | slower | ranges overlap; result allocated outside the window |
| mul_row_l | 1 | library | library | 7.34 ms | 2.08 ms | 3.525 | slower |  |
| mul_row_l | all | into | library | 2.56 ms | 1.81 ms | 1.416 | slower | ranges overlap; result allocated outside the window |
| mul_row_l | all | library | library | 7.34 ms | 1.81 ms | 4.063 | slower |  |
| mul_row_l | all | parallel | library | 6.53 ms | 1.81 ms | 3.613 | slower |  |
| mul_row_s | 1 | into | library | 35.9 us | 21.9 us | 1.636 | slower | result allocated outside the window |
| mul_row_s | 1 | library | library | 206.6 us | 21.9 us | 9.421 | slower |  |
| mul_row_s | all | into | library | 37.3 us | 6.5 us | 5.698 | slower | result allocated outside the window; PyTorch round spread >1.6x |
| mul_row_s | all | library | library | 208.9 us | 6.5 us | 31.939 | slower | PyTorch round spread >1.6x |
| mul_row_s | all | parallel | library | 211.4 us | 6.5 us | 32.32 | slower | PyTorch round spread >1.6x |
| sum_axis0_l | 1 | into | library | 2.39 ms | 3.41 ms | 0.702 | faster | result allocated outside the window |
| sum_axis0_l | 1 | library | library | 2.44 ms | 3.41 ms | 0.714 | faster |  |
| sum_axis0_l | all | into | library | 3.11 ms | 585.6 us | 5.313 | slower | result allocated outside the window; PyTorch round spread >1.6x |
| sum_axis0_l | all | library | library | 2.94 ms | 585.6 us | 5.016 | slower | PyTorch round spread >1.6x |
| sum_axis0_l | all | parallel | library | 653.4 us | 585.6 us | 1.116 | slower | ranges overlap; PyTorch round spread >1.6x |
| sum_axis0_s | 1 | into | library | 37.0 us | 33.6 us | 1.101 | slower | ranges overlap; result allocated outside the window |
| sum_axis0_s | 1 | library | library | 40.6 us | 33.6 us | 1.208 | slower | ranges overlap |
| sum_axis0_s | all | into | library | 46.9 us | 13.2 us | 3.561 | slower | result allocated outside the window |
| sum_axis0_s | all | library | library | 46.7 us | 13.2 us | 3.547 | slower |  |
| sum_axis0_s | all | parallel | library | 22.3 us | 13.2 us | 1.696 | slower |  |
| sum_axis1_l | 1 | into | library | 1.53 ms | 1.20 ms | 1.276 | slower | result allocated outside the window |
| sum_axis1_l | 1 | library | library | 1.53 ms | 1.20 ms | 1.279 | slower |  |
| sum_axis1_l | all | into | library | 2.44 ms | 189.3 us | 12.874 | slower | result allocated outside the window |
| sum_axis1_l | all | library | library | 2.25 ms | 189.3 us | 11.875 | slower |  |
| sum_axis1_l | all | parallel | library | 501.0 us | 189.3 us | 2.647 | slower |  |
| sum_axis1_s | 1 | into | library | 44.5 us | 34.0 us | 1.308 | slower | result allocated outside the window |
| sum_axis1_s | 1 | library | library | 44.7 us | 34.0 us | 1.313 | slower |  |
| sum_axis1_s | all | into | library | 44.5 us | 10.2 us | 4.364 | slower | result allocated outside the window |
| sum_axis1_s | all | library | library | 44.5 us | 10.2 us | 4.372 | slower |  |
| sum_axis1_s | all | parallel | library | 18.9 us | 10.2 us | 1.857 | slower |  |
| gpt_l2w64_r16_c128 | 1 | composed | compiled | 91.05 ms | 73.85 ms | 1.233 | slower |  |
| gpt_l2w64_r16_c128 | 1 | composed | eager | 91.05 ms | 35.38 ms | 2.573 | slower |  |
| gpt_l2w64_r16_c128 | 1 | specialized | compiled | 97.90 ms | 73.85 ms | 1.326 | slower |  |
| gpt_l2w64_r16_c128 | 1 | specialized | eager | 97.90 ms | 35.38 ms | 2.767 | slower |  |
| gpt_l2w64_r16_c128 | all | composed | compiled | 88.93 ms | 29.14 ms | 3.052 | slower |  |
| gpt_l2w64_r16_c128 | all | composed | eager | 88.93 ms | 18.81 ms | 4.727 | slower |  |
| gpt_l2w64_r16_c128 | all | composed_groups | compiled | 19.59 ms | 29.14 ms | 0.672 | faster |  |
| gpt_l2w64_r16_c128 | all | composed_groups | eager | 19.59 ms | 18.81 ms | 1.041 | equal |  |
| gpt_l2w64_r16_c128 | all | specialized | compiled | 17.84 ms | 29.14 ms | 0.612 | faster |  |
| gpt_l2w64_r16_c128 | all | specialized | eager | 17.84 ms | 18.81 ms | 0.948 | faster | ranges overlap |
| gpt_l2w64_r16_c32 | 1 | composed | compiled | 21.10 ms | 17.14 ms | 1.231 | slower |  |
| gpt_l2w64_r16_c32 | 1 | composed | eager | 21.10 ms | 9.84 ms | 2.145 | slower |  |
| gpt_l2w64_r16_c32 | 1 | specialized | compiled | 21.73 ms | 17.14 ms | 1.268 | slower |  |
| gpt_l2w64_r16_c32 | 1 | specialized | eager | 21.73 ms | 9.84 ms | 2.208 | slower |  |
| gpt_l2w64_r16_c32 | all | composed | compiled | 18.52 ms | 8.67 ms | 2.137 | slower |  |
| gpt_l2w64_r16_c32 | all | composed | eager | 18.52 ms | 7.91 ms | 2.342 | slower |  |
| gpt_l2w64_r16_c32 | all | composed_groups | compiled | 4.91 ms | 8.67 ms | 0.567 | faster |  |
| gpt_l2w64_r16_c32 | all | composed_groups | eager | 4.91 ms | 7.91 ms | 0.621 | faster |  |
| gpt_l2w64_r16_c32 | all | specialized | compiled | 4.19 ms | 8.67 ms | 0.484 | faster |  |
| gpt_l2w64_r16_c32 | all | specialized | eager | 4.19 ms | 7.91 ms | 0.53 | faster |  |
| gpt_l2w64_r4_c512 | 1 | composed | compiled | 135.73 ms | 98.33 ms | 1.38 | slower |  |
| gpt_l2w64_r4_c512 | 1 | composed | eager | 135.73 ms | 57.31 ms | 2.368 | slower |  |
| gpt_l2w64_r4_c512 | 1 | specialized | compiled | 147.57 ms | 98.33 ms | 1.501 | slower |  |
| gpt_l2w64_r4_c512 | 1 | specialized | eager | 147.57 ms | 57.31 ms | 2.575 | slower |  |
| gpt_l2w64_r4_c512 | all | composed | compiled | 135.46 ms | 41.05 ms | 3.3 | slower |  |
| gpt_l2w64_r4_c512 | all | composed | eager | 135.46 ms | 25.88 ms | 5.234 | slower |  |
| gpt_l2w64_r4_c512 | all | composed_groups | compiled | 39.83 ms | 41.05 ms | 0.97 | equal |  |
| gpt_l2w64_r4_c512 | all | composed_groups | eager | 39.83 ms | 25.88 ms | 1.539 | slower |  |
| gpt_l2w64_r4_c512 | all | specialized | compiled | 43.23 ms | 41.05 ms | 1.053 | slower | ranges overlap |
| gpt_l2w64_r4_c512 | all | specialized | eager | 43.23 ms | 25.88 ms | 1.67 | slower |  |
| gpt_l4w128_r8_c128 | 1 | composed | compiled | 238.62 ms | 160.37 ms | 1.488 | slower |  |
| gpt_l4w128_r8_c128 | 1 | composed | eager | 238.62 ms | 84.35 ms | 2.829 | slower |  |
| gpt_l4w128_r8_c128 | 1 | specialized | compiled | 272.71 ms | 160.37 ms | 1.701 | slower |  |
| gpt_l4w128_r8_c128 | 1 | specialized | eager | 272.71 ms | 84.35 ms | 3.233 | slower |  |
| gpt_l4w128_r8_c128 | all | composed | compiled | 230.20 ms | 60.20 ms | 3.824 | slower |  |
| gpt_l4w128_r8_c128 | all | composed | eager | 230.20 ms | 39.66 ms | 5.805 | slower |  |
| gpt_l4w128_r8_c128 | all | composed_groups | compiled | 54.93 ms | 60.20 ms | 0.913 | faster | ranges overlap |
| gpt_l4w128_r8_c128 | all | composed_groups | eager | 54.93 ms | 39.66 ms | 1.385 | slower |  |
| gpt_l4w128_r8_c128 | all | specialized | compiled | 51.44 ms | 60.20 ms | 0.855 | faster |  |
| gpt_l4w128_r8_c128 | all | specialized | eager | 51.44 ms | 39.66 ms | 1.297 | slower | ranges overlap |
| cuda_large_add_bcast | device | library | library | 22.1 us | 19.8 us | 1.12 | slower | ranges overlap; BloodTorch round spread >1.6x |
| cuda_large_backward | device | library | compiled | 856.9 us | 524.0 us | 1.635 | slower |  |
| cuda_large_backward | device | library | library | 856.9 us | 522.3 us | 1.641 | slower |  |
| cuda_large_forward | device | library | compiled | 579.3 us | 533.4 us | 1.086 | slower | ranges overlap |
| cuda_large_forward | device | library | library | 579.3 us | 506.3 us | 1.144 | slower | ranges overlap |
| cuda_large_matmul | device | library | library | 52.3 us | 46.7 us | 1.121 | slower |  |
| cuda_large_mul | device | library | library | 24.1 us | 21.9 us | 1.098 | slower | ranges overlap; BloodTorch round spread >1.6x |
| cuda_large_sum_axis0 | device | library | library | 31.4 us | 19.5 us | 1.614 | slower | ranges overlap; BloodTorch round spread >1.6x; PyTorch round spread >1.6x |
| cuda_small_add_bcast | device | library | library | 18.6 us | 11.5 us | 1.619 | slower | BloodTorch round spread >1.6x |
| cuda_small_backward | device | library | compiled | 167.9 us | 391.4 us | 0.429 | faster |  |
| cuda_small_backward | device | library | library | 167.9 us | 421.2 us | 0.399 | faster |  |
| cuda_small_forward | device | library | compiled | 116.9 us | 192.2 us | 0.608 | faster |  |
| cuda_small_forward | device | library | library | 116.9 us | 183.4 us | 0.637 | faster |  |
| cuda_small_matmul | device | library | library | 18.8 us | 29.3 us | 0.644 | faster | PyTorch round spread >1.6x |
| cuda_small_mul | device | library | library | 18.1 us | 11.4 us | 1.587 | slower | ranges overlap; PyTorch round spread >1.6x |
| cuda_small_sum_axis0 | device | library | library | 19.5 us | 16.1 us | 1.212 | slower | ranges overlap; PyTorch round spread >1.6x |

| Threads | Faster | Equal | Slower | Unavailable |
| --- | ---: | ---: | ---: | ---: |
| 1 | 2 | 0 | 54 | 0 |
| all | 9 | 3 | 76 | 0 |
| device | 5 | 0 | 11 | 0 |
