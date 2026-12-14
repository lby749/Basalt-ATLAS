# Basalt-ATLAS

[RTX 5070 / SM120](engine_sm120_rtx5070/) · [Colab T4 / SM75](engine_sm75_colab_t4/) · [API server](basalt_v12_7_openai_server.py) · [Shared ABI](wb_isa_v4_abi.h)

Choose the engine that matches your GPU. The [T4 benchmark](bench_t4_sm75_roofline_and_parity.cu) checks throughput and numerical parity. The [RTX verification kit](rtx5070_sm120_round11_nvfp4_int8_down_kit.zip) contains the NVFP4 and INT8 DOWN kernel checks.

Keep the ABI header in sync with ATLAS_Lang when integrating compiled programs.

## 中文说明

RTX 5070 使用 SM120 目录，Colab T4 使用 SM75 目录。接入 ATLAS_Lang 时请核对两端的 ABI 头文件。
