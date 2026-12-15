# Basalt-ATLAS

[GitHub Release / 版本发布页](https://github.com/lby749/Basalt-ATLAS/releases/tag/engineering-2026-12-14) · [ATLAS bilingual papers / ATLAS 双语论文](https://github.com/lby749/ATLAS/releases/tag/preprint-2026-12-14)

Basalt-ATLAS provides GPU inference backends for the ATLAS engineering stack. The RTX 5070 (SM120) and Colab T4 (SM75) paths are separate. The repository includes the API server, the shared ABI, and scripts or kits for checking numerical parity and throughput. Match the ABI with ATLAS_Lang before running compiled plans.

Basalt-ATLAS 提供 ATLAS 的 GPU 推理后端，RTX 5070（SM120）和 Colab T4（SM75）各有实现。仓库收录 API 服务、共享 ABI，以及用于核对数值一致性和吞吐的实测脚本或验证包。接入 ATLAS_Lang 的编译计划前，需核对两端 ABI。

[RTX 5070 / SM120](engine_sm120_rtx5070/) · [Colab T4 / SM75](engine_sm75_colab_t4/) · [API server / API 服务](basalt_v12_7_openai_server.py) · [Shared ABI / 接口定义](wb_isa_v4_abi.h) · [T4 benchmark / T4 实测](bench_t4_sm75_roofline_and_parity.cu)

## 中文说明

RTX 5070 使用 SM120 目录，Colab T4 使用 SM75 目录。接入 ATLAS_Lang 时请核对两端的 ABI 头文件。

## Upstream credit / 上游致谢

**[Basalt](https://github.com/jesdga95/basalt) — jesdga95 and the upstream contributors / 上游作者及贡献者。** Basalt is the upstream inference engine. Basalt-ATLAS is the downstream integration used for ATLAS runtime, numerical-parity and throughput checks on RTX 5070 and Colab T4. / 感谢 jesdga95 与 Basalt 上游贡献者提供推理引擎；Basalt-ATLAS 是本项目的适配版，用于 RTX 5070 与 Colab T4 上的运行、数值一致性及吞吐验证。
