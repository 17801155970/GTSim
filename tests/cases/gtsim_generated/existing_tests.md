# 仓内原有回归测试

原有测试仍在 `tests/` 根目录、输入仍在 `tests/data/`，没有移动或改变 CMake 注册。确切测试列表以仓库根目录 CMakeLists.txt 为准，可用 `ctest --test-dir build -N` 查看。

| 类别 | 主要入口（相对仓库根目录） |
|---|---|
| 架构、驻留、搬运与缓存 | `tests/portability.cpp`、`tests/architecture_cli.py` |
| 计算与依赖延迟 | `tests/issue7_compute.py`、`tests/issue7_parameters.py`、`tests/issue8_latency.py` |
| 原子、NoC、访存重试 | `tests/atomic.cpp`、`tests/fabric.cpp`、`tests/memory_retry.py` |
| 官方 TIR 覆盖 | `tests/deepseek_v41.py`、`tests/tilelang_ir.py`、`tests/issue9_coverage.py` |
| 构图、模板与缓存 | `tests/adaptor_geometry.py`、`tests/adaptor_optimization.py`、`tests/dag_cache.py`、`tests/cta_templates.py` |

历史运行日志在同级 `history` 和 `official_derived_reviews` 内。历史通过记录不表示当前提交已经重新执行过这些检查。本次整理只验证归档，不重新运行整个仿真套件。
