#pragma once

#include "dag_node.h"
#include <memory>

std::unique_ptr<GTSim::DAG> build_gemm_ppu15(int m, int n, int k, int register_bytes);
