#pragma once

#include "dag_node.h"

GTSim::DAG* build_gemm_h100(int m, int n, int k, int grid_limit);
