#include "device_profile.h"
#include "gemm_h100.h"
#include "gemm_ppu15.h"
#include <iostream>
#include <memory>

using namespace GTSim;

int main(int argc, char** argv) {
    try {
        auto options = parse_launch_options(argc, argv, {1024, 1024, 1024});
        const auto& shape = options.dimensions;
        auto config = load_device_profile(options.arch);
        std::unique_ptr<DAG> dag;
        if (options.arch == DeviceArch::H100) {
            dag.reset(build_gemm_h100(shape[0], shape[1], shape[2], config.num_sms));
            std::cout << "=== H100 GEMM ===\nOutput tiles: " << (shape[0]/128) * (shape[1]/256)
                      << ", K steps per tile: " << shape[2]/64 << '\n';
        } else {
            config.workload_type = WorkloadType::PPU_GEMM;
            dag = build_gemm_ppu15(shape[0], shape[1], shape[2], config.gemm_register_bytes_per_block);
            std::cout << "=== PPU 1.5 BF16 GEMM ===\nOutput tiles: " << dag->block_resources.size()
                      << ", K steps per tile: " << shape[2]/32 << '\n';
        }
        std::cout << "Generated DAG with " << dag->nodes.size() << " nodes\n";
        config.silence_mode = true;
        Simulator simulator(dag.get(), config);
        return simulator.run(100000000, true) ? 0 : 1;
    } catch (const std::exception& e) {
        std::cerr << "gtsim_gemm: " << e.what() << '\n';
        return 1;
    }
}
