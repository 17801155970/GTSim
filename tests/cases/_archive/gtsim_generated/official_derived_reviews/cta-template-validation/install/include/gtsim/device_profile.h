#pragma once

#include "simulator.h"
#include <initializer_list>

namespace GTSim {

enum class DeviceArch { H100, PPU15 };

struct LaunchOptions {
    DeviceArch arch = DeviceArch::H100;
    std::vector<int> dimensions;
};

LaunchOptions parse_launch_options(int argc, char** argv, std::initializer_list<int> defaults);
SimulatorConfig load_device_profile(DeviceArch arch);

} // namespace GTSim
