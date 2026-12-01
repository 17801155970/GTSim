#pragma once

namespace GTSim::ppu15 {

// ACTLIZE v1.0.0, mma_ppu0010.hpp, __HGGC_ARCH__ == 150 branch.
struct Bf16Mma {
    static constexpr char mnemonic[] = "ppu.tc02.mma.sync.aligned.m16n16k16.row.col.f32.bf16.bf16.f32";
    static constexpr int m = 16, n = 16, k = 16;
};

struct Fp8Mma {
    static constexpr char mnemonic[] = "ppu.tc02.mma.sync.aligned.m16n16k32.row.col.f32.e4m3.e4m3.f32";
    static constexpr int m = 16, n = 16, k = 32;
};

} // namespace GTSim::ppu15
