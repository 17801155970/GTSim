"""Exercise architecture dispatch and live profile edits from outside the repository."""
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile


def main():
    gemm, fa3, configs = map(Path, sys.argv[1:])
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp) / "configs"
        shutil.copytree(configs, root)

        def run(exe, args, expect=None):
            result = subprocess.run([exe, *args], cwd=temp, text=True, capture_output=True,
                                    timeout=50, env={**os.environ, "GTSIM_CONFIG_DIR": str(root)})
            if expect is not None:
                assert result.returncode != 0 and expect in result.stderr, result
                return
            assert result.returncode == 0, result.stderr
            return result.stdout

        def cycles(output):
            return int(re.search(r"^Total cycles: (\d+)$", output, re.M)[1])

        h100 = ["512", "512", "512"]
        h100_output = run(gemm, h100)
        assert cycles(h100_output) == cycles(run(gemm, [*h100,"--arch=h100"])) == 12956
        # One collective WGMMA has four warp records but owns one matrix work item.
        matrix_flops = int(re.search(r"Matrix instructions: \d+, FLOP: (\d+)", h100_output)[1])
        summary_flops = sum(int(match) for match in re.findall(r"^Compute cost Tensor/.* valid=(\d+)", h100_output, re.M))
        assert summary_flops == matrix_flops
        assert cycles(run(fa3, ["1","1","--arch=h100","1","128","128"])) == 7168
        ppu = ["--arch=ppu15","128","64","96"]
        out = run(gemm, ppu)
        assert str(root / "ppu15" / "device.cfg") in out and "UNCALIBRATED" in out
        for line in (
            "TSM bytes/CU: 262144, max blocks/CU: 64",
            "Core frequency: 1300 MHz, register bytes/CU: 524288",
            "HBM: 154618822656 bytes, 3200 GB/s",
            "LLC: 33554432 bytes, 2048 bytes/core cycle",
            "L2 per CE: 1572864 bytes, 1024 bytes/core cycle",
            "L2 fabric read per CE: 256 bytes/core cycle",
            "KVD: 65536 bytes per instance, 1 CU(s) per instance",
            "SFU width: 16 elements/core cycle/CU",
            "on PPU-matrix: II=1 cycles/batch, L=16 cycles from issue",
        ):
            assert line in out
        # Two blocks, three K stages, 32 warp MMA instructions and 20 KiB of TSM reads per stage.
        assert "Matrix instructions: 192, FLOP: 1572864, vector elements: 8192" in out
        assert "Finished: 460/460" in out
        assert "49152 / 122880 / 16384" in out
        single = run(gemm, ["--arch=ppu15", "64", "64", "32"])
        assert "Matrix instructions: 32, FLOP: 262144" in single
        assert "8192 / 20480 / 8192" in single and "Finished: 82/82" in single
        run(gemm, ["--arch=ppu15", "64", "64", "16"], "positive multiples")
        file = root / "ppu15" / "device.cfg"
        baseline = file.read_text()
        file.write_text(baseline.replace("matrix_instances_per_cu=1", "matrix_instances_per_cu=2"))
        two_units = run(gemm, ["--arch=ppu15", "64", "64", "32"])
        assert "PPU-matrix instances/CU: 2" in two_units and "Finished: 82/82" in two_units
        file.write_text(baseline.replace("cube.bfloat16.float32=16 16 16 1 16 1",
                                         "cube.bfloat16.float32=16 16 16 1 2048 1"))
        assert cycles(run(gemm, ppu)) > cycles(out)
        file.write_text(baseline.replace("gemm_register_bytes_per_block=16384", "gemm_register_bytes_per_block=16383"))
        run(gemm, ppu, "must cover 16384 bytes")
        file.write_text(baseline.replace("register_bytes_per_cu=524288", "register_bytes_per_cu=16000"))
        run(gemm, ppu, "cannot fit CU resources")
        file.write_text(baseline.replace("local_cache_fabric_read_bytes_per_cycle=256\n", ""))
        assert "L2 fabric read per CE: 0 bytes/core cycle" in run(gemm, ppu)
        file.write_text(baseline.replace("cus_per_kvd=1", "cus_per_kvd=0"))
        assert "KVD: disabled" in run(gemm, ppu)
        file.write_text(baseline.replace("cus_per_kvd=1", "cus_per_kvd=5"))
        run(gemm, ppu, "KVD sharing group cannot cross a CE")
        file.write_text(baseline + "\ndram_size_gib=96\n")
        run(gemm, ppu, "use exactly one of dram_size_bytes and dram_size_gib")
        file.write_text(baseline + "\nunknown_key=1\n")
        run(gemm, ppu, "unknown setting unknown_key")
        file.unlink()
        run(gemm, ppu, "cannot open profile")
        # Breaking the PPU profile must not change H100 dispatch.
        assert cycles(run(gemm, ["--arch=h100",*h100])) == 12956
        run(fa3, ["--arch=ppu15"], "no PPU 1.5 kernel builder")
        run(gemm, ["--arch=unknown"], "unknown --arch")
        run(gemm, ["--arch=h100","--arch=ppu15"], "only once")
        run(gemm, ["12junk"], "expected an integer")


if __name__ == "__main__":
    main()
