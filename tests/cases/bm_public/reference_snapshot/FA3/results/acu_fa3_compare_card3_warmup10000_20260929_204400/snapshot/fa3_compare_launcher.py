#!/usr/bin/env python3
import sys
from pathlib import Path


FA3_DIR = Path("/bmcp_lvm_fs/xxy/BM/FA3")
sys.path.insert(0, str(FA3_DIR))

import test_flash_attention_fa3 as benchmark


benchmark.CONFIG_PATH = str(
    FA3_DIR / "config" / "fa3_compare_with_david.json"
)

if __name__ == "__main__":
    print(f"[INFO] Forced config: {benchmark.CONFIG_PATH}", flush=True)
    benchmark.run_all_tests(benchmark.parse_args())

