"""Operation/dtype costs, execution scopes and native/TIR dependency regression."""
import csv
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from gtsim_tilelang import Node, TIR, build, build_block, launch_geometry, serialize


def main(sim):
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        config = tmp / "ppu15/device.cfg"
        config.parent.mkdir()
        baseline = (ROOT / "configs/ppu15/device.cfg").read_text()
        config.write_text(baseline)
        env = {**os.environ, "GTSIM_CONFIG_DIR": str(tmp)}

        def run(nodes, launch=None, error=None):
            launch = launch or (max(n.block for n in nodes)+1, max(n.warp for n in nodes)+1, 32768)
            out = subprocess.run([sim, "--timeline", str(tmp / "trace.tsv")],
                                 input=serialize(launch, nodes), text=True, capture_output=True, env=env, timeout=30)
            if error:
                assert out.returncode and error in out.stderr, out.stderr
                return
            assert out.returncode == 0, out.stderr
            with (tmp / "trace.tsv").open() as stream:
                return list(csv.DictReader(stream, delimiter="\t")), out.stdout

        def vector(dtype, count, op="add", **kwargs):
            return Node(op, 0, 0, dtype=dtype, tile=(0, 0, 1, count, 0), **kwargs)

        for dtype, rate in (("float16",256), ("float32",128), ("float64",32)):
            rows, log = run([vector(dtype,1024)])
            assert float(rows[0]["fu_service_cycles"]) == 1024/rate
            assert int(rows[0]["rate"]) == rate
        for count, executed in ((200,256), (256,256), (300,512)):
            rows, log = run([vector("float16",count)])
            assert int(rows[0]["execution_elements"]) == executed
            assert float(rows[0]["fu_service_cycles"]) == executed/256
        separate, _ = run([vector("float16",200,execution_ranges=(100,100))])
        merged, _ = run([vector("float16",200,execution_ranges=(200,))])
        assert [int(rows[0]["execution_elements"]) for rows in (separate,merged)] == [512,256]
        split,_ = run([vector("float16",200,execution_ranges=(100,100),execution_groups=(0,0))])
        assert int(split[0]["execution_elements"]) == 256
        run([vector("float16",200,execution_ranges=(100,))],error="invalid vector execution ranges")

        # Four independent service quanta II=1, L=16. Waiting for results does
        # not reserve the FU; a dependent consumer still waits for all producers.
        config.write_text(baseline.replace("256 256 32 4 flop 1", "256 256 32 15 flop 1"))
        nodes = [vector("float16",256) for _ in range(4)]
        nodes.append(vector("float16",256,deps={("D",i) for i in range(4)}))
        rows,_ = run(nodes)
        assert [int(r["issue"]) for r in rows[:4]] == [1,2,3,4]
        assert [int(r["end"]) for r in rows[:4]] == [17,18,19,20]
        assert int(rows[4]["issue"]) == 21
        config.write_text(baseline)
        # Rates do not create independent per-dtype SIMD resources.
        rows,_ = run([vector("float16",1024),vector("float32",1024),vector("float64",1024)])
        assert sum(float(r["fu_service_cycles"]) for r in rows) == 44
        assert max(int(r["end"]) for r in rows) == 49
        nodes = [vector("float16",1024),vector("float32",1024)]
        nodes[1].block=1
        rows,_ = run(nodes)
        assert [int(r["issue"]) for r in rows] == [1,1] and rows[0]["cu"] != rows[1]["cu"]
        rows,log = run([vector("float16",256,op="fma"),vector("float16",32,op="exp")])
        assert [r["component"] for r in rows] == ["SIMD","SFU"]
        assert "unit=flop" in log and "valid=512 executed=512 service_cycles=1" in log
        assert "unit=element_op" in log and "valid=32 executed=32 service_cycles=2" in log
        run([vector("float64",32,op="exp")],error="unsupported element type")
        config.write_text("\n".join(line for line in baseline.splitlines()
                                    if not line.startswith(("cost.add.float64.","cost.add.*."))))
        run([vector("float64",32)],error="missing compute cost")
        config.write_text(baseline + "\ncost.vector_load.float32.*.0=SIMD 1 1 1 1 element_op 0 bad\n")
        run([vector("float32",32)],error="canonical vector operation")
        config.write_text(baseline + "\ncost.compare.float16.bool.0=SIMD 64 32 32 7 element_op 0 test_compare\n")
        rows,_ = run([vector("float16",64,op="compare",result_dtype="bool")])
        assert rows[0]["compute_dtype"] == "float16" and rows[0]["result_dtype"] == "bool"
        assert float(rows[0]["fu_service_cycles"]) == 1 and int(rows[0]["tail"]) == 7
        config.write_text(baseline)

        # Three-axis ceiling for every actual tile; same-accumulator K steps
        # retain L while independent output fragments can enter every II.
        for dtype, grain_k in (("float32",8),("float16",16),("float8_e4m3",32),("float4_e2m1fn",64)):
            for shape, quanta in (((16,16,grain_k),1), ((17,16,grain_k),2),
                                  ((16,17,grain_k),2), ((16,16,grain_k+1),2),
                                  ((17,17,grain_k+1),8), ((0,16,grain_k),0)):
                node = Node("matrix_tile",0,0,dtype="float32", matrix_input=dtype,
                            matrix_shape=shape, logical_matrix=True, tile=(0,0,max(1,shape[0]),shape[1],0))
                rows,log = run([node])
                assert int(rows[0]["matrix_quanta"]) == quanta
                assert float(rows[0]["fu_service_cycles"]) == quanta
                if shape == (16,16,grain_k+1):
                    assert int(rows[0]["end"]) - int(rows[0]["issue"]) == 33  # two L=16 results plus dependency wake
                if shape == (17,16,grain_k):
                    assert int(rows[0]["end"]) - int(rows[0]["issue"]) == 17
            fragment = Node(f"mma.{dtype}.float32",0,0,dtype="float32",matrix_input=dtype,
                            matrix_shape=(16,16,grain_k),tile=(0,0,16,16,0))
            rows,_ = run([fragment])
            assert int(rows[0]["matrix_quanta"]) == 1

        # Real post-layout TIR: dtype governs both access bytes and compute
        # costs; no fake FP32 conversion is introduced for FP16 EXP.
        data = gzip.decompress((ROOT / "tests/data/tilelang/add_fp32.json.gz").read_bytes()).decode()
        peaks = {}
        for dtype, size in (("float16",2),("float32",4),("float64",8)):
            doc = json.loads(data.replace("float32",dtype))
            launch,nodes = build(doc)
            rows,log = run(nodes,launch)
            assert f"logical transfer bytes: {256*3*size}" in log
            assert all(n.lowered_vector for n in nodes if n.op == "add")
            ir=TIR(doc); grid,threads=launch_geometry(ir)
            _,peaks[dtype]=build_block(ir,grid,(threads+31)//32,0,True)
        assert peaks["float64"] == 2*peaks["float32"] == 4*peaks["float16"]

        # Replace the actual pointwise add expression with typed calls or a
        # comparison followed by a cast. Preserve the memory and layout IR.
        for dtype in ("float16","float32","float64"):
            for op in ("compare","fma","exp"):
                if op == "exp" and dtype == "float64":
                    continue
                doc=json.loads(data.replace("float32",dtype)); ir=TIR(doc)
                store=next(n["data"] for n in ir.nodes if n["type"] == "tirx.BufferStore")
                ref=store["value"]; expr=ir.nodes[ref]["data"]
                if op == "compare":
                    result_type=expr["dtype"].replace(dtype,"bool")
                    compare=len(ir.nodes)
                    ir.nodes.append({"type":"tirx.LT","data":{**expr,"dtype":result_type}})
                    ir.nodes[ref]={"type":"tirx.Cast","data":{"dtype":expr["dtype"],"value":compare}}
                else:
                    # Match the project's serialized ir.Op and Array encoding.
                    name=len(ir.nodes); ir.nodes.append({"type":"ir.Op","data":"tirx."+op})
                    args=len(ir.nodes)
                    ir.nodes.append({"type":"ffi.Array","data":[expr["a"],expr["b"],expr["a"]] if op=="fma" else [expr["a"]]})
                    ir.nodes[ref]={"type":"tirx.Call","data":{"dtype":expr["dtype"],"op":name,"args":args}}
                launch,nodes=build(doc)
                rows,_=run(nodes,launch)
                operations=[r for r in rows if r["op"] == "ppu15."+op]
                assert operations and all(r["compute_dtype"] == dtype for r in operations)
                if op == "compare":
                    assert all(r["result_dtype"] == "bool" for r in operations)
                if op == "exp":
                    assert not any(n.op in ("cast","cast_bf16") for n in nodes)
        print("ISSUE 7 native cost/tiling and typed TIR checks passed")


if __name__ == "__main__":
    main(sys.argv[1])
