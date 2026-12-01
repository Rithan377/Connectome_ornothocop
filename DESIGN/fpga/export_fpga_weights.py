#!/usr/bin/env python3
"""Export OrthoCop V3.3 quantized INT8 CSR connectome image for OSPI HyperRAM (4 MB).
   Reads circuits/comprehensive_mobility_{nodes,edges}.feather (10,668n, 527,309e).
"""
import os
import json
import numpy as np
import pyarrow.feather as pf

WORKSPACE = "/home/rithan/orthocop_connectome"
OUT_DIR = os.path.join(WORKSPACE, "DESIGN/fpga")
os.makedirs(OUT_DIR, exist_ok=True)


def main():
    nodes = pf.read_table(os.path.join(WORKSPACE, "circuits/comprehensive_mobility_nodes.feather"))
    edges = pf.read_table(os.path.join(WORKSPACE, "circuits/comprehensive_mobility_edges.feather"))

    body_ids = nodes.column("body_id").to_pylist()
    id_map = {bid: i for i, bid in enumerate(body_ids)}
    n_neurons = len(body_ids)

    pre = np.array([id_map[p] for p in edges.column("pre_id").to_pylist()], dtype=np.int32)
    post = np.array([id_map[q] for q in edges.column("post_id").to_pylist()], dtype=np.int32)
    w_raw = edges.column("weight").to_numpy().astype(np.float32)

    w_scale = 127.0 / float(w_raw.max())
    w_q = np.clip(np.round(w_raw * w_scale), -127, 127).astype(np.int8)

    order = np.argsort(pre, kind="stable")
    pre_s = pre[order]
    post_s = post[order].astype(np.uint16)
    w_s = w_q[order]

    row_ptr = np.zeros(n_neurons + 1, dtype=np.uint32)
    np.add.at(row_ptr[1:], pre_s, 1)
    np.cumsum(row_ptr, out=row_ptr)

    bin_path = os.path.join(OUT_DIR, "orthocop_v3_3_hyperram_csr.bin")
    with open(bin_path, "wb") as f:
        f.write(row_ptr.tobytes())
        f.write(post_s.tobytes())
        f.write(w_s.tobytes())

    total_bytes = os.path.getsize(bin_path)
    meta = {
        "n_neurons": n_neurons,
        "n_synapses": int(len(w_s)),
        "quant_scale": round(w_scale, 6),
        "csr_bytes": total_bytes,
        "csr_kb": round(total_bytes / 1024.0, 2),
        "hyperram_capacity_kb": 4096,
        "utilization_pct": round(100.0 * total_bytes / (4096 * 1024), 2),
    }
    with open(os.path.join(OUT_DIR, "fpga_memory_map.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print("Exported HyperRAM CSR binary:", json.dumps(meta))


if __name__ == "__main__":
    main()

