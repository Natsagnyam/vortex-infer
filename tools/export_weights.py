import array
import pathlib
import sys


def main() -> int:
    rows = int(sys.argv[1]) if len(sys.argv) > 1 else 64
    cols = int(sys.argv[2]) if len(sys.argv) > 2 else 64
    out_path = pathlib.Path(sys.argv[3]) if len(sys.argv) > 3 else pathlib.Path("build/weights_f32.bin")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    samples = [(((r * cols + c) % 127) - 63) * 0.01 for r in range(rows) for c in range(cols)]
    vals = array.array("f", samples)
    with out_path.open("wb") as f:
        vals.tofile(f)

    print(f"Wrote {len(vals)} floats ({out_path.stat().st_size} bytes) to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
