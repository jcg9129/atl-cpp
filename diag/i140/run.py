"""Native subprocess status and timeout adapter for run.sh (no dependencies)."""

import ctypes
import os
from pathlib import Path
import subprocess
import sys


def main():
    if len(sys.argv) not in (2, 3):
        print("usage: bash diag/i140/run.sh BUILD_DIR [Release|Debug]", flush=True)
        return
    build = Path(sys.argv[1]).resolve()
    config = sys.argv[2] if len(sys.argv) == 3 else "Release"
    manifest = build / f"programs-{config}.tsv"
    if sys.platform == "win32":
        # Inherited by children: report faults without a modal WER/CRT dialog.
        ctypes.windll.kernel32.SetErrorMode(0x0001 | 0x0002 | 0x8000)
    seconds = float(os.environ.get("I140_TIMEOUT_SECONDS", "60"))
    print(f"manifest={manifest}; timeout={seconds:g}s; platform={sys.platform}", flush=True)
    try:
        entries = [line.split("\t", 1) for line in manifest.read_text(encoding="utf-8").splitlines() if line]
    except OSError as error:
        print(f"MISSING MANIFEST: {error}", flush=True)
        return
    results = []
    for name, executable in entries:
        # Separate processes even for the two failure indices of the same target.
        for nth in (1, 2, 0):
            print(f"\n=== {name}: fail allocation {nth} ===", flush=True)
            raw = signed = hexa = "-"
            try:
                child = subprocess.run([executable, str(nth)], timeout=seconds, check=False)
                raw = child.returncode
                signed = raw
                if sys.platform == "win32":
                    bits = raw & 0xFFFFFFFF
                    signed = bits if bits < 0x80000000 else bits - 0x100000000
                    hexa = f"0x{bits:08X}"
                result = "PASS" if raw == 0 else "FAIL"
                if hexa == "0xC0000005":
                    result = "ACCESS_VIOLATION"
                elif sys.platform != "win32" and raw < 0:
                    result = f"SIGNAL {-raw}"
            except subprocess.TimeoutExpired:
                result = "TIMEOUT"
            except OSError as error:
                result = "LAUNCH_ERROR"
                print(error, flush=True)
            results.append((name, nth, raw, signed, hexa, result))
            print(f"RESULT: raw={raw} signed={signed} hex={hexa} {result}", flush=True)

    print("\nSUMMARY (nth=0: successful insertion, no injected failure)", flush=True)
    print(f"{'program':27} {'nth':>3} {'raw exit':>12} {'signed exit':>12} {'Windows hex':>11} result")
    for name, nth, raw, signed, hexa, result in results:
        print(f"{name:27} {nth:>3} {str(raw):>12} {str(signed):>12} {hexa:>11} {result}")
    passed = sum(row[-1] == "PASS" for row in results)
    print(f"{passed}/{len(results)} passed. Diagnostic runner always exits 0.", flush=True)


if __name__ == "__main__":
    main()
