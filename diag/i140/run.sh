#!/usr/bin/env bash
# Always return success: crashes are experimental results, recorded in the table.
# Python runs each child with a 60-second timeout and preserves native Windows
# NTSTATUS values; an MSYS bash wait status can lose their upper 24 bits.
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
if command -v python3 >/dev/null 2>&1; then
    python3 "$script_dir/run.py" "$@"
else
    python "$script_dir/run.py" "$@"
fi
exit 0
