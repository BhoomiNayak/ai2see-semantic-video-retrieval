# Unchanged Stage 3 baseline
Manual review on the supplied clips gives 23/24. Q01-Q20 match the earlier reviewed records exactly. All four passes produced identical results.

| Query | Returned | Visual check |
|---|---|---|
| Q21 | V2 57 s | Pass. Dark pedestrian left of red SUV on driveway. |
| Q22 | V2 18 s | Pass. Front of bus partly occludes orange lift. Overlap increases at 19 s. Cyclist is visible later at 32 s. The code does not explicitly enforce before. |
| Q23 | V4 27 s | Miss. Customer still bent over bag. Still bent at 31 s, upright with shoulder bag at 36 s. Leading After is not parsed by the trailing-clause splitter. |
| Q24 | V3 55 s | Pass. Light blue person by drinks at 42-43 s. Dark walker moves left from 49 through 55 s. |

See contact_sheet.jpg and the paired frames in ../comparison.jpg. Review windows do not enter inference. The pose-heavy questions have the highest median warm latencies. Profile before attributing the entire cost to poses.

Timing uses the external build_bench.py and search_bench.py wrappers from the Stage 3 solution directory. Build time covers main.build including detector imports and setup. The narrower timer printed in build.log starts after import. Cold time starts at Python script entry, with model files local. See benchmarks.json for individual warm timings and protocol.
