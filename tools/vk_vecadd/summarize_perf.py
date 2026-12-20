cycles = 210_051_497_589
insns  = 387_692_086_826
refs   = 1_527_567_547
misses = 235_488_125
brs    = 45_258_467_706
brmiss = 217_150

print(f"IPC={insns/cycles:.3f}  cache_miss_rate={misses/refs*100:.2f}%  br_miss_rate={brmiss/brs*100:.5f}%")
print(f"LAG/ReLU={123.9055/40.4259:.2f}x   GELU/LAG={2078.9678/123.9055:.2f}x")
