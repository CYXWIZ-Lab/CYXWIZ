# Dataset analysis on systems without a reported CPU count

Dataset analysis now uses at least one worker when the operating system does not
report a hardware thread count. Class-label collection and brightness/contrast
analysis previously divided by zero in that case. Their existing upper limits of
12 and 8 workers remain unchanged.
