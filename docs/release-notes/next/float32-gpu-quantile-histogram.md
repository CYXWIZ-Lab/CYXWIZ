kind: fixed
area: data-studio
page: known-issues.md

**Quantile Transform and value histograms work on GPUs without float64.** On a GPU without double precision (for example Intel Iris Xe, on OpenCL or oneAPI), the Quantile Transform step stopped with "Double precision not supported for this device", and the value histograms in Data Studio (a scaling step's before / after figures, the residual histograms of Regression and Test) stayed empty. Both now compute in float32 there, as the rest of the analysis does; the histogram counts are exact on every device. Linear algebra on integer tensors (multiply, transpose, inverse, Frobenius norm, solve, least squares) also computes in float32 there instead of failing, and the metric-learning class-id check names the bad label instead of failing on such a GPU.
