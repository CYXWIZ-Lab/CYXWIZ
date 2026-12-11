## Methods and directions

Colour images are made grey first.

| `method` | What it computes | Settings it reads |
| --- | --- | --- |
| `canny` | thin white edges on black (two thresholds, 0 to 255 scale) | `threshold1`, `threshold2` |
| `sobel` | the first derivative, smoothed | `kernel_size` (1, 3, 5 or 7), `direction` |
| `scharr` | the same with a more accurate 3 x 3 kernel | `direction` |
| `laplacian` | the second derivative: answers to any direction, and to noise | `kernel_size` |
| `log` | Laplacian of Gaussian: a blur of `sigma` first, so it answers to edges of that scale and not to noise | `sigma`, `kernel_size` |
| `dog` | Difference of Gaussians: blur `sigma` minus blur `sigma2`, the detail between the two scales (close to LoG when `sigma2` is 1.6 x `sigma`) | `sigma`, `sigma2` (greater than `sigma`) |
| `custom` | your own kernel, typed in a grid (see below) | `custom_kernel`, `custom_use`, `direction` (as x and y) |

Properties shows only the settings the chosen method reads.

`direction` (Sobel, Scharr, and a custom kernel used as x and y):

- `magnitude`: the mean of both directions' sizes, 0.5 |gx| + 0.5 |gy|.
- `x`: |gx|, changes from left to right, so vertical edges light up.
- `y`: |gy|, changes from top to bottom, so horizontal edges light up.
- `angle`: the gradient's direction, 0 to 360 degrees stored as 0 to 255. 0
  is brighter to the right, 64 brighter downwards, 128 brighter to the
  left, 191 brighter upwards; flat areas are 0. The value wraps (255 is next
  to 0), so it suits looking at more than feeding a model.

Strengths are stored as their size, cut at 255.

## A custom kernel

Pick **Custom kernel** as the method and type the kernel in the grid:

- **Size**: rows and columns, 1 to 31 each. A smaller size keeps the
  top-left numbers; a larger one adds zeros.
- **Start from**: copies a classic kernel into the grid (Sobel, Prewitt,
  Scharr, Sobel 5 x 5, Laplacian, Roberts, zeros), to change from there.
  Laplacian and Roberts also set `custom_use` to **On its own**: each is
  its own transpose, so as a pair the y pass would only repeat x.
- **The grid**: one number per cell. The marked cell is the centre, the one
  that sits on the pixel. An empty cell counts as 0. A cell that is not a
  number is marked and the graph does not compile until it is fixed. **Edit as text** shows the same
  numbers one row per line, for big kernels.
- **The sum** under the grid: an edge kernel sums to 0, so flat areas give
  0 and only changes in brightness answer.

`custom_use` says how the kernel is used:

- `pair` (**As x, transposed for y**, the default): the kernel finds the x
  changes and the same kernel transposed finds the y changes; `direction`
  joins them as for Sobel. Sobel's 3 x 3 numbers give exactly the Sobel
  method's map.
- `single` (**On its own**): one pass of the kernel; the map is the size of
  its answer, as for the Laplacian.

The kernel is stored as text, rows split by `;`:

```text
custom_kernel = -1 0 1; -2 0 2; -1 0 1
```

Each output pixel is the sum of its neighbours times the kernel, with the
kernel's centre on the pixel (correlation, as OpenCV's `filter2D`); past
the image's edge the kernel reads the image mirrored (reflect 101). The
kernel may be at most the image's shorter side each way.

**Keep image** (`keep_image`) keeps the image and adds the edge map as one
more channel: an RGB image becomes 4 channels (R, G, B, edges), a grey one
2, and the model's first layer reads `[H, W, 4]`. See
[More than three channels](../categories/preprocessing.md#more-than-three-channels).

```text
Data Input (images) -> Resize 72 -> Image Edges (canny, keep image)
  -> Center Crop 64 -> Normalize (same 0.5 / 0.5) -> Conv2D -> ...
```

`examples/cyxgraph/cats_dogs_edges_channel.cyxgraph` is a small
cats-vs-dogs CNN that reads the photo and its edges.
