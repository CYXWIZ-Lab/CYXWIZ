kind: fixed
area: data-studio
page: user-guide/data-studio/image-recipe.md

Image Smooth now applies the requested box size above 31 pixels. Median
kernels above 255 pixels give a validation error. The image preview and
training pipeline skip cached results produced with a smaller kernel.
